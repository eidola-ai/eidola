//! Session-scoped adapter for OpenCode 2.x. Exec rather than spawn-and-wait:
//! the terminal, signals and exit status belong to the agent. No control socket
//! or profile is needed on the machine where this command runs: what the agent
//! must know of its model is read from the proxy, with the agent's own key.
use std::net::SocketAddr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::process::Command;
use std::time::Duration;

use clap::{Args, ValueEnum};
use http_body_util::{BodyExt, Empty, Limited};
use hyper::StatusCode;
use hyper::header::{AUTHORIZATION, HOST, HeaderValue};
use serde_json::{Value, json};

/// How long the proxy may take to say what it knows of a model. It asks each
/// exposed backend first, and one reached over Tor may take most of this to
/// connect.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(120);

/// The largest answer read about one model.
const MAX_LOOKUP_BYTES: usize = 64 * 1024;

#[derive(Clone, ValueEnum)]
enum Agent {
    Opencode,
}

#[derive(Args)]
pub struct Launch {
    agent: Agent,
    /// Model ID advertised by the inference proxy, including its backend.
    #[arg(long)]
    model: String,
    /// Published loopback inference endpoint (no profile access required).
    #[arg(long, default_value = "127.0.0.1:11437")]
    address: SocketAddr,
    /// Run a single prompt rather than opening the interactive terminal.
    #[arg(long)]
    prompt: Option<String>,
}

impl Launch {
    pub fn run(&self) -> Result<(), String> {
        if !self.address.ip().is_loopback() || self.address.port() == 0 {
            return Err("--address must be a loopback IP and nonzero port".into());
        }
        // OpenCode interpolates configuration strings and uses '#' to select
        // a variant. Accept model IDs, not OpenCode config expressions.
        if self.model.is_empty()
            || !self
                .model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._:@/".contains(&b))
        {
            return Err("expected a model ID from the proxy's /v1/models".into());
        }
        let Some(key) = std::env::var_os("EIDOLA_PROXY_KEY").filter(|k| !k.is_empty()) else {
            return Err(
                "supply an existing inference key in EIDOLA_PROXY_KEY for this invocation".into(),
            );
        };
        let limits = lookup(self.address, &self.model, key.as_bytes())?;
        match self.agent {
            Agent::Opencode => {
                let model = format!("eidola/{}", self.model);
                let mut entry = json!({ "name": self.model });
                // An absent limit is one OpenCode treats as unknown.
                let limit: serde_json::Map<String, Value> =
                    [("context", limits.context), ("output", limits.output)]
                        .into_iter()
                        .filter_map(|(name, tokens)| Some((name.to_string(), tokens?.into())))
                        .collect();
                if !limit.is_empty() {
                    entry["limit"] = limit.into();
                }
                let config = json!({
                    "model": model,
                    "small_model": model,
                    "enabled_providers": ["eidola"],
                    "providers": { "eidola": {
                        "name": "Eidola",
                        "package": "@opencode/ai/providers/openai-compatible",
                        "env": ["EIDOLA_PROXY_KEY"],
                        // OpenCode sends its session as `prompt_cache_key` on
                        // Chat Completions only to a provider that says it
                        // takes one.
                        "compatibility": { "supportsPromptCacheKey": true },
                        "settings": { "baseURL": format!("http://{}/v1", self.address) },
                        "models": { (&self.model): entry }
                    } }
                });
                let mut agent = Command::new("opencode");
                agent.env("OPENCODE_CONFIG_CONTENT", config.to_string());
                agent
                    .arg(if self.prompt.is_some() { "run" } else { "mini" })
                    .args(["--standalone", "--model", &model]);
                if let Some(prompt) = &self.prompt {
                    agent.arg("--").arg(prompt);
                }
                Err(format!("could not execute opencode: {}", agent.exec()))
            }
        }
    }
}

/// The token limits the proxy publishes for a model, where it knows them.
#[derive(Debug, Default, PartialEq)]
struct Limits {
    context: Option<u64>,
    output: Option<u64>,
}

/// Ask the proxy at `address` what it knows of `model`.
///
/// The key goes to that address and nowhere else: one connection is dialed to
/// it, whatever proxy the environment names, and a redirect is an answer like
/// any other that is not the model. No message here carries the key.
fn lookup(address: SocketAddr, model: &str, key: &[u8]) -> Result<Limits, String> {
    let mut bearer = HeaderValue::from_bytes(&[b"Bearer ", key].concat())
        .map_err(|_| "EIDOLA_PROXY_KEY does not hold an inference key".to_string())?;
    bearer.set_sensitive(true);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("could not ask the proxy about the model: {e}"))?;
    let (status, body) = runtime
        .block_on(async {
            tokio::time::timeout(LOOKUP_TIMEOUT, ask(address, model, bearer))
                .await
                .unwrap_or_else(|_| Err("it did not answer in time".into()))
        })
        .map_err(|e| {
            format!(
                "could not reach the inference proxy at {address}: {e}\n\
                 hint: start it with `eidola proxy start`, or name its address with --address"
            )
        })?;
    read_answer(address, model, status, &body)
}

async fn ask(
    address: SocketAddr,
    model: &str,
    bearer: HeaderValue,
) -> Result<(StatusCode, Vec<u8>), Box<dyn std::error::Error + Send + Sync>> {
    let stream = tokio::net::TcpStream::connect(address).await?;
    let (mut sender, connection) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream)).await?;
    let connection = tokio::spawn(connection);
    let request = hyper::Request::get(format!("/v1/models/{model}"))
        .header(HOST, address.to_string())
        .header(AUTHORIZATION, bearer)
        .body(Empty::<hyper::body::Bytes>::new())?;
    let response = sender.send_request(request).await?;
    let status = response.status();
    let body = Limited::new(response.into_body(), MAX_LOOKUP_BYTES)
        .collect()
        .await?
        .to_bytes()
        .to_vec();
    connection.abort();
    Ok((status, body))
}

/// What the proxy's answer about `model` says: its limits, or why the agent
/// cannot be started on it.
fn read_answer(
    address: SocketAddr,
    model: &str,
    status: StatusCode,
    body: &[u8],
) -> Result<Limits, String> {
    let body: Value = serde_json::from_slice(body).unwrap_or_default();
    let code = body["error"]["code"].as_str();
    match (status, code) {
        (StatusCode::OK, _) if body["id"] == *model => {
            let tokens = |name: &str| body[name].as_u64().filter(|tokens| *tokens > 0);
            Ok(Limits {
                context: tokens("context_length"),
                output: tokens("max_output_tokens"),
            })
        }
        (StatusCode::UNAUTHORIZED, _) => Err(format!(
            "the inference proxy at {address} rejected the key in EIDOLA_PROXY_KEY\n\
             hint: create one with `eidola proxy key create <label>`"
        )),
        (StatusCode::NOT_FOUND, Some("model_not_found")) => Err(format!(
            "the inference proxy at {address} offers no model `{model}`\n\
             hint: its /v1/models lists what it offers; `eidola proxy expose <backend>` offers \
             a backend's models, and one that lists none needs them named with \
             `eidola backend add openai <id> --models`"
        )),
        (StatusCode::SERVICE_UNAVAILABLE, Some("model_not_available")) => Err(format!(
            "nothing is serving `{model}` right now; try again later or choose another model"
        )),
        (StatusCode::SERVICE_UNAVAILABLE, _) => Err(format!(
            "the inference proxy at {address} is busy or shutting down; try again shortly"
        )),
        _ => Err(format!(
            "what answers at {address} is not a working Eidola inference proxy (HTTP {})",
            status.as_u16()
        )),
    }
}
