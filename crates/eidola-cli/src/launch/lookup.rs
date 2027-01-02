//! What the proxy knows of a model, asked with the agent's own key.
use std::net::SocketAddr;
use std::time::Duration;

use http_body_util::{BodyExt, Empty, Limited};
use hyper::StatusCode;
use hyper::header::{AUTHORIZATION, HOST, HeaderValue};
use serde_json::Value;

/// How long the proxy may take to say what it knows of a model. It asks each
/// exposed backend first, and one reached over Tor may take most of this to
/// connect.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(120);

/// The largest answer read about one model.
const MAX_LOOKUP_BYTES: usize = 64 * 1024;

/// The token limits the proxy publishes for a model, where it knows them.
#[derive(Debug, Default, PartialEq)]
pub struct Limits {
    pub context: Option<u64>,
    pub output: Option<u64>,
}

/// Ask the proxy at `address` what it knows of `model`.
///
/// The key goes to that address and nowhere else: one connection is dialed to
/// it, whatever proxy the environment names, and a redirect is an answer like
/// any other that is not the model. No message here carries the key.
pub fn lookup(address: SocketAddr, model: &str, key: &[u8]) -> Result<Limits, String> {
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
