//! Session-scoped adapter for OpenCode 2.x. Exec rather than spawn-and-wait:
//! the terminal, signals and exit status belong to the agent. No control socket
//! or profile is needed on the machine where this command runs.
use std::net::SocketAddr;
use std::os::unix::process::CommandExt;
use std::process::Command;

use clap::{Args, ValueEnum};
use serde_json::json;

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
        if std::env::var_os("EIDOLA_PROXY_KEY").is_none_or(|k| k.is_empty()) {
            return Err(
                "supply an existing inference key in EIDOLA_PROXY_KEY for this invocation".into(),
            );
        }
        match self.agent {
            Agent::Opencode => {
                let model = format!("eidola/{}", self.model);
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
                        "models": { (&self.model): { "name": self.model } }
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
