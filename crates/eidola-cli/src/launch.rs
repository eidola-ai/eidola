//! Session-scoped adapters for coding agents. Exec rather than spawn-and-wait:
//! the terminal, signals and exit status belong to the agent. No control socket
//! or profile is needed on the machine where this command runs: what the agent
//! must know of its model is read from the proxy, with the agent's own key.
//!
//! Each agent's module turns a [`Session`] into the command that starts it. The
//! key is never on that command line, which other users can read: the agent
//! reads [`KEY`] from its environment.
mod claude;
mod codex;
mod goose;
mod lookup;
mod opencode;
mod pi;
mod program;

use std::net::SocketAddr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;

use clap::{Args, ValueEnum};

use lookup::{Limits, lookup};

/// The environment variable that holds the inference key.
const KEY: &str = "EIDOLA_PROXY_KEY";

#[derive(Clone, ValueEnum)]
enum Agent {
    Claude,
    Codex,
    Goose,
    Opencode,
    Pi,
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

/// What an agent is started on.
struct Session<'a> {
    address: SocketAddr,
    /// Letters, digits and `-._:@/` only.
    model: &'a str,
    limits: Limits,
    /// The one prompt to run, or `None` for the interactive terminal.
    prompt: Option<&'a str>,
}

impl Session<'_> {
    fn base_url(&self) -> String {
        format!("http://{}/v1", self.address)
    }
}

impl Launch {
    pub fn run(&self) -> Result<(), String> {
        if !self.address.ip().is_loopback() || self.address.port() == 0 {
            return Err("--address must be a loopback IP and nonzero port".into());
        }
        // OpenCode interpolates configuration strings and uses '#' to select
        // a variant. Accept model IDs, not an agent's config expressions.
        if self.model.is_empty()
            || !self
                .model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._:@/".contains(&b))
        {
            return Err("expected a model ID from the proxy's /v1/models".into());
        }
        let Some(key) = std::env::var_os(KEY).filter(|k| !k.is_empty()) else {
            return Err(format!(
                "supply an existing inference key in {KEY} for this invocation"
            ));
        };
        let mut agent = match self.agent {
            Agent::Claude => claude::program()?,
            Agent::Codex => codex::program()?,
            Agent::Goose => goose::program()?,
            Agent::Opencode => opencode::program()?,
            Agent::Pi => pi::program()?,
        };
        let session = Session {
            address: self.address,
            model: &self.model,
            limits: lookup(self.address, &self.model, key.as_bytes())?,
            prompt: self.prompt.as_deref(),
        };
        match self.agent {
            Agent::Claude => claude::configure(&mut agent, &session, &key)?,
            Agent::Codex => codex::configure(&mut agent, &session),
            Agent::Goose => goose::configure(&mut agent, &session, &key)?,
            Agent::Opencode => opencode::configure(&mut agent, &session)?,
            Agent::Pi => pi::configure(&mut agent, &session)?,
        }
        reach_directly(&mut agent, self.address);
        let error = agent.exec();
        let name = agent.get_program().to_string_lossy();
        Err(format!("could not execute {name}: {error}"))
    }
}

/// The launcher's own folder for `agent`, made if it is not there. It is beside
/// Eidola's data and not in it: no profile need be on this machine.
fn own_folder(agent: &str) -> Result<PathBuf, String> {
    let folder = eidola_app_core::config::default_data_dir()
        .ok_or("could not determine the data directory for this account")?
        .with_file_name("eidola-launch")
        .join(agent);
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&folder)
        .map_err(|e| format!("could not create {}: {e}", folder.display()))?;
    Ok(folder)
}

/// Have the agent connect to the proxy itself, whatever HTTP proxy its
/// environment names: one would be sent the key and every prompt in the clear.
fn reach_directly(agent: &mut Command, address: SocketAddr) {
    for name in ["NO_PROXY", "no_proxy"] {
        let mut hosts = std::env::var_os(name).unwrap_or_default();
        if hosts == "*" {
            continue;
        }
        if !hosts.is_empty() {
            hosts.push(",");
        }
        hosts.push(address.ip().to_string());
        agent.env(name, hosts);
    }
}
