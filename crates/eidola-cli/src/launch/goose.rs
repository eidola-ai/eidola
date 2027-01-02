//! goose. It reads each setting and secret from its environment before its own
//! files and the system's keyring, so a session's configuration is environment
//! variables, laid over the user's own.
//!
//! **It is asked for the Responses API because it names a cache there and not
//! on chat completions.** For a model whose name it does not know it sends back
//! no reasoning there, which it would on chat completions.
//!
//! **Its home is one of the launcher's own, and the user's settings file is
//! read under that home's.** goose saves a conversation as one with OpenAI, the
//! only provider of its own that the environment can point at another address.
//! Resumed from the user's own list, a launched one would be sent, whole, to
//! the address and with the key the user has for that.
use std::env;
use std::ffi::OsStr;
use std::path::PathBuf;
use std::process::Command;

use super::{Session, own_folder, program};

/// The oldest whose handling of each variable in [`configure`] has been checked.
const OLDEST: program::Version = (1, 64, 0);

pub fn program() -> Result<Command, String> {
    let agent = Command::new("goose");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

pub fn configure(agent: &mut Command, session: &Session, key: &OsStr) -> Result<(), String> {
    // Of the files named here and its home's own, goose has the last one win.
    let mut settings: Vec<PathBuf> = env::var_os("GOOSE_ADDITIONAL_CONFIG_FILES")
        .map(|files| env::split_paths(&files).collect())
        .unwrap_or_default();
    settings.extend(own_settings());
    let settings = env::join_paths(settings)
        .map_err(|e| format!("could not name goose's own settings file to it: {e}"))?;
    agent
        .env("GOOSE_PATH_ROOT", own_folder("goose")?)
        .env("GOOSE_ADDITIONAL_CONFIG_FILES", settings)
        .envs([
            ("GOOSE_PROVIDER", "openai"),
            ("GOOSE_MODEL", session.model),
            // Else a subagent runs on what the user's settings name for one.
            ("GOOSE_SUBAGENT_PROVIDER", "openai"),
            ("GOOSE_SUBAGENT_MODEL", session.model),
            // A second model, which reads tool calls out of the first's text.
            ("GOOSE_TOOLSHIM", "false"),
            ("GOOSE_TELEMETRY_OFF", "1"),
            // Outranks `OPENAI_BASE_URL`, in the environment or saved.
            ("OPENAI_HOST", &format!("http://{}", session.address)),
            // What the path ends in chooses the API.
            ("OPENAI_BASE_PATH", "v1/responses"),
            // The proxy keeps no conversations, and refuses a request to.
            ("OPENAI_STORE", "false"),
        ])
        .env("OPENAI_API_KEY", key)
        // Each was given for the user's own OpenAI account.
        .env_remove("OPENAI_BASE_URL")
        .env_remove("OPENAI_ORGANIZATION")
        .env_remove("OPENAI_PROJECT")
        .env_remove("OPENAI_CUSTOM_HEADERS");
    for (name, tokens) in [
        ("GOOSE_CONTEXT_LIMIT", session.limits.context),
        ("GOOSE_MAX_TOKENS", session.limits.output),
    ] {
        if let Some(tokens) = tokens {
            agent.env(name, tokens.to_string());
        }
    }
    match session.prompt {
        // One argument, so that the prompt is never taken for an option.
        Some(prompt) => agent
            .args(["run", "--no-session"])
            .arg(format!("--text={prompt}")),
        None => agent.arg("session"),
    };
    Ok(())
}

/// The user's settings file, which need not be there, where goose looks for it
/// on every system but Windows.
fn own_settings() -> Option<PathBuf> {
    let absolute = |name| {
        env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    let folder = match absolute("GOOSE_PATH_ROOT") {
        Some(root) => root.join("config"),
        None => absolute("XDG_CONFIG_HOME")
            .or_else(|| Some(env::home_dir()?.join(".config")))?
            .join("goose"),
    };
    Some(folder.join("config.yaml"))
}
