//! Codex. Its session's configuration is `-c` overrides, which hold no secret
//! and outrank every configuration file, and its home is one of the launcher's
//! own.
//!
//! **The user's `~/.codex` is neither read nor written.** Codex keeps its login,
//! settings, history and caches together in one folder, and a login there is
//! used for more than the model: plugins, connectors and feature settings are
//! fetched with it. In a home of its own a launched session has no login, and
//! its conversations stay out of the user's other ones. The home outlives the
//! session so that `/resume` works, and is not in the system's temporary folder
//! because Codex refuses one there.
use std::os::unix::fs::DirBuilderExt;
use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

use super::{KEY, Session, program};

/// The oldest whose handling of each override in [`configure`] has been checked.
const OLDEST: program::Version = (0, 180, 0);

pub fn program() -> Result<Command, String> {
    let home = home()?;
    let mut agent = Command::new("codex");
    agent
        .env("CODEX_HOME", home)
        // Each would bring a login in, or keep the session's state elsewhere.
        .env_remove("CODEX_ACCESS_TOKEN")
        .env_remove("CODEX_API_KEY")
        .env_remove("CODEX_SQLITE_HOME");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

/// The launcher's own Codex home, beside Eidola's data and not in it: no
/// profile need be on this machine. Codex requires that it exist.
fn home() -> Result<PathBuf, String> {
    let home = eidola_app_core::config::default_data_dir()
        .ok_or("could not determine the data directory for this account")?
        .with_file_name("eidola-launch")
        .join("codex");
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&home)
        .map_err(|e| format!("could not create {}: {e}", home.display()))?;
    Ok(home)
}

pub fn configure(agent: &mut Command, session: &Session) {
    if session.prompt.is_some() {
        agent.arg("exec");
    }
    let mut set = |key: &str, value: Value| {
        // A JSON string, number or boolean is the same value in TOML.
        agent.arg("-c").arg(format!("{key}={value}"));
    };
    set("model", session.model.into());
    set("model_provider", "eidola".into());
    set("model_providers.eidola.name", "Eidola".into());
    set("model_providers.eidola.base_url", session.base_url().into());
    set("model_providers.eidola.env_key", KEY.into());
    set("model_providers.eidola.wire_api", "responses".into());
    // Codex takes a model it does not know to have a window of 272,000 tokens,
    // and a larger one given here as that. It shortens a conversation at 90%.
    if let Some(context) = session.limits.context {
        set("model_context_window", context.into());
    }
    // The proxy runs no hosted tool, and refuses a conversation with an image
    // in it, which this tool's answer would be from then on.
    set("web_search", "disabled".into());
    set("features.view_image", false.into());
    // What Codex would otherwise ask of OpenAI and GitHub as it starts.
    set("analytics.enabled", false.into());
    set("features.statsig_gates", false.into());
    set("features.plugins", false.into());
    set("check_for_update_on_startup", false.into());
    if let Some(prompt) = session.prompt {
        agent.arg("--").arg(prompt);
    }
}
