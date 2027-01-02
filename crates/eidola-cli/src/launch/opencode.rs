//! OpenCode 2.x. Its session's configuration is one environment variable, laid
//! over the user's own.
//!
//! **Its conversations are kept in a database of the launcher's own.** From the
//! user's own list, OpenCode would send a launched one, whole, to whichever of
//! their providers they next choose a model of. The database holds logins too,
//! so the user's are not in this one, but for any in an `auth.json` of OpenCode
//! 1.x, which OpenCode copies into every new database. `enabled_providers` keeps
//! a session from the providers those are for.
//!
//! The rest of OpenCode's data folder stays the user's: it is moved by
//! `XDG_DATA_HOME` alone, which the commands the agent runs would inherit, and
//! look there for the tools and permissions other programs keep under it.
use std::process::Command;

use serde_json::{Value, json};

use super::{KEY, Session, own_folder, program};

/// The first with `mini` and `--standalone`.
const OLDEST: program::Version = (2, 0, 0);

pub fn program() -> Result<Command, String> {
    let agent = Command::new("opencode");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

pub fn configure(agent: &mut Command, session: &Session) -> Result<(), String> {
    let database = own_folder("opencode")?.join("opencode.db");
    let model = format!("eidola/{}", session.model);
    let mut entry = json!({ "name": session.model });
    // An absent limit is one OpenCode treats as unknown.
    let limit: serde_json::Map<String, Value> = [
        ("context", session.limits.context),
        ("output", session.limits.output),
    ]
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
            "package": "@opencode/ai/providers/openai-compatible/responses",
            "env": [KEY],
            "settings": { "baseURL": session.base_url() },
            "models": { (session.model): entry }
        } }
    });
    agent
        .env("OPENCODE_DB", database)
        // At each start it would ask models.opencode.ai for a list of other
        // companies' models. What it must know of this one is given below.
        .env("OPENCODE_DISABLE_MODELS_FETCH", "1")
        .env("OPENCODE_CONFIG_CONTENT", config.to_string())
        .arg(if session.prompt.is_some() {
            "run"
        } else {
            "mini"
        })
        .args(["--standalone", "--model", &model]);
    if let Some(prompt) = session.prompt {
        agent.arg("--").arg(prompt);
    }
    Ok(())
}
