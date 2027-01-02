//! OpenCode 2.x. Its session's configuration is one environment variable, laid
//! over the user's own.
use std::process::Command;

use serde_json::{Value, json};

use super::{KEY, Session, program};

/// The first with `mini` and `--standalone`.
const OLDEST: program::Version = (2, 0, 0);

pub fn program() -> Result<Command, String> {
    let agent = Command::new("opencode");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

pub fn configure(agent: &mut Command, session: &Session) {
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
}
