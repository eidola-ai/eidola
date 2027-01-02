//! pi. It takes a provider from a file alone, so its session's configuration is
//! an extension that reads it from the environment: a file that is the same for
//! every session, kept in a folder of the launcher's own. The user's settings
//! and logins in `~/.pi` are used as they are.
//!
//! **Its conversations are kept in the launcher's folder too.** pi answers a
//! conversation whose model it no longer has with the user's default one, so a
//! launched one resumed from the user's own list would be sent, whole, to
//! another company.
use std::path::Path;
use std::process::Command;

use serde_json::json;

use super::{KEY, Session, own_folder, program};

/// The oldest whose handling of what [`configure`] gives it has been checked.
const OLDEST: program::Version = (1, 12, 0);

/// A name the user's own providers and saved logins do not have, which would
/// be laid over this one.
const PROVIDER: &str = "eidola-launch";

const EXTENSION: &str = include_str!("pi.ts");

pub fn program() -> Result<Command, String> {
    let mut agent = Command::new("pi");
    // What pi would otherwise ask of pi.dev and GitHub as it starts.
    agent.env("PI_OFFLINE", "1");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

pub fn configure(agent: &mut Command, session: &Session) -> Result<(), String> {
    let folder = own_folder("pi")?;
    let extension = folder.join("eidola.ts");
    write(&extension, EXTENSION)
        .map_err(|e| format!("could not write {}: {e}", extension.display()))?;
    let config = json!({
        "name": "Eidola",
        "baseUrl": session.base_url(),
        "apiKey": format!("${KEY}"),
        "api": "openai-responses",
        "models": [{
            "id": session.model,
            "name": session.model,
            "input": ["text"],
            // pi sends a model that reasons an effort every time, and the
            // proxy does not say which models take one. Others refuse it.
            "reasoning": false,
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            // pi has no way to say that either limit is unknown. These are
            // what it takes a model it is told neither of to have.
            "contextWindow": session.limits.context.unwrap_or(128_000),
            "maxTokens": session.limits.output.unwrap_or(16_384),
            "compat": {
                // An assumed limit is not sent as one.
                "supportsMaxOutputTokens": session.limits.output.is_some(),
                "supportsLongCacheRetention": false,
            },
        }],
    });
    agent
        .env(
            "EIDOLA_LAUNCH_PI",
            json!({ "provider": PROVIDER, "config": config }).to_string(),
        )
        .arg("--extension")
        .arg(extension)
        .arg("--session-dir")
        .arg(folder.join("sessions"))
        .args(["--provider", PROVIDER, "--model", session.model]);
    if let Some(prompt) = session.prompt {
        // pi reads an argument that starts with `@` as the name of a file to
        // attach, even after `--`.
        let prompt = if prompt.starts_with('@') {
            format!(" {prompt}")
        } else {
            prompt.to_string()
        };
        agent.args(["--print", "--"]).arg(prompt);
    }
    Ok(())
}

/// Write `path` whole or not at all: another session may be reading it.
fn write(path: &Path, contents: &str) -> std::io::Result<()> {
    if std::fs::read(path).is_ok_and(|found| found == contents.as_bytes()) {
        return Ok(());
    }
    let new = path.with_extension(format!("{}.new", std::process::id()));
    std::fs::write(&new, contents)?;
    std::fs::rename(&new, path)
}
