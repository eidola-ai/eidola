//! Claude Code. Its session's configuration is given twice: in its environment,
//! and again, but for the key, as a `--settings` argument.
//!
//! **Neither is enough alone.** The `env` of any settings file replaces what is
//! in the environment, and `--settings` outranks the user's and a project's.
//! But [`MANAGED`] has Claude Code take the address and the credential from its
//! environment only, and ignore those of every settings file, which is what
//! keeps a conversation and the key from an address a project names.
//!
//! **Its home is one of the launcher's own**, and the user's `~/.claude` is
//! neither read nor written. Claude Code saves a conversation by its folder
//! alone, so from the user's own list a launched one would be continued, whole,
//! with Anthropic. The home outlives the session so that `/resume` works there.
//! What Claude Code asks at its first start it asks once more, and no login is
//! among that: the credential given here stands for one.
use std::ffi::OsStr;
use std::process::Command;

use serde_json::{Map, Value, json};

use super::{Session, own_folder, program};

/// The oldest whose handling of each setting in [`configure`] has been checked.
const OLDEST: program::Version = (2, 1, 358);

/// Says that what started Claude Code chose where its requests go.
const MANAGED: &str = "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST";

/// What Claude Code may ask for a model by, each of which it would otherwise
/// fill with a model of Anthropic's.
const MODELS: [&str; 7] = [
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
    "CLAUDE_CODE_AUTO_MODE_MODEL",
];

const SWITCHES: [(&str, &str); 7] = [
    // Else a subagent runs on the model its own definition names.
    ("CLAUDE_CODE_SUBAGENT_MODEL_FORCE", "1"),
    // Telemetry, error reports, update checks and the like.
    ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ("CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL", "1"),
    // Publishes a page on claude.ai.
    ("CLAUDE_CODE_DISABLE_ARTIFACT", "1"),
    // A background session belongs to a process that outlives this one and may
    // be older than it: one without this environment goes to Anthropic.
    ("CLAUDE_CODE_DISABLE_AGENT_VIEW", "1"),
    // Each tool found in mid-session would start the cached prompt afresh.
    ("ENABLE_TOOL_SEARCH", "false"),
    // A line for Anthropic about the client, at the head of the prompt.
    ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0"),
];

/// Beside every `ANTHROPIC_…`, what would choose another provider or login, or
/// add to a request what was meant for one.
const THEIRS: [&str; 10] = [
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_REFRESH_TOKEN",
    "CLAUDE_CODE_OAUTH_SCOPES",
    "CLAUDE_CODE_EXTRA_BODY",
];

pub fn program() -> Result<Command, String> {
    let agent = Command::new("claude");
    program::check(&agent, OLDEST)?;
    Ok(agent)
}

pub fn configure(agent: &mut Command, session: &Session, key: &OsStr) -> Result<(), String> {
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("ANTHROPIC_") {
            agent.env_remove(name);
        }
    }
    for name in THEIRS {
        agent.env_remove(name);
    }

    let mut env = Map::new();
    let mut set = |name: &str, value: String| {
        agent.env(name, &value);
        env.insert(name.into(), value.into());
    };
    // Claude Code adds the `/v1` itself.
    set("ANTHROPIC_BASE_URL", format!("http://{}", session.address));
    for name in MODELS {
        set(name, session.model.into());
    }
    for (name, value) in SWITCHES {
        set(name, value.into());
    }
    // It takes a model it does not know to have a window of a million tokens.
    for (name, tokens) in [
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", session.limits.context),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", session.limits.output),
    ] {
        if let Some(tokens) = tokens {
            set(name, tokens.to_string());
        }
    }
    let settings: Value = json!({
        "env": env,
        "permissions": {
            // Claude Code's own default has the model answer for the user
            // whether a command may run.
            "defaultMode": "default",
            // Before it fetches a page, WebFetch asks Anthropic about the page's
            // host. WebSearch is Anthropic's to run, and the proxy has none.
            "deny": ["WebFetch", "WebSearch"],
        },
    });
    agent
        .env("CLAUDE_CONFIG_DIR", own_folder("claude")?)
        .env(MANAGED, "1")
        .env("ANTHROPIC_AUTH_TOKEN", key)
        .arg("--settings")
        .arg(settings.to_string())
        .args(["--model", session.model]);
    if let Some(prompt) = session.prompt {
        agent
            .args(["--print", "--no-session-persistence", "--"])
            .arg(prompt);
    }
    Ok(())
}
