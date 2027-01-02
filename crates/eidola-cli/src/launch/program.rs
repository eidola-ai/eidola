//! Whether an agent is installed, and new enough for what it is started with.
use std::io::ErrorKind;
use std::process::{Command, Stdio};

use super::KEY;

pub type Version = (u64, u64, u64);

/// Ask the program `agent` runs for its version, in the environment `agent`
/// gives it but for the key. One that names no version, as a build from source
/// may not, is taken as it is: only a version known to be too old is refused.
pub fn check(agent: &Command, oldest: Version) -> Result<(), String> {
    let name = agent.get_program().to_string_lossy().into_owned();
    let mut asked = Command::new(agent.get_program());
    for (variable, value) in agent.get_envs() {
        match value {
            Some(value) => asked.env(variable, value),
            None => asked.env_remove(variable),
        };
    }
    let answer = asked
        .arg("--version")
        .env_remove(KEY)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => {
                format!("`{name}` is not installed, or its folder is not on PATH")
            }
            _ => format!("could not execute {name}: {e}"),
        })?;
    match version(&String::from_utf8_lossy(&answer.stdout)) {
        Some(found) if found < oldest => {
            let dotted = |(major, minor, patch): Version| format!("{major}.{minor}.{patch}");
            Err(format!(
                "`{name}` is version {}, and this needs {} or newer\n\
                 hint: update {name}, then try again",
                dotted(found),
                dotted(oldest)
            ))
        }
        _ => Ok(()),
    }
}

/// The version a `--version` answer names, a pre-release as the release it
/// leads to. `0.0.0` is how a build from source says it has none.
fn version(answer: &str) -> Option<Version> {
    answer
        .split_whitespace()
        .find_map(|word| {
            let release = word.strip_prefix('v').unwrap_or(word);
            let release = release.split(['-', '+']).next()?;
            let mut numbers = release.split('.').map(|n| n.parse().ok());
            let version = (numbers.next()??, numbers.next()??, numbers.next()??);
            numbers.next().is_none().then_some(version)
        })
        .filter(|version| *version != (0, 0, 0))
}

#[cfg(test)]
mod tests {
    use super::version;

    #[test]
    fn a_version_is_read_from_what_each_agent_prints() {
        for (answer, read) in [
            ("codex-cli 0.180.0\n", Some((0, 180, 0))),
            ("opencode v2.5.1\n", Some((2, 5, 1))),
            ("2.1.358 (Some Agent)\n", Some((2, 1, 358))),
            ("codex-cli 0.181.0-alpha.34\n", Some((0, 181, 0))),
            ("codex-cli 0.0.0\n", None),
            ("local\n", None),
            ("1.2\n", None),
            ("1.2.3.4\n", None),
            ("", None),
        ] {
            assert_eq!(version(answer), read, "{answer:?}");
        }
    }
}
