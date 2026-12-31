use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn launch_passes_only_ephemeral_configuration_and_preserves_exit_status() {
    let home = tempfile::tempdir().unwrap();
    let agent = home.path().join("opencode");
    std::fs::write(
        &agent,
        r#"#!/bin/sh
printf '%s\n' "$@"
printf '%s\n' "$OPENCODE_CONFIG_CONTENT"
test "$EIDOLA_PROXY_KEY" = test-only-credential || exit 9
exit 37
"#,
    )
    .unwrap();
    std::fs::set_permissions(agent, std::fs::Permissions::from_mode(0o700)).unwrap();
    let launch = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_eidola"));
        cmd.env_clear()
            .env("HOME", home.path())
            .env("PATH", home.path())
            .args(["launch", "opencode", "--model", "fixture@mock"]);
        cmd
    };
    let no_key = launch().output().unwrap();
    let no_key_stderr = String::from_utf8_lossy(&no_key.stderr);
    assert!(
        !no_key.status.success() && no_key_stderr.contains("EIDOLA_PROXY_KEY"),
        "{}; stderr: {no_key_stderr:?}",
        no_key.status
    );
    let out = launch()
        .env("EIDOLA_PROXY_KEY", "test-only-credential")
        .args(["--prompt", "one argument"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(37),
        "{}; stderr: {:?}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(!text.contains("test-only-credential"));
    let mut lines = text.lines();
    assert_eq!(
        lines.by_ref().take(6).collect::<Vec<_>>(),
        [
            "run",
            "--standalone",
            "--model",
            "eidola/fixture@mock",
            "--",
            "one argument"
        ]
    );
    let config: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
    assert_eq!(
        config["providers"]["eidola"]["settings"]["baseURL"],
        "http://127.0.0.1:11437/v1"
    );
    assert_eq!(
        config["providers"]["eidola"]["compatibility"],
        serde_json::json!({ "supportsPromptCacheKey": true })
    );
    assert_eq!(home.path().read_dir().unwrap().count(), 1);
}
