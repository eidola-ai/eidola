use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

const KEY: &str = "test-only-credential";

/// A stand-in for the proxy that gives every request one answer, and what it
/// was asked.
struct Proxy {
    address: SocketAddr,
    asked: Arc<Mutex<Vec<String>>>,
}

fn proxy(status: &str, headers: &str, body: &str) -> Proxy {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let answer = format!(
        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let seen = asked.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut head = Vec::new();
            let mut byte = [0];
            while !head.ends_with(b"\r\n\r\n") && stream.read(&mut byte).unwrap_or(0) == 1 {
                head.push(byte[0]);
            }
            seen.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&head).into_owned());
            let _ = stream.write_all(answer.as_bytes());
        }
    });
    Proxy { address, asked }
}

fn launch(home: &Path, address: SocketAddr) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_eidola"));
    cmd.env_clear()
        .env("HOME", home)
        .env("PATH", home)
        .env("EIDOLA_PROXY_KEY", KEY)
        .args(["launch", "opencode", "--model", "fixture@mock"])
        .args(["--address", &address.to_string()]);
    cmd
}

/// The error of a launch that never started its agent.
fn refusal(out: Output) -> String {
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(out.stdout.is_empty());
    assert!(!stderr.contains(KEY), "{stderr}");
    stderr
}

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
    let proxy = proxy(
        "200 OK",
        "",
        r#"{"id":"fixture@mock","context_length":262144,"max_output_tokens":65536}"#,
    );
    let launch = || launch(home.path(), proxy.address);
    let no_key = launch().env_remove("EIDOLA_PROXY_KEY").output().unwrap();
    let no_key_stderr = String::from_utf8_lossy(&no_key.stderr);
    assert!(
        !no_key.status.success() && no_key_stderr.contains("EIDOLA_PROXY_KEY"),
        "{}; stderr: {no_key_stderr:?}",
        no_key.status
    );
    assert!(proxy.asked.lock().unwrap().is_empty());
    let out = launch()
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
    assert!(!text.contains(KEY));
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
        format!("http://{}/v1", proxy.address)
    );
    assert_eq!(
        config["providers"]["eidola"]["compatibility"],
        serde_json::json!({ "supportsPromptCacheKey": true })
    );
    assert_eq!(
        config["providers"]["eidola"]["models"],
        serde_json::json!({ "fixture@mock": {
            "name": "fixture@mock",
            "limit": { "context": 262_144, "output": 65_536 }
        } })
    );
    let asked = proxy.asked.lock().unwrap();
    assert_eq!(asked.len(), 1);
    assert!(asked[0].starts_with("GET /v1/models/fixture@mock HTTP/1.1\r\n"));
    assert!(asked[0].contains(&format!("Bearer {KEY}")));
    assert_eq!(home.path().read_dir().unwrap().count(), 1);
}

/// A limit the proxy does not publish is not given to the agent as one.
#[test]
fn an_unknown_limit_is_left_out() {
    let home = tempfile::tempdir().unwrap();
    let agent = home.path().join("opencode");
    std::fs::write(
        &agent,
        "#!/bin/sh\nprintf '%s' \"$OPENCODE_CONFIG_CONTENT\"\n",
    )
    .unwrap();
    std::fs::set_permissions(agent, std::fs::Permissions::from_mode(0o700)).unwrap();
    for (published, limit) in [
        (r#"{"id":"fixture@mock"}"#, None),
        (
            r#"{"id":"fixture@mock","context_length":0,"max_output_tokens":null}"#,
            None,
        ),
        (
            r#"{"id":"fixture@mock","context_length":8192}"#,
            Some(serde_json::json!({ "context": 8_192 })),
        ),
    ] {
        let proxy = proxy("200 OK", "", published);
        let out = launch(home.path(), proxy.address).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let config: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        let model = &config["providers"]["eidola"]["models"]["fixture@mock"];
        assert_eq!(model.get("limit").cloned(), limit, "{published}");
    }
}

/// Each way the proxy cannot answer for the model is named, before any agent
/// is started.
#[test]
fn a_launch_the_proxy_cannot_serve_says_why() {
    let home = tempfile::tempdir().unwrap();
    let error = |code: &str| format!(r#"{{"error":{{"message":"m","code":"{code}"}}}}"#);
    for (status, body, said) in [
        (
            "401 Unauthorized",
            error("invalid_api_key"),
            "rejected the key",
        ),
        (
            "404 Not Found",
            error("model_not_found"),
            "offers no model `fixture@mock`",
        ),
        (
            "404 Not Found",
            String::new(),
            "not a working Eidola inference proxy",
        ),
        (
            "503 Service Unavailable",
            error("model_not_available"),
            "nothing is serving `fixture@mock`",
        ),
        (
            "503 Service Unavailable",
            error("proxy_overloaded"),
            "busy or shutting down",
        ),
        (
            "200 OK",
            "<html>".into(),
            "not a working Eidola inference proxy",
        ),
        ("200 OK", "x".repeat(100_000), "could not reach"),
    ] {
        let proxy = proxy(status, "", &body);
        let stderr = refusal(launch(home.path(), proxy.address).output().unwrap());
        assert!(stderr.contains(said), "{status}: {stderr}");
    }
    // A port nothing listens on.
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = closed.local_addr().unwrap();
    drop(closed);
    let stderr = refusal(launch(home.path(), address).output().unwrap());
    assert!(stderr.contains("could not reach"), "{stderr}");
    assert!(stderr.contains("eidola proxy start"), "{stderr}");
}

/// The key reaches the address it was given for alone: neither a redirect nor
/// a proxy named by the environment is followed.
#[test]
fn the_key_is_sent_to_the_named_address_only() {
    let home = tempfile::tempdir().unwrap();
    let elsewhere = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let redirecting = proxy(
        "307 Temporary Redirect",
        &format!("Location: http://{}/\r\n", elsewhere.address),
        "",
    );
    let other = format!("http://{}", elsewhere.address);
    let stderr = refusal(
        launch(home.path(), redirecting.address)
            .env("HTTP_PROXY", &other)
            .env("http_proxy", &other)
            .env("ALL_PROXY", &other)
            .output()
            .unwrap(),
    );
    assert!(stderr.contains("HTTP 307"), "{stderr}");
    assert_eq!(redirecting.asked.lock().unwrap().len(), 1);
    assert!(elsewhere.asked.lock().unwrap().is_empty());
}
