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

/// Put a stand-in for an agent on the launcher's `PATH`, which prints
/// `version` when asked for it and is otherwise `script`.
fn install(home: &Path, agent: &str, version: &str, script: &str) {
    let path = home.join(agent);
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = --version ]; then echo '{version}'; exit; fi\n{script}\n"
    );
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
}

/// What a stand-in does where no agent may be started.
const NEVER: &str = "echo started";

fn launch(home: &Path, address: SocketAddr) -> Command {
    launch_agent("opencode", home, address)
}

fn launch_agent(agent: &str, home: &Path, address: SocketAddr) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_eidola"));
    cmd.env_clear()
        .env("HOME", home)
        .env("PATH", home)
        .env("EIDOLA_PROXY_KEY", KEY)
        .args(["launch", agent, "--model", "fixture@mock"])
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
    install(
        home.path(),
        "opencode",
        "opencode v2.5.1",
        r#"printf '%s\n' "$@"
printf '%s\n' "$OPENCODE_CONFIG_CONTENT"
test "$EIDOLA_PROXY_KEY" = test-only-credential || exit 9
exit 37"#,
    );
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
        config["providers"]["eidola"]["package"],
        "@opencode/ai/providers/openai-compatible/responses"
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
    // The stand-in, and the empty folder OpenCode makes its database in.
    assert_eq!(home.path().read_dir().unwrap().count(), 2);
    let folder = own_folder(home.path(), "opencode");
    assert_eq!(folder.read_dir().unwrap().count(), 0);
}

/// A limit the proxy does not publish is not given to the agent as one.
#[test]
fn an_unknown_limit_is_left_out() {
    let home = tempfile::tempdir().unwrap();
    install(
        home.path(),
        "opencode",
        "2.0.0",
        "printf '%s' \"$OPENCODE_CONFIG_CONTENT\"",
    );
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
    install(home.path(), "opencode", "2.5.1", NEVER);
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
    install(home.path(), "opencode", "2.5.1", NEVER);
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

/// A missing agent and one too old are named, and the proxy is asked nothing.
#[test]
fn an_agent_that_cannot_be_started_is_named_before_the_key_is_sent() {
    for (agent, old, oldest) in [
        ("codex", "codex-cli 0.179.9", "0.180.0"),
        ("opencode", "1.18.0", "2.0.0"),
        ("pi", "1.11.9", "1.12.0"),
        ("goose", "1.63.2", "1.64.0"),
        ("claude", "2.1.357 (Claude Code)", "2.1.358"),
    ] {
        let home = tempfile::tempdir().unwrap();
        let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
        let run = || {
            launch_agent(agent, home.path(), proxy.address)
                .output()
                .unwrap()
        };
        let stderr = refusal(run());
        assert!(
            stderr.contains(&format!("`{agent}` is not installed")),
            "{stderr}"
        );
        install(home.path(), agent, old, NEVER);
        let stderr = refusal(run());
        let needs = format!("this needs {oldest} or newer");
        assert!(stderr.contains(&needs), "{stderr}");
        assert!(proxy.asked.lock().unwrap().is_empty());
        // One that names no version is started.
        install(home.path(), agent, "built from source", NEVER);
        let out = run();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"started\n");
    }
}

/// The key is not in the environment of the question an agent is asked before
/// the launcher knows it will be started.
#[test]
fn the_version_question_carries_no_key() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "codex", "$EIDOLA_PROXY_KEY", NEVER);
    let script = std::fs::read_to_string(home.path().join("codex")).unwrap();
    let asked = home.path().join("asked");
    std::fs::write(
        home.path().join("codex"),
        script.replace(
            "echo '$EIDOLA_PROXY_KEY'",
            &format!(
                "echo \"key=$EIDOLA_PROXY_KEY home=$CODEX_HOME\" > '{}'",
                asked.display()
            ),
        ),
    )
    .unwrap();
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let out = launch_agent("codex", home.path(), proxy.address)
        .output()
        .unwrap();
    assert!(out.status.success());
    let asked = std::fs::read_to_string(asked).unwrap();
    assert!(asked.starts_with("key= home=/"), "{asked}");
    // Codex writes helper files to its home whatever it is asked.
    assert!(asked.trim_end().ends_with("eidola-launch/codex"), "{asked}");
}

/// The launcher's own folder for `agent`, in the account whose home is `home`.
fn own_folder(home: &Path, agent: &str) -> std::path::PathBuf {
    let data = if cfg!(target_os = "macos") {
        "Library/Application Support"
    } else {
        ".local/share"
    };
    home.join(data).join("eidola-launch").join(agent)
}

/// What a stand-in for Codex prints of how it was started.
const CODEX: &str = r#"printf '%s\n' "$#" "$@"
printf '%s\n' "$CODEX_HOME" "token=$CODEX_ACCESS_TOKEN" "api=$CODEX_API_KEY" "state=$CODEX_SQLITE_HOME"
test "$EIDOLA_PROXY_KEY" = test-only-credential || exit 9
exit 37"#;

/// The arguments and then the other lines a stand-in that is like [`CODEX`]
/// printed.
fn started(out: Output) -> (Vec<String>, Vec<String>) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(37), "{stderr}");
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(!text.contains(KEY), "{text}");
    let mut lines = text.lines().map(str::to_string);
    let count = lines.next().unwrap().parse().unwrap();
    let args = lines.by_ref().take(count).collect();
    (args, lines.collect())
}

#[test]
fn codex_is_configured_by_its_arguments_in_a_home_of_its_own() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "codex", "codex-cli 0.180.0", CODEX);
    let own = home.path().join(".codex");
    std::fs::create_dir(&own).unwrap();
    std::fs::write(own.join("config.toml"), "model = \"theirs\"\n").unwrap();
    std::fs::write(own.join("auth.json"), "{}").unwrap();
    let proxy = proxy(
        "200 OK",
        "",
        r#"{"id":"fixture@mock","context_length":262144,"max_output_tokens":65536}"#,
    );
    let launch = || {
        let mut cmd = launch_agent("codex", home.path(), proxy.address);
        cmd.env("CODEX_HOME", &own)
            .env("CODEX_ACCESS_TOKEN", "theirs")
            .env("CODEX_API_KEY", "theirs")
            .env("CODEX_SQLITE_HOME", &own);
        cmd
    };
    let base_url = format!(
        r#"model_providers.eidola.base_url="http://{}/v1""#,
        proxy.address
    );
    let settings = [
        r#"model="fixture@mock""#,
        r#"model_provider="eidola""#,
        r#"model_providers.eidola.name="Eidola""#,
        &base_url,
        r#"model_providers.eidola.env_key="EIDOLA_PROXY_KEY""#,
        r#"model_providers.eidola.wire_api="responses""#,
        "model_context_window=262144",
        r#"web_search="disabled""#,
        "features.view_image=false",
        "analytics.enabled=false",
        "features.statsig_gates=false",
        "features.plugins=false",
        "check_for_update_on_startup=false",
    ]
    .iter()
    .flat_map(|setting| ["-c", setting])
    .collect::<Vec<_>>();

    let (args, rest) = started(launch().output().unwrap());
    assert_eq!(args, settings);
    let used = Path::new(&rest[0]);
    assert!(used.ends_with("eidola-launch/codex") && used.starts_with(home.path()));
    assert_eq!(rest[1..], ["token=", "api=", "state="]);
    // Private to this account, and empty: no login, and no settings kept.
    let mode = |path: &Path| path.metadata().unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(used), 0o700);
    assert_eq!(mode(used.parent().unwrap()), 0o700);
    assert_eq!(used.read_dir().unwrap().count(), 0);

    // A second launch finds the home there. A prompt is one argument, and
    // never an option or a subcommand.
    let (args, _) = started(launch().args(["--prompt=--yolo now"]).output().unwrap());
    assert_eq!(args[0], "exec");
    assert_eq!(args[1..args.len() - 2], settings);
    assert_eq!(args[args.len() - 2..], ["--", "--yolo now"]);

    assert_eq!(own.read_dir().unwrap().count(), 2);
    assert_eq!(
        std::fs::read_to_string(own.join("config.toml")).unwrap(),
        "model = \"theirs\"\n"
    );
    assert_eq!(
        std::fs::read_to_string(own.join("auth.json")).unwrap(),
        "{}"
    );
}

#[test]
fn codex_is_not_told_a_context_window_the_proxy_does_not_know() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "codex", "codex-cli 0.180.0", CODEX);
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let out = launch_agent("codex", home.path(), proxy.address)
        .output()
        .unwrap();
    let (args, _) = started(out);
    assert!(
        !args.iter().any(|arg| arg.contains("context_window")),
        "{args:?}"
    );
}

/// What a stand-in for pi prints of how it was started.
const PI: &str = r#"printf '%s\n' "$#" "$@"
printf '%s\n' "$EIDOLA_LAUNCH_PI" "offline=$PI_OFFLINE" "dir=$PI_CODING_AGENT_DIR"
test "$EIDOLA_PROXY_KEY" = test-only-credential || exit 9
exit 37"#;

#[test]
fn pi_is_given_its_provider_by_an_extension_and_its_own_conversations() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "pi", "1.12.0", PI);
    let own = home.path().join(".pi");
    std::fs::create_dir(&own).unwrap();
    let known = proxy(
        "200 OK",
        "",
        r#"{"id":"fixture@mock","context_length":262144,"max_output_tokens":65536}"#,
    );
    let launch = |proxy: &Proxy, prompt: &[&str]| {
        let out = launch_agent("pi", home.path(), proxy.address)
            .env("PI_CODING_AGENT_DIR", "theirs")
            .args(prompt)
            .output()
            .unwrap();
        started(out)
    };
    let (args, rest) = launch(&known, &[]);
    let extension = Path::new(&args[1]);
    let folder = extension.parent().unwrap();
    assert!(
        extension.ends_with("eidola-launch/pi/eidola.ts") && extension.starts_with(home.path())
    );
    let options = [
        "--extension",
        &args[1],
        "--session-dir",
        &format!("{}/sessions", folder.display()),
        "--provider",
        "eidola-launch",
        "--model",
        "fixture@mock",
    ];
    assert_eq!(args, options);
    // The user's own settings are used.
    assert_eq!(rest[1..], ["offline=1", "dir=theirs"]);
    let given: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
    let model = |context: u64, output: u64, sent: bool| {
        serde_json::json!([{
            "id": "fixture@mock",
            "name": "fixture@mock",
            "input": ["text"],
            "reasoning": false,
            "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
            "contextWindow": context,
            "maxTokens": output,
            "compat": {
                "supportsMaxOutputTokens": sent,
                "supportsLongCacheRetention": false
            }
        }])
    };
    assert_eq!(
        given,
        serde_json::json!({ "provider": "eidola-launch", "config": {
            "name": "Eidola",
            "baseUrl": format!("http://{}/v1", known.address),
            "apiKey": "$EIDOLA_PROXY_KEY",
            "api": "openai-responses",
            "models": model(262_144, 65_536, true)
        } })
    );

    // The extension is written again if it is not what this launcher gives,
    // is the same for every session, and holds nothing of one.
    let written = std::fs::read_to_string(extension).unwrap();
    assert!(written.contains("registerProvider"));
    for of_a_session in ["fixture", "127.0.0.1", KEY] {
        assert!(!written.contains(of_a_session), "{written}");
    }
    std::fs::write(extension, "an older one").unwrap();
    let unknown = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let (_, rest) = launch(&unknown, &[]);
    let given: serde_json::Value = serde_json::from_str(&rest[0]).unwrap();
    // An assumed limit is not sent with a request.
    assert_eq!(given["config"]["models"], model(128_000, 16_384, false));
    assert_eq!(std::fs::read_to_string(extension).unwrap(), written);
    assert_eq!(folder.read_dir().unwrap().count(), 1);
    assert_eq!(
        folder.metadata().unwrap().permissions().mode() & 0o777,
        0o700
    );

    // A prompt is never an option or the name of a file to attach.
    for (prompt, given) in [
        ("one argument", "one argument"),
        ("--yolo now", "--yolo now"),
        ("@README.md is wrong", " @README.md is wrong"),
    ] {
        let (args, _) = launch(&known, &[&format!("--prompt={prompt}")]);
        assert_eq!(args[..options.len()], options);
        assert_eq!(args[options.len()..], ["--print", "--", given]);
    }
    assert_eq!(own.read_dir().unwrap().count(), 0);
}

#[test]
fn opencode_does_not_fetch_a_list_of_models() {
    let home = tempfile::tempdir().unwrap();
    install(
        home.path(),
        "opencode",
        "opencode v2.5.1",
        r#"echo "$OPENCODE_DISABLE_MODELS_FETCH""#,
    );
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let out = launch(home.path(), proxy.address)
        .env("OPENCODE_DISABLE_MODELS_FETCH", "0")
        .output()
        .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "1\n");
}

#[test]
fn opencode_keeps_launched_conversations_in_a_database_of_the_launchers() {
    let home = tempfile::tempdir().unwrap();
    install(
        home.path(),
        "opencode",
        "opencode v2.5.1",
        r#"echo "$OPENCODE_DB"; echo "${XDG_DATA_HOME-unset}""#,
    );
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    let out = launch(home.path(), proxy.address)
        .env("OPENCODE_DB", "/theirs")
        .output()
        .unwrap();
    let folder = own_folder(home.path(), "opencode");
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!("{}/opencode.db\nunset\n", folder.display())
    );
    let mode = folder.metadata().unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
}

/// What a stand-in for goose prints of how it was started.
const GOOSE: &str = r#"printf '%s\n' "$#" "$@"
for name in GOOSE_PATH_ROOT GOOSE_ADDITIONAL_CONFIG_FILES GOOSE_PROVIDER GOOSE_MODEL GOOSE_SUBAGENT_PROVIDER GOOSE_SUBAGENT_MODEL \
    GOOSE_TOOLSHIM GOOSE_TELEMETRY_OFF GOOSE_CONTEXT_LIMIT GOOSE_MAX_TOKENS \
    OPENAI_HOST OPENAI_BASE_PATH OPENAI_STORE OPENAI_BASE_URL \
    OPENAI_ORGANIZATION OPENAI_PROJECT OPENAI_CUSTOM_HEADERS; do
    eval "echo \"$name=\${$name-unset}\""
done
test "$OPENAI_API_KEY" = test-only-credential || exit 9
exit 37"#;

#[test]
fn goose_is_configured_by_its_environment_in_a_home_of_its_own() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "goose", "1.64.0", GOOSE);
    let launch = |proxy: &Proxy, prompt: &[&str]| {
        let mut cmd = launch_agent("goose", home.path(), proxy.address);
        for name in [
            "GOOSE_PROVIDER",
            "GOOSE_MODEL",
            "GOOSE_SUBAGENT_PROVIDER",
            "GOOSE_SUBAGENT_MODEL",
            "GOOSE_TOOLSHIM",
            "OPENAI_HOST",
            "OPENAI_BASE_PATH",
            "OPENAI_STORE",
            "OPENAI_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_ORGANIZATION",
            "OPENAI_PROJECT",
            "OPENAI_CUSTOM_HEADERS",
        ] {
            cmd.env(name, "theirs");
        }
        started(cmd.args(prompt).output().unwrap())
    };
    let folder = own_folder(home.path(), "goose");
    for (published, context, output) in [
        (
            r#"{"id":"fixture@mock","context_length":262144,"max_output_tokens":65536}"#,
            "262144",
            "65536",
        ),
        (r#"{"id":"fixture@mock"}"#, "unset", "unset"),
    ] {
        let proxy = proxy("200 OK", "", published);
        let (args, rest) = launch(&proxy, &[]);
        assert_eq!(args, ["session"]);
        assert_eq!(
            rest,
            [
                &format!("GOOSE_PATH_ROOT={}", folder.display()),
                &format!(
                    "GOOSE_ADDITIONAL_CONFIG_FILES={}/.config/goose/config.yaml",
                    home.path().display()
                ),
                "GOOSE_PROVIDER=openai",
                "GOOSE_MODEL=fixture@mock",
                "GOOSE_SUBAGENT_PROVIDER=openai",
                "GOOSE_SUBAGENT_MODEL=fixture@mock",
                "GOOSE_TOOLSHIM=false",
                "GOOSE_TELEMETRY_OFF=1",
                &format!("GOOSE_CONTEXT_LIMIT={context}"),
                &format!("GOOSE_MAX_TOKENS={output}"),
                &format!("OPENAI_HOST=http://{}", proxy.address),
                "OPENAI_BASE_PATH=v1/responses",
                "OPENAI_STORE=false",
                "OPENAI_BASE_URL=unset",
                "OPENAI_ORGANIZATION=unset",
                "OPENAI_PROJECT=unset",
                "OPENAI_CUSTOM_HEADERS=unset",
            ]
        );
        let (args, _) = launch(&proxy, &["--prompt=--yolo now"]);
        assert_eq!(args, ["run", "--no-session", "--text=--yolo now"]);
    }
    let mode = std::fs::metadata(&folder).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    // goose makes its settings there itself: an empty home is a fresh one.
    assert_eq!(folder.read_dir().unwrap().count(), 0);
}

/// The settings goose is given are the ones it would use if run by itself.
#[test]
fn goose_reads_the_settings_the_user_has() {
    let home = tempfile::tempdir().unwrap();
    install(home.path(), "goose", "1.64.0", GOOSE);
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    for (own, read) in [
        (
            &[("XDG_CONFIG_HOME", "/theirs")][..],
            "/theirs/goose/config.yaml",
        ),
        (
            &[("XDG_CONFIG_HOME", "/theirs"), ("GOOSE_PATH_ROOT", "/root")],
            "/root/config/config.yaml",
        ),
        (
            &[
                ("XDG_CONFIG_HOME", "/theirs"),
                ("GOOSE_ADDITIONAL_CONFIG_FILES", "/team/a.yaml:/team/b.yaml"),
            ],
            "/team/a.yaml:/team/b.yaml:/theirs/goose/config.yaml",
        ),
    ] {
        let mut cmd = launch_agent("goose", home.path(), proxy.address);
        let (_, rest) = started(cmd.envs(own.iter().copied()).output().unwrap());
        assert_eq!(rest[1], format!("GOOSE_ADDITIONAL_CONFIG_FILES={read}"));
        let folder = own_folder(home.path(), "goose");
        assert_eq!(rest[0], format!("GOOSE_PATH_ROOT={}", folder.display()));
    }
}

/// What a stand-in for Claude Code prints of how it was started: its arguments,
/// then every variable of its environment that is its own.
const CLAUDE: &str = r#"printf '%s\n' "$#" "$@"
/usr/bin/env | /usr/bin/grep -E '^(ANTHROPIC|CLAUDE|ENABLE)_' | /usr/bin/sed 's/=test-only-credential$/=the key/'
exit 37"#;

#[test]
fn claude_code_is_configured_twice_but_for_the_key_in_a_home_of_its_own() {
    let home = tempfile::tempdir().unwrap();
    let own = home.path().join(".claude");
    std::fs::create_dir(&own).unwrap();
    install(home.path(), "claude", "2.1.358 (Claude Code)", CLAUDE);
    let launch = |proxy: &Proxy, prompt: &[&str]| {
        let mut cmd = launch_agent("claude", home.path(), proxy.address);
        for name in [
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_BEDROCK_BASE_URL",
            "ANTHROPIC_CUSTOM_HEADERS",
            "ANTHROPIC_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            "CLAUDE_CODE_EXTRA_BODY",
            "CLAUDE_CODE_OAUTH_REFRESH_TOKEN",
            "CLAUDE_CODE_OAUTH_SCOPES",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "CLAUDE_CODE_USE_ANTHROPIC_AWS",
            "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CODE_USE_FOUNDRY",
            "CLAUDE_CODE_USE_MANTLE",
            "CLAUDE_CODE_USE_VERTEX",
            "CLAUDE_CONFIG_DIR",
        ] {
            cmd.env(name, "theirs");
        }
        started(cmd.args(prompt).output().unwrap())
    };
    let folder = own_folder(home.path(), "claude");
    for (published, limits) in [
        (
            r#"{"id":"fixture@mock","context_length":262144,"max_output_tokens":65536}"#,
            &[
                ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "262144"),
                ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "65536"),
            ][..],
        ),
        (r#"{"id":"fixture@mock"}"#, &[]),
    ] {
        let proxy = proxy("200 OK", "", published);
        let (args, environment) = launch(&proxy, &[]);
        let address = format!("http://{}", proxy.address);
        let mut shared = vec![
            ("ANTHROPIC_BASE_URL", address.as_str()),
            ("ANTHROPIC_DEFAULT_FABLE_MODEL", "fixture@mock"),
            ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "fixture@mock"),
            ("ANTHROPIC_DEFAULT_OPUS_MODEL", "fixture@mock"),
            ("ANTHROPIC_DEFAULT_SONNET_MODEL", "fixture@mock"),
            ("ANTHROPIC_MODEL", "fixture@mock"),
            ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0"),
            ("CLAUDE_CODE_AUTO_MODE_MODEL", "fixture@mock"),
            ("CLAUDE_CODE_DISABLE_AGENT_VIEW", "1"),
            ("CLAUDE_CODE_DISABLE_ARTIFACT", "1"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL", "1"),
            ("CLAUDE_CODE_SUBAGENT_MODEL", "fixture@mock"),
            ("CLAUDE_CODE_SUBAGENT_MODEL_FORCE", "1"),
            ("ENABLE_TOOL_SEARCH", "false"),
        ];
        shared.extend(limits);
        let settings: serde_json::Value = serde_json::from_str(&args[1]).unwrap();
        assert_eq!(
            settings,
            serde_json::json!({
                "env": shared.iter().copied().collect::<std::collections::BTreeMap<_, _>>(),
                "permissions": {
                    "defaultMode": "default",
                    "deny": ["WebFetch", "WebSearch"],
                },
            })
        );
        assert_eq!(args[0], "--settings");
        assert_eq!(args[2..], ["--model", "fixture@mock"]);

        // Only the environment holds the key, and what has Claude Code take
        // the address and the key from nowhere else.
        shared.extend([
            ("ANTHROPIC_AUTH_TOKEN", "the key"),
            ("CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST", "1"),
            ("CLAUDE_CONFIG_DIR", folder.to_str().unwrap()),
        ]);
        let mut expected: Vec<String> = shared.iter().map(|(n, v)| format!("{n}={v}")).collect();
        expected.sort();
        let mut environment = environment;
        environment.sort();
        assert_eq!(environment, expected);

        let (args, _) = launch(&proxy, &["--prompt=--version now"]);
        assert_eq!(
            args[4..],
            ["--print", "--no-session-persistence", "--", "--version now"]
        );
    }
    // Private to this account, and empty: what Claude Code asks at its first
    // start, such as whether a project is trusted, is not answered for the user.
    let mode = folder.metadata().unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);
    assert_eq!(folder.read_dir().unwrap().count(), 0);
    assert_eq!(own.read_dir().unwrap().count(), 0);
}

/// An HTTP proxy the environment names is not given the agent's requests, and
/// the hosts it was already kept from stay so.
#[test]
fn an_agent_reaches_the_proxy_directly() {
    let home = tempfile::tempdir().unwrap();
    let proxy = proxy("200 OK", "", r#"{"id":"fixture@mock"}"#);
    for agent in ["claude", "codex", "goose", "opencode", "pi"] {
        install(
            home.path(),
            agent,
            "9.9.9",
            r#"printf '%s|%s' "$NO_PROXY" "$no_proxy""#,
        );
        for (kept, given) in [
            (None, "127.0.0.1|127.0.0.1"),
            (Some("intranet"), "intranet,127.0.0.1|127.0.0.1"),
            (Some("*"), "*|127.0.0.1"),
        ] {
            let mut cmd = launch_agent(agent, home.path(), proxy.address);
            cmd.env("HTTP_PROXY", "http://127.0.0.1:9");
            if let Some(kept) = kept {
                cmd.env("NO_PROXY", kept);
            }
            let out = cmd.output().unwrap();
            assert_eq!(String::from_utf8(out.stdout).unwrap(), given, "{agent}");
        }
    }
}
