//! Exercise the process boundary, not just the IPC codec. Use short paths:
//! on Darwin the system temp dir plus `Library/Application Support` can
//! already exceed the kernel's Unix socket address limit.
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Owner(Child);

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn cli(home: &std::path::Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_eidola"));
    cmd.env_remove("EIDOLA_PROFILE_DIR")
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_DATA_HOME", home.join("data"));
    cmd
}

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

impl Owner {
    fn start(command: impl Fn() -> Command) -> Self {
        let mut owner = Owner(
            command()
                .arg("serve")
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !command()
            .args(["proxy", "status"])
            .output()
            .unwrap()
            .status
            .success()
        {
            assert!(owner.0.try_wait().unwrap().is_none());
            assert!(Instant::now() < deadline, "owner did not become ready");
            std::thread::sleep(Duration::from_millis(30));
        }
        owner
    }
}

#[test]
fn development_and_default_profiles_can_run_side_by_side() {
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let root = home.path().join("dev profile");
    let default = || cli(home.path());
    let dev = || {
        let mut cmd = default();
        cmd.env("EIDOLA_PROFILE_DIR", &root);
        cmd
    };

    let _personal = Owner::start(default);
    let status = ["proxy", "status"];
    // A missing owner must not fall through to the running default profile.
    assert!(!dev().args(status).output().unwrap().status.success());
    assert!(!root.exists());

    // Configured by flag, read back by environment. Both the preferences
    // file and the database must come from the selected profile.
    std::fs::create_dir_all(root.join("config")).unwrap();
    std::fs::write(root.join("config/config.toml"), "default_template = 'dev'").unwrap();
    success(
        default()
            .env("EIDOLA_PROFILE_DIR", home.path().join("unused"))
            .arg("--profile-dir")
            .arg(&root)
            .args(["configure", "--base-url", "https://dev.example"])
            .output()
            .unwrap(),
    );
    assert!(!home.path().join("unused").exists());
    let summary = success(dev().output().unwrap());
    assert!(summary.contains(&format!(
        "config path: {:?}",
        root.join("config/config.toml")
    )));
    assert!(summary.contains(&format!("database path: {:?}", root.join("data/eidola.db"))));
    assert!(summary.contains("default_template: dev"), "{summary}");
    assert!(
        summary.contains("base_url: https://dev.example"),
        "{summary}"
    );
    assert!(root.join("data/eidola.db").is_file());

    let _development = Owner::start(dev);
    assert!(root.join("data/eidola.sock").exists());
    // The summary is the owner's to give once there is one, and says the same.
    assert_eq!(success(dev().output().unwrap()), summary);
    assert!(
        !dev().arg("serve").output().unwrap().status.success(),
        "a profile has one owner"
    );
    success(
        default()
            .args(["proxy", "configure", "--port", "24001", "--profile-dir"])
            .arg(&root)
            .output()
            .unwrap(),
    );
    assert!(success(dev().args(status).output().unwrap()).contains("port 24001"));
    assert!(!success(default().args(status).output().unwrap()).contains("port 24001"));
}

/// One profile, administered with and without an owner: what a command writes
/// by itself the owner reads, and the other way round. A turn is not taken
/// without one.
#[test]
fn administration_works_with_and_without_an_owner() {
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let command = || cli(home.path());
    let run = |line: &str| command().args(line.split(' ')).output().unwrap();
    let gateway = "backend add eidola gw --base-url http://127.0.0.1:9";
    let link = "account --backend gw configure --id acct --secret s3cret";
    let export = "account --backend gw export --stdout";

    let refused = run("chat hi");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("converts credits ahead"));
    success(run(gateway));
    success(run(link));
    assert_eq!(success(run("spaces list")), "no active spaces\n");

    let owner = Owner::start(command);
    assert_eq!(success(run(export)), "id: acct\nsecret: s3cret\n");
    let summary = success(command().output().unwrap());
    assert!(summary.contains("backend gw:"), "{summary}");
    let kept = "backend remove gw --keep-account";
    assert!(success(run(kept)).contains("a linked account"));
    // Relative to the caller, not to the owner that writes it.
    success(run("backend restore gw"));
    let work = home.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let mut here = command();
    here.current_dir(&work);
    let args = "account --backend gw export --file kept.toml";
    success(here.args(args.split(' ')).output().unwrap());
    assert!(work.join("kept.toml").is_file());
    success(run(
        "configure --backend gw --base-url https://moved.example",
    ));
    success(run("account --backend gw reset"));
    drop(owner);

    let summary = success(command().output().unwrap());
    assert!(
        summary.contains("base_url: https://moved.example"),
        "{summary}"
    );
    assert!(!run(export).status.success(), "the reset did not last");
}

#[test]
fn the_version_is_printed_without_a_profile() {
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let out = success(cli(home.path()).arg("--version").output().unwrap());
    assert_eq!(out, format!("eidola {}\n", env!("CARGO_PKG_VERSION")));
    assert_eq!(home.path().read_dir().unwrap().count(), 0);
}

#[test]
fn invalid_profile_selection_never_opens_the_default() {
    use std::os::unix::ffi::OsStrExt;
    let home = tempfile::tempdir_in("/tmp").unwrap();
    for invalid in [
        "".as_ref(),
        "relative".as_ref(),
        std::ffi::OsStr::from_bytes(b"/bad\xff"),
    ] {
        let out = cli(home.path())
            .env("EIDOLA_PROFILE_DIR", invalid)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("EIDOLA_PROFILE_DIR"));
    }
    let out = cli(home.path())
        .args(["--profile-dir", "relative"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("absolute path"));
    assert_eq!(home.path().read_dir().unwrap().count(), 0);
}

#[test]
fn resident_owner_controls_binding_and_key_lifetime() {
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let command = || cli(home.path());
    let output = |args: &[&str]| command().args(args).output().unwrap();
    let before = output(&["proxy", "status"]);
    assert!(!before.status.success());
    assert!(String::from_utf8_lossy(&before.stderr).contains("eidola serve"));
    assert_eq!(home.path().read_dir().unwrap().count(), 0);
    let mut owner = Owner::start(command);
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    success(output(&["proxy", "configure", "--port", &port]));
    assert!(!output(&["proxy", "start"]).status.success());
    assert!(success(output(&["proxy", "status"])).contains("listening: no"));
    drop(occupied);
    assert!(success(output(&["proxy", "start"])).contains(&format!("listening: 127.0.0.1:{port}")));
    let secret = success(output(&["proxy", "key", "create", "test"]));
    let keys = success(output(&["proxy", "key", "list"]));
    assert!(keys.contains("\tactive\tflexible\tnamed\ttest"));
    assert!(!keys.contains(secret.trim()));
    let id = keys.split('\t').next().unwrap();
    assert_eq!(
        success(output(&["proxy", "key", "fields", id, "strict"])).trim(),
        "strict"
    );
    assert!(success(output(&["proxy", "key", "list"])).contains("\tactive\tstrict\tnamed\ttest"));
    for mode in ["auto", "named", "auto"] {
        assert_eq!(
            success(output(&["proxy", "key", "cache", id, mode])).trim(),
            mode
        );
        assert!(
            success(output(&["proxy", "key", "list"]))
                .contains(&format!("\tactive\tstrict\t{mode}\ttest"))
        );
    }
    success(output(&["proxy", "key", "revoke", id]));
    assert!(success(output(&["proxy", "key", "list"])).contains("\trevoked\tstrict\tauto\ttest"));
    assert_eq!(
        success(output(&["proxy", "key", "fields", id, "flexible"])).trim(),
        "no active key matched"
    );
    assert_eq!(
        success(output(&["proxy", "key", "cache", id, "named"])).trim(),
        "no active key matched"
    );
    success(output(&["proxy", "stop"]));
    assert!(success(output(&["proxy", "status"])).contains("listening: no"));
    assert!(
        Command::new("kill")
            .args(["-TERM", &owner.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    assert!(owner.0.wait().unwrap().success());
}

/// An OpenAI-compatible upstream whose streamed answers send one delta, say
/// so on `opened`, and finish only once `release` is sent.
fn held_upstream(
    opened: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
) -> u16 {
    use std::io::{BufRead, BufReader, Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let release = std::sync::Arc::new(std::sync::Mutex::new(release));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let (opened, release) = (opened.clone(), release.clone());
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut head = String::new();
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        return;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("content-length")
                    {
                        length = value.trim().parse().unwrap_or(0);
                    }
                    head.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                let mut body = vec![0u8; length];
                let _ = reader.read_exact(&mut body);
                if !head.starts_with("POST /v1/chat/completions") {
                    let models = r#"{"object":"list","data":[{"id":"m","object":"model"}]}"#;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{models}",
                        models.len()
                    );
                    return;
                }
                let event = |payload: &str| {
                    let event = format!("data: {payload}\n\n");
                    format!("{:x}\r\n{event}\r\n", event.len())
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                     Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n{}",
                    event(r#"{"choices":[{"index":0,"delta":{"content":"first"}}]}"#)
                );
                let _ = stream.flush();
                let _ = opened.send(());
                let _ = release.lock().unwrap().recv();
                let _ = write!(
                    stream,
                    "{}{}0\r\n\r\n",
                    event(
                        r#"{"choices":[{"index":0,"delta":{"content":" last"},"finish_reason":"stop"}]}"#
                    ),
                    event("[DONE]")
                );
                let _ = stream.flush();
            });
        }
    });
    port
}

/// A service manager's stop lets a completion already running reach its
/// caller: the owner stops admitting, waits for it, and only then exits.
#[test]
fn a_stop_signal_lets_a_running_completion_finish() {
    use std::io::{Read, Write};

    let home = tempfile::tempdir_in("/tmp").unwrap();
    let command = || cli(home.path());
    let output = |args: &[&str]| command().args(args).output().unwrap();
    let (opened_tx, opened) = std::sync::mpsc::channel();
    let (release, release_rx) = std::sync::mpsc::channel();
    let upstream = held_upstream(opened_tx, release_rx);
    let url = format!("http://127.0.0.1:{upstream}");
    success(output(&[
        "backend", "add", "openai", "acme", "--url", &url, "--models", "m",
    ]));

    let mut owner = Owner::start(command);
    let port = {
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        free.local_addr().unwrap().port().to_string()
    };
    success(output(&["proxy", "configure", "--port", &port]));
    success(output(&["proxy", "start"]));
    success(output(&["proxy", "expose", "acme"]));
    let key = success(output(&["proxy", "key", "create", "t"]));
    let key = key.trim();

    let body = r#"{"model":"m@acme","input":[{"role":"user","content":"hi"}],"stream":true}"#;
    let mut client = std::net::TcpStream::connect(format!("127.0.0.1:{port}")).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    write!(
        client,
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Authorization: Bearer {key}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    opened
        .recv_timeout(Duration::from_secs(20))
        .expect("the completion reached the upstream");
    let mut seen = Vec::new();
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(&seen).contains("first") {
        let n = client.read(&mut buf).expect("read");
        assert!(n > 0, "{}", String::from_utf8_lossy(&seen));
        seen.extend_from_slice(&buf[..n]);
    }

    assert!(
        Command::new("kill")
            .args(["-TERM", &owner.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        owner.0.try_wait().unwrap().is_none(),
        "the owner waits for the running completion"
    );
    let refused = std::net::TcpStream::connect(format!("127.0.0.1:{port}"))
        .and_then(|mut s| {
            s.set_read_timeout(Some(Duration::from_secs(5)))?;
            write!(
                s,
                "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
                 Authorization: Bearer {key}\r\n\r\n"
            )?;
            let mut text = String::new();
            s.read_to_string(&mut text)?;
            Ok(text)
        })
        .map(|text| !text.contains("200 OK"))
        .unwrap_or(true);
    assert!(refused, "nothing new is admitted once the stop has begun");

    release.send(()).unwrap();
    client.read_to_end(&mut seen).expect("read the rest");
    let answer = String::from_utf8_lossy(&seen);
    assert!(
        answer.contains(" last") && answer.contains("event: response.completed"),
        "{answer}"
    );
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = owner.0.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "the owner exits once drained");
        std::thread::sleep(Duration::from_millis(30));
    };
    assert!(status.success());
}
