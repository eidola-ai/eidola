//! The `serve` binary as CI runs it: started with the mirror's S3 variables
//! present but empty (a job without the write credentials), stopped with
//! SIGTERM, its record then checked.

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use eidola_input_mirror::Mode;
use eidola_input_mirror::record::{Event, Summary, check};

const BIN: &str = env!("CARGO_BIN_EXE_eidola-input-mirror");

const EMPTY_S3: [(&str, &str); 5] = [
    ("MIRROR_S3_ENDPOINT", ""),
    ("MIRROR_S3_BUCKET", ""),
    ("MIRROR_S3_REGION", ""),
    ("MIRROR_S3_ACCESS_KEY_ID", ""),
    ("MIRROR_S3_SECRET_ACCESS_KEY", ""),
];

fn serve(mode: &str, dir: &Path, env: &[(&str, &str)]) -> Child {
    Command::new(BIN)
        .args(["serve", "--mode", mode, "--port", "0", "--record"])
        .arg(dir.join("record.jsonl"))
        .arg("--work-dir")
        .arg(dir.join("work"))
        .envs(env.iter().copied())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

fn events(dir: &Path) -> Vec<Event> {
    std::fs::read_to_string(dir.join("record.jsonl"))
        .unwrap_or_default()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Waits for the proxy to record its start, then stops it as CI does.
fn start_and_stop(mut child: Child, dir: &Path) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while events(dir).is_empty() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "the proxy exited before starting"
        );
        assert!(Instant::now() < deadline, "the proxy did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    let status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    assert!(child.wait().unwrap().success());
}

#[test]
fn empty_credentials_start_read_through_and_stop_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    start_and_stop(serve("read-write", dir.path(), &EMPTY_S3), dir.path());
    assert_eq!(
        events(dir.path()),
        vec![
            Event::Started {
                mode: Mode::ReadThrough,
                requested: Mode::ReadWrite
            },
            Event::Stopped
        ]
    );
    check(&dir.path().join("record.jsonl"), false).unwrap();
}

#[test]
fn empty_credentials_start_mirror_only() {
    let dir = tempfile::tempdir().unwrap();
    start_and_stop(serve("mirror-only", dir.path(), &EMPTY_S3), dir.path());
    let summary: Summary = check(&dir.path().join("record.jsonl"), false).unwrap();
    assert_eq!(summary.mode, Some(Mode::MirrorOnly));
    assert!(summary.stopped);
}

#[test]
fn a_killed_proxy_fails_the_check() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = serve("mirror-only", dir.path(), &EMPTY_S3);
    let deadline = Instant::now() + Duration::from_secs(30);
    while events(dir.path()).is_empty() {
        assert!(Instant::now() < deadline, "the proxy did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    child.kill().unwrap();
    child.wait().unwrap();
    let error = check(&dir.path().join("record.jsonl"), false).unwrap_err();
    assert!(error.to_string().contains("no clean shutdown"), "{error}");
}

#[test]
fn a_malformed_endpoint_with_credentials_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = serve(
        "read-write",
        dir.path(),
        &[
            ("MIRROR_S3_ENDPOINT", "not a url"),
            ("MIRROR_S3_BUCKET", "inputs"),
            ("MIRROR_S3_ACCESS_KEY_ID", "key"),
            ("MIRROR_S3_SECRET_ACCESS_KEY", "secret"),
        ],
    );
    assert!(!child.wait().unwrap().success());
}

#[test]
fn a_work_dir_is_removed_only_if_the_proxy_created_it() {
    let dir = tempfile::tempdir().unwrap();
    start_and_stop(serve("read-through", dir.path(), &EMPTY_S3), dir.path());
    assert!(!dir.path().join("work").exists());

    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("work")).unwrap();
    std::fs::write(dir.path().join("work/keep"), b"not the proxy's").unwrap();
    start_and_stop(serve("read-through", dir.path(), &EMPTY_S3), dir.path());
    assert_eq!(
        std::fs::read(dir.path().join("work/keep")).unwrap(),
        b"not the proxy's"
    );
}

#[test]
fn a_work_dir_other_users_can_write_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    std::fs::set_permissions(&work, std::fs::Permissions::from_mode(0o777)).unwrap();
    let mut child = serve("read-through", dir.path(), &EMPTY_S3);
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("the proxy started in a work directory others can write");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(!status.success());
    assert!(events(dir.path()).is_empty());
}
