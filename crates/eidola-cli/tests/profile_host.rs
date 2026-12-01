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

#[test]
fn resident_owner_controls_binding_and_key_lifetime() {
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_eidola"));
        cmd.env("HOME", home.path())
            .env("XDG_CONFIG_HOME", home.path().join("config"))
            .env("XDG_DATA_HOME", home.path().join("data"));
        cmd
    };
    let output = |args: &[&str]| command().args(args).output().unwrap();
    let success = |out: Output| {
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    let before = output(&["proxy", "status"]);
    assert!(!before.status.success());
    assert!(String::from_utf8_lossy(&before.stderr).contains("eidola serve"));
    assert_eq!(home.path().read_dir().unwrap().count(), 0);
    let mut owner = Owner(
        command()
            .arg("serve")
            .stdout(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !output(&["proxy", "status"]).status.success() {
        assert!(owner.0.try_wait().unwrap().is_none());
        assert!(Instant::now() < deadline, "owner did not become ready");
        std::thread::sleep(Duration::from_millis(30));
    }
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port().to_string();
    success(output(&["proxy", "configure", "--port", &port]));
    assert!(!output(&["proxy", "start"]).status.success());
    assert!(success(output(&["proxy", "status"])).contains("listening: no"));
    drop(occupied);
    assert!(success(output(&["proxy", "start"])).contains(&format!("listening: 127.0.0.1:{port}")));
    let secret = success(output(&["proxy", "key", "create", "test"]));
    let keys = success(output(&["proxy", "key", "list"]));
    assert!(keys.contains("\tactive\ttest"));
    assert!(!keys.contains(secret.trim()));
    success(output(&[
        "proxy",
        "key",
        "revoke",
        keys.split('\t').next().unwrap(),
    ]));
    assert!(success(output(&["proxy", "key", "list"])).contains("\trevoked\ttest"));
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
