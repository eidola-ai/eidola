//! **A profile's data directory and every file in it are its owner's
//! alone**, whatever the process's umask: the database holds the account
//! secret and the wallet. The directory is made `0700` (and tightened when an
//! existing one is wider), and the database, its log and the lockfile are
//! created owner-only, so a sidecar the engine creates later is behind an
//! owner-only directory even if its own mode came from the umask.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use eidola_app_core::AppCore;

fn mode(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

/// The data directory's mode, and every file in it with its mode.
fn modes(data: &Path) -> (u32, Vec<(String, u32)>) {
    let mut files: Vec<(String, u32)> = std::fs::read_dir(data)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_type().unwrap().is_file())
        .map(|e| {
            (
                e.file_name().to_string_lossy().into_owned(),
                mode(&e.path()),
            )
        })
        .collect();
    files.sort();
    (mode(data), files)
}

fn assert_owner_only(data: &Path, when: &str) {
    let (dir, files) = modes(data);
    assert_eq!(dir, 0o700, "{when}: the data directory is {dir:o}");
    assert!(
        files.iter().any(|(name, _)| name == "eidola.db"),
        "{when}: no database in {files:?}"
    );
    for (name, m) in &files {
        assert_eq!(m & 0o077, 0, "{when}: {name} is {m:o}");
    }
}

/// Open the profile and write the account into it, so the database's log
/// exists beside it.
fn open_and_link(config: &Path, data: &Path) {
    let core = AppCore::new(config.to_path_buf(), data.to_path_buf()).expect("open core");
    core.runtime()
        .block_on(core.set_account_credentials("eidola", "acct-1".into(), "s3cret".into()))
        .ok();
    core.runtime()
        .block_on(core.account_state("eidola"))
        .expect("the account is read back");
}

/// Both cases in one test: the umask is the process's, so no other test in
/// this binary may run beside it.
#[test]
fn a_profile_is_owner_only_under_a_permissive_umask() {
    let _ = rustls::crypto::CryptoProvider::install_default(rustls_rustcrypto::provider());
    // SAFETY: `umask` only swaps the process's file-mode mask.
    let previous = unsafe { libc::umask(0o022) };

    // A fresh profile.
    let fresh = tempfile::tempdir().unwrap();
    let data = fresh.path().join("data");
    open_and_link(fresh.path(), &data);
    assert_owner_only(&data, "a fresh profile");

    // A profile an earlier build left readable to everyone.
    let wide = tempfile::tempdir().unwrap();
    let data = wide.path().join("data");
    open_and_link(wide.path(), &data);
    for entry in std::fs::read_dir(&data).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
    }
    std::fs::set_permissions(&data, std::fs::Permissions::from_mode(0o755)).unwrap();
    open_and_link(wide.path(), &data);
    assert_owner_only(&data, "a profile opened wide");

    unsafe { libc::umask(previous) };
}
