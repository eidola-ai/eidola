//! The kernels' own bodies compiled for the host, as a library a test loads. The node's
//! tests include this file by path.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

/// The library of `sources` (files of this crate's `oracle/`) over the kernels' `csrc/`,
/// built with `flags` besides the common ones, or `None` (after saying why) without a C++
/// compiler. Built once per test process, always afresh: a file left by an earlier process
/// (a reused process id) could hold other bodies.
pub fn library(sources: &[&str], flags: &[&str]) -> Option<Arc<libloading::Library>> {
    static BUILT: Mutex<BTreeMap<Vec<String>, PathBuf>> = Mutex::new(BTreeMap::new());
    let key: Vec<String> = sources
        .iter()
        .chain(flags)
        .map(|s| (*s).to_owned())
        .collect();
    let mut built = BUILT.lock().unwrap_or_else(|e| e.into_inner());
    let out = match built.get(&key) {
        Some(out) => out.clone(),
        None => {
            let out = build(sources, flags)?;
            built.insert(key, out.clone());
            out
        }
    };
    // SAFETY: a library this test process just built from the crate's own source; it has
    // no initialisers.
    Some(Arc::new(
        unsafe { libloading::Library::new(&out) }.expect("load the kernel bodies"),
    ))
}

fn build(sources: &[&str], flags: &[&str]) -> Option<PathBuf> {
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
    if Command::new(&cxx).arg("--version").output().is_err() {
        eprintln!("SKIPPED {sources:?}: no C++ compiler ({cxx}) for the kernel bodies");
        return None;
    }
    let cuda = Path::new(env!("CARGO_MANIFEST_DIR")).join("../eidola-engine-cuda");
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    // An example has no directory of its own from cargo.
    let to = option_env!("CARGO_TARGET_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
    let out = to.join(format!(
        "libhost_bodies-{}-{nanos}.{}",
        std::process::id(),
        std::env::consts::DLL_EXTENSION
    ));
    let status = Command::new(&cxx)
        // No contraction, as the device build.
        .args(["-std=c++17", "-O2", "-ffp-contract=off"])
        .args(["-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"])
        .args(flags)
        .arg("-I")
        .arg(cuda.join("../eidola-engine-kernels/csrc"))
        .args(sources.iter().map(|s| cuda.join("oracle").join(s)))
        .arg("-o")
        .arg(&out)
        .status()
        .expect("run the C++ compiler");
    assert!(status.success(), "{cxx} failed on {sources:?}");
    Some(out)
}
