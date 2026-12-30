//! Whether a device test runs here. Std only: the crate's unit tests and the node's
//! tests include this file by path.
#![allow(dead_code)]

use std::path::PathBuf;

/// Set to `1` where a device test must run (the GPU sessions): a missing device, kernel
/// build output or image architecture then fails the test instead of skipping it.
pub const REQUIRE: &str = "EIDOLA_REQUIRE_DEVICE";

/// The kernel build output device tests load.
pub const KERNELS_DIR: &str = "EIDOLA_ENGINE_KERNELS_DIR";

/// Says why `test` does not run on this machine; panics where [`REQUIRE`] is set.
pub fn skip(test: &str, why: &str) {
    let required = std::env::var_os(REQUIRE).is_some_and(|v| !v.is_empty() && v != "0");
    assert!(!required, "{test}: {why}, and {REQUIRE} is set");
    eprintln!("SKIPPED {test}: {why}");
}

/// Whether there is a device (`available`, `Gpu::available()`); `false` after [`skip`].
pub fn device(test: &str, available: bool) -> bool {
    if !available {
        skip(test, "no CUDA device");
    }
    available
}

/// The kernel build output's directory where there is also a device (`available`);
/// `None` after [`skip`].
pub fn kernels(test: &str, available: bool) -> Option<PathBuf> {
    if !device(test, available) {
        return None;
    }
    let dir = std::env::var_os(KERNELS_DIR).filter(|d| !d.is_empty());
    if dir.is_none() {
        skip(test, &format!("{KERNELS_DIR} is not set"));
    }
    dir.map(PathBuf::from)
}

/// The running test's name, as libtest names its thread (`main` with one test thread).
pub fn this_test() -> String {
    std::thread::current()
        .name()
        .unwrap_or("a device test")
        .to_owned()
}
