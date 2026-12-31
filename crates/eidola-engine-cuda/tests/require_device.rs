//! `EIDOLA_REQUIRE_DEVICE` turns a device test's skip into a failure: this binary runs
//! its own [`stand_in`] in a child process with and without the variable.

#[path = "support/device.rs"]
mod device;

use std::process::Command;

/// Which of a device test's needs the child finds missing.
const MISSING: &str = "EIDOLA_TEST_MISSING";

/// A device test on a machine without a device, or without a kernel directory.
#[test]
fn stand_in() {
    match std::env::var(MISSING).as_deref() {
        Ok("device") => assert!(!device::device("stand_in", false)),
        Ok("kernels") => assert!(device::kernels("stand_in", true).is_none()),
        _ => {}
    }
}

#[test]
fn a_required_device_test_fails_where_it_would_skip() {
    for missing in ["device", "kernels"] {
        for (required, passes) in [(None, true), (Some("0"), true), (Some("1"), false)] {
            let mut child = Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "stand_in", "--nocapture"])
                .env(MISSING, missing)
                .env_remove(device::KERNELS_DIR)
                .env_remove(device::REQUIRE);
            if let Some(v) = required {
                child.env(device::REQUIRE, v);
            }
            let out = child.output().expect("run the stand-in");
            let said = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.success(),
                passes,
                "{missing} {required:?}: {said}"
            );
            assert!(said.contains(if passes {
                "SKIPPED stand_in"
            } else {
                device::REQUIRE
            }));
        }
    }
}
