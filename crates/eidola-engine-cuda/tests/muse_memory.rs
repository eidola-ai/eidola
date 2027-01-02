//! What the Muse CUDA executor leaves in memory, on host memory with the kernels' own
//! bodies compiled for the host, in both profiles and with graphs captured: every
//! allocation it holds, after requests have given back what they held, after a scrub, and
//! when it is dropped. Skipped, saying why, without a C++ compiler.

#[path = "support/leftovers.rs"]
mod leftovers;
mod muse_exec;

use eidola_engine_cuda::muse::MuseCudaExecutor;
use eidola_engine_cuda::qwen::host::HostDevice;
use muse_exec::pair::{self, TestRng, VOCAB};
use muse_exec::{DIRECT, Path, REPLAY};

type Ex = MuseCudaExecutor<HostDevice>;

fn executor(dev: HostDevice, path: Path) -> Ex {
    let mut cfg = pair::config(64, 64, 15);
    (cfg.host_blocks, cfg.window_host_blocks) = (4, 3);
    pair::executor(dev, cfg, path)
}

const PATHS: [Path; 2] = [DIRECT, REPLAY];

/// Nothing a request wrote is left in any allocation once it has given back what it held,
/// nor after a scrub ([`leftovers::nothing_is_left`]).
#[test]
fn nothing_of_a_request_is_left_in_any_allocation() {
    let Some(lib) = muse_exec::library() else {
        return;
    };
    for device in [muse_exec::exact, muse_exec::planning_fast] {
        for path in PATHS {
            let mut rng = TestRng(14);
            let make = || {
                let dev = device(&lib);
                let counters = dev.counters();
                (executor(dev, path), counters)
            };
            leftovers::nothing_is_left(
                &make,
                &|ex: &mut Ex| ex.scrub_all().expect("the scrub"),
                &rng.tokens(6, VOCAB),
                &rng.tokens(5, VOCAB),
            );
        }
    }
}

/// Dropping the executor frees no allocation holding request data: a used executor
/// leaves exactly the allocations a new one does holding anything but zeros.
#[test]
fn dropping_the_executor_frees_only_constants_unzeroed() {
    let Some(lib) = muse_exec::library() else {
        return;
    };
    for device in [muse_exec::exact, muse_exec::planning_fast] {
        let mut rng = TestRng(15);
        let (prompt, other) = (rng.tokens(6, VOCAB), rng.tokens(5, VOCAB));
        let dirty = |used: bool| {
            let dev = device(&lib);
            let counters = dev.counters();
            let mut ex = executor(dev, DIRECT);
            let built = counters.dirty_frees();
            if used {
                leftovers::used(&mut ex, &prompt, &other);
            }
            assert_eq!(counters.dirty_frees(), built, "freed while it runs");
            drop(ex);
            counters.dirty_frees()
        };
        let constants = dirty(false);
        assert!(constants > 0, "the weights are not zeros");
        assert_eq!(dirty(true), constants);
    }
}

/// On a failed device the scrub still zeroes the host tier, whose memory nothing else
/// zeroes before it is freed, and reports the device's error.
#[test]
fn a_failed_device_still_has_its_host_tier_zeroed() {
    use eidola_engine::executor::Executor;
    let Some(lib) = muse_exec::library() else {
        return;
    };
    let dev = muse_exec::exact(&lib);
    let counters = dev.counters();
    let mut ex = executor(dev, DIRECT);
    let mut rng = TestRng(13);
    leftovers::used(&mut ex, &rng.tokens(6, VOCAB), &rng.tokens(5, VOCAB));
    let groups = (0..).zip(ex.spec().kv_groups.clone());
    assert!(ex.host_block_is_encrypted(0, 2));
    counters.set_failed(true);
    assert!(ex.scrub_all().is_err(), "the device's error is reported");
    counters.set_failed(false);
    assert!(!ex.block_is_zero(0, 11), "the device was not reached");
    for (g, group) in groups {
        assert!((1..group.host_blocks).all(|h| ex.host_block_is_zero(g, h)));
    }
}
