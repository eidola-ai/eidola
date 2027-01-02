//! What the Qwen4 CUDA executor leaves in memory, on host memory with the kernels' own
//! bodies compiled for the host, in both profiles: every allocation it holds, after
//! requests have given back what they held, after a scrub, and when it is dropped.
//! Skipped, saying why, without a C++ compiler.

#[path = "support/leftovers.rs"]
mod leftovers;
mod qwen4_common;

use eidola_engine::executor::Executor;
use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutor;
use qwen4_common::pair::{self, Geometry, TestRng, VOCAB};

type Ex = Qwen4CudaExecutor<HostDevice>;

fn executor(dev: HostDevice) -> Ex {
    let g = Geometry {
        host: 4,
        host_buffers: 4,
        ..Geometry::plain(3)
    };
    let cfg = pair::cuda_config(&g);
    Qwen4CudaExecutor::new(dev, &pair::fixture(), cfg).expect("the executor")
}

/// Nothing a request wrote is left in any allocation once it has given back what it held,
/// nor after a scrub ([`leftovers::nothing_is_left`]).
#[test]
fn nothing_of_a_request_is_left_in_any_allocation() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    for device in [pair::host_device, pair::host_device_fast] {
        let mut rng = TestRng(14);
        let make = || {
            let dev = device(lib.clone());
            let counters = dev.counters();
            (executor(dev), counters)
        };
        leftovers::nothing_is_left(
            &make,
            &|ex: &mut Ex| assert!(ex.clear().expect("the clear")),
            &rng.tokens(6, VOCAB),
            &rng.tokens(5, VOCAB),
        );
    }
}

/// Dropping the executor frees no allocation holding request data: a used executor
/// leaves exactly the allocations a new one does holding anything but zeros.
#[test]
fn dropping_the_executor_frees_only_constants_unzeroed() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    for device in [pair::host_device, pair::host_device_fast] {
        let mut rng = TestRng(15);
        let (prompt, other) = (rng.tokens(6, VOCAB), rng.tokens(5, VOCAB));
        let dirty = |used: bool| {
            let dev = device(lib.clone());
            let counters = dev.counters();
            let mut ex = executor(dev);
            if used {
                leftovers::used(&mut ex, &prompt, &other);
            }
            assert_eq!(counters.dirty_frees(), 0, "freed while it runs");
            drop(ex);
            counters.dirty_frees()
        };
        let constants = dirty(false);
        assert!(constants > 0, "the weights are not zeros");
        assert_eq!(dirty(true), constants);
    }
}
