//! What the Qwen3.8 CUDA executor leaves in memory, on host memory with the kernels' own
//! bodies compiled for the host: steps handed to the executor directly, and the host
//! device's counters of what its allocations held when they were freed. Skipped, saying
//! why, without a C++ compiler.

mod qwen_common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use eidola_engine::executor::{Executor, Maintenance, StepAux, StepInput};
use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen::{CudaGraphs, QwenCudaExecutor};
use qwen_common::pair::{Geometry, cuda_config, fixture};

type Ex = QwenCudaExecutor<HostDevice>;

/// An executor of `k` drafts, with a host tier of `host` blocks and buffers.
fn executor(dev: HostDevice, k: u32, host: u32) -> Ex {
    let g = Geometry {
        host,
        host_buffers: host,
        graphs: CudaGraphs::Off,
        ..Geometry::plain(k)
    };
    QwenCudaExecutor::new(dev, &fixture(), cuda_config(&g)).expect("the executor")
}

/// A step of maintenance alone.
fn rowless(ex: &Ex, maintenance: Vec<Maintenance>) -> StepInput {
    StepInput {
        bucket: ex.spec().buckets[0],
        maintenance,
        kv_keys: Vec::new(),
        table_updates: Vec::new(),
        seqs: Vec::new(),
        token_ids: Vec::new(),
        positions: Vec::new(),
        return_logits: false,
        aux: StepAux::default(),
    }
}

/// A host block outside the tier (the null block among them) is refused before any
/// address is formed from it, for the KV groups and the state pool alike; so is any host
/// block of an executor without a host tier.
#[test]
fn host_blocks_outside_the_tier_are_refused() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let refused = |host_blocks: u32, group_of: &dyn Fn(&Ex) -> u32, host: u32| {
        let mut ex = executor(qwen_common::host_device(lib.clone()), 0, host_blocks);
        let group = group_of(&ex);
        let step = rowless(&ex, vec![Maintenance::ZeroHost { group, host }]);
        let panic = catch_unwind(AssertUnwindSafe(|| ex.execute(&step)))
            .expect_err("a host block outside the tier is a panic");
        let text = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default();
        assert!(
            text.contains("host tier"),
            "host block {host} of {host_blocks}: {text}"
        );
    };
    for host in [0, 4, 5, u32::MAX] {
        refused(4, &|_| 0, host);
        refused(4, &Ex::state_pool_index, host);
    }
    refused(0, &|_| 0, 1);
    refused(0, &Ex::state_pool_index, 1);
}
