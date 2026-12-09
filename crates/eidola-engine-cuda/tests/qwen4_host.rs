//! The Qwen4 CUDA executor in its exact profile on host memory, every launch the kernels'
//! own bodies compiled for the host, held to the CPU reference executor step for step
//! through the real engine (`qwen4_common::pair`, `qwen4_common::scenarios`): tokens,
//! logits bits, drafts and the drafter's logits bits, state images bytes and encryption,
//! and the memory scan after every step.
//! Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use qwen4_common::{pair, scenarios};

use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutor;

#[test]
fn one_request_matches_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::one_request(pair::host_device(lib));
    }
}

#[test]
fn qwen4_exact_equals_cpu() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::chunkings(&|| pair::host_device(lib.clone()));
    }
}

#[test]
fn prefix_hits_preemption_and_the_host_tier_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::hits_and_pressure(&|| pair::host_device(lib.clone()));
    }
}

#[test]
fn sequences_past_the_indexer_budget_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::past_the_budget(&|| pair::host_device(lib.clone()));
    }
}

#[test]
fn drafts_across_flushes_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::drafts_across_flushes(&|| pair::host_device(lib.clone()));
    }
}

#[test]
fn drafts_across_full_scrubs_match_a_fresh_executor() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::drafts_across_scrubs(&|| pair::host_device(lib.clone()));
    }
}

#[test]
fn odd_indexer_width_is_rejected() {
    let model = pair::odd_indexer_fixture();
    assert_eq!(model.config().indexer.head_dim, 65);
    for k in [0, 3] {
        let dev = HostDevice::new(Box::new(|_, _, _, _| {}));
        let result =
            Qwen4CudaExecutor::new(dev, &model, pair::cuda_config(&pair::Geometry::plain(k)));
        let error = result.err().expect("an odd indexer width must be rejected");
        assert!(error.to_string().contains("indexer head dim must be even"));
    }
}

#[test]
fn zero_block_size_is_rejected() {
    let model = pair::fixture();
    for k in [0, 3] {
        let mut cfg = pair::cuda_config(&pair::Geometry::plain(k));
        cfg.block_size = 0;
        let dev = HostDevice::new(Box::new(|_, _, _, _| {}));
        let result = Qwen4CudaExecutor::new(dev, &model, cfg);
        let error = result.err().expect("zero block size must be rejected");
        assert!(
            error
                .to_string()
                .contains("block size must be a positive multiple")
        );
    }
}
