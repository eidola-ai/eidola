//! The Qwen4 CUDA executor in its exact profile on host memory, every launch the kernels'
//! own bodies compiled for the host, held to the CPU reference executor step for step
//! through the real engine (`qwen4_common::pair`, `qwen4_common::scenarios`): tokens,
//! logits bits, drafts and the drafter's logits bits, state images bytes and encryption,
//! and the memory scan after every step.
//! Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use qwen4_common::{pair, scenarios};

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

/// The fast profile's launches (its dense linears on their GEMM forms, split products
/// read as parts, the router's padded weight, the experts' placement and grouped GEMMs,
/// FA2 over the selections' lists) planned on the host, each fast form computing the
/// exact profile's values: the scenarios equal the reference executor's.
#[test]
fn fast_profile_plans_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::one_request(pair::host_device_fast(lib.clone()));
        scenarios::chunkings(&|| pair::host_device_fast(lib.clone()));
        scenarios::drafts_across_flushes(&|| pair::host_device_fast(lib.clone()));
        scenarios::past_the_budget(&|| pair::host_device_fast(lib.clone()));
        scenarios::hits_and_pressure(&|| pair::host_device_fast(lib.clone()));
    }
}

/// The fast profile's invariance scenarios (`qwen4_common::fast`) on the planning host
/// device, over the fixture widened to the fast attention's head width.
#[test]
fn fast_profile_invariance_on_the_host() {
    if let Some(lib) = qwen4_common::library() {
        qwen4_common::fast::batch_chunk_and_width(&|| pair::host_device_fast(lib.clone()));
        qwen4_common::fast::hits_and_scrubs(&|| pair::host_device_fast(lib.clone()));
        qwen4_common::fast::widened_matches_the_reference(&|| pair::host_device_fast(lib.clone()));
    }
}

/// Steady decode steps never drain the device: every table goes up in stream order and
/// the drafts stay on the device, so the only wait is the read-back's.
#[test]
fn steady_decode_steps_do_not_drain_the_device() {
    if let Some(lib) = qwen4_common::library() {
        let dev = pair::host_device(lib);
        let counters = dev.counters();
        let mut h = pair::Harness::new(dev, &pair::Geometry::plain(3), pair::sched(256, true));
        let prompt = pair::TestRng(5).tokens(9, pair::VOCAB);
        h.submit(pair::request(
            1,
            prompt,
            eidola_engine::sampling::SamplingParams::greedy(),
            40,
            eidola_engine::engine::CacheScope::Private,
        ));
        for _ in 0..3 {
            h.step();
            h.now += 1;
        }
        let before = counters.synchronizes();
        for _ in 0..5 {
            h.step();
            h.now += 1;
        }
        assert_eq!(
            counters.synchronizes(),
            before,
            "a decode step drained the device"
        );
    }
}
