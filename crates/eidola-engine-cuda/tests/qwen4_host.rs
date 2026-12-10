//! The Qwen4 CUDA executor in its exact profile on host memory, every launch the kernels'
//! own bodies compiled for the host, held to the CPU reference executor step for step
//! through the real engine (`qwen4_common::pair`, `qwen4_common::scenarios`): tokens,
//! logits bits, drafts and the drafter's logits bits, state images bytes and encryption,
//! and the memory scan after every step.
//! Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen4::executor::{DecodePath, Qwen4CudaExecutor, StateStrategy};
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
        scenarios::drafts_across_scrubs(&|| pair::host_device_fast(lib.clone()));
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
/// the drafts stay on the device, so the only wait is the read-back's; on the eager path
/// and replaying graphs alike. A rung's graph is captured once and replayed by every
/// later step on it.
#[test]
fn steady_decode_steps_do_not_drain_the_device() {
    if let Some(lib) = qwen4_common::library() {
        for path in [DecodePath::Eager, DecodePath::Replay] {
            pair::on_path(path, || {
                let dev = pair::host_device(lib.clone());
                let counters = dev.counters();
                let mut h =
                    pair::Harness::new(dev, &pair::Geometry::plain(3), pair::sched(256, true));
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
                    "{path:?}: a decode step drained the device"
                );
                let ex = &h.pair().cuda;
                if path == DecodePath::Replay {
                    assert!(ex.decode_stats().replay >= 5, "{:?}", ex.decode_stats());
                    assert_eq!(ex.graph_captures(), 1, "the rung captured again");
                }
            });
        }
    }
}

/// Replaying graphs, a request decoding alone, then beside a second request's prefill and
/// decode, then alone again; then 32 requests decoding together on the widest rung and
/// finishing apart, down the narrower rungs; then a request alone again; under both state
/// strategies: no rung is captured twice, the scratch having been grown to every rung's
/// needs when the path was chosen.
#[test]
fn rungs_are_captured_once() {
    if let Some(lib) = qwen4_common::library() {
        for strategy in [StateStrategy::Live, StateStrategy::Lagging] {
            pair::on_path(DecodePath::Replay, || {
                let g = pair::Geometry {
                    strategy,
                    ..pair::Geometry::plain(3)
                };
                let mut h =
                    pair::Harness::new(pair::host_device(lib.clone()), &g, pair::sched(256, true));
                let mut rng = pair::TestRng(11);
                let greedy = eidola_engine::sampling::SamplingParams::greedy;
                let private = || eidola_engine::engine::CacheScope::Private;
                h.submit(pair::request(
                    1,
                    rng.tokens(9, pair::VOCAB),
                    greedy(),
                    48,
                    private(),
                ));
                for _ in 0..4 {
                    h.step();
                    h.now += 1;
                }
                h.submit(pair::request(
                    2,
                    rng.tokens(5, pair::VOCAB),
                    greedy(),
                    8,
                    private(),
                ));
                h.run();
                for id in 0..32u32 {
                    h.submit(pair::request(
                        u64::from(id) + 10,
                        rng.tokens(2, pair::VOCAB),
                        greedy(),
                        6 + id % 5,
                        private(),
                    ));
                }
                h.run();
                h.submit(pair::request(
                    3,
                    rng.tokens(5, pair::VOCAB),
                    greedy(),
                    8,
                    private(),
                ));
                h.run();
                let ex = &h.pair().cuda;
                assert!(ex.decode_stats().replay >= 10, "{:?}", ex.decode_stats());
                assert!(
                    ex.captured_rungs() >= 4,
                    "{strategy:?}: {} rungs ran",
                    ex.captured_rungs()
                );
                assert_eq!(
                    ex.graph_captures(),
                    ex.captured_rungs(),
                    "{strategy:?}: a rung was captured again"
                );
            });
        }
    }
}

/// Uniform decode steps padded to their rungs (padding rows on the pad slot, every list
/// at the rung's reservation, the rung's own table), launched directly and replayed from
/// the graphs the host device captures (its calls, run again with the arguments of the
/// rung's first step): every scenario equals the reference executor's, and no step that
/// fits a rung runs eagerly.
#[test]
fn rung_steps_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        let mk = || pair::host_device(lib.clone());
        for path in [DecodePath::Direct, DecodePath::Replay] {
            let n = pair::on_path(path, || {
                scenarios::chunkings(&mk);
                scenarios::drafts_across_flushes(&mk);
                scenarios::drafts_across_scrubs(&mk);
                scenarios::past_the_budget(&mk);
                scenarios::hits_and_pressure(&mk);
            });
            assert!(n >= 100, "{path:?}: {n} rung steps");
        }
    }
}

/// [`rung_steps_match_the_reference`] on the planning fast device (FA2 over each rung's
/// reservation), replaying; and the fast profile's invariance scenarios replaying.
#[test]
fn fast_rung_steps_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        let mk = || pair::host_device_fast(lib.clone());
        let n = pair::on_path(DecodePath::Replay, || {
            scenarios::chunkings(&mk);
            scenarios::drafts_across_flushes(&mk);
            scenarios::drafts_across_scrubs(&mk);
            scenarios::past_the_budget(&mk);
            scenarios::hits_and_pressure(&mk);
            qwen4_common::fast::batch_chunk_and_width(&mk);
            qwen4_common::fast::hits_and_scrubs(&mk);
        });
        assert!(n >= 500, "{n} rung steps");
    }
}

/// Wide page and KV tables (a long context in small blocks), in both profiles and on the
/// decode rungs: every table within the configuration's bound.
#[test]
fn long_context_tables_stay_within_the_bound() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::long_context(pair::host_device(lib.clone()));
        scenarios::long_context(pair::host_device_fast(lib.clone()));
        let n = pair::on_path(DecodePath::Replay, || {
            scenarios::long_context(pair::host_device_fast(lib.clone()));
        });
        assert!(n >= 1, "{n} rung steps");
    }
}

#[test]
fn drafts_across_full_scrubs_match_a_fresh_executor() {
    if let Some(lib) = qwen4_common::library() {
        for path in [DecodePath::Eager, DecodePath::Direct, DecodePath::Replay] {
            let n = pair::on_path(path, || {
                scenarios::drafts_across_scrubs(&|| pair::host_device(lib.clone()));
            });
            assert_eq!(n, if path == DecodePath::Eager { 0 } else { 3 });
        }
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
