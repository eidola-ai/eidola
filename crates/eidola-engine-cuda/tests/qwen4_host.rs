//! The Qwen4 CUDA executor in its exact profile on host memory, every launch the kernels'
//! own bodies compiled for the host, held to the CPU reference executor step for step
//! through the real engine (`qwen4_common::pair`, `qwen4_common::scenarios`): tokens,
//! logits bits, drafts and the drafter's logits bits, state images bytes and encryption,
//! and the memory scan after every step.
//! Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use eidola_engine_cuda::qwen4::executor::DecodePath;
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
/// the drafts stay on the device, so the only wait is the read-back's; on the eager path
/// and replaying graphs alike. A rung's graph is captured once a table width, which
/// grows with the sequence, and replayed by every later step on it at that width.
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
                    assert_eq!(
                        ex.graph_captures(),
                        ex.captured_rungs(),
                        "the rung captured again at a width"
                    );
                    assert!(ex.captured_rungs() >= 2, "one table width");
                }
            });
        }
    }
}

/// The step timers, eager and replaying graphs: a 9-token prompt's step counted in its
/// row bucket and each drafted decode step (a token and three drafts) in its own, every
/// stage once a step, and every step's stages adding up to its time, to the nanosecond.
#[test]
fn host_times_account_for_every_step() {
    if let Some(lib) = qwen4_common::library() {
        for path in [DecodePath::Eager, DecodePath::Replay] {
            pair::on_path(path, || {
                let mut h = pair::Harness::new(
                    pair::host_device(lib.clone()),
                    &pair::Geometry::plain(3),
                    pair::sched(256, true),
                );
                h.submit(pair::request(
                    1,
                    pair::TestRng(5).tokens(9, pair::VOCAB),
                    eidola_engine::sampling::SamplingParams::greedy(),
                    24,
                    eidola_engine::engine::CacheScope::Private,
                ));
                h.run();
                let t = h.pair().cuda.host_times().summary();
                let steps_in = |rows: u32| {
                    t.iter()
                        .find(|x| x.stage == "step" && x.rows.0 <= rows && rows <= x.rows.1)
                        .map_or(0, |x| x.steps)
                };
                assert!(steps_in(9) >= 1, "{path:?}: the prompt's step: {t:?}");
                assert!(steps_in(4) >= 5, "{path:?}: drafted decode steps: {t:?}");
                for bucket in t.iter().filter(|x| x.stage == "step") {
                    let stages: Vec<_> = t
                        .iter()
                        .filter(|x| x.rows == bucket.rows && x.stage != "step")
                        .collect();
                    assert_eq!(stages.len(), 7, "{path:?}: {t:?}");
                    assert!(stages.iter().all(|x| x.steps == bucket.steps), "{t:?}");
                    let sum: u64 = stages.iter().map(|x| x.sum_ns).sum();
                    assert_eq!(
                        sum, bucket.sum_ns,
                        "{path:?}, rows {:?}: the stages against the steps",
                        bucket.rows
                    );
                    let launch = stages.iter().find(|x| x.stage == "launch").expect("launch");
                    assert!(launch.sum_ns > 0, "{path:?}: {t:?}");
                }
            });
        }
    }
}

/// Replaying graphs, a request decoding alone, then beside a second request's prefill and
/// decode, then alone again: no rung is captured twice, the scratch having been grown to
/// every rung's needs when the path was chosen.
#[test]
fn rungs_are_captured_once() {
    if let Some(lib) = qwen4_common::library() {
        pair::on_path(DecodePath::Replay, || {
            let mut h = pair::Harness::new(
                pair::host_device(lib.clone()),
                &pair::Geometry::plain(3),
                pair::sched(256, true),
            );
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
            let ex = &h.pair().cuda;
            assert!(ex.decode_stats().replay >= 10, "{:?}", ex.decode_stats());
            assert!(
                ex.captured_rungs() >= 2,
                "{} rungs ran",
                ex.captured_rungs()
            );
            assert_eq!(
                ex.graph_captures(),
                ex.captured_rungs(),
                "a rung was captured again"
            );
        });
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
            scenarios::past_the_budget(&mk);
            scenarios::hits_and_pressure(&mk);
            qwen4_common::fast::batch_chunk_and_width(&mk);
            qwen4_common::fast::hits_and_scrubs(&mk);
        });
        assert!(n >= 500, "{n} rung steps");
    }
}

/// Sequences of different widths sharing steps, in both profiles, eagerly and on the
/// decode rungs: every row reads its own sequence's tables.
#[test]
fn sequences_of_different_widths_share_a_step() {
    if let Some(lib) = qwen4_common::library() {
        let exact = || pair::host_device(lib.clone());
        let fast = || pair::host_device_fast(lib.clone());
        scenarios::mixed_widths(&exact);
        scenarios::mixed_widths(&fast);
        for path in [DecodePath::Direct, DecodePath::Replay] {
            let n = pair::on_path(path, || scenarios::mixed_widths(&exact));
            assert!(n >= 20, "{path:?}: {n} rung steps");
        }
        let n = pair::on_path(DecodePath::Replay, || scenarios::mixed_widths(&fast));
        assert!(n >= 20, "fast: {n} rung steps");
    }
}

/// Drafting gated by the draft context limit, toggling mid-sequence, in both profiles,
/// eagerly and on the decode rungs (the drafting rungs and those without drafts): every
/// step equals the reference's, and the greedy outputs are the undrafted ones.
#[test]
fn context_gated_drafting_matches_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        let exact = || pair::host_device(lib.clone());
        let fast = || pair::host_device_fast(lib.clone());
        scenarios::context_gated(&exact);
        scenarios::context_gated(&fast);
        for path in [DecodePath::Direct, DecodePath::Replay] {
            let n = pair::on_path(path, || scenarios::context_gated(&exact));
            assert!(n >= 20, "{path:?}: {n} rung steps");
        }
        let n = pair::on_path(DecodePath::Replay, || scenarios::context_gated(&fast));
        assert!(n >= 20, "fast: {n} rung steps");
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
