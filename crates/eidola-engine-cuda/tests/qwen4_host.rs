//! The Qwen4 CUDA executor in its exact profile on host memory, every launch the kernels'
//! own bodies compiled for the host, held to the CPU reference executor step for step
//! through the real engine (`qwen4_common::pair`, `qwen4_common::scenarios`): tokens,
//! logits bits, drafts and the drafter's logits bits, state images bytes and encryption,
//! and the memory scan after every step.
//! Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use eidola_engine_cuda::qwen::host::HostDevice;
use eidola_engine_cuda::qwen4::executor::{DecodePath, Qwen4CudaExecutor, StateStrategy};
use qwen4_common::{hybrid, pair, scenarios};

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

/// Drafts accepted in every pattern, and seeded sampled output equal to undrafted
/// decoding at every width, batching and chunking, and across prefix-cache hits, in both
/// profiles.
#[test]
fn coupled_acceptance_matches_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        scenarios::draft_patterns(&|| pair::host_device(lib.clone()));
        scenarios::sampled_drafting_equals_plain(&|| pair::host_device(lib.clone()));
        scenarios::sampled_drafting_across_hits(&|| pair::host_device(lib.clone()));
        scenarios::draft_patterns(&|| pair::host_device_fast(lib.clone()));
        scenarios::sampled_drafting_equals_plain(&|| pair::host_device_fast(lib.clone()));
        scenarios::sampled_drafting_across_hits(&|| pair::host_device_fast(lib.clone()));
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
        qwen4_common::fast::overlap_on_and_off(&|| pair::host_device_fast(lib.clone()));
        qwen4_common::fast::wide_steps(&|| pair::host_device_fast(lib.clone()));
    }
}

/// The chunked spans on the planning host device, over the fixture widened to the
/// chunked forward's DeltaNet widths (`qwen4_common::hybrid`): a request's logits the same
/// bits whatever its batch, budget, chunk, arrival, draft width and overlap.
#[test]
fn span_hybrid_budgets_and_interleavings() {
    if let Some(lib) = qwen4_common::library() {
        hybrid::budgets_and_interleavings(&|| pair::host_device_fast(lib.clone()));
    }
}

/// The chunked spans' recurrence overlap changes no bit, eagerly and with decode steps
/// replayed from graphs (a step with chunked rows never runs on a rung, and the host
/// device refuses a fork while it captures).
#[test]
fn span_hybrid_overlap_on_and_off() {
    if let Some(lib) = qwen4_common::library() {
        hybrid::overlap_on_and_off(&|| pair::host_device_fast(lib.clone()));
        let n = pair::on_path(DecodePath::Replay, || {
            hybrid::overlap_on_and_off(&|| pair::host_device_fast(lib.clone()));
        });
        assert!(n > 0, "no step ran on a rung");
    }
}

/// The chunked spans across a conversation's continuation hit, a misreported span's
/// miss and a branch's hit at a grid point.
#[test]
fn span_hybrid_hits_and_continuations() {
    if let Some(lib) = qwen4_common::library() {
        hybrid::hits_and_continuations(&|| pair::host_device_fast(lib.clone()));
    }
}

/// The chunked spans are refused where the executor cannot keep them: outside the fast
/// profile, with the lagging state strategy, with a block size that does not divide the
/// grid, over DeltaNet widths the chunked forward does not take, and the overlap without
/// them; the executor declares its grid only with them.
#[test]
fn span_hybrid_configurations() {
    let model = pair::fixture_hybrid();
    let fast = || HostDevice::planning_fast(Box::new(|_, _, _, _| {}));
    let ok = hybrid::hybrid_config(&model, &hybrid::Setup::reference());
    let ex = Qwen4CudaExecutor::new(fast(), &model, ok.clone()).expect("the executor");
    assert_eq!(
        eidola_engine::executor::Executor::chunk_grid(&ex),
        Some(hybrid::GRID)
    );
    let plain = eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
        span_hybrid: false,
        ..ok.clone()
    };
    let ex = Qwen4CudaExecutor::new(fast(), &model, plain.clone()).expect("the executor");
    assert_eq!(eidola_engine::executor::Executor::chunk_grid(&ex), None);
    let refused = |dev: HostDevice,
                   m: &eidola_engine_model::qwen4::Qwen4Model,
                   cfg: eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig,
                   want: &str| {
        let e = Qwen4CudaExecutor::new(dev, m, cfg)
            .err()
            .unwrap_or_else(|| panic!("accepted: {want}"));
        assert!(e.to_string().contains(want), "{e}");
    };
    refused(
        HostDevice::new(Box::new(|_, _, _, _| {})),
        &model,
        ok.clone(),
        "fast profile",
    );
    refused(
        fast(),
        &model,
        eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
            strategy: StateStrategy::Lagging,
            ..ok.clone()
        },
        "live state strategy",
    );
    refused(
        fast(),
        &model,
        eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
            block_size: 24,
            ..ok.clone()
        },
        "block size dividing",
    );
    let narrow = pair::fixture_d256();
    refused(
        fast(),
        &narrow,
        eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
            bf16_splits: pair::splits_of(&narrow),
            ..ok.clone()
        },
        "DeltaNet's",
    );
    refused(
        fast(),
        &model,
        eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
            dn_overlap: true,
            ..plain
        },
        "overlap",
    );
    assert!(eidola_engine_cuda::qwen4::executor::chunked_widths(
        model.config()
    ));
    assert!(!eidola_engine_cuda::qwen4::executor::chunked_widths(
        narrow.config()
    ));
}

/// The executor refuses a chunked row it cannot run chunked: one starting off the grid,
/// one writing a state off the grid, one beside a flag per row missing, and one under an
/// executor without the chunked spans; the well-formed steps beside them run.
#[test]
fn span_hybrid_refuses_ill_formed_chunked_rows() {
    use eidola_engine::executor::{
        Executor, SeqEntry, StateRow, StateWrite, StepAux, StepInput, TableUpdate,
    };
    use eidola_engine::sampling::SamplingParams;
    use eidola_engine::spec::NULL_STATE;
    let model = pair::fixture_hybrid();
    let ok = hybrid::hybrid_config(&model, &hybrid::Setup::reference());
    let exec = |cfg: &eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig| {
        Qwen4CudaExecutor::new(
            HostDevice::planning_fast(Box::new(|_, _, _, _| {})),
            &model,
            cfg.clone(),
        )
        .expect("the executor")
    };
    // `n` tokens of slot 0 from `c` over the state in `base`, chunked or not, writing
    // states at `writes` (length, buffer).
    let step = |ex: &Qwen4CudaExecutor<HostDevice>,
                c: u32,
                n: u32,
                chunked: Vec<bool>,
                writes: &[(u32, u32)],
                (base, base_len): (u32, u32)| {
        let bs = ok.block_size;
        let groups = u32::try_from(ex.spec().kv_groups.len()).expect("small");
        StepInput {
            bucket: *ex.spec().buckets.last().expect("a bucket"),
            maintenance: Vec::new(),
            kv_keys: Vec::new(),
            table_updates: (0..groups)
                .flat_map(|group| {
                    (c / bs..(c + n).div_ceil(bs)).map(move |index| TableUpdate {
                        slot: 0,
                        group,
                        index,
                        block: index + 1,
                    })
                })
                .collect(),
            seqs: vec![SeqEntry {
                slot: 0,
                token_start: 0,
                num_tokens: n,
                context_len: c,
                num_drafts: 0,
                sample: true,
                sampling: SamplingParams::greedy(),
            }],
            token_ids: (c + 1..=c + n).collect(),
            positions: (c..c + n).collect(),
            return_logits: false,
            aux: StepAux {
                history_ids: vec![0; ex.spec().token_history as usize],
                state_rows: vec![StateRow { base, base_len }],
                state_writes: writes
                    .iter()
                    .map(|&(len, buffer)| StateWrite {
                        row: 0,
                        buffer,
                        len,
                    })
                    .collect(),
                chunked,
                ..StepAux::default()
            },
        }
    };
    // A step's start, length, chunked flags and state writes (length, buffer).
    type HandStep = (u32, u32, Vec<bool>, Vec<(u32, u32)>);
    // Runs `steps` in order, each over the last state written before it.
    let run = |ex: &mut Qwen4CudaExecutor<HostDevice>, steps: &[HandStep]| {
        let mut base = (NULL_STATE, 0);
        steps
            .iter()
            .map(|(c, n, chunked, writes)| {
                let s = step(ex, *c, *n, chunked.clone(), writes, base);
                if let Some(&(len, buffer)) = writes.last() {
                    base = (buffer, len);
                }
                s
            })
            .collect::<Vec<_>>()
    };
    let refused = |cfg, steps: Vec<HandStep>, want: &str| {
        let mut ex = exec(cfg);
        let inputs = run(&mut ex, &steps);
        let last = inputs.len() - 1;
        for (i, s) in inputs.into_iter().enumerate() {
            if i < last {
                ex.execute(&s).expect("a well-formed step");
                continue;
            }
            let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ex.execute(&s)))
                .err()
                .unwrap_or_else(|| panic!("ran: {want}"));
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|m| (*m).to_string()))
                .unwrap_or_default();
            assert!(msg.contains(want), "{msg}");
        }
    };
    let g = hybrid::GRID;
    // Well formed: a chunk, then a chunked row from the grid writing at a grid point and
    // at its end, then a serial row off the grid.
    let mut ex = exec(&ok);
    let steps = [
        (0, g, vec![true], vec![(g, 1)]),
        (g, g + 8, vec![true], vec![(2 * g, 2), (2 * g + 8, 3)]),
        (2 * g + 8, 3, vec![false], vec![]),
    ];
    for s in run(&mut ex, &steps) {
        ex.execute(&s).expect("a well-formed step");
    }
    refused(
        &ok,
        vec![
            (0, 8, vec![false], vec![(8, 1)]),
            (8, g, vec![true], vec![]),
        ],
        "a chunked row at 8",
    );
    refused(
        &ok,
        vec![(0, g, vec![true], vec![(8, 1), (g, 2)])],
        "state write off the grid",
    );
    refused(
        &ok,
        vec![(0, g, vec![true, true], vec![])],
        "chunked rows marked for some rows",
    );
    let plain = eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
        span_hybrid: false,
        ..ok.clone()
    };
    refused(
        &plain,
        vec![(0, g, vec![true], vec![])],
        "a chunked row without a chunk grid",
    );
}

/// The hybrid executor beside one running the same steps with no row chunked, each
/// step's launches logged on each.
struct Twin {
    hybrid: Qwen4CudaExecutor<HostDevice>,
    serial: Qwen4CudaExecutor<HostDevice>,
    /// Per step: the hybrid launches, the serial ones, whether a row was chunked and one
    /// was not.
    steps: Vec<(Vec<String>, Vec<String>, bool, bool)>,
}

impl eidola_engine::executor::Executor for Twin {
    fn spec(&self) -> &eidola_engine::spec::ModelSpec {
        self.hybrid.spec()
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.hybrid.chunk_grid()
    }

    fn execute(
        &mut self,
        step: &eidola_engine::executor::StepInput,
    ) -> Result<eidola_engine::executor::StepOutput, eidola_engine::executor::ExecutorError> {
        self.hybrid.device().start_log();
        let out = self.hybrid.execute(step)?;
        let h = self.hybrid.device().take_log();
        let mut plain = step.clone();
        plain.aux.chunked.clear();
        self.serial.device().start_log();
        self.serial.execute(&plain)?;
        let s = self.serial.device().take_log();
        assert_eq!(
            self.hybrid.scratch_held(),
            self.serial.scratch_held(),
            "the chunked spans' scratch differs from the serial steps'"
        );
        let chunked = step.aux.chunked.contains(&true);
        let serial = step.aux.chunked.len() > step.aux.chunked.iter().filter(|&&c| c).count();
        self.steps.push((h, s, chunked, serial));
        Ok(out)
    }
}

/// The chunked spans' launch budget, from the launches each step asks of the device beside
/// the same step with no row chunked: per DeltaNet layer at most one launch more (the
/// chunked forward), and with the overlap a fork and a join; every other launch the same,
/// so no copy packs or unpacks the chunked rows (the chunked forward reads the staged
/// rows where `dn_in` leaves them); and the scratch the same.
#[test]
fn span_hybrid_launch_budget() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let model = pair::fixture_hybrid();
    let layers = model
        .config()
        .layers
        .iter()
        .filter(|l| l.kind == eidola_engine_model::qwen4::config::LayerKind::DeltaNet)
        .count();
    for overlap in [false, true] {
        let s = hybrid::Setup {
            overlap,
            budget: 160,
            chunk: 100,
            ..hybrid::Setup::reference()
        };
        let cfg = hybrid::hybrid_config(&model, &s);
        let serial_cfg = eidola_engine_cuda::qwen4::executor::Qwen4CudaExecutorConfig {
            span_hybrid: false,
            dn_overlap: false,
            ..cfg.clone()
        };
        let twin = Twin {
            hybrid: Qwen4CudaExecutor::new(pair::host_device_fast(lib.clone()), &model, cfg)
                .expect("the executor"),
            serial: Qwen4CudaExecutor::new(pair::host_device_fast(lib.clone()), &model, serial_cfg)
                .expect("the executor"),
            steps: Vec::new(),
        };
        let sched = eidola_engine::engine::SchedulerConfig {
            max_batched_tokens: s.budget,
            max_seqs: 8,
            max_prefill_chunk: s.chunk,
            ..pair::sched(s.chunk, false)
        };
        let mut eng = eidola_engine::engine::Engine::new(twin, sched).expect("the engine");
        eng.submit(hybrid::probe()).expect("submit");
        for r in hybrid::others(&mut pair::TestRng(5), 4) {
            eng.submit(r).expect("submit");
        }
        let mut now = 0;
        while eng.unfinished() > 0 {
            eng.step(now).expect("step");
            now += 1;
        }
        let count = |log: &[String], f: &str| {
            log.iter()
                .filter(|l| l.split(' ').next() == Some(f))
                .count()
        };
        let families = |log: &[String]| {
            let mut m = std::collections::BTreeMap::new();
            for l in log {
                *m.entry(l.split(' ').next().unwrap_or("").to_string())
                    .or_insert(0usize) += 1;
            }
            m
        };
        let mut mixed = 0;
        for (i, (h, sl, chunked, serial)) in eng.executor().steps.iter().enumerate() {
            let (mut fh, mut fs) = (families(h), families(sl));
            for f in ["dn_rec", "qwen4_gdn_chunk", "fork", "join"] {
                fh.remove(f);
                fs.remove(f);
            }
            assert_eq!(fh, fs, "step {i}: launches besides the recurrences differ");
            let chunks = count(h, "qwen4_gdn_chunk");
            assert_eq!(
                chunks,
                if *chunked { layers } else { 0 },
                "step {i}: chunked launches"
            );
            assert!(count(h, "dn_rec") <= count(sl, "dn_rec"), "step {i}");
            assert!(
                count(h, "dn_rec") + chunks <= count(sl, "dn_rec") + layers,
                "step {i}: more than a launch a layer more"
            );
            let forks = if overlap && *chunked && *serial {
                layers
            } else {
                0
            };
            assert_eq!(count(h, "fork"), forks, "step {i}: forks");
            assert_eq!(count(h, "join"), forks, "step {i}: joins");
            assert!(
                h.len() <= sl.len() + layers + 2 * forks,
                "step {i}: {} launches beside {}",
                h.len(),
                sl.len()
            );
            if *chunked && *serial && mixed == 0 {
                eprintln!(
                    "overlap {overlap}: a step of chunked and serial rows: {} launches beside \
                     {} with no row chunked ({chunks} chunked forwards, {forks} forks and \
                     joins each, {} DeltaNet layers); {} row copies in each",
                    h.len(),
                    sl.len(),
                    layers,
                    count(h, "copy_rows")
                );
            }
            mixed += usize::from(*chunked && *serial);
        }
        assert!(mixed > 0, "no step had chunked and serial rows");
    }
}

/// The chunked spans of preempted requests run again.
#[test]
fn span_hybrid_preemption() {
    if let Some(lib) = qwen4_common::library() {
        hybrid::preemption(&|| pair::host_device_fast(lib.clone()));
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

/// A context of 1,048,576 positions, in both profiles and on the decode rungs: every row
/// reads its seat's resident tables, every step the reference's, the step tables within
/// the configuration's bound, which does not grow with a page and a KV table a sequence.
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

/// Drafts shed under KV pressure, in both profiles, eagerly and on the decode rungs:
/// every step equals the reference's, and every step without drafts runs on a rung of
/// width 0 when decode steps run on rungs.
#[test]
fn drafts_shed_under_pressure_match_the_reference() {
    if let Some(lib) = qwen4_common::library() {
        let exact = || pair::host_device(lib.clone());
        let fast = || pair::host_device_fast(lib.clone());
        scenarios::drafts_shed_under_pressure(&exact);
        scenarios::drafts_shed_under_pressure(&fast);
        for path in [DecodePath::Direct, DecodePath::Replay] {
            pair::on_path(path, || scenarios::drafts_shed_under_pressure(&exact));
        }
        pair::on_path(DecodePath::Replay, || {
            scenarios::drafts_shed_under_pressure(&fast);
        });
    }
}

/// Each kernel with more than one form takes its form for each row count: the MoE
/// finalize and the residual combine their vector forms at every row count; the
/// indexer's scores 16 lanes a group up to 15 rows and a thread a group from 16 where its
/// keys are aligned. The host device's dispatch, which is the CUDA wrappers'
/// (`qwen4::kernels`), logged and launching nothing.
#[test]
fn forms_follow_their_measured_rows() {
    use eidola_engine_cuda::qwen::host::HostDevice;
    use eidola_engine_cuda::qwen4::abi::{
        IndexScoreParams, MIX_BF16, MixInParams, MoeFinalizeParams,
    };
    use eidola_engine_cuda::qwen4::device::Qwen4Kernels;

    let dev = HostDevice::new(Box::new(|_, _, _, _| {}));
    let entry = |run: &dyn Fn()| {
        dev.start_log();
        run();
        let log = dev.take_log();
        assert_eq!(log.len(), 1, "{log:?}");
        log[0].split(' ').next().expect("a name").to_owned()
    };
    let (hidden, streams) = (2048u32, 4u32);
    let finalize = |rows: u32| MoeFinalizeParams {
        h: 0x1000,
        y: 0x2000,
        row_of: 0x3000,
        weights: 0x4000,
        z: 0x5000,
        gate: 0x6000,
        beta: 0x7000,
        norm: 0x8000,
        hn: 0x9000,
        status: 0xa000,
        rows,
        streams,
        hidden,
        top_k: 8,
        h_stride: streams * hidden,
        y_stride: hidden,
        z_stride: hidden,
        gate_stride: 1,
        beta_stride: streams,
        hn_stride: streams * hidden,
        m_pad: (rows * 8).next_multiple_of(128),
        eps: 1e-6,
    };
    let mix_in = |rows: u32| MixInParams {
        h: 0x1000,
        y: 0x2000,
        beta: 0x3000,
        norm: 0x4000,
        hn: 0x5000,
        rows,
        streams,
        hidden,
        source: MIX_BF16,
        h_stride: streams * hidden,
        y_stride: hidden,
        beta_stride: streams,
        hn_stride: streams * hidden,
        eps: 1e-6,
        ..MixInParams::default()
    };
    let score = |rows: u32, x: u64| IndexScoreParams {
        q: 0x1000,
        x,
        tables: 0x3000,
        positions: 0x4000,
        scores: 0x5000,
        status: 0x6000,
        rows,
        heads: 4,
        dim: 128,
        q_stride: 512,
        table_stride: 2048,
        layer: 0,
        layers: 1,
        block_size: 64,
        group: 4,
        score_stride: 2048,
        root: 128f32.sqrt(),
        budget: 512,
        row_table: 0x7000,
    };
    for rows in [1u32, 4, 16, 64, 256, 1023, 1024, 2048] {
        let p = finalize(rows);
        // SAFETY: the host device launches nothing.
        let name = entry(&|| unsafe { dev.q4_moe_finalize(&p) }.expect("finalize"));
        assert_eq!(name, "qwen4_moe_finalize_vec", "finalize at {rows} rows");
        let p = mix_in(rows);
        // SAFETY: as above.
        let name = entry(&|| unsafe { dev.q4_mix_in(&p) }.expect("mix in"));
        assert_eq!(name, "qwen4_mix_in_vec", "mix in at {rows} rows");
    }
    for (rows, groups) in [
        (1u32, false),
        (4, false),
        (8, false),
        (15, false),
        (16, true),
        (64, true),
        (256, true),
    ] {
        for (x, aligned) in [(0x2000u64, true), (0x2008, false)] {
            let p = score(rows, x);
            // SAFETY: as above.
            let name = entry(&|| unsafe { dev.q4_index_score(&p) }.expect("score"));
            let want = if groups && aligned {
                "qwen4_index_score_groups"
            } else {
                "qwen4_index_score"
            };
            assert_eq!(name, want, "scores at {rows} rows, aligned {aligned}");
        }
    }
}

/// The fast profile fuses the mixer's three launches at one row only, and the router's
/// two at none: a decode step of one request takes `qwen4_mixer_up` and the router's
/// own launch, a step decoding two requests the separate launches of both.
#[test]
fn the_fused_launches_take_one_row() {
    if let Some(lib) = qwen4_common::library() {
        pair::on_path(DecodePath::Eager, || {
            let mut h = pair::Harness::new(
                pair::host_device_fast(lib.clone()),
                &pair::Geometry::plain(3),
                pair::sched(256, false),
            );
            let logged = |h: &mut pair::Harness<eidola_engine_cuda::qwen::host::HostDevice>| {
                h.pair().cuda.device().start_log();
                h.step();
                h.now += 1;
                h.pair().cuda.device().take_log()
            };
            let has =
                |log: &[String], name: &str| log.iter().any(|l| l.split(' ').next() == Some(name));
            let mut rng = pair::TestRng(7);
            let request = |id: u64, rng: &mut pair::TestRng| {
                pair::request(
                    id,
                    rng.tokens(9, pair::VOCAB),
                    eidola_engine::sampling::SamplingParams::greedy(),
                    6,
                    eidola_engine::engine::CacheScope::Private,
                )
            };
            h.submit(request(1, &mut rng));
            logged(&mut h);
            let one = logged(&mut h);
            for name in ["qwen4_mixer_up", "qwen4_route"] {
                assert!(has(&one, name), "one row without {name}: {one:?}");
            }
            assert!(
                !has(&one, "q4_skinny_route"),
                "one row with the fused router: {one:?}"
            );
            h.run();
            h.submit(request(2, &mut rng));
            h.submit(request(3, &mut rng));
            logged(&mut h);
            let two = logged(&mut h);
            for name in ["qwen4_mixer_up", "q4_skinny_route"] {
                assert!(!has(&two, name), "two rows with {name}: {two:?}");
            }
            for name in ["qwen4_mix_act", "qwen4_route"] {
                assert!(has(&two, name), "two rows without {name}: {two:?}");
            }
        });
    }
}

/// What a drafted run of the eager path asks of the device: every launch with its
/// arguments, every request's tokens, the waits, and the uploads that rewrote a table
/// the queue might still read.
struct EagerRun {
    /// Each engine step's launches.
    launches: Vec<Vec<String>>,
    outputs: std::collections::HashMap<u64, Vec<u32>>,
    synchronizes: u64,
    rewrites: u64,
    eager: u64,
}

/// Prompts prefilled in chunks, a prefix hit and drafted decode, on the eager path, each
/// step held to the reference executor's: launching each pass as its table is built
/// (`overlap`) or after every table is built.
fn eager_run(lib: &std::sync::Arc<libloading::Library>, overlap: bool) -> EagerRun {
    use eidola_engine::engine::CacheScope;
    let mut run = None;
    pair::with_overlap(overlap, || {
        let dev = pair::host_device(lib.clone());
        let counters = dev.counters();
        let mut h = pair::Harness::new(dev, &pair::Geometry::plain(3), pair::sched(7, true));
        let mut launches = Vec::new();
        let mut step = |h: &mut pair::Harness<eidola_engine_cuda::qwen::host::HostDevice>| {
            h.pair().cuda.device().start_log();
            h.step();
            h.now += 1;
            launches.push(h.pair().cuda.device().take_log());
        };
        let mut rng = pair::TestRng(91);
        let shared = rng.tokens(17, pair::VOCAB);
        for (id, extra) in [3usize, 8, 13, 18].into_iter().enumerate() {
            let id = u64::try_from(id).expect("a small id");
            let mut prompt = shared.clone();
            prompt.extend(rng.tokens(extra, pair::VOCAB));
            let scope = if id == 0 {
                pair::keyed(1)
            } else {
                CacheScope::Private
            };
            h.submit(pair::request(id, prompt, pair::params(id), 9, scope));
            step(&mut h);
        }
        while h.eng.unfinished() > 0 {
            step(&mut h);
        }
        h.flush();
        let mut turn = shared.clone();
        turn.extend(h.outputs[&0].clone());
        turn.extend(rng.tokens(4, pair::VOCAB));
        h.submit(pair::request(
            9,
            turn,
            eidola_engine::sampling::SamplingParams::greedy(),
            7,
            pair::keyed(1),
        ));
        while h.eng.unfinished() > 0 {
            step(&mut h);
        }
        h.flush();
        let ex = &h.pair().cuda;
        run = Some(EagerRun {
            launches,
            outputs: h.outputs.clone(),
            synchronizes: counters.synchronizes(),
            rewrites: counters.rewrites_before_drain(),
            eager: ex.decode_stats().eager,
        });
    });
    run.expect("the run")
}

/// A step's `log` with every address (a number past 32 bits) named by its first
/// appearance, so that two runs' steps compare equal when their launches read and write
/// the same places of their own allocations (a step allocates before its first launch
/// and frees nothing until it ends).
fn named(log: &[String]) -> Vec<String> {
    let mut names = std::collections::HashMap::new();
    let mut name = |digits: &str| -> String {
        match digits.parse::<u64>() {
            Ok(v) if v > u64::from(u32::MAX) => {
                let n = names.len();
                format!("@{}", names.entry(v).or_insert(n))
            }
            _ => digits.to_string(),
        }
    };
    log.iter()
        .map(|line| {
            let mut out = String::new();
            let mut digits = String::new();
            for c in line.chars() {
                if c.is_ascii_digit() {
                    digits.push(c);
                } else {
                    if !digits.is_empty() {
                        out.push_str(&name(&std::mem::take(&mut digits)));
                    }
                    out.push(c);
                }
            }
            if !digits.is_empty() {
                out.push_str(&name(&digits));
            }
            out
        })
        .collect()
}

/// Launching each eager pass as soon as its table is built asks the device for exactly
/// the launches, with exactly the arguments (its tables at the same addresses), of
/// building every table first, and drains it no more often; no upload rewrites a table
/// before the queue drains; and both equal the reference executor step for step.
#[test]
fn overlapped_steps_launch_what_unoverlapped_steps_do() {
    if let Some(lib) = qwen4_common::library() {
        let on = eager_run(&lib, true);
        let off = eager_run(&lib, false);
        assert!(on.eager > 10, "{} eager steps", on.eager);
        let total: usize = on.launches.iter().map(Vec::len).sum();
        assert!(total > 1000, "{total} launches");
        assert_eq!(on.launches.len(), off.launches.len(), "steps");
        for (n, (a, b)) in on.launches.iter().zip(&off.launches).enumerate() {
            assert_eq!(a.len(), b.len(), "step {n}: launch counts");
            let (a, b) = (named(a), named(b));
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert_eq!(x, y, "step {n}: launch {i}");
            }
        }
        assert_eq!(on.outputs, off.outputs);
        assert_eq!(on.synchronizes, off.synchronizes, "waits");
        assert_eq!(on.rewrites, 0, "a table rewritten before the queue drained");
        assert_eq!(off.rewrites, 0);
    }
}

/// The scenarios rewrite no uploaded table before the queue drains, on the eager path
/// and replaying graphs, a drafted step's tail left running.
#[test]
fn no_table_is_rewritten_before_the_queue_drains() {
    if let Some(lib) = qwen4_common::library() {
        for path in [DecodePath::Eager, DecodePath::Replay] {
            pair::on_path(path, || {
                let counters = std::cell::RefCell::new(Vec::new());
                let make = || {
                    let d = pair::host_device(lib.clone());
                    counters.borrow_mut().push(d.counters());
                    d
                };
                scenarios::hits_and_pressure(&make);
                scenarios::drafts_across_flushes(&make);
                scenarios::past_the_budget(&make);
                for c in counters.borrow().iter() {
                    assert_eq!(c.rewrites_before_drain(), 0, "{path:?}");
                }
            });
        }
    }
}

/// What reads the status word after a drafted step's tail: the next step's read-back,
/// a step that grows the scratch (zeroing the old buffers, the status word's among them)
/// before its own, and the idle scrub.
#[derive(Clone, Copy, Debug)]
enum NextRead {
    Step,
    Growth,
    Scrub,
}

/// A drafted step leaves its tail (the drafter's rewrite of the accepted drafts and the
/// kept streams) running and returns; an error the tail raises is reported by the next
/// read of the status word, and never zeroed before it.
#[test]
fn a_tail_error_is_reported_by_the_next_read() {
    use eidola_engine::engine::CacheScope;
    use eidola_engine::sampling::SamplingParams;
    if let Some(lib) = qwen4_common::library() {
        for next in [NextRead::Step, NextRead::Growth, NextRead::Scrub] {
            let dev = pair::host_device(lib.clone());
            let mut h = pair::Harness::new(dev, &pair::Geometry::plain(3), pair::sched(256, true));
            let mut rng = pair::TestRng(13);
            let max = if matches!(next, NextRead::Scrub) {
                4
            } else {
                40
            };
            h.submit(pair::request(
                1,
                rng.tokens(9, pair::VOCAB),
                SamplingParams::greedy(),
                max,
                CacheScope::Private,
            ));
            let mut steps = 0;
            loop {
                let done = matches!(next, NextRead::Scrub) && h.eng.unfinished() == 0;
                if done || !matches!(next, NextRead::Scrub) && h.pair().cuda.status_unread() {
                    break;
                }
                h.step();
                h.now += 1;
                steps += 1;
                assert!(steps < 40, "{next:?}: no progress");
            }
            assert!(
                h.pair().cuda.status_unread(),
                "{next:?}: no drafted step left its tail running"
            );
            let word = h.pair().cuda.status_word();
            // SAFETY: the host device's status word, a live allocation's first word; the
            // host device has run every call it was asked.
            unsafe { *(word as *mut u32) = 0x40 };
            let err = match next {
                NextRead::Step => h.eng.step(h.now).map(drop),
                NextRead::Growth => {
                    // Twenty more sampled rows: the read-back itself grows.
                    for id in 2..22 {
                        h.submit(pair::request(
                            id,
                            rng.tokens(11, pair::VOCAB),
                            SamplingParams::greedy(),
                            2,
                            CacheScope::Private,
                        ));
                    }
                    h.eng.step(h.now).map(drop)
                }
                NextRead::Scrub => h.eng.flush().map(drop),
            }
            .expect_err("the tail's error unreported");
            assert!(err.to_string().contains("tail"), "{next:?}: {err}");
        }
    }
}

/// The device's idle clock opens an interval only where the executor queues nothing: over
/// the scenarios, eager and replaying graphs, no launch lands inside an open interval;
/// every host stage that queues nothing, and the time between steps, is timed; and the
/// steps equal the reference executor's with the clock on.
#[test]
fn the_idle_clock_times_only_what_queues_nothing() {
    use eidola_engine_cuda::qwen4::host_times::{IDLE_BETWEEN, Stage};
    if let Some(lib) = qwen4_common::library() {
        for path in [DecodePath::Eager, DecodePath::Replay] {
            pair::on_path(path, || {
                pair::with_idle_clock(|| {
                    let counters = std::cell::RefCell::new(Vec::new());
                    let make = || {
                        let d = pair::host_device(lib.clone());
                        counters.borrow_mut().push(d.counters());
                        d
                    };
                    scenarios::hits_and_pressure(&make);
                    scenarios::drafts_across_flushes(&make);
                    let mut timed = [0u64; eidola_engine_cuda::memory::IDLE_KINDS];
                    for c in counters.borrow().iter() {
                        let t = c.idle_times();
                        assert_eq!(t.faults, 0, "{path:?}: a launch inside an idle interval");
                        for (k, n) in t.intervals.iter().enumerate() {
                            timed[k] += n;
                        }
                    }
                    for k in [
                        Stage::Maintain as usize,
                        Stage::Rows as usize,
                        Stage::Build as usize,
                        Stage::Post as usize,
                        IDLE_BETWEEN,
                    ] {
                        assert!(timed[k] > 0, "{path:?}: no interval of kind {k}: {timed:?}");
                    }
                });
            });
        }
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
