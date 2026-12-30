//! The Qwen4 executor's scenarios against the CPU reference executor (`pair`), generic
//! over the device: run on the host-compiled kernel bodies (`tests/qwen4_host.rs`) and
//! on a GPU (`tests/qwen4_tiny.rs`). Each panics on the first disagreement, naming the
//! step.
#![allow(dead_code)]

use eidola_engine::engine::CacheScope;
use eidola_engine::executor::{
    Executor, RowAux, RowState, SeqEntry, StateRow, StateWrite, StepInput, TableUpdate,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::NULL_STATE;
use eidola_engine_cpu::qwen4::Qwen4CpuExecutorConfig;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{
    DecodePath, Qwen4CudaExecutor, Qwen4CudaExecutorConfig, StateStrategy, scratch_bound,
};

use super::pair::*;

fn small(x: u64) -> usize {
    usize::try_from(x).expect("small")
}

pub fn one_request<D: Qwen4Device>(dev: D) {
    let mut h = Harness::new(dev, &Geometry::plain(0), sched(256, false));
    let prompt = TestRng(1).tokens(9, VOCAB);
    let out = h.run_one(request(
        1,
        prompt,
        SamplingParams::greedy(),
        6,
        CacheScope::Private,
    ));
    assert_eq!(out.len(), 6);
    assert!(h.pair().compared_logits >= 6);
    // The first rowless step after the request scrubbed what its steps left in the
    // scratch.
    assert!(h.pair().cuda.idle_scrubs() >= 1, "no idle scrub ran");
    assert!(h.pair().cuda.scratch_is_zero(), "the idle scrub left data");
}

/// Mixed requests (private and keyed, every sampling kind) at chunk sizes 1, 3, 4 and
/// whole, without drafts and with three, under both state strategies: every row's
/// tokens, logits and stored states equal to the reference executor's.
pub fn chunkings<D: Qwen4Device>(make: &dyn Fn() -> D) {
    for (strategy, speculative, chunk) in [
        (StateStrategy::Live, false, 256),
        (StateStrategy::Live, false, 3),
        (StateStrategy::Live, true, 256),
        (StateStrategy::Live, true, 4),
        (StateStrategy::Lagging, true, 1),
        (StateStrategy::Lagging, false, 5),
    ] {
        let k = if speculative { 3 } else { 0 };
        let g = Geometry {
            strategy,
            ..Geometry::plain(k)
        };
        let mut h = Harness::new(make(), &g, sched(chunk, speculative));
        let mut rng = TestRng(u64::from(chunk) + 100 * u64::from(speculative));
        for id in 0..4u64 {
            let n = 1 + small(rng.below(14));
            let prompt = rng.tokens(n, VOCAB);
            let max = 2 + u32::try_from(rng.below(8)).expect("small");
            let cache = if id % 2 == 0 {
                CacheScope::Private
            } else {
                keyed(u8::try_from(id).expect("small"))
            };
            h.submit(request(id, prompt, params(id), max, cache));
        }
        h.run();
        h.flush();
        let p = h.pair();
        assert!(p.compared_images > 0, "chunk {chunk}: no state stored");
        // Over the whole vocabulary the fixture's proposals rarely equal their
        // targets' tokens; `draft_patterns` covers acceptance in every pattern.
        if speculative {
            assert!(p.compared_drafts > 0, "chunk {chunk}: nothing drafted");
        }
    }
}

/// Shared prefixes over small pools (hits, preemption, shedding of snapshots), with and
/// without a host tier, then a follow-up turn hitting a snapshot.
pub fn hits_and_pressure<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let _guard = super::memlock_guard();
    for tiered in [false, true] {
        let g = Geometry {
            blocks: 40,
            buffers: 12,
            host: if tiered { 64 } else { 0 },
            host_buffers: if tiered { 8 } else { 0 },
            k: 3,
            strategy: StateStrategy::Live,
        };
        let mut h = Harness::with_configs(make(), cpu_config(&g), cuda_config(&g), sched(5, true));
        let mut rng = TestRng(7);
        let shared = rng.tokens(14, VOCAB);
        for id in 0..8u64 {
            let mut prompt = shared.clone();
            let n = 1 + small(rng.below(9));
            prompt.extend(rng.tokens(n, VOCAB));
            h.submit(request(
                id,
                prompt,
                params(id),
                5,
                keyed(u8::try_from(id % 3).expect("small")),
            ));
            if id % 2 == 1 {
                h.step();
                h.now += 1;
            }
        }
        h.run();
        h.flush();
        let first = h.outputs[&0].clone();
        let mut turn = shared.clone();
        turn.extend(first);
        turn.extend(rng.tokens(3, VOCAB));
        let mark = h.pair().cpu.transfer_log().len();
        h.run_one(request(100, turn, SamplingParams::greedy(), 4, keyed(0)));
        if tiered {
            let state = h.pair().cuda.state_pool_index();
            let log = h.pair().cpu.transfer_log();
            assert!(
                log[..mark].iter().any(|t| t.1 == state && t.4),
                "no snapshot demoted to the host tier"
            );
            assert!(
                log[mark..].iter().any(|t| t.1 == state && !t.4),
                "the follow-up turn promoted no snapshot"
            );
        }
    }
}

/// One executor through several requests, each drafted and flushed (an idle scrub
/// between them), the first a single token, at one draft (one row a pass from the
/// start) and at three: every step's drafts and the drafter's logits equal to the
/// reference executor's, whatever the scratch held before.
pub fn drafts_across_flushes<D: Qwen4Device>(make: &dyn Fn() -> D) {
    for k in [1u32, 3] {
        let mut h = Harness::new(make(), &Geometry::plain(k), sched(256, true));
        let mut rng = TestRng(57 + u64::from(k));
        for id in 0..3u64 {
            let n = if id == 0 { 1 } else { 2 + small(rng.below(6)) };
            h.run_one(request(
                id,
                rng.tokens(n, VOCAB),
                params(id),
                6,
                CacheScope::Private,
            ));
            assert!(
                h.pair().cuda.idle_scrubs() > id,
                "request {id}: no idle scrub"
            );
        }
        assert!(
            h.pair().compared_drafts >= 4 * u64::from(k),
            "{k} drafts: too few drafts compared"
        );
    }
}

/// Full scrubs restore the drafter's constants even when the next pass fits in the
/// existing scratch. Compare its logits, since acceptance can hide a changed draft.
/// Each prefill (its host tokens alone: a drafting row holds one) is followed by a
/// drafted decode step on the thread's path, so captured rungs run again after a scrub
/// as well.
pub fn drafts_across_scrubs<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let dev = make();
    let model = match dev.profile() {
        QwenProfile::Exact => fixture(),
        QwenProfile::Fast => fixture_d256(),
    };
    let cfg = cuda_config_for(&Geometry::plain(3), &model);
    let mut ex = Qwen4CudaExecutor::new(dev, &model, cfg.clone()).expect("the executor");
    on_thread_path(&mut ex);
    for n in [3, 3, 2] {
        let mut fresh =
            Qwen4CudaExecutor::new(make(), &model, cfg.clone()).expect("fresh executor");
        let mut step = StepInput {
            bucket: *ex.spec().buckets.last().expect("a bucket"),
            maintenance: Vec::new(),
            kv_keys: Vec::new(),
            table_updates: (0..2)
                .flat_map(|group| {
                    (0..2).map(move |index| TableUpdate {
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
                context_len: 0,
                num_drafts: 0,
                sample: true,
                sampling: SamplingParams::greedy(),
            }],
            token_ids: (1..=n).collect(),
            positions: (0..n).collect(),
            return_logits: true,
            aux: vec![RowAux {
                history: vec![0; ex.spec().token_history as usize],
                state: Some(RowState {
                    base: StateRow {
                        base: NULL_STATE,
                        base_len: 0,
                    },
                    writes: Vec::new(),
                    chunked: false,
                }),
                chain_start: None,
            }],
        };
        for decode in [false, true] {
            if decode {
                for &token in &step.token_ids {
                    step.aux[0].history.rotate_left(1);
                    *step.aux[0].history.last_mut().expect("token history") = token;
                }
                step.table_updates.clear();
                step.seqs[0].num_tokens = 1;
                step.seqs[0].context_len = n;
                step.seqs[0].num_drafts = 3;
                step.token_ids = vec![n + 1];
                step.positions = vec![n];
                if (n + 1).is_multiple_of(cfg.block_size) {
                    let state = step.aux[0].state.as_mut().expect("a state");
                    state.writes.push(StateWrite {
                        buffer: 1,
                        len: n + 1,
                    });
                }
            }
            let before = rung_steps(&ex);
            let want = fresh.execute(&step).expect("fresh step");
            let got = ex.execute(&step).expect("reused step");
            count_rung_steps(&ex, before);
            assert_eq!(got, want, "the target after a full scrub");
            let want = fresh.take_records();
            let got = ex.take_records();
            if !decode {
                assert!(want.is_empty() && got.is_empty(), "a prefill drafted");
                continue;
            }
            assert_eq!(want.len(), 1);
            assert_eq!(got.len(), want.len());
            assert_eq!(got[0].chain_logits.len(), 3);
            for (a, b) in got[0].chain_logits.iter().zip(&want[0].chain_logits) {
                assert_eq!(
                    a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "the drafter's logits after a full scrub"
                );
            }
            assert_eq!(got[0].drafts, want[0].drafts);
        }
        ex.scrub_all().expect("full scrub");
        assert!(ex.scratch_is_zero());
    }
}

/// Sequences past the indexer's budget (more complete groups than a query selects), so
/// every sparse-attention row reads a strict selection of its groups, with drafts and
/// without, prefilled whole and in chunks.
pub fn past_the_budget<D: Qwen4Device>(make: &dyn Fn() -> D) {
    for (speculative, chunk) in [(false, 256), (true, 16), (true, 7)] {
        let k = if speculative { 3 } else { 0 };
        let mut h = Harness::new(make(), &Geometry::plain(k), sched(chunk, speculative));
        let mut rng = TestRng(31 + u64::from(chunk));
        for id in 0..3u64 {
            let n = 48 + small(rng.below(24));
            let prompt = rng.tokens(n, VOCAB);
            h.submit(request(id, prompt, params(id), 12, CacheScope::Private));
        }
        h.run();
        h.flush();
        assert!(h.pair().compared_logits >= 36);
    }
}

/// Sequences of different widths in one step: a long sequence (past the indexer's
/// budget) decoding while a short one prefills and then decodes beside it, and a third
/// joining both, with drafts and without, prefilled whole and in chunks. Each pass's
/// tables are one a sequence at the widest's width, the short sequence's unmapped past
/// its blocks; every row reads its own sequence's.
pub fn mixed_widths<D: Qwen4Device>(make: &dyn Fn() -> D) {
    for (speculative, chunk) in [(false, 256), (true, 256), (true, 5)] {
        let k = if speculative { 3 } else { 0 };
        let mut h = Harness::new(make(), &Geometry::plain(k), sched(chunk, speculative));
        let mut rng = TestRng(91 + u64::from(chunk) + 7 * u64::from(speculative));
        for (id, n, max) in [(0u64, 64usize, 12u32), (1, 2, 10), (2, 23, 6)] {
            h.submit(request(
                id,
                rng.tokens(n, VOCAB),
                params(id),
                max,
                CacheScope::Private,
            ));
            h.step();
            h.now += 1;
        }
        h.run();
        h.flush();
        for (id, max) in [(0u64, 12usize), (1, 10), (2, 6)] {
            assert_eq!(h.outputs[&id].len(), max, "request {id}");
        }
        assert!(h.pair().compared_logits >= 28);
    }
}

/// A harness over a model whose distributions have few outcomes (the sampleable
/// vocabulary narrowed to `sampleable`), so drafts are accepted in every pattern.
fn narrow<D: Qwen4Device>(dev: D, sampleable: u32, k: u32, chunk: u32) -> Harness<D> {
    let g = Geometry::plain(k);
    let (mut cpu, mut cuda) = (cpu_config(&g), cuda_config(&g));
    cpu.sampleable_vocab_size = sampleable;
    cuda.sampleable_vocab_size = sampleable;
    Harness::with_configs(dev, cpu, cuda, sched(chunk, k > 0))
}

/// Drafts accepted and rejected in every pattern, from none of three to all three, for
/// greedy and sampled rows: every step equal to the reference executor's.
pub fn draft_patterns<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let mut seen = [0u64; 8];
    for sampleable in [2u32, 3] {
        let mut h = narrow(make(), sampleable, 3, 5);
        let mut rng = TestRng(u64::from(sampleable));
        for id in 0..10u64 {
            let n = 2 + small(rng.below(11));
            let prompt = rng.tokens(n, sampleable);
            h.submit(request(
                id,
                prompt,
                params(id),
                24,
                keyed(u8::try_from(id).expect("small")),
            ));
        }
        h.run();
        h.flush();
        for (s, a) in seen.iter_mut().zip(h.pair().accepted) {
            *s += a;
        }
    }
    assert!(
        seen[1..=4].iter().all(|&n| n > 0),
        "drafting rows by tokens produced: {seen:?}"
    );
}

/// Seeded sampled requests produce the tokens undrafted decoding gives, at every draft
/// width, alone or sharing their steps, prefilled in chunks of one or seven: a draft is
/// kept only when it equals the target's ordinary sample at its position. Every step
/// equal to the reference executor's.
pub fn sampled_drafting_equals_plain<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let mut plain = None;
    for width in 0..=3u32 {
        for chunk in [1u32, 7] {
            for batched in [false, true] {
                let mut h = narrow(make(), 3, width, chunk);
                for (id, seed) in [0, 42, u64::MAX].into_iter().enumerate() {
                    let params = SamplingParams::new(1.3, 3, 0.95, 0.05, seed).expect("params");
                    h.submit(request(
                        id as u64,
                        vec![0, 1, 2, 1, 0, 2, 1, 2, 0],
                        params,
                        16,
                        CacheScope::Private,
                    ));
                    if !batched {
                        h.run();
                    }
                }
                h.run();
                h.flush();
                let outputs: Vec<_> = (0..3u64).map(|id| h.outputs[&id].clone()).collect();
                assert_eq!(
                    plain.get_or_insert(outputs.clone()),
                    &outputs,
                    "width {width}, chunk {chunk}, batched {batched}"
                );
                if width > 0 {
                    assert!(
                        h.pair().compared_drafts > 0,
                        "width {width}: nothing drafted"
                    );
                }
            }
        }
    }
}

/// Seeded sampled requests resuming from the prefix cache (a regeneration of the first
/// turn and its continuation, prefilled in chunks of one or seven) produce the tokens
/// undrafted decoding gives at every draft width, every step equal to the reference
/// executor's, its drafts included.
pub fn sampled_drafting_across_hits<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let mut plain = None;
    for width in 0..=3u32 {
        for chunk in [1u32, 7] {
            let mut h = narrow(make(), 3, width, chunk);
            let params = SamplingParams::new(1.3, 3, 0.95, 0.05, 9).expect("params");
            let prompt = vec![0, 1, 2, 1, 0, 2, 1, 2, 0, 1, 1, 2, 0, 2];
            let first = h.run_one(request(1, prompt.clone(), params, 11, keyed(1)));
            let again = h.run_one(request(2, prompt.clone(), params, 11, keyed(1)));
            let mut next = prompt.clone();
            next.extend(&first);
            next.extend([2, 0, 1]);
            let then = h.run_one(request(3, next, params.with_seed(10), 12, keyed(1)));
            assert!(h.cached[&2] > 0 && h.cached[&3] > h.cached[&2]);
            let outputs = vec![first, again, then];
            assert_eq!(
                plain.get_or_insert(outputs.clone()),
                &outputs,
                "width {width}, chunk {chunk}"
            );
            if width > 0 {
                assert!(
                    h.pair().compared_drafts > 0,
                    "width {width}: nothing drafted"
                );
            }
        }
    }
}

/// Drafts shed under KV pressure: four greedy sequences decoding over a pool too small
/// for all of them, so that steps whose drafts do not fit drop every row's to none (and
/// later ones preempt), between steps that draft. A drafting executor's uniform steps
/// without drafts take its rungs of width 0 when decode steps run on rungs, and the
/// drafts after them equal the reference's (the drafter kept its KV current through
/// them). The outputs are the ones the sequences have without speculation.
pub fn drafts_shed_under_pressure<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let mut rng = TestRng(41);
    let prompts: Vec<Vec<u32>> = (0..4).map(|_| rng.tokens(9, VOCAB)).collect();
    let mut outputs = Vec::new();
    for speculative in [false, true] {
        let k = if speculative { 3 } else { 0 };
        let g = Geometry {
            blocks: 22,
            ..Geometry::plain(k)
        };
        let mut h = Harness::new(make(), &g, sched(256, speculative));
        for (id, prompt) in (0u64..).zip(&prompts) {
            h.submit(request(
                id,
                prompt.clone(),
                SamplingParams::greedy(),
                24,
                CacheScope::Private,
            ));
        }
        // Per step: whether it drafted, for the steps that drafted or ran plain.
        let mut drafted = Vec::new();
        while h.eng.unfinished() > 0 {
            let (plain, drafts) = (h.pair().plain_steps, h.eng.stats().drafted);
            h.step();
            h.now += 1;
            if h.pair().plain_steps > plain {
                drafted.push(false);
            } else if h.eng.stats().drafted > drafts {
                drafted.push(true);
            }
        }
        h.flush();
        let p = h.pair();
        assert!(h.eng.stats().preemptions > 0, "no preemption");
        if speculative {
            let shed = drafted
                .iter()
                .position(|d| !d)
                .expect("a step that shed its drafts");
            assert!(drafted[..shed].iter().any(|d| *d), "{drafted:?}");
            assert!(drafted[shed..].iter().any(|d| *d), "{drafted:?}");
            assert!(
                p.plain_steps >= 5,
                "{} steps shed their drafts",
                p.plain_steps
            );
            let rungs = if thread_path() == DecodePath::Eager {
                0
            } else {
                p.plain_steps
            };
            assert_eq!(p.plain_rung_steps, rungs, "steps without drafts on a rung");
        } else {
            assert!(drafted.is_empty());
        }
        outputs.push((0..4).map(|id| h.outputs[&id].clone()).collect::<Vec<_>>());
    }
    assert_eq!(outputs[0], outputs[1]);
}

/// A full bucket of drafting requests (32 prompts of eight tokens in one step, every one
/// drafting after it, and one of 600 beside them) at a context of 1,048,576 positions:
/// each row's tables are its seat's resident ones at that width, which every pass reads
/// in place of tables of its own, every step's equal to the reference's. The step tables
/// a configuration bounds grow with its context only by the drafter's closes' tables (a
/// word a group a pass), not by a page and a KV table a sequence; and each step's within
/// the bound the executor's configuration gives (`qwen4::executor::scratch_bound`),
/// which the executor holds every table it uploads to.
pub fn long_context<D: Qwen4Device>(dev: D) {
    let g = Geometry::plain(2);
    let long = 1 << 20;
    let config = |len: u32| {
        let cpu = Qwen4CpuExecutorConfig {
            max_model_len: len,
            ..cpu_config(&g)
        };
        let cuda = Qwen4CudaExecutorConfig {
            max_model_len: len,
            ..cuda_config(&g)
        };
        (cpu, cuda)
    };
    let bound = |len: u32| {
        let model = fixture();
        scratch_bound(
            model.config(),
            &config(len).1,
            dev.profile(),
            dev.q4_grouped_workspace(),
        )
        .expect("the scratch bound")
    };
    let (short, wide) = (bound(16_384), bound(long));
    let passes = 1 + u64::from(g.k);
    assert!(
        wide.table_ring - short.table_ring <= 2 * 4 * passes * u64::from(long),
        "the step tables grow with the context: {short:?} at 16,384, {wide:?} at {long}"
    );
    let (cpu, cuda) = config(long);
    let mut h = Harness::with_configs(dev, cpu, cuda, sched(256, true));
    let mut rng = TestRng(7);
    for id in 1..=32 {
        let prompt = rng.tokens(8, VOCAB);
        h.submit(request(
            id,
            prompt,
            SamplingParams::greedy(),
            4,
            CacheScope::Private,
        ));
    }
    h.submit(request(
        33,
        rng.tokens(600, VOCAB),
        SamplingParams::greedy(),
        4,
        CacheScope::Private,
    ));
    h.run();
    h.flush();
    for id in 1..=33 {
        assert_eq!(h.outputs[&id].len(), 4, "request {id}");
    }
}
