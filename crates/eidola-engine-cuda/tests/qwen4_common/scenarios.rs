//! The Qwen4 executor's scenarios against the CPU reference executor (`pair`), generic
//! over the device: run on the host-compiled kernel bodies (`tests/qwen4_host.rs`) and
//! on a GPU (`tests/qwen4_tiny.rs`). Each panics on the first disagreement, naming the
//! step.
#![allow(dead_code)]

use eidola_engine::engine::CacheScope;
use eidola_engine::sampling::SamplingParams;
use eidola_engine_cpu::qwen4::Qwen4CpuExecutorConfig;
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{Qwen4CudaExecutorConfig, StateStrategy};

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
        if speculative {
            assert!(
                p.accepted[2..].iter().sum::<u64>() > 0,
                "chunk {chunk}: no draft accepted"
            );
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

/// The draft context limit toggling mid-sequence: a short greedy sequence drafts alone,
/// decodes without drafts while a long one and a sampled one decode beside it (their
/// contexts past the limit), and drafts again once they have finished, its uniform steps
/// on the drafting rungs and on the rungs without drafts alike. Every step equals the
/// reference's, and the greedy sequences' outputs are the ones they have without
/// speculation.
pub fn context_gated<D: Qwen4Device>(make: &dyn Fn() -> D) {
    let g = SamplingParams::greedy();
    let mut rng = TestRng(23);
    let short = rng.tokens(3, VOCAB);
    let long = rng.tokens(40, VOCAB);
    let other = rng.tokens(9, VOCAB);
    let mut outputs = Vec::new();
    for speculative in [false, true] {
        let k = if speculative { 3 } else { 0 };
        let mut s = sched(256, speculative);
        s.draft_context_limit = Some(48);
        let mut h = Harness::new(make(), &Geometry::plain(k), s);
        h.submit(request(0, short.clone(), g, 30, CacheScope::Private));
        let mut drafted = Vec::new();
        let mut step = |h: &mut Harness<D>| {
            let before = h.eng.stats();
            h.step();
            h.now += 1;
            let after = h.eng.stats();
            let gated = after.context_gated_steps > before.context_gated_steps;
            let drafts = after.drafted > before.drafted;
            assert!(!(gated && drafts), "a step past the limit drafted");
            if gated || drafts {
                drafted.push(drafts);
            }
        };
        for _ in 0..4 {
            step(&mut h);
        }
        h.submit(request(1, long.clone(), g, 6, CacheScope::Private));
        h.submit(request(2, other.clone(), params(2), 5, CacheScope::Private));
        while h.eng.unfinished() > 0 {
            step(&mut h);
        }
        h.flush();
        if speculative {
            let gated = drafted.iter().position(|d| !d).expect("a gated step");
            assert!(drafted[..gated].iter().any(|d| *d), "{drafted:?}");
            assert!(drafted[gated..].iter().any(|d| *d), "{drafted:?}");
            assert!(h.pair().compared_drafts > 0);
        } else {
            assert!(drafted.is_empty());
        }
        assert_eq!(h.outputs[&2].len(), 5);
        outputs.push((h.outputs[&0].clone(), h.outputs[&1].clone()));
    }
    assert_eq!(outputs[0], outputs[1]);
}

/// A full bucket of drafting requests (32 prompts of eight tokens in one step, every one
/// drafting after it) at a context of 16,384 positions in blocks of four: every row's
/// page and KV tables are wide, and each step's tables stay within the bound the
/// executor's configuration gives (`qwen4::executor::scratch_bound`), which the executor
/// holds every table it uploads to.
pub fn long_context<D: Qwen4Device>(dev: D) {
    let g = Geometry::plain(2);
    let long = 16_384;
    let cpu = Qwen4CpuExecutorConfig {
        max_model_len: long,
        ..cpu_config(&g)
    };
    let cuda = Qwen4CudaExecutorConfig {
        max_model_len: long,
        ..cuda_config(&g)
    };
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
    h.run();
    h.flush();
    for id in 1..=32 {
        assert_eq!(h.outputs[&id].len(), 4, "request {id}");
    }
}
