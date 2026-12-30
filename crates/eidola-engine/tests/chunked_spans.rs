//! An executor with a chunk grid through the scheduler, KV manager and prefix cache, over
//! the mock's chunked recurrence ([`eidola_engine::span`]).
//!
//! The mock's chunked state differs from its serial fold, and a partial chunk's from the
//! whole chunk's, so a position run with the wrong method, a chunked span cut off its
//! grid, or a hit resuming from a state another map computed changes the outputs, which
//! must equal the method-aware reference whatever the budget, interleaving, hit or
//! preemption.

#![allow(clippy::single_range_in_vec_init)] // span lists of one span

mod common;

use std::ops::Range;

use common::*;
use eidola_engine::engine::{
    CacheScope, ConfigError, Engine, FinishReason, Request, SchedulerConfig, SubmitError,
};
use eidola_engine::mock::{
    Geometry, MockConfig, MockExecutor, qwen4_like_spec, reference_generate,
    reference_generate_with,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::span::MethodMap;
use eidola_engine::spec::ModelSpec;

const VOCAB: u32 = 32;

/// vocab 32, block `bs`, `blocks` per KV group, `buffers` state buffers, 32 slots, k = 3.
fn qspec(bs: u32, blocks: u32, buffers: u32) -> ModelSpec {
    qwen4_like_spec(
        Geometry::default()
            .vocab(VOCAB)
            .block_size(bs)
            .num_blocks(blocks)
            .slots(32)
            .drafts(3),
        buffers,
    )
}

fn sched_with(budget: u32, chunk: u32, speculative: bool) -> SchedulerConfig {
    let mut s = sched(speculative);
    s.max_batched_tokens = budget;
    s.max_prefill_chunk = chunk;
    s
}

fn keyed(n: u8) -> CacheScope {
    CacheScope::Keyed(salt(n))
}

fn spanned(mut req: Request, spans: &[Range<u32>]) -> Request {
    req.generated_spans = spans.to_vec();
    req
}

/// What the engine must produce for `prompt` with `spans` under grid `g`.
fn expected(
    h: &Harness,
    g: u32,
    prompt: &[u32],
    spans: &[Range<u32>],
    p: &SamplingParams,
    max: u32,
) -> Vec<u32> {
    let map = MethodMap::new(g, h.spec.block_size, prompt.len() as u32, spans);
    reference_generate_with(&h.spec, &h.cfg, prompt, p, max, &h.eos, Some(&map))
}

/// Up to three random disjoint spans within `len`.
fn random_spans(rng: &mut TestRng, len: u32) -> Vec<Range<u32>> {
    let mut cuts: Vec<u32> = (0..2 * rng.below(4))
        .map(|_| rng.below(u64::from(len) + 1) as u32)
        .collect();
    cuts.sort_unstable();
    cuts.dedup();
    cuts.chunks_exact(2)
        .map(|c| c[0]..c[1])
        .filter(|r| !r.is_empty())
        .collect()
}

/// Every chunked row a step ran starts on the grid and drafts nothing; some ran.
fn check_rows(h: &Harness, g: u32) {
    let ex = h.eng.executor();
    assert!(
        ex.chunked_used().iter().flatten().any(|&c| c),
        "no row ran chunked"
    );
    for (rows, chunked) in ex.rows_used().iter().zip(ex.chunked_used()) {
        assert_eq!(rows.len(), chunked.len(), "a method per row");
        for (e, &c) in rows.iter().zip(chunked) {
            if c {
                assert!(
                    e.context_len.is_multiple_of(g),
                    "a chunked row off the grid: {e:?}"
                );
                assert_eq!(e.num_drafts, 0, "a chunked row drafts");
            }
        }
    }
}

#[test]
fn the_reference_tells_the_methods_apart() {
    let spec = qspec(4, 64, 16);
    let cfg = MockConfig::default();
    let mut rng = TestRng(7);
    let prompt = rng.tokens(70, VOCAB);
    let p = SamplingParams::greedy();
    let serial = reference_generate(&spec, &cfg, &prompt, &p, 12, &[]);
    let map = MethodMap::new(16, 4, 70, &[]);
    let chunked = reference_generate_with(&spec, &cfg, &prompt, &p, 12, &[], Some(&map));
    assert_ne!(serial, chunked);
    // A different cut of the same span is a different state too.
    let other = MethodMap::new(32, 4, 70, &[]);
    let wide = reference_generate_with(&spec, &cfg, &prompt, &p, 12, &[], Some(&other));
    assert_ne!(chunked, wide);
}

#[test]
fn requests_match_the_reference_under_every_budget_and_interleaving() {
    const G: u32 = 16;
    for speculative in [false, true] {
        for (budget, chunk) in [
            (16, 16),
            (17, 16),
            (20, 23),
            (31, 40),
            (48, 16),
            (100, 33),
            (256, 256),
        ] {
            let mut h = Harness::with_grid(
                qspec(4, 512, 192),
                sched_with(budget, chunk, speculative),
                MockConfig::default(),
                G,
            );
            let mut rng = TestRng(u64::from(budget * 1000 + chunk));
            let mut cases = Vec::new();
            for id in 0..10u64 {
                let prompt = rng.var_tokens(1, 90, VOCAB);
                let spans = random_spans(&mut rng, prompt.len() as u32);
                let p = SamplingParams::greedy();
                let max = 1 + rng.below(20) as u32;
                let cache = if id % 2 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8)
                };
                cases.push((id, prompt.clone(), spans.clone(), p, max));
                h.submit(spanned(request(id, prompt, p, max, cache), &spans));
            }
            h.run();
            h.flush();
            for (id, prompt, spans, p, max) in cases {
                assert_eq!(
                    h.outputs[&id],
                    expected(&h, G, &prompt, &spans, &p, max),
                    "budget {budget} chunk {chunk} speculative {speculative} request {id}"
                );
            }
            check_rows(&h, G);
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

#[test]
fn sampled_requests_match_the_reference_alone_and_beside_others() {
    const G: u32 = 16;
    let p = SamplingParams::new(0.8, 8, 0.9, 0.05, 99).unwrap();
    let mut rng = TestRng(3);
    let prompt = rng.tokens(75, VOCAB);
    let spans = vec![20..30];
    let mut alone = Harness::with_grid(
        qspec(4, 512, 128),
        sched_with(64, 64, false),
        MockConfig::default(),
        G,
    );
    alone.submit(spanned(
        request(1, prompt.clone(), p, 25, CacheScope::Private),
        &spans,
    ));
    alone.run();
    let mut crowd = Harness::with_grid(
        qspec(4, 512, 128),
        sched_with(40, 32, false),
        MockConfig::default(),
        G,
    );
    for id in 2..8 {
        crowd.submit(request(
            id,
            rng.var_tokens(5, 60, VOCAB),
            p,
            10,
            CacheScope::Private,
        ));
    }
    crowd.submit(spanned(
        request(1, prompt.clone(), p, 25, CacheScope::Private),
        &spans,
    ));
    crowd.run();
    assert_eq!(alone.outputs[&1], crowd.outputs[&1]);
    assert_eq!(
        alone.outputs[&1],
        expected(&alone, G, &prompt, &spans, &p, 25)
    );
}

/// Workload C's conversations: each turn's prompt is the last one, its answer (reported as
/// a generated span) and a new user turn. Every turn after the first resumes from the
/// continuation point its previous turn left, as it does without a grid.
#[test]
fn conversation_turns_hit_at_their_continuation_points() {
    const BS: u32 = 16;
    const G: u32 = 64;
    for (seed, grid) in [(1, Some(G)), (2, Some(G)), (3, Some(G)), (1, None)] {
        let s = sched_with(512, 512, true);
        let mut h = match grid {
            Some(g) => Harness::with_grid(qspec(BS, 2048, 256), s, MockConfig::default(), g),
            None => Harness::new(qspec(BS, 2048, 256), s, MockConfig::default()),
        };
        let mut rng = TestRng(seed);
        for conv in 0..4u64 {
            let key = keyed(10 + conv as u8);
            let CacheScope::Keyed(lineage) = key else {
                unreachable!()
            };
            let mut prompt = rng.var_tokens(40, 200, VOCAB);
            let mut spans: Vec<Range<u32>> = Vec::new();
            for turn in 0..7u64 {
                let id = conv * 100 + turn;
                let max = 1 + rng.below(120) as u32;
                let p = SamplingParams::greedy();
                h.submit(spanned(
                    request(
                        id,
                        prompt.clone(),
                        p,
                        max,
                        CacheScope::Keyed(lineage.clone()),
                    ),
                    &spans,
                ));
                h.run();
                let out = h.outputs[&id].clone();
                let want = match grid {
                    Some(g) => expected(&h, g, &prompt, &spans, &p, max),
                    None => h.expected(&prompt, &p, max, &[]),
                };
                assert_eq!(out, want, "seed {seed} conversation {conv} turn {turn}");
                if turn > 0 {
                    assert_eq!(
                        h.cached[&id],
                        h.cached[&(id + 1000)],
                        "seed {seed} conversation {conv} turn {turn}: hit off its continuation point"
                    );
                }
                // The next turn's continuation point: the last boundary this turn computed.
                let computed = (prompt.len() + out.len()) as u32 - 1;
                h.cached.insert(id + 1 + 1000, computed / BS * BS);
                let start = prompt.len() as u32;
                prompt.extend(&out);
                spans.push(start..prompt.len() as u32);
                prompt.extend(rng.var_tokens(1, 120, VOCAB));
            }
        }
        h.flush();
    }
}

/// A continuation that does not report its answer as generated computes it chunked, so it
/// misses at its continuation point and resumes from an earlier legal snapshot: only a
/// miss, with the right outputs.
#[test]
fn a_misreported_span_costs_only_a_miss() {
    const BS: u32 = 16;
    const G: u32 = 64;
    let mut rng = TestRng(11);
    let mut misses = 0;
    for case in 0..12u64 {
        let mut h = Harness::with_grid(
            qspec(BS, 1024, 128),
            sched_with(256, 256, false),
            MockConfig::default(),
            G,
        );
        let prompt = rng.var_tokens(70, 300, VOCAB);
        let p = SamplingParams::greedy();
        h.submit(request(
            1,
            prompt.clone(),
            p,
            70 + rng.below(60) as u32,
            keyed(1),
        ));
        h.run();
        let mut next = prompt.clone();
        next.extend(&h.outputs[&1]);
        let honest = vec![prompt.len() as u32..next.len() as u32];
        next.extend(rng.var_tokens(5, 50, VOCAB));
        let report = match case % 3 {
            0 => Vec::new(),
            1 => vec![0..prompt.len() as u32 / 2],
            _ => vec![honest[0].start + 3..honest[0].end],
        };
        h.submit(spanned(request(2, next.clone(), p, 10, keyed(1)), &report));
        h.run();
        assert_eq!(
            h.outputs[&2],
            expected(&h, G, &next, &report, &p, 10),
            "case {case}"
        );
        h.submit(spanned(request(3, next.clone(), p, 10, keyed(1)), &honest));
        h.run();
        assert_eq!(
            h.outputs[&3],
            expected(&h, G, &next, &honest, &p, 10),
            "case {case}"
        );
        assert!(h.cached[&2] <= h.cached[&3], "case {case}");
        misses += u32::from(h.cached[&2] < h.cached[&3]);
        h.flush();
    }
    assert!(misses >= 8, "a misreport missed only {misses} times");
}

/// A request that branches inside a chunked span leaves a snapshot at the last legal
/// boundary before its divergence; a later request branching there resumes from it and
/// recomputes fewer than a chunk of the shared prefix.
#[test]
fn branches_inside_a_chunked_span_hit_at_a_grid_point() {
    const BS: u32 = 4;
    const G: u32 = 16;
    let mut rng = TestRng(21);
    for case in 0..24u64 {
        let mut h = Harness::with_grid(
            qspec(BS, 1024, 256),
            sched_with(64, 64, false),
            MockConfig::default(),
            G,
        );
        let p = SamplingParams::greedy();
        let base = rng.tokens(100, VOCAB);
        h.submit(request(1, base.clone(), p, 4, keyed(2)));
        h.run();
        let d = 20 + rng.below(70) as usize;
        let branch = |rng: &mut TestRng| {
            let mut t = base[..d].to_vec();
            t.push((base[d] + 1 + rng.below(u64::from(VOCAB) - 1) as u32) % VOCAB);
            t.extend(rng.tokens(30, VOCAB));
            t
        };
        let b = branch(&mut rng);
        h.submit(request(2, b.clone(), p, 4, keyed(2)));
        h.run();
        let c = branch(&mut rng);
        h.submit(request(3, c.clone(), p, 4, keyed(2)));
        h.run();
        for (id, t) in [(2, &b), (3, &c)] {
            assert_eq!(
                h.outputs[&id],
                expected(&h, G, t, &[], &p, 4),
                "case {case} request {id}"
            );
        }
        let map = MethodMap::new(G, BS, c.len() as u32, &[]);
        let point = map.legal_at_or_before(d as u32 / BS * BS);
        assert_eq!(h.cached[&3], point, "case {case}: divergence {d}");
        assert!(d as u32 - h.cached[&3] < G, "case {case}");
        h.flush();
    }
}

/// A client's declared prefix rests on its anchor's regeneration point: with the grid it
/// is still held, for every prompt length (at the deployment's block size, grid and
/// declaration quantum).
#[test]
fn a_declared_prefix_is_held_at_the_regeneration_point() {
    const BS: u32 = 16;
    const G: u32 = 64;
    const QUANTUM: u32 = 256;
    let mut h = Harness::with_grid(
        qspec(BS, 4096, 1024),
        sched_with(1024, 1024, false),
        MockConfig::default(),
        G,
    );
    let mut rng = TestRng(31);
    let p = SamplingParams::greedy();
    let mut id = 0;
    for len in (257..=780).step_by(7) {
        let prompt = rng.tokens(len, VOCAB);
        id += 2;
        h.submit(request(id, prompt.clone(), p, 2, keyed(id as u8)));
        h.run();
        let mut again = request(id + 1, prompt.clone(), p, 2, keyed(id as u8));
        again.required_cached_tokens = (len as u32 - 1) / QUANTUM * QUANTUM;
        h.submit(again);
        h.run();
        assert_ne!(
            h.finished[&(id + 1)],
            FinishReason::CachedPrefixMissing,
            "prompt of {len}"
        );
        assert_eq!(h.outputs[&(id + 1)], h.outputs[&id]);
    }
}

#[test]
fn preempted_requests_chunk_their_prompts_again() {
    const G: u32 = 16;
    for speculative in [false, true] {
        let mut h = Harness::with_grid(
            qspec(4, 70, 40),
            sched_with(64, 32, speculative),
            MockConfig::default(),
            G,
        );
        let mut rng = TestRng(41);
        let mut cases = Vec::new();
        for id in 0..14u64 {
            let prompt = rng.var_tokens(30, 50, VOCAB);
            let spans = random_spans(&mut rng, prompt.len() as u32);
            let p = SamplingParams::greedy();
            let max = 20 + rng.below(40) as u32;
            cases.push((id, prompt.clone(), spans.clone(), p, max));
            h.submit(spanned(
                request(id, prompt, p, max, keyed(id as u8)),
                &spans,
            ));
        }
        h.run();
        h.flush();
        assert!(h.eng.stats().preemptions > 0, "no preemption to test");
        for (id, prompt, spans, p, max) in cases {
            if h.finished[&id] == FinishReason::KvExhausted {
                continue;
            }
            assert_eq!(
                h.outputs[&id],
                expected(&h, G, &prompt, &spans, &p, max),
                "request {id}"
            );
        }
        check_rows(&h, G);
    }
}

/// At the smallest legal budget, a crowd of long chunked prompts and decoding requests
/// all finish: a row that cannot fit a chunk waits, and the oldest always fits one.
#[test]
fn the_smallest_legal_budget_starves_nothing() {
    const G: u32 = 16;
    for speculative in [false, true] {
        let mut h = Harness::with_grid(
            qspec(4, 1024, 256),
            sched_with(G, G, speculative),
            MockConfig::default(),
            G,
        );
        let mut rng = TestRng(51);
        for id in 0..20u64 {
            let prompt = rng.var_tokens(1, 120, VOCAB);
            h.submit(request(
                id,
                prompt,
                SamplingParams::greedy(),
                1 + rng.below(30) as u32,
                CacheScope::Private,
            ));
        }
        h.run();
        assert_eq!(h.finished.len(), 20);
        assert!(h.finished.values().all(|f| *f == FinishReason::Length));
    }
}

#[test]
fn a_grid_needs_room_for_a_chunk() {
    let spec = qspec(4, 64, 16);
    let mk = |budget, chunk| {
        Engine::new(
            MockExecutor::new(spec.clone(), MockConfig::default()).with_chunk_grid(16),
            sched_with(budget, chunk, false),
        )
        .map(|_| ())
    };
    assert!(mk(16, 16).is_ok());
    assert!(matches!(mk(15, 16), Err(ConfigError::Scheduler(_))));
    assert!(matches!(mk(16, 15), Err(ConfigError::Scheduler(_))));
    let off = Engine::new(
        MockExecutor::new(spec.clone(), MockConfig::default()).with_chunk_grid(6),
        sched_with(64, 64, false),
    );
    assert!(matches!(off, Err(ConfigError::Scheduler(_))));
    // Blocks of one position: a chunked row could reach the prompt's last position with
    // one pending, and draft.
    let one = Engine::new(
        MockExecutor::new(qspec(1, 1024, 16), MockConfig::default()).with_chunk_grid(16),
        sched_with(64, 64, false),
    );
    assert!(
        matches!(&one, Err(ConfigError::Scheduler(m)) if m.contains("blocks of 1")),
        "{:?}",
        one.as_ref().err()
    );
}

#[test]
fn invalid_spans_are_refused() {
    let mut eng = Engine::new(
        MockExecutor::new(qspec(4, 64, 16), MockConfig::default()).with_chunk_grid(16),
        sched_with(64, 64, false),
    )
    .unwrap();
    let p = SamplingParams::greedy();
    for (i, spans) in [vec![0..9], vec![3..3], vec![4..6, 2..3]]
        .into_iter()
        .enumerate()
    {
        let r = spanned(
            request(i as u64, vec![1; 8], p, 1, CacheScope::Private),
            &spans,
        );
        assert_eq!(eng.submit(r), Err(SubmitError::InvalidSpans), "{spans:?}");
    }
    let ok = spanned(
        request(9, vec![1; 8], p, 1, CacheScope::Private),
        &[0..2, 2..8],
    );
    assert_eq!(eng.submit(ok), Ok(()));
}
