//! The executor's scenarios against the CPU reference executor (`pair`), generic over the
//! device: run on the host-compiled kernel bodies (`tests/qwen_host.rs`) and on a GPU
//! (`tests/qwen_tiny.rs`). Each panics on the first disagreement, naming the step.
#![allow(dead_code)]

use eidola_engine::engine::CacheScope;
use eidola_engine::sampling::SamplingParams;
use eidola_engine_cuda::qwen::{QwenDevice, StateStrategy};

use super::pair::*;

fn small(x: u64) -> usize {
    usize::try_from(x).expect("small")
}

pub fn one_request<D: QwenDevice>(dev: D) {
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
}

/// Mixed requests (private and keyed, every sampling kind) at chunk sizes 1, 3, 4, 5 and
/// whole, with and without drafts, under both state strategies.
pub fn chunkings<D: QwenDevice>(make: &dyn Fn() -> D) {
    for strategy in [StateStrategy::Live, StateStrategy::Lagging] {
        for speculative in [false, true] {
            for chunk in [1, 3, 4, 5, 256] {
                let k = if speculative { 3 } else { 0 };
                let g = Geometry {
                    strategy,
                    ..Geometry::plain(k)
                };
                let mut h = Harness::new(make(), &g, sched(chunk, speculative));
                let mut rng = TestRng(u64::from(chunk) + 100 * u64::from(speculative));
                for id in 0..5u64 {
                    let n = 1 + small(rng.below(20));
                    let prompt = rng.tokens(n, VOCAB);
                    let max = 1 + u32::try_from(rng.below(10)).expect("small");
                    let cache = if id % 2 == 0 {
                        CacheScope::Private
                    } else {
                        keyed(u8::try_from(id).expect("small"))
                    };
                    h.submit(request(id, prompt, params(id), max, cache));
                }
                h.run();
                h.flush();
                assert!(
                    h.pair().compared_images > 0,
                    "chunk {chunk}: no state stored"
                );
            }
        }
    }
}

/// Shared prefixes over small pools (hits, preemption, shedding of snapshots), with and
/// without a host tier, then a conversation whose snapshot others push out of the
/// device's pool, and its follow-up turn hitting that snapshot. The reference
/// executor locks its host tier, which counts against `RLIMIT_MEMLOCK` (small on a CI
/// runner): the tier is sized to the snapshots this demotes, about 6 MB locked as in
/// the CPU crate's host-tier tests, and the run asserts it demoted snapshots and
/// promoted one back.
pub fn hits_and_pressure<D: QwenDevice>(make: &dyn Fn() -> D) {
    let _guard = super::memlock_guard();
    for strategy in [StateStrategy::Live, StateStrategy::Lagging] {
        for tiered in [false, true] {
            let g = Geometry {
                blocks: 40,
                buffers: 12,
                host: if tiered { 64 } else { 0 },
                host_buffers: if tiered { 8 } else { 0 },
                k: 3,
                strategy,
                graphs: super::graphs_now(),
            };
            // The reference executor logs its transfers, read below, only when recording.
            let mut cpu = cpu_config(&g);
            cpu.record = tiered;
            let mut h = Harness::with_configs(make(), cpu, cuda_config(&g), sched(5, true));
            let mut rng = TestRng(7);
            let shared = rng.tokens(14, VOCAB);
            for id in 0..10u64 {
                let mut prompt = shared.clone();
                let n = 1 + small(rng.below(9));
                prompt.extend(rng.tokens(n, VOCAB));
                h.submit(request(
                    id,
                    prompt,
                    params(id),
                    6,
                    keyed(u8::try_from(id % 3).expect("small")),
                ));
                if id % 2 == 1 {
                    h.step();
                    h.now += 1;
                }
            }
            h.run();
            h.flush();
            // A conversation alone, then six more, each alone, whose snapshots push the
            // first one's out of the device's pool (to the host tier when there is one);
            // then the first conversation's next turn.
            let opening = rng.tokens(17, VOCAB);
            let first = h.run_one(request(10, opening.clone(), params(10), 6, keyed(10)));
            for id in 11..17u64 {
                let prompt = rng.tokens(17, VOCAB);
                let key = keyed(u8::try_from(id).expect("small"));
                h.run_one(request(id, prompt, params(id), 6, key));
            }
            let mut turn = opening;
            turn.extend(first);
            turn.extend(rng.tokens(3, VOCAB));
            let mark = h.pair().cpu.transfer_log().len();
            h.run_one(request(100, turn, SamplingParams::greedy(), 5, keyed(10)));
            if tiered {
                let state = h.pair().cuda.state_pool_index();
                let log = h.pair().cpu.transfer_log();
                assert!(
                    log[..mark].iter().any(|t| t.1 == state && t.4),
                    "{strategy:?}: no snapshot demoted to the host tier"
                );
                assert!(
                    log[mark..].iter().any(|t| t.1 == state && !t.4),
                    "{strategy:?}: the follow-up turn promoted no snapshot"
                );
            }
        }
    }
}

/// One-token blocks without drafts, where a slot keeps no tail: requests of every
/// sampling kind, then a follow-up turn hitting the first one's snapshot, each slot
/// reset and scanned as the requests finish.
pub fn empty_tails<D: QwenDevice>(make: &dyn Fn() -> D) {
    let g = Geometry::plain(0);
    let (mut cpu, mut cuda) = (cpu_config(&g), cuda_config(&g));
    cpu.block_size = 1;
    cuda.block_size = 1;
    let mut h = Harness::with_configs(make(), cpu, cuda, sched(3, false));
    let mut rng = TestRng(11);
    let first = rng.tokens(9, VOCAB);
    for id in 0..3u64 {
        let prompt = if id == 0 {
            first.clone()
        } else {
            rng.tokens(7, VOCAB)
        };
        h.submit(request(id, prompt, params(id), 5, keyed(1)));
    }
    h.run();
    h.flush();
    let mut turn = first;
    turn.extend(h.outputs[&0].clone());
    turn.extend(rng.tokens(2, VOCAB));
    h.run_one(request(9, turn, SamplingParams::greedy(), 4, keyed(1)));
    assert!(h.pair().compared_images > 0, "no state stored");
}

/// A greedy request alone and beside others: the same tokens.
pub fn alone_and_crowded<D: QwenDevice>(make: &dyn Fn() -> D) {
    let prompt = TestRng(9).tokens(17, VOCAB);
    let mut alone = Harness::new(make(), &Geometry::plain(3), sched(6, true));
    let a = alone.run_one(request(
        1,
        prompt.clone(),
        SamplingParams::greedy(),
        10,
        keyed(1),
    ));
    let mut crowd = Harness::new(make(), &Geometry::plain(3), sched(6, true));
    let mut rng = TestRng(10);
    for id in 10..14u64 {
        let n = 5 + small(rng.below(9));
        crowd.submit(request(
            id,
            rng.tokens(n, VOCAB),
            params(id),
            9,
            keyed(u8::try_from(id).expect("small")),
        ));
    }
    crowd.submit(request(1, prompt, SamplingParams::greedy(), 10, keyed(1)));
    crowd.run();
    crowd.flush();
    assert_eq!(crowd.outputs[&1], a);
}

/// A harness over a model whose distributions have few outcomes (the sampleable
/// vocabulary narrowed to `sampleable`), so drafts are accepted in every pattern.
fn narrow<D: QwenDevice>(dev: D, sampleable: u32, k: u32, buffers: u32) -> Harness<D> {
    let g = Geometry {
        buffers,
        ..Geometry::plain(k)
    };
    let (mut cpu, mut cuda) = (cpu_config(&g), cuda_config(&g));
    cpu.sampleable_vocab_size = sampleable;
    cuda.sampleable_vocab_size = sampleable;
    Harness::with_configs(dev, cpu, cuda, sched(5, k > 0))
}

/// Drafts accepted and rejected in every pattern, from none of three to all three, for
/// greedy and sampled rows: every step equal to the reference executor's.
pub fn draft_patterns<D: QwenDevice>(make: &dyn Fn() -> D) {
    let mut seen = [0u64; 8];
    for sampleable in [2u32, 3] {
        let mut h = narrow(make(), sampleable, 3, 128);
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

/// A stop token or a length limit inside the drafts a step accepted: the turn ends where
/// the engine says, its continuation point holds its own state (saved from the slot when
/// accepted drafts carried it past a boundary), and the next turn resumes there exactly.
pub fn endings_inside_drafts<D: QwenDevice>(make: &dyn Fn() -> D) {
    let g = SamplingParams::greedy();
    let mut saved = 0;
    for sampleable in [2u32, 3] {
        for seed in 0..6u64 {
            for stop in [false, true] {
                let mut rng = TestRng(seed * 31 + u64::from(sampleable));
                let n = 5 + small(rng.below(5));
                let prompt = rng.tokens(n, sampleable);
                let cut = 4 + small(seed % 8);
                let max = u32::try_from(cut).expect("small");
                let mut first = request(1, prompt.clone(), g, max, keyed(1));
                if stop {
                    // Stop on the token the free run ends with, if it is new there.
                    let mut free = narrow(make(), sampleable, 0, 64);
                    let out = free.run_one(request(1, prompt.clone(), g, max, keyed(1)));
                    if out[..cut - 1].contains(&out[cut - 1]) {
                        continue;
                    }
                    first.stop_token_ids = vec![out[cut - 1]];
                    first.max_tokens = 40;
                }
                let mut h = narrow(make(), sampleable, 3, 64);
                h.run_one(first);
                assert_eq!(h.outputs[&1].len(), cut, "seed {seed} stop {stop}");
                saved += h.eng.kv().saved_states();
                let mut next = prompt.clone();
                next.extend(&h.outputs[&1]);
                next.extend(rng.tokens(2, sampleable));
                h.run_one(request(2, next, g, 6, keyed(1)));
                let computed = u32::try_from(prompt.len() + cut - 1).expect("small");
                assert_eq!(h.cached[&2], computed / 4 * 4, "seed {seed} stop {stop}");
            }
        }
    }
    assert!(
        saved > 0,
        "no ending fell inside accepted drafts past a boundary"
    );
}
