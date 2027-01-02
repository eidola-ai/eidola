//! Workloads through both executors (`pair`), on any device and decode path. Each panics
//! on the first disagreement, naming the step, and gives the steps a rung ran. The
//! fixture's window is 16 positions, which most sequences here cross.
#![allow(dead_code)]

use eidola_engine::engine::CacheScope;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::DraftSteps;
use eidola_engine_cuda::muse::MuseDevice;

use super::Path;
use super::pair::*;

/// The steps a rung ran, once the harness has compared what it was for.
fn rung_steps<D: MuseDevice + 'static>(h: &Harness<D>) -> u64 {
    let p = h.pair();
    if p.cuda.config().draft_tokens > 0 {
        let drafted = p.kept.iter().sum::<u64>();
        assert!(drafted > 0, "no row drafted");
        assert_eq!(p.compared_drafts, drafted, "drafts compared");
    }
    let s = h.pair().cuda.decode_stats();
    s.direct + s.replay
}

/// Mixed requests (private and keyed, every sampling kind, an image placeholder in one)
/// at chunks of 1, 3, 4, 5 and whole.
pub fn chunkings<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path, k: u32) -> u64 {
    let mut rungs = 0;
    for chunk in [1, 3, 4, 5, 256] {
        let mut h = Harness::new(make(), config(160, 160, k), path, chunk);
        let mut rng = TestRng(u64::from(chunk));
        for id in 0..6 {
            let n = 1 + rng.below(40);
            let mut prompt = rng.tokens(n, VOCAB);
            if id == 2 {
                prompt[0] = IMAGE;
            }
            let max = 1 + rng.below(24);
            let cache = if id % 2 == 0 {
                CacheScope::Private
            } else {
                keyed(id)
            };
            h.submit(request(id, prompt, params(id), max, cache));
        }
        h.run();
        assert!(h.pair().compared_logits > 6, "chunk {chunk}");
        rungs += rung_steps(&h);
    }
    rungs
}

/// Shared prefixes over small pools (hits and preemption), with and without a host tier;
/// then a conversation others push out of the device's pools, and its next turn.
pub fn hits_and_pressure<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path, k: u32) -> u64 {
    let _guard = super::memlock_guard();
    let mut rungs = 0;
    for (host_blocks, window_host_blocks) in [(0, 0), (96, 72)] {
        let mut cfg = config(44 + 2 * k, 40 + 2 * k, k);
        (cfg.host_blocks, cfg.window_host_blocks) = (host_blocks, window_host_blocks);
        let mut h = Harness::new(make(), cfg, path, 5);
        let mut rng = TestRng(7);
        let shared = rng.tokens(22, VOCAB);
        for id in 0..10 {
            let mut prompt = shared.clone();
            let n = 1 + rng.below(9);
            prompt.extend(rng.tokens(n, VOCAB));
            h.submit(request(id, prompt, params(id), 8, keyed(id % 3)));
            if id % 2 == 1 {
                h.step();
            }
        }
        h.run();
        assert!(h.cached.values().any(|&n| n > 0), "no hit: {:?}", h.cached);
        let opening = rng.tokens(27, VOCAB);
        let first = h.run_one(request(10, opening.clone(), params(10), 6, keyed(10)));
        for id in 11..17 {
            let prompt = rng.tokens(27, VOCAB);
            h.run_one(request(id, prompt, params(id), 6, keyed(id)));
        }
        let mut turn = opening;
        turn.extend(first);
        turn.extend(rng.tokens(3, VOCAB));
        h.run_one(request(100, turn, SamplingParams::greedy(), 5, keyed(10)));
        if host_blocks > 0 {
            let stats = h.eng.kv();
            assert!(h.cached[&100] > 0, "the next turn found nothing");
            assert!(!stats.host_cache_blocks().is_empty(), "nothing demoted");
        }
        rungs += rung_steps(&h);
    }
    rungs
}

/// Sequences many windows long, prefilled whole and in chunks, beside one another.
pub fn far_past_the_window<D: MuseDevice + 'static>(
    make: &dyn Fn() -> D,
    path: Path,
    k: u32,
) -> u64 {
    let mut h = Harness::new(make(), config(256, 128, k), path, 64);
    let mut rng = TestRng(21);
    for id in 0..3 {
        let prompt = rng.tokens(70 + 45 * id, VOCAB);
        h.submit(request(id, prompt, params(id), 30, keyed(id)));
    }
    h.run();
    rung_steps(&h)
}

/// A greedy request alone and beside others: the same tokens.
pub fn alone_and_crowded<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path, k: u32) -> u64 {
    let greedy = SamplingParams::greedy();
    let prompt = TestRng(9).tokens(23, VOCAB);
    let mut alone = Harness::new(make(), config(160, 160, k), path, 6);
    let want = alone.run_one(request(1, prompt.clone(), greedy, 14, keyed(1)));
    let mut crowd = Harness::new(make(), config(160, 160, k), path, 6);
    let mut rng = TestRng(10);
    for id in 10..20 {
        let n = 5 + rng.below(20);
        let other = rng.tokens(n, VOCAB);
        crowd.submit(request(id, other, params(id), 9, keyed(id)));
    }
    crowd.submit(request(1, prompt, greedy, 14, keyed(1)));
    crowd.run();
    assert_eq!(crowd.outputs[&1], want);
    rung_steps(&alone) + rung_steps(&crowd)
}

/// Few ids to emit, so that drafts are kept to some depth, for greedy and sampled rows.
pub fn kept_drafts<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path, k: u32) -> u64 {
    let mut cfg = config(160, 160, k);
    cfg.sampleable_vocab_size = 16;
    let mut h = Harness::new(make(), cfg, path, 9);
    let mut rng = TestRng(5);
    for id in 0..12 {
        let n = 2 + rng.below(20);
        h.submit(request(id, rng.tokens(n, 16), params(id), 40, keyed(id)));
    }
    h.run();
    let kept = h.pair().kept;
    assert!(k == 0 || kept[1..].iter().sum::<u64>() > 0, "{kept:?}");
    rung_steps(&h)
}

/// Rows that draft after an image placeholder they sampled: the drafter reads its stored
/// row, where the target reads token 0's.
pub fn placeholder_anchors<D: MuseDevice + 'static>(
    make: &dyn Fn() -> D,
    path: Path,
    k: u32,
) -> u64 {
    let mut h = Harness::new(make(), config(256, 256, k), path, 64);
    let mut rng = TestRng(33);
    for id in 0..8 {
        let uniform = SamplingParams::random(50.0, 700 + u64::from(id)).expect("valid");
        h.submit(request(id, rng.tokens(5, VOCAB), uniform, 120, keyed(id)));
    }
    h.run();
    let anchors = (h.outputs.values())
        .flat_map(|out| &out[..out.len() - 1])
        .filter(|&&t| t == IMAGE || t == IMAGE + 1)
        .count();
    assert!(anchors > 0, "no placeholder was sampled");
    rung_steps(&h)
}

/// A load that crosses the draft steps both ways, over pools small enough to preempt, with
/// a host tier: both executors agree at every width and across every change.
pub fn stepped<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path) -> u64 {
    let _guard = super::memlock_guard();
    let steps = DraftSteps::parse("7:2-4,3:6-9,0").expect("steps");
    let mut cfg = config(40, 40, steps.widest());
    (cfg.host_blocks, cfg.window_host_blocks) = (128, 96);
    cfg.draft_steps = Some(steps);
    let mut h = Harness::new(make(), cfg, path, 7);
    let mut rng = TestRng(44);
    let (mut id, mut changes, mut last) = (0, 0, 7);
    for turn in 0..90 {
        while h.eng.unfinished() < [2, 7, 13, 5, 1][turn / 9 % 5] {
            let n = 3 + rng.below(28);
            h.submit(request(
                id,
                rng.tokens(n, VOCAB),
                params(id),
                14,
                keyed(id % 200),
            ));
            id += 1;
        }
        h.step();
        changes += u32::from(h.eng.draft_width() != last);
        last = h.eng.draft_width();
    }
    h.run();
    assert!(changes >= 6, "{changes} changes of width");
    assert!(h.eng.stats().preemptions > 0, "nothing was preempted");
    rung_steps(&h)
}

/// Every workload, at `k` drafts a step; the steps a rung ran.
pub fn all<D: MuseDevice + 'static>(make: &dyn Fn() -> D, path: Path, k: u32) -> u64 {
    chunkings(make, path, k)
        + hits_and_pressure(make, path, k)
        + far_past_the_window(make, path, k)
        + alone_and_crowded(make, path, k)
        + kept_drafts(make, path, k)
        + placeholder_anchors(make, path, k)
}
