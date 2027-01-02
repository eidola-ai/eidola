//! The Muse executor's memory on real bytes: idle blocks of every group ciphertext and a
//! hit after them exact, the host tier round trip, expiry zeroing what the cache held, and
//! a randomized workload, all under the harness's per-step checks (every free block zero,
//! every free slot empty, every idle block ciphertext).

mod muse_common;

use eidola_engine::engine::{CacheScope, FinishReason};
use eidola_engine::sampling::SamplingParams;
use muse_common::*;

#[test]
fn idle_blocks_are_ciphertext_and_a_hit_after_them_is_exact() {
    let g = SamplingParams::greedy();
    for rig in rigs() {
        let prompt = TestRng(1).tokens(37, VOCAB);
        // The same KV under two keys, each alone in a fresh executor: equal blocks, so
        // what differs between the images is the encryption.
        let run = |key| {
            let mut h = rig.harness(exec_config(128, 64), chunked(256));
            let out = h.run_one(request(1, prompt.clone(), g, 7, keyed(key)));
            let held = h.eng.kv().cache_blocks();
            let x = h.eng.executor();
            let images: Vec<_> = held
                .iter()
                .map(|&(g, b)| {
                    assert!(x.block_is_encrypted(g, b), "{g}/{b} left plaintext");
                    ((g, b), x.block_image(g, b))
                })
                .collect();
            (h, out, images)
        };
        let (mut h, out, one) = run(1);
        let (_, same, two) = run(2);
        assert_eq!(out, same);
        assert!(rig.groups().all(|g| h.held(g) > 0));
        for ((at, a), (bt, b)) in one.iter().zip(&two) {
            assert_eq!(at, bt);
            let equal = a.iter().zip(b).filter(|(a, b)| a == b).count();
            assert!(equal * 100 < a.len(), "{at:?}: {equal} of {}", a.len());
        }
        let mark = h.eng.executor().crypt_log().len();
        let again = h.run_one(request(2, prompt.clone(), g, 7, keyed(1)));
        assert_eq!((h.cached[&2], again), (36, out));
        for group in rig.groups() {
            let log = &h.eng.executor().crypt_log()[mark..];
            assert!(log.iter().any(|c| c.1 == group && !c.3), "group {group}");
        }
        h.check_all();
        assert_eq!(h.eng.kv_keys_held(), 0);
    }
}

#[test]
fn the_host_tier_round_trips_every_group() {
    let _guard = memlock_guard();
    let g = SamplingParams::greedy();
    for rig in rigs() {
        let mut cfg = exec_config(30, 22);
        (cfg.host_blocks, cfg.window_host_blocks) = (64, 48);
        let mut h = rig.harness(cfg, chunked(16));
        let mut rng = TestRng(3);
        let first = rng.tokens(33, VOCAB);
        let out = h.run_one(request(1, first.clone(), g, 6, keyed(1)));
        for id in 2..7u64 {
            h.run_one(request(id, rng.tokens(33, VOCAB), g, 6, keyed(id as u8)));
        }
        let mark = h.eng.executor().transfer_log().len();
        let again = h.run_one(request(9, first, g, 6, keyed(1)));
        assert_eq!((h.cached[&9], again), (32, out));
        for group in rig.groups() {
            let log = h.eng.executor().transfer_log();
            let moved = |log: &[(u64, u32, u32, u32, bool)], out| {
                log.iter().any(|t| t.1 == group && t.4 == out)
            };
            assert!(moved(&log[..mark], true), "group {group}: none demoted");
            assert!(moved(&log[mark..], false), "group {group}: none promoted");
        }
        h.check_all();
    }
}

#[test]
fn expiry_zeroes_what_the_cache_held() {
    for rig in rigs() {
        let mut s = chunked(256);
        s.cache.idle_ttl_ms = 50;
        let mut h = rig.harness(exec_config(128, 64), s);
        let prompt = TestRng(4).tokens(31, VOCAB);
        h.run_one(request(1, prompt, SamplingParams::greedy(), 6, keyed(1)));
        let held = h.eng.kv().cache_blocks();
        assert!(rig.groups().all(|g| h.held(g) > 0));
        h.now += 1_000;
        h.eng.sweep(h.now).unwrap();
        h.check();
        assert_eq!(h.eng.kv().cache_entries(), 0);
        for (g, b) in held {
            assert!(h.eng.executor().block_is_zero(g, b), "{g}/{b}");
        }
        h.check_all();
    }
}

/// Shared prefixes, keys and none, cancellations, small pools, a host tier half the time.
#[test]
fn a_randomized_workload_keeps_every_invariant() {
    let _guard = memlock_guard();
    let (mut hits, mut preemptions) = (0, 0);
    let rigs = rigs();
    for seed in 0..rigs.len() as u64 {
        let rig = &rigs[seed as usize];
        let mut cfg = exec_config(40 + seed as u32 * 4, 20 + seed as u32 * 2);
        if seed % 4 >= 2 {
            (cfg.host_blocks, cfg.window_host_blocks) = (48, 40);
        }
        let mut h = rig.harness(cfg, chunked(1 + seed as u32 * 3));
        let mut rng = TestRng(seed + 1000);
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        for id in 0..18u64 {
            let mut prompt = rng.var_tokens(1, 24, VOCAB);
            if id > 0 && rng.chance(0.6) {
                let earlier = &prompts[rng.below(prompts.len() as u64) as usize];
                let keep = 1 + rng.below(earlier.len() as u64) as usize;
                prompt = [&earlier[..keep], &prompt].concat();
                prompt.truncate(60);
            }
            prompts.push(prompt.clone());
            let cache = if rng.chance(0.3) {
                CacheScope::Private
            } else {
                keyed(rng.below(2) as u8)
            };
            let max = 1 + rng.below(12) as u32;
            h.submit(request(id, prompt, params(id), max, cache));
            while rng.chance(0.6) {
                h.step();
                h.now += 1;
            }
            if rng.chance(0.06) {
                let victim = rng.below(id + 1);
                if h.eng.cancel(victim, h.now).is_some() {
                    h.finished.insert(victim, FinishReason::Cancelled);
                }
            }
        }
        h.run();
        h.flush();
        h.check_all();
        hits += h.cached.values().filter(|&&c| c > 0).count();
        preemptions += h.eng.stats().preemptions;
        assert_eq!(h.eng.kv_keys_held(), 0);
        for slot in 0..32 {
            assert!(h.eng.executor().slot_state_is_zero(slot), "{seed}: {slot}");
        }
    }
    println!("{hits} hits, {preemptions} preemptions");
    assert!(hits > 0 && preemptions > 0);
}

#[test]
#[ignore = "every draft width: see AGENTS.md"]
fn every_draft_width() {
    at_every_width(tests![
        idle_blocks_are_ciphertext_and_a_hit_after_them_is_exact,
        the_host_tier_round_trips_every_group,
        expiry_zeroes_what_the_cache_held,
        a_randomized_workload_keeps_every_invariant,
    ]);
}
