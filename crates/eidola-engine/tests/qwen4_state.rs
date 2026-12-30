//! A Qwen4-shaped model through the scheduler, KV manager and prefix cache over the mock:
//! Qwen3.8's seam (full-attention KV and a drafter beside a fixed-size state per
//! sequence) with a state of two parts and the two token ids before each row.
//!
//! The state's parts share one buffer image, so they are stored, snapshotted, zeroed,
//! encrypted and demoted together, by the same code as Qwen3.8's. The token history needs
//! no state: the host passes it with every row, a resumed one included, and the mock's
//! logits read it, so a row given the wrong ids (after a hit at a snapshot, a preemption,
//! or accepted drafts) changes the output.

mod common;

use common::*;
use eidola_engine::engine::{CacheScope, SchedulerConfig};
use eidola_engine::mock::{
    Geometry, MockConfig, qwen4_like_spec, reference_logits, with_host_tier,
};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::ModelSpec;

const VOCAB: u32 = 32;
const BS: u32 = 4;

/// vocab 32, block 4, `blocks` per KV group, `buffers` state buffers, 32 slots, k = 3.
fn qspec(blocks: u32, buffers: u32) -> ModelSpec {
    qwen4_like_spec(
        Geometry::default()
            .vocab(VOCAB)
            .block_size(BS)
            .num_blocks(blocks)
            .slots(32)
            .drafts(3),
        buffers,
    )
}

fn params(i: u64) -> SamplingParams {
    match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 1000 + i).unwrap(),
        _ => SamplingParams::new(0.7, 8, 0.9, 0.05, 2000 + i).unwrap(),
    }
}

fn chunked(chunk: u32, speculative: bool) -> SchedulerConfig {
    let mut cfg = sched(speculative);
    cfg.max_prefill_chunk = chunk;
    cfg
}

fn keyed(n: u8) -> CacheScope {
    CacheScope::Keyed(salt(n))
}

fn run_one(
    h: &mut Harness,
    id: u64,
    prompt: Vec<u32>,
    p: SamplingParams,
    max: u32,
    cache: CacheScope,
) -> Vec<u32> {
    h.submit(request(id, prompt, p, max, cache));
    h.run();
    h.flush();
    h.outputs[&id].clone()
}

#[test]
fn the_spec_has_a_state_of_two_parts_and_a_history() {
    let spec = qspec(64, 16);
    spec.validate().unwrap();
    let state = spec.state.as_ref().unwrap();
    assert_eq!(state.groups.len(), 2);
    assert_eq!(spec.token_history, 2);
    // The logits read the ids before the query: the same prefix but for the token two
    // back gives other logits.
    let cfg = MockConfig::default();
    let (a, b) = ([1, 2, 3, 4, 5], [1, 2, 9, 4, 5]);
    let pa = reference_logits(&spec, &cfg, &a, 4);
    let pb = reference_logits(&spec, &cfg, &b, 4);
    assert_ne!(pa, pb);
}

#[test]
fn requests_match_the_reference_at_every_chunking() {
    for speculative in [false, true] {
        for chunk in [1, 2, 3, 4, 5, 256] {
            let mut h = Harness::new(
                qspec(512, 128),
                chunked(chunk, speculative),
                MockConfig::default(),
            );
            let mut rng = TestRng(chunk as u64 + 40);
            let mut cases = Vec::new();
            for id in 0..12 {
                let prompt = rng.var_tokens(1, 40, VOCAB);
                let p = params(id);
                let max = 1 + rng.below(30) as u32;
                cases.push((id, prompt.clone(), p, max));
                let cache = if id % 2 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8)
                };
                h.submit(request(id, prompt, p, max, cache));
            }
            h.run();
            h.flush();
            for (id, prompt, p, max) in cases {
                if speculative && !p.is_greedy() {
                    continue; // equal in distribution only
                }
                assert_eq!(
                    h.outputs[&id],
                    h.expected(&prompt, &p, max, &[]),
                    "chunk {chunk} speculative {speculative} request {id}"
                );
            }
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

#[test]
fn interleaved_steps_under_any_budget_match_the_reference() {
    for budget in [8, 13, 64] {
        let mut cfg = chunked(5, true);
        cfg.max_batched_tokens = budget;
        let mut h = Harness::new(qspec(512, 128), cfg, MockConfig::default());
        let mut rng = TestRng(budget as u64 + 70);
        let g = SamplingParams::greedy();
        let mut cases = Vec::new();
        for id in 0..10u64 {
            let prompt = rng.var_tokens(2, 25, VOCAB);
            cases.push((id, prompt.clone()));
            h.submit(request(id, prompt, g, 16, keyed(id as u8 % 3)));
            if id % 3 == 2 {
                h.step();
                h.now += 1;
            }
        }
        h.run();
        for (id, prompt) in cases {
            assert_eq!(
                h.outputs[&id],
                h.expected(&prompt, &g, 16, &[]),
                "budget {budget} request {id}"
            );
        }
    }
}

/// Every retention point resumes with the right ids before it: regeneration,
/// continuation, branch.
#[test]
fn hits_at_every_snapshot_read_the_ids_before_them() {
    let g = SamplingParams::greedy();
    for speculative in [false, true] {
        let mut h = Harness::new(qspec(256, 64), sched(speculative), MockConfig::default());
        let mut rng = TestRng(9);
        let prompt = rng.tokens(14, VOCAB);
        let out = run_one(&mut h, 1, prompt.clone(), g, 7, keyed(1));
        assert_eq!(out, h.expected(&prompt, &g, 7, &[]));
        let again = run_one(&mut h, 2, prompt.clone(), g, 7, keyed(1));
        assert_eq!(again, out);
        assert_eq!(h.cached[&2], 12);
        let mut next = prompt.clone();
        next.extend(&out);
        next.extend(rng.tokens(3, VOCAB));
        let got = run_one(&mut h, 3, next.clone(), g, 6, keyed(1));
        assert_eq!(got, h.expected(&next, &g, 6, &[]));
        assert_eq!(h.cached[&3], (14 + 7 - 1) / BS * BS);
        let mut b = prompt[..10].to_vec();
        b.extend(rng.tokens(6, VOCAB));
        let got = run_one(&mut h, 4, b.clone(), g, 5, keyed(1));
        assert_eq!(got, h.expected(&b, &g, 5, &[]));
        assert_eq!(h.cached[&4], 0);
        let mut c = prompt[..10].to_vec();
        c.extend(rng.tokens(5, VOCAB));
        let got = run_one(&mut h, 5, c.clone(), g, 5, keyed(1));
        assert_eq!(got, h.expected(&c, &g, 5, &[]));
        assert_eq!(h.cached[&5], 8, "the branch point");
    }
}

/// An ending inside accepted drafts saves the turn's own state from the slot, and the
/// continuation resumes there with the turn's last ids as its history.
#[test]
fn an_ending_inside_accepted_drafts_resumes_exactly() {
    let cfg = MockConfig {
        draft_agreement: 1.0,
        ..MockConfig::default()
    };
    let g = SamplingParams::greedy();
    let mut saved = 0;
    for seed in 0..16u64 {
        let mut h = Harness::new(qspec(256, 64), sched(true), cfg);
        let mut rng = TestRng(seed + 300);
        let prompt = rng.var_tokens(6, 10, VOCAB);
        let cut = 4 + (seed % 9) as u32;
        let out = run_one(&mut h, 1, prompt.clone(), g, cut, keyed(1));
        assert_eq!(out, h.expected(&prompt, &g, cut, &[]));
        saved += h.eng.kv().saved_states();
        let mut next = prompt.clone();
        next.extend(&out);
        next.extend(rng.tokens(2, VOCAB));
        let got = run_one(&mut h, 2, next.clone(), g, 6, keyed(1));
        assert_eq!(got, h.expected(&next, &g, 6, &[]), "seed {seed}");
        let computed = prompt.len() as u32 + cut - 1;
        assert_eq!(h.cached[&2], computed / BS * BS, "seed {seed}");
    }
    assert!(saved > 0, "no ending fell inside accepted drafts");
}

#[test]
fn preemption_and_resumes_under_small_pools_match_the_reference() {
    for (blocks, buffers) in [(40, 128), (256, 5), (40, 4)] {
        for speculative in [false, true] {
            let mut h = Harness::new(
                qspec(blocks, buffers),
                chunked(5, speculative),
                MockConfig::default(),
            );
            let mut rng = TestRng(blocks as u64 * 37 + buffers as u64);
            let g = SamplingParams::greedy();
            let mut cases = Vec::new();
            for id in 0..12 {
                let prompt = rng.var_tokens(3, 25, VOCAB);
                cases.push((id, prompt.clone()));
                let cache = if id % 3 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8 % 4)
                };
                h.submit(request(id, prompt, g, 18, cache));
            }
            h.run();
            h.flush();
            for (id, prompt) in cases {
                assert_eq!(
                    h.outputs[&id],
                    h.expected(&prompt, &g, 18, &[]),
                    "blocks {blocks} buffers {buffers} speculative {speculative} {id}"
                );
            }
            assert!(
                h.eng.stats().preemptions > 0 || h.eng.kv().stripped_states() > 0,
                "blocks {blocks} buffers {buffers}: no pressure"
            );
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

/// The whole image (both parts of the state) goes to the host tier as ciphertext and
/// comes back for a hit.
#[test]
fn the_host_tier_keeps_snapshots_as_ciphertext() {
    let mut h = Harness::new(
        with_host_tier(qspec(256, 4), 16),
        sched(true),
        MockConfig::default(),
    );
    let g = SamplingParams::greedy();
    let mut rng = TestRng(19);
    let first = rng.tokens(10, VOCAB);
    run_one(&mut h, 1, first.clone(), g, 6, keyed(1));
    for id in 2..6 {
        run_one(&mut h, id, rng.tokens(10, VOCAB), g, 6, keyed(id as u8));
    }
    let p = h.eng.kv().state_pool().unwrap();
    let demoted: Vec<u32> = h
        .eng
        .executor()
        .transfer_log()
        .iter()
        .filter(|t| t.1 == p && t.4)
        .map(|t| t.3)
        .collect();
    assert!(!demoted.is_empty(), "no snapshot demoted");
    for host in demoted {
        let image = h.eng.executor().host_state_image(host);
        assert!(
            !h.eng.executor().stored_states().contains(&image),
            "plaintext state on the host tier"
        );
    }
    let got = run_one(&mut h, 9, first.clone(), g, 6, keyed(1));
    assert_eq!(got, h.expected(&first, &g, 6, &[]));
    assert_eq!(h.cached[&9], 8);
}

/// A turn queued behind a backlog resumes from the snapshot its previous turn left. Two
/// seats and a state pool with room for a few snapshots beside them (and, with a host
/// tier, a few more there): a conversation's first turn ends, a burst of other
/// conversations arrives, and its second turn is queued behind them. Every burst
/// request leaves snapshots, and the conversation's is the least recently used of all
/// while its turn waits; awaited, it is the last reclaimed, so the turn hits it and
/// matches the reference.
#[test]
fn a_queued_turn_keeps_the_snapshot_it_awaits() {
    let mut cfg = chunked(8, true);
    cfg.max_seqs = 2;
    cfg.max_batched_tokens = 16;
    for host in [false, true] {
        let spec = qwen4_like_spec(
            Geometry::default()
                .vocab(VOCAB)
                .block_size(BS)
                .num_blocks(512)
                .slots(2)
                .drafts(3),
            8,
        );
        let spec = if host { with_host_tier(spec, 3) } else { spec };
        let mut h = Harness::new(spec, cfg.clone(), MockConfig::default());
        let g = SamplingParams::greedy();
        let mut rng = TestRng(23);
        let first = rng.tokens(21, VOCAB);
        let out = run_one(&mut h, 1, first.clone(), g, 4, keyed(1));
        for id in 2..10 {
            h.submit(request(id, rng.tokens(20, VOCAB), g, 4, keyed(id as u8)));
        }
        let mut second = first.clone();
        second.extend(&out);
        second.extend(rng.tokens(5, VOCAB));
        h.submit(request(10, second.clone(), g, 4, keyed(1)));
        h.run();
        h.flush();
        assert_eq!(h.outputs[&10], h.expected(&second, &g, 4, &[]));
        assert_eq!(h.cached[&10], 24, "host tier {host}");
        let kv = h.eng.kv();
        let reclaimed = if host {
            kv.tier_stats().host_drops
        } else {
            kv.stripped_states()
        };
        assert!(reclaimed > 0, "nothing reclaimed (host tier {host})");
    }
}
