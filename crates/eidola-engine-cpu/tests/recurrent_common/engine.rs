//! The executor through the real engine on the committed fixture: every row's target
//! logits, drafter rows, chain rows and draft draws, every produced token and every stored
//! state equal to the dense oracle, bit for bit, across chunk sizes, step budgets,
//! interleavings, prefix hits at state snapshots, preemption and drafting.

use std::sync::Arc;

use eidola_engine::engine::{CacheScope, FinishReason};
use eidola_engine::sampling::SamplingParams;
use eidola_engine_cpu::recurrent::{RecurrentExecutor, RecurrentExecutorConfig};

use super::*;

pub fn requests_match_the_oracle_at_every_chunking<M: Fixture>() {
    for speculative in [false, true] {
        for chunk in [1, 3, 4, 5, 7, 256] {
            let k = if speculative { 3 } else { 0 };
            let mut h = Harness::<M>::fixture(512, 128, k, chunked(chunk, speculative));
            let mut rng = TestRng(chunk as u64 + 100 * speculative as u64);
            for id in 0..6 {
                let prompt = rng.var_tokens(1, 24, VOCAB);
                let max = 1 + rng.below(14) as u32;
                let cache = if id % 2 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8)
                };
                h.submit(request(id, prompt, params(id), max, cache));
            }
            h.run();
            h.flush();
            let sum = h.check_all(speculative);
            assert!(sum.states > 0, "chunk {chunk}: nothing stored");
            if speculative {
                assert!(sum.chain_rows > 0, "chunk {chunk}: nothing drafted");
            }
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

pub fn interleaved_rows_under_any_budget_match_the_oracle<M: Fixture>() {
    for budget in [8, 13, 64] {
        let mut s = chunked(5, true);
        s.max_batched_tokens = budget;
        let mut h = Harness::<M>::fixture(512, 128, 3, s);
        let mut rng = TestRng(budget as u64);
        for id in 0..8u64 {
            let prompt = rng.var_tokens(2, 20, VOCAB);
            h.submit(request(id, prompt, params(id), 12, keyed(id as u8)));
            if id % 3 == 2 {
                h.step();
                h.now += 1;
            }
        }
        h.run();
        h.flush();
        let sum = h.check_all(true);
        assert!(sum.records > 8 && sum.states > 0);
    }
}

/// A request's every logit is the same bits alone and beside others, in another slot.
pub fn a_request_alone_and_beside_others_computes_the_same_bits<M: Fixture>() {
    let prompt = TestRng(7).tokens(17, VOCAB);
    let g = SamplingParams::greedy();
    let mut alone = Harness::<M>::fixture(512, 64, 3, chunked(6, true));
    alone.run_one(request(1, prompt.clone(), g, 10, keyed(1)));
    let mut crowd = Harness::<M>::fixture(512, 64, 3, chunked(6, true));
    let mut rng = TestRng(8);
    for id in 10..14 {
        crowd.submit(request(
            id,
            rng.tokens(13, VOCAB),
            params(id),
            9,
            keyed(id as u8),
        ));
    }
    crowd.step();
    crowd.submit(request(1, prompt, g, 10, keyed(1)));
    crowd.run();
    crowd.flush();
    assert_eq!(alone.outputs[&1], crowd.outputs[&1]);
    let logits = |h: &Harness<M>| {
        let mut v: Vec<(u32, Vec<u32>)> = h
            .records
            .iter()
            .filter(|r| r.tokens.len() >= 17 && r.tokens[..17] == alone.prompts[&1].0[..])
            .flat_map(|r| r.target_logits.iter().map(|(p, l)| (*p, bits(l))))
            .collect();
        v.sort();
        v.dedup();
        v
    };
    assert_eq!(logits(&alone), logits(&crowd));
    assert!(
        crowd
            .records
            .iter()
            .any(|r| r.slot != alone.records[0].slot)
    );
    crowd.check_all(true);
}

pub fn hits_at_every_snapshot_match_the_oracle<M: Fixture>() {
    let g = SamplingParams::greedy();
    for speculative in [false, true] {
        let k = if speculative { 3 } else { 0 };
        let mut h = Harness::<M>::fixture(512, 64, k, sched(speculative));
        let mut rng = TestRng(9);
        let prompt = rng.tokens(14, VOCAB);
        let out = h.run_one(request(1, prompt.clone(), g, 7, keyed(1)));
        // Regeneration: the last boundary before the final token.
        h.run_one(request(2, prompt.clone(), g, 7, keyed(1)));
        assert_eq!(h.cached[&2], 12);
        assert_eq!(h.outputs[&2], out);
        // Continuation: the prompt, exactly its output, and more.
        let mut next = prompt.clone();
        next.extend(&out);
        next.extend(rng.tokens(3, VOCAB));
        h.run_one(request(3, next, g, 6, keyed(1)));
        assert_eq!(h.cached[&3], (14 + 7 - 1) / 4 * 4);
        // Branch: two requests diverging inside the KV past the snapshots below it; the
        // first recomputes, the second resumes at the branch.
        let mut b = prompt[..10].to_vec();
        b.extend(rng.tokens(6, VOCAB));
        h.run_one(request(4, b, g, 5, keyed(1)));
        assert_eq!(h.cached[&4], 0);
        let mut c = prompt[..10].to_vec();
        c.extend(rng.tokens(5, VOCAB));
        h.run_one(request(5, c, g, 5, keyed(1)));
        assert_eq!(h.cached[&5], 8);
        // A short turn after a hit, run whole.
        let mut short = prompt.clone();
        short.push(rng.below(VOCAB as u64) as u32);
        h.run_one(request(6, short, g, 4, keyed(1)));
        assert_eq!(h.cached[&6], 12);
        let sum = h.check_all(speculative);
        assert!(sum.states > 0);
    }
}

pub fn preemption_and_resumes_match_the_oracle<M: Fixture>() {
    for (blocks, buffers) in [(24, 128), (512, 6), (28, 5)] {
        for speculative in [false, true] {
            let k = if speculative { 3 } else { 0 };
            let mut h = Harness::<M>::fixture(blocks, buffers, k, chunked(5, speculative));
            let mut rng = TestRng(blocks as u64 * 7 + buffers as u64);
            for id in 0..8u64 {
                let prompt = rng.var_tokens(3, 18, VOCAB);
                let cache = if id % 3 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8 % 3)
                };
                h.submit(request(id, prompt, params(id), 14, cache));
            }
            h.run();
            h.flush();
            let pressure = h.eng.stats().preemptions
                + h.eng.kv().stripped_states()
                + h.eng.kv().saved_states();
            assert!(
                pressure > 0,
                "blocks {blocks} buffers {buffers}: no pressure"
            );
            h.check_all(speculative);
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

/// A model whose distributions have few outcomes (the sampleable vocabulary narrowed), so
/// drafts are accepted in every pattern from none to all.
fn narrow<M: Fixture>(sampleable: u32, buffers: u32) -> Harness<M> {
    let mut cfg = exec_config(512, buffers, 3);
    cfg.sampleable_vocab_size = sampleable;
    Harness::new(M::fixture(), cfg, sched(true))
}

pub fn drafts_accepted_and_rejected_in_every_pattern_match_the_oracle<M: Fixture>() {
    let mut counts = [0usize; 5];
    for sampleable in [2, 3] {
        let mut h = narrow::<M>(sampleable, 128);
        let mut rng = TestRng(sampleable as u64);
        for id in 0..10u64 {
            let prompt = rng.var_tokens(2, 12, sampleable);
            h.submit(request(id, prompt, params(id), 24, keyed(id as u8)));
        }
        h.run();
        h.flush();
        let sum = h.check_all(true);
        for (c, n) in counts.iter_mut().zip(sum.accepted_counts) {
            *c += n;
        }
        // The engine's counts by depth are the oracle's.
        let stats = h.eng.stats();
        for (d, &(drafted, accepted)) in sum.by_depth.iter().enumerate() {
            assert_eq!(
                stats.drafted_by_depth[d] as usize,
                drafted,
                "depth {}",
                d + 1
            );
            assert_eq!(
                stats.accepted_by_depth[d] as usize,
                accepted,
                "depth {}",
                d + 1
            );
        }
    }
    assert!(
        counts[..4].iter().all(|&n| n > 0),
        "acceptance patterns seen: {counts:?}"
    );
}

/// Greedy output is the same drafted and undrafted, at every acceptance.
pub fn greedy_drafting_equals_plain_decoding<M: Fixture>() {
    for sampleable in [2, 3, SAMPLEABLE] {
        let mut outs = Vec::new();
        for speculative in [false, true] {
            let mut cfg = exec_config(512, 128, if speculative { 3 } else { 0 });
            cfg.sampleable_vocab_size = sampleable;
            let mut h = Harness::new(M::fixture(), cfg, chunked(5, speculative));
            let mut rng = TestRng(11);
            for id in 0..5u64 {
                let prompt = rng.var_tokens(2, 15, sampleable.min(VOCAB));
                h.submit(request(
                    id,
                    prompt,
                    SamplingParams::greedy(),
                    20,
                    keyed(id as u8),
                ));
            }
            h.run();
            let mut o: Vec<_> = h.outputs.clone().into_iter().collect();
            o.sort();
            outs.push(o);
        }
        assert_eq!(outs[0], outs[1], "sampleable {sampleable}");
    }
}

/// Sampled output is the same at every draft width, alone or interleaved, prefilled whole
/// or in chunks of one: a draft is kept only when it equals the target's ordinary sample
/// at its position. Every first proposal is also checked against the dense drafter's
/// sample at its position, and every deeper one against its argmax.
pub fn sampled_drafting_equals_plain_across_widths_batches_and_splits<M: Fixture>() {
    let mut plain = None;
    for width in 0..=3 {
        for chunk in [1, 7] {
            for batched in [false, true] {
                let mut cfg = exec_config(512, 128, width);
                cfg.sampleable_vocab_size = 3;
                let mut h = Harness::new(M::fixture(), cfg, chunked(chunk, width > 0));
                for (id, seed) in [0, 42, u64::MAX].into_iter().enumerate() {
                    let params = SamplingParams::new(1.3, 3, 0.95, 0.05, seed).unwrap();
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
                let outputs: Vec<_> = (0..3).map(|id| h.outputs[&id].clone()).collect();
                assert_eq!(
                    plain.get_or_insert(outputs.clone()),
                    &outputs,
                    "width {width}, chunk {chunk}, batched {batched}"
                );
                let sum = h.check_all(width > 0);
                if width > 0 {
                    assert!(sum.chain_rows > 0, "width {width}: nothing drafted");
                }
            }
        }
    }
}

/// Sampled output is the same at every draft width when requests resume from the prefix
/// cache: a regeneration of the first turn and its continuation hit the stored states,
/// and each produces the undrafted tokens, every draft checked against the oracle.
pub fn sampled_drafting_equals_plain_across_cache_hits<M: Fixture>() {
    let mut plain = None;
    for width in 0..=3 {
        for chunk in [1, 7] {
            let mut cfg = exec_config(512, 128, width);
            cfg.sampleable_vocab_size = 3;
            let mut h = Harness::new(M::fixture(), cfg, chunked(chunk, width > 0));
            let params = SamplingParams::new(1.3, 3, 0.95, 0.05, 9).unwrap();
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
            let sum = h.check_all(width > 0);
            if width > 0 {
                assert!(sum.chain_rows > 0, "width {width}: nothing drafted");
            }
        }
    }
}

/// A stop token or a length limit inside the drafts a step accepted leaves the device past
/// the end of the turn; the continuation point still holds the turn's own state, saved
/// from the slot, and the next turn resumes there exactly.
pub fn an_ending_inside_accepted_drafts_saves_the_turns_own_state<M: Fixture>() {
    let g = SamplingParams::greedy();
    let mut saved = 0;
    for sampleable in [2, 3] {
        for seed in 0..10u64 {
            for stop in [false, true] {
                let mut h = narrow::<M>(sampleable, 64);
                let mut rng = TestRng(seed * 31 + sampleable as u64);
                let prompt = rng.var_tokens(5, 9, sampleable);
                let cut = 4 + (seed % 8) as usize;
                let mut first = request(1, prompt.clone(), g, cut as u32, keyed(1));
                if stop {
                    // Stop on the token the free run ends with, if it is new there.
                    let mut free = Harness::new(
                        M::fixture(),
                        {
                            let mut c = exec_config(512, 64, 0);
                            c.sampleable_vocab_size = sampleable;
                            c
                        },
                        sched(false),
                    );
                    let out = free.run_one(request(1, prompt.clone(), g, cut as u32, keyed(1)));
                    if out[..cut - 1].contains(&out[cut - 1]) {
                        continue;
                    }
                    first.stop_token_ids = vec![out[cut - 1]];
                    first.max_tokens = 40;
                }
                h.run_one(first);
                assert_eq!(h.outputs[&1].len(), cut);
                saved += h.eng.kv().saved_states();
                let mut next = prompt.clone();
                next.extend(&h.outputs[&1]);
                next.extend(rng.tokens(2, sampleable));
                h.run_one(request(2, next, g, 6, keyed(1)));
                let computed = (prompt.len() + cut - 1) as u32;
                assert_eq!(h.cached[&2], computed / 4 * 4, "seed {seed} stop {stop}");
                h.check_all(true);
            }
        }
    }
    assert!(
        saved > 0,
        "no ending fell inside accepted drafts past a boundary"
    );
}

pub fn shedding_under_pressure_ends_as_the_engine_says<M: Fixture>() {
    // One sequence alone in a pool too small for its prompt ends without growing.
    let mut h = Harness::<M>::fixture(6, 8, 3, chunked(4, true));
    h.submit(request(
        1,
        TestRng(12).tokens(18, VOCAB),
        SamplingParams::greedy(),
        30,
        keyed(1),
    ));
    h.run();
    h.flush();
    assert!(matches!(
        h.finished[&1],
        FinishReason::KvExhausted | FinishReason::Length
    ));
    h.check_all(true);
}

/// A request requiring a cached prefix up to a snapshot is admitted and exact; one
/// requiring a token past the hit is refused before anything runs.
pub fn a_required_prefix_resumes_at_a_snapshot_or_is_refused<M: Fixture>() {
    let g = SamplingParams::greedy();
    let mut h = Harness::<M>::fixture(256, 32, 3, sched(true));
    let prompt = TestRng(13).tokens(14, VOCAB);
    h.run_one(request(1, prompt.clone(), g, 5, keyed(1)));
    let mut ok = request(2, prompt.clone(), g, 5, keyed(1));
    ok.required_cached_tokens = 12;
    h.run_one(ok);
    assert_eq!(h.cached[&2], 12);
    let mut too_far = request(3, prompt, g, 5, keyed(1));
    too_far.required_cached_tokens = 13;
    h.run_one(too_far);
    assert_eq!(h.finished[&3], FinishReason::CachedPrefixMissing);
    h.check_all(true);
}

/// The vision placeholders (510 and 511) are tokens like any other when the
/// sampleable vocabulary holds them, as the node's does: in prompts, in drafts' and
/// samples' positions alike, every row embeds them and matches the oracle.
pub fn vision_placeholders_run_as_any_other_token<M: Fixture>() {
    for speculative in [false, true] {
        let mut cfg = exec_config(512, 128, if speculative { 3 } else { 0 });
        cfg.sampleable_vocab_size = 512;
        let mut h = Harness::new(M::fixture(), cfg, chunked(5, speculative));
        let mut rng = TestRng(23 + speculative as u64);
        for id in 0..4u64 {
            let mut prompt = rng.var_tokens(2, 10, VOCAB);
            prompt.insert(1, 510);
            prompt.push(511);
            h.submit(request(id, prompt, params(id), 12, keyed(id as u8)));
        }
        h.run();
        h.flush();
        h.check_all(speculative);
    }
}

/// A truncation keeping layers of one kind only is refused at construction: the recurrent
/// state is the DeltaNet layers', and the tokens are read back from the attention layers'
/// row tags.
pub fn a_model_of_one_layer_kind_is_refused<M: Fixture>() {
    for model in M::of_one_layer_kind() {
        let msg = refusal(model, exec_config(64, 8, 0));
        assert!(msg.contains("both layer kinds"), "{msg}");
    }
}

/// What the executor's construction panics with.
fn refusal<M: Fixture>(model: Arc<M>, cfg: RecurrentExecutorConfig) -> String {
    let build = std::panic::AssertUnwindSafe(|| RecurrentExecutor::new(model, cfg));
    let err = std::panic::catch_unwind(build).expect_err("a refused construction");
    err.downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or_default()
        .to_string()
}

/// Every draft depth runs MTP layer 0, so drafting over a model of two MTP layers is
/// refused at construction, at any draft width; without drafting the model is served.
pub fn drafting_over_more_than_one_mtp_layer_is_refused<M: Fixture>() {
    let two = M::with_two_mtp_layers();
    for k in [1, 2, 3] {
        let msg = refusal(two.clone(), exec_config(64, 8, k));
        assert!(
            msg.contains("one MTP layer, and the model has 2"),
            "{k}: {msg}"
        );
    }
    // Without drafting the extra layer is never read: the target's tokens are the
    // one-layer model's.
    let prompt = TestRng(91).tokens(9, VOCAB);
    let run = |model| {
        Harness::new(model, exec_config(64, 8, 0), sched(false)).run_one(request(
            1,
            prompt.clone(),
            SamplingParams::greedy(),
            6,
            keyed(1),
        ))
    };
    let out = run(two);
    assert_eq!(out.len(), 6);
    assert_eq!(out, run(M::fixture()));
}
