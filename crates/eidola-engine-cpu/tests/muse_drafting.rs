//! Drafting with the Muse block drafter through the real engine: what a request emits is
//! the same at every draft width and whatever the drafts are, a draft is the same at every
//! width and depends on its own request alone, and the KV both leave is the same. The other
//! Muse suites draft too, and hold each drafted block to the reference drafter over the dense
//! forward's streams.

mod muse_common;

use std::collections::BTreeMap;
use std::sync::Arc;

use eidola_engine::engine::{CacheScope, FinishReason};
use eidola_engine::executor::Executor;
use eidola_engine::sampling::{Logits, SamplingParams, argmax, processed_probs};
use eidola_engine_cpu::muse::{MuseCpuExecutor, MuseCpuExecutorConfig, ReplaceDrafts};
use eidola_engine_model::muse::{DrafterWeights, MuseDrafter, load_drafter};
use muse_common::*;

/// Every width of the fixtures' block and some of a block of the released 16 rows; each
/// list starts undrafted.
const WIDTHS: [(usize, &[u32]); 2] = [(8, &[0, 1, 2, 3, 4, 5, 6, 7]), (16, &[0, 3, 7, 15])];

/// Both fixtures' rigs, one list a model and block, undrafted first.
fn by_model() -> Vec<Vec<Rig>> {
    (WIDTHS.iter())
        .flat_map(|(block, widths)| {
            (drafting(*block, widths).chunks(widths.len()))
                .map(<[Rig]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Greedy and sampled requests, one after another from the cache and together, past the
/// window and in small pools, emit the same at every width.
#[test]
fn every_width_emits_the_same_tokens() {
    for rigs in by_model() {
        let run = |rig: &Rig| {
            let mut h = rig.harness(exec_config(90, 60), chunked(9));
            let mut rng = TestRng(5);
            let shared = rng.tokens(33, VOCAB);
            for id in 0..9u64 {
                let prompt = [&shared[..], &rng.var_tokens(1, 9, VOCAB)].concat();
                let cache = if id % 4 == 3 {
                    CacheScope::Private
                } else {
                    keyed(1)
                };
                h.submit(request(id, prompt, params(id), 25, cache));
                if id < 2 {
                    h.run();
                }
            }
            h.run();
            h.flush();
            let s = h.eng.stats();
            assert!(s.prefix_hit_tokens > 0);
            assert_eq!(s.drafted > 0, rig.drafts > 0);
            h.check_all();
            (0..9).map(|id| h.outputs[&id].clone()).collect::<Vec<_>>()
        };
        let want = run(&rigs[0]);
        for rig in &rigs[1..] {
            assert_eq!(run(rig), want, "{} drafts", rig.drafts);
        }
    }
}

/// Draft `i` after a prefix is the same token at every width: the drafter's block does not
/// depend on how much of it a step asks for.
#[test]
fn a_draft_is_the_same_at_every_width() {
    for rigs in by_model() {
        let mut seen: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
        let mut compared = 0;
        // The widest first, so every other is a prefix of it.
        for rig in rigs[1..].iter().rev() {
            let mut h = rig.harness(exec_config(256, 128), chunked(64));
            for id in 0..4 {
                let prompt = TestRng(id).tokens(21, VOCAB);
                h.submit(request(id, prompt, params(id), 20, CacheScope::Private));
            }
            h.run();
            for r in h.records.iter().filter(|r| !r.drafts.is_empty()) {
                let host = r.tokens[..(r.context_len + r.num_tokens) as usize].to_vec();
                match seen.get(&host) {
                    Some(wider) => {
                        assert!(wider.starts_with(&r.drafts), "{} drafts", rig.drafts);
                        compared += 1;
                    }
                    None => drop(seen.insert(host, r.drafts.clone())),
                }
            }
        }
        assert!(compared > 50, "{compared}");
    }
}

/// A request's drafts are the same whatever the chunks its prompt ran in, beside others with
/// seeds of their own, and after a prefix hit; with another seed they are others.
#[test]
fn a_requests_drafts_depend_on_it_alone() {
    for rig in rigs().into_iter().filter(|r| r.drafts > 0) {
        let prompt = TestRng(50).tokens(38, VOCAB);
        let drafted = |h: &Harness, id: u64| -> Vec<(u32, Vec<u32>)> {
            let all = [&prompt[..], &h.outputs[&id]].concat();
            (h.records.iter())
                .filter(|r| !r.drafts.is_empty() && r.sampling == h.prompts[&id].1)
                .filter(|r| all.starts_with(&r.tokens[..(r.context_len + r.num_tokens) as usize]))
                .map(|r| (r.context_len, r.drafts.clone()))
                .collect()
        };
        let run = |p: SamplingParams, chunk: u32, mates: u64| {
            let mut h = rig.harness(exec_config(512, 256), chunked(chunk));
            let mut rng = TestRng(51);
            for id in 10..10 + mates {
                let mate = rng.var_tokens(3, 30, VOCAB);
                h.submit(request(id, mate, params(id), 40, CacheScope::Private));
            }
            if mates > 0 {
                h.step();
            }
            h.submit(request(1, prompt.clone(), p, 24, keyed(1)));
            h.run();
            let cold = drafted(&h, 1);
            h.records.clear();
            h.submit(request(2, prompt.clone(), p, 24, keyed(1)));
            h.run();
            assert_eq!(h.cached[&2], 36);
            assert_eq!(drafted(&h, 2), cold, "after a hit");
            cold
        };
        for p in [params(1), params(2)] {
            let want = run(p, 64, 0);
            assert!(want.len() > 1);
            for (chunk, mates) in [(3, 0), (11, 0), (64, 5), (7, 5)] {
                assert_eq!(run(p, chunk, mates), want, "chunk {chunk}, {mates} others");
            }
            assert_ne!(run(p.with_seed(77), 64, 0), want);
        }
    }
}

/// What a request emits undrafted, `extra` tokens past the `max` asked for.
fn truth(rig: &Rig, prompt: &[u32], p: SamplingParams, max: u32, extra: u32) -> Vec<u32> {
    let rig = undrafted(rig.model.clone());
    let mut h = rig.harness(exec_config(32, 32), chunked(64));
    h.run_one(request(
        1,
        prompt.to_vec(),
        p,
        max + extra,
        CacheScope::Private,
    ))
}

/// Drafts that are right up to a depth and wrong there, for every depth from none to all,
/// keep exactly as many tokens as are right and change no output.
#[test]
fn drafts_wrong_at_any_depth_change_only_the_step_count() {
    for rig in by_model().into_iter().flatten().filter(|r| r.drafts > 0) {
        for seed in 0..2u64 {
            let (prompt, p) = (TestRng(seed).tokens(19, VOCAB), params(seed));
            let want = truth(&rig, &prompt, p, 40, 16);
            let all = Arc::new([&prompt[..], &want].concat());
            for right in 0..=rig.drafts {
                let known = all.clone();
                let replace: ReplaceDrafts = Box::new(move |host, drafts| {
                    assert!(known.starts_with(host), "a rejected draft stayed");
                    (0..drafts.len() as u32)
                        .map(|i| {
                            let t = known[host.len() + i as usize];
                            if i == right { (t + 1) % SAMPLEABLE } else { t }
                        })
                        .collect()
                });
                let cfg = exec_config(32, 32);
                let mut h = rig.replacing(cfg, chunked(64), Some(replace));
                let out = h.run_one(request(1, prompt.clone(), p, 40, CacheScope::Private));
                assert_eq!(out, want[..40], "{right} of {} right", rig.drafts);
                for r in h.records.iter().filter(|r| !r.drafts.is_empty()) {
                    assert_eq!(r.produced.len() as u32, right + 1);
                }
                // The first token comes of the prompt's step.
                let steps = 39u32.div_ceil(right + 1);
                assert_eq!(h.eng.stats().forward_steps, u64::from(1 + steps));
                h.check_all();
            }
        }
    }
}

/// The other id of a tie at the soft cap is as likely as the chosen one, and as wrong.
#[test]
fn the_other_id_of_a_tie_is_rejected() {
    let g = SamplingParams::greedy();
    for rig in rigs().into_iter().filter(|r| r.drafts > 0) {
        let mut rejected = 0;
        for seed in 0..6 {
            let prompt = TestRng(80 + seed).tokens(12, VOCAB);
            let want = truth(&rig, &prompt, g, 30, 16);
            let all = [&prompt[..], &want].concat();
            let model = rig.model.clone();
            let logits = {
                let h = undrafted(model).harness(exec_config(8, 8), chunked(8));
                h.oracle().run(&all).unwrap().logits
            };
            // Per position, the highest id that ties with the one chosen there.
            let other: Vec<u32> = (0..all.len())
                .map(|pos| {
                    let row = logits.row(pos);
                    let best = argmax(Logits::new(row, SAMPLEABLE));
                    let tied = |t: &u32| row[*t as usize] == row[best as usize];
                    (0..SAMPLEABLE).rev().find(tied).unwrap()
                })
                .collect();
            let replace: ReplaceDrafts = Box::new(move |host, drafts| {
                let p = host.len() - 1;
                other[p..p + drafts.len()].to_vec()
            });
            let mut h = rig.replacing(exec_config(256, 128), chunked(64), Some(replace));
            let out = h.run_one(request(1, prompt, g, 30, CacheScope::Private));
            assert_eq!(out, want[..30]);
            rejected += (h.records.iter())
                .filter(|r| !r.drafts.is_empty() && r.drafts[0] != r.produced[0])
                .count();
        }
        assert!(rejected > 0, "no tie among the drafts");
    }
}

/// After the same output, the KV of every target block is the same bytes with drafting and
/// without.
#[test]
fn drafting_leaves_the_same_target_kv() {
    let g = SamplingParams::greedy();
    for rigs in by_model() {
        let images = |rig: &Rig| {
            let mut h = rig.harness(exec_config(128, 64), chunked(64));
            let prompt = TestRng(3).tokens(22, VOCAB);
            let out = h.run_one(request(1, prompt.clone(), g, 31, keyed(1)));
            // A continuation maps the blocks back, in plaintext; its first step is a
            // prompt's, which drafts nothing.
            let next = [&prompt[..], &out, &[1, 2, 3, 4, 5]].concat();
            h.submit(request(2, next, g, 4, keyed(1)));
            h.step();
            let x = h.eng.executor();
            let mut images: Vec<(u32, Vec<u32>)> = (h.eng.kv().sequence_blocks().into_iter())
                .filter(|&(g, _)| g != DRAFTER)
                .map(|(g, b)| (g, x.block_image(g, b)))
                .collect();
            images.sort();
            h.run();
            assert_eq!(h.cached[&2], 52);
            images
        };
        let want = images(&rigs[0]);
        assert!(want.len() > 13);
        for rig in &rigs[1..] {
            assert!(images(rig) == want, "{} drafts: another KV", rig.drafts);
        }
    }
}

/// From a prompt of one token, up to the model length, to a stop token or an output limit
/// inside a run of kept drafts, and with few emittable ids, every width ends alike.
#[test]
fn the_edges_of_a_sequence_are_the_same_at_every_width() {
    for rigs in by_model() {
        let run = |rig: &Rig| {
            let mut ends = Vec::new();
            for seed in 0..2u64 {
                let (prompt, p) = (TestRng(seed + 20).tokens(9, 7), params(seed));
                let want = truth(rig, &prompt, p, 30, 16);
                // Every draft right, so runs of kept drafts are as long as they can be.
                let right = |prompt: &[u32], want: &[u32]| -> ReplaceDrafts {
                    let all = [prompt, want].concat();
                    Box::new(move |host, drafts| {
                        all[host.len()..host.len() + drafts.len()].to_vec()
                    })
                };
                // A stop token at every depth of a run.
                for at in 3..20 {
                    let cfg = exec_config(32, 32);
                    let mut h = rig.replacing(cfg, chunked(64), Some(right(&prompt, &want)));
                    let mut r = request(1, prompt.clone(), p, 30, CacheScope::Private);
                    r.stop_token_ids = vec![want[at]];
                    ends.push((h.run_one(r), h.finished[&1]));
                    assert_eq!(ends.last().unwrap().1, FinishReason::Stop);
                }
                for max in 1..20 {
                    let cfg = exec_config(32, 32);
                    let mut h = rig.replacing(cfg, chunked(64), Some(right(&prompt, &want)));
                    let r = request(1, prompt.clone(), p, max, CacheScope::Private);
                    ends.push((h.run_one(r), h.finished[&1]));
                }
                // The model length, every distance past the prompt.
                for len in 10..28 {
                    let mut cfg = exec_config(32, 32);
                    cfg.max_model_len = len;
                    let mut h = rig.replacing(cfg, chunked(64), Some(right(&prompt, &want)));
                    let max = len - prompt.len() as u32;
                    let r = request(1, prompt.clone(), p, max, CacheScope::Private);
                    ends.push((h.run_one(r), h.finished[&1]));
                }
                // One token, and the drafter's own drafts among seven ids.
                let mut cfg = exec_config(32, 32);
                cfg.sampleable_vocab_size = 7;
                let mut h = rig.harness(cfg, chunked(64));
                let r = request(1, prompt[..1].to_vec(), p, 30, CacheScope::Private);
                ends.push((h.run_one(r), h.finished[&1]));
                assert!(h.records.iter().flat_map(|r| &r.drafts).all(|&t| t < 7));
                h.check_all();
            }
            ends
        };
        let want = run(&rigs[0]);
        for rig in &rigs[1..] {
            assert!(run(rig) == want, "{} drafts", rig.drafts);
        }
    }
}

/// A request cancelled between two drafted steps leaves nothing, and its neighbour's
/// output alone.
#[test]
fn a_cancelled_neighbour_changes_nothing() {
    for rig in rigs().into_iter().filter(|r| r.drafts > 0) {
        let prompt = TestRng(40).tokens(17, VOCAB);
        let want = truth(&rig, &prompt, params(1), 24, 0);
        for after in 1..5 {
            let mut h = rig.harness(exec_config(256, 128), chunked(64));
            h.submit(request(
                1,
                prompt.clone(),
                params(1),
                24,
                CacheScope::Private,
            ));
            let other = TestRng(41).tokens(23, VOCAB);
            h.submit(request(2, other, params(0), 60, keyed(2)));
            for _ in 0..after {
                h.step();
            }
            if h.eng.cancel(2, h.now).is_some() {
                h.finished.insert(2, FinishReason::Cancelled);
            }
            h.run();
            h.flush();
            assert_eq!(h.outputs[&1], want);
            h.check_all();
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

/// The message an executor of `rig` is refused with.
fn refused(rig: Rig, cfg: MuseCpuExecutorConfig) -> String {
    let build = std::panic::AssertUnwindSafe(|| MuseCpuExecutor::new(rig.model, rig.drafter, cfg));
    let err = std::panic::catch_unwind(build).expect_err("a refused construction");
    err.downcast_ref::<String>().cloned().unwrap_or_default()
}

#[test]
fn a_width_past_the_drafters_block_is_refused() {
    let refused = |drafter: bool, draft_tokens| {
        let mut rig = drafting(8, &[1]).remove(0);
        rig.drafter = rig.drafter.filter(|_| drafter);
        let cfg = MuseCpuExecutorConfig {
            draft_tokens,
            ..exec_config(8, 8)
        };
        refused(rig, cfg)
    };
    assert!(refused(true, 8).contains("the drafter's block holds 7"));
    assert!(refused(false, 1).contains("the drafter's block holds 0"));
}

/// The fixture `name` with its drafter changed.
fn redrafted(name: &str, change: impl FnOnce(&mut DrafterWeights)) -> Rig {
    let model = load(name, |c| c);
    let mut weights = load_drafter(&fixture_dir(name).join("drafter"), &model)
        .unwrap()
        .weights;
    change(&mut weights);
    Rig {
        model,
        drafter: Some(Arc::new(MuseDrafter::new(weights))),
        drafts: 7,
    }
}

#[test]
fn a_drafter_the_model_cannot_serve_is_refused() {
    let rig = drafting(8, &[1]).remove(0);
    let cfg = |sampleable_vocab_size| MuseCpuExecutorConfig {
        draft_tokens: 1,
        sampleable_vocab_size,
        ..exec_config(8, 8)
    };
    let top_k = rig.drafter.as_ref().unwrap().config().top_k as u32;
    assert!(refused(rig.clone(), cfg(top_k - 1)).contains("keeps 4 candidates of 3"));
    MuseCpuExecutor::new(rig.model.clone(), rig.drafter.clone(), cfg(top_k));
    let other = "the drafter's vocabulary and width are not the model's";
    let wider = redrafted(FIXTURES[0], |w| w.config.vocab_size += 1);
    assert!(refused(wider, cfg(SAMPLEABLE)).contains(other));
    let wider = redrafted(FIXTURES[0], |w| w.config.hidden_size += 1);
    assert!(refused(wider, cfg(SAMPLEABLE)).contains(other));
}

/// A drafter's heads may be of another width than the model's: here twice as many of half
/// the width.
#[test]
fn the_drafters_heads_keep_their_own_width() {
    for name in FIXTURES {
        let rig = redrafted(name, |w| {
            let a = &mut w.config.attention;
            a.head_dim /= 2;
            a.num_q_heads *= 2;
            a.num_kv_heads *= 2;
            a.softmax_scale = (a.head_dim as f64).powf(-0.5) as f32;
            for l in &mut w.layers {
                l.q_norm.truncate(a.head_dim);
                l.k_norm.truncate(a.head_dim);
            }
        });
        let a = rig.drafter.as_ref().unwrap().config().attention.clone();
        let (heads, half) = (a.num_kv_heads, a.head_dim as u32);
        assert_eq!(a.head_dim * 2, rig.model.config().attention.head_dim);
        let mut h = rig.harness(exec_config(90, 60), chunked(9));
        let group = &h.eng.executor().spec().kv_groups[DRAFTER as usize];
        assert_eq!(
            (group.num_kv_heads, group.head_dim_qk, group.head_dim_v),
            (heads as u32, half, half)
        );
        for id in 0..3 {
            let prompt = TestRng(id).tokens(21, VOCAB);
            h.submit(request(id, prompt, params(id), 12, CacheScope::Private));
        }
        h.run();
        assert!(h.eng.stats().drafted > 0);
        h.check_all();
    }
}

/// What the suites hold a path to is the sampler's own distribution, bit for bit.
#[test]
fn the_expected_path_draws_from_the_samplers_distribution() {
    let mut rng = TestRng(11);
    let ids: Vec<u32> = (0..16).collect();
    for i in 0..2000 {
        let scores: Vec<f32> = (rng.tokens(16, 1 << 16).iter())
            .map(|&x| x as f32 / 8192.0)
            .collect();
        for p in [
            SamplingParams::random(0.9, i).unwrap(),
            SamplingParams::new(0.7, 3, 1.0, 0.0, i).unwrap(),
        ] {
            let want = processed_probs(Logits::new(&scores, 16), &p);
            let got = expected_probs(&ids, &scores, &p);
            for (id, want) in ids.iter().zip(want) {
                let got = got.get(id).copied().unwrap_or(0.0);
                assert_eq!(got.to_bits(), want.to_bits(), "{p:?} id {id}");
            }
        }
    }
}

#[test]
#[ignore = "every draft width: see AGENTS.md"]
fn every_draft_width() {
    at_every_width(tests![
        every_width_emits_the_same_tokens,
        a_draft_is_the_same_at_every_width,
        a_requests_drafts_depend_on_it_alone,
        drafts_wrong_at_any_depth_change_only_the_step_count,
        the_other_id_of_a_tie_is_rejected,
        drafting_leaves_the_same_target_kv,
        the_edges_of_a_sequence_are_the_same_at_every_width,
        a_cancelled_neighbour_changes_nothing,
    ]);
}
