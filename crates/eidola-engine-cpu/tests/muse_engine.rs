//! The Muse executor through the real engine on the committed fixtures, NVFP4 and BF16:
//! the logits at every position every step computed and every produced token equal to the
//! dense reference forward, bit for bit, across chunk sizes, step budgets, interleavings,
//! prefix hits, preemption and sequences past the window, without drafting and drafting.

mod muse_common;

use std::sync::Arc;

use eidola_engine::engine::{CacheScope, FinishReason, SchedulerConfig};
use eidola_engine::sampling::{Logits, SamplingParams, argmax};
use eidola_engine::spec::{AttentionKind, Bucket};
use eidola_engine_cpu::muse::{MuseCpuExecutor, MuseCpuExecutorConfig, RowRecord};
use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::load_drafter;
use muse_common::*;

/// The fixtures' golden sequence, four windows long with an image placeholder in it, gives
/// the released model code's logits at every position, whatever the chunking.
#[test]
fn the_golden_sequence_gives_the_released_codes_logits() {
    for (name, model) in FIXTURES.into_iter().zip(fixtures()) {
        let dir = fixture_dir(name);
        let golden = WeightSet::open_files(&[dir.join("golden.safetensors")]).unwrap();
        let ids = golden.get("tokens").unwrap().to_i64("tokens").unwrap();
        let tokens: Vec<u32> = ids.into_iter().map(|t| t as u32).collect();
        assert!(tokens.contains(&IMAGE));
        let want = golden.get("logits").unwrap().to_f32("logits").unwrap();
        let vocab = model.config().vocab_size;
        for chunk in [1, 7, 256] {
            let rig = undrafted(model.clone());
            let mut h = rig.harness(exec_config(64, 64), chunked(chunk));
            let g = SamplingParams::greedy();
            h.run_one(request(1, tokens.clone(), g, 1, CacheScope::Private));
            let mut seen = 0;
            for (pos, l) in h.records.iter().flat_map(|r| &r.target_logits) {
                let at = *pos as usize * vocab;
                assert_eq!(bits(l), bits(&want[at..at + vocab]), "{name} at {pos}");
                seen += 1;
            }
            assert_eq!(seen, tokens.len());
        }
    }
}

#[test]
fn requests_match_the_reference_at_every_chunking() {
    for rig in rigs() {
        for chunk in [1, 3, 4, 5, 15, 16, 17, 256] {
            let mut h = rig.harness(exec_config(512, 256), chunked(chunk));
            let mut rng = TestRng(chunk as u64);
            for id in 0..6 {
                let prompt = rng.var_tokens(1, 60, VOCAB);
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
            assert!(h.finished.values().all(|f| *f == FinishReason::Length));
            assert!(h.check_all().rows > 0);
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

#[test]
fn interleaved_rows_under_any_budget_match_the_reference() {
    for rig in rigs() {
        for budget in [8, 13, 64] {
            let mut s = chunked(5);
            // A step holds at least one decode row.
            s.max_batched_tokens = budget.max(1 + rig.drafts);
            s.max_seqs = 8;
            let mut h = rig.harness(exec_config(512, 256), s);
            let mut rng = TestRng(budget as u64);
            for id in 0..8u64 {
                let prompt = rng.var_tokens(2, 40, VOCAB);
                h.submit(request(id, prompt, params(id), 12, keyed(id as u8)));
                if id % 3 == 2 {
                    h.step();
                    h.now += 1;
                }
            }
            h.run();
            h.flush();
            assert!(h.check_all().records > 8);
        }
    }
}

/// A request's logits at every position and its output are the same bits alone and beside
/// others, which put it in another slot, other blocks and another row of the step.
#[test]
fn a_row_does_not_depend_on_its_batch_mates() {
    for rig in rigs() {
        let prompt = TestRng(7).tokens(37, VOCAB);
        let g = SamplingParams::greedy();
        let run = |mates: u64| {
            let mut h = rig.harness(exec_config(512, 256), chunked(6));
            let mut rng = TestRng(8 + mates);
            for id in 10..10 + mates {
                let n = 3 + rng.below(40) as usize;
                let mate = rng.tokens(n, VOCAB);
                h.submit(request(id, mate, params(id), 30, keyed(id as u8)));
            }
            if mates > 0 {
                h.step();
            }
            h.submit(request(1, prompt.clone(), g, 10, CacheScope::Private));
            h.run();
            let all = [&prompt[..], &h.outputs[&1]].concat();
            let host = |r: &RowRecord| r.tokens[..(r.context_len + r.num_tokens) as usize].to_vec();
            let mine = h.records.iter().filter(|r| all.starts_with(&host(r)));
            let slot = mine.clone().next().unwrap().slot;
            let logits: Vec<(u32, Vec<u32>)> = (mine.clone())
                .flat_map(|r| r.target_logits.iter().map(|(p, l)| (*p, bits(l))))
                .collect();
            let drafted: Vec<_> = mine
                .map(|r| (r.block.clone(), r.produced.clone()))
                .collect();
            (h.outputs[&1].clone(), logits, slot, drafted)
        };
        let alone = run(0);
        if rig.drafts == 0 {
            assert_eq!(alone.1.len(), 37 + 10 - 1);
        }
        for mates in [1, 4, 9] {
            let beside = run(mates);
            assert_ne!(beside.2, alone.2, "another slot");
            assert!(
                (&beside.0, &beside.1) == (&alone.0, &alone.1),
                "{mates} batch-mates changed a row"
            );
            assert!(beside.3 == alone.3, "{mates} batch-mates changed a draft");
        }
    }
}

/// A hit at each retained point resumes exactly: regeneration, continuation, and the
/// branch of two prompts that share a prefix longer than the window.
#[test]
fn prefix_hits_match_the_reference() {
    let g = SamplingParams::greedy();
    for rig in rigs() {
        for chunk in [5, 256] {
            let mut h = rig.harness(exec_config(512, 256), chunked(chunk));
            let mut rng = TestRng(9);
            let prompt = rng.tokens(42, VOCAB);
            let out = h.run_one(request(1, prompt.clone(), g, 7, keyed(1)));
            let again = h.run_one(request(2, prompt.clone(), g, 7, keyed(1)));
            assert_eq!((h.cached[&2], again), (40, out.clone()));
            let next = [&prompt[..], &out, &rng.tokens(3, VOCAB)].concat();
            h.run_one(request(3, next, params(1), 6, keyed(1)));
            assert_eq!(h.cached[&3], 48);
            for (id, hit) in [(4, 0), (5, 28)] {
                let fork = [&prompt[..30], &rng.tokens(6, VOCAB)].concat();
                h.run_one(request(id, fork, params(id), 5, keyed(1)));
                assert_eq!(h.cached[&id], hit, "fork {id}");
            }
            // Another key, and none, find nothing.
            h.run_one(request(6, prompt.clone(), g, 7, keyed(2)));
            h.run_one(request(7, prompt, g, 7, CacheScope::Private));
            assert_eq!((h.cached[&6], h.cached[&7]), (0, 0));
            h.check_all();
        }
    }
}

/// Sequences of many windows through a sliding pool that holds only the live window, the
/// block after it, three retained windows and a step's blocks: no preemption, every retained
/// point still a hit, and a global layer still reading its first position.
#[test]
fn sequences_far_past_the_window_run_through_a_small_sliding_pool() {
    let g = SamplingParams::greedy();
    for rig in rigs() {
        // ⌈15 / 4⌉ + 1 blocks a window.
        let pool = 1 + (4 * 5 + 1) + 64 / 4;
        let mut h = rig.harness(exec_config(512, pool), chunked(64));
        let mut rng = TestRng(60);
        let prompt = rng.tokens(330, VOCAB);
        let out = h.run_one(request(1, prompt.clone(), g, 30, keyed(1)));
        let next = [&prompt[..], &out, &rng.tokens(70, VOCAB)].concat();
        h.run_one(request(2, next, g, 20, keyed(1)));
        assert_eq!(h.cached[&2], (330 + 30 - 1) / 4 * 4);
        h.run_one(request(3, prompt, g, 30, keyed(1)));
        assert_eq!(h.cached[&3], 328);
        assert_eq!(h.eng.stats().preemptions, 0);
        h.check_all();
    }
}

/// The released window, 2,048 positions, over the fixture's weights (no tensor's shape
/// depends on it): a sequence that crosses it and resumes past it equals the reference, and
/// its two retained points share the blocks their windows have in common.
#[test]
fn a_window_of_2048_positions_matches_the_reference() {
    let model = load("muse_tiny_bf16", |mut c| {
        c.attention.window = 2048;
        c
    });
    let mut cfg = exec_config(34, 1 + (4 * 17 + 1) + 2);
    cfg.block_size = 128;
    cfg.max_model_len = 4096;
    cfg.num_state_slots = 1;
    cfg.buckets = vec![Bucket {
        max_seqs: 1,
        max_tokens: 256,
    }];
    let mut s = chunked(200);
    s.max_seqs = 1;
    // The drafter's window is its own: 2,048 too.
    let mut drafter = load_drafter(&fixture_dir("muse_tiny_bf16").join("drafter"), &model).unwrap();
    drafter.weights.config.attention.window = 2048;
    drafter.weights.config.block_size = 16;
    let drafting = Rig {
        model: model.clone(),
        drafter: Some(Arc::new(drafter)),
        drafts: 15,
    };
    for rig in [undrafted(model), drafting] {
        crosses_a_window_of_2048(&rig, cfg.clone(), s.clone());
    }
}

fn crosses_a_window_of_2048(rig: &Rig, cfg: MuseCpuExecutorConfig, s: SchedulerConfig) {
    let mut h = rig.harness(cfg, s);
    assert_eq!(
        h.spec.kv_groups[SLIDING as usize].attention,
        AttentionKind::Sliding { window: 2048 }
    );
    let g = SamplingParams::greedy();
    let prompt = TestRng(70).tokens(2400, VOCAB);
    let out = h.run_one(request(1, prompt.clone(), g, 300, keyed(1)));
    // The points are at 18 and 21 blocks, and each needs the 16 blocks before it.
    assert_eq!(h.held(GLOBAL), 21);
    for window in rig.groups().skip(1) {
        assert_eq!(h.held(window), 16 + 3);
    }
    let next = [&prompt[..], &out, &[1, 2, 3]].concat();
    h.run_one(request(2, next, params(1), 4, keyed(1)));
    assert_eq!(h.cached[&2], 21 * 128);
    h.run_one(request(3, prompt, g, 4, keyed(1)));
    assert_eq!(h.cached[&3], 18 * 128);
    assert_eq!(h.outputs[&3], out[..4]);
    assert!(h.check_all().rows > 2700);
}

/// Logits at the soft cap tie, and a greedy choice takes the lowest id among them: both
/// where equal head rows tie and where the cap alone makes rows equal whose logits before
/// it have another, higher id on top.
#[test]
fn greedy_ties_at_the_soft_cap_go_to_the_lower_id() {
    for rig in rigs() {
        let model = &rig.model;
        let cap = model.config().logit_cap;
        let mut h = rig.harness(exec_config(512, 256), chunked(256));
        let mut rng = TestRng(80);
        for id in 0..24 {
            let prompt = rng.var_tokens(1, 30, VOCAB);
            let g = SamplingParams::greedy();
            h.submit(request(id, prompt, g, 12, CacheScope::Private));
        }
        h.run();
        let (mut tied, mut made_by_the_cap) = (0, 0);
        for r in h.records.iter().filter(|r| !r.produced.is_empty()) {
            let p = r.context_len + r.num_tokens - 1;
            let (pos, capped) = r.target_logits.iter().find(|(pos, _)| *pos == p).unwrap();
            let top = capped.iter().copied().fold(f32::MIN, f32::max);
            let at_top: Vec<u32> = (0..SAMPLEABLE)
                .filter(|&t| capped[t as usize] == top)
                .collect();
            assert_eq!(r.produced[0], at_top[0]);
            if top == cap && at_top.len() > 1 {
                tied += 1;
                let dense = h.oracle().run(&r.tokens).unwrap();
                let raw = model.raw_logits(&dense.normed.select_rows(&[*pos as usize]));
                let before = argmax(Logits::new(raw.row(0), SAMPLEABLE));
                made_by_the_cap += usize::from(before > at_top[0]);
            }
        }
        assert!(tied > 0 && made_by_the_cap > 0);
        h.check_all();
    }
}

#[test]
fn preemption_and_resumes_match_the_reference() {
    for rig in rigs() {
        // Short of global blocks, then of sliding ones.
        for (blocks, window_blocks) in [(31, 256), (512, 17)] {
            let cfg = exec_config(blocks, window_blocks);
            let mut h = rig.harness(cfg, chunked(11));
            let mut rng = TestRng(blocks as u64);
            for id in 0..8u64 {
                let prompt = rng.var_tokens(20, 40, VOCAB);
                let cache = if id % 3 == 0 {
                    CacheScope::Private
                } else {
                    keyed(id as u8 % 3)
                };
                h.submit(request(id, prompt, params(id), 18, cache));
            }
            h.run();
            h.flush();
            assert!(h.eng.stats().preemptions > 0, "{blocks} {window_blocks}");
            h.check_all();
            assert_eq!(h.eng.kv_keys_held(), 0);
        }
    }
}

/// Head rows past the sampleable vocabulary are computed and never chosen.
#[test]
fn padded_head_rows_are_never_sampled() {
    for rig in rigs() {
        let mut cfg = exec_config(256, 128);
        // The fixtures' tied rows 7 and 11 win most positions; neither may be chosen.
        cfg.sampleable_vocab_size = 7;
        let mut h = rig.harness(cfg, chunked(256));
        let mut rng = TestRng(61);
        for id in 0..6 {
            let prompt = rng.var_tokens(2, 12, 7);
            h.submit(request(id, prompt, params(id), 8, CacheScope::Private));
        }
        h.run();
        assert!(h.outputs.values().flatten().all(|&t| t < 7));
        let past = |l: &[f32]| argmax(Logits::new(l, SAMPLEABLE)) >= 7;
        let rows = h.records.iter().flat_map(|r| &r.target_logits);
        assert!(rows.filter(|(_, l)| past(l)).count() > 0);
        h.check_all();
    }
}

#[test]
fn a_length_past_the_models_positions_is_refused() {
    let model = load("muse_tiny_bf16", |c| c);
    let positions = model.config().max_position_embeddings as u32;
    let build = |max_model_len| {
        let cfg = MuseCpuExecutorConfig {
            max_model_len,
            ..exec_config(8, 8)
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MuseCpuExecutor::new(model.clone(), None, cfg);
        }))
    };
    assert!(build(positions).is_ok());
    let err = build(positions + 1).expect_err("a refused construction");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("and the model has"), "{msg}");
}

#[test]
fn a_model_of_one_layer_kind_is_refused() {
    let model = load("muse_tiny_bf16", |c| c.truncated(1).unwrap());
    let build =
        std::panic::AssertUnwindSafe(|| MuseCpuExecutor::new(model, None, exec_config(8, 8)));
    let err = std::panic::catch_unwind(build).expect_err("a refused construction");
    let msg = err.downcast_ref::<&str>().copied().unwrap_or_default();
    assert!(msg.contains("both layer kinds"), "{msg}");
}

#[test]
#[ignore = "every draft width: see AGENTS.md"]
fn every_draft_width() {
    at_every_width(tests![
        requests_match_the_reference_at_every_chunking,
        interleaved_rows_under_any_budget_match_the_reference,
        a_row_does_not_depend_on_its_batch_mates,
        prefix_hits_match_the_reference,
        sequences_far_past_the_window_run_through_a_small_sliding_pool,
        greedy_ties_at_the_soft_cap_go_to_the_lower_id,
        preemption_and_resumes_match_the_reference,
        padded_head_rows_are_never_sampled,
    ]);
}
