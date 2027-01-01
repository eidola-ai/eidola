//! The Muse CPU executor on the released NVFP4 checkpoint, cut to its first four layers
//! (three sliding and the first global one), through the real engine (ignored: needs the
//! checkpoint).
//!
//!     EIDOLA_MUSE_DIR=<dir> cargo test -p eidola-engine-cpu --test muse_real -- \
//!         --ignored --nocapture
//!
//! Every checkpoint file is checked against its recorded upstream hash before anything
//! loads. Prompts are arbitrary ids: what is checked is that every row's logits equal the
//! dense forward's bit for bit at the released sizes, over chunks that cut blocks, two
//! rows a step and a prefix hit. The sequences are short of the window, which the fixtures
//! cross. With its drafter too (`EIDOLA_MUSE_DRAFTER_DIR`), which reads those four layers in
//! place of the five it was trained on: its drafts are poor and its sizes the released ones.

mod muse_common;
#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::sync::Arc;

use eidola_engine::engine::CacheScope;
use eidola_engine::sampling::SamplingParams;
use eidola_engine_cpu::muse::ReplaceDrafts;
use muse_common::*;

#[test]
#[ignore = "needs the released checkpoint (EIDOLA_MUSE_DIR)"]
fn four_released_layers_match_the_reference_through_the_engine() {
    let model = Arc::new(muse_upstream::model(4));
    let vocab = model.config().vocab_size as u32;
    let mut cfg = exec_config(64, 64);
    cfg.num_state_slots = 2;
    cfg.sampleable_vocab_size = vocab;
    let mut s = chunked(7);
    s.max_seqs = 2;
    let mut h = undrafted(model).harness(cfg, s);
    let mut rng = TestRng(1);
    // Below the special tokens.
    let prompts = [rng.tokens(37, 200_000), rng.tokens(22, 200_000)];
    for (id, prompt) in prompts.iter().enumerate() {
        let id = id as u64;
        h.submit(request(id, prompt.clone(), params(id), 5, keyed(1)));
    }
    h.run();
    h.flush();
    let again = h.run_one(request(
        9,
        prompts[0].clone(),
        SamplingParams::greedy(),
        3,
        keyed(1),
    ));
    assert_eq!((h.cached[&9], again.len()), (36, 3));
    println!("{:?}", h.check_all());
}

#[test]
#[ignore = "needs the released checkpoint and its drafter"]
fn four_released_layers_draft_as_the_reference_and_emit_the_same() {
    let model = Arc::new(muse_upstream::model(4));
    let vocab = model.config().vocab_size as u32;
    let mut whole = model.config().clone();
    whole.layers.resize(52, whole.layers[0]);
    let mut drafter = muse_upstream::drafter_for(&whole);
    drafter.weights.config.target_layers = vec![0, 1, 2, 3, 3];
    let drafter = Arc::new(drafter);
    let prompt = TestRng(2).tokens(19, 200_000);
    let run = |drafts: u32, p: SamplingParams, replace: Option<ReplaceDrafts>| {
        let rig = Rig {
            model: model.clone(),
            drafter: Some(drafter.clone()),
            drafts,
        };
        let mut cfg = exec_config(64, 64);
        cfg.num_state_slots = 2;
        cfg.sampleable_vocab_size = vocab;
        let mut s = chunked(7);
        s.max_seqs = 2;
        let mut h = rig.replacing(cfg, s, replace);
        h.submit(request(1, prompt.clone(), p, 24, CacheScope::Private));
        h.submit(request(2, prompt[..9].to_vec(), params(1), 6, keyed(1)));
        h.run();
        h.flush();
        let (steps, checked) = (h.eng.stats().forward_steps, h.check_all());
        println!("{drafts} drafts: {steps} steps, {checked:?}");
        assert_eq!(checked.blocks > 0, drafts > 0);
        (h.outputs[&1].clone(), h.outputs[&2].clone())
    };
    for p in [
        SamplingParams::greedy(),
        SamplingParams::new(1.0, 64, 0.95, 0.0, 3).unwrap(),
    ] {
        let want = run(0, p, None);
        assert_eq!(run(15, p, None), want);
        // The first request's right drafts as well, so whole blocks are kept.
        let all = [&prompt[..], &want.0].concat();
        let right: ReplaceDrafts = Box::new(move |host, drafts| {
            (0..drafts.len())
                .map(|i| match all.get(host.len() + i) {
                    Some(&t) if all.starts_with(host) => t,
                    _ => drafts[i],
                })
                .collect()
        });
        assert_eq!(run(15, p, Some(right)), want);
    }
}
