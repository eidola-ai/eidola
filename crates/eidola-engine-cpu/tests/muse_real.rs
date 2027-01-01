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
//! cross.

mod muse_common;
#[allow(dead_code)]
#[path = "../../eidola-engine-model/tests/muse_upstream/mod.rs"]
mod muse_upstream;

use std::sync::Arc;

use eidola_engine::sampling::SamplingParams;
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
