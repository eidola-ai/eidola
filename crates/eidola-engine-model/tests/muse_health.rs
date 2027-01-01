//! Health of the Muse reference forward on the released checkpoint (ignored:
//! needs the checkpoint, its drafter and the token sequences
//! `golden/muse/health_check.py` writes, see `golden/muse/README.md`).
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_DRAFTER_DIR=<dir> EIDOLA_MUSE_GOLDEN=<dir> \
//!         cargo test --release -p eidola-engine-model --test muse_health -- \
//!         --ignored --nocapture
//!
//! Agreement with a reference says nothing about the files both read. This
//! holds our forward, on files checked against the recorded upstream hashes,
//! to facts outside the tooling, over a 2,600-token passage: the start of the
//! checkpoint's own `LICENSE`, then the licence again from its start.
//!
//! - **Copied text** (the second time through what the passage already holds):
//!   next-token accuracy of at least 0.99.
//! - **Recalled text** (the licence's first appearance, before the copy and
//!   after it, where the window has left the passage's start): at least 0.94.
//!   This forward measured 0.957 and 0.966; vLLM, serving the same checkpoint
//!   on a GPU, measured 0.961 over the first of the two.
//! - The greedy reply to "What is the capital of France? Answer with one word."
//!   has a visible message beginning "Paris".
//! - The drafter is useful: at least half a block kept on average over copied
//!   text, and one draft over the model's own reply.

use std::time::Instant;

mod muse_upstream;

use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{LogitRows, MuseDrafter, MuseModel, MuseOptions};
use eidola_engine_model::tensor::Matrix;
use muse_upstream::{argmax_rows, golden, ids};

const COPIED: f64 = 0.99;
const RECALLED: f64 = 0.94;

fn sequences() -> WeightSet {
    golden("health-tokens.safetensors").expect("run golden/muse/health_check.py")
}

/// The mean number of drafts kept, blocks of `width` drafted at each of `at`:
/// the block after `tokens[..p]` starts from `tokens[p]`, and a draft is kept
/// while it is the token that follows.
fn kept(
    m: &MuseModel,
    d: &MuseDrafter,
    streams: &[Matrix],
    tokens: &[u32],
    at: impl Iterator<Item = usize>,
    width: usize,
) -> f64 {
    let mut context = d.new_context();
    let (mut from, mut blocks, mut sum) = (0, 0, 0);
    for p in at {
        let rows: Vec<usize> = (from..p).collect();
        let taps: Vec<Matrix> = streams.iter().map(|s| s.select_rows(&rows)).collect();
        d.extend_context(&mut context, &taps).unwrap();
        from = p;
        let block = d
            .draft(m, &context, tokens[p], width, m.config().vocab_size as u32)
            .unwrap();
        let want = &tokens[p + 1..];
        sum += block
            .drafts
            .iter()
            .zip(want)
            .take_while(|(a, b)| a == b)
            .count();
        blocks += 1;
    }
    sum as f64 / blocks as f64
}

#[test]
#[ignore = "needs the whole checkpoint"]
fn the_released_model_reads_its_licence() {
    let set = sequences();
    let m = muse_upstream::model(52);
    let d = muse_upstream::drafter(&m);
    let v = m.config().vocab_size;
    let tokens = ids(&set, "long.tokens");
    let reset = ids(&set, "long.reset")[0] as usize;
    let began = Instant::now();
    let opts = MuseOptions {
        logits: LogitRows::All,
        streams: d.config().target_layers.clone(),
    };
    let out = m.forward(&mut m.new_state(), &tokens, &opts).unwrap();
    println!(
        "{} tokens in {:.0} s",
        tokens.len(),
        began.elapsed().as_secs_f64()
    );
    let top1 = argmax_rows(&out.logits.data, v);
    // Row `i` predicts token `i + 1`. The passage is `<|begin_of_text|>`, the
    // licence's first `reset - 1` tokens, `<|end_of_text|>` at `reset`, and the
    // licence from its start: the rows `reset + 1..2 * reset - 1` predict
    // tokens already seen. The rows predicting the `<|end_of_text|>` and the
    // licence's second start are not scored.
    let last = tokens.len() - 1;
    let regions = [
        ("recalled, first", 0..reset - 1, RECALLED),
        ("copied", reset + 1..2 * reset - 1, COPIED),
        ("recalled, past the window", 2 * reset..last, RECALLED),
    ];
    let mut healthy = true;
    for (what, rows, floor) in regions {
        let misses: Vec<usize> = rows.clone().filter(|&i| top1[i] != tokens[i + 1]).collect();
        let accuracy = 1.0 - misses.len() as f64 / rows.len() as f64;
        println!("{what}: next-token accuracy {accuracy:.4} (floor {floor}); misses at {misses:?}");
        healthy &= accuracy >= floor;
    }
    let at = |rows: std::ops::Range<usize>| rows.step_by(97);
    let recalled = kept(&m, &d, &out.streams, &tokens, at(100..reset - 16), 15);
    let copied = kept(
        &m,
        &d,
        &out.streams,
        &tokens,
        at(reset + 100..2 * reset - 16),
        15,
    );
    println!("drafter: of 15 drafts a block keeps {recalled:.2} recalled, {copied:.2} copied");
    assert!(healthy, "an accuracy is under its floor");
    assert!(copied >= 7.5, "the drafter keeps {copied:.2} of 15 copied");
}

#[test]
#[ignore = "needs the whole checkpoint"]
fn the_released_model_answers() {
    let set = sequences();
    let m = muse_upstream::model(52);
    let d = muse_upstream::drafter(&m);
    let v = m.config().vocab_size;
    let prompt = ids(&set, "capital.prompt");
    let stops = ids(&set, "capital.stop");
    let answer = ids(&set, "capital.answer");
    let began = Instant::now();
    let opts = MuseOptions {
        logits: LogitRows::Last,
        streams: d.config().target_layers.clone(),
    };
    let mut state = m.new_state();
    let mut out = m.forward(&mut state, &prompt, &opts).unwrap();
    let mut streams = std::mem::take(&mut out.streams);
    let mut reply = Vec::new();
    while reply.len() < 160 {
        let t = argmax_rows(&out.logits.data, v)[0];
        reply.push(t);
        if stops.contains(&t) {
            break;
        }
        out = m.forward(&mut state, &[t], &opts).unwrap();
        for (all, s) in streams.iter_mut().zip(&out.streams) {
            all.data.extend_from_slice(&s.data);
            all.rows += s.rows;
        }
    }
    println!(
        "{} + {} tokens in {:.0} s: {reply:?} (the answer is {answer:?})",
        prompt.len(),
        reply.len(),
        began.elapsed().as_secs_f64()
    );
    assert!(
        reply.windows(answer.len()).any(|w| w == answer),
        "the visible message does not begin with \"Paris\""
    );
    let tokens = [&prompt[..], &reply].concat();
    let mean = kept(
        &m,
        &d,
        &streams,
        &tokens,
        prompt.len()..tokens.len() - 1,
        15,
    );
    println!("drafter: {mean:.2} drafts kept a block over the reply");
    assert!(mean >= 1.0, "the drafter keeps {mean:.2}");
    if let Some(theirs) = golden("health-reply.safetensors") {
        assert_eq!(
            reply,
            ids(&theirs, "capital.reply"),
            "the pinned reference's reply differs"
        );
        println!("the pinned reference replied the same");
    }
}
