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
//! to facts outside the tooling: next-token accuracy of at least 0.99 over the
//! first 1,024 tokens of a passage made of the checkpoint's own `LICENSE`, over
//! its 2,600 tokens, and over those past the sliding window; and a visible
//! message beginning "Paris" as the greedy reply to "What is the capital of
//! France? Answer with one word." The drafter is held to being useful: on
//! average at least half a block kept over the passage, and one draft over the
//! model's own reply.

use std::time::Instant;

mod muse_upstream;

use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{LogitRows, MuseDrafter, MuseModel, MuseOptions};
use eidola_engine_model::tensor::Matrix;
use muse_upstream::{argmax_rows, golden, ids};

const FLOOR: f64 = 0.99;
/// The first position whose sliding-window queries no longer read position 0.
const WINDOW_FROM: usize = 2048;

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
        let block = d.draft(m, &context, tokens[p], width).unwrap();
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
    // Neither the position predicting the inserted `<|end_of_text|>` nor its
    // own is scored.
    let accuracy = |rows: std::ops::Range<usize>| {
        let at: Vec<usize> = rows.filter(|&i| i != reset && i + 1 != reset).collect();
        let hits = at.iter().filter(|&&i| top1[i] == tokens[i + 1]).count();
        hits as f64 / at.len() as f64
    };
    let last = tokens.len() - 1;
    let scores = [
        ("licence", accuracy(0..reset)),
        ("whole passage", accuracy(0..last)),
        ("past the window", accuracy(WINDOW_FROM..last)),
    ];
    for (what, acc) in &scores {
        println!("{what}: next-token accuracy {acc:.4} (floor {FLOOR})");
    }
    let at = (100..reset - 16)
        .step_by(77)
        .chain((2100..2580).step_by(77));
    let mean = kept(&m, &d, &out.streams, &tokens, at, 15);
    println!("drafter: {mean:.2} of 15 drafts kept a block over the passage");
    for (what, acc) in scores {
        assert!(
            acc >= FLOOR,
            "{what}: accuracy {acc:.4} under the floor {FLOOR}"
        );
    }
    assert!(mean >= 7.5, "the drafter keeps {mean:.2} of 15");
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
