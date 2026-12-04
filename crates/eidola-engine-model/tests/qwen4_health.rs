//! Health of the Qwen4 reference forward on the released checkpoint
//! (ignored: needs the whole checkpoint and the token sequences
//! `golden/qwen4/health_check.py` writes, see `golden/qwen4/README.md`).
//!
//!     EIDOLA_QWEN4_DIR=<dir> cargo test --release -p eidola-engine-model \
//!         --test qwen4_health -- --ignored --nocapture
//!
//! Agreement with a reference says nothing about the files both read. This
//! holds our forward, on files checked against the recorded upstream hashes,
//! to facts outside the tooling: next-token accuracy of at least 0.99 over the
//! first 1,024 tokens of the checkpoint's own `LICENSE`, and over a
//! 2,600-token passage (those 1,024 tokens, `<|endoftext|>`, the licence again)
//! overall and from position 2,052 on, where sparse-attention queries select;
//! and "Paris" as the greedy reply to "What is the capital of France? Answer
//! with one word." (thinking off). Where the health check's own runs are
//! present, the most likely tokens are compared with theirs: equal to the
//! pinned reference's, reported against the released model's.

use std::time::Instant;

mod qwen4_upstream;

use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{LogitRows, Qwen4ForwardOptions};
use qwen4_upstream::{FLOOR, SPARSE_FROM, accuracy, argmax_rows, ids};

fn golden(name: &str) -> Option<WeightSet> {
    let path = qwen4_upstream::dir().join("golden").join(name);
    path.exists()
        .then(|| WeightSet::open_files(&[path]).unwrap())
}

#[test]
#[ignore = "needs the whole checkpoint"]
fn the_released_model_is_healthy() {
    let began = Instant::now();
    let health = golden("health-tokens.safetensors").expect("run health_check.py --tokens-only");
    let pinned = golden("health-pinned.safetensors");
    let released = golden("health-released.safetensors");
    let m = qwen4_upstream::model(40);
    let v = m.config().vocab_size;
    let reset = ids(&health, "long.reset")[0] as usize;

    for (name, skip) in [("license", vec![]), ("long", vec![reset - 1, reset])] {
        let tokens = ids(&health, &format!("{name}.tokens"));
        let t0 = Instant::now();
        let out = m
            .forward(
                &mut m.new_state(),
                &tokens,
                &Qwen4ForwardOptions {
                    logits: LogitRows::All,
                    ..Default::default()
                },
            )
            .unwrap();
        let top1 = argmax_rows(&out.logits.data, v);
        let mut scores = vec![(name.to_string(), accuracy(&top1, &tokens, 0, &skip))];
        if name == "long" {
            scores.push((
                "long from the sparse threshold".into(),
                accuracy(&top1, &tokens, SPARSE_FROM, &skip),
            ));
        }
        println!(
            "[{:.0}s] {name}: {} tokens in {:.0} s",
            began.elapsed().as_secs_f64(),
            tokens.len(),
            t0.elapsed().as_secs_f64()
        );
        for (what, acc) in &scores {
            println!("{what}: next-token accuracy {acc:.4} (floor {FLOOR})");
        }
        for (reference, set) in [("pinned", &pinned), ("released", &released)] {
            let Some(set) = set else { continue };
            let theirs = ids(set, &format!("{name}.top1"));
            let same = top1.iter().zip(&theirs).filter(|(a, b)| a == b).count();
            println!(
                "{name}: most likely token equal to the {reference} reference's at {same} of {} positions",
                theirs.len()
            );
            if reference == "pinned" {
                assert_eq!(
                    top1, theirs,
                    "{name}: the pinned reference's choices differ"
                );
            }
        }
        for (what, acc) in scores {
            assert!(
                acc >= FLOOR,
                "{what}: accuracy {acc:.4} under the floor {FLOOR}"
            );
        }
    }

    let prompt = ids(&health, "capital.prompt");
    let stops = ids(&health, "capital.stop");
    let answer = ids(&health, "capital.answer");
    let last = Qwen4ForwardOptions {
        logits: LogitRows::Last,
        ..Default::default()
    };
    let mut state = m.new_state();
    let mut out = m.forward(&mut state, &prompt, &last).unwrap();
    let mut reply = Vec::new();
    for _ in 0..16 {
        let t = argmax_rows(&out.logits.data, v)[0];
        reply.push(t);
        if stops.contains(&t) {
            break;
        }
        out = m.forward(&mut state, &[t], &last).unwrap();
    }
    println!(
        "[{:.0}s] capital: reply {reply:?} (\"Paris\" is {answer:?})",
        began.elapsed().as_secs_f64()
    );
    for (reference, set) in [("pinned", &pinned), ("released", &released)] {
        if let Some(set) = set {
            let theirs = ids(set, "capital.reply");
            println!("capital: the {reference} reference replied {theirs:?}");
            if reference == "pinned" {
                assert_eq!(reply, theirs, "the pinned reference's reply differs");
            }
        }
    }
    assert!(
        reply.windows(answer.len()).any(|w| w == answer),
        "the reply does not contain \"Paris\""
    );
}
