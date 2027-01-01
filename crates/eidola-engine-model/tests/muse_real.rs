//! The Muse reference forward and drafter on the released checkpoint against
//! the pinned reference's goldens (ignored: needs the checkpoint, its drafter
//! and the goldens `golden/muse/real_golden.py` writes, see
//! `golden/muse/README.md`).
//!
//!     EIDOLA_MUSE_DIR=<dir> EIDOLA_MUSE_DRAFTER_DIR=<dir> EIDOLA_MUSE_GOLDEN=<dir> \
//!         EIDOLA_MUSE_LAYERS=4|52 cargo test --release -p eidola-engine-model \
//!         --test muse_real -- --ignored --nocapture
//!
//! Every file is checked against the recorded upstream hashes before anything
//! loads. The passage is 2,600 tokens, past the 2,048-token sliding window.
//! Every comparison is exact: the most likely token at every position, the
//! last positions' logits and every layer's stream there, and with all 52
//! layers a whole drafted block and the context it reads.

use std::time::Instant;

mod muse_upstream;

use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{KvCache, LogitRows, MuseModel, MuseOptions};
use eidola_engine_model::tensor::Matrix;
use muse_upstream::{argmax_rows, golden, ids};

fn layers() -> usize {
    std::env::var("EIDOLA_MUSE_LAYERS")
        .map(|v| v.parse().expect("EIDOLA_MUSE_LAYERS is a number"))
        .unwrap_or(4)
}

fn open(layers: usize) -> (WeightSet, MuseModel) {
    let g = golden(&format!("reference-L{layers}.safetensors")).expect("run real_golden.py");
    (g, muse_upstream::model(layers))
}

/// Bit equality with a golden tensor, reporting the first difference.
#[track_caller]
fn same(g: &WeightSet, name: &str, got: &[f32]) {
    let want = g.get(name).unwrap().to_f32(name).unwrap();
    assert_eq!(got.len(), want.len(), "{name}: length");
    let differs = |(a, b): (&f32, &f32)| a.to_bits() != b.to_bits();
    if let Some(i) = got.iter().zip(&want).position(differs) {
        let n = got.iter().zip(&want).filter(|p| differs(*p)).count();
        panic!(
            "{name}: {n} of {} elements differ; first at {i}: got {} want {}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

/// The last `rows` rows.
fn tail(m: &Matrix, rows: usize) -> &[f32] {
    &m.data[(m.rows - rows) * m.cols..]
}

#[test]
#[ignore = "needs the checkpoint and its goldens"]
fn real_checkpoint_matches_the_reference() {
    let layers = layers();
    let (g, m) = open(layers);
    let v = m.config().vocab_size;
    let tokens = ids(&g, "tokens");
    let rows = g.get("logits").unwrap().shape[0];
    let began = Instant::now();
    let opts = MuseOptions {
        logits: LogitRows::All,
        streams: (0..layers).collect(),
    };
    let out = m.forward(&mut m.new_state(), &tokens, &opts).unwrap();
    println!(
        "{layers} layers, {} tokens in {:.0} s",
        tokens.len(),
        began.elapsed().as_secs_f64()
    );
    let (top1, want) = (argmax_rows(&out.logits.data, v), ids(&g, "top1"));
    let equal = top1.iter().zip(&want).filter(|(a, b)| a == b).count();
    println!(
        "most likely token equal to the reference's at {equal} of {} positions",
        want.len()
    );
    for (i, s) in out.streams.iter().enumerate() {
        same(&g, &format!("stream.{i}"), tail(s, rows));
    }
    same(&g, "logits", tail(&out.logits, rows));
    assert_eq!(top1, want, "most likely tokens");
    println!("logits and every layer's stream equal the reference's");
    if layers < m.config().checkpoint_layers {
        return;
    }

    let d = muse_upstream::drafter(&m);
    let taps: Vec<Matrix> = d
        .config()
        .target_layers
        .iter()
        .map(|&l| out.streams[l].clone())
        .collect();
    let mut context = vec![KvCache::default(); d.config().layers];
    d.extend_context(&mut context, &taps).unwrap();
    let from = (tokens.len() - rows) * d.config().attention.kv_width();
    for (i, c) in context.iter().enumerate() {
        same(&g, &format!("draft.context.{i}.keys"), &c.keys[from..]);
        same(&g, &format!("draft.context.{i}.values"), &c.values[from..]);
    }
    let anchor = ids(&g, "draft.anchor")[0];
    let width = d.config().block_size - 1;
    let block = d
        .draft(&m, &context, anchor, width, m.config().vocab_size as u32)
        .unwrap();
    same(&g, "draft.normed", &block.normed.data);
    same(&g, "draft.logits", &block.logits.data);
    assert_eq!(block.candidates.concat(), ids(&g, "draft.candidates"));
    let scores: Vec<f32> = block.scores.iter().flat_map(|s| s.data.clone()).collect();
    same(&g, "draft.scores", &scores);
    assert_eq!(block.drafts, ids(&g, "draft.drafts"));
    println!("drafts {:?} equal the reference's", block.drafts);
}

/// The passage in calls of assorted lengths, one token at a time across the
/// window's edge among them, gives the one call's bits.
#[test]
#[ignore = "needs the checkpoint and its goldens"]
fn real_checkpoint_in_calls_matches_the_reference() {
    let layers = layers();
    let (g, m) = open(layers);
    let v = m.config().vocab_size;
    let tokens = ids(&g, "tokens");
    let rows = g.get("logits").unwrap().shape[0];
    let opts = MuseOptions {
        logits: LogitRows::All,
        ..Default::default()
    };
    let mut calls = vec![700, 1340];
    calls.extend([1; 16]);
    calls.push(tokens.len() - calls.iter().sum::<usize>());
    let (mut state, mut logits) = (m.new_state(), Matrix::zeros(0, v));
    for n in calls {
        let at = state.position;
        let out = m.forward(&mut state, &tokens[at..at + n], &opts).unwrap();
        logits.data.extend_from_slice(&out.logits.data);
        logits.rows += n;
    }
    same(&g, "logits", tail(&logits, rows));
    assert_eq!(argmax_rows(&logits.data, v), ids(&g, "top1"));
}
