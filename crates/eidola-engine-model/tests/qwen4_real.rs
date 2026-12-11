//! The Qwen4 reference forward on the released checkpoint against the pinned
//! reference's goldens (ignored: needs the checkpoint and the goldens
//! `golden/qwen4/real_golden.py` writes, see `golden/qwen4/README.md`).
//!
//!     EIDOLA_QWEN4_DIR=<dir> EIDOLA_QWEN4_LAYERS=4|40 cargo test --release \
//!         -p eidola-engine-model --test qwen4_real -- --ignored --nocapture
//!
//! The directory holds the checkpoint's files (all of them, or the truncation
//! `fetch_checkpoint.py --truncation prefix` fetches) and
//! `golden/reference-pinned-call-L<layers>.safetensors`. Every checkpoint file
//! is checked against the recorded upstream hashes before anything loads. The
//! passage is 2,600 tokens, so later queries select and the n-gram context
//! resets once. Every comparison is exact: the most likely token at every
//! position, the last positions' logits and every layer's streams there, every
//! router's choices and weights and every indexer's selection at every
//! position, and with all 40 layers the drafter's steps.

use std::time::Instant;

mod qwen4_upstream;

use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::attention::AttentionState;
use eidola_engine_model::qwen4::{LayerKind, LogitRows, Qwen4ForwardOptions};
use eidola_engine_model::tensor::Matrix;
use qwen4_upstream::{argmax_rows, ids, ints};

struct Golden(WeightSet);

impl Golden {
    fn open(layers: usize) -> Self {
        let path = qwen4_upstream::dir().join(format!(
            "golden/reference-pinned-call-L{layers}.safetensors"
        ));
        Golden(WeightSet::open_files(&[path]).unwrap())
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        self.0.get(name).unwrap().to_f32(name).unwrap()
    }
    fn selection(&self, layer: usize) -> Vec<Vec<usize>> {
        let name = format!("selection.{layer}");
        let width = self.0.get(&name).unwrap().shape[1];
        ints(&self.0, &name)
            .chunks(width)
            .map(|r| r.iter().filter(|&&p| p >= 0).map(|&p| p as usize).collect())
            .collect()
    }
}

fn layers() -> usize {
    std::env::var("EIDOLA_QWEN4_LAYERS")
        .map(|v| v.parse().expect("EIDOLA_QWEN4_LAYERS is a number"))
        .unwrap_or(4)
}

/// Bit equality, reporting the first differing element.
#[track_caller]
fn assert_bits(what: &str, got: &[f32], want: &[f32], row_width: usize) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got
        .iter()
        .zip(want)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        let differing = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        panic!(
            "{what}: {differing} of {} elements differ; first at row {} column {}: got {} want {}",
            got.len(),
            i / row_width,
            i % row_width,
            got[i],
            want[i]
        );
    }
}

/// Rows `a..` of a matrix's data.
fn tail(m: &Matrix, a: usize) -> &[f32] {
    &m.data[a * m.cols..]
}

#[test]
#[ignore = "needs the fetched checkpoint and goldens"]
fn real_checkpoint_matches_the_reference() {
    let began = Instant::now();
    let layers = layers();
    let (g, m) = (Golden::open(layers), qwen4_upstream::model(layers));
    let c = m.config();
    let (w, v, k) = (c.stream_width(), c.vocab_size, c.moe.top_k);
    let tokens = ids(&g.0, "tokens");
    let n = tokens.len();
    let rows = g.0.get("logits").unwrap().shape[0];
    println!(
        "[{:.0}s] {layers} layers, {n} tokens",
        began.elapsed().as_secs_f64()
    );

    let mut state = m.new_state();
    let t0 = Instant::now();
    let out = m
        .forward(
            &mut state,
            &tokens,
            &Qwen4ForwardOptions {
                logits: LogitRows::All,
                keep_streams: true,
                trace: true,
            },
        )
        .unwrap();
    println!(
        "[{:.0}s] forward in {:.0} s",
        began.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    let top1 = argmax_rows(&out.logits.data, v);
    let want = ids(&g.0, "top1");
    let same = top1.iter().zip(&want).filter(|(a, b)| a == b).count();
    println!("most likely token equal to the reference's at {same} of {n} positions");
    assert_eq!(top1, want, "most likely tokens");
    assert_bits("logits", tail(&out.logits, n - rows), &g.f32("logits"), v);
    for (i, s) in out.layer_streams.iter().enumerate() {
        assert_bits(
            &format!("layer {i} streams"),
            tail(s, n - rows),
            &g.f32(&format!("stream.{i}")),
            w,
        );
    }
    for (i, t) in out.trace.iter().enumerate() {
        let experts: Vec<i64> = t
            .routes
            .iter()
            .flat_map(|r| r.experts.iter().map(|&e| e as i64))
            .collect();
        assert_eq!(
            experts,
            ints(&g.0, &format!("route.{i}")),
            "layer {i} routes"
        );
        let weights: Vec<f32> = t.routes.iter().flat_map(|r| r.weights.clone()).collect();
        assert_bits(
            &format!("layer {i} route weights"),
            &weights,
            &g.f32(&format!("route_weight.{i}")),
            k,
        );
        if c.layers[i].kind == LayerKind::Attention {
            assert_eq!(t.selections, g.selection(i), "layer {i} indexer selections");
        }
    }
    println!(
        "[{:.0}s] logits, streams, routes and selections equal the reference's",
        began.elapsed().as_secs_f64()
    );

    if c.mtp_layers == 0 {
        return;
    }
    let next = ids(&g.0, "mtp.next")[0];
    assert_eq!(next, top1[n - 1], "the target's next token");
    let mut inputs = tokens[1..].to_vec();
    inputs.push(next);
    let mut st = AttentionState::default();
    let t0 = Instant::now();
    let o = m
        .mtp_forward(
            0,
            &mut st,
            0,
            &inputs,
            &out.streams,
            &LogitRows::At((n - rows..n).collect()),
        )
        .unwrap();
    assert_bits(
        "mtp step 0 logits",
        &o.logits.data,
        &g.f32("mtp.step0.logits"),
        v,
    );
    let want_drafts = ids(&g.0, "mtp.drafts");
    let mut draft = argmax_rows(o.logits.row(rows - 1), v)[0];
    assert_eq!(draft, want_drafts[0], "draft 0");
    let mut hidden = Matrix::from_vec(1, w, tail(&o.streams, n - 1).to_vec());
    for (k, &want) in want_drafts.iter().enumerate().skip(1) {
        let o = m
            .mtp_forward(0, &mut st, n - 1 + k, &[draft], &hidden, &LogitRows::All)
            .unwrap();
        assert_bits(
            &format!("mtp step {k} streams"),
            &o.streams.data,
            &g.f32(&format!("mtp.step{k}.streams")),
            w,
        );
        assert_bits(
            &format!("mtp step {k} logits"),
            &o.logits.data,
            &g.f32(&format!("mtp.step{k}.logits")),
            v,
        );
        draft = argmax_rows(o.logits.row(0), v)[0];
        assert_eq!(draft, want, "draft {k}");
        hidden = o.streams;
    }
    println!(
        "[{:.0}s] drafts {want_drafts:?} equal the reference's ({:.0} s)",
        began.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
}

/// The passage in calls of assorted lengths, with one-token calls past the
/// sparse threshold, gives the one call's most likely tokens and last logits.
#[test]
#[ignore = "needs the fetched checkpoint and goldens"]
fn real_checkpoint_in_chunks_matches_the_reference() {
    let began = Instant::now();
    let layers = layers();
    let (g, m) = (Golden::open(layers), qwen4_upstream::model(layers));
    let v = m.config().vocab_size;
    let tokens = ids(&g.0, "tokens");
    let n = tokens.len();
    let rows = g.0.get("logits").unwrap().shape[0];
    let first = (qwen4_upstream::SPARSE_FROM + 1).min(n / 2);
    let mut chunks = vec![first / 2, first - first / 2];
    chunks.extend([1; 16]);
    chunks.push(n - chunks.iter().sum::<usize>());
    let mut state = m.new_state();
    let mut logits = Vec::with_capacity(n * v);
    let mut at = 0;
    for len in chunks {
        let out = m
            .forward(
                &mut state,
                &tokens[at..at + len],
                &Qwen4ForwardOptions {
                    logits: LogitRows::All,
                    ..Default::default()
                },
            )
            .unwrap();
        logits.extend_from_slice(&out.logits.data);
        at += len;
    }
    println!(
        "[{:.0}s] {n} tokens in calls",
        began.elapsed().as_secs_f64()
    );
    assert_eq!(
        argmax_rows(&logits, v),
        ids(&g.0, "top1"),
        "most likely tokens"
    );
    assert_bits("logits", &logits[(n - rows) * v..], &g.f32("logits"), v);
}
