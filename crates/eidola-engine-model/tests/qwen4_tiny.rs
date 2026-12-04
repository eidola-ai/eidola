//! The Qwen4 reference forward against the committed synthetic fixture
//! (`tests/fixtures/qwen4_tiny`), whose goldens are Transformers' `qwen4_moe`
//! model code run with its unspecified operations pinned (see
//! `golden/qwen4/README.md`). Under those rules the reference is a function of
//! the tokens alone, and every comparison here is exact: logits, every layer's
//! streams, every router's choices and weights, every indexer's selection,
//! the DeltaNet states, and the drafter's steps.

use std::path::PathBuf;

use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::attention::AttentionState;
use eidola_engine_model::qwen4::{
    LayerKind, LayerState, LogitRows, Qwen4ForwardOptions, Qwen4ForwardOutput, Qwen4Model,
    SequenceState, load_reference,
};
use eidola_engine_model::tensor::Matrix;

const FIXTURE: &str = "qwen4_tiny";

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(FIXTURE)
}

struct Golden(WeightSet);

impl Golden {
    fn open() -> Self {
        Golden(WeightSet::open_files(&[fixture().join("golden.safetensors")]).unwrap())
    }
    fn f32(&self, name: &str) -> Vec<f32> {
        self.0.get(name).unwrap().to_f32(name).unwrap()
    }
    fn ints(&self, name: &str) -> Vec<i64> {
        self.0.get(name).unwrap().to_i64(name).unwrap()
    }
    fn shape(&self, name: &str) -> Vec<usize> {
        self.0.get(name).unwrap().shape.to_vec()
    }
    fn tokens(&self) -> Vec<u32> {
        self.ints("tokens").into_iter().map(|t| t as u32).collect()
    }
    /// Per row, the positions read (the golden pads rows with -1).
    fn selection(&self, layer: usize) -> Vec<Vec<usize>> {
        let name = format!("prefill.selection.{layer}");
        let width = self.shape(&name)[1];
        self.ints(&name)
            .chunks(width)
            .map(|r| r.iter().filter(|&&p| p >= 0).map(|&p| p as usize).collect())
            .collect()
    }
}

fn model() -> Qwen4Model {
    load_reference(&fixture(), Ok).unwrap()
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

fn everything() -> Qwen4ForwardOptions {
    Qwen4ForwardOptions {
        logits: LogitRows::All,
        keep_streams: true,
        trace: true,
    }
}

/// Rows `a..b` of a matrix's data.
fn rows(m: &Matrix, a: usize, b: usize) -> &[f32] {
    &m.data[a * m.cols..b * m.cols]
}

/// Runs `tokens` in the given chunk lengths, concatenating every output row.
fn chunked(
    m: &Qwen4Model,
    tokens: &[u32],
    chunks: &[usize],
) -> (Qwen4ForwardOutput, SequenceState) {
    assert_eq!(chunks.iter().sum::<usize>(), tokens.len());
    let mut state = m.new_state();
    let mut acc: Option<Qwen4ForwardOutput> = None;
    let mut at = 0;
    for &n in chunks {
        let out = m
            .forward(&mut state, &tokens[at..at + n], &everything())
            .unwrap();
        at += n;
        acc = Some(match acc {
            None => out,
            Some(mut a) => {
                let cat = |x: &mut Matrix, y: &Matrix| {
                    x.data.extend_from_slice(&y.data);
                    x.rows += y.rows;
                };
                cat(&mut a.logits, &out.logits);
                cat(&mut a.streams, &out.streams);
                cat(&mut a.mixed, &out.mixed);
                for (x, y) in a.layer_streams.iter_mut().zip(&out.layer_streams) {
                    cat(x, y);
                }
                for (x, y) in a.trace.iter_mut().zip(out.trace) {
                    x.routes.extend(y.routes);
                    x.selections.extend(y.selections);
                }
                a
            }
        });
    }
    (acc.unwrap(), state)
}

/// Everything a call produced, against the one-call golden.
#[track_caller]
fn assert_matches_golden(m: &Qwen4Model, g: &Golden, out: &Qwen4ForwardOutput) {
    let c = m.config();
    let (h, w, v) = (c.hidden_size, c.stream_width(), c.vocab_size);
    for (i, s) in out.layer_streams.iter().enumerate() {
        assert_bits(
            &format!("layer {i} streams"),
            &s.data,
            &g.f32(&format!("prefill.stream.{i}")),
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
            g.ints(&format!("prefill.route.{i}")),
            "layer {i} routes"
        );
        let weights: Vec<f32> = t.routes.iter().flat_map(|r| r.weights.clone()).collect();
        assert_bits(
            &format!("layer {i} route weights"),
            &weights,
            &g.f32(&format!("prefill.route_weight.{i}")),
            c.moe.top_k,
        );
        if c.layers[i].kind == LayerKind::Attention {
            assert_eq!(t.selections, g.selection(i), "layer {i} indexer selections");
        }
    }
    assert_bits("mixed", &out.mixed.data, &g.f32("prefill.mixed"), h);
    assert_bits("logits", &out.logits.data, &g.f32("prefill.logits"), v);
}

#[test]
fn one_call_matches_the_reference_exactly() {
    let (g, m) = (Golden::open(), model());
    let tokens = g.tokens();
    let mut state = m.new_state();
    let out = m.forward(&mut state, &tokens, &everything()).unwrap();
    assert_matches_golden(&m, &g, &out);
    let mut deltanet = 0;
    for (i, l) in state.layers.iter().enumerate() {
        if let LayerState::DeltaNet(s) = l {
            deltanet += 1;
            let cd = m.config().deltanet.conv_dim();
            assert_bits(
                &format!("layer {i} conv state"),
                &s.conv,
                &g.f32(&format!("state.{i}.conv")),
                cd,
            );
            assert_bits(
                &format!("layer {i} recurrent state"),
                &s.recurrent,
                &g.f32(&format!("state.{i}.recurrent")),
                m.config().deltanet.v_head_dim,
            );
        }
    }
    assert_eq!(deltanet, 6);
    let mut attention = 0;
    for (i, l) in state.layers.iter().enumerate() {
        if let LayerState::Attention(s) = l {
            attention += 1;
            let (kw, ihd) = (m.config().attention.kv_width(), m.config().indexer.head_dim);
            for (what, got, width) in [
                ("keys", &s.keys, kw),
                ("values", &s.values, kw),
                ("index_keys", &s.index_keys, ihd),
                ("open_group", &s.open_group, ihd),
            ] {
                assert_bits(
                    &format!("layer {i} {what}"),
                    got,
                    &g.f32(&format!("state.{i}.{what}")),
                    width,
                );
            }
        }
    }
    assert_eq!(attention, 2);
}

#[test]
fn one_token_per_call_matches_the_reference_exactly() {
    let (g, m) = (Golden::open(), model());
    let tokens = g.tokens();
    let (out, _) = chunked(&m, &tokens, &vec![1; tokens.len()]);
    assert_matches_golden(&m, &g, &out);
    assert_bits(
        "stepwise logits",
        &out.logits.data,
        &g.f32("step.logits"),
        m.config().vocab_size,
    );
}

#[test]
fn chunked_prefill_matches_one_call_exactly() {
    let (g, m) = (Golden::open(), model());
    let tokens = g.tokens();
    // Chunk edges inside and across indexer groups, past the budget, and at
    // the n-gram resets.
    for chunks in [
        vec![3, 5, 2, 11, 1, 19, 23],
        vec![4, 4, 8, 16, 32],
        vec![10, 1, 1, 52],
    ] {
        let (out, _) = chunked(&m, &tokens, &chunks);
        assert_matches_golden(&m, &g, &out);
    }
}

#[test]
fn a_saved_state_resumes_exactly() {
    let (g, m) = (Golden::open(), model());
    let tokens = g.tokens();
    let mut state = m.new_state();
    m.forward(&mut state, &tokens[..30], &Qwen4ForwardOptions::default())
        .unwrap();
    let saved = state.clone();
    let a = m.forward(&mut state, &tokens[30..], &everything()).unwrap();
    let mut resumed = saved;
    let b = m
        .forward(&mut resumed, &tokens[30..], &everything())
        .unwrap();
    assert_eq!(state, resumed);
    assert_bits("resumed logits", &b.logits.data, &a.logits.data, 1);
    assert_bits(
        "logits",
        &a.logits.data,
        rows(
            &Matrix::from_vec(tokens.len(), m.config().vocab_size, g.f32("prefill.logits")),
            30,
            tokens.len(),
        ),
        m.config().vocab_size,
    );
}

/// The planted ties decide something: the two experts with equal router rows
/// are both chosen somewhere, ranked lower index first, and the layer whose
/// indexer keys are all zero chooses the lowest groups once past the budget.
#[test]
fn the_planted_ties_are_exercised() {
    let (g, m) = (Golden::open(), model());
    let c = m.config();
    let mut both = 0;
    for i in 0..c.layers.len() {
        for r in g.ints(&format!("prefill.route.{i}")).chunks(c.moe.top_k) {
            let (a, b) = (
                r.iter().position(|&e| e == 1),
                r.iter().position(|&e| e == 4),
            );
            if let (Some(a), Some(b)) = (a, b) {
                both += 1;
                assert!(a < b, "layer {i}: the tie ranks the higher index first");
            }
        }
    }
    assert!(both > 0, "the tied experts are never chosen together");
    let group = c.indexer.group;
    let budget = c.indexer.budget_groups;
    for (t, sel) in g.selection(7).iter().enumerate() {
        let complete = (t + 1) / group;
        if complete > budget {
            let lowest: Vec<usize> = (0..budget * group).chain(complete * group..=t).collect();
            assert_eq!(sel, &lowest, "row {t}");
        }
    }
}

/// Positions past the indexer's budget read only some of the past, and the
/// layer with live scores selects groups other than the lowest.
#[test]
fn queries_past_the_budget_select() {
    let g = Golden::open();
    let m = model();
    let c = m.config();
    let sel = g.selection(3);
    let group = c.indexer.group;
    let past: Vec<usize> = (0..sel.len())
        .filter(|&t| (t + 1) / group > c.indexer.budget_groups)
        .collect();
    assert!(!past.is_empty());
    for &t in &past {
        assert_eq!(
            sel[t].len(),
            c.indexer.budget_groups * group + (t + 1) % group,
            "row {t}"
        );
    }
    assert!(
        past.iter()
            .any(|&t| sel[t][..c.indexer.budget_groups * group]
                != (0..c.indexer.budget_groups * group).collect::<Vec<_>>()),
        "every query past the budget chose the lowest groups"
    );
    // Up to the budget a query reads every position before it.
    for (t, s) in sel.iter().enumerate() {
        if (t + 1) / group <= c.indexer.budget_groups {
            assert_eq!(s, &(0..=t).collect::<Vec<_>>(), "row {t}");
        }
    }
}

/// The reset token cuts the n-gram context: after `[x, EOS]` the token two
/// back reads as the reset token, and the fixture's tokens put the reset token
/// at the start, twice in a row and around single tokens, so the goldens above
/// hold the injection to each boundary.
#[test]
fn the_ngram_context_resets_at_the_end_of_sequence_token() {
    let (g, m) = (Golden::open(), model());
    let tokens = g.tokens();
    let c = m.config();
    let eos = c.eos_token_id;
    let layer = c.layers.iter().position(|l| l.ngram.is_some()).unwrap();
    let nw = m.weights.layers[layer].ngram.as_ref().unwrap();
    let ids = |ctx: [u32; 2], t: u32| {
        eidola_engine_model::qwen4::ngram::row_ids(&c.ngram, &nw.layout, &nw.multipliers, &ctx, t)
    };
    assert_eq!(ids([123, eos], 5), ids([eos, eos], 5));
    assert_ne!(ids([eos, 123], 5), ids([eos, eos], 5));
    assert_ne!(ids([124, 123], 5), ids([eos, 123], 5));
    let at: Vec<usize> = (0..tokens.len()).filter(|&i| tokens[i] == eos).collect();
    assert_eq!(at, [0, 9, 10, 20, 22, 41]);
    // After a call the context is the last two raw ids.
    let mut state = m.new_state();
    m.forward(&mut state, &tokens[..11], &Qwen4ForwardOptions::default())
        .unwrap();
    assert_eq!(state.ngram[layer].as_ref().unwrap().context, [eos, eos]);
    m.forward(&mut state, &tokens[11..12], &Qwen4ForwardOptions::default())
        .unwrap();
    assert_eq!(
        state.ngram[layer].as_ref().unwrap().context,
        [eos, tokens[11]]
    );
}

#[test]
fn mtp_matches_the_reference_exactly() {
    let (g, m) = (Golden::open(), model());
    let c = m.config();
    let (w, v) = (c.stream_width(), c.vocab_size);
    let tokens = g.tokens();
    let n = tokens.len();
    let mut state = m.new_state();
    let out = m
        .forward(&mut state, &tokens, &Qwen4ForwardOptions::default())
        .unwrap();
    let next = g.ints("mtp.next")[0] as u32;
    let mut inputs: Vec<u32> = tokens[1..].to_vec();
    inputs.push(next);
    let want_drafts: Vec<u32> = g.ints("mtp.drafts").iter().map(|&d| d as u32).collect();

    // Step 0 over every position at once, and again in two chunks.
    for split in [n, 17] {
        let mut st = AttentionState::default();
        let mut streams = Vec::new();
        let mut logits = Vec::new();
        let mut at = 0;
        for len in [split, n - split] {
            if len == 0 {
                continue;
            }
            let hidden = Matrix::from_vec(len, w, rows(&out.streams, at, at + len).to_vec());
            let o = m
                .mtp_forward(
                    0,
                    &mut st,
                    at,
                    &inputs[at..at + len],
                    &hidden,
                    &LogitRows::All,
                )
                .unwrap();
            streams.extend_from_slice(&o.streams.data);
            logits.extend_from_slice(&o.logits.data);
            at += len;
        }
        assert_bits(
            "mtp step 0 streams",
            &streams,
            &g.f32("mtp.step0.streams"),
            w,
        );
        assert_bits("mtp step 0 logits", &logits, &g.f32("mtp.step0.logits"), v);
        let mut draft = argmax(&logits[(n - 1) * v..]);
        assert_eq!(draft, want_drafts[0]);
        let mut hidden = Matrix::from_vec(1, w, streams[(n - 1) * w..].to_vec());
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
            draft = argmax(o.logits.row(0));
            assert_eq!(draft, want, "draft {k}");
            hidden = o.streams;
        }
    }
}

/// The most likely token, ties to the lower id.
fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn out_of_range_tokens_are_refused() {
    let m = model();
    let mut state = m.new_state();
    let v = m.config().vocab_size as u32;
    assert!(
        m.forward(&mut state, &[1, v], &Qwen4ForwardOptions::default())
            .is_err()
    );
}
