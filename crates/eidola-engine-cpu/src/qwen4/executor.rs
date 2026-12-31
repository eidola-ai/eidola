//! [`Qwen4CpuExecutor`]: the shared [`RecurrentExecutor`] for Qwen4.
//!
//! Every computation is the model crate's: the residual mixers (`mixer::mix`,
//! `mixer::combine`), the n-gram injection (`ngram::row_ids`, `ngram::inject`), the
//! DeltaNet's per-token core (`deltanet::token_core`) and its projections, the sparse
//! attention and its indexer (`attention::attention_mix_with_index`, over the KV and
//! indexer keys read from the pages), the mixture of experts (`moe::moe`), the final mixer
//! and the head.
//!
//! An attention row keeps, beside its keys and values, its raw indexer key and, at the
//! last row of an indexer group, the group's compressed key, so a slot's open group is
//! rebuilt from its pages. Drafting recurses on the MTP layer's own output streams.

use eidola_engine::executor::{ExecutorError, Slot};
use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::Matrix;
use eidola_engine_model::deltanet::CoreWeights;
use eidola_engine_model::linear::{linear_bf16_dense, linear_bf16_rows};
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_engine_model::qwen4::attention::{AttentionState, attention_mix_with_index};
use eidola_engine_model::qwen4::config::{LayerKind, NgramSpec};
use eidola_engine_model::qwen4::mixer::{combine, mix};
use eidola_engine_model::qwen4::moe::moe;
use eidola_engine_model::qwen4::ngram::{
    InjectWeights, NgramState, advance_context, inject, row_ids,
};
use eidola_engine_model::qwen4::norm::zrms;
use eidola_engine_model::qwen4::weights::{BlockWeights, NgramWeights};
use eidola_engine_model::rounding::bf16_round;

use crate::recurrent::{
    DRAFTER, DrafterOutput, Inputs, Kv, NgramShape, Pass, PassOutput, Projections,
    RecurrentExecutor, RecurrentExecutorConfig, RecurrentModel, Shape, TARGET, deltanet_rows, err,
    no_inputs, per_pass,
};

/// Qwen4 on the CPU.
pub type Qwen4CpuExecutor = RecurrentExecutor<Qwen4Model>;
pub type Qwen4CpuExecutorConfig = RecurrentExecutorConfig;

impl RecurrentModel for Qwen4Model {
    type DrafterKv = AttentionState;

    fn shape(&self) -> Shape {
        let c = self.config();
        let layers = |kind| (0..c.layers.len()).filter(move |&l| c.layers[l].kind == kind);
        let injections = c.layers.iter().filter(|l| l.ngram.is_some()).count();
        Shape {
            vocab_size: c.vocab_size,
            deltanet: c.deltanet.clone(),
            deltanet_layers: layers(LayerKind::DeltaNet).collect(),
            attention_layers: layers(LayerKind::Attention).count(),
            num_kv_heads: c.attention.num_kv_heads,
            head_dim: c.attention.head_dim,
            index_width: 2 * c.indexer.head_dim,
            block_multiple: c.indexer.group as u32,
            mtp_layers: self.weights.mtp.len(),
            hidden_width: c.stream_width(),
            ngram: (injections > 0).then(|| NgramShape {
                injections,
                conv_history: c.ngram.conv_history(),
                context: c.ngram.context() as u32,
            }),
        }
    }

    fn core(&self, layer: usize) -> CoreWeights<'_> {
        match &self.weights.layers[layer].block {
            BlockWeights::DeltaNet(w) => w.core(self.config().rms_norm_eps),
            BlockWeights::Attention(_) => panic!("layer {layer} is an attention layer"),
        }
    }

    /// The rows are the four streams before the final mixer.
    fn target(
        &self,
        kv: &mut Kv,
        passes: &mut [Pass<'_>],
    ) -> Result<Vec<PassOutput>, ExecutorError> {
        let c = self.config();
        let (hid, eps) = (c.hidden_size, c.rms_norm_eps);
        let toks: Vec<u32> = passes.iter().flat_map(|p| p.toks.iter().copied()).collect();
        let mut h = self.streams_of(&toks).map_err(err)?;
        let mut inputs = no_inputs(passes);
        let (mut di, mut ai, mut ni) = (0, 0, 0);
        for (l, lw) in self.weights.layers.iter().enumerate() {
            if let Some(nw) = &lw.ngram {
                inject_ngrams(self, nw, ni, passes, &mut h, &mut inputs);
                ni += 1;
            }
            let m = mix(&lw.attn_mixer, &h, hid, eps);
            let y = match (c.layers[l].kind, &lw.block) {
                (LayerKind::DeltaNet, BlockWeights::DeltaNet(dw)) => {
                    // The model's DeltaNet layer, its projections kept for the tail.
                    let mixed = linear_bf16_rows(&m.x, &dw.in_proj_qkv);
                    let z = linear_bf16_rows(&m.x, &dw.in_proj_z);
                    let b = linear_bf16_dense(&m.x, &dw.in_proj_b);
                    let a = linear_bf16_dense(&m.x, &dw.in_proj_a);
                    let p = Projections { mixed, z, a, b };
                    let o = deltanet_rows(&c.deltanet, &dw.core(eps), di, &p, passes, &mut inputs);
                    di += 1;
                    linear_bf16_rows(&o, &dw.out_proj)
                }
                (LayerKind::Attention, BlockWeights::Attention(aw)) => {
                    // The model's sparse attention over each pass's KV and indexer keys,
                    // gathered from its pages.
                    let mut y = Matrix::zeros(toks.len(), hid);
                    let mut r = 0;
                    for p in passes.iter() {
                        let rows: Vec<usize> = (r..r + p.toks.len()).collect();
                        let x = m.x.select_rows(&rows);
                        let mut st = gather(self, kv, p.slot, TARGET, ai, 0, p.start);
                        let (yp, _, raw) = attention_mix_with_index(
                            &self.geometry(),
                            aw,
                            &mut st,
                            &x,
                            p.start as usize,
                        );
                        let at = p.start as usize;
                        scatter(self, kv, p.slot, TARGET, ai, 0, &st, at, p.toks, &raw);
                        y.data[r * hid..(r + p.toks.len()) * hid].copy_from_slice(&yp.data);
                        r += p.toks.len();
                    }
                    ai += 1;
                    y
                }
                _ => return Err(ExecutorError(format!("layer {l}: weights of another kind"))),
            };
            combine(&mut h, &y, &m.beta);
            let m = mix(&lw.mlp_mixer, &h, hid, eps);
            let (y, _) = moe(&c.moe, &lw.moe, &m.x);
            combine(&mut h, &y, &m.beta);
        }
        Ok(per_pass(&h, inputs))
    }

    fn logits(&self, hidden: &Matrix) -> Matrix {
        self.head(&self.final_mix(hidden))
    }

    fn drafter_kv(&self, kv: &Kv, slot: Slot, n: u32) -> AttentionState {
        gather(self, kv, slot, DRAFTER, 0, 1, n)
    }

    fn draft(
        &self,
        st: &mut AttentionState,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError> {
        Ok(drafter_pass(self, st, start, toks, hidden, logits)?.0)
    }

    fn draft_rows(
        &self,
        kv: &mut Kv,
        slot: Slot,
        from: u32,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError> {
        assert!(from >= 1, "no drafter row at position 0");
        let start = (from - 1) as usize;
        let mut st = self.drafter_kv(kv, slot, from - 1);
        let (out, raw) = drafter_pass(self, &mut st, start, toks, hidden, logits)?;
        scatter(self, kv, slot, DRAFTER, 0, 1, &st, start, toks, &raw);
        Ok(out)
    }

    /// The first draft is the shared-draw proposal ([`sampling::propose`]) with the
    /// request's parameters; the deeper ones are the drafter's argmax.
    fn draw(&self, i: usize, logits: Logits<'_>, params: &SamplingParams, pos: u32) -> u32 {
        if i == 0 {
            sampling::propose(logits, params, u64::from(pos))
        } else {
            sampling::argmax(logits)
        }
    }
}

/// The n-gram hash's context before a pass: its history, the reset token before the
/// sequence's start.
fn context(spec: &NgramSpec, p: &Pass<'_>) -> Vec<u32> {
    let h = p.history.len();
    (p.history.iter().enumerate())
        .map(|(j, &t)| {
            if (p.start as usize + j) < h {
                spec.reset_token
            } else {
                t
            }
        })
        .collect()
}

/// Layer `layer`'s state of group `group` over entries `0..n`, entry `e` at position
/// `first + e`: keys, values, the complete groups' compressed keys and the open
/// group's raw keys, read from the slot's pages, checking each row's tag.
fn gather(
    model: &Qwen4Model,
    kv: &Kv,
    slot: Slot,
    group: usize,
    layer: usize,
    first: u32,
    n: u32,
) -> AttentionState {
    let ix = &model.config().indexer;
    let (ihd, g) = (ix.head_dim, ix.group as u32);
    let mut st = AttentionState::default();
    for e in 0..n {
        let (k, v) = kv.row(slot, group, layer, first + e);
        st.keys.extend_from_slice(k);
        st.values.extend_from_slice(v);
    }
    let complete = n / g;
    for gi in 0..complete {
        let x = kv.index(slot, group, layer, first + gi * g + g - 1);
        st.index_keys.extend_from_slice(&x[ihd..]);
    }
    for e in complete * g..n {
        let x = kv.index(slot, group, layer, first + e);
        st.open_group.extend_from_slice(&x[..ihd]);
    }
    st
}

/// Stores `st`'s entries `from..from + tokens.len()` at positions `first + e` of layer
/// `layer`, tagged with `tokens`; `raw` holds those rows' indexer projections.
#[allow(clippy::too_many_arguments)]
fn scatter(
    model: &Qwen4Model,
    kv: &mut Kv,
    slot: Slot,
    group: usize,
    layer: usize,
    first: u32,
    st: &AttentionState,
    from: usize,
    tokens: &[u32],
    raw: &Matrix,
) {
    let c = model.config();
    let (ihd, inh, g) = (c.indexer.head_dim, c.indexer.num_heads, c.indexer.group);
    let w = c.attention.num_kv_heads * c.attention.head_dim;
    let mut x = vec![0.0f32; 2 * ihd];
    for (i, &token) in tokens.iter().enumerate() {
        let e = from + i;
        let pos = first + e as u32;
        let (k, v) = (&st.keys[e * w..(e + 1) * w], &st.values[e * w..(e + 1) * w]);
        kv.write(slot, group, layer, (pos, token), k, v);
        x.fill(0.0);
        x[..ihd].copy_from_slice(&raw.row(i)[inh * ihd..(inh + 1) * ihd]);
        if (e + 1).is_multiple_of(g) {
            let gi = (e + 1) / g - 1;
            x[ihd..].copy_from_slice(&st.index_keys[gi * ihd..(gi + 1) * ihd]);
        }
        kv.write_index(slot, group, layer, pos, &x);
    }
}

/// The n-gram injection `ni` (weights `w`) over every pass's rows of `h`: the table
/// rows and their projections over every row at once, then each pass's gate and
/// convolution over its own history, keeping each row's convolution input.
fn inject_ngrams(
    model: &Qwen4Model,
    w: &NgramWeights,
    ni: usize,
    passes: &mut [Pass<'_>],
    h: &mut Matrix,
    inputs: &mut [Vec<Inputs>],
) {
    let c = model.config();
    let spec = &c.ngram;
    let hd = spec.head_dim();
    let mut e = Matrix::zeros(h.rows, spec.embed_dim);
    let mut r = 0;
    for p in passes.iter() {
        let mut ctx = context(spec, p);
        for &t in p.toks {
            let ids = row_ids(spec, &w.layout, &w.multipliers, &ctx, t);
            for (head, &id) in ids.iter().enumerate() {
                w.table
                    .row_into(id, &mut e.row_mut(r)[head * hd..(head + 1) * hd]);
            }
            advance_context(&mut ctx, t);
            r += 1;
        }
    }
    let key = linear_bf16_rows(&e, &w.key_proj);
    let value = linear_bf16_rows(&e, &w.value_proj);
    let iw = InjectWeights {
        hidden: c.hidden_size,
        eps: c.rms_norm_eps,
        norm_key: &w.norm_key,
        norm_query: &w.norm_query,
        norm_conv: &w.norm_conv,
        conv: &w.conv,
    };
    let width = c.stream_width();
    let hist = spec.conv_history();
    let mut r = 0;
    for (p, kept) in passes.iter_mut().zip(inputs) {
        let mut st = NgramState {
            context: context(spec, p),
            conv: std::mem::take(&mut p.state.ngram[ni]),
        };
        for (j, kept) in kept.iter_mut().enumerate() {
            inject(spec, &iw, &mut st, key.row(r), value.row(r), h.row_mut(r));
            kept.ngram.push(st.conv[(hist - 1) * width..].to_vec());
            if p.writes_at(j) {
                p.snap(j).ngram.push(st.conv.clone());
            }
            r += 1;
        }
        p.state.ngram[ni] = st.conv;
    }
}

/// The drafter's layer over rows at its entries `start..` (its state `st` holding
/// exactly the entries before): row `r` combines the embedding of `toks[r]` with the
/// four streams `hidden.row(r)`. The model's MTP forward, step by step, so the
/// indexer's raw keys are at hand. Returns its logits at `logits` (offsets), its
/// output streams and the rows' indexer projections.
fn drafter_pass(
    model: &Qwen4Model,
    st: &mut AttentionState,
    start: usize,
    toks: &[u32],
    hidden: &Matrix,
    logits: &[usize],
) -> Result<(DrafterOutput, Matrix), ExecutorError> {
    let c = model.config();
    let (hid, eps, streams) = (c.hidden_size, c.rms_norm_eps, c.streams);
    let w = &model.weights.mtp[0];
    let BlockWeights::Attention(aw) = &w.layer.block else {
        return Err(ExecutorError("the MTP layer is no attention layer".into()));
    };
    let e = model.embed(toks).map_err(err)?;
    let mut en = Matrix::zeros(e.rows, hid);
    let mut hn = Matrix::zeros(e.rows * streams, hid);
    for r in 0..e.rows {
        en.row_mut(r)
            .copy_from_slice(&zrms(e.row(r), &w.pre_fc_norm_embedding, eps));
        let n = zrms(hidden.row(r), &w.pre_fc_norm_hidden, eps);
        hn.data[r * c.stream_width()..(r + 1) * c.stream_width()].copy_from_slice(&n);
    }
    let e1 = linear_bf16_rows(&en, &w.fc_embedding);
    let h1 = linear_bf16_rows(&hn, &w.fc_hidden);
    let mut h = Matrix::zeros(e.rows, c.stream_width());
    for r in 0..e.rows {
        let er = e1.row(r);
        for (s, hs) in h.row_mut(r).chunks_exact_mut(hid).enumerate() {
            for ((o, &x), &y) in hs.iter_mut().zip(h1.row(r * streams + s)).zip(er) {
                *o = bf16_round(x + y);
            }
        }
    }
    let m = mix(&w.layer.attn_mixer, &h, hid, eps);
    let (y, _, raw) = attention_mix_with_index(&model.geometry(), aw, st, &m.x, start);
    combine(&mut h, &y, &m.beta);
    let m = mix(&w.layer.mlp_mixer, &h, hid, eps);
    let (y, _) = moe(&c.moe, &w.layer.moe, &m.x);
    combine(&mut h, &y, &m.beta);
    let mixed = mix(&w.final_mixer, &h, hid, eps).x;
    let logits = model.head(&mixed.select_rows(logits));
    Ok((DrafterOutput { logits, hidden: h }, raw))
}
