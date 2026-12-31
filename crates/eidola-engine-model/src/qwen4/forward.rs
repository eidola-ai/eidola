//! The Qwen4 reference forward.
//!
//! The embedding is copied into the residual streams; each layer is
//!
//! ```text
//! [H ← n-gram injection(H)]   (the layers listed in ple_layer_ids − 1)
//! x = mix_attn(H);  H ← combine(H, DeltaNet or sparse attention(x))
//! x = mix_mlp(H);   H ← combine(H, MoE(x))
//! ```
//!
//! ([`super::mixer`], [`super::ngram`], [`super::deltanet`],
//! [`super::attention`], [`super::moe`]). After the last layer the final mixer
//! collapses the streams into the head's input, and the head's logits are
//! rounded to BF16. There is no other norm.
//!
//! [`Qwen4Model::forward`] runs any contiguous range of positions from the
//! state the positions before it left, so the full forward, any chunking of
//! it and a resume from a saved [`SequenceState`] agree bit for bit.
//!
//! The drafter ([`Qwen4Model::mtp_forward`]) takes a token and a four-stream
//! state: `e' = bf16(W_e zrms(embed(token)))`, `h'_s = bf16(W_h zrms(H)_s)`
//! with one norm over all the streams and `W_h` applied to each,
//! `H_in = bf16(h'_s + e')`; then one sparse-attention layer with its own
//! state, its own final mixer, and the shared head. Its output streams are
//! the next draft step's state.

use super::attention::{AttentionState, Geometry, attention_mix};
use super::config::{LayerKind, Qwen4Config};
use super::deltanet::deltanet_mix;
use super::mixer::{combine, mix};
use super::moe::{Route, moe};
use super::ngram::{InjectWeights, NgramState, advance_context, inject, row_ids};
use super::norm::zrms;
use super::weights::{BlockWeights, LayerWeights, Qwen4Weights};
use crate::attention::inv_freq_of;
use crate::deltanet::DeltaNetState;
use crate::error::{Error, Result};
use crate::linear::linear_bf16_rows;
use crate::rounding::bf16_round;
use crate::tensor::Matrix;

/// One layer's state between positions.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerState {
    DeltaNet(DeltaNetState),
    Attention(AttentionState),
}

/// Everything a sequence carries from one position to the next. Cloning it is
/// a snapshot: running on from a clone equals running on from the original.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    pub layers: Vec<LayerState>,
    /// Per layer, its n-gram injection's state, if it has one.
    pub ngram: Vec<Option<NgramState>>,
    /// The next position to run.
    pub position: usize,
}

/// Which positions of a forward call get logits.
#[derive(Clone, Debug, Default)]
pub enum LogitRows {
    #[default]
    None,
    Last,
    All,
    /// Offsets within the call.
    At(Vec<usize>),
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4ForwardOptions {
    pub logits: LogitRows,
    /// Keep every layer's output streams.
    pub keep_streams: bool,
    /// Keep every MoE layer's routing and every sparse-attention layer's
    /// selection.
    pub trace: bool,
}

/// Per layer, what it chose for each row of a call.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerTrace {
    pub routes: Vec<Route>,
    /// Sparse-attention layers only: per row, the positions it read.
    pub selections: Vec<Vec<usize>>,
}

pub struct Qwen4ForwardOutput {
    /// Offsets within the call of the rows of `logits`.
    pub logit_rows: Vec<usize>,
    /// `[logit_rows, vocab]`, BF16 values.
    pub logits: Matrix,
    /// The streams after the last layer, before the final mixer, every row of
    /// the call: what the drafter reads.
    pub streams: Matrix,
    /// The final mixer's output (the head's input), every row.
    pub mixed: Matrix,
    /// Per layer, the streams it leaves, when asked for.
    pub layer_streams: Vec<Matrix>,
    /// Per layer, when asked for.
    pub trace: Vec<LayerTrace>,
}

pub struct MtpOutput {
    /// The layer's output streams: the next draft step's state.
    pub streams: Matrix,
    /// The drafter's final mixer output.
    pub mixed: Matrix,
    pub logit_rows: Vec<usize>,
    pub logits: Matrix,
    pub trace: LayerTrace,
}

pub struct Qwen4Model {
    pub weights: Qwen4Weights,
    inv_freq: Vec<f32>,
}

impl Qwen4Model {
    pub fn new(weights: Qwen4Weights) -> Self {
        let a = &weights.config.attention;
        let inv_freq = inv_freq_of(a.rope_theta, a.rotary_dim);
        Qwen4Model { weights, inv_freq }
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.weights.config
    }

    pub fn new_state(&self) -> SequenceState {
        let c = self.config();
        SequenceState {
            layers: c
                .layers
                .iter()
                .map(|l| match l.kind {
                    LayerKind::DeltaNet => LayerState::DeltaNet(DeltaNetState::new(&c.deltanet)),
                    LayerKind::Attention => LayerState::Attention(AttentionState::default()),
                })
                .collect(),
            ngram: c
                .layers
                .iter()
                .map(|l| l.ngram.map(|_| NgramState::new(&c.ngram, c.stream_width())))
                .collect(),
            position: 0,
        }
    }

    /// What the attention kernels read beside a layer's weights.
    pub fn geometry(&self) -> Geometry<'_> {
        let c = self.config();
        Geometry {
            attention: &c.attention,
            indexer: &c.indexer,
            inv_freq: &self.inv_freq,
            eps: c.rms_norm_eps,
        }
    }

    /// The embedding rows of `tokens`; ids past the vocabulary are refused.
    pub fn embed(&self, tokens: &[u32]) -> Result<Matrix> {
        let c = self.config();
        let mut out = Matrix::zeros(tokens.len(), c.hidden_size);
        for (r, &t) in tokens.iter().enumerate() {
            if t as usize >= c.vocab_size {
                return Err(Error::Input(format!("token {t} is outside the vocabulary")));
            }
            self.weights.embed.row_into(t as usize, out.row_mut(r));
        }
        Ok(out)
    }

    /// The embedding copied into every stream.
    pub fn streams_of(&self, tokens: &[u32]) -> Result<Matrix> {
        let e = self.embed(tokens)?;
        let n = self.config().streams;
        let mut h = Matrix::zeros(e.rows, e.cols * n);
        for r in 0..e.rows {
            for s in h.row_mut(r).chunks_exact_mut(e.cols) {
                s.copy_from_slice(e.row(r));
            }
        }
        Ok(h)
    }

    /// The n-gram injection of a layer over the rows `h` of `tokens`.
    fn ngram(
        &self,
        w: &super::weights::NgramWeights,
        state: &mut NgramState,
        h: &mut Matrix,
        tokens: &[u32],
    ) {
        let c = self.config();
        let spec = &c.ngram;
        let hd = spec.head_dim();
        let mut e = Matrix::zeros(tokens.len(), spec.embed_dim);
        for (r, &t) in tokens.iter().enumerate() {
            let ids = row_ids(spec, &w.layout, &w.multipliers, &state.context, t);
            for (head, &id) in ids.iter().enumerate() {
                w.table
                    .row_into(id, &mut e.row_mut(r)[head * hd..(head + 1) * hd]);
            }
            advance_context(&mut state.context, t);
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
        for r in 0..tokens.len() {
            inject(spec, &iw, state, key.row(r), value.row(r), h.row_mut(r));
        }
    }

    /// The mixers, the block and the MoE of one layer (the injection excluded)
    /// over the streams `h` at positions `start..start + rows`.
    fn run_layer(
        &self,
        w: &LayerWeights,
        state: &mut LayerState,
        h: &mut Matrix,
        start: usize,
    ) -> Result<LayerTrace> {
        let c = self.config();
        let (hid, eps) = (c.hidden_size, c.rms_norm_eps);
        let m = mix(&w.attn_mixer, h, hid, eps);
        let mut trace = LayerTrace::default();
        let y = match (&w.block, state) {
            (BlockWeights::DeltaNet(dw), LayerState::DeltaNet(s)) => {
                deltanet_mix(&c.deltanet, dw, s, &m.x, eps)
            }
            (BlockWeights::Attention(aw), LayerState::Attention(s)) => {
                if s.len(c.attention.kv_width()) != start {
                    return Err(Error::Input(format!(
                        "attention state holds {} positions, the call starts at {start}",
                        s.len(c.attention.kv_width())
                    )));
                }
                let (y, sel) = attention_mix(&self.geometry(), aw, s, &m.x, start);
                trace.selections = sel;
                y
            }
            _ => return Err(Error::Input("layer state of the wrong kind".into())),
        };
        combine(h, &y, &m.beta);
        let m = mix(&w.mlp_mixer, h, hid, eps);
        let (y, routes) = moe(&c.moe, &w.moe, &m.x);
        trace.routes = routes;
        combine(h, &y, &m.beta);
        Ok(trace)
    }

    /// Layer `layer` (its injection included) over the streams `h` of
    /// `tokens`, from the state the positions before left.
    pub fn layer_forward(
        &self,
        layer: usize,
        state: &mut SequenceState,
        h: &mut Matrix,
        tokens: &[u32],
    ) -> Result<LayerTrace> {
        let w = &self.weights.layers[layer];
        if let Some(nw) = &w.ngram {
            let ns = state.ngram[layer]
                .as_mut()
                .ok_or_else(|| Error::Input("state made for another model".into()))?;
            self.ngram(nw, ns, h, tokens);
        }
        let start = state.position;
        self.run_layer(w, &mut state.layers[layer], h, start)
    }

    /// The final mixer over the streams: the head's input.
    pub fn final_mix(&self, streams: &Matrix) -> Matrix {
        let c = self.config();
        mix(
            &self.weights.final_mixer,
            streams,
            c.hidden_size,
            c.rms_norm_eps,
        )
        .x
    }

    /// Logits of the head's inputs: f32 dot products in the pinned order,
    /// rounded to BF16.
    pub fn head(&self, x: &Matrix) -> Matrix {
        linear_bf16_rows(x, &self.weights.head)
    }

    fn select(rows: &LogitRows, n: usize) -> Result<Vec<usize>> {
        let v = match rows {
            LogitRows::None => vec![],
            LogitRows::Last => n.checked_sub(1).into_iter().collect(),
            LogitRows::All => (0..n).collect(),
            LogitRows::At(v) => v.clone(),
        };
        if let Some(bad) = v.iter().find(|&&r| r >= n) {
            return Err(Error::Input(format!("logit row {bad} of a {n}-token call")));
        }
        Ok(v)
    }

    /// Run `tokens` at the state's next positions.
    pub fn forward(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        opts: &Qwen4ForwardOptions,
    ) -> Result<Qwen4ForwardOutput> {
        if state.layers.len() != self.weights.layers.len()
            || state.ngram.len() != self.weights.layers.len()
        {
            return Err(Error::Input("state made for another model".into()));
        }
        let logit_rows = Self::select(&opts.logits, tokens.len())?;
        let mut h = self.streams_of(tokens)?;
        let mut layer_streams = Vec::new();
        let mut trace = Vec::new();
        for l in 0..self.weights.layers.len() {
            let t = self.layer_forward(l, state, &mut h, tokens)?;
            if opts.keep_streams {
                layer_streams.push(h.clone());
            }
            if opts.trace {
                trace.push(t);
            }
        }
        state.position += tokens.len();
        let mixed = self.final_mix(&h);
        let logits = self.head(&mixed.select_rows(&logit_rows));
        Ok(Qwen4ForwardOutput {
            logit_rows,
            logits,
            streams: h,
            mixed,
            layer_streams,
            trace,
        })
    }

    /// MTP layer `depth` over rows at positions `start..start + rows`: row `r`
    /// combines the embedding of `tokens[r]` with the four-stream state
    /// `hidden.row(r)` (the target's before its final mixer at that position,
    /// or a previous draft step's output streams). `state` is the layer's own
    /// and holds exactly the positions before `start`.
    pub fn mtp_forward(
        &self,
        depth: usize,
        state: &mut AttentionState,
        start: usize,
        tokens: &[u32],
        hidden: &Matrix,
        logits: &LogitRows,
    ) -> Result<MtpOutput> {
        let w = self
            .weights
            .mtp
            .get(depth)
            .ok_or_else(|| Error::Input(format!("no MTP layer {depth}")))?;
        let c = self.config();
        let (hid, eps) = (c.hidden_size, c.rms_norm_eps);
        if hidden.rows != tokens.len() || hidden.cols != c.stream_width() {
            return Err(Error::Input(
                "MTP hidden rows do not match its tokens".into(),
            ));
        }
        let logit_rows = Self::select(logits, tokens.len())?;
        let e = self.embed(tokens)?;
        let mut en = Matrix::zeros(e.rows, hid);
        let mut hn = Matrix::zeros(e.rows * c.streams, hid);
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
                for ((o, &x), &y) in hs.iter_mut().zip(h1.row(r * c.streams + s)).zip(er) {
                    *o = bf16_round(x + y);
                }
            }
        }
        let mut ls = LayerState::Attention(std::mem::take(state));
        let out = self.run_layer(&w.layer, &mut ls, &mut h, start);
        if let LayerState::Attention(s) = ls {
            *state = s;
        }
        let trace = out?;
        let mixed = mix(&w.final_mixer, &h, hid, eps).x;
        let logits = self.head(&mixed.select_rows(&logit_rows));
        Ok(MtpOutput {
            streams: h,
            mixed,
            logit_rows,
            logits,
            trace,
        })
    }
}
