//! The Muse Glimmer 1.5 reference forward.
//!
//! The residual stream is BF16. With `rms(x, ε) = x · rsqrt(mean(x²) + ε)` in
//! f32 and every named value rounded to BF16:
//!
//! ```text
//! h ← rms(embed[t], ε)
//! each layer:
//!   h ← h + norm_post_attention(attention(norm_input(h)))
//!   h ← h + norm_post_feedforward(mlp(norm_pre_feedforward(h)))
//! logits = T · tanh(head(norm(h)) · m / T)
//! ```
//!
//! The four norms of a layer are zero-centred (`· (1 + w)`), the two after a
//! block with an epsilon of their own; the final norm's weight is plain. The
//! MLP is `down(bf16(silu(gate(x))) · up(x))`. Each of the logits' four steps
//! rounds to BF16.
//!
//! **Attention.** Queries and keys are RMS-normalised per head without a
//! weight; queries are then multiplied by `qk_scale`. A sliding layer rotates
//! both over the whole head and sees its own position and the `window - 1`
//! before it; a global layer has no rotary position and sees every earlier
//! one. The core is [`crate::attention::attend`]; its output is multiplied
//! element-wise by the sigmoid of `gate_proj(x)` before `o_proj`.
//!
//! These are the rounding points of Transformers' `muse_glimmer` modelling
//! code; what it leaves open is fixed by the crate's shared kernels and
//! [`super::nvfp4`]. A row's result depends on nothing but the positions up to
//! it, so the full forward, any chunking of it and a resume from a saved
//! [`SequenceState`] agree bit for bit.

use rayon::prelude::*;

use super::config::{LayerKind, MuseConfig};
use super::weights::{AttentionWeights, LayerWeights, MlpWeights, MuseWeights};
use crate::attention::{apply_rope, attend, inv_freq_of, rope_cos_sin};
use crate::error::{Error, Result};
use crate::rounding::{bf16_round, rsqrt32, sigmoid32, silu32, tanh32};
use crate::tensor::{Matrix, dot};

/// `bf16((x · r) · w)` with `r = rsqrt(Σx² / n + ε)`, the sum in the pinned
/// order; without a weight, `bf16(x · r)`.
pub fn rms_norm(x: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let r = rsqrt32(dot(x, x) / x.len() as f32 + eps);
    match weight {
        None => x.iter_mut().for_each(|v| *v = bf16_round(*v * r)),
        Some(w) => {
            debug_assert_eq!(x.len(), w.len());
            for (v, w) in x.iter_mut().zip(w) {
                *v = bf16_round((*v * r) * w);
            }
        }
    }
}

/// [`rms_norm`] of every row.
pub fn rms_norm_rows(mut x: Matrix, weight: Option<&[f32]>, eps: f32) -> Matrix {
    let cols = x.cols;
    x.data
        .par_chunks_mut(cols)
        .for_each(|row| rms_norm(row, weight, eps));
    x
}

/// `bf16(a + b)` element-wise: the residual update.
pub fn residual_add(a: &mut Matrix, b: &Matrix) {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    for (x, y) in a.data.iter_mut().zip(&b.data) {
        *x = bf16_round(*x + *y);
    }
}

/// `down(bf16(bf16(silu(gate(x))) · up(x)))`.
pub fn mlp(w: &MlpWeights, x: &Matrix) -> Matrix {
    let g = w.gate_proj.apply(x);
    let mut u = w.up_proj.apply(x);
    for (u, &g) in u.data.iter_mut().zip(&g.data) {
        *u = bf16_round(bf16_round(silu32(g)) * *u);
    }
    w.down_proj.apply(&u)
}

/// `T · tanh(l · m / T)`, each step rounded to BF16.
pub fn cap_logit(l: f32, multiplier: f32, cap: f32) -> f32 {
    let l = bf16_round(bf16_round(l * multiplier) / cap);
    bf16_round(bf16_round(tanh32(l)) * cap)
}

/// KV of one attention layer: per position, `kv_heads · head_dim` keys (after
/// the norm and any rotation) and values, BF16 values. Every position is kept,
/// a sliding layer's too.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct KvCache {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl KvCache {
    pub fn len(&self, width: usize) -> usize {
        self.keys.len() / width
    }

    /// Whether it holds the keys and the values of exactly `positions`.
    pub fn holds(&self, positions: usize, width: usize) -> bool {
        (positions.checked_mul(width))
            .is_some_and(|want| self.keys.len() == want && self.values.len() == want)
    }

    /// The keys and the values of head `g` (of width `d`) at `positions`, in
    /// order.
    pub fn head(
        &self,
        width: usize,
        g: usize,
        d: usize,
        positions: std::ops::Range<usize>,
    ) -> (Vec<&[f32]>, Vec<&[f32]>) {
        let of = |data| -> Vec<&[f32]> {
            let row = |p: usize| -> &[f32] {
                let data: &Vec<f32> = data;
                &data[p * width + g * d..p * width + (g + 1) * d]
            };
            positions.clone().map(row).collect()
        };
        (of(&self.keys), of(&self.values))
    }
}

/// Everything a sequence carries from one position to the next. Cloning it is
/// a snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceState {
    pub layers: Vec<KvCache>,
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
pub struct MuseOptions {
    pub logits: LogitRows,
    /// Keep the output stream of these layers: the drafter's
    /// `target_layers`, or every layer in a comparison.
    pub streams: Vec<usize>,
}

pub struct MuseOutput {
    /// Offsets within the call of the rows of `logits`.
    pub logit_rows: Vec<usize>,
    /// `[logit_rows, vocab]`, BF16 values after the soft cap.
    pub logits: Matrix,
    /// After the final norm, every position of the call.
    pub normed: Matrix,
    /// The residual streams asked for, in the order asked.
    pub streams: Vec<Matrix>,
}

/// One attention block's rows, before any KV is read.
pub struct AttentionRows {
    /// Normed, scaled and, in a sliding layer, rotated queries.
    pub q: Matrix,
    /// The rows' own KV: normed (and rotated) keys, and values.
    pub k: Matrix,
    pub v: Matrix,
    /// The output gate, before the sigmoid.
    pub gate: Matrix,
}

pub struct MuseModel {
    pub weights: MuseWeights,
    inv_freq: Vec<f32>,
}

impl MuseModel {
    pub fn new(weights: MuseWeights) -> Self {
        let a = &weights.config.attention;
        let inv_freq = inv_freq_of(a.rope_theta, a.head_dim);
        MuseModel { weights, inv_freq }
    }

    pub fn config(&self) -> &MuseConfig {
        &self.weights.config
    }

    pub fn new_state(&self) -> SequenceState {
        SequenceState {
            layers: vec![KvCache::default(); self.weights.layers.len()],
            position: 0,
        }
    }

    /// The embedding rows of `tokens` as stored, which the drafter reads: an
    /// image or video placeholder has its own row there, as in vLLM, whose
    /// drafter shares the target's table.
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

    /// The attention block's projections of normed rows, row `r` at
    /// `positions[r]`: everything it computes before it reads any KV.
    pub fn attention_rows(
        &self,
        w: &AttentionWeights,
        kind: LayerKind,
        x: &Matrix,
        positions: &[usize],
    ) -> AttentionRows {
        assert_eq!(x.rows, positions.len(), "a position per row");
        let c = self.config();
        let d = c.attention.head_dim;
        let mut q = w.q_proj.apply(x);
        let mut k = w.k_proj.apply(x);
        for (r, &at) in positions.iter().enumerate() {
            for h in q.row_mut(r).chunks_exact_mut(d) {
                rms_norm(h, None, c.rms_norm_eps);
                h.iter_mut().for_each(|v| *v = bf16_round(*v * c.qk_scale));
            }
            for h in k.row_mut(r).chunks_exact_mut(d) {
                rms_norm(h, None, c.rms_norm_eps);
            }
            if kind == LayerKind::Sliding {
                let (cos, sin) = rope_cos_sin(&self.inv_freq, at);
                let (q, k) = (q.row_mut(r), k.row_mut(r));
                for h in q.chunks_exact_mut(d).chain(k.chunks_exact_mut(d)) {
                    apply_rope(h, &cos, &sin);
                }
            }
        }
        AttentionRows {
            q,
            k,
            v: w.v_proj.apply(x),
            gate: w.gate_proj.apply(x),
        }
    }

    /// Query head `h` of row `r` over its KV head's `keys` and `values` at the
    /// positions it sees, ascending, gated: `o_proj`'s input.
    pub fn attend_head(
        &self,
        rows: &AttentionRows,
        r: usize,
        h: usize,
        keys: &[&[f32]],
        values: &[&[f32]],
        out: &mut [f32],
    ) {
        let a = &self.config().attention;
        let head = h * a.head_dim..(h + 1) * a.head_dim;
        let q = &rows.q.row(r)[head.clone()];
        attend(q, keys, values, a.softmax_scale, out);
        for (o, &g) in out.iter_mut().zip(&rows.gate.row(r)[head]) {
            *o = bf16_round(*o * bf16_round(sigmoid32(g)));
        }
    }

    /// The attention block over normed rows at positions
    /// `start..start + rows`. `cache` holds exactly the positions before, and
    /// gains the rows' keys and values.
    pub fn attention(
        &self,
        w: &AttentionWeights,
        kind: LayerKind,
        cache: &mut KvCache,
        x: &Matrix,
        start: usize,
    ) -> Result<Matrix> {
        let a = &self.config().attention;
        let (d, nq, width) = (a.head_dim, a.num_q_heads, a.kv_width());
        if !cache.holds(start, width) {
            return Err(Error::Input(format!(
                "attention cache holds {} positions, the call starts at {start}",
                cache.len(width)
            )));
        }
        let positions: Vec<usize> = (start..start + x.rows).collect();
        let rows = self.attention_rows(w, kind, x, &positions);
        cache.keys.extend_from_slice(&rows.k.data);
        cache.values.extend_from_slice(&rows.v.data);
        let cache = &*cache;
        let mut y = Matrix::zeros(x.rows, nq * d);
        y.data.par_chunks_mut(d).enumerate().for_each(|(i, out)| {
            let (r, h) = (i / nq, i % nq);
            let at = start + r;
            let first = match kind {
                LayerKind::Global => 0,
                LayerKind::Sliding => (at + 1).saturating_sub(a.window),
            };
            let (keys, values) = cache.head(width, h / a.group(), d, first..at + 1);
            self.attend_head(&rows, r, h, &keys, &values, out);
        });
        Ok(w.o_proj.apply(&y))
    }

    /// One layer over the residual rows `h`, its attention block given: a
    /// function of the normed rows.
    pub fn layer_with<E>(
        &self,
        w: &LayerWeights,
        mut h: Matrix,
        attention: impl FnOnce(&Matrix) -> std::result::Result<Matrix, E>,
    ) -> std::result::Result<Matrix, E> {
        let (eps, post) = (self.config().rms_norm_eps, self.config().post_norm_eps);
        let a = attention(&rms_norm_rows(h.clone(), Some(&w.input_norm), eps))?;
        residual_add(
            &mut h,
            &rms_norm_rows(a, Some(&w.post_attention_norm), post),
        );
        let x = rms_norm_rows(h.clone(), Some(&w.pre_feedforward_norm), eps);
        let m = mlp(&w.mlp, &x);
        residual_add(
            &mut h,
            &rms_norm_rows(m, Some(&w.post_feedforward_norm), post),
        );
        Ok(h)
    }

    /// One layer over the residual rows `h` at positions
    /// `start..start + rows`.
    pub fn layer_forward(
        &self,
        w: &LayerWeights,
        cache: &mut KvCache,
        h: Matrix,
        start: usize,
    ) -> Result<Matrix> {
        self.layer_with(w, h, |x| {
            self.attention(&w.attention, w.kind, cache, x, start)
        })
    }

    /// The residual stream the first layer reads: the embedding of `tokens`,
    /// normed. An image or video placeholder takes token 0's row: with no
    /// image given, that is what the released model embeds it as.
    pub fn first_stream(&self, tokens: &[u32]) -> Result<Matrix> {
        let c = self.config();
        let shown = |&t: &u32| {
            if c.vision_token_ids.contains(&t) {
                0
            } else {
                t
            }
        };
        let tokens: Vec<u32> = tokens.iter().map(shown).collect();
        Ok(rms_norm_rows(self.embed(&tokens)?, None, c.rms_norm_eps))
    }

    /// The last layer's stream `h` after the final norm, which the head reads.
    pub fn final_norm(&self, h: Matrix) -> Matrix {
        rms_norm_rows(h, Some(&self.weights.norm), self.config().rms_norm_eps)
    }

    /// The head's logits before the multiplier and the soft cap, which the
    /// drafter reads.
    pub fn raw_logits(&self, normed: &Matrix) -> Matrix {
        self.weights.head.apply(normed)
    }

    /// Logits of normed rows.
    pub fn logits(&self, normed: &Matrix) -> Matrix {
        let c = self.config();
        let mut l = self.raw_logits(normed);
        l.data
            .par_iter_mut()
            .with_min_len(4096)
            .for_each(|v| *v = cap_logit(*v, c.output_multiplier, c.logit_cap));
        l
    }

    /// Run `tokens` at the state's next positions.
    pub fn forward(
        &self,
        state: &mut SequenceState,
        tokens: &[u32],
        opts: &MuseOptions,
    ) -> Result<MuseOutput> {
        let layers = &self.weights.layers;
        if state.layers.len() != layers.len() {
            return Err(Error::Input("state made for another model".into()));
        }
        // Before any layer extends its cache: a refused call changes nothing.
        let width = self.config().attention.kv_width();
        if !(state.layers.iter()).all(|c| c.holds(state.position, width)) {
            return Err(Error::Input(format!(
                "a layer's cache does not hold {} positions",
                state.position
            )));
        }
        let n = tokens.len();
        let logit_rows = match &opts.logits {
            LogitRows::None => vec![],
            LogitRows::Last => n.checked_sub(1).into_iter().collect(),
            LogitRows::All => (0..n).collect(),
            LogitRows::At(v) => v.clone(),
        };
        if let Some(bad) = logit_rows.iter().find(|&&r| r >= n) {
            return Err(Error::Input(format!("logit row {bad} of a {n}-token call")));
        }
        if let Some(bad) = opts.streams.iter().find(|&&l| l >= layers.len()) {
            return Err(Error::Input(format!("no layer {bad} to keep")));
        }
        let mut h = self.first_stream(tokens)?;
        let mut streams = vec![Matrix::zeros(0, 0); opts.streams.len()];
        for (i, (w, cache)) in layers.iter().zip(&mut state.layers).enumerate() {
            h = self.layer_forward(w, cache, h, state.position)?;
            for (kept, _) in streams
                .iter_mut()
                .zip(&opts.streams)
                .filter(|(_, l)| **l == i)
            {
                *kept = h.clone();
            }
        }
        state.position += n;
        let normed = self.final_norm(h);
        let logits = self.logits(&normed.select_rows(&logit_rows));
        Ok(MuseOutput {
            logit_rows,
            logits,
            normed,
            streams,
        })
    }
}
