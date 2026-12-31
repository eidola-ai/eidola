//! The DFlash-2 drafter: a block of tokens proposed in one pass.
//!
//! **Context.** For every position the target has run, its residual streams
//! after `target_layers`, concatenated, go through `fc` and `hidden_norm`;
//! each drafter layer's keys (`k_proj`, `k_norm`, RoPE at the position) and
//! values (`v_proj`) of the result are that layer's KV there. The layer's
//! input norm does not apply.
//!
//! **Block.** Row 0 is the anchor, the last chosen token, which the target has
//! not run; the rows after it are mask tokens. They are embedded by the
//! target's table without its embedding norm, and attend to every row of the
//! block and to the context inside the window. A layer is
//!
//! ```text
//! x = input_norm(h);           h ← h + conv₁(attention(conv₀(x)))
//! x = post_attention_norm(h);  h ← h + conv₁(mlp(conv₀(x)))
//! ```
//!
//! where both convolutions take the coefficients `kernel_projection(x)`, one
//! per group of channels, added to a kernel per channel, and read each row and
//! the rows of the block just before it.
//!
//! **Candidates and selector.** Row `i ≥ 1` proposes the token at its own
//! position: the `top_k` best of the target's head over the normed row (no
//! multiplier, no soft cap), ties to the lower id. A path through them starts
//! at the anchor and takes, at each step, the candidate with the best
//! `logit + Σ bf16(predecessor · z) · successor`, `z` the row's projection.
//!
//! The arithmetic is vLLM's (`qwen3_dflash2.py`) with every stored tensor in
//! BF16 and sums in the pinned order. Drafts are proposals: a token is kept
//! only when it equals the one the target chooses, so nothing here changes an
//! output.

use rayon::prelude::*;

use super::config::DrafterConfig;
use super::forward::{KvCache, MuseModel, mlp, residual_add, rms_norm, rms_norm_rows};
use super::weights::{ConvWeights, DrafterLayerWeights, DrafterWeights};
use crate::attention::{apply_rope, attend, inv_freq_of, rope_cos_sin};
use crate::error::{Error, Result};
use crate::linear::linear_bf16_rows;
use crate::rounding::bf16_round;
use crate::tensor::{Matrix, dot};

/// One block's proposals.
pub struct DraftBlock {
    /// After the final norm, each mask row.
    pub normed: Matrix,
    /// Per mask row, `top_k` token ids, best first.
    pub candidates: Vec<Vec<u32>>,
    /// Their logits, `[rows, top_k]`.
    pub logits: Matrix,
    /// Per mask row, `[top_k predecessors, top_k candidates]`; the first
    /// row's predecessor is always the anchor.
    pub scores: Vec<Matrix>,
    /// The chosen path.
    pub drafts: Vec<u32>,
}

pub struct MuseDrafter {
    pub weights: DrafterWeights,
    inv_freq: Vec<f32>,
}

/// One side of a convolution over a block's rows: `coefficients` holds
/// `[rows, 2 sides · taps · groups]`. Terms add in tap order in f32, rounded
/// once to BF16.
fn convolve(
    x: &Matrix,
    w: &ConvWeights,
    coefficients: &Matrix,
    side: usize,
    taps: usize,
) -> Matrix {
    let h = x.cols;
    let groups = coefficients.cols / (2 * taps);
    let size = h / groups;
    let mut out = Matrix::zeros(x.rows, h);
    for r in 0..x.rows {
        for ch in 0..h {
            let mut acc = 0.0f32;
            for t in 0..taps.min(r + 1) {
                let delta = coefficients.row(r)[(side * taps + t) * groups + ch / size];
                let term = (w.base[(side * taps + t) * h + ch] + delta) * x.row(r - t)[ch];
                acc = if t == 0 { term } else { acc + term };
            }
            out.row_mut(r)[ch] = bf16_round(acc);
        }
    }
    out
}

impl MuseDrafter {
    pub fn new(weights: DrafterWeights) -> Self {
        let a = &weights.config.attention;
        let inv_freq = inv_freq_of(a.rope_theta, a.head_dim);
        MuseDrafter { weights, inv_freq }
    }

    pub fn config(&self) -> &DrafterConfig {
        &self.weights.config
    }

    pub fn new_context(&self) -> Vec<KvCache> {
        vec![KvCache::default(); self.weights.layers.len()]
    }

    /// Norms each head of every row and rotates it at `start + row`.
    fn norm_and_rotate(&self, mut x: Matrix, norm: &[f32], start: usize) -> Matrix {
        let eps = self.config().rms_norm_eps;
        for r in 0..x.rows {
            let (cos, sin) = rope_cos_sin(&self.inv_freq, start + r);
            for h in x.row_mut(r).chunks_exact_mut(norm.len()) {
                rms_norm(h, Some(norm), eps);
                apply_rope(h, &cos, &sin);
            }
        }
        x
    }

    /// Extend `context` by the positions whose target streams are `streams`,
    /// one matrix per `target_layers` entry, in that order.
    pub fn extend_context(&self, context: &mut [KvCache], streams: &[Matrix]) -> Result<()> {
        let c = self.config();
        let h = c.hidden_size;
        let rows = streams.first().map_or(0, |s| s.rows);
        if context.len() != c.layers
            || streams.len() != c.target_layers.len()
            || streams.iter().any(|s| (s.rows, s.cols) != (rows, h))
        {
            return Err(Error::Input(
                "drafter context or target streams of the wrong shape".into(),
            ));
        }
        let mut taps = Matrix::zeros(rows, h * streams.len());
        for r in 0..rows {
            for (part, s) in taps.row_mut(r).chunks_exact_mut(h).zip(streams) {
                part.copy_from_slice(s.row(r));
            }
        }
        let w = &self.weights;
        let x = rms_norm_rows(w.fc.apply(&taps), Some(&w.hidden_norm), c.rms_norm_eps);
        for (l, cache) in w.layers.iter().zip(context) {
            let start = cache.len(c.attention.kv_width());
            let k = self.norm_and_rotate(l.k_proj.apply(&x), &l.k_norm, start);
            cache.keys.extend_from_slice(&k.data);
            cache.values.extend_from_slice(&l.v_proj.apply(&x).data);
        }
        Ok(())
    }

    fn attention(&self, w: &DrafterLayerWeights, context: &KvCache, x: &Matrix) -> Matrix {
        let a = &self.config().attention;
        let (d, nq, width) = (a.head_dim, a.num_q_heads, a.kv_width());
        let start = context.len(width);
        let q = self.norm_and_rotate(w.q_proj.apply(x), &w.q_norm, start);
        let own = KvCache {
            keys: self
                .norm_and_rotate(w.k_proj.apply(x), &w.k_norm, start)
                .data,
            values: w.v_proj.apply(x).data,
        };
        let mut y = Matrix::zeros(x.rows, nq * d);
        y.data.par_chunks_mut(d).enumerate().for_each(|(i, out)| {
            let (r, h) = (i / nq, i % nq);
            let g = h / a.group();
            // The context in the window, then every row of the block: a block
            // is never longer than the window.
            let first = (start + r + 1).saturating_sub(a.window).min(start);
            let (mut keys, mut values) = context.head(width, g, d, first..start);
            let (k, v) = own.head(width, g, d, 0..x.rows);
            keys.extend(k);
            values.extend(v);
            let query = &q.row(r)[h * d..(h + 1) * d];
            attend(query, &keys, &values, a.softmax_scale, out);
        });
        w.o_proj.apply(&y)
    }

    /// `f` between the two sides of a convolution.
    fn around(&self, w: &ConvWeights, x: &Matrix, f: impl FnOnce(&Matrix) -> Matrix) -> Matrix {
        let taps = self.config().conv_taps;
        let c = linear_bf16_rows(x, &w.projection);
        convolve(&f(&convolve(x, w, &c, 0, taps)), w, &c, 1, taps)
    }

    /// Propose `drafts` tokens after `anchor`, the token at the position after
    /// `context`.
    pub fn draft(
        &self,
        target: &MuseModel,
        context: &[KvCache],
        anchor: u32,
        drafts: usize,
    ) -> Result<DraftBlock> {
        let (c, w) = (self.config(), &self.weights);
        if drafts == 0 || drafts >= c.block_size {
            return Err(Error::Input(format!(
                "{drafts} drafts from a block of {}",
                c.block_size
            )));
        }
        if context.len() != c.layers {
            return Err(Error::Input("drafter context for another model".into()));
        }
        let mut ids = vec![c.mask_token_id; drafts + 1];
        ids[0] = anchor;
        let mut h = target.embed(&ids)?;
        let eps = c.rms_norm_eps;
        for (l, context) in w.layers.iter().zip(context) {
            let x = rms_norm_rows(h.clone(), Some(&l.input_norm), eps);
            let y = self.around(&l.attention_conv, &x, |x| self.attention(l, context, x));
            residual_add(&mut h, &y);
            let x = rms_norm_rows(h.clone(), Some(&l.post_attention_norm), eps);
            let y = self.around(&l.mlp_conv, &x, |x| mlp(&l.mlp, x));
            residual_add(&mut h, &y);
        }
        let masks: Vec<usize> = (1..=drafts).collect();
        let normed = rms_norm_rows(h.select_rows(&masks), Some(&w.norm), eps);
        let all = target.raw_logits(&normed);
        let mut logits = Matrix::zeros(drafts, c.top_k);
        let mut candidates = Vec::with_capacity(drafts);
        for r in 0..drafts {
            let best = top_k(all.row(r), c.top_k);
            for (o, &t) in logits.row_mut(r).iter_mut().zip(&best) {
                *o = all.row(r)[t as usize];
            }
            candidates.push(best);
        }
        let z = linear_bf16_rows(&normed, &w.selector_projection);
        let (mut scores, mut path) = (Vec::with_capacity(drafts), Vec::with_capacity(drafts));
        let mut at = 0;
        for r in 0..drafts {
            let before = match r {
                0 => vec![anchor; c.top_k],
                _ => candidates[r - 1].clone(),
            };
            let after: Vec<Vec<f32>> = candidates[r]
                .iter()
                .map(|&t| w.successor.row(t as usize))
                .collect();
            let mut s = Matrix::zeros(c.top_k, c.top_k);
            for (p, &t) in before.iter().enumerate() {
                let mut u = w.predecessor.row(t as usize);
                for (u, z) in u.iter_mut().zip(z.row(r)) {
                    *u = bf16_round(*u * z);
                }
                for (i, o) in s.row_mut(p).iter_mut().enumerate() {
                    *o = logits.row(r)[i] + dot(&u, &after[i]);
                }
            }
            at = top_k(s.row(at), 1)[0] as usize;
            path.push(candidates[r][at]);
            scores.push(s);
        }
        Ok(DraftBlock {
            normed,
            candidates,
            logits,
            scores,
            drafts: path,
        })
    }
}

/// The indices of the `k` largest values, best first, ties to the lower one.
/// A NaN ranks below every number.
fn top_k(row: &[f32], k: usize) -> Vec<u32> {
    let key = |i: u32| {
        let v = row[i as usize];
        // `-0` and `+0` tie.
        if v.is_nan() {
            f32::NEG_INFINITY
        } else {
            v + 0.0
        }
    };
    let order = |a: &u32, b: &u32| key(*b).total_cmp(&key(*a)).then(a.cmp(b));
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k, order);
        ids.truncate(k);
    }
    ids.sort_unstable_by(order);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_breaks_ties_by_index() {
        let row = [1.0, 3.0, f32::NAN, 3.0, -0.0, 0.0, 2.0];
        assert_eq!(top_k(&row, 3), [1, 3, 6]);
        assert_eq!(top_k(&row, 6), [1, 3, 6, 0, 4, 5]);
        assert_eq!(top_k(&row, 7).len(), 7);
    }
}
