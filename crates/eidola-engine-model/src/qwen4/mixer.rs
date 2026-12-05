//! The residual mixer: four BF16 streams in, one block input out, and the
//! block's output added back to each stream with its own weight.
//!
//! For the streams `H` (`streams · hidden` per position):
//!
//! 1. `Hn = zrms_g(H)`, each stream normalised alone.
//! 2. `a = bf16(silu(bf16(bf16(W_down Hn) / streams)))` (the bottleneck).
//! 3. `m = bf16(σ(bf16(W_up a)))`, one weight per stream element.
//! 4. `x = bf16((Σ_s bf16(m_s ⊙ Hn_s)) / streams)`, the sum over streams in f32
//!    in stream order: the block's input.
//! 5. `β_s = bf16(2 · bf16(σ(bf16(bf16(W_inject Hn)_s / streams))))`.
//!
//! After the block computes `y`, [`combine`]: `H_s ← bf16(H_s + bf16(y ⊙ β_s))`.
//! The model's last mixer has no injection weight and stops at step 4.

use super::norm::zrms_grouped;
use crate::linear::{Bf16Matrix, linear_bf16_dense, linear_bf16_rows};
use crate::rounding::{bf16_round, pinned_sum, sigmoid32, silu32};
use crate::tensor::Matrix;

/// One mixer's weights.
pub struct MixerWeights {
    /// `1 + w` of the per-stream norm, `streams · hidden`.
    pub norm: Vec<f32>,
    /// `[rank, streams · hidden]`.
    pub down: Bf16Matrix,
    /// `[streams · hidden, rank]`.
    pub up: Bf16Matrix,
    /// `[streams, streams · hidden]`; absent in the model's last mixer.
    pub inject: Option<Matrix>,
}

/// A mixer's output over a batch of positions.
pub struct Mixed {
    /// The block's input, `[rows, hidden]`.
    pub x: Matrix,
    /// Per position, each stream's weight for the block's output,
    /// `[rows, streams]` (empty for the last mixer).
    pub beta: Matrix,
}

/// Steps 1–5 over every row of `h` (`[rows, streams · hidden]`).
pub fn mix(w: &MixerWeights, h: &Matrix, hidden: usize, eps: f32) -> Mixed {
    let streams = h.cols / hidden;
    let sf = streams as f32;
    let mut hn = Matrix::zeros(h.rows, h.cols);
    for r in 0..h.rows {
        hn.row_mut(r)
            .copy_from_slice(&zrms_grouped(h.row(r), &w.norm, hidden, eps));
    }
    let mut a = linear_bf16_rows(&hn, &w.down);
    for v in a.data.iter_mut() {
        *v = bf16_round(silu32(bf16_round(*v / sf)));
    }
    let mut m = linear_bf16_rows(&a, &w.up);
    for v in m.data.iter_mut() {
        *v = bf16_round(sigmoid32(*v));
    }
    let mut x = Matrix::zeros(h.rows, hidden);
    let mut terms = vec![0.0f32; streams];
    for r in 0..h.rows {
        let (mr, nr) = (m.row(r), hn.row(r));
        for (i, o) in x.row_mut(r).iter_mut().enumerate() {
            for (s, t) in terms.iter_mut().enumerate() {
                *t = bf16_round(mr[s * hidden + i] * nr[s * hidden + i]);
            }
            *o = bf16_round(pinned_sum(&terms) / sf);
        }
    }
    let beta = match &w.inject {
        None => Matrix::zeros(h.rows, 0),
        Some(inj) => {
            let mut b = linear_bf16_dense(&hn, inj);
            for v in b.data.iter_mut() {
                *v = bf16_round(2.0 * bf16_round(sigmoid32(bf16_round(*v / sf))));
            }
            b
        }
    };
    Mixed { x, beta }
}

/// `H_s ← bf16(H_s + bf16(y ⊙ β_s))` for every row.
pub fn combine(h: &mut Matrix, y: &Matrix, beta: &Matrix) {
    let hidden = y.cols;
    for r in 0..h.rows {
        let (yr, br) = (y.row(r), beta.row(r));
        for (s, hs) in h.row_mut(r).chunks_exact_mut(hidden).enumerate() {
            for (o, &v) in hs.iter_mut().zip(yr) {
                *o = bf16_round(*o + bf16_round(v * br[s]));
            }
        }
    }
}
