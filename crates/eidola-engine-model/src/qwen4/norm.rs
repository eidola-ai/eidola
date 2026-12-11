//! The zero-centred RMS norm every Qwen4 norm but the DeltaNet's gated one
//! uses: `bf16((x · rsqrt(mean(x²) + eps)) · (1 + w))`, the mean of squares
//! summed in the pinned order and divided by the width, one rounding.

use crate::rounding::{bf16_round, rsqrt32};
use crate::tensor::dot;

/// One row normalised as a whole into `out`; `one_plus_w` is `1 + w`.
pub fn zrms_into(x: &[f32], one_plus_w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), one_plus_w.len());
    let r = rsqrt32(dot(x, x) / x.len() as f32 + eps);
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(one_plus_w) {
        *o = bf16_round((v * r) * w);
    }
}

pub fn zrms(x: &[f32], one_plus_w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    zrms_into(x, one_plus_w, eps, &mut out);
    out
}

/// Each consecutive `group` of `x` normalised alone, with its own slice of
/// `one_plus_w` (the per-stream norms over the four residual streams).
pub fn zrms_grouped(x: &[f32], one_plus_w: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for ((o, xs), w) in out
        .chunks_exact_mut(group)
        .zip(x.chunks_exact(group))
        .zip(one_plus_w.chunks_exact(group))
    {
        zrms_into(xs, w, eps, o);
    }
    out
}
