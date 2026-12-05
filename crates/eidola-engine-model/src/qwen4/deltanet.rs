//! Qwen4's Gated DeltaNet: the shared per-token kernels
//! ([`crate::deltanet`]) with BF16 projections and a sigmoid output gate.
//!
//! Per token, for the block input `x`:
//!
//! 1. `mixed = bf16(W_qkv x)`, `z = bf16(W_z x)`, `b = bf16(W_b x)`,
//!    `a = bf16(W_a x)`.
//! 2. [`conv_step`]: the causal depthwise convolution of width 4 over `mixed`
//!    and the three raw rows before it (zeros before the start), then SiLU.
//! 3. Queries, keys and values split from the convolved row; value head `h`
//!    reads key head `h / (value heads / key heads)`.
//! 4. [`gates`]: `β = bf16(σ(b))`, `α = exp(−exp(A_log) · softplus(a + dt_bias))`.
//! 5. L2-normalised queries and keys; queries divided by `√(key dim)`.
//! 6. The recurrence per value head, its output rounded to BF16.
//! 7. The gated norm with `sigmoid(z)`, then the output projection.

use rayon::prelude::*;

use super::config::DeltaNetSpec;
use crate::deltanet::{
    conv_step, gated_norm_with, gates, l2_normalise, recurrent_output, recurrent_update,
    scale_query,
};
use crate::linear::{Bf16Matrix, linear_bf16_dense, linear_bf16_rows};
use crate::rounding::{bf16_round, sigmoid32};
use crate::tensor::Matrix;

/// One layer's state between tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNetState {
    /// The last `conv_kernel - 1` raw `mixed` rows, oldest first,
    /// `[conv_kernel - 1, conv_dim]`; zeros at the sequence start.
    pub conv: Vec<f32>,
    /// Per value head a `[key dim, value dim]` f32 matrix `S`, row-major.
    pub recurrent: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(spec: &DeltaNetSpec) -> Self {
        DeltaNetState {
            conv: vec![0.0; (spec.conv_kernel - 1) * spec.conv_dim()],
            recurrent: vec![0.0; spec.state_len()],
        }
    }
}

pub struct DeltaNetWeights {
    pub in_proj_qkv: Bf16Matrix,
    pub in_proj_z: Bf16Matrix,
    /// `[value heads, hidden]`.
    pub in_proj_b: Matrix,
    pub in_proj_a: Matrix,
    /// `[conv_dim, conv_kernel]`.
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// The gated norm's plain weight, `[value head dim]`.
    pub norm: Vec<f32>,
    pub out_proj: Bf16Matrix,
}

/// One token from its projections to the gated-norm output
/// (`[value heads · value dim]`), advancing `state`.
#[allow(clippy::too_many_arguments)]
pub fn token_core(
    spec: &DeltaNetSpec,
    w: &DeltaNetWeights,
    state: &mut DeltaNetState,
    mixed: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let cd = spec.conv_dim();
    let mut c = vec![0.0f32; cd];
    conv_step(&mut state.conv, mixed, &w.conv, &mut c);
    let (kd, vd) = (spec.k_head_dim, spec.v_head_dim);
    let key_dim = spec.key_dim();
    let mut q = c[..key_dim].to_vec();
    for qh in q.chunks_exact_mut(kd) {
        l2_normalise(qh);
        scale_query(qh);
    }
    let mut k = c[key_dim..2 * key_dim].to_vec();
    for kh in k.chunks_exact_mut(kd) {
        l2_normalise(kh);
    }
    let v = &c[2 * key_dim..];
    let group = spec.group();
    let mut out = vec![0.0f32; spec.value_dim()];
    state
        .recurrent
        .par_chunks_mut(kd * vd)
        .zip(out.par_chunks_mut(vd))
        .enumerate()
        .for_each(|(h, (s, o))| {
            let kh = h / group;
            let (beta, alpha) = gates(a[h], b[h], w.a_log[h], w.dt_bias[h]);
            recurrent_update(
                s,
                &k[kh * kd..(kh + 1) * kd],
                &v[h * vd..(h + 1) * vd],
                alpha,
                beta,
            );
            let mut raw = vec![0.0f32; vd];
            recurrent_output(s, &q[kh * kd..(kh + 1) * kd], &mut raw);
            for r in raw.iter_mut() {
                *r = bf16_round(*r);
            }
            gated_norm_with(&raw, &z[h * vd..(h + 1) * vd], &w.norm, eps, sigmoid32, o);
        });
    out
}

/// The mixer over the block inputs `x` at consecutive positions from `state`.
pub fn deltanet_mix(
    spec: &DeltaNetSpec,
    w: &DeltaNetWeights,
    state: &mut DeltaNetState,
    x: &Matrix,
    eps: f32,
) -> Matrix {
    let mixed = linear_bf16_rows(x, &w.in_proj_qkv);
    let z = linear_bf16_rows(x, &w.in_proj_z);
    let b = linear_bf16_dense(x, &w.in_proj_b);
    let a = linear_bf16_dense(x, &w.in_proj_a);
    let mut n = Matrix::zeros(x.rows, spec.value_dim());
    for r in 0..x.rows {
        let o = token_core(
            spec,
            w,
            state,
            mixed.row(r),
            z.row(r),
            a.row(r),
            b.row(r),
            eps,
        );
        n.row_mut(r).copy_from_slice(&o);
    }
    linear_bf16_rows(&n, &w.out_proj)
}
