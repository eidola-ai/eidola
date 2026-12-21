//! The Gated DeltaNet, one token at a time.
//!
//! The token recurrence is the definition: every token, in a prefill, a decode
//! step or a draft check, runs the same step on the state the token before it
//! left. A layer's state and output therefore depend only on the token prefix,
//! and a state saved after any token resumes exactly. The kernels here take a
//! state in and leave the next one in its place; an executor that wants bit
//! equality with this oracle calls them and does not reimplement them.
//!
//! Per token, for the BF16 input `x` of the layer's mixer
//! ([`DeltaNetWeights`] holds the weights):
//!
//! 1. `mixed = fp8(x · W_qkv)`, `z = fp8(x · W_z)`, `b = bf16(x · W_b)`,
//!    `a = bf16(x · W_a)` ([`super::linear`]).
//! 2. [`conv_step`]: a causal depthwise convolution of width 4 over `mixed`
//!    and the three raw rows before it (zeros before the sequence start),
//!    then SiLU.
//! 3. The convolved row splits into queries (key heads × key dim), keys and
//!    values (value heads × value dim); value head `h` reads key head
//!    `h / (value heads / key heads)`.
//! 4. [`gates`]: `β = bf16(σ(b))` and `α = exp(-exp(A_log) · softplus(a + dt_bias))`.
//! 5. [`l2_normalise`] queries and keys; queries are then divided by
//!    `sqrt(key dim)` ([`scale_query`]).
//! 6. [`recurrent_step`] per value head; the output is rounded to BF16.
//! 7. [`gated_norm`] per value head with `silu(z)`, then the output
//!    projection.

use rayon::prelude::*;

pub use crate::deltanet::{
    L2_EPS, conv_step, gates, l2_normalise, recurrent_output, recurrent_step, recurrent_update,
    scale_query,
};

use super::config::DeltaNetSpec;
use super::numeric::{bf16_round, silu32};
use crate::deltanet::gated_norm_with;

/// One layer's state between tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNetState {
    /// The last `conv_kernel - 1` raw `mixed` rows (before the convolution),
    /// oldest first, `[conv_kernel - 1, conv_dim]`. Zeros at the sequence
    /// start.
    pub conv: Vec<f32>,
    /// Per value head a `[key dim, value dim]` f32 matrix `S`, row-major:
    /// `S[h][i][j]` at `(h · key_dim + i) · value_dim + j`.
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

/// The gated RMS norm of one value head:
/// `bf16( bf16( w · bf16(o · rsqrt(mean(o²) + eps)) ) · silu(z) )`, with
/// `o` the head's BF16 output, the plain (not zero-centred) weight `w`, and
/// `silu` in f32.
pub fn gated_norm(o: &[f32], z: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    gated_norm_with(o, z, weight, eps, silu32, out);
}

/// The per-token part of the mixer, after the projections and before the
/// output projection: from `mixed`, `z`, `a` and `b` of one token to the
/// gated-norm output (`[value heads · value dim]`), advancing `state`.
#[allow(clippy::too_many_arguments)]
pub fn token_core(
    spec: &DeltaNetSpec,
    state: &mut DeltaNetState,
    mixed: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    w: &CoreWeights<'_>,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; spec.value_dim()];
    token_step(spec, state, mixed, a, b, w, Some((z, eps, &mut out)));
    out
}

/// [`token_core`]'s advance of `state` alone, for a position whose output is not
/// needed (a fold over kept inputs): the same operations on the state, with the
/// queries, the output and the gated norm left out. `state` ends as
/// [`token_core`] leaves it, bit for bit.
pub fn token_state(
    spec: &DeltaNetSpec,
    state: &mut DeltaNetState,
    mixed: &[f32],
    a: &[f32],
    b: &[f32],
    w: &CoreWeights<'_>,
) {
    token_step(spec, state, mixed, a, b, w, None);
}

/// One token through the convolution and the recurrence, and, with `output`
/// (`z`, the norm's epsilon, the destination), the recurrence's output and the
/// gated norm.
fn token_step(
    spec: &DeltaNetSpec,
    state: &mut DeltaNetState,
    mixed: &[f32],
    a: &[f32],
    b: &[f32],
    w: &CoreWeights<'_>,
    output: Option<(&[f32], f32, &mut [f32])>,
) {
    let cd = spec.conv_dim();
    assert_eq!(mixed.len(), cd);
    let mut c = vec![0.0f32; cd];
    conv_step(&mut state.conv, mixed, w.conv, &mut c);
    let (kd, vd) = (spec.k_head_dim, spec.v_head_dim);
    let key_dim = spec.key_dim();
    let mut k = c[key_dim..2 * key_dim].to_vec();
    for kh in k.chunks_exact_mut(kd) {
        l2_normalise(kh);
    }
    let v = &c[2 * key_dim..];
    let group = spec.group();
    let update = |h: usize, s: &mut [f32]| {
        let kh = h / group;
        let (beta, alpha) = gates(a[h], b[h], w.a_log[h], w.dt_bias[h]);
        recurrent_update(
            s,
            &k[kh * kd..(kh + 1) * kd],
            &v[h * vd..(h + 1) * vd],
            alpha,
            beta,
        );
    };
    let Some((z, eps, out)) = output else {
        state
            .recurrent
            .par_chunks_mut(kd * vd)
            .enumerate()
            .for_each(|(h, s)| update(h, s));
        return;
    };
    assert_eq!(out.len(), spec.value_dim());
    let mut q = c[..key_dim].to_vec();
    for qh in q.chunks_exact_mut(kd) {
        l2_normalise(qh);
        scale_query(qh);
    }
    state
        .recurrent
        .par_chunks_mut(kd * vd)
        .zip(out.par_chunks_mut(vd))
        .enumerate()
        .for_each(|(h, (s, o))| {
            let kh = h / group;
            let (beta, alpha) = gates(a[h], b[h], w.a_log[h], w.dt_bias[h]);
            let mut raw = vec![0.0f32; vd];
            recurrent_step(
                s,
                &q[kh * kd..(kh + 1) * kd],
                &k[kh * kd..(kh + 1) * kd],
                &v[h * vd..(h + 1) * vd],
                alpha,
                beta,
                &mut raw,
            );
            for r in raw.iter_mut() {
                *r = bf16_round(*r);
            }
            gated_norm(&raw, &z[h * vd..(h + 1) * vd], w.norm, eps, o);
        });
}

/// The small per-layer tensors [`token_core`] reads.
pub struct CoreWeights<'a> {
    /// `[conv_dim, conv_kernel]`.
    pub conv: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    /// The gated norm's plain weight, `[value dim]`.
    pub norm: &'a [f32],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_state_advances_as_token_core_does() {
        let spec = DeltaNetSpec {
            num_k_heads: 2,
            num_v_heads: 4,
            k_head_dim: 16,
            v_head_dim: 8,
            conv_kernel: 4,
        };
        let val = |i: usize, m: usize| bf16_round(((i * 37 + m * 11) % 23) as f32 / 23.0 - 0.5);
        let cd = spec.conv_dim();
        let conv: Vec<f32> = (0..cd * spec.conv_kernel).map(|i| val(i, 1)).collect();
        let a_log: Vec<f32> = (0..spec.num_v_heads).map(|i| 0.3 * i as f32).collect();
        let dt_bias: Vec<f32> = (0..spec.num_v_heads).map(|i| val(i, 2)).collect();
        let norm: Vec<f32> = (0..spec.v_head_dim)
            .map(|i| 0.9 + 0.01 * i as f32)
            .collect();
        let w = CoreWeights {
            conv: &conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
        };
        let (mut full, mut state_only) = (DeltaNetState::new(&spec), DeltaNetState::new(&spec));
        for t in 0..12 {
            let mixed: Vec<f32> = (0..cd).map(|i| val(i, 3 + t)).collect();
            let z: Vec<f32> = (0..spec.value_dim()).map(|i| val(i, 5 + t)).collect();
            let a: Vec<f32> = (0..spec.num_v_heads).map(|i| val(i, 7 + t)).collect();
            let b: Vec<f32> = (0..spec.num_v_heads).map(|i| val(i, 9 + t)).collect();
            token_core(&spec, &mut full, &mixed, &z, &a, &b, &w, 1e-6);
            token_state(&spec, &mut state_only, &mixed, &a, &b, &w);
            let bits = |s: &DeltaNetState| {
                (s.conv.iter().chain(&s.recurrent))
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&full), bits(&state_only), "after token {t}");
        }
        assert!(full.recurrent.iter().any(|v| *v != 0.0));
    }
}
