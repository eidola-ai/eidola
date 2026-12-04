//! The Gated DeltaNet's per-token kernels, shared by Qwen3.8, Qwen3.5 and
//! Qwen4.
//!
//! The token recurrence is the definition: every token, in a prefill, a decode
//! step or a draft check, runs the same step on the state the token before it
//! left, so a layer's state and output depend only on the token prefix. The
//! kernels here take a state in and leave the next one in its place; the
//! architectures' modules compose them (their head counts, projections and
//! output gates differ), and an executor that wants bit equality with the
//! oracle calls them rather than reimplementing them.

use crate::rounding::{bf16_round, exp32, pinned_sum, rsqrt32, sigmoid32, silu32, softplus32};

/// The epsilon of the query and key L2 norms (inside the root).
pub const L2_EPS: f32 = 1e-6;

/// The causal depthwise convolution for one token, then SiLU.
///
/// `history` holds the `K - 1` raw rows before this one, oldest first, and is
/// shifted to end with `mixed`. `weight` is `[channels, K]`, tap `K - 1`
/// multiplying the current token. Per channel the products are summed in tap
/// order, oldest first, in f32 (each product of two BF16 values is exact), and
/// rounded to BF16; then `out = bf16(silu(that))`.
pub fn conv_step(history: &mut [f32], mixed: &[f32], weight: &[f32], out: &mut [f32]) {
    let c = mixed.len();
    let k = weight.len() / c;
    assert_eq!(weight.len(), c * k);
    assert_eq!(history.len(), (k - 1) * c);
    assert_eq!(out.len(), c);
    for ch in 0..c {
        let w = &weight[ch * k..(ch + 1) * k];
        let mut acc = w[0] * if k == 1 { mixed[ch] } else { history[ch] };
        for (j, &wj) in w.iter().enumerate().skip(1) {
            let v = if j == k - 1 {
                mixed[ch]
            } else {
                history[j * c + ch]
            };
            acc += wj * v;
        }
        out[ch] = bf16_round(silu32(bf16_round(acc)));
    }
    if k > 1 {
        history.copy_within(c.., 0);
        history[(k - 2) * c..].copy_from_slice(mixed);
    }
}

/// `(β, α)` of one value head: `β = bf16(σ(b))`, and with
/// `g = -exp(A_log) · softplus(a + dt_bias)` (f32), `α = exp(g)`.
#[inline]
pub fn gates(a: f32, b: f32, a_log: f32, dt_bias: f32) -> (f32, f32) {
    let beta = bf16_round(sigmoid32(b));
    let g = -exp32(a_log) * softplus32(a + dt_bias);
    (beta, exp32(g))
}

/// `x · rsqrt(Σx² + 1e-6)` in place, the sum in the pinned order.
pub fn l2_normalise(x: &mut [f32]) {
    let sq: Vec<f32> = x.iter().map(|v| v * v).collect();
    let r = rsqrt32(pinned_sum(&sq) + L2_EPS);
    for v in x {
        *v *= r;
    }
}

/// Queries are divided by `sqrt(key dim)`, rounded to f32.
pub fn scale_query(q: &mut [f32]) {
    let d = (q.len() as f64).sqrt() as f32;
    for v in q {
        *v /= d;
    }
}

/// One step of one value head's recurrence, in f32:
///
/// ```text
/// S ← α·S;  r_j = Σ_i S_ij k_i;  δ_j = (v_j − r_j)·β;  S_ij ← S_ij + k_i δ_j;  o_j = Σ_i S_ij q_i
/// ```
///
/// Both sums run over the key dimension `i` in the pinned order
/// ([`pinned_sum`]). `state` is `[key dim, value dim]`; `out` gets `o`, not
/// yet rounded. It is [`recurrent_update`] then [`recurrent_output`].
pub fn recurrent_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    out: &mut [f32],
) {
    recurrent_update(state, k, v, alpha, beta);
    recurrent_output(state, q, out);
}

/// The state's part of [`recurrent_step`]:
/// `S ← α·S;  r_j = Σ_i S_ij k_i;  δ_j = (v_j − r_j)·β;  S_ij ← S_ij + k_i δ_j`.
pub fn recurrent_update(state: &mut [f32], k: &[f32], v: &[f32], alpha: f32, beta: f32) {
    let dk = k.len();
    let dv = v.len();
    assert_eq!(state.len(), dk * dv);
    for s in state.iter_mut() {
        *s *= alpha;
    }
    let mut col = vec![0.0f32; dk];
    let mut delta = vec![0.0f32; dv];
    for j in 0..dv {
        for i in 0..dk {
            col[i] = state[i * dv + j] * k[i];
        }
        delta[j] = (v[j] - pinned_sum(&col)) * beta;
    }
    for i in 0..dk {
        for j in 0..dv {
            state[i * dv + j] += k[i] * delta[j];
        }
    }
}

/// The output's part of [`recurrent_step`], from the updated state:
/// `o_j = Σ_i S_ij q_i`.
pub fn recurrent_output(state: &[f32], q: &[f32], out: &mut [f32]) {
    let dk = q.len();
    let dv = out.len();
    assert_eq!(state.len(), dk * dv);
    let mut col = vec![0.0f32; dk];
    for j in 0..dv {
        for i in 0..dk {
            col[i] = state[i * dv + j] * q[i];
        }
        out[j] = pinned_sum(&col);
    }
}

/// The gated RMS norm of one value head:
/// `bf16( bf16( w · bf16(o · rsqrt(mean(o²) + eps)) ) · act(z) )`, with
/// `o` the head's BF16 output, the plain (not zero-centred) weight `w`, and
/// the output gate's activation `act` (SiLU or sigmoid) in f32.
pub fn gated_norm_with(
    o: &[f32],
    z: &[f32],
    weight: &[f32],
    eps: f32,
    act: fn(f32) -> f32,
    out: &mut [f32],
) {
    let sq: Vec<f32> = o.iter().map(|v| v * v).collect();
    let r = rsqrt32(pinned_sum(&sq) / o.len() as f32 + eps);
    for (((dst, &x), &g), &w) in out.iter_mut().zip(o).zip(z).zip(weight) {
        let n = bf16_round(w * bf16_round(x * r));
        *dst = bf16_round(n * act(g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_reads_zeros_before_the_start_and_the_newest_tap_last() {
        // Two channels, width 4: channel 0 weights [1, 2, 4, 8], channel 1 [0, 0, 0, 1].
        let w = [1.0, 2.0, 4.0, 8.0, 0.0, 0.0, 0.0, 1.0];
        let mut hist = vec![0.0f32; 6];
        let mut out = [0.0f32; 2];
        conv_step(&mut hist, &[1.0, 3.0], &w, &mut out);
        assert_eq!(out, [bf16_round(silu32(8.0)), bf16_round(silu32(3.0))]);
        conv_step(&mut hist, &[0.5, -1.0], &w, &mut out);
        // Channel 0: 4·1 + 8·0.5 = 8.
        assert_eq!(out[0], bf16_round(silu32(8.0)));
        assert_eq!(hist, [0.0, 0.0, 1.0, 3.0, 0.5, -1.0]);
    }

    /// `token_state` leaves the state `token_core` leaves, bit for bit, over a
    /// run of tokens from a non-trivial state.

    #[test]
    fn a_decay_of_one_and_beta_of_one_writes_the_value() {
        // With S = 0, α = 1, β = 1 and a unit key, S becomes k vᵀ and o = (q·k) v.
        let (dk, dv) = (4, 3);
        let mut s = vec![0.0f32; dk * dv];
        let k = [1.0, 0.0, 0.0, 0.0];
        let q = [0.5, 0.0, 0.0, 0.0];
        let v = [2.0, -1.0, 4.0];
        let mut o = [0.0f32; 3];
        recurrent_step(&mut s, &q, &k, &v, 1.0, 1.0, &mut o);
        assert_eq!(o, [1.0, -0.5, 2.0]);
        // A second write of the same value with the same key changes nothing.
        recurrent_step(&mut s, &q, &k, &v, 1.0, 1.0, &mut o);
        assert_eq!(o, [1.0, -0.5, 2.0]);
        // Decay is applied before the read: α = ½ halves S, and δ restores it.
        recurrent_step(&mut s, &q, &k, &v, 0.5, 1.0, &mut o);
        assert_eq!(o, [1.0, -0.5, 2.0]);
        recurrent_step(&mut s, &q, &k, &v, 0.5, 0.0, &mut o);
        assert_eq!(o, [0.5, -0.25, 1.0]);
    }
}
