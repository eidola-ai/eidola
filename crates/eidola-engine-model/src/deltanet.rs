//! The Gated DeltaNet, one token at a time, as Qwen3.8, Qwen3.5 and Qwen4 run
//! it.
//!
//! The token recurrence is the definition: every token, in a prefill, a decode
//! step or a draft check, runs the same step on the state the token before it
//! left, so a layer's state and output depend only on the token prefix, and a
//! state saved after any token resumes exactly. The kernels here take a state
//! in and leave the next one in its place; an executor that wants bit equality
//! with the oracle calls them rather than reimplementing them.
//!
//! Per token, for the BF16 input `x` of the layer's mixer:
//!
//! 1. `mixed = x · W_qkv`, `z = x · W_z`, `b = bf16(x · W_b)`,
//!    `a = bf16(x · W_a)`, by the architecture's module: the first two are FP8
//!    products where the checkpoint stores them so (Qwen3.8), BF16 ones
//!    otherwise (Qwen3.5, Qwen4).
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
//! 7. [`gated_norm_with`] per value head with `gate(z)` ([`CoreWeights::gate`]),
//!    then the output projection, again the module's.
//!
//! [`token_core`] is steps 2 to 7 without the projections; [`token_state`] the
//! part of them that advances the state.

use rayon::prelude::*;

use crate::rounding::{bf16_round, exp32, pinned_sum, rsqrt32, sigmoid32, silu32, softplus32};

/// The epsilon of the query and key L2 norms (inside the root).
pub const L2_EPS: f32 = 1e-6;

/// Gated DeltaNet's geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaNetSpec {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    /// Width of the causal depthwise convolution (taps, current token last).
    pub conv_kernel: usize,
}

impl DeltaNetSpec {
    pub fn key_dim(&self) -> usize {
        self.num_k_heads * self.k_head_dim
    }
    pub fn value_dim(&self) -> usize {
        self.num_v_heads * self.v_head_dim
    }
    /// Channels of the convolution: queries, keys, values.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// Value heads per key head; value head `h` reads key head `h / group`.
    pub fn group(&self) -> usize {
        self.num_v_heads / self.num_k_heads
    }
    /// f32 elements of one layer's recurrent state.
    pub fn state_len(&self) -> usize {
        self.num_v_heads * self.k_head_dim * self.v_head_dim
    }
}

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

/// What [`token_core`] reads of one layer.
pub struct CoreWeights<'a> {
    /// `[conv_dim, conv_kernel]`.
    pub conv: &'a [f32],
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    /// The gated norm's plain weight, `[value head dim]`, and its epsilon.
    pub norm: &'a [f32],
    pub eps: f32,
    /// The output gate's activation: SiLU (Qwen3.8, Qwen3.5) or sigmoid (Qwen4).
    pub gate: fn(f32) -> f32,
}

/// The per-token part of the mixer, after the projections and before the
/// output projection: from `mixed`, `z`, `a` and `b` of one token to the
/// gated-norm output (`[value heads · value dim]`), advancing `state`.
pub fn token_core(
    spec: &DeltaNetSpec,
    state: &mut DeltaNetState,
    mixed: &[f32],
    z: &[f32],
    a: &[f32],
    b: &[f32],
    w: &CoreWeights<'_>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; spec.value_dim()];
    token_step(spec, state, mixed, a, b, w, Some((z, &mut out)));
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
/// (`z` and the destination), the recurrence's output and the gated norm.
fn token_step(
    spec: &DeltaNetSpec,
    state: &mut DeltaNetState,
    mixed: &[f32],
    a: &[f32],
    b: &[f32],
    w: &CoreWeights<'_>,
    output: Option<(&[f32], &mut [f32])>,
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
    let Some((z, out)) = output else {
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
            gated_norm_with(&raw, &z[h * vd..(h + 1) * vd], w.norm, w.eps, w.gate, o);
        });
}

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

/// Evaluates `$call` with the tile `$t`, its width the constant [`TILE`]
/// when the tile is whole, so the inlined loops have a fixed length.
macro_rules! at_width {
    ($t:ident, $call:expr) => {
        if $t.w == TILE {
            let $t = Tile { w: TILE, ..$t };
            $call
        } else {
            $call
        }
    };
}

/// One step of one value head's recurrence, in f32:
///
/// ```text
/// S ← α·S;  r_j = Σ_i S_ij k_i;  δ_j = (v_j − r_j)·β;  S_ij ← S_ij + k_i δ_j;  o_j = Σ_i S_ij q_i
/// ```
///
/// Both sums run over the key dimension `i` in the pinned order
/// ([`pinned_sum`]). `state` is `[key dim, value dim]`; `out` gets `o`, not
/// yet rounded. It is [`recurrent_update`] then [`recurrent_output`], bit for
/// bit, with the update's write and the output's read in one sweep.
pub fn recurrent_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    out: &mut [f32],
) {
    let (dk, dv) = (k.len(), v.len());
    assert_eq!(state.len(), dk * dv);
    assert_eq!(q.len(), dk);
    assert_eq!(out.len(), dv);
    let (mut lanes, mut delta) = (Lanes::new(), [0.0f32; TILE]);
    for t in tiles(dv) {
        let (v, out) = (&v[t.cols()], &mut out[t.cols()]);
        at_width!(
            t,
            update_tile(
                state,
                k,
                v,
                alpha,
                beta,
                t,
                &mut lanes,
                &mut delta,
                Some((q, out))
            )
        );
    }
}

/// The state's part of [`recurrent_step`]:
/// `S ← α·S;  r_j = Σ_i S_ij k_i;  δ_j = (v_j − r_j)·β;  S_ij ← S_ij + k_i δ_j`.
pub fn recurrent_update(state: &mut [f32], k: &[f32], v: &[f32], alpha: f32, beta: f32) {
    let (dk, dv) = (k.len(), v.len());
    assert_eq!(state.len(), dk * dv);
    let (mut lanes, mut delta) = (Lanes::new(), [0.0f32; TILE]);
    for t in tiles(dv) {
        let v = &v[t.cols()];
        at_width!(
            t,
            update_tile(state, k, v, alpha, beta, t, &mut lanes, &mut delta, None)
        );
    }
}

/// The output's part of [`recurrent_step`], from the updated state:
/// `o_j = Σ_i S_ij q_i`.
pub fn recurrent_output(state: &[f32], q: &[f32], out: &mut [f32]) {
    let dk = q.len();
    let dv = out.len();
    assert_eq!(state.len(), dk * dv);
    let mut lanes = Lanes::new();
    for t in tiles(dv) {
        let out = &mut out[t.cols()];
        at_width!(t, output_tile(state, q, t, &mut lanes, out));
    }
}

/// Value columns one sweep of the recurrence covers. Columns are independent
/// (each has its own `δ_j` and `o_j`), so wider heads run in tiles of this
/// width and the accumulators stay on the stack, whatever the shape.
const TILE: usize = 128;

/// The lanes of [`pinned_sum`].
const LANES: usize = 16;

/// Columns `c0..c0 + w` of a state with `dv` columns per row.
#[derive(Clone, Copy)]
struct Tile {
    dv: usize,
    c0: usize,
    w: usize,
}

impl Tile {
    fn cols(self) -> std::ops::Range<usize> {
        self.c0..self.c0 + self.w
    }

    fn row(self, i: usize) -> std::ops::Range<usize> {
        i * self.dv + self.c0..i * self.dv + self.c0 + self.w
    }
}

fn tiles(dv: usize) -> impl Iterator<Item = Tile> {
    (0..dv).step_by(TILE).map(move |c0| Tile {
        dv,
        c0,
        w: TILE.min(dv - c0),
    })
}

/// [`pinned_sum`] over the key dimension for a tile of columns at once, the
/// state read row by row: row `i` of the whole 16-row chunks adds into lane
/// `i % 16`, the remaining rows into the tail, each from `+0` and in
/// ascending `i`; then the lanes fold by halves and the tail is added to
/// lane 0, exactly as [`pinned_sum`] reduces one column.
struct Lanes {
    acc: [[f32; TILE]; LANES],
    tail: [f32; TILE],
}

impl Lanes {
    fn new() -> Self {
        Lanes {
            acc: [[0.0; TILE]; LANES],
            tail: [0.0; TILE],
        }
    }

    #[inline(always)]
    fn clear(&mut self, w: usize) {
        for lane in &mut self.acc {
            lane[..w].fill(0.0);
        }
        self.tail[..w].fill(0.0);
    }

    /// Calls `f(i, accumulator)` for every row `i` of `dk`, in ascending
    /// order: the rows of the whole 16-row chunks with their lanes, then the
    /// rest with the tail.
    #[inline(always)]
    fn rows(&mut self, dk: usize, mut f: impl FnMut(usize, &mut [f32; TILE])) {
        let full = dk / LANES * LANES;
        for c in (0..full).step_by(LANES) {
            for (l, acc) in self.acc.iter_mut().enumerate() {
                f(c + l, acc);
            }
        }
        for i in full..dk {
            f(i, &mut self.tail);
        }
    }

    #[inline(always)]
    fn finish(&mut self, w: usize, dst: &mut [f32]) {
        let mut half = LANES / 2;
        while half > 0 {
            let (lo, hi) = self.acc.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(&*hi) {
                for (x, &y) in a[..w].iter_mut().zip(&b[..w]) {
                    *x += y;
                }
            }
            half /= 2;
        }
        for ((d, &a), &t) in dst.iter_mut().zip(&self.acc[0][..w]).zip(&self.tail[..w]) {
            *d = a + t;
        }
    }
}

/// The update over one tile (`v` its columns): the first sweep reads the
/// decayed state `α·S` and sums `Σ_i (α·S_ij) k_i`, giving
/// `δ_j = (v_j − that)·β`; the second stores `α·S_ij + k_i δ_j` (the decay
/// recomputed, the same f32 product, so the state is written once), and with
/// `(q, out)` also sums `o_j = Σ_i S_ij q_i` from the updated values.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn update_tile(
    state: &mut [f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    t: Tile,
    lanes: &mut Lanes,
    delta: &mut [f32; TILE],
    output: Option<(&[f32], &mut [f32])>,
) {
    let (dk, w) = (k.len(), t.w);
    let delta = &mut delta[..w];
    lanes.clear(w);
    lanes.rows(dk, |i, acc| {
        let ki = k[i];
        for (&s, a) in state[t.row(i)].iter().zip(acc) {
            *a += s * alpha * ki;
        }
    });
    lanes.finish(w, delta);
    for (d, &vj) in delta.iter_mut().zip(v) {
        *d = (vj - *d) * beta;
    }
    let Some((q, out)) = output else {
        for (i, &ki) in k.iter().enumerate() {
            for (s, &d) in state[t.row(i)].iter_mut().zip(&*delta) {
                *s = *s * alpha + ki * d;
            }
        }
        return;
    };
    lanes.clear(w);
    lanes.rows(dk, |i, acc| {
        let (ki, qi) = (k[i], q[i]);
        for ((s, &d), a) in state[t.row(i)].iter_mut().zip(&*delta).zip(acc) {
            *s = *s * alpha + ki * d;
            *a += *s * qi;
        }
    });
    lanes.finish(w, out);
}

/// `o_j = Σ_i S_ij q_i` over one tile.
#[inline(always)]
fn output_tile(state: &[f32], q: &[f32], t: Tile, lanes: &mut Lanes, out: &mut [f32]) {
    let dk = q.len();
    lanes.clear(t.w);
    lanes.rows(dk, |i, acc| {
        let qi = q[i];
        for (&s, a) in state[t.row(i)].iter().zip(acc) {
            *a += s * qi;
        }
    });
    lanes.finish(t.w, out);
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
            eps: 1e-6,
            gate: silu32,
        };
        let (mut full, mut state_only) = (DeltaNetState::new(&spec), DeltaNetState::new(&spec));
        for t in 0..12 {
            let mixed: Vec<f32> = (0..cd).map(|i| val(i, 3 + t)).collect();
            let z: Vec<f32> = (0..spec.value_dim()).map(|i| val(i, 5 + t)).collect();
            let a: Vec<f32> = (0..spec.num_v_heads).map(|i| val(i, 7 + t)).collect();
            let b: Vec<f32> = (0..spec.num_v_heads).map(|i| val(i, 9 + t)).collect();
            token_core(&spec, &mut full, &mixed, &z, &a, &b, &w);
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
