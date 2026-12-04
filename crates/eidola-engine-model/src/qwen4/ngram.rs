//! The hashed n-gram embedding and its injection into the residual streams.
//!
//! **Hash** (exact integer arithmetic). At position `t` the context is
//! `c_0 = x_t` and, for `s ≥ 1`, `c_s = x_{t−s}` unless the sequence starts
//! after `t − s` or a reset token occurs at `t−s+1 … t−1`, in which case
//! `c_s` is the reset token. The current token is never replaced. For each
//! order `n = 2 … ngram_size`, `m_n = c_0·M_0 ⊕ … ⊕ c_{n−1}·M_{n−1}` (the
//! products stay below 2^63), and order `n`'s heads read rows
//! `offset_h + m_n mod size_h` of one table. The multipliers come from a
//! SplitMix64 stream seeded by the configuration, the head sizes are the
//! primes after `vocab_base − 1`; the checkpoint stores both, and the loader
//! checks them against this recomputation.
//!
//! **Rows.** The table is FP8 E4M3 with one BF16 scale; a row is
//! `bf16(code · scale)`. The heads' rows concatenate, head-major, into `E`.
//!
//! **Injection** ([`inject`]), for the four-stream state `H` entering the
//! layer: `K = zrms_g(bf16(W_k E))` (one key per stream), `V = bf16(W_v E)`,
//! `Q = zrms_g(H)`; per stream `d = bf16(Σ bf16(K_s ⊙ Q_s))` (f32 sum, pinned
//! order), `d = bf16(d / √hidden)`, `g = bf16(√max(|d|, 10⁻⁶)) · sign(d)`,
//! `G_s = bf16(bf16(σ(g)) · V)`; `N = zrms_g(G)`; a causal depthwise
//! convolution of `N` with dilation `ngram_size` (taps oldest first, f32, one
//! rounding, then SiLU) gives `C`; `H ← bf16(H + bf16(G + C))`.

use super::config::NgramSpec;
use super::norm::zrms_grouped;
use crate::rounding::{bf16_round, pinned_sum, sigmoid32, silu32};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
/// Each injection's seed is offset by this times its index.
const LAYER_SEED_STRIDE: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    let v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// The hash's multipliers for injection `index`: odd numbers small enough
/// that a token id times one stays below 2^63.
pub fn layer_multipliers(vocab: usize, ngram_size: usize, index: usize, seed: u64) -> Vec<u64> {
    let max_long = (1u64 << 63) - 1;
    let multiplier_max = max_long / (vocab.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base = seed.wrapping_add(LAYER_SEED_STRIDE.wrapping_mul(index as u64));
    (0..ngram_size as u64)
        .map(|i| {
            2 * (splitmix64(base.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1))) % half_bound) + 1
        })
        .collect()
}

pub fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The table's layout for injection `index`: each head's size (a prime) and
/// first row, and the total rows padded to `divisible_by`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableLayout {
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    pub padded_rows: u64,
}

pub fn table_layout(spec: &NgramSpec, index: usize) -> TableLayout {
    let heads = spec.heads();
    // The primes after `vocab_base − 1`, the first `index · heads` belonging
    // to earlier injections.
    let mut p = spec.vocab_base - 1;
    let mut next_prime = || {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
        p
    };
    for _ in 0..index * heads {
        next_prime();
    }
    let sizes: Vec<u64> = (0..heads).map(|_| next_prime()).collect();
    let mut offsets = Vec::with_capacity(heads);
    let mut total = 0u64;
    for &s in &sizes {
        offsets.push(total);
        total += s;
    }
    TableLayout {
        sizes,
        offsets,
        padded_rows: total.div_ceil(spec.divisible_by) * spec.divisible_by,
    }
}

/// The table rows of one position: `[heads]` row indices.
pub fn row_ids(
    spec: &NgramSpec,
    layout: &TableLayout,
    multipliers: &[u64],
    context: &[u32],
    token: u32,
) -> Vec<u64> {
    let n = spec.ngram_size;
    debug_assert_eq!(context.len(), n - 1);
    // c_0 = token; c_s from the raw previous tokens (newest last), reset-aware.
    let reset = spec.reset_token;
    let mut c = vec![token as u64; n];
    let mut crossed = false;
    for s in 1..n {
        let prev = context[n - 1 - s];
        c[s] = if crossed { reset as u64 } else { prev as u64 };
        crossed |= prev == reset;
    }
    let mut ids = Vec::with_capacity(spec.heads());
    let mut mixed = c[0] * multipliers[0];
    for order in 2..=n {
        mixed ^= c[order - 1] * multipliers[order - 1];
        let first = (order - 2) * spec.heads_per_ngram;
        for h in first..first + spec.heads_per_ngram {
            ids.push(layout.offsets[h] + mixed % layout.sizes[h]);
        }
    }
    ids
}

/// The context after `token`: the previous `ngram_size − 1` raw ids, oldest
/// first.
pub fn advance_context(context: &mut [u32], token: u32) {
    if context.is_empty() {
        return;
    }
    context.rotate_left(1);
    *context.last_mut().expect("non-empty") = token;
}

/// The injection's per-sequence state.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramState {
    /// The previous `ngram_size − 1` token ids, oldest first; the reset token
    /// before the sequence start.
    pub context: Vec<u32>,
    /// The convolution's input `N` at the last `conv_history` positions,
    /// oldest first, `[conv_history, streams · hidden]`; zeros at the start.
    pub conv: Vec<f32>,
}

impl NgramState {
    pub fn new(spec: &NgramSpec, stream_width: usize) -> Self {
        NgramState {
            context: vec![spec.reset_token; spec.context()],
            conv: vec![0.0; spec.conv_history() * stream_width],
        }
    }
}

/// The small tensors of one injection's gate and convolution, and its widths.
pub struct InjectWeights<'a> {
    /// Width of one stream.
    pub hidden: usize,
    pub eps: f32,
    /// `1 + w` of the key, query and convolution-input norms (each
    /// `streams · hidden`, normalised per stream).
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    /// `[streams · hidden, conv_kernel]`.
    pub conv: &'a [f32],
}

/// One position's injection: `h` (the four streams, BF16 values) gains
/// `bf16(G + C)`, from `key` (`bf16(W_k E)`, `streams · hidden`) and `value`
/// (`bf16(W_v E)`, `hidden`). `state.conv` advances by one position.
pub fn inject(
    spec: &NgramSpec,
    w: &InjectWeights<'_>,
    state: &mut NgramState,
    key: &[f32],
    value: &[f32],
    h: &mut [f32],
) {
    let (hidden, eps) = (w.hidden, w.eps);
    let width = h.len();
    let streams = width / hidden;
    let k = zrms_grouped(key, w.norm_key, hidden, eps);
    let q = zrms_grouped(h, w.norm_query, hidden, eps);
    let root = (hidden as f64).sqrt() as f32;
    let mut g = vec![0.0f32; width];
    for s in 0..streams {
        let r = s * hidden..(s + 1) * hidden;
        let p: Vec<f32> = k[r.clone()]
            .iter()
            .zip(&q[r.clone()])
            .map(|(a, b)| bf16_round(a * b))
            .collect();
        let d = bf16_round(bf16_round(pinned_sum(&p)) / root);
        let mag = bf16_round(bf16_round(d.abs().max(1e-6)).sqrt());
        let sign = if d > 0.0 {
            1.0
        } else if d < 0.0 {
            -1.0
        } else {
            0.0
        };
        let sigma = bf16_round(sigmoid32(bf16_round(mag * sign)));
        for (o, &v) in g[r].iter_mut().zip(value) {
            *o = bf16_round(sigma * v);
        }
    }
    let n = zrms_grouped(&g, w.norm_conv, hidden, eps);
    let taps = spec.conv_kernel;
    let dil = spec.ngram_size;
    let hist = spec.conv_history();
    for c in 0..width {
        // Tap `j` reads the position `dil · (taps − 1 − j)` back; tap
        // `taps − 1` is this one.
        let at = |j: usize| {
            let back = dil * (taps - 1 - j);
            if back == 0 {
                n[c]
            } else {
                state.conv[(hist - back) * width + c]
            }
        };
        let wc = &w.conv[c * taps..(c + 1) * taps];
        let mut acc = wc[0] * at(0);
        for (j, &wj) in wc.iter().enumerate().skip(1) {
            acc += wj * at(j);
        }
        let conv = bf16_round(silu32(bf16_round(acc)));
        h[c] = bf16_round(h[c] + bf16_round(g[c] + conv));
    }
    if hist > 0 {
        state.conv.copy_within(width.., 0);
        state.conv[(hist - 1) * width..].copy_from_slice(&n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> NgramSpec {
        NgramSpec {
            ngram_size: 3,
            heads_per_ngram: 8,
            embed_dim: 2048,
            vocab_base: 10_000_000,
            divisible_by: 512,
            split_parts: 128,
            seed: 1234,
            conv_kernel: 4,
            reset_token: 248044,
        }
    }

    /// The released checkpoint's stored metadata, recomputed.
    #[test]
    fn released_multipliers_and_head_sizes() {
        assert_eq!(
            layer_multipliers(248320, 3, 0, 1234),
            [23703573157769, 20109073645365, 8052911324071]
        );
        let l = table_layout(&spec(), 0);
        assert_eq!(
            l.sizes,
            [
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
            ]
        );
        assert_eq!(l.offsets[1], 10000019);
        assert_eq!(l.padded_rows, 160_003_584);
        assert_eq!(l.padded_rows % 128, 0);
    }

    #[test]
    fn the_reset_token_cuts_the_context() {
        let s = spec();
        let l = table_layout(&s, 0);
        let m = layer_multipliers(248320, 3, 0, 1234);
        let e = s.reset_token;
        // A reset token one back is kept, and everything older becomes one.
        assert_eq!(
            row_ids(&s, &l, &m, &[7, e], 9),
            row_ids(&s, &l, &m, &[e, e], 9)
        );
        assert_ne!(
            row_ids(&s, &l, &m, &[3, 5], 9),
            row_ids(&s, &l, &m, &[e, 5], 9)
        );
        // The bigram heads read only the previous token.
        let (a, b) = (
            row_ids(&s, &l, &m, &[3, 5], 9),
            row_ids(&s, &l, &m, &[4, 5], 9),
        );
        assert_eq!(a[..8], b[..8]);
        assert_ne!(a[8..], b[8..]);
        // The current token is never replaced.
        assert_ne!(
            row_ids(&s, &l, &m, &[3, 5], e),
            row_ids(&s, &l, &m, &[3, 5], 9)
        );
        let mut ctx = vec![e, e];
        advance_context(&mut ctx, 11);
        advance_context(&mut ctx, 12);
        assert_eq!(ctx, [11, 12]);
    }
}
