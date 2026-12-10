//! The Qwen4 fast profile's sampler: the serving core's sampling definition
//! (`eidola_engine::sampling`: temperature, softmax, top-k, top-p, min-p, renormalisation,
//! and the inverse-CDF draw in vocabulary order from the row's seeded uniform) computed in
//! f32 with one fixed summation tree, and its kernels (`qwen4_sample`, whose body
//! `csrc/qwen4_sample.cuh` is these functions bit for bit). The exact profile keeps the
//! serving core's sampler, which the CPU executor computes.
//!
//! # The definition
//!
//! For a logit row `l` over the sampleable vocabulary (`n` ids) and a row's
//! [`SamplingParams`]:
//!
//! 1. **Greedy** (`temperature == 0`): the lowest-id argmax of `l` (the serving core's).
//! 2. Ids rank by `(l descending, id ascending)`, `-0` and `+0` one value; `top` is rank 0
//!    and `e_i = fexp((l_i − l_top) · (1 / t))` ([`fexp`], so `e_top = 1`).
//! 3. **Top-k** (`0 < top_k < n`): `K` is the first `top_k` ranks; otherwise every id.
//! 4. **Top-p** (`top_p < 1`): the shortest rank prefix `P` of `K` with
//!    `M(P) ≥ top_p · M(K)`.
//! 5. **Min-p**: the kept set `S` is the ids of `P` with `e_i ≥ min_p` (`e_top = 1`, so
//!    `top` is always kept).
//! 6. **Draw**: `u = uniform(seed, position, Sample)` (24 bits, exact in f32); the token is
//!    the smallest id `i` of `S` with `e_i > 0` whose prefix `M(S ∩ [0, i])` is greater
//!    than `u · M(S)`, or failing that the largest id of `S` with `e_i > 0`.
//!
//! `M` ([`mass`]) sums `e` over a set in one fixed tree: each chunk of [`CHUNK`]
//! consecutive ids' members in id order from `+0`, each group of [`GROUP`] chunks' sums in
//! order from `+0`, the groups' sums in order from `+0`. Adding a non-negative term never
//! lowers a rounded partial sum, so masses grow with the set and every prefix above is
//! well defined. In real arithmetic each step is the serving core's: `e_i / M(K)` is
//! `softmax(l / t)` renormalised over `K`, ranking by logit is ranking by probability,
//! and the min-p test `e_i ≥ min_p` is `p_i ≥ min_p · p_top`. The arithmetic is IEEE f32
//! `+ − * /` in the order written; nothing depends on how many rows a launch holds or
//! where a row sits in it.
//!
//! What differs from the serving core is rounding alone: f32 exponentials and sums in
//! place of `det_exp` and the f64 pinned sums, and ids whose `e` underflows (`x < −86`,
//! below `e^{−86}` of the top's) at 0. The tests of `tests/qwen4_sample_host.rs` measure
//! the distance on logit rows shaped like a language model's.

use eidola_engine::sampling::{self, Logits, SamplingParams, Stream};

use super::abi::{SAMPLE_MAX_VOCAB, SampleDecideParams, SampleParams};
use super::kernels::{bound, launch_q4};
use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result};

/// Threads of a sample block, a row each (`q4s::kThreads`).
pub const THREADS: u32 = 512;
/// Threads of a decide block, a sequence each (`q4s::kDecideThreads`).
pub const DECIDE_THREADS: u32 = 128;
/// Ids a chunk of the summation tree.
pub const CHUNK: usize = 256;
/// Chunks a group of the summation tree.
pub const GROUP: usize = 32;
/// The largest top-k the kernel ranks as candidates; above it, and without top-k, it
/// searches thresholds over the vocabulary. Either computes the definition.
pub const CAP: u32 = 1024;

/// Below this the exponential is 0.
const EXP_FLOOR: f32 = -86.0;
const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
/// `1 / k!` for `k = 2 ..= 7`, rounded to f32.
const EXP_C: [f32; 6] = [
    0.5,
    f32::from_bits(0x3e2a_aaab),
    f32::from_bits(0x3d2a_aaab),
    f32::from_bits(0x3c08_8889),
    f32::from_bits(0x3ab6_0b61),
    f32::from_bits(0x3950_0d01),
];

/// `e^x` for `x ≤ 0` from f32 `+ − *` alone: 0 below −86 (and for −inf); otherwise
/// `n = rint(x · log2 e)` (ties to even), `r = (x − n · ln2_hi) − n · ln2_lo` (`ln2_hi`
/// has 15 significant bits, so `n · ln2_hi` is exact), the degree-7 Taylor polynomial of
/// `e^r` by Horner, times `2ⁿ` (exact: the result is normal). `fexp(0) = 1`.
pub fn fexp(x: f32) -> f32 {
    // Below the floor, or −inf or NaN.
    if x.partial_cmp(&EXP_FLOOR).is_none_or(|o| o.is_lt()) {
        return 0.0;
    }
    let n = (x * LOG2E).round_ties_even();
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let mut p = EXP_C[5];
    for c in EXP_C[..5].iter().rev() {
        p = p * r + c;
    }
    p = p * r + 1.0;
    p = p * r + 1.0;
    // `n + 127` is an integer in [3, 127]: the biased exponent of `2ⁿ`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scale = f32::from_bits(((n + 127.0) as u32) << 23);
    p * scale
}

/// The logits' order as an unsigned integer, `-0` as `+0`.
pub fn logit_key(l: f32) -> u32 {
    let b = if l == 0.0 { 0 } else { l.to_bits() };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// The mass of ids added in ascending order: [`Mass::prefix`] after each add is the
/// mass of the ids so far, the draw's prefix.
#[derive(Clone, Copy, Debug)]
pub struct Mass {
    total: f32,
    group: f32,
    chunk: f32,
    c: Option<usize>,
}

impl Default for Mass {
    fn default() -> Self {
        Self::new()
    }
}

impl Mass {
    pub fn new() -> Mass {
        Mass {
            total: 0.0,
            group: 0.0,
            chunk: 0.0,
            c: None,
        }
    }

    /// Adds `e` of id `id`, above every id added before.
    pub fn add(&mut self, id: u32, e: f32) {
        let ci = id as usize / CHUNK;
        if self.c != Some(ci) {
            if let Some(c) = self.c {
                self.group += self.chunk;
                if ci / GROUP != c / GROUP {
                    self.total += self.group;
                    self.group = 0.0;
                }
            }
            self.chunk = 0.0;
            self.c = Some(ci);
        }
        self.chunk += e;
    }

    /// The mass of the ids added.
    pub fn prefix(&self) -> f32 {
        self.total + (self.group + self.chunk)
    }
}

/// `M` of `(id, e)` members in ascending id order.
pub fn mass(members: impl IntoIterator<Item = (u32, f32)>) -> f32 {
    let mut m = Mass::new();
    for (i, e) in members {
        m.add(i, e);
    }
    m.prefix()
}

/// A row whose logits are not finite: a NaN or `+inf`, or every logit `-inf` in a sampled
/// row. The kernel raises `STATUS_NON_FINITE` and gives token 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonFinite;

/// A sampled row's kept set: its ids ascending and their `e`, and `M` of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub ids: Vec<u32>,
    pub e: Vec<f32>,
    pub total: f32,
}

impl Kept {
    /// The draw at uniform `u` (step 6).
    pub fn draw(&self, u: f32) -> u32 {
        let target = u * self.total;
        let mut m = Mass::new();
        for (&i, &e) in self.ids.iter().zip(&self.e) {
            m.add(i, e);
            if e > 0.0 && m.prefix() > target {
                return i;
            }
        }
        self.ids
            .iter()
            .zip(&self.e)
            .rev()
            .find(|(_, e)| **e > 0.0)
            .map_or(0, |(i, _)| *i)
    }

    /// The distribution in real arithmetic of the f32 values, `e_i / M(S)`, over `n` ids.
    pub fn probs(&self, n: usize) -> Vec<f64> {
        let mut p = vec![0.0; n];
        for (&i, &e) in self.ids.iter().zip(&self.e) {
            p[i as usize] = f64::from(e) / f64::from(self.total);
        }
        p
    }
}

/// The seeded uniform (`sampling::uniform`, stream `Sample`) in f32, which holds its 24
/// bits exactly.
pub fn uniform(seed: u64, position: u64) -> f32 {
    let w = u32::try_from(sampling::random_word(seed, position, Stream::Sample) >> 40)
        .expect("24 bits");
    w as f32 * (1.0 / 16_777_216.0)
}

fn finite(l: &[f32]) -> bool {
    !l.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
}

/// Steps 2–5 for a sampled row.
pub fn kept(logits: Logits<'_>, params: &SamplingParams) -> std::result::Result<Kept, NonFinite> {
    let l = logits.as_slice();
    let n = l.len();
    let top = sampling::argmax(logits) as usize;
    if !finite(l) || l[top] == f32::NEG_INFINITY {
        return Err(NonFinite);
    }
    let lt = l[top];
    let inv_t = 1.0 / params.temperature();
    let e: Vec<f32> = l.iter().map(|&x| fexp((x - lt) * inv_t)).collect();
    let by_rank = |a: &u32, b: &u32| {
        logit_key(l[*b as usize])
            .cmp(&logit_key(l[*a as usize]))
            .then(a.cmp(b))
    };
    let k = params.top_k() as usize;
    let m0 = if k > 0 && k < n { k } else { n };
    let mut order: Vec<u32> = (0..u32::try_from(n).expect("a vocabulary")).collect();
    if m0 < n {
        order.select_nth_unstable_by(m0 - 1, by_rank);
        order.truncate(m0);
    }
    order.sort_unstable_by(by_rank);
    // The top-k set in id order, each with its rank.
    let mut by_id: Vec<(u32, usize)> = order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
    by_id.sort_unstable();
    // `M` of the first `m` ranks.
    let mass_of = |m: usize| {
        mass(
            by_id
                .iter()
                .filter(|(_, r)| *r < m)
                .map(|&(i, _)| (i, e[i as usize])),
        )
    };
    let mut keep = m0;
    if params.top_p() < 1.0 {
        let target = params.top_p() * mass_of(m0);
        let (mut lo, mut hi) = (1, m0);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if mass_of(mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        keep = lo;
    }
    let ids: Vec<u32> = by_id
        .iter()
        .filter(|&&(i, r)| r < keep && e[i as usize] >= params.min_p())
        .map(|&(i, _)| i)
        .collect();
    let es: Vec<f32> = ids.iter().map(|&i| e[i as usize]).collect();
    let total = mass(ids.iter().copied().zip(es.iter().copied()));
    Ok(Kept { ids, e: es, total })
}

/// The token at sequence `position` (the definition).
pub fn sample(
    logits: Logits<'_>,
    params: &SamplingParams,
    position: u64,
) -> std::result::Result<u32, NonFinite> {
    if params.is_greedy() {
        if !finite(logits.as_slice()) {
            return Err(NonFinite);
        }
        return Ok(sampling::argmax(logits));
    }
    Ok(kept(logits, params)?.draw(uniform(params.seed(), position)))
}

fn refuse(what: &str) -> CudaError {
    CudaError::new(format!("qwen4 sample: {what}"))
}

fn ensure(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(refuse(what)) }
}

/// The most blocks a launch's x takes.
const MAX_GRID_X: u32 = 0x7fff_ffff;

/// `eidola_qwen4_sample`'s grid: a block a row, the first set's rows first. Checks the
/// vocabulary against the stride and the sums' reach, and every set with rows for its
/// arrays.
pub fn sample_grid(p: &SampleParams) -> Result<[u32; 3]> {
    ensure(p.logits != 0 && p.status != 0, "no logits or status")?;
    ensure(
        p.n > 0 && p.n <= SAMPLE_MAX_VOCAB && u64::from(p.n) <= p.logits_stride,
        "vocabulary",
    )?;
    ensure(p.reserved == 0, "reserved")?;
    for s in 0..2 {
        ensure(
            p.num_rows[s] == 0 || (p.rows[s] != 0 && p.tokens[s] != 0),
            "a set's rows or tokens",
        )?;
    }
    let rows = p.num_rows[0]
        .checked_add(p.num_rows[1])
        .filter(|&r| r <= MAX_GRID_X)
        .ok_or_else(|| refuse("rows past the grid"))?;
    Ok([rows, 1, 1])
}

/// `eidola_qwen4_sample_decide`'s grid: a thread a sequence.
pub fn decide_grid(p: &SampleDecideParams) -> Result<[u32; 3]> {
    ensure(
        [
            p.tokens,
            p.target_row,
            p.draft_row,
            p.num_drafts,
            p.drafts,
            p.out,
            p.counts,
            p.status,
        ]
        .iter()
        .all(|&a| a != 0),
        "decide: null",
    )?;
    ensure(p.n > 0 && p.stride > 0, "decide: vocabulary or stride")?;
    Ok([p.rows.div_ceil(DECIDE_THREADS), 1, 1])
}

/// The `qwen4_sample` image on a device.
pub struct Qwen4Sample {
    _module: KernelModule,
    sample: Kernel,
    decide: Kernel,
}

impl Qwen4Sample {
    pub const IMAGE: &'static str = "qwen4_sample";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Sample> {
        Qwen4Sample::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Sample> {
        let i = Self::IMAGE;
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        Ok(Qwen4Sample {
            sample: bound::<SampleParams>(&m, i, "eidola_qwen4_sample", THREADS)?,
            decide: bound::<SampleDecideParams>(
                &m,
                i,
                "eidola_qwen4_sample_decide",
                DECIDE_THREADS,
            )?,
            _module: m,
        })
    }

    /// Each row's token.
    ///
    /// # Safety
    ///
    /// Every row's logit row inside `p.logits`, each set's rows and tokens holding its
    /// count, and the status word, live allocations of this context until the launch
    /// completes.
    pub unsafe fn sample(&self, gpu: &Gpu, p: &SampleParams) -> Result<()> {
        let grid = sample_grid(p)?;
        if grid[0] == 0 {
            return Ok(());
        }
        // SAFETY: the caller's arrays; the struct checked by its grid function.
        unsafe { launch_q4(gpu, &self.sample, grid, p) }
    }

    /// Coupled acceptance over the target rows' samples.
    ///
    /// # Safety
    ///
    /// Every array `p` names a live allocation of this context holding what
    /// `csrc/qwen4_sample_abi.cuh` documents for `p.rows` sequences, until the launch
    /// completes.
    pub unsafe fn decide(&self, gpu: &Gpu, p: &SampleDecideParams) -> Result<()> {
        let grid = decide_grid(p)?;
        if p.rows == 0 {
            return Ok(());
        }
        // SAFETY: the caller's arrays; the struct checked by its grid function.
        unsafe { launch_q4(gpu, &self.decide, grid, p) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `fexp` against the correctly rounded `e^x` (from f64): within 2 ulp over a dense
    /// sweep of its range, exactly 1 at 0, 0 below the floor, never above 1, and never
    /// decreasing with `x` over the sweep.
    #[test]
    fn fexp_is_accurate_and_pinned() {
        assert_eq!(fexp(0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(fexp(-0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(fexp(f32::NEG_INFINITY), 0.0);
        assert_eq!(fexp(-86.000_01), 0.0);
        let mut worst = 0u32;
        let mut prev = 0.0f32;
        let steps = 2_000_000u32;
        for s in 0..=steps {
            let x = -86.0 + 86.0 * (s as f32 / steps as f32);
            let y = fexp(x);
            // The correctly rounded f32 of `e^x` (f64 rounds to f32 without loss of range).
            #[allow(clippy::cast_possible_truncation)]
            let want = f64::from(x).exp() as f32;
            let ulps = y.to_bits().abs_diff(want.to_bits());
            worst = worst.max(ulps);
            assert!(y <= 1.0 && y > 0.0, "{x}: {y}");
            assert!(y >= prev, "fexp decreases at {x}: {prev} then {y}");
            prev = y;
        }
        assert!(worst <= 2, "{worst} ulp");
    }

    /// The bits of a few values, so a change of the polynomial, its constants or the
    /// reduction shows.
    #[test]
    fn fexp_bits_are_pinned() {
        const PINNED: [u32; 6] = [
            0x3f1b_4598,
            0x3ebc_5ab2,
            0x3d1e_d1b4,
            0x310d_a433,
            0x0186_98a0,
            0x3f7f_ffef,
        ];
        let got: Vec<u32> = [-0.5f32, -1.0, -3.25, -20.0, -85.9, -1e-6]
            .iter()
            .map(|&x| fexp(x).to_bits())
            .collect();
        assert_eq!(got, PINNED, "{got:#x?}");
    }

    /// The tree's masses: a chunk's members left to right, a group's chunks, the groups;
    /// the prefix after the last id is the mass, and an absent id changes no bit.
    #[test]
    fn mass_is_the_tree() {
        let members: Vec<(u32, f32)> = (0..20_000u32)
            .step_by(7)
            .map(|i| (i, 1.0 / (1.0 + i as f32)))
            .collect();
        let mut chunk = vec![0.0f32; 20_000usize.div_ceil(CHUNK)];
        for &(i, e) in &members {
            chunk[i as usize / CHUNK] += e;
        }
        let mut total = 0.0f32;
        for g in chunk.chunks(GROUP) {
            let mut s = 0.0f32;
            for c in g {
                s += c;
            }
            total += s;
        }
        assert_eq!(mass(members.iter().copied()).to_bits(), total.to_bits());
        let with_zeros: Vec<(u32, f32)> = (0..20_000u32)
            .map(|i| {
                (
                    i,
                    if i % 7 == 0 {
                        1.0 / (1.0 + i as f32)
                    } else {
                        0.0
                    },
                )
            })
            .collect();
        assert_eq!(mass(with_zeros).to_bits(), total.to_bits());
    }

    /// Keys order the logits, `-0` and `+0` one value, `-inf` lowest.
    #[test]
    fn keys_order_the_logits() {
        let v = [
            f32::NEG_INFINITY,
            -3.5,
            -1e-30,
            -0.0,
            0.0,
            1e-30,
            2.0,
            f32::INFINITY,
        ];
        for w in v.windows(2) {
            if w[0] == w[1] {
                assert_eq!(logit_key(w[0]), logit_key(w[1]));
            } else {
                assert!(logit_key(w[0]) < logit_key(w[1]), "{w:?}");
            }
        }
        assert!(logit_key(f32::NEG_INFINITY) > 0);
    }

    fn row(l: &[f32]) -> Logits<'_> {
        Logits::new(l, u32::try_from(l.len()).expect("small"))
    }

    /// The filters as the definition states them: top-k's first ranks (ties to the lower
    /// id), top-p's shortest prefix, min-p's floor, top always kept.
    #[test]
    fn filters_compose_as_defined() {
        let l = [1.0f32, 3.0, 3.0, 0.0, 2.0, -1.0];
        let p = |t, k, tp, mp| SamplingParams::new(t, k, tp, mp, 7).expect("params");
        let ids = |s: SamplingParams| kept(row(&l), &s).expect("finite").ids;
        assert_eq!(ids(p(1.0, 2, 1.0, 0.0)), vec![1, 2]);
        assert_eq!(ids(p(1.0, 1, 1.0, 0.0)), vec![1]);
        assert_eq!(ids(p(1.0, 3, 1.0, 0.0)), vec![1, 2, 4]);
        assert_eq!(ids(p(1.0, 0, 1.0, 0.0)), vec![0, 1, 2, 3, 4, 5]);
        // e of rank 0..: 1, 1, e^-1, e^-2, e^-3, e^-4: half the mass is the first rank.
        assert_eq!(ids(p(1.0, 0, 0.3, 0.0)), vec![1]);
        assert_eq!(ids(p(1.0, 0, 0.5, 0.0)), vec![1, 2]);
        assert_eq!(ids(p(1.0, 0, 0.8, 0.0)), vec![1, 2, 4]);
        assert_eq!(ids(p(1.0, 0, 1.0, 0.2)), vec![1, 2, 4]);
        assert_eq!(ids(p(1.0, 0, 1.0, 1.0)), vec![1, 2]);
        // Kept ids always draw one of themselves.
        let k = kept(row(&l), &p(0.7, 4, 0.9, 0.01)).expect("finite");
        for u in [0.0f32, 0.25, 0.5, 0.75, 1.0 - 1.0 / 16_777_216.0] {
            assert!(k.ids.contains(&k.draw(u)));
        }
    }

    /// A draw at uniform `u` lands where the prefix passes `u` of the mass, in id order.
    #[test]
    fn draws_follow_the_prefix_in_id_order() {
        let k = Kept {
            ids: vec![2, 5, 9],
            e: vec![0.5, 0.25, 0.25],
            total: 1.0,
        };
        assert_eq!(k.draw(0.0), 2);
        assert_eq!(k.draw(0.49), 2);
        assert_eq!(k.draw(0.5), 5);
        assert_eq!(k.draw(0.74), 5);
        assert_eq!(k.draw(0.75), 9);
        assert_eq!(k.draw(1.0), 9);
    }

    /// Non-finite rows are refused; greedy is the serving core's argmax.
    #[test]
    fn greedy_and_non_finite_rows() {
        let greedy = SamplingParams::greedy();
        let s = SamplingParams::new(1.0, 0, 1.0, 0.0, 1).expect("params");
        assert_eq!(sample(row(&[0.0, 2.0, 2.0]), &greedy, 0), Ok(1));
        assert_eq!(sample(row(&[-0.0, 0.0]), &greedy, 0), Ok(0));
        assert_eq!(sample(row(&[0.0, f32::NAN]), &greedy, 0), Err(NonFinite));
        assert_eq!(sample(row(&[0.0, f32::INFINITY]), &s, 0), Err(NonFinite));
        assert_eq!(sample(row(&[f32::NEG_INFINITY; 3]), &s, 0), Err(NonFinite));
        assert_eq!(sample(row(&[f32::NEG_INFINITY; 3]), &greedy, 0), Ok(0));
    }

    #[test]
    fn grids_check_their_structs() {
        let p = SampleParams {
            logits: 8,
            rows: [16, 24],
            tokens: [32, 40],
            status: 48,
            logits_stride: 100,
            n: 90,
            num_rows: [3, 4],
            reserved: 0,
        };
        assert_eq!(sample_grid(&p).expect("grid"), [7, 1, 1]);
        assert_eq!(
            sample_grid(&SampleParams {
                num_rows: [0, 0],
                rows: [0, 0],
                tokens: [0, 0],
                ..p
            })
            .expect("grid"),
            [0, 1, 1]
        );
        for bad in [
            SampleParams { n: 101, ..p },
            SampleParams { n: 0, ..p },
            SampleParams { status: 0, ..p },
            SampleParams { rows: [16, 0], ..p },
            SampleParams {
                tokens: [0, 40],
                ..p
            },
            SampleParams { reserved: 1, ..p },
            SampleParams {
                n: SAMPLE_MAX_VOCAB + 1,
                logits_stride: u64::from(SAMPLE_MAX_VOCAB) + 8,
                ..p
            },
        ] {
            assert!(sample_grid(&bad).is_err(), "{bad:?}");
        }
        let d = SampleDecideParams {
            tokens: 8,
            target_row: 16,
            draft_row: 24,
            num_drafts: 32,
            drafts: 40,
            out: 48,
            counts: 56,
            status: 64,
            n: 10,
            draft_step: 1,
            stride: 4,
            rows: 129,
        };
        assert_eq!(decide_grid(&d).expect("grid"), [2, 1, 1]);
        assert!(decide_grid(&SampleDecideParams { out: 0, ..d }).is_err());
        assert!(decide_grid(&SampleDecideParams { stride: 0, ..d }).is_err());
    }
}
