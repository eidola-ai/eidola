//! CPU reference sampling: the exact semantics every executor's device sampler implements.
//!
//! # Definition
//!
//! Given a logit row `l` (finite or `-inf`) and [`SamplingParams`]:
//!
//! 0. **Sampleable vocabulary**: `l` is the row's first `sampleable_vocab_size` entries
//!    ([`Logits`]). A model's head can be wider than its tokenizer (MiMo's is padded to
//!    152,576 rows for 151,675 tokens); padded ids have no token and are outside every
//!    distribution below, so no sample, draft or accepted token can return
//!    one. Every function here takes [`Logits`] or rows derived from it, so the limit is
//!    applied by construction rather than by each caller remembering to mask.
//! 1. **Greedy** (`temperature == 0`): the distribution is one-hot at `argmax l`, ties to
//!    the lowest token id. No random draw is consumed.
//! 2. Otherwise `z = l / temperature`, `p = softmax(z)` (max-subtracted, exponentials
//!    from [`det_exp`]).
//! 3. **Top-k** (`top_k > 0`): order tokens by `(p descending, id ascending)`; keep the
//!    first `top_k`.
//! 4. **Top-p** (`top_p < 1`): renormalize the kept set; in the same order keep the
//!    shortest prefix whose mass is `>= top_p` (always at least one token).
//! 5. **Min-p** (`min_p > 0`): keep tokens with `p >= min_p * max(p)`.
//! 6. Renormalize the kept set; everything else has probability exactly 0.
//! 7. **Draw**: `u = uniform(seed, position, stream)`; the token is the smallest id `i`
//!    (in vocabulary order) with `Σ_{j<=i} p_j > u · Σ_j p_j`. If rounding leaves no such
//!    id, the largest id with `p > 0` is chosen.
//!
//! `position` is the absolute sequence position of the token being chosen, so a draw
//! depends only on `(seed, position, stream)` — never on batch composition, step
//! boundaries, preemption, or chunking. That is what makes recompute-based preemption and
//! chunked prefill reproduce an uninterrupted run exactly.
//!
//! # Precision: pinned arithmetic
//!
//! The arithmetic is `f64` and fixed down to the last bit, so that a parallel device
//! sampler reproduces every probability, and therefore every token, exactly:
//!
//! * **Exponentials** come from [`det_exp`], built from correctly rounded `+ - * /` only
//!   (no FMA contraction), never from the platform's `exp`, whose last bit differs between
//!   C libraries (macOS and glibc disagree on about 0.2 % of softmax-range arguments).
//! * **Every sum of a set of probabilities** is [`pinned_sum`] in vocabulary order: each
//!   chunk of [`SUM_CHUNK`] consecutive ids summed left to right, then the chunk sums left
//!   to right. A mass "in rank order" (top-p's prefixes) is the pinned sum of that set in
//!   vocabulary order. Because adding a non-negative term never lowers a rounded partial
//!   sum, these masses grow with the set, so "the shortest prefix whose mass is `>= x`" is
//!   well defined.
//! * **Cumulative sums** for the draw follow the same chunking: the prefix through id `i`
//!   in chunk `c` is `(sum of the chunk sums before c) + (left-to-right sum of chunk c
//!   through i)`, and its last value is exactly the pinned total.
//!
//! Max, comparisons, `f32 → f64` conversion and the divisions are exact or correctly
//! rounded on every IEEE platform. A device sampler that performs these same operations in
//! this same grouping returns the same token as this reference, bit for bit, given equal
//! logits.
//!
//! # Speculative acceptance
//!
//! [`chain_accept`] samples each target row with the same `Stream::Sample` draw as
//! undrafted decoding at that absolute position. A draft is accepted exactly when it
//! equals that target sample; the first mismatch emits the target sample and ends the
//! chain. If every draft matches, the next target row supplies a bonus sample. Draft
//! width and scheduling therefore change only how much work is reused, never the
//! request's tokens (greedy or sampled).
//!
//! What a drafter proposes changes only how many drafts are accepted. Most drafters
//! propose the draft head's argmax. [`propose`] is the shared-draw proposal: the draft
//! head's own processed distribution, drawn with the uniform the target will use at that
//! position. Two vocabulary-order draws from one uniform pick the same token with
//! probability equal to the overlap of their cumulative intervals, so a draft head close
//! to the target is accepted about as often as `Σ min(p, q)`, and one equal to it always.

/// Per-sequence sampling parameters (device-side arrays carry the same five fields).
///
/// Always valid: the fields are private and every constructor checks them, so a value the
/// sampler cannot define (a NaN temperature, `top_p = 0`, …) is unrepresentable rather
/// than silently turned into wrong tokens. The ranges:
///
/// * `temperature`: finite and `>= 0`; 0 means greedy.
/// * `top_k`: any; 0 disables.
/// * `top_p`: in `(0, 1]`; 1 disables.
/// * `min_p`: in `[0, 1]`; 0 disables.
///
/// `Debug` prints the seed redacted: it is the request's own (a client's, or a fresh
/// random one), and a log line must not carry it.
#[derive(Clone, Copy, PartialEq)]
pub struct SamplingParams {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    seed: u64,
}

impl std::fmt::Debug for SamplingParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SamplingParams")
            .field("temperature", &self.temperature)
            .field("top_k", &self.top_k)
            .field("top_p", &self.top_p)
            .field("min_p", &self.min_p)
            .field("seed", &format_args!("<redacted>"))
            .finish()
    }
}

/// Sampling parameters outside the ranges [`SamplingParams`] documents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidSampling(pub String);

impl std::fmt::Display for InvalidSampling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid sampling parameters: {}", self.0)
    }
}

impl std::error::Error for InvalidSampling {}

impl SamplingParams {
    /// Checked construction.
    pub fn new(
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        seed: u64,
    ) -> Result<Self, InvalidSampling> {
        let bad = |m: String| Err(InvalidSampling(m));
        if !(temperature.is_finite() && temperature >= 0.0) {
            return bad(format!("temperature {temperature} must be finite and >= 0"));
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return bad(format!("top_p {top_p} must be in (0, 1]"));
        }
        if !(0.0..=1.0).contains(&min_p) {
            return bad(format!("min_p {min_p} must be in [0, 1]"));
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            min_p,
            seed,
        })
    }

    /// Greedy decoding.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
        }
    }

    /// Plain temperature sampling with `seed`.
    pub fn random(temperature: f32, seed: u64) -> Result<Self, InvalidSampling> {
        Self::new(temperature, 0, 1.0, 0.0, seed)
    }

    /// The same parameters with another seed (every seed is valid).
    pub fn with_seed(self, seed: u64) -> Self {
        Self { seed, ..self }
    }

    /// 0 means greedy.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// 0 disables.
    pub fn top_k(&self) -> u32 {
        self.top_k
    }

    /// 1 disables.
    pub fn top_p(&self) -> f32 {
        self.top_p
    }

    /// 0 disables.
    pub fn min_p(&self) -> f32 {
        self.min_p
    }

    /// Counter-based RNG seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// A fresh seed from the operating system's CSPRNG, for requests that did not ask for
    /// reproducibility. The seed is per request and fixed for its lifetime, so preemption
    /// never changes its output.
    pub fn random_seed() -> u64 {
        crate::secret::random_u64()
    }

    /// Whether this is greedy decoding.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

/// Target sampling stream; its numeric tag is part of the seeded draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Stream {
    /// Every target token, including draft verification and the bonus token, and every
    /// shared-draw proposal ([`propose`]).
    Sample = 0,
}

/// Ids per chunk of a [`pinned_sum`].
pub const SUM_CHUNK: usize = 1024;

/// The sum of `x` in the pinned order: each [`SUM_CHUNK`] of consecutive entries summed
/// left to right from 0, then the chunk sums left to right from 0.
pub fn pinned_sum(x: &[f64]) -> f64 {
    let mut total = 0.0;
    for chunk in x.chunks(SUM_CHUNK) {
        let mut s = 0.0;
        for &v in chunk {
            s += v;
        }
        total += s;
    }
    total
}

/// Coefficients `1 / k!` (correctly rounded) of the degree-13 Taylor polynomial of `e^r`.
const EXP_COEFFS: [u64; 14] = [
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3fe0000000000000,
    0x3fc5555555555555,
    0x3fa5555555555555,
    0x3f81111111111111,
    0x3f56c16c16c16c17,
    0x3f2a01a01a01a01a,
    0x3efa01a01a01a01a,
    0x3ec71de3a556c734,
    0x3e927e4fb7789f5c,
    0x3e5ae64567f544e4,
    0x3e21eed8eff8d898,
    0x3de6124613a86d09,
];

/// `e^x` from correctly rounded `+ - * /` alone, so every IEEE platform (and a device
/// kernel that avoids FMA contraction) computes the same bits. Accurate to a few ulp:
///
/// 1. `n = round(x / ln 2)` (half away from zero), `r = (x - n·ln2_hi) - n·ln2_lo`
///    (Cody–Waite; `ln2_hi` has 32 significant bits, so `n·ln2_hi` is exact);
/// 2. `e^r` by Horner over [`EXP_COEFFS`] (`|r| <= 0.35`, truncation below 1e-17);
/// 3. scaled by `2^n` with power-of-two multiplications (two of them below `2^-1022`,
///    where the second rounds once into the subnormals).
pub fn det_exp(x: f64) -> f64 {
    const INV_LN2: f64 = f64::from_bits(0x3ff71547652b82fe);
    const LN2_HI: f64 = f64::from_bits(0x3fe62e42fee00000);
    const LN2_LO: f64 = f64::from_bits(0x3dea39ef35793c76);
    if x.is_nan() {
        return x;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -745.2 {
        return 0.0;
    }
    let n = (x * INV_LN2).round();
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let mut p = f64::from_bits(EXP_COEFFS[13]);
    for k in (0..13).rev() {
        p = p * r + f64::from_bits(EXP_COEFFS[k]);
    }
    let n = n as i64;
    let pow2 = |e: i64| f64::from_bits(((e + 1023) as u64) << 52);
    if n > 1023 {
        p * pow2(1023) * pow2(n - 1023)
    } else if n < -1022 {
        p * pow2(-600) * pow2(n + 600)
    } else {
        p * pow2(n)
    }
}

/// SplitMix64 finalizer.
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The counter-based random word for `(seed, position, stream)`:
/// `mix64(mix64(seed) ^ mix64(position * 0x9E3779B97F4A7C15 + stream))`.
pub fn random_word(seed: u64, position: u64, stream: Stream) -> u64 {
    mix64(
        mix64(seed)
            ^ mix64(
                position
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(stream as u64),
            ),
    )
}

/// A uniform draw in `[0, 1)` with 24 bits of precision (exactly representable in `f32`).
pub fn uniform(seed: u64, position: u64, stream: Stream) -> f64 {
    (random_word(seed, position, stream) >> 40) as f64 * (1.0 / (1u64 << 24) as f64)
}

/// A logit row restricted to the sampleable vocabulary (step 0 of the definition).
///
/// The only constructors state the limit, so every sampler input has padded ids removed;
/// every id a sampler returns indexes this prefix.
#[derive(Clone, Copy, Debug)]
pub struct Logits<'a>(&'a [f32]);

impl<'a> Logits<'a> {
    /// The first `sampleable` entries of `row`. Panics unless `0 < sampleable <=
    /// row.len()`.
    pub fn new(row: &'a [f32], sampleable: u32) -> Self {
        let n = sampleable as usize;
        assert!(
            n > 0 && n <= row.len(),
            "sampleable vocabulary {sampleable} outside a logit row of {}",
            row.len()
        );
        Self(&row[..n])
    }

    /// The sampleable logits.
    pub fn as_slice(&self) -> &'a [f32] {
        self.0
    }

    /// The sampleable vocabulary size.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Always false: a sampleable vocabulary is never empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Lowest-id argmax.
pub fn argmax(logits: Logits<'_>) -> u32 {
    let logits = logits.as_slice();
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The processed distribution (steps 1–6 above) over the sampleable vocabulary.
pub fn processed_probs(logits: Logits<'_>, params: &SamplingParams) -> Vec<f64> {
    let n = logits.len();
    let mut p = vec![0.0f64; n];
    if params.is_greedy() {
        p[argmax(logits) as usize] = 1.0;
        return p;
    }
    let logits = logits.as_slice();
    let t = params.temperature as f64;
    let max = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64 / t));
    for (pi, &l) in p.iter_mut().zip(logits) {
        *pi = det_exp((l as f64 / t) - max);
    }
    let sum = pinned_sum(&p);
    for pi in &mut p {
        *pi /= sum;
    }
    let filtering = params.top_k > 0 || params.top_p < 1.0 || params.min_p > 0.0;
    if !filtering {
        return p;
    }
    let top_k_clips = params.top_k > 0 && (params.top_k as usize) < n;
    let top_p_active = params.top_p < 1.0;
    let min_p_active = params.min_p > 0.0;
    if !top_k_clips && !top_p_active {
        if !min_p_active {
            let mass = pinned_sum(&p);
            for v in &mut p {
                *v /= mass;
            }
            return p;
        }
        return apply_min_p_in_place(p, params.min_p);
    }
    // The filters keep a prefix of the rank order, and read the order only as far as
    // the prefix they settle on, so it is ranked only that far (`Ranks`).
    let mut ranks = Ranks::new(&p);
    let mut keep = n;
    if top_k_clips {
        keep = params.top_k as usize;
    }
    if top_p_active {
        let mass = if keep == n {
            pinned_sum(&p)
        } else {
            ranks.mass(keep)
        };
        let target = params.top_p as f64 * mass;
        // The mass of the first `r` ranks grows with `r`: binary search for the
        // shortest prefix reaching the target (the whole kept set always does).
        let (mut lo, mut hi) = (1usize, keep);
        // That shortest prefix is usually far shorter than the kept set, so its end is
        // first bracketed from below, which ranks only a little past it. Growth is what
        // makes any search order find the same prefix, and it holds when no
        // probability is NaN; a row with one is searched by bisection alone.
        if p.iter().all(|v| *v >= 0.0) {
            let mut m = hi.min(ranks.step_past(0));
            while m < hi && ranks.mass(m) < target {
                lo = m + 1;
                m = hi.min(ranks.step_past(m));
            }
            hi = m;
        }
        // Every prefix the bisection weighs is within the first `hi` ranks.
        ranks.through(hi);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if ranks.mass(mid) >= target {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        keep = lo.max(1);
    }
    if min_p_active {
        let floor = params.min_p as f64 * p[ranks.at(0)];
        let mut cut = 0;
        while cut < keep && p[ranks.at(cut)] >= floor {
            cut += 1;
        }
        keep = cut.max(1);
    }
    if keep == n {
        let mass = pinned_sum(&p);
        drop(ranks);
        for v in &mut p {
            *v /= mass;
        }
        return p;
    }
    let mut out = vec![0.0f64; n];
    let mass = ranks.mass(keep);
    for &i in ranks.first(keep) {
        out[i] = p[i] / mass;
    }
    out
}

/// Applies `min_p` filtering (`min_p` in `(0, 1]`) and pinned renormalization to a
/// softmax row in place, without allocating [`Ranks`] or a second vector.
///
/// Matches the rank-order definition bit for bit: `best` is rank 0 (maximum under
/// `f64::total_cmp`, ties to the lowest id). Every valid softmax row has finite
/// non-negative entries with `p[best] > 0`, so `p[best] >= floor > 0` and the kept rank
/// prefix is `{ i : p[i] >= floor }`, summed in [`SUM_CHUNK`] vocabulary order. For
/// exceptional rows where `!(p[best] >= floor)` (e.g. NaN), the rank-order cut is 0 and
/// `keep = cut.max(1)` retains only `best`.
fn apply_min_p_in_place(mut p: Vec<f64>, min_p: f32) -> Vec<f64> {
    let mut best = 0usize;
    for i in 1..p.len() {
        if p[i].total_cmp(&p[best]).is_gt() {
            best = i;
        }
    }
    let floor = min_p as f64 * p[best];
    if p[best] >= floor {
        let mut mass = 0.0;
        for chunk in p.chunks_mut(SUM_CHUNK) {
            let mut s = 0.0;
            for v in chunk {
                if *v >= floor {
                    s += *v;
                } else {
                    *v = 0.0;
                }
            }
            mass += s;
        }
        for v in &mut p {
            if *v > 0.0 {
                *v /= mass;
            }
        }
        return p;
    }
    let mass = 0.0 + (0.0 + p[best]);
    let val = p[best] / mass;
    p.fill(0.0);
    p[best] = val;
    p
}

/// Ranks ranked at first, when a filter reads the order.
const RANK_STEP: usize = 256;

/// How many times further each extension ranks than the last.
const RANK_GROWTH: usize = 16;

/// An extension past this fraction of the row ranks all of it: selecting a prefix that
/// long costs about what sorting the row does.
const RANK_ALL_PAST: usize = 16;

/// The rank order of a probability row, `(p descending, id ascending)`, materialized
/// only as far as it is read: a prefix of `order` holds the first ranks in order, and
/// the rest of `order` holds every other id, unranked. What a filter reads of the order
/// (the id at a rank, the ids of the first `m` ranks, their mass) is the same as from
/// the whole row sorted, because the order is total: the first `m` ranks are one set,
/// in one order, however they are found.
struct Ranks<'a> {
    p: &'a [f64],
    order: Vec<usize>,
    /// `order[..ranked]` are ranks `0..ranked`.
    ranked: usize,
    /// `(id, rank)` of the ranked ids, ascending by id: the order sums run in.
    by_id: Vec<(usize, usize)>,
}

impl<'a> Ranks<'a> {
    fn new(p: &'a [f64]) -> Self {
        Self {
            p,
            order: (0..p.len()).collect(),
            ranked: 0,
            by_id: Vec::new(),
        }
    }

    /// Ranks the first `m` ids, if fewer are ranked.
    fn through(&mut self, m: usize) {
        if m <= self.ranked {
            return;
        }
        let p = self.p;
        let by_rank = |a: &usize, b: &usize| p[*b].total_cmp(&p[*a]).then(a.cmp(b));
        let rest = &mut self.order[self.ranked..];
        let more = m - self.ranked;
        if more < rest.len() {
            rest.select_nth_unstable_by(more - 1, by_rank);
        }
        rest[..more].sort_unstable_by(by_rank);
        self.ranked = m;
        if m == p.len() {
            self.by_id = vec![(0, 0); m];
            for (r, &i) in self.order.iter().enumerate() {
                self.by_id[i] = (i, r);
            }
        } else {
            self.by_id.clear();
            self.by_id
                .extend(self.order[..m].iter().enumerate().map(|(r, &i)| (i, r)));
            self.by_id.sort_unstable();
        }
    }

    /// How far to rank next, from `m` ranks: [`RANK_GROWTH`] times as far, or the whole
    /// row once that is a sizeable part of it.
    fn step_past(&self, m: usize) -> usize {
        let n = self.p.len();
        let step = (m * RANK_GROWTH).max(RANK_STEP);
        if step > n / RANK_ALL_PAST { n } else { step }
    }

    /// The id at rank `r`, ranking a step further when `r` is past the ranked prefix.
    fn at(&mut self, r: usize) -> usize {
        if r >= self.ranked {
            self.through(self.step_past(self.ranked).max(r + 1));
        }
        self.order[r]
    }

    /// The ids of the first `m` ranks, in rank order.
    fn first(&mut self, m: usize) -> &[usize] {
        self.through(m);
        &self.order[..m]
    }

    /// The [`pinned_sum`] of the first `m` ranks' probabilities, every other id counting
    /// as 0: each chunk's kept entries summed left to right, then the chunk sums left
    /// to right. A chunk with nothing kept is passed over, which changes no bit: its
    /// sum would be `+0`, and the running total, which starts at `+0` and only ever has
    /// sums added to it, is never `-0`.
    fn mass(&mut self, m: usize) -> f64 {
        self.through(m);
        let mut total = 0.0;
        let mut chunk = None;
        let mut s = 0.0;
        for &(i, r) in &self.by_id {
            if r >= m {
                continue;
            }
            let c = i / SUM_CHUNK;
            if chunk != Some(c) {
                if chunk.is_some() {
                    total += s;
                }
                chunk = Some(c);
                s = 0.0;
            }
            s += self.p[i];
        }
        if chunk.is_some() {
            total += s;
        }
        total
    }
}

/// Inverse-CDF draw in vocabulary order (step 7), with the pinned chunked prefix sums.
pub fn sample_from(probs: &[f64], u: f64) -> u32 {
    let target = u * pinned_sum(probs);
    let mut base = 0.0;
    let mut last_nonzero = 0usize;
    for (c, chunk) in probs.chunks(SUM_CHUNK).enumerate() {
        let mut chunk_sum = 0.0;
        for &p in chunk {
            chunk_sum += p;
        }
        if let Some(j) = chunk.iter().rposition(|&p| p > 0.0) {
            last_nonzero = c * SUM_CHUNK + j;
        }
        if base + chunk_sum > target {
            let mut cum = 0.0;
            for (j, &p) in chunk.iter().enumerate() {
                cum += p;
                if p > 0.0 && base + cum > target {
                    return (c * SUM_CHUNK + j) as u32;
                }
            }
        }
        base += chunk_sum;
    }
    last_nonzero as u32
}

/// Samples the token at sequence `position` from `logits`.
pub fn sample(logits: Logits<'_>, params: &SamplingParams, position: u64) -> u32 {
    if params.is_greedy() {
        return argmax(logits);
    }
    let p = processed_probs(logits, params);
    sample_from(&p, uniform(params.seed(), position, Stream::Sample))
}

/// The shared-draw proposal for the token at sequence `position`: what [`sample`] picks
/// from the draft head's `logits` with the request's own parameters, so with the uniform
/// the target's sample at that position uses. Greedy requests propose the argmax.
pub fn propose(logits: Logits<'_>, params: &SamplingParams, position: u64) -> u32 {
    sample(logits, params, position)
}

/// Coupled acceptance of draft proposals.
///
/// `target[i]` is the processed target distribution for `first_position + i`
/// (`k + 1` rows; row `k` supplies the bonus). Every row comes from
/// [`processed_probs`] over the same sampleable vocabulary.
///
/// Returns the matching drafts followed by exactly one ordinary target sample
/// at the first mismatch or the bonus position (`1..=k+1` tokens). No draft
/// distribution or additional random stream is needed.
pub fn chain_accept(
    target: &[Vec<f64>],
    drafts: &[u32],
    params: &SamplingParams,
    first_position: u64,
) -> Vec<u32> {
    let k = drafts.len();
    assert_eq!(target.len(), k + 1, "target rows must be k + 1");
    let n = target[0].len();
    assert!(
        target.iter().all(|r| r.len() == n),
        "target rows must cover the same sampleable vocabulary"
    );
    assert!(
        drafts.iter().all(|&d| (d as usize) < n),
        "draft outside the vocabulary"
    );
    let mut out = Vec::with_capacity(k + 1);
    for (i, p) in target.iter().enumerate() {
        let token = if params.is_greedy() {
            argmax_f64(p)
        } else {
            sample_from(
                p,
                uniform(params.seed(), first_position + i as u64, Stream::Sample),
            )
        };
        out.push(token);
        if drafts.get(i) != Some(&token) {
            break;
        }
    }
    out
}

fn argmax_f64(p: &[f64]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in p.iter().enumerate() {
        if v > p[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`pinned_sum`] of the entries `keep` selects (the others count as 0), by its
    /// definition: every chunk visited, every entry tested.
    fn pinned_sum_where(x: &[f64], keep: impl Fn(usize) -> bool) -> f64 {
        let mut total = 0.0;
        for (c, chunk) in x.chunks(SUM_CHUNK).enumerate() {
            let mut s = 0.0;
            for (j, &v) in chunk.iter().enumerate() {
                if keep(c * SUM_CHUNK + j) {
                    s += v;
                }
            }
            total += s;
        }
        total
    }

    /// Steps 1 to 6 of the definition, literally: the whole row sorted into rank order,
    /// every mass a pinned sum over the whole vocabulary, top-p by bisection over the
    /// kept ranks.
    fn processed_probs_by_definition(logits: Logits<'_>, params: &SamplingParams) -> Vec<f64> {
        let n = logits.len();
        let mut p = vec![0.0f64; n];
        if params.is_greedy() {
            p[argmax(logits) as usize] = 1.0;
            return p;
        }
        let logits = logits.as_slice();
        let t = params.temperature as f64;
        let max = logits
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64 / t));
        for (pi, &l) in p.iter_mut().zip(logits) {
            *pi = det_exp((l as f64 / t) - max);
        }
        let sum = pinned_sum(&p);
        for pi in &mut p {
            *pi /= sum;
        }
        if !(params.top_k > 0 || params.top_p < 1.0 || params.min_p > 0.0) {
            return p;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        let mut keep = n;
        if params.top_k > 0 {
            keep = keep.min(params.top_k as usize);
        }
        let mut rank = vec![0usize; n];
        for (r, &i) in order.iter().enumerate() {
            rank[i] = r;
        }
        if params.top_p < 1.0 {
            let mass = pinned_sum_where(&p, |i| rank[i] < keep);
            let target = params.top_p as f64 * mass;
            let (mut lo, mut hi) = (1usize, keep);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if pinned_sum_where(&p, |i| rank[i] < mid) >= target {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            keep = lo.max(1);
        }
        if params.min_p > 0.0 {
            let floor = params.min_p as f64 * p[order[0]];
            let cut = order[..keep].iter().take_while(|&&i| p[i] >= floor).count();
            keep = cut.max(1);
        }
        let mut out = vec![0.0f64; n];
        let mass = pinned_sum_where(&p, |i| rank[i] < keep);
        for &i in &order[..keep] {
            out[i] = p[i] / mass;
        }
        out
    }

    /// Prior `Ranks`-based path before fast-pathing no-op `top_k`, `min_p`-only, and
    /// in-place `keep == n` renormalization.
    fn processed_probs_prior_ranks(logits: Logits<'_>, params: &SamplingParams) -> Vec<f64> {
        let n = logits.len();
        let mut p = vec![0.0f64; n];
        if params.is_greedy() {
            p[argmax(logits) as usize] = 1.0;
            return p;
        }
        let logits = logits.as_slice();
        let t = params.temperature as f64;
        let max = logits
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64 / t));
        for (pi, &l) in p.iter_mut().zip(logits) {
            *pi = det_exp((l as f64 / t) - max);
        }
        let sum = pinned_sum(&p);
        for pi in &mut p {
            *pi /= sum;
        }
        if !(params.top_k > 0 || params.top_p < 1.0 || params.min_p > 0.0) {
            return p;
        }
        let mut ranks = Ranks::new(&p);
        let mut keep = n;
        if params.top_k > 0 {
            keep = keep.min(params.top_k as usize);
        }
        if params.top_p < 1.0 {
            let mass = if keep == n {
                pinned_sum(&p)
            } else {
                ranks.mass(keep)
            };
            let target = params.top_p as f64 * mass;
            let (mut lo, mut hi) = (1usize, keep);
            if p.iter().all(|v| *v >= 0.0) {
                let mut m = hi.min(ranks.step_past(0));
                while m < hi && ranks.mass(m) < target {
                    lo = m + 1;
                    m = hi.min(ranks.step_past(m));
                }
                hi = m;
            }
            ranks.through(hi);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if ranks.mass(mid) >= target {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            keep = lo.max(1);
        }
        if params.min_p > 0.0 {
            let floor = params.min_p as f64 * p[ranks.at(0)];
            let mut cut = 0;
            while cut < keep && p[ranks.at(cut)] >= floor {
                cut += 1;
            }
            keep = cut.max(1);
        }
        if keep == n {
            let mass = pinned_sum(&p);
            return p.iter().map(|v| v / mass).collect();
        }
        let mut out = vec![0.0f64; n];
        let mass = ranks.mass(keep);
        for &i in ranks.first(keep) {
            out[i] = p[i] / mass;
        }
        out
    }

    fn assert_probs_eq_bits(got: &[f64], want: &[f64], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{ctx}, id {i}: got {g:?} ({:#018x}) != want {w:?} ({:#018x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    /// Counterexample and non-regression test for no-op `top_k >= n`, unfiltered, and
    /// `keep == n` in-place renormalization when `pinned_sum(&p) != 1.0`.
    #[test]
    fn no_op_top_k_and_keep_all_preserve_renormalization_and_unfiltered() {
        // 49 equal tokens: `pinned_sum(&p)` after softmax is 0.9999999999999999 != 1.0,
        // so the unfiltered path and the filtered `keep == n` renormalization differ.
        let rows: [(&str, Vec<f32>); 2] = [
            ("uniform_49", vec![0.0f32; 49]),
            (
                "multi_chunk_non_unit_sum",
                (0..(2 * SUM_CHUNK + 49))
                    .map(|i| ((i * 17) % 13) as f32 * 0.25)
                    .collect(),
            ),
        ];
        for (name, row) in &rows {
            let n = row.len();
            let logits = Logits::new(row, n as u32);
            let unfiltered_params = SamplingParams::random(1.0, 7).unwrap();
            let unfiltered = processed_probs(logits, &unfiltered_params);
            assert_ne!(
                pinned_sum(&unfiltered).to_bits(),
                1.0f64.to_bits(),
                "{name} must have non-unit softmax pinned_sum to exercise renormalization"
            );
            assert_probs_eq_bits(
                &unfiltered,
                &processed_probs_by_definition(logits, &unfiltered_params),
                &format!("{name} unfiltered vs definition"),
            );
            assert_probs_eq_bits(
                &unfiltered,
                &processed_probs_prior_ranks(logits, &unfiltered_params),
                &format!("{name} unfiltered vs prior"),
            );

            // `top_k >= n` with `top_p = 1.0, min_p = 0.0` avoids `Ranks` yet must still
            // apply the exact pinned renormalization (differing from unfiltered here).
            for top_k in [n as u32, n as u32 + 1, u32::MAX] {
                let params = SamplingParams::new(1.0, top_k, 1.0, 0.0, 7).unwrap();
                let got = processed_probs(logits, &params);
                let def = processed_probs_by_definition(logits, &params);
                let prior = processed_probs_prior_ranks(logits, &params);
                assert_probs_eq_bits(&got, &def, &format!("{name} top_k={top_k} vs definition"));
                assert_probs_eq_bits(&got, &prior, &format!("{name} top_k={top_k} vs prior"));
                assert!(
                    got.iter()
                        .zip(&unfiltered)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                    "{name} top_k={top_k} must preserve filtered renormalization distinct from unfiltered"
                );
            }

            // `keep == n` reached through `top_p < 1.0` and through `min_p > 0.0`.
            for params in [
                SamplingParams::new(1.0, 0, 0.99999, 0.0, 7).unwrap(),
                SamplingParams::new(1.0, n as u32 + 5, 0.99999, 0.0, 7).unwrap(),
                SamplingParams::new(1.0, 0, 1.0, 1e-6, 7).unwrap(),
                SamplingParams::new(1.0, n as u32, 1.0, 1e-6, 7).unwrap(),
            ] {
                let got = processed_probs(logits, &params);
                assert_probs_eq_bits(
                    &got,
                    &processed_probs_by_definition(logits, &params),
                    &format!("{name} keep==n {params:?} vs definition"),
                );
                assert_probs_eq_bits(
                    &got,
                    &processed_probs_prior_ranks(logits, &params),
                    &format!("{name} keep==n {params:?} vs prior"),
                );
            }
        }
    }

    /// Deterministic bitwise check of the `min_p`-only linear scan against both the
    /// literal definition and the prior `Ranks` path across ties, boundary floors,
    /// masking, chunk boundaries, extreme scales, and exceptional (`-inf`, `+inf`,
    /// mixed signed/payload `NaN`) rows.
    #[test]
    fn min_p_linear_scan_matches_definition_and_prior_bit_for_bit() {
        let neg_nan_a = f32::from_bits(0xffc0_0001);
        let pos_nan_a = f32::from_bits(0x7fc0_0001);
        let pos_nan_b = f32::from_bits(0x7fc0_0003);
        let neg_nan_b = f32::from_bits(0xffc0_0002);

        let mut cases: Vec<(String, Vec<f32>)> = vec![
            ("n1_finite".into(), vec![3.25]),
            ("n1_neg_inf".into(), vec![f32::NEG_INFINITY]),
            ("n1_pos_inf".into(), vec![f32::INFINITY]),
            ("n1_pos_nan".into(), vec![pos_nan_a]),
            ("n1_neg_nan".into(), vec![neg_nan_a]),
            ("ties_at_max".into(), vec![1.0, 5.0, 2.0, 5.0, 5.0, 0.0]),
            (
                "floor_boundary_and_neighbors".into(),
                vec![
                    0.0,
                    -(2.0f32.ln()),
                    f32::from_bits((-(2.0f32.ln())).to_bits() + 1),
                    f32::from_bits((-(2.0f32.ln())).to_bits() - 1),
                    -1000.0,
                ],
            ),
            (
                "masked_prefix_and_suffix".into(),
                vec![
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    2.5,
                    1.0,
                    f32::NEG_INFINITY,
                ],
            ),
            ("all_neg_inf_7".into(), vec![f32::NEG_INFINITY; 7]),
            (
                "mixed_infs".into(),
                vec![f32::NEG_INFINITY, f32::INFINITY, 1.0, f32::INFINITY, 0.0],
            ),
            (
                "mixed_nan_payloads".into(),
                vec![neg_nan_a, 0.0, pos_nan_a, neg_nan_b, pos_nan_b, 1.0],
            ),
            (
                "neg_nan_only".into(),
                vec![neg_nan_b, neg_nan_a, neg_nan_b, neg_nan_a],
            ),
            (
                "extreme_finite".into(),
                vec![f32::MAX, f32::MIN, 0.0, f32::MAX, -f32::MAX],
            ),
        ];

        // Multi-chunk cases: empty middle chunk, single finite in last chunk, ties across
        // chunks, all `-inf`, and mixed NaN payloads across chunk boundaries.
        let multi_n = 2 * SUM_CHUNK + 17;
        let mut empty_middle = vec![f32::NEG_INFINITY; multi_n];
        empty_middle[13] = 4.0;
        empty_middle[SUM_CHUNK - 1] = 3.5;
        empty_middle[2 * SUM_CHUNK + 5] = 4.0;
        cases.push(("multi_chunk_empty_middle_ties".into(), empty_middle));

        let mut single_last_chunk = vec![f32::NEG_INFINITY; multi_n];
        single_last_chunk[multi_n - 1] = -12.0;
        cases.push(("multi_chunk_single_last".into(), single_last_chunk));

        cases.push((
            "multi_chunk_all_neg_inf".into(),
            vec![f32::NEG_INFINITY; SUM_CHUNK + 5],
        ));

        let mut multi_nan = vec![0.5f32; SUM_CHUNK + 5];
        multi_nan[0] = neg_nan_a;
        multi_nan[SUM_CHUNK] = pos_nan_b;
        multi_nan[SUM_CHUNK + 3] = pos_nan_a;
        cases.push(("multi_chunk_mixed_nans".into(), multi_nan));

        let temps = [f32::from_bits(1), f32::MIN_POSITIVE, 0.25, 1.0, f32::MAX];
        let min_ps = [f32::from_bits(1), f32::MIN_POSITIVE, 1e-12, 0.5, 1.0];
        for (name, row) in &cases {
            let n = row.len();
            let logits = Logits::new(row, n as u32);
            let top_ks = [0u32, n as u32, n as u32 + 7, u32::MAX];
            for &t in &temps {
                for &top_k in &top_ks {
                    for &min_p in &min_ps {
                        let params = SamplingParams::new(t, top_k, 1.0, min_p, 11).unwrap();
                        let got = processed_probs(logits, &params);
                        let def = processed_probs_by_definition(logits, &params);
                        let prior = processed_probs_prior_ranks(logits, &params);
                        let ctx = format!("{name} {params:?}");
                        assert_probs_eq_bits(&got, &def, &format!("{ctx} vs definition"));
                        assert_probs_eq_bits(&got, &prior, &format!("{ctx} vs prior"));
                        assert_eq!(sample_from(&got, 0.37), sample_from(&def, 0.37), "{ctx}");
                    }
                }
            }
        }
    }

    /// Ranking a row only as far as the filters read it changes no bit of any
    /// probability, and so no token: over rows of every shape that matters (flat,
    /// peaked, tied, masked, shorter and longer than a sum chunk and than each ranking
    /// step, and rows no model should produce) and every combination of filters, the
    /// distribution equals the definition's, computed by sorting the whole row, and a
    /// draw from it is the same id.
    #[test]
    fn processed_probs_equal_the_definition_bit_for_bit() {
        let mut state = 0x5eed_u64;
        let mut next = move || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            mix64(state)
        };
        let unit = |w: u64| (w >> 11) as f32 / (1u64 << 53) as f32;
        let sizes = [
            1,
            2,
            7,
            255,
            256,
            257,
            SUM_CHUNK - 1,
            SUM_CHUNK,
            SUM_CHUNK + 1,
            3 * SUM_CHUNK + 17,
            // The first ranking step is short of the whole row from here,
            RANK_STEP * RANK_ALL_PAST + 1,
            // and the second from here.
            RANK_STEP * RANK_GROWTH * RANK_ALL_PAST + 7,
        ];
        let temperatures = [0.25f32, 1.0, 1.9];
        let top_ps = [1.0f32, 0.9999, 0.95, 0.5, 0.02];
        let min_ps = [0.0f32, 1e-12, 0.02, 0.4, 1.0];
        let mut compared = 0u64;
        let mut filtered_rows = 0u64;
        for &n in &sizes {
            for kind in 0..9 {
                let row: Vec<f32> = (0..n)
                    .map(|i| {
                        let u = unit(next());
                        match kind {
                            // Flat, as a model's tail is.
                            0 => u * 4.0 - 2.0,
                            // Peaked: a few ids far above the rest.
                            1 => {
                                if next() % 97 == 0 {
                                    20.0 + u
                                } else {
                                    u
                                }
                            }
                            // Tied: three distinct values.
                            2 => (next() % 3) as f32,
                            // All equal.
                            3 => 1.5,
                            // Masked ids among flat ones.
                            4 => {
                                if next() % 4 == 0 {
                                    f32::NEG_INFINITY
                                } else {
                                    u * 10.0
                                }
                            }
                            // One id holds nearly everything.
                            5 => {
                                if i == n / 2 {
                                    60.0
                                } else {
                                    u
                                }
                            }
                            // Rows outside the definition: every id masked, a NaN, an
                            // infinity. The arithmetic is still the definition's.
                            6 => f32::NEG_INFINITY,
                            7 => {
                                if i == n / 3 {
                                    f32::NAN
                                } else {
                                    u
                                }
                            }
                            _ => {
                                if i == n / 3 {
                                    f32::INFINITY
                                } else {
                                    u
                                }
                            }
                        }
                    })
                    .collect();
                let logits = Logits::new(&row, n as u32);
                let top_ks = [
                    0,
                    1,
                    2,
                    40,
                    255,
                    256,
                    257,
                    n as u32 - 1,
                    n as u32,
                    n as u32 + 9,
                ];
                // Every combination for the short rows, a sample of them for the long.
                let one_in = match n {
                    n if n <= 2 * SUM_CHUNK => 1,
                    n if n <= 8 * SUM_CHUNK => 6,
                    _ => 30,
                };
                for &temperature in &temperatures {
                    for &top_k in &top_ks {
                        for &top_p in &top_ps {
                            for &min_p in &min_ps {
                                if next() % one_in != 0 {
                                    continue;
                                }
                                let params =
                                    SamplingParams::new(temperature, top_k, top_p, min_p, 3)
                                        .unwrap();
                                let got = processed_probs(logits, &params);
                                let want = processed_probs_by_definition(logits, &params);
                                assert_eq!(got.len(), want.len());
                                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                                    assert_eq!(
                                        g.to_bits(),
                                        w.to_bits(),
                                        "n {n}, row kind {kind}, id {i}, {params:?}"
                                    );
                                }
                                let u = unit(next()) as f64;
                                assert_eq!(sample_from(&got, u), sample_from(&want, u));
                                compared += 1;
                                let kept = want.iter().filter(|v| **v > 0.0).count();
                                filtered_rows += u64::from(kept > 1 && kept < n);
                            }
                        }
                    }
                }
            }
        }
        assert!(compared > 20_000, "{compared}");
        assert!(filtered_rows > 5_000, "{filtered_rows}");
    }

    #[test]
    fn greedy_ties_go_low() {
        assert_eq!(argmax(full(&[1.0, 3.0, 3.0, 2.0])), 1);
        assert_eq!(
            sample(full(&[1.0, 3.0, 3.0]), &SamplingParams::greedy(), 7),
            1
        );
    }

    fn full(row: &[f32]) -> Logits<'_> {
        Logits::new(row, row.len() as u32)
    }

    /// Padded ids are outside every distribution: the padded entries here would win
    /// greedy decoding and dominate sampling, yet nothing returns one.
    #[test]
    fn padded_ids_are_never_sampled() {
        let row = [0.0f32, 1.0, 0.5, 40.0, 50.0];
        let logits = Logits::new(&row, 3);
        assert_eq!(argmax(full(&row)), 4, "unmasked, the padding wins");
        assert_eq!(argmax(logits), 1);
        assert_eq!(sample(logits, &SamplingParams::greedy(), 0), 1);
        let params = SamplingParams::random(1.0, 9).unwrap();
        let probs = processed_probs(logits, &params);
        assert_eq!(probs.len(), 3);
        for pos in 0..2000 {
            assert!(sample(logits, &params, pos) < 3);
        }
        for pos in 0..500 {
            let out = chain_accept(&[probs.clone(), probs.clone()], &[0], &params, pos);
            assert!(out.iter().all(|&t| t < 3), "{out:?}");
        }
    }

    #[test]
    #[should_panic(expected = "sampleable vocabulary")]
    fn empty_sampleable_vocabulary_is_refused() {
        Logits::new(&[1.0], 0);
    }

    /// Values the sampler cannot define are unrepresentable: a NaN temperature used to
    /// fall through softmax to token 0.
    #[test]
    fn invalid_parameters_are_refused() {
        for t in [f32::NAN, f32::INFINITY, -0.5] {
            assert!(SamplingParams::random(t, 0).is_err(), "temperature {t}");
        }
        for top_p in [0.0, -0.1, 1.5, f32::NAN] {
            assert!(
                SamplingParams::new(1.0, 0, top_p, 0.0, 0).is_err(),
                "top_p {top_p}"
            );
        }
        for min_p in [-0.1, 1.5, f32::NAN] {
            assert!(
                SamplingParams::new(1.0, 0, 1.0, min_p, 0).is_err(),
                "min_p {min_p}"
            );
        }
        assert!(
            SamplingParams::new(0.0, 0, 1.0, 0.0, 0)
                .unwrap()
                .is_greedy()
        );
        assert!(SamplingParams::new(0.7, 8, 0.9, 1.0, 3).is_ok());
    }

    /// `det_exp` stays within a few ulp of the platform `exp` across the range softmax
    /// uses (and beyond, through the subnormals), and its bits are pinned: the goldens
    /// below were computed once and must hold on every platform.
    #[test]
    fn det_exp_is_accurate_and_pinned() {
        let ulps = |a: f64, b: f64| (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs();
        let mut s = 1u64;
        let mut worst = 0;
        for _ in 0..200_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = -((s >> 11) as f64 / (1u64 << 53) as f64) * 745.0 + 5.0;
            let (a, b) = (det_exp(x), x.exp());
            if b > f64::MIN_POSITIVE {
                worst = worst.max(ulps(a, b));
            } else {
                assert!((a - b).abs() <= f64::from_bits(2), "{x}: {a:e} vs {b:e}");
            }
        }
        assert!(worst <= 2, "worst {worst} ulp");
        assert_eq!(det_exp(0.0), 1.0);
        assert_eq!(det_exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(det_exp(-746.0), 0.0);
        assert_eq!(det_exp(710.0), f64::INFINITY);
        assert!(det_exp(f64::NAN).is_nan());
        for (x, bits) in DET_EXP_GOLDEN {
            assert_eq!(det_exp(x).to_bits(), bits, "det_exp({x})");
        }
    }

    /// Computed independently (Python's IEEE doubles, same operations).
    const DET_EXP_GOLDEN: [(f64, u64); 6] = [
        (-1.0, 0x3fd78b56362cef38),
        (-0.5, 0x3fe368b2fc6f960a),
        (-13.37, 0x3eba31ad57ba12f4),
        (-700.25, 0x00caf5fe9a485c8e),
        (-740.0, 0x0000000000000055),
        (3.0, 0x403415e5bf6fb106),
    ];

    #[test]
    fn pinned_sum_chunks() {
        let x: Vec<f64> = (0..3000).map(|i| 1.0 / (i as f64 + 1.0)).collect();
        let mut want = 0.0;
        for c in x.chunks(SUM_CHUNK) {
            want += c.iter().fold(0.0, |a, &b| a + b);
        }
        assert_eq!(pinned_sum(&x).to_bits(), want.to_bits());
        assert_eq!(pinned_sum_where(&x, |_| true).to_bits(), want.to_bits());
        // A draw lands on the id whose pinned prefix first exceeds the target.
        let mut p = vec![0.0; 2 * SUM_CHUNK + 5];
        p[3] = 0.25;
        p[SUM_CHUNK + 7] = 0.5;
        p[2 * SUM_CHUNK + 1] = 0.25;
        assert_eq!(sample_from(&p, 0.0), 3);
        assert_eq!(sample_from(&p, 0.25), SUM_CHUNK as u32 + 7);
        assert_eq!(sample_from(&p, 0.75), 2 * SUM_CHUNK as u32 + 1);
        assert_eq!(sample_from(&p, 0.999), 2 * SUM_CHUNK as u32 + 1);
    }

    #[test]
    fn uniform_is_deterministic_and_in_range() {
        for pos in 0..1000 {
            let u = uniform(42, pos, Stream::Sample);
            assert!((0.0..1.0).contains(&u));
            assert_eq!(u, uniform(42, pos, Stream::Sample));
        }
    }

    #[test]
    fn filters_compose_as_documented() {
        let logits = [0.0f32, 1.0, 2.0, 3.0, 3.0];
        let mut p = SamplingParams::random(1.0, 0).unwrap();
        p.top_k = 2;
        let probs = processed_probs(full(&logits), &p);
        assert!(probs[3] > 0.0 && probs[4] > 0.0);
        assert_eq!(probs[..3], [0.0, 0.0, 0.0]);
        assert!((probs[3] - 0.5).abs() < 1e-12);

        let mut p = SamplingParams::random(1.0, 0).unwrap();
        p.top_p = 0.5;
        let probs = processed_probs(full(&logits), &p);
        // Tokens 3 and 4 tie; 3 ranks first. Its mass alone is < 0.5, so 4 joins.
        assert!(probs[3] > 0.0 && probs[4] > 0.0 && probs[2] == 0.0);

        let mut p = SamplingParams::random(1.0, 0).unwrap();
        p.min_p = 0.3;
        let probs = processed_probs(full(&logits), &p);
        // exp(-1) = 0.37 >= 0.3 keeps token 2; exp(-2) = 0.135 drops token 1.
        assert!(probs[2] > 0.0 && probs[1] == 0.0);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn inverse_cdf_respects_boundaries() {
        let p = [0.25, 0.0, 0.5, 0.25];
        assert_eq!(sample_from(&p, 0.0), 0);
        assert_eq!(sample_from(&p, 0.2499), 0);
        assert_eq!(sample_from(&p, 0.25), 2);
        assert_eq!(sample_from(&p, 0.7499), 2);
        assert_eq!(sample_from(&p, 0.75), 3);
        assert_eq!(sample_from(&p, 0.999_999), 3);
    }

    #[test]
    fn greedy_chain_accept_matches_argmax() {
        let one_hot = |i: usize| {
            let mut v = vec![0.0; 4];
            v[i] = 1.0;
            v
        };
        let target = vec![one_hot(1), one_hot(2), one_hot(3)];
        let out = chain_accept(&target, &[1, 0], &SamplingParams::greedy(), 10);
        assert_eq!(out, vec![1, 2]);
        let out = chain_accept(&target, &[1, 2], &SamplingParams::greedy(), 10);
        assert_eq!(out, vec![1, 2, 3]);
    }
}
