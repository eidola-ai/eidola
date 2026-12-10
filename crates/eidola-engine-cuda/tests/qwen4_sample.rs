//! The Qwen4 fast profile's sampler (`qwen4_sample`, `qwen4::sampler`).
//!
//! - `body_exponential_is_the_reference_on_the_host`: the body's exponential is
//!   `qwen4::sampler::fexp`'s bits.
//! - `body_matches_the_definition_on_the_host`: the kernel's body compiled for the host
//!   gives `qwen4::sampler::sample`'s token for every row of a sweep over logit shapes
//!   (spread, narrow, tied at the top-k boundary, `-inf`-heavy, signed zeros, non-finite)
//!   and parameters (greedy, plain, top-k at and past the candidate cap, top-p, min-p and
//!   their compositions), and flags exactly the non-finite rows.
//! - `rows_are_independent_of_their_launch_on_the_host`: each row's token is the same
//!   alone in a launch, in either set of a batch, at any block, and among any other rows.
//! - `decide_is_coupled_acceptance_on_the_host`: acceptance keeps the drafts equal to the
//!   target rows' samples up to the first that is not, then that sample; refuses a draft
//!   id past the vocabulary.
//! - `fast_sampler_distance_from_the_exact`: on logit rows shaped like a language model's,
//!   the fast definition's distribution against the serving core's (`processed_probs`):
//!   per-row L1 distance, KL divergence, the mass only one of them keeps, and how many
//!   draws differ at fixed uniforms.
//! - `sampler_on_the_device`: the first three on a device, for the device's own image and
//!   the family image, and the device's tokens equal to the host body's. Skipped, saying
//!   so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use cudarc::driver::CudaSlice;
use eidola_engine::sampling::{self, Logits, SamplingParams, Stream};
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen4::abi::{SampleDecideParams, SampleParams};
use eidola_engine_cuda::qwen4::sampler::{self as fast, Qwen4Sample, decide_grid, sample_grid};
use eidola_engine_cuda::sampler::SampleRow;
use eidola_engine_cuda::{Gpu, ImageSource, KernelModule};
use qwen4_common::{Lcg, call_host, library, setup};

const NON_FINITE: u32 = 1;
const BAD_TOKEN: u32 = 2;

// ---- backends ----

trait Backend {
    fn put(&mut self, bytes: &[u8]) -> (usize, u64);
    fn read(&self, i: usize) -> Vec<u8>;
    fn sample(&self, p: &SampleParams);
    fn decide(&self, p: &SampleDecideParams);
}

struct Host {
    lib: std::sync::Arc<libloading::Library>,
    bufs: Vec<Vec<u128>>,
}

impl Backend for Host {
    fn put(&mut self, bytes: &[u8]) -> (usize, u64) {
        let mut v = vec![0u128; bytes.len().div_ceil(16).max(1)];
        // SAFETY: `v` holds at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr().cast::<u8>(), bytes.len());
        }
        let addr = v.as_ptr() as u64;
        self.bufs.push(v);
        (self.bufs.len() - 1, addr)
    }
    fn read(&self, i: usize) -> Vec<u8> {
        let v = &self.bufs[i];
        // SAFETY: `v`'s bytes.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 16) }.to_vec()
    }
    fn sample(&self, p: &SampleParams) {
        let grid = sample_grid(p).unwrap();
        // SAFETY: every address of `p` is one of this backend's live buffers, holding what
        // the struct names.
        unsafe { call_host(&self.lib, "qwen4_host_sample", p, grid[0], 1) };
    }
    fn decide(&self, p: &SampleDecideParams) {
        let grid = decide_grid(p).unwrap();
        // SAFETY: as `sample`.
        unsafe { call_host(&self.lib, "qwen4_host_sample_decide", p, grid[0], 1) };
    }
}

struct Device<'g> {
    gpu: &'g Gpu,
    k: Qwen4Sample,
    bufs: Vec<CudaSlice<u8>>,
}

impl Backend for Device<'_> {
    fn put(&mut self, bytes: &[u8]) -> (usize, u64) {
        let s = self.gpu.stream();
        let b = s.clone_htod(&bytes[..bytes.len().max(1)]).unwrap();
        let addr = dptr(&b, s);
        self.bufs.push(b);
        (self.bufs.len() - 1, addr)
    }
    fn read(&self, i: usize) -> Vec<u8> {
        self.gpu.stream().clone_dtoh(&self.bufs[i]).unwrap()
    }
    fn sample(&self, p: &SampleParams) {
        // SAFETY: every address of `p` is one of this backend's live buffers; the
        // read-backs synchronise before they are dropped.
        unsafe { self.k.sample(self.gpu, p) }.unwrap();
    }
    fn decide(&self, p: &SampleDecideParams) {
        // SAFETY: as `sample`.
        unsafe { self.k.decide(self.gpu, p) }.unwrap();
    }
}

fn words(b: &[u8], n: usize) -> Vec<u32> {
    b[..4 * n]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn le<T: Copy>(v: &[T], f: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}

fn row_bytes(rows: &[SampleRow]) -> Vec<u8> {
    le(rows, |r| {
        let mut b = Vec::with_capacity(32);
        b.extend(r.temperature.to_le_bytes());
        b.extend(r.top_k.to_le_bytes());
        b.extend(r.top_p.to_le_bytes());
        b.extend(r.min_p.to_le_bytes());
        b.extend(r.seed.to_le_bytes());
        b.extend(r.position.to_le_bytes());
        b.extend(r.logit_row.to_le_bytes());
        b
    })
}

fn u32_of(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

/// One launch: `logits` (`[rows][stride]`), the two sets of rows; their tokens and the
/// status word.
fn launch(
    b: &mut dyn Backend,
    logits: &[f32],
    stride: usize,
    n: u32,
    sets: [&[SampleRow]; 2],
) -> ([Vec<u32>; 2], u32) {
    let (_, l) = b.put(&le(logits, |x: f32| x.to_le_bytes().to_vec()));
    let (_, r0) = b.put(&row_bytes(sets[0]));
    let (_, r1) = b.put(&row_bytes(sets[1]));
    // Tokens start as a value no row gives.
    let (t0i, t0) = b.put(&le(&vec![0xdead_beefu32; sets[0].len()], |x: u32| {
        x.to_le_bytes().to_vec()
    }));
    let (t1i, t1) = b.put(&le(&vec![0xdead_beefu32; sets[1].len()], |x: u32| {
        x.to_le_bytes().to_vec()
    }));
    let (si, s) = b.put(&[0u8; 4]);
    b.sample(&SampleParams {
        logits: l,
        rows: [r0, r1],
        tokens: [t0, t1],
        status: s,
        logits_stride: stride as u64,
        n,
        num_rows: [u32_of(sets[0].len()), u32_of(sets[1].len())],
        reserved: 0,
    });
    (
        [
            words(&b.read(t0i), sets[0].len()),
            words(&b.read(t1i), sets[1].len()),
        ],
        words(&b.read(si), 1)[0],
    )
}

// ---- rows ----

/// Uniform below `n`, as an index.
fn below(g: &mut Lcg, n: u64) -> usize {
    usize::try_from(g.below(n)).unwrap()
}

/// Approximately standard normal.
fn normal(g: &mut Lcg) -> f32 {
    (0..4).map(|_| g.f32()).sum::<f32>() * 0.866
}

fn exponential(g: &mut Lcg) -> f32 {
    -(0.5 * (g.f32() + 1.0) + 1e-7).ln()
}

/// A logit row shaped like a language model's: a broad body (sd ~2.5) and a few dozen
/// plausible tokens well above it, the first `peak` above the body by 12 to 22.
fn lm_row(g: &mut Lcg, n: usize) -> Vec<f32> {
    let mut l: Vec<f32> = (0..n).map(|_| 2.5 * normal(g)).collect();
    let top = 12.0 + 10.0 * (0.5 * (g.f32() + 1.0));
    let m = 1 + below(g, 60);
    let spread = 0.3 + 3.0 * (0.5 * (g.f32() + 1.0));
    for j in 0..m {
        let i = below(g, n as u64);
        l[i] = if j == 0 {
            top
        } else {
            top - spread * exponential(g)
        };
    }
    l
}

/// The logit shapes the sweep covers.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Lm,
    /// Every logit in a narrow interval: the histograms' first levels hold everything.
    Narrow,
    /// A few logits above a large tie: the top-k boundary falls in the tie.
    Tied,
    /// Few finite logits, the rest `-inf`.
    MostlyNegInf,
    /// Logits from a handful of values including `-0` and `+0`.
    Zeros,
    AllEqual,
    AllNegInf,
    Nan,
    PosInf,
}

fn shaped(g: &mut Lcg, n: usize, s: Shape) -> Vec<f32> {
    match s {
        Shape::Lm => lm_row(g, n),
        Shape::Narrow => (0..n).map(|_| 1.0 + 1e-3 * g.f32()).collect(),
        Shape::Tied => {
            let mut l: Vec<f32> = (0..n)
                .map(|_| if g.below(3) == 0 { -1.0 + g.f32() } else { 0.5 })
                .collect();
            for _ in 0..10 {
                l[below(g, n as u64)] = 1.0 + g.f32();
            }
            l
        }
        Shape::MostlyNegInf => {
            let mut l = vec![f32::NEG_INFINITY; n];
            for _ in 0..12 {
                l[below(g, n as u64)] = 3.0 * g.f32();
            }
            l
        }
        Shape::Zeros => (0..n)
            .map(|_| [-0.0, 0.0, -0.0, 0.0, -1.0, 0.25][below(g, 6)])
            .collect(),
        Shape::AllEqual => vec![0.75; n],
        Shape::AllNegInf => vec![f32::NEG_INFINITY; n],
        Shape::Nan => {
            let mut l = lm_row(g, n);
            l[below(g, n as u64)] = f32::NAN;
            l
        }
        Shape::PosInf => {
            let mut l = lm_row(g, n);
            l[below(g, n as u64)] = f32::INFINITY;
            l
        }
    }
}

const SHAPES: [Shape; 9] = [
    Shape::Lm,
    Shape::Narrow,
    Shape::Tied,
    Shape::MostlyNegInf,
    Shape::Zeros,
    Shape::AllEqual,
    Shape::AllNegInf,
    Shape::Nan,
    Shape::PosInf,
];

/// `(temperature, top_k, top_p, min_p)`; `top_k` `u32::MAX` for the vocabulary.
type Params = (f32, u32, f32, f32);

const PARAMS: [Params; 14] = [
    (0.0, 0, 1.0, 0.0),
    (1.0, 0, 1.0, 0.0),
    (0.7, 20, 0.95, 0.0),
    (1.0, 20, 0.8, 0.05),
    (1.3, 1, 1.0, 0.0),
    (1.0, 2, 1.0, 0.0),
    (1.0, 1024, 0.9, 0.0),
    (1.0, 1025, 0.9, 0.01),
    (0.9, 5000, 1.0, 0.0),
    (0.6, 0, 0.95, 0.0),
    (1.0, 0, 1.0, 0.1),
    (1.0, u32::MAX, 0.5, 0.0),
    (2.0, 64, 1.0, 0.2),
    (0.3, 40, 0.5, 0.0),
];

fn params_of((t, k, p, m): Params, n: usize, seed: u64) -> SamplingParams {
    let k = if k == u32::MAX { u32_of(n) } else { k };
    SamplingParams::new(t, k, p, m, seed).unwrap()
}

/// A case: logit rows and the sample rows over them.
struct Case {
    n: usize,
    logits: Vec<f32>,
    rows: Vec<SampleRow>,
    params: Vec<SamplingParams>,
}

/// Every shape under every parameter set at vocabulary `n`, a few seeds each.
fn sweep(seed: u64, n: usize, seeds: usize, params: &[Params]) -> Case {
    let mut g = Lcg(seed);
    let mut logits = Vec::new();
    let mut rows = Vec::new();
    let mut ps = Vec::new();
    for (si, &s) in SHAPES.iter().enumerate() {
        logits.extend(shaped(&mut g, n, s));
        for (pi, &p) in params.iter().enumerate() {
            for k in 0..seeds {
                let sp = params_of(p, n, g.next_u64());
                rows.push(SampleRow::new(
                    &sp,
                    u32_of(17 + 1000 * pi + 7 * k),
                    u32_of(si),
                ));
                ps.push(sp);
            }
        }
    }
    Case {
        n,
        logits,
        rows,
        params: ps,
    }
}

fn want(case: &Case, r: &SampleRow, p: &SamplingParams) -> Result<u32, fast::NonFinite> {
    let at = r.logit_row as usize * case.n;
    let l = &case.logits[at..at + case.n];
    fast::sample(Logits::new(l, u32_of(case.n)), p, u64::from(r.position))
}

/// Requires the backend's tokens and status to be the definition's.
fn check_case(b: &mut dyn Backend, case: &Case, label: &str) {
    let half = case.rows.len() / 2;
    let ([a, c], status) = launch(
        b,
        &case.logits,
        case.n,
        u32_of(case.n),
        [&case.rows[..half], &case.rows[half..]],
    );
    let got: Vec<u32> = a.into_iter().chain(c).collect();
    let mut any_bad = false;
    for (i, (r, p)) in case.rows.iter().zip(&case.params).enumerate() {
        let w = want(case, r, p);
        any_bad |= w.is_err();
        assert_eq!(
            got[i],
            w.unwrap_or(0),
            "{label}: row {i} ({:?}, logit row {}, n {})",
            p,
            r.logit_row,
            case.n
        );
    }
    assert_eq!(
        status & NON_FINITE != 0,
        any_bad,
        "{label}: status {status:#x}"
    );
    assert_eq!(status & !NON_FINITE, 0, "{label}: status {status:#x}");
}

/// `count` rows over one model-shaped logit row whose target `u · M` lies within two ulp
/// of a prefix of the cumulative mass: draws that a change of the summation tree's
/// rounding, or of the comparisons', is likely to move.
fn near_boundaries(seed: u64, n: usize, set: Params, count: usize) -> Case {
    let mut g = Lcg(seed);
    let logits = lm_row(&mut g, n);
    let p = params_of(set, n, g.next_u64());
    let kept = fast::kept(Logits::new(&logits, u32_of(n)), &p).unwrap();
    let mut m = fast::Mass::new();
    let prefix: Vec<f32> = kept
        .ids
        .iter()
        .zip(&kept.e)
        .map(|(&i, &e)| {
            m.add(i, e);
            m.prefix()
        })
        .collect();
    let ulp = |x: f32| f32::from_bits(x.to_bits() + 1) - x;
    let mut rows = Vec::new();
    for pos in 0..1u32 << 24 {
        let target = fast::uniform(p.seed(), u64::from(pos)) * kept.total;
        let j = prefix.partition_point(|&x| x <= target);
        let Some(&hi) = prefix.get(j) else { continue };
        let lo = if j > 0 { prefix[j - 1] } else { 0.0 };
        if hi - target <= 2.0 * ulp(target) || target - lo <= 2.0 * ulp(target) {
            rows.push(SampleRow::new(&p, pos, 0));
            if rows.len() == count {
                break;
            }
        }
    }
    assert_eq!(rows.len(), count, "{set:?}: too few draws near a boundary");
    Case {
        n,
        logits,
        params: vec![p; count],
        rows,
    }
}

fn check_definition(b: &mut dyn Backend, label: &str) {
    // Draws decided within an ulp or two: plain and top-p rows over the vocabulary, and
    // ranked candidates.
    for (seed, set) in [
        (20u64, (1.0, 0, 1.0, 0.0)),
        (21, (2.5, 0, 0.95, 0.0)),
        (22, (2.0, 1000, 1.0, 0.0)),
        (23, (1.5, 20, 1.0, 0.0)),
    ] {
        let case = near_boundaries(seed, 70_001, set, 32);
        check_case(b, &case, &format!("{label}, near a boundary, {set:?}"));
    }
    // Vocabularies of a few ids, of fewer than a block's threads, of a few chunks (not a
    // whole one), and of several groups.
    for (seed, n, seeds) in [
        (8u64, 2usize, 2usize),
        (9, 3, 2),
        (10, 300, 2),
        (1, 3_000, 3),
        (2, 70_001, 2),
    ] {
        check_case(
            b,
            &sweep(seed, n, seeds, &PARAMS),
            &format!("{label}, n {n}"),
        );
    }
    // The model's vocabulary, the parameters serving sends and a few others.
    let big = [
        (0.7, 20, 0.95, 0.0),
        (1.0, 20, 0.8, 0.05),
        (1.0, 1024, 1.0, 0.0),
        (1.0, 0, 1.0, 0.0),
        (0.6, 0, 0.95, 0.0),
        (1.0, 1500, 1.0, 0.0),
    ];
    check_case(
        b,
        &sweep(3, 248_320, 1, &big),
        &format!("{label}, n 248320"),
    );
}

/// Tokens of each row alone, then of every row in batches of other shapes: the first
/// half in set 1 and the rest in set 0, reversed, the logit rows in another order.
fn check_independence(b: &mut dyn Backend, label: &str) {
    let case = sweep(4, 5_000, 2, &PARAMS);
    let n = u32_of(case.n);
    let alone: Vec<u32> = case
        .rows
        .iter()
        .map(|r| {
            let at = r.logit_row as usize * case.n;
            let one = SampleRow { logit_row: 0, ..*r };
            launch(b, &case.logits[at..at + case.n], case.n, n, [&[one], &[]]).0[0][0]
        })
        .collect();
    // The logit rows reversed in a buffer with a wider stride.
    let stride = case.n + 37;
    let count = SHAPES.len();
    let mut moved = vec![0.25f32; count * stride];
    for s in 0..count {
        let to = (count - 1 - s) * stride;
        moved[to..to + case.n].copy_from_slice(&case.logits[s * case.n..(s + 1) * case.n]);
    }
    let rows: Vec<SampleRow> = case
        .rows
        .iter()
        .map(|r| SampleRow {
            logit_row: u32_of(count - 1) - r.logit_row,
            ..*r
        })
        .collect();
    let half = rows.len() / 2;
    let mut first: Vec<SampleRow> = rows[..half].to_vec();
    first.reverse();
    let ([zero, one], _) = launch(b, &moved, stride, n, [&rows[half..], &first]);
    for (i, &w) in alone.iter().enumerate() {
        let got = if i < half {
            one[half - 1 - i]
        } else {
            zero[i - half]
        };
        assert_eq!(got, w, "{label}: row {i} alone and batched");
    }
    // Every row in set 1 alone after many copies of one row in set 0.
    let filler = vec![rows[3]; 300];
    let ([_, last], _) = launch(b, &moved, stride, n, [&filler, &rows]);
    for (i, &w) in alone.iter().enumerate() {
        let got = last[i];
        assert_eq!(got, w, "{label}: row {i} alone and after 300 rows");
    }
}

/// Coupled acceptance's model: per sequence its accepted tokens and their count, or 0 for
/// a bad draft.
fn decide_model(
    tokens: &[u32],
    target_row: &[u32],
    draft_row: &[u32],
    num_drafts: &[u32],
    drafts: &[u32],
    step: usize,
    n: u32,
) -> Vec<(Vec<u32>, u32)> {
    (0..num_drafts.len())
        .map(|r| {
            let k = num_drafts[r] as usize;
            let d = |i: usize| drafts[draft_row[r] as usize + i * step];
            if (0..k).any(|i| d(i) >= n) {
                return (Vec::new(), 0);
            }
            let mut out = Vec::new();
            for i in 0..=k {
                let t = tokens[target_row[r] as usize + i];
                out.push(t);
                if i == k || d(i) != t {
                    break;
                }
            }
            let c = u32_of(out.len());
            (out, c)
        })
        .collect()
}

fn check_decide(b: &mut dyn Backend, label: &str) {
    let g = &mut Lcg(5);
    let (n, k1, step) = (50u32, 4usize, 3usize);
    let seqs = 300usize;
    let mut tokens = Vec::new();
    let mut target_row = Vec::new();
    let mut draft_row = Vec::new();
    let mut num_drafts = Vec::new();
    let mut drafts = vec![0u32; seqs * step * k1];
    for r in 0..seqs {
        let k = below(g, k1 as u64);
        target_row.push(u32_of(tokens.len()));
        draft_row.push(u32_of(r * k1 * step + r % step));
        num_drafts.push(u32_of(k));
        let accept = below(g, k as u64 + 1);
        for i in 0..=k {
            let t = u32_of(below(g, u64::from(n)));
            tokens.push(t);
            if i < k {
                let d = if i < accept { t } else { (t + 1) % n };
                drafts[draft_row[r] as usize + i * step] = d;
            }
        }
        if r % 97 == 50 && k > 0 {
            drafts[draft_row[r] as usize + (k - 1) * step] = n + u32_of(r % 3);
        }
    }
    let want = decide_model(
        &tokens,
        &target_row,
        &draft_row,
        &num_drafts,
        &drafts,
        step,
        n,
    );
    let w = |v: &[u32]| le(v, |x: u32| x.to_le_bytes().to_vec());
    let (_, tk) = b.put(&w(&tokens));
    let (_, tr) = b.put(&w(&target_row));
    let (_, dr) = b.put(&w(&draft_row));
    let (_, nd) = b.put(&w(&num_drafts));
    let (_, ds) = b.put(&w(&drafts));
    let (oi, out) = b.put(&w(&vec![u32::MAX; seqs * k1]));
    let (ci, counts) = b.put(&w(&vec![u32::MAX; seqs]));
    let (si, status) = b.put(&[0u8; 4]);
    b.decide(&SampleDecideParams {
        tokens: tk,
        target_row: tr,
        draft_row: dr,
        num_drafts: nd,
        drafts: ds,
        out,
        counts,
        status,
        n,
        draft_step: u32_of(step),
        stride: u32_of(k1),
        rows: u32_of(seqs),
    });
    let got_out = words(&b.read(oi), seqs * k1);
    let got_counts = words(&b.read(ci), seqs);
    let mut bad = false;
    for (r, (o, c)) in want.iter().enumerate() {
        assert_eq!(got_counts[r], *c, "{label}: sequence {r}'s count");
        assert_eq!(
            &got_out[r * k1..r * k1 + o.len()],
            &o[..],
            "{label}: sequence {r}"
        );
        bad |= *c == 0;
    }
    assert!(bad, "{label}: no bad draft exercised");
    assert_eq!(words(&b.read(si), 1)[0], BAD_TOKEN, "{label}: status");
}

/// The body's exponential is `qwen4::sampler::fexp` bit for bit over a dense sweep of its
/// range, its floor, and the values at and below it.
#[test]
fn body_exponential_is_the_reference_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let steps = 1u32 << 22;
    let mut x: Vec<f32> = (0..steps)
        .map(|s| -90.0 * (s as f32 / steps as f32))
        .collect();
    x.extend([
        0.0,
        -0.0,
        -86.0,
        f32::from_bits((-86.0f32).to_bits() + 1),
        f32::from_bits((-86.0f32).to_bits() - 1),
        f32::NEG_INFINITY,
        -1e-30,
        -f32::MIN_POSITIVE,
    ]);
    let mut out = vec![0f32; x.len()];
    type Fexp = unsafe extern "C" fn(*const f32, *mut f32, u32);
    // SAFETY: the library's exponential over `x.len()` inputs into as many outputs.
    unsafe {
        let f: libloading::Symbol<Fexp> = lib.get(b"qwen4_host_sample_fexp\0").unwrap();
        f(x.as_ptr(), out.as_mut_ptr(), u32_of(x.len()));
    }
    for (&xi, &yi) in x.iter().zip(&out) {
        assert_eq!(yi.to_bits(), fast::fexp(xi).to_bits(), "fexp({xi:e})");
    }
}

#[test]
fn body_matches_the_definition_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let mut h = Host {
        lib,
        bufs: Vec::new(),
    };
    check_definition(&mut h, "host");
}

#[test]
fn rows_are_independent_of_their_launch_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let mut h = Host {
        lib,
        bufs: Vec::new(),
    };
    check_independence(&mut h, "host");
}

#[test]
fn decide_is_coupled_acceptance_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let mut h = Host {
        lib,
        bufs: Vec::new(),
    };
    check_decide(&mut h, "host");
}

#[test]
fn sampler_on_the_device() {
    let Some(su) = setup("sampler_on_the_device") else {
        return;
    };
    let lib = library().expect("a C++ compiler beside the device");
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            Qwen4Sample::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
        let mut d = Device {
            gpu: &su.gpu,
            k: Qwen4Sample::from_module(module).unwrap(),
            bufs: Vec::new(),
        };
        let label = format!("{arch:?}");
        check_definition(&mut d, &label);
        check_independence(&mut d, &label);
        check_decide(&mut d, &label);
        // The device's tokens are the host body's for a large batch of model-shaped
        // rows, the serving parameters, each row at many positions.
        let mut g = Lcg(6);
        let n = 248_320usize;
        let mut logits = Vec::new();
        for _ in 0..16 {
            logits.extend(lm_row(&mut g, n));
        }
        let p = SamplingParams::new(0.7, 20, 0.95, 0.0, 99).unwrap();
        let rows: Vec<SampleRow> = (0..2048)
            .map(|i| SampleRow::new(&p, u32_of(i), u32_of(i % 16)))
            .collect();
        let mut h = Host {
            lib: lib.clone(),
            bufs: Vec::new(),
        };
        let on_host = launch(
            &mut h,
            &logits,
            n,
            u32_of(n),
            [&rows[..1000], &rows[1000..]],
        );
        let on_device = launch(
            &mut d,
            &logits,
            n,
            u32_of(n),
            [&rows[..1000], &rows[1000..]],
        );
        assert_eq!(on_device, on_host, "{label}: 2,048 rows");
        println!("{label}: the device's sampler is the definition's, row by row");
    }
}

// ---- the distance from the serving core's sampler ----

#[derive(Default)]
struct Stats {
    rows: usize,
    l1_sum: f64,
    l1_max: f64,
    kl_sum: f64,
    kl_max: f64,
    /// Mass of ids one distribution keeps and the other does not.
    support_max: f64,
    draws: usize,
    differing: usize,
}

/// One row: the fast definition's distribution (`e_i / M(S)`) against
/// `processed_probs`, and both samplers' draws at `positions` fixed uniforms.
fn measure(stats: &mut Stats, l: &[f32], p: &SamplingParams, positions: u64) {
    let n = l.len();
    let logits = Logits::new(l, u32_of(n));
    let exact = sampling::processed_probs(logits, p);
    let kept = fast::kept(logits, p).unwrap();
    let f = kept.probs(n);
    // KL over the ids both keep, each renormalised there in f64; the mass of the ids
    // only one keeps (a top-p or min-p boundary the roundings move) separately.
    let both = |v: &[f64], w: &[f64]| {
        v.iter()
            .zip(w)
            .filter(|(a, b)| **a > 0.0 && **b > 0.0)
            .map(|(a, _)| a)
            .sum::<f64>()
    };
    let (se, sf) = (both(&exact, &f), both(&f, &exact));
    let (mut l1, mut kl, mut support) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in exact.iter().zip(&f) {
        l1 += (a - b).abs();
        if a > 0.0 && b > 0.0 {
            kl += a / se * ((a / se) / (b / sf)).ln();
        } else {
            support += a + b;
        }
    }
    stats.rows += 1;
    stats.l1_sum += l1;
    stats.l1_max = stats.l1_max.max(l1);
    stats.kl_sum += kl;
    stats.kl_max = stats.kl_max.max(kl);
    stats.support_max = stats.support_max.max(support);
    for pos in 0..positions {
        let a = sampling::sample_from(&exact, sampling::uniform(p.seed(), pos, Stream::Sample));
        let b = kept.draw(fast::uniform(p.seed(), pos));
        stats.draws += 1;
        stats.differing += usize::from(a != b);
    }
}

/// The fast definition against the serving core's on model-shaped rows of the model's
/// vocabulary, under the serving parameters (top-k 20, top-p 0.95), plain, top-p-only
/// and min-p sampling. The distribution is within a few f32 roundings of the exact one;
/// at a fixed uniform the draws differ only where the uniform falls within those
/// roundings of a boundary of the cumulative mass, which is rare when the kept set is a
/// few tokens and common when it is the whole vocabulary, whose tokens' shares are
/// themselves near the uniform's resolution.
#[test]
fn fast_sampler_distance_from_the_exact() {
    let n = 248_320usize;
    let mut g = Lcg(7);
    // (name, parameters, the most differing draws in a thousand).
    let sets: [(&str, Params, usize); 5] = [
        ("top-k 20, top-p 0.95, t 0.7", (0.7, 20, 0.95, 0.0), 1),
        ("top-k 20, top-p 0.95, t 1.0", (1.0, 20, 0.95, 0.0), 1),
        ("plain, t 1.0", (1.0, 0, 1.0, 0.0), 10),
        ("top-p 0.95, t 1.0", (1.0, 0, 0.95, 0.0), 10),
        ("min-p 0.05, t 1.2", (1.2, 0, 1.0, 0.05), 1),
    ];
    let rows = 96;
    let mut failed = false;
    for (name, set, per_mille) in sets {
        let mut s = Stats::default();
        for _ in 0..rows {
            let l = lm_row(&mut g, n);
            let p = params_of(set, n, g.next_u64());
            measure(&mut s, &l, &p, 64);
        }
        println!(
            "{name}: {} rows; L1 mean {:.3e} max {:.3e}; KL mean {:.3e} max {:.3e}; \
             one-sided mass max {:.3e}; {} of {} fixed-uniform draws differ",
            s.rows,
            s.l1_sum / s.rows as f64,
            s.l1_max,
            s.kl_sum / s.rows as f64,
            s.kl_max,
            s.support_max,
            s.differing,
            s.draws
        );
        failed |= !(s.l1_max < 1e-4
            && s.kl_max < 1e-12
            && s.support_max < 1e-4
            && s.differing * 1000 <= s.draws * per_mille);
    }
    assert!(!failed, "a bound above does not hold");
}
