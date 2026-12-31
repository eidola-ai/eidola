//! Whether a tensor-core product's bits depend on how it is tiled: the same
//! BF16 and e4m3 operands through the `qwen4_mma_probe` image's tcgen05
//! instances (MMA shapes from 64 × 8 to 128 × 256, one CTA and a pair of CTAs),
//! its `mma.sync` instances, and the production CUTLASS GEMMs, every pair of
//! results compared element by element, bit for bit. One JSON line a verdict.
//!
//! ```text
//! qwen4_mma_probe <kernel dir>
//! ```
//!
//! Operands: A `[256, K]`, B `[256, K]`, K contiguous; BF16 over K = 2,048
//! (signs, mantissas and exponents across 2⁻⁶..2³ at random), e4m3 over K =
//! 1,024 (every finite byte). BF16 instances accumulate the whole of K; e4m3
//! instances write each 128-element block's sums from zero, the per-block
//! products a blockwise-scaled GEMM scales and adds.
//!
//! Lines:
//!
//! - `"line":"instance"`: one probe instance's result against the host's f64
//!   product (`"valid"`: every element within the f32 rounding bound), the
//!   tensor-memory lane layout that maps its rows (`"layout"`), or the launch's
//!   error. An instance that is not valid is a broken probe, not a verdict;
//! - `"line":"compare"`: two results (`"a"`, `"b"`), `"equal"` when every
//!   element's bits agree, else the count of differing elements, the largest
//!   difference in units in the last place and the first differing element;
//!   `"valid"` false when either side is not;
//! - `"line":"emulate"`: a production blockwise e4m3 GEMM's f32 output against
//!   the probe's per-block sums scaled and accumulated on the host in one
//!   candidate order (`"order"`);
//! - `"line":"summary"`: the counts so far, once after the one-CTA phase
//!   (`"phase":"one CTA"`) and once at the end (`"phase":"all"`).
//!
//! The CTA pairs run last, after every other result is printed: a pair that
//! does not launch is an instance line with `"valid":false` and its error, and
//! one that faults leaves the context unusable without taking the one-CTA
//! verdicts with it.
//!
//! The comparisons: each tcgen05 instance against the widest (`m128n256`: N
//! tile, M tile), the operands swapped (B · Aᵀ, transposed), the CTA pair
//! against one CTA (`cta_group::2`), `mma.sync` against tcgen05, the
//! production BF16 GEMM (`cutlass_bf16_gemm`, both operand orders) against the
//! probe, the production blockwise e4m3 GEMM's instances (`Fp8Split`, one
//! range of K) against one another, and, to show the comparison can fail, a
//! sequential f32 fused-multiply-add chain on the host against tcgen05.
//!
//! On `sm_100a` the e4m3 `mma.sync` is not an FP8 tensor-core instruction:
//! ptxas widens the operands to f16 (`F2FP.F16.E4M3.UNPACK_B`) and runs
//! `HMMA.16816.F32`.

use std::ffi::c_void;
use std::fmt::Write as _;

use eidola_engine_cuda::cutlass::gemm::{Gemm, GemmArgs, GemmKind, SplitTile, SwapTile};
use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::module::bound_params;
use eidola_engine_cuda::{Gpu, Kernel, KernelDir, KernelModule};

const IMAGE: &str = "qwen4_mma_probe";
/// Rows of A and of B.
const ROWS: usize = 256;
const K_BF16: usize = 2048;
const K_E4M3: usize = 1024;
/// The blockwise scale's block of K.
const BLOCK: usize = 128;

/// The image's `ProbeParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ProbeParams {
    a: u64,
    b: u64,
    d: u64,
    m: i32,
    n: i32,
    k: i32,
    pad: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    Bf16,
    E4m3,
}

impl Ty {
    fn k(self) -> usize {
        match self {
            Ty::Bf16 => K_BF16,
            Ty::E4m3 => K_E4M3,
        }
    }
    /// Arrays of sums an instance writes: one, or one a block of K.
    fn slots(self) -> usize {
        match self {
            Ty::Bf16 => 1,
            Ty::E4m3 => K_E4M3 / BLOCK,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Ty::Bf16 => "bf16",
            Ty::E4m3 => "e4m3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// tcgen05, one CTA (`cta_group::1`).
    One,
    /// tcgen05, a pair of CTAs (`cta_group::2`).
    Pair,
    /// `mma.sync`, a warp a 16 × 8 tile.
    Sync,
}

#[derive(Clone, Copy, Debug)]
struct Inst {
    entry: &'static str,
    ty: Ty,
    family: Family,
    /// The MMA's (M, N).
    mn: (usize, usize),
}

impl Inst {
    fn label(&self) -> String {
        match self.family {
            Family::One => format!("{} tcgen05 m{}n{}", self.ty.name(), self.mn.0, self.mn.1),
            Family::Pair => format!(
                "{} tcgen05 pair m{}n{}",
                self.ty.name(),
                self.mn.0,
                self.mn.1
            ),
            Family::Sync => format!("{} mma.sync m16n8", self.ty.name()),
        }
    }
    /// Rows of the output one CTA's tensor memory holds.
    fn cta_rows(&self) -> usize {
        match self.family {
            Family::One => self.mn.0,
            Family::Pair => self.mn.0 / 2,
            Family::Sync => 16,
        }
    }
    fn grid(&self, m: usize, n: usize) -> [u32; 3] {
        [w32(m / self.cta_rows()), w32(n / self.mn.1), 1]
    }
}

const fn one(entry: &'static str, ty: Ty, m: usize, n: usize) -> Inst {
    Inst {
        entry,
        ty,
        family: Family::One,
        mn: (m, n),
    }
}

const INSTANCES: [Inst; 15] = [
    one("eidola_qwen4_probe_bf16_m64n8", Ty::Bf16, 64, 8),
    one("eidola_qwen4_probe_bf16_m64n64", Ty::Bf16, 64, 64),
    one("eidola_qwen4_probe_bf16_m64n256", Ty::Bf16, 64, 256),
    one("eidola_qwen4_probe_bf16_m128n16", Ty::Bf16, 128, 16),
    one("eidola_qwen4_probe_bf16_m128n64", Ty::Bf16, 128, 64),
    one("eidola_qwen4_probe_bf16_m128n128", Ty::Bf16, 128, 128),
    one("eidola_qwen4_probe_bf16_m128n256", Ty::Bf16, 128, 256),
    Inst {
        entry: "eidola_qwen4_probe_bf16_pair_m256n128",
        ty: Ty::Bf16,
        family: Family::Pair,
        mn: (256, 128),
    },
    Inst {
        entry: "eidola_qwen4_probe_bf16_sync",
        ty: Ty::Bf16,
        family: Family::Sync,
        mn: (16, 8),
    },
    one("eidola_qwen4_probe_e4m3_m64n8", Ty::E4m3, 64, 8),
    one("eidola_qwen4_probe_e4m3_m128n16", Ty::E4m3, 128, 16),
    one("eidola_qwen4_probe_e4m3_m128n128", Ty::E4m3, 128, 128),
    one("eidola_qwen4_probe_e4m3_m128n256", Ty::E4m3, 128, 256),
    Inst {
        entry: "eidola_qwen4_probe_e4m3_pair_m256n128",
        ty: Ty::E4m3,
        family: Family::Pair,
        mn: (256, 128),
    },
    Inst {
        entry: "eidola_qwen4_probe_e4m3_sync",
        ty: Ty::E4m3,
        family: Family::Sync,
        mn: (16, 8),
    },
];

/// The tcgen05 instance every other result of its type is compared with.
fn baseline(ty: Ty) -> &'static Inst {
    INSTANCES
        .iter()
        .find(|i| i.ty == ty && i.family == Family::One && i.mn == (128, 256))
        .unwrap_or_else(|| fail("no baseline instance"))
}

/// Which accumulator row a tensor-memory lane of a CTA holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lanes {
    /// Lane `l` is row `l`.
    Direct,
    /// A 64-row MMA in the first 16 lanes of each warp's 32: lane `l` is row
    /// `16 · (l / 32) + l % 32`.
    Quarters,
}

impl Lanes {
    fn name(self) -> &'static str {
        match self {
            Lanes::Direct => "lane = row",
            Lanes::Quarters => "rows in the first 16 lanes of each 32",
        }
    }
    fn row(self, lane: usize, rows: usize) -> Option<usize> {
        let r = match self {
            Lanes::Direct => lane,
            Lanes::Quarters if lane % 32 < 16 => 16 * (lane / 32) + lane % 32,
            Lanes::Quarters => return None,
        };
        (r < rows).then_some(r)
    }
}

/// An instance's output: `slots` arrays of `m × n` f32, row-major.
#[derive(Clone, Debug, PartialEq)]
struct Dense {
    slots: usize,
    m: usize,
    n: usize,
    v: Vec<f32>,
}

impl Dense {
    fn at(&self, s: usize, r: usize, c: usize) -> f32 {
        self.v[(s * self.m + r) * self.n + c]
    }
    fn transposed(&self) -> Dense {
        let mut v = vec![0f32; self.v.len()];
        for s in 0..self.slots {
            for r in 0..self.m {
                for c in 0..self.n {
                    v[(s * self.n + c) * self.m + r] = self.at(s, r, c);
                }
            }
        }
        Dense {
            slots: self.slots,
            m: self.n,
            n: self.m,
            v,
        }
    }
}

/// A tcgen05 instance's raw tensor-memory words (128 lanes × N columns per CTA and
/// slot) as rows and columns under the lane layout `lanes`.
fn gather(raw: &[f32], inst: &Inst, m: usize, n: usize, slots: usize, lanes: Lanes) -> Dense {
    let [gx, gy, _] = inst.grid(m, n).map(|g| g as usize);
    let (rows, cols) = (inst.cta_rows(), inst.mn.1);
    let mut v = vec![f32::NAN; slots * m * n];
    for s in 0..slots {
        for bx in 0..gx {
            for by in 0..gy {
                let tile = ((s * gx + bx) * gy + by) * 128 * cols;
                for lane in 0..128 {
                    let Some(r) = lanes.row(lane, rows) else {
                        continue;
                    };
                    for c in 0..cols {
                        v[(s * m + bx * rows + r) * n + by * cols + c] =
                            raw[tile + lane * cols + c];
                    }
                }
            }
        }
    }
    Dense { slots, m, n, v }
}

/// The host's product in f64 and each element's bound: `slots` arrays (one, or a
/// block of K each) of `m × n`.
struct Reference {
    sum: Dense64,
    bound: Dense64,
}

struct Dense64 {
    m: usize,
    n: usize,
    v: Vec<f64>,
}

fn reference(a: &[f64], b: &[f64], m: usize, n: usize, k: usize, slots: usize) -> Reference {
    let span = k / slots;
    let mut sum = vec![0f64; slots * m * n];
    let mut bound = vec![0f64; slots * m * n];
    // The f32 rounding of a sum of `span` products: a generous multiple of span · 2⁻²⁴.
    let rel = 4.0 * span as f64 * f64::from(f32::EPSILON);
    for s in 0..slots {
        for r in 0..m {
            for c in 0..n {
                let (mut t, mut mag) = (0f64, 0f64);
                for i in s * span..(s + 1) * span {
                    let p = a[r * k + i] * b[c * k + i];
                    t += p;
                    mag += p.abs();
                }
                sum[(s * m + r) * n + c] = t;
                bound[(s * m + r) * n + c] = rel * mag + f64::from(f32::MIN_POSITIVE);
            }
        }
    }
    Reference {
        sum: Dense64 { m, n, v: sum },
        bound: Dense64 { m, n, v: bound },
    }
}

/// Elements of `d` outside the reference's bound, and the largest error relative to
/// its bound.
fn check(d: &Dense, r: &Reference) -> (usize, f64) {
    debug_assert_eq!((d.m, d.n), (r.sum.m, r.sum.n));
    let mut bad = 0;
    let mut worst = 0f64;
    for (i, &x) in d.v.iter().enumerate() {
        let e = (f64::from(x) - r.sum.v[i]).abs() / r.bound.v[i];
        if !e.is_finite() || e > 1.0 {
            bad += 1;
        }
        if e.is_finite() {
            worst = worst.max(e);
        } else {
            worst = f64::INFINITY;
        }
    }
    (bad, worst)
}

/// Two results' element-by-element agreement.
#[derive(Debug, PartialEq)]
struct Agreement {
    elements: usize,
    mismatches: usize,
    max_ulp: u64,
    /// (slot, row, col, a bits, b bits) of the first differing element.
    first: Option<(usize, usize, usize, u32, u32)>,
}

/// Distance in units in the last place, across zero.
fn ulps(a: f32, b: f32) -> u64 {
    fn key(x: f32) -> i64 {
        let b = i64::from(x.to_bits());
        if b & 0x8000_0000 != 0 {
            0x8000_0000 - b
        } else {
            b
        }
    }
    key(a).abs_diff(key(b))
}

fn agree(a: &Dense, b: &Dense) -> Agreement {
    assert_eq!((a.slots, a.m, a.n), (b.slots, b.m, b.n), "shapes");
    let mut out = Agreement {
        elements: a.v.len(),
        mismatches: 0,
        max_ulp: 0,
        first: None,
    };
    for (i, (&x, &y)) in a.v.iter().zip(&b.v).enumerate() {
        if x.to_bits() != y.to_bits() {
            out.mismatches += 1;
            out.max_ulp = out.max_ulp.max(ulps(x, y));
            if out.first.is_none() {
                let (s, rest) = (i / (a.m * a.n), i % (a.m * a.n));
                out.first = Some((s, rest / a.n, rest % a.n, x.to_bits(), y.to_bits()));
            }
        }
    }
    out
}

fn bf16_value(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn e4m3_value(byte: u8) -> f64 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((byte >> 3) & 0xf);
    let m = f64::from(byte & 7);
    if e == 0xf && m == 7.0 {
        return f64::NAN;
    }
    if e == 0 {
        sign * m / 8.0 * 2f64.powi(-6)
    } else {
        sign * (1.0 + m / 8.0) * 2f64.powi(e - 7)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 16
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// `count` BF16 values: random sign and mantissa, exponents 2⁻⁶..2³.
fn bf16_operand(count: usize, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    (0..count)
        .map(|_| {
            let sign = u16::try_from(r.below(2)).unwrap_or(0) << 15;
            let exp = u16::try_from(127 - 6 + r.below(10)).unwrap_or(127) << 7;
            let man = u16::try_from(r.below(128)).unwrap_or(0);
            sign | exp | man
        })
        .collect()
}

/// `count` e4m3 bytes: every finite value.
fn e4m3_operand(count: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    (0..count)
        .map(|_| {
            loop {
                let b = u8::try_from(r.below(256)).unwrap_or(0);
                if b & 0x7f != 0x7f {
                    break b;
                }
            }
        })
        .collect()
}

/// Scales in [0.5, 2) with full mantissas, so that the order they are applied in shows.
fn scales(count: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..count)
        .map(|_| {
            let man = u32::try_from(r.below(1 << 23)).unwrap_or(0);
            let exp = if r.below(2) == 0 { 126u32 } else { 127 };
            f32::from_bits((exp << 23) | man)
        })
        .collect()
}

/// The orders in which a blockwise GEMM may scale a block's sum `d` by its A scale
/// `sa` and B scale `sb` and add it to the running `acc`.
/// `(acc, d, sa, sb)` to the new `acc`.
type ScaleAdd = fn(f32, f32, f32, f32) -> f32;

const ORDERS: [(&str, ScaleAdd); 6] = [
    ("fma(d, sa*sb, acc)", |acc, d, sa, sb| {
        d.mul_add(sa * sb, acc)
    }),
    ("acc + d*(sa*sb)", |acc, d, sa, sb| acc + d * (sa * sb)),
    ("fma(d*sa, sb, acc)", |acc, d, sa, sb| {
        (d * sa).mul_add(sb, acc)
    }),
    ("acc + (d*sa)*sb", |acc, d, sa, sb| acc + (d * sa) * sb),
    ("fma(d*sb, sa, acc)", |acc, d, sa, sb| {
        (d * sb).mul_add(sa, acc)
    }),
    ("acc + (d*sb)*sa", |acc, d, sa, sb| acc + (d * sb) * sa),
];

/// The f32 `[m, n]` a blockwise GEMM computes from the per-block sums `blocks`, its A
/// scales `[blocks][m]` and B scales `[blocks][n / 128]`, in the order `order`.
fn emulate(blocks: &Dense, sfa: &[f32], sfb: &[f32], order: ScaleAdd) -> Dense {
    let (m, n) = (blocks.m, blocks.n);
    let nb = n / BLOCK;
    let mut v = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0f32;
            for s in 0..blocks.slots {
                acc = order(
                    acc,
                    blocks.at(s, r, c),
                    sfa[s * m + r],
                    sfb[s * nb + c / BLOCK],
                );
            }
            v[r * n + c] = acc;
        }
    }
    Dense { slots: 1, m, n, v }
}

/// `x` as f32, rounded to nearest.
#[allow(clippy::cast_possible_truncation)]
fn narrow(x: f64) -> f32 {
    x as f32
}

/// A sequential f32 chain of fused multiply-adds over K, the order no tensor core uses.
fn host_chain(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Dense {
    let mut v = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0f32;
            for i in 0..k {
                acc = narrow(a[r * k + i]).mul_add(narrow(b[c * k + i]), acc);
            }
            v[r * n + c] = acc;
        }
    }
    Dense { slots: 1, m, n, v }
}

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

fn w32(x: usize) -> u32 {
    u32::try_from(x).unwrap_or_else(|_| fail("a count past 32 bits"))
}

fn i32_of(x: usize) -> i32 {
    i32::try_from(x).unwrap_or_else(|_| fail("a count past 31 bits"))
}

fn bytes_of<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain values' bytes may be read.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The device side: memory, the probe's entries, the production GEMMs.
struct Device {
    mem: GpuMemory,
    keep: Vec<Box<dyn std::any::Any>>,
    probe: KernelModule,
    bf16: KernelModule,
    split: KernelModule,
}

impl Device {
    fn gpu(&self) -> &Gpu {
        self.mem.gpu()
    }
    fn put(&mut self, bytes: &[u8]) -> eidola_engine_cuda::Result<u64> {
        let (a, k) = self.mem.alloc(bytes.len().max(4))?;
        self.keep.push(k);
        // SAFETY: an allocation of the slice's length.
        unsafe { self.mem.upload(a, bytes) }?;
        Ok(a)
    }
    fn zeroed(&mut self, bytes: usize) -> eidola_engine_cuda::Result<u64> {
        let (a, k) = self.mem.alloc(bytes.max(4))?;
        self.keep.push(k);
        // SAFETY: an allocation of `bytes`.
        unsafe { self.mem.zero(a, bytes) }?;
        Ok(a)
    }
    fn read(&self, addr: u64, floats: usize) -> eidola_engine_cuda::Result<Vec<f32>> {
        self.mem.synchronize()?;
        let mut v = vec![0u8; floats * 4];
        // SAFETY: the allocation holds `floats` f32.
        unsafe { self.mem.download(addr, &mut v) }?;
        Ok(f32s(&v))
    }

    /// `inst` over A `[m, k]` at `a` and B `[n, k]` at `b`: the raw words (tcgen05) or
    /// the dense sums (`mma.sync`).
    fn run(
        &mut self,
        inst: &Inst,
        a: u64,
        b: u64,
        m: usize,
        n: usize,
    ) -> eidola_engine_cuda::Result<Vec<f32>> {
        let k = inst.ty.k();
        let grid = inst.grid(m, n);
        let floats = match inst.family {
            Family::Sync => inst.ty.slots() * m * n,
            _ => inst.ty.slots() * (grid[0] as usize) * (grid[1] as usize) * 128 * inst.mn.1,
        };
        let d = self.zeroed(floats * 4)?;
        let kernel: Kernel = bound_params::<ProbeParams>(&self.probe, IMAGE, inst.entry)?;
        let mut p = ProbeParams {
            a,
            b,
            d,
            m: i32_of(m),
            n: i32_of(n),
            k: i32_of(k),
            pad: 0,
        };
        let mut args = [(&raw mut p).cast::<c_void>()];
        // SAFETY: the operands cover `[m, k]` and `[n, k]` of the instance's type, the
        // output the words the grid writes; `p` outlives the launch call.
        unsafe { kernel.launch(self.gpu().stream(), grid, &mut args) }?;
        self.read(d, floats)
    }

    /// A production GEMM `kind` over `args` (its output allocated here): the f32 `[m, n]`.
    fn gemm(&mut self, kind: GemmKind, mut args: GemmArgs) -> eidola_engine_cuda::Result<Vec<f32>> {
        let module = match kind {
            GemmKind::Bf16 => &self.bf16,
            _ => &self.split,
        };
        let gemm = Gemm::from_module(kind, module)?;
        let floats = args.m as usize * args.n as usize;
        args.d = self.zeroed(floats * 4)?;
        // SAFETY: the operands cover the shapes `kind` reads; the output is allocated.
        unsafe { gemm.launch(self.gpu(), &args) }?;
        self.read(args.d, floats)
    }
}

/// One type's operands on the host (as f64) and the device.
struct Operands {
    ty: Ty,
    a: Vec<f64>,
    b: Vec<f64>,
    da: u64,
    db: u64,
}

/// The results of the run, by label.
struct Results {
    lines: Vec<String>,
    compared: usize,
    equal: usize,
    broken: Vec<String>,
}

impl Results {
    fn instance(&mut self, label: &str, r: &Measured) {
        match r {
            Ok((_, lanes, worst)) => {
                let valid = *worst <= 1.0;
                if !valid {
                    self.broken.push(label.to_owned());
                }
                self.lines.push(format!(
                    "{{\"line\":\"instance\",\"name\":{},\"valid\":{valid},\"layout\":{},\"worst_error_over_bound\":{worst:.3e}}}",
                    json_str(label),
                    json_str(lanes.name())
                ));
            }
            Err(e) => {
                self.broken.push(label.to_owned());
                self.lines.push(format!(
                    "{{\"line\":\"instance\",\"name\":{},\"valid\":false,\"error\":{}}}",
                    json_str(label),
                    json_str(e)
                ));
            }
        }
    }

    fn compare(&mut self, what: &str, a: (&str, &Dense, bool), b: (&str, &Dense, bool)) {
        let g = agree(a.1, b.1);
        self.compared += 1;
        let equal = g.mismatches == 0;
        if equal {
            self.equal += 1;
        }
        let mut line = format!(
            "{{\"line\":\"compare\",\"what\":{},\"a\":{},\"b\":{},\"equal\":{equal},\"valid\":{},\"elements\":{},\"mismatches\":{},\"max_ulp\":{}",
            json_str(what),
            json_str(a.0),
            json_str(b.0),
            a.2 && b.2,
            g.elements,
            g.mismatches,
            g.max_ulp
        );
        if let Some((s, r, c, x, y)) = g.first {
            let _ = write!(
                line,
                ",\"first\":{{\"slot\":{s},\"row\":{r},\"col\":{c},\"a\":\"{x:#010x}\",\"b\":\"{y:#010x}\"}}"
            );
        }
        line.push('}');
        self.lines.push(line);
    }

    fn error(&mut self, what: &str, e: &str) {
        self.broken.push(what.to_owned());
        self.lines.push(format!(
            "{{\"line\":\"compare\",\"what\":{},\"error\":{}}}",
            json_str(what),
            json_str(e)
        ));
    }

    /// The verdicts so far: after the one-CTA phase, and after the CTA pairs.
    fn summary(&mut self, phase: &str) {
        self.flush();
        let broken: Vec<String> = self.broken.iter().map(|b| json_str(b)).collect();
        println!(
            "{{\"line\":\"summary\",\"phase\":{},\"compared\":{},\"equal\":{},\"broken\":[{}]}}",
            json_str(phase),
            self.compared,
            self.equal,
            broken.join(",")
        );
    }

    fn flush(&mut self) {
        for l in self.lines.drain(..) {
            println!("{l}");
        }
    }
}

/// An instance's result, its lane layout and its worst error over the bound, or the
/// launch's error.
type Measured = Result<(Dense, Lanes, f64), String>;

/// An instance's result over (A, B) as rows and columns, its lane layout chosen as the
/// one that matches the host's product, and its worst error over the bound.
fn measured(
    dev: &mut Device,
    inst: &Inst,
    op: &Operands,
    swap: bool,
    reference: &Reference,
) -> Measured {
    let (a, b) = if swap { (op.db, op.da) } else { (op.da, op.db) };
    let raw = dev.run(inst, a, b, ROWS, ROWS).map_err(|e| e.to_string())?;
    let slots = inst.ty.slots();
    let candidates: &[Lanes] = match (inst.family, inst.mn.0) {
        (Family::Sync, _) => {
            let d = Dense {
                slots,
                m: ROWS,
                n: ROWS,
                v: raw,
            };
            let d = if swap { d.transposed() } else { d };
            let (_, worst) = check(&d, reference);
            return Ok((d, Lanes::Direct, worst));
        }
        (Family::One, 64) => &[Lanes::Quarters, Lanes::Direct],
        _ => &[Lanes::Direct],
    };
    let mut best: Option<(Dense, Lanes, f64)> = None;
    for &lanes in candidates {
        let d = gather(&raw, inst, ROWS, ROWS, slots, lanes);
        let d = if swap { d.transposed() } else { d };
        let (_, worst) = check(&d, reference);
        if best.as_ref().is_none_or(|b| worst < b.2) {
            best = Some((d, lanes, worst));
        }
    }
    best.ok_or_else(|| "no lane layout".to_owned())
}

/// What the CTA pairs' phase compares with: the type's reference, its baseline's result
/// and the one-CTA instance of the pair's N.
struct Kept {
    reference: Reference,
    base: Option<(Dense, bool)>,
    same_n: Option<(Dense, bool)>,
}

/// The type's one-CTA and `mma.sync` instances, the operands swapped, and their
/// comparisons. The CTA pairs run apart ([`pair_phase`]), last: a fault in a cluster
/// launch leaves the context unusable, and every verdict before it stands.
fn probe_type(dev: &mut Device, op: &Operands, out: &mut Results) -> Kept {
    let ty = op.ty;
    let k = ty.k();
    let reference = reference(&op.a, &op.b, ROWS, ROWS, k, ty.slots());
    let base = baseline(ty);
    let base_label = base.label();
    let mut runs: Vec<(String, Measured)> = Vec::new();
    for inst in INSTANCES
        .iter()
        .filter(|i| i.ty == ty && i.family != Family::Pair)
    {
        let r = measured(dev, inst, op, false, &reference);
        out.instance(&inst.label(), &r);
        runs.push((inst.label(), r));
    }
    let swapped_label = format!("{base_label}, operands swapped");
    let swapped = measured(dev, base, op, true, &reference);
    out.instance(&swapped_label, &swapped);
    out.flush();

    let same_n = runs
        .iter()
        .find(|(l, _)| l.ends_with("tcgen05 m128n128"))
        .and_then(|(_, r)| r.as_ref().ok())
        .map(|(d, _, worst)| (d.clone(), *worst <= 1.0));
    let Some((_, Ok(b))) = runs.iter().find(|(l, _)| *l == base_label) else {
        out.error(
            &format!("{} baseline", ty.name()),
            "the baseline did not run",
        );
        out.flush();
        return Kept {
            reference,
            base: None,
            same_n,
        };
    };
    let (bd, bvalid) = (b.0.clone(), b.2 <= 1.0);
    for (label, r) in &runs {
        if *label == base_label {
            continue;
        }
        let inst = INSTANCES
            .iter()
            .find(|i| i.label() == *label)
            .unwrap_or_else(|| fail("instance"));
        let what = match inst.family {
            Family::One => "tile (M, N)",
            Family::Pair => "CTA pair against one CTA",
            Family::Sync => "mma.sync against tcgen05",
        };
        match r {
            Ok((d, _, worst)) => {
                out.compare(what, (label, d, *worst <= 1.0), (&base_label, &bd, bvalid));
            }
            Err(e) => out.error(&format!("{what}: {label}"), e),
        }
    }
    match &swapped {
        Ok((d, _, worst)) => out.compare(
            "operands swapped (B · Aᵀ, transposed)",
            (&swapped_label, d, *worst <= 1.0),
            (&base_label, &bd, bvalid),
        ),
        Err(e) => out.error("operands swapped", e),
    }
    out.flush();
    Kept {
        reference,
        base: Some((bd, bvalid)),
        same_n,
    }
}

/// The type's CTA pairs (`cta_group::2`, clusters of two) against its baseline and
/// against the one-CTA instance of the same N. A pair that does not launch or run is an
/// instance line with `"valid":false` and an error.
fn pair_phase(dev: &mut Device, op: &Operands, kept: &Kept, out: &mut Results) {
    let base_label = baseline(op.ty).label();
    for inst in INSTANCES
        .iter()
        .filter(|i| i.ty == op.ty && i.family == Family::Pair)
    {
        let label = inst.label();
        let r = measured(dev, inst, op, false, &kept.reference);
        out.instance(&label, &r);
        match &r {
            Ok((d, _, worst)) => {
                let valid = *worst <= 1.0;
                if let Some((b, bvalid)) = &kept.base {
                    out.compare(
                        "CTA pair against one CTA",
                        (&label, d, valid),
                        (&base_label, b, *bvalid),
                    );
                }
                if let Some((o, ovalid)) = &kept.same_n {
                    let one = format!("{} tcgen05 m128n128", op.ty.name());
                    out.compare(
                        "CTA pair against one CTA, same N",
                        (&label, d, valid),
                        (&one, o, *ovalid),
                    );
                }
            }
            Err(e) => out.error(&format!("CTA pair against one CTA: {label}"), e),
        }
        out.flush();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| fail("usage: qwen4_mma_probe <kernel dir>"));
    let dir = KernelDir::new(dir);
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let load = |name: &str| KernelModule::load(&gpu, &dir, name).unwrap_or_else(|e| fail(e));
    let (probe, bf16, split) = (
        load(IMAGE),
        load(GemmKind::Bf16.kernel().0),
        load(GemmKind::Fp8Split(SplitTile::Wide, 1).kernel().0),
    );
    let mem = GpuMemory::new(gpu, &dir).unwrap_or_else(|e| fail(e));
    let mut dev = Device {
        mem,
        keep: Vec::new(),
        probe,
        bf16,
        split,
    };
    let mut out = Results {
        lines: Vec::new(),
        compared: 0,
        equal: 0,
        broken: Vec::new(),
    };

    // BF16.
    let (a16, b16) = (
        bf16_operand(ROWS * K_BF16, 1),
        bf16_operand(ROWS * K_BF16, 2),
    );
    let da = dev.put(&bytes_of(&a16)).unwrap_or_else(|e| fail(e));
    let db = dev.put(&bytes_of(&b16)).unwrap_or_else(|e| fail(e));
    let bf = Operands {
        ty: Ty::Bf16,
        a: a16.iter().map(|&x| bf16_value(x)).collect(),
        b: b16.iter().map(|&x| bf16_value(x)).collect(),
        da,
        db,
    };
    let bf_kept = probe_type(&mut dev, &bf, &mut out);
    if let Some((base, _)) = &bf_kept.base {
        let base_label = baseline(Ty::Bf16).label();
        for (swap, label) in [
            (false, "cutlass_bf16_gemm"),
            (true, "cutlass_bf16_gemm, operands swapped"),
        ] {
            let (a, b) = if swap { (bf.db, bf.da) } else { (bf.da, bf.db) };
            let args = GemmArgs {
                m: w32(ROWS),
                n: w32(ROWS),
                k: w32(K_BF16),
                a,
                b,
                d: 0,
                sfa: 0,
                sfb: 0,
                alpha: 1.0,
            };
            match dev.gemm(GemmKind::Bf16, args) {
                Ok(v) => {
                    let d = Dense {
                        slots: 1,
                        m: ROWS,
                        n: ROWS,
                        v,
                    };
                    let d = if swap { d.transposed() } else { d };
                    out.compare(
                        "production BF16 GEMM against tcgen05",
                        (label, &d, true),
                        (&base_label, base, true),
                    );
                }
                Err(e) => out.error(label, &e.to_string()),
            }
        }
        let chain = host_chain(&bf.a, &bf.b, ROWS, ROWS, K_BF16);
        out.compare(
            "a sequential f32 chain against tcgen05 (expected to differ)",
            ("host fma chain", &chain, true),
            (&base_label, base, true),
        );
        out.flush();
    }

    // e4m3.
    let (a8, b8) = (
        e4m3_operand(ROWS * K_E4M3, 3),
        e4m3_operand(ROWS * K_E4M3, 4),
    );
    let da = dev.put(&a8).unwrap_or_else(|e| fail(e));
    let db = dev.put(&b8).unwrap_or_else(|e| fail(e));
    let e8 = Operands {
        ty: Ty::E4m3,
        a: a8.iter().map(|&x| e4m3_value(x)).collect(),
        b: b8.iter().map(|&x| e4m3_value(x)).collect(),
        da,
        db,
    };
    let e8_kept = probe_type(&mut dev, &e8, &mut out);
    let blocks = e8_kept.base.as_ref().map(|(d, _)| d);
    let nblocks = K_E4M3 / BLOCK;
    let sfa = scales(nblocks * ROWS, 5);
    let sfb = scales(nblocks * (ROWS / BLOCK), 6);
    let dsfa = dev.put(&bytes_of(&sfa)).unwrap_or_else(|e| fail(e));
    let dsfb = dev.put(&bytes_of(&sfb)).unwrap_or_else(|e| fail(e));
    let mut production: Vec<(String, Dense)> = Vec::new();
    for tile in [
        SplitTile::Wide,
        SplitTile::Swap(SwapTile::T16),
        SplitTile::Swap(SwapTile::T32),
        SplitTile::Swap(SwapTile::T64),
    ] {
        let label = format!("cutlass_fp8_blockwise_split {tile:?}");
        let args = GemmArgs {
            m: w32(ROWS),
            n: w32(ROWS),
            k: w32(K_E4M3),
            a: e8.da,
            b: e8.db,
            d: 0,
            sfa: dsfa,
            sfb: dsfb,
            alpha: 1.0,
        };
        match dev.gemm(GemmKind::Fp8Split(tile, 1), args) {
            Ok(v) => production.push((
                label,
                Dense {
                    slots: 1,
                    m: ROWS,
                    n: ROWS,
                    v,
                },
            )),
            Err(e) => out.error(&label, &e.to_string()),
        }
    }
    if let Some((first, rest)) = production.split_first() {
        for (label, d) in rest {
            out.compare(
                "production blockwise e4m3 instances",
                (label, d, true),
                (&first.0, &first.1, true),
            );
        }
    }
    if let Some(blocks) = blocks {
        for (label, d) in &production {
            for (order, f) in ORDERS {
                let e = emulate(blocks, &sfa, &sfb, f);
                let g = agree(d, &e);
                out.lines.push(format!(
                    "{{\"line\":\"emulate\",\"production\":{},\"order\":{},\"equal\":{},\"mismatches\":{},\"max_ulp\":{}}}",
                    json_str(label),
                    json_str(order),
                    g.mismatches == 0,
                    g.mismatches,
                    g.max_ulp
                ));
            }
        }
    }
    out.flush();
    out.summary("one CTA");
    pair_phase(&mut dev, &bf, &bf_kept, &mut out);
    pair_phase(&mut dev, &e8, &e8_kept, &mut out);
    out.summary("all");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_values_decode() {
        assert_eq!(e4m3_value(0x00), 0.0);
        assert_eq!(e4m3_value(0x38), 1.0);
        assert_eq!(e4m3_value(0xb8), -1.0);
        assert_eq!(e4m3_value(0x7e), 448.0);
        assert_eq!(e4m3_value(0x01), 2f64.powi(-9));
        assert_eq!(e4m3_value(0x08), 2f64.powi(-6));
        assert!(e4m3_value(0x7f).is_nan());
        assert!(e4m3_operand(4096, 9).iter().all(|&b| b & 0x7f != 0x7f));
    }

    #[test]
    fn bf16_operands_span_their_exponents() {
        let v = bf16_operand(4096, 1);
        let exps: std::collections::BTreeSet<u16> = v.iter().map(|x| (x >> 7) & 0xff).collect();
        assert_eq!(exps.first(), Some(&121));
        assert_eq!(exps.last(), Some(&130));
        assert_eq!(bf16_value(0x3f80), 1.0);
    }

    #[test]
    fn ulps_count_across_zero() {
        assert_eq!(ulps(1.0, 1.0), 0);
        assert_eq!(ulps(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        assert_eq!(ulps(0.0, -0.0), 0);
        assert_eq!(ulps(f32::from_bits(1), -f32::from_bits(1)), 2);
    }

    #[test]
    fn agreement_names_the_first_difference() {
        let a = Dense {
            slots: 2,
            m: 2,
            n: 3,
            v: (0..12u8).map(f32::from).collect(),
        };
        let mut b = a.clone();
        assert_eq!(agree(&a, &b).mismatches, 0);
        b.v[10] = f32::from_bits(b.v[10].to_bits() + 2);
        b.v[11] = -0.0;
        let g = agree(&a, &b);
        assert_eq!(g.mismatches, 2);
        assert_eq!(g.first.map(|f| (f.0, f.1, f.2)), Some((1, 1, 1)));
        // The bits decide: 0.0 and -0.0 differ.
        let z = Dense {
            slots: 1,
            m: 1,
            n: 1,
            v: vec![0.0],
        };
        let nz = Dense {
            slots: 1,
            m: 1,
            n: 1,
            v: vec![-0.0],
        };
        assert_eq!(agree(&z, &nz).mismatches, 1);
    }

    #[test]
    fn transposing_twice_is_the_identity() {
        let a = Dense {
            slots: 2,
            m: 2,
            n: 3,
            v: (0..12u8).map(f32::from).collect(),
        };
        let t = a.transposed();
        assert_eq!((t.m, t.n), (3, 2));
        assert_eq!(t.at(1, 2, 0), a.at(1, 0, 2));
        assert_eq!(t.transposed(), a);
    }

    /// Raw words written as the kernels lay them out, gathered back.
    fn raw_of(d: &Dense, inst: &Inst, lanes: Lanes) -> Vec<f32> {
        let [gx, gy, _] = inst.grid(d.m, d.n).map(|g| g as usize);
        let (rows, cols) = (inst.cta_rows(), inst.mn.1);
        let mut raw = vec![f32::NAN; d.slots * gx * gy * 128 * cols];
        for s in 0..d.slots {
            for bx in 0..gx {
                for by in 0..gy {
                    for lane in 0..128 {
                        if let Some(r) = lanes.row(lane, rows) {
                            for c in 0..cols {
                                raw[((s * gx + bx) * gy + by) * 128 * cols + lane * cols + c] =
                                    d.at(s, bx * rows + r, by * cols + c);
                            }
                        }
                    }
                }
            }
        }
        raw
    }

    #[test]
    fn gather_inverts_each_lane_layout() {
        let (m, n) = (256, 256);
        let d = Dense {
            slots: 2,
            m,
            n,
            v: (0..2 * m * n)
                .map(|i| f32::from(u16::try_from(i % 65521).unwrap_or(0)))
                .collect(),
        };
        for inst in INSTANCES.iter().filter(|i| i.family != Family::Sync) {
            let layouts: &[Lanes] = if inst.mn.0 == 64 {
                &[Lanes::Quarters, Lanes::Direct]
            } else {
                &[Lanes::Direct]
            };
            for &lanes in layouts {
                let raw = raw_of(&d, inst, lanes);
                assert_eq!(gather(&raw, inst, m, n, 2, lanes), d, "{inst:?} {lanes:?}");
            }
        }
        // A 64-row instance's words read under the other layout land elsewhere.
        let m64 = &INSTANCES[0];
        let raw = raw_of(&d, m64, Lanes::Quarters);
        assert_ne!(gather(&raw, m64, m, n, 2, Lanes::Direct), d);
    }

    #[test]
    fn grids_cover_the_output() {
        for inst in &INSTANCES {
            let [x, y, z] = inst.grid(ROWS, ROWS);
            assert_eq!(z, 1);
            match inst.family {
                Family::Pair => {
                    assert_eq!(x as usize * 128, ROWS, "{inst:?}");
                    assert_eq!(x % 2, 0);
                }
                _ => assert_eq!(x as usize * inst.cta_rows(), ROWS, "{inst:?}"),
            }
            assert_eq!(y as usize * inst.mn.1, ROWS, "{inst:?}");
        }
    }

    #[test]
    fn the_reference_bounds_the_f32_sums() {
        let (m, n, k) = (4, 4, 256);
        let a: Vec<f64> = bf16_operand(m * k, 7).into_iter().map(bf16_value).collect();
        let b: Vec<f64> = bf16_operand(n * k, 8).into_iter().map(bf16_value).collect();
        let r = reference(&a, &b, m, n, k, 2);
        // Per-block sums in f32, in order, are within the bound; a sum one block off is not.
        let mut v = Vec::new();
        for s in 0..2 {
            for row in 0..m {
                for c in 0..n {
                    let mut acc = 0f32;
                    for i in s * 128..(s + 1) * 128 {
                        let p = a[row * k + i] * b[c * k + i];
                        acc += narrow(p);
                    }
                    v.push(acc);
                }
            }
        }
        let d = Dense { slots: 2, m, n, v };
        assert_eq!(check(&d, &r).0, 0);
        let mut off = d.clone();
        off.v[0] += 1.0;
        assert_eq!(check(&off, &r).0, 1);
    }

    #[test]
    fn scale_orders_are_told_apart() {
        let blocks = Dense {
            slots: 8,
            m: 4,
            n: 128,
            v: (0..8 * 4 * 128)
                .map(|i| f32::from(u16::try_from(i % 997).unwrap_or(0)) * 1.37 - 600.0)
                .collect(),
        };
        let sfa = scales(8 * 4, 5);
        let sfb = scales(8, 6);
        let outs: Vec<Dense> = ORDERS
            .iter()
            .map(|&(_, f)| emulate(&blocks, &sfa, &sfb, f))
            .collect();
        for (i, a) in outs.iter().enumerate() {
            for b in &outs[i + 1..] {
                assert!(agree(a, b).mismatches > 0, "{} orders agree", ORDERS[i].0);
            }
        }
        // Scales that are powers of two would not tell them apart.
        assert!(sfa.iter().chain(&sfb).any(|s| s.to_bits() & 0x7f_ffff != 0));
    }

    #[test]
    fn the_host_chain_rounds_in_order() {
        let a = [1.0, 2f64.powi(-24), 2f64.powi(-24)];
        let b = [1.0, 1.0, 1.0];
        let d = host_chain(&a, &b, 1, 1, 3);
        // Each tiny addend is lost in turn: the chain is not the exact sum.
        assert_eq!(d.v[0], 1.0);
    }
}
