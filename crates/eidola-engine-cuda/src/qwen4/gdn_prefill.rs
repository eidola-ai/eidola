//! Whole-chunk GDN forward and comparison variants. The fast executor uses
//! `UmmaAdaptive` through the bounded adapter in `gdn`.
//!
//! The ABI is `qwen4_gdn_prefill.cuh`. Comparison variants retain full chunk
//! records; compact variants omit raw W and reuse inverse storage for entering
//! states. Cached operand records follow the complete chunk-record array.

use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result, launch::by_value};

pub const IMAGE: &str = "qwen4_gdn_prefill";
pub const CHUNK: usize = 64;
pub const DIM: usize = 128;
pub const CHUNK_BYTES: usize = 196_864;
pub const COMPACT_CHUNK_BYTES: usize = 147_712;
pub const RAW_PREPARED_BYTES: usize = 65_536;
pub const PREPARED_BYTES: usize = 131_072;
pub const BF16_PREPARED_BYTES: usize = 33_024;
pub const STAGES: [&str; 4] = ["factors", "wu", "scan", "output"];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub log_decay: u64,
    pub initial: u64,
    pub final_state: u64,
    pub output: u64,
    pub raw_output: u64,
    pub scratch: u64,
    pub sequences: u32,
    pub tokens: u32,
    pub tf32_products: u32,
    pub variant: u32,
}
const _: () = {
    assert!(std::mem::size_of::<Params>() == 96);
    assert!(std::mem::align_of::<Params>() == 8);
    assert!(std::mem::offset_of!(Params, scratch) == 72);
    assert!(std::mem::offset_of!(Params, sequences) == 80);
    assert!(std::mem::offset_of!(Params, variant) == 92);
    assert!(COMPACT_CHUNK_BYTES == (64 + 64 * 64 + 128 * 128 + 2 * 64 * 128) * 4);
    assert!(RAW_PREPARED_BYTES == 2 * 64 * 128 * 4);
    assert!(CHUNK_BYTES == (64 + 2 * 64 * 64 + 3 * 64 * 128 + 128 * 128) * 4);
};

pub fn scratch_bytes(sequences: u32, tokens: u32) -> Option<usize> {
    if sequences == 0 || tokens == 0 || !tokens.is_multiple_of(64) {
        return None;
    }
    usize::try_from(sequences)
        .ok()?
        .checked_mul(usize::try_from(tokens / 64).ok()?)?
        .checked_mul(32 * CHUNK_BYTES)
}

/// TF32 forms preserve the scalar operations and per-element MMA sequence.
/// The explicit BF16 diagnostic uses separate operand rounding and geometry.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Variant {
    Baseline = 0,
    Wide256 = 1,
    Sliced128 = 2,
    Prefetch256 = 3,
    Presplit256 = 4,
    Cached256 = 5,
    Compact256 = 6,
    Umma = 7,
    UmmaCached = 8,
    /// BF16 operands, f32 accumulation and state; diagnostic only.
    UmmaBf16 = 9,
    UmmaCompact = 10,
    UmmaBatch = 11,
    UmmaAdaptive = 12,
}

pub const VARIANTS: [Variant; 13] = [
    Variant::Baseline,
    Variant::Wide256,
    Variant::Sliced128,
    Variant::Prefetch256,
    Variant::Presplit256,
    Variant::Cached256,
    Variant::Compact256,
    Variant::Umma,
    Variant::UmmaCached,
    Variant::UmmaBf16,
    Variant::UmmaCompact,
    Variant::UmmaBatch,
    Variant::UmmaAdaptive,
];

pub const BENCH_VARIANTS: [Variant; 5] = [
    Variant::Baseline,
    Variant::UmmaCached,
    Variant::UmmaCompact,
    Variant::UmmaBatch,
    Variant::UmmaAdaptive,
];

impl Variant {
    /// Small grids use the narrow pipelined scan; serving batches use a wider
    /// scan with register-held state and four resident blocks per SM.
    pub fn selected(self, sequences: u32) -> Self {
        if self == Self::UmmaAdaptive {
            if sequences >= 8 {
                Self::UmmaBatch
            } else {
                Self::UmmaCompact
            }
        } else {
            self
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Wide256 => "wide256",
            Self::Sliced128 => "sliced128",
            Self::Prefetch256 => "prefetch256",
            Self::Presplit256 => "presplit256",
            Self::Cached256 => "cached256",
            Self::Compact256 => "compact256",
            Self::Umma => "umma",
            Self::UmmaCached => "umma_cached",
            Self::UmmaBf16 => "umma_bf16",
            Self::UmmaCompact => "umma_compact",
            Self::UmmaBatch => "umma_batch",
            Self::UmmaAdaptive => "umma_adaptive",
        }
    }

    pub fn from_id(id: u32) -> Result<Self> {
        VARIANTS
            .into_iter()
            .find(|v| *v as u32 == id)
            .ok_or_else(|| CudaError::new("GDN prefill: unknown variant"))
    }

    pub fn threads(self) -> u32 {
        match self {
            Self::Baseline | Self::Sliced128 => 128,
            Self::Wide256
            | Self::Prefetch256
            | Self::Presplit256
            | Self::Cached256
            | Self::Compact256
            | Self::Umma
            | Self::UmmaCached
            | Self::UmmaBf16
            | Self::UmmaCompact
            | Self::UmmaBatch
            | Self::UmmaAdaptive => 256,
        }
    }

    fn solve_columns(self) -> u32 {
        if matches!(self, Self::Compact256 | Self::Umma | Self::UmmaCached) {
            32
        } else {
            self.threads() / 32
        }
    }

    /// Entry order is factors, optional solve, W/U, scan, output. The factor
    /// stage includes the solve. Separate WMMA solves use W for temporary A;
    /// the baseline and UMMA factors solve it within the factor CTA.
    pub fn shared_bytes(self) -> &'static [u32] {
        match self {
            Self::Baseline => &[102_912, 51_200, 87_040, 81_920],
            Self::Wide256 => &[42_752, 16_640, 28_160, 52_480, 37_504],
            Self::Sliced128 => &[42_752, 16_640, 24_064, 46_336, 29_312],
            Self::Prefetch256 => &[42_752, 16_640, 28_160, 46_336, 37_504],
            Self::Presplit256 => &[84_992, 16_640, 56_064, 84_224, 74_880],
            Self::Cached256 => &[84_992, 16_640, 56_064, 17_696, 74_880],
            Self::Compact256 => &[42_752, 16_640, 28_416, 54_528, 37_504],
            Self::Umma | Self::UmmaCached | Self::UmmaCompact | Self::UmmaAdaptive => {
                &[36_864, 36_864, 99_328, 100_352]
            }
            Self::UmmaBf16 => &[36_864, 36_864, 37_888, 19_456],
            Self::UmmaBatch => &[36_864, 36_864, 52_224, 100_352],
        }
    }

    fn slices(self) -> (u32, u32, u32, u32) {
        // W/U columns, scan columns, output rows, output columns.
        match self {
            Self::Baseline => (128, 16, 64, 32),
            Self::Wide256 => (32, 16, 32, 32),
            Self::Sliced128 => (16, 8, 32, 16),
            Self::Prefetch256 | Self::Presplit256 | Self::Cached256 => (32, 8, 32, 32),
            Self::Compact256 => (32, 16, 32, 32),
            Self::Umma | Self::UmmaCached | Self::UmmaCompact | Self::UmmaAdaptive => {
                (64, 16, 64, 128)
            }
            Self::UmmaBf16 => (64, 16, 64, 64),
            Self::UmmaBatch => (64, 32, 64, 128),
        }
    }

    /// Required scratch includes chunk records and any cached operands.
    /// The adaptive choice is resolved before sizing so allocation and launch agree.
    pub fn scratch_bytes(self, sequences: u32, tokens: u32) -> Option<usize> {
        if self == Self::UmmaAdaptive {
            return self.selected(sequences).scratch_bytes(sequences, tokens);
        }
        let base = scratch_bytes(sequences, tokens)?;
        if matches!(self, Self::UmmaCompact | Self::UmmaBatch) {
            let prepared = if self == Self::UmmaBatch {
                RAW_PREPARED_BYTES
            } else {
                PREPARED_BYTES
            };
            return (base / CHUNK_BYTES).checked_mul(COMPACT_CHUNK_BYTES + prepared);
        }
        if matches!(self, Self::Cached256 | Self::UmmaCached | Self::UmmaBf16) {
            let bytes = match self {
                Self::UmmaBf16 => BF16_PREPARED_BYTES,
                _ => PREPARED_BYTES,
            };
            base.checked_add((base / CHUNK_BYTES).checked_mul(bytes)?)
        } else {
            Some(base)
        }
    }

    fn entry_variant(self, stage: &str) -> Self {
        if self == Self::UmmaBatch && matches!(stage, "factors" | "output") {
            return Self::UmmaCompact;
        }
        if self == Self::Cached256 && !matches!(stage, "wu" | "scan") {
            Self::Presplit256
        } else if self == Self::UmmaCached && !matches!(stage, "wu" | "scan") {
            Self::Umma
        } else {
            self
        }
    }
}

pub fn grids(p: &Params) -> Result<[[u32; 3]; 4]> {
    let bad = || CudaError::new("GDN prefill: invalid whole-chunk shape or pointers");
    scratch_bytes(p.sequences, p.tokens).ok_or_else(bad)?;
    let variant = Variant::from_id(p.variant)?.selected(p.sequences);
    variant
        .scratch_bytes(p.sequences, p.tokens)
        .ok_or_else(bad)?;
    let (wu, scan, rows, cols) = variant.slices();
    let chunks = p.sequences.checked_mul(p.tokens / 64).ok_or_else(bad)?;
    let factors = chunks
        .checked_mul(
            if matches!(
                variant,
                Variant::Baseline
                    | Variant::Umma
                    | Variant::UmmaCached
                    | Variant::UmmaBf16
                    | Variant::UmmaCompact
                    | Variant::UmmaBatch
                    | Variant::UmmaAdaptive
            ) {
                1
            } else {
                4
            },
        )
        .ok_or_else(bad)?;
    let wu = chunks.checked_mul(128 / wu).ok_or_else(bad)?;
    let scan = p.sequences.checked_mul(128 / scan).ok_or_else(bad)?;
    let output = chunks
        .checked_mul((64 / rows) * (128 / cols))
        .ok_or_else(bad)?;
    if scan > 0x7fff_ffff
        || output > 0x7fff_ffff
        || !matches!(p.tf32_products, 1 | 3)
        || (variant == Variant::UmmaBf16 && p.tf32_products != 1)
        || [
            p.q,
            p.k,
            p.v,
            p.beta,
            p.log_decay,
            p.initial,
            p.final_state,
            p.output,
            p.raw_output,
            p.scratch,
        ]
        .iter()
        .any(|a| *a == 0 || !a.is_multiple_of(16))
        || p.initial == p.final_state
    {
        return Err(bad());
    }
    Ok([
        [factors, 32, 1],
        [wu, 32, 1],
        [scan, 32, 1],
        [output, 32, 1],
    ])
}

/// Counts per forward, including duplicate operand reads by different CTAs.
/// Bytes count distinct addressed global words within each CTA/chunk, not
/// hardware sectors or DRAM traffic: cache hits, scalar load reuse and compiler
/// transformations need profiler counters. FLOPs count FMA as two; exponentials,
/// TF32 casts, address arithmetic and predicate operations are excluded.
/// The f32 subtractions used to form TF32 residuals are counted separately.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageWork {
    pub global_read_bytes: u64,
    pub global_write_bytes: u64,
    pub logical_tensor_flops: u64,
    pub issued_tensor_flops: u64,
    pub scalar_flops: u64,
    pub tf32_residual_flops: u64,
}

pub fn stage_work(p: &Params) -> Result<[StageWork; 4]> {
    grids(p)?;
    let variant = Variant::from_id(p.variant)?.selected(p.sequences);
    let (wu, scan, rows, cols) = variant.slices();
    let (wu, scan, rows, cols) = (
        u64::from(wu),
        u64::from(scan),
        u64::from(rows),
        u64::from(cols),
    );
    let heads = u64::from(p.sequences) * 32;
    let chunks = heads * u64::from(p.tokens / 64);
    let (c, d) = (64u64, 128u64);
    let solve_ctas = c / u64::from(variant.solve_columns());
    let (factor_read, factor_write) = if matches!(
        variant,
        Variant::Baseline
            | Variant::Umma
            | Variant::UmmaCached
            | Variant::UmmaBf16
            | Variant::UmmaCompact
            | Variant::UmmaBatch
            | Variant::UmmaAdaptive
    ) {
        (2 * c * d + 2 * c, 2 * c * c + c)
    } else {
        // Four dot CTAs and a separately sliced solve; A is stored in W.
        (5 * c * d + 8 * c + solve_ctas * c * c, 3 * c * c + c)
    };
    let mut read = [
        chunks * factor_read,
        chunks * ((d / wu) * (c * c + 2 * c) + 2 * c * d),
        chunks * ((d / scan) * (2 * c * d + c) + c * d) + heads * d * d,
        chunks * (c / rows) * (d / cols) * (rows * d + rows * c + d * cols + c * cols + rows),
    ];
    let mut write = [
        chunks * factor_write,
        chunks * 2 * c * d,
        chunks * (d * d + c * d) + heads * d * d,
        chunks * 2 * c * d,
    ];
    let tensor = [
        4 * c * c * d,
        4 * c * c * d,
        4 * c * d * d,
        2 * c * d * (d + c),
    ];
    let triangle = c * (c - 1) / 2;
    // Gate differences are counted once per row when reused within a CTA.
    let mut scalar = [
        // The solve has C choose 3 FMAs; masked KK/QK gates retain their order.
        (if matches!(
            variant,
            Variant::Baseline
                | Variant::Umma
                | Variant::UmmaCached
                | Variant::UmmaBf16
                | Variant::UmmaCompact
                | Variant::UmmaBatch
                | Variant::UmmaAdaptive
        ) {
            c
        } else {
            4 * c
        }) + 2 * c * (c - 1) * (c - 2) / 6
            + 2 * triangle
            + c * (c + 1),
        // beta*gamma and element scales.
        3 * c * d,
        (d / scan)
            * (c * d
                + if variant == Variant::Baseline {
                    c * d
                } else {
                    c
                })
            + c * d
            + 2 * d * d,
        (d / cols) * c * d + c * d,
    ];
    let mut residual = tensor.map(|flops| chunks * flops / 2048 * 192);
    if matches!(variant, Variant::Presplit256 | Variant::Cached256) {
        // Count each staged element, including duplicated tiles and the final
        // state's split. Global cached pairs count as two addressed words.
        residual = [
            chunks * 5 * c * d,
            chunks * ((d / wu) * c * c + 2 * c * d),
            chunks * ((d / scan) * 2 * c * d + c * d + d * d) + heads * d * d,
            chunks * (c / rows) * (d / cols) * (rows * (d + c) + cols * (d + c)),
        ];
    }
    if matches!(
        variant,
        Variant::Umma
            | Variant::UmmaCached
            | Variant::UmmaBf16
            | Variant::UmmaCompact
            | Variant::UmmaBatch
            | Variant::UmmaAdaptive
    ) {
        residual[0] = chunks * 2 * c * d;
        residual[1] = chunks * ((d / wu) * c * c + 2 * c * d);
        scalar[1] = 2 * c * d + (d / wu) * c;
        residual[2] = chunks * ((d / scan) * 2 * c * d + d * d + c * d);
        residual[3] = chunks * (c / rows) * (d / cols) * (rows * (d + c) + cols * (d + c));
    }

    if matches!(
        variant,
        Variant::UmmaCached | Variant::UmmaCompact | Variant::UmmaBatch
    ) {
        let raw = variant == Variant::UmmaBatch;
        let planes = if p.tf32_products == 3 && !raw { 2 } else { 1 };
        read[1] += chunks * c * d;
        read[2] = chunks * ((d / scan) * (planes * 2 * c * d + 1) + c * d) + heads * d * d;
        write[1] += chunks * 3 * c * d;
        scalar[1] += c * d + (d / wu) * c;
        scalar[2] = c * d + 2 * d * d;
        residual[1] += chunks * 2 * c * d;
        residual[2] = chunks * (c * d + d * d);
        if raw {
            write[1] -= chunks * 2 * c * d;
            residual[1] -= chunks * 2 * c * d;
            residual[2] += chunks * (d / scan) * 2 * c * d;
        }
    }
    if variant == Variant::UmmaBf16 {
        read[1] += chunks * c * d;
        read[2] = chunks * ((d / scan) * (c * d + 1) + c * d) + heads * d * d;
        write[1] = chunks * 2 * c * d;
        scalar[1] += c * d + (d / wu) * c;
        scalar[2] = c * d + 2 * d * d;
        scalar[3] -= c * d;
    }
    if variant == Variant::Cached256 {
        // W/U also prepares decayed K and W once for all scan slices.
        let planes = if p.tf32_products == 3 { 2 } else { 1 };
        read[2] = chunks * ((d / scan) * (planes * 2 * c * d + 1) + c * d) + heads * d * d;
        write[1] += chunks * 4 * c * d;
        scalar[1] += c * d + (d / wu) * c;
        scalar[2] = c * d + 2 * d * d;
        residual[1] += chunks * 2 * c * d;
        residual[2] = chunks * (c * d + d * d) + heads * d * d;
    }
    Ok(std::array::from_fn(|i| StageWork {
        global_read_bytes: read[i] * 4,
        global_write_bytes: write[i] * 4,
        logical_tensor_flops: chunks * tensor[i],
        issued_tensor_flops: chunks * tensor[i] * u64::from(p.tf32_products),
        scalar_flops: chunks * scalar[i],
        tf32_residual_flops: if p.tf32_products == 3 { residual[i] } else { 0 },
    }))
}

pub struct Prefill {
    kernels: Vec<Vec<Kernel>>,
}

impl Prefill {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Self> {
        let module = KernelModule::load(gpu, dir, IMAGE)?;
        Self::from_module(&module)
    }

    /// Bind one explicitly selected image, including the family image in device tests.
    pub fn from_module(module: &KernelModule) -> Result<Self> {
        let mut variants = Vec::new();
        for variant in VARIANTS {
            if variant == Variant::UmmaAdaptive {
                variants.push(Vec::new());
                continue;
            }
            let stages: &[&str] = if matches!(
                variant,
                Variant::Baseline
                    | Variant::Umma
                    | Variant::UmmaCached
                    | Variant::UmmaBf16
                    | Variant::UmmaCompact
                    | Variant::UmmaBatch
                    | Variant::UmmaAdaptive
            ) {
                &STAGES
            } else {
                &["factors", "solve", "wu", "scan", "output"]
            };
            let mut kernels = Vec::new();
            for (stage, &smem) in stages.iter().zip(variant.shared_bytes()) {
                let prefix = if variant == Variant::Baseline {
                    String::new()
                } else {
                    format!("{}_", variant.entry_variant(stage).name())
                };
                let k = module.bound_kernel(IMAGE, &format!("eidola_qwen4_gdn_{prefix}{stage}"))?;
                let meta = k.meta();
                if meta.params_bytes != 96
                    || meta.block != [variant.threads(), 1, 1]
                    || meta.cluster != [1, 1, 1]
                    || meta.dynamic_smem_bytes != smem
                {
                    return Err(CudaError::new("GDN prefill: launch contract mismatch"));
                }
                kernels.push(k);
            }
            variants.push(kernels);
        }
        Ok(Self { kernels: variants })
    }

    /// Launch a stage on the ordered stream. Stages run in `STAGES` order.
    /// Factors includes the separate solve launch for tiled WMMA forms.
    ///
    /// # Safety
    /// All pointers name disjoint allocations of the sizes in the C++ ABI;
    /// scratch has at least [`Variant::scratch_bytes`] bytes for this variant.
    /// all inputs and intermediates are finite, keys are normalized, beta is in
    /// [0,1], log decays are nonpositive, and predecessors complete
    /// on this stream. Initial state is immutable across replays.
    pub unsafe fn stage(&self, gpu: &Gpu, p: &Params, stage: usize) -> Result<()> {
        let grid = grids(p)?;
        let variant = Variant::from_id(p.variant)?.selected(p.sequences);
        if stage >= STAGES.len() {
            return Err(CudaError::new("GDN prefill: stage"));
        }
        let extra = usize::from(!matches!(
            variant,
            Variant::Baseline
                | Variant::Umma
                | Variant::UmmaCached
                | Variant::UmmaBf16
                | Variant::UmmaCompact
                | Variant::UmmaBatch
                | Variant::UmmaAdaptive
        ));
        let index = stage + if stage == 0 { 0 } else { extra };
        let kernels = &self.kernels[variant as usize];
        let k = kernels
            .get(index)
            .ok_or_else(|| CudaError::new("GDN prefill: stage"))?;
        // SAFETY: the caller supplies the ABI's allocations and stage order.
        unsafe { by_value(gpu, k, p, grid[stage])? };
        if stage == 0 && extra == 1 {
            let solve = [
                p.sequences * (p.tokens / 64) * (64 / variant.solve_columns()),
                32,
                1,
            ];
            // SAFETY: factor CTAs populated A in W on this same stream.
            unsafe { by_value(gpu, &kernels[1], p, solve)? };
        }
        Ok(())
    }

    /// # Safety
    /// The same allocation and finite-input requirements as [`Self::stage`].
    pub unsafe fn run(&self, gpu: &Gpu, p: &Params) -> Result<()> {
        for stage in 0..4 {
            // SAFETY: the caller's allocations, launched in dependency order.
            unsafe { self.stage(gpu, p, stage)? };
        }
        Ok(())
    }
}

/// One head's prepared inputs, token-major. Smaller multiples-of-eight dimensions
/// support long CPU stress tests; the device benchmark specializes to 128.
pub struct Input<'a> {
    pub dim: usize,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub beta: &'a [f32],
    pub g: &'a [f32],
}

fn tf32(x: f32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add(0x1000) & 0xffff_e000)
}

/// Eight products accumulated exactly in f64 and rounded to f32 after each MMA
/// term, low*high, high*low, high*high. This models the operand truncation and
/// instruction order, not NVIDIA's unspecified internal accumulation bits.
fn dot(
    n: usize,
    products: u32,
    mut a: impl FnMut(usize) -> f32,
    mut b: impl FnMut(usize) -> f32,
) -> f32 {
    let mut c = 0.0f32;
    for k in (0..n).step_by(8) {
        let mut ah = [0.0; 8];
        let mut al = [0.0; 8];
        let mut bh = [0.0; 8];
        let mut bl = [0.0; 8];
        for i in 0..8 {
            let (x, y) = (a(k + i), b(k + i));
            ah[i] = tf32(x);
            al[i] = tf32(x - ah[i]);
            bh[i] = tf32(y);
            bl[i] = tf32(y - bh[i]);
        }
        for term in if products == 3 { 0..3 } else { 2..3 } {
            let (x, y) = match term {
                0 => (&al, &bh),
                1 => (&ah, &bl),
                _ => (&ah, &bh),
            };
            let mut sum = f64::from(c);
            for i in 0..8 {
                sum += f64::from(x[i]) * f64::from(y[i]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                c = sum as f32;
            }
        }
    }
    c
}

/// The device's four-stage arithmetic, before BF16 output rounding. This oracle
/// is compared with device results by tolerance, never used to promise bit equality.
pub fn reference(input: &Input<'_>, initial: &[f32], products: u32) -> (Vec<f32>, Vec<f32>) {
    let Input {
        dim: d,
        q,
        k,
        v,
        beta,
        g,
    } = *input;
    let n = g.len();
    assert!(d > 0 && d.is_multiple_of(8) && n.is_multiple_of(CHUNK));
    assert!(matches!(products, 1 | 3));
    assert_eq!(initial.len(), d * d);
    assert_eq!(beta.len(), n);
    for x in [q, k, v] {
        assert_eq!(x.len(), n * d);
    }
    let mut state = initial.to_vec();
    let mut out = vec![0.0; n * d];
    for c in (0..n).step_by(CHUNK) {
        let mut gs = [0.0f32; CHUNK];
        let mut acc = 0.0;
        for r in 0..CHUNK {
            acc += g[c + r];
            gs[r] = acc;
        }
        let mut a = vec![0.0; CHUNK * CHUNK];
        let mut t = vec![0.0; CHUNK * CHUNK];
        let mut l = vec![0.0; CHUNK * CHUNK];
        for r in 0..CHUNK {
            t[r * CHUNK + r] = 1.0;
            for s in 0..=r {
                let decay = (gs[r] - gs[s]).exp();
                if s < r {
                    a[r * CHUNK + s] = (beta[c + r]
                        * dot(d, products, |i| k[(c + r) * d + i], |i| k[(c + s) * d + i]))
                        * decay;
                }
                l[r * CHUNK + s] =
                    dot(d, products, |i| q[(c + r) * d + i], |i| k[(c + s) * d + i]) * decay;
            }
        }
        for col in 0..CHUNK {
            for r in col + 1..CHUNK {
                let mut x = -a[r * CHUNK + col];
                for s in col + 1..r {
                    x = (-a[r * CHUNK + s]).mul_add(t[s * CHUNK + col], x);
                }
                t[r * CHUNK + col] = x;
            }
        }
        let mut w = vec![0.0; CHUNK * d];
        let mut u = vec![0.0; CHUNK * d];
        let mut delta = vec![0.0; CHUNK * d];
        for r in 0..CHUNK {
            for i in 0..d {
                w[r * d + i] = dot(
                    CHUNK,
                    products,
                    |s| t[r * CHUNK + s],
                    |s| (beta[c + s] * gs[s].exp()) * k[(c + s) * d + i],
                );
                u[r * d + i] = dot(
                    CHUNK,
                    products,
                    |s| t[r * CHUNK + s],
                    |s| beta[c + s] * v[(c + s) * d + i],
                );
            }
            for j in 0..d {
                delta[r * d + j] =
                    u[r * d + j] - dot(d, products, |i| w[r * d + i], |i| state[i * d + j]);
            }
        }
        for r in 0..CHUNK {
            for j in 0..d {
                out[(c + r) * d + j] =
                    dot(
                        d,
                        products,
                        |i| gs[r].exp() * q[(c + r) * d + i],
                        |i| state[i * d + j],
                    ) + dot(CHUNK, products, |s| l[r * CHUNK + s], |s| delta[s * d + j]);
            }
        }
        for i in 0..d {
            for j in 0..d {
                state[i * d + j] = gs[CHUNK - 1].exp() * state[i * d + j]
                    + dot(
                        CHUNK,
                        products,
                        |s| (gs[CHUNK - 1] - gs[s]).exp() * k[(c + s) * d + i],
                        |s| delta[s * d + j],
                    );
            }
        }
    }
    (out, state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serial(input: &Input<'_>, initial: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let d = input.dim;
        let mut state = initial.to_vec();
        let mut out = vec![0.0; input.q.len()];
        for r in 0..input.g.len() {
            for x in &mut state {
                *x *= input.g[r].exp();
            }
            for j in 0..d {
                let mut kv = 0.0;
                for i in 0..d {
                    kv = input.k[r * d + i].mul_add(state[i * d + j], kv);
                }
                let delta = input.beta[r] * (input.v[r * d + j] - kv);
                let mut y = 0.0;
                for i in 0..d {
                    state[i * d + j] = input.k[r * d + i].mul_add(delta, state[i * d + j]);
                    y = input.q[r * d + i].mul_add(state[i * d + j], y);
                }
                out[r * d + j] = y;
            }
        }
        (out, state)
    }

    fn noise(n: usize, seed: &mut u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(u16::try_from(*seed >> 16).unwrap()) / 32768.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn chunk_matches_serial_with_random_and_adversarial_inputs() {
        for (n, d, mode) in [
            (128, 128, 0),
            (64, 16, 1),
            (64, 16, 2),
            (64, 16, 3),
            (32768, 8, 0),
        ] {
            let mut seed = 7;
            let mut k = noise(n * d, &mut seed);
            let mut q = noise(n * d, &mut seed);
            for a in [&mut k, &mut q] {
                for row in a.chunks_exact_mut(d) {
                    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in row {
                        *x /= norm;
                    }
                }
            }
            if mode == 1 {
                k.fill(0.0);
                for r in 0..n {
                    k[r * d] = 1.0;
                }
            }
            if mode == 2 {
                k.fill(0.0);
            }
            let v = noise(n * d, &mut seed);
            let beta = vec![if mode == 1 { 1.0 } else { 0.7 }; n];
            let g = vec![
                match mode {
                    1 | 2 => 0.0,
                    3 => -30.0,
                    _ => -0.01,
                };
                n
            ];
            let initial = noise(d * d, &mut seed);
            let input = Input {
                dim: d,
                q: &q,
                k: &k,
                v: &v,
                beta: &beta,
                g: &g,
            };
            let expected = serial(&input, &initial);
            let actual = reference(&input, &initial, 3);
            for (x, y) in [(&actual.0, &expected.0), (&actual.1, &expected.1)] {
                let err = x
                    .iter()
                    .zip(y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    x.iter().all(|v| v.is_finite()) && err < 5e-5,
                    "n={n} d={d} mode={mode}: {err}"
                );
            }
            if n == 128 {
                let first = Input {
                    dim: d,
                    q: &q[..64 * d],
                    k: &k[..64 * d],
                    v: &v[..64 * d],
                    beta: &beta[..64],
                    g: &g[..64],
                };
                let second = Input {
                    dim: d,
                    q: &q[64 * d..],
                    k: &k[64 * d..],
                    v: &v[64 * d..],
                    beta: &beta[64..],
                    g: &g[64..],
                };
                let (o1, s1) = reference(&first, &initial, 3);
                let (o2, s2) = reference(&second, &s1, 3);
                assert_eq!([o1, o2].concat(), actual.0);
                assert_eq!(s2, actual.1);
            }
        }
    }

    #[test]
    fn earlier_rows_ignore_finite_future_inputs() {
        let mut seed = 19;
        let (n, d) = (64, 8);
        let mut k = noise(n * d, &mut seed);
        for row in k.chunks_exact_mut(d) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in row {
                *x /= norm;
            }
        }
        let q = noise(n * d, &mut seed);
        let v = noise(n * d, &mut seed);
        let beta = vec![0.7; n];
        let g = vec![-0.03; n];
        let initial = noise(d * d, &mut seed);
        let (full, _) = reference(
            &Input {
                dim: d,
                q: &q,
                k: &k,
                v: &v,
                beta: &beta,
                g: &g,
            },
            &initial,
            3,
        );
        for prefix in [1, 7, 8, 15, 16, 31, 32, 63] {
            let (mut pq, mut pk, mut pv, mut pb, mut pg) =
                (q.clone(), k.clone(), v.clone(), beta.clone(), g.clone());
            pq[prefix * d..].fill(0.0);
            pk[prefix * d..].fill(0.0);
            pv[prefix * d..].fill(0.0);
            pb[prefix..].fill(0.0);
            pg[prefix..].fill(0.0);
            let (partial, _) = reference(
                &Input {
                    dim: d,
                    q: &pq,
                    k: &pk,
                    v: &pv,
                    beta: &pb,
                    g: &pg,
                },
                &initial,
                3,
            );
            assert!(
                partial[..prefix * d]
                    .iter()
                    .zip(&full)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "prefix={prefix}"
            );
        }
    }

    #[test]
    fn cooperative_inverse_preserves_each_fma_chain() {
        let mut seed = 321;
        for scale in [0.0, 0.01, 0.5, 1.0] {
            let mut a = noise(CHUNK * CHUNK, &mut seed);
            for r in 0..CHUNK {
                for j in 0..CHUNK {
                    a[r * CHUNK + j] *= if j < r { scale } else { 0.0 };
                }
            }
            for column in 0..CHUNK {
                let mut serial = [0.0f32; CHUNK];
                serial[column] = 1.0;
                for r in column + 1..CHUNK {
                    let mut value = -a[r * CHUNK + column];
                    for j in column + 1..r {
                        value = (-a[r * CHUNK + j]).mul_add(serial[j], value);
                    }
                    serial[r] = value;
                }
                let mut cooperative = std::array::from_fn::<_, CHUNK, _>(|r| {
                    if r > column {
                        -a[r * CHUNK + column]
                    } else if r == column {
                        1.0
                    } else {
                        0.0
                    }
                });
                let grouped = cooperative;
                for j in column + 1..CHUNK {
                    let solved = cooperative[j];
                    for r in j + 1..CHUNK {
                        cooperative[r] = (-a[r * CHUNK + j]).mul_add(solved, cooperative[r]);
                    }
                }
                assert_eq!(serial.map(f32::to_bits), cooperative.map(f32::to_bits));
                let mut phased = std::array::from_fn::<_, CHUNK, _>(|r| {
                    if r > column {
                        -a[r * CHUNK + column]
                    } else if r == column {
                        1.0
                    } else {
                        0.0
                    }
                });
                for j in column + 1..32 {
                    let solved = phased[j];
                    for r in j + 1..32 {
                        phased[r] = (-a[r * CHUNK + j]).mul_add(solved, phased[r]);
                    }
                    for r in 32..CHUNK {
                        phased[r] = (-a[r * CHUNK + j]).mul_add(solved, phased[r]);
                    }
                }
                for j in (column + 1).max(32)..CHUNK - 1 {
                    let solved = phased[j];
                    for r in j + 1..CHUNK {
                        phased[r] = (-a[r * CHUNK + j]).mul_add(solved, phased[r]);
                    }
                }
                assert_eq!(serial.map(f32::to_bits), phased.map(f32::to_bits));
                for group in [4, 8] {
                    let mut candidate = grouped;
                    for j in (column / group) * group + 1..CHUNK - 1 {
                        if j > column {
                            let solved = candidate[j];
                            for r in j + 1..CHUNK {
                                candidate[r] = (-a[r * CHUNK + j]).mul_add(solved, candidate[r]);
                            }
                        }
                    }
                    assert_eq!(serial.map(f32::to_bits), candidate.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn finite_tf32_rounding_matches_rna_at_every_bucket_boundary() {
        // Independent arithmetic oracle: exercise both signs, all finite
        // exponents and all retained mantissas on either side of the RNA tie.
        // The discarded bits between these boundaries are monotonic.
        for exponent in 0..255u32 {
            let power = if exponent == 0 {
                -136
            } else {
                i32::try_from(exponent).unwrap() - 137
            };
            let unit = 2.0f64.powi(power);
            for sign in [0, 0x8000_0000] {
                for mantissa in 0..1024 {
                    for tail in [0, 0x0fff, 0x1000, 0x1001, 0x1fff] {
                        let x = f32::from_bits(sign | (exponent << 23) | (mantissa << 13) | tail);
                        #[allow(clippy::cast_possible_truncation)]
                        let expected = ((f64::from(x) / unit).round() * unit) as f32;
                        assert_eq!(tf32(x).to_bits(), expected.to_bits(), "{x:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_origins_do_not_make_scaled_mma_operands_tf32_exact() {
        // Every finite widened BF16 has an exactly zero residual, including
        // signed zero and subnormals. None of the matrix products uses raw V
        // or raw beta: their product is formed in f32 before the split.
        for bits in 0..=u16::MAX {
            let x = f32::from_bits(u32::from(bits) << 16);
            if x.is_finite() {
                assert_eq!(tf32(x).to_bits(), x.to_bits());
                assert_eq!(tf32(x - tf32(x)), 0.0);
            }
        }
        let beta = f32::from_bits(0x3f7f_0000);
        let v = f32::from_bits(0x3f81_0000);
        let normalized = 1.0 / 3.0f32.sqrt();
        let gamma = (-0.01f32).exp();
        for x in [beta * v, normalized, normalized / 128.0f32.sqrt(), gamma] {
            assert_ne!(tf32(x - tf32(x)), 0.0, "operand {x}");
        }
        // Splitting an input before scaling changes the operand expansion.
        assert_ne!(tf32(beta * v).to_bits(), (beta * tf32(v)).to_bits());
    }

    #[test]
    fn staged_pairs_preserve_fragment_operands_in_both_orientations() {
        let mut seed = 918;
        let mut input = noise(128 * 132, &mut seed);
        // Exercise RNA ties, both signs, exact values and underflow to zero.
        for (x, bits) in input.iter_mut().zip([
            0u32,
            0x8000_0000,
            1,
            0x8000_0001,
            0x3f80_1000,
            0xbf80_1000,
            0x3f80_0000,
            0x0080_0001,
        ]) {
            *x = f32::from_bits(bits);
        }
        let staged: Vec<_> = input
            .iter()
            .map(|&x| [tf32(x).to_bits(), tf32(x - tf32(x)).to_bits()])
            .collect();
        // These are the actual A/B strides of all shared and cached products.
        for (ar, ak, bk, bc, depth) in [
            (132, 1, 1, 132, 128),
            (68, 1, 40, 1, 64),
            (132, 1, 8, 1, 128),
            (132, 1, 16, 1, 128),
            (128, 1, 8, 1, 128),
            (1, 132, 8, 1, 64),
            (1, 132, 16, 1, 64),
            (1, 128, 8, 1, 64),
            (132, 1, 40, 1, 128),
            (132, 1, 40, 1, 64),
        ] {
            for lane in 0..32 {
                let (group, sublane) = (lane / 4, lane % 4);
                let a_base = group * ar + sublane * ak;
                let b_base = sublane * bk + group * bc;
                for k in (0..depth).step_by(8) {
                    for i in 0..6 {
                        let (at, x) = if i < 4 {
                            (
                                a_base + (i % 2) * 8 * ar + (k + (i / 2) * 4) * ak,
                                input
                                    [(group + (i % 2) * 8) * ar + (k + sublane + (i / 2) * 4) * ak],
                            )
                        } else {
                            (
                                b_base + (k + (i - 4) * 4) * bk,
                                input[(k + sublane + (i - 4) * 4) * bk + group * bc],
                            )
                        };
                        assert_eq!(staged[at], [tf32(x).to_bits(), tf32(x - tf32(x)).to_bits()]);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_partial_chunks_overflow_and_bad_precision() {
        let mut p = Params {
            q: 16,
            k: 32,
            v: 48,
            beta: 64,
            log_decay: 80,
            initial: 96,
            final_state: 112,
            output: 128,
            raw_output: 144,
            scratch: 160,
            sequences: 1,
            tokens: 2048,
            tf32_products: 3,
            variant: 0,
        };
        assert_eq!(
            grids(&p).unwrap(),
            [[32, 32, 1], [32, 32, 1], [8, 32, 1], [128, 32, 1]]
        );
        assert_eq!(scratch_bytes(1, 2048), Some(201_588_736));
        for variant in VARIANTS {
            p.variant = variant as u32;
            p.tf32_products = if variant == Variant::UmmaBf16 { 1 } else { 3 };
            let grid = grids(&p).unwrap();
            let counts = grid.map(|g| g[0] * g[1]);
            assert_eq!(
                counts,
                match variant {
                    Variant::Baseline => [1024, 1024, 256, 4096],
                    Variant::Wide256 => [4096, 4096, 256, 8192],
                    Variant::Sliced128 => [4096, 8192, 512, 16384],
                    Variant::Prefetch256 | Variant::Presplit256 | Variant::Cached256 => {
                        [4096, 4096, 512, 8192]
                    }
                    Variant::Compact256 => [4096, 4096, 256, 8192],
                    Variant::Umma
                    | Variant::UmmaCached
                    | Variant::UmmaCompact
                    | Variant::UmmaAdaptive => [1024, 2048, 256, 1024],
                    Variant::UmmaBf16 => [1024, 2048, 256, 2048],
                    Variant::UmmaBatch => [1024, 2048, 128, 1024],
                }
            );
            let work = stage_work(&p).unwrap();
            assert_eq!(
                work.iter().map(|w| w.logical_tensor_flops).sum::<u64>(),
                11_811_160_064
            );
            for w in work {
                assert_eq!(
                    w.issued_tensor_flops,
                    u64::from(p.tf32_products) * w.logical_tensor_flops
                );
                assert!(w.global_read_bytes > 0 && w.global_write_bytes > 0);
            }
            let doubled = stage_work(&Params { sequences: 2, ..p }).unwrap();
            assert_eq!(doubled[2].global_read_bytes, 2 * work[2].global_read_bytes);
        }
        for (sequences, selected) in [
            (1, Variant::UmmaCompact),
            (7, Variant::UmmaCompact),
            (8, Variant::UmmaBatch),
            (64, Variant::UmmaBatch),
        ] {
            assert_eq!(Variant::UmmaAdaptive.selected(sequences), selected);
            let adaptive = Params {
                sequences,
                variant: Variant::UmmaAdaptive as u32,
                ..p
            };
            let explicit = Params {
                variant: selected as u32,
                ..adaptive
            };
            assert_eq!(grids(&adaptive).unwrap(), grids(&explicit).unwrap());
            assert_eq!(
                Variant::UmmaAdaptive.scratch_bytes(sequences, 2048),
                selected.scratch_bytes(sequences, 2048)
            );
        }
        assert_eq!(
            Variant::UmmaCompact.scratch_bytes(1, 2048),
            Some(285_474_816)
        );
        assert_eq!(
            Variant::UmmaBatch.scratch_bytes(8, 2048),
            Some(1_746_927_616)
        );
        for variant in [
            Variant::UmmaCompact,
            Variant::UmmaBatch,
            Variant::UmmaAdaptive,
        ] {
            assert_eq!(variant.scratch_bytes(0, 64), None);
            assert_eq!(variant.scratch_bytes(1, 63), None);
            assert_eq!(variant.scratch_bytes(u32::MAX, u32::MAX - 63), None);
        }
        assert_eq!(Variant::Cached256.scratch_bytes(1, 2048), Some(335_806_464));
        assert_eq!(
            Variant::UmmaCached.scratch_bytes(1, 2048),
            Some(335_806_464)
        );
        assert_eq!(
            Variant::Presplit256.scratch_bytes(1, 2048),
            scratch_bytes(1, 2048)
        );
        p.variant = Variant::UmmaBf16 as u32;
        p.tf32_products = 3;
        assert!(grids(&p).is_err());
        p.tf32_products = 1;
        assert_eq!(Variant::UmmaBf16.scratch_bytes(1, 2048), Some(235_405_312));
        p.variant = u32::try_from(VARIANTS.len()).unwrap();
        assert!(grids(&p).is_err());
        p.variant = Variant::Prefetch256 as u32;
        p.tokens = 64;
        p.sequences = 0x7fff_ffff / 16 + 1;
        assert!(grids(&p).is_err());
        p.sequences = 1;
        p.tokens = 63;
        assert!(grids(&p).is_err());
        p.tokens = 64;
        p.tf32_products = 2;
        assert!(grids(&p).is_err());
        p.tf32_products = 3;
        p.sequences = u32::MAX;
        assert!(grids(&p).is_err());
        p.sequences = 1;
        p.final_state = p.initial;
        assert!(grids(&p).is_err());
    }
}
