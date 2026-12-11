//! The Qwen4 fast profile's GEMM choices: each BF16 projection's split of K, fixed by
//! its weight's shape, and its kernel by row count; the expert GEMM's kernel by row
//! count, its groups over the experts' row space, and the launch that writes those
//! groups' arrays on the device.

use super::abi::{
    EXPERTS_MAX, GROUP_GEMMS_MAX, GroupGemm, MoeGroupsParams, MoeNarrowParams, NARROW_K_BLOCKS_MAX,
    SkinnyParams,
};
use super::kernels::moe_groups_grid;
use super::kernels::{NARROW_ROWS, NARROW_TILE_N, SKINNY_ROWS, SKINNY_STAGE_K};
use crate::mimo::gemm::{BF16_SWAP_ROWS, GemmArgs, GemmKind};
use crate::mimo::gemm_grouped::Group;
use crate::mimo::tma::{TmaL2, TmaSpec, TmaSwizzle, TmaType};
use crate::qwen::abi::LinearParams;
use crate::{CudaError, Result};

/// The BF16 projections whose f32 parts their consumer sums in split order, by
/// weight shape `(n, k)`, and their splits: the attention and DeltaNet output
/// projections (`[2048, 4096]`) and the mixer's stacked down‖inject
/// (`[260, 8192]`). The shared expert's down (`[2048, 512]`), read as BF16, runs on the
/// BF16-output instance, its every element the f32 product rounded once.
pub const BF16_SPLITS: [((u32, u32), u32); 2] = [((2048, 4096), 4), ((260, 8192), 16)];

/// The BF16 GEMM a weight of shape `(n, k)` runs on: a split product into f32
/// parts for the shapes of [`BF16_SPLITS`]; else the BF16-output instance, which reads
/// whole 8-row groups of the weight, or for a weight it cannot read (`n` not a
/// multiple of 8) one split, f32 rows its consumer rounds. The choice depends on
/// the weight alone, never on the row count.
pub fn bf16_kind(n: u32, k: u32) -> GemmKind {
    bf16_kind_in(&BF16_SPLITS, n, k)
}

/// [`bf16_kind`] with the split shapes `splits` in place of [`BF16_SPLITS`].
pub fn bf16_kind_in(splits: &[((u32, u32), u32)], n: u32, k: u32) -> GemmKind {
    match splits.iter().find(|&&(shape, _)| shape == (n, k)) {
        Some(&(_, s)) => GemmKind::Bf16Split(s),
        None if !n.is_multiple_of(8) => GemmKind::Bf16Split(1),
        None => GemmKind::Bf16Out,
    }
}

/// The GEMM form of the fast BF16 projection of a weight `(n, k)` on the split shapes
/// `splits`: the f32 instance for a consumer of f32 rows (`out_f32`, the head), else the
/// weight's own ([`bf16_kind_in`]).
pub fn bf16_form_in(splits: &[((u32, u32), u32)], n: u32, k: u32, out_f32: bool) -> GemmKind {
    if out_f32 {
        GemmKind::Bf16
    } else {
        bf16_kind_in(splits, n, k)
    }
}

/// The kernel a fast BF16 projection runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16Route {
    /// `qwen4_skinny`'s `mma.sync` GEMM.
    Skinny,
    /// A CUTLASS instance.
    Cutlass(GemmKind),
}

/// The row bands of the fast BF16 projections, by the most rows each takes: the skinny
/// `mma.sync` GEMM, then the swapped CUTLASS instance of the form's output; past the
/// last band the form's own instance. A shape a band's kernel cannot take (the skinny
/// GEMM's K in whole 64-wide stages a range, the swapped BF16 output's `n` a multiple
/// of 8) runs on the next band's. Every route of a form gives each element the same
/// bits (`tests/qwen4_cutlass.rs`), so the bands set only how fast it runs.
pub const BF16_ROW_BANDS: [(u32, Band); 2] =
    [(SKINNY_ROWS, Band::Skinny), (BF16_SWAP_ROWS, Band::Swap)];

/// A band of [`BF16_ROW_BANDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Band {
    Skinny,
    Swap,
}

/// Where the fast BF16 projection of form `kind` (its weight `[n, k]`) runs at `rows`
/// rows ([`BF16_ROW_BANDS`]).
pub fn bf16_route(kind: GemmKind, n: u32, k: u32, rows: u32) -> Bf16Route {
    let splits = kind.splits();
    for (most, band) in BF16_ROW_BANDS {
        if rows > most {
            continue;
        }
        match band {
            Band::Skinny if k.is_multiple_of(splits * SKINNY_STAGE_K) => return Bf16Route::Skinny,
            Band::Swap => {
                let swapped = match kind {
                    GemmKind::Bf16Out if n.is_multiple_of(8) => GemmKind::Bf16Swap,
                    GemmKind::Bf16 => GemmKind::Bf16SwapSplit(1),
                    GemmKind::Bf16Split(s) => GemmKind::Bf16SwapSplit(s),
                    _ => continue,
                };
                return Bf16Route::Cutlass(swapped);
            }
            Band::Skinny => {}
        }
    }
    Bf16Route::Cutlass(kind)
}

/// The skinny GEMM's parameters for the fast BF16 linear `p` on the form `kind`.
pub fn skinny_params(p: &LinearParams, kind: GemmKind) -> SkinnyParams {
    SkinnyParams {
        x: p.x,
        w: p.w,
        out: p.out,
        rows: p.rows,
        n: p.n,
        k: p.k,
        splits: kind.splits(),
        out_f32: p.out_f32,
        reserved: 0,
    }
}

/// The GEMM arguments of the fast BF16 linear `p` on the form `kind`
/// ([`crate::qwen4::device::Qwen4Kernels::q4_gemm_bf16`]), refused unless its rows are
/// dense, its output is the form's (BF16 rows for [`GemmKind::Bf16Out`] and
/// [`GemmKind::Bf16Swap`], f32 for [`GemmKind::Bf16`] and the splits' parts) and
/// CUTLASS accepts the shape.
pub fn gemm_args(p: &LinearParams, kind: GemmKind) -> Result<GemmArgs> {
    let f32_out = match kind {
        GemmKind::Bf16Out | GemmKind::Bf16Swap => false,
        GemmKind::Bf16 | GemmKind::Bf16Split(_) | GemmKind::Bf16SwapSplit(_) => true,
        k => return Err(CudaError::new(format!("{k:?} is not a BF16 GEMM"))),
    };
    if p.x_stride != p.k || p.out_stride != p.n || (p.out_f32 != 0) != f32_out {
        return Err(CudaError::new(format!(
            "the fast BF16 GEMM {kind:?} reads and writes dense rows of its form: {p:?}"
        )));
    }
    let a = GemmArgs {
        m: p.rows,
        n: p.n,
        k: p.k,
        a: p.x,
        b: p.w,
        d: p.out,
        sfa: 0,
        sfb: 0,
        alpha: 1.0,
    };
    kind.check(&a)?;
    Ok(a)
}

/// Rows each expert's run starts on in the experts' row space (the permutation's
/// rounding).
pub const EXPERT_ROW_ALIGN: u32 = 128;

/// One expert GEMM over the experts' row space: every expert's FP8 weight
/// `[num_experts, n, k]` with scales `[num_experts, k / 128, n / 128]`, the
/// permuted FP8 activations `[m_pad, k]` with scales `[k / 128, m_pad]`, and the
/// BF16 output `[m_pad, out_stride]`, as the exact profile's expert GEMM reads
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGemm {
    pub n: u32,
    pub k: u32,
    pub w: u64,
    pub w_scales: u64,
    pub a: u64,
    pub a_scales: u64,
    pub m_pad: u32,
    pub out: u64,
    pub out_stride: u32,
}

impl ExpertGemm {
    /// The groups for the experts' row counts: expert `e`'s rows start at the
    /// sum of the earlier experts' counts, each rounded up to
    /// [`EXPERT_ROW_ALIGN`]. An expert with no rows is an empty group.
    pub fn groups(&self, counts: &[u32]) -> Result<Vec<Group>> {
        let (n, k) = (u64::from(self.n), u64::from(self.k));
        let mut start = 0u64;
        let mut groups = Vec::with_capacity(counts.len());
        for (e, &rows) in counts.iter().enumerate() {
            let e = e as u64;
            if rows > 0 && start + u64::from(rows) > u64::from(self.m_pad) {
                return Err(CudaError::new(format!(
                    "expert {e}'s {rows} rows from row {start} pass m_pad {}",
                    self.m_pad
                )));
            }
            groups.push(Group {
                n: self.n,
                k: self.k,
                rows,
                w: self.w + e * n * k,
                w_scales: self.w_scales + 4 * e * (k / 128) * n.div_ceil(128),
                a: self.a + start * k,
                a_scales: self.a_scales + 4 * start,
                scale_stride: self.m_pad,
                out: self.out + 2 * start * u64::from(self.out_stride),
                out_stride: self.out_stride,
            });
            start += u64::from(rows).next_multiple_of(u64::from(EXPERT_ROW_ALIGN));
        }
        Ok(groups)
    }
}

/// The routed pairs' expert-major placement
/// ([`crate::qwen4::device::Qwen4Kernels::q4_permute`], MiMo's
/// `eidola_moe_permute`): for `rows · top_k` pairs whose experts are at `experts`
/// (i32), each pair's row in the experts' row space at `row_of` (i32), and each
/// expert's end row at `ends` (256 i32, the psum layout: a run starts at the previous
/// end rounded up to [`EXPERT_ROW_ALIGN`]), every run within `m_pad` rows. `scratch`
/// holds `mimo::engine_ops::PERMUTE_SCRATCH_WORDS` words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermuteArgs {
    pub ends: u64,
    pub row_of: u64,
    pub experts: u64,
    pub scratch: u64,
    pub rows: u32,
    pub top_k: u32,
    pub m_pad: u32,
}

/// One grouped expert GEMM of a step
/// ([`crate::qwen4::device::Qwen4Kernels::q4_expert_gemm`]): the layout `gemm` over
/// the groups the placement's expert ends (`ends`, [`PermuteArgs`]) describe for the
/// first `num_experts` experts, the status word, and the GPU's group arrays
/// (`GroupArrays::bytes` for `num_experts` groups) and workspace (`workspace_bytes`).
///
/// The arrays are written by the launch before the GEMM's (`eidola_qwen4_moe_groups`),
/// with those of `then`, a later GEMM over the same groups, alongside; a GEMM whose
/// arrays an earlier one wrote so (`written`) launches the GEMM alone. Arrays name
/// operands, never read them, so they may be written before the operands are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGemmArgs {
    pub gemm: ExpertGemm,
    pub ends: u64,
    pub num_experts: u32,
    pub status: u64,
    pub arrays: u64,
    pub workspace: u64,
    pub then: Option<(ExpertGemm, u64)>,
    pub written: bool,
    /// The step's rows, the most any expert holds (each row's experts are distinct).
    pub rows: u32,
    /// The step's routed pairs, the most experts with rows.
    pub pairs: u32,
}

/// The kernel an expert GEMM of a step runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertRoute {
    /// `qwen4_moe_narrow` over `slots` experts with rows at most.
    Narrow { slots: u32 },
    /// The grouped CUTLASS instance over the arrays.
    Grouped,
}

/// The row bands of the expert GEMMs, by the most rows of a step each takes: the
/// narrow tcgen05 GEMM (an expert's rows one 16-wide MMA tile), past it the grouped
/// CUTLASS instance. Both give each routed row the same bits
/// (`tests/qwen4_cutlass.rs`), so the bands set only how fast it runs.
pub const EXPERT_ROW_BANDS: [(u32, ExpertBand); 1] = [(NARROW_ROWS, ExpertBand::Narrow)];

/// A band of [`EXPERT_ROW_BANDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertBand {
    Narrow,
}

impl ExpertGemmArgs {
    /// Where this GEMM runs ([`EXPERT_ROW_BANDS`]); a shape the narrow GEMM cannot take
    /// runs grouped.
    pub fn route(&self) -> ExpertRoute {
        let g = &self.gemm;
        let narrow_shape = g.n.is_multiple_of(NARROW_TILE_N)
            && g.k.is_multiple_of(128)
            && (1..=NARROW_K_BLOCKS_MAX).contains(&(g.k / 128))
            && (1..=EXPERTS_MAX).contains(&self.num_experts);
        for (most, band) in EXPERT_ROW_BANDS {
            match band {
                ExpertBand::Narrow if self.rows <= most && narrow_shape => {
                    return ExpertRoute::Narrow {
                        slots: self.pairs.clamp(1, self.num_experts),
                    };
                }
                ExpertBand::Narrow => {}
            }
        }
        ExpertRoute::Grouped
    }

    /// The narrow GEMM's parameters over `slots` experts, a block a multiprocessor of
    /// `sm_count` at most, its TMA descriptors zero: [`ExpertGemmArgs::narrow_maps`]
    /// gives what to encode into them.
    pub fn narrow_params(&self, slots: u32, sm_count: u32) -> MoeNarrowParams {
        let g = &self.gemm;
        let tiles = slots * (g.n / NARROW_TILE_N);
        MoeNarrowParams {
            w_map: [0; 128],
            a_map: [0; 128],
            w_scales: g.w_scales,
            a_scales: g.a_scales,
            out: g.out,
            ends: self.ends,
            status: self.status,
            n: g.n,
            k: g.k,
            out_stride: g.out_stride,
            m_pad: g.m_pad,
            experts: self.num_experts,
            slots,
            ctas: tiles.min(sm_count).max(1),
        }
    }

    /// The narrow GEMM's TMA descriptors, as `Qw4MoeNarrowParams` documents them: the
    /// weights as bytes `[num_experts · n, k]` in boxes of 128 rows, the activations
    /// `[m_pad, k]` in boxes of 16, 128 bytes of K each, 128-byte swizzle.
    pub fn narrow_maps(&self) -> [TmaSpec; 2] {
        let g = &self.gemm;
        let k = u64::from(g.k);
        let spec = |addr, rows, box_rows| TmaSpec {
            dtype: TmaType::U8,
            addr,
            dims: vec![k, rows],
            strides: vec![k],
            box_dims: vec![128, box_rows],
            swizzle: TmaSwizzle::B128,
            l2: TmaL2::B256,
        };
        [
            spec(g.w, u64::from(self.num_experts) * u64::from(g.n), 128),
            spec(g.a, u64::from(g.m_pad), 16),
        ]
    }

    /// The launch that writes this GEMM's arrays, and [`ExpertGemmArgs::then`]'s.
    pub fn groups_params(&self) -> Result<MoeGroupsParams> {
        let mut gemms = vec![(self.gemm, self.arrays)];
        gemms.extend(self.then);
        groups_params(&gemms, self.ends, self.status, self.num_experts)
    }
}

/// Each expert's row count from the placement's end rows: expert `e`'s run starts at
/// expert `e − 1`'s end rounded up to [`EXPERT_ROW_ALIGN`].
pub fn counts_of_ends(ends: &[i32]) -> Result<Vec<u32>> {
    let mut start = 0u32;
    ends.iter()
        .map(|&end| {
            let end = u32::try_from(end)
                .ok()
                .filter(|&e| e >= start)
                .ok_or_else(|| {
                    CudaError::new(format!("an expert ends at {end}, before {start}"))
                })?;
            let count = end - start;
            start = end.next_multiple_of(EXPERT_ROW_ALIGN);
            Ok(count)
        })
        .collect()
}

/// The launch that writes, on the device, the per-group arrays [`ExpertGemm::groups`]
/// gives for the permutation's expert counts: each GEMM with the buffer its arrays go
/// to (`GroupArrays` of `experts` groups), reading the permutation's grouped layout at
/// `ends` (`experts` words, each expert's end of rows). The GEMMs share the experts'
/// row space, so their `m_pad`.
pub fn groups_params(
    gemms: &[(ExpertGemm, u64)],
    ends: u64,
    status: u64,
    experts: u32,
) -> Result<MoeGroupsParams> {
    let Some(&(first, _)) = gemms.first() else {
        return Err(CudaError::new("no GEMM to write the arrays of"));
    };
    if gemms.len() > GROUP_GEMMS_MAX || gemms.iter().any(|(g, _)| g.m_pad != first.m_pad) {
        return Err(CudaError::new(format!(
            "{} GEMMs over one row space for one launch",
            gemms.len()
        )));
    }
    let mut p = MoeGroupsParams {
        ends,
        status,
        experts,
        m_pad: first.m_pad,
        gemms: u32::try_from(gemms.len()).unwrap_or(u32::MAX),
        ..MoeGroupsParams::default()
    };
    for (slot, &(g, arrays)) in p.gemm.iter_mut().zip(gemms) {
        *slot = GroupGemm {
            w: g.w,
            w_scales: g.w_scales,
            a: g.a,
            a_scales: g.a_scales,
            out: g.out,
            arrays,
            n: g.n,
            k: g.k,
            out_stride: g.out_stride,
            reserved: 0,
        };
    }
    moe_groups_grid(&p)?;
    Ok(p)
}
