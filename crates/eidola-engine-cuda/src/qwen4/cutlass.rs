//! The Qwen4 fast profile's CUTLASS choices: each BF16 projection's split of K,
//! fixed by its weight's shape, and the expert GEMM's groups over the experts'
//! row space.

use crate::mimo::gemm::{GemmArgs, GemmKind};
use crate::mimo::gemm_grouped::Group;
use crate::qwen::abi::LinearParams;
use crate::{CudaError, Result};

/// The BF16 projections whose f32 parts their consumer sums in split order, by
/// weight shape `(n, k)`, and their splits: the attention and DeltaNet output
/// projections (`[2048, 4096]`), the mixer's stacked down‖inject
/// (`[260, 8192]`), and the shared expert's down (`[2048, 512]`).
pub const BF16_SPLITS: [((u32, u32), u32); 3] =
    [((2048, 4096), 4), ((260, 8192), 16), ((2048, 512), 1)];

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

/// The GEMM arguments of the fast BF16 linear `p` on the form `kind`
/// ([`crate::qwen4::device::Qwen4Kernels::q4_gemm_bf16`]), refused unless its rows are
/// dense, its output is the form's (BF16 rows for [`GemmKind::Bf16Out`], f32 for
/// [`GemmKind::Bf16`] and the split's parts) and CUTLASS accepts the shape.
pub fn gemm_args(p: &LinearParams, kind: GemmKind) -> Result<GemmArgs> {
    let f32_out = match kind {
        GemmKind::Bf16Out => false,
        GemmKind::Bf16 | GemmKind::Bf16Split(_) => true,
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
            if start + u64::from(rows) > u64::from(self.m_pad) {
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
