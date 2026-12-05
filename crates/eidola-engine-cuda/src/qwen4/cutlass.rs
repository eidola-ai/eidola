//! The Qwen4 fast profile's CUTLASS choices: each BF16 projection's split of K,
//! fixed by its weight's shape; the expert GEMM's groups over the experts' row
//! space; and the launch that writes those groups' arrays on the device.

use super::abi::{GROUP_GEMMS_MAX, GroupGemm, MoeGroupsParams};
use super::kernels::moe_groups_grid;
use crate::mimo::gemm::GemmKind;
use crate::mimo::gemm_grouped::Group;
use crate::{CudaError, Result};

/// The BF16 projections whose f32 parts their consumer sums in split order, by
/// weight shape `(n, k)`, and their splits: the attention and DeltaNet output
/// projections (`[2048, 4096]`), the mixer's stacked down‖inject
/// (`[260, 8192]`), and the shared expert's down (`[2048, 512]`).
const SPLITS: [((u32, u32), u32); 3] = [((2048, 4096), 4), ((260, 8192), 16), ((2048, 512), 1)];

/// The BF16 GEMM a weight of shape `(n, k)` runs on: a split product into f32
/// parts for the shapes listed above, else the BF16-output instance. The choice
/// depends on the weight alone, never on the row count.
pub fn bf16_kind(n: u32, k: u32) -> GemmKind {
    SPLITS
        .iter()
        .find(|&&(shape, _)| shape == (n, k))
        .map_or(GemmKind::Bf16Out, |&(_, s)| GemmKind::Bf16Split(s))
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
