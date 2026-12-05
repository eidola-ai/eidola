//! The Qwen4 kernel families on [`CudaDevice`]: the `qwen4_ops`, `qwen4_moe` and
//! `qwen4_index` images of the committed manifest, loaded beside the Qwen3.8 images the
//! exact profile runs ([`open`]).

use super::abi::*;
use super::cutlass::{ExpertGemmArgs, PermuteArgs, counts_of_ends, gemm_args};
use super::device::Qwen4Kernels;
use super::kernels::{Qwen4Index, Qwen4Moe, Qwen4Ops};
use super::list::{ListAttnArgs, ListPagesArgs, list_pages};
use crate::fa2_d256::HEAD_DIM;
use crate::memory::DeviceMemory;
use crate::mimo::engine_ops::EngineOps;
use crate::mimo::gemm::{Gemm, GemmKind};
use crate::mimo::gemm_grouped::{
    GROUPED_KERNEL, GroupArrays, GroupedArgs, GroupedGemm, workspace_bytes,
};
use crate::module::{KernelDir, KernelModule};
use crate::qwen::QwenProfile;
use crate::qwen::abi::LinearParams;
use crate::qwen::cuda::CudaDevice;
use crate::qwen::kernels::QwenKernels;
use crate::{CudaError, Result};

/// The Qwen4 images on a device.
pub struct Images {
    ops: Qwen4Ops,
    moe: Qwen4Moe,
    index: Qwen4Index,
    fast: Option<Fast>,
}

/// The fast profile's GEMMs: BF16 with f32 out, BF16 out, and f32 parts of a split K;
/// the grouped FP8 expert GEMM and MiMo's placement of routed pairs.
struct Fast {
    bf16: Gemm,
    bf16_out: Gemm,
    bf16_split: Gemm,
    grouped: GroupedGemm,
    permute: EngineOps,
    _modules: Vec<KernelModule>,
}

/// GPU `ordinal` in the exact profile with the Qwen3.8 images it shares and the Qwen4
/// images, each loaded and verified.
pub fn open(ordinal: usize, dir: &KernelDir) -> Result<CudaDevice> {
    open_profile(ordinal, dir, QwenProfile::Exact)
}

/// GPU `ordinal` in `profile`, as [`open`] with, in the fast profile, the CUTLASS GEMMs
/// and FA2 the fast profile runs.
pub fn open_profile(ordinal: usize, dir: &KernelDir, profile: QwenProfile) -> Result<CudaDevice> {
    let mut dev = CudaDevice::open(ordinal, dir, profile)?;
    let gpu = dev.gpu();
    let fast = match profile {
        QwenProfile::Exact => None,
        QwenProfile::Fast => {
            let f32_out = KernelModule::load(gpu, dir, GemmKind::Bf16.kernel().0)?;
            let bf16_out = KernelModule::load(gpu, dir, GemmKind::Bf16Out.kernel().0)?;
            let grouped = KernelModule::load(gpu, dir, GROUPED_KERNEL.0)?;
            Some(Fast {
                bf16: Gemm::from_module(GemmKind::Bf16, &f32_out)?,
                bf16_out: Gemm::from_module(GemmKind::Bf16Out, &bf16_out)?,
                bf16_split: Gemm::from_module(GemmKind::Bf16Split(1), &f32_out)?,
                grouped: GroupedGemm::from_module(&grouped)?,
                permute: EngineOps::load(gpu, dir)?,
                _modules: vec![f32_out, bf16_out, grouped],
            })
        }
    };
    let images = Images {
        ops: Qwen4Ops::load(gpu, dir)?,
        moe: Qwen4Moe::load(gpu, dir)?,
        index: Qwen4Index::load(gpu, dir)?,
        fast,
    };
    dev.qwen4 = Some(Box::new(images));
    Ok(dev)
}

fn images(dev: &CudaDevice) -> Result<&Images> {
    dev.qwen4
        .as_deref()
        .ok_or_else(|| CudaError::new("the Qwen4 images are not loaded on this device"))
}

fn fast(dev: &CudaDevice) -> Result<&Fast> {
    images(dev)?
        .fast
        .as_ref()
        .ok_or_else(|| CudaError::new("the fast GEMMs are the fast profile's"))
}

impl Qwen4Kernels for CudaDevice {
    unsafe fn q4_ngram_gather(&self, p: &NgramGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_gather(self.gpu(), p) }
    }
    unsafe fn q4_ngram_gate(&self, p: &NgramGateParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_gate(self.gpu(), p) }
    }
    unsafe fn q4_ngram_inject(&self, p: &NgramInjectParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_inject(self.gpu(), p) }
    }
    unsafe fn q4_mix_in(&self, p: &MixInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_in(self.gpu(), p) }
    }
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_act(self.gpu(), p) }
    }
    unsafe fn q4_mix_out(&self, p: &MixOutParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_out(self.gpu(), p) }
    }
    unsafe fn q4_dn_norm(&self, p: &DnNormParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.dn_norm(self.gpu(), p) }
    }
    unsafe fn q4_dn_widen(&self, p: &DnWidenParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.dn_widen(self.gpu(), p) }
    }
    unsafe fn q4_route(&self, p: &RouteParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.route(self.gpu(), p) }
    }
    unsafe fn q4_quant_gather(&self, p: &QuantGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.quant_gather(self.gpu(), p) }
    }
    unsafe fn q4_swiglu_quant(&self, p: &SwigluQuantParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.swiglu_quant(self.gpu(), p) }
    }
    unsafe fn q4_lin8_expert(&self, p: &Lin8ExpertParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.lin8_expert(self.gpu(), p) }
    }
    unsafe fn q4_moe_finalize(&self, p: &MoeFinalizeParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.moe_finalize(self.gpu(), p) }
    }
    unsafe fn q4_index_raw(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_raw(self.gpu(), p) }
    }
    unsafe fn q4_index_compress(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_compress(self.gpu(), p) }
    }
    unsafe fn q4_index_score(&self, p: &IndexScoreParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_score(self.gpu(), p) }
    }
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_select(self.gpu(), p) }
    }
    unsafe fn q4_gemm_bf16(&self, p: &LinearParams, kind: GemmKind) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let a = gemm_args(p, kind)?;
        let f = fast(self)?;
        // SAFETY: the caller's rows, weight and outputs, dense (checked).
        unsafe {
            match kind {
                GemmKind::Bf16 => f.bf16.launch(self.gpu(), &a),
                GemmKind::Bf16Out => f.bf16_out.launch(self.gpu(), &a),
                GemmKind::Bf16Split(s) => f.bf16_split.launch_splits(self.gpu(), s, &a),
                _ => Err(CudaError::new("not a BF16 GEMM")),
            }
        }
    }
    unsafe fn q4_permute(&self, p: &PermuteArgs) -> Result<()> {
        // SAFETY: the caller's arrays for `rows · top_k` pairs.
        unsafe {
            fast(self)?.permute.moe_permute(
                self.gpu(),
                p.ends,
                p.row_of,
                p.experts,
                p.scratch,
                p.rows,
                p.top_k,
                p.m_pad,
            )
        }
    }
    /// The groups from the placement's ends, read back (the stream drained), written
    /// into the arrays on the stream, then the grouped GEMM.
    unsafe fn q4_expert_gemm(&self, g: &ExpertGemmArgs) -> Result<()> {
        let f = fast(self)?;
        let mut ends = vec![0u8; g.num_experts as usize * 4];
        // SAFETY: the placement's `num_experts` ends.
        unsafe { self.download(g.ends, &mut ends)? };
        let ends: Vec<i32> = ends
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let groups = g.gemm.groups(&counts_of_ends(&ends)?)?;
        let arrays = GroupArrays {
            groups: g.num_experts,
        };
        // SAFETY: the caller's arrays scratch holds `arrays.bytes()`; an upload is ordered
        // after every launch queued before it.
        unsafe { self.upload(g.arrays, &arrays.write(&groups)?)? };
        let args = GroupedArgs {
            groups: arrays.groups,
            arrays: g.arrays,
            workspace: g.workspace,
        };
        // SAFETY: the groups name the caller's operands over their placed rows.
        unsafe { f.grouped.launch(self.gpu(), &args) }
    }
    fn q4_grouped_workspace(&self) -> usize {
        usize::try_from(workspace_bytes(self.gpu().info().sm_count)).unwrap_or(usize::MAX)
    }
    /// The selection read back (the stream drained), the pages computed on the host and
    /// written on the stream.
    unsafe fn q4_list_pages(&self, p: &ListPagesArgs) -> Result<()> {
        let rows = p.rows as usize;
        let read = |addr: u64, n: usize| -> Result<Vec<u32>> {
            let mut b = vec![0u8; n * 4];
            // SAFETY: the caller's array of `n` words.
            unsafe { self.download(addr, &mut b)? };
            Ok(b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let signed = |v: Vec<u32>| -> Vec<i32> { v.into_iter().map(u32::cast_signed).collect() };
        let groups = signed(read(p.groups, rows * p.list_stride as usize)?);
        let counts = read(p.counts, rows)?;
        let positions = read(p.positions, rows)?;
        let tables = signed(read(p.tables, rows * p.table_stride as usize)?);
        let indptr = read(p.indptr, rows + 1)?;
        let mut indices = vec![0u32; indptr[rows] as usize];
        list_pages(
            p,
            &groups,
            &counts,
            &positions,
            &tables,
            &indptr,
            &mut indices,
        )?;
        let bytes: Vec<u8> = indices.iter().flat_map(|w| w.to_le_bytes()).collect();
        // SAFETY: the caller's indices hold `indptr[rows]` words.
        unsafe { self.upload(p.indices, &bytes) }
    }
    unsafe fn q4_fa2(&self, a: &ListAttnArgs) -> Result<()> {
        if a.head_dim != HEAD_DIM {
            return Err(CudaError::new(format!(
                "FA2 attends at head dimension {HEAD_DIM}, not {}",
                a.head_dim
            )));
        }
        // SAFETY: the caller's.
        unsafe { self.fa2(&a.fa2) }
    }
}
