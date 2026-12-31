//! [`CudaDevice`]: one GPU with the Qwen3.8 device it computes the shared families on and
//! Qwen4's own images of the committed manifest, in the exact or the fast profile
//! ([`open`], [`open_profile`]).

use super::abi::*;
use super::cutlass::{
    Bf16Route, ExpertGemmArgs, ExpertRoute, PermuteArgs, bf16_route, gemm_args, skinny_params,
};
use super::device::Qwen4Kernels;
use super::fn_probe::{CheckedFn, Qwen4FnProbe};
use super::gdn_chunk::{GdnChunkParams, Qwen4GdnChunk, Slice};
use super::kernels::{
    Qwen4Dn, Qwen4DnRec, Qwen4Index, Qwen4Moe, Qwen4Narrow, Qwen4Ops, Qwen4Skinny,
};
use super::list::{ListAttnArgs, ListPagesArgs, PagesAttnArgs};
use crate::cutlass::gemm::{Gemm, GemmKind};
use crate::cutlass::grouped::{GROUPED_KERNEL, GroupedArgs, GroupedGemm, workspace_bytes};
use crate::deltanet::DnRecParams;
use crate::fa2::d256::Fa2Args;
use crate::fa2::d256::HEAD_DIM;
use crate::memory::forward_memory;
use crate::module::{KernelDir, KernelModule};
use crate::permute::Permute;
use crate::qwen::QwenProfile;
use crate::qwen::abi::{
    AttnParams, CopyParams, DnPrepParams, EmbedParams, GateParams, KvWriteParams, Lin8Params,
    LinearParams, NormParams, QuantParams, RoundParams, WidenParams,
};
use crate::qwen::cuda::CudaDevice as QwenCudaDevice;
use crate::qwen::kernels::{AcceptLaunch, QwenKernels, SampleArgs};
use crate::qwen::{QwenDevice, abi as qwen_abi};
use crate::{CudaError, Gpu, Result, SideStream};

/// One GPU running the Qwen4 executor: a Qwen3.8 device in the same profile, whose memory,
/// graphs and shared kernel families it uses, and Qwen4's images.
pub struct CudaDevice {
    base: QwenCudaDevice,
    images: Images,
}

/// The Qwen4 images on a device.
struct Images {
    ops: Qwen4Ops,
    moe: Qwen4Moe,
    index: Qwen4Index,
    dn: Qwen4Dn,
    fast: Option<Fast>,
}

/// The fast profile's GEMMs: BF16 with f32 out, BF16 out, and f32 parts of a split K,
/// each also swapped and on `mma.sync` for few rows; the grouped FP8 expert GEMM, its
/// narrow form for few rows, and the placement of routed pairs; and its DeltaNet
/// recurrence, its chunked forward and the side stream the recurrence runs on beside the
/// chunked forward.
struct Fast {
    bf16: Gemm,
    bf16_out: Gemm,
    bf16_split: Gemm,
    swap: Gemm,
    swap_split: Gemm,
    skinny: Qwen4Skinny,
    grouped: GroupedGemm,
    narrow: Qwen4Narrow,
    permute: Permute,
    dn_rec: Qwen4DnRec,
    gdn_chunk: Qwen4GdnChunk,
    side: SideStream,
    _modules: Vec<KernelModule>,
}

/// Qwen4's build of the f32 BF16 GEMM ([`GemmKind::Bf16`] and its splits): the shared
/// instance, waiting on the grids before it, so that, as every CUTLASS GEMM Qwen4 runs,
/// it is a programmatic dependent launch ([`Gemm::dependent_from_module`]).
pub const BF16_IMAGE: &str = "qwen4_cutlass_bf16_gemm";

/// [`BF16_IMAGE`]'s f32 kernel without the weight prefetch ahead of its grid-dependency
/// wait (`qwen4_weight_prefetch.cuh`): no step launches it; the tests hold it equal to
/// the prefetching entry and the kernel bench times the two side by side.
pub const BF16_UNPREFETCHED_ENTRY: &str = "eidola_cutlass_bf16_gemm_f32_unprefetched";

/// Qwen4's swapped BF16 GEMMs ([`GemmKind::Bf16Swap`], [`GemmKind::Bf16SwapSplit`]),
/// a band of the fast profile's BF16 projections ([`bf16_route`]).
pub const BF16_SWAP_IMAGE: &str = "qwen4_cutlass_bf16_swap";

/// The images whose kernels Qwen4 launches as programmatic dependent launches: its own
/// and its CUTLASS GEMMs. Each waits on the grids before it (the manifest's `grid_sass`).
pub const DEPENDENT_IMAGES: [&str; 12] = [
    "qwen4_ops",
    "qwen4_moe",
    "qwen4_index",
    BF16_IMAGE,
    "cutlass_bf16_gemm_bf16out",
    "cutlass_fp8_blockwise_grouped",
    BF16_SWAP_IMAGE,
    Qwen4Skinny::IMAGE,
    Qwen4Narrow::IMAGE,
    Qwen4DnRec::IMAGE,
    Qwen4Dn::IMAGE,
    Qwen4GdnChunk::IMAGE,
];

/// GPU `ordinal` in the exact profile with the Qwen3.8 images it shares and the Qwen4
/// images, each loaded and verified.
pub fn open(ordinal: usize, dir: &KernelDir) -> Result<CudaDevice> {
    open_profile(ordinal, dir, QwenProfile::Exact)
}

/// GPU `ordinal` in `profile`, as [`open`] with, in the fast profile, the CUTLASS GEMMs
/// and FA2 the fast profile runs.
///
/// Either profile opens only after the functions its kernels compute in hardware
/// conversions or approximations have equalled their exact references on this device over
/// every input ([`Qwen4FnProbe::verify`]): `round_bf16` in both, and in the fast profile
/// the logistic functions' f32 path. Otherwise opening fails, naming the function and its
/// first differing input.
pub fn open_profile(ordinal: usize, dir: &KernelDir, profile: QwenProfile) -> Result<CudaDevice> {
    let base = QwenCudaDevice::open(ordinal, dir, profile)?;
    let gpu = base.gpu();
    let checked: &[CheckedFn] = match profile {
        QwenProfile::Exact => &CheckedFn::EXACT,
        QwenProfile::Fast => &CheckedFn::FAST,
    };
    Qwen4FnProbe::load(gpu, dir)?.verify(gpu, checked)?;
    let fast = match profile {
        QwenProfile::Exact => None,
        QwenProfile::Fast => {
            let f32_out = KernelModule::load(gpu, dir, BF16_IMAGE)?;
            let bf16_out = KernelModule::load(gpu, dir, GemmKind::Bf16Out.kernel().0)?;
            let swap = KernelModule::load(gpu, dir, BF16_SWAP_IMAGE)?;
            let grouped = KernelModule::load(gpu, dir, GROUPED_KERNEL.0)?;
            let dep = |kind: GemmKind, m: &KernelModule, image: &str| {
                Gemm::dependent_from_module(kind, m, image)
            };
            Some(Fast {
                bf16: dep(GemmKind::Bf16, &f32_out, BF16_IMAGE)?,
                bf16_out: dep(GemmKind::Bf16Out, &bf16_out, GemmKind::Bf16Out.kernel().0)?,
                bf16_split: dep(GemmKind::Bf16Split(1), &f32_out, BF16_IMAGE)?,
                swap: dep(GemmKind::Bf16Swap, &swap, BF16_SWAP_IMAGE)?,
                swap_split: dep(GemmKind::Bf16SwapSplit(1), &swap, BF16_SWAP_IMAGE)?,
                skinny: Qwen4Skinny::load(gpu, dir)?,
                grouped: GroupedGemm::from_module(&grouped)?,
                narrow: Qwen4Narrow::load(gpu, dir)?,
                permute: Permute::load(gpu, dir)?,
                dn_rec: Qwen4DnRec::load(gpu, dir)?,
                gdn_chunk: Qwen4GdnChunk::load(gpu, dir)?,
                side: SideStream::new(gpu)?,
                _modules: vec![f32_out, bf16_out, swap, grouped],
            })
        }
    };
    let images = Images {
        ops: Qwen4Ops::load(gpu, dir)?,
        moe: Qwen4Moe::load(gpu, dir)?,
        index: Qwen4Index::load(gpu, dir)?,
        dn: Qwen4Dn::load(gpu, dir)?,
        fast,
    };
    Ok(CudaDevice { base, images })
}

impl CudaDevice {
    pub fn gpu(&self) -> &Gpu {
        self.base.gpu()
    }

    /// The Qwen3.8 device underneath, for the kernels Qwen4 shares with it.
    pub fn base(&self) -> &QwenCudaDevice {
        &self.base
    }

    fn fast(&self) -> Result<&Fast> {
        self.images
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("the fast GEMMs are the fast profile's"))
    }
}

forward_memory!(CudaDevice, base);

impl QwenDevice for CudaDevice {
    fn profile(&self) -> QwenProfile {
        self.base.profile()
    }
}

/// The shared families, on the device underneath.
macro_rules! forward_qwen_kernels {
    ($($name:ident($($arg:ident: $t:ty),*);)*) => {
        impl QwenKernels for CudaDevice {
            $(unsafe fn $name(&self, $($arg: $t),*) -> Result<()> {
                // SAFETY: the caller's.
                unsafe { self.base.$name($($arg),*) }
            })*
        }
    };
}

forward_qwen_kernels! {
    embed(p: &EmbedParams);
    norm(p: &NormParams);
    quant(p: &QuantParams);
    lin8(p: &Lin8Params, parts: Option<u64>);
    lin8_parts(p: &Lin8Params, parts: u64);
    linear(p: &LinearParams, fast: Option<u64>);
    gemm_bf16(p: &LinearParams);
    gate(p: &GateParams);
    kv_write(p: &KvWriteParams);
    attention(p: &AttnParams);
    dn_prep(p: &DnPrepParams);
    dn_rec(p: &DnRecParams);
    dn_rec_short(p: &DnRecParams);
    dn_norm(p: &qwen_abi::DnNormParams);
    widen(p: &WidenParams);
    round(p: &RoundParams);
    copy_rows(p: &CopyParams);
    sample(a: &SampleArgs);
    accept(a: &AcceptLaunch);
    fa2(a: &Fa2Args);
}

impl Qwen4Kernels for CudaDevice {
    unsafe fn q4_ngram_gather(&self, p: &NgramGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.ops.ngram_gather(self.gpu(), p) }
    }
    unsafe fn q4_ngram_gate(&self, p: &NgramGateParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.ops.ngram_gate(self.gpu(), p) }
    }
    unsafe fn q4_ngram_inject(&self, p: &NgramInjectParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.ops.ngram_inject_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.ops.ngram_inject(self.gpu(), p) }
        }
    }
    unsafe fn q4_mix_in(&self, p: &MixInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.ops.mix_in(self.gpu(), p) }
    }
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.ops.mix_act_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.ops.mix_act(self.gpu(), p) }
        }
    }
    unsafe fn q4_mixer_up(&self, p: &MixerUpParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fast()?.skinny.mixer_up(self.gpu(), p) }
    }
    unsafe fn q4_mix_out(&self, p: &MixOutParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.ops.mix_out_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.ops.mix_out(self.gpu(), p) }
        }
    }
    unsafe fn q4_dn_norm(&self, p: &DnNormParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.ops.dn_norm_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.ops.dn_norm(self.gpu(), p) }
        }
    }
    unsafe fn q4_dn_widen(&self, p: &DnWidenParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.ops.dn_widen(self.gpu(), p) }
    }
    unsafe fn q4_dn_in(&self, p: &DnInParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.dn.dn_in_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.dn.dn_in(self.gpu(), p) }
        }
    }
    unsafe fn q4_dn_out(&self, p: &DnOutParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.dn.dn_out_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.dn.dn_out(self.gpu(), p) }
        }
    }
    unsafe fn q4_dn_rec(&self, p: &DnRecParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fast()?.dn_rec.rec(self.gpu(), p) }
    }
    unsafe fn q4_dn_rec_short(&self, p: &DnRecParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fast()?.dn_rec.rec_short(self.gpu(), p) }
    }
    unsafe fn q4_gdn_chunk(&self, p: &GdnChunkParams, slice: Slice) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fast()?.gdn_chunk.forward(self.gpu(), p, slice) }
    }
    unsafe fn q4_fork(&self) -> Result<()> {
        self.fast()?.side.fork(self.gpu())
    }
    unsafe fn q4_dn_rec_side(&self, p: &DnRecParams, short: bool) -> Result<()> {
        let f = self.fast()?;
        let side = f.side.gpu();
        // SAFETY: the caller's; the side stream waits for the work before the fork.
        unsafe {
            if short {
                f.dn_rec.rec_short(side, p)
            } else {
                f.dn_rec.rec(side, p)
            }
        }
    }
    unsafe fn q4_join(&self) -> Result<()> {
        self.fast()?.side.join(self.gpu())
    }
    unsafe fn q4_route(&self, p: &RouteParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.route(self.gpu(), p) }
    }
    unsafe fn q4_quant_gather(&self, p: &QuantGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.quant_gather(self.gpu(), p) }
    }
    unsafe fn q4_swiglu_quant(&self, p: &SwigluQuantParams) -> Result<()> {
        let i = &self.images;
        if i.fast.is_some() {
            // SAFETY: the caller's.
            unsafe { i.moe.swiglu_quant_fast(self.gpu(), p) }
        } else {
            // SAFETY: the caller's.
            unsafe { i.moe.swiglu_quant(self.gpu(), p) }
        }
    }
    unsafe fn q4_lin8_expert(&self, p: &Lin8ExpertParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.lin8_expert(self.gpu(), p) }
    }
    unsafe fn q4_moe_finalize(&self, p: &MoeFinalizeParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.moe_finalize(self.gpu(), p) }
    }
    unsafe fn q4_moe_groups(&self, p: &MoeGroupsParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.moe_groups(self.gpu(), p) }
    }
    unsafe fn q4_quant_gather_groups(&self, p: &GatherGroupsParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.moe.quant_gather_groups(self.gpu(), p) }
    }
    unsafe fn q4_index_raw(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.index.index_raw(self.gpu(), p) }
    }
    unsafe fn q4_index_compress(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.index.index_compress(self.gpu(), p) }
    }
    unsafe fn q4_index_score(&self, p: &IndexScoreParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.index.index_score(self.gpu(), p) }
    }
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.index.index_select(self.gpu(), p) }
    }
    unsafe fn q4_gemm_bf16(&self, p: &LinearParams, kind: GemmKind) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        // The form's arguments, checked whichever kernel runs it.
        gemm_args(p, kind)?;
        let f = self.fast()?;
        let kind = match bf16_route(kind, p.n, p.k, p.rows) {
            // SAFETY: the caller's rows, weight and outputs, dense (checked).
            Bf16Route::Skinny => {
                return unsafe { f.skinny.skinny(self.gpu(), &skinny_params(p, kind)) };
            }
            Bf16Route::Cutlass(k) => k,
        };
        let a = gemm_args(p, kind)?;
        // SAFETY: the caller's rows, weight and outputs, dense (checked).
        unsafe {
            match kind {
                GemmKind::Bf16 => f.bf16.launch(self.gpu(), &a),
                GemmKind::Bf16Out => f.bf16_out.launch(self.gpu(), &a),
                GemmKind::Bf16Split(s) => f.bf16_split.launch_splits(self.gpu(), s, &a),
                GemmKind::Bf16Swap => f.swap.launch(self.gpu(), &a),
                GemmKind::Bf16SwapSplit(s) => f.swap_split.launch_splits(self.gpu(), s, &a),
                _ => Err(CudaError::new("not a BF16 GEMM")),
            }
        }
    }
    unsafe fn q4_skinny_route(&self, p: &SkinnyRouteParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.fast()?.skinny.skinny_route(self.gpu(), p) }
    }
    unsafe fn q4_permute_gather(&self, p: &PermuteGatherParams) -> Result<()> {
        // SAFETY: the caller's placement and quantisation arrays.
        unsafe { self.images.moe.permute_gather(self.gpu(), p) }
    }
    unsafe fn q4_permute(&self, p: &PermuteArgs) -> Result<()> {
        // SAFETY: the caller's arrays for `rows · top_k` pairs.
        unsafe {
            self.fast()?.permute.launch(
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
    /// The groups' arrays written on the device from the placement's ends, then the
    /// grouped GEMM.
    unsafe fn q4_expert_gemm(&self, g: &ExpertGemmArgs) -> Result<()> {
        let f = self.fast()?;
        if let ExpertRoute::Narrow { slots } = g.route() {
            let mut p = g.narrow_params(slots, self.gpu().info().sm_count);
            let [w_map, a_map] = g.narrow_maps();
            p.w_map = w_map.encode()?;
            p.a_map = a_map.encode()?;
            // SAFETY: the caller's operands over the placement's runs, which the kernel
            // reads from `ends` and bounds by `m_pad`.
            return unsafe { f.narrow.narrow(self.gpu(), &p) };
        }
        let p = g.groups_params()?;
        let args = GroupedArgs {
            groups: g.num_experts,
            arrays: g.arrays,
            workspace: g.workspace,
        };
        // SAFETY: the caller's arrays scratch holds `num_experts` groups' arrays; the
        // groups name the caller's operands over their placed rows.
        unsafe {
            if !g.written {
                self.images.moe.moe_groups(self.gpu(), &p)?;
            }
            f.grouped.launch(self.gpu(), &args)
        }
    }
    fn q4_grouped_workspace(&self) -> usize {
        usize::try_from(workspace_bytes(self.gpu().info().sm_count)).unwrap_or(usize::MAX)
    }
    unsafe fn q4_list_pages(&self, p: &ListPagesArgs) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.images.index.list_pages(self.gpu(), &p.params()) }
    }
    unsafe fn q4_fa2(&self, a: &ListAttnArgs) -> Result<()> {
        if a.head_dim != HEAD_DIM {
            return Err(CudaError::new(format!(
                "FA2 attends at head dimension {HEAD_DIM}, not {}",
                a.head_dim
            )));
        }
        // SAFETY: the caller's.
        unsafe { self.base.fa2_list(&a.fa2, a.shared) }
    }
    /// No launch reads anything back to the host.
    fn q4_graphs(&self) -> bool {
        true
    }
    /// The exact core over every row's pages in place, as many rows a launch as the
    /// scores scratch holds.
    unsafe fn q4_attend_pages(&self, p: &PagesAttnArgs) -> Result<()> {
        let chunk = p.gather.rows.max(1);
        let x = &self.images.index;
        for first in (0..p.rows).step_by(chunk as usize) {
            // SAFETY: the caller's; each launch's scores are the scratch's first rows.
            unsafe { x.attend_pages(self.gpu(), &p.params(first, chunk.min(p.rows - first)))? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_engine_kernels::Manifest;

    /// Every image Qwen4 launches as a programmatic dependent launch waits on the grids
    /// before it, on every target.
    #[test]
    fn dependent_images_wait_on_their_grids() {
        let manifest = Manifest::embedded();
        for arch in ["sm_100a", "sm_103a", "sm_100f"] {
            for image in DEPENDENT_IMAGES {
                let cubin = manifest.cubin(image, arch).expect("cubin");
                assert!(
                    cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
                    "{image} {arch}"
                );
            }
        }
        assert_eq!(GROUPED_KERNEL.0, DEPENDENT_IMAGES[5]);
        assert_eq!(GemmKind::Bf16Out.kernel().0, DEPENDENT_IMAGES[4]);
        assert_eq!(GemmKind::Bf16Swap.kernel().0, DEPENDENT_IMAGES[6]);
        assert_eq!(GemmKind::Bf16SwapSplit(4).kernel().0, DEPENDENT_IMAGES[6]);
    }
}
