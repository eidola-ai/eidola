//! [`CudaDevice`]: one GPU, the Qwen3.8 kernel images of the committed manifest, in the
//! exact or the fast profile.
//!
//! Every launch runs its family's grid function first ([`super::kernels`]) and refuses
//! what its kernel cannot take; a launch over no rows launches nothing. In the fast
//! profile the FP8 linears run CUTLASS's blockwise tcgen05 GEMM
//! (`cutlass_fp8_blockwise_gemm`, the same image MiMo's executor runs: f32 scales per
//! 1×128 of the activations and 128×128 of the weights, exactly the kernels' layouts),
//! with its operands swapped up to 64 rows (`cutlass_fp8_blockwise_swap`, [`fp8_kind`]); the BF16 linears
//! (the head, the drafter's input projection) CUTLASS's BF16 GEMM into an f32 scratch the
//! caller names, rounded to BF16 by `eidola_qwen_round`, and the DeltaNet's stacked `a`
//! and `b` projections (`gemm_bf16`) our small-N kernel (`qwen_fast.cu`, tiled from
//! [`SMALL_TILED_ROWS`] rows); the gates are
//! computed in f32 there too (`eidola_qwen_fast_gate`); and
//! attention runs FA2 at head dimension 256 ([`crate::fa2::d256`]). Both profiles load
//! the DeltaNet's kernels ([`crate::deltanet`]) and Qwen's sampler (`qwen_sampling`,
//! [`crate::qwen_sampler`]); the grouped row copy is `qwen_ops`'s. Memory, the cipher and
//! graphs are the GPU's ([`GpuMemory`]), graphs captured on its one stream.

use super::abi::*;
use super::device::QwenDevice;
use super::kernels::*;
use crate::cutlass::gemm::{Gemm, GemmArgs, GemmKind, SplitTile, SwapTile};
use crate::deltanet::DeltaNetKernels;
use crate::fa2::d256::{Fa2Args, Fa2D256};
use crate::launch::by_value;
use crate::memory::{GpuMemory, forward_memory};
use crate::module::{Kernel, KernelDir, KernelModule, bound_params};
use crate::profile::QwenProfile;
use crate::qwen_sampler::QwenSampler;
use crate::{CudaError, Gpu, Result};

/// The Qwen3.8 kernel images.
pub const IMAGES: [&str; 3] = ["qwen_ops", "qwen_ops_div", "qwen_deltanet"];

/// The fast profile's own kernels (`qwen_fast.cu`).
pub const FAST_IMAGE: &str = "qwen_fast";

struct Kernels {
    embed: Kernel,
    norm: Kernel,
    norm_fused: Kernel,
    quant: Kernel,
    lin8: Kernel,
    linear: Kernel,
    gate: Kernel,
    kv_write: Kernel,
    attn: Kernel,
    widen: Kernel,
    round: Kernel,
    copy: Kernel,
}

/// The fast profile's FP8 GEMM for `m` activation rows (the padded count the
/// scales are laid out for) of a weight `[n, k]`: CUTLASS's blockwise kernel
/// swapped, with the smallest activation tile that holds them, up to 64 rows;
/// the unswapped kernel above. A shape [`fp8_splits`] splits runs the split
/// form of the same instance at every row count (`cutlass_fp8_blockwise_split`,
/// its partials then added in order). A row's bits are the same in every
/// instance of its shape's form (`tests/qwen_ops.rs`, `fast_fp8_configs_agree`
/// and `fast_fp8_split_forms`), so the choice by row count keeps every row's
/// result its own.
pub fn fp8_kind(m: u32, n: u32, k: u32) -> GemmKind {
    let tile = match m {
        0..=16 => Some(SwapTile::T16),
        17..=32 => Some(SwapTile::T32),
        33..=64 => Some(SwapTile::T64),
        _ => None,
    };
    match (fp8_splits(n, k), tile) {
        (1, Some(t)) => GemmKind::Fp8Swap(t),
        (1, None) => GemmKind::Fp8Blockwise,
        (s, Some(t)) => GemmKind::Fp8Split(SplitTile::Swap(t), s),
        (s, None) => GemmKind::Fp8Split(SplitTile::Wide, s),
    }
}

/// Every FP8 GEMM [`fp8_kind`] can choose for a shape that does not split.
pub const FP8_KINDS: [GemmKind; 4] = [
    GemmKind::Fp8Swap(SwapTile::T16),
    GemmKind::Fp8Swap(SwapTile::T32),
    GemmKind::Fp8Swap(SwapTile::T64),
    GemmKind::Fp8Blockwise,
];

/// The fast profile's GEMMs and attention.
struct Fast {
    fp8: Gemm,
    fp8_swap: [Gemm; 3],
    /// [`SplitTile::ALL`]'s instances, each launched at any split.
    fp8_split: [Gemm; 4],
    split_sum: Kernel,
    bf16: Gemm,
    small: Kernel,
    small_tiled: Kernel,
    gate: Kernel,
    attention: Fa2D256,
    _modules: Vec<KernelModule>,
}

/// One GPU running the Qwen3.8 executor.
pub struct CudaDevice {
    mem: GpuMemory,
    profile: QwenProfile,
    k: Kernels,
    deltanet: DeltaNetKernels,
    fast: Option<Fast>,
    sampler: QwenSampler,
    _modules: Vec<KernelModule>,
    /// The Qwen4 images, when [`crate::qwen4::cuda::open`] loaded them.
    pub(crate) qwen4: Option<Box<crate::qwen4::cuda::Images>>,
}

impl CudaDevice {
    /// Opens GPU `ordinal` and loads and verifies every image the profile runs.
    pub fn open(ordinal: usize, dir: &KernelDir, profile: QwenProfile) -> Result<CudaDevice> {
        let gpu = Gpu::open(ordinal)?;
        let ops = KernelModule::load(&gpu, dir, "qwen_ops")?;
        let div = KernelModule::load(&gpu, dir, "qwen_ops_div")?;
        let dn = KernelModule::load(&gpu, dir, "qwen_deltanet")?;
        let k = Kernels {
            embed: bound_params::<EmbedParams>(&ops, "qwen_ops", "eidola_qwen_embed")?,
            lin8: bound_params::<Lin8Params>(&ops, "qwen_ops", "eidola_qwen_lin8")?,
            linear: bound_params::<LinearParams>(&ops, "qwen_ops", "eidola_qwen_linear")?,
            kv_write: bound_params::<KvWriteParams>(&ops, "qwen_ops", "eidola_qwen_kv_write")?,
            widen: bound_params::<WidenParams>(&ops, "qwen_ops", "eidola_qwen_widen")?,
            round: bound_params::<RoundParams>(&ops, "qwen_ops", "eidola_qwen_round")?,
            copy: bound_params::<CopyParams>(&ops, "qwen_ops", "eidola_qwen_copy_rows")?,
            norm: bound_params::<NormParams>(&div, "qwen_ops_div", "eidola_qwen_norm")?,
            norm_fused: bound_params::<NormParams>(&div, "qwen_ops_div", "eidola_qwen_norm_fused")?,
            quant: bound_params::<QuantParams>(&div, "qwen_ops_div", "eidola_qwen_quant")?,
            gate: bound_params::<GateParams>(&div, "qwen_ops_div", "eidola_qwen_gate")?,
            attn: bound_params::<AttnParams>(&div, "qwen_ops_div", "eidola_qwen_attn")?,
        };
        let deltanet = DeltaNetKernels::bind(&div, &dn)?;
        let mem = GpuMemory::new(gpu, dir)?;
        let gpu = mem.gpu();
        let fast = match profile {
            QwenProfile::Exact => None,
            QwenProfile::Fast => {
                let f = KernelModule::load(gpu, dir, GemmKind::Fp8Blockwise.kernel().0)?;
                let sw = KernelModule::load(gpu, dir, GemmKind::Fp8Swap(SwapTile::T16).kernel().0)?;
                let b = KernelModule::load(gpu, dir, GemmKind::Bf16.kernel().0)?;
                let q = KernelModule::load(gpu, dir, FAST_IMAGE)?;
                let a = KernelModule::load(gpu, dir, crate::fa2::d256::IMAGE)?;
                let sp = KernelModule::load(
                    gpu,
                    dir,
                    GemmKind::Fp8Split(SplitTile::Wide, 2).kernel().0,
                )?;
                let swap = |t| Gemm::from_module(GemmKind::Fp8Swap(t), &sw);
                let split = |t| Gemm::from_module(GemmKind::Fp8Split(t, 2), &sp);
                Some(Fast {
                    fp8: Gemm::from_module(GemmKind::Fp8Blockwise, &f)?,
                    fp8_swap: [
                        swap(SwapTile::T16)?,
                        swap(SwapTile::T32)?,
                        swap(SwapTile::T64)?,
                    ],
                    fp8_split: [
                        split(SplitTile::Swap(SwapTile::T16))?,
                        split(SplitTile::Swap(SwapTile::T32))?,
                        split(SplitTile::Swap(SwapTile::T64))?,
                        split(SplitTile::Wide)?,
                    ],
                    split_sum: bound_params::<SplitSumParams>(
                        &q,
                        FAST_IMAGE,
                        "eidola_qwen_fast_split_sum",
                    )?,
                    bf16: Gemm::from_module(GemmKind::Bf16, &b)?,
                    small: bound_params::<LinearParams>(
                        &q,
                        FAST_IMAGE,
                        "eidola_qwen_fast_gemm_bf16",
                    )?,
                    small_tiled: bound_params::<LinearParams>(
                        &q,
                        FAST_IMAGE,
                        "eidola_qwen_fast_gemm_bf16_tiled",
                    )?,
                    gate: bound_params::<GateParams>(&q, FAST_IMAGE, "eidola_qwen_fast_gate")?,
                    attention: Fa2D256::from_module(a)?,
                    _modules: vec![f, sw, sp, b, q],
                })
            }
        };
        let sampler = QwenSampler::load(gpu, dir)?;
        Ok(CudaDevice {
            mem,
            profile,
            k,
            deltanet,
            fast,
            sampler,
            _modules: vec![ops, div, dn],
            qwen4: None,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        self.mem.gpu()
    }

    /// The CUTLASS BF16 GEMM of `p`'s rows and weight into `d` (`rows · n` f32), checked.
    fn bf16_args(p: &LinearParams, d: u64) -> Result<GemmArgs> {
        if p.x_stride != p.k {
            return Err(CudaError::new("the fast BF16 linear reads dense rows"));
        }
        let a = GemmArgs {
            m: p.rows,
            n: p.n,
            k: p.k,
            a: p.x,
            b: p.w,
            d,
            sfa: 0,
            sfb: 0,
            alpha: 1.0,
        };
        GemmKind::Bf16.check(&a)?;
        Ok(a)
    }

    /// The fast FP8 linear of `p` on the GEMM of `kind` (one of [`FP8_KINDS`], or a split
    /// kind at any split of `p.k`), whatever [`fp8_kind`] would choose: for the tests that
    /// hold every kind to the others, and the bench. A split kind writes its partial sums
    /// to `parts` (`splits · m_pad · n` f32) and adds them into `p.out`.
    ///
    /// # Safety
    ///
    /// As [`QwenKernels::lin8`].
    pub unsafe fn lin8_on(&self, p: &Lin8Params, kind: GemmKind, parts: Option<u64>) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        lin8_grid(p)?;
        if p.out_stride != p.n {
            return Err(CudaError::new("the fast FP8 linear writes dense rows"));
        }
        if let GemmKind::Fp8Split(tile, splits) = kind {
            let parts = parts.ok_or_else(|| {
                CudaError::new("a split FP8 GEMM needs the partial sums' scratch")
            })?;
            let s = SplitSumParams {
                parts,
                out: p.out,
                rows: p.rows,
                n: p.n,
                splits,
                part_rows: p.m_pad,
                out_stride: p.out_stride,
                reserved: 0,
            };
            let g = split_sum_grid(&s)?;
            // SAFETY: the caller's operands; `parts` holds every split's `m_pad · n` sums,
            // which the sum then reads for the `rows` real rows.
            return unsafe {
                self.fp8_split_parts(p, tile, splits, parts)?;
                self.split_sum(&s, g)
            };
        }
        let f = self.fast()?;
        let gemm = match kind {
            GemmKind::Fp8Blockwise => &f.fp8,
            GemmKind::Fp8Swap(SwapTile::T16) => &f.fp8_swap[0],
            GemmKind::Fp8Swap(SwapTile::T32) => &f.fp8_swap[1],
            GemmKind::Fp8Swap(SwapTile::T64) => &f.fp8_swap[2],
            GemmKind::Bf16
            | GemmKind::Bf16Out
            | GemmKind::Bf16Split(_)
            | GemmKind::Bf16Swap
            | GemmKind::Bf16SwapSplit(_)
            | GemmKind::Fp8Split(..) => {
                return Err(CudaError::new("not an unsplit FP8 GEMM"));
            }
        };
        let a = Self::fp8_args(p, p.out);
        kind.check(&a)?;
        // SAFETY: `m_pad` rows of codes and scales, the weight and `m_pad · n` outputs
        // (the padding rows' outputs are written and never read).
        unsafe { gemm.launch(self.gpu(), &a) }
    }

    /// The split FP8 GEMM of `p` alone on the instance of `tile` at `splits` ranges of K:
    /// every range's f32 sums into `parts` (`[splits][m_pad][n]`), unadded. The tests
    /// read the ranges' sums; [`Self::lin8_on`] adds them.
    ///
    /// # Safety
    ///
    /// As [`QwenKernels::lin8`], `parts` holding `splits · m_pad · n` f32.
    pub unsafe fn fp8_split_parts(
        &self,
        p: &Lin8Params,
        tile: SplitTile,
        splits: u32,
        parts: u64,
    ) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        lin8_grid(p)?;
        let f = self.fast()?;
        let gemm = match tile {
            SplitTile::Swap(SwapTile::T16) => &f.fp8_split[0],
            SplitTile::Swap(SwapTile::T32) => &f.fp8_split[1],
            SplitTile::Swap(SwapTile::T64) => &f.fp8_split[2],
            SplitTile::Wide => &f.fp8_split[3],
        };
        let a = Self::fp8_args(p, parts);
        GemmKind::Fp8Split(tile, splits).check(&a)?;
        // SAFETY: `m_pad` rows of codes and scales, the weight, and `splits` arrays of
        // `m_pad · n` f32 at `parts`.
        unsafe { gemm.launch_splits(self.gpu(), splits, &a) }
    }

    /// The split FP8 GEMM's sum alone (`eidola_qwen_fast_split_sum`).
    ///
    /// # Safety
    ///
    /// `p.parts` holds `splits · part_rows · n` f32; `p.out` the `rows` output rows.
    pub unsafe fn split_sum(&self, p: &SplitSumParams, grid: [u32; 3]) -> Result<()> {
        let f = self.fast()?;
        // SAFETY: the caller's.
        unsafe { self.go(&f.split_sum, p, grid) }
    }

    /// A Qwen4 list pass: [`Fa2D256::run_shared`] when `shared`, else [`Fa2D256::run`].
    ///
    /// # Safety
    ///
    /// The plan, pool and buffers [`Fa2D256::run`] requires.
    pub(crate) unsafe fn fa2_list(&self, a: &Fa2Args, shared: bool) -> Result<()> {
        let f = self
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("FA2 runs in the fast profile"))?;
        // SAFETY: the caller's plan, pool and buffers.
        unsafe {
            if shared {
                f.attention.run_shared(self.gpu(), a)
            } else {
                f.attention.run(self.gpu(), a)
            }
        }
    }

    fn fast(&self) -> Result<&Fast> {
        self.fast
            .as_ref()
            .ok_or_else(|| CudaError::new("the FP8 GEMMs run in the fast profile"))
    }

    /// The CUTLASS arguments of the fast FP8 linear `p`, its output at `d`.
    fn fp8_args(p: &Lin8Params, d: u64) -> GemmArgs {
        GemmArgs {
            m: p.m_pad,
            n: p.n,
            k: p.k,
            a: p.a,
            b: p.w,
            d,
            sfa: p.a_scales,
            sfb: p.w_scales,
            alpha: 1.0,
        }
    }

    /// The exact gates of `p` (`eidola_qwen_gate`) whatever the profile: the test that
    /// measures the fast gates' distance from them, and the bench.
    ///
    /// # Safety
    ///
    /// As [`QwenKernels::gate`].
    pub unsafe fn gate_exact(&self, p: &GateParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = gate_grid(p)?;
        // SAFETY: the caller's.
        unsafe { self.go(&self.k.gate, p, g) }
    }

    /// The fast BF16 GEMM of `p` on CUTLASS's tensor-core kernel rather than the small-N
    /// kernel [`QwenKernels::gemm_bf16`] runs: the bench's comparison.
    ///
    /// # Safety
    ///
    /// As [`QwenKernels::gemm_bf16`].
    pub unsafe fn gemm_bf16_cutlass(&self, p: &LinearParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        linear_grid(p)?;
        let f = self
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("the BF16 GEMM runs in the fast profile"))?;
        if p.out_stride != p.n || p.out_f32 != 1 {
            return Err(CudaError::new("the fast BF16 GEMM writes dense f32 rows"));
        }
        let a = Self::bf16_args(p, p.out)?;
        // SAFETY: the caller's.
        unsafe { f.bf16.launch(self.gpu(), &a) }
    }

    /// The small-N BF16 GEMM of `p` in the form named (`tiled`: eight rows by four outputs
    /// a warp; else four rows by one output), whatever its row count: the tests' and the
    /// bench's. Both forms give every row the same bits.
    ///
    /// # Safety
    ///
    /// As [`QwenKernels::gemm_bf16`].
    pub unsafe fn gemm_bf16_form(&self, p: &LinearParams, tiled: bool) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        linear_grid(p)?;
        let f = self
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("the BF16 GEMM runs in the fast profile"))?;
        if p.out_stride != p.n || p.out_f32 != 1 {
            return Err(CudaError::new("the fast BF16 GEMM writes dense f32 rows"));
        }
        // SAFETY: the caller's.
        unsafe { self.small_gemm(f, p, tiled) }
    }

    unsafe fn small_gemm(&self, f: &Fast, p: &LinearParams, tiled: bool) -> Result<()> {
        if tiled {
            let g = small_gemm_tiled_grid(p)?;
            // SAFETY: the caller's.
            unsafe { self.go(&f.small_tiled, p, g) }
        } else {
            let g = small_gemm_grid(p)?;
            // SAFETY: the caller's.
            unsafe { self.go(&f.small, p, g) }
        }
    }

    /// Launches `kernel` with `p` by value over `grid`.
    ///
    /// # Safety
    ///
    /// `p` is the kernel's parameter struct and every address in it is valid for what the
    /// kernel does with it.
    unsafe fn go<P: Copy>(&self, kernel: &Kernel, p: &P, grid: [u32; 3]) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { by_value(self.gpu(), kernel, p, grid) }
    }
}

impl QwenKernels for CudaDevice {
    unsafe fn embed(&self, p: &EmbedParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = embed_grid(p)?;
        unsafe { self.go(&self.k.embed, p, g) }
    }
    unsafe fn norm(&self, p: &NormParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = norm_grid(p)?;
        let k = if norm_is_fused(p) {
            &self.k.norm_fused
        } else {
            &self.k.norm
        };
        unsafe { self.go(k, p, g) }
    }
    unsafe fn quant(&self, p: &QuantParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = quant_grid(p)?;
        unsafe { self.go(&self.k.quant, p, g) }
    }
    unsafe fn lin8(&self, p: &Lin8Params, parts: Option<u64>) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = lin8_grid(p)?;
        match &self.fast {
            None => unsafe { self.go(&self.k.lin8, p, g) },
            // SAFETY: the caller's.
            Some(_) => unsafe { self.lin8_on(p, fp8_kind(p.m_pad, p.n, p.k), parts) },
        }
    }
    unsafe fn lin8_parts(&self, p: &Lin8Params, parts: u64) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let GemmKind::Fp8Split(tile, splits) = fp8_kind(p.m_pad, p.n, p.k) else {
            return Err(CudaError::new(
                "an FP8 linear that does not split has no partials",
            ));
        };
        // SAFETY: the caller's.
        unsafe { self.fp8_split_parts(p, tile, splits, parts) }
    }
    unsafe fn linear(&self, p: &LinearParams, fast: Option<u64>) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = linear_grid(p)?;
        match (&self.fast, fast) {
            (Some(f), Some(tmp)) => {
                let a = Self::bf16_args(p, tmp)?;
                let r = RoundParams {
                    x: tmp,
                    out: p.out,
                    rows: p.rows,
                    width: p.n,
                    x_stride: p.n,
                    out_stride: p.out_stride,
                    out_f32: p.out_f32,
                    reserved: 0,
                };
                let rg = round_grid(&r)?;
                // SAFETY: `rows` input rows, the weight, the caller's f32 scratch of
                // `rows · n` values.
                unsafe {
                    f.bf16.launch(self.gpu(), &a)?;
                    self.go(&self.k.round, &r, rg)
                }
            }
            _ => unsafe { self.go(&self.k.linear, p, g) },
        }
    }
    unsafe fn gemm_bf16(&self, p: &LinearParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        linear_grid(p)?;
        let f = self
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("the BF16 GEMM runs in the fast profile"))?;
        if p.out_stride != p.n || p.out_f32 != 1 {
            return Err(CudaError::new("the fast BF16 GEMM writes dense f32 rows"));
        }
        // SAFETY: `rows` input rows, the weight, `rows · n` f32 outputs: the caller's.
        unsafe { self.small_gemm(f, p, p.rows >= SMALL_TILED_ROWS) }
    }
    unsafe fn gate(&self, p: &GateParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = gate_grid(p)?;
        match &self.fast {
            None => unsafe { self.go(&self.k.gate, p, g) },
            Some(f) => {
                let g = fast_gate_grid(p)?;
                // SAFETY: the caller's rows, checked by the grid functions.
                unsafe { self.go(&f.gate, p, g) }
            }
        }
    }
    unsafe fn kv_write(&self, p: &KvWriteParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = kv_write_grid(p)?;
        unsafe { self.go(&self.k.kv_write, p, g) }
    }
    unsafe fn attention(&self, p: &AttnParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = attention_grid(p)?;
        unsafe { self.go(&self.k.attn, p, g) }
    }
    unsafe fn dn_prep(&self, p: &DnPrepParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.deltanet.prep(self.gpu(), p) }
    }
    unsafe fn dn_rec(&self, p: &DnRecParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.deltanet.rec(self.gpu(), p) }
    }
    unsafe fn dn_rec_short(&self, p: &DnRecParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.deltanet.rec_short(self.gpu(), p) }
    }
    unsafe fn dn_norm(&self, p: &DnNormParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.deltanet.norm(self.gpu(), p) }
    }
    unsafe fn widen(&self, p: &WidenParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = widen_grid(p)?;
        unsafe { self.go(&self.k.widen, p, g) }
    }
    unsafe fn round(&self, p: &RoundParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = round_grid(p)?;
        unsafe { self.go(&self.k.round, p, g) }
    }
    unsafe fn copy_rows(&self, p: &CopyParams) -> Result<()> {
        let g = copy_grid(p)?;
        if g[0] == 0 {
            return Ok(());
        }
        // SAFETY: the caller's buffers and item arrays.
        unsafe { self.go(&self.k.copy, p, g) }
    }
    unsafe fn sample(&self, a: &SampleArgs) -> Result<()> {
        // SAFETY: the caller's rows and buffers.
        unsafe { self.sampler.sample(self.gpu(), a) }
    }
    unsafe fn accept(&self, a: &AcceptLaunch) -> Result<()> {
        // SAFETY: the caller's rows and buffers.
        unsafe { self.sampler.accept(self.gpu(), a) }
    }
    unsafe fn fa2(&self, a: &Fa2Args) -> Result<()> {
        let f = self
            .fast
            .as_ref()
            .ok_or_else(|| CudaError::new("FA2 runs in the fast profile"))?;
        // SAFETY: the caller's plan, pool and buffers.
        unsafe { f.attention.run(self.gpu(), a) }
    }
}

forward_memory!(CudaDevice, mem);

impl QwenDevice for CudaDevice {
    fn profile(&self) -> QwenProfile {
        self.profile
    }
}
