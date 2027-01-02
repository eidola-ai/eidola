//! [`CudaDevice`]: one GPU and the Muse Glimmer 1.5 kernel images of the committed
//! manifest, in the exact or the fast profile.
//!
//! The fast profile's products run CUTLASS's GEMMs, each row count on the instance that
//! holds it in the fewest tiles ([`fp4_tile`], [`bf16_kind`]); a row's bits are the same in
//! every instance of a product, so the choice keeps each row's result its own
//! (`tests/muse_ops.rs`). Its attention runs [`Fa2D128`]. The exact profile runs the
//! reference's order on CUDA cores. Everything else is one kernel in both.

use super::abi::{Lin4Params, Lin16Params};
use super::device::{MuseDevice, MuseKernels};
use super::kernels::{Launch, MuseOps};
use crate::cutlass::gemm::{Gemm, GemmArgs, GemmKind};
use crate::cutlass::nvfp4::{self, Nvfp4, Nvfp4Args, Nvfp4Tile};
use crate::fa2::d128::{self, Fa2D128};
use crate::fa2::d256::Fa2Args;
use crate::launch::by_value;
use crate::memory::{GpuMemory, forward_memory};
use crate::module::{Kernel, KernelDir, KernelModule, bound_params};
use crate::profile::QwenProfile;
use crate::qwen::abi::{CopyParams, EmbedParams, KvWriteParams, NormParams, WidenParams};
use crate::qwen::kernels::{copy_grid, embed_grid, kv_write_grid, norm_grid, widen_grid};
use crate::qwen_sampler::{QwenSampler, SampleArgs};
use crate::{CudaError, Gpu, Result};

/// The FP4 product's instance for `m` rows.
pub fn fp4_tile(m: u32) -> Nvfp4Tile {
    match m {
        0..=64 => Nvfp4Tile::Swap64,
        65..=128 => Nvfp4Tile::Swap128,
        129..=256 => Nvfp4Tile::Wide,
        _ => Nvfp4Tile::Pair,
    }
}

/// The BF16 product's instance for `m` rows.
pub fn bf16_kind(m: u32) -> GemmKind {
    if m <= 16 {
        GemmKind::Bf16Swap
    } else {
        GemmKind::Bf16Out
    }
}

struct Fast {
    fp4: Nvfp4,
    bf16: Gemm,
    bf16_swap: Gemm,
    attention: Fa2D128,
}

/// One GPU running the executor.
pub struct CudaDevice {
    mem: GpuMemory,
    embed: Kernel,
    norm: Kernel,
    kv_write: Kernel,
    widen: Kernel,
    copy: Kernel,
    own: MuseOps,
    sampler: QwenSampler,
    fast: Option<Fast>,
    _modules: Vec<KernelModule>,
}

impl CudaDevice {
    /// Opens GPU `ordinal` and loads and verifies every image the profile runs.
    pub fn open(ordinal: usize, dir: &KernelDir, profile: QwenProfile) -> Result<CudaDevice> {
        let gpu = Gpu::open(ordinal)?;
        let ops = KernelModule::load(&gpu, dir, "qwen_ops")?;
        let div = KernelModule::load(&gpu, dir, "qwen_ops_div")?;
        let mem = GpuMemory::new(gpu, dir)?;
        let gpu = mem.gpu();
        let mut modules = Vec::new();
        let fast = if profile == QwenProfile::Fast {
            let mut load = |image: &str| -> Result<usize> {
                modules.push(KernelModule::load(gpu, dir, image)?);
                Ok(modules.len() - 1)
            };
            let [f, b, s, a] = [
                load(nvfp4::IMAGE)?,
                load(GemmKind::Bf16Out.kernel().0)?,
                load(GemmKind::Bf16Swap.kernel().0)?,
                load(d128::IMAGE)?,
            ];
            Some(Fast {
                fp4: Nvfp4::from_module(&modules[f])?,
                bf16: Gemm::from_module(GemmKind::Bf16Out, &modules[b])?,
                bf16_swap: Gemm::from_module(GemmKind::Bf16Swap, &modules[s])?,
                attention: Fa2D128::from_module(&modules[a])?,
            })
        } else {
            None
        };
        let own = MuseOps::load(gpu, dir)?;
        let sampler = QwenSampler::load(gpu, dir)?;
        let device = CudaDevice {
            embed: bound_params::<EmbedParams>(&ops, "qwen_ops", "eidola_qwen_embed")?,
            kv_write: bound_params::<KvWriteParams>(&ops, "qwen_ops", "eidola_qwen_kv_write")?,
            widen: bound_params::<WidenParams>(&ops, "qwen_ops", "eidola_qwen_widen")?,
            copy: bound_params::<CopyParams>(&ops, "qwen_ops", "eidola_qwen_copy_rows")?,
            norm: bound_params::<NormParams>(&div, "qwen_ops_div", "eidola_qwen_norm")?,
            mem,
            own,
            sampler,
            fast,
            _modules: {
                modules.extend([ops, div]);
                modules
            },
        };
        Ok(device)
    }

    pub fn gpu(&self) -> &Gpu {
        self.mem.gpu()
    }

    /// # Safety
    ///
    /// `p` is the kernel's parameter struct and every address in it is valid for what the
    /// kernel does with it.
    unsafe fn go<P: Copy>(&self, kernel: &Kernel, p: &P, grid: [u32; 3]) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { by_value(self.gpu(), kernel, p, grid) }
    }
}

macro_rules! families {
    ($($name:ident: $params:ty, $grid:ident;)*) => {
        $(unsafe fn $name(&self, p: &$params) -> Result<()> {
            if p.rows == 0 {
                return Ok(());
            }
            let grid = $grid(p)?;
            // SAFETY: the caller's.
            unsafe { self.go(&self.$name, p, grid) }
        })*
    };
}

impl MuseKernels for CudaDevice {
    families! {
        embed: EmbedParams, embed_grid;
        norm: NormParams, norm_grid;
        kv_write: KvWriteParams, kv_write_grid;
        widen: WidenParams, widen_grid;
    }

    unsafe fn copy_rows(&self, p: &CopyParams) -> Result<()> {
        let grid = copy_grid(p)?;
        if grid[0] == 0 {
            return Ok(());
        }
        // SAFETY: the caller's.
        unsafe { self.go(&self.copy, p, grid) }
    }

    unsafe fn sample(&self, a: &SampleArgs) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.sampler.sample(self.gpu(), a) }
    }

    unsafe fn own(&self, l: &Launch<'_>) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.own.launch(self.gpu(), l) }
    }

    unsafe fn fp4(&self, a: &Nvfp4Args) -> Result<()> {
        if a.m == 0 {
            return Ok(());
        }
        match &self.fast {
            // SAFETY: the caller's.
            Some(f) => unsafe { f.fp4.launch(self.gpu(), fp4_tile(a.m), a) },
            // SAFETY: as above.
            None => unsafe { self.own(&Launch::Lin4(&lin4(a))) },
        }
    }

    unsafe fn bf16(&self, p: &Lin16Params) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let Some(f) = &self.fast else {
            // SAFETY: the caller's.
            return unsafe { self.own(&Launch::Lin16(p)) };
        };
        let a = GemmArgs {
            m: p.rows,
            n: p.n,
            k: p.k,
            a: p.x,
            b: p.w,
            d: p.out,
            sfa: 0,
            sfb: 0,
            alpha: p.alpha,
        };
        let kind = bf16_kind(p.rows);
        kind.check(&a)?;
        let gemm = match kind {
            GemmKind::Bf16Swap => &f.bf16_swap,
            _ => &f.bf16,
        };
        // SAFETY: the caller's.
        unsafe { gemm.launch(self.gpu(), &a) }
    }

    unsafe fn fa2(&self, a: &Fa2Args, block: bool) -> Result<()> {
        let f =
            (self.fast.as_ref()).ok_or_else(|| CudaError::new("FA2 runs in the fast profile"))?;
        // SAFETY: the caller's.
        unsafe {
            if block {
                f.attention.run_block(self.gpu(), a)
            } else {
                f.attention.run(self.gpu(), a)
            }
        }
    }
}

/// The reference product of `a`'s operands.
pub(super) fn lin4(a: &Nvfp4Args) -> Lin4Params {
    Lin4Params {
        x: a.x,
        x_scales: a.x_scales,
        w: a.w,
        w_scales: a.w_scales,
        out: a.out,
        rows: a.m,
        n: a.n,
        k: a.k,
        alpha: a.alpha,
    }
}

forward_memory!(CudaDevice, mem);

impl MuseDevice for CudaDevice {
    fn profile(&self) -> QwenProfile {
        if self.fast.is_some() {
            QwenProfile::Fast
        } else {
            QwenProfile::Exact
        }
    }
}
