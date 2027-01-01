//! A device the Muse Glimmer 1.5 executor runs on: memory, copies, the idle-KV cipher, the
//! host tier and graphs ([`DeviceMemory`]), the kernel families ([`MuseKernels`]) and the
//! profile they compute in.
//!
//! Two implementations: [`super::cuda::CudaDevice`] (one GPU) and
//! [`crate::qwen::host::HostDevice`] ([`super::host`]: host memory, the kernels' own bodies
//! compiled for the host).

use super::abi::Lin16Params;
use super::kernels::Launch;
use crate::Result;
use crate::cutlass::nvfp4::Nvfp4Args;
use crate::fa2::d256::Fa2Args;
use crate::memory::DeviceMemory;
use crate::profile::QwenProfile;
use crate::qwen::abi::{CopyParams, EmbedParams, KvWriteParams, NormParams, WidenParams};
use crate::qwen_sampler::SampleArgs;

/// The kernel families, one launch each. Every launch is checked first; one over no rows
/// launches nothing.
///
/// # Safety
///
/// Every method: each array the struct names is a live allocation of this device holding
/// what the kernel's header documents for the counts given, until the launch completes.
#[allow(clippy::missing_safety_doc)]
pub trait MuseKernels {
    unsafe fn embed(&self, p: &EmbedParams) -> Result<()>;
    unsafe fn norm(&self, p: &NormParams) -> Result<()>;
    unsafe fn kv_write(&self, p: &KvWriteParams) -> Result<()>;
    unsafe fn widen(&self, p: &WidenParams) -> Result<()>;
    unsafe fn copy_rows(&self, p: &CopyParams) -> Result<()>;
    unsafe fn sample(&self, a: &SampleArgs) -> Result<()>;
    /// One of the model's own kernels.
    unsafe fn own(&self, l: &Launch<'_>) -> Result<()>;
    /// An NVFP4 weight's product over FP4 inputs: in the exact profile in the reference's
    /// order, in the fast one on tensor cores.
    unsafe fn fp4(&self, a: &Nvfp4Args) -> Result<()>;
    /// A BF16 product, its sum scaled before its one rounding: as [`MuseKernels::fp4`].
    unsafe fn bf16(&self, p: &Lin16Params) -> Result<()>;
    /// An FA2 pass (the fast profile's attention); `block` for a draft block's
    /// ([`crate::fa2::d128::Fa2D128::run_block`]).
    unsafe fn fa2(&self, a: &Fa2Args, block: bool) -> Result<()>;
}

/// Memory, copies and kernels.
pub trait MuseDevice: MuseKernels + DeviceMemory {
    /// The profile this device computes in.
    fn profile(&self) -> QwenProfile;
}
