//! A device the Qwen3.8 executor runs on: memory, copies, the idle-KV cipher, the host
//! tier and graphs ([`DeviceMemory`]), the kernel families ([`QwenKernels`]) and the
//! profile they compute in.
//!
//! Two implementations: [`super::cuda::CudaDevice`] (one GPU, the kernel images of the
//! committed manifest) and [`super::host::HostDevice`] (host memory, each launch run by a
//! host function: the kernels' own bodies compiled for the host, in the tests).

use super::kernels::QwenKernels;
use crate::memory::DeviceMemory;
use crate::profile::QwenProfile;

/// Memory, copies and kernels.
pub trait QwenDevice: QwenKernels + DeviceMemory {
    /// The profile this device computes in.
    fn profile(&self) -> QwenProfile;
}
