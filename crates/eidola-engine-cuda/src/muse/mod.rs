//! Muse Glimmer 1.5: the serving core's executor for it ([`executor`]) on a device
//! ([`device`]: a GPU, [`cuda`], or host memory, [`host`]), a step's table ([`plan`]), the
//! weights in the kernels' layouts ([`weights`]), and its kernels' parameters ([`abi`]) and
//! launches ([`kernels`]). Its attention is [`crate::fa2::d128`], its tensor-core products
//! [`crate::cutlass::nvfp4`] and the BF16 GEMM.

pub mod abi;
pub mod cuda;
pub mod device;
pub mod executor;
pub mod host;
pub mod kernels;
pub mod plan;
pub mod weights;

pub use device::{MuseDevice, MuseKernels};
pub use executor::{MuseCudaExecutor, MuseCudaExecutorConfig};

/// Head dimension of queries, keys and values.
pub const HEAD_DIM: u32 = 128;
