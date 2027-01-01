//! Muse Glimmer 1.5's kernels on a device ([`device`]: a GPU, [`cuda`], or host memory,
//! [`host`]): their parameters ([`abi`]) and launches ([`kernels`]). Its attention is
//! [`crate::fa2::d128`], its tensor-core products [`crate::cutlass::nvfp4`] and the BF16
//! GEMM.

pub mod abi;
pub mod cuda;
pub mod device;
pub mod host;
pub mod kernels;

pub use device::{MuseDevice, MuseKernels};

/// Head dimension of queries, keys and values.
pub const HEAD_DIM: u32 = 128;
