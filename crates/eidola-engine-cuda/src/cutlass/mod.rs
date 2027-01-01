//! CUTLASS GEMMs launched from Rust: the parameters of `GemmUniversal` ([`gemm`]) and of
//! its grouped form ([`grouped`]) and of its NVFP4 form ([`nvfp4`]), built host-side with the
//! tensor-map descriptors ([`tma`]) they embed.

pub mod gemm;
pub mod grouped;
pub mod nvfp4;
pub mod tma;
