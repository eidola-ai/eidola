//! Qwen4-35B-A3B on a device: its kernels' parameter structs ([`abi`]), their grids and
//! device launches ([`kernels`]), the fast profile's CUTLASS choices ([`cutlass`]), the
//! device the executor runs on ([`device`], with [`host`] and [`cuda`]), the fast
//! profile's sampler ([`sampler`]), the weights in the kernels' layouts ([`weights`]) and
//! the executor ([`executor`]), with its step timers ([`host_times`]); and the chunked
//! DeltaNet forward over prompt pieces ([`gdn_chunk`]).

pub mod abi;
pub mod cuda;
pub mod cutlass;
pub mod device;
pub mod executor;
pub mod fn_probe;
pub mod gdn_chunk;
pub mod host;
pub mod host_times;
pub mod kernels;
pub mod list;
pub mod sampler;
pub mod weights;
