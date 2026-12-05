//! Qwen4-35B-A3B's kernels: their parameter structs ([`abi`]), their grids and
//! device launches ([`kernels`]), and the fast profile's CUTLASS choices
//! ([`cutlass`]).

pub mod abi;
pub mod cutlass;
pub mod kernels;
