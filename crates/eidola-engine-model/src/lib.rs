//! Model definitions for the engine: configuration, weight loading, and the
//! dense reference forward pass, one module per architecture.
//!
//! - [`mimo`] is MiMo-V2.6; [`deepseek`] is DeepSeek-V4.1; [`qwen`] is
//!   Qwen3.8; [`qwen4`] is Qwen4; [`muse`] is Muse Glimmer 1.5. None knows
//!   the others exist.
//! - [`qwen_vision`] is the vision encoder of [`qwen`]'s and [`qwen4`]'s
//!   checkpoints. Neither calls it.
//!
//! What they share stays at the crate root:
//!
//! - [`safetensors`] memory-maps checkpoint shards with lazy per-tensor access
//!   and optional sha256 verification.
//! - [`numeric`] decodes the scalar storage formats exactly.
//! - [`rounding`] holds the BF16 and FP8 rounding points and the deterministic
//!   transcendentals; [`linear`] the FP8 block-scaled and BF16 products;
//!   [`deltanet`] the Gated DeltaNet's per-token kernels; [`attention`] partial
//!   RoPE and the f32 attention core (Qwen3.8, Qwen3.5, Qwen4 and Muse share
//!   them).
//! - [`tensor`] is the row-major matrix and the matrix kernels.
//! - [`compare`] holds the metrics golden checks report.
//!
//! See `AGENTS.md` in this crate for what is verified against what.

pub mod attention;
pub mod compare;
pub mod deepseek;
pub mod deltanet;
mod error;
pub mod linear;
pub mod mimo;
pub mod muse;
pub mod numeric;
pub mod qwen;
pub mod qwen4;
pub mod qwen_vision;
pub mod rounding;
pub mod safetensors;
pub mod tensor;

pub use error::{Error, Result};
pub use safetensors::WeightSet;
pub use tensor::Matrix;
