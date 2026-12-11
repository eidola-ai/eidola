//! Rounding points and transcendentals of the Qwen3.8 and Qwen3.5 forward:
//! the crate's shared [`crate::rounding`], under the names this module's users
//! read them by.

pub use crate::rounding::{
    bf16_round, bf16_round_slice, det_exp, det_ln, det_sin_cos, exp32, pinned_sum, pow32,
    round_e4m3, rsqrt32, sigmoid32, silu32, softplus32,
};
