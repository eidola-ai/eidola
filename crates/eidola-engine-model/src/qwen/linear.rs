//! The Qwen3.8 and Qwen3.5 projections: a [`Linear`] in the checkpoint's
//! format (FP8 in Qwen3.8-27B-FP8, BF16 in Qwen3.5's checkpoints), which
//! [`linear_rows`] runs. The products themselves are the crate's shared
//! [`crate::linear`], re-exported under the names this module's users read.

use std::sync::Arc;

pub use crate::linear::{
    Bf16Matrix, Fp8Linear, Quantised, Stored, act_quant, fp8_block_dot, fp8_row_dot, lin8_rows,
    linear_bf16_dense, linear_bf16_rows, quantise_rows,
};

use super::config::WeightFormat;
use crate::error::Result;
use crate::safetensors::WeightSet;
use crate::tensor::Matrix;

/// A projection as the checkpoint stores it: `<prefix>.weight` FP8 with its
/// block scales, or BF16.
#[derive(Clone, Debug)]
pub enum Linear {
    Fp8(Fp8Linear),
    Bf16(Bf16Matrix),
}

impl Linear {
    /// `<prefix>.weight` (and, for FP8, `<prefix>.weight_scale_inv`) as
    /// `format` stores it, `[rows, cols]`.
    pub fn open(
        store: &Arc<WeightSet>,
        prefix: &str,
        rows: usize,
        cols: usize,
        format: WeightFormat,
    ) -> Result<Self> {
        Ok(match format {
            WeightFormat::Fp8Block128 => Linear::Fp8(Fp8Linear::open(store, prefix, rows, cols)?),
            WeightFormat::Bf16 => Linear::Bf16(Bf16Matrix::open(
                store,
                &format!("{prefix}.weight"),
                rows,
                cols,
            )?),
        })
    }

    pub fn rows(&self) -> usize {
        match self {
            Linear::Fp8(w) => w.rows,
            Linear::Bf16(w) => w.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Linear::Fp8(w) => w.cols,
            Linear::Bf16(w) => w.cols,
        }
    }

    /// The FP8 weight, for an executor that runs only those.
    pub fn as_fp8(&self) -> Option<&Fp8Linear> {
        match self {
            Linear::Fp8(w) => Some(w),
            Linear::Bf16(_) => None,
        }
    }
}

/// The projection `w` over every row of `x` (BF16 values), in its stored
/// format's arithmetic: [`lin8_rows`] or [`linear_bf16_rows`].
pub fn linear_rows(x: &Matrix, w: &Linear) -> Matrix {
    match w {
        Linear::Fp8(w) => lin8_rows(x, w),
        Linear::Bf16(w) => linear_bf16_rows(x, w),
    }
}
