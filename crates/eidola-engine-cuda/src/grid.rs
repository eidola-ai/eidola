//! Grid helpers of the Qwen-family kernel wrappers (`qwen_abi.cuh`'s families and the
//! ones that share its conventions): the driver's grid limits, a refusal that names the
//! family, and the two grid forms the families take.

use crate::{CudaError, Result};

/// The driver's grid limit in x.
pub const MAX_GRID_X: u32 = 0x7fff_ffff;
/// The driver's grid limit in y.
pub const MAX_GRID_Y: u32 = 65_535;

pub fn refuse(what: &str) -> CudaError {
    CudaError::new(format!("qwen kernel: {what}"))
}

pub fn ensure(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(refuse(what)) }
}

/// `x` blocks (at least one) by a row each.
pub fn rows_grid(x: u32, rows: u32) -> Result<[u32; 3]> {
    ensure(rows <= MAX_GRID_Y, "rows past the grid's y limit")?;
    Ok([x.max(1), rows, 1])
}

/// A grid of `items` a warp each, `per` a CTA, numbered row by row over x.
pub fn items_grid(items: u64, per: u32, what: &str) -> Result<[u32; 3]> {
    let x = u32::try_from(items.div_ceil(u64::from(per)))
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse(what))?;
    Ok([x.max(1), 1, 1])
}
