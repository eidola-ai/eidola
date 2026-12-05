//! The gated DeltaNet's kernels, shared by the Qwen-family executors: their parameter
//! structs (`repr(C)` mirrors of `csrc/qwen_abi.cuh`'s `QwDnPrepParams`, `QwDnSeq`,
//! `QwDnRecParams` and `QwDnNormParams`, which are normative), each family's grid, and
//! the device's launches ([`DeltaNetKernels`]).
//!
//! - `eidola_qwen_dn_prep` (`qwen_ops_div`): the causal conv over a staged window, the
//!   key and query norms, and the decay and the write strength.
//! - `eidola_qwen_dn_rec` and `eidola_qwen_dn_rec_short` (`qwen_deltanet`): the token
//!   recurrence over each sequence's run, one per-token body in both forms, so a
//!   position's bits are the same whether it is prefilled, decoded or a draft checked
//!   ([`DN_SHORT_RUN`] picks the form).
//! - `eidola_qwen_dn_norm` (`qwen_ops_div`): the output's gated norm.
//!
//! Head counts, the value head width and the value heads per key head are runtime fields
//! of the structs; the key head width is compiled ([`KEY_DIM`]). Every struct's size,
//! alignment and field offsets are asserted at compile time against the header's.

use crate::grid::{ensure, items_grid, refuse, rows_grid};
use crate::launch::by_value;
use crate::module::{Kernel, KernelModule, bound_params};
use crate::{Gpu, Result};

macro_rules! layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {
        const _: () = {
            assert!(std::mem::size_of::<$t>() == $size);
            assert!(std::mem::align_of::<$t>() == 8);
            $(assert!(std::mem::offset_of!($t, $field) == $offset);)*
        };
    };
}

/// The DeltaNet key dimension the recurrence is compiled for.
pub const KEY_DIM: u32 = 128;
/// State writes one [`DnSeq`] carries.
pub const SEQ_WRITES: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnPrepParams {
    pub conv_in: u64,
    pub window: u64,
    pub ab: u64,
    pub conv_w: u64,
    pub exp_a_log: u64,
    pub dt_bias: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub alpha: u64,
    pub positions: u32,
    pub k_heads: u32,
    pub v_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub reserved: u32,
}
layout!(DnPrepParams, 112, { positions: 88, reserved: 108 });

/// One sequence's run through a DeltaNet layer's recurrence (`QwDnSeq`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnSeq {
    pub src: u64,
    pub live: u64,
    pub write_dst: [u64; SEQ_WRITES],
    pub first: u32,
    pub count: u32,
    pub out_from: u32,
    pub live_after: u32,
    pub write_after: [u32; SEQ_WRITES],
    pub writes: u32,
    pub reserved: u32,
}
layout!(DnSeq, 88, { first: 48, writes: 80 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DnRecParams {
    pub seqs: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub alpha: u64,
    pub out: u64,
    pub state_offset: u64,
    pub seq_count: u32,
    pub k_heads: u32,
    pub v_heads: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub reserved: u32,
}
layout!(DnRecParams, 88, { state_offset: 56, seq_count: 64 });

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DnNormParams {
    pub o: u64,
    pub z: u64,
    pub weight: u64,
    pub out: u64,
    pub rows: u32,
    pub v_heads: u32,
    pub v_dim: u32,
    pub z_stride: u32,
    pub eps: f32,
    pub reserved: u32,
}
layout!(DnNormParams, 56, { rows: 32, eps: 48 });

/// Threads of a CTA of the prep and the norm.
const BLOCK_THREADS: u32 = 128;

/// Positions a run of the recurrence's short form stages at once (`kDnChunk`): a launch
/// whose runs average at most this many takes the short form.
pub const DN_SHORT_RUN: usize = 8;

/// Value columns a block of the recurrence computes (`kDnCols`): block `x` runs sequence
/// `x / slices` over columns `DN_COLS · (x % slices) ..` of value head `y`.
const DN_COLS: u32 = 32;

/// Heads the gated norm takes a CTA, a warp each (`kDnNormItems`).
const DN_NORM_ITEMS: u32 = BLOCK_THREADS / 32;

pub fn dn_prep_grid(p: &DnPrepParams) -> Result<[u32; 3]> {
    ensure(
        [
            p.conv_in,
            p.window,
            p.ab,
            p.conv_w,
            p.exp_a_log,
            p.dt_bias,
            p.q,
            p.k,
            p.v,
            p.beta,
            p.alpha,
        ]
        .iter()
        .all(|&a| a != 0),
        "dn prep: null",
    )?;
    ensure(p.k_dim == KEY_DIM, "dn prep: key dim 128")?;
    ensure(
        p.k_heads > 0 && p.v_heads.is_multiple_of(p.k_heads) && p.v_dim > 0,
        "dn prep: heads",
    )?;
    ensure(p.reserved == 0, "dn prep: reserved")?;
    rows_grid(p.k_heads, p.positions)
}

pub fn dn_rec_grid(p: &DnRecParams) -> Result<[u32; 3]> {
    ensure(
        [p.seqs, p.q, p.k, p.v, p.beta, p.alpha, p.out]
            .iter()
            .all(|&a| a != 0),
        "dn rec: null",
    )?;
    ensure(p.k_dim == KEY_DIM, "dn rec: key dim 128")?;
    ensure(
        p.v_dim > 0 && p.v_dim <= BLOCK_THREADS,
        "dn rec: value dim at most 128",
    )?;
    ensure(
        p.k_heads > 0 && p.v_heads.is_multiple_of(p.k_heads),
        "dn rec: heads",
    )?;
    ensure(p.reserved == 0, "dn rec: reserved")?;
    ensure(p.v_heads <= crate::grid::MAX_GRID_Y, "dn rec: heads")?;
    let slices = p.v_dim.div_ceil(DN_COLS);
    let x = p
        .seq_count
        .max(1)
        .checked_mul(slices)
        .ok_or_else(|| refuse("dn rec: sequences"))?;
    Ok([x, p.v_heads, 1])
}

pub fn dn_norm_grid(p: &DnNormParams) -> Result<[u32; 3]> {
    ensure(
        p.o != 0 && p.z != 0 && p.weight != 0 && p.out != 0,
        "dn norm: null",
    )?;
    ensure(
        p.v_heads > 0 && p.v_dim > 0 && p.z_stride >= p.v_heads * p.v_dim,
        "dn norm: widths",
    )?;
    ensure(
        p.v_dim <= BLOCK_THREADS,
        "dn norm: value dim at most 128 (a thread per staged value)",
    )?;
    ensure(
        p.eps.is_finite() && p.eps > 0.0 && p.reserved == 0,
        "dn norm: epsilon",
    )?;
    items_grid(
        u64::from(p.v_heads) * u64::from(p.rows),
        DN_NORM_ITEMS,
        "dn norm: heads",
    )
}

/// The image of the recurrence's two forms.
pub const REC_IMAGE: &str = "qwen_deltanet";
/// The image of the prep and the gated norm.
pub const OPS_IMAGE: &str = "qwen_ops_div";

/// The DeltaNet's kernels on one GPU. Each launch runs its family's grid function first
/// and refuses what the kernel cannot take; a launch over no rows launches nothing.
pub struct DeltaNetKernels {
    prep: Kernel,
    rec: Kernel,
    rec_short: Kernel,
    norm: Kernel,
}

impl DeltaNetKernels {
    /// The kernels of the loaded images: `ops` is [`OPS_IMAGE`], `rec` [`REC_IMAGE`].
    pub fn bind(ops: &KernelModule, rec: &KernelModule) -> Result<DeltaNetKernels> {
        Ok(DeltaNetKernels {
            prep: bound_params::<DnPrepParams>(ops, OPS_IMAGE, "eidola_qwen_dn_prep")?,
            norm: bound_params::<DnNormParams>(ops, OPS_IMAGE, "eidola_qwen_dn_norm")?,
            rec: bound_params::<DnRecParams>(rec, REC_IMAGE, "eidola_qwen_dn_rec")?,
            rec_short: bound_params::<DnRecParams>(rec, REC_IMAGE, "eidola_qwen_dn_rec_short")?,
        })
    }

    /// # Safety
    ///
    /// Every address of `p` lies inside a live allocation of `gpu` and holds what the
    /// header documents for the counts given, until the launch has completed.
    pub unsafe fn prep(&self, gpu: &Gpu, p: &DnPrepParams) -> Result<()> {
        if p.positions == 0 {
            return Ok(());
        }
        let g = dn_prep_grid(p)?;
        // SAFETY: the caller's.
        unsafe { by_value(gpu, &self.prep, p, g) }
    }

    /// # Safety
    ///
    /// As [`Self::prep`].
    pub unsafe fn rec(&self, gpu: &Gpu, p: &DnRecParams) -> Result<()> {
        if p.seq_count == 0 {
            return Ok(());
        }
        let g = dn_rec_grid(p)?;
        // SAFETY: the caller's.
        unsafe { by_value(gpu, &self.rec, p, g) }
    }

    /// The recurrence's short form: the same bits as [`Self::rec`] over the same grid,
    /// faster when every run is a few positions (at most about [`DN_SHORT_RUN`]).
    ///
    /// # Safety
    ///
    /// As [`Self::prep`].
    pub unsafe fn rec_short(&self, gpu: &Gpu, p: &DnRecParams) -> Result<()> {
        if p.seq_count == 0 {
            return Ok(());
        }
        let g = dn_rec_grid(p)?;
        // SAFETY: the caller's.
        unsafe { by_value(gpu, &self.rec_short, p, g) }
    }

    /// # Safety
    ///
    /// As [`Self::prep`].
    pub unsafe fn norm(&self, gpu: &Gpu, p: &DnNormParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let g = dn_norm_grid(p)?;
        // SAFETY: the caller's.
        unsafe { by_value(gpu, &self.norm, p, g) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltanet_grids_hold_the_compiled_key_dim() {
        let rec = DnRecParams {
            seqs: 8,
            q: 8,
            k: 8,
            v: 8,
            beta: 8,
            alpha: 8,
            out: 8,
            seq_count: 5,
            k_heads: 16,
            v_heads: 48,
            k_dim: 128,
            v_dim: 128,
            ..DnRecParams::default()
        };
        assert_eq!(dn_rec_grid(&rec).unwrap(), [20, 48, 1]);
        assert_eq!(
            dn_rec_grid(&DnRecParams { v_dim: 64, ..rec }).unwrap(),
            [10, 48, 1]
        );
        assert_eq!(
            dn_rec_grid(&DnRecParams { v_dim: 33, ..rec }).unwrap(),
            [10, 48, 1]
        );
        assert_eq!(
            dn_rec_grid(&DnRecParams {
                seq_count: 0,
                ..rec
            })
            .unwrap(),
            [4, 48, 1]
        );
        assert!(dn_rec_grid(&DnRecParams { k_dim: 64, ..rec }).is_err());
        assert!(dn_rec_grid(&DnRecParams { v_dim: 256, ..rec }).is_err());
        assert!(dn_rec_grid(&DnRecParams { v_heads: 47, ..rec }).is_err());
        // Qwen4's shape: 16 key heads, 32 value heads, a sequence 4 slices of 32 columns.
        assert_eq!(
            dn_rec_grid(&DnRecParams {
                seq_count: 1,
                v_heads: 32,
                ..rec
            })
            .unwrap(),
            [4, 32, 1]
        );
    }

    #[test]
    fn prep_grid_takes_any_whole_head_group() {
        let p = DnPrepParams {
            conv_in: 8,
            window: 8,
            ab: 8,
            conv_w: 8,
            exp_a_log: 8,
            dt_bias: 8,
            q: 8,
            k: 8,
            v: 8,
            beta: 8,
            alpha: 8,
            positions: 7,
            k_heads: 16,
            v_heads: 48,
            k_dim: 128,
            v_dim: 128,
            reserved: 0,
        };
        assert_eq!(dn_prep_grid(&p).unwrap(), [16, 7, 1]);
        assert_eq!(
            dn_prep_grid(&DnPrepParams { v_heads: 32, ..p }).unwrap(),
            [16, 7, 1]
        );
        assert!(dn_prep_grid(&DnPrepParams { v_heads: 40, ..p }).is_err());
        assert!(dn_prep_grid(&DnPrepParams { k_dim: 64, ..p }).is_err());
        assert!(dn_prep_grid(&DnPrepParams { alpha: 0, ..p }).is_err());
    }

    #[test]
    fn gated_norm_grid_is_a_warp_a_row_and_head() {
        let dn = DnNormParams {
            o: 8,
            z: 8,
            weight: 8,
            out: 8,
            rows: 2048,
            v_heads: 48,
            v_dim: 128,
            z_stride: 6144,
            eps: 1e-6,
            reserved: 0,
        };
        // A warp a (row, head), four a CTA.
        assert_eq!(dn_norm_grid(&dn).unwrap(), [24_576, 1, 1]);
        assert_eq!(
            dn_norm_grid(&DnNormParams { rows: 1, ..dn }).unwrap(),
            [12, 1, 1]
        );
        assert_eq!(
            dn_norm_grid(&DnNormParams {
                rows: 1,
                v_heads: 6,
                z_stride: 768,
                ..dn
            })
            .unwrap(),
            [2, 1, 1]
        );
        assert!(dn_norm_grid(&DnNormParams { v_dim: 129, ..dn }).is_err());
    }
}
