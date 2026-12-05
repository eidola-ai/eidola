//! The Qwen4 kernel families' grids and their launches on a device.
//!
//! Every family's `*_grid` function checks the struct's counts and widths against what its
//! kernel body is written for and returns the grid: a pure function of the row count and
//! the widths, tested without a device. The host check (`tests/qwen4_kernels_host.rs`)
//! runs the bodies over the same grids. A launch over no rows launches nothing.

use super::abi::*;
use crate::launch;
use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result};

fn refuse(what: &str) -> CudaError {
    CudaError::new(format!("qwen4 kernel: {what}"))
}

fn ensure(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(refuse(what)) }
}

/// The driver's grid limits in x and y.
const MAX_GRID_X: u32 = 0x7fff_ffff;
const MAX_GRID_Y: u32 = 65_535;

/// Threads of an element-wise block (`kElementThreads`), of a small block
/// (`kBlockThreads`), and of a per-stream block (`kUnitThreads`).
pub const ELEMENT_THREADS: u32 = 256;
pub const BLOCK_THREADS: u32 = 128;
pub const UNIT_THREADS: u32 = 256;
/// Heads the gated norm takes a CTA, a warp each, and the widest head it stages.
const DN_NORM_ITEMS: u32 = BLOCK_THREADS / 32;
const DN_NORM_MAX: u32 = BLOCK_THREADS;

fn rows_grid(x: u32, rows: u32) -> Result<[u32; 3]> {
    ensure(rows <= MAX_GRID_Y, "rows past the grid's y limit")?;
    Ok([x.max(1), rows, 1])
}

fn items_grid(items: u64, per: u32, what: &str) -> Result<[u32; 3]> {
    let x = u32::try_from(items.div_ceil(u64::from(per)))
        .ok()
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| refuse(what))?;
    Ok([x.max(1), 1, 1])
}

fn eps_ok(eps: f32) -> bool {
    eps.is_finite() && eps > 0.0
}

fn width(streams: u32, hidden: u32, what: &str) -> Result<u32> {
    ensure(
        (1..=STREAMS_MAX).contains(&streams) && (1..=HIDDEN_MAX).contains(&hidden),
        what,
    )?;
    Ok(streams * hidden)
}

pub fn ngram_gather_grid(p: &NgramGatherParams) -> Result<[u32; 3]> {
    ensure(
        p.tokens != 0
            && p.table != 0
            && p.multipliers != 0
            && p.sizes != 0
            && p.offsets != 0
            && p.out != 0
            && p.status != 0,
        "ngram gather: null",
    )?;
    ensure(
        p.ngram_size >= 2 && p.ngram_size <= NGRAM_MAX && p.context != 0,
        "ngram gather: order",
    )?;
    ensure(
        p.heads_per_ngram > 0 && p.head_dim > 0 && p.reserved == 0,
        "ngram gather: heads",
    )?;
    let width = (p.ngram_size - 1)
        .checked_mul(p.heads_per_ngram)
        .and_then(|h| h.checked_mul(p.head_dim))
        .ok_or_else(|| refuse("ngram gather: width"))?;
    ensure(p.out_stride >= width, "ngram gather: stride")?;
    ensure(p.scale.is_finite(), "ngram gather: scale")?;
    rows_grid(width.div_ceil(ELEMENT_THREADS), p.rows)
}

pub fn ngram_gate_grid(p: &NgramGateParams) -> Result<[u32; 3]> {
    ensure(
        p.key != 0
            && p.value != 0
            && p.h != 0
            && p.norm_key != 0
            && p.norm_query != 0
            && p.norm_conv != 0
            && p.window != 0
            && p.g != 0
            && p.conv != 0,
        "ngram gate: null",
    )?;
    let w = width(p.streams, p.hidden, "ngram gate: widths")?;
    ensure(
        p.key_stride >= w && p.h_stride >= w && p.g_stride >= w && p.value_stride >= p.hidden,
        "ngram gate: strides",
    )?;
    ensure(
        (1..=TAPS_MAX).contains(&p.taps) && p.dilation > 0,
        "ngram gate: taps",
    )?;
    ensure(eps_ok(p.eps), "ngram gate: epsilon")?;
    rows_grid(p.streams, p.rows)
}

pub fn ngram_inject_grid(p: &NgramInjectParams) -> Result<[u32; 3]> {
    ensure(
        p.conv != 0 && p.window != 0 && p.conv_w != 0 && p.g != 0 && p.h != 0,
        "ngram inject: null",
    )?;
    ensure(
        p.width > 0 && p.g_stride >= p.width && p.h_stride >= p.width,
        "ngram inject: strides",
    )?;
    ensure(
        (1..=TAPS_MAX).contains(&p.taps) && p.dilation > 0,
        "ngram inject: taps",
    )?;
    rows_grid(p.width.div_ceil(ELEMENT_THREADS), p.rows)
}

pub fn mix_in_grid(p: &MixInParams) -> Result<[u32; 3]> {
    ensure(p.h != 0, "mix in: null")?;
    let w = width(p.streams, p.hidden, "mix in: widths")?;
    ensure(p.h_stride >= w && p.reserved == 0, "mix in: strides")?;
    match p.source {
        MIX_NONE => {}
        MIX_BF16 => ensure(
            p.y != 0 && p.y_stride >= p.hidden,
            "mix in: block output rows",
        )?,
        MIX_PARTS => ensure(
            p.y_parts != 0 && p.splits > 0 && p.part_rows >= p.rows,
            "mix in: partial sums",
        )?,
        _ => return Err(refuse("mix in: source")),
    }
    if p.source != MIX_NONE {
        ensure(
            p.beta != 0 && p.beta_stride >= p.streams,
            "mix in: stream weights",
        )?;
    }
    if p.hn != 0 {
        ensure(
            p.norm != 0 && p.hn_stride >= w && eps_ok(p.eps),
            "mix in: norm",
        )?;
    } else {
        ensure(p.source != MIX_NONE, "mix in: nothing to do")?;
    }
    rows_grid(p.streams, p.rows)
}

pub fn mix_act_grid(p: &MixActParams) -> Result<[u32; 3]> {
    ensure(p.a != 0 && p.beta != 0, "mix act: null")?;
    ensure(
        (1..=STREAMS_MAX).contains(&p.streams) && p.rank > 0 && p.inject > 0,
        "mix act: widths",
    )?;
    let width = p
        .rank
        .checked_add(p.inject)
        .ok_or_else(|| refuse("mix act: width"))?;
    if p.x != 0 {
        ensure(p.x_stride >= width, "mix act: stride")?;
    } else {
        ensure(
            p.parts != 0 && p.splits > 0 && p.part_rows >= p.rows,
            "mix act: partial sums",
        )?;
    }
    ensure(
        p.a_stride >= p.rank && p.beta_stride >= p.inject && p.reserved == 0,
        "mix act: strides",
    )?;
    rows_grid(width.div_ceil(ELEMENT_THREADS), p.rows)
}

pub fn mix_out_grid(p: &MixOutParams) -> Result<[u32; 3]> {
    ensure(p.u != 0 && p.hn != 0 && p.x != 0, "mix out: null")?;
    let w = width(p.streams, p.hidden, "mix out: widths")?;
    ensure(
        p.u_stride >= w && p.hn_stride >= w && p.x_stride >= p.hidden,
        "mix out: strides",
    )?;
    rows_grid(p.hidden.div_ceil(ELEMENT_THREADS), p.rows)
}

pub fn dn_norm_grid(p: &DnNormParams) -> Result<[u32; 3]> {
    ensure(
        p.o != 0 && p.z != 0 && p.weight != 0 && p.out != 0,
        "dn norm: null",
    )?;
    ensure(
        p.v_heads > 0 && (1..=DN_NORM_MAX).contains(&p.v_dim) && p.z_stride >= p.v_heads * p.v_dim,
        "dn norm: widths",
    )?;
    ensure(eps_ok(p.eps) && p.reserved == 0, "dn norm: epsilon")?;
    items_grid(
        u64::from(p.v_heads) * u64::from(p.rows),
        DN_NORM_ITEMS,
        "dn norm: heads",
    )
}

pub fn dn_widen_grid(p: &DnWidenParams) -> Result<[u32; 3]> {
    ensure(
        p.a_log != 0 && p.dt_bias != 0 && p.exp_a_log != 0 && p.dt_bias_f32 != 0,
        "dn widen: null",
    )?;
    ensure(p.reserved == 0, "dn widen: reserved")?;
    items_grid(u64::from(p.heads), BLOCK_THREADS, "dn widen: heads")
}

/// Whether a grid launches anything: a launch over no rows is none.
fn empty(grid: [u32; 3], rows: u32) -> bool {
    rows == 0 || grid.contains(&0)
}

/// The `qwen4_ops` image on a device: the n-gram injection, the residual mixer and the
/// DeltaNet's small kernels.
pub struct Qwen4Ops {
    _module: KernelModule,
    ngram_gather: Kernel,
    ngram_gate: Kernel,
    ngram_inject: Kernel,
    mix_in: Kernel,
    mix_act: Kernel,
    mix_out: Kernel,
    dn_norm: Kernel,
    dn_widen: Kernel,
}

/// Binds `symbol` of `image`, refused unless its launch contract is a block of `threads`
/// taking a `P`.
fn bound<P>(m: &KernelModule, image: &str, symbol: &str, threads: u32) -> Result<Kernel> {
    let k = m.bound_kernel(image, symbol)?;
    if k.meta().block != [threads, 1, 1]
        || k.meta().params_bytes as usize != std::mem::size_of::<P>()
    {
        return Err(CudaError::new(format!("{symbol}: launch contract")));
    }
    Ok(k)
}

impl Qwen4Ops {
    pub const IMAGE: &'static str = "qwen4_ops";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4Ops> {
        Qwen4Ops::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4Ops> {
        let i = Self::IMAGE;
        Ok(Qwen4Ops {
            ngram_gather: bound::<NgramGatherParams>(
                &m,
                i,
                "eidola_qwen4_ngram_gather",
                ELEMENT_THREADS,
            )?,
            ngram_gate: bound::<NgramGateParams>(&m, i, "eidola_qwen4_ngram_gate", UNIT_THREADS)?,
            ngram_inject: bound::<NgramInjectParams>(
                &m,
                i,
                "eidola_qwen4_ngram_inject",
                ELEMENT_THREADS,
            )?,
            mix_in: bound::<MixInParams>(&m, i, "eidola_qwen4_mix_in", UNIT_THREADS)?,
            mix_act: bound::<MixActParams>(&m, i, "eidola_qwen4_mix_act", ELEMENT_THREADS)?,
            mix_out: bound::<MixOutParams>(&m, i, "eidola_qwen4_mix_out", ELEMENT_THREADS)?,
            dn_norm: bound::<DnNormParams>(&m, i, "eidola_qwen4_dn_norm", BLOCK_THREADS)?,
            dn_widen: bound::<DnWidenParams>(&m, i, "eidola_qwen4_dn_widen", BLOCK_THREADS)?,
            _module: m,
        })
    }
}

macro_rules! launcher {
    ($(#[$doc:meta])* $name:ident, $kernel:ident, $params:ty, $grid:ident, $rows:expr) => {
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// Every array the struct names must be a live device allocation of this context
        /// holding what `csrc/qwen4_abi.cuh` documents for the counts given, until the
        /// launch completes, and every index the struct's arrays hold must be in range.
        pub unsafe fn $name(&self, gpu: &Gpu, p: &$params) -> Result<()> {
            let grid = $grid(p)?;
            let rows: fn(&$params) -> u32 = $rows;
            if empty(grid, rows(p)) {
                return Ok(());
            }
            // SAFETY: the kernel takes `$params` by value, checked by its grid function.
            unsafe { launch!(gpu, self.$kernel, grid, *p) }
        }
    };
}

impl Qwen4Ops {
    launcher!(
        /// The hashed n-gram embedding of rows `0 .. p.rows`.
        ngram_gather, ngram_gather, NgramGatherParams, ngram_gather_grid, |p| p.rows);
    launcher!(
        /// The n-gram injection's gate: `G` and `N` of rows `0 .. p.rows`.
        ngram_gate, ngram_gate, NgramGateParams, ngram_gate_grid, |p| p.rows);
    launcher!(
        /// The n-gram injection's convolution and add, after [`Qwen4Ops::ngram_gate`].
        ngram_inject, ngram_inject, NgramInjectParams, ngram_inject_grid, |p| p.rows);
    launcher!(
        /// The residual combine and the streams' norm.
        mix_in, mix_in, MixInParams, mix_in_grid, |p| p.rows);
    launcher!(
        /// The mixer's bottleneck activations and stream weights.
        mix_act, mix_act, MixActParams, mix_act_grid, |p| p.rows);
    launcher!(
        /// The mixer's block input.
        mix_out, mix_out, MixOutParams, mix_out_grid, |p| p.rows);
    launcher!(
        /// The DeltaNet's sigmoid-gated norm.
        dn_norm, dn_norm, DnNormParams, dn_norm_grid, |p| p.rows);
    launcher!(
        /// The DeltaNet's gate parameters widened to f32.
        dn_widen, dn_widen, DnWidenParams, dn_widen_grid, |p| p.heads);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate() -> NgramGateParams {
        NgramGateParams {
            key: 1,
            value: 2,
            h: 3,
            norm_key: 4,
            norm_query: 5,
            norm_conv: 6,
            window: 7,
            g: 8,
            conv: 9,
            rows: 5,
            streams: 4,
            hidden: 2048,
            key_stride: 8192,
            value_stride: 2048,
            h_stride: 8192,
            g_stride: 8192,
            taps: 4,
            dilation: 3,
            eps: 1e-6,
        }
    }

    #[test]
    fn grids_are_functions_of_the_counts_and_widths() {
        assert_eq!(ngram_gate_grid(&gate()).unwrap(), [4, 5, 1]);
        let wide = NgramGateParams {
            hidden: HIDDEN_MAX + 1,
            ..gate()
        };
        assert!(ngram_gate_grid(&wide).is_err());
        let taps = NgramGateParams {
            taps: TAPS_MAX + 1,
            ..gate()
        };
        assert!(ngram_gate_grid(&taps).is_err());
        let mix = MixInParams {
            h: 1,
            norm: 2,
            hn: 3,
            rows: 7,
            streams: 4,
            hidden: 2048,
            h_stride: 8192,
            hn_stride: 8192,
            eps: 1e-6,
            ..MixInParams::default()
        };
        assert_eq!(mix_in_grid(&mix).unwrap(), [4, 7, 1]);
        assert!(
            mix_in_grid(&MixInParams { hn: 0, ..mix }).is_err(),
            "neither a combine nor a norm"
        );
        assert!(mix_in_grid(&MixInParams { source: 3, ..mix }).is_err());
        let norm = DnNormParams {
            o: 1,
            z: 2,
            weight: 3,
            out: 4,
            rows: 3,
            v_heads: 32,
            v_dim: 128,
            z_stride: 4096,
            eps: 1e-6,
            reserved: 0,
        };
        assert_eq!(dn_norm_grid(&norm).unwrap(), [24, 1, 1]);
        assert!(dn_norm_grid(&DnNormParams { v_dim: 129, ..norm }).is_err());
    }
}
