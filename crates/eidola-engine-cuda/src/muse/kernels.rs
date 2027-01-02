//! The launches of Muse's own kernels ([`Launch`]), each with its grid, and the images on
//! a GPU ([`MuseOps`]).
//!
//! A norm that stands alone, or only adds before it, is Qwen's kernel (`eidola_qwen_norm`:
//! the same arithmetic); the tensor-core products are [`crate::cutlass`]'s. The tests run the same launches over host memory with the kernels'
//! bodies compiled for the host (`oracle/muse_launch_host.cc`).

use std::ffi::c_void;

use super::HEAD_DIM;
use super::abi::*;
use crate::module::{Kernel, KernelDir, KernelModule};
use crate::qwen::kernels::attention_grid;
use crate::{CudaError, Gpu, Result};

/// The images, one per set of entries: those that divide, those written with fused
/// multiply-adds, and the rest.
pub const IMAGES: [(&str, &[&str]); 3] = [
    ("muse_ops", &["conv", "top", "scores", "lin4", "lin16"]),
    (
        "muse_ops_div",
        &["gate", "norms_few", "heads", "attn", "cap", "path"],
    ),
    ("muse_fused", &["quant", "norms"]),
];

/// Threads a block of every kernel here has.
const THREADS: u32 = 256;
/// Heads a block takes, a warp each.
const HEADS: u32 = THREADS / 32;
/// The most rows of the joined norms that take the form for few rows: one for each of a
/// B200's 148 processors. Up to there its larger blocks each have a processor of their own
/// and are the faster; from there on they share one, and the smaller blocks are. Both give
/// the same bits.
pub const NORMS_FEW: u32 = 148;
/// The most rows the other form takes one a block: a B200's 148 processors hold eight of
/// its blocks each (28 KB of shared memory a block, of 227). Past them, two a block.
pub const NORMS_APART: u32 = 148 * 8;
/// The driver's grid limits.
const MAX_X: u64 = 0x7fff_ffff;
const MAX_Y: u32 = 65_535;

/// One launch: a kernel and its parameters, every address one of the device that runs it.
#[derive(Clone, Copy, Debug)]
pub enum Launch<'a> {
    Quant(&'a QuantParams),
    Gate(&'a GateParams),
    Norms(&'a NormsParams),
    Heads(&'a HeadsParams),
    Attn(&'a AttnParams),
    Cap(&'a CapParams),
    Conv(&'a ConvParams),
    Top(&'a TopParams),
    Scores(&'a ScoresParams),
    Path(&'a PathParams),
    Lin4(&'a Lin4Params),
    Lin16(&'a Lin16Params),
}

fn ensure(ok: bool, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(CudaError::new(format!("muse kernel: {what}")))
    }
}

fn aligned(addresses: &[u64], to: u64) -> bool {
    addresses.iter().all(|a| *a != 0 && a.is_multiple_of(to))
}

/// Whether a quantiser's two factors are one input scale's.
fn input_scale(gain: f32, back: f32) -> bool {
    gain.is_finite() && gain > 0.0 && back == 1.0 / gain
}

/// `items` at `per` a block, numbered over the grid's x.
fn items(items: u64, per: u32) -> Result<[u32; 3]> {
    let x = items.div_ceil(per.into());
    ensure(x <= MAX_X, "items past the grid")?;
    Ok([u32::try_from(x).expect("within the grid's limit"), 1, 1])
}

/// `width` units of a row at a thread each, a row a y.
fn rows(width: u32, rows: u32) -> Result<[u32; 3]> {
    ensure(rows <= MAX_Y, "rows past the grid's y limit")?;
    Ok([width.div_ceil(THREADS), rows, 1])
}

fn ptr<T>(p: &T) -> (*const c_void, usize) {
    ((p as *const T).cast(), std::mem::size_of::<T>())
}

impl Launch<'_> {
    /// The kernel's name after `eidola_muse_`.
    pub fn name(&self) -> &'static str {
        match self {
            Launch::Quant(_) => "quant",
            Launch::Gate(_) => "gate",
            Launch::Norms(p) if p.rows <= NORMS_FEW => "norms_few",
            Launch::Norms(_) => "norms",
            Launch::Heads(_) => "heads",
            Launch::Attn(_) => "attn",
            Launch::Cap(_) => "cap",
            Launch::Conv(_) => "conv",
            Launch::Top(_) => "top",
            Launch::Scores(_) => "scores",
            Launch::Path(_) => "path",
            Launch::Lin4(_) => "lin4",
            Launch::Lin16(_) => "lin16",
        }
    }

    /// The parameter struct's address and size.
    pub fn params(&self) -> (*const c_void, usize) {
        match self {
            Launch::Quant(p) => ptr(*p),
            Launch::Gate(p) => ptr(*p),
            Launch::Norms(p) => ptr(*p),
            Launch::Heads(p) => ptr(*p),
            Launch::Attn(p) => ptr(*p),
            Launch::Cap(p) => ptr(*p),
            Launch::Conv(p) => ptr(*p),
            Launch::Top(p) => ptr(*p),
            Launch::Scores(p) => ptr(*p),
            Launch::Path(p) => ptr(*p),
            Launch::Lin4(p) => ptr(*p),
            Launch::Lin16(p) => ptr(*p),
        }
    }

    /// The grid, once the counts, strides and alignments are what the body is written
    /// for. A launch over no rows has an empty grid.
    pub fn grid(&self) -> Result<[u32; 3]> {
        match self {
            Launch::Quant(p) => {
                ensure(
                    aligned(&[p.x], 16) && p.gate.is_multiple_of(16),
                    "quant: inputs",
                )?;
                ensure(aligned(&[p.codes], 8) && p.scales != 0, "quant: outputs")?;
                ensure(p.k > 0 && p.k.is_multiple_of(64), "quant: width")?;
                ensure(
                    p.x_stride >= p.k && p.x_stride.is_multiple_of(8),
                    "quant: stride",
                )?;
                ensure(input_scale(p.gain, p.back), "quant: input scale")?;
                let blocks = u64::from(p.rows) * u64::from(p.k / BLOCK);
                // The kernel numbers its threads in 32 bits.
                ensure(blocks <= u64::from(u32::MAX - THREADS), "quant: blocks")?;
                items(blocks, THREADS)
            }
            Launch::Gate(p) => {
                ensure(aligned(&[p.a, p.g, p.out], 16), "gate: null")?;
                ensure(p.width > 0 && p.width.is_multiple_of(8), "gate: width")?;
                ensure(
                    [p.a_stride, p.g_stride, p.out_stride]
                        .iter()
                        .all(|s| *s >= p.width && s.is_multiple_of(8)),
                    "gate: stride",
                )?;
                rows(p.width / 8, p.rows)
            }
            Launch::Norms(p) => {
                ensure(
                    aligned(&[p.x, p.x_weight, p.h, p.h_weight], 16) && p.h != p.x,
                    "norms: inputs",
                )?;
                ensure(
                    p.n > 0 && p.n.is_multiple_of(64) && p.n <= NORMS_WIDTH,
                    "norms: width",
                )?;
                ensure(p.x_eps > 0.0 && p.h_eps > 0.0, "norms: epsilon")?;
                if p.codes == 0 {
                    ensure(aligned(&[p.out], 16) && p.out != p.h, "norms: output")?;
                } else {
                    ensure(aligned(&[p.codes], 8) && p.scales != 0, "norms: outputs")?;
                    ensure(input_scale(p.gain, p.back), "norms: input scale")?;
                }
                // The kernel reads the rows a block takes from the grid.
                items(p.rows.into(), if p.rows > NORMS_APART { 2 } else { 1 })
            }
            Launch::Heads(p) => {
                ensure(aligned(&[p.x, p.out], 8) && p.heads > 0, "heads: null")?;
                let width = u64::from(p.heads) * u64::from(HEAD_DIM);
                ensure(
                    [p.x_stride, p.out_stride]
                        .iter()
                        .all(|s| u64::from(*s) >= width && s.is_multiple_of(4)),
                    "heads: stride",
                )?;
                ensure(
                    (p.cos == 0 && p.sin == 0) || (aligned(&[p.cos, p.sin], 8) && p.positions != 0),
                    "heads: rotation tables",
                )?;
                ensure(
                    p.eps > 0.0 && p.scale >= 0.0 && p.scale.is_finite(),
                    "heads: epsilon or scale",
                )?;
                items(u64::from(p.rows) * u64::from(p.heads), HEADS)
            }
            Launch::Attn(p) => {
                ensure(aligned(&[p.first], 4), "attn: null")?;
                ensure(p.all.head_dim == HEAD_DIM, "attn: head dimension")?;
                if p.all.rows == 0 {
                    return Ok([0, 0, 1]);
                }
                attention_grid(&p.all)
            }
            Launch::Cap(p) => {
                ensure(aligned(&[p.logits], 16), "cap: logits")?;
                ensure(
                    p.n > 0
                        && p.n.is_multiple_of(8)
                        && p.stride >= p.n
                        && p.stride.is_multiple_of(8),
                    "cap: width",
                )?;
                ensure(p.cap > 0.0 && p.multiplier.is_finite(), "cap: scales")?;
                rows(p.n / 8, p.rows)
            }
            Launch::Conv(p) => {
                ensure(
                    aligned(&[p.x, p.coefficients, p.base, p.out], 2),
                    "conv: null",
                )?;
                ensure(p.out != p.x, "conv: in place")?;
                ensure(p.taps > 0 && p.side < 2, "conv: taps")?;
                ensure(
                    p.groups > 0 && p.width >= p.groups && p.width.is_multiple_of(p.groups),
                    "conv: groups",
                )?;
                ensure(
                    p.block > 0 && p.rows.is_multiple_of(p.block),
                    "conv: whole blocks",
                )?;
                rows(p.width, p.rows)
            }
            Launch::Top(p) => {
                ensure(aligned(&[p.logits], 16), "top: logits")?;
                ensure(p.ids != 0 && p.values != 0, "top: null")?;
                ensure(
                    p.n >= TOP && p.stride >= p.n && p.stride.is_multiple_of(8),
                    "top: width",
                )?;
                items(p.rows.into(), 1)
            }
            Launch::Scores(p) => {
                ensure(
                    aligned(&[p.ids, p.values, p.anchors, p.z, p.scores], 2)
                        && aligned(&[p.predecessor, p.successor], 2),
                    "scores: null",
                )?;
                ensure(
                    p.rank > 0 && p.block > 0 && p.rows.is_multiple_of(p.block),
                    "scores: whole blocks",
                )?;
                items(p.rows.into(), 1)
            }
            Launch::Path(p) => {
                ensure(
                    aligned(&[p.ids, p.scores, p.drafts], 4) && aligned(&[p.seqs], 8),
                    "path: null",
                )?;
                ensure(p.block > 0, "path: whole blocks")?;
                items(p.sequences.into(), THREADS)
            }
            Launch::Lin4(p) => {
                ensure(
                    aligned(&[p.x, p.x_scales, p.w, p.w_scales], 1) && aligned(&[p.out], 2),
                    "lin4: null",
                )?;
                ensure(p.n > 0 && p.k > 0 && p.k.is_multiple_of(64), "lin4: width")?;
                rows(p.n, p.rows)
            }
            Launch::Lin16(p) => {
                ensure(aligned(&[p.x, p.w, p.out], 2), "lin16: null")?;
                ensure(p.n > 0 && p.k > 0, "lin16: width")?;
                rows(p.n, p.rows)
            }
        }
    }
}

/// The kernels on one GPU.
pub struct MuseOps {
    kernels: Vec<(&'static str, Kernel)>,
}

impl MuseOps {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<MuseOps> {
        let mut kernels = Vec::new();
        for (image, names) in IMAGES {
            let module = KernelModule::load(gpu, dir, image)?;
            for name in names {
                let kernel = module.bound_kernel(image, &format!("eidola_muse_{name}"))?;
                kernels.push((*name, kernel));
            }
        }
        Ok(MuseOps { kernels })
    }

    /// Launch on the GPU's stream.
    ///
    /// # Safety
    ///
    /// Every address in the parameters lies in a live allocation of this device, holds
    /// what `muse_abi.cuh` says for the counts given, and stays allocated until the launch
    /// has completed; no output overlaps an input unless the struct allows it; every index
    /// is in range.
    pub unsafe fn launch(&self, gpu: &Gpu, l: &Launch) -> Result<()> {
        let grid = l.grid()?;
        if grid.contains(&0) {
            return Ok(());
        }
        let (_, kernel) = (self.kernels.iter())
            .find(|(name, _)| *name == l.name())
            .expect("every launch's kernel is loaded");
        let (params, bytes) = l.params();
        if kernel.meta().params_bytes as usize != bytes {
            return Err(CudaError::new(format!(
                "{}: its parameters are {} bytes in the image, {bytes} here",
                l.name(),
                kernel.meta().params_bytes
            )));
        }
        // SAFETY: the one argument is the kernel's by-value struct, its size checked; the
        // driver copies it. The addresses are the caller's.
        unsafe { kernel.launch(gpu.stream(), grid, &mut [params.cast_mut()]) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The joined norms' form and its rows a block follow the number of rows alone.
    #[test]
    fn the_joined_norms_form_follows_the_rows() {
        for (rows, name, blocks) in [
            (1, "norms_few", 1),
            (148, "norms_few", 148),
            (149, "norms", 149),
            (1184, "norms", 1184),
            (1185, "norms", 593),
        ] {
            let p = NormsParams {
                x: 64,
                x_weight: 64,
                h: 128,
                h_weight: 64,
                out: 64,
                codes: 0,
                scales: 0,
                x_eps: 1e-5,
                h_eps: 1e-5,
                gain: 1.0,
                back: 1.0,
                rows,
                n: 64,
            };
            let l = Launch::Norms(&p);
            assert_eq!(l.name(), name, "{rows}");
            assert_eq!(l.grid().expect("a launch"), [blocks, 1, 1], "{rows}");
        }
        // Every name a launch takes is one of an image's.
        for name in ["norms", "norms_few"] {
            assert!(IMAGES.iter().any(|(_, names)| names.contains(&name)));
        }
    }
}
