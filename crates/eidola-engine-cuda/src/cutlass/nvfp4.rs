//! The NVFP4 GEMM's launch parameters and operand storage (`cutlass_nvfp4_gemm`).
//!
//! `D (bf16) = bf16(alpha · Σ_b (sx[m, b] · sw[n, b]) · Σ_{k in b} X[m, k] · W[n, k])` over
//! blocks `b` of 16 consecutive K: E2M1 codes two a byte with the low nibble first, one
//! unsigned E4M3 scale a row and block. CUTLASS's `Params` here are 3,072 bytes: beside the
//! operands' descriptors they hold one for each operand's scales, which the kernel loads
//! through TMA from an interleaved layout ([`pack_scales`]).
//!
//! The bytes are built as [`super::gemm`]'s are, and `tests/muse_cutlass.rs` holds them, and
//! the storage, to CUTLASS's own host path (the oracle in `oracle/cutlass_params.cu`).

use std::ffi::c_void;

use crate::cutlass::tma::{TmaL2, TmaSpec, TmaSwizzle, TmaType};
use crate::module::{Kernel, KernelModule};
use crate::{CudaError, Gpu, Result, narrow};

/// `sizeof(GemmKernel::Params)`.
pub const PARAMS_BYTES: usize = 3072;

/// The manifest image.
pub const IMAGE: &str = "cutlass_nvfp4_gemm";

/// Columns a scale covers.
pub const BLOCK: u32 = 16;
/// Columns the instruction takes at a time: K is a multiple.
pub const STEP: u32 = 64;
/// Rows a chunk of stored scales covers, and its bytes.
const CHUNK_ROWS: u32 = 128;
const CHUNK_BYTES: u32 = 512;

/// The instance: which operand is CUTLASS's A, and its tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4Tile {
    /// CUTLASS's A is the weight, 128 rows a tile, its B 64 activation rows; its output is
    /// column-major `[N, M]`, the same bytes as `[M, N]` row-major.
    Swap64,
    /// The same at 128 activation rows a tile.
    Swap128,
    /// CUTLASS's A is the activations, 128 rows a tile, its B 256 weight rows.
    Wide,
    /// 256 activation rows by 256 weight rows, a tile over two SMs (a cluster of two).
    Pair,
}

/// One product: `m` activation rows, the weight `[n, k]`, and device addresses. Codes are
/// packed rows of `k / 2` bytes; scales are [`pack_scales`]'s layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nvfp4Args {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub x: u64,
    pub x_scales: u64,
    pub w: u64,
    pub w_scales: u64,
    /// BF16 `[m, n]`, row-major.
    pub out: u64,
    pub alpha: f32,
}

// Field offsets inside Params.
const OFF_PROBLEM: usize = 4;
const OFF_TMA_A: usize = 128;
const OFF_TMA_B: usize = 384;
const OFF_TMA_SFA: usize = 640;
const OFF_TMA_SFB: usize = 896;
/// The fallback descriptors follow in the same order.
const OFF_FALLBACK: usize = 1024;
const OFF_LAYOUT_SFA: usize = 2176;
const OFF_LAYOUT_SFB: usize = 2196;
const OFF_ALPHA: usize = 2336;
const OFF_TMA_D: usize = 2688;
const OFF_SCHEDULER: usize = 2944;
const OFF_HW_INFO: usize = 3000;

/// The chunks of stored scales along the rows and along K.
fn chunks(rows: u32, k: u32) -> (u32, u32) {
    (rows.div_ceil(CHUNK_ROWS), k.div_ceil(STEP))
}

/// Bytes of the stored scales of `rows` rows of `k` columns.
pub fn scale_bytes(rows: u32, k: u32) -> usize {
    let (r, c) = chunks(rows, k);
    r as usize * c as usize * CHUNK_BYTES as usize
}

/// Where the scale of block `block` of row `row` is stored, for `k` columns.
pub fn scale_offset(row: u32, block: u32, k: u32) -> usize {
    let (row, block, along) = (row as usize, block as usize, chunks(1, k).1 as usize);
    let chunk = (row / CHUNK_ROWS as usize) * along + block / 4;
    let r = row % CHUNK_ROWS as usize;
    chunk * CHUNK_BYTES as usize + 16 * (r % 32) + 4 * (r / 32) + block % 4
}

/// E4M3 scales `[rows, k / 16]`, row-major as a checkpoint has them, in the layout the
/// kernel loads: 512 bytes hold 128 rows by four blocks, and those chunks run along K first.
/// Bytes no row owns are zero. A scale must be a non-negative number: the stored format
/// has no sign.
pub fn pack_scales(scales: &[u8], rows: u32, k: u32) -> Result<Vec<u8>> {
    let blocks = k / BLOCK;
    if !k.is_multiple_of(STEP) || scales.len() != rows as usize * blocks as usize {
        return Err(CudaError::new(format!(
            "{} scales for {rows} rows of {k} columns",
            scales.len()
        )));
    }
    if let Some(at) = scales.iter().position(|&s| s >= 0x7f) {
        return Err(CudaError::new(format!(
            "scale {at} is {:#x}: negative or not a number",
            scales[at]
        )));
    }
    let mut out = vec![0; scale_bytes(rows, k)];
    for (row, of) in (0..rows).zip(scales.chunks_exact(blocks as usize)) {
        for (block, &s) in (0..blocks).zip(of) {
            out[scale_offset(row, block, k)] = s;
        }
    }
    Ok(out)
}

impl Nvfp4Tile {
    pub const ALL: [Nvfp4Tile; 4] = [
        Nvfp4Tile::Swap64,
        Nvfp4Tile::Swap128,
        Nvfp4Tile::Wide,
        Nvfp4Tile::Pair,
    ];

    pub fn entry(self) -> &'static str {
        match self {
            Nvfp4Tile::Swap64 => "eidola_cutlass_nvfp4_swap64_bf16",
            Nvfp4Tile::Swap128 => "eidola_cutlass_nvfp4_swap128_bf16",
            Nvfp4Tile::Wide => "eidola_cutlass_nvfp4_wide_bf16",
            Nvfp4Tile::Pair => "eidola_cutlass_nvfp4_pair_bf16",
        }
    }

    /// Activation rows a tile holds.
    pub fn rows(self) -> u32 {
        match self {
            Nvfp4Tile::Swap64 => 64,
            Nvfp4Tile::Swap128 | Nvfp4Tile::Wide => 128,
            Nvfp4Tile::Pair => 256,
        }
    }

    fn swapped(self) -> bool {
        matches!(self, Nvfp4Tile::Swap64 | Nvfp4Tile::Swap128)
    }

    /// SMs a tile spans.
    fn cluster(self) -> u32 {
        if self == Nvfp4Tile::Pair { 2 } else { 1 }
    }

    /// Weight rows a tile holds.
    fn weight_rows(self) -> u32 {
        if self.swapped() { 128 } else { 256 }
    }

    /// Output tiles along CUTLASS's M and N.
    fn tiles(self, a: &Nvfp4Args) -> (u32, u32) {
        let (x, w) = (a.m.div_ceil(self.rows()), a.n.div_ceil(self.weight_rows()));
        if self.swapped() { (w, x) } else { (x, w) }
    }

    /// The descriptors CuTe builds for A, B, their scales, and D.
    pub fn tma_specs(self, a: &Nvfp4Args) -> [TmaSpec; 5] {
        let k = u64::from(a.k);
        // A box is what one SM loads: half the pair's rows.
        let codes = |addr, rows: u32, tile: u32| TmaSpec {
            dtype: TmaType::Fp4,
            addr,
            dims: vec![k, rows.into(), 1],
            strides: vec![k / 2, 0],
            box_dims: vec![256, tile / self.cluster(), 1],
            swizzle: TmaSwizzle::B128,
            l2: TmaL2::B128,
        };
        // 16-bit elements, 256 a chunk. CuTe orders the chunks' two modes by the tile: the
        // four along K first, unless a tile takes several along the rows too.
        let scales = |addr, rows: u32, tile: u32| {
            let (r, c) = chunks(rows, a.k);
            let (r, c) = (u64::from(r), u64::from(c));
            let (chunk, row) = (u64::from(CHUNK_BYTES), c * u64::from(CHUNK_BYTES));
            let (dims, strides, box_dims) = if tile > CHUNK_ROWS {
                let along_k = 4 / self.cluster();
                (
                    vec![256, r, c, 1],
                    vec![row, chunk, r * row],
                    vec![256, 2, along_k, 1],
                )
            } else {
                (
                    vec![256, c, r, 1],
                    vec![chunk, row, r * row],
                    vec![256, 4, 1, 1],
                )
            };
            TmaSpec {
                dtype: TmaType::U16,
                addr,
                dims,
                strides,
                box_dims,
                swizzle: TmaSwizzle::None,
                l2: TmaL2::B128,
            }
        };
        let x_rows = self.rows();
        let w_rows = self.weight_rows();
        let d = TmaSpec {
            dtype: TmaType::Bf16,
            addr: a.out,
            dims: vec![a.n.into(), a.m.into(), 1],
            strides: vec![2 * u64::from(a.n), 0],
            box_dims: vec![64, if self.swapped() { 32 } else { 128 }, 1],
            swizzle: TmaSwizzle::B128,
            l2: TmaL2::B128,
        };
        let x = codes(a.x, a.m, x_rows);
        let w = codes(a.w, a.n, w_rows);
        // The pair's activation scales: each SM's own 128 rows.
        let xs = scales(a.x_scales, a.m, x_rows / self.cluster());
        let ws = scales(a.w_scales, a.n, w_rows);
        if self.swapped() {
            [w, x, ws, xs, d]
        } else {
            [x, w, xs, ws, d]
        }
    }

    /// Whether this kernel takes the shape: K a whole number of the instruction's steps
    /// (CUTLASS asks only for the descriptors' alignment), N of the output's.
    pub fn check(self, a: &Nvfp4Args) -> Result<()> {
        if a.m > 0 && a.n > 0 && a.k > 0 && a.k.is_multiple_of(STEP) && a.n.is_multiple_of(8) {
            Ok(())
        } else {
            Err(CudaError::new(format!("{self:?} GEMM cannot run {a:?}")))
        }
    }

    /// The scheduler's order (along N, which swaps the grid's axes) and the grid, the
    /// cluster's SMs along x (`PersistentTileSchedulerSm100Params`).
    pub fn grid(self, a: &Nvfp4Args) -> (bool, [u32; 3]) {
        let (tiles_m, tiles_n) = self.tiles(a);
        let along_n = tiles_n <= tiles_m && tiles_m <= 0xffff;
        let (x, y) = if along_n {
            (tiles_n, tiles_m)
        } else {
            (tiles_m, tiles_n)
        };
        (along_n, [x * self.cluster(), y, 1])
    }

    /// The Params bytes and the grid, each descriptor produced by `encode` (the driver in
    /// production; tests substitute recorded ones).
    pub fn params_with(
        self,
        a: &Nvfp4Args,
        sm_count: u32,
        mut encode: impl FnMut(&TmaSpec) -> Result<[u8; 128]>,
    ) -> Result<([u8; PARAMS_BYTES], [u32; 3])> {
        self.check(a)?;
        let mut p = [0u8; PARAMS_BYTES];
        fn put(p: &mut [u8; PARAMS_BYTES], off: usize, v: &[u32]) {
            for (i, v) in v.iter().enumerate() {
                p[off + 4 * i..off + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        // The mode, kGemm, is 0. The problem is (M, N, K, L).
        let (cm, cn) = if self.swapped() {
            (a.n, a.m)
        } else {
            (a.m, a.n)
        };
        put(&mut p, OFF_PROBLEM, &[cm, cn, a.k, 1]);
        let specs = self.tma_specs(a);
        let offsets = [OFF_TMA_A, OFF_TMA_B, OFF_TMA_SFA, OFF_TMA_SFB, OFF_TMA_D];
        for (spec, off) in specs.iter().zip(offsets) {
            let mut d = encode(spec)?;
            spec.cute_fixup(&mut d);
            p[off..off + 128].copy_from_slice(&d);
            // The cluster shape is static, so the fallback descriptors are the same.
            if off != OFF_TMA_D {
                p[off + OFF_FALLBACK..off + OFF_FALLBACK + 128].copy_from_slice(&d);
            }
        }
        // layout_SFA and layout_SFB: chunks along the rows, along K, L; their strides.
        for (off, rows) in [(OFF_LAYOUT_SFA, cm), (OFF_LAYOUT_SFB, cn)] {
            let (r, c) = chunks(rows, a.k);
            let row = c * CHUNK_BYTES;
            let all = narrow(u64::from(r) * u64::from(row), "scale bytes")?;
            put(&mut p, off, &[r, c, 1, row, all]);
        }
        put(&mut p, OFF_ALPHA, &[a.alpha.to_bits()]);
        // Cluster tiles (M, N, L), FastDivmod by the cluster's M and N (divisor, multiplier,
        // shift), the swizzle's unused, the order, no swizzle.
        let (along_n, grid) = self.grid(a);
        let (tiles_m, tiles_n) = self.tiles(a);
        let c = self.cluster();
        let multiplier = if c > 1 { 1 << 31 } else { 0 };
        put(
            &mut p,
            OFF_SCHEDULER,
            &[tiles_m, tiles_n, 1, c, multiplier, 0, 1],
        );
        put(&mut p, OFF_SCHEDULER + 48, &[along_n.into()]);
        // Device 0, the SM count, no cluster overrides.
        put(&mut p, OFF_HW_INFO, &[0, sm_count]);
        Ok((p, grid))
    }
}

/// The loaded instances.
pub struct Nvfp4 {
    kernels: [Kernel; 4],
}

impl Nvfp4 {
    pub fn from_module(module: &KernelModule) -> Result<Nvfp4> {
        let load = |t: Nvfp4Tile| {
            let kernel = module.bound_kernel(IMAGE, t.entry())?;
            if kernel.meta().params_bytes as usize != PARAMS_BYTES {
                return Err(CudaError::new(format!(
                    "{t:?}: the image's Params is {} bytes, the host mirror {PARAMS_BYTES}",
                    kernel.meta().params_bytes
                )));
            }
            Ok(kernel)
        };
        let [a, b, c, d] = Nvfp4Tile::ALL;
        Ok(Nvfp4 {
            kernels: [load(a)?, load(b)?, load(c)?, load(d)?],
        })
    }

    /// Launch on the GPU's stream.
    ///
    /// # Safety
    ///
    /// The addresses cover the shapes [`Nvfp4Args`] documents, the scales
    /// [`scale_bytes`] of their rows.
    pub unsafe fn launch(&self, gpu: &Gpu, tile: Nvfp4Tile, a: &Nvfp4Args) -> Result<()> {
        // Descriptor encoding needs this thread's current context.
        gpu.context().bind_to_thread()?;
        let (mut params, grid) = tile.params_with(a, gpu.info().sm_count, |s| s.encode())?;
        let at = Nvfp4Tile::ALL.iter().position(|t| *t == tile);
        let kernel = &self.kernels[at.expect("every tile is listed")];
        let mut args = [params.as_mut_ptr() as *mut c_void];
        // SAFETY: the single argument is the kernel's by-value Params, its size checked at
        // load; the operands are the caller's.
        unsafe { kernel.launch(gpu.stream(), grid, &mut args) }
    }
}
