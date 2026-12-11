//! The Qwen4 fast profile's chunked Gated DeltaNet forward over prompt pieces (image
//! `qwen4_gdn_chunk`, `csrc/qwen4_gdn_chunk.cuh`): its parameter struct (a `repr(C)`
//! mirror of `Qw4GdnChunkParams`), its grid and the checks of its piece descriptors, the
//! device's three entries, and [`reference`], the same arithmetic on the CPU.
//!
//! A piece is a [`DnSeq`] over `dn_in`'s arrays whose positions start on the 64-position
//! grid of their span: chunk `c` is positions `64c .. 64c + 64` of the piece, the last one
//! possibly partial. Its state stores fall on chunk ends ([`check_piece`]), so a piece cut
//! at a grid point and resumed from the state stored there computes what the whole piece
//! does. The entries differ only in how many value columns a block owns ([`Slice`]).

use crate::deltanet::{DnSeq, KEY_DIM, SEQ_WRITES};
use crate::grid::{MAX_GRID_X, ensure};
use crate::module::{Kernel, KernelModule};
use crate::{CudaError, Gpu, KernelDir, Result};

/// Positions a chunk.
pub const CHUNK: u32 = 64;
/// The DeltaNet's key heads.
pub const KEY_HEADS: u32 = 16;
/// The DeltaNet's value heads, two a key head.
pub const VALUE_HEADS: u32 = 32;
/// The value head width; the key head width is [`KEY_DIM`].
pub const VALUE_DIM: u32 = 128;
/// Threads a block.
pub const THREADS: u32 = 256;
/// Cycle sums a block writes when the launch asks for them ([`Clock`]).
pub const CLOCK_SLOTS: usize = 16;

const _: () = assert!(KEY_DIM == 128);

/// The parts of a chunk the entries' cycle sums cover, in slot order.
pub const CLOCKS: [&str; 10] = [
    "stage", "factors", "masks", "inverse", "wu", "ws", "delta", "update", "store", "edges",
];

/// `Qw4GdnChunkParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnChunkParams {
    pub pieces: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub alpha: u64,
    pub out: u64,
    pub state_offset: u64,
    /// Null, or `[blocks][32][CLOCK_SLOTS]` u64 cycle sums.
    pub clocks: u64,
    pub piece_count: u32,
    pub reserved: [u32; 3],
}

const _: () = {
    assert!(std::mem::size_of::<GdnChunkParams>() == 88);
    assert!(std::mem::align_of::<GdnChunkParams>() == 8);
    assert!(std::mem::offset_of!(GdnChunkParams, state_offset) == 56);
    assert!(std::mem::offset_of!(GdnChunkParams, clocks) == 64);
    assert!(std::mem::offset_of!(GdnChunkParams, piece_count) == 72);
};

/// The value columns a block owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slice {
    V128,
    V64,
    V32,
}

impl Slice {
    pub const ALL: [Slice; 3] = [Slice::V128, Slice::V64, Slice::V32];

    pub fn width(self) -> u32 {
        match self {
            Slice::V128 => 128,
            Slice::V64 => 64,
            Slice::V32 => 32,
        }
    }

    /// Blocks a (piece, value head).
    pub fn blocks(self) -> u32 {
        VALUE_DIM / self.width()
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Slice::V128 => "eidola_qwen4_gdn_chunk_v128",
            Slice::V64 => "eidola_qwen4_gdn_chunk_v64",
            Slice::V32 => "eidola_qwen4_gdn_chunk_v32",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Slice::V128 => "v128",
            Slice::V64 => "v64",
            Slice::V32 => "v32",
        }
    }
}

/// The slice a launch of `pieces` pieces takes: a narrow one while the pieces' blocks all
/// fit on the device at once at two a multiprocessor (at most two pieces), so a lone long
/// piece spreads over more of it; the widest otherwise, one block a multiprocessor. Every
/// slice computes the same bits.
pub fn slice_for(pieces: usize) -> Slice {
    if pieces <= 2 { Slice::V32 } else { Slice::V128 }
}

/// The launch's grid: a block a (piece, value slice) in x, a value head in y.
pub fn gdn_chunk_grid(p: &GdnChunkParams, slice: Slice) -> Result<[u32; 3]> {
    ensure(
        [p.pieces, p.q, p.k, p.v, p.beta, p.alpha, p.out]
            .iter()
            .all(|&a| a != 0),
        "gdn chunk: a null array",
    )?;
    ensure(p.reserved == [0; 3], "gdn chunk: reserved words")?;
    let x = p
        .piece_count
        .checked_mul(slice.blocks())
        .filter(|&x| x <= MAX_GRID_X)
        .ok_or_else(|| CudaError::new("gdn chunk: pieces past the grid's x limit"))?;
    Ok([x, VALUE_HEADS, 1])
}

/// Whether `after` positions of a piece of `count` is a point the forward can store the
/// state at: the start, a chunk end, or the piece's end.
fn chunk_end(after: u32, count: u32) -> bool {
    after == count || (after < count && after.is_multiple_of(CHUNK))
}

/// A piece the forward computes: positions present, its folded prefix within them, every
/// store at a chunk end (the live one possibly never, `count + 1`), the writes it names at
/// most [`SEQ_WRITES`] with addresses, and no reserved word set.
pub fn check_piece(s: &DnSeq) -> Result<()> {
    let what = "gdn chunk: piece";
    ensure(
        s.count > 0 && s.out_from <= s.count && s.reserved == 0,
        what,
    )?;
    ensure(
        s.live == 0 || s.live_after == s.count + 1 || chunk_end(s.live_after, s.count),
        "gdn chunk: live store between chunk ends",
    )?;
    let writes = usize::try_from(s.writes).map_err(|_| CudaError::new(what))?;
    ensure(writes <= SEQ_WRITES, what)?;
    for i in 0..writes {
        ensure(
            s.write_dst[i] != 0 && chunk_end(s.write_after[i], s.count),
            "gdn chunk: write between chunk ends",
        )?;
    }
    Ok(())
}

/// The `qwen4_gdn_chunk` image on a device.
pub struct Qwen4GdnChunk {
    _module: KernelModule,
    entries: [Kernel; 3],
}

impl Qwen4GdnChunk {
    pub const IMAGE: &'static str = "qwen4_gdn_chunk";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4GdnChunk> {
        Qwen4GdnChunk::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4GdnChunk> {
        // Every entry is a programmatic dependent launch.
        m.expect_waits()?;
        let entry = |slice: Slice| {
            let symbol = slice.symbol();
            let k = m.bound_kernel(Self::IMAGE, symbol)?;
            if k.meta().block != [THREADS, 1, 1]
                || k.meta().params_bytes as usize != std::mem::size_of::<GdnChunkParams>()
            {
                return Err(CudaError::new(format!("{symbol}: launch contract")));
            }
            Ok(k)
        };
        Ok(Qwen4GdnChunk {
            entries: [entry(Slice::V128)?, entry(Slice::V64)?, entry(Slice::V32)?],
            _module: m,
        })
    }

    /// Dynamic shared memory a block of `slice` takes.
    pub fn shared_bytes(&self, slice: Slice) -> u32 {
        self.kernel(slice).meta().dynamic_smem_bytes
    }

    fn kernel(&self, slice: Slice) -> &Kernel {
        match slice {
            Slice::V128 => &self.entries[0],
            Slice::V64 => &self.entries[1],
            Slice::V32 => &self.entries[2],
        }
    }

    /// The chunked forward over `p.pieces`, a block owning `slice`'s columns.
    ///
    /// # Safety
    ///
    /// Every array `p` names must be a live device allocation of this context holding what
    /// `csrc/qwen4_gdn_chunk.cuh` documents, until the launch completes; `p.pieces` must
    /// hold `p.piece_count` descriptors that pass [`check_piece`], with positions and
    /// state addresses in range, and no two pieces may write the same state.
    pub unsafe fn forward(&self, gpu: &Gpu, p: &GdnChunkParams, slice: Slice) -> Result<()> {
        let grid = gdn_chunk_grid(p, slice)?;
        if p.piece_count == 0 {
            return Ok(());
        }
        let mut value = *p;
        let mut args = [(&raw mut value).cast::<std::ffi::c_void>()];
        // SAFETY: the kernel takes `GdnChunkParams` by value; the caller's contract covers
        // its arrays. Every entry waits on the grids before it.
        unsafe {
            self.kernel(slice)
                .launch_dependent(gpu.stream(), grid, &mut args)
        }
    }
}

/// The forward's arithmetic on the CPU, the same bits as the kernel's body compiled for
/// the host (`oracle/qwen4_launch_host.cc`): its gates' exponential and logarithm, its
/// BF16 operands, its f32 inverse in the same order, and each MMA as the host's tensor-core
/// emulation takes it (each 16-deep step's exact products summed in f64 onto the
/// accumulator and rounded once to f32).
pub mod reference {
    use super::{CHUNK, KEY_HEADS, VALUE_DIM, VALUE_HEADS};

    const C: usize = CHUNK as usize;
    const D: usize = 128;
    const DV: usize = VALUE_DIM as usize;
    const KH: usize = KEY_HEADS as usize;
    const VH: usize = VALUE_HEADS as usize;

    fn bits(h: u32) -> f32 {
        f32::from_bits(h)
    }

    /// BF16 to nearest even of a finite f32, as the kernel rounds operands.
    pub fn bf16(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
    }

    /// The kernel's `gate_exp`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn gate_exp(x: f32) -> f32 {
        if x.is_nan() || x <= -87.0 {
            return 0.0;
        }
        let x = if x > 88.0 { 88.0 } else { x };
        let n = (x * bits(0x3fb8_aa3b) + 0.5).floor();
        let r = (x - n * bits(0x3f31_7200)) - n * bits(0x35bf_be8e);
        let mut p = bits(0x3950_0d01);
        for c in [0x3ab6_0b61, 0x3c08_8889, 0x3d2a_aaab, 0x3e2a_aaab] {
            p = p * r + bits(c);
        }
        p = p * r + 0.5;
        p = p * r + 1.0;
        p = p * r + 1.0;
        // `n` is an integer in [-126, 128).
        let e = n as i32;
        let scale =
            |e: i32| f32::from_bits(u32::try_from(e + 127).expect("a normal exponent") << 23);
        if e < -126 {
            p * scale(e + 126) * bits(0x0080_0000)
        } else {
            p * scale(e)
        }
    }

    /// The kernel's `gate_log` of a positive normal f32.
    #[allow(clippy::cast_precision_loss)]
    pub fn gate_log(x: f32) -> f32 {
        let b = x.to_bits();
        let mut e = i32::try_from((b >> 23) & 0xff).expect("eight bits") - 127;
        let mut m = f32::from_bits((b & 0x007f_ffff) | 0x3f80_0000);
        if m > bits(0x3fb5_04f3) {
            m *= 0.5;
            e += 1;
        }
        let ef = e as f32;
        let s = (m - 1.0) / (m + 1.0);
        let z = s * s;
        let mut p = bits(0x3dba_2e8c);
        for c in [0x3de3_8e39, 0x3e12_4925, 0x3e4c_cccd, 0x3eaa_aaab] {
            p = p * z + bits(c);
        }
        p = p * z + 1.0;
        ef * bits(0x3f31_7200) + ((2.0 * s) * p + ef * bits(0x35bf_be8e))
    }

    /// One accumulator element of an MMA: `acc` (or zero) plus `a · b` over their length,
    /// 16 terms a step.
    fn mma(acc: f32, a: &[f32], b: &[f32]) -> f32 {
        let mut acc = acc;
        for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
            let mut sum = f64::from(acc);
            for (&x, &y) in a.iter().zip(b) {
                sum += f64::from(x) * f64::from(y);
            }
            #[allow(clippy::cast_possible_truncation)]
            let rounded = sum as f32;
            acc = rounded;
        }
        acc
    }

    /// One DeltaNet layer's inputs as `dn_in` leaves them: queries and keys
    /// `[positions][16][128]` (the queries scaled, both unit length), values
    /// `[positions][32][128]`, write strengths and decays `[positions][32]`.
    pub struct Inputs<'a> {
        pub q: &'a [f32],
        pub k: &'a [f32],
        pub v: &'a [f32],
        pub beta: &'a [f32],
        pub alpha: &'a [f32],
    }

    /// The forward over one chunk of value head `head`: positions `first .. first + n`
    /// (`n` ≤ 64) from `state` (`[128][128]`, key major), which it advances. `out` takes
    /// the chunk's `n` outputs (`[n][128]`, BF16-rounded, as f32).
    #[allow(clippy::needless_range_loop, clippy::too_many_lines)]
    pub fn chunk(
        inp: &Inputs,
        head: usize,
        first: usize,
        n: usize,
        state: &mut [f32],
        out: &mut [f32],
    ) {
        assert!(n > 0 && n <= C && state.len() == D * DV && out.len() == n * DV);
        let kh = head / 2;
        let mut k = vec![0.0f32; C * D];
        let mut q = vec![0.0f32; C * D];
        let mut v = vec![0.0f32; C * DV];
        let mut beta = [0.0f32; C];
        let mut g = [0.0f32; C];
        for r in 0..n {
            let pos = first + r;
            let key = (pos * KH + kh) * D;
            k[r * D..][..D].copy_from_slice(&inp.k[key..key + D]);
            q[r * D..][..D].copy_from_slice(&inp.q[key..key + D]);
            let val = (pos * VH + head) * DV;
            v[r * DV..][..DV].copy_from_slice(&inp.v[val..val + DV]);
            beta[r] = inp.beta[pos * VH + head];
            let a = inp.alpha[pos * VH + head];
            g[r] = gate_log(if a < f32::MIN_POSITIVE {
                f32::MIN_POSITIVE
            } else {
                a
            });
        }
        let mut acc = 0.0f32;
        for x in &mut g {
            acc += *x;
            *x = acc;
        }
        let gam: Vec<f32> = g.iter().map(|&x| gate_exp(x)).collect();
        let dec: Vec<f32> = g.iter().map(|&x| gate_exp(g[C - 1] - x)).collect();
        let bg: Vec<f32> = (0..C).map(|r| beta[r] * gam[r]).collect();
        let kb: Vec<f32> = k.iter().map(|&x| bf16(x)).collect();
        let qb: Vec<f32> = q.iter().map(|&x| bf16(x)).collect();
        // Sᵀ's operand: [value][key].
        let mut st = vec![0.0f32; DV * D];
        for key in 0..D {
            for col in 0..DV {
                st[col * D + key] = bf16(state[key * DV + col]);
            }
        }
        // A (f32) and L (BF16).
        let mut a = vec![0.0f32; C * C];
        let mut l = vec![0.0f32; C * C];
        for r in 0..C {
            for j in 0..C {
                let kk = mma(0.0, &kb[r * D..][..D], &kb[j * D..][..D]);
                let qk = mma(0.0, &qb[r * D..][..D], &kb[j * D..][..D]);
                let e = if j <= r { gate_exp(g[r] - g[j]) } else { 0.0 };
                a[r * C + j] = if j < r { (beta[r] * kk) * e } else { 0.0 };
                l[r * C + j] = bf16(if j <= r { qk * e } else { 0.0 });
            }
        }
        // T = (I + A)⁻¹: diagonal blocks by forward substitution, then the blocks below by
        // diagonals.
        let mut t = vec![0.0f32; C * C];
        for col in 0..C {
            let b = col / 16;
            let mut x = [0.0f32; 16];
            for i in 0..16 {
                let row = 16 * b + i;
                let mut acc = 0.0f32;
                for j in 0..i {
                    if 16 * b + j >= col {
                        acc += a[row * C + 16 * b + j] * x[j];
                    }
                }
                x[i] = if row < col {
                    0.0
                } else if row == col {
                    1.0
                } else {
                    -acc
                };
            }
            for i in 0..16 {
                t[(16 * b + i) * C + col] = x[i];
            }
        }
        for level in 1..4 {
            let mut xs = vec![0.0f32; (4 - level) * 256];
            for blk in 0..4 - level {
                let (i, j) = (blk + level, blk);
                for rr in 0..16 {
                    for cc in 0..16 {
                        let (row, col) = (16 * i + rr, 16 * j + cc);
                        let mut acc = 0.0f32;
                        for kx in 16 * j..16 * i {
                            acc += a[row * C + kx] * t[kx * C + col];
                        }
                        xs[blk * 256 + rr * 16 + cc] = acc;
                    }
                }
            }
            for blk in 0..4 - level {
                let (i, j) = (blk + level, blk);
                for rr in 0..16 {
                    for cc in 0..16 {
                        let (row, col) = (16 * i + rr, 16 * j + cc);
                        let mut acc = 0.0f32;
                        for kx in 16 * i..=row {
                            acc += t[row * C + kx] * xs[blk * 256 + (kx - 16 * i) * 16 + cc];
                        }
                        t[row * C + col] = -acc;
                    }
                }
            }
        }
        let mut tb = vec![0.0f32; C * C];
        for r in 0..C {
            for c in 0..=r {
                tb[r * C + c] = bf16(t[r * C + c]);
            }
        }
        // βγKᵀ [key][token], βVᵀ [value][token], γQ [token][key], decayed Kᵀ [key][token].
        let mut bgk = vec![0.0f32; D * C];
        let mut dk = vec![0.0f32; D * C];
        let mut gq = vec![0.0f32; C * D];
        for r in 0..C {
            for d in 0..D {
                bgk[d * C + r] = bf16(bg[r] * k[r * D + d]);
                dk[d * C + r] = bf16(dec[r] * k[r * D + d]);
                gq[r * D + d] = bf16(gam[r] * q[r * D + d]);
            }
        }
        let mut bv = vec![0.0f32; DV * C];
        for r in 0..C {
            for col in 0..DV {
                bv[col * C + r] = bf16(beta[r] * v[r * DV + col]);
            }
        }
        // W (as its operand) and U.
        let mut wb = vec![0.0f32; C * D];
        let mut u = vec![0.0f32; C * DV];
        for r in 0..C {
            for d in 0..D {
                wb[r * D + d] = bf16(mma(0.0, &tb[r * C..][..C], &bgk[d * C..][..C]));
            }
            for col in 0..DV {
                u[r * DV + col] = mma(0.0, &tb[r * C..][..C], &bv[col * C..][..C]);
            }
        }
        // Dᵀ [value][token] from D = U − W S.
        let mut db = vec![0.0f32; DV * C];
        for r in 0..C {
            for col in 0..DV {
                let ws = mma(0.0, &wb[r * D..][..D], &st[col * D..][..D]);
                db[col * C + r] = bf16(u[r * DV + col] - ws);
            }
        }
        // O = (γQ) S + L D.
        for r in 0..n {
            for col in 0..DV {
                let o = mma(0.0, &gq[r * D..][..D], &st[col * D..][..D]);
                let o = mma(o, &l[r * C..][..C], &db[col * C..][..C]);
                out[r * DV + col] = bf16(o);
            }
        }
        // S ← γ_last S + (decayed K)ᵀ D.
        let last = gam[C - 1];
        for key in 0..D {
            for col in 0..DV {
                let s = last * state[key * DV + col];
                state[key * DV + col] = mma(s, &dk[key * C..][..C], &db[col * C..][..C]);
            }
        }
    }

    /// The forward over a piece of value head `head`: positions `first .. first + count`
    /// from `state` (`[128][128]`), which it advances; `each` sees, after each chunk, the
    /// positions done and the state then. Returns the piece's outputs (`[count][128]`).
    pub fn piece(
        inp: &Inputs,
        head: usize,
        first: usize,
        count: usize,
        state: &mut [f32],
        mut each: impl FnMut(usize, &[f32]),
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; count * DV];
        let mut done = 0;
        while done < count {
            let n = (count - done).min(C);
            chunk(
                inp,
                head,
                first + done,
                n,
                state,
                &mut out[done * DV..(done + n) * DV],
            );
            done += n;
            each(done, state);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{bf16, gate_exp, gate_log};
    use super::*;

    #[test]
    fn gates_are_close_to_the_library_functions() {
        let mut worst = 0.0f64;
        for i in 0..20_000 {
            #[allow(clippy::cast_precision_loss)]
            let x = -87.0 + 87.0 * (i as f32) / 20_000.0;
            let want = f64::from(x).exp();
            let got = f64::from(gate_exp(x));
            if want > 1e-37 {
                worst = worst.max((got - want).abs() / want);
            }
        }
        assert!(worst < 4.0 * f64::from(f32::EPSILON), "exp {worst}");
        let mut worst = 0.0f64;
        for i in 1..20_000 {
            #[allow(clippy::cast_precision_loss)]
            let x = (i as f32) / 20_000.0;
            let want = f64::from(x).ln();
            let got = f64::from(gate_log(x));
            worst = worst.max((got - want).abs());
        }
        assert!(worst < 4.0 * f64::from(f32::EPSILON), "log {worst}");
        assert_eq!(gate_exp(0.0), 1.0);
        assert_eq!(gate_log(1.0), 0.0);
        assert_eq!(gate_exp(-90.0), 0.0);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0 + f32::EPSILON).to_bits(), 1.0f32.to_bits());
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)).to_bits(), 0x3f80_0000);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)).to_bits(), 0x3f81_0000);
    }

    fn params() -> GdnChunkParams {
        GdnChunkParams {
            pieces: 8,
            q: 8,
            k: 8,
            v: 8,
            beta: 8,
            alpha: 8,
            out: 8,
            piece_count: 3,
            ..GdnChunkParams::default()
        }
    }

    #[test]
    fn grid_is_pieces_by_slices_by_heads() {
        assert_eq!(gdn_chunk_grid(&params(), Slice::V128).unwrap(), [3, 32, 1]);
        assert_eq!(gdn_chunk_grid(&params(), Slice::V32).unwrap(), [12, 32, 1]);
        let mut p = params();
        p.out = 0;
        assert!(gdn_chunk_grid(&p, Slice::V64).is_err());
        let mut p = params();
        p.reserved[1] = 1;
        assert!(gdn_chunk_grid(&p, Slice::V64).is_err());
    }

    #[test]
    fn stores_fall_on_chunk_ends() {
        let ok = DnSeq {
            count: 200,
            live: 8,
            live_after: 200,
            writes: 2,
            write_dst: [8, 8, 0, 0],
            write_after: [64, 128, 0, 0],
            ..DnSeq::default()
        };
        check_piece(&ok).unwrap();
        check_piece(&DnSeq {
            live_after: 201,
            ..ok
        })
        .unwrap();
        check_piece(&DnSeq {
            live_after: 0,
            ..ok
        })
        .unwrap();
        assert!(
            check_piece(&DnSeq {
                live_after: 100,
                ..ok
            })
            .is_err()
        );
        assert!(
            check_piece(&DnSeq {
                write_after: [64, 130, 0, 0],
                ..ok
            })
            .is_err()
        );
        assert!(
            check_piece(&DnSeq {
                write_dst: [8, 0, 0, 0],
                ..ok
            })
            .is_err()
        );
        assert!(check_piece(&DnSeq { count: 0, ..ok }).is_err());
        assert!(
            check_piece(&DnSeq {
                out_from: 201,
                ..ok
            })
            .is_err()
        );
        assert!(check_piece(&DnSeq { writes: 5, ..ok }).is_err());
    }
}
