//! NVFP4 weights and the two products over them.
//!
//! **Format.** A weight `[rows, cols]` is `weight` (two E2M1 codes a byte, the
//! low nibble first), `weight_scale` (E4M3, one per 16 consecutive columns of a
//! row) and `weight_scale_2` (one F32); its value is their product. A weight
//! whose activations are FP4 too carries `input_scale` (one F32), calibrated.
//!
//! **W4A16** (BF16 activations): `Σ x · (code · S_w)` in the crate's pinned
//! order ([`crate::tensor::dot`]), times `weight_scale_2` in f32, rounded once
//! to BF16. `code · S_w` has at most six significant bits, so it is exact.
//!
//! **W4A4.** Per token and 16 columns the activation's block scale is
//! `S_a = e4m3(g · (amax · ⅙))` with `g = 1 / input_scale`, and each code
//! `e2m1(x · (1 / (S_a · (1 / g))))`, or 0 in a block whose `S_a` is 0. A
//! block's `(codes · codes) · (S_a · S_w)` is exact in f32 (a sum of quarters
//! below 2^10 times two four-bit significands); the blocks are summed in the
//! pinned order, times `input_scale · weight_scale_2`, rounded once to BF16.
//!
//! That is vLLM's arithmetic (`nvfp4_utils.cuh`, `cvt_warp_fp16_to_fp4`), with
//! what it leaves to the hardware fixed: its approximate reciprocals are
//! correctly rounded here, and the tensor cores' accumulation is the pinned
//! order.

use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::linear::{Bf16Matrix, Stored, by_output_row, linear_bf16_rows};
use crate::numeric::{E2M1_VALUES, fp8_e4m3_to_f32};
use crate::rounding::{bf16_round, pinned_sum, round_e2m1, round_e4m3};
use crate::safetensors::{Dtype, WeightSet};
use crate::tensor::{Matrix, dot};

/// Consecutive columns that share a scale.
pub const BLOCK: usize = 16;

/// Both codes of a byte, the low nibble first.
const PAIRS: [[f32; 2]; 256] = {
    let mut t = [[0.0; 2]; 256];
    let mut b = 0;
    while b < 256 {
        t[b] = [E2M1_VALUES[b & 0xf], E2M1_VALUES[b >> 4]];
        b += 1;
    }
    t
};

/// An NVFP4 weight `[rows, cols]` read in place.
#[derive(Clone)]
pub struct Nvfp4Matrix {
    pub rows: usize,
    pub cols: usize,
    /// `[rows, cols / 2]`.
    pub codes: Stored,
    /// `[rows, cols / 16]`, E4M3.
    pub scales: Stored,
    /// `weight_scale_2`.
    pub scale: f32,
    /// The activations' scale, for a weight whose inputs are FP4.
    pub input_scale: Option<f32>,
}

impl std::fmt::Debug for Nvfp4Matrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Nvfp4Matrix({}×{})", self.rows, self.cols)
    }
}

/// A tensor of one positive finite F32, stored as `[]` or `[1]`.
fn one_scale(store: &WeightSet, name: &str) -> Result<f32> {
    let t = store.get(name)?;
    if t.dtype != Dtype::F32 || t.numel() != 1 {
        return Err(Error::layout(name, "expected one F32"));
    }
    let v = t.to_f32(name)?[0];
    if !(v.is_finite() && v > 0.0) {
        return Err(Error::layout(name, format!("scale {v}")));
    }
    Ok(v)
}

impl Nvfp4Matrix {
    /// `<prefix>.weight`, `.weight_scale`, `.weight_scale_2` and, when
    /// `fp4_inputs`, `.input_scale` (refused where it is not expected).
    pub fn open(
        store: &Arc<WeightSet>,
        prefix: &str,
        rows: usize,
        cols: usize,
        fp4_inputs: bool,
    ) -> Result<Self> {
        if !cols.is_multiple_of(BLOCK) {
            return Err(Error::layout(prefix, format!("{cols} columns")));
        }
        let sname = format!("{prefix}.weight_scale");
        let scales = Stored::mapped(store, &sname, Dtype::F8E4M3, &[rows, cols / BLOCK])?;
        // The sign bit set, or `S.1111.111`: a scale is a finite magnitude.
        if scales.bytes().iter().any(|&b| b >= 0x7f) {
            return Err(Error::layout(&sname, "a negative or NaN scale"));
        }
        let iname = format!("{prefix}.input_scale");
        if store.contains(&iname) != fp4_inputs {
            return Err(Error::layout(
                &iname,
                "present for BF16 inputs, or absent for FP4 ones",
            ));
        }
        Ok(Nvfp4Matrix {
            rows,
            cols,
            codes: Stored::mapped(
                store,
                &format!("{prefix}.weight"),
                Dtype::U8,
                &[rows, cols / 2],
            )?,
            scales,
            scale: one_scale(store, &format!("{prefix}.weight_scale_2"))?,
            input_scale: fp4_inputs.then(|| one_scale(store, &iname)).transpose()?,
        })
    }

    /// Row `r`'s codes and block scales, from this weight's stored bytes.
    fn parts<'a>(&self, codes: &'a [u8], scales: &'a [u8], r: usize) -> (&'a [u8], &'a [u8]) {
        assert!(r < self.rows, "row {r} of {}", self.rows);
        let (c, s) = (self.cols / 2, self.cols / BLOCK);
        (&codes[r * c..(r + 1) * c], &scales[r * s..(r + 1) * s])
    }

    /// Row `r` in BF16: `bf16(code · (S_w · weight_scale_2))`.
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let (codes, scales) = self.parts(self.codes.bytes(), self.scales.bytes(), r);
        decode(codes, out);
        for (block, &s) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(scales) {
            let s = fp8_e4m3_to_f32(s) * self.scale;
            for v in block {
                *v = bf16_round(*v * s);
            }
        }
    }
}

/// Packed codes to E2M1 values.
fn decode(codes: &[u8], out: &mut [f32]) {
    for (o, &b) in out.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
        *o = PAIRS[b as usize];
    }
}

/// One row's `code · S_w`, each exact in BF16: the terms of a W4A16 product
/// without `weight_scale_2`, which stays a factor on the sum.
pub fn widen(codes: &[u8], scales: &[u8], out: &mut [f32]) {
    assert!(out.len() == codes.len() * 2 && out.len() == scales.len() * BLOCK);
    decode(codes, out);
    for (block, &s) in out.as_chunks_mut::<BLOCK>().0.iter_mut().zip(scales) {
        let s = fp8_e4m3_to_f32(s);
        for v in block {
            *v *= s;
        }
    }
}

/// One token's MLP input in FP4: E2M1 values and E4M3 block scales; a value
/// is `code · scale · input_scale`.
pub fn quantise_input(x: &[f32], input_scale: f32, codes: &mut [f32], scales: &mut [f32]) {
    assert!(x.len().is_multiple_of(BLOCK) && codes.len() == x.len());
    assert_eq!(scales.len(), x.len() / BLOCK);
    let g = 1.0 / input_scale;
    let sixth = 1.0f32 / 6.0;
    let back = 1.0 / g;
    for ((x, codes), scale) in x
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<BLOCK>().0)
        .zip(scales)
    {
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        *scale = round_e4m3(g * (amax * sixth));
        let inverse = if *scale != 0.0 {
            1.0 / (*scale * back)
        } else {
            0.0
        };
        for (c, &v) in codes.iter_mut().zip(x) {
            *c = round_e2m1(v * inverse);
        }
    }
}

/// `Σ codes · codes` of one block, exact in any order.
#[inline]
fn block_dot(a: &[f32; BLOCK], b: &[f32; BLOCK]) -> f32 {
    let mut s = [0.0f32; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for j in 0..4 {
            s[j] += a[j] * b[j];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// `x · wᵀ` over every row of `x` (BF16 values), rounded to BF16.
pub fn linear_nvfp4_rows(x: &Matrix, w: &Nvfp4Matrix) -> Matrix {
    assert_eq!(x.cols, w.cols, "NVFP4 linear input width");
    match w.input_scale {
        None => w4a16(x, w),
        Some(s) => w4a4(x, w, s),
    }
}

fn w4a16(x: &Matrix, w: &Nvfp4Matrix) -> Matrix {
    let (codes, scales) = (w.codes.bytes(), w.scales.bytes());
    by_output_row(
        x.rows,
        w.rows,
        || vec![0.0f32; w.cols],
        |n, row, out| {
            let (c, s) = w.parts(codes, scales, n);
            widen(c, s, row);
            for (t, o) in out.iter_mut().enumerate() {
                *o = bf16_round(dot(x.row(t), row) * w.scale);
            }
        },
    )
}

fn w4a4(x: &Matrix, w: &Nvfp4Matrix, input_scale: f32) -> Matrix {
    let blocks = w.cols / BLOCK;
    let mut qa = Matrix::zeros(x.rows, x.cols);
    let mut sa = Matrix::zeros(x.rows, blocks);
    qa.data
        .par_chunks_mut(x.cols)
        .zip(sa.data.par_chunks_mut(blocks))
        .enumerate()
        .for_each(|(t, (q, s))| quantise_input(x.row(t), input_scale, q, s));
    let alpha = input_scale * w.scale;
    let (codes, scales) = (w.codes.bytes(), w.scales.bytes());
    by_output_row(
        x.rows,
        w.rows,
        || {
            (
                vec![0.0f32; w.cols],
                vec![0.0f32; blocks],
                vec![0.0f32; blocks],
            )
        },
        |n, (row, sw, terms), out| {
            let (c, s) = w.parts(codes, scales, n);
            decode(c, row);
            for (v, &s) in sw.iter_mut().zip(s) {
                *v = fp8_e4m3_to_f32(s);
            }
            let row = row.as_chunks::<BLOCK>().0;
            for (t, o) in out.iter_mut().enumerate() {
                let (a, sa) = (qa.row(t).as_chunks::<BLOCK>().0, sa.row(t));
                for (b, v) in terms.iter_mut().enumerate() {
                    *v = block_dot(&a[b], &row[b]) * (sa[b] * sw[b]);
                }
                *o = bf16_round(pinned_sum(terms) * alpha);
            }
        },
    )
}

/// A projection, embedding or head in either stored format.
#[derive(Clone, Debug)]
pub enum Linear {
    Bf16(Bf16Matrix),
    Nvfp4(Nvfp4Matrix),
}

impl Linear {
    pub fn rows(&self) -> usize {
        match self {
            Linear::Bf16(w) => w.rows,
            Linear::Nvfp4(w) => w.rows,
        }
    }

    /// Row `r`'s BF16 values.
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        match self {
            Linear::Bf16(w) => w.row_into(r, out),
            Linear::Nvfp4(w) => w.row_into(r, out),
        }
    }

    /// The product over every row of `x` (BF16 values), rounded to BF16. A
    /// row's result does not depend on the others.
    pub fn apply(&self, x: &Matrix) -> Matrix {
        match self {
            Linear::Bf16(w) => linear_bf16_rows(x, w),
            Linear::Nvfp4(w) => linear_nvfp4_rows(x, w),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, cols: usize, input_scale: Option<f32>) -> Nvfp4Matrix {
        let mut s = 0x9e37_79b9u32;
        let mut byte = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        };
        let codes = (0..rows * cols / 2).map(|_| byte()).collect();
        // Finite positive scales over the whole range.
        let scales = (0..rows * cols / BLOCK).map(|_| byte() % 0x7f).collect();
        Nvfp4Matrix {
            rows,
            cols,
            codes: Stored::Owned(Arc::new(codes)),
            scales: Stored::Owned(Arc::new(scales)),
            scale: 3.7e-4,
            input_scale,
        }
    }

    fn input(rows: usize, cols: usize) -> Matrix {
        let data = (0..rows * cols)
            .map(|i| bf16_round(((i * 37 % 101) as f32 - 50.0) * 0.063))
            .collect();
        Matrix::from_vec(rows, cols, data)
    }

    #[test]
    fn the_low_nibble_comes_first() {
        let mut out = [0.0; 4];
        decode(&[0x71, 0x9c], &mut out);
        assert_eq!(out, [0.5, 6.0, -2.0, -0.5]);
    }

    /// Every code under every scale a weight may hold (`open` refuses the
    /// rest) widens to BF16 without rounding, its sign of zero included.
    #[test]
    fn widening_is_exact_for_every_code_and_scale() {
        let codes: Vec<u8> = (0..8).map(|i| (2 * i) | (2 * i + 1) << 4).collect();
        let (mut least, mut most) = (f32::INFINITY, 0.0f32);
        for s in 0..0x7fu8 {
            let mut out = [0.0f32; BLOCK];
            widen(&codes, &[s], &mut out);
            for (code, v) in out.into_iter().enumerate() {
                let real = E2M1_VALUES[code] as f64 * fp8_e4m3_to_f32(s) as f64;
                assert_eq!((v as f64).to_bits(), real.to_bits(), "{code} × {s:#x}");
                assert_eq!(v.to_bits() & 0xffff, 0, "{code} × {s:#x}: {v} is not BF16");
                if v != 0.0 {
                    (least, most) = (least.min(v.abs()), most.max(v.abs()));
                }
            }
        }
        assert_eq!((least, most), (1.0 / 1024.0, 2688.0));
    }

    /// A widened weight in the BF16 product, its sum scaled after: the W4A16
    /// product's bits. Under the large scale a widened value times it overflows,
    /// so the sum is what either path scales.
    #[test]
    fn a_widened_weight_gives_the_same_product() {
        let (rows, cols) = (70, 288);
        for (scale, size) in [(3.7e-4, 1.0), (1e36, 2.0f32.powi(-20))] {
            let (mut x, mut w) = (input(3, cols), matrix(rows, cols, None));
            x.data.iter_mut().for_each(|v| *v *= size);
            w.scale = scale;
            let y = linear_nvfp4_rows(&x, &w);
            for n in 0..rows {
                let (c, s) = w.parts(w.codes.bytes(), w.scales.bytes(), n);
                let mut row = vec![0.0; cols];
                widen(c, s, &mut row);
                for v in &mut row {
                    *v = f32::from_bits(v.to_bits() & 0xffff_0000);
                }
                for t in 0..x.rows {
                    let (got, want) = (bf16_round(dot(x.row(t), &row) * w.scale), y.row(t)[n]);
                    assert!(got.is_finite(), "token {t} row {n}: {got}");
                    assert_eq!(got.to_bits(), want.to_bits(), "token {t} row {n}");
                }
            }
        }
    }

    /// The bound the W4A4 product rests on: the largest block dot and any two
    /// scales multiply without rounding.
    #[test]
    fn a_blocks_contribution_is_exact() {
        for quarters in [1u32, 1151, 2303, 2304] {
            let d = quarters as f32 / 4.0;
            for a in 0..0x7fu8 {
                for b in 0..0x7fu8 {
                    let (a, b) = (fp8_e4m3_to_f32(a), fp8_e4m3_to_f32(b));
                    assert_eq!((d * (a * b)) as f64, d as f64 * a as f64 * b as f64);
                }
            }
        }
        assert_eq!(block_dot(&[6.0; 16], &[-6.0; 16]), -576.0);
    }

    /// Both products against the same sums in f64: equal up to the f32
    /// accumulation and the BF16 rounding.
    #[test]
    fn products_match_the_decoded_values() {
        let (rows, cols) = (70, 288);
        let x = input(3, cols);
        for scale in [None, Some(2.0f32 / 2688.0)] {
            let w = matrix(rows, cols, scale);
            let y = linear_nvfp4_rows(&x, &w);
            for t in 0..x.rows {
                let real: Vec<f64> = match scale {
                    None => x.row(t).iter().map(|&v| v as f64).collect(),
                    Some(s) => {
                        let (mut c, mut b) = (vec![0.0; cols], vec![0.0; cols / BLOCK]);
                        quantise_input(x.row(t), s, &mut c, &mut b);
                        let at = |j: usize| c[j] as f64 * b[j / BLOCK] as f64 * s as f64;
                        (0..cols).map(at).collect()
                    }
                };
                let alone = linear_nvfp4_rows(&x.select_rows(&[t]), &w);
                assert_eq!(alone.data, y.row(t), "token {t} alone");
                for n in 0..rows {
                    let (c, s) = w.parts(w.codes.bytes(), w.scales.bytes(), n);
                    let mut codes = vec![0.0; cols];
                    decode(c, &mut codes);
                    let value = |j: usize| codes[j] as f64 * fp8_e4m3_to_f32(s[j / BLOCK]) as f64;
                    let terms = (0..cols).map(|j| real[j] * value(j) * w.scale as f64);
                    let (sum, size) = terms.fold((0.0, 0.0), |(s, m), v| (s + v, m + f64::abs(v)));
                    let got = y.row(t)[n] as f64;
                    assert!(
                        (got - sum).abs() <= sum.abs() / 250.0 + size * 1e-6,
                        "token {t} row {n}: {got} vs {sum}"
                    );
                }
            }
        }
    }

    /// Blocks sum in the pinned order: blocks 0 and 16 share a partial sum and
    /// cancel before a block 2^29 times smaller joins them.
    #[test]
    fn blocks_sum_in_the_pinned_order() {
        let cols = 32 * BLOCK;
        let mut w = matrix(1, cols, Some(2.0 / 2688.0));
        let mut codes = vec![0u8; cols / 2];
        let mut scales = vec![0x38u8; cols / BLOCK];
        // 1, 1 and -1 at the first column of blocks 0, 1 and 16; E4M3's
        // largest scale, 448, around its least, 2^-9.
        (codes[0], codes[8], codes[128]) = (0x2, 0x2, 0xa);
        (scales[0], scales[1], scales[16]) = (0x7e, 0x01, 0x7e);
        w.codes = Stored::Owned(Arc::new(codes));
        w.scales = Stored::Owned(Arc::new(scales));
        let mut x = Matrix::zeros(1, cols);
        (x.data[0], x.data[16], x.data[256]) = (2.0, 2.0 / 4096.0, 2.0);
        let y = linear_nvfp4_rows(&x, &w).data[0];
        assert!(y > 0.0, "the small block is lost: {y}");
    }

    /// A quantised input stays within half a code step of the real one, a
    /// block over the calibrated range saturates, and a zero block is zero.
    #[test]
    fn inputs_quantise_to_their_blocks() {
        let mut x = input(1, 64).data;
        x[16..32].fill(-0.0);
        // Too small for the least block scale.
        x[20] = 1e-12;
        x[40] = 100.0;
        let s = 3.0f32 / 2688.0;
        let (mut c, mut b) = (vec![1.0; 64], vec![1.0; 4]);
        quantise_input(&x, s, &mut c, &mut b);
        assert_eq!(b[1].to_bits(), 0);
        assert!(c[16..32].iter().all(|v| *v == 0.0));
        assert_eq!((b[2], c[40]), (448.0, 6.0));
        for j in (0..16).chain(48..64) {
            let block = &x[j / 16 * 16..][..16];
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!((c[j] * b[j / 16] * s - x[j]).abs() <= amax / 5.0, "{j}");
        }
    }
}
