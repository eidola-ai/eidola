//! The cases: a Muse kernel against the model crate's function for it, bit for bit.

use eidola_engine::sampling::{SamplingParams, Stream, uniform};
use eidola_engine_cpu::muse::seeded_path;
use eidola_engine_cuda::cutlass::nvfp4::{pack_scales, scale_bytes};
use eidola_engine_cuda::muse::abi::*;
use eidola_engine_cuda::muse::kernels::Launch;
use eidola_engine_cuda::qwen::abi::{self as qwen_abi, GATE_SIGMOID, GATE_SWIGLU, NormParams};
use eidola_engine_model::Matrix;
use eidola_engine_model::attention::{apply_rope, attend, inv_freq_of, rope_cos_sin};
use eidola_engine_model::linear::{Bf16Matrix, Stored, linear_bf16_rows};
use eidola_engine_model::muse::DraftBlock;
use eidola_engine_model::muse::drafter::{convolve, top_k};
use eidola_engine_model::muse::forward::{cap_logit, residual_add, rms_norm, rms_norm_rows};
use eidola_engine_model::muse::nvfp4::{Nvfp4Matrix, linear_nvfp4_rows, quantise_input};
use eidola_engine_model::muse::weights::ConvWeights;
use eidola_engine_model::numeric::{E2M1_VALUES, fp8_e4m3_to_f32};
use eidola_engine_model::rounding::{bf16_round, sigmoid32, silu32};
use eidola_engine_model::tensor::dot;

use super::{HostRig, Rig, get, put};

/// The model's multiplier, cap and query scale.
const MULTIPLIER: f32 = 0.196_116_13;
const CAP: f32 = 20.0;
const QK_SCALE: f32 = 3.87;

/// `splitmix64`.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A BF16 value of either sign whose magnitude spans `2^-span .. 1`, times `size`.
    pub fn value(&mut self, size: f32, span: u32) -> f32 {
        let r = self.next();
        let m = 1.0 + (r & 0x7f) as f32 / 128.0;
        let e = -(((r >> 8) % u64::from(span)) as i32) - 1;
        let s = if r >> 63 == 1 { -1.0 } else { 1.0 };
        bf16_round(s * m * 2f32.powi(e) * size)
    }
    pub fn matrix(&mut self, rows: usize, cols: usize, size: f32, span: u32) -> Matrix {
        let data = (0..rows * cols).map(|_| self.value(size, span)).collect();
        Matrix::from_vec(rows, cols, data)
    }
}

pub fn bits(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|v| {
            assert_eq!(v.to_bits() & 0xffff, 0, "{v} is not BF16");
            (v.to_bits() >> 16) as u16
        })
        .collect()
}

fn same<T: PartialEq + std::fmt::Debug>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
        panic!(
            "{what}: {n} differ, first at {i}: {:?}, want {:?}",
            got[i], want[i]
        );
    }
}

/// E2M1 values to the stored codes, two a byte with the low nibble first.
fn pack_codes(v: &[f32]) -> Vec<u8> {
    let code = |v: f32| {
        (0..16u8)
            .find(|c| E2M1_VALUES[*c as usize].to_bits() == v.to_bits())
            .expect("an E2M1 value")
    };
    v.chunks(2).map(|p| code(p[0]) | code(p[1]) << 4).collect()
}

fn e4m3_code(v: f32) -> u8 {
    (0..0x7f)
        .find(|c| fp8_e4m3_to_f32(*c) == v)
        .expect("a scale")
}

/// The reference's codes and scales of `x`, as stored and as the GEMM loads them.
pub fn quantised(x: &Matrix, input_scale: f32) -> (Vec<u8>, Vec<u8>) {
    let (mut codes, mut scales) = (Vec::new(), Vec::new());
    for r in 0..x.rows {
        let (mut c, mut s) = (vec![0.0; x.cols], vec![0.0; x.cols / 16]);
        quantise_input(x.row(r), input_scale, &mut c, &mut s);
        codes.extend(pack_codes(&c));
        scales.extend(s.into_iter().map(e4m3_code));
    }
    let scales = pack_scales(&scales, x.rows as u32, x.cols as u32).expect("scales");
    (codes, scales)
}

/// The quantiser's launch over `x`, and its codes and scales.
pub fn run_quant(rig: &dyn Rig, x: &Matrix, gate: Option<&Matrix>, s: f32) -> (Vec<u8>, Vec<u8>) {
    let (rows, k) = (x.rows as u32, x.cols as u32);
    let n = scale_bytes(rows, k) as usize;
    let codes = put(rig, &vec![0x5au8; x.rows * x.cols / 2]);
    // The layout's unused rows stay as they were: zeros, as `pack_scales` leaves them.
    let scales = put(rig, &vec![0u8; n]);
    let gain = 1.0 / s;
    rig.run(&Launch::Quant(&QuantParams {
        x: put(rig, &bits(&x.data)),
        gate: gate.map_or(0, |g| put(rig, &bits(&g.data))),
        codes,
        scales,
        gain,
        back: 1.0 / gain,
        rows,
        k,
        x_stride: k,
        reserved: 0,
    }));
    (get(rig, codes, x.rows * x.cols / 2), get(rig, scales, n))
}

fn check_quant(rig: &dyn Rig, what: &str, x: &Matrix, s: f32) {
    let (codes, scales) = run_quant(rig, x, None, s);
    let want = quantised(x, s);
    same(&format!("{what}: scales under {s}"), &scales, &want.1);
    same(&format!("{what}: codes under {s}"), &codes, &want.0);
}

/// Calibrated scales of the released model's size, and round ones.
const INPUT_SCALES: [f32; 6] = [0.001_953_125, 7.4e-4, 0.0123, 0.3, 1.0, 2.9e-5];

/// Rows at every count around the layout's 32 and 128, each value span.
pub fn quant(rig: &dyn Rig) {
    let mut rng = Rng(1);
    for (rows, k) in [
        (1, 64),
        (31, 128),
        (33, 192),
        (127, 64),
        (129, 320),
        (300, 128),
    ] {
        for (i, s) in INPUT_SCALES.into_iter().enumerate() {
            let x = rng.matrix(rows, k, 2688.0 * s, 4 + 5 * i as u32);
            check_quant(rig, "random", &x, s);
        }
    }
    // A zero block, a lone value, and blocks whose scale underflows or saturates.
    let mut x = Matrix::zeros(4, 64);
    x.row_mut(1)[17] = -3.0;
    x.row_mut(2).fill(f32::from_bits(0x0080_0000));
    x.row_mut(3).fill(bf16_round(1e30));
    for s in INPUT_SCALES {
        check_quant(rig, "edges", &x, s);
    }
}

/// Every largest value a block can have from 2^-31 to 2^9, under input scales where a
/// division by six and a product with a sixth part somewhere: one of them is a released
/// layer's.
pub fn quant_sixths(rig: &dyn Rig) {
    let data = (0x3000u32..0x4400).flat_map(|b| [f32::from_bits(b << 16); 16]);
    let x = Matrix::from_vec(640, 128, data.collect());
    for s in [0x3d3a_aaab, 0x3daa_aaac, 0x3e5d_ddde, 0x3f2f_3cf4] {
        check_quant(rig, "sixths", &x, f32::from_bits(s));
    }
}

/// Every BF16 magnitude up to a block's largest, under each largest of one exponent, both
/// signs: with them every tie a division decides. Returns how many values sat exactly
/// between two codes, where an approximate reciprocal may choose the other.
pub fn quant_sweep(rig: &dyn Rig, scales: &[f32], exponents: std::ops::Range<i32>) -> usize {
    let mut ties = 0;
    for &s in scales {
        for e in exponents.clone() {
            let mut data = Vec::new();
            for m in 0..128u32 {
                let top = f32::from_bits(((127 + e).cast_unsigned() << 23) | (m << 16));
                // Six exponents under it: below them every code is 0.
                let low = top.to_bits().saturating_sub(6 << 23) >> 16;
                let values: Vec<u32> = (low..=top.to_bits() >> 16).collect();
                for (i, c) in values.chunks(15).enumerate() {
                    data.push(top);
                    data.extend((0..15).map(|j| {
                        let v = f32::from_bits(c.get(j).copied().unwrap_or(0) << 16);
                        if (i + j) % 2 == 0 { v } else { -v }
                    }));
                }
            }
            data.resize(data.len().next_multiple_of(128), 0.0);
            let x = Matrix::from_vec(data.len() / 128, 128, data);
            check_quant(rig, "sweep", &x, s);
            let (mut c, mut b) = (vec![0.0; 128], vec![0.0; 8]);
            let back = 1.0 / (1.0 / s);
            for r in 0..x.rows {
                quantise_input(x.row(r), s, &mut c, &mut b);
                for (j, v) in x.row(r).iter().enumerate() {
                    let q = v.abs() * (1.0 / (b[j / 16] * back));
                    ties += usize::from([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].contains(&q));
                }
            }
        }
    }
    ties
}

/// A BF16 pattern's value.
fn of_bits(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Both gates at every BF16 value, by our kernel and by Qwen's: beside ones, where the
/// function itself is stored, and beside random values. Rows lie apart, as the executor's.
/// Every value that differs is printed before the case fails.
pub fn gates(rig: &dyn Rig) {
    let (rows, width, stride) = (64u32, 1024u32, 1536usize);
    let mut rng = Rng(2);
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let apart = |v: &[u16]| -> Vec<u16> {
        let rows = v.chunks(width as usize);
        rows.flat_map(|r| r.iter().copied().chain(vec![0x4242; stride - r.len()]))
            .collect()
    };
    let ones = vec![0x3f80u16; all.len()];
    let random = bits(&rng.matrix(1, all.len(), 64.0, 30).data);
    let mut wrong = 0;
    for silu in [false, true] {
        for a in [&ones, &random] {
            let (da, dg) = (put(rig, &apart(a)), put(rig, &apart(&all)));
            let out = put(rig, &vec![0u16; all.len()]);
            rig.run(&Launch::Gate(&GateParams {
                a: da,
                g: dg,
                out,
                rows,
                width,
                a_stride: stride as u32,
                g_stride: stride as u32,
                out_stride: width,
                silu: u32::from(silu),
            }));
            let qwen = put(rig, &vec![0u16; all.len()]);
            rig.gate(&qwen_abi::GateParams {
                a: da,
                g: dg,
                out: qwen,
                rows,
                width,
                a_stride: stride as u32,
                g_stride: stride as u32,
                out_stride: width,
                unit: width,
                g_unit_stride: width,
                kind: if silu { GATE_SWIGLU } else { GATE_SIGMOID },
            });
            let got = get::<u16>(rig, out, all.len());
            let qwen = get::<u16>(rig, qwen, all.len());
            for (i, g) in all.iter().enumerate() {
                let (got, qwen, g) = (of_bits(got[i]), of_bits(qwen[i]), of_bits(*g));
                let f = if silu { silu32(g) } else { sigmoid32(g) };
                let want = bf16_round(of_bits(a[i]) * bf16_round(f));
                // The one input at which the reference divides an infinity by another.
                if silu && g == f32::NEG_INFINITY {
                    assert!(want.is_nan() && got == 0.0);
                    continue;
                }
                let same = |v: f32| v.to_bits() == want.to_bits() || (v.is_nan() && want.is_nan());
                if !(same(got) && same(qwen)) {
                    wrong += 1;
                    let (a, g) = (of_bits(a[i]), g.to_bits() >> 16);
                    println!(
                        "silu {silu}, gate {g:#06x}, value {a:e}: {got:e}, Qwen's {qwen:e}, want {want:e}"
                    );
                }
            }
        }
    }
    assert_eq!(wrong, 0, "gates that differ, listed above");
}

/// The SwiGLU before the quantiser, in the one kernel: random rows, and a gate of every
/// finite BF16 value.
pub fn swiglu(rig: &dyn Rig) {
    let mut rng = Rng(2);
    let all = (0..=u16::MAX).map(of_bits);
    let finite: Vec<f32> = all.map(|v| if v.is_finite() { v } else { 0.0 }).collect();
    let some = (
        rng.matrix(130, 256, 4.0, 12),
        rng.matrix(130, 256, 16.0, 12),
    );
    let every = (
        rng.matrix(64, 1024, 1.0, 3),
        Matrix::from_vec(64, 1024, finite),
    );
    for ((u, g), s) in [(some, 0.0021), (every, 0.03)] {
        let mut y = u.clone();
        for (y, &g) in y.data.iter_mut().zip(&g.data) {
            *y = bf16_round(bf16_round(silu32(g)) * *y);
        }
        let (codes, scales) = run_quant(rig, &u, Some(&g), s);
        let want = quantised(&y, s);
        same("swiglu scales", &scales, &want.1);
        same("swiglu codes", &codes, &want.0);
    }
}

/// `n` BF16 values of any bits: every value in a shuffled order, over and over, so that
/// blocks hold NaNs, infinities and numbers of any size; with `calm`, one in 64 of them and
/// the rest within a few doublings of 1.
fn any_bits(rng: &mut Rng, n: usize, calm: bool) -> Vec<u16> {
    let near = bits(&rng.matrix(1, n, 8.0, 12).data);
    (near.into_iter().enumerate())
        .map(|(i, near)| {
            // An odd multiplier permutes the 65,536 values.
            let any = (i as u32).wrapping_mul(40_503).wrapping_add(i as u32 >> 16) as u16;
            if calm && any % 64 != 7 { near } else { any }
        })
        .collect()
}

/// The quantiser's two forms, one on `rig` and the reference on the host, over rows of `k`.
fn quant_pair(rig: &dyn Rig, host: &HostRig, x: &[u16], gate: Option<&[u16]>, k: usize, s: f32) {
    let rows = x.len() / k;
    let bytes = scale_bytes(rows as u32, k as u32) as usize;
    let gain = 1.0 / s;
    let run = |reference: bool| {
        let rig = if reference { host as &dyn Rig } else { rig };
        let codes = put(rig, &vec![0x5au8; x.len() / 2]);
        let scales = put(rig, &vec![0u8; bytes]);
        let p = QuantParams {
            x: put(rig, x),
            gate: gate.map_or(0, |g| put(rig, g)),
            codes,
            scales,
            gain,
            back: 1.0 / gain,
            rows: rows as u32,
            k: k as u32,
            x_stride: k as u32,
            reserved: 0,
        };
        if reference {
            host.run_reference(&Launch::Quant(&p));
        } else {
            rig.run(&Launch::Quant(&p));
        }
        let codes = get::<u8>(rig, codes, x.len() / 2);
        (codes, get::<u8>(rig, scales, bytes))
    };
    let (got, want) = (run(false), run(true));
    same("codes of the two forms", &got.0, &want.0);
    same("scales of the two forms", &got.1, &want.1);
}

/// The joined norms' two forms, as [`quant_pair`], into rows and into codes. The buffers hold
/// a row more than the launch takes, which must stay as it was.
fn norms_pair(rig: &dyn Rig, host: &HostRig, x: &[u16], h: &[u16], weights: &[Vec<f32>; 2]) {
    let n = weights[0].len();
    let rows = x.len() / n - 1;
    let bytes = scale_bytes(rows as u32, n as u32) as usize;
    for quantise in [false, true] {
        let run = |reference: bool| {
            let rig = if reference { host as &dyn Rig } else { rig };
            let [dx, dh] = [x, h].map(|v| put(rig, v));
            let codes = put(rig, &vec![0x5au8; x.len() / 2]);
            let scales = put(rig, &vec![0u8; bytes]);
            let gain = 1.0 / 0.0123f32;
            let p = NormsParams {
                x: dx,
                x_weight: put(rig, &weights[0]),
                h: dh,
                h_weight: put(rig, &weights[1]),
                out: if quantise { 0 } else { dx },
                codes: if quantise { codes } else { 0 },
                scales: if quantise { scales } else { 0 },
                x_eps: 1e-8,
                h_eps: 1e-5,
                gain,
                back: 1.0 / gain,
                rows: rows as u32,
                n: n as u32,
            };
            if reference {
                host.run_reference(&Launch::Norms(&p));
            } else {
                rig.run(&Launch::Norms(&p));
            }
            let rows = [dx, dh].map(|a| get::<u16>(rig, a, x.len()));
            let bytes = [(codes, x.len() / 2), (scales, bytes)];
            (rows, bytes.map(|(a, n)| get::<u8>(rig, a, n)))
        };
        let (got, want) = (run(false), run(true));
        for i in 0..2 {
            same("rows of the two forms", &got.0[i], &want.0[i]);
            same("bytes of the two forms", &got.1[i], &want.1[i]);
        }
    }
}

/// The quantiser on `rig` beside its reference form on the host: every value as the gate
/// under numbers, NaNs and infinities, and as the input, calm and not.
pub fn quant_forms(rig: &dyn Rig, host: &HostRig) {
    let mut rng = Rng(21);
    let k = 2048;
    let n = 64 * k;
    let of = [
        (0..n).map(|i| i as u16).collect(),
        any_bits(&mut rng, n, false),
        any_bits(&mut rng, n, true),
        bits(&rng.matrix(1, n, 8.0, 12).data),
    ];
    for s in INPUT_SCALES {
        for x in &of {
            quant_pair(rig, host, x, None, k, s);
            for gate in &of {
                quant_pair(rig, host, x, Some(gate), k, s);
            }
        }
    }
}

/// The joined norms on `rig` beside their reference form on the host: rows of numbers from
/// the smallest to the largest, rows with a NaN or an infinity, and rows of any bits; few
/// rows, which the reference form's own kernel takes, then one a block and two.
pub fn norms_forms(rig: &dyn Rig, host: &HostRig) {
    let mut rng = Rng(22);
    for (rows, n) in [
        (1usize, 6656usize),
        (7, 6656),
        (148, 192),
        (149, 6656),
        (1184, 64),
        (1185, 64),
        (1250, 192),
    ] {
        let weights = [0, 1].map(|_| rng.matrix(1, n, 2.0, 5).data);
        let mut row = |i: usize| -> Vec<u16> {
            let mut v = bits(&rng.matrix(1, n, 8.0, 12).data);
            match i % 7 {
                // Squares that vanish or fall under the smallest normal, and that overflow.
                0 => v.iter_mut().for_each(|b| *b = *b & 0x80ff | 0x1f00),
                1 => v.iter_mut().for_each(|b| *b &= 0x80ff),
                2 => v.iter_mut().for_each(|b| *b = *b & 0x80ff | 0x5f00),
                3 => v[n / 3] = 0xffc1,
                4 => v[n / 2] = 0x7f80,
                5 => v = any_bits(&mut rng, n, false),
                _ => {}
            }
            v
        };
        let x: Vec<u16> = (0..=rows).flat_map(&mut row).collect();
        let h: Vec<u16> = (0..=rows).flat_map(|i| row(i / 7)).collect();
        norms_pair(rig, host, &x, &h, &weights);
    }
}

/// Both over the reference's own states of the released model (`file`, as
/// `released_layers_from_the_references_inputs` reads it): each layer's MLP products through
/// the quantiser, and its two outputs through the joined norms.
pub fn states_forms(rig: &dyn Rig, host: &HostRig, file: std::path::PathBuf) {
    let states = eidola_engine_model::WeightSet::open_files(&[file]).expect("the states");
    let mut rng = Rng(23);
    let weights = [0, 1].map(|_| rng.matrix(1, 6656, 2.0, 2).data);
    let mut layers = 0;
    for i in (0..52).filter(|i| states.contains(&format!("L{i}.in"))) {
        let get = |name: &str| {
            let name = format!("L{i}.{name}");
            bits(&states.get(&name).expect(&name).to_f32(&name).expect(&name))
        };
        let [up, gate] = ["up_proj", "gate_proj"].map(get);
        for s in INPUT_SCALES {
            quant_pair(rig, host, &up, Some(&gate), 19_968, s);
        }
        let [stream, attention, mlp] = ["in", "o_proj", "down_proj"].map(get);
        for x in [attention, mlp] {
            // The rows over and over, so that two share a block.
            norms_pair(rig, host, &x.repeat(6), &stream.repeat(6), &weights);
        }
        layers += 1;
    }
    assert!(layers > 0, "no layer in the states");
}

/// The join of two layers in one launch, against the model crate and against the
/// launches it stands for: widths to the model's own, into rows and into codes.
pub fn joins(rig: &dyn Rig) {
    let mut rng = Rng(16);
    // Few rows; more, one a block; and two a block, the last block one.
    for (rows, n) in [
        (3usize, 64usize),
        (37, 1664),
        (5, 6656),
        (150, 1664),
        (1301, 128),
    ] {
        let weights = [rng.matrix(1, n, 2.0, 5).data, rng.matrix(1, n, 2.0, 5).data];
        let (mut x, mut h) = (rng.matrix(rows, n, 8.0, 20), rng.matrix(rows, n, 8.0, 20));
        // A row of zeros, and rows whose mean square is of epsilon's size.
        x.row_mut(0).fill(0.0);
        x.row_mut(1)
            .iter_mut()
            .for_each(|v| *v = bf16_round(*v * 1e-5));
        h.row_mut(2)
            .iter_mut()
            .for_each(|v| *v = bf16_round(*v * 1e-4));
        let (x_eps, h_eps, s) = (1e-8, 1e-5, 0.0123f32);
        let gain = 1.0 / s;
        let (rows32, n32) = (rows as u32, n as u32);
        let of = [put(rig, &weights[0]), put(rig, &weights[1])];
        let y = rms_norm_rows(x.clone(), Some(&weights[0]), x_eps);
        let mut stream = h.clone();
        residual_add(&mut stream, &y);
        let want = rms_norm_rows(stream.clone(), Some(&weights[1]), h_eps);

        let plain = NormParams {
            rows: rows32,
            units: 1,
            n: n32,
            x_stride: n32,
            add_stride: n32,
            out_stride: n32,
            ..NormParams::default()
        };
        let (b, out) = (put(rig, &bits(&x.data)), put(rig, &bits(&h.data)));
        let apart = put(rig, &vec![0u16; rows * n]);
        rig.norm(&NormParams {
            x: b,
            weight: of[0],
            out: b,
            eps: x_eps,
            ..plain
        });
        rig.norm(&NormParams {
            x: out,
            add: b,
            weight: of[1],
            out: apart,
            eps: h_eps,
            ..plain
        });
        same(
            "launches",
            &get::<u16>(rig, apart, rows * n),
            &bits(&want.data),
        );

        for quantise in [false, true] {
            let (dx, dh) = (put(rig, &bits(&x.data)), put(rig, &bits(&h.data)));
            let codes = put(rig, &vec![0x5au8; rows * n / 2]);
            let bytes = scale_bytes(rows32, n32) as usize;
            let scales = put(rig, &vec![0u8; bytes]);
            let p = NormsParams {
                x: dx,
                x_weight: of[0],
                h: dh,
                h_weight: of[1],
                // In place, as the executor's.
                out: dx,
                codes: 0,
                scales: 0,
                x_eps,
                h_eps,
                gain: 0.0,
                back: 0.0,
                rows: rows32,
                n: n32,
            };
            rig.run(&Launch::Norms(&if quantise {
                NormsParams {
                    out: 0,
                    codes,
                    scales,
                    gain,
                    back: 1.0 / gain,
                    ..p
                }
            } else {
                p
            }));
            same(
                "stream",
                &get::<u16>(rig, dh, rows * n),
                &bits(&stream.data),
            );
            if quantise {
                let want = quantised(&want, s);
                same("join scales", &get(rig, scales, bytes), &want.1);
                same("join codes", &get(rig, codes, rows * n / 2), &want.0);
                same("join input", &get::<u16>(rig, dx, rows * n), &bits(&x.data));
            } else {
                same("join", &get::<u16>(rig, dx, rows * n), &bits(&want.data));
            }
        }
    }
}

/// The model's norms and residual add, over its own width, by Qwen's kernel.
pub fn norms(rig: &dyn Rig) {
    let mut rng = Rng(3);
    let (rows, n) = (5, 6656);
    let w = rng.matrix(1, n, 2.0, 5).data;
    let ones = vec![1.0f32; n];
    for (eps, weight, add) in [
        (1e-5, Some(&w), true),
        (1e-8, Some(&w), false),
        (1e-5, None, false),
    ] {
        let mut h = rng.matrix(rows, n, 8.0, 20);
        // A row whose mean square is of epsilon's size.
        h.row_mut(1)
            .iter_mut()
            .for_each(|v| *v = bf16_round(*v * 1e-4));
        let y = rng.matrix(rows, n, 1.0, 20);
        let (x, out) = (put(rig, &bits(&h.data)), put(rig, &vec![0u16; rows * n]));
        rig.norm(&NormParams {
            x,
            add: if add { put(rig, &bits(&y.data)) } else { 0 },
            weight: put(rig, weight.unwrap_or(&ones)),
            out,
            rows: rows as u32,
            units: 1,
            n: n as u32,
            x_stride: n as u32,
            add_stride: n as u32,
            out_stride: n as u32,
            eps,
            ..NormParams::default()
        });
        if add {
            residual_add(&mut h, &y);
        }
        same("residual", &get::<u16>(rig, x, rows * n), &bits(&h.data));
        let want = rms_norm_rows(h, weight.map(|w| &w[..]), eps);
        same("norm", &get::<u16>(rig, out, rows * n), &bits(&want.data));
    }
}

/// The exact attention: rows over ranges of a paged pool, ending past their own position
/// as a draft block's do, through tables whose pages are in no order.
pub fn attention(rig: &dyn Rig) {
    let mut rng = Rng(14);
    let (d, nq, nkv, bs, layers, layer) = (128usize, 4usize, 2usize, 5usize, 3usize, 1usize);
    let (width, blocks, keys) = (nkv * d, 9usize, 31usize);
    let pool = rng.matrix(blocks * layers * 2 * bs, width, 2.0, 8);
    let table = [7u32, 3, 8, 1, 2, 5, 4];
    // (first, last) visible keys.
    let rows = [
        (0usize, 0usize),
        (0, 30),
        (4, 20),
        (5, 5),
        (13, 29),
        (30, 30),
    ];
    let q = rng.matrix(rows.len(), nq * d, 4.0, 8);
    let out = put(rig, &vec![0u16; rows.len() * nq * d]);
    let of = |f: fn(&(usize, usize)) -> usize| -> Vec<u32> {
        rows.iter().map(|r| f(r) as u32).collect()
    };
    let scale = (d as f32).powf(-0.5);
    rig.run(&Launch::Attn(&AttnParams {
        all: eidola_engine_cuda::qwen::abi::AttnParams {
            q: put(rig, &bits(&q.data)),
            pool: put(rig, &bits(&pool.data)),
            tables: put(rig, &table.repeat(rows.len())),
            positions: put(rig, &of(|r| r.1)),
            out,
            scores: put(rig, &vec![0f32; rows.len() * nq * keys]),
            rows: rows.len() as u32,
            q_heads: nq as u32,
            kv_heads: nkv as u32,
            head_dim: d as u32,
            q_stride: (nq * d) as u32,
            q_head_stride: d as u32,
            out_stride: (nq * d) as u32,
            table_stride: table.len() as u32,
            layer: layer as u32,
            layers: layers as u32,
            block_size: bs as u32,
            score_stride: keys as u32,
            key_first: 999,
            scale,
        },
        first: put(rig, &of(|r| r.0)),
    }));
    let kv = |x: usize, g: usize, values: bool| -> &[f32] {
        let row = ((table[x / bs] as usize * layers + layer) * 2 + usize::from(values)) * bs;
        &pool.row(row + x % bs)[g * d..(g + 1) * d]
    };
    let mut want = Matrix::zeros(rows.len(), nq * d);
    for (r, &(first, last)) in rows.iter().enumerate() {
        for h in 0..nq {
            let g = h / (nq / nkv);
            let of = |values| -> Vec<&[f32]> { (first..=last).map(|x| kv(x, g, values)).collect() };
            let head = h * d..(h + 1) * d;
            attend(
                &q.row(r)[head.clone()],
                &of(false),
                &of(true),
                scale,
                &mut want.row_mut(r)[head],
            );
        }
    }
    let got = get::<u16>(rig, out, rows.len() * nq * d);
    same("attention", &got, &bits(&want.data));
}

/// Query and key heads of the model and the drafter.
pub fn heads(rig: &dyn Rig) {
    let mut rng = Rng(4);
    let inv_freq = inv_freq_of(500_000.0, 128);
    let w = rng.matrix(1, 128, 2.0, 5).data;
    // Out of order, repeated, and past the released context.
    let positions: Vec<u32> = (0..37)
        .map(|r| [0, 5, 2047, 2048, 262_143][r % 5])
        .collect();
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    let table: Vec<u32> = [0, 5, 2047, 2048, 262_143].into();
    for &p in &table {
        let (c, s) = rope_cos_sin(&inv_freq, p as usize);
        cos.extend(&c[..64]);
        sin.extend(&s[..64]);
    }
    let at: Vec<u32> = (0..37).map(|r| r % 5).collect();
    for (rows, heads, weight, scale, rotated) in [
        (37, 32, false, QK_SCALE, true),
        (37, 2, false, 0.0, true),
        (3, 32, false, QK_SCALE, false),
        (1, 2, false, 0.0, false),
        (9, 52, true, 0.0, true),
    ] {
        let x = rng.matrix(rows, heads * 128, 4.0, 20);
        let out = put(rig, &vec![0u16; rows * heads * 128]);
        rig.run(&Launch::Heads(&HeadsParams {
            x: put(rig, &bits(&x.data)),
            out,
            weight: if weight { put(rig, &w) } else { 0 },
            cos: if rotated { put(rig, &bits(&cos)) } else { 0 },
            sin: if rotated { put(rig, &bits(&sin)) } else { 0 },
            positions: if rotated { put(rig, &at) } else { 0 },
            rows: rows as u32,
            heads: heads as u32,
            x_stride: heads as u32 * 128,
            out_stride: heads as u32 * 128,
            eps: 1e-5,
            scale,
        }));
        let mut want = x;
        for (r, &position) in positions.iter().enumerate().take(rows) {
            let (c, s) = rope_cos_sin(&inv_freq, position as usize);
            for h in want.row_mut(r).chunks_exact_mut(128) {
                rms_norm(h, weight.then_some(&w[..]), 1e-5);
                if scale != 0.0 {
                    h.iter_mut().for_each(|v| *v = bf16_round(*v * scale));
                }
                if rotated {
                    apply_rope(h, &c, &s);
                }
            }
        }
        same(
            "heads",
            &get::<u16>(rig, out, rows * heads * 128),
            &bits(&want.data),
        );
    }
}

/// Every BF16 logit, NaNs by being NaNs.
pub fn cap(rig: &dyn Rig) {
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let logits = put(rig, &all);
    rig.run(&Launch::Cap(&CapParams {
        logits,
        multiplier: MULTIPLIER,
        cap: CAP,
        rows: 4,
        n: 1 << 14,
        stride: 1 << 14,
        reserved: 0,
    }));
    for (b, got) in all.iter().zip(get::<u16>(rig, logits, 1 << 16)) {
        let got = f32::from_bits(u32::from(got) << 16);
        let want = cap_logit(f32::from_bits(u32::from(*b) << 16), MULTIPLIER, CAP);
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{b:#06x}: {got}, want {want}"
        );
    }
}

/// Two blocks of 16 rows, both sides: a row reads its own block's alone.
pub fn conv(rig: &dyn Rig) {
    let mut rng = Rng(5);
    let (block, width, taps, groups) = (16, 1664, 4, 8);
    let x = rng.matrix(2 * block, width, 4.0, 12);
    let c = rng.matrix(2 * block, 2 * taps * groups, 1.0, 8);
    // The base is F32, not BF16.
    let base: Vec<f32> = (0..2 * taps * width)
        .map(|_| rng.value(1.0, 8) * 1.000_123)
        .collect();
    let w = ConvWeights {
        base,
        projection: bf16_matrix(&Matrix::zeros(1, 1)),
    };
    for side in 0..2 {
        let out = put(rig, &vec![0u16; 2 * block * width]);
        rig.run(&Launch::Conv(&ConvParams {
            x: put(rig, &bits(&x.data)),
            coefficients: put(rig, &bits(&c.data)),
            base: put(rig, &w.base),
            out,
            rows: 2 * block as u32,
            width: width as u32,
            taps: taps as u32,
            groups: groups as u32,
            side: side as u32,
            block: block as u32,
        }));
        let got = get::<u16>(rig, out, 2 * block * width);
        for (b, got) in got.chunks(block * width).enumerate() {
            let rows: Vec<usize> = (b * block..(b + 1) * block).collect();
            let want = convolve(&x.select_rows(&rows), &w, &c.select_rows(&rows), side, taps);
            same("convolution", got, &bits(&want.data));
        }
    }
}

fn bf16_matrix(m: &Matrix) -> Bf16Matrix {
    Bf16Matrix {
        rows: m.rows,
        cols: m.cols,
        data: Stored::Owned(std::sync::Arc::new(
            bits(&m.data).iter().flat_map(|b| b.to_le_bytes()).collect(),
        )),
    }
}

/// Candidates over widths that do and do not fill the threads, with ties, signed zeros,
/// infinities and NaNs of both signs among them.
pub fn top(rig: &dyn Rig) {
    let mut rng = Rng(6);
    for (n, span) in [
        (16, 1),
        (17, 20),
        (127, 3),
        (2048, 2),
        (2051, 1),
        (30_011, 12),
        (202_043, 9),
    ] {
        let (rows, stride) = (7, (n as usize).next_multiple_of(8));
        let mut l = rng.matrix(rows, stride, 30.0, span);
        for (i, v) in [
            0.0,
            -0.0,
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]
        .into_iter()
        .enumerate()
        {
            l.row_mut(1)[i * 2] = v;
        }
        l.row_mut(2).fill(-0.0);
        l.row_mut(2)[n as usize - 1] = 0.0;
        // Falling and rising, equal runs among them, and a row whose best all lie in one
        // thread's share, or in the vectors of a few.
        for i in 0..n as usize {
            l.row_mut(3)[i] = bf16_round(-(i as f32));
            l.row_mut(4)[i] = bf16_round(i as f32);
            let own = i % 2048 < 8;
            l.row_mut(5)[i] += if own { 64.0 } else { 0.0 };
            l.row_mut(6)[i] += if i % 2048 < 24 && i < 4096 { 64.0 } else { 0.0 };
        }
        for r in [5, 6] {
            l.row_mut(r).iter_mut().for_each(|v| *v = bf16_round(*v));
        }
        let stored: Vec<u16> = l.data.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let (ids, values) = (
            put(rig, &vec![0u32; rows * 16]),
            put(rig, &vec![0u16; rows * 16]),
        );
        rig.run(&Launch::Top(&TopParams {
            logits: put(rig, &stored),
            ids,
            values,
            rows: rows as u32,
            n,
            stride: stride as u32,
            reserved: 0,
        }));
        let (ids, values) = (
            get::<u32>(rig, ids, rows * 16),
            get::<u16>(rig, values, rows * 16),
        );
        for r in 0..rows {
            let want = top_k(&l.row(r)[..n as usize], 16);
            same(
                &format!("top of {n}, row {r}"),
                &ids[16 * r..16 * (r + 1)],
                &want,
            );
            let want: Vec<u16> = want
                .iter()
                .map(|&t| stored[r * stride + t as usize])
                .collect();
            same("their logits", &values[16 * r..16 * (r + 1)], &want);
        }
    }
}

/// Blocks of candidates: the pair scores by their definition, and the path through them
/// greedy and seeded, filters alone and together.
pub fn selector(rig: &dyn Rig) {
    let mut rng = Rng(7);
    for (sequences, block, rank) in [(1usize, 1usize, 16usize), (7, 15, 250), (300, 3, 32)] {
        let vocab = 500;
        let (pred, succ) = (
            rng.matrix(vocab, rank, 1.0, 6),
            rng.matrix(vocab, rank, 1.0, 6),
        );
        let rows = sequences * block;
        let z = rng.matrix(rows, rank, 1.0, 6);
        let values = rng.matrix(rows, 16, 8.0, 3);
        let anchors: Vec<u32> = (0..sequences).map(|_| (rng.next() % 500) as u32).collect();
        // Distinct ids in no order.
        let ids: Vec<u32> = (0..rows)
            .flat_map(|_| {
                let (a, b) = (rng.next() % 500, 2 * (rng.next() % 200) + 1);
                let step = if b % 5 == 0 { b + 2 } else { b };
                (0..16).map(move |i| ((a + i * step) % 500) as u32)
            })
            .collect();
        let scores = put(rig, &vec![0f32; rows * 256]);
        let at = put(rig, &ids);
        rig.run(&Launch::Scores(&ScoresParams {
            ids: at,
            values: put(rig, &bits(&values.data)),
            anchors: put(rig, &anchors),
            z: put(rig, &bits(&z.data)),
            predecessor: put(rig, &bits(&pred.data)),
            successor: put(rig, &bits(&succ.data)),
            scores,
            rows: rows as u32,
            block: block as u32,
            rank: rank as u32,
            reserved: 0,
        }));
        let got = get::<f32>(rig, scores, rows * 256);
        let mut want = Vec::with_capacity(rows * 256);
        for r in 0..rows {
            for p in 0..16 {
                let before = match r % block {
                    0 => anchors[r / block],
                    _ => ids[(r - 1) * 16 + p],
                };
                let u: Vec<f32> = (pred.row(before as usize).iter().zip(z.row(r)))
                    .map(|(u, z)| bf16_round(u * z))
                    .collect();
                for i in 0..16 {
                    let after = succ.row(ids[r * 16 + i] as usize);
                    want.push(values.row(r)[i] + dot(&u, after));
                }
            }
        }
        let raw = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        same("scores", &raw(&got), &raw(&want));

        // Scores with ties and long tails too, for the path alone.
        for tied in [false, true] {
            let s: Vec<f32> = (want.iter())
                .map(|v| if tied { v.round() * 400.0 } else { *v })
                .collect();
            let filters = [
                (0.0, 0, 1.0, 0.0),
                (1.0, 0, 1.0, 0.0),
                (0.7, 5, 1.0, 0.0),
                (1.3, 0, 0.9, 0.0),
                (0.6, 0, 1.0, 0.1),
                (1.0, 8, 0.8, 0.05),
                (2.0, 40, 0.3, 0.0),
            ];
            let params: Vec<(SamplingParams, PathSeq)> = (0..sequences)
                .map(|q| {
                    let (temperature, top_k, top_p, min_p) = filters[q % 7];
                    let seed = rng.next();
                    let first = [1, 4096, 1 << 33][q % 3] + q as u64;
                    let p = SamplingParams::new(temperature, top_k, top_p, min_p, seed);
                    let seq = PathSeq {
                        seed,
                        first,
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                    };
                    (p.expect("parameters"), seq)
                })
                .collect();
            check_path(rig, &ids, &s, at, &params, block);
        }
    }
}

/// The path of every sequence through its `block` rows of candidates.
fn check_path(
    rig: &dyn Rig,
    ids: &[u32],
    scores: &[f32],
    ids_at: u64,
    params: &[(SamplingParams, PathSeq)],
    block: usize,
) {
    let rows = params.len() * block;
    let seqs: Vec<PathSeq> = params.iter().map(|(_, s)| *s).collect();
    let drafts = put(rig, &vec![0u32; rows]);
    rig.run(&Launch::Path(&PathParams {
        ids: ids_at,
        scores: put(rig, scores),
        seqs: put(rig, &seqs),
        drafts,
        sequences: params.len() as u32,
        block: block as u32,
    }));
    let drafts = get::<u32>(rig, drafts, rows);
    for (q, (p, seq)) in params.iter().enumerate() {
        let mut b = DraftBlock {
            normed: Matrix::zeros(block, 1),
            candidates: Vec::new(),
            logits: Matrix::zeros(block, 16),
            scores: Vec::new(),
            drafts: Vec::new(),
        };
        let mut at = 0;
        for r in q * block..(q + 1) * block {
            let m = Matrix::from_vec(16, 16, scores[r * 256..(r + 1) * 256].to_vec());
            at = top_k(m.row(at), 1)[0] as usize;
            b.candidates.push(ids[r * 16..(r + 1) * 16].to_vec());
            b.drafts.push(ids[r * 16 + at]);
            b.scores.push(m);
        }
        same(
            &format!("path {q} {p:?}"),
            &drafts[q * block..(q + 1) * block],
            &seeded_path(&b, p, seq.first),
        );
    }
}

/// Many paths of one step under filters of every strength together, and draws that land
/// exactly between two candidates.
pub fn paths(rig: &dyn Rig) {
    let mut rng = Rng(9);
    let n = 20_000;
    let seq = |temperature, top_k, top_p, min_p, seed| {
        let p = SamplingParams::new(temperature, top_k, top_p, min_p, seed).expect("parameters");
        let seq = PathSeq {
            seed,
            first: 7,
            temperature,
            top_k,
            top_p,
            min_p,
        };
        (p, seq)
    };
    let unit = |rng: &mut Rng| (rng.next() >> 40) as f32 / (1u64 << 24) as f32;
    let ids: Vec<u32> = (0..n)
        .flat_map(|_| (0..16).map(|i| (i * 7 + 3) % 16))
        .collect();
    let ids_at = put(rig, &ids);
    let scores: Vec<f32> = (0..n * 256).map(|_| unit(&mut rng) * 3.0).collect();
    let params: Vec<_> = (0..n)
        .map(|_| {
            let (t, k) = (0.3 + unit(&mut rng), (rng.next() % 17) as u32);
            let p = 0.3 + 0.7 * unit(&mut rng);
            let m = if k % 2 == 0 {
                0.0
            } else {
                0.5 * unit(&mut rng)
            };
            seq(t, k, p, m, rng.next())
        })
        .collect();
    check_path(rig, &ids, &scores, ids_at, &params, 1);
    // Sixteen equal candidates, and uniforms that are whole sixteenths.
    let params: Vec<_> = (1..u64::MAX)
        .filter(|&s| (uniform(s, 7, Stream::Sample) * 16.0).fract() == 0.0)
        .take(20)
        .map(|s| seq(1.0, 0, 1.0, 0.0, s))
        .collect();
    check_path(rig, &ids, &vec![0.0; 20 * 256], ids_at, &params, 1);
    // Equal candidates whose first ranks hold exactly `top_p` of the mass.
    let params: Vec<_> = (0..400u64)
        .map(|i| seq(1.0, 0, (1 + i % 15) as f32 / 16.0, 0.0, i))
        .collect();
    check_path(rig, &ids, &vec![0.0; 400 * 256], ids_at, &params, 1);
}

/// A random NVFP4 weight and its stored scales.
pub fn weight(rng: &mut Rng, rows: usize, cols: usize, input_scale: Option<f32>) -> Nvfp4Matrix {
    let codes = (0..rows * cols / 2).map(|_| rng.next() as u8).collect();
    let scales = (0..rows * cols / 16)
        .map(|_| (rng.next() % 0x7f) as u8)
        .collect();
    Nvfp4Matrix {
        rows,
        cols,
        codes: Stored::Owned(std::sync::Arc::new(codes)),
        scales: Stored::Owned(std::sync::Arc::new(scales)),
        scale: 3.7e-4,
        input_scale,
    }
}

/// The reference products against the model crate's. In the last, every term is taken
/// back half a row later: what is left is the sum's own rounding, which depends on the
/// order of its terms.
pub fn products(rig: &dyn Rig) {
    let mut rng = Rng(8);
    for (rows, n, k, cancels) in [
        (1usize, 130usize, 64usize, false),
        (33, 257, 320, false),
        (5, 130, 1216, true),
    ] {
        let s = 0.0021;
        let mut w = weight(&mut rng, n, k, Some(s));
        let mut x = rng.matrix(rows, k, 4.0, 10);
        if cancels {
            let half = |v: &[u8], row: usize, flip: u8| -> Vec<u8> {
                v.chunks(row)
                    .flat_map(|r| {
                        let first = &r[..row / 2];
                        first
                            .iter()
                            .copied()
                            .chain(first.iter().map(move |b| b ^ flip))
                    })
                    .collect()
            };
            let owned = |v| Stored::Owned(std::sync::Arc::new(v));
            w.codes = owned(half(w.codes.bytes(), k / 2, 0x88));
            w.scales = owned(half(w.scales.bytes(), k / 16, 0));
            for r in x.data.chunks_mut(k) {
                let (first, second) = r.split_at_mut(k / 2);
                second.copy_from_slice(first);
            }
        }
        let (codes, scales) = quantised(&x, s);
        let w_scales = pack_scales(w.scales.bytes(), n as u32, k as u32).expect("scales");
        let out = put(rig, &vec![0u16; rows * n]);
        rig.run(&Launch::Lin4(&Lin4Params {
            x: put(rig, &codes),
            x_scales: put(rig, &scales),
            w: put(rig, w.codes.bytes()),
            w_scales: put(rig, &w_scales),
            out,
            rows: rows as u32,
            n: n as u32,
            k: k as u32,
            alpha: s * w.scale,
        }));
        let want = linear_nvfp4_rows(&x, &w);
        same("w4a4", &get::<u16>(rig, out, rows * n), &bits(&want.data));

        let mut m = rng.matrix(n, k, 1.0, 10);
        if cancels {
            for r in m.data.chunks_mut(k) {
                let (first, second) = r.split_at_mut(k / 2);
                second.iter_mut().zip(first).for_each(|(s, f)| *s = -*f);
            }
        }
        let out = put(rig, &vec![0u16; rows * n]);
        rig.run(&Launch::Lin16(&Lin16Params {
            x: put(rig, &bits(&x.data)),
            w: put(rig, &bits(&m.data)),
            out,
            rows: rows as u32,
            n: n as u32,
            k: k as u32,
            alpha: 1.0,
        }));
        let want = linear_bf16_rows(&x, &bf16_matrix(&m));
        same("bf16", &get::<u16>(rig, out, rows * n), &bits(&want.data));
    }
}
