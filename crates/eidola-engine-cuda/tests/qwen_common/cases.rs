//! Per-kernel cases: each kernel family through [`QwenKernels`] (its grid function and
//! its body) against the model crate's function, bit for bit. Generic over the device, so
//! the same cases run on the host-compiled bodies (`tests/qwen_kernels_host.rs`) and on a
//! GPU (`tests/qwen_ops.rs`).
#![allow(dead_code)]

use std::sync::Arc;

use eidola_engine_cuda::qwen::QwenDevice;
use eidola_engine_cuda::qwen::abi::*;
use eidola_engine_cuda::qwen::kernels::MAX_SPLITS;
use eidola_engine_model::Matrix;
use eidola_engine_model::attention::{apply_rope, attend, inv_freq_of, rope_cos_sin};
use eidola_engine_model::deltanet::{
    CoreWeights, DeltaNetSpec, DeltaNetState, recurrent_step, token_core,
};
use eidola_engine_model::linear::{
    Bf16Matrix, Fp8Linear, Stored, act_quant, lin8_rows, linear_bf16_rows,
};
use eidola_engine_model::qwen::config::AttentionSpec;
use eidola_engine_model::qwen::forward::rms_norm_zc;
use eidola_engine_model::rounding::{bf16_round, sigmoid32, silu32};

use super::{Lcg, bits, buf, read, widen, zeros};

/// A BF16's place in the total order of its values: units in the last place apart.
pub fn ord16(b: u16) -> i32 {
    let m = i32::from(b & 0x7fff);
    if b & 0x8000 != 0 { -m } else { m }
}

fn u(x: usize) -> u32 {
    u32::try_from(x).expect("a test width fits u32")
}

/// The first differing element of two bit patterns, as `Err(description)`.
pub fn same<T: PartialEq + std::fmt::Debug>(
    what: &str,
    got: &[T],
    want: &[T],
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{what}: {} elements, want {}",
            got.len(),
            want.len()
        ));
    }
    match got.iter().zip(want).position(|(a, b)| a != b) {
        None => Ok(()),
        Some(i) => Err(format!(
            "{what}: element {i} of {}: {:?}, want {:?}",
            got.len(),
            got[i],
            want[i]
        )),
    }
}

fn f32_bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The residual add and the zero-centred norm over one unit per row, and over several
/// rotated units (the query and key norms with RoPE).
pub fn norm<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    // (rows, width, whether a residual is added): the widths a thread holds one, several
    // and the most (8,192) elements of, a tail past the 16-wide chunks, and no residual.
    for &(rows, n, with_add) in &[
        (5usize, 200usize, true),
        (3, 5120, true),
        (1, 16, true),
        (4, 17, true),
        (2, 8192, true),
        (3, 5120, false),
        (2, 8191, false),
    ] {
        let x: Vec<f32> = (0..rows * n).map(|_| g.bf16(4.0)).collect();
        let add: Vec<f32> = (0..rows * n)
            .map(|_| if with_add { g.bf16(2.0) } else { 0.0 })
            .collect();
        let w: Vec<f32> = (0..n).map(|_| 1.0 + g.bf16(0.5)).collect();
        let xb = buf(dev, &bits(&x));
        let ab = buf(dev, &bits(&add));
        let wb = buf(dev, &w);
        let ob = zeros(dev, rows * n * 2);
        let p = NormParams {
            x: xb.addr,
            add: if with_add { ab.addr } else { 0 },
            weight: wb.addr,
            out: ob.addr,
            rows: u(rows),
            units: 1,
            n: u(n),
            x_stride: u(n),
            add_stride: u(n),
            out_stride: u(n),
            eps: 1e-6,
            ..NormParams::default()
        };
        // SAFETY: every buffer holds `rows · n` elements.
        unsafe { dev.norm(&p) }.map_err(|e| e.to_string())?;
        let mut h = Vec::new();
        let mut want = Vec::new();
        for r in 0..rows {
            let hr: Vec<f32> = (0..n)
                .map(|i| {
                    if with_add {
                        bf16_round(x[r * n + i] + add[r * n + i])
                    } else {
                        x[r * n + i]
                    }
                })
                .collect();
            let mut o = vec![0.0; n];
            rms_norm_zc(&hr, &w, 1e-6, &mut o);
            h.extend(hr);
            want.extend(o);
        }
        same("residual", &read::<D, u16>(dev, &xb, rows * n), &bits(&h))?;
        same("norm", &read::<D, u16>(dev, &ob, rows * n), &bits(&want))?;
    }
    // Rotated units: 3 query heads of 256 interleaved with their gates (stride 512).
    let spec = AttentionSpec {
        num_q_heads: 3,
        num_kv_heads: 1,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e7,
        softmax_scale: 1.0 / 16.0,
    };
    let freq = inv_freq_of(spec.rope_theta, spec.rotary_dim);
    let positions: Vec<u32> = vec![0, 7, 1000, 262_143 % 4096];
    let max_pos = 4096usize;
    let mut cos = vec![0.0f32; max_pos * 64];
    let mut sin = vec![0.0f32; max_pos * 64];
    for pos in 0..max_pos {
        let (c, s) = rope_cos_sin(&freq, pos);
        cos[pos * 64..(pos + 1) * 64].copy_from_slice(&c);
        sin[pos * 64..(pos + 1) * 64].copy_from_slice(&s);
    }
    let rows = positions.len();
    let (units, n, xs) = (3usize, 256usize, 1536usize);
    let x: Vec<f32> = (0..rows * xs).map(|_| g.bf16(8.0)).collect();
    let w: Vec<f32> = (0..n).map(|_| 1.0 + g.bf16(0.3)).collect();
    let xb = buf(dev, &bits(&x));
    let wb = buf(dev, &w);
    let ob = zeros(dev, rows * units * n * 2);
    let cb = buf(dev, &cos);
    let sb = buf(dev, &sin);
    let pb = buf(dev, &positions);
    let p = NormParams {
        x: xb.addr,
        weight: wb.addr,
        out: ob.addr,
        rope_cos: cb.addr,
        rope_sin: sb.addr,
        positions: pb.addr,
        rows: u(rows),
        units: u(units),
        n: u(n),
        x_stride: u(xs),
        x_unit_stride: 512,
        out_stride: u(units * n),
        out_unit_stride: u(n),
        rotary: 64,
        eps: 1e-6,
        ..NormParams::default()
    };
    // SAFETY: the buffers hold what the struct names.
    unsafe { dev.norm(&p) }.map_err(|e| e.to_string())?;
    let mut want = Vec::new();
    for (r, &pos) in positions.iter().enumerate() {
        let (c, s) = rope_cos_sin(&freq, pos as usize);
        for u in 0..units {
            let src = &x[r * xs + u * 512..r * xs + u * 512 + n];
            let mut o = vec![0.0; n];
            rms_norm_zc(src, &w, 1e-6, &mut o);
            apply_rope(&mut o, &c, &s);
            want.extend(o);
        }
    }
    same(
        "rotated norm",
        &read::<D, u16>(dev, &ob, rows * units * n),
        &bits(&want),
    )
}

/// A random FP8 weight: codes with no NaN, BF16-valued scales `[n/128][k/128]`.
pub fn fp8_weight(g: &mut Lcg, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let codes: Vec<u8> = (0..n * k)
        .map(|_| {
            let c = u8::try_from(g.below(256)).expect("a byte");
            if c & 0x7f == 0x7f { c & 0xfe } else { c }
        })
        .collect();
    let scales: Vec<f32> = (0..(n / 128) * (k / 128))
        .map(|_| bf16_round(1e-3 * (1.0 + g.f32().abs())))
        .collect();
    (codes, scales)
}

/// `[n/128][k/128]` (the checkpoint's) to `[k/128][n/128]` (the kernels').
pub fn transpose_scales(s: &[f32], n: usize, k: usize) -> Vec<f32> {
    let (nb, kb) = (n / 128, k / 128);
    let mut t = vec![0.0; s.len()];
    for i in 0..nb {
        for j in 0..kb {
            t[j * nb + i] = s[i * kb + j];
        }
    }
    t
}

/// The quantiser and the exact FP8 linear against `lin8_rows`.
pub fn lin8<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for &(rows, n, k) in &[(9usize, 256usize, 384usize), (1, 128, 128), (17, 384, 256)] {
        let m_pad = rows.next_multiple_of(4);
        let mut x: Vec<f32> = (0..rows * k).map(|_| g.bf16(3.0)).collect();
        // A zero block, a spike and a tie-rich block.
        x[..128].fill(0.0);
        if rows > 1 {
            x[k + 5] = bf16_round(448.0 * 1000.0);
        }
        let (codes, scales) = fp8_weight(&mut g, n, k);
        let xb = buf(dev, &bits(&x));
        let cb = zeros(dev, m_pad * k);
        let sb = zeros(dev, (k / 128) * m_pad * 4);
        let q = QuantParams {
            x: xb.addr,
            codes: cb.addr,
            scales: sb.addr,
            rows: u(rows),
            k: u(k),
            x_stride: u(k),
            m_pad: u(m_pad),
        };
        let wb = buf(dev, &codes);
        let wsb = buf(dev, &transpose_scales(&scales, n, k));
        let ob = zeros(dev, m_pad * n * 2);
        let pb = zeros(dev, MAX_SPLITS as usize * m_pad * n * 4);
        let l = Lin8Params {
            a: cb.addr,
            a_scales: sb.addr,
            w: wb.addr,
            w_scales: wsb.addr,
            out: ob.addr,
            rows: u(rows),
            n: u(n),
            k: u(k),
            m_pad: u(m_pad),
            out_stride: u(n),
            reserved: 0,
        };
        // SAFETY: the buffers hold what the structs name.
        unsafe {
            dev.quant(&q).map_err(|e| e.to_string())?;
            dev.lin8(&l, Some(pb.addr)).map_err(|e| e.to_string())?;
        }
        let want = lin8_rows(
            &Matrix::from_vec(rows, k, x.clone()),
            &Fp8Linear::from_parts(n, k, codes, scales),
        );
        same(
            &format!("lin8 {rows}×{n}×{k}"),
            &read::<D, u16>(dev, &ob, rows * n),
            &bits(&want.data),
        )?;
    }
    Ok(())
}

/// The BF16 linear against `linear_bf16_rows`, to BF16 bits and to f32.
pub fn linear<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for &(rows, n, k) in &[(9usize, 100usize, 200usize), (1, 300, 5120), (12, 48, 16)] {
        let x: Vec<f32> = (0..rows * k).map(|_| g.bf16(2.0)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| g.bf16(0.1)).collect();
        let wbits = bits(&w);
        let bytes: Vec<u8> = wbits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let m = Bf16Matrix {
            rows: n,
            cols: k,
            data: Stored::Owned(Arc::new(bytes)),
        };
        let want = linear_bf16_rows(&Matrix::from_vec(rows, k, x.clone()), &m);
        let xb = buf(dev, &bits(&x));
        let wb = buf(dev, &wbits);
        for out_f32 in [0u32, 1] {
            let ob = zeros(dev, rows * n * 4);
            let tmp = zeros(dev, rows * n * 4);
            let p = LinearParams {
                x: xb.addr,
                w: wb.addr,
                out: ob.addr,
                rows: u(rows),
                n: u(n),
                k: u(k),
                x_stride: u(k),
                out_stride: u(n),
                out_f32,
            };
            // SAFETY: the buffers hold what the struct names.
            unsafe { dev.linear(&p, Some(tmp.addr)) }.map_err(|e| e.to_string())?;
            if out_f32 == 1 {
                same(
                    "linear f32",
                    &f32_bits(&read::<D, f32>(dev, &ob, rows * n)),
                    &f32_bits(&want.data),
                )?;
            } else {
                same(
                    "linear",
                    &read::<D, u16>(dev, &ob, rows * n),
                    &bits(&want.data),
                )?;
            }
        }
    }
    Ok(())
}

/// Both element-wise gates against their reference expressions.
pub fn gate<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    let (rows, heads, d) = (5usize, 3usize, 256usize);
    let width = heads * d;
    let a: Vec<f32> = (0..rows * width).map(|_| g.bf16(6.0)).collect();
    let gs: Vec<f32> = (0..rows * 2 * width).map(|_| g.bf16(12.0)).collect();
    let ab = buf(dev, &bits(&a));
    let gb = buf(dev, &bits(&gs));
    for kind in [GATE_SWIGLU, GATE_SIGMOID] {
        let ob = zeros(dev, rows * width * 2);
        let p = GateParams {
            a: ab.addr,
            g: gb.addr,
            out: ob.addr,
            rows: u(rows),
            width: u(width),
            a_stride: u(width),
            g_stride: u(2 * width),
            out_stride: u(width),
            unit: u(d),
            g_unit_stride: u(2 * d),
            kind,
        };
        // SAFETY: the buffers hold what the struct names.
        unsafe { dev.gate(&p) }.map_err(|e| e.to_string())?;
        let mut want = Vec::new();
        for r in 0..rows {
            for i in 0..width {
                let gv = gs[r * 2 * width + (i / d) * 2 * d + i % d];
                let av = a[r * width + i];
                want.push(if kind == GATE_SWIGLU {
                    bf16_round(bf16_round(silu32(gv)) * av)
                } else {
                    bf16_round(av * bf16_round(sigmoid32(gv)))
                });
            }
        }
        same(
            &format!("gate {kind}"),
            &read::<D, u16>(dev, &ob, rows * width),
            &bits(&want),
        )?;
    }
    Ok(())
}

/// The paged KV write and the exact attention core against `attend` over the same keys,
/// for target rows (keys from position 0) and drafter rows (keys from position 1).
pub fn attention<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for &(head_dim, q_heads, kv_heads, key_first) in &[
        (128usize, 6usize, 2usize, 0u32),
        (256, 6, 1, 1),
        (64, 4, 4, 0),
    ] {
        let (layers, layer, bs) = (2usize, 1usize, 4usize);
        let width = kv_heads * head_dim;
        // Two sequences: 13 and 6 positions of KV, with tables over shuffled blocks.
        let lens = [13usize, 6];
        let blocks_per = [4usize, 2];
        let num_blocks = 1 + blocks_per.iter().sum::<usize>();
        let mut pool = vec![0u16; num_blocks * layers * 2 * bs * width];
        let mut tables = [-1i32; 2 * 4];
        let order = [3i32, 1, 6, 5, 2, 4];
        let mut next = 0;
        let mut keys: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut vals: Vec<Vec<Vec<f32>>> = Vec::new();
        for (s, &len) in lens.iter().enumerate() {
            for b in 0..blocks_per[s] {
                tables[s * 4 + b] = order[next];
                next += 1;
            }
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for pos in 0..len {
                let k: Vec<f32> = (0..width).map(|_| g.bf16(2.0)).collect();
                let v: Vec<f32> = (0..width).map(|_| g.bf16(2.0)).collect();
                let block = usize::try_from(tables[s * 4 + pos / bs]).expect("a mapped block");
                let base = (block * layers + layer) * 2 * bs * width + (pos % bs) * width;
                pool[base..base + width].copy_from_slice(&bits(&k));
                pool[base + bs * width..base + bs * width + width].copy_from_slice(&bits(&v));
                ks.push(k);
                vs.push(v);
            }
            keys.push(ks);
            vals.push(vs);
        }
        // Rows: queries at several positions of both sequences.
        let rows_of: Vec<(usize, u32)> = vec![(0, 12), (1, 5), (0, 3), (0, key_first), (1, 1)];
        let rows = rows_of.len();
        let q: Vec<f32> = (0..rows * q_heads * head_dim)
            .map(|_| g.bf16(2.0))
            .collect();
        let mut row_tables = vec![-1i32; rows * 4];
        let mut positions = Vec::new();
        for (r, &(s, pos)) in rows_of.iter().enumerate() {
            row_tables[r * 4..r * 4 + 4].copy_from_slice(&tables[s * 4..s * 4 + 4]);
            positions.push(pos);
        }
        // Rewrite the pool through the KV write for row 0's position, checking it lands.
        let poolb = buf(dev, &pool);
        let qb = buf(dev, &bits(&q));
        let tb = buf(dev, &row_tables);
        let pb = buf(dev, &positions);
        let ob = zeros(dev, rows * q_heads * head_dim * 2);
        let scores = zeros(dev, rows * q_heads * 16 * 4);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let p = AttnParams {
            q: qb.addr,
            pool: poolb.addr,
            tables: tb.addr,
            positions: pb.addr,
            out: ob.addr,
            scores: scores.addr,
            rows: u(rows),
            q_heads: u(q_heads),
            kv_heads: u(kv_heads),
            head_dim: u(head_dim),
            q_stride: u(q_heads * head_dim),
            q_head_stride: u(head_dim),
            out_stride: u(q_heads * head_dim),
            table_stride: 4,
            layer: u(layer),
            layers: u(layers),
            block_size: u(bs),
            score_stride: 16,
            key_first,
            scale,
        };
        // SAFETY: the buffers hold what the struct names; every visible position is mapped.
        unsafe { dev.attention(&p) }.map_err(|e| e.to_string())?;
        let mut want = Vec::new();
        let group = q_heads / kv_heads;
        for (r, &(s, pos)) in rows_of.iter().enumerate() {
            for h in 0..q_heads {
                let kvh = h / group;
                let ks: Vec<&[f32]> = (key_first as usize..=pos as usize)
                    .map(|x| &keys[s][x][kvh * head_dim..(kvh + 1) * head_dim])
                    .collect();
                let vs: Vec<&[f32]> = (key_first as usize..=pos as usize)
                    .map(|x| &vals[s][x][kvh * head_dim..(kvh + 1) * head_dim])
                    .collect();
                let qh = &q[(r * q_heads + h) * head_dim..(r * q_heads + h + 1) * head_dim];
                let mut o = vec![0.0; head_dim];
                attend(qh, &ks, &vs, scale, &mut o);
                want.extend(o);
            }
        }
        same(
            &format!("attention d{head_dim}"),
            &read::<D, u16>(dev, &ob, rows * q_heads * head_dim),
            &bits(&want),
        )?;
        // The KV write: two rows into fresh entries of block 2 and one skipped.
        let kw: Vec<f32> = (0..3 * width).map(|_| g.bf16(1.0)).collect();
        let vw: Vec<f32> = (0..3 * width).map(|_| g.bf16(1.0)).collect();
        let targets = [2 * u(bs) + 1, NO_TARGET, 2 * u(bs) + 3];
        let kb = buf(dev, &bits(&kw));
        let vb = buf(dev, &bits(&vw));
        let tgb = buf(dev, &targets);
        let wp = KvWriteParams {
            k: kb.addr,
            v: vb.addr,
            pool: poolb.addr,
            targets: tgb.addr,
            rows: 3,
            width: u(width),
            k_stride: u(width),
            v_stride: u(width),
            layer: u(layer),
            layers: u(layers),
            block_size: u(bs),
            reserved: 0,
        };
        // SAFETY: the targets are entries of the pool.
        unsafe { dev.kv_write(&wp) }.map_err(|e| e.to_string())?;
        let mut want_pool = pool.clone();
        for (r, &t) in targets.iter().enumerate() {
            if t == NO_TARGET {
                continue;
            }
            let (block, off) = (t as usize / bs, t as usize % bs);
            let base = (block * layers + layer) * 2 * bs * width + off * width;
            want_pool[base..base + width].copy_from_slice(&bits(&kw[r * width..(r + 1) * width]));
            want_pool[base + bs * width..base + bs * width + width]
                .copy_from_slice(&bits(&vw[r * width..(r + 1) * width]));
        }
        same(
            "kv write",
            &read::<D, u16>(dev, &poolb, pool.len()),
            &want_pool,
        )?;
    }
    Ok(())
}

/// One DeltaNet layer's per-token path (`token_core`) over a sequence, run as the
/// executor runs it: the whole sequence from the zero state with state writes at three
/// positions and a live store, then a second run resuming from a stored state with a fold
/// of the positions after it before the outputs.
pub fn deltanet<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for &(k_heads, v_heads, v_dim) in &[(2usize, 6usize, 64usize), (1, 2, 128)] {
        let spec = DeltaNetSpec {
            num_k_heads: k_heads,
            num_v_heads: v_heads,
            k_head_dim: 128,
            v_head_dim: v_dim,
            conv_kernel: 4,
        };
        let cd = spec.conv_dim();
        let vd = spec.value_dim();
        let t = 11usize;
        let mixed: Vec<f32> = (0..t * cd).map(|_| g.bf16(3.0)).collect();
        let z: Vec<f32> = (0..t * vd).map(|_| g.bf16(3.0)).collect();
        let a: Vec<f32> = (0..t * v_heads).map(|_| g.bf16(4.0)).collect();
        let b: Vec<f32> = (0..t * v_heads).map(|_| g.bf16(4.0)).collect();
        let conv: Vec<f32> = (0..cd * 4).map(|_| g.bf16(0.5)).collect();
        let a_log: Vec<f32> = (0..v_heads)
            .map(|_| bf16_round(-3.0 + g.f32() * 2.0))
            .collect();
        let mut dt_bias: Vec<f32> = (0..v_heads).map(|_| g.bf16(6.0)).collect();
        dt_bias[0] = 19.25;
        let norm: Vec<f32> = (0..v_dim).map(|_| 0.85 + g.bf16(0.05)).collect();
        let w = CoreWeights {
            conv: &conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            eps: 1e-6,
            gate: silu32,
        };
        // The reference: token by token, the states after each token kept.
        let mut st = DeltaNetState::new(&spec);
        let mut outs = Vec::new();
        let mut states = vec![st.recurrent.clone()];
        for p in 0..t {
            let o = token_core(
                &spec,
                &mut st,
                &mixed[p * cd..(p + 1) * cd],
                &z[p * vd..(p + 1) * vd],
                &a[p * v_heads..(p + 1) * v_heads],
                &b[p * v_heads..(p + 1) * v_heads],
                &w,
            );
            outs.extend(o);
            states.push(st.recurrent.clone());
        }
        // Staging as the executor builds it: three zero rows, then the rows.
        let mut conv_in = vec![0.0f32; 3 * cd];
        conv_in.extend(&mixed);
        let window: Vec<u32> = (0..u(t)).collect();
        let mut ab: Vec<f32> = Vec::new();
        for p in 0..t {
            ab.extend(&a[p * v_heads..(p + 1) * v_heads]);
            ab.extend(&b[p * v_heads..(p + 1) * v_heads]);
        }
        let exp_a: Vec<f32> = a_log
            .iter()
            .map(|&x| eidola_engine_model::rounding::exp32(x))
            .collect();
        let cin = buf(dev, &conv_in);
        let wb = buf(dev, &window);
        let abb = buf(dev, &ab);
        let cwb = buf(dev, &conv);
        let eab = buf(dev, &exp_a);
        let dtb = buf(dev, &dt_bias);
        let key_dim = spec.key_dim();
        let qb = zeros(dev, t * key_dim * 4);
        let kb = zeros(dev, t * key_dim * 4);
        let vb = zeros(dev, t * vd * 4);
        let betab = zeros(dev, t * v_heads * 4);
        let alphab = zeros(dev, t * v_heads * 4);
        let prep = DnPrepParams {
            conv_in: cin.addr,
            window: wb.addr,
            ab: abb.addr,
            conv_w: cwb.addr,
            exp_a_log: eab.addr,
            dt_bias: dtb.addr,
            q: qb.addr,
            k: kb.addr,
            v: vb.addr,
            beta: betab.addr,
            alpha: alphab.addr,
            positions: u(t),
            k_heads: u(k_heads),
            v_heads: u(v_heads),
            k_dim: 128,
            v_dim: u(v_dim),
            reserved: 0,
        };
        // SAFETY: the buffers hold what the struct names.
        unsafe { dev.dn_prep(&prep) }.map_err(|e| e.to_string())?;
        let state_bytes = spec.state_len() * 4;
        let live = zeros(dev, state_bytes);
        let writes: Vec<super::Buf> = (0..3).map(|_| zeros(dev, state_bytes)).collect();
        let write_after = [3u32, 4, 8, 0];
        let ob = zeros(dev, t * vd * 4);
        let mut seq = DnSeq {
            src: 0,
            live: live.addr,
            first: 0,
            count: u(t),
            out_from: 0,
            live_after: 9,
            writes: 3,
            write_after,
            ..DnSeq::default()
        };
        for (i, w) in writes.iter().enumerate() {
            seq.write_dst[i] = w.addr;
        }
        let seqs = buf(dev, &[seq]);
        let rec = DnRecParams {
            seqs: seqs.addr,
            q: qb.addr,
            k: kb.addr,
            v: vb.addr,
            beta: betab.addr,
            alpha: alphab.addr,
            out: ob.addr,
            state_offset: 0,
            seq_count: 1,
            k_heads: u(k_heads),
            v_heads: u(v_heads),
            k_dim: 128,
            v_dim: u(v_dim),
            reserved: 0,
        };
        let zb = buf(dev, &bits(&z));
        let nwb = buf(dev, &norm);
        let nb = zeros(dev, t * vd * 2);
        let dn = DnNormParams {
            o: ob.addr,
            z: zb.addr,
            weight: nwb.addr,
            out: nb.addr,
            rows: u(t),
            v_heads: u(v_heads),
            v_dim: u(v_dim),
            z_stride: u(vd),
            eps: 1e-6,
            reserved: 0,
        };
        // SAFETY: the buffers hold what the structs name.
        unsafe {
            dev.dn_rec(&rec).map_err(|e| e.to_string())?;
            dev.dn_norm(&dn).map_err(|e| e.to_string())?;
        }
        same(
            "deltanet output",
            &read::<D, u16>(dev, &nb, t * vd),
            &bits(&outs),
        )?;
        for (i, w) in writes.iter().enumerate() {
            same(
                &format!("state after {}", write_after[i]),
                &f32_bits(&read::<D, f32>(dev, w, spec.state_len())),
                &f32_bits(&states[write_after[i] as usize]),
            )?;
        }
        same(
            "live state",
            &f32_bits(&read::<D, f32>(dev, &live, spec.state_len())),
            &f32_bits(&states[9]),
        )?;
        // Resume from the state after 4 positions: fold 4..8 without output, then output
        // 8..11, storing at 6 and the end.
        let src = &writes[1];
        let w2 = zeros(dev, state_bytes);
        let live2 = zeros(dev, state_bytes);
        let ob2 = zeros(dev, t * vd * 4);
        let mut seq2 = DnSeq {
            src: src.addr,
            live: live2.addr,
            first: 4,
            count: 7,
            out_from: 4,
            live_after: 7,
            writes: 1,
            ..DnSeq::default()
        };
        seq2.write_after[0] = 2;
        seq2.write_dst[0] = w2.addr;
        let seqs2 = buf(dev, &[seq2]);
        let rec2 = DnRecParams {
            seqs: seqs2.addr,
            out: ob2.addr,
            ..rec
        };
        // SAFETY: as above.
        unsafe { dev.dn_rec(&rec2) }.map_err(|e| e.to_string())?;
        let got: Vec<u32> = f32_bits(&read::<D, f32>(dev, &ob2, t * vd)[8 * vd..]);
        let want: Vec<u32> = f32_bits(&read::<D, f32>(dev, &ob, t * vd)[8 * vd..]);
        same("resumed output", &got, &want)?;
        same(
            "resumed write",
            &f32_bits(&read::<D, f32>(dev, &w2, spec.state_len())),
            &f32_bits(&states[6]),
        )?;
        same(
            "resumed live",
            &f32_bits(&read::<D, f32>(dev, &live2, spec.state_len())),
            &f32_bits(&states[11]),
        )?;
        let _ = widen;
    }
    Ok(())
}

/// Uniform in `0 .. n`.
fn below(g: &mut Lcg, n: usize) -> usize {
    usize::try_from(g.below(n as u64)).expect("below a usize")
}

/// One recurrence launch over sequences of the given lengths, against `recurrent_step`
/// per sequence, head and position: every output, every stored state. A sequence resumes
/// from a source state or starts from zero, folds a prefix, and stores live and up to four
/// writes at positions that cross the staged chunks.
fn dn_rec_launch<D: QwenDevice>(
    dev: &D,
    g: &mut Lcg,
    (k_heads, v_heads, v_dim): (usize, usize, usize),
    lens: &[usize],
    short: bool,
) -> Result<(), String> {
    let kd = 128usize;
    let form = if short { "short" } else { "general" };
    let what = format!("dn rec ({form}) {k_heads}/{v_heads}x{v_dim} over {lens:?}");
    let group = v_heads / k_heads;
    let state_len = v_heads * kd * v_dim;
    let total: usize = lens.iter().sum();
    // Unit-norm-sized keys and queries, values and gates of the shapes the prep makes, and
    // exact zeros of both signs among them.
    let mut q: Vec<f32> = (0..total * k_heads * kd).map(|_| g.f32() * 0.18).collect();
    let mut k: Vec<f32> = (0..total * k_heads * kd).map(|_| g.f32() * 0.18).collect();
    let mut v: Vec<f32> = (0..total * v_heads * v_dim).map(|_| g.bf16(2.0)).collect();
    for x in [&mut q, &mut k, &mut v] {
        for _ in 0..x.len() / 50 {
            let i = below(g, x.len());
            x[i] = if g.below(2) == 0 { 0.0 } else { -0.0 };
        }
    }
    let beta: Vec<f32> = (0..total * v_heads)
        .map(|_| bf16_round(0.5 + g.f32() * 0.5))
        .collect();
    let alpha: Vec<f32> = (0..total * v_heads)
        .map(|_| 0.9 + g.f32().abs() * 0.1)
        .collect();
    let (qb, kb, vb) = (buf(dev, &q), buf(dev, &k), buf(dev, &v));
    let (betab, alphab) = (buf(dev, &beta), buf(dev, &alpha));
    let ob = zeros(dev, total * v_heads * v_dim * 4);
    let mut seqs = Vec::new();
    let mut keep = Vec::new();
    // Per sequence: (descriptor, source state, live after, writes after).
    let mut plans = Vec::new();
    let mut first = 0usize;
    for (r, &len) in lens.iter().enumerate() {
        let src: Option<Vec<f32>> =
            (r % 3 != 0).then(|| (0..state_len).map(|_| g.f32() * 0.5).collect::<Vec<f32>>());
        let out_from = if r % 2 == 0 { 0 } else { below(g, len + 1) };
        let live_after = below(g, len + 2);
        let writes: Vec<usize> = (0..r % 5).map(|_| below(g, len + 1)).collect();
        let src_buf = src.as_ref().map(|s| buf(dev, s));
        let live = zeros(dev, state_len * 4);
        let wbufs: Vec<super::Buf> = writes.iter().map(|_| zeros(dev, state_len * 4)).collect();
        let mut d = DnSeq {
            src: src_buf.as_ref().map_or(0, |b| b.addr),
            live: live.addr,
            first: u(first),
            count: u(len),
            out_from: u(out_from),
            live_after: u(live_after),
            writes: u(writes.len()),
            ..DnSeq::default()
        };
        for (w, (&at, b)) in writes.iter().zip(&wbufs).enumerate() {
            d.write_after[w] = u(at);
            d.write_dst[w] = b.addr;
        }
        seqs.push(d);
        plans.push((first, len, src, out_from, live_after, writes));
        keep.push((src_buf, live, wbufs));
        first += len;
    }
    let sb = buf(dev, &seqs);
    let p = DnRecParams {
        seqs: sb.addr,
        q: qb.addr,
        k: kb.addr,
        v: vb.addr,
        beta: betab.addr,
        alpha: alphab.addr,
        out: ob.addr,
        state_offset: 0,
        seq_count: u(lens.len()),
        k_heads: u(k_heads),
        v_heads: u(v_heads),
        k_dim: 128,
        v_dim: u(v_dim),
        reserved: 0,
    };
    // SAFETY: the buffers hold what the struct names.
    if short {
        unsafe { dev.dn_rec_short(&p) }.map_err(|e| e.to_string())?;
    } else {
        unsafe { dev.dn_rec(&p) }.map_err(|e| e.to_string())?;
    }
    let got_out = read::<D, f32>(dev, &ob, total * v_heads * v_dim);
    for (r, (first, len, src, out_from, live_after, writes)) in plans.into_iter().enumerate() {
        let mut st = src.unwrap_or_else(|| vec![0.0; state_len]);
        let mut want_out = vec![0.0f32; len * v_heads * v_dim];
        let mut want_live = (live_after == 0).then(|| st.clone());
        let mut want_w: Vec<Option<Vec<f32>>> = writes
            .iter()
            .map(|&a| (a == 0).then(|| st.clone()))
            .collect();
        let mut raw = vec![0.0f32; v_dim];
        for i in 0..len {
            let pos = first + i;
            for h in 0..v_heads {
                let kh = h / group;
                let at = (pos * k_heads + kh) * kd;
                let vh = pos * v_heads + h;
                recurrent_step(
                    &mut st[h * kd * v_dim..(h + 1) * kd * v_dim],
                    &q[at..at + kd],
                    &k[at..at + kd],
                    &v[vh * v_dim..(vh + 1) * v_dim],
                    alpha[vh],
                    beta[vh],
                    &mut raw,
                );
                for (o, x) in want_out[(i * v_heads + h) * v_dim..][..v_dim]
                    .iter_mut()
                    .zip(&raw)
                {
                    *o = bf16_round(*x);
                }
            }
            if live_after == i + 1 {
                want_live = Some(st.clone());
            }
            for (w, &a) in writes.iter().enumerate() {
                if a == i + 1 {
                    want_w[w] = Some(st.clone());
                }
            }
        }
        let wide = v_heads * v_dim;
        same(
            &format!("{what}: sequence {r} outputs"),
            &f32_bits(&got_out[(first + out_from) * wide..(first + len) * wide]),
            &f32_bits(&want_out[out_from * wide..]),
        )?;
        // Positions before `out_from` are not written.
        same(
            &format!("{what}: sequence {r} folded positions"),
            &f32_bits(&got_out[first * wide..(first + out_from) * wide]),
            &vec![0u32; out_from * wide],
        )?;
        let (_, live, wbufs) = &keep[r];
        same(
            &format!("{what}: sequence {r} live state"),
            &f32_bits(&read::<D, f32>(dev, live, state_len)),
            &f32_bits(&want_live.unwrap_or_else(|| vec![0.0; state_len])),
        )?;
        for (w, b) in wbufs.iter().enumerate() {
            let want = want_w[w].take().expect("a write at or before the end");
            same(
                &format!("{what}: sequence {r} write {w} after {}", writes[w]),
                &f32_bits(&read::<D, f32>(dev, b, state_len)),
                &f32_bits(&want),
            )?;
        }
    }
    Ok(())
}

/// The recurrence alone at every remainder of its column blocks and staged chunks: 1, 3
/// and 64 sequences, prefills of 1, 63, 64, 65 and 2,048 positions, a value width that
/// leaves a partial column block, at the released head grouping (three value heads a key
/// head) and at a narrow one; in both forms (the short one also over decode-size runs:
/// 32 sequences of 1 to 9 positions, one of none).
pub fn dn_recurrence<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for short in [false, true] {
        dn_rec_launch(dev, &mut g, (2, 6, 128), &[1], short)?;
        dn_rec_launch(dev, &mut g, (1, 3, 128), &[63, 1, 65], short)?;
        dn_rec_launch(dev, &mut g, (2, 4, 80), &[64, 9, 17], short)?;
        let lens: Vec<usize> = (0..64)
            .map(|r| [1, 63, 64, 65, 2, 8, 9, 16][r % 8])
            .collect();
        dn_rec_launch(dev, &mut g, (1, 2, 128), &lens, short)?;
        dn_rec_launch(dev, &mut g, (1, 2, 128), &[2048], short)?;
    }
    let lens: Vec<usize> = (0..32).map(|r| [1, 4, 7, 8, 9, 0, 2, 3][r % 8]).collect();
    dn_rec_launch(dev, &mut g, (2, 6, 128), &lens, true)?;
    Ok(())
}

/// The quantiser against `act_quant`: every code and every scale's bits, over 4,096 rows
/// of 128-blocks of every magnitude (zeros, ties, spikes).
pub fn quant<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    let (rows, k) = (4096usize, 256usize);
    let mut x = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let scale = f32::from_bits(
            0x3f80_0000u32.wrapping_add(((u32::try_from(r % 200).expect("small")) << 23) / 8),
        ) * 1e-3;
        for _ in 0..k {
            x.push(g.bf16(scale));
        }
    }
    x[..128].fill(0.0);
    let m_pad = rows;
    let xb = buf(dev, &bits(&x));
    let cb = zeros(dev, rows * k);
    let sb = zeros(dev, (k / 128) * m_pad * 4);
    let q = QuantParams {
        x: xb.addr,
        codes: cb.addr,
        scales: sb.addr,
        rows: u(rows),
        k: u(k),
        x_stride: u(k),
        m_pad: u(m_pad),
    };
    // SAFETY: the buffers hold what the struct names.
    unsafe { dev.quant(&q) }.map_err(|e| e.to_string())?;
    let codes = read::<D, u8>(dev, &cb, rows * k);
    let scales = read::<D, f32>(dev, &sb, (k / 128) * m_pad);
    for r in 0..rows {
        let mut c = vec![0.0f32; k];
        let mut s = vec![0.0f32; k / 128];
        act_quant(&x[r * k..(r + 1) * k], &mut c, &mut s);
        for b in 0..k / 128 {
            if scales[b * m_pad + r].to_bits() != s[b].to_bits() {
                return Err(format!(
                    "quant: row {r} block {b} scale {:e}, want {:e}",
                    scales[b * m_pad + r],
                    s[b]
                ));
            }
        }
        for j in 0..k {
            let want = c[j];
            let dec = eidola_engine_model::numeric::fp8_e4m3_to_f32(codes[r * k + j]);
            if dec.to_bits() != want.to_bits() && !(dec == 0.0 && want == 0.0) {
                return Err(format!(
                    "quant: row {r} element {j}: code {:#x} = {dec}, want {want}",
                    codes[r * k + j]
                ));
            }
        }
    }
    Ok(())
}

/// BF16 bit patterns for the quantiser's edges: blocks of +0, of -0, holding a NaN, only
/// NaNs, infinities, subnormals, magnitudes about 448 and the largest finite, a negative
/// largest magnitude, ties and spikes, then random blocks of every scale.
pub fn quant_edge_rows(g: &mut Lcg, rows: usize, x_stride: usize, k: usize) -> Vec<u16> {
    const NAN: u16 = 0x7fc0;
    let mut x = vec![0u16; rows * x_stride];
    for r in 0..rows {
        for b in 0..k / 128 {
            let blk = &mut x[r * x_stride + b * 128..r * x_stride + (b + 1) * 128];
            let rnd = |g: &mut Lcg, scale: f32| eidola_engine_cuda::bf16::from_f32(g.f32() * scale);
            match (r * (k / 128) + b) % 16 {
                0 => blk.fill(0x0000),
                1 => blk.fill(0x8000),
                2 => {
                    for v in blk.iter_mut() {
                        *v = rnd(g, 3.0);
                    }
                    blk[usize::try_from(g.below(128)).expect("small")] = NAN;
                    blk[usize::try_from(g.below(128)).expect("small")] = 0xffc1;
                }
                3 => blk.fill(NAN),
                4 => {
                    for v in blk.iter_mut() {
                        *v = rnd(g, 1.0);
                    }
                    blk[7] = 0x7f80;
                    blk[90] = 0xff80;
                }
                5 => {
                    // Subnormals of both signs, and the smallest normal.
                    for (i, v) in blk.iter_mut().enumerate() {
                        let m = u16::try_from(g.below(0x7f) + 1).expect("small");
                        *v = if i % 2 == 0 { m } else { 0x8000 | m };
                    }
                    blk[3] = 0x0080;
                }
                6 => {
                    for v in blk.iter_mut() {
                        *v = rnd(g, 448.0);
                    }
                    blk[11] = eidola_engine_cuda::bf16::from_f32(448.0);
                    blk[12] = eidola_engine_cuda::bf16::from_f32(-464.0);
                }
                7 => {
                    for v in blk.iter_mut() {
                        *v = rnd(g, 1e38);
                    }
                    blk[0] = 0x7f7f;
                    blk[127] = 0xff7f;
                }
                8 => {
                    for v in blk.iter_mut() {
                        *v = rnd(g, 2.0);
                    }
                    blk[64] = eidola_engine_cuda::bf16::from_f32(-9.0);
                }
                9 => {
                    // Ties: few distinct values, the largest magnitude repeated.
                    for v in blk.iter_mut() {
                        *v = eidola_engine_cuda::bf16::from_f32(
                            [0.5f32, -0.5, 1.0, -1.0, 0.25]
                                [usize::try_from(g.below(5)).expect("small")],
                        );
                    }
                }
                10 => {
                    blk.fill(0x0000);
                    blk[usize::try_from(g.below(128)).expect("small")] = rnd(g, 1e-3);
                }
                c => {
                    let scale = f32::from_bits(
                        0x3f80_0000 + ((u32::try_from(c * 9 + r).expect("small") % 40) << 23) / 4,
                    ) * 1e-4;
                    for v in blk.iter_mut() {
                        *v = rnd(g, scale);
                    }
                }
            }
        }
    }
    x
}

/// The quantiser's kernel form (a warp per block) against its reference form
/// (`quant_thread`, compiled for the host, `reference`): every code's and every scale's
/// bits, over random and edge blocks ([`quant_edge_rows`]), padded rows and strided input.
pub fn quant_forms<D: QwenDevice>(
    dev: &D,
    reference: &dyn Fn(&QuantParams, u32, u32),
    seed: u64,
) -> Result<(), String> {
    let mut g = Lcg(seed);
    // Rows a CTA at decode sizes, and four a CTA (`quant_grid`) at 448 × 5,120 and
    // 2,048 × 1,280.
    for &(rows, k, x_stride) in &[
        (1usize, 5120usize, 5120usize),
        (37, 640, 768),
        (300, 128, 128),
        (448, 5120, 5120),
        (2047, 1280, 1408),
    ] {
        let m_pad = rows.next_multiple_of(4) + 4;
        let x = quant_edge_rows(&mut g, rows, x_stride, k);
        let xb = buf(dev, &x);
        let cb = zeros(dev, rows * k);
        let sb = zeros(dev, (k / 128) * m_pad * 4);
        let q = QuantParams {
            x: xb.addr,
            codes: cb.addr,
            scales: sb.addr,
            rows: u(rows),
            k: u(k),
            x_stride: u(x_stride),
            m_pad: u(m_pad),
        };
        // SAFETY: the buffers hold what the struct names.
        unsafe { dev.quant(&q) }.map_err(|e| e.to_string())?;
        let codes = read::<D, u8>(dev, &cb, rows * k);
        let scales = read::<D, f32>(dev, &sb, (k / 128) * m_pad);
        let mut want_codes = vec![0u8; rows * k];
        let mut want_scales = vec![0.0f32; (k / 128) * m_pad];
        let h = QuantParams {
            x: x.as_ptr() as u64,
            codes: want_codes.as_mut_ptr() as u64,
            scales: want_scales.as_mut_ptr() as u64,
            ..q
        };
        reference(&h, u((k / 128).div_ceil(128)), u(rows));
        same(
            &format!("quant forms {rows}×{k} codes"),
            &codes,
            &want_codes,
        )?;
        same(
            &format!("quant forms {rows}×{k} scales"),
            &f32_bits(&scales),
            &f32_bits(&want_scales),
        )?;
    }
    Ok(())
}

/// The f32 → BF16 rounding (both outputs) and the BF16 → f32 widening against
/// `bf16_round`.
pub fn conversions<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    let (rows, width) = (7usize, 300usize);
    let x: Vec<f32> = (0..rows * width).map(|_| g.f32() * 1e3).collect();
    let xb = buf(dev, &x);
    let want: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
    for out_f32 in [0u32, 1] {
        let ob = zeros(dev, rows * width * 4);
        let p = RoundParams {
            x: xb.addr,
            out: ob.addr,
            rows: u(rows),
            width: u(width),
            x_stride: u(width),
            out_stride: u(width),
            out_f32,
            reserved: 0,
        };
        // SAFETY: the buffers hold what the struct names.
        unsafe { dev.round(&p) }.map_err(|e| e.to_string())?;
        if out_f32 == 1 {
            same(
                "round f32",
                &f32_bits(&read::<D, f32>(dev, &ob, rows * width)),
                &f32_bits(&want),
            )?;
        } else {
            let got = read::<D, u16>(dev, &ob, rows * width);
            same("round", &got, &bits(&want))?;
            let wb = zeros(dev, rows * width * 4);
            let w = WidenParams {
                x: ob.addr,
                out: wb.addr,
                rows: u(rows),
                width: u(width),
                x_stride: u(width),
                out_stride: u(width),
            };
            // SAFETY: as above.
            unsafe { dev.widen(&w) }.map_err(|e| e.to_string())?;
            same(
                "widen",
                &f32_bits(&read::<D, f32>(dev, &wb, rows * width)),
                &f32_bits(&want),
            )?;
        }
    }
    Ok(())
}

/// The grouped row copy against its reading: three groups of different widths (one of
/// whole 16-byte units, an odd one, one word) in one launch, each over buffers of its
/// width, its items copying between buffers and within one, onto their own rows (which
/// copies nothing), and out of range (which copies nothing and raises the status bit);
/// then a launch of one group whose rows are not 16-byte aligned.
pub fn copies<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    let widths = [1028usize, 37, 1];
    let rows_of = [5usize, 9, 3];
    // Per group: three buffers (contents), and items (src buf, src row, dst buf, dst row).
    let mut host: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut items: Vec<Vec<[u32; 4]>> = Vec::new();
    for (gi, (&w, &rows)) in widths.iter().zip(&rows_of).enumerate() {
        let bufs: Vec<Vec<u32>> = (0..3)
            .map(|_| (0..w * rows).map(|_| (g.next_u64() >> 32) as u32).collect())
            .collect();
        // Destinations are distinct and never a source, so the launch has one outcome.
        let mut it = vec![[0, 0, 1, 0], [2, 1, 1, 1], [0, 2, 2, 0], [1, 2, 1, 2]];
        it.push([0, 1, 0, 1]); // onto its own row
        it.push([3, 0, 2, 1]); // a buffer past the table
        it.push([0, u(rows), 2, 2]); // a row past the buffer
        if gi == 0 {
            it.push([0, 3, 0, 4]); // within one buffer
        }
        host.push(bufs);
        items.push(it);
    }
    let mut want = host.clone();
    for (gi, it) in items.iter().enumerate() {
        let w = widths[gi];
        for &[sb, sr, db, dr] in it {
            let (sb, sr, db, dr) = (sb as usize, sr as usize, db as usize, dr as usize);
            if sb >= 3 || db >= 3 || sr >= rows_of[gi] || dr >= rows_of[gi] {
                continue;
            }
            let row: Vec<u32> = want[gi][sb][sr * w..(sr + 1) * w].to_vec();
            want[gi][db][dr * w..(dr + 1) * w].copy_from_slice(&row);
        }
    }
    let dbufs: Vec<Vec<super::Buf>> = host
        .iter()
        .map(|bs| bs.iter().map(|b| buf(dev, b)).collect())
        .collect();
    let arrays: Vec<[super::Buf; 4]> = items
        .iter()
        .map(|it| {
            let col = |c: usize| buf(dev, &it.iter().map(|x| x[c]).collect::<Vec<u32>>());
            [col(0), col(1), col(2), col(3)]
        })
        .collect();
    let status = zeros(dev, 4);
    let mut p = CopyParams {
        status: status.addr,
        groups: 3,
        ..CopyParams::default()
    };
    for gi in 0..3 {
        let grp = &mut p.group[gi];
        for (b, d) in dbufs[gi].iter().enumerate() {
            grp.buf[b] = d.addr;
            grp.rows[b] = rows_of[gi] as u64;
        }
        grp.src_buf = arrays[gi][0].addr;
        grp.src_row = arrays[gi][1].addr;
        grp.dst_buf = arrays[gi][2].addr;
        grp.dst_row = arrays[gi][3].addr;
        grp.width = u(widths[gi]);
        grp.items = u(items[gi].len());
    }
    // SAFETY: the buffers hold what the struct names.
    unsafe { dev.copy_rows(&p) }.map_err(|e| e.to_string())?;
    for gi in 0..3 {
        for b in 0..3 {
            same(
                &format!("copies: group {gi} buffer {b}"),
                &read::<D, u32>(dev, &dbufs[gi][b], widths[gi] * rows_of[gi]),
                &want[gi][b],
            )?;
        }
    }
    same(
        "copies: status",
        &read::<D, u32>(dev, &status, 1),
        &[STATUS_BAD_INDEX],
    )?;
    // Rows one word off 16-byte alignment: the word-at-a-time path.
    let w = 8usize;
    let src: Vec<u32> = (0..w * 4 + 1)
        .map(|_| (g.next_u64() >> 32) as u32)
        .collect();
    let sbuf = buf(dev, &src);
    let dst = zeros(dev, (w * 4 + 1) * 4);
    let one = |x: u32| buf(dev, &[x]);
    let (s0, s1, d0, d1) = (one(0), one(2), one(1), one(3));
    let mut q = CopyParams {
        status: status.addr,
        groups: 1,
        ..CopyParams::default()
    };
    q.group[0] = CopyGroup {
        src_buf: s0.addr,
        src_row: s1.addr,
        dst_buf: d0.addr,
        dst_row: d1.addr,
        width: u(w),
        items: 1,
        ..CopyGroup::default()
    };
    q.group[0].buf[0] = sbuf.addr + 4;
    q.group[0].rows[0] = 4;
    q.group[0].buf[1] = dst.addr + 4;
    q.group[0].rows[1] = 4;
    // SAFETY: as above.
    unsafe { dev.copy_rows(&q) }.map_err(|e| e.to_string())?;
    let got = read::<D, u32>(dev, &dst, w * 4 + 1);
    same(
        "copies: unaligned rows",
        &got[1 + 3 * w..1 + 4 * w],
        &src[1 + 2 * w..1 + 3 * w],
    )?;
    Ok(())
}

/// Every case, named.
pub fn all<D: QwenDevice>(dev: &D) -> Vec<(&'static str, Result<(), String>)> {
    vec![
        ("copies", copies(dev, 10)),
        ("norm", norm(dev, 1)),
        ("norm fused", norm_fused(dev, 11)),
        ("quant", quant(dev, 7)),
        ("conversions", conversions(dev, 8)),
        ("lin8", lin8(dev, 2)),
        ("linear", linear(dev, 3)),
        ("gate", gate(dev, 4)),
        ("attention", attention(dev, 5)),
        ("deltanet", deltanet(dev, 6)),
        ("dn recurrence", dn_recurrence(dev, 9)),
    ]
}

/// A norm's residual, normed rows, codes and scales.
type NormOutputs = (Vec<u16>, Vec<u16>, Vec<u8>, Vec<f32>);

/// The residual norm's fused forms against the launches they stand for, bit for bit: with
/// `add_parts` (a split GEMM's partial sums) against those sums added in split order from
/// the first, rounded once to BF16 (here, as `eidola_qwen_fast_split_sum` stores them),
/// then the norm with that BF16 `add`; with `codes`, the normed rows' codes and scales
/// against the quantiser's over the norm's output; and both at once. The residual updated
/// in place, the normed rows, the codes and the scales all compared, at a CTA's unit
/// (5,120) and a warp's (512, 384), one row and several, over rows with zeros, ties and
/// spikes; partials of 2 and 3 splits.
pub fn norm_fused<D: QwenDevice>(dev: &D, seed: u64) -> Result<(), String> {
    let mut g = Lcg(seed);
    for &(n, rows, splits) in &[
        (5120usize, 1usize, 3usize),
        (5120, 9, 2),
        (512, 1, 2),
        (512, 6, 3),
        (384, 13, 2),
    ] {
        let m_pad = rows.next_multiple_of(4);
        let mut x: Vec<f32> = (0..rows * n).map(|_| g.bf16(2.0)).collect();
        x[..128].fill(0.0);
        let w: Vec<f32> = (0..n).map(|_| 1.0 + g.bf16(0.5)).collect();
        // Partials whose sums land on BF16 ties and past the largest normal BF16 now and
        // then, and a block of zeros.
        let mut parts: Vec<f32> = (0..splits * m_pad * n)
            .map(|_| g.f32() * 3.0 - 1.5)
            .collect();
        for (i, v) in parts.iter_mut().enumerate() {
            if i % 97 == 5 {
                *v = f32::from_bits(0x3f80_8000);
            }
            if i % (m_pad * n) < 128 {
                *v = 0.0;
            }
        }
        if rows > 1 {
            parts[n + 7] = 1.0e38;
            parts[m_pad * n + n + 7] = 3.0e38;
        }
        // The sums as the split GEMM's sum stores them.
        let sums: Vec<u16> = (0..rows * n)
            .map(|i| {
                let mut acc = parts[i];
                for sp in 1..splits {
                    acc += parts[sp * m_pad * n + i];
                }
                eidola_engine_cuda::bf16::from_f32(acc)
            })
            .collect();
        let xb = bits(&x);
        for (with_parts, quantise) in [(false, true), (true, false), (true, true)] {
            let run = |fused: bool| -> Result<NormOutputs, String> {
                let (xd, wd) = (buf(dev, &xb), buf(dev, &w));
                let (ad, pd) = (buf(dev, &sums), buf(dev, &parts));
                let out = zeros(dev, rows * n * 2);
                let codes = zeros(dev, m_pad * n);
                let scales = zeros(dev, (n / 128) * m_pad * 4);
                let mut p = NormParams {
                    x: xd.addr,
                    weight: wd.addr,
                    out: out.addr,
                    rows: u(rows),
                    units: 1,
                    n: u(n),
                    x_stride: u(n),
                    add_stride: u(n),
                    out_stride: u(n),
                    eps: 1e-6,
                    ..NormParams::default()
                };
                if with_parts && fused {
                    p.add_parts = pd.addr;
                    p.add_splits = u(splits);
                    p.add_part_rows = u(m_pad);
                } else if with_parts {
                    p.add = ad.addr;
                }
                if quantise && fused {
                    p.codes = codes.addr;
                    p.scales = scales.addr;
                    p.m_pad = u(m_pad);
                }
                // SAFETY: every buffer holds what the struct names.
                unsafe { dev.norm(&p) }.map_err(|e| e.to_string())?;
                if quantise && !fused {
                    let q = QuantParams {
                        x: out.addr,
                        codes: codes.addr,
                        scales: scales.addr,
                        rows: u(rows),
                        k: u(n),
                        x_stride: u(n),
                        m_pad: u(m_pad),
                    };
                    // SAFETY: as above.
                    unsafe { dev.quant(&q) }.map_err(|e| e.to_string())?;
                }
                Ok((
                    read::<D, u16>(dev, &xd, rows * n),
                    read::<D, u16>(dev, &out, rows * n),
                    read::<D, u8>(dev, &codes, rows * n),
                    read::<D, f32>(dev, &scales, (n / 128) * m_pad),
                ))
            };
            let (a, b) = (run(false)?, run(true)?);
            let what = format!("{n} wide, {rows} rows, parts {with_parts}, codes {quantise}");
            same(&format!("{what}: residual"), &b.0, &a.0)?;
            same(&format!("{what}: normed"), &b.1, &a.1)?;
            same(&format!("{what}: codes"), &b.2, &a.2)?;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            same(&format!("{what}: scales"), &bits(&b.3), &bits(&a.3))?;
        }
    }
    Ok(())
}

/// The fast profile's BF16 GEMM (the DeltaNet's stacked `a` and `b` projections, and a
/// fixture's padded stack) rounded to BF16 by `eidola_qwen_round` as the program does,
/// against the exact linear: every output within one BF16 unit in the last place of the
/// exact one plus the f32 rounding of the sum's magnitude (asserted), the units-apart
/// histogram (recorded), and each row's bits alone and inside larger batches (asserted).
pub fn fast_bf16_gemm<E: QwenDevice, F: QwenDevice>(
    exact: &E,
    fast: &F,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    let mut report = Vec::new();
    for &(n, width, k) in &[
        (96usize, 96usize, 5120usize),
        (16, 12, 128),
        (256, 200, 640),
    ] {
        let rows_max = 64usize;
        let x: Vec<f32> = (0..rows_max * k).map(|_| g.bf16(4.0)).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| if i / k < width { g.bf16(0.05) } else { 0.0 })
            .collect();
        let (xb, wb) = (bits(&x), bits(&w));
        let (xe, we) = (buf(exact, &xb), buf(exact, &wb));
        let (xf, wf) = (buf(fast, &xb), buf(fast, &wb));
        let oe = zeros(exact, rows_max * n * 2);
        let tmp = zeros(fast, rows_max * n * 4);
        let lin =
            |x: u64, w: u64, out: u64, rows: usize, out_f32: u32, out_stride: usize| LinearParams {
                x,
                w,
                out,
                rows: u(rows),
                n: u(n),
                k: u(k),
                x_stride: u(k),
                out_stride: u(out_stride),
                out_f32,
            };
        // SAFETY: the buffers hold what the struct names.
        unsafe { exact.linear(&lin(xe.addr, we.addr, oe.addr, rows_max, 0, n), None) }
            .map_err(|e| e.to_string())?;
        let want = read::<E, u16>(exact, &oe, rows_max * n);
        let run = |rows: usize, first: usize| -> Result<Vec<f32>, String> {
            let out = zeros(fast, rows * width * 4);
            let r = RoundParams {
                x: tmp.addr,
                out: out.addr,
                rows: u(rows),
                width: u(width),
                x_stride: u(n),
                out_stride: u(width),
                out_f32: 1,
                reserved: 0,
            };
            // SAFETY: `rows` rows from `first`, the weight, the f32 scratch and the output.
            unsafe {
                fast.gemm_bf16(&lin(
                    xf.addr + (first * k * 2) as u64,
                    wf.addr,
                    tmp.addr,
                    rows,
                    1,
                    n,
                ))
                .map_err(|e| e.to_string())?;
                fast.round(&r).map_err(|e| e.to_string())?;
            }
            Ok(read::<F, f32>(fast, &out, rows * width))
        };
        let batch = run(rows_max, 0)?;
        let mut hist = [0usize; 5];
        for r in 0..rows_max {
            for c in 0..width {
                let e = eidola_engine_cuda::bf16::to_f32(want[r * n + c]);
                let f = batch[r * width + c];
                if f.to_bits() & 0xffff != 0 {
                    return Err(format!(
                        "fast gemm {n}x{k}: row {r} col {c}: {f} is not BF16"
                    ));
                }
                let mag: f32 = (0..k).map(|i| (x[r * k + i] * w[c * k + i]).abs()).sum();
                let sum = mag * (k as f32) * f32::EPSILON;
                let bound = (e.abs() + sum) / 64.0 + sum;
                if (f - e).abs() > bound {
                    return Err(format!(
                        "fast gemm {n}x{k}: row {r} col {c}: {f}, exact {e}, past {bound}"
                    ));
                }
                let d = usize::try_from(
                    (ord16(eidola_engine_cuda::bf16::from_f32(f)) - ord16(want[r * n + c]))
                        .unsigned_abs(),
                )
                .expect("small");
                hist[d.min(4)] += 1;
            }
        }
        report.push(format!("{width}/{n}x{k}: ulp 0/1/2/3/4+ = {hist:?}"));
        for &(rows, first) in &[
            (1usize, 0usize),
            (1, 13),
            (1, 63),
            (5, 3),
            (17, 40),
            (32, 32),
        ] {
            let got = run(rows, first)?;
            same(
                &format!(
                    "fast gemm {n}x{k}: rows {first}..{} alone against the batch",
                    first + rows
                ),
                &f32_bits(&got),
                &f32_bits(&batch[first * width..(first + rows) * width]),
            )?;
        }
    }
    Ok(report.join("; "))
}

/// What the fast profile's linears do against the exact ones: per shape and row count,
/// how many BF16 outputs differ and by how many units in the last place (recorded, not
/// asserted: the bound is fixed from these measurements), and whether every row's outputs
/// are the same bits computed alone and inside every larger batch (asserted: the fast
/// profile's reproducibility between calls rests on it).
pub fn fast_linears<E: QwenDevice, F: QwenDevice>(
    exact: &E,
    fast: &F,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    let mut report = Vec::new();
    // The last splits K in three (`fp8_splits`).
    for &(n, k) in &[(1024usize, 640usize), (512, 1536), (256, 128), (1024, 3072)] {
        let (codes, scales) = fp8_weight(&mut g, n, k);
        let ts = transpose_scales(&scales, n, k);
        let rows_max = 64usize;
        let parts = zeros(fast, MAX_SPLITS as usize * rows_max * n * 4);
        let x: Vec<f32> = (0..rows_max * k).map(|_| g.bf16(3.0)).collect();
        let run = |dev: &dyn Fn(&QuantParams, &Lin8Params) -> Result<(), String>,
                   rows: usize,
                   first: usize,
                   xb: u64,
                   cb: u64,
                   sb: u64,
                   ob: u64,
                   wb: u64,
                   wsb: u64| {
            let m_pad = rows.next_multiple_of(4);
            let q = QuantParams {
                x: xb + (first * k * 2) as u64,
                codes: cb,
                scales: sb,
                rows: u(rows),
                k: u(k),
                x_stride: u(k),
                m_pad: u(m_pad),
            };
            let l = Lin8Params {
                a: cb,
                a_scales: sb,
                w: wb,
                w_scales: wsb,
                out: ob,
                rows: u(rows),
                n: u(n),
                k: u(k),
                m_pad: u(m_pad),
                out_stride: u(n),
                reserved: 0,
            };
            dev(&q, &l)
        };
        let launch_e = |q: &QuantParams, l: &Lin8Params| -> Result<(), String> {
            // SAFETY: the buffers below hold what the structs name.
            unsafe {
                exact.quant(q).map_err(|e| e.to_string())?;
                exact.lin8(l, None).map_err(|e| e.to_string())
            }
        };
        let launch_f = |q: &QuantParams, l: &Lin8Params| -> Result<(), String> {
            // SAFETY: as above, on the fast device.
            unsafe {
                fast.quant(q).map_err(|e| e.to_string())?;
                fast.lin8(l, Some(parts.addr)).map_err(|e| e.to_string())
            }
        };
        let (xe, we, wse) = (buf(exact, &bits(&x)), buf(exact, &codes), buf(exact, &ts));
        let (xf, wf, wsf) = (buf(fast, &bits(&x)), buf(fast, &codes), buf(fast, &ts));
        let ce = zeros(exact, rows_max * k);
        let se = zeros(exact, (k / 128) * rows_max * 4);
        let oe = zeros(exact, rows_max * n * 2);
        let cf = zeros(fast, rows_max * k);
        let sf = zeros(fast, (k / 128) * rows_max * 4);
        let of = zeros(fast, rows_max * n * 2);
        run(
            &launch_e, rows_max, 0, xe.addr, ce.addr, se.addr, oe.addr, we.addr, wse.addr,
        )?;
        run(
            &launch_f, rows_max, 0, xf.addr, cf.addr, sf.addr, of.addr, wf.addr, wsf.addr,
        )?;
        let want = read::<E, u16>(exact, &oe, rows_max * n);
        let batch = read::<F, u16>(fast, &of, rows_max * n);
        let mut hist = [0usize; 5];
        for (a, b) in want.iter().zip(&batch) {
            let d = usize::try_from((ord16(*a) - ord16(*b)).unsigned_abs()).expect("small");
            hist[d.min(4)] += 1;
        }
        report.push(format!("{n}x{k}: ulp 0/1/2/3/4+ = {hist:?}"));
        // Every row alone and in batches of 5, 17 and 64, at several offsets: one bits.
        for &(rows, first) in &[(1usize, 0usize), (1, 13), (1, 63), (5, 3), (17, 40)] {
            let o = zeros(fast, rows.next_multiple_of(4) * n * 2);
            run(
                &launch_f, rows, first, xf.addr, cf.addr, sf.addr, o.addr, wf.addr, wsf.addr,
            )?;
            let got = read::<F, u16>(fast, &o, rows * n);
            same(
                &format!(
                    "fast {n}x{k}: rows {first}..{} alone against the batch",
                    first + rows
                ),
                &got,
                &batch[first * n..(first + rows) * n],
            )?;
        }
    }
    Ok(report.join("; "))
}

/// The fast profile's small-N BF16 GEMM (`qwen_fast.cuh`) as its body orders it: lane `l`
/// of 32 sums its 8-element chunks `l, l + 32, …` by fused multiply-adds from +0, then the
/// xor butterfly (16 down to 1); every lane ends with lane 0's sum.
pub fn small_gemm_model(x: &[f32], w: &[f32], rows: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n];
    for r in 0..rows {
        for o in 0..n {
            let mut lanes = [0.0f32; 32];
            for (l, lane) in lanes.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for c in (l..k / 8).step_by(32) {
                    for e in 0..8 {
                        let i = c * 8 + e;
                        acc = x[r * k + i].mul_add(w[o * k + i], acc);
                    }
                }
                *lane = acc;
            }
            let mut off = 16;
            while off > 0 {
                let prev = lanes;
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane = prev[l] + prev[l ^ off];
                }
                off /= 2;
            }
            out[r * n + o] = lanes[0];
        }
    }
    out
}

/// A runner of the small-N GEMM: `(x, w, rows, first row, n, k)` to the f32 outputs of
/// rows `first .. first + rows`.
pub trait SmallGemmRun:
    Fn(&[u16], &[u16], usize, usize, usize, usize) -> Result<Vec<f32>, String>
{
}
impl<F: Fn(&[u16], &[u16], usize, usize, usize, usize) -> Result<Vec<f32>, String>> SmallGemmRun
    for F
{
}
pub type SmallGemm<'a> = &'a dyn SmallGemmRun;

/// The small-N GEMM against [`small_gemm_model`] bit for bit, over a whole batch and over
/// rows alone and in short batches at several offsets (so every row sits in several
/// positions of a CTA's four).
pub fn small_gemm(run: SmallGemm<'_>, seed: u64) -> Result<String, String> {
    let mut g = Lcg(seed);
    let mut report = Vec::new();
    for &(n, k) in &[(96usize, 5120usize), (16, 128), (37, 640), (5, 264)] {
        let rows_max = 70usize;
        let x: Vec<f32> = (0..rows_max * k).map(|_| g.bf16(4.0)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| g.bf16(0.05)).collect();
        let (xb, wb) = (bits(&x), bits(&w));
        let want = small_gemm_model(&x, &w, rows_max, n, k);
        let got = run(&xb, &wb, rows_max, 0, n, k)?;
        same(
            &format!("small gemm {n}x{k}"),
            &f32_bits(&got),
            &f32_bits(&want),
        )?;
        for &(rows, first) in &[(1usize, 0usize), (1, 13), (3, 5), (5, 64), (17, 2)] {
            let got = run(&xb, &wb, rows, first, n, k)?;
            same(
                &format!("small gemm {n}x{k}: rows {first}..{}", first + rows),
                &f32_bits(&got),
                &f32_bits(&want[first * n..(first + rows) * n]),
            )?;
        }
        report.push(format!("{n}x{k}"));
    }
    Ok(report.join(", "))
}

/// [`small_gemm`]'s runner on a device's `gemm_bf16`.
pub fn small_gemm_on<D: QwenDevice>(dev: &D) -> impl SmallGemmRun + '_ {
    move |x, w, rows, first, n, k| {
        let (xb, wb) = (buf(dev, x), buf(dev, w));
        let out = zeros(dev, rows * n * 4);
        let p = LinearParams {
            x: xb.addr + (first * k * 2) as u64,
            w: wb.addr,
            out: out.addr,
            rows: u(rows),
            n: u(n),
            k: u(k),
            x_stride: u(k),
            out_stride: u(n),
            out_f32: 1,
        };
        // SAFETY: the buffers hold what the struct names.
        unsafe { dev.gemm_bf16(&p) }.map_err(|e| e.to_string())?;
        Ok(read::<D, f32>(dev, &out, rows * n))
    }
}

/// A reference form compiled for the host (`qwen_common::host_body`): `(params, grid x,
/// grid y)` over host buffers.
pub type Reference<'a, P> = &'a dyn Fn(&P, u32, u32);

/// A BF16 bit pattern: mostly a random value of magnitude up to `scale`, with one in
/// `rare` an edge (a NaN with or without a payload, an infinity, a subnormal, a signed
/// zero, the largest finite, a tie-prone small integer).
fn edge_bf16(g: &mut Lcg, scale: f32, rare: u64) -> u16 {
    if g.below(rare) != 0 {
        return eidola_engine_cuda::bf16::from_f32(g.f32() * scale);
    }
    [
        0x7fc0u16, 0xffc1, 0x7f81, 0x7f80, 0xff80, 0x0001, 0x807f, 0x0080, 0x8000, 0x0000, 0x7f7f,
        0xff7f, 0x3f80, 0xbfc0,
    ][usize::try_from(g.below(14)).expect("small")]
}

/// The norm's kernel form against its reference form (`norm_reference_block`, compiled
/// for the host): the residual and every output's bits, units a CTA and a warp each, in
/// 16-byte vectors and element by element (odd widths, strides and unaligned arrays),
/// with and without the residual add, rotated units, over random rows and rows of edge
/// values (NaNs, infinities, subnormals, a residual add that overflows).
pub fn norm_forms<D: QwenDevice>(
    dev: &D,
    reference: Reference<'_, NormParams>,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    // (rows, units, n, x unit stride, out unit stride, residual add, rotary, element
    // offset of x / add / out, f32 offset of the weight)
    #[allow(clippy::type_complexity)]
    let configs: &[(usize, usize, usize, usize, usize, bool, usize, usize, usize)] = &[
        (3, 1, 5120, 0, 0, true, 0, 0, 0),
        (2, 1, 8192, 0, 0, true, 0, 0, 0),
        (2, 1, 1032, 0, 0, true, 0, 0, 0),
        (4, 1, 5120, 0, 0, false, 0, 0, 0),
        (64, 1, 5120, 0, 0, true, 0, 0, 0),
        (2, 1, 8191, 0, 0, true, 0, 0, 0),
        (3, 1, 5120, 0, 0, true, 0, 1, 0),
        (2, 1, 5120, 0, 0, true, 0, 0, 1),
        (5, 1, 200, 0, 0, true, 0, 0, 0),
        (3, 1, 1024, 0, 0, true, 0, 0, 0),
        (4, 1, 17, 0, 0, true, 0, 0, 0),
        (1, 1, 1, 0, 0, true, 0, 0, 0),
        (6, 1, 1001, 0, 0, true, 0, 0, 0),
        (9, 3, 256, 512, 256, false, 0, 0, 0),
        (4, 3, 256, 512, 256, false, 64, 0, 0),
        (4, 3, 256, 513, 256, false, 64, 0, 0),
        (3, 2, 128, 128, 128, false, 32, 0, 0),
        (13, 4, 256, 256, 256, false, 64, 0, 0),
        (300, 24, 256, 512, 256, false, 64, 0, 0),
    ];
    let max_pos = 4096usize;
    let rot_tables = |rotary: usize, g: &mut Lcg| {
        let cos: Vec<f32> = (0..max_pos * rotary).map(|_| g.f32()).collect();
        let sin: Vec<f32> = (0..max_pos * rotary).map(|_| g.f32()).collect();
        (cos, sin)
    };
    for &(rows, units, n, xu, ou, with_add, rotary, off, w_off) in configs {
        let x_stride = if units == 1 { n } else { (units - 1) * xu + n };
        let out_stride = if units == 1 { n } else { (units - 1) * ou + n };
        let xs = off + rows * x_stride;
        let mut x = vec![0u16; xs];
        let mut add = vec![0u16; xs];
        for r in 0..rows {
            // Every third row carries edge values.
            let rare = if r % 3 == 1 { 64 } else { u64::MAX };
            for i in 0..x_stride {
                x[off + r * x_stride + i] = edge_bf16(&mut g, 4.0, rare);
                add[off + r * x_stride + i] = edge_bf16(&mut g, 2.0, rare);
            }
        }
        if rows > 2 {
            // A residual add past the largest finite.
            x[off + 2 * x_stride] = 0x7f7f;
            add[off + 2 * x_stride] = 0x7f7f;
        }
        let w: Vec<f32> = (0..w_off + n).map(|_| 1.0 + g.bf16(0.5)).collect();
        let (cos, sin) = if rotary > 0 {
            rot_tables(rotary, &mut g)
        } else {
            (vec![0.0], vec![0.0])
        };
        let positions: Vec<u32> = (0..rows)
            .map(|_| u32::try_from(g.below(max_pos as u64)).expect("small"))
            .collect();
        let out0 = vec![0x5555u16; off + rows * out_stride];
        let (xb, ab, wb, ob) = (buf(dev, &x), buf(dev, &add), buf(dev, &w), buf(dev, &out0));
        let (cb, sb, pb) = (buf(dev, &cos), buf(dev, &sin), buf(dev, &positions));
        let p = NormParams {
            x: xb.addr + 2 * off as u64,
            add: if with_add {
                ab.addr + 2 * off as u64
            } else {
                0
            },
            weight: wb.addr + 4 * w_off as u64,
            out: ob.addr + 2 * off as u64,
            rope_cos: if rotary > 0 { cb.addr } else { 0 },
            rope_sin: if rotary > 0 { sb.addr } else { 0 },
            positions: if rotary > 0 { pb.addr } else { 0 },
            rows: u(rows),
            units: u(units),
            n: u(n),
            x_stride: u(x_stride),
            x_unit_stride: u(xu),
            add_stride: u(x_stride),
            out_stride: u(out_stride),
            out_unit_stride: u(ou),
            rotary: u(rotary),
            eps: 1e-6,
            ..NormParams::default()
        };
        // SAFETY: every buffer holds what the struct names.
        unsafe { dev.norm(&p) }.map_err(|e| e.to_string())?;
        let (mut hx, mut hout) = (x.clone(), out0.clone());
        let h = NormParams {
            x: hx.as_mut_ptr() as u64 + 2 * off as u64,
            add: if with_add {
                add.as_ptr() as u64 + 2 * off as u64
            } else {
                0
            },
            weight: w.as_ptr() as u64 + 4 * w_off as u64,
            out: hout.as_mut_ptr() as u64 + 2 * off as u64,
            rope_cos: if rotary > 0 { cos.as_ptr() as u64 } else { 0 },
            rope_sin: if rotary > 0 { sin.as_ptr() as u64 } else { 0 },
            positions: if rotary > 0 {
                positions.as_ptr() as u64
            } else {
                0
            },
            ..p
        };
        reference(&h, u(units), u(rows));
        let what = format!("norm forms {rows}×{units}×{n} (rotary {rotary}, offset {off}/{w_off})");
        same(
            &format!("{what}: residual"),
            &read::<D, u16>(dev, &xb, xs),
            &hx,
        )?;
        same(
            &format!("{what}: out"),
            &read::<D, u16>(dev, &ob, out0.len()),
            &hout,
        )?;
    }
    Ok(format!("{} launches", configs.len()))
}

/// The gated norm's kernel form against its reference form (`dn_norm_reference_block`,
/// compiled for the host): every output's bits, heads moved four values a lane and
/// element by element (odd head widths and strides, an unaligned array), over random
/// heads and heads of edge values.
pub fn dn_norm_forms<D: QwenDevice>(
    dev: &D,
    reference: Reference<'_, DnNormParams>,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    // (rows, value heads, value dim, z's extra stride, f32 offset of `o`)
    let configs: &[(usize, usize, usize, usize, usize)] = &[
        (5, 48, 128, 0, 0),
        (3, 6, 128, 3, 0),
        (7, 4, 64, 0, 0),
        (4, 3, 33, 1, 0),
        (2, 5, 17, 0, 0),
        (3, 4, 128, 0, 1),
        (130, 48, 128, 0, 0),
    ];
    for &(rows, vh, vd, z_extra, o_off) in configs {
        let width = vh * vd;
        let z_stride = width + z_extra;
        let o: Vec<f32> = (0..o_off + rows * width)
            .map(|i| {
                // Every fifth head carries edge values.
                let rare = if (i / vd) % 5 == 2 { 32 } else { u64::MAX };
                eidola_engine_cuda::bf16::to_f32(edge_bf16(&mut g, 3.0, rare))
            })
            .collect();
        let z: Vec<u16> = (0..rows * z_stride)
            .map(|i| {
                let rare = if (i / vd) % 7 == 3 { 16 } else { u64::MAX };
                edge_bf16(&mut g, 12.0, rare)
            })
            .collect();
        let w: Vec<f32> = (0..vd).map(|_| g.bf16(1.5)).collect();
        let out0 = vec![0x5555u16; rows * width];
        let (obuf, zb, wb, outb) = (buf(dev, &o), buf(dev, &z), buf(dev, &w), buf(dev, &out0));
        let p = DnNormParams {
            o: obuf.addr + 4 * o_off as u64,
            z: zb.addr,
            weight: wb.addr,
            out: outb.addr,
            rows: u(rows),
            v_heads: u(vh),
            v_dim: u(vd),
            z_stride: u(z_stride),
            eps: 1e-6,
            reserved: 0,
        };
        // SAFETY: every buffer holds what the struct names.
        unsafe { dev.dn_norm(&p) }.map_err(|e| e.to_string())?;
        let mut hout = out0.clone();
        let h = DnNormParams {
            o: o.as_ptr() as u64 + 4 * o_off as u64,
            z: z.as_ptr() as u64,
            weight: w.as_ptr() as u64,
            out: hout.as_mut_ptr() as u64,
            ..p
        };
        reference(&h, u(vh), u(rows));
        same(
            &format!("gated norm forms {rows}×{vh}×{vd} (z stride {z_stride}, offset {o_off})"),
            &read::<D, u16>(dev, &outb, out0.len()),
            &hout,
        )?;
    }
    Ok(format!("{} launches", configs.len()))
}

/// The widening's kernel form against its reference form (`widen_thread`, compiled for
/// the host): every output's bits (NaN payloads included), eight elements a thread in
/// 16-byte vectors and element by element (odd widths and strides, unaligned arrays).
pub fn widen_forms<D: QwenDevice>(
    dev: &D,
    reference: Reference<'_, WidenParams>,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    // (rows, width, x stride, out stride, element offset of x, of out)
    let configs: &[(usize, usize, usize, usize, usize, usize)] = &[
        (5, 10_240, 10_240, 10_240, 0, 0),
        (3, 48, 96, 48, 0, 0),
        (4, 300, 304, 300, 0, 0),
        (3, 2056, 2056, 2060, 1, 0),
        (2, 2048, 2048, 2048, 0, 1),
        (1, 7, 7, 7, 0, 0),
        (2, 4104, 4104, 4106, 0, 0),
    ];
    for &(rows, width, xs, os, xo, oo) in configs {
        let x: Vec<u16> = (0..xo + rows * xs)
            .map(|_| u16::try_from(g.below(1 << 16)).expect("16 bits"))
            .collect();
        let out0 = vec![0x5555_5555u32; oo + rows * os];
        let (xb, ob) = (buf(dev, &x), buf(dev, &out0));
        let p = WidenParams {
            x: xb.addr + 2 * xo as u64,
            out: ob.addr + 4 * oo as u64,
            rows: u(rows),
            width: u(width),
            x_stride: u(xs),
            out_stride: u(os),
        };
        // SAFETY: every buffer holds what the struct names.
        unsafe { dev.widen(&p) }.map_err(|e| e.to_string())?;
        let mut hout = out0.clone();
        let h = WidenParams {
            x: x.as_ptr() as u64 + 2 * xo as u64,
            out: hout.as_mut_ptr() as u64 + 4 * oo as u64,
            ..p
        };
        reference(&h, u(width.div_ceil(256)), u(rows));
        same(
            &format!("widen forms {rows}×{width} (strides {xs}/{os}, offsets {xo}/{oo})"),
            &read::<D, u32>(dev, &ob, out0.len()),
            &hout,
        )?;
    }
    Ok(format!("{} launches", configs.len()))
}

/// The quantiser's kernel form against its reference form (`quant_thread`, compiled for
/// the host) over every BF16 value: for each of 96 block maxima (the edges of the
/// format, of E4M3's range and of the scale's, and random ones), blocks holding that
/// maximum and every bit pattern whose magnitude is at most it (NaNs included), both
/// signs; every code's and scale's bits.
pub fn quant_sweep<D: QwenDevice>(
    dev: &D,
    reference: &dyn Fn(&QuantParams, u32, u32),
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    let mut maxima: Vec<u16> = vec![
        0x0001, 0x0002, 0x007f, 0x0080, 0x0081, 0x0100, 0x1000, 0x3a00, 0x3b00, 0x3c00, 0x3c80,
        0x3f80, 0x3fc0, 0x4000, 0x43df, 0x43e0, 0x43e1, 0x4400, 0x5000, 0x6000, 0x7000, 0x7f00,
        0x7f7e, 0x7f7f, 0x7f80, 0x0000,
    ];
    while maxima.len() < 96 {
        maxima.push(u16::try_from(g.below(0x7f80)).expect("16 bits"));
    }
    let k = 1024usize;
    let mut x: Vec<u16> = Vec::new();
    for &m in &maxima {
        // Every pattern of magnitude at most `m`, and every NaN, in a block order of its
        // own; each block's first element is `m` (or `-m`).
        let mut pats: Vec<u16> = (0..=0xffffu16)
            .filter(|&b| (b & 0x7fff) <= m || (b & 0x7fff) > 0x7f80)
            .collect();
        for i in (1..pats.len()).rev() {
            let j = usize::try_from(g.below(i as u64 + 1)).expect("small");
            pats.swap(i, j);
        }
        for (c, chunk) in pats.chunks(127).enumerate() {
            x.push(if c % 2 == 0 { m } else { m | 0x8000 });
            x.extend_from_slice(chunk);
            x.resize(x.len().next_multiple_of(128), m);
        }
    }
    x.resize(x.len().next_multiple_of(k), 0);
    let rows = x.len() / k;
    let m_pad = rows.next_multiple_of(4);
    let xb = buf(dev, &x);
    let cb = zeros(dev, rows * k);
    let sb = zeros(dev, (k / 128) * m_pad * 4);
    let q = QuantParams {
        x: xb.addr,
        codes: cb.addr,
        scales: sb.addr,
        rows: u(rows),
        k: u(k),
        x_stride: u(k),
        m_pad: u(m_pad),
    };
    // SAFETY: the buffers hold what the struct names.
    unsafe { dev.quant(&q) }.map_err(|e| e.to_string())?;
    let mut want_codes = vec![0u8; rows * k];
    let mut want_scales = vec![0.0f32; (k / 128) * m_pad];
    let h = QuantParams {
        x: x.as_ptr() as u64,
        codes: want_codes.as_mut_ptr() as u64,
        scales: want_scales.as_mut_ptr() as u64,
        ..q
    };
    reference(&h, u((k / 128).div_ceil(128)), u(rows));
    same(
        "quant sweep codes",
        &read::<D, u8>(dev, &cb, rows * k),
        &want_codes,
    )?;
    same(
        "quant sweep scales",
        &f32_bits(&read::<D, f32>(dev, &sb, (k / 128) * m_pad)),
        &f32_bits(&want_scales),
    )?;
    Ok(format!("{} maxima, {rows} rows of {k}", maxima.len()))
}

/// The small-N GEMM's two forms (`small`, `tiled`) give every row the same bits: a
/// batch past the tiled form's rows, over the released shape and odd ones, against each
/// other, and rows alone and in short batches at several offsets of the tiled form
/// against the batch.
pub fn small_gemm_forms(
    small: SmallGemm<'_>,
    tiled: SmallGemm<'_>,
    seed: u64,
) -> Result<String, String> {
    let mut g = Lcg(seed);
    let mut report = Vec::new();
    for &(n, k, rows) in &[
        (96usize, 5120usize, 300usize),
        (16, 128, 133),
        (37, 640, 129),
        (5, 264, 17),
    ] {
        let x: Vec<f32> = (0..rows * k).map(|_| g.bf16(4.0)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| g.bf16(0.05)).collect();
        let (xb, wb) = (bits(&x), bits(&w));
        let want = small(&xb, &wb, rows, 0, n, k)?;
        same(
            &format!("small gemm forms {n}x{k}, {rows} rows"),
            &f32_bits(&tiled(&xb, &wb, rows, 0, n, k)?),
            &f32_bits(&want),
        )?;
        for &(r, first) in &[(1usize, 0usize), (1, 13), (9, 5), (17, 2)] {
            let r = r.min(rows - first);
            same(
                &format!("small gemm forms {n}x{k}: rows {first}..{}", first + r),
                &f32_bits(&tiled(&xb, &wb, r, first, n, k)?),
                &f32_bits(&want[first * n..(first + r) * n]),
            )?;
        }
        report.push(format!("{n}x{k}x{rows}"));
    }
    Ok(report.join(", "))
}
