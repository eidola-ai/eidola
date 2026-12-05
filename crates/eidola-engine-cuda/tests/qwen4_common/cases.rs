//! The Qwen4 kernels' cases: each a [`Job`] whose expected bytes come from
//! `eidola-engine-model`'s `qwen4` reference (the function each kernel body names), at the
//! model's widths and at small widths with tails and other orders and taps.

use std::sync::Arc;

use eidola_engine_model::deltanet::gated_norm_with;
use eidola_engine_model::linear::{
    Bf16Matrix, Fp8Linear, Stored, act_quant, lin8_rows, linear_bf16_dense, linear_bf16_rows,
};
use eidola_engine_model::numeric::fp8_e4m3_to_f32;
use eidola_engine_model::qwen4::config::{MoeSpec, NgramSpec};
use eidola_engine_model::qwen4::mixer::{MixerWeights, combine, mix};
use eidola_engine_model::qwen4::moe::{ExpertWeights, MoeWeights, moe, route};
use eidola_engine_model::qwen4::ngram::{
    InjectWeights, NgramState, inject, layer_multipliers, row_ids, table_layout,
};
use eidola_engine_model::qwen4::norm::zrms_grouped;
use eidola_engine_model::rounding::{bf16_round, exp32, sigmoid32, silu32};
use eidola_engine_model::tensor::Matrix;

use eidola_engine_cuda::mimo::engine_ops::expert_placement;

use super::*;

const EPS: f32 = 1e-6;
/// The model's reset token (its end-of-sequence id).
const RESET: u32 = 248_044;
/// The model's vocabulary.
const VOCAB: usize = 248_320;

fn u32_of(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

/// `1 + w` of a zero-centred norm, `w` a small BF16 value.
fn norm_weight(g: &mut Lcg, n: usize) -> Vec<f32> {
    (0..n).map(|_| 1.0 + g.bf16(0.25)).collect()
}

fn bf16_matrix(rows: usize, cols: usize, data: &[f32]) -> Bf16Matrix {
    let bytes = le_bytes(&bits(data));
    Bf16Matrix {
        rows,
        cols,
        data: Stored::Owned(Arc::new(bytes)),
    }
}

/// `rows` rows of `width` values at a stride of `stride`, padded with `pad`.
fn strided(data: &[f32], width: usize, stride: usize, pad: f32) -> Vec<f32> {
    let mut out = Vec::new();
    for row in data.chunks_exact(width) {
        out.extend_from_slice(row);
        out.resize(out.len() + stride - width, pad);
    }
    out
}

fn strided_bits(data: &[f32], width: usize, stride: usize) -> Vec<u16> {
    bits(&strided(data, width, stride, -3.0))
}

// ---- the hashed n-gram embedding ----

fn spec(ngram_size: usize, heads_per_ngram: usize, head_dim: usize, taps: usize) -> NgramSpec {
    NgramSpec {
        ngram_size,
        heads_per_ngram,
        embed_dim: (ngram_size - 1) * heads_per_ngram * head_dim,
        vocab_base: 50,
        divisible_by: 16,
        split_parts: 1,
        seed: 0x5eed,
        conv_kernel: taps,
        reset_token: RESET,
    }
}

/// An E4M3 code of a finite value (no NaN).
fn finite_code(g: &mut Lcg) -> u8 {
    loop {
        let c = u8::try_from(g.below(256)).unwrap();
        if c & 0x7f != 0x7f {
            return c;
        }
    }
}

/// The gather of `tokens` with their contexts against `row_ids` and the table's rows,
/// a table of `table_rows` rows (short of the layout's, for the heads past it).
fn gather_job(
    label: &str,
    spec: &NgramSpec,
    multipliers: &[u64],
    rows: &[(u32, Vec<u32>)],
    table_rows: Option<u64>,
    g: &mut Lcg,
) -> Job {
    let layout = table_layout(spec, 0);
    let hd = spec.head_dim();
    let heads = spec.heads();
    let table_rows = table_rows.unwrap_or(layout.padded_rows);
    let table: Vec<u8> = (0..usize::try_from(table_rows).unwrap() * hd)
        .map(|_| finite_code(g))
        .collect();
    let scale = 0.007_812_5f32 * 1.5;
    let width = heads * hd;
    let stride = width + 8;
    let mut a = Arena::default();
    let tokens = a.put(&rows.iter().map(|r| r.0).collect::<Vec<_>>());
    let context = a.put(
        &rows
            .iter()
            .flat_map(|r| r.1.iter().copied())
            .collect::<Vec<_>>(),
    );
    let table_at = a.put(&table);
    let mult = a.put(multipliers);
    let sizes = a.put(&layout.sizes);
    let offsets = a.put(&layout.offsets);
    let out = a.space(rows.len() * stride * 2, 0x5a);
    let status = a.put(&[0x1u32]);
    let mut want = vec![0u16; rows.len() * stride];
    let mut bad = false;
    for (r, (token, ctx)) in rows.iter().enumerate() {
        let ids = row_ids(spec, &layout, multipliers, ctx, *token);
        for (h, &id) in ids.iter().enumerate() {
            let dst = &mut want[r * stride + h * hd..r * stride + (h + 1) * hd];
            if id >= table_rows {
                bad = true;
                dst.fill(0);
                continue;
            }
            let row = usize::try_from(id).unwrap() * hd;
            for (o, &code) in dst.iter_mut().zip(&table[row..row + hd]) {
                *o = eidola_engine_cuda::bf16::from_f32(bf16_round(fp8_e4m3_to_f32(code) * scale));
            }
        }
        for o in &mut want[r * stride + width..(r + 1) * stride] {
            *o = 0x5a5a;
        }
    }
    let p = NgramGatherParams {
        tokens,
        context,
        table: table_at,
        multipliers: mult,
        sizes,
        offsets,
        out,
        status,
        table_rows,
        rows: u32_of(rows.len()),
        ngram_size: u32_of(spec.ngram_size),
        heads_per_ngram: u32_of(spec.heads_per_ngram),
        head_dim: u32_of(hd),
        out_stride: u32_of(stride),
        reset_token: spec.reset_token,
        scale,
        reserved: 0,
    };
    let mut job = Job::new(label, a);
    job.calls.push(Call::NgramGather(p));
    job.expect("E", out, &want);
    job.expect(
        "status",
        status,
        &[0x1u32 | if bad { STATUS_BAD_ROW } else { 0 }],
    );
    job
}

/// Every context of `n − 1` ids from `{reset, a, b}` for every token of `{reset, c}`:
/// each reset pattern, the token itself a reset or not.
fn reset_patterns(n: usize, g: &mut Lcg) -> Vec<(u32, Vec<u32>)> {
    let mut rows = Vec::new();
    let ctx = n - 1;
    let pick = |g: &mut Lcg| u32::try_from(g.below(VOCAB as u64)).unwrap();
    for mask in 0..3usize.pow(u32_of(ctx)) {
        for token_reset in [false, true] {
            let mut m = mask;
            let c: Vec<u32> = (0..ctx)
                .map(|_| {
                    let v = m % 3;
                    m /= 3;
                    if v == 0 { RESET } else { pick(g) }
                })
                .collect();
            let token = if token_reset { RESET } else { pick(g) };
            rows.push((token, c));
        }
    }
    rows
}

pub fn ngram_gather(g: &mut Lcg) -> Vec<Job> {
    let mut jobs = Vec::new();
    for (n, hpn, hd) in [(3, 8, 128), (3, 8, 8), (2, 3, 24), (4, 2, 40)] {
        let s = spec(n, hpn, hd, 4);
        let m = layer_multipliers(VOCAB, n, 0, s.seed);
        let rows = reset_patterns(n, g);
        jobs.push(gather_job(
            &format!("ngram gather, order {n}, {hpn} heads of {hd}"),
            &s,
            &m,
            &rows,
            None,
            g,
        ));
    }
    // The widest products: the largest odd multipliers the hash admits for the
    // vocabulary, with the largest ids.
    let s = spec(3, 8, 16, 4);
    let max = ((1u64 << 63) - 1) / VOCAB as u64;
    let edge = [max | 1, (max / 2) | 1, (max - 8) | 1];
    let top = u32::try_from(VOCAB - 1).unwrap();
    let rows = vec![
        (top, vec![top, top]),
        (top, vec![top - 1, top - 2]),
        (top - 3, vec![RESET, top]),
        (0, vec![0, top]),
    ];
    jobs.push(gather_job(
        "ngram gather, edge multipliers",
        &s,
        &edge,
        &rows,
        None,
        g,
    ));
    // A table short of the layout: the heads past it read zeros and raise the status.
    let s = spec(3, 4, 8, 4);
    let layout = table_layout(&s, 0);
    let m = layer_multipliers(VOCAB, 3, 0, s.seed);
    let rows = reset_patterns(3, g);
    jobs.push(gather_job(
        "ngram gather, a short table",
        &s,
        &m,
        &rows,
        Some(layout.offsets[5]),
        g,
    ));
    jobs
}

// ---- the n-gram injection ----

struct InjectCase {
    streams: usize,
    hidden: usize,
    ngram_size: usize,
    taps: usize,
    /// Each sequence's rows, and whether it starts with a non-zero state.
    seqs: Vec<(usize, bool)>,
}

fn inject_job(label: &str, c: &InjectCase, g: &mut Lcg) -> Job {
    let (s, n) = (c.streams, c.hidden);
    let width = s * n;
    let spec = spec(c.ngram_size, 1, 8, c.taps);
    let hist = spec.conv_history();
    let dil = spec.ngram_size;
    let rows: usize = c.seqs.iter().map(|q| q.0).sum();
    let (ks, vs, hs, gs) = (width + 16, n + 8, width + 24, width + 8);
    let mut key = g.bf16s(rows * width, 2.0);
    // A stream of zeros: `d = 0`, no sign.
    key[n..2 * n].fill(0.0);
    let value = g.bf16s(rows * n, 2.0);
    let h0 = g.bf16s(rows * width, 4.0);
    let (norm_key, norm_query, norm_conv) = (
        norm_weight(g, width),
        norm_weight(g, width),
        norm_weight(g, width),
    );
    let conv_w = g.bf16s(width * c.taps, 0.5);
    let iw = InjectWeights {
        hidden: n,
        eps: EPS,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv: &conv_w,
    };
    // Each sequence's region of the convolution buffer: its state's `hist` rows, then
    // its rows' `N`.
    let mut conv_init = Vec::new();
    let mut conv_want = Vec::new();
    let mut window = Vec::new();
    let mut h_want = h0.clone();
    let mut g_want = vec![0.0f32; rows * width];
    let mut r0 = 0;
    for &(len, warm) in &c.seqs {
        let mut state = NgramState::new(&spec, width);
        if warm {
            state.conv = g.bf16s(hist * width, 3.0);
        }
        let base = conv_init.len() / width;
        conv_init.extend_from_slice(&state.conv);
        conv_init.resize(conv_init.len() + len * width, f32::from_bits(0x7fa0_0000));
        conv_want.extend_from_slice(&state.conv);
        for r in r0..r0 + len {
            window.push(u32_of(base + r - r0 + hist - dil * (c.taps - 1)));
            // `G`, as `inject` forms it.
            let kn = zrms_grouped(&key[r * width..(r + 1) * width], &norm_key, n, EPS);
            let qn = zrms_grouped(&h_want[r * width..(r + 1) * width], &norm_query, n, EPS);
            #[allow(clippy::cast_possible_truncation)]
            let root = (n as f64).sqrt() as f32;
            for st in 0..s {
                let rr = st * n..(st + 1) * n;
                let p: Vec<f32> = kn[rr.clone()]
                    .iter()
                    .zip(&qn[rr.clone()])
                    .map(|(a, b)| bf16_round(a * b))
                    .collect();
                let d =
                    bf16_round(bf16_round(eidola_engine_model::rounding::pinned_sum(&p)) / root);
                let mag = bf16_round(bf16_round(d.abs().max(1e-6)).sqrt());
                let sign = if d > 0.0 {
                    1.0
                } else if d < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let sigma = bf16_round(sigmoid32(bf16_round(mag * sign)));
                for (i, o) in g_want[r * width..][rr].iter_mut().enumerate() {
                    *o = bf16_round(sigma * value[r * n + i]);
                }
            }
            inject(
                &spec,
                &iw,
                &mut state,
                &key[r * width..(r + 1) * width],
                &value[r * n..(r + 1) * n],
                &mut h_want[r * width..(r + 1) * width],
            );
            conv_want.extend_from_slice(&state.conv[(hist - 1) * width..]);
        }
        r0 += len;
    }
    let mut a = Arena::default();
    let key_at = a.put(&strided_bits(&key, width, ks));
    let value_at = a.put(&strided_bits(&value, n, vs));
    let h_at = a.put(&strided_bits(&h0, width, hs));
    let nk = a.put(&norm_key);
    let nq = a.put(&norm_query);
    let nc = a.put(&norm_conv);
    let window_at = a.put(&window);
    let g_at = a.put(&vec![0x3c3cu16; rows * gs]);
    let conv_at = a.put(&conv_init);
    let conv_w_at = a.put(&conv_w);
    let gate = NgramGateParams {
        key: key_at,
        value: value_at,
        h: h_at,
        norm_key: nk,
        norm_query: nq,
        norm_conv: nc,
        window: window_at,
        g: g_at,
        conv: conv_at,
        rows: u32_of(rows),
        streams: u32_of(s),
        hidden: u32_of(n),
        key_stride: u32_of(ks),
        value_stride: u32_of(vs),
        h_stride: u32_of(hs),
        g_stride: u32_of(gs),
        taps: u32_of(c.taps),
        dilation: u32_of(dil),
        eps: EPS,
    };
    let inj = NgramInjectParams {
        conv: conv_at,
        window: window_at,
        conv_w: conv_w_at,
        g: g_at,
        h: h_at,
        rows: u32_of(rows),
        width: u32_of(width),
        taps: u32_of(c.taps),
        dilation: u32_of(dil),
        g_stride: u32_of(gs),
        h_stride: u32_of(hs),
    };
    let mut job = Job::new(label, a);
    job.calls.push(Call::NgramGate(gate));
    job.calls.push(Call::NgramInject(inj));
    let mut g_bits = Vec::new();
    for row in bits(&g_want).chunks_exact(width) {
        g_bits.extend_from_slice(row);
        g_bits.resize(g_bits.len() + gs - width, 0x3c3c);
    }
    let mut h_bits = Vec::new();
    for row in bits(&h_want).chunks_exact(width) {
        h_bits.extend_from_slice(row);
        h_bits.extend(bits(&vec![-3.0; hs - width]));
    }
    job.expect("G", g_at, &g_bits);
    job.expect("N", conv_at, &conv_want);
    job.expect("H", h_at, &h_bits);
    job
}

pub fn ngram_inject(g: &mut Lcg) -> Vec<Job> {
    let cases = [
        (
            "ngram injection, the model's widths",
            InjectCase {
                streams: 4,
                hidden: 2048,
                ngram_size: 3,
                taps: 4,
                seqs: vec![(4, true), (2, false)],
            },
        ),
        (
            "ngram injection, a tail, order 2, 3 taps",
            InjectCase {
                streams: 2,
                hidden: 200,
                ngram_size: 2,
                taps: 3,
                seqs: vec![(3, false), (5, true), (1, true)],
            },
        ),
        (
            "ngram injection, under a chunk of 16, two taps",
            InjectCase {
                streams: 3,
                hidden: 9,
                ngram_size: 3,
                taps: 2,
                seqs: vec![(2, true)],
            },
        ),
    ];
    cases.iter().map(|(l, c)| inject_job(l, c, g)).collect()
}

// ---- the residual mixer ----

/// A split GEMM's partial sums, `splits` arrays of `n` values: random, and for every
/// other element a pair of parts that cancel around a small one, so that a sum in any
/// other order than from the first split differs.
fn split_parts(g: &mut Lcg, splits: usize, n: usize, scale: f32) -> Vec<f32> {
    let mut parts: Vec<f32> = (0..splits * n).map(|_| g.f32() * scale).collect();
    if splits >= 3 {
        let big = 33_554_432.0f32;
        for e in (0..n).step_by(2) {
            let sign = if g.below(2) == 0 { 1.0 } else { -1.0 };
            parts[e] = sign * big;
            parts[2 * n + e] = -sign * big;
        }
    }
    parts
}

/// The streams' norm alone over many rows, magnitudes varying by row: what tells the
/// pinned order of a stream's sum of squares from another.
pub fn mixer_norm_rows(g: &mut Lcg, streams: usize, hidden: usize, rows: usize) -> Job {
    let width = streams * hidden;
    let mut h = Vec::with_capacity(rows * width);
    for r in 0..rows {
        #[allow(clippy::cast_precision_loss)]
        let scale = 0.01 * (1u32 << (r % 12)) as f32;
        h.extend(g.bf16s(width, scale));
    }
    let norm = norm_weight(g, width);
    let mut a = Arena::default();
    let h_at = a.put(&bits(&h));
    let norm_at = a.put(&norm);
    let hn_at = a.put(&vec![0x1111u16; rows * width]);
    let p = MixInParams {
        h: h_at,
        norm: norm_at,
        hn: hn_at,
        rows: u32_of(rows),
        streams: u32_of(streams),
        hidden: u32_of(hidden),
        source: MIX_NONE,
        h_stride: u32_of(width),
        hn_stride: u32_of(width),
        eps: EPS,
        ..MixInParams::default()
    };
    let mut job = Job::new(
        format!("mixer norm, {rows} rows of {streams} x {hidden}"),
        a,
    );
    job.calls.push(Call::MixIn(p));
    let mut want = Vec::new();
    for row in h.chunks_exact(width) {
        want.extend(bits(&zrms_grouped(row, &norm, hidden, EPS)));
    }
    job.expect("Hn", hn_at, &want);
    job
}

/// The mixer's five steps over random streams, each kernel's output against `mix` and
/// `combine` (the bottleneck's GEMMs from the reference's own products).
pub fn mixer(g: &mut Lcg, streams: usize, hidden: usize, rank: usize, rows: usize) -> Vec<Job> {
    let width = streams * hidden;
    let label = format!("mixer, {streams} streams of {hidden}, rank {rank}");
    let h = Matrix::from_vec(rows, width, g.bf16s(rows * width, 4.0));
    let down = g.bf16s(rank * width, 0.05);
    let up = g.bf16s(width * rank, 0.2);
    let inj = Matrix::from_vec(streams, width, g.bf16s(streams * width, 0.05));
    let w = MixerWeights {
        norm: norm_weight(g, width),
        down: bf16_matrix(rank, width, &down),
        up: bf16_matrix(width, rank, &up),
        inject: Some(inj.clone()),
    };
    let mixed = mix(&w, &h, hidden, EPS);
    let mut hn = Matrix::zeros(rows, width);
    for r in 0..rows {
        hn.row_mut(r)
            .copy_from_slice(&zrms_grouped(h.row(r), &w.norm, hidden, EPS));
    }
    let sf = streams as f32;
    let dn = linear_bf16_rows(&hn, &w.down);
    let ij = linear_bf16_dense(&hn, &inj);
    let mut a_ref = dn.clone();
    for v in &mut a_ref.data {
        *v = bf16_round(silu32(bf16_round(*v / sf)));
    }
    let u = linear_bf16_rows(&a_ref, &w.up);
    let cat = rank + streams;
    let mut x_cat = Vec::new();
    for r in 0..rows {
        x_cat.extend_from_slice(dn.row(r));
        x_cat.extend_from_slice(ij.row(r));
    }
    let mut jobs = Vec::new();

    // Step 1: the streams' norm alone.
    {
        let mut a = Arena::default();
        let h_at = a.put(&strided_bits(&h.data, width, width + 8));
        let norm = a.put(&w.norm);
        let hn_at = a.put(&vec![0x1111u16; rows * (width + 16)]);
        let p = MixInParams {
            h: h_at,
            norm,
            hn: hn_at,
            rows: u32_of(rows),
            streams: u32_of(streams),
            hidden: u32_of(hidden),
            source: MIX_NONE,
            h_stride: u32_of(width + 8),
            hn_stride: u32_of(width + 16),
            eps: EPS,
            ..MixInParams::default()
        };
        let mut job = Job::new(format!("{label}: the norm"), a);
        job.calls.push(Call::MixIn(p));
        let mut want = Vec::new();
        for r in 0..rows {
            want.extend(bits(hn.row(r)));
            want.resize(want.len() + 16, 0x1111);
        }
        job.expect("Hn", hn_at, &want);
        jobs.push(job);
    }

    // Steps 2 and 5 from the products as BF16 rows, step 4 from the up product.
    let beta_want: Vec<u16> = bits(&mixed.beta.data);
    let a_want: Vec<u16> = bits(&a_ref.data);
    {
        let mut a = Arena::default();
        let x_at = a.put(&strided_bits(&x_cat, cat, cat + 4));
        let a_at = a.put(&vec![0x2222u16; rows * rank]);
        let beta_at = a.put(&vec![0x3333u16; rows * streams]);
        let u_at = a.put(&strided_bits(&u.data, width, width + 2));
        let hn_at = a.put(&bits(&hn.data));
        let xo = a.put(&vec![0x4444u16; rows * (hidden + 8)]);
        let act = MixActParams {
            x: x_at,
            a: a_at,
            beta: beta_at,
            rows: u32_of(rows),
            rank: u32_of(rank),
            inject: u32_of(streams),
            streams: u32_of(streams),
            x_stride: u32_of(cat + 4),
            a_stride: u32_of(rank),
            beta_stride: u32_of(streams),
            ..MixActParams::default()
        };
        let out = MixOutParams {
            u: u_at,
            hn: hn_at,
            x: xo,
            rows: u32_of(rows),
            streams: u32_of(streams),
            hidden: u32_of(hidden),
            u_stride: u32_of(width + 2),
            hn_stride: u32_of(width),
            x_stride: u32_of(hidden + 8),
        };
        let mut job = Job::new(format!("{label}: the activations and the block input"), a);
        job.calls.push(Call::MixAct(act));
        job.calls.push(Call::MixOut(out));
        job.expect("a", a_at, &a_want);
        job.expect("beta", beta_at, &beta_want);
        let mut want = Vec::new();
        for r in 0..rows {
            want.extend(bits(mixed.x.row(r)));
            want.resize(want.len() + 8, 0x4444);
        }
        job.expect("x", xo, &want);
        jobs.push(job);
    }

    // Steps 2 and 5 from a split GEMM's partial sums.
    {
        let splits = 3;
        let part_rows = rows + 2;
        let parts = split_parts(g, splits, part_rows * cat, 3.0);
        let mut v = vec![0.0f32; rows * cat];
        for (i, o) in v.iter_mut().enumerate() {
            let mut acc = parts[i];
            for sp in 1..splits {
                acc += parts[sp * part_rows * cat + i];
            }
            *o = bf16_round(acc);
        }
        let (mut aw, mut bw) = (Vec::new(), Vec::new());
        for row in v.chunks_exact(cat) {
            for (col, &x) in row.iter().enumerate() {
                let q = bf16_round(x / sf);
                if col < rank {
                    aw.push(bf16_round(silu32(q)));
                } else {
                    bw.push(bf16_round(2.0 * bf16_round(sigmoid32(q))));
                }
            }
        }
        let mut a = Arena::default();
        let parts_at = a.put(&parts);
        let a_at = a.put(&vec![0x2222u16; rows * (rank + 3)]);
        let beta_at = a.put(&vec![0x3333u16; rows * (streams + 1)]);
        let act = MixActParams {
            parts: parts_at,
            a: a_at,
            beta: beta_at,
            rows: u32_of(rows),
            rank: u32_of(rank),
            inject: u32_of(streams),
            streams: u32_of(streams),
            a_stride: u32_of(rank + 3),
            beta_stride: u32_of(streams + 1),
            splits: u32_of(splits),
            part_rows: u32_of(part_rows),
            ..MixActParams::default()
        };
        let mut job = Job::new(format!("{label}: the activations from partial sums"), a);
        job.calls.push(Call::MixAct(act));
        let mut want_a = Vec::new();
        for row in bits(&aw).chunks_exact(rank) {
            want_a.extend_from_slice(row);
            want_a.extend([0x2222; 3]);
        }
        let mut want_b = Vec::new();
        for row in bits(&bw).chunks_exact(streams) {
            want_b.extend_from_slice(row);
            want_b.push(0x3333);
        }
        job.expect("a", a_at, &want_a);
        job.expect("beta", beta_at, &want_b);
        jobs.push(job);
    }

    // The combine: from BF16 rows with the next norm, and from partial sums alone.
    let y = Matrix::from_vec(rows, hidden, g.bf16s(rows * hidden, 2.0));
    {
        let mut h2 = h.clone();
        combine(&mut h2, &y, &mixed.beta);
        let norm2 = norm_weight(g, width);
        let mut a = Arena::default();
        let h_at = a.put(&strided_bits(&h.data, width, width + 8));
        let y_at = a.put(&strided_bits(&y.data, hidden, hidden + 8));
        let beta_at = a.put(&strided_bits(&mixed.beta.data, streams, streams + 2));
        let norm = a.put(&norm2);
        let hn_at = a.put(&vec![0x1111u16; rows * width]);
        let p = MixInParams {
            h: h_at,
            y: y_at,
            beta: beta_at,
            norm,
            hn: hn_at,
            rows: u32_of(rows),
            streams: u32_of(streams),
            hidden: u32_of(hidden),
            source: MIX_BF16,
            h_stride: u32_of(width + 8),
            y_stride: u32_of(hidden + 8),
            beta_stride: u32_of(streams + 2),
            hn_stride: u32_of(width),
            eps: EPS,
            ..MixInParams::default()
        };
        let mut job = Job::new(format!("{label}: the combine and the next norm"), a);
        job.calls.push(Call::MixIn(p));
        let mut want_h = Vec::new();
        let mut want_hn = Vec::new();
        for r in 0..rows {
            want_h.extend(bits(h2.row(r)));
            want_h.extend(bits(&[-3.0; 8]));
            want_hn.extend(bits(&zrms_grouped(h2.row(r), &norm2, hidden, EPS)));
        }
        job.expect("H", h_at, &want_h);
        job.expect("Hn", hn_at, &want_hn);
        jobs.push(job);
    }
    {
        let splits = 4;
        let part_rows = rows + 1;
        let parts = split_parts(g, splits, part_rows * hidden, 2.0);
        let mut yv = vec![0.0f32; rows * hidden];
        for (i, o) in yv.iter_mut().enumerate() {
            let mut acc = parts[i];
            for sp in 1..splits {
                acc += parts[sp * part_rows * hidden + i];
            }
            *o = bf16_round(acc);
        }
        let y2 = Matrix::from_vec(rows, hidden, yv);
        let mut h2 = h.clone();
        combine(&mut h2, &y2, &mixed.beta);
        let mut a = Arena::default();
        let h_at = a.put(&bits(&h.data));
        let parts_at = a.put(&parts);
        let beta_at = a.put(&bits(&mixed.beta.data));
        let p = MixInParams {
            h: h_at,
            y_parts: parts_at,
            beta: beta_at,
            rows: u32_of(rows),
            streams: u32_of(streams),
            hidden: u32_of(hidden),
            source: MIX_PARTS,
            h_stride: u32_of(width),
            beta_stride: u32_of(streams),
            splits: u32_of(splits),
            part_rows: u32_of(part_rows),
            ..MixInParams::default()
        };
        let mut job = Job::new(format!("{label}: the combine from partial sums"), a);
        job.calls.push(Call::MixIn(p));
        job.expect("H", h_at, &bits(&h2.data));
        jobs.push(job);
    }
    jobs
}

// ---- the DeltaNet's small kernels ----

pub fn dn_norm(g: &mut Lcg, rows: usize, heads: usize, vd: usize) -> Job {
    let zs = heads * vd + 24;
    let o = g.bf16s(rows * heads * vd, 3.0);
    let z = g.bf16s(rows * zs, 4.0);
    let weight: Vec<f32> = (0..vd).map(|_| 1.0 + g.bf16(0.5)).collect();
    let mut want = vec![0.0f32; rows * heads * vd];
    for r in 0..rows {
        for h in 0..heads {
            let at = (r * heads + h) * vd;
            gated_norm_with(
                &o[at..at + vd],
                &z[r * zs + h * vd..r * zs + (h + 1) * vd],
                &weight,
                EPS,
                sigmoid32,
                &mut want[at..at + vd],
            );
        }
    }
    let mut a = Arena::default();
    let o_at = a.put(&o);
    let z_at = a.put(&bits(&z));
    let w_at = a.put(&weight);
    let out = a.put(&vec![0x7777u16; want.len()]);
    let p = DnNormParams {
        o: o_at,
        z: z_at,
        weight: w_at,
        out,
        rows: u32_of(rows),
        v_heads: u32_of(heads),
        v_dim: u32_of(vd),
        z_stride: u32_of(zs),
        eps: EPS,
        reserved: 0,
    };
    let mut job = Job::new(
        format!("sigmoid-gated norm, {rows} rows of {heads} heads of {vd}"),
        a,
    );
    job.calls.push(Call::DnNorm(p));
    job.expect("out", out, &bits(&want));
    job
}

pub fn dn_widen(g: &mut Lcg, heads: usize) -> Job {
    let a_log = g.bf16s(heads, 6.0);
    let dt: Vec<f32> = (0..heads).map(|_| g.bf16(10.0)).collect();
    let mut a = Arena::default();
    let a_at = a.put(&bits(&a_log));
    let dt_at = a.put(&bits(&dt));
    let e_at = a.put(&vec![f32::NAN; heads]);
    let d_at = a.put(&vec![f32::NAN; heads]);
    let p = DnWidenParams {
        a_log: a_at,
        dt_bias: dt_at,
        exp_a_log: e_at,
        dt_bias_f32: d_at,
        heads: u32_of(heads),
        reserved: 0,
    };
    let mut job = Job::new(format!("gate parameters, {heads} heads"), a);
    job.calls.push(Call::DnWiden(p));
    let e: Vec<f32> = a_log.iter().map(|&x| exp32(x)).collect();
    job.expect("exp(A_log)", e_at, &e);
    job.expect("dt_bias", d_at, &dt);
    job
}

/// Every `qwen4_ops` case.
pub fn ops(seed: u64) -> Vec<Job> {
    let mut g = Lcg(seed);
    let mut jobs = ngram_gather(&mut g);
    jobs.extend(ngram_inject(&mut g));
    jobs.extend(mixer(&mut g, 4, 2048, 256, 3));
    jobs.extend(mixer(&mut g, 3, 200, 20, 2));
    jobs.extend(mixer(&mut g, 2, 7, 5, 1));
    jobs.push(mixer_norm_rows(&mut g, 4, 2048, 96));
    jobs.push(mixer_norm_rows(&mut g, 4, 1000, 400));
    jobs.push(dn_norm(&mut g, 3, 32, 128));
    jobs.push(dn_norm(&mut g, 2, 3, 100));
    jobs.push(dn_norm(&mut g, 1, 5, 7));
    jobs.push(dn_widen(&mut g, 32));
    jobs.push(dn_widen(&mut g, 300));
    jobs
}

// ---- the mixture of experts ----

/// The E4M3 code of a value `act_quant` produced (a NaN as 0, as the kernels encode it).
fn e4m3_byte(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    (0..=255u8)
        .find(|&c| fp8_e4m3_to_f32(c).to_bits() == v.to_bits())
        .unwrap_or_else(|| panic!("{v} is no E4M3 value"))
}

/// The routed pairs' rows as `eidola_moe_permute` places them (its host form,
/// `expert_placement`, which the MiMo suites hold the kernel to), and the rows the
/// experts take: each expert's pairs rounded up to 128.
pub fn permute(experts: &[i32], num_experts: usize) -> (Vec<i32>, usize) {
    let (row_of, _) = expert_placement(experts);
    let mut counts = vec![0usize; num_experts];
    for &e in experts {
        counts[usize::try_from(e).unwrap()] += 1;
    }
    (row_of, counts.iter().map(|c| c.next_multiple_of(128)).sum())
}

fn spec_moe(experts: usize, top_k: usize, inter: usize, norm: bool) -> MoeSpec {
    MoeSpec {
        num_experts: experts,
        top_k,
        intermediate: inter,
        shared_intermediate: inter,
        norm_topk_prob: norm,
    }
}

/// The router over each of `logits`' rows against `route`.
fn route_job(label: &str, spec: &MoeSpec, logits: &[f32]) -> Job {
    let e = spec.num_experts;
    let rows = logits.len() / e;
    let stride = e + 3;
    let mut a = Arena::default();
    let l_at = a.put(&strided_bits(logits, e, stride));
    let x_at = a.put(&vec![-7i32; rows * spec.top_k]);
    let w_at = a.put(&vec![f32::NAN; rows * spec.top_k]);
    let p = RouteParams {
        logits: l_at,
        experts: x_at,
        weights: w_at,
        rows: u32_of(rows),
        num_experts: u32_of(e),
        top_k: u32_of(spec.top_k),
        logits_stride: u32_of(stride),
        norm_topk: u32::from(spec.norm_topk_prob),
        reserved: 0,
    };
    let mut job = Job::new(label, a);
    job.calls.push(Call::Route(p));
    let (mut ids, mut ws) = (Vec::new(), Vec::new());
    for row in logits.chunks_exact(e) {
        let r = route(spec, row);
        ids.extend(r.experts.iter().map(|&x| i32::try_from(x).unwrap()));
        ws.extend(r.weights);
    }
    job.expect("experts", x_at, &ids);
    job.expect("weights", w_at, &ws);
    job
}

/// `route` with its normaliser summed in index order rather than the pinned order.
fn route_index_order(spec: &MoeSpec, logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let p: Vec<f32> = logits.iter().map(|&l| exp32(l - m)).collect();
    let s = p.iter().fold(0.0f32, |acc, &v| acc + v);
    let chosen = route(spec, logits).experts;
    chosen.iter().map(|&e| bf16_round(p[e] / s)).collect()
}

/// Rows whose weights the normaliser's summation order decides: a certain first
/// expert, the other picks at scattered magnitudes, and the rest each just under half
/// a unit in the last place of 1, which a sum in index order drops and the pinned
/// order keeps (searched for among such rows).
fn order_sensitive_rows(g: &mut Lcg, spec: &MoeSpec, want: usize) -> Vec<f32> {
    let e = spec.num_experts;
    let mut out = Vec::new();
    let mut found = 0;
    for _ in 0..20_000 {
        if found == want {
            break;
        }
        let mut row: Vec<f32> = (0..e)
            .map(|_| bf16_round(0.275 + g.f32() * 0.075))
            .collect();
        row[0] = 17.0;
        for _ in 1..spec.top_k {
            row[1 + usize::try_from(g.below(e as u64 - 1)).unwrap()] =
                bf16_round(5.0 + g.f32() * 7.0);
        }
        if route(spec, &row).weights != route_index_order(spec, &row) {
            out.extend(row);
            found += 1;
        }
    }
    assert_eq!(found, want, "rows the summation order decides");
    out
}

/// Router rows that tie: all equal; a run of equal values across the top-k boundary
/// at scattered experts; probabilities that underflow to +0 past the top; random.
pub fn router(g: &mut Lcg) -> Vec<Job> {
    let mut jobs = Vec::new();
    for (e, k, norm) in [(256, 8, true), (256, 8, false), (60, 7, true), (6, 3, true)] {
        let spec = spec_moe(e, k, 128, norm);
        let mut logits = Vec::new();
        for _ in 0..40 {
            logits.extend(g.bf16s(e, 6.0));
        }
        // Every logit equal.
        logits.extend(vec![0.75f32; e]);
        // A run of equals at the boundary, at scattered experts.
        let mut row = g.bf16s(e, 1.0);
        for i in 0..k / 2 {
            row[(i * 37 + 5) % e] = 4.0;
        }
        for i in 0..k {
            row[(i * 53 + 11) % e] = 3.0;
        }
        logits.extend(row);
        // Underflow: two large logits, the rest far below.
        let mut row = vec![-120.0f32; e];
        row[e - 1] = 8.0;
        row[e / 2] = 8.0;
        logits.extend(row);
        // Logits past the exponential's range: only the maximum subtracted keeps them.
        logits.extend((0..e).map(|_| bf16_round(96.0 + g.bf16(2.0))));
        if !norm {
            logits.extend(order_sensitive_rows(g, &spec, 4));
        }
        // Exactly tied probabilities across signs of zero.
        let mut row = vec![-0.0f32; e];
        for i in (0..e).step_by(3) {
            row[i] = 0.0;
        }
        logits.extend(row);
        jobs.push(route_job(
            &format!("route, {e} experts, top {k}, norm {norm}"),
            &spec,
            &logits,
        ));
    }
    jobs
}

/// An FP8 block-scaled weight `[n, k]` of finite codes and positive scales.
fn fp8_weight(g: &mut Lcg, n: usize, k: usize) -> Fp8Linear {
    let codes: Vec<u8> = (0..n * k).map(|_| finite_code(g)).collect();
    let scales = (0..(n / 128) * (k / 128))
        .map(|_| (1.0 + g.f32() * 0.5) / 4096.0)
        .collect();
    Fp8Linear {
        rows: n,
        cols: k,
        codes: Stored::Owned(Arc::new(codes)),
        scales,
    }
}

/// `[k / 128][n / 128]` (the kernels' order) of weights stacked along `n`.
fn kernel_scales(parts: &[&Fp8Linear]) -> Vec<f32> {
    let kb = parts[0].cols / 128;
    let nbs: Vec<usize> = parts.iter().map(|w| w.rows / 128).collect();
    let nb: usize = nbs.iter().sum();
    let mut out = vec![0.0f32; kb * nb];
    for b in 0..kb {
        let mut col = 0;
        for (w, &wn) in parts.iter().zip(&nbs) {
            for j in 0..wn {
                out[b * nb + col] = w.scales[j * kb + b];
                col += 1;
            }
        }
    }
    out
}

/// One row's codes and scales as `act_quant` gives them.
fn act_quant_row(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut codes = vec![0.0f32; x.len()];
    let mut scales = vec![0.0f32; x.len() / 128];
    act_quant(x, &mut codes, &mut scales);
    (codes.into_iter().map(e4m3_byte).collect(), scales)
}

/// The block over random tokens, each kernel's output against `moe` (the router's,
/// the products' and the block output, the shared expert's products from the
/// reference's own functions) and the combine against `combine` and the next norm.
#[allow(clippy::too_many_lines)]
pub fn moe_block(
    g: &mut Lcg,
    hidden: usize,
    inter: usize,
    experts: usize,
    top_k: usize,
    rows: usize,
) -> Job {
    let label = format!("moe, {experts} experts of {hidden} x {inter}, top {top_k}, {rows} rows");
    let spec = spec_moe(experts, top_k, inter, true);
    let streams = 4;
    let width = streams * hidden;
    let x = Matrix::from_vec(rows, hidden, g.bf16s(rows * hidden, 3.0));
    let w = MoeWeights {
        router: bf16_matrix(experts, hidden, &g.bf16s(experts * hidden, 0.1)),
        experts: (0..experts)
            .map(|_| ExpertWeights {
                gate: fp8_weight(g, inter, hidden),
                up: fp8_weight(g, inter, hidden),
                down: fp8_weight(g, hidden, inter),
            })
            .collect(),
        shared_gate: bf16_matrix(inter, hidden, &g.bf16s(inter * hidden, 0.1)),
        shared_up: bf16_matrix(inter, hidden, &g.bf16s(inter * hidden, 0.1)),
        shared_down: bf16_matrix(hidden, inter, &g.bf16s(hidden * inter, 0.1)),
        shared_expert_gate: Matrix::from_vec(1, hidden, g.bf16s(hidden, 0.05)),
    };
    let (out, routes) = moe(&spec, &w, &x);
    // The products a GEMM gives the kernels.
    let logits = linear_bf16_rows(&x, &w.router);
    let sg = linear_bf16_rows(&x, &w.shared_gate);
    let mut sh = linear_bf16_rows(&x, &w.shared_up);
    for (u, &gv) in sh.data.iter_mut().zip(&sg.data) {
        *u = bf16_round(bf16_round(silu32(gv)) * *u);
    }
    let z = linear_bf16_rows(&sh, &w.shared_down);
    let gate_logit = linear_bf16_dense(&x, &w.shared_expert_gate);
    // The pairs, placed.
    let ids: Vec<i32> = routes
        .iter()
        .flat_map(|r| r.experts.iter().map(|&e| i32::try_from(e).unwrap()))
        .collect();
    let route_w: Vec<f32> = routes.iter().flat_map(|r| r.weights.clone()).collect();
    let (row_of, used) = permute(&ids, experts);
    let m_pad = used + 40;
    let pairs = ids.len();
    // Each pair's expected rows.
    let gu_w = 2 * inter + 8;
    let y_w = hidden + 16;
    let mut x_codes = vec![0x77u8; m_pad * hidden];
    let mut x_scales = vec![-1.0f32; (hidden / 128) * m_pad];
    let mut gu = vec![0x3f3fu16; m_pad * gu_w];
    let mut h_codes = vec![0x66u8; m_pad * inter];
    let mut h_scales = vec![-2.0f32; (inter / 128) * m_pad];
    let mut y = vec![0x5555u16; m_pad * y_w];
    for (i, (&e, &r)) in ids.iter().zip(&row_of).enumerate() {
        let (e, r) = (usize::try_from(e).unwrap(), usize::try_from(r).unwrap());
        let xi = x.select_rows(&[i / top_k]);
        let (c, s) = act_quant_row(xi.row(0));
        x_codes[r * hidden..(r + 1) * hidden].copy_from_slice(&c);
        for (b, &v) in s.iter().enumerate() {
            x_scales[b * m_pad + r] = v;
        }
        let ew = &w.experts[e];
        let gm = lin8_rows(&xi, &ew.gate);
        let um = lin8_rows(&xi, &ew.up);
        let gb = bits(gm.row(0));
        let ub = bits(um.row(0));
        gu[r * gu_w..r * gu_w + inter].copy_from_slice(&gb);
        gu[r * gu_w + inter..r * gu_w + 2 * inter].copy_from_slice(&ub);
        let hm: Vec<f32> = gm
            .row(0)
            .iter()
            .zip(um.row(0))
            .map(|(&a, &b)| bf16_round(bf16_round(silu32(a)) * b))
            .collect();
        let (c, s) = act_quant_row(&hm);
        h_codes[r * inter..(r + 1) * inter].copy_from_slice(&c);
        for (b, &v) in s.iter().enumerate() {
            h_scales[b * m_pad + r] = v;
        }
        let ym = lin8_rows(&Matrix::from_vec(1, inter, hm), &ew.down);
        y[r * y_w..r * y_w + hidden].copy_from_slice(&bits(ym.row(0)));
    }
    // The stacked weights.
    let mut gu_codes = Vec::new();
    let mut gu_scales = Vec::new();
    let mut d_codes = Vec::new();
    let mut d_scales = Vec::new();
    for ew in &w.experts {
        gu_codes.extend_from_slice(ew.gate.codes.bytes());
        gu_codes.extend_from_slice(ew.up.codes.bytes());
        gu_scales.extend(kernel_scales(&[&ew.gate, &ew.up]));
        d_codes.extend_from_slice(ew.down.codes.bytes());
        d_scales.extend(kernel_scales(&[&ew.down]));
    }
    // The residual streams and their weights.
    let h0 = Matrix::from_vec(rows, width, g.bf16s(rows * width, 4.0));
    let beta: Vec<f32> = (0..rows * streams)
        .map(|_| bf16_round(1.0 + g.bf16(0.9)))
        .collect();
    let beta_m = Matrix::from_vec(rows, streams, beta.clone());
    let mut h1 = h0.clone();
    combine(&mut h1, &out, &beta_m);
    let norm = norm_weight(g, width);

    let mut a = Arena::default();
    let logits_at = a.put(&bits(&logits.data));
    let ids_at = a.put(&vec![-9i32; pairs]);
    let wts_at = a.put(&vec![f32::NAN; pairs]);
    let x_at = a.put(&bits(&x.data));
    let row_of_at = a.put(&row_of);
    let xc_at = a.put(&vec![0x77u8; m_pad * hidden]);
    let xs_at = a.put(&vec![-1.0f32; (hidden / 128) * m_pad]);
    let guw_at = a.put(&gu_codes);
    let gus_at = a.put(&gu_scales);
    let gu_at = a.put(&vec![0x3f3fu16; m_pad * gu_w]);
    let hc_at = a.put(&vec![0x66u8; m_pad * inter]);
    let hs_at = a.put(&vec![-2.0f32; (inter / 128) * m_pad]);
    let dw_at = a.put(&d_codes);
    let ds_at = a.put(&d_scales);
    let y_at = a.put(&vec![0x5555u16; m_pad * y_w]);
    let z_at = a.put(&bits(&z.data));
    let sg_at = a.put(&strided_bits(&gate_logit.data, 1, 2));
    let beta_at = a.put(&bits(&beta));
    let h_at = a.put(&bits(&h0.data));
    let norm_at = a.put(&norm);
    let hn_at = a.put(&vec![0x1111u16; rows * width]);
    let status = a.put(&[0u32]);
    let mut job = Job::new(label, a);
    job.calls.push(Call::Route(RouteParams {
        logits: logits_at,
        experts: ids_at,
        weights: wts_at,
        rows: u32_of(rows),
        num_experts: u32_of(experts),
        top_k: u32_of(top_k),
        logits_stride: u32_of(experts),
        norm_topk: 1,
        reserved: 0,
    }));
    job.calls.push(Call::QuantGather(QuantGatherParams {
        x: x_at,
        row_of: row_of_at,
        codes: xc_at,
        scales: xs_at,
        status,
        rows: u32_of(rows),
        k: u32_of(hidden),
        top_k: u32_of(top_k),
        x_stride: u32_of(hidden),
        m_pad: u32_of(m_pad),
        reserved: 0,
    }));
    job.calls.push(Call::Lin8Expert(Lin8ExpertParams {
        a: xc_at,
        a_scales: xs_at,
        w: guw_at,
        w_scales: gus_at,
        row_of: row_of_at,
        experts: ids_at,
        out: gu_at,
        status,
        pairs: u32_of(pairs),
        n: u32_of(2 * inter),
        k: u32_of(hidden),
        m_pad: u32_of(m_pad),
        out_stride: u32_of(gu_w),
        num_experts: u32_of(experts),
    }));
    job.calls.push(Call::SwigluQuant(SwigluQuantParams {
        gu: gu_at,
        row_of: row_of_at,
        codes: hc_at,
        scales: hs_at,
        status,
        pairs: u32_of(pairs),
        inter: u32_of(inter),
        gu_stride: u32_of(gu_w),
        m_pad: u32_of(m_pad),
    }));
    job.calls.push(Call::Lin8Expert(Lin8ExpertParams {
        a: hc_at,
        a_scales: hs_at,
        w: dw_at,
        w_scales: ds_at,
        row_of: row_of_at,
        experts: ids_at,
        out: y_at,
        status,
        pairs: u32_of(pairs),
        n: u32_of(hidden),
        k: u32_of(inter),
        m_pad: u32_of(m_pad),
        out_stride: u32_of(y_w),
        num_experts: u32_of(experts),
    }));
    job.calls.push(Call::MoeFinalize(MoeFinalizeParams {
        h: h_at,
        y: y_at,
        row_of: row_of_at,
        weights: wts_at,
        z: z_at,
        gate: sg_at,
        beta: beta_at,
        norm: norm_at,
        hn: hn_at,
        status,
        rows: u32_of(rows),
        streams: u32_of(streams),
        hidden: u32_of(hidden),
        top_k: u32_of(top_k),
        h_stride: u32_of(width),
        y_stride: u32_of(y_w),
        z_stride: u32_of(hidden),
        gate_stride: 2,
        beta_stride: u32_of(streams),
        hn_stride: u32_of(width),
        m_pad: u32_of(m_pad),
        eps: EPS,
    }));
    job.expect("experts", ids_at, &ids);
    job.expect("weights", wts_at, &route_w);
    job.expect("x codes", xc_at, &x_codes);
    job.expect("x scales", xs_at, &x_scales);
    job.expect("gate and up", gu_at, &gu);
    job.expect("h codes", hc_at, &h_codes);
    job.expect("h scales", hs_at, &h_scales);
    job.expect("expert outputs", y_at, &y);
    job.expect("H", h_at, &bits(&h1.data));
    let mut hn = Vec::new();
    for r in 0..rows {
        hn.extend(bits(&zrms_grouped(h1.row(r), &norm, hidden, EPS)));
    }
    job.expect("Hn", hn_at, &hn);
    job.expect("status", status, &[0u32]);
    job
}

/// The block output's sum alone over expert outputs that cancel: large terms of both
/// signs around small ones, so that any order of the sum other than rank order from +0
/// differs. The expectation is `moe`'s step 3 and 4 (`routed`, `σ`, the output) and
/// `combine`, written out.
pub fn moe_sum_order(g: &mut Lcg) -> Job {
    let (rows, hidden, top_k, streams) = (5usize, 256usize, 6usize, 2usize);
    let width = streams * hidden;
    let m_pad = rows * top_k + 3;
    let mut y = vec![0.0f32; m_pad * hidden];
    for v in &mut y {
        *v = g.bf16(4.0);
    }
    let row_of: Vec<i32> = (0..rows * top_k)
        .map(|i| i32::try_from((i * 7) % (rows * top_k)).unwrap())
        .collect();
    for r in 0..rows {
        for i in 0..hidden {
            #[allow(clippy::cast_precision_loss)]
            let big = (1u32 << (18 + (i % 8))) as f32;
            let sign = if g.below(2) == 0 { 1.0 } else { -1.0 };
            let at = |j: usize| usize::try_from(row_of[r * top_k + j]).unwrap() * hidden + i;
            y[at(0)] = sign * big;
            y[at(2)] = -sign * big;
        }
    }
    let weights: Vec<f32> = (0..rows * top_k)
        .map(|j| if j % 3 == 0 { 1.0 } else { g.bf16(1.0) })
        .collect();
    let z = g.bf16s(rows * hidden, 2.0);
    let gate = g.bf16s(rows, 3.0);
    let beta: Vec<f32> = (0..rows * streams)
        .map(|_| bf16_round(1.0 + g.bf16(0.9)))
        .collect();
    let h0 = g.bf16s(rows * width, 4.0);
    let mut out = Matrix::zeros(rows, hidden);
    for r in 0..rows {
        let sigma = bf16_round(sigmoid32(gate[r]));
        for i in 0..hidden {
            let terms: Vec<f32> = (0..top_k)
                .map(|j| {
                    let src = usize::try_from(row_of[r * top_k + j]).unwrap();
                    bf16_round(y[src * hidden + i] * weights[r * top_k + j])
                })
                .collect();
            let routed = bf16_round(eidola_engine_model::rounding::pinned_sum(&terms));
            out.row_mut(r)[i] = bf16_round(routed + bf16_round(sigma * z[r * hidden + i]));
        }
    }
    let mut h1 = Matrix::from_vec(rows, width, h0.clone());
    combine(
        &mut h1,
        &out,
        &Matrix::from_vec(rows, streams, beta.clone()),
    );
    let mut a = Arena::default();
    let h_at = a.put(&bits(&h0));
    let y_at = a.put(&bits(&y));
    let row_of_at = a.put(&row_of);
    let w_at = a.put(&weights);
    let z_at = a.put(&bits(&z));
    let gate_at = a.put(&bits(&gate));
    let beta_at = a.put(&bits(&beta));
    let status = a.put(&[0u32]);
    let mut job = Job::new("moe, the output's sum over cancelling experts", a);
    job.calls.push(Call::MoeFinalize(MoeFinalizeParams {
        h: h_at,
        y: y_at,
        row_of: row_of_at,
        weights: w_at,
        z: z_at,
        gate: gate_at,
        beta: beta_at,
        status,
        rows: u32_of(rows),
        streams: u32_of(streams),
        hidden: u32_of(hidden),
        top_k: u32_of(top_k),
        h_stride: u32_of(width),
        y_stride: u32_of(hidden),
        z_stride: u32_of(hidden),
        gate_stride: 1,
        beta_stride: u32_of(streams),
        m_pad: u32_of(m_pad),
        eps: EPS,
        ..MoeFinalizeParams::default()
    }));
    job.expect("H", h_at, &bits(&h1.data));
    job.expect("status", status, &[0u32]);
    job
}

/// Pairs placed past the experts' rows: each kernel leaves their rows unwritten and
/// raises the status.
pub fn moe_bad_pairs() -> Job {
    let (rows, hidden, top_k, m_pad) = (2usize, 128usize, 2usize, 256usize);
    let mut a = Arena::default();
    let x_at = a.put(&bits(&vec![0.5f32; rows * hidden]));
    let row_of_at = a.put(&[0i32, 300, -1, 5]);
    let codes = a.put(&vec![0x77u8; m_pad * hidden]);
    let scales = a.put(&vec![-1.0f32; m_pad]);
    let status = a.put(&[0x1u32]);
    let mut job = Job::new("moe, pairs past the rows", a);
    job.calls.push(Call::QuantGather(QuantGatherParams {
        x: x_at,
        row_of: row_of_at,
        codes,
        scales,
        status,
        rows: u32_of(rows),
        k: u32_of(hidden),
        top_k: u32_of(top_k),
        x_stride: u32_of(hidden),
        m_pad: u32_of(m_pad),
        reserved: 0,
    }));
    let (c, s) = act_quant_row(&vec![0.5f32; hidden]);
    let mut want_c = vec![0x77u8; m_pad * hidden];
    let mut want_s = vec![-1.0f32; m_pad];
    for r in [0usize, 5] {
        want_c[r * hidden..(r + 1) * hidden].copy_from_slice(&c);
        want_s[r] = s[0];
    }
    job.expect("codes", codes, &want_c);
    job.expect("scales", scales, &want_s);
    job.expect("status", status, &[0x1 | STATUS_BAD_PAIR]);
    job
}

/// Every `qwen4_moe` case.
pub fn moe_cases(seed: u64) -> Vec<Job> {
    let mut g = Lcg(seed);
    let mut jobs = router(&mut g);
    jobs.push(moe_block(&mut g, 256, 256, 12, 4, 7));
    jobs.push(moe_block(&mut g, 2048, 512, 16, 8, 3));
    jobs.push(moe_block(&mut g, 128, 384, 3, 3, 40));
    jobs.push(moe_sum_order(&mut g));
    jobs.push(moe_bad_pairs());
    jobs
}
