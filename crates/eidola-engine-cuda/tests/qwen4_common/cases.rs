//! The Qwen4 kernels' cases: each a [`Job`] whose expected bytes come from
//! `eidola-engine-model`'s `qwen4` reference (the function each kernel body names), at the
//! model's widths and at small widths with tails and other orders and taps.

use std::sync::Arc;

use eidola_engine_model::deltanet::gated_norm_with;
use eidola_engine_model::linear::{Bf16Matrix, Stored, linear_bf16_dense, linear_bf16_rows};
use eidola_engine_model::numeric::fp8_e4m3_to_f32;
use eidola_engine_model::qwen4::config::NgramSpec;
use eidola_engine_model::qwen4::mixer::{MixerWeights, combine, mix};
use eidola_engine_model::qwen4::ngram::{
    InjectWeights, NgramState, inject, layer_multipliers, row_ids, table_layout,
};
use eidola_engine_model::qwen4::norm::zrms_grouped;
use eidola_engine_model::rounding::{bf16_round, exp32, sigmoid32, silu32};
use eidola_engine_model::tensor::Matrix;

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
