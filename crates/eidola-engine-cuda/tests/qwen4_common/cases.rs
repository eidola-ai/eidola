//! The Qwen4 kernels' cases: each a [`Job`] whose expected bytes come from
//! `eidola-engine-model`'s `qwen4` reference (the function each kernel body names), at the
//! model's widths and at small widths with tails and other orders and taps.

use std::sync::Arc;

use eidola_engine_model::attention::{apply_rope, attend, inv_freq_of, rope_cos_sin};
use eidola_engine_model::deltanet::{conv_step, gated_norm_with, gates, l2_normalise, scale_query};
use eidola_engine_model::linear::{
    Bf16Matrix, Fp8Linear, Stored, act_quant, lin8_rows, linear_bf16_dense, linear_bf16_rows,
};
use eidola_engine_model::numeric::fp8_e4m3_to_f32;
use eidola_engine_model::qwen4::attention::{
    AttentionState, AttentionWeights, Geometry, attention_mix, select_groups, selected_positions,
};
use eidola_engine_model::qwen4::config::{AttentionSpec, IndexerSpec, MoeSpec, NgramSpec};
use eidola_engine_model::qwen4::mixer::{MixerWeights, combine, mix};
use eidola_engine_model::qwen4::moe::{ExpertWeights, MoeWeights, moe, route};
use eidola_engine_model::qwen4::ngram::{
    InjectWeights, NgramState, inject, layer_multipliers, row_ids, table_layout,
};
use eidola_engine_model::qwen4::norm::{zrms, zrms_grouped, zrms_into};
use eidola_engine_model::rounding::{bf16_round, exp32, pinned_sum, sigmoid32, silu32};
use eidola_engine_model::tensor::{Matrix, dot};

use eidola_engine_cuda::deltanet::{DnRecParams, DnSeq};
use eidola_engine_cuda::mimo::engine_ops::expert_placement;
use eidola_engine_cuda::qwen::abi::CopyGroup;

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
                let d = bf16_round(bf16_round(pinned_sum(&p)) / root);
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

    // The final mixer: no injection weight, so no β columns and no β output.
    {
        let fw = MixerWeights {
            norm: w.norm.clone(),
            down: bf16_matrix(rank, width, &down),
            up: bf16_matrix(width, rank, &up),
            inject: None,
        };
        let fin = mix(&fw, &h, hidden, EPS);
        assert_eq!(fin.beta.cols, 0);
        let mut a = Arena::default();
        let x_at = a.put(&strided_bits(&dn.data, rank, rank + 4));
        let a_at = a.put(&vec![0x2222u16; rows * rank]);
        let u_at = a.put(&strided_bits(&u.data, width, width + 2));
        let hn_at = a.put(&bits(&hn.data));
        let xo = a.put(&vec![0x4444u16; rows * hidden]);
        let act = MixActParams {
            x: x_at,
            a: a_at,
            rows: u32_of(rows),
            rank: u32_of(rank),
            inject: 0,
            streams: u32_of(streams),
            x_stride: u32_of(rank + 4),
            a_stride: u32_of(rank),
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
            x_stride: u32_of(hidden),
        };
        let mut job = Job::new(format!("{label}: the final mixer, without injection"), a);
        job.calls.push(Call::MixAct(act));
        job.calls.push(Call::MixOut(out));
        job.expect("a", a_at, &a_want);
        job.expect("x", xo, &bits(&fin.x.data));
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

    // Steps 2 to 4 in one launch, the fast profile's fused up projection (its GEMM on
    // the host the exact linear): from BF16 rows, from BF16 rows without injection,
    // and from partial sums over more splits than one read takes.
    if rank.is_multiple_of(16) && rank <= 256 && rows <= 8 {
        let mut fused = |what: &str,
                         x: Option<&[f32]>,
                         parts: Option<(&[f32], usize, usize)>,
                         inject: usize,
                         hn: &Matrix,
                         want_x: &Matrix,
                         want_beta: &[u16]| {
            let width_in = rank + inject;
            let mut a = Arena::default();
            let x_at = x.map_or(0, |x| a.put(&strided_bits(x, width_in, width_in + 4)));
            let parts_at = parts.map_or(0, |(p, _, _)| a.put(p));
            let beta_at = if inject > 0 {
                a.put(&vec![0x3333u16; rows * (inject + 1)])
            } else {
                0
            };
            let w_at = a.put(&bits(&up));
            let hn_at = a.put(&bits(&hn.data));
            let xo = a.put(&vec![0x4444u16; rows * (hidden + 8)]);
            let (splits, part_rows) = parts.map_or((0, 0), |(_, s, r)| (s, r));
            let p = MixerUpParams {
                act: MixActParams {
                    x: x_at,
                    parts: parts_at,
                    beta: beta_at,
                    rows: u32_of(rows),
                    rank: u32_of(rank),
                    inject: u32_of(inject),
                    streams: u32_of(streams),
                    x_stride: if x.is_some() { u32_of(width_in + 4) } else { 0 },
                    beta_stride: if inject > 0 { u32_of(inject + 1) } else { 0 },
                    splits: u32_of(splits),
                    part_rows: u32_of(part_rows),
                    ..MixActParams::default()
                },
                out: MixOutParams {
                    hn: hn_at,
                    x: xo,
                    rows: u32_of(rows),
                    streams: u32_of(streams),
                    hidden: u32_of(hidden),
                    hn_stride: u32_of(width),
                    x_stride: u32_of(hidden + 8),
                    ..MixOutParams::default()
                },
                w: w_at,
            };
            let mut job = Job::new(format!("{label}: {what}, fused"), a);
            job.host_only = true;
            job.calls.push(Call::MixerUp(p));
            if inject > 0 {
                let mut want = Vec::new();
                for row in want_beta.chunks_exact(inject) {
                    want.extend_from_slice(row);
                    want.push(0x3333);
                }
                job.expect("beta", beta_at, &want);
            }
            let mut want = Vec::new();
            for r in 0..rows {
                want.extend(bits(want_x.row(r)));
                want.resize(want.len() + 8, 0x4444);
            }
            job.expect("x", xo, &want);
            jobs.push(job);
        };
        fused(
            "the activations and the block input",
            Some(&x_cat),
            None,
            streams,
            &hn,
            &mixed.x,
            &beta_want,
        );
        let fw = MixerWeights {
            norm: w.norm.clone(),
            down: bf16_matrix(rank, width, &down),
            up: bf16_matrix(width, rank, &up),
            inject: None,
        };
        let fin = mix(&fw, &h, hidden, EPS);
        fused("the final mixer", Some(&dn.data), None, 0, &hn, &fin.x, &[]);
        let splits = 17;
        let part_rows = rows + 2;
        let parts = split_parts(g, splits, part_rows * cat, 3.0);
        let mut av = Matrix::zeros(rows, rank);
        let mut bw = Vec::new();
        for r in 0..rows {
            for col in 0..cat {
                let i = r * cat + col;
                let mut acc = parts[i];
                for sp in 1..splits {
                    acc += parts[sp * part_rows * cat + i];
                }
                let q = bf16_round(bf16_round(acc) / sf);
                if col < rank {
                    av.row_mut(r)[col] = bf16_round(silu32(q));
                } else {
                    bw.push(bf16_round(2.0 * bf16_round(sigmoid32(q))));
                }
            }
        }
        // The rest of `mix` from those activations, over streams whose terms cancel:
        // stream 1's `Hn` scaled by 2^20 and the last stream's chosen so that its term
        // is stream 1's negated, where a BF16 value gives it. The sum then differs in
        // any other order than the pinned one.
        let mut m = linear_bf16_rows(&av, &w.up);
        for v in &mut m.data {
            *v = bf16_round(sigmoid32(*v));
        }
        let mut hw = hn.clone();
        if streams >= 3 {
            let last = streams - 1;
            for r in 0..rows {
                for i in 0..hidden {
                    let (big, neg) = (hidden + i, last * hidden + i);
                    let row = hw.row_mut(r);
                    row[big] *= 1_048_576.0;
                    let t1 = bf16_round(m.row(r)[big] * row[big]);
                    let m3 = m.row(r)[neg];
                    let near = bf16_round(-t1 / m3).to_bits() >> 16;
                    if let Some(v) = (near.saturating_sub(8)..=near + 8)
                        .map(|b| f32::from_bits(b << 16))
                        .find(|&v| bf16_round(m3 * v) == -t1)
                    {
                        row[neg] = v;
                    }
                }
            }
        }
        let mut xp = Matrix::zeros(rows, hidden);
        for r in 0..rows {
            for i in 0..hidden {
                let terms: Vec<f32> = (0..streams)
                    .map(|s| bf16_round(m.row(r)[s * hidden + i] * hw.row(r)[s * hidden + i]))
                    .collect();
                xp.row_mut(r)[i] = bf16_round(pinned_sum(&terms) / sf);
            }
        }
        fused(
            "from 17 partial sums",
            None,
            Some((&parts, splits, part_rows)),
            streams,
            &hw,
            &xp,
            &bits(&bw),
        );
    }

    jobs.extend(combine_jobs(g, &label, &h, &mixed.beta, streams, hidden));
    jobs
}

/// The combine and the next norm over random streams and stream weights at `rows` rows.
pub fn mixer_combine_rows(g: &mut Lcg, streams: usize, hidden: usize, rows: usize) -> Vec<Job> {
    let width = streams * hidden;
    let label = format!("mixer combine, {rows} rows of {streams} x {hidden}");
    let h = Matrix::from_vec(rows, width, g.bf16s(rows * width, 4.0));
    let beta = Matrix::from_vec(rows, streams, g.bf16s(rows * streams, 2.0));
    let mut jobs = combine_jobs(g, &label, &h, &beta, streams, hidden);
    jobs.push(mixer_norm_rows(g, streams, hidden, rows));
    jobs
}

/// The combine into `h` with weights `beta`: from BF16 rows with the next norm, and from
/// partial sums with and without it.
fn combine_jobs(
    g: &mut Lcg,
    label: &str,
    h: &Matrix,
    beta: &Matrix,
    streams: usize,
    hidden: usize,
) -> Vec<Job> {
    let rows = h.rows;
    let width = streams * hidden;
    let mut jobs = Vec::new();
    // The combine: from BF16 rows with the next norm, and from partial sums alone.
    let y = Matrix::from_vec(rows, hidden, g.bf16s(rows * hidden, 2.0));
    {
        let mut h2 = h.clone();
        combine(&mut h2, &y, beta);
        let norm2 = norm_weight(g, width);
        let mut a = Arena::default();
        let h_at = a.put(&strided_bits(&h.data, width, width + 8));
        let y_at = a.put(&strided_bits(&y.data, hidden, hidden + 8));
        let beta_at = a.put(&strided_bits(&beta.data, streams, streams + 2));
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
    // Four partial sums (one read of each), and six (a second, partial read) with
    // the next norm.
    for (splits, normed) in [(4usize, false), (6, true)] {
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
        combine(&mut h2, &y2, beta);
        let norm2 = norm_weight(g, width);
        let mut a = Arena::default();
        let h_at = a.put(&bits(&h.data));
        let parts_at = a.put(&parts);
        let beta_at = a.put(&bits(&beta.data));
        let norm = a.put(&norm2);
        let hn_at = a.put(&vec![0x1111u16; rows * width]);
        let p = MixInParams {
            h: h_at,
            y_parts: parts_at,
            beta: beta_at,
            norm: if normed { norm } else { 0 },
            hn: if normed { hn_at } else { 0 },
            rows: u32_of(rows),
            streams: u32_of(streams),
            hidden: u32_of(hidden),
            source: MIX_PARTS,
            h_stride: u32_of(width),
            beta_stride: u32_of(streams),
            hn_stride: if normed { u32_of(width) } else { 0 },
            splits: u32_of(splits),
            part_rows: u32_of(part_rows),
            eps: EPS,
            ..MixInParams::default()
        };
        let mut job = Job::new(
            format!("{label}: the combine from {splits} partial sums"),
            a,
        );
        job.calls.push(Call::MixIn(p));
        job.expect("H", h_at, &bits(&h2.data));
        if normed {
            let mut want_hn = Vec::new();
            for r in 0..rows {
                want_hn.extend(bits(&zrms_grouped(h2.row(r), &norm2, hidden, EPS)));
            }
            job.expect("Hn", hn_at, &want_hn);
        }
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
    jobs.extend(mixer(&mut g, 2, 2500, 24, 2));
    jobs.extend(mixer(&mut g, 3, 203, 128, 2));
    jobs.extend(mixer(&mut g, 8, 40, 48, 1));
    jobs.push(mixer_norm_rows(&mut g, 4, 2048, 96));
    jobs.push(mixer_norm_rows(&mut g, 4, 1000, 400));
    jobs.push(dn_norm(&mut g, 3, 32, 128));
    jobs.push(dn_norm(&mut g, 2, 3, 100));
    jobs.push(dn_norm(&mut g, 1, 5, 7));
    jobs.push(dn_widen(&mut g, 32));
    jobs.push(dn_widen(&mut g, 300));
    jobs.extend(dn_step(&mut g));
    jobs.extend(mixer_combine_rows(&mut g, 4, 2048, 1025));
    jobs.extend(mixer_combine_rows(&mut g, 3, 203, 1024));
    // The widest row: two pieces a thread in the vector form.
    jobs.extend(mixer_combine_rows(&mut g, 2, 4096, 3));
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

/// The normaliser summed in index order.
fn index_order_sum(p: &[f32]) -> f32 {
    p.iter().fold(0.0f32, |acc, &v| acc + v)
}

/// The normaliser summed in the pinned order's 16 lanes and tree, but each lane over a
/// contiguous run of the full chunks rather than every 16th value.
fn contiguous_lanes_sum(p: &[f32]) -> f32 {
    let full = p.len() / 16 * 16;
    let run = full / 16;
    let mut acc = [0.0f32; 16];
    for (j, a) in acc.iter_mut().enumerate() {
        for &v in &p[j * run..(j + 1) * run] {
            *a += v;
        }
    }
    let mut w = 8;
    while w > 0 {
        for j in 0..w {
            acc[j] += acc[j + w];
        }
        w /= 2;
    }
    acc[0] + index_order_sum(&p[full..])
}

/// `route`'s weights (without the top-k norm) with its normaliser summed by `sum` rather
/// than in the pinned order.
fn route_sum_order(spec: &MoeSpec, logits: &[f32], sum: fn(&[f32]) -> f32) -> Vec<f32> {
    let m = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let p: Vec<f32> = logits.iter().map(|&l| exp32(l - m)).collect();
    let s = sum(&p);
    let chosen = route(spec, logits).experts;
    chosen.iter().map(|&e| bf16_round(p[e] / s)).collect()
}

/// Rows whose weights the normaliser's summation order decides: a certain first
/// expert, the other picks at scattered magnitudes, and the rest each just under half
/// a unit in the last place of 1, which a sum in index order drops and the pinned
/// order keeps (searched for among such rows, each against the order `sum`).
fn order_sensitive_rows(
    g: &mut Lcg,
    spec: &MoeSpec,
    want: usize,
    sum: fn(&[f32]) -> f32,
) -> Vec<f32> {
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
        if route(spec, &row).weights != route_sum_order(spec, &row, sum) {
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
            logits.extend(order_sensitive_rows(g, &spec, 4, index_order_sum));
            logits.extend(order_sensitive_rows(g, &spec, 4, contiguous_lanes_sum));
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
/// signs around small ones, distinguishing rank order from pairwise sums and, under
/// sixteen terms, from the reverse.
/// The expectation is `moe`'s step 3 and 4 (`routed`, `σ`, the output) and `combine`,
/// written out, and the next norm. At the widest rows (eight streams of 4,096) the kernel
/// stages the streams in two groups; at sixteen experts their terms fill the pinned
/// order's lanes.
pub fn moe_sum_order(g: &mut Lcg, rows: usize, hidden: usize, top_k: usize, streams: usize) -> Job {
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
        .map(|j| if j % 2 == 0 { 1.0 } else { g.bf16(1.0) })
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
        let mut reverse_differs = false;
        let mut pairwise_differs = false;
        for i in 0..hidden {
            let terms: Vec<f32> = (0..top_k)
                .map(|j| {
                    let src = usize::try_from(row_of[r * top_k + j]).unwrap();
                    bf16_round(y[src * hidden + i] * weights[r * top_k + j])
                })
                .collect();
            let routed = bf16_round(pinned_sum(&terms));
            let reverse = bf16_round(pinned_sum(&terms.iter().rev().copied().collect::<Vec<_>>()));
            let pairwise = bf16_round(pinned_sum(
                &terms
                    .chunks_exact(2)
                    .map(|pair| pair[0] + pair[1])
                    .collect::<Vec<_>>(),
            ));
            reverse_differs |= routed != reverse;
            pairwise_differs |= routed != pairwise;
            out.row_mut(r)[i] = bf16_round(routed + bf16_round(sigma * z[r * hidden + i]));
        }
        // Sixteen terms take the pinned order's halving tree, which a reversal mirrors
        // onto itself: only a left-to-right sum (fewer terms) has a distinct reverse.
        assert!(
            reverse_differs || top_k == 16,
            "top {top_k}, {streams} x {hidden}: row {r} must distinguish a reverse sum"
        );
        assert!(
            pairwise_differs,
            "top {top_k}, {streams} x {hidden}: row {r} must distinguish a pairwise sum"
        );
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
    let norm: Vec<f32> = g.bf16s(width, 1.0).iter().map(|v| 1.0 + v).collect();
    let norm_at = a.put(&norm);
    let hn_at = a.put(&vec![0x5555u16; rows * width]);
    let status = a.put(&[0u32]);
    let mut job = Job::new(
        format!("moe, the output's sum over cancelling experts, top {top_k}, {streams} x {hidden}"),
        a,
    );
    job.calls.push(Call::MoeFinalize(MoeFinalizeParams {
        h: h_at,
        y: y_at,
        row_of: row_of_at,
        weights: w_at,
        z: z_at,
        gate: gate_at,
        beta: beta_at,
        norm: norm_at,
        hn: hn_at,
        hn_stride: u32_of(width),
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
    }));
    job.expect("H", h_at, &bits(&h1.data));
    let mut hn = Vec::new();
    for r in 0..rows {
        hn.extend(bits(&zrms_grouped(h1.row(r), &norm, hidden, EPS)));
    }
    job.expect("Hn", hn_at, &hn);
    job.expect("status", status, &[0u32]);
    job
}

/// The gather skips invalid destinations, writes valid rows and preserves status bits.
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

fn swiglu_bad_pair(bad_row: i32) -> Job {
    let (hidden, m_pad) = (128usize, 4usize);
    let mut a = Arena::default();
    let gu = a.put(&bits(&vec![1.0f32; m_pad * 2 * hidden]));
    let row_of = a.put(&[0i32, bad_row, 3]);
    let codes = a.put(&vec![0x77u8; m_pad * hidden]);
    let scales = a.put(&vec![-1.0f32; m_pad]);
    let status = a.put(&[0x1u32]);
    let mut job = Job::new(format!("swiglu quant, invalid row {bad_row}"), a);
    job.calls.push(Call::SwigluQuant(SwigluQuantParams {
        gu,
        row_of,
        codes,
        scales,
        status,
        pairs: 3,
        inter: u32_of(hidden),
        gu_stride: u32_of(2 * hidden),
        m_pad: u32_of(m_pad),
    }));
    let (c, s) = act_quant_row(&vec![bf16_round(silu32(1.0)); hidden]);
    let mut want_c = vec![0x77u8; m_pad * hidden];
    let mut want_s = vec![-1.0f32; m_pad];
    for r in [0usize, 3] {
        want_c[r * hidden..(r + 1) * hidden].copy_from_slice(&c);
        want_s[r] = s[0];
    }
    job.expect("codes", codes, &want_c);
    job.expect("scales", scales, &want_s);
    job.expect("status", status, &[0x1 | STATUS_BAD_PAIR]);
    job
}

fn lin8_bad_pair(bad_row: i32, bad_expert: i32) -> Job {
    let (hidden, m_pad, experts) = (128usize, 4usize, 2usize);
    let mut a = Arena::default();
    let input = a.put(&vec![0x38u8; m_pad * hidden]);
    let a_scales = a.put(&vec![0.25f32; m_pad]);
    let w = a.put(&vec![0x38u8; experts * hidden * hidden]);
    let w_scales = a.put(&[0.5f32, 1.0]);
    let row_of = a.put(&[0i32, bad_row, 3]);
    let expert_ids = a.put(&[0i32, bad_expert, 1]);
    let out = a.put(&bits(&vec![-3.0f32; m_pad * hidden]));
    let status = a.put(&[0x1u32]);
    let mut job = Job::new(
        format!("lin8 expert, invalid pair ({bad_row}, {bad_expert})"),
        a,
    );
    job.calls.push(Call::Lin8Expert(Lin8ExpertParams {
        a: input,
        a_scales,
        w,
        w_scales,
        row_of,
        experts: expert_ids,
        out,
        status,
        pairs: 3,
        n: u32_of(hidden),
        k: u32_of(hidden),
        m_pad: u32_of(m_pad),
        out_stride: u32_of(hidden),
        num_experts: u32_of(experts),
    }));
    let mut want = vec![-3.0f32; m_pad * hidden];
    want[..hidden].fill(16.0);
    want[3 * hidden..].fill(32.0);
    job.expect("expert outputs", out, &bits(&want));
    job.expect("status", status, &[0x1 | STATUS_BAD_PAIR]);
    job
}

/// Invalid sources contribute zero; valid experts and the shared output still combine.
fn finalize_bad_pair(bad_row: i32) -> Job {
    let (rows, hidden, streams, m_pad) = (2usize, 128usize, 2usize, 4usize);
    let width = streams * hidden;
    let mut a = Arena::default();
    let h = a.put(&bits(&vec![0.5f32; rows * width]));
    let y = a.put(&bits(&vec![2.0f32; m_pad * hidden]));
    let row_of = a.put(&[0i32, bad_row, bad_row, 3]);
    let weights = a.put(&[1.0f32, 2.0, 3.0, 4.0]);
    let z = a.put(&bits(&vec![2.0f32; rows * hidden]));
    let gate = a.put(&bits(&vec![0.0f32; rows]));
    let beta = a.put(&bits(&[1.0f32, 2.0, 1.0, 2.0]));
    let status = a.put(&[0x1u32]);
    let mut job = Job::new(format!("moe finalize, invalid row {bad_row}"), a);
    job.calls.push(Call::MoeFinalize(MoeFinalizeParams {
        h,
        y,
        row_of,
        weights,
        z,
        gate,
        beta,
        status,
        rows: u32_of(rows),
        streams: u32_of(streams),
        hidden: u32_of(hidden),
        top_k: 2,
        h_stride: u32_of(width),
        y_stride: u32_of(hidden),
        z_stride: u32_of(hidden),
        gate_stride: 1,
        beta_stride: u32_of(streams),
        m_pad: u32_of(m_pad),
        ..MoeFinalizeParams::default()
    }));
    let want: Vec<f32> = [3.5f32, 6.5, 9.5, 18.5]
        .into_iter()
        .flat_map(|v| std::iter::repeat_n(v, hidden))
        .collect();
    job.expect("H", h, &bits(&want));
    job.expect("status", status, &[0x1 | STATUS_BAD_PAIR]);
    job
}

/// Each launch has its own status word so another kernel cannot mask a missing error.
pub fn moe_invalid_pairs() -> Vec<Job> {
    let mut jobs = vec![moe_bad_pairs()];
    for bad_row in [4, -1] {
        jobs.push(swiglu_bad_pair(bad_row));
        jobs.push(lin8_bad_pair(bad_row, 0));
        jobs.push(finalize_bad_pair(bad_row));
    }
    for bad_expert in [2, -1] {
        jobs.push(lin8_bad_pair(1, bad_expert));
    }
    jobs
}

/// Every `qwen4_moe` case.
pub fn moe_cases(seed: u64) -> Vec<Job> {
    let mut g = Lcg(seed);
    let mut jobs = router(&mut g);
    jobs.push(moe_block(&mut g, 256, 256, 12, 4, 7));
    jobs.push(moe_block(&mut g, 2048, 512, 16, 8, 3));
    jobs.push(moe_block(&mut g, 128, 384, 3, 3, 40));
    jobs.push(moe_sum_order(&mut g, 5, 256, 6, 2));
    jobs.push(moe_sum_order(&mut g, 3, 4096, 16, 8));
    jobs.push(moe_sum_order(&mut g, 2, 2048, 8, 4));
    jobs.extend(moe_invalid_pairs());
    jobs.extend(moe_finalize_rows_cases(&mut g, 1025));
    jobs
}

/// The MoE finalize's cases at `rows` rows: the sum's order over the model's shape and
/// over every lane of the pinned order with eight streams of 4,096, and an odd width
/// whose norm has a tail.
pub fn moe_finalize_rows_cases(g: &mut Lcg, rows: usize) -> Vec<Job> {
    vec![
        moe_sum_order(g, rows, 2048, 8, 4),
        moe_sum_order(g, rows, 4096, 16, 8),
        moe_sum_order(g, rows, 203, 6, 3),
    ]
}

// ---- the sparse-attention indexer ----

/// The geometry of an indexer case: the X region's and the attention's.
struct IndexGeometry {
    hidden: usize,
    heads: usize,
    dim: usize,
    group: usize,
    budget: usize,
    rotary: usize,
    block_size: usize,
    layer: usize,
    layers: usize,
}

impl IndexGeometry {
    fn per_block(&self) -> usize {
        (self.block_size + self.block_size / self.group) * self.dim
    }
    fn base(&self, block: usize) -> usize {
        (block * self.layers + self.layer) * self.per_block()
    }
}

/// The groups a model selection reads, in its order: each position's group once
/// (the selected groups ascending, then the open group).
fn groups_of(positions: &[usize], group: usize) -> Vec<i32> {
    let mut out: Vec<i32> = Vec::new();
    for &p in positions {
        let g = i32::try_from(p / group).unwrap();
        if out.last() != Some(&g) {
            out.push(g);
        }
    }
    out
}

/// The model's group scores of a query at `t` (`attention_mix`'s scoring, from its
/// state's keys).
fn model_scores(q: &[f32], keys: &[f32], heads: usize, dim: usize, n: usize) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let root = (dim as f64).sqrt() as f32;
    (0..n)
        .map(|gi| {
            let kg = &keys[gi * dim..(gi + 1) * dim];
            let terms: Vec<f32> = (0..heads)
                .map(|h| dot(&q[h * dim..(h + 1) * dim], kg).max(0.0))
                .collect();
            pinned_sum(&terms) / root
        })
        .collect()
}

/// The indexer through `attention_mix` over steps of `chunks` rows: per step the raw
/// keys, the compression, the scores and the selection, against the model's state
/// (raw keys and group keys) and selections. Logical blocks map to physical blocks in
/// reverse, so groups and steps cross blocks. With `cancel`, each block input is one
/// column, `2^25, 1, −2^25, 1` by position within the group of four, and each raw key
/// element that column times a weight in `[0.5, 1)`: the group's sum is the weight in
/// position order and +0 in any other. With `view`, each step also runs the exact
/// attention over the keys its selection names and writes their FA2 pages
/// ([`KvView`]), against `attention_mix`'s output.
#[allow(clippy::too_many_lines)]
fn index_chain(
    g: &mut Lcg,
    label: &str,
    ig: &IndexGeometry,
    chunks: &[usize],
    cancel: bool,
    view: Option<&KvView>,
) -> Job {
    let (hidden, heads, dim, group) = (ig.hidden, ig.heads, ig.dim, ig.group);
    let (nq, nkv) = if view.is_some() { (4, 2) } else { (2, 1) };
    let att = AttentionSpec {
        num_q_heads: nq,
        num_kv_heads: nkv,
        head_dim: 64,
        rotary_dim: ig.rotary,
        rope_theta: 1e7,
        softmax_scale: 0.125,
    };
    let ix = IndexerSpec {
        num_heads: heads,
        head_dim: dim,
        group,
        budget_groups: ig.budget,
    };
    let inv_freq = inv_freq_of(att.rope_theta, att.rotary_dim);
    let w = AttentionWeights {
        q_proj: bf16_matrix(2 * nq * 64, hidden, &g.bf16s(2 * nq * 64 * hidden, 0.1)),
        k_proj: bf16_matrix(nkv * 64, hidden, &g.bf16s(nkv * 64 * hidden, 0.1)),
        v_proj: bf16_matrix(nkv * 64, hidden, &g.bf16s(nkv * 64 * hidden, 0.1)),
        o_proj: bf16_matrix(hidden, nq * 64, &g.bf16s(hidden * nq * 64, 0.1)),
        q_norm: norm_weight(g, 64),
        k_norm: norm_weight(g, 64),
        index_qk_proj: {
            let mut qk = g.bf16s((heads + 1) * dim * hidden, 0.1);
            if cancel {
                for i in 0..dim {
                    qk[(heads * dim + i) * hidden] = bf16_round(0.5 + g.f32() * 0.5);
                }
            }
            bf16_matrix((heads + 1) * dim, hidden, &qk)
        },
        index_q_norm: norm_weight(g, dim),
        index_k_norm: norm_weight(g, dim),
    };
    let geo = Geometry {
        attention: &att,
        indexer: &ix,
        inv_freq: &inv_freq,
        eps: EPS,
    };
    let total: usize = chunks.iter().sum();
    let blocks = total.div_ceil(ig.block_size);
    let physical = |b: usize| blocks - 1 - b;
    let table: Vec<i32> = (0..blocks)
        .map(|b| i32::try_from(physical(b)).unwrap())
        .collect();
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    for p in 0..total {
        let (c, s) = rope_cos_sin(&inv_freq, p);
        cos.extend(c);
        sin.extend(s);
    }
    let x_fill = 0x2b2bu16;
    let x_len = (blocks * ig.layers) * ig.per_block();
    let mut a = Arena::default();
    let x_at = a.put(&vec![x_fill; x_len]);
    let norm_at = a.put(&w.index_k_norm);
    let cos_at = a.put(&cos);
    let sin_at = a.put(&sin);
    let status = a.put(&[0u32]);
    let mut state = AttentionState::default();
    let mut start = 0;
    let mut steps = Vec::new();
    let mut mixes = Vec::new();
    for &rows in chunks {
        let x = if cancel {
            let mut x = Matrix::zeros(rows, hidden);
            for r in 0..rows {
                x.row_mut(r)[0] = [33_554_432.0, 1.0, -33_554_432.0, 1.0][(start + r) % 4];
            }
            x
        } else {
            Matrix::from_vec(rows, hidden, g.bf16s(rows * hidden, 2.0))
        };
        let qk = linear_bf16_rows(&x, &w.index_qk_proj);
        let mut q = vec![0.0f32; rows * heads * dim];
        for r in 0..rows {
            let (c, s) = rope_cos_sin(&inv_freq, start + r);
            for h in 0..heads {
                let qh = &mut q[(r * heads + h) * dim..(r * heads + h + 1) * dim];
                zrms_into(&qk.row(r)[h * dim..(h + 1) * dim], &w.index_q_norm, EPS, qh);
                apply_rope(qh, &c, &s);
            }
        }
        let (mixed, sel) = attention_mix(&geo, &w, &mut state, &x, start);
        if view.is_some() {
            mixes.push((attention_inputs(&att, &w, &inv_freq, &x, start), mixed));
        }
        steps.push((start, rows, qk, q, sel, state.index_keys.clone()));
        start += rows;
    }
    let kv = view.map(|v| KvPool::new(&mut a, ig, v, &state.keys, &state.values, nkv * 64));
    // The arrays of each step.
    let mut calls = Vec::new();
    let mut expects = Vec::new();
    let mut scratch = Vec::new();
    for (step, (start, rows, qk, q, sel, keys)) in steps.iter().enumerate() {
        let (start, rows) = (*start, *rows);
        let positions: Vec<u32> = (start..start + rows).map(u32_of).collect();
        // The sequence's table after one that maps nothing, every row naming the second.
        let mut tables = vec![-1i32; table.len()];
        tables.extend_from_slice(&table);
        let raw_stride = (heads + 1) * dim + 8;
        let mut raw = vec![0x7777u16; rows * raw_stride];
        for r in 0..rows {
            raw[r * raw_stride..r * raw_stride + dim]
                .copy_from_slice(&bits(&qk.row(r)[heads * dim..]));
        }
        let score_stride = (start + rows) / group + 3;
        let list_stride = ig.budget + 2;
        let pos_at = a.put(&positions);
        let tab_at = a.put(&tables);
        let row_table_at = a.put(&vec![1u32; rows]);
        let raw_at = a.put(&raw);
        let q_at = a.put(&bits(q));
        let scores_at = a.put(&vec![f32::NAN; rows * score_stride]);
        let list_at = a.put(&vec![-9i32; rows * list_stride]);
        let counts_at = a.put(&vec![77u32; rows]);
        let key = IndexKeyParams {
            raw: raw_at,
            x: x_at,
            tables: tab_at,
            positions: pos_at,
            norm: norm_at,
            rope_cos: cos_at,
            rope_sin: sin_at,
            status,
            rows: u32_of(rows),
            dim: u32_of(dim),
            raw_stride: u32_of(raw_stride),
            table_stride: u32_of(blocks),
            layer: u32_of(ig.layer),
            layers: u32_of(ig.layers),
            block_size: u32_of(ig.block_size),
            group: u32_of(group),
            rotary: u32_of(ig.rotary),
            eps: EPS,
            row_table: row_table_at,
        };
        calls.push(Call::IndexRaw(key));
        calls.push(Call::IndexCompress(key));
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let root = (dim as f64).sqrt() as f32;
        calls.push(Call::IndexScore(IndexScoreParams {
            q: q_at,
            x: x_at,
            tables: tab_at,
            positions: pos_at,
            scores: scores_at,
            status,
            rows: u32_of(rows),
            heads: u32_of(heads),
            dim: u32_of(dim),
            q_stride: u32_of(heads * dim),
            table_stride: u32_of(blocks),
            layer: u32_of(ig.layer),
            layers: u32_of(ig.layers),
            block_size: u32_of(ig.block_size),
            group: u32_of(group),
            score_stride: u32_of(score_stride),
            root,
            budget: u32_of(ig.budget),
            row_table: row_table_at,
        }));
        calls.push(Call::IndexSelect(IndexSelectParams {
            scores: scores_at,
            positions: pos_at,
            groups: list_at,
            counts: counts_at,
            status,
            rows: u32_of(rows),
            group: u32_of(group),
            budget: u32_of(ig.budget),
            score_stride: u32_of(score_stride),
            list_stride: u32_of(list_stride),
            reserved: 0,
        }));
        let mut scores = vec![f32::NAN; rows * score_stride];
        let mut list = vec![-1i32; rows * list_stride];
        let mut counts = Vec::new();
        for r in 0..rows {
            let t = start + r;
            let n = (t + 1) / group;
            let s = model_scores(
                &q[r * heads * dim..(r + 1) * heads * dim],
                keys,
                heads,
                dim,
                n,
            );
            // A dense row (its complete groups within the budget) is not scored.
            if n > ig.budget {
                scores[r * score_stride..r * score_stride + n].copy_from_slice(&s);
            }
            let want = groups_of(&sel[r], group);
            let chosen: Vec<usize> = want
                .iter()
                .map(|&g| usize::try_from(g).unwrap())
                .filter(|&g| g < n)
                .collect();
            assert_eq!(
                selected_positions(&chosen, group, t),
                sel[r],
                "the groups read are the model's positions"
            );
            list[r * list_stride..r * list_stride + want.len()].copy_from_slice(&want);
            counts.push(u32_of(want.len()));
        }
        expects.push(("scores", scores_at, le_bytes(&scores)));
        expects.push(("groups", list_at, le_bytes(&list)));
        expects.push(("counts", counts_at, le_bytes(&counts)));
        if let (Some(view), Some(kv)) = (view, &kv) {
            let ((qa, gate), mixed) = &mixes[step];
            let sel_at = SelectionAt {
                groups: list_at,
                counts: counts_at,
                positions: pos_at,
                status,
                list_stride,
            };
            let core = attended(&att, &state.keys, &state.values, qa, sel);
            // The core's output through the model's gate and output projection is
            // `attention_mix`'s output: the reference is the layer's own.
            let gated: Vec<f32> = core
                .iter()
                .zip(gate)
                .map(|(&o, &gv)| bf16_round(o * bf16_round(sigmoid32(gv))))
                .collect();
            let y = linear_bf16_rows(&Matrix::from_vec(rows, nq * 64, gated), &w.o_proj);
            assert_eq!(
                y.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mixed.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: the core reproduces attention_mix"
            );
            let lcap = ig.budget * group + group;
            let pages = kv.pages_call(&mut a, view, &sel_at, sel, rows, ig);
            let (attend_call, out_at, scores_at) =
                kv.attend_call(&mut a, &att, view, &pages, &sel_at, qa, rows, lcap, ig);
            calls.push(pages.call);
            expects.push(("pages", pages.indices, le_bytes(&pages.want)));
            calls.push(attend_call);
            expects.push(("attention", out_at, le_bytes(&bits(&core))));
            scratch.push((scores_at, rows * nq * lcap * 4));
        }
    }
    // The region the model's state gives: every position's raw key and every complete
    // group's key.
    let mut want_x = vec![x_fill; x_len];
    for (start, rows, qk, ..) in &steps {
        for r in 0..*rows {
            let p = start + r;
            let at = ig.base(physical(p / ig.block_size)) + (p % ig.block_size) * dim;
            want_x[at..at + dim].copy_from_slice(&bits(&qk.row(r)[heads * dim..]));
        }
    }
    for (gi, k) in state.index_keys.chunks_exact(dim).enumerate() {
        let p = gi * group;
        let at = ig.base(physical(p / ig.block_size))
            + ig.block_size * dim
            + (p % ig.block_size / group) * dim;
        want_x[at..at + dim].copy_from_slice(&bits(k));
    }
    let mut job = Job::new(label, a);
    job.calls = calls;
    job.expect("X region", x_at, &want_x);
    for (name, at, bytes) in expects {
        job.expect(name, at, &bytes);
    }
    for (at, len) in scratch {
        job.scratch(at, len);
    }
    job.expect("status", status, &[0u32]);
    job
}

/// How a chain's attention reads its keys: each entry's key and value at storage
/// position `entry + key_off` of the layer's KV pool, the pool's logical blocks mapped
/// to physical ones in reverse through the rows' block table and every other row of it
/// NaN; the list view's pages are `page_size` keys (the target's group, the drafter's
/// one position).
struct KvView {
    key_off: usize,
    page_size: usize,
}

/// A step's selection arrays, as the indexer writes them.
struct SelectionAt {
    groups: u64,
    counts: u64,
    positions: u64,
    status: u64,
    list_stride: usize,
}

/// The list view's pages of a step's rows: the call writing them, the plan's arrays
/// and the pages it writes.
struct PagesAt {
    call: Call,
    indptr: u64,
    indices: u64,
    last: u64,
    want: Vec<u32>,
}

/// The query heads and gates `attention_mix` computes for rows at `start ..`.
fn attention_inputs(
    att: &AttentionSpec,
    w: &AttentionWeights,
    inv_freq: &[f32],
    x: &Matrix,
    start: usize,
) -> (Vec<f32>, Vec<f32>) {
    let (nq, d) = (att.num_q_heads, att.head_dim);
    let qg = linear_bf16_rows(x, &w.q_proj);
    let mut q = vec![0.0f32; x.rows * nq * d];
    let mut gate = vec![0.0f32; x.rows * nq * d];
    for r in 0..x.rows {
        let (c, s) = rope_cos_sin(inv_freq, start + r);
        for h in 0..nq {
            let src = &qg.row(r)[2 * h * d..(2 * h + 2) * d];
            let at = (r * nq + h) * d;
            zrms_into(&src[..d], &w.q_norm, EPS, &mut q[at..at + d]);
            apply_rope(&mut q[at..at + d], &c, &s);
            gate[at..at + d].copy_from_slice(&src[d..]);
        }
    }
    (q, gate)
}

/// `attention_mix`'s core: each (row, query head) over the positions its selection
/// names, `attention::attend` over the model's keys and values.
fn attended(
    att: &AttentionSpec,
    keys: &[f32],
    values: &[f32],
    q: &[f32],
    sel: &[Vec<usize>],
) -> Vec<f32> {
    let (nq, nkv, d) = (att.num_q_heads, att.num_kv_heads, att.head_dim);
    let width = nkv * d;
    let mut out = vec![0.0f32; sel.len() * nq * d];
    for (r, positions) in sel.iter().enumerate() {
        for h in 0..nq {
            let head = (h / (nq / nkv)) * d;
            let ks: Vec<&[f32]> = positions
                .iter()
                .map(|&p| &keys[p * width + head..p * width + head + d])
                .collect();
            let vs: Vec<&[f32]> = positions
                .iter()
                .map(|&p| &values[p * width + head..p * width + head + d])
                .collect();
            let at = (r * nq + h) * d;
            attend(
                &q[at..at + d],
                &ks,
                &vs,
                att.softmax_scale,
                &mut out[at..at + d],
            );
        }
    }
    out
}

/// A layer's KV pool holding `keys` and `values` (`width` per entry) as [`KvView`]
/// lays them out, and the block table its rows read it through.
struct KvPool {
    at: u64,
    table: Vec<i32>,
    blocks: usize,
    key_off: usize,
    width: usize,
}

impl KvPool {
    fn new(
        a: &mut Arena,
        ig: &IndexGeometry,
        view: &KvView,
        keys: &[f32],
        values: &[f32],
        width: usize,
    ) -> KvPool {
        let bs = ig.block_size;
        let entries = keys.len() / width;
        let stored = entries + view.key_off;
        let blocks = stored.div_ceil(bs);
        let mut kv = KvPool {
            at: 0,
            table: Vec::new(),
            blocks,
            key_off: view.key_off,
            width,
        };
        let mut pool = vec![0x7fc1u16; blocks * ig.layers * 2 * bs * width];
        for x in 0..entries {
            let row = kv.row(ig, x) + ig.layer * 2 * bs;
            pool[row * width..(row + 1) * width]
                .copy_from_slice(&bits(&keys[x * width..(x + 1) * width]));
            let row = row + bs;
            pool[row * width..(row + 1) * width]
                .copy_from_slice(&bits(&values[x * width..(x + 1) * width]));
        }
        kv.at = a.put(&pool);
        kv.table = (0..blocks)
            .map(|j| i32::try_from(kv.physical(j)).unwrap())
            .chain([-1, -1])
            .collect();
        kv
    }

    fn physical(&self, block: usize) -> usize {
        self.blocks - 1 - block
    }

    /// Entry `x`'s K row counted from layer 0's base in block 0, less the layer's own
    /// offset: the view's row of it from the layer's base.
    fn row(&self, ig: &IndexGeometry, x: usize) -> usize {
        let bs = ig.block_size;
        let pos = x + self.key_off;
        self.physical(pos / bs) * ig.layers * 2 * bs + pos % bs
    }

    /// The pool's table after one that maps nothing, and `rows` rows naming the second.
    fn tables(&self, a: &mut Arena, rows: usize) -> (u64, u64) {
        let mut all = vec![-1i32; self.table.len()];
        all.extend_from_slice(&self.table);
        (a.put(&all), a.put(&vec![1u32; rows]))
    }

    /// The layer's K plane in block 0 (its V plane a plane later) and the pool rows
    /// from its V plane.
    fn layer_base(&self, ig: &IndexGeometry) -> (u64, u64) {
        let bs = ig.block_size;
        let k_base = self.at + (ig.layer * 2 * bs * self.width * 2) as u64;
        let rows = (self.blocks * ig.layers * 2 * bs - ig.layer * 2 * bs - bs) as u64;
        (k_base, rows)
    }

    /// The pages of the selection (`sel`, the positions each row reads) after three
    /// words before the first row, with every page's keys checked to be the row's keys
    /// in order.
    fn pages_call(
        &self,
        a: &mut Arena,
        view: &KvView,
        at: &SelectionAt,
        sel: &[Vec<usize>],
        rows: usize,
        ig: &IndexGeometry,
    ) -> PagesAt {
        let ps = view.page_size;
        let mut indptr = vec![3u32];
        let mut indices = vec![0xeeee_eeeeu32; 3];
        let mut last = Vec::new();
        for keys in sel {
            for k in 0..keys.len().div_ceil(ps) {
                let first = self.row(ig, keys[k * ps]);
                assert_eq!(first % ps, 0, "a page starts on its size");
                indices.push(u32_of(first / ps));
            }
            // Key `i` is row `i % ps` of page `i / ps`: the view reads the selection.
            let base = indptr.last().copied().unwrap() as usize;
            for (i, &x) in keys.iter().enumerate() {
                let page = indices[base + i / ps] as usize;
                assert_eq!(page * ps + i % ps, self.row(ig, x), "key {i}");
            }
            indptr.push(u32_of(indices.len()));
            last.push(u32_of(keys.len() - (keys.len() - 1) / ps * ps));
        }
        indices.extend([0xeeee_eeeeu32; 2]);
        let indptr_at = a.put(&indptr);
        let mut before = indices.clone();
        before[3..indices.len() - 2].fill(0xeeee_eeee);
        let indices_at = a.put(&before);
        let last_at = a.put(&last);
        let (tables, row_table) = self.tables(a, rows);
        let call = Call::ListPages(ListPagesParams {
            groups: at.groups,
            counts: at.counts,
            positions: at.positions,
            tables,
            indptr: indptr_at,
            indices: indices_at,
            rows: u32_of(rows),
            list_stride: u32_of(at.list_stride),
            table_stride: u32_of(self.table.len()),
            group: u32_of(ig.group),
            key_off: u32_of(self.key_off),
            page_size: u32_of(ps),
            block_size: u32_of(ig.block_size),
            layers: u32_of(ig.layers),
            status: at.status,
            row_table,
        });
        PagesAt {
            call,
            indptr: indptr_at,
            indices: indices_at,
            last: last_at,
            want: indices,
        }
    }

    /// The exact attention over the rows' pages, its output and scores' addresses.
    #[allow(clippy::too_many_arguments)]
    fn attend_call(
        &self,
        a: &mut Arena,
        att: &AttentionSpec,
        view: &KvView,
        pages: &PagesAt,
        sel: &SelectionAt,
        q: &[f32],
        rows: usize,
        lcap: usize,
        ig: &IndexGeometry,
    ) -> (Call, u64, u64) {
        let (nq, nkv, d) = (att.num_q_heads, att.num_kv_heads, att.head_dim);
        let q_at = a.put(&bits(q));
        let out_at = a.put(&vec![0x5555u16; rows * nq * d]);
        let scores_at = a.space(rows * nq * lcap * 4, 0x3c);
        let (k_base, pool_rows) = self.layer_base(ig);
        let stride = u32_of(view.page_size * nkv * d);
        let call = Call::AttendPages(AttendPagesParams {
            q: q_at,
            o: out_at,
            k_base,
            v_base: k_base + (ig.block_size * self.width * 2) as u64,
            indptr: pages.indptr,
            indices: pages.indices,
            last_page_len: pages.last,
            scores: scores_at,
            status: sel.status,
            pool_rows,
            rows: u32_of(rows),
            q_heads: u32_of(nq),
            kv_heads: u32_of(nkv),
            head_dim: u32_of(d),
            k_page_stride: stride,
            v_page_stride: stride,
            page_size: u32_of(view.page_size),
            list_cap: u32_of(lcap),
            scale: att.softmax_scale,
            reserved: 0,
        });
        (call, out_at, scores_at)
    }
}

/// The selection alone over `scores` (one row per entry of `positions`, each row the
/// prefix of `scores` its complete groups reach), against `select_groups` and the open
/// group.
fn select_job(label: &str, scores: &[f32], positions: &[u32], group: usize, budget: usize) -> Job {
    let rows = positions.len();
    let stride = scores.len() + 5;
    let list_stride = budget + 1;
    let mut all = Vec::new();
    for _ in 0..rows {
        all.extend_from_slice(scores);
        all.extend([f32::NAN; 5]);
    }
    let mut a = Arena::default();
    let scores_at = a.put(&all);
    let pos_at = a.put(positions);
    let list_at = a.put(&vec![-9i32; rows * list_stride]);
    let counts_at = a.put(&vec![77u32; rows]);
    let status = a.put(&[0u32]);
    let mut job = Job::new(label, a);
    job.calls.push(Call::IndexSelect(IndexSelectParams {
        scores: scores_at,
        positions: pos_at,
        groups: list_at,
        counts: counts_at,
        status,
        rows: u32_of(rows),
        group: u32_of(group),
        budget: u32_of(budget),
        score_stride: u32_of(stride),
        list_stride: u32_of(list_stride),
        reserved: 0,
    }));
    let mut list = vec![-1i32; rows * list_stride];
    let mut counts = Vec::new();
    for (r, &t) in positions.iter().enumerate() {
        if t == u32::MAX {
            counts.push(0);
            continue;
        }
        let t = usize::try_from(t).unwrap();
        let n = (t + 1) / group;
        let mut want: Vec<i32> = select_groups(&scores[..n], budget)
            .into_iter()
            .map(|g| i32::try_from(g).unwrap())
            .collect();
        if (t + 1) % group != 0 {
            want.push(i32::try_from(n).unwrap());
        }
        list[r * list_stride..r * list_stride + want.len()].copy_from_slice(&want);
        counts.push(u32_of(want.len()));
    }
    job.expect("groups", list_at, &list);
    job.expect("counts", counts_at, &counts);
    job.expect("status", status, &[0u32]);
    job
}

/// Selections whose ties and near ties every byte of the radix decides.
pub fn index_selections(g: &mut Lcg) -> Vec<Job> {
    let (group, budget) = (4usize, 512usize);
    let n = 2_000;
    // Positions: dense (n ≤ budget), at the budget and one past, closing and open
    // groups, the whole row, and a row that selects nothing.
    let positions: Vec<u32> = [
        0usize,
        2,
        3,
        4 * 512 - 1,
        4 * 512,
        4 * 513 - 1,
        4 * 513 + 2,
        4 * 1000 + 1,
        4 * n - 1,
        4 * n - 2,
    ]
    .into_iter()
    .map(u32_of)
    .chain([u32::MAX])
    .collect();
    let mut jobs = Vec::new();
    let mut add = |label: &str, scores: Vec<f32>| {
        jobs.push(select_job(label, &scores, &positions, group, budget));
    };
    add("select, random", (0..n).map(|_| g.f32() * 4.0).collect());
    add("select, all equal", vec![1.5f32; n]);
    add("select, all +0", vec![0.0f32; n]);
    let mut one = vec![0.25f32; n];
    one[n / 2] = 3.0;
    add("select, one distinct", one);
    // Keys that share their top bytes and differ in a lower one, each byte in turn,
    // with runs of equals across the threshold.
    for byte in 0..4u32 {
        let base = 0x3f80_0000u32 | 0x0055_5555;
        let scores: Vec<f32> = (0..n)
            .map(|i| {
                let d = u32::try_from(g.below(3)).unwrap();
                let bits = (base & !(0xff << (8 * byte))) | ((0x40 + d) << (8 * byte));
                let _ = i;
                f32::from_bits(bits)
            })
            .collect();
        add(&format!("select, ties in byte {byte}"), scores);
    }
    // Many values, few distinct: wide histograms with heavy bins.
    add(
        "select, coarse",
        (0..n)
            .map(|_| f32::from(u8::try_from(g.below(7)).unwrap()) * 0.5)
            .collect(),
    );
    // Infinities and the largest finite scores.
    let mut wide: Vec<f32> = (0..n).map(|_| g.f32() * 1e30).collect();
    for i in (0..n).step_by(97) {
        wide[i] = f32::INFINITY;
    }
    for i in (5..n).step_by(89) {
        wide[i] = f32::MAX;
    }
    add("select, infinities", wide);
    jobs
}

/// A group whose block the table does not map: no key written, the group scored +0,
/// and the status raised.
pub fn index_unmapped(g: &mut Lcg) -> Job {
    let (dim, heads, group, bs) = (128usize, 2usize, 4usize, 8usize);
    let rows = 2usize;
    let per_block = (bs + bs / group) * dim;
    let mut a = Arena::default();
    let x_at = a.put(&vec![0x2b2bu16; 2 * per_block]);
    // Positions 11 (block 1, unmapped) and 3.
    let pos_at = a.put(&[11u32, 3]);
    // Both rows' sequence's table.
    let tab_at = a.put(&[0i32, -1]);
    let row_table_at = a.put(&[0u32, 0]);
    let raw = bits(&g.bf16s(rows * dim, 1.0));
    let raw_at = a.put(&raw);
    let norm = norm_weight(g, dim);
    let norm_at = a.put(&norm);
    let cos_at = a.put(&vec![1.0f32; 16 * 64]);
    let sin_at = a.put(&vec![0.0f32; 16 * 64]);
    let qf = g.bf16s(rows * heads * dim, 1.0);
    let q_at = a.put(&bits(&qf));
    let scores_at = a.put(&vec![f32::NAN; rows * 4]);
    let status = a.put(&[0u32]);
    let mut job = Job::new("index, an unmapped block", a);
    let key = IndexKeyParams {
        raw: raw_at,
        x: x_at,
        tables: tab_at,
        positions: pos_at,
        norm: norm_at,
        rope_cos: cos_at,
        rope_sin: sin_at,
        status,
        rows: u32_of(rows),
        dim: u32_of(dim),
        raw_stride: u32_of(dim),
        table_stride: 2,
        layer: 0,
        layers: 1,
        block_size: u32_of(bs),
        group: u32_of(group),
        rotary: 64,
        eps: EPS,
        row_table: row_table_at,
    };
    job.calls.push(Call::IndexRaw(key));
    job.calls.push(Call::IndexCompress(key));
    job.calls.push(Call::IndexScore(IndexScoreParams {
        q: q_at,
        x: x_at,
        tables: tab_at,
        positions: pos_at,
        scores: scores_at,
        status,
        rows: u32_of(rows),
        heads: u32_of(heads),
        dim: u32_of(dim),
        q_stride: u32_of(heads * dim),
        table_stride: 2,
        layer: 0,
        layers: 1,
        block_size: u32_of(bs),
        group: u32_of(group),
        score_stride: 4,
        root: 128f32.sqrt(),
        budget: 0,
        row_table: row_table_at,
    }));
    // Row 0 (position 11) writes nothing: its block is unmapped. Row 1 (position 3)
    // writes its raw key at slot 3 and closes group 0.
    let mut want_x = vec![0x2b2bu16; 2 * per_block];
    want_x[3 * dim..4 * dim].copy_from_slice(&raw[dim..]);
    let mut v: Vec<f32> = (0..dim)
        .map(|i| {
            let terms = [
                f32::from_bits(u32::from(0x2b2bu16) << 16),
                f32::from_bits(u32::from(0x2b2bu16) << 16),
                f32::from_bits(u32::from(0x2b2bu16) << 16),
                f32::from_bits(u32::from(raw[dim + i]) << 16),
            ];
            bf16_round(pinned_sum(&terms) / 4.0)
        })
        .collect();
    v = zrms(&v, &norm, EPS);
    want_x[bs * dim..bs * dim + dim].copy_from_slice(&bits(&v));
    // Row 0 scores group 0 (row 1's key) and group 1 (never written) in block 0, and
    // group 2 in the unmapped block +0.
    let mut keys = v.clone();
    keys.extend(vec![f32::from_bits(u32::from(0x2b2bu16) << 16); dim]);
    let s0 = model_scores(&qf[..heads * dim], &keys, heads, dim, 2);
    let s1 = model_scores(&qf[heads * dim..], &v, heads, dim, 1);
    let mut scores = vec![f32::NAN; rows * 4];
    scores[..2].copy_from_slice(&s0);
    scores[2] = 0.0;
    scores[4] = s1[0];
    job.expect("X region", x_at, &want_x);
    job.expect("scores", scores_at, &scores);
    job.expect("status", status, &[STATUS_BAD_INDEX]);
    job
}

/// A raw key whose block the table does not map: nothing written, the status raised.
pub fn index_raw_unmapped(g: &mut Lcg) -> Job {
    let (dim, bs) = (128usize, 8usize);
    let per_block = (bs + bs / 4) * dim;
    let mut a = Arena::default();
    let x_at = a.put(&vec![0x2b2bu16; per_block]);
    let pos_at = a.put(&[10u32]);
    let tab_at = a.put(&[0i32, -1]);
    let a_row_table = a.put(&[0u32]);
    let raw_at = a.put(&bits(&g.bf16s(dim, 1.0)));
    let norm_at = a.put(&norm_weight(g, dim));
    let cos_at = a.put(&vec![1.0f32; 16 * 64]);
    let sin_at = a.put(&vec![0.0f32; 16 * 64]);
    let status = a.put(&[0u32]);
    let mut job = Job::new("index, a raw key in an unmapped block", a);
    job.calls.push(Call::IndexRaw(IndexKeyParams {
        raw: raw_at,
        x: x_at,
        tables: tab_at,
        positions: pos_at,
        norm: norm_at,
        rope_cos: cos_at,
        rope_sin: sin_at,
        status,
        rows: 1,
        dim: u32_of(dim),
        raw_stride: u32_of(dim),
        table_stride: 2,
        layer: 0,
        layers: 1,
        block_size: u32_of(bs),
        group: 4,
        rotary: 64,
        eps: EPS,
        row_table: a_row_table,
    }));
    job.expect("status", status, &[STATUS_BAD_INDEX]);
    job
}

/// Every `qwen4_index` case.
pub fn index_cases(seed: u64) -> Vec<Job> {
    let mut g = Lcg(seed);
    let model = IndexGeometry {
        hidden: 128,
        heads: 4,
        dim: 128,
        group: 4,
        budget: 3,
        rotary: 64,
        block_size: 8,
        layer: 1,
        layers: 3,
    };
    let mut jobs = vec![
        index_chain(
            &mut g,
            "index, prefill then decode",
            &model,
            &[13, 1, 1, 2, 27],
            false,
            None,
        ),
        index_chain(
            &mut g,
            "index, cancelling raw keys",
            &model,
            &[6, 1, 13],
            true,
            None,
        ),
        index_chain(
            &mut g,
            "index, groups of 3 in blocks of 6",
            &IndexGeometry {
                group: 3,
                budget: 2,
                block_size: 6,
                heads: 3,
                dim: 96,
                rotary: 32,
                layer: 0,
                layers: 1,
                ..model
            },
            &[1, 1, 1, 30, 4],
            false,
            None,
        ),
    ];
    // A prefill wide enough that its last rows' groups outnumber a block's threads, so
    // that on one block a row (`index_scores_do_not_depend_on_the_blocks_a_row_takes`)
    // a thread takes two of a row's groups; and five heads of 72 (each head's dot with
    // a tail past its 16-wide chunks).
    jobs.push(index_chain(
        &mut g,
        "index, a wide prefill",
        &model,
        &[1100, 1],
        false,
        None,
    ));
    jobs.push(index_chain(
        &mut g,
        "index, five heads of 72",
        &IndexGeometry {
            heads: 5,
            dim: 72,
            rotary: 24,
            ..model
        },
        &[9, 1, 22],
        false,
        None,
    ));
    jobs.extend(index_selections(&mut g));
    jobs.push(index_unmapped(&mut g));
    jobs.push(index_raw_unmapped(&mut g));
    jobs.extend(attend_cases(&mut g, &model));
    jobs
}

/// The indexer's chain at the model's heads, a prefill of 300 positions and then a step
/// of `rows` rows for each of `rows_list`: the scores' forms side by side
/// (`the_score_forms_are_one_on_the_device`).
pub fn index_score_rows(seed: u64, rows_list: &[usize]) -> Vec<Job> {
    let mut g = Lcg(seed);
    let model = IndexGeometry {
        hidden: 128,
        heads: 4,
        dim: 128,
        group: 4,
        budget: 3,
        rotary: 64,
        block_size: 8,
        layer: 1,
        layers: 3,
    };
    rows_list
        .iter()
        .map(|&rows| {
            index_chain(
                &mut g,
                &format!("index, 300 positions then {rows} rows"),
                &model,
                &[300, rows],
                false,
                None,
            )
        })
        .collect()
}

/// The attention over the indexer's selections: through `attention_mix` over prefill
/// and decode steps (rows in the dense regime, at the budget, one past and far past,
/// with and without an open group) in the target's view (pages of a group) and the
/// drafter's (entries one position on, pages of one key), groups of three; at the
/// model's budget of 512 groups; and the selections and pages refused.
fn attend_cases(g: &mut Lcg, model: &IndexGeometry) -> Vec<Job> {
    let target = KvView {
        key_off: 0,
        page_size: model.group,
    };
    let drafter = KvView {
        key_off: 1,
        page_size: 1,
    };
    let steps = [13usize, 1, 1, 2, 27];
    vec![
        index_chain(
            g,
            "attend, target view",
            model,
            &steps,
            false,
            Some(&target),
        ),
        index_chain(
            g,
            "attend, drafter view",
            model,
            &steps,
            false,
            Some(&drafter),
        ),
        index_chain(
            g,
            "attend, groups of 3 in blocks of 6",
            &IndexGeometry {
                group: 3,
                budget: 2,
                block_size: 6,
                heads: 3,
                dim: 96,
                rotary: 32,
                layer: 0,
                layers: 1,
                ..*model
            },
            &[1, 1, 1, 30, 4],
            false,
            Some(&KvView {
                key_off: 0,
                page_size: 3,
            }),
        ),
        attend_wide(g),
        attend_refused(g),
    ]
}

/// The attention at the model's budget (512 groups of four, blocks of 64): rows with
/// only an open group, dense, at the budget with and without an open group, one group
/// past it, and far past, over random keys, values, queries and group scores, against
/// `select_groups`, `selected_positions` and `attention::attend`.
fn attend_wide(g: &mut Lcg) -> Job {
    let ig = IndexGeometry {
        hidden: 0,
        heads: 0,
        dim: 0,
        group: 4,
        budget: 512,
        rotary: 0,
        block_size: 64,
        layer: 1,
        layers: 2,
    };
    let att = AttentionSpec {
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 0,
        rope_theta: 1e7,
        softmax_scale: 0.125,
    };
    let entries = [0usize, 3, 102, 2047, 2050, 2051, 2052, 3001];
    let rows = entries.len();
    let width = 2 * 64;
    let total = entries.iter().max().unwrap() + 1;
    let keys = g.bf16s(total * width, 2.0);
    let values = g.bf16s(total * width, 1.0);
    let q = g.bf16s(rows * 4 * 64, 1.0);
    let list_stride = ig.budget + 1;
    let mut list = vec![-1i32; rows * list_stride];
    let mut counts = Vec::new();
    let mut sel = Vec::new();
    for (r, &t) in entries.iter().enumerate() {
        let n = (t + 1) / ig.group;
        let scores: Vec<f32> = (0..n).map(|_| g.f32()).collect();
        let positions = selected_positions(&select_groups(&scores, ig.budget), ig.group, t);
        let want = groups_of(&positions, ig.group);
        list[r * list_stride..r * list_stride + want.len()].copy_from_slice(&want);
        counts.push(u32_of(want.len()));
        sel.push(positions);
    }
    let mut a = Arena::default();
    let view = KvView {
        key_off: 0,
        page_size: 4,
    };
    let kv = KvPool::new(&mut a, &ig, &view, &keys, &values, width);
    let at = SelectionAt {
        groups: a.put(&list),
        counts: a.put(&counts),
        positions: a.put(&entries.map(u32_of)),
        status: a.put(&[0u32]),
        list_stride,
    };
    let lcap = ig.budget * ig.group + ig.group;
    let pages = kv.pages_call(&mut a, &view, &at, &sel, rows, &ig);
    let (attend_call, out_at, scores_at) =
        kv.attend_call(&mut a, &att, &view, &pages, &at, &q, rows, lcap, &ig);
    let core = attended(&att, &keys, &values, &q, &sel);
    let mut job = Job::new("attend, the model's budget", a);
    job.expect("pages", pages.indices, &pages.want);
    job.calls = vec![pages.call, attend_call];
    job.expect("attention", out_at, &bits(&core));
    job.scratch(scores_at, rows * 4 * lcap * 4);
    job.expect("status", at.status, &[0u32]);
    job
}

/// Selections and pages refused, each raising the status. The pages refuse an empty
/// list, one descending, one naming a group past its entry, one naming a group twice,
/// one longer than its stride, one whose key the table does not map, one whose page
/// count the plan gives wrong, and one whose page is past 32 bits, writing none of
/// their pages; the attention then
/// refuses those rows, their pages unwritten (past the pool), and beside them rows
/// whose pages were written but whose last page is empty or past its size, whose keys
/// are past the list's capacity, or whose pages lie past the pool. Refused rows are
/// written +0; one row both take.
fn attend_refused(g: &mut Lcg) -> Job {
    let ig = IndexGeometry {
        hidden: 0,
        heads: 0,
        dim: 0,
        group: 4,
        budget: 3,
        rotary: 0,
        block_size: 8,
        layer: 0,
        layers: 1,
    };
    let att = AttentionSpec {
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,
        rotary_dim: 0,
        rope_theta: 1e7,
        softmax_scale: 0.125,
    };
    let width = 64;
    let total = 40;
    let keys = g.bf16s(total * width, 2.0);
    let values = g.bf16s(total * width, 1.0);
    let ls = 4usize;
    // (entry, count, list, pages the plan gives, last page's keys): entries 0 .. 3 of
    // `list` are written, the rest −1. Each refused list's plan is the pages its keys
    // would fill, so the list is refused for itself.
    let lists: [(usize, u32, [i32; 4], u32, u32); 13] = [
        (9, 0, [-1; 4], 1, 2),
        (9, 2, [2, 1, -1, -1], 2, 4),
        (5, 2, [0, 2, -1, -1], 2, 4),
        (9, 3, [0, 2, 2, -1], 3, 2),
        (25, 5, [0, 1, 2, 3], 5, 2),
        (38, 2, [5, 9, -1, -1], 2, 3),
        (21, 3, [1, 3, 5, -1], 4, 2),
        (13, 3, [0, 2, 3, -1], 3, 2),
        (13, 3, [0, 2, 3, -1], 3, 0),
        (13, 3, [0, 2, 3, -1], 3, 5),
        (25, 4, [0, 1, 2, 6], 4, 2),
        (5, 2, [0, 1, -1, -1], 2, 2),
        (5, 2, [0, 1, -1, -1], 2, 2),
    ];
    let rows = lists.len();
    let mut list = Vec::new();
    let mut indptr = vec![0u32];
    for (_, _, l, pages, _) in &lists {
        list.extend_from_slice(l);
        indptr.push(indptr.last().unwrap() + pages);
    }
    let q = g.bf16s(rows * 2 * 64, 1.0);
    let mut a = Arena::default();
    let view = KvView {
        key_off: 0,
        page_size: 4,
    };
    let kv = KvPool::new(&mut a, &ig, &view, &keys, &values, width);
    // Row 5's block 4 (positions 32 ..) unmapped, its group 9 there; row 11's block 0
    // mapped to the block just past the pool, row 12's to one whose pages are past
    // 32 bits.
    // Every other row shares the pool's table (table 0); rows 5, 11 and 12 have their own.
    let mut tables = kv.table.clone();
    let mut row_table = vec![0u32; rows];
    for (r, (j, b)) in [
        (5, (4, -1)),
        (11, (0, i32::try_from(kv.blocks).unwrap())),
        (12, (0, i32::MAX)),
    ] {
        let mut t = kv.table.clone();
        t[j] = b;
        row_table[r] = u32_of(tables.len() / t.len());
        tables.extend(t);
    }
    let at = SelectionAt {
        groups: a.put(&list),
        counts: a.put(&lists.map(|l| l.1)),
        positions: a.put(&lists.map(|l| u32_of(l.0))),
        status: a.put(&[0u32]),
        list_stride: ls,
    };
    let lcap = 13;
    // The pages written: rows 7 to 9 (groups 0 and 2, the open group 3 at 12 ..= 13),
    // row 10 (groups 0 to 2, the open group 6 at 24 ..= 25), row 11 (group 0, the open
    // group 1 at 4 ..= 5) from the block past the pool.
    let n = indptr[rows] as usize;
    let mut want = vec![0xeeee_eeeeu32; n];
    let page = |x: usize| u32_of(kv.row(&ig, x) / 4);
    for &lo in &indptr[7..10] {
        let lo = lo as usize;
        want[lo..lo + 3].copy_from_slice(&[page(0), page(8), page(12)]);
    }
    let lo = indptr[10] as usize;
    want[lo..lo + 4].copy_from_slice(&[page(0), page(4), page(8), page(24)]);
    let lo = indptr[11] as usize;
    let past = u32_of(kv.blocks * 16);
    want[lo..lo + 2].copy_from_slice(&[past / 4, (past + 4) / 4]);
    let indptr_at = a.put(&indptr);
    let indices_at = a.put(&vec![0xeeee_eeeeu32; n]);
    let pages = PagesAt {
        call: Call::ListPages(ListPagesParams {
            groups: at.groups,
            counts: at.counts,
            positions: at.positions,
            tables: a.put(&tables),
            indptr: indptr_at,
            indices: indices_at,
            rows: u32_of(rows),
            list_stride: u32_of(ls),
            table_stride: u32_of(kv.table.len()),
            group: 4,
            key_off: 0,
            page_size: 4,
            block_size: 8,
            layers: 1,
            status: at.status,
            row_table: a.put(&row_table),
        }),
        indptr: indptr_at,
        indices: indices_at,
        last: a.put(&lists.map(|l| l.4)),
        want,
    };
    let (attend_call, out_at, scores_at) =
        kv.attend_call(&mut a, &att, &view, &pages, &at, &q, rows, lcap, &ig);
    let sel: Vec<Vec<usize>> = (0..rows)
        .map(|r| {
            if r == 7 {
                selected_positions(&[0, 2], 4, 13)
            } else {
                Vec::new()
            }
        })
        .collect();
    let mut core = attended(&att, &keys, &values, &q, &sel);
    for (r, o) in core.chunks_exact_mut(2 * 64).enumerate() {
        if r != 7 {
            o.fill(0.0);
        }
    }
    let mut job = Job::new("attend, refused selections and pages", a);
    job.calls = vec![pages.call, attend_call];
    job.expect("pages", pages.indices, &pages.want);
    job.expect("attention", out_at, &bits(&core));
    job.scratch(scores_at, rows * 2 * lcap * 4);
    job.expect("status", at.status, &[STATUS_BAD_INDEX]);
    job
}

// ---- the DeltaNet's step around its recurrence ----

/// The DeltaNet step's widths: key heads of 128, value heads of `v_dim`; `proj_pad`
/// values end a projection row after its gates (5 leaves the rows off 16-byte words, 0
/// keeps them on them when the rest is a multiple of 8).
#[derive(Clone, Copy, Debug)]
pub struct DnShape {
    pub k_heads: usize,
    pub v_heads: usize,
    pub v_dim: usize,
    pub proj_pad: usize,
}

impl DnShape {
    fn key_dim(&self) -> usize {
        self.k_heads * 128
    }
    fn cd(&self) -> usize {
        2 * self.key_dim() + self.v_heads * self.v_dim
    }
    fn vdim(&self) -> usize {
        self.v_heads * self.v_dim
    }
    fn ab(&self) -> usize {
        2 * self.v_heads
    }
    /// The projection's row: the new rows (`cd`), `z` (`vdim`), the gates, and a few more.
    fn proj(&self) -> usize {
        self.cd() + self.vdim() + self.ab() + self.proj_pad
    }
}

/// Where a run's three history rows lie.
#[derive(Clone, Copy, Debug)]
pub enum DnHist {
    Zero,
    Live(u32),
    State(u32),
}

/// A run of the step: its history, its fold rows (tail rows) and its new rows' count.
#[derive(Clone, Debug)]
pub struct DnRun {
    pub hist: DnHist,
    pub fold: Vec<u32>,
    pub new: u32,
}

// The plan's copy buffers (`program::buf`).
const C_STATES: u32 = 0;
const C_LIVE: u32 = 1;
const C_TAIL: u32 = 2;
const C_CONV: u32 = 3;
const C_NEW: u32 = 4;
const C_ZERO: u32 = 5;
const A_TAIL: u32 = 0;
const A_STAGED: u32 = 1;
const A_NEW: u32 = 2;
const PAD: u32 = 7;
const BAD_INDEX: u32 = 4;
const DN_STATE_ROWS: usize = 12;
const DN_LIVE_ROWS: usize = 9;
const DN_TAIL_ROWS: usize = 16;
const DN_PAD_ROWS: usize = 64;

/// A copy item: its source `(buffer, row)` and destination `(buffer, row)`.
pub type CopyItem = ((u32, u32), (u32, u32));

/// A step's buffers and lists in one arena, laid out as the plan lays them out.
pub struct DnStep {
    pub shape: DnShape,
    pub arena: Arena,
    /// Rows of each conv buffer and each gate buffer (host copies), by buffer.
    conv_rows: Vec<Vec<Vec<f32>>>,
    ab_rows: Vec<Vec<Vec<f32>>>,
    /// The staging lists: (source, destination) items, and the window.
    pub conv_items: Vec<CopyItem>,
    pub ab_items: Vec<CopyItem>,
    pub window: Vec<u32>,
    /// Per run: its first staged position, its fold rows and new rows, and its first
    /// token row.
    pub runs: Vec<(u32, u32, u32, u32)>,
    pub conv_w: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// Addresses of the conv buffers and gate buffers (0 for none), and the projection.
    pub conv_at: [u64; 8],
    pub ab_at: [u64; 8],
    pub proj_at: u64,
    pub tokens: u32,
}

fn dn_rows_of(n: usize, width: usize, g: &mut Lcg, scale: f32) -> Vec<Vec<f32>> {
    (0..n).map(|_| g.bf16s(width, scale)).collect()
}

fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

impl DnStep {
    /// The step's buffers and staging lists for `runs`, the lists padded to `pad` more
    /// items and positions (a rung's inert padding). `bad`: a conv item whose source is
    /// set to a staged row.
    pub fn new(
        g: &mut Lcg,
        shape: DnShape,
        runs: &[DnRun],
        pad: usize,
        bad: Option<usize>,
    ) -> DnStep {
        let (cd, ab) = (shape.cd(), shape.ab());
        let tokens: u32 = runs.iter().map(|r| r.new).sum();
        let mut conv_items = Vec::new();
        let mut ab_items = Vec::new();
        let mut window = Vec::new();
        let mut spans = Vec::new();
        let (mut t, mut st, mut cv) = (0u32, 0u32, 0u32);
        for r in runs {
            let f = u32_of(r.fold.len());
            for j in 0..3 {
                let src = match r.hist {
                    DnHist::Zero => (C_ZERO, j),
                    DnHist::Live(s) => (C_LIVE, s * 3 + j),
                    DnHist::State(b) => (C_STATES, b * 3 + j),
                };
                conv_items.push((src, (C_CONV, cv + j)));
            }
            for (j, &ti) in r.fold.iter().enumerate() {
                let j = u32_of(j);
                conv_items.push(((C_TAIL, ti), (C_CONV, cv + 3 + j)));
                ab_items.push(((A_TAIL, ti), (A_STAGED, st + j)));
            }
            for j in 0..r.new {
                conv_items.push(((C_NEW, t + j), (C_CONV, cv + 3 + f + j)));
                ab_items.push(((A_NEW, t + j), (A_STAGED, st + f + j)));
            }
            window.extend((0..f + r.new).map(|j| cv + j));
            spans.push((st, f, r.new, t));
            t += r.new;
            st += f + r.new;
            cv += 3 + f + r.new;
        }
        if let Some(i) = bad {
            conv_items[i].0 = (C_CONV, 0);
        }
        let real_conv = conv_items.len();
        let real_ab = ab_items.len();
        for _ in 0..pad {
            let i = u32_of(conv_items.len());
            conv_items.push(((PAD, i), (PAD, i)));
            let i = u32_of(ab_items.len());
            ab_items.push(((PAD, i), (PAD, i)));
            window.push(0);
        }
        assert_eq!(real_ab, st as usize);
        let mut conv_rows = vec![Vec::new(); 8];
        conv_rows[C_STATES as usize] = dn_rows_of(DN_STATE_ROWS, cd, g, 4.0);
        conv_rows[C_LIVE as usize] = dn_rows_of(DN_LIVE_ROWS, cd, g, 4.0);
        conv_rows[C_TAIL as usize] = dn_rows_of(DN_TAIL_ROWS, cd, g, 4.0);
        conv_rows[C_CONV as usize] = vec![vec![f32::from_bits(0x7f80_1234); cd]; real_conv];
        conv_rows[C_ZERO as usize] = vec![vec![0.0; cd]; 3];
        conv_rows[PAD as usize] = vec![vec![0.0; cd]; DN_PAD_ROWS];
        let mut ab_rows = vec![Vec::new(); 8];
        ab_rows[A_TAIL as usize] = dn_rows_of(DN_TAIL_ROWS, ab, g, 3.0);
        ab_rows[A_STAGED as usize] = vec![vec![f32::from_bits(0x7f80_4321); ab]; real_ab];
        let proj: Vec<f32> = g.bf16s(tokens as usize * shape.proj(), 4.0);
        let conv_w = g.bf16s(cd * 4, 0.5);
        let a_log = g.bf16s(shape.v_heads, 1.0);
        let dt_bias = g.bf16s(shape.v_heads, 2.0);
        let mut a = Arena::default();
        let mut conv_at = [0u64; 8];
        let mut ab_at = [0u64; 8];
        for (b, rows) in conv_rows.iter().enumerate() {
            if !rows.is_empty() && b != C_NEW as usize {
                conv_at[b] = a.put(&flat(rows));
            }
        }
        for (b, rows) in ab_rows.iter().enumerate() {
            if !rows.is_empty() {
                ab_at[b] = a.put(&flat(rows));
            }
        }
        // The pad rows are one buffer at every width.
        ab_at[PAD as usize] = conv_at[PAD as usize];
        let proj_at = a.put(&bits(&proj));
        conv_at[C_NEW as usize] = proj_at;
        ab_at[A_NEW as usize] = proj_at + ((cd + shape.vdim()) * 2) as u64;
        // Host copies of the new rows, as f32 (the widened values).
        conv_rows[C_NEW as usize] = (0..tokens as usize)
            .map(|r| proj[r * shape.proj()..r * shape.proj() + cd].to_vec())
            .collect();
        ab_rows[A_NEW as usize] = (0..tokens as usize)
            .map(|r| {
                let at = r * shape.proj() + cd + shape.vdim();
                proj[at..at + ab].to_vec()
            })
            .collect();
        ab_rows[PAD as usize] = vec![vec![0.0; ab]; DN_PAD_ROWS * cd / ab];
        DnStep {
            shape,
            arena: a,
            conv_rows,
            ab_rows,
            conv_items,
            ab_items,
            window,
            runs: spans,
            conv_w,
            a_log,
            dt_bias,
            conv_at,
            ab_at,
            proj_at,
            tokens,
        }
    }

    /// Item `i`'s source row of `rows` (none: out of range or staged).
    fn source(
        rows: &[Vec<Vec<f32>>],
        items: &[CopyItem],
        staged: u32,
        i: usize,
    ) -> Option<Vec<f32>> {
        let ((b, r), _) = *items.get(i)?;
        if b == staged {
            return None;
        }
        rows.get(b as usize)?.get(r as usize).cloned()
    }

    fn group(
        &mut self,
        items: &[CopyItem],
        at: &[u64; 8],
        rows: [u64; 8],
        width: usize,
    ) -> CopyGroup {
        let col = |f: fn(&CopyItem) -> u32| items.iter().map(f).collect::<Vec<u32>>();
        let src_buf = self.arena.put(&col(|it| it.0.0));
        let src_row = self.arena.put(&col(|it| it.0.1));
        let dst_buf = self.arena.put(&col(|it| it.1.0));
        let dst_row = self.arena.put(&col(|it| it.1.1));
        CopyGroup {
            buf: *at,
            rows,
            src_buf,
            src_row,
            dst_buf,
            dst_row,
            width: u32_of(width),
            items: u32_of(items.len()),
        }
    }

    fn row_counts(rows: &[Vec<Vec<f32>>], new_rows: usize, new: u32) -> [u64; 8] {
        let mut r = [0u64; 8];
        for (b, v) in rows.iter().enumerate() {
            r[b] = v.len() as u64;
        }
        r[new as usize] = new_rows as u64;
        r
    }

    /// `eidola_qwen4_dn_in`'s launch over the step, writing its outputs into fresh arrays
    /// (filled with `fill`), and what it must leave: the model crate's per-position values
    /// and the staged rows.
    pub fn dn_in(&mut self, fill: f32) -> (DnInParams, Vec<(String, u64, Vec<u8>)>) {
        let s = self.shape;
        let (cd, kd, vh) = (s.cd(), s.key_dim(), s.v_heads);
        let positions = self.window.len();
        let status = self.arena.put(&[0u32]);
        let window = self.arena.put(&self.window.clone());
        let conv_w = self.arena.put(&self.conv_w.clone());
        let exp_a_log: Vec<f32> = self.a_log.iter().map(|&x| exp32(x)).collect();
        let exp_at = self.arena.put(&exp_a_log);
        let dt_at = self.arena.put(&self.dt_bias.clone());
        let q_at = self.arena.put(&vec![fill; positions * kd]);
        let k_at = self.arena.put(&vec![fill; positions * kd]);
        let v_at = self.arena.put(&vec![fill; positions * s.vdim()]);
        let beta_at = self.arena.put(&vec![fill; positions * vh]);
        let alpha_at = self.arena.put(&vec![fill; positions * vh]);
        let conv_items = self.conv_items.clone();
        let ab_items = self.ab_items.clone();
        let mut conv_counts = Self::row_counts(&self.conv_rows, self.tokens as usize, C_NEW);
        conv_counts[PAD as usize] = DN_PAD_ROWS as u64;
        let ab_counts = Self::row_counts(&self.ab_rows, self.tokens as usize, A_NEW);
        let (conv_at, ab_at) = (self.conv_at, self.ab_at);
        let conv = self.group(&conv_items, &conv_at, conv_counts, cd);
        let abg = self.group(&ab_items, &ab_at, ab_counts, s.ab());
        let p = DnInParams {
            prep: eidola_engine_cuda::deltanet::DnPrepParams {
                conv_in: 0,
                window,
                ab: 0,
                conv_w,
                exp_a_log: exp_at,
                dt_bias: dt_at,
                q: q_at,
                k: k_at,
                v: v_at,
                beta: beta_at,
                alpha: alpha_at,
                positions: u32_of(positions),
                k_heads: u32_of(s.k_heads),
                v_heads: u32_of(vh),
                k_dim: 128,
                v_dim: u32_of(s.v_dim),
                reserved: 0,
            },
            conv: DnRows {
                g: conv,
                half: C_NEW,
                stride: u32_of(s.proj()),
                staged: C_CONV,
                reserved: 0,
            },
            ab: DnRows {
                g: abg,
                half: A_NEW,
                stride: u32_of(s.proj()),
                staged: A_STAGED,
                reserved: 0,
            },
            status,
        };
        // The model crate's values at every position, padding included.
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        let (mut beta, mut alpha) = (Vec::new(), Vec::new());
        let mut bad = false;
        let zero_cd = vec![0.0f32; cd];
        for pos in 0..positions {
            let taps: Vec<Vec<f32>> = (0..4)
                .map(|j| {
                    let i = (self.window[pos] + j) as usize;
                    Self::source(&self.conv_rows, &self.conv_items, C_CONV, i).unwrap_or_else(
                        || {
                            bad = true;
                            zero_cd.clone()
                        },
                    )
                })
                .collect();
            let mut hist: Vec<f32> = taps[..3].iter().flatten().copied().collect();
            let mut c = vec![0.0f32; cd];
            conv_step(&mut hist, &taps[3], &self.conv_w, &mut c);
            for h in 0..s.k_heads {
                let mut qh = c[h * 128..(h + 1) * 128].to_vec();
                l2_normalise(&mut qh);
                scale_query(&mut qh);
                q.extend(qh);
            }
            for h in 0..s.k_heads {
                let mut kh = c[kd + h * 128..kd + (h + 1) * 128].to_vec();
                l2_normalise(&mut kh);
                k.extend(kh);
            }
            v.extend_from_slice(&c[2 * kd..]);
            let gate =
                Self::source(&self.ab_rows, &self.ab_items, A_STAGED, pos).expect("a gate row");
            for h in 0..vh {
                let (b, a) = gates(gate[h], gate[vh + h], self.a_log[h], self.dt_bias[h]);
                beta.push(b);
                alpha.push(a);
            }
        }
        let le32 = |x: &[f32]| le_bytes(x);
        let mut want = vec![
            ("queries".to_string(), q_at, le32(&q)),
            ("keys".to_string(), k_at, le32(&k)),
            ("values".to_string(), v_at, le32(&v)),
            ("beta".to_string(), beta_at, le32(&beta)),
            ("alpha".to_string(), alpha_at, le32(&alpha)),
            (
                "status".to_string(),
                status,
                le_bytes(&[
                    if bad || self.conv_items.iter().any(|it| it.0.0 == C_CONV) {
                        BAD_INDEX
                    } else {
                        0
                    },
                ]),
            ),
        ];
        // The staged rows: each item's source, or (a staged source) what the row held.
        let mut conv_staged = Vec::new();
        for (i, it) in self.conv_items.iter().enumerate() {
            if it.1.0 != C_CONV {
                continue;
            }
            assert_eq!(it.1.1 as usize, i);
            conv_staged.extend(
                Self::source(&self.conv_rows, &self.conv_items, C_CONV, i)
                    .unwrap_or_else(|| self.conv_rows[C_CONV as usize][i].clone()),
            );
        }
        let ab_staged: Vec<f32> = (0..self.ab_rows[A_STAGED as usize].len())
            .flat_map(|i| Self::source(&self.ab_rows, &self.ab_items, A_STAGED, i).unwrap())
            .collect();
        want.push((
            "staged convolution rows".into(),
            self.conv_at[C_CONV as usize],
            le32(&conv_staged),
        ));
        want.push((
            "staged gate rows".into(),
            self.ab_at[A_STAGED as usize],
            le32(&ab_staged),
        ));
        (p, want)
    }
}

/// Runs of every kind: a live state's run of more than four positions with fold rows, a
/// prefix hit resumed from a stored state with fold rows and new rows, a fresh sequence,
/// a fold alone, and a run of no positions (its history staged alone).
pub fn dn_runs() -> Vec<DnRun> {
    vec![
        DnRun {
            hist: DnHist::Live(1),
            fold: vec![5, 6],
            new: 5,
        },
        DnRun {
            hist: DnHist::State(2),
            fold: vec![9, 10, 11],
            new: 4,
        },
        DnRun {
            hist: DnHist::Zero,
            fold: vec![],
            new: 6,
        },
        DnRun {
            hist: DnHist::State(0),
            fold: vec![1, 2],
            new: 0,
        },
        DnRun {
            hist: DnHist::Live(2),
            fold: vec![],
            new: 0,
        },
        DnRun {
            hist: DnHist::Live(0),
            fold: vec![14],
            new: 1,
        },
    ]
}

/// `eidola_qwen4_dn_in` over `runs` against the model crate.
pub fn dn_in(g: &mut Lcg, shape: DnShape, runs: &[DnRun], pad: usize, bad: Option<usize>) -> Job {
    let mut step = DnStep::new(g, shape, runs, pad, bad);
    let (p, want) = step.dn_in(f32::from_bits(0x7fc0_0bad));
    let mut job = Job::new(
        format!(
            "DeltaNet step in, {shape:?}, {} positions, {pad} padding{}",
            step.window.len(),
            if bad.is_some() {
                ", a staged source"
            } else {
                ""
            }
        ),
        step.arena,
    );
    job.calls.push(Call::DnIn(p));
    for (what, at, bytes) in want {
        job.outputs.push(Output {
            what,
            at: usize::try_from(at - BASE).unwrap(),
            want: bytes,
        });
    }
    job
}

/// `eidola_qwen4_dn_out`: the copies (staged rows onto tail, live and state rows, a row
/// onto itself) and the gated norm of output rows from scattered rows of `o`, against
/// the copies and `gated_norm_with`. `bad`: an output row past `o`'s rows.
pub fn dn_out(g: &mut Lcg, shape: DnShape, rows: usize, bad: bool) -> Job {
    let (cd, ab, vd, vh) = (shape.cd(), shape.ab(), shape.v_dim, shape.v_heads);
    let width = shape.vdim();
    let staged = 10usize;
    let conv_rows: Vec<Vec<Vec<f32>>> = vec![
        dn_rows_of(DN_STATE_ROWS, cd, g, 4.0),
        dn_rows_of(DN_LIVE_ROWS, cd, g, 4.0),
        dn_rows_of(DN_TAIL_ROWS, cd, g, 4.0),
        dn_rows_of(staged, cd, g, 4.0),
    ];
    let ab_rows: Vec<Vec<Vec<f32>>> = vec![
        dn_rows_of(DN_TAIL_ROWS, ab, g, 3.0),
        dn_rows_of(staged, ab, g, 3.0),
    ];
    let conv_items: Vec<CopyItem> = vec![
        ((C_CONV, 4), (C_TAIL, 3)),
        ((C_CONV, 5), (C_TAIL, 4)),
        ((C_CONV, 0), (C_LIVE, 6)),
        ((C_CONV, 1), (C_LIVE, 7)),
        ((C_CONV, 2), (C_LIVE, 8)),
        ((C_CONV, 7), (C_STATES, 9)),
        ((C_TAIL, 2), (C_TAIL, 2)),
    ];
    let ab_items: Vec<CopyItem> = vec![((A_STAGED, 3), (A_TAIL, 3)), ((A_STAGED, 6), (A_TAIL, 4))];
    let o: Vec<f32> = g.bf16s(staged * width, 3.0);
    let o_rows: Vec<u32> = (0..rows).map(|r| u32_of((r * 3 + 2) % staged)).collect();
    let zs = shape.proj();
    let z = g.bf16s(rows * zs, 4.0);
    let weight: Vec<f32> = (0..vd).map(|_| 1.0 + g.bf16(0.5)).collect();
    let mut a = Arena::default();
    let mut conv_at = [0u64; 8];
    for (b, r) in conv_rows.iter().enumerate() {
        conv_at[b] = a.put(&flat(r));
    }
    let mut ab_at = [0u64; 8];
    ab_at[A_TAIL as usize] = a.put(&flat(&ab_rows[0]));
    ab_at[A_STAGED as usize] = a.put(&flat(&ab_rows[1]));
    let o_at = a.put(&o);
    let mut o_rows_put = o_rows.clone();
    if bad {
        o_rows_put[rows / 2] = u32_of(staged);
    }
    let o_rows_at = a.put(&o_rows_put);
    let z_at = a.put(&bits(&z));
    let w_at = a.put(&weight);
    let out_at = a.put(&vec![0x7777u16; rows * width]);
    let status = a.put(&[0u32]);
    let mut put_group = |items: &[CopyItem], at: [u64; 8], counts: [u64; 8], w: usize| {
        let col = |f: fn(&CopyItem) -> u32| items.iter().map(f).collect::<Vec<u32>>();
        CopyGroup {
            buf: at,
            rows: counts,
            src_buf: a.put(&col(|it| it.0.0)),
            src_row: a.put(&col(|it| it.0.1)),
            dst_buf: a.put(&col(|it| it.1.0)),
            dst_row: a.put(&col(|it| it.1.1)),
            width: u32_of(w),
            items: u32_of(items.len()),
        }
    };
    let counts = |rows: &[Vec<Vec<f32>>]| {
        let mut c = [0u64; 8];
        for (b, r) in rows.iter().enumerate() {
            c[b] = r.len() as u64;
        }
        c
    };
    let mut copy = eidola_engine_cuda::qwen::abi::CopyParams {
        status,
        groups: 2,
        ..Default::default()
    };
    copy.group[0] = put_group(&conv_items, conv_at, counts(&conv_rows), cd);
    copy.group[1] = put_group(&ab_items, ab_at, counts(&ab_rows), ab);
    let p = DnOutParams {
        copy,
        norm: DnNormParams {
            o: o_at,
            z: z_at,
            weight: w_at,
            out: out_at,
            rows: u32_of(rows),
            v_heads: u32_of(vh),
            v_dim: u32_of(vd),
            z_stride: u32_of(zs),
            eps: EPS,
            reserved: 0,
        },
        o_rows: o_rows_at,
        o_count: staged as u64,
    };
    let mut job = Job::new(
        format!(
            "DeltaNet step out, {shape:?}, {rows} rows{}",
            if bad { ", an output row past o" } else { "" }
        ),
        a,
    );
    job.calls.push(Call::DnOut(p));
    // The copies.
    let mut conv_after = conv_rows.clone();
    for &((sb, sr), (db, dr)) in &conv_items {
        conv_after[db as usize][dr as usize] = conv_rows[sb as usize][sr as usize].clone();
    }
    for b in [C_STATES, C_LIVE, C_TAIL] {
        job.expect(
            format!("conv buffer {b}"),
            conv_at[b as usize],
            &flat(&conv_after[b as usize]),
        );
    }
    let mut ab_after = ab_rows[0].clone();
    for &((_, sr), (_, dr)) in &ab_items {
        ab_after[dr as usize] = ab_rows[1][sr as usize].clone();
    }
    job.expect("gate tail", ab_at[A_TAIL as usize], &flat(&ab_after));
    // The norm, a row from its position's row of `o` (a bad row's left as it was).
    let mut want = vec![0.0f32; rows * width];
    let mut out_bits = vec![0x7777u16; rows * width];
    for r in 0..rows {
        if bad && r == rows / 2 {
            continue;
        }
        let from = o_rows[r] as usize;
        for h in 0..vh {
            let at = r * width + h * vd;
            gated_norm_with(
                &o[from * width + h * vd..from * width + (h + 1) * vd],
                &z[r * zs + h * vd..r * zs + (h + 1) * vd],
                &weight,
                EPS,
                sigmoid32,
                &mut want[at..at + vd],
            );
        }
        out_bits[r * width..(r + 1) * width]
            .copy_from_slice(&bits(&want[r * width..(r + 1) * width]));
    }
    job.expect("out", out_at, &out_bits);
    job.expect("status", status, &[if bad { BAD_INDEX } else { 0 }]);
    job
}

/// Every case of the DeltaNet's step around its recurrence.
pub fn dn_step(g: &mut Lcg) -> Vec<Job> {
    let small = DnShape {
        k_heads: 2,
        v_heads: 4,
        v_dim: 16,
        proj_pad: 5,
    };
    let odd = DnShape {
        k_heads: 1,
        v_heads: 3,
        v_dim: 100,
        proj_pad: 5,
    };
    let model = DnShape {
        k_heads: 16,
        v_heads: 32,
        v_dim: 128,
        proj_pad: 5,
    };
    // The vector forms' 16-byte paths: rows on whole words.
    let model_words = DnShape {
        proj_pad: 0,
        ..model
    };
    // Six key heads and twelve value heads: a short last block in each vector form.
    let six = DnShape {
        k_heads: 6,
        v_heads: 12,
        v_dim: 16,
        proj_pad: 0,
    };
    let runs = dn_runs();
    vec![
        dn_in(g, small, &runs, 0, None),
        dn_in(g, small, &runs, 5, None),
        dn_in(g, odd, &runs, 2, None),
        dn_in(g, model, &runs[..2], 1, None),
        dn_in(g, model_words, &runs[..2], 0, None),
        dn_in(g, six, &runs, 0, None),
        dn_in(g, small, &runs, 0, Some(7)),
        dn_out(g, small, 5, false),
        dn_out(g, odd, 3, false),
        dn_out(g, model, 2, false),
        dn_out(g, model_words, 3, false),
        dn_out(g, six, 4, false),
        dn_out(g, small, 4, true),
    ]
}

/// A sequence record's words (`QwDnSeq`).
fn seq_words(s: &DnSeq) -> Vec<u32> {
    let mut w = Vec::new();
    let wide = |x: u64, w: &mut Vec<u32>| {
        w.push(u32::try_from(x & 0xffff_ffff).unwrap());
        w.push(u32::try_from(x >> 32).unwrap());
    };
    wide(s.src, &mut w);
    wide(s.live, &mut w);
    for &d in &s.write_dst {
        wide(d, &mut w);
    }
    w.extend([s.first, s.count, s.out_from, s.live_after]);
    w.extend(s.write_after);
    w.extend([s.writes, s.reserved]);
    w
}

/// A whole step around the recurrence: `eidola_qwen4_dn_in`, the fast recurrence, then
/// `eidola_qwen4_dn_out`, whose copies rewrite the live rows and tail rows the same step
/// read (each run's history after it onto its live rows, its new rows onto tail rows
/// among those it folded), and whose norm reads the recurrence's output. No expected
/// bytes: the device test holds the device's run to the host's.
pub fn dn_chain(g: &mut Lcg) -> Job {
    let shape = DnShape {
        k_heads: 2,
        v_heads: 4,
        v_dim: 128,
        proj_pad: 0,
    };
    let runs = vec![
        DnRun {
            hist: DnHist::Live(1),
            fold: vec![5, 6],
            new: 5,
        },
        DnRun {
            hist: DnHist::State(2),
            fold: vec![10, 11],
            new: 4,
        },
        DnRun {
            hist: DnHist::Live(0),
            fold: vec![],
            new: 6,
        },
    ];
    let tails: [&[u32]; 3] = [&[5, 6, 7, 8, 9], &[10, 11, 12, 13], &[0, 1, 2, 3, 4, 14]];
    let mut step = DnStep::new(g, shape, &runs, 0, None);
    let (inp, _) = step.dn_in(f32::from_bits(0x7fc0_0bad));
    let (cd, width) = (shape.cd(), shape.vdim());
    let positions = step.window.len();
    let mut seqs = Vec::new();
    let (mut conv_items, mut ab_items, mut o_rows) = (Vec::new(), Vec::new(), Vec::new());
    let mut cv = 0u32;
    for (r, &(st, f, n, _)) in step.runs.clone().iter().enumerate() {
        seqs.extend(seq_words(&DnSeq {
            first: st,
            count: f + n,
            out_from: f,
            live_after: f + n + 1,
            ..DnSeq::default()
        }));
        if let DnHist::Live(slot) = runs[r].hist {
            for j in 0..3 {
                conv_items.push(((C_CONV, cv + f + n + j), (C_LIVE, slot * 3 + j)));
            }
        }
        for j in 0..n {
            let ti = tails[r][j as usize];
            conv_items.push(((C_CONV, cv + 3 + f + j), (C_TAIL, ti)));
            ab_items.push(((A_STAGED, st + f + j), (A_TAIL, ti)));
            o_rows.push(st + f + j);
        }
        cv += 3 + f + n;
    }
    let seqs_at = step.arena.put(&seqs);
    let o_at = step
        .arena
        .put(&vec![f32::from_bits(0x7fc0_0bad); positions * width]);
    let rec = DnRecParams {
        seqs: seqs_at,
        q: inp.prep.q,
        k: inp.prep.k,
        v: inp.prep.v,
        beta: inp.prep.beta,
        alpha: inp.prep.alpha,
        out: o_at,
        state_offset: 0,
        seq_count: u32_of(runs.len()),
        k_heads: inp.prep.k_heads,
        v_heads: inp.prep.v_heads,
        k_dim: 128,
        v_dim: inp.prep.v_dim,
        reserved: 0,
    };
    let rows = o_rows.len();
    let o_rows_at = step.arena.put(&o_rows);
    let weight: Vec<f32> = (0..shape.v_dim).map(|_| 1.0 + g.bf16(0.5)).collect();
    let w_at = step.arena.put(&weight);
    let out_at = step.arena.put(&vec![0x7777u16; rows * width]);
    let mut conv_at = step.conv_at;
    conv_at[C_NEW as usize] = 0;
    let mut conv_counts = DnStep::row_counts(&step.conv_rows, 0, C_NEW);
    conv_counts[PAD as usize] = DN_PAD_ROWS as u64;
    let mut ab_at = step.ab_at;
    ab_at[A_NEW as usize] = 0;
    let ab_counts = DnStep::row_counts(&step.ab_rows, 0, A_NEW);
    let mut copy = eidola_engine_cuda::qwen::abi::CopyParams {
        status: inp.status,
        groups: 2,
        ..Default::default()
    };
    copy.group[0] = step.group(&conv_items, &conv_at, conv_counts, cd);
    copy.group[1] = step.group(&ab_items, &ab_at, ab_counts, shape.ab());
    let out = DnOutParams {
        copy,
        norm: DnNormParams {
            o: o_at,
            z: step.proj_at + (cd * 2) as u64,
            weight: w_at,
            out: out_at,
            rows: u32_of(rows),
            v_heads: inp.prep.v_heads,
            v_dim: inp.prep.v_dim,
            z_stride: u32_of(shape.proj()),
            eps: EPS,
            reserved: 0,
        },
        o_rows: o_rows_at,
        o_count: positions as u64,
    };
    let mut job = Job::new(
        format!("DeltaNet step, {positions} positions, read and rewritten"),
        step.arena,
    );
    job.calls
        .extend([Call::DnIn(inp), Call::DnRec(rec), Call::DnOut(out)]);
    job
}

/// Raw and group keys at independent, permuted blocks, including rows that do
/// not close groups, inactive rows, invalid tables and non-finite values.
pub fn index_compress_retained(dim: usize, group: usize, rows: usize) -> Job {
    let mut a = Arena::default();
    let mut g = Lcg(0x1c04);
    let block_size = group * 2;
    let layers = 3;
    let x_len = rows * layers * (block_size + 2) * dim;
    let mut values = bits(&g.bf16s(x_len, 2.0));
    for (i, v) in values.iter_mut().enumerate() {
        match i % 257 {
            0 => *v = 0x8000,
            1 => *v = 0x0001,
            2 => *v = 0x7f80,
            3 => *v = 0x7fc1,
            _ => {}
        }
    }
    let x = a.put(&values);
    let raw = a.put(&vec![0u16; rows * (dim + 3)]);
    let tables: Vec<i32> = (0..rows)
        .map(|r| {
            if r % 17 == 0 {
                -1
            } else {
                i32::try_from(rows - 1 - r).unwrap()
            }
        })
        .collect();
    let positions: Vec<u32> = (0..rows)
        .map(|r| {
            if r % 13 == 0 {
                u32::MAX
            } else if r % 5 == 0 {
                0
            } else {
                u32_of(group - 1)
            }
        })
        .collect();
    let rotary = dim / 2 * 2;
    let p = IndexKeyParams {
        raw,
        x,
        tables: a.put(&tables),
        positions: a.put(&positions),
        norm: a.put(&norm_weight(&mut g, dim)),
        rope_cos: a.put(&g.bf16s(block_size * rotary.max(1), 1.0)),
        rope_sin: a.put(&g.bf16s(block_size * rotary.max(1), 1.0)),
        status: a.put(&[0u32]),
        rows: u32_of(rows),
        dim: u32_of(dim),
        raw_stride: u32_of(dim + 3),
        table_stride: 1,
        layer: 1,
        layers: u32_of(layers),
        block_size: u32_of(block_size),
        group: u32_of(group),
        rotary: u32_of(rotary),
        eps: EPS,
        row_table: a.put(&(0..rows).map(u32_of).collect::<Vec<_>>()),
    };
    let mut job = Job::new(
        format!("index compression dim {dim} group {group} rows {rows}"),
        a,
    );
    job.calls.push(Call::IndexCompress(p));
    job.expect("raw and compressed keys", x, &values);
    job.expect("status", p.status, &[0u32]);
    job
}

/// Selected page lists with malformed rows, missing mappings and overflow pages.
pub fn list_pages_retained(rows: usize, groups: usize, page_size: usize) -> Job {
    let mut a = Arena::default();
    let key_off = usize::from(page_size == 1);
    let end = 8 * (groups - 1) + 3;
    let blocks = (end + key_off + 1).div_ceil(256);
    let mut lists = Vec::new();
    let mut counts = Vec::new();
    for r in 0..rows {
        let mut list: Vec<i32> = (0..groups).map(|g| i32::try_from(2 * g).unwrap()).collect();
        if r % 11 == 2 {
            list[0] = -1;
        }
        if r % 11 == 3 && groups > 1 {
            list[groups - 1] = list[groups - 2];
        }
        lists.extend(list);
        counts.push(u32_of(match r % 11 {
            0 => 0,
            1 => groups + 1,
            _ => groups,
        }));
    }
    let pages = groups * 4 / page_size;
    let groups_at = a.put(&lists);
    let counts_at = a.put(&counts);
    let positions = a.put(&vec![u32_of(end); rows]);
    let tables = a.put(
        &(0..3 * blocks)
            .map(|b| match b / blocks {
                0 => i32::try_from(blocks - b - 1).unwrap(),
                1 => -1,
                _ => i32::MAX,
            })
            .collect::<Vec<_>>(),
    );
    let row_table = a.put(
        &(0..rows)
            .map(|r| {
                if r % 17 == 0 {
                    1u32
                } else if r % 19 == 0 {
                    2
                } else {
                    0
                }
            })
            .collect::<Vec<_>>(),
    );
    let indptr = a.put(&(0..=rows).map(|r| u32_of(r * pages)).collect::<Vec<_>>());
    let initial = vec![0x55555555u32; rows * pages];
    let indices = a.put(&initial);
    let status = a.put(&[0u32]);
    let mut job = Job::new(format!("pages {rows} x {groups}, page {page_size}"), a);
    job.calls.push(Call::ListPages(ListPagesParams {
        groups: groups_at,
        counts: counts_at,
        positions,
        tables,
        indptr,
        indices,
        rows: u32_of(rows),
        list_stride: u32_of(groups),
        table_stride: u32_of(blocks),
        group: 4,
        key_off: u32_of(key_off),
        page_size: u32_of(page_size),
        block_size: 256,
        layers: 10,
        status,
        row_table,
    }));
    job.expect("indices", indices, &initial);
    job.expect("status", status, &[0u32]);
    job
}
