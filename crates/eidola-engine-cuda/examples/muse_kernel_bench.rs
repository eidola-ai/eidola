//! Muse Glimmer 1.5's kernels timed at its shapes on one GPU, one JSON line a measurement:
//!
//!     muse_kernel_bench <kernel dir> [--quick]
//!
//! - `fp4`: the MLP's two NVFP4 products (`cutlass_nvfp4_gemm`) at 1 to 8,192 rows in
//!   every tile; `bf16`: the attention's, head's and drafter's products over weights
//!   widened to BF16. `t_ops` is 10^12 multiply-adds a second.
//! - `quant`, `norm`, `join`, `heads`, `gate`, `cap`, `top`, `conv`, `scores`, `path`: the small kernels.
//! - `attention`: FA2 at head dimension 128: a prefill chunk past the sliding window, and
//!   one row of each of many sequences.
//! - `mix`: FA2 over a step's decoding rows and its prefill chunks, in one launch and in
//!   two, by how many rows decode: where two take less time.
//! - `step`: the above put together for a prefill step of 2,048 rows.
//!
//! Each time is the median of several runs, and a run repeats the kernel for a set time: a
//! fixed count is too short a run of the small kernels, whose times it scatters by a fifth.
//! The small kernels are timed on both sides of every row count where one changes its form.
//!
//! Operands are small random values: no time here depends on them.

// Counts here are small constants.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::any::Any;
use std::time::{Duration, Instant};

use eidola_engine_cuda::cutlass::gemm::{Gemm, GemmArgs, GemmKind};
use eidola_engine_cuda::cutlass::nvfp4::{self, Nvfp4, Nvfp4Args, Nvfp4Tile, scale_bytes};
use eidola_engine_cuda::fa2::d128::{self, Fa2D128, HEAD_DIM, MAX_TILE, SPLIT_KEYS};
use eidola_engine_cuda::fa2::d256::{Fa2Args, own_passes, pass_words};
use eidola_engine_cuda::fa2::plan::{AttnLayer, AttnRequest, HostPlan, Partials, Reduction};
use eidola_engine_cuda::memory::DeviceMemory;
use eidola_engine_cuda::muse::abi::*;
use eidola_engine_cuda::muse::kernels::{Launch, MuseOps, NORMS_APART, NORMS_FEW};
use eidola_engine_cuda::profile::QwenProfile;
use eidola_engine_cuda::qwen::abi::NormParams;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen::kernels::QwenKernels;
use eidola_engine_cuda::{KernelDir, KernelModule};

const HIDDEN: u32 = 6656;
const INNER: u32 = 19_968;
const VOCAB: u32 = 202_048;
const HEADS: u32 = 32;
const KV_HEADS: u32 = 2;
const LAYERS: f64 = 52.0;
const PAGE: u32 = 16;
/// Rows of a prefill step.
const PREFILL: u32 = 2048;
/// The row counts the products are timed at.
const ROWS: [u32; 6] = [1, 16, 64, 256, 2048, 8192];
/// The row counts the small kernels are timed at.
const SMALL_ROWS: [u32; 12] = [
    1,
    16,
    64,
    128,
    NORMS_FEW,
    NORMS_FEW + 1,
    256,
    512,
    1024,
    NORMS_APART,
    NORMS_APART + 1,
    PREFILL,
];

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

/// The device, and the buffers made on it.
struct Bench {
    dev: CudaDevice,
    ops: MuseOps,
    dir: KernelDir,
    /// The least a run takes, and the runs the median is of.
    run: Duration,
    runs: usize,
    held: Vec<Box<dyn Any>>,
}

impl Bench {
    fn zeros(&mut self, bytes: usize) -> u64 {
        let (at, keep) = self.dev.alloc(bytes).unwrap_or_else(|e| fail(e));
        // SAFETY: the allocation just made.
        unsafe { self.dev.zero(at, bytes) }.unwrap_or_else(|e| fail(e));
        self.held.push(keep);
        at
    }

    fn put<T: Copy>(&mut self, v: &[T]) -> u64 {
        let at = self.zeros(std::mem::size_of_val(v));
        // SAFETY: plain values of this length, into the allocation just made.
        unsafe {
            let bytes = std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v));
            self.dev.upload(at, bytes)
        }
        .unwrap_or_else(|e| fail(e));
        at
    }

    /// Random BF16 values of magnitude 2^-8 to 2.
    fn bf16(&mut self, n: usize) -> u64 {
        // A block of values repeated: a large operand's making costs no time.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let block: Vec<u16> = (0..1 << 16)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let r = (s >> 48) as u16;
                (r & 0x8000) | (0x3b80 + (r & 0x3ff))
            })
            .collect();
        let all: Vec<u16> = block.into_iter().cycle().take(n).collect();
        self.put(&all)
    }

    /// Seconds of one `f`: the median of the runs, the stream drained around each.
    fn time(&self, mut f: impl FnMut(&Bench)) -> f64 {
        let drain = || self.dev.synchronize().unwrap_or_else(|e| fail(e));
        let mut run = |n: u32| {
            let began = Instant::now();
            for _ in 0..n {
                f(self);
            }
            drain();
            began.elapsed()
        };
        drain();
        run(1);
        let mut n = 1;
        loop {
            let took = run(n);
            if took >= self.run {
                break;
            }
            n = more(n, took, self.run);
        }
        let mut each: Vec<f64> = (0..self.runs)
            .map(|_| run(n).as_secs_f64() / f64::from(n))
            .collect();
        each.sort_by(f64::total_cmp);
        each[each.len() / 2]
    }

    fn launch(&self, l: &Launch) {
        // SAFETY: every bench sizes its operands for the counts it gives.
        unsafe { self.ops.launch(self.dev.gpu(), l) }.unwrap_or_else(|e| fail(e));
    }

    fn module(&self, name: &str) -> KernelModule {
        KernelModule::load(self.dev.gpu(), &self.dir, name).unwrap_or_else(|e| fail(e))
    }

    fn clear(&mut self) {
        self.dev.synchronize().unwrap_or_else(|e| fail(e));
        self.held.clear();
    }
}

/// Launches for a run of `least`, from `n` that took `took`: a tenth over, so that the next
/// run is seldom short, and no more than a hundred times as many, since a few launches say
/// little.
fn more(n: u32, took: Duration, least: Duration) -> u32 {
    let n = u128::from(n);
    let wanted = n * least.as_nanos() * 11 / (10 * took.as_nanos().max(1));
    u32::try_from(wanted.clamp(n + 1, n * 100)).unwrap_or(u32::MAX)
}

fn us(t: f64) -> f64 {
    t * 1e6
}

fn small(name: &str, rows: u32, t: f64, bytes: f64) -> f64 {
    println!(
        "{{\"bench\":\"{name}\",\"rows\":{rows},\"us\":{:.1},\"gb_per_s\":{:.0}}}",
        us(t),
        bytes / t / 1e9
    );
    t
}

/// The MLP's products; the seconds of both at a prefill step's rows, in the best tile.
fn fp4(b: &mut Bench) -> f64 {
    let g = Nvfp4::from_module(&b.module(nvfp4::IMAGE)).unwrap_or_else(|e| fail(e));
    let most = ROWS[ROWS.len() - 1];
    let mut step = 0.0;
    for (name, n, k) in [("gate_up", 2 * INNER, HIDDEN), ("down", HIDDEN, INNER)] {
        let x = b.bf16((most * k / 4) as usize);
        let w = b.bf16(n as usize * k as usize / 4);
        // Scales of one: 0x38 in E4M3.
        let x_scales = b.put(&vec![0x38u8; scale_bytes(most, k)]);
        let w_scales = b.put(&vec![0x38u8; scale_bytes(n, k)]);
        let out = b.zeros(most as usize * n as usize * 2);
        for m in ROWS {
            let mut best = f64::INFINITY;
            for tile in Nvfp4Tile::ALL {
                let a = Nvfp4Args {
                    m,
                    n,
                    k,
                    x,
                    x_scales,
                    w,
                    w_scales,
                    out,
                    alpha: 1e-6,
                };
                let t = b.time(|b| {
                    // SAFETY: the operands above, of these shapes.
                    unsafe { g.launch(b.dev.gpu(), tile, &a) }.unwrap_or_else(|e| fail(e))
                });
                best = best.min(t);
                let ops = f64::from(m) * f64::from(n) * f64::from(k);
                println!(
                    "{{\"bench\":\"fp4\",\"weight\":\"{name}\",\"tile\":\"{tile:?}\",\"rows\":{m},\
                     \"us\":{:.1},\"t_ops\":{:.0}}}",
                    us(t),
                    ops / t / 1e12
                );
            }
            if m == PREFILL {
                step += best;
            }
        }
        b.clear();
    }
    step
}

/// The products over widened weights; the seconds of a layer's attention projections at a
/// prefill step's rows.
fn bf16(b: &mut Bench) -> f64 {
    let g = |kind: GemmKind, b: &Bench| {
        Gemm::from_module(kind, &b.module(kind.kernel().0)).unwrap_or_else(|e| fail(e))
    };
    let (wide, swap) = (g(GemmKind::Bf16Out, b), g(GemmKind::Bf16Swap, b));
    let qkvg = (2 * HEADS + 2 * KV_HEADS) * HEAD_DIM;
    let mut step = 0.0;
    for (name, n, k, most) in [
        ("qkvg", qkvg, HIDDEN, 8192u32),
        ("o_proj", HIDDEN, HEADS * HEAD_DIM, 8192),
        ("head", VOCAB, HIDDEN, 2048),
    ] {
        let x = b.bf16(most as usize * k as usize);
        let w = b.bf16(n as usize * k as usize);
        let d = b.zeros(most as usize * n as usize * 2);
        for m in ROWS.into_iter().filter(|m| *m <= most) {
            for (form, g, kind) in [
                ("wide", &wide, GemmKind::Bf16Out),
                ("swap", &swap, GemmKind::Bf16Swap),
            ] {
                let a = GemmArgs {
                    m,
                    n,
                    k,
                    a: x,
                    b: w,
                    d,
                    sfa: 0,
                    sfb: 0,
                    alpha: 1e-3,
                };
                // The swapped tile holds 16 rows: past a few tiles it is never chosen.
                if kind.check(&a).is_err() || (form == "swap" && m > 64) {
                    continue;
                }
                let t = b.time(|b| {
                    // SAFETY: the operands above, of these shapes.
                    unsafe { g.launch(b.dev.gpu(), &a) }.unwrap_or_else(|e| fail(e))
                });
                let ops = f64::from(m) * f64::from(n) * f64::from(k);
                println!(
                    "{{\"bench\":\"bf16\",\"weight\":\"{name}\",\"form\":\"{form}\",\"rows\":{m},\
                     \"us\":{:.1},\"t_ops\":{:.0}}}",
                    us(t),
                    ops / t / 1e12
                );
                if m == PREFILL && name != "head" {
                    step += t;
                }
            }
        }
        b.clear();
    }
    step
}

/// The small kernels; a layer's share of a prefill step.
fn kernels(b: &mut Bench) -> f64 {
    let mut step = 0.0;
    for rows in SMALL_ROWS {
        let r = rows as usize;
        let prefill = rows == PREFILL;
        for (name, k, gated) in [("mlp_norm", HIDDEN, false), ("swiglu", INNER, true)] {
            let p = QuantParams {
                x: b.bf16(r * k as usize),
                gate: if gated { b.bf16(r * k as usize) } else { 0 },
                codes: b.zeros(r * k as usize / 2),
                scales: b.zeros(scale_bytes(rows, k)),
                gain: 32.0,
                back: 1.0 / 32.0,
                rows,
                k,
                x_stride: k,
                reserved: 0,
            };
            let bytes = f64::from(rows) * f64::from(k) * (2.5 + if gated { 2.0 } else { 0.0 });
            let t = b.time(|b| b.launch(&Launch::Quant(&p)));
            small(&format!("quant {name}"), rows, t, bytes);
            // The MLP's own input is quantised by the join before it.
            if prefill && gated {
                step += t;
            }
        }
        let (h, y) = (b.bf16(r * HIDDEN as usize), b.bf16(r * HIDDEN as usize));
        let weight = b.put(&vec![1.0f32; HIDDEN as usize]);
        let out = b.zeros(r * HIDDEN as usize * 2);
        for (name, add) in [("norm", 0), ("norm and add", y)] {
            let p = NormParams {
                x: h,
                add,
                weight,
                out,
                rows,
                units: 1,
                n: HIDDEN,
                x_stride: HIDDEN,
                add_stride: HIDDEN,
                out_stride: HIDDEN,
                eps: 1e-5,
                ..NormParams::default()
            };
            let bytes = f64::from(rows * HIDDEN) * if add == 0 { 4.0 } else { 8.0 };
            let t = b.time(|b| {
                // SAFETY: the operands above, of these shapes.
                unsafe { b.dev.norm(&p) }.unwrap_or_else(|e| fail(e))
            });
            small(name, rows, t, bytes);
        }
        for quantised in [false, true] {
            let join = NormsParams {
                x: y,
                x_weight: weight,
                h,
                h_weight: weight,
                out: if quantised { 0 } else { out },
                codes: if quantised { out } else { 0 },
                scales: b.zeros(scale_bytes(rows, HIDDEN)),
                x_eps: 1e-5,
                h_eps: 1e-5,
                gain: 32.0,
                back: 1.0 / 32.0,
                rows,
                n: HIDDEN,
            };
            let t = b.time(|b| b.launch(&Launch::Norms(&join)));
            let (name, bytes) = if quantised {
                ("join and quant", 6.5)
            } else {
                ("join", 8.0)
            };
            small(name, rows, t, f64::from(rows * HIDDEN) * bytes);
            if prefill {
                step += t;
            }
        }
        let table = b.bf16(64 * 4096);
        let positions = b.put(&(0..rows).collect::<Vec<u32>>());
        for (name, heads, scale) in [("heads q", HEADS, 3.87), ("heads k", KV_HEADS, 0.0)] {
            let width = heads * HEAD_DIM;
            let p = HeadsParams {
                x: b.bf16(r * width as usize),
                out: b.zeros(r * width as usize * 2),
                weight: 0,
                cos: table,
                sin: table,
                positions,
                rows,
                heads,
                x_stride: width,
                out_stride: width,
                eps: 1e-5,
                scale,
            };
            let t = b.time(|b| b.launch(&Launch::Heads(&p)));
            small(name, rows, t, f64::from(rows * width) * 4.0);
            if prefill {
                step += t;
            }
        }
        let width = HEADS * HEAD_DIM;
        let p = GateParams {
            a: b.bf16(r * width as usize),
            g: b.bf16(r * width as usize),
            out: b.zeros(r * width as usize * 2),
            rows,
            width,
            a_stride: width,
            g_stride: width,
            out_stride: width,
            silu: 0,
        };
        let t = b.time(|b| b.launch(&Launch::Gate(&p)));
        small("gate", rows, t, f64::from(rows * width) * 6.0);
        if prefill {
            step += t;
        }
        b.clear();
    }
    // The head's and the drafter's, at 256 sequences of 15 drafts.
    for sequences in [1u32, 64, 256] {
        let rows = 15 * sequences;
        let r = rows as usize;
        let logits = b.bf16(r * VOCAB as usize);
        let cap = CapParams {
            logits,
            multiplier: 0.196_116_13,
            cap: 20.0,
            rows: sequences,
            n: VOCAB,
            stride: VOCAB,
            reserved: 0,
        };
        let t = b.time(|b| b.launch(&Launch::Cap(&cap)));
        small(
            "cap",
            sequences,
            t,
            f64::from(sequences) * f64::from(VOCAB) * 4.0,
        );
        let (ids, values) = (b.zeros(r * 64), b.zeros(r * 32));
        let top = TopParams {
            logits,
            ids,
            values,
            rows,
            n: VOCAB,
            stride: VOCAB,
            reserved: 0,
        };
        let t = b.time(|b| b.launch(&Launch::Top(&top)));
        small("top", rows, t, f64::from(rows) * f64::from(VOCAB) * 2.0);
        let scores = b.zeros(r * 1024);
        let p = ScoresParams {
            ids,
            values,
            anchors: b.zeros(sequences as usize * 4),
            z: b.bf16(r * 256),
            predecessor: b.bf16(VOCAB as usize * 256),
            successor: b.bf16(VOCAB as usize * 256),
            scores,
            rows,
            block: 15,
            rank: 256,
            reserved: 0,
        };
        let t = b.time(|b| b.launch(&Launch::Scores(&p)));
        small("scores", rows, t, f64::from(rows) * 1024.0);
        let seq = PathSeq {
            seed: 1,
            first: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
        };
        let p = PathParams {
            ids,
            scores,
            seqs: b.put(&vec![seq; sequences as usize]),
            drafts: b.zeros(r * 4),
            sequences,
            block: 15,
        };
        let t = b.time(|b| b.launch(&Launch::Path(&p)));
        small("path", sequences, t, f64::from(rows) * 1024.0);
        let (rows, groups) = (16 * sequences, HIDDEN / 16);
        let r = rows as usize;
        let p = ConvParams {
            x: b.bf16(r * HIDDEN as usize),
            coefficients: b.bf16(r * 4 * groups as usize),
            base: b.put(&vec![0.5f32; 4 * HIDDEN as usize]),
            out: b.zeros(r * HIDDEN as usize * 2),
            rows,
            width: HIDDEN,
            taps: 2,
            groups,
            side: 0,
            block: 16,
        };
        let t = b.time(|b| b.launch(&Launch::Conv(&p)));
        small("conv", rows, t, f64::from(rows * HIDDEN) * 6.0);
        b.clear();
    }
    step
}

/// Attention; the seconds of a sliding and of a global layer over a prefill step's rows.
fn attention(b: &mut Bench) -> (f64, f64) {
    let fa2 = Fa2D128::from_module(&b.module(d128::IMAGE)).unwrap_or_else(|e| fail(e));
    let width = (HEADS * HEAD_DIM) as usize;
    let plane = PAGE * KV_HEADS * HEAD_DIM;
    let pages = 32_768u32;
    let pool = b.bf16(pages as usize * 2 * plane as usize);
    let sink = b.put(&[f32::NEG_INFINITY; HEADS as usize]);
    let partial_rows = 32_768u32;
    let partials = Partials {
        v: b.zeros(partial_rows as usize * width * 2),
        s: b.zeros((partial_rows * HEADS) as usize * 4),
        rows: partial_rows,
        heads: HEADS,
    };
    let (q, o) = (
        b.bf16(PREFILL as usize * width),
        b.zeros(PREFILL as usize * width * 2),
    );
    let (mut sliding, mut global) = (0.0, 0.0);
    // (what, sequences, rows of each, keys before them)
    for (what, sequences, rows, before) in [
        ("prefill", 1u32, 2048u32, 0u32),
        ("prefill", 1, 2048, 4096),
        ("prefill", 1, 512, 8192),
        ("decode", 1, 1, 4095),
        ("decode", 64, 1, 4095),
        ("decode", 128, 1, 4095),
        ("decode", 256, 1, 4095),
        ("verify", 64, 16, 4095),
        ("verify", 128, 16, 4095),
    ] {
        for (window, split) in [
            (Some(2048u32), None),
            (Some(2048), Some(512u32)),
            (Some(2048), Some(256)),
            (None, None),
        ] {
            let reduction = match (window, split) {
                (Some(window), Some(keys)) => Reduction::WindowSplit { window, keys },
                (Some(_), None) => Reduction::Anchored { origin: 0 },
                (None, _) => Reduction::Split,
            };
            let first = window.map_or(0, |w| (before + 1).saturating_sub(w));
            let (start, end) = (reduction.kv_start(first, PAGE), before + rows);
            let each = end.div_ceil(PAGE);
            let requests: Vec<AttnRequest> = (0..sequences)
                .map(|s| AttnRequest {
                    q_start: s * rows,
                    qo_len: rows,
                    pages: (start / PAGE..each)
                        .map(|p| (s * each + p) % pages)
                        .collect(),
                    kv_start: start,
                    kv_len: end - start,
                })
                .collect();
            let plan = HostPlan::new(
                &requests,
                HEADS / KV_HEADS,
                PAGE,
                reduction,
                partial_rows,
                MAX_TILE,
                split.unwrap_or(SPLIT_KEYS),
            )
            .unwrap_or_else(|e| fail(e));
            let layer = AttnLayer {
                k_base: pool,
                v_base: pool + 2 * u64::from(plane),
                k_page_stride: 2 * plane,
                v_page_stride: 2 * plane,
                num_kv_heads: KV_HEADS,
                page_size: PAGE,
                window_left: window.map_or(-1, |w| w as i32 - 1),
                sink,
            };
            let mut passes = Vec::new();
            for (i, pass) in own_passes(&plan)
                .unwrap_or_else(|e| fail(e))
                .iter()
                .enumerate()
            {
                let words =
                    |base| pass_words(&plan, i, &pass.caps, base).unwrap_or_else(|e| fail(e));
                let at = b.put(&words(0).0);
                passes.push(Fa2Args {
                    view: words(at).1,
                    layer,
                    num_qo_heads: HEADS,
                    q,
                    o,
                    partials,
                    scale: (HEAD_DIM as f32).powf(-0.5),
                });
            }
            let t = b.time(|b| {
                for a in &passes {
                    // SAFETY: the plan's pages lie in the pool, its rows in `q` and `o`.
                    unsafe { fa2.run(b.dev.gpu(), a) }.unwrap_or_else(|e| fail(e));
                }
            });
            println!(
                "{{\"bench\":\"attention\",\"what\":\"{what}\",\"sequences\":{sequences},\"rows\":{rows},\
                 \"keys\":{end},\"window\":{},\"split\":{},\"passes\":{},\"us\":{:.1}}}",
                window.unwrap_or(0),
                split.unwrap_or(0),
                passes.len(),
                us(t)
            );
            if (what, rows, before) == ("prefill", PREFILL, 4096) {
                match (window, split) {
                    (Some(_), None) => sliding = t,
                    (None, _) => global = t,
                    _ => {}
                }
            }
        }
    }
    // A step of `PREFILL` rows: `decode` requests of `each` rows, and prefill chunks of at
    // most 512, all with about 6,000 keys before them.
    for (decode, each) in [
        (16u32, 1u32),
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (192, 1),
        (256, 1),
        (32, 4),
        (64, 4),
        (128, 4),
    ] {
        for window in [Some(2048u32), None] {
            let reduction = match window {
                Some(_) => Reduction::Anchored { origin: 0 },
                None => Reduction::Split,
            };
            let mut requests = Vec::new();
            let mut row = 0;
            while row < PREFILL {
                let i = requests.len() as u32;
                let rows = if i < decode {
                    each
                } else {
                    512.min(PREFILL - row)
                };
                let from = 5_900 + 7 * i % 200;
                let first = window.map_or(0, |w| (from + 1).saturating_sub(w));
                let (start, end) = (reduction.kv_start(first, PAGE), from + rows);
                requests.push(AttnRequest {
                    q_start: row,
                    qo_len: rows,
                    pages: (start / PAGE..end.div_ceil(PAGE))
                        .map(|p| (i * 400 + p) % pages)
                        .collect(),
                    kv_start: start,
                    kv_len: end - start,
                });
                row += rows;
            }
            let layer = AttnLayer {
                k_base: pool,
                v_base: pool + 2 * u64::from(plane),
                k_page_stride: 2 * plane,
                v_page_stride: 2 * plane,
                num_kv_heads: KV_HEADS,
                page_size: PAGE,
                window_left: window.map_or(-1, |w| w as i32 - 1),
                sink,
            };
            let mut took = Vec::new();
            for cut in [0, decode as usize] {
                let mut passes = Vec::new();
                let (lead, rest) = requests.split_at(cut);
                for launch in [lead, rest].into_iter().filter(|l| !l.is_empty()) {
                    // A plan counts rows from its own first one.
                    let first = launch[0].q_start;
                    let own: Vec<AttnRequest> = (launch.iter().cloned())
                        .map(|r| AttnRequest {
                            q_start: r.q_start - first,
                            ..r
                        })
                        .collect();
                    let plan = HostPlan::new(
                        &own,
                        HEADS / KV_HEADS,
                        PAGE,
                        reduction,
                        partial_rows,
                        MAX_TILE,
                        SPLIT_KEYS,
                    )
                    .unwrap_or_else(|e| fail(e));
                    let own = own_passes(&plan).unwrap_or_else(|e| fail(e));
                    for (i, pass) in own.iter().enumerate() {
                        let words = |base| {
                            pass_words(&plan, i, &pass.caps, base).unwrap_or_else(|e| fail(e))
                        };
                        let at = b.put(&words(0).0);
                        let offset = u64::from(first) * width as u64 * 2;
                        passes.push(Fa2Args {
                            view: words(at).1,
                            layer,
                            num_qo_heads: HEADS,
                            q: q + offset,
                            o: o + offset,
                            partials,
                            scale: (HEAD_DIM as f32).powf(-0.5),
                        });
                    }
                }
                took.push(us(b.time(|b| {
                    for a in &passes {
                        // SAFETY: the plan's pages lie in the pool, its rows in `q` and `o`.
                        unsafe { fa2.run(b.dev.gpu(), a) }.unwrap_or_else(|e| fail(e));
                    }
                })));
            }
            println!(
                "{{\"bench\":\"mix\",\"decode\":{decode},\"each\":{each},\"rows\":{PREFILL},\"window\":{},\
                 \"one_us\":{:.1},\"two_us\":{:.1}}}",
                window.unwrap_or(0),
                took[0],
                took[1]
            );
        }
    }
    b.clear();
    (sliding, global)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(dir) = args.get(1) else {
        fail("usage: muse_kernel_bench <kernel dir> [--quick]")
    };
    let dir = KernelDir::new(dir);
    let dev = CudaDevice::open(0, &dir, QwenProfile::Exact).unwrap_or_else(|e| fail(e));
    let ops = MuseOps::load(dev.gpu(), &dir).unwrap_or_else(|e| fail(e));
    let quick = args.iter().any(|a| a == "--quick");
    let mut b = Bench {
        dev,
        ops,
        dir,
        run: Duration::from_millis(if quick { 2 } else { 20 }),
        runs: if quick { 1 } else { 5 },
        held: Vec::new(),
    };
    let fp4 = fp4(&mut b);
    let bf16 = bf16(&mut b);
    let small = kernels(&mut b);
    let (sliding, global) = attention(&mut b);
    // 39 of the 52 layers slide.
    let step = LAYERS * (fp4 + bf16 + small + 0.75 * sliding + 0.25 * global);
    println!(
        "{{\"bench\":\"step\",\"rows\":{PREFILL},\"ms\":{:.2},\"fp4_ms\":{:.2},\"bf16_ms\":{:.2},\
         \"small_ms\":{:.2},\"attention_ms\":{:.2}}}",
        step * 1e3,
        LAYERS * fp4 * 1e3,
        LAYERS * bf16 * 1e3,
        LAYERS * small * 1e3,
        LAYERS * (0.75 * sliding + 0.25 * global) * 1e3
    );
}
