//! Qwen4 kernel timings on a GPU (dev-only), one JSON line each, for the kernels Qwen4
//! shares with Qwen3.8 at Qwen4's released shapes:
//!
//!     qwen4_kernel_bench <kernel dir> [--quick]
//!
//! - `copy`: device-to-device bandwidth (the streaming roofline every estimate assumes);
//! - `dn_rec`: one DeltaNet layer's recurrence (16 key heads, 32 value heads of 128) in
//!   both forms (`general`, `short`): 1 to 256 rows of one position, 1 and 64 rows with a
//!   fold of 0 to 9 positions before 4 outputs, one row prefilling 256 and 2,048
//!   positions, and 64 rows each prefilling 1,760; every row reads and writes positions
//!   of its own;
//! - `fa2`: one attention layer's FA2 decode launch (and its merge) at the released heads
//!   (16 query, 2 KV, 256 wide): 1 to 256 rows of one query (`decode`) and of four
//!   (`drafted`: a host token and three drafts), pages of 256 positions, each row at
//!   1,024, 2,051 and 8,192 keys; and 1 to 256 rows of one query over a selection's
//!   list view (`list`: pages of four positions, every other block's), at 1,024 and
//!   2,052 keys (the budget's 512 groups and an open one). Each split at
//!   `fa2_d256::SPLIT_KEYS` (Qwen3.8's), 256 keys, `fa2_d256::LIST_SPLIT_KEYS` (Qwen4's
//!   lists) and one 64-key tile;
//! - `cipher`: the idle cipher over the DeltaNet part of one state image (30 layers of a
//!   32 × 128 × 128 f32 state and three 8,192-wide f32 conv rows);
//! - `host`: that image to and from page-locked host memory;
//! - `launch_chain`: 600 small launches, each after the one before on one stream, queued
//!   directly and replayed from a captured graph: the cost a launch adds to a step of many
//!   small kernels. Once with a kernel Qwen4 shares with Qwen3.8 (one 128-wide row
//!   widened to f32), launched plainly (`"pdl":false`), and once with a Qwen4 kernel of
//!   the same size (128 gate parameters widened), launched as Qwen4 launches every
//!   kernel, with programmatic dependent launch (`"pdl":true`).
//!
//! Wall time of launches queued back to back, the stream drained before and after. The
//! device is opened from the crate's root modules (`GpuMemory`, `DeltaNetKernels`,
//! `Fa2D256`), and for the launch chain as the Qwen3.8 exact profile's device.

use std::any::Any;
use std::time::Instant;

use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::secret::KvKey;
use eidola_engine_cuda::deltanet::{
    DeltaNetKernels, DnRecParams, DnSeq, KEY_DIM, OPS_IMAGE, REC_IMAGE,
};
use eidola_engine_cuda::device::Gpu;
use eidola_engine_cuda::fa2_d256::{
    self, Fa2Args, Fa2D256, HEAD_DIM, LIST_SPLIT_KEYS, MAX_TILE, PARTIAL_BYTES_PER_HEAD,
    SPLIT_KEYS, pass_words,
};
use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::mimo::attention::{
    AttnLayer, AttnRequest, HostPlan, Partials, PassCaps, Reduction,
};
use eidola_engine_cuda::profile::QwenProfile;
use eidola_engine_cuda::qwen::abi::WidenParams;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen::kernels::QwenKernels;
use eidola_engine_cuda::qwen4::abi::DnWidenParams;
use eidola_engine_cuda::qwen4::device::Qwen4Kernels;
use eidola_engine_cuda::{KernelDir, KernelModule};

/// Key heads, value heads and their width in a DeltaNet layer.
const DN_HEADS: (u32, u32) = (16, 32);
/// DeltaNet layers in the target.
const DN_LAYERS: usize = 30;
/// The DeltaNet's conv channels: queries and keys of every key head, values of every
/// value head.
const CONV_DIM: usize = (2 * DN_HEADS.0 * KEY_DIM + DN_HEADS.1 * KEY_DIM) as usize;
/// Query and KV heads of an attention layer.
const ATTN_HEADS: (u32, u32) = (16, 2);

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

fn alloc(d: &GpuMemory, bytes: usize, keep: &mut Vec<Box<dyn Any>>) -> u64 {
    let (a, k) = d.alloc(bytes).unwrap_or_else(|e| fail(e));
    keep.push(k);
    a
}

fn fill(d: &GpuMemory, addr: u64, bytes: usize, seed: u64) {
    let mut s = seed;
    let v: Vec<u8> = (0..bytes)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Small BF16 magnitudes.
            u8::try_from((s >> 56) & 0x3e).unwrap_or(0)
        })
        .collect();
    // SAFETY: an allocation of at least `bytes`.
    unsafe { d.upload(addr, &v) }.unwrap_or_else(|e| fail(e));
}

/// Mean seconds of `iters` runs of `f`, the stream drained around them.
fn time(d: &GpuMemory, iters: u32, mut f: impl FnMut()) -> f64 {
    f();
    d.synchronize().unwrap_or_else(|e| fail(e));
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    d.synchronize().unwrap_or_else(|e| fail(e));
    t.elapsed().as_secs_f64() / f64::from(iters)
}

/// A count as the kernels' 32-bit word.
fn w32(x: usize) -> u32 {
    u32::try_from(x).unwrap_or_else(|_| fail("a count past 32 bits"))
}

/// Bytes of a host slice of plain values.
fn bytes_of<T: Copy>(v: &[T]) -> Vec<u8> {
    // SAFETY: plain values' bytes may be read.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        .to_vec()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .unwrap_or_else(|| fail("usage: qwen4_kernel_bench <kernel dir> [--quick]"));
    let quick = args.iter().any(|a| a == "--quick");
    let dir = KernelDir::new(dir);
    launch_chain(&dir, if quick { 3 } else { 20 });
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let ops = KernelModule::load(&gpu, &dir, OPS_IMAGE).unwrap_or_else(|e| fail(e));
    let rec = KernelModule::load(&gpu, &dir, REC_IMAGE).unwrap_or_else(|e| fail(e));
    let dn = DeltaNetKernels::bind(&ops, &rec).unwrap_or_else(|e| fail(e));
    let attn = Fa2D256::from_module(
        KernelModule::load(&gpu, &dir, fa2_d256::IMAGE).unwrap_or_else(|e| fail(e)),
    )
    .unwrap_or_else(|e| fail(e));
    let mem = GpuMemory::new(gpu, &dir).unwrap_or_else(|e| fail(e));
    let mut keep = Vec::new();
    let it = if quick { 3 } else { 20 };

    let gb = 1usize << 30;
    let (a, b) = (alloc(&mem, gb, &mut keep), alloc(&mem, gb, &mut keep));
    // SAFETY: two 1 GiB allocations.
    let s = time(&mem, it, || {
        unsafe { mem.copy(b, a, gb) }.unwrap_or_else(|e| fail(e))
    });
    println!(
        "{{\"bench\":\"copy\",\"gb_per_s\":{:.1}}}",
        2.0 * gb as f64 / s / 1e9
    );

    dn_rec(&mem, &dn, it, &mut keep);
    fa2_decode(&mem, &attn, it, &mut keep);

    let image =
        DN_LAYERS * (DN_HEADS.1 * KEY_DIM * KEY_DIM) as usize * 4 + DN_LAYERS * 3 * CONV_DIM * 4;
    let img = alloc(&mem, image, &mut keep);
    let key = KvKey::from_bytes([7; 32]);
    let nonce = KvNonce::from_words([1, 2, 3]);
    let words = w32(image / 4);
    // SAFETY: the image's words.
    let s = time(&mem, it, || {
        unsafe { mem.cipher(img, words, 0, &key, &nonce) }.unwrap_or_else(|e| fail(e))
    });
    println!(
        "{{\"bench\":\"cipher\",\"image_bytes\":{image},\"ms\":{:.3}}}",
        s * 1e3
    );
    let (host, _h) = mem.alloc_host(image).unwrap_or_else(|e| fail(e));
    // SAFETY: the page-locked host image and the device image, the stream drained after.
    let d2h = time(&mem, it, || {
        unsafe { mem.copy_to_host(host, img, image) }.unwrap_or_else(|e| fail(e))
    });
    let h2d = time(&mem, it, || {
        unsafe { mem.copy_from_host(img, host, image) }.unwrap_or_else(|e| fail(e))
    });
    println!(
        "{{\"bench\":\"host\",\"image_bytes\":{image},\"d2h_gb_per_s\":{:.1},\"h2d_gb_per_s\":{:.1}}}",
        image as f64 / d2h / 1e9,
        image as f64 / h2d / 1e9
    );
}

/// One DeltaNet layer's recurrence at the released width, in both forms.
fn dn_rec(mem: &GpuMemory, dn: &DeltaNetKernels, it: u32, keep: &mut Vec<Box<dyn Any>>) {
    let (kh, vh) = DN_HEADS;
    let (kd, vd) = (KEY_DIM, KEY_DIM);
    let state = (vh * kd * vd) as usize * 4;
    let max_pos = 64 * 1760usize;
    let q = alloc(mem, max_pos * (kh * kd) as usize * 4, keep);
    let kk = alloc(mem, max_pos * (kh * kd) as usize * 4, keep);
    let v = alloc(mem, max_pos * (vh * vd) as usize * 4, keep);
    let beta = alloc(mem, max_pos * vh as usize * 4, keep);
    let alpha = alloc(mem, max_pos * vh as usize * 4, keep);
    let o = alloc(mem, max_pos * (vh * vd) as usize * 4, keep);
    let al: Vec<u8> = (0..max_pos * vh as usize)
        .flat_map(|_| 0.99f32.to_le_bytes())
        .collect();
    // SAFETY: the decay array.
    unsafe { mem.upload(alpha, &al) }.unwrap_or_else(|e| fail(e));
    let states = alloc(mem, 256 * state, keep);
    // (rows, fold, outputs); each row reads and writes positions of its own.
    for (rows, fold, outs) in [
        (1u32, 0u32, 1u32),
        (8, 0, 1),
        (64, 0, 1),
        (128, 0, 1),
        (256, 0, 1),
        (1, 0, 4),
        (1, 9, 4),
        (64, 3, 4),
        (64, 9, 4),
        (1, 0, 256),
        (1, 0, 2048),
        (64, 0, 1760),
    ] {
        let seqs: Vec<DnSeq> = (0..rows)
            .map(|r| DnSeq {
                src: states + u64::from(r) * state as u64,
                live: states + u64::from(r) * state as u64,
                first: r * (fold + outs),
                count: fold + outs,
                out_from: fold,
                live_after: fold + 1,
                ..DnSeq::default()
            })
            .collect();
        let sb = alloc(mem, seqs.len() * std::mem::size_of::<DnSeq>(), keep);
        // SAFETY: the descriptor array.
        unsafe { mem.upload(sb, &bytes_of(&seqs)) }.unwrap_or_else(|e| fail(e));
        let p = DnRecParams {
            seqs: sb,
            q,
            k: kk,
            v,
            beta,
            alpha,
            out: o,
            state_offset: 0,
            seq_count: rows,
            k_heads: kh,
            v_heads: vh,
            k_dim: kd,
            v_dim: vd,
            reserved: 0,
        };
        for short in [false, true] {
            // SAFETY: every position and state the descriptors name is allocated.
            let s = time(mem, if outs > 100 { 2 } else { it }, || {
                if short {
                    unsafe { dn.rec_short(mem.gpu(), &p) }
                } else {
                    unsafe { dn.rec(mem.gpu(), &p) }
                }
                .unwrap_or_else(|e| fail(e))
            });
            let form = if short { "short" } else { "general" };
            println!(
                "{{\"bench\":\"dn_rec\",\"form\":\"{form}\",\"rows\":{rows},\"fold\":{fold},\"outputs\":{outs},\"us_per_layer\":{:.1},\"us_per_token_step\":{:.3},\"us_per_token\":{:.4},\"state_tb_per_s\":{:.2}}}",
                s * 1e6,
                s * 1e6 / f64::from(fold + outs),
                s * 1e6 / f64::from((fold + outs) * rows),
                2.0 * f64::from(rows) * state as f64 / s / 1e12
            );
        }
    }
}

/// One FA2 decode launch of an attention layer as a rung makes it (`PassCaps` for its
/// rows, a fixed grid walking the work list, the merge), over KV pages of zeros: the
/// kernels' time does not depend on the values.
/// The smallest split the FA2 cases time: one 64-key tile.
const MIN_SPLIT: u32 = 64;

fn fa2_decode(mem: &GpuMemory, attn: &Fa2D256, it: u32, keep: &mut Vec<Box<dyn Any>>) {
    let (hq, hk) = ATTN_HEADS;
    let bs = 256u32;
    let w = u64::from(hk * HEAD_DIM);
    let block_bytes = u64::from(bs) * w * 2 * 2;
    let max_rows = 256u32;
    let max_queries = 4u32;
    let max_ctx = 8192u32;
    let blocks = max_rows * max_ctx.div_ceil(bs);
    let us = |x: u64| usize::try_from(x).unwrap_or_else(|e| fail(e));
    let pool = alloc(mem, us(u64::from(blocks) * block_bytes), keep);
    let qrows = (max_rows * max_queries) as usize;
    let q = alloc(mem, qrows * hq as usize * HEAD_DIM as usize * 2, keep);
    fill(mem, q, qrows * hq as usize * HEAD_DIM as usize * 2, 7);
    let o = alloc(mem, qrows * hq as usize * HEAD_DIM as usize * 2, keep);
    let sink = alloc(mem, hq as usize * 4, keep);
    let inf: Vec<u8> = (0..hq)
        .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
        .collect();
    // SAFETY: `hq` f32 of the allocation just made.
    unsafe { mem.upload(sink, &inf) }.unwrap_or_else(|e| fail(e));
    let most_partials = max_rows * max_queries * max_ctx.div_ceil(MIN_SPLIT);
    let part_v = alloc(
        mem,
        most_partials as usize * hq as usize * HEAD_DIM as usize * 2,
        keep,
    );
    let part_s = alloc(mem, most_partials as usize * hq as usize * 4, keep);
    debug_assert_eq!(PARTIAL_BYTES_PER_HEAD, HEAD_DIM as usize * 2 + 4);
    let words = alloc(mem, 16 << 20, keep);
    let layer = AttnLayer {
        k_base: pool,
        v_base: pool + u64::from(bs) * w * 2,
        k_page_stride: w32(us(u64::from(bs) * w * 2)),
        v_page_stride: w32(us(u64::from(bs) * w * 2)),
        num_kv_heads: hk,
        page_size: bs,
        window_left: -1,
        sink,
    };
    // The list view: pages of four positions, a page `p` the K plane rows `4p ..`, its V
    // rows a plane later; a row's pages walk the K planes of its own blocks.
    let list_ps = 4u32;
    let list_layer = AttnLayer {
        k_page_stride: list_ps * hk * HEAD_DIM,
        v_page_stride: list_ps * hk * HEAD_DIM,
        page_size: list_ps,
        ..layer
    };
    let per_block = bs / list_ps;
    let list_page = |r: u32, k: u32| {
        let block = r * max_ctx.div_ceil(bs) + k / per_block;
        block * 2 * per_block + k % per_block
    };
    let forms: [(&str, u32, &[u32]); 3] = [
        ("decode", 1, &[1024, 2051, 8192]),
        ("drafted", max_queries, &[1024, 2051, 8192]),
        ("list", 1, &[1024, 2052]),
    ];
    for (form, queries, ctxs) in forms {
        let (ps, layer) = if form == "list" {
            (list_ps, list_layer)
        } else {
            (bs, layer)
        };
        for split in [SPLIT_KEYS, 256, LIST_SPLIT_KEYS, MIN_SPLIT] {
            for rows in [1u32, 8, 32, 64, 128, 256] {
                for &ctx in ctxs {
                    let pages = ctx.div_ceil(ps);
                    let requests: Vec<AttnRequest> = (0..rows)
                        .map(|r| AttnRequest {
                            q_start: r * queries,
                            qo_len: queries,
                            pages: if form == "list" {
                                (0..pages).map(|k| list_page(r, k)).collect()
                            } else {
                                (r * pages..(r + 1) * pages).collect()
                            },
                            kv_start: 0,
                            kv_len: ctx,
                        })
                        .collect();
                    let caps = PassCaps::with_split_keys(
                        Reduction::Split,
                        rows,
                        queries,
                        hq / hk,
                        ps,
                        pages,
                        ctx,
                        MAX_TILE,
                        split,
                    )
                    .unwrap_or_else(|e| fail(e));
                    let plan = HostPlan::with_split_keys(
                        &requests,
                        hq / hk,
                        ps,
                        Reduction::Split,
                        most_partials,
                        MAX_TILE,
                        split,
                    )
                    .unwrap_or_else(|e| fail(e));
                    let (table, view) =
                        pass_words(&plan, 0, &caps, words).unwrap_or_else(|e| fail(e));
                    // SAFETY: the table fits the 16 MiB just made.
                    unsafe { mem.upload(words, &bytes_of(&table)) }.unwrap_or_else(|e| fail(e));
                    let a = Fa2Args {
                        view,
                        layer,
                        num_qo_heads: hq,
                        q,
                        o,
                        partials: Partials {
                            v: part_v,
                            s: part_s,
                            rows: most_partials,
                            heads: hq,
                        },
                        scale: 1.0 / 16.0,
                    };
                    // SAFETY: the plan's pages lie in the pool; the buffers hold its rows.
                    let t = time(mem, it, || {
                        unsafe { attn.run(mem.gpu(), &a) }.unwrap_or_else(|e| fail(e))
                    });
                    println!(
                        "{{\"bench\":\"fa2\",\"form\":\"{form}\",\"rows\":{rows},\"keys\":{ctx},\"split_keys\":{split},\"us\":{:.1}}}",
                        t * 1e6
                    );
                }
            }
        }
    }
}

/// Launches in the chain: about a step's small kernels.
const CHAIN: usize = 600;

/// The launch chain, queued directly and from a captured graph.
fn launch_chain(dir: &KernelDir, it: u32) {
    let dev = CudaDevice::open(0, dir, QwenProfile::Exact).unwrap_or_else(|e| fail(e));
    let (x, _kx) = dev.alloc(128 * 2).unwrap_or_else(|e| fail(e));
    let (out, _ko) = dev.alloc(128 * 4).unwrap_or_else(|e| fail(e));
    let p = WidenParams {
        x,
        out,
        rows: 1,
        width: 128,
        x_stride: 128,
        out_stride: 128,
    };
    let mut chain = || -> eidola_engine_cuda::Result<()> {
        for _ in 0..CHAIN {
            // SAFETY: one row of 128 BF16 values in, 128 f32 out.
            unsafe { dev.widen(&p)? };
        }
        Ok(())
    };
    let run = |f: &mut dyn FnMut()| {
        f();
        dev.synchronize().unwrap_or_else(|e| fail(e));
        let t = Instant::now();
        for _ in 0..it {
            f();
        }
        dev.synchronize().unwrap_or_else(|e| fail(e));
        t.elapsed().as_secs_f64() / f64::from(it)
    };
    let eager = run(&mut || chain().unwrap_or_else(|e| fail(e)));
    let graph = dev.capture(&mut chain).unwrap_or_else(|e| fail(e));
    let replay = run(&mut || dev.replay(graph.as_ref()).unwrap_or_else(|e| fail(e)));
    println!(
        "{{\"bench\":\"launch_chain\",\"launches\":{CHAIN},\"pdl\":false,\"eager_us_per_launch\":{:.3},\"graph_us_per_launch\":{:.3}}}",
        eager * 1e6 / CHAIN as f64,
        replay * 1e6 / CHAIN as f64
    );
    drop(graph);
    let q4 = eidola_engine_cuda::qwen4::cuda::open(0, dir).unwrap_or_else(|e| fail(e));
    let (a_log, _ka) = q4.alloc(128 * 2).unwrap_or_else(|e| fail(e));
    let (dt, _kd) = q4.alloc(128 * 2).unwrap_or_else(|e| fail(e));
    let (ea, _ke) = q4.alloc(128 * 4).unwrap_or_else(|e| fail(e));
    let (df, _kf) = q4.alloc(128 * 4).unwrap_or_else(|e| fail(e));
    let wp = DnWidenParams {
        a_log,
        dt_bias: dt,
        exp_a_log: ea,
        dt_bias_f32: df,
        heads: 128,
        reserved: 0,
    };
    let mut chain = || -> eidola_engine_cuda::Result<()> {
        for _ in 0..CHAIN {
            // SAFETY: 128 BF16 values of each in, 128 f32 of each out.
            unsafe { q4.q4_dn_widen(&wp)? };
        }
        Ok(())
    };
    let run = |f: &mut dyn FnMut()| {
        f();
        q4.synchronize().unwrap_or_else(|e| fail(e));
        let t = Instant::now();
        for _ in 0..it {
            f();
        }
        q4.synchronize().unwrap_or_else(|e| fail(e));
        t.elapsed().as_secs_f64() / f64::from(it)
    };
    let eager = run(&mut || chain().unwrap_or_else(|e| fail(e)));
    let graph = q4.capture(&mut chain).unwrap_or_else(|e| fail(e));
    let replay = run(&mut || q4.replay(graph.as_ref()).unwrap_or_else(|e| fail(e)));
    println!(
        "{{\"bench\":\"launch_chain\",\"launches\":{CHAIN},\"pdl\":true,\"eager_us_per_launch\":{:.3},\"graph_us_per_launch\":{:.3}}}",
        eager * 1e6 / CHAIN as f64,
        replay * 1e6 / CHAIN as f64
    );
}
