//! Qwen4 kernel timings on a GPU (dev-only), one JSON line each, for the kernels Qwen4
//! shares with Qwen3.8 at Qwen4's released shapes:
//!
//!     qwen4_kernel_bench <kernel dir> [--quick] [--gdn-chunk] [--gdn-chunk-mix FILE]... [--dn-serving] [--dn-recurrence] [--dn-rows [--dn-entry SYMBOL]] [--moe-quant] [--index-prepare] [--index-score] [--attention-merge] [--attention-schedule [--rows N] [--blocks N]] [--sample-norm] [--router] [--lists-permute] [--memory]
//!
//! - `copy`: device-to-device bandwidth (the streaming roofline every estimate assumes);
//! - `dn_rec`: one DeltaNet layer's recurrence (16 key heads, 32 value heads of 128) in
//!   both forms of the exact recurrence Qwen4 shares (`general`, `short`) and of the fast
//!   profile's fused one (`fused`, `fused_short`): 1 to 256 rows of one position, 1 and
//!   64 rows with a fold of 0 to 9 positions before 4 outputs, one row prefilling 256 and
//!   2,048 positions, eight rows prefilling 256 (a 2,048-token prefill step's chunks),
//!   and 64 rows each prefilling 1,760; every row reads and writes positions of its own;
//! - `fa2`: one attention layer's FA2 decode launch (and its merge) at the released heads
//!   (16 query, 2 KV, 256 wide): 1 to 256 rows of one query (`decode`) and of four
//!   (`drafted`: a host token and three drafts), pages of 256 positions, each row at
//!   1,024, 2,051 and 8,192 keys; and 1 to 256 rows of one query over a selection's
//!   list view (`list`: pages of four positions, every other block's), at 1,024 and
//!   2,052 keys (the budget's 512 groups and an open one). Each split at
//!   `fa2_d256::SPLIT_KEYS` (Qwen3.8's), `fa2_d256::LIST_SPLIT_KEYS` (Qwen4's lists, 256
//!   keys), 128 keys and one 64-key tile;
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
//! - `gemm_chain`: 80 dependent one-row f32 BF16 GEMMs a graph, each on a weight copy
//!   the cache does not hold: the shared instance launched plainly (`"pdl":false`)
//!   against Qwen4's build launched as a programmatic dependent launch (`"pdl":true`),
//!   its entry that prefetches each CTA's weight before the grid-dependency wait
//!   (`"prefetch":true`) and its entry without (`"prefetch":false`); alone, each after a
//!   small Qwen4 kernel (`"between":"dn_widen"`) and each after one row's router
//!   (`"between":"route"`, one CTA for some microseconds, as a step's small kernels
//!   before its GEMMs), so that a launch's prologue, and its weight read, overlapping
//!   the kernel before it shows ([`gemm_chain`]);
//! - `q4_route`, `q4_index_score` (each form), `q4_index_select`, `q4_list_pages`,
//!   `q4_expert_gemm` and `q4_gemm_bf16` (each BF16 projection shape of a layer): Qwen4's
//!   own kernels at 1, 2, 4, 8, 16, 64 and 256 rows (the GEMMs also others), each launch
//!   inside a replayed graph ([`qwen4_kernels`]);
//! - `q4_moe_finalize`, `q4_mix_in` (each form), `q4_mix_act` and `q4_mix_out` at 1 to
//!   2,048 rows, and `q4_route_fused` (the router's logits and the router as one launch
//!   and as two) at 1 to 8 rows: each kernel with more than one form, and the mixer's
//!   element-wise kernels around them ([`row_forms`]);
//! - `q4_dn_in`, `q4_dn_out`: one DeltaNet layer's work before and after its recurrence,
//!   in each profile's form, a block a key head (`heads`) and the vector form, at 1, 2, 4, 8, 16, 64 and 256 decode rows, one row of four
//!   positions (a drafted step's verify), 64 rows of four positions, and a 2,048-token
//!   step's eight prefill runs of 256 ([`dn_steps`]);
//! - `q4_dn_serving`: 63 decode runs beside one 512-token prefill, including live
//!   histories, seven snapshot writes and 57 tail writes. Times the input, recurrence,
//!   output, output copies and norm separately, then the dependent three-kernel chain.
//!   `--dn-serving` runs only this case. The chain's wall time is per layer; individual
//!   kernel intervals in a profiler include the wait for their predecessor and must
//!   not be added ([`dn_serving`]);
//! - `q4_dn_rows`: 128 seats with production state-image strides at 128 undrafted,
//!   512 drafted and 2,048 prefill-containing target rows. `--dn-rows` isolates these;
//!   `--dn-entry SYMBOL` selects a recurrence entry for direct layout comparisons.
//! - `q4_swiglu_quant`: exact/fast expert activation and quantisation at every serving
//!   rung through 2,048 rows, eight pairs per row; isolated by `--moe-quant`.
//! - `q4_mixer_up`: a mixer's activations, up projection and block input at 1, 2, 4 and
//!   8 rows, as the one fused launch and as its three launches ([`mixer_up`]).
//!
//! `--gdn-chunk` runs the chunked DeltaNet forward at every committed piece mix
//! (`scripts/qwen4_gdn_mix/`) beside the serial recurrence; `--gdn-chunk-mix FILE` at the
//! mixes given ([`qwen4_gdn_bench`]).
//!
//! `--index-prepare`, `--index-score`, `--attention-merge`, `--sample-norm`,
//! `--router` and `--lists-permute` isolate retained-versus-production comparisons
//! at 128 seats and up to 2,048 target rows, including long-context group scores.
//!
//! `--attention-schedule` holds the list partitions fixed while varying persistent CTA
//! counts and compares merged output bytes. `--rows N` and `--blocks N` isolate a
//! geometry for profiling; an isolated schedule does not compare outputs.
//!
//! Wall time of launches queued back to back, the stream drained before and after. The
//! device is opened from the crate's root modules (`GpuMemory`, `DeltaNetKernels`,
//! `Fa2D256`), and for the launch chain as the Qwen3.8 exact profile's device.

use std::any::Any;
use std::time::Instant;

use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::secret::KvKey;
use eidola_engine_cuda::deltanet::{
    DeltaNetKernels, DnPrepParams, DnRecParams, DnSeq, KEY_DIM, OPS_IMAGE, REC_IMAGE,
};
use eidola_engine_cuda::device::Gpu;
use eidola_engine_cuda::fa2_d256::{
    self, Fa2Args, Fa2D256, HEAD_DIM, KvStaging, LIST_SPLIT_KEYS, MAX_TILE, PARTIAL_BYTES_PER_HEAD,
    SPLIT_KEYS, pass_words,
};
use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::mimo::attention::{
    AttnLayer, AttnRequest, HostPlan, Partials, PassCaps, Reduction,
};
use eidola_engine_cuda::mimo::gemm::{Gemm, GemmArgs, GemmKind};
use eidola_engine_cuda::mimo::gemm_grouped::GroupArrays;
use eidola_engine_cuda::profile::QwenProfile;
use eidola_engine_cuda::qwen::abi::LinearParams;
use eidola_engine_cuda::qwen::abi::WidenParams;
use eidola_engine_cuda::qwen::abi::{COPY_BUFFERS, CopyGroup, CopyParams};
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen::kernels::QwenKernels;
use eidola_engine_cuda::qwen4::abi::{
    DnInParams, DnNormParams, DnOutParams, DnRows, MixActParams, MixOutParams, MixerUpParams,
};
use eidola_engine_cuda::qwen4::abi::{
    DnWidenParams, GatherGroupsParams, IndexScoreParams, IndexSelectParams, MIX_PARTS, MixInParams,
    MoeFinalizeParams, QuantGatherParams, RouteParams, SkinnyRouteParams, SwigluQuantParams,
};
use eidola_engine_cuda::qwen4::cuda::{BF16_IMAGE, BF16_UNPREFETCHED_ENTRY};
use eidola_engine_cuda::qwen4::cutlass::{
    Bf16Route, ExpertGemm, ExpertGemmArgs, ExpertRoute, bf16_kind, bf16_route, groups_params,
    skinny_params,
};
use eidola_engine_cuda::qwen4::device::Qwen4Kernels;
use eidola_engine_cuda::qwen4::kernels::{
    NARROW_ROWS, Qwen4Dn, Qwen4DnRec, Qwen4Index, Qwen4Moe, Qwen4Ops, dn_in_vec_grid,
    dn_out_vec_grid,
};
use eidola_engine_cuda::qwen4::list::ListPagesArgs;
use eidola_engine_cuda::{KernelDir, KernelModule};

mod qwen4_gdn_bench;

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
    let dir = args.get(1).unwrap_or_else(|| {
        fail("usage: qwen4_kernel_bench <kernel dir> [--quick] [--gdn-chunk] [--gdn-chunk-mix FILE]... [--dn-serving] [--dn-recurrence] [--dn-rows [--dn-entry SYMBOL]] [--moe-quant] [--index-prepare] [--index-score] [--attention-merge] [--attention-schedule [--rows N] [--blocks N]] [--sample-norm] [--router] [--lists-permute] [--memory]")
    });
    let quick = args.iter().any(|a| a == "--quick");
    let dir = KernelDir::new(dir);
    let mixes: Vec<String> = args
        .windows(2)
        .filter(|a| a[0] == "--gdn-chunk-mix")
        .map(|a| a[1].clone())
        .collect();
    if !mixes.is_empty() || args.iter().any(|a| a == "--gdn-chunk") {
        qwen4_gdn_bench::gdn_chunk(&dir, if quick { 3 } else { 20 }, &mixes);
        return;
    }
    if args.iter().any(|a| a == "--permute-quant") {
        permute_quant(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--row-forms") {
        row_forms(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--mixer-up") {
        mixer_up(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--gemms") {
        qwen4_kernels(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--sample-passes") {
        sample_passes(&dir, if quick { 3 } else { 20 });
        return;
    }
    if let Some(pair) = args.windows(2).find(|a| a[0] == "--attention-lists") {
        attention_lists(&dir, &pair[1], if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--attention-schedule") {
        let count = |flag: &str| {
            args.windows(2)
                .find(|a| a[0] == flag)
                .map(|a| a[1].parse::<u32>().unwrap_or_else(|_| fail(flag)))
        };
        attention_schedule(
            &dir,
            if quick { 3 } else { 20 },
            count("--rows"),
            count("--blocks"),
        );
        return;
    }
    if args.iter().any(|a| a == "--dn-rows") {
        let entry = args
            .windows(2)
            .find(|a| a[0] == "--dn-entry")
            .map(|a| a[1].as_str());
        dn_rows(&dir, if quick { 3 } else { 20 }, entry);
        return;
    }
    if args.iter().any(|a| a == "--lists-permute") {
        lists_permute(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--index-score") {
        index_score(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--router") {
        router(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--sample-norm") {
        sample_norm(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--attention-merge") {
        attention_merge(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--index-prepare") {
        index_prepare(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--moe-quant") {
        moe_quant(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--dn-recurrence") {
        let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
        let ops = KernelModule::load(&gpu, &dir, OPS_IMAGE).unwrap_or_else(|e| fail(e));
        let rec = KernelModule::load(&gpu, &dir, REC_IMAGE).unwrap_or_else(|e| fail(e));
        let dn = DeltaNetKernels::bind(&ops, &rec).unwrap_or_else(|e| fail(e));
        let fused = Qwen4DnRec::load(&gpu, &dir).unwrap_or_else(|e| fail(e));
        let mem = GpuMemory::new(gpu, &dir).unwrap_or_else(|e| fail(e));
        dn_rec(
            &mem,
            &dn,
            &fused,
            if quick { 3 } else { 20 },
            &mut Vec::new(),
        );
        return;
    }
    if args.iter().any(|a| a == "--dn-serving") {
        dn_serving(&dir, if quick { 3 } else { 20 });
        return;
    }
    if args.iter().any(|a| a == "--memory") {
        row_forms(&dir, if quick { 3 } else { 20 });
        dn_steps(&dir, if quick { 3 } else { 20 });
        dn_serving(&dir, if quick { 3 } else { 20 });
        return;
    }
    launch_chain(&dir, if quick { 3 } else { 20 });
    qwen4_kernels(&dir, if quick { 3 } else { 20 });
    row_forms(&dir, if quick { 3 } else { 20 });
    dn_steps(&dir, if quick { 3 } else { 20 });
    dn_serving(&dir, if quick { 3 } else { 20 });
    mixer_up(&dir, if quick { 3 } else { 20 });
    gemm_chain(&dir, if quick { 3 } else { 20 });
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let ops = KernelModule::load(&gpu, &dir, OPS_IMAGE).unwrap_or_else(|e| fail(e));
    let rec = KernelModule::load(&gpu, &dir, REC_IMAGE).unwrap_or_else(|e| fail(e));
    let dn = DeltaNetKernels::bind(&ops, &rec).unwrap_or_else(|e| fail(e));
    let fused = Qwen4DnRec::load(&gpu, &dir).unwrap_or_else(|e| fail(e));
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

    dn_rec(&mem, &dn, &fused, it, &mut keep);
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

/// One DeltaNet layer's recurrence at the released width, in both forms of each profile.
fn dn_rec(
    mem: &GpuMemory,
    dn: &DeltaNetKernels,
    fused: &Qwen4DnRec,
    it: u32,
    keep: &mut Vec<Box<dyn Any>>,
) {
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
        (128, 0, 4),
        (128, 3, 4),
        (128, 9, 4),
        (128, 0, 16),
        (64, 3, 4),
        (64, 9, 4),
        (1, 0, 256),
        (1, 0, 2048),
        (8, 0, 256),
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
        for form in ["general", "short", "fused", "fused_short"] {
            // SAFETY: every position and state the descriptors name is allocated.
            let s = time(mem, if outs > 100 { 2 } else { it }, || {
                match form {
                    "general" => unsafe { dn.rec(mem.gpu(), &p) },
                    "short" => unsafe { dn.rec_short(mem.gpu(), &p) },
                    "fused" => unsafe { fused.rec(mem.gpu(), &p) },
                    _ => unsafe { fused.rec_short(mem.gpu(), &p) },
                }
                .unwrap_or_else(|e| fail(e))
            });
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
        for split in [SPLIT_KEYS, LIST_SPLIT_KEYS, 128, MIN_SPLIT] {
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

/// Microseconds a launch of `launch` takes inside a captured graph of `launches` of them
/// (`launch(i)` the `i`th), as a step replays it: the mean over `it` replays, the stream
/// drained around them.
fn replayed(d: &dyn DeviceMemory, it: u32, launches: usize, launch: &mut dyn FnMut(usize)) -> f64 {
    let mut chain = || -> eidola_engine_cuda::Result<()> {
        for i in 0..launches {
            launch(i);
        }
        Ok(())
    };
    let graph = d.capture(&mut chain).unwrap_or_else(|e| fail(e));
    d.replay(graph.as_ref()).unwrap_or_else(|e| fail(e));
    d.synchronize().unwrap_or_else(|e| fail(e));
    let t = Instant::now();
    for _ in 0..it {
        d.replay(graph.as_ref()).unwrap_or_else(|e| fail(e));
    }
    d.synchronize().unwrap_or_else(|e| fail(e));
    t.elapsed().as_secs_f64() * 1e6 / f64::from(it) / launches as f64
}

/// Device bytes kept alive for a bench, each upload a fresh allocation.
struct Arena<'a> {
    d: &'a dyn DeviceMemory,
    keep: Vec<Box<dyn Any>>,
}

impl Arena<'_> {
    fn zeroed(&mut self, bytes: usize) -> u64 {
        let (a, k) = self.d.alloc(bytes.max(4)).unwrap_or_else(|e| fail(e));
        self.keep.push(k);
        a
    }
    fn put(&mut self, v: &[u8]) -> u64 {
        let a = self.zeroed(v.len());
        // SAFETY: an allocation of the slice's length.
        unsafe { self.d.upload(a, v) }.unwrap_or_else(|e| fail(e));
        a
    }
    /// `bytes` of small BF16 magnitudes (as f32 words, small positive values).
    fn noise(&mut self, bytes: usize, seed: u64) -> u64 {
        let mut s = seed;
        let v: Vec<u8> = (0..bytes)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                u8::try_from((s >> 56) & 0x3e).unwrap_or(0)
            })
            .collect();
        self.put(&v)
    }
}

/// Row counts of each Qwen4 kernel case: one decode row, a drafted step's few, a mid
/// batch, the widest.
const Q4_ROWS: [u32; 7] = [1, 2, 4, 8, 16, 64, 256];

/// Row counts of the kernels whose form the executor picks by rows: [`Q4_ROWS`] and a
/// prefill step's.
const FORM_ROWS: [u32; 12] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];

/// Qwen4's own kernels at the released shapes, each launch inside a replayed graph (as a
/// step runs them) at [`Q4_ROWS`] rows of one decode position:
///
/// - `q4_route`: 256 experts, top 8, normalised;
/// - `q4_gather_groups`: the experts' input quantiser (2,048 wide, top 8) and the grouped
///   GEMM's arrays for an expert MLP's two GEMMs over 256 experts, as two launches
///   (`"fused":false`) and as the one that runs both (`"fused":true`);
/// - `q4_expert_gemm`: an expert MLP's gate‖up and down over 256 experts of 512, top 8,
///   at 1 to 64 rows, each launch of a graph its own random routing, on the kernel its
///   band gives (`"route"`, `EXPERT_ROW_BANDS`), and where that is the narrow GEMM on
///   the grouped instance too;
/// - `q4_index_score`, `q4_index_select`, `q4_list_pages`: every row at entry 8,191 (2,048
///   groups of four, the budget's 512 picked), four heads of 128, each row's X region
///   and KV blocks its own; the scores again with every row reading one sequence's keys
///   (`"shared":true`, a prefill's rows); the scores in each form, 16 lanes a group
///   (`"form":"lanes"`) and a thread a group (`"form":"groups"`);
/// - `q4_gemm_bf16`: each BF16 projection shape of a layer on its fast form, at 1 to 256
///   rows (and 64 and 1 again at the end, `"order"`), 80 launches a graph cycling
///   through 320 MB of weight copies, so that no launch finds its weight in cache.
///   With each, the kernel it ran on (`"instance"`, `BF16_ROW_BANDS`),
///   the CTAs CUTLASS's 128 × 128 tile gives the shape and the weight's read at the
///   copy bandwidth (`roofline_us`, 6.5 TB/s).
fn qwen4_kernels(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let index = Qwen4Index::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let status = a.zeroed(4);
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));

    // The router.
    let (experts, top_k, logit_stride) = (256u32, 8u32, 1288u32);
    for rows in Q4_ROWS {
        let p = RouteParams {
            logits: a.noise((rows * logit_stride) as usize * 2, 11),
            experts: a.zeroed((rows * top_k) as usize * 4),
            weights: a.zeroed((rows * top_k) as usize * 4),
            rows,
            num_experts: experts,
            top_k,
            logits_stride: logit_stride,
            norm_topk: 1,
            reserved: 0,
        };
        // SAFETY: `rows` rows of logits, experts and weights.
        let us = replayed(&q4, it, 20, &mut |_| ok(unsafe { q4.q4_route(&p) }));
        println!("{{\"bench\":\"q4_route\",\"rows\":{rows},\"us\":{us:.2}}}");
    }

    // The experts' input quantiser and the grouped GEMM's arrays. The arrays kernel
    // only writes addresses into the operands, so the weights and outputs are small.
    let (hidden_k, inter) = (2048u32, 768u32);
    let array_bytes = GroupArrays { groups: experts }
        .bytes()
        .next_multiple_of(256);
    let ends = a.zeroed(experts as usize * 4);
    let (w, w_scales, out) = (a.zeroed(256), a.zeroed(256), a.zeroed(256));
    for rows in Q4_ROWS {
        let pairs = rows * top_k;
        let m_pad = pairs.next_multiple_of(128);
        let row_of: Vec<i32> = (0..pairs)
            .map(|i| i32::try_from((i * 7) % pairs).unwrap_or(0))
            .collect();
        let gather = QuantGatherParams {
            x: a.noise((rows * hidden_k) as usize * 2, 12),
            row_of: a.put(&bytes_of(&row_of)),
            codes: a.zeroed((m_pad * hidden_k) as usize),
            scales: a.zeroed((hidden_k / 128 * m_pad) as usize * 4),
            status,
            rows,
            k: hidden_k,
            top_k,
            x_stride: hidden_k,
            m_pad,
            reserved: 0,
        };
        let gemm = |n: u32, k: u32| ExpertGemm {
            n,
            k,
            w,
            w_scales,
            a: gather.codes,
            a_scales: gather.scales,
            m_pad,
            out,
            out_stride: n,
        };
        let arrays = a.zeroed(2 * array_bytes);
        let groups = groups_params(
            &[
                (gemm(2 * inter, hidden_k), arrays),
                (gemm(hidden_k, inter), arrays + array_bytes as u64),
            ],
            ends,
            status,
            experts,
        )
        .unwrap_or_else(|e| fail(e));
        let both = GatherGroupsParams { gather, groups };
        for fused in [false, true] {
            // SAFETY: the rows, pairs and arrays above; every expert's run empty.
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                if fused {
                    ok(q4.q4_quant_gather_groups(&both));
                } else {
                    ok(q4.q4_quant_gather(&gather));
                    ok(q4.q4_moe_groups(&groups));
                }
            });
            println!(
                "{{\"bench\":\"q4_gather_groups\",\"rows\":{rows},\"fused\":{fused},\"us\":{us:.2}}}"
            );
        }
    }

    // The expert GEMMs over 256 experts of 512 (top 8), gate‖up then down, on the kernel
    // each band gives: every launch of a graph its own routing, so that its experts'
    // weights are not in the cache from the launch before.
    let moe_inter = 512u32;
    let launches = 20usize;
    let shapes = [
        ("gate_up", 2 * moe_inter, hidden_k),
        ("down", hidden_k, moe_inter),
    ];
    let weights: Vec<(u64, u64)> = shapes
        .iter()
        .map(|&(_, n, k)| {
            (
                a.zeroed((experts * n * k) as usize),
                a.zeroed((experts * (k / 128) * (n / 128)) as usize * 4),
            )
        })
        .collect();
    let workspace = a.zeroed(q4.q4_grouped_workspace());
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for rows in [1u32, 2, 4, 8, 16, 32, 64] {
        let pairs = rows * top_k;
        // Each launch's routing: every row's top 8 distinct experts, drawn at random.
        let mut placements = Vec::with_capacity(launches);
        for _ in 0..launches {
            let mut counts = vec![0u32; experts as usize];
            for _ in 0..rows {
                let mut picked = Vec::with_capacity(top_k as usize);
                while picked.len() < top_k as usize {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let e = ((seed >> 33) % u64::from(experts)) as usize;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                for e in picked {
                    counts[e] += 1;
                }
            }
            let mut ends = Vec::with_capacity(counts.len());
            let mut start = 0u32;
            for &c in &counts {
                ends.push(i32::try_from(start + c).unwrap_or(i32::MAX));
                start += c.next_multiple_of(128);
            }
            placements.push((a.put(&bytes_of(&ends)), start.max(128)));
        }
        for (si, &(name, n, k)) in shapes.iter().enumerate() {
            let (w, w_scales) = weights[si];
            let args: Vec<ExpertGemmArgs> = placements
                .iter()
                .map(|&(ends, m_pad)| ExpertGemmArgs {
                    gemm: ExpertGemm {
                        n,
                        k,
                        w,
                        w_scales,
                        a: a.zeroed((m_pad * k) as usize),
                        a_scales: a.zeroed((k / 128 * m_pad) as usize * 4),
                        m_pad,
                        out: a.zeroed((m_pad * n) as usize * 2),
                        out_stride: n,
                    },
                    ends,
                    num_experts: experts,
                    status,
                    arrays: a.zeroed(array_bytes),
                    workspace,
                    then: None,
                    written: true,
                    rows,
                    pairs,
                })
                .collect();
            // The band's kernel, and at a row count the narrow band takes the grouped
            // instance too over the same placements (their `rows` past the band).
            let mut runs = vec![args];
            if runs[0][0].route() != ExpertRoute::Grouped {
                let grouped: Vec<ExpertGemmArgs> = runs[0]
                    .iter()
                    .map(|g| ExpertGemmArgs {
                        rows: NARROW_ROWS + 1,
                        ..*g
                    })
                    .collect();
                runs.push(grouped);
            }
            for args in &runs {
                let route = args[0].route();
                if route == ExpertRoute::Grouped {
                    for g in args {
                        // SAFETY: the placement's ends and this GEMM's arrays.
                        ok(unsafe {
                            q4.q4_moe_groups(&g.groups_params().unwrap_or_else(|e| fail(e)))
                        });
                    }
                }
                // SAFETY: each launch's operands, placement and arrays above.
                let us = replayed(&q4, it, launches, &mut |i| {
                    ok(unsafe { q4.q4_expert_gemm(&args[i]) })
                });
                println!(
                    "{{\"bench\":\"q4_expert_gemm\",\"gemm\":\"{name}\",\"n\":{n},\"k\":{k},\"rows\":{rows},\"route\":\"{route:?}\",\"us\":{us:.2}}}"
                );
            }
        }
    }

    // The indexer: scores, the selection and its pages, every row at entry 8,191.
    let (heads, dim, group, budget) = (4u32, 128u32, 4u32, 512u32);
    let entry = 8191u32;
    let groups = (entry + 1) / group;
    let list_stride = budget + 1;
    let kv_block = 64u32;
    for rows in Q4_ROWS {
        // The X region: a block of `group` positions holds its raw keys and its group's
        // compressed key; each row's blocks its own.
        let x_block = (group + 1) * dim * 2;
        let tables: Vec<i32> = (0..rows * groups)
            .map(|i| i32::try_from(i).unwrap_or(0))
            .collect();
        let positions = vec![entry; rows as usize];
        // A sequence a row: row `r` names table `r`.
        let row_table: Vec<u32> = (0..rows).collect();
        let row_table = a.put(&bytes_of(&row_table));
        let score = IndexScoreParams {
            q: a.noise((rows * heads * dim) as usize * 2, 21),
            x: a.noise(rows as usize * groups as usize * x_block as usize, 22),
            tables: a.put(&bytes_of(&tables)),
            positions: a.put(&bytes_of(&positions)),
            scores: a.zeroed((rows * groups) as usize * 4),
            status,
            rows,
            heads,
            dim,
            q_stride: heads * dim,
            table_stride: groups,
            layer: 0,
            layers: 1,
            block_size: group,
            group,
            score_stride: groups,
            root: (dim as f32).sqrt(),
            budget,
            row_table,
        };
        let shared = IndexScoreParams {
            row_table: a.zeroed(rows as usize * 4),
            ..score
        };
        for (sharing, p) in [(false, &score), (true, &shared)] {
            for form in ["lanes", "groups"] {
                // SAFETY: each row's table, blocks, query and scores (with `shared`,
                // every row reading the first row's table and blocks).
                let us = replayed(&q4, it, 20, &mut |_| unsafe {
                    ok(if form == "groups" {
                        index.index_score_groups(gpu, p)
                    } else {
                        index.index_score_lanes(gpu, p)
                    });
                });
                println!(
                    "{{\"bench\":\"q4_index_score\",\"form\":\"{form}\",\"rows\":{rows},\"groups\":{groups},\"shared\":{sharing},\"us\":{us:.2}}}"
                );
            }
        }
        let select = IndexSelectParams {
            scores: score.scores,
            positions: score.positions,
            groups: a.zeroed((rows * list_stride) as usize * 4),
            counts: a.zeroed(rows as usize * 4),
            status,
            rows,
            group,
            budget,
            score_stride: groups,
            list_stride,
            reserved: 0,
        };
        // SAFETY: each row's scores and list.
        let us = replayed(&q4, it, 20, &mut |_| {
            ok(unsafe { q4.q4_index_select(&select) })
        });
        println!(
            "{{\"bench\":\"q4_index_select\",\"rows\":{rows},\"groups\":{groups},\"budget\":{budget},\"us\":{us:.2}}}"
        );
        // Every row's list: the budget's groups whole, no open group, a page a group.
        let pages = budget;
        let indptr: Vec<u32> = (0..=rows).map(|r| r * pages).collect();
        let kv_blocks = (entry + 1) / kv_block;
        let kv_tables: Vec<i32> = (0..rows * kv_blocks)
            .map(|i| i32::try_from(i).unwrap_or(0))
            .collect();
        let list = ListPagesArgs {
            groups: select.groups,
            counts: select.counts,
            positions: score.positions,
            tables: a.put(&bytes_of(&kv_tables)),
            indptr: a.put(&bytes_of(&indptr)),
            indices: a.zeroed((rows * pages) as usize * 4),
            rows,
            list_stride,
            table_stride: kv_blocks,
            group,
            key_off: 0,
            page_size: group,
            block_size: kv_block,
            layers: 1,
            status,
            row_table,
        };
        // SAFETY: each row's selection, KV table and pages.
        let us = replayed(&q4, it, 20, &mut |_| ok(unsafe { q4.q4_list_pages(&list) }));
        println!(
            "{{\"bench\":\"q4_list_pages\",\"rows\":{rows},\"pages\":{pages},\"us\":{us:.2}}}"
        );
    }
    let mut st = [0u8; 4];
    // SAFETY: the status word.
    unsafe { q4.download(status, &mut st) }.unwrap_or_else(|e| fail(e));
    if st != [0; 4] {
        fail(format!("qwen4 kernel status {:#x}", u32::from_le_bytes(st)));
    }

    // The BF16 projections of a layer, `(name, n, k)`.
    let shapes = [
        ("mixer_in", 260u32, 8192u32),
        ("mixer_out", 8192, 256),
        ("deltanet_in", 12352, 2048),
        ("out_proj", 2048, 4096),
        ("attention_in", 9856, 2048),
        ("moe_in", 1288, 2048),
        ("shared_down", 2048, 512),
    ];
    let pool_bytes = 320usize << 20;
    let pool = a.noise(pool_bytes, 31);
    let x = a.noise(2048 * 8192 * 2, 32);
    let out = a.zeroed(64 << 20);
    for (name, n, k) in shapes {
        if std::env::var("GEMM_SHAPE").is_ok_and(|v| v != name) {
            continue;
        }
        let kind = bf16_kind(n, k);
        let (splits, out_f32) = match kind {
            GemmKind::Bf16Split(s) => (s, 1),
            _ => (1, 0),
        };
        let w_bytes = (n as usize * k as usize * 2).next_multiple_of(256);
        let copies = pool_bytes / w_bytes;
        // Every row count a projection's tile of 128 takes, in order and then 64 and 1
        // again (`"order"`), so that a dependence on the rows shows apart from drift
        // over the run.
        for (order, rows) in [
            1u32, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 512, 2048, 64, 1,
        ]
        .into_iter()
        .enumerate()
        {
            if std::env::var("GEMM_ROWS").is_ok_and(|v| v.parse() != Ok(rows)) {
                continue;
            }
            let p = LinearParams {
                x,
                w: pool,
                out,
                rows,
                n,
                k,
                x_stride: k,
                out_stride: n,
                out_f32,
            };
            let us = replayed(&q4, it, 80, &mut |i| {
                let p = LinearParams {
                    w: pool + ((i % copies) * w_bytes) as u64,
                    ..p
                };
                // SAFETY: `rows` rows of x, a weight copy inside the pool, the parts or
                // rows inside the 16 MB output.
                ok(unsafe { q4.q4_gemm_bf16(&p, kind) });
            });
            let ctas = n.div_ceil(128) * rows.div_ceil(128) * splits;
            let instance = bf16_route(kind, n, k, rows);
            println!(
                "{{\"bench\":\"q4_gemm_bf16\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"kind\":\"{kind:?}\",\"instance\":\"{instance:?}\",\"rows\":{rows},\"order\":{order},\"ctas\":{ctas},\"roofline_us\":{:.2},\"us\":{us:.2}}}",
                w_bytes as f64 / 6.5e6
            );
        }
    }
}

/// Each kernel whose form the executor picks by rows, every form at [`FORM_ROWS`] rows
/// (the router at the skinny GEMM's 1 to 8), 20 launches a replayed graph:
///
/// - `q4_moe_finalize`: four streams of 2,048, top 8, with the next norm, as the cluster
///   form (`"form":"cluster"`, four blocks a row), the many-row form (`"form":"rows"`, a
///   block of 128 a row) and the vector form (`"form":"vec"`, a block of 256 a row, the
///   executor's);
/// - `q4_mix_in`: the residual combine of four streams of 2,048 from a projection's four
///   split partial sums, with the next norm, as the block form (`"form":"block"`), the
///   many-row form (`"form":"rows"`) and the vector form (`"form":"vec"`, the
///   executor's);
/// - `q4_mix_act`: a mixer's activations (rank 256, 4 injection columns) from its down
///   projection's 16 split partial sums, the fast profile's entry;
/// - `q4_mix_out`: a mixer's block input from four streams of 2,048, the fast profile's
///   entry;
/// - `q4_route_fused`: the router's logits (`[1,288, 2,048]` BF16, each launch its own
///   weight copy, out of cache) and the router (256 experts, top 8), as one launch
///   (`"fused":true`) and as the skinny GEMM then the router (`"fused":false`), the time
///   a router; the executor fuses up to `ROUTE_FUSED_ROWS` rows (none).
fn row_forms(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let moe = Qwen4Moe::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let ops = Qwen4Ops::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let status = a.zeroed(4);
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));
    let (hidden, streams, top_k) = (2048u32, 4u32, 8u32);
    let width = hidden * streams;
    for rows in FORM_ROWS {
        if std::env::var("BENCH_ROWS").is_ok_and(|v| v.parse() != Ok(rows)) {
            continue;
        }
        let pairs = rows * top_k;
        let m_pad = pairs.next_multiple_of(128);
        let row_of: Vec<i32> = (0..pairs)
            .map(|i| i32::try_from((i * 7) % pairs).unwrap_or(0))
            .collect();
        let p = MoeFinalizeParams {
            h: a.noise((rows * width) as usize * 2, 12),
            y: a.noise((m_pad * hidden) as usize * 2, 13),
            row_of: a.put(&bytes_of(&row_of)),
            weights: a.noise(pairs as usize * 4, 14),
            z: a.noise((rows * hidden) as usize * 2, 15),
            gate: a.noise(rows as usize * 2, 16),
            beta: a.noise((rows * streams) as usize * 2, 17),
            norm: a.noise(width as usize * 4, 18),
            hn: a.zeroed((rows * width) as usize * 2),
            status,
            rows,
            streams,
            hidden,
            top_k,
            h_stride: width,
            y_stride: hidden,
            z_stride: hidden,
            gate_stride: 1,
            beta_stride: streams,
            hn_stride: width,
            m_pad,
            eps: 1e-6,
        };
        for form in ["cluster", "rows", "vec"] {
            // SAFETY: the rows, pairs and expert rows above.
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                ok(match form {
                    "rows" => moe.moe_finalize_rows(gpu, &p),
                    "vec" => moe.moe_finalize_vec(gpu, &p),
                    _ => moe.moe_finalize_block(gpu, &p),
                });
            });
            println!(
                "{{\"bench\":\"q4_moe_finalize\",\"form\":\"{form}\",\"rows\":{rows},\"us\":{us:.2}}}"
            );
        }
        let splits = 4u32;
        let m = MixInParams {
            h: a.noise((rows * width) as usize * 2, 41),
            y_parts: a.noise((splits * rows * hidden) as usize * 4, 42),
            beta: a.noise((rows * streams) as usize * 2, 43),
            norm: a.noise(width as usize * 4, 44),
            hn: a.zeroed((rows * width) as usize * 2),
            rows,
            streams,
            hidden,
            source: MIX_PARTS,
            h_stride: width,
            beta_stride: streams,
            hn_stride: width,
            splits,
            part_rows: rows,
            eps: 1e-6,
            ..MixInParams::default()
        };
        for form in ["block", "rows", "vec"] {
            // SAFETY: the rows, partial sums, weights and norm above.
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                ok(match form {
                    "rows" => ops.mix_in_rows(gpu, &m),
                    "vec" => ops.mix_in_vec(gpu, &m),
                    _ => ops.mix_in_block(gpu, &m),
                });
            });
            println!(
                "{{\"bench\":\"q4_mix_in\",\"form\":\"{form}\",\"rows\":{rows},\"splits\":{splits},\"us\":{us:.2}}}"
            );
        }
        let (rank, inject, act_splits) = (256u32, streams, 16u32);
        let cols = rank + inject;
        let act = MixActParams {
            parts: a.noise((act_splits * rows * cols) as usize * 4, 47),
            a: a.zeroed((rows * rank) as usize * 2),
            beta: a.zeroed((rows * inject) as usize * 2),
            rows,
            rank,
            inject,
            streams,
            splits: act_splits,
            part_rows: rows,
            a_stride: rank,
            beta_stride: inject,
            ..MixActParams::default()
        };
        // SAFETY: the rows of partial sums and outputs above.
        let us = replayed(&q4, it, 20, &mut |_| unsafe {
            ok(ops.mix_act_fast(gpu, &act))
        });
        println!(
            "{{\"bench\":\"q4_mix_act\",\"rows\":{rows},\"splits\":{act_splits},\"bytes\":{},\"us\":{us:.2}}}",
            u64::from(rows) * u64::from(act_splits * cols * 4 + rank * 2 + inject * 2)
        );
        let out = MixOutParams {
            u: a.noise((rows * width) as usize * 2, 48),
            hn: a.noise((rows * width) as usize * 2, 49),
            x: a.zeroed((rows * hidden) as usize * 2),
            rows,
            streams,
            hidden,
            u_stride: width,
            hn_stride: width,
            x_stride: hidden,
        };
        // SAFETY: the rows of `u`, `Hn` and `x` above.
        let us = replayed(&q4, it, 20, &mut |_| unsafe {
            ok(ops.mix_out_fast(gpu, &out))
        });
        println!(
            "{{\"bench\":\"q4_mix_out\",\"rows\":{rows},\"bytes\":{},\"us\":{us:.2}}}",
            u64::from(rows) * u64::from(width * 4 + hidden * 2)
        );
    }

    // The router's logits and the router.
    let (experts, n, k) = (256u32, 1288u32, 2048u32);
    let kind = bf16_kind(n, k);
    let launches = 20usize;
    let w_bytes = (n as usize * k as usize * 2).next_multiple_of(256);
    let pool = a.noise(launches * w_bytes, 45);
    let x = a.noise(8 * k as usize * 2, 46);
    let done = a.zeroed(4);
    for rows in 1u32..=8 {
        if kind != GemmKind::Bf16Out || bf16_route(kind, n, k, rows) != Bf16Route::Skinny {
            println!(
                "{{\"bench\":\"q4_route_fused\",\"rows\":{rows},\"skipped\":\"{kind:?} not on the skinny GEMM\"}}"
            );
            continue;
        }
        let logits = a.zeroed((rows * n) as usize * 2);
        let route = RouteParams {
            logits,
            experts: a.zeroed((rows * top_k) as usize * 4),
            weights: a.zeroed((rows * top_k) as usize * 4),
            rows,
            num_experts: experts,
            top_k,
            logits_stride: n,
            norm_topk: 1,
            reserved: 0,
        };
        let linear = |i: usize| LinearParams {
            x,
            w: pool + (i * w_bytes) as u64,
            out: logits,
            rows,
            n,
            k,
            x_stride: k,
            out_stride: n,
            out_f32: 0,
        };
        for fused in [false, true] {
            // SAFETY: `rows` rows of x, a weight copy inside the pool, the logits and the
            // router's outputs; `done` a word of its own, zero between launches.
            let us = replayed(&q4, it, launches, &mut |i| unsafe {
                if fused {
                    ok(q4.q4_skinny_route(&SkinnyRouteParams {
                        gemm: skinny_params(&linear(i), kind),
                        route,
                        done,
                        reserved: 0,
                    }));
                } else {
                    ok(q4.q4_gemm_bf16(&linear(i), kind));
                    ok(q4.q4_route(&route));
                }
            });
            println!(
                "{{\"bench\":\"q4_route_fused\",\"fused\":{fused},\"rows\":{rows},\"us\":{us:.2}}}"
            );
        }
    }
    let mut st = [0u8; 4];
    // SAFETY: the status word.
    unsafe { q4.download(status, &mut st) }.unwrap_or_else(|e| fail(e));
    if st != [0; 4] {
        fail(format!("row forms: status {:#x}", u32::from_le_bytes(st)));
    }
}

/// A mixer at the released shape (4 streams of 2,048, rank 256, 4 injection rows) after
/// its down projection, whose 16 split parts of f32 rows it reads: its activations, the
/// up projection (`[8,192, 256]` BF16, 4 MB) and the block input, at 1, 2, 4 and 8
/// rows, as the fast profile's one fused launch (`"path":"fused"`,
/// `eidola_qwen4_skinny_mixer`) and as its three launches (`"path":"three"`: the
/// activations, the BF16 projection on its fast form, the block input), 20 of each a
/// replayed graph, each its own copy of the up weight from an 80-copy pool, so that no
/// launch finds it in cache. The executor fuses up to `MIXER_FUSED_ROWS` rows.
fn mixer_up(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));
    let (streams, hidden, rank, inject, splits) = (4u32, 2048u32, 256u32, 4u32, 16u32);
    let sw = streams * hidden;
    let width = rank + inject;
    let w_bytes = (sw * rank * 2) as usize;
    let copies = 80usize;
    let pool = a.noise(w_bytes * copies, 61);
    let kind = bf16_kind(sw, rank);
    let max_rows = 8usize;
    let parts = a.noise(splits as usize * max_rows * width as usize * 4, 62);
    let beta = a.zeroed(max_rows * inject as usize * 4);
    let act = a.zeroed(max_rows * rank as usize * 2);
    let u = a.zeroed(max_rows * sw as usize * 2);
    let hn = a.noise(max_rows * sw as usize * 2, 63);
    let x = a.zeroed(max_rows * hidden as usize * 2);
    for rows in [1u32, 2, 4, 8] {
        let ap = MixActParams {
            x: 0,
            parts,
            a: act,
            beta,
            rows,
            rank,
            inject,
            streams,
            x_stride: width,
            a_stride: rank,
            beta_stride: inject,
            splits,
            part_rows: rows,
            reserved: 0,
        };
        let op = MixOutParams {
            u,
            hn,
            x,
            rows,
            streams,
            hidden,
            u_stride: sw,
            hn_stride: sw,
            x_stride: hidden,
        };
        let weight = |i: usize| pool + ((i % copies) * w_bytes) as u64;
        let fused = |i: usize| MixerUpParams {
            act: MixActParams { a: 0, ..ap },
            out: MixOutParams { u: 0, ..op },
            w: weight(i),
        };
        // SAFETY: `rows` rows of the parts, β, the block input and the streams; the up
        // weight a copy inside the pool.
        let us_fused = replayed(&q4, it, 20, &mut |i| {
            ok(unsafe { q4.q4_mixer_up(&fused(i)) })
        });
        let us_three = replayed(&q4, it, 20, &mut |i| {
            let p = LinearParams {
                x: act,
                w: weight(i),
                out: u,
                rows,
                n: sw,
                k: rank,
                x_stride: rank,
                out_stride: sw,
                out_f32: 0,
            };
            // SAFETY: as above, with the activations and the projection's rows between.
            unsafe {
                ok(q4.q4_mix_act(&ap));
                ok(q4.q4_gemm_bf16(&p, kind));
                ok(q4.q4_mix_out(&op));
            }
        });
        for (path, us) in [("fused", us_fused), ("three", us_three)] {
            println!(
                "{{\"bench\":\"q4_mixer_up\",\"path\":\"{path}\",\"rows\":{rows},\"kind\":\"{kind:?}\",\"roofline_us\":{:.2},\"us\":{us:.2}}}",
                w_bytes as f64 / 6.5e6
            );
        }
    }
}

/// One DeltaNet layer's work around its recurrence at the released shapes (16 key heads,
/// 32 value heads of 128), laid out as a step lays it out: `runs` rows of `n` new
/// positions each, every row's three convolution history rows from a state image and
/// its new rows from the projection's BF16 output (12,352 wide), staged and prepared by
/// `q4_dn_in`; then `q4_dn_out`'s gated norm of every new position (no state is kept, so
/// no copies). Each form launched from its module (`"kernel"`: `heads`, a block a
/// (position, key head) and a warp a (row, head), or `vec`, the vector forms; `"form"`:
/// `exact`, `fast`), 20 launches a replayed graph, the status checked after.
fn dn_steps(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let dn = Qwen4Dn::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let module = KernelModule::load(gpu, dir, "qwen4_dn").unwrap_or_else(|e| fail(e));
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));
    let (kh, vh) = DN_HEADS;
    let (cd, vdim, ab) = (CONV_DIM, (vh * KEY_DIM) as usize, 2 * vh as usize);
    let proj_n = cd + vdim + ab;
    // The step's buffers' indices, as the executor's.
    let (c_states, c_conv, c_new, pad) = (0u32, 3u32, 4u32, 7usize);
    let (a_staged, a_new) = (1u32, 2u32);
    for (runs, n) in [
        (1u32, 1u32),
        (2, 1),
        (4, 1),
        (8, 1),
        (16, 1),
        (1, 4),
        (64, 1),
        (128, 1),
        (256, 1),
        (64, 4),
        (128, 4),
        (1, 575),
        (128, 6),
        (128, 8),
        (128, 12),
        (8, 256),
    ] {
        let mut a = Arena {
            d: &q4,
            keep: Vec::new(),
        };
        let t = (runs * n) as usize;
        let conv_rows = t + 3 * runs as usize;
        let proj = a.noise(t * proj_n * 2, 51);
        let states = a.noise(3 * runs as usize * cd * 4, 52);
        let conv = a.zeroed(conv_rows * cd * 4);
        let staged_ab = a.zeroed(t * ab * 4);
        let pad_rows = 4usize;
        let pad_at = a.zeroed(pad_rows * cd * 4);
        let (mut conv_items, mut ab_items, mut window) = (Vec::new(), Vec::new(), Vec::new());
        let mut cv = 0u32;
        for r in 0..runs {
            for j in 0..3 {
                conv_items.push((c_states, 3 * r + j, c_conv, cv + j));
            }
            for j in 0..n {
                conv_items.push((c_new, r * n + j, c_conv, cv + 3 + j));
                ab_items.push((a_new, r * n + j, a_staged, r * n + j));
                window.push(cv + j);
            }
            cv += 3 + n;
        }
        let mut group =
            |items: &[(u32, u32, u32, u32)], width: usize, bufs: &[(usize, u64, u64)]| {
                let col = |f: fn(&(u32, u32, u32, u32)) -> u32| {
                    bytes_of(&items.iter().map(f).collect::<Vec<u32>>())
                };
                let mut g = CopyGroup {
                    src_buf: a.put(&col(|x| x.0)),
                    src_row: a.put(&col(|x| x.1)),
                    dst_buf: a.put(&col(|x| x.2)),
                    dst_row: a.put(&col(|x| x.3)),
                    width: u32::try_from(width).unwrap_or_else(|_| fail("width")),
                    items: u32::try_from(items.len()).unwrap_or_else(|_| fail("items")),
                    ..CopyGroup::default()
                };
                for &(i, addr, rows) in bufs.iter().chain(&[(pad, pad_at, pad_rows as u64)]) {
                    assert!(i < COPY_BUFFERS);
                    g.buf[i] = addr;
                    g.rows[i] = rows;
                }
                g
            };
        let t64 = t as u64;
        let conv_g = group(
            &conv_items,
            cd,
            &[
                (c_states as usize, states, 3 * u64::from(runs)),
                (c_conv as usize, conv, conv_rows as u64),
                (c_new as usize, proj, t64),
            ],
        );
        let ab_g = group(
            &ab_items,
            ab,
            &[
                (a_staged as usize, staged_ab, t64),
                (a_new as usize, proj + ((cd + vdim) * 2) as u64, t64),
            ],
        );
        let status = a.zeroed(4);
        let o = a.noise(t * vdim * 4, 53);
        let identity: Vec<u32> = (0..u32::try_from(t).unwrap_or(0)).collect();
        let stride = u32::try_from(proj_n).unwrap_or_else(|_| fail("stride"));
        let p_in = DnInParams {
            prep: DnPrepParams {
                conv_in: 0,
                window: a.put(&bytes_of(&window)),
                ab: 0,
                conv_w: a.noise(cd * 4 * 4, 54),
                exp_a_log: a.noise(vh as usize * 4, 55),
                dt_bias: a.noise(vh as usize * 4, 56),
                q: a.zeroed(t * (kh * KEY_DIM) as usize * 4),
                k: a.zeroed(t * (kh * KEY_DIM) as usize * 4),
                v: a.zeroed(t * vdim * 4),
                beta: a.zeroed(t * vh as usize * 4),
                alpha: a.zeroed(t * vh as usize * 4),
                positions: u32::try_from(t).unwrap_or_else(|_| fail("positions")),
                k_heads: kh,
                v_heads: vh,
                k_dim: KEY_DIM,
                v_dim: KEY_DIM,
                reserved: 0,
            },
            conv: DnRows {
                g: conv_g,
                half: c_new,
                stride,
                staged: c_conv,
                reserved: 0,
            },
            ab: DnRows {
                g: ab_g,
                half: a_new,
                stride,
                staged: a_staged,
                reserved: 0,
            },
            status,
        };
        let p_out = DnOutParams {
            copy: CopyParams {
                status,
                ..CopyParams::default()
            },
            norm: DnNormParams {
                o,
                z: proj + (cd * 2) as u64,
                weight: a.noise(vdim * 4, 57),
                out: a.zeroed(t * vdim * 4),
                rows: u32::try_from(t).unwrap_or_else(|_| fail("rows")),
                v_heads: vh,
                v_dim: KEY_DIM,
                z_stride: stride,
                eps: 1e-6,
                reserved: 0,
            },
            o_rows: a.put(&bytes_of(&identity)),
            o_count: t64,
        };
        for (kernel, form) in [
            ("heads", "exact"),
            ("heads", "fast"),
            ("vec", "exact"),
            ("vec", "fast"),
        ] {
            let (fast, vec) = (form == "fast", kernel == "vec");
            // SAFETY: every array above at its step's counts; every item names a row of
            // its buffer.
            let us_in = replayed(&q4, it, 20, &mut |_| unsafe {
                ok(match (vec, fast) {
                    (false, false) => dn.dn_in_heads(gpu, &p_in),
                    (false, true) => dn.dn_in_heads_fast(gpu, &p_in),
                    (true, false) => dn.dn_in_vec(gpu, &p_in),
                    (true, true) => dn.dn_in_vec_fast(gpu, &p_in),
                });
            });
            // SAFETY: as above; `o_rows` names rows of `o`.
            let us_out = replayed(&q4, it, 20, &mut |_| unsafe {
                ok(match (vec, fast) {
                    (false, false) => dn.dn_out_warps(gpu, &p_out),
                    (false, true) => dn.dn_out_warps_fast(gpu, &p_out),
                    (true, false) => dn.dn_out_vec(gpu, &p_out),
                    (true, true) => dn.dn_out_vec_fast(gpu, &p_out),
                });
            });
            let mut st = [0u8; 4];
            // SAFETY: the status word.
            ok(unsafe { q4.download(status, &mut st) });
            if st != [0; 4] {
                fail(format!("dn steps: status {:#x}", u32::from_le_bytes(st)));
            }
            for (bench, us) in [("q4_dn_in", us_in), ("q4_dn_out", us_out)] {
                println!(
                    "{{\"bench\":\"{bench}\",\"kernel\":\"{kernel}\",\"form\":\"{form}\",\"runs\":{runs},\"positions\":{n},\"rows\":{t},\"us\":{us:.2}}}"
                );
            }
        }
        // Measure both coalesced launch shapes independently of the production
        // threshold, so their crossover remains visible at every serving rung.
        for (kernel, heads, entry) in [
            ("channels", 4, "eidola_qwen4_dn_in_vec"),
            ("wide", 8, "eidola_qwen4_dn_in_vec_wide"),
        ] {
            for (form, suffix) in [("exact", ""), ("fast", "_fast")] {
                let entry = module
                    .kernel(&format!("{entry}{suffix}"))
                    .unwrap_or_else(|e| fail(e));
                let grid = [
                    p_in.prep.positions * (kh / heads)
                        + p_in.conv.g.items
                        + p_in.prep.positions.max(p_in.ab.g.items).div_ceil(8),
                    1,
                    1,
                ];
                let us = replayed(&q4, it, 20, &mut |_| {
                    let param = &p_in as *const DnInParams as *mut std::ffi::c_void;
                    // SAFETY: the fixed released geometry, aligned weights and
                    // per-form grid match the entry; all arrays stay live.
                    ok(unsafe { entry.launch_dependent(gpu.stream(), grid, &mut [param]) });
                });
                let mut st = [0u8; 4];
                // SAFETY: the status word remains live in the arena.
                ok(unsafe { q4.download(status, &mut st) });
                if st != [0; 4] {
                    fail(format!(
                        "dn input {kernel}: status {:#x}",
                        u32::from_le_bytes(st)
                    ));
                }
                println!(
                    "{{\"bench\":\"q4_dn_in\",\"kernel\":\"{kernel}\",\"form\":\"{form}\",\"runs\":{runs},\"positions\":{n},\"rows\":{t},\"us\":{us:.2}}}"
                );
            }
        }
        for (kernel, heads, entry) in [
            ("model", 8, "eidola_qwen4_dn_out_model"),
            ("wide", 16, "eidola_qwen4_dn_out_wide"),
        ] {
            for (form, suffix) in [("exact", ""), ("fast", "_fast")] {
                let entry = module
                    .kernel(&format!("{entry}{suffix}"))
                    .unwrap_or_else(|e| fail(e));
                let mut grid = dn_out_vec_grid(&p_out).unwrap();
                grid[0] -= p_out.norm.rows * (vh / 8 - vh / heads);
                let us = replayed(&q4, it, 20, &mut |_| {
                    let param = &p_out as *const DnOutParams as *mut std::ffi::c_void;
                    // SAFETY: the released geometry and per-form grid match the
                    // entry; all arrays remain live through the replay.
                    ok(unsafe { entry.launch_dependent(gpu.stream(), grid, &mut [param]) });
                });
                let mut st = [0u8; 4];
                // SAFETY: the status word remains live in the arena.
                ok(unsafe { q4.download(status, &mut st) });
                if st != [0; 4] {
                    fail(format!(
                        "dn output {kernel}: status {:#x}",
                        u32::from_le_bytes(st)
                    ));
                }
                println!(
                    "{{\"bench\":\"q4_dn_out\",\"kernel\":\"{kernel}\",\"form\":\"{form}\",\"runs\":{runs},\"positions\":{n},\"rows\":{t},\"us\":{us:.2}}}"
                );
            }
        }
    }
}

/// A mixed serving step: one 512-token prefill and 63 one-token decodes, no folds or
/// drafts. The prefill and six decodes save a boundary snapshot; the other 57 decodes
/// keep a tail row. Every run saves its live history and recurrence. All buffers and
/// item tables are device allocations, as in `qwen4::program::deltanet`; state images
/// use the released model's full stride, including its other layers and n-gram state.
/// The fixed sources and disjoint destinations keep repeated measurements on the same
/// inputs. The isolated output includes both post-copy groups; the chain exposes the
/// recurrence wait inside an output kernel's profiler interval under dependent launch.
fn dn_serving(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let dn = Qwen4Dn::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let rec = Qwen4DnRec::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let (runs, rows) = (64usize, 575usize);
    let (kh, vh) = DN_HEADS;
    let (cd, vd, ab) = (CONV_DIM, (vh * KEY_DIM) as usize, 2 * vh as usize);
    let proj_n = cd + vd + ab;
    let layer_bytes = (3 * cd + vd * KEY_DIM as usize) * 4;
    let image_stride = (DN_LAYERS * layer_bytes + 9 * 8192 * 4 + 4).next_multiple_of(cd * 4);
    let rpi = image_stride / (cd * 4);
    let tail_ring = 15usize;
    let conv_rows = rows + 3 * runs;
    // Buffer numbers and row strides match the planner's copy groups. Separate source
    // images preserve the same inputs over graph replays; destinations retain the
    // production image stride and slot order.
    let (c_states, c_live, c_tail, c_conv, c_new, c_zero) = (0, 1, 2, 3, 4, 5);
    let (a_tail, a_staged, a_new) = (0, 1, 2);
    let source = a.zeroed(runs * image_stride);
    let live = a.zeroed(runs * image_stride);
    let states = a.zeroed(8 * image_stride);
    let zero = a.zeroed(3 * cd * 4);
    let tails_conv = a.zeroed(runs * tail_ring * cd * 4);
    let tails_ab = a.zeroed(runs * tail_ring * ab * 4);
    let conv = a.zeroed(conv_rows * cd * 4);
    let staged_ab = a.zeroed(rows * ab * 4);
    let proj = a.noise(rows * proj_n * 2, 61);
    let mut stage_conv = Vec::new();
    let mut stage_ab = Vec::new();
    let mut post_conv = Vec::new();
    let mut post_ab = Vec::new();
    let mut window = Vec::new();
    let mut seqs = Vec::new();
    let (mut cv, mut row) = (0usize, 0usize);
    for r in 0..runs {
        let n = if r == 0 { 512 } else { 1 };
        let snapshot = r < 7;
        // Prefill at zero; six decodes finish a 16-position block, the rest at 13.
        let pos = if r == 0 {
            0
        } else if snapshot {
            15
        } else {
            12
        };
        for j in 0..3 {
            stage_conv.push((
                if r == 0 { c_zero } else { c_live },
                w32(if r == 0 { j } else { r * rpi + j }),
                c_conv,
                w32(cv + j),
            ));
        }
        for j in 0..n {
            stage_conv.push((c_new, w32(row + j), c_conv, w32(cv + 3 + j)));
            stage_ab.push((a_new, w32(row + j), a_staged, w32(row + j)));
            window.push(w32(cv + j));
        }
        if snapshot {
            for j in 0..3 {
                post_conv.push((c_conv, w32(cv + n + j), c_states, w32((r + 1) * rpi + j)));
            }
        }
        for j in 0..3 {
            post_conv.push((c_conv, w32(cv + n + j), c_live, w32(r * rpi + j)));
        }
        if !snapshot {
            let ti = w32(r * tail_ring + pos % tail_ring);
            post_conv.push((c_conv, w32(cv + 3), c_tail, ti));
            post_ab.push((a_staged, w32(row), a_tail, ti));
        }
        let mut seq = DnSeq {
            src: if r == 0 {
                0
            } else {
                source + (r * image_stride) as u64
            },
            live: live + (r * image_stride) as u64,
            first: w32(row),
            count: w32(n),
            out_from: 0,
            live_after: w32(n),
            writes: u32::from(snapshot),
            ..DnSeq::default()
        };
        if snapshot {
            seq.write_after[0] = w32(n);
            seq.write_dst[0] = states + ((r + 1) * image_stride) as u64;
        }
        seqs.push(seq);
        cv += 3 + n;
        row += n;
    }
    assert_eq!(
        (
            stage_conv.len(),
            stage_ab.len(),
            post_conv.len(),
            post_ab.len()
        ),
        (767, 575, 270, 57)
    );
    let conv_bufs = [
        (states, (8 * rpi) as u64),
        (source, (runs * rpi) as u64),
        (tails_conv, (runs * tail_ring) as u64),
        (conv, conv_rows as u64),
        (proj, rows as u64),
        (zero, 3),
    ];
    let ab_bufs = [
        (tails_ab, (runs * tail_ring) as u64),
        (staged_ab, rows as u64),
        (proj + ((cd + vd) * 2) as u64, rows as u64),
    ];
    let mut group = |items: &[(u32, u32, u32, u32)], width, bufs: &[(u64, u64)]| {
        let col = |f: fn(&(u32, u32, u32, u32)) -> u32| {
            bytes_of(&items.iter().map(f).collect::<Vec<_>>())
        };
        let mut g = CopyGroup {
            src_buf: a.put(&col(|x| x.0)),
            src_row: a.put(&col(|x| x.1)),
            dst_buf: a.put(&col(|x| x.2)),
            dst_row: a.put(&col(|x| x.3)),
            width: w32(width),
            items: w32(items.len()),
            ..CopyGroup::default()
        };
        for (i, &(addr, rows)) in bufs.iter().enumerate() {
            g.buf[i] = addr;
            g.rows[i] = rows;
        }
        g
    };
    let conv_g = group(&stage_conv, cd, &conv_bufs);
    let ab_g = group(&stage_ab, ab, &ab_bufs);
    let mut post_bufs = conv_bufs;
    post_bufs[c_live as usize].0 = live;
    let post_c = group(&post_conv, cd, &post_bufs);
    let post_a = group(&post_ab, ab, &ab_bufs);
    let status = a.zeroed(4);
    let prep = DnPrepParams {
        window: a.put(&bytes_of(&window)),
        conv_w: a.noise(cd * 4 * 4, 62),
        exp_a_log: a.put(&bytes_of(&vec![1.0f32; vh as usize])),
        dt_bias: a.zeroed(vh as usize * 4),
        q: a.zeroed(rows * (kh * KEY_DIM) as usize * 4),
        k: a.zeroed(rows * (kh * KEY_DIM) as usize * 4),
        v: a.zeroed(rows * vd * 4),
        beta: a.zeroed(rows * vh as usize * 4),
        alpha: a.zeroed(rows * vh as usize * 4),
        positions: w32(rows),
        k_heads: kh,
        v_heads: vh,
        k_dim: KEY_DIM,
        v_dim: KEY_DIM,
        ..DnPrepParams::default()
    };
    let p_in = DnInParams {
        prep,
        conv: DnRows {
            g: conv_g,
            half: c_new,
            stride: w32(proj_n),
            staged: c_conv,
            reserved: 0,
        },
        ab: DnRows {
            g: ab_g,
            half: a_new,
            stride: w32(proj_n),
            staged: a_staged,
            reserved: 0,
        },
        status,
    };
    let p_rec = DnRecParams {
        seqs: a.put(&bytes_of(&seqs)),
        q: prep.q,
        k: prep.k,
        v: prep.v,
        beta: prep.beta,
        alpha: prep.alpha,
        out: a.zeroed(rows * vd * 4),
        state_offset: (3 * cd * 4) as u64,
        seq_count: w32(runs),
        k_heads: kh,
        v_heads: vh,
        k_dim: KEY_DIM,
        v_dim: KEY_DIM,
        reserved: 0,
    };
    let mut copy = CopyParams {
        groups: 2,
        status,
        ..CopyParams::default()
    };
    copy.group[0] = post_c;
    copy.group[1] = post_a;
    let p_out = DnOutParams {
        copy,
        norm: DnNormParams {
            o: p_rec.out,
            z: proj + (cd * 2) as u64,
            weight: a.put(&bytes_of(&[1.0f32; KEY_DIM as usize])),
            out: a.zeroed(rows * vd * 2),
            rows: w32(rows),
            v_heads: vh,
            v_dim: KEY_DIM,
            z_stride: w32(proj_n),
            eps: 1e-6,
            reserved: 0,
        },
        o_rows: a.put(&bytes_of(&(0..w32(rows)).collect::<Vec<_>>())),
        o_count: rows as u64,
    };
    assert_eq!(dn_in_vec_grid(&p_in).unwrap(), [3642, 1, 1]);
    assert_eq!(dn_out_vec_grid(&p_out).unwrap(), [2627, 1, 1]);
    let mut copies = p_out;
    copies.norm.rows = 0;
    let mut norm = p_out;
    norm.copy.groups = 0;
    for part in ["in", "rec", "out", "out_copies", "out_norm", "chain"] {
        // SAFETY: all item rows, sequence state images and outputs above are allocated
        // for the released widths; each read follows its producer on the same stream.
        let us = replayed(&q4, it, 20, &mut |_| unsafe {
            match part {
                "in" => ok(dn.dn_in_vec_fast(gpu, &p_in)),
                "rec" => ok(rec.rec(gpu, &p_rec)),
                "out" => ok(dn.dn_out_vec_fast(gpu, &p_out)),
                "out_copies" => ok(dn.dn_out_vec_fast(gpu, &copies)),
                "out_norm" => ok(dn.dn_out_vec_fast(gpu, &norm)),
                _ => {
                    ok(dn.dn_in_vec_fast(gpu, &p_in));
                    ok(rec.rec(gpu, &p_rec));
                    ok(dn.dn_out_vec_fast(gpu, &p_out));
                }
            }
        });
        let mut st = [0u8; 4];
        // SAFETY: the allocated status word, read after the timed launches drain.
        ok(unsafe { q4.download(status, &mut st) });
        if st != [0; 4] {
            fail(format!("dn serving: status {:#x}", u32::from_le_bytes(st)));
        }
        println!(
            "{{\"bench\":\"q4_dn_serving\",\"part\":\"{part}\",\"form\":\"fast\",\"runs\":{runs},\"rows\":{rows},\"prefill\":512,\"stage_conv\":767,\"stage_ab\":575,\"post_conv\":270,\"post_ab\":57,\"us\":{us:.2}}}"
        );
    }
}

/// Chains of one-row GEMMs, 80 a graph: per launch, the shared f32 BF16 instance
/// launched plainly and Qwen4's build of it launched dependent, at three weight shapes
/// (each launch its own weight copy, out of cache), alone and after a small Qwen4 kernel
/// each.
fn gemm_chain(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let shared =
        KernelModule::load(gpu, dir, GemmKind::Bf16.kernel().0).unwrap_or_else(|e| fail(e));
    let own = KernelModule::load(gpu, dir, BF16_IMAGE).unwrap_or_else(|e| fail(e));
    let plain = Gemm::from_module(GemmKind::Bf16, &shared).unwrap_or_else(|e| fail(e));
    let dependent =
        Gemm::dependent_from_module(GemmKind::Bf16, &own, BF16_IMAGE).unwrap_or_else(|e| fail(e));
    let late =
        Gemm::dependent_from_entry(GemmKind::Bf16, &own, BF16_IMAGE, BF16_UNPREFETCHED_ENTRY)
            .unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let pool_bytes = 320usize << 20;
    let pool = a.noise(pool_bytes, 41);
    let x = a.noise(8192 * 2, 42);
    let out = a.zeroed(8192 * 4);
    let wp = DnWidenParams {
        a_log: a.noise(128 * 2, 43),
        dt_bias: a.noise(128 * 2, 44),
        exp_a_log: a.zeroed(128 * 4),
        dt_bias_f32: a.zeroed(128 * 4),
        heads: 128,
        reserved: 0,
    };
    let rp = RouteParams {
        logits: a.noise(1288 * 2, 45),
        experts: a.zeroed(8 * 4),
        weights: a.zeroed(8 * 4),
        rows: 1,
        num_experts: 256,
        top_k: 8,
        logits_stride: 1288,
        norm_topk: 1,
        reserved: 0,
    };
    let ok = |r: eidola_engine_cuda::Result<()>| r.unwrap_or_else(|e| fail(e));
    for (name, n, k) in [
        ("mixer_out", 8192u32, 256u32),
        ("shared_down", 2048, 512),
        ("moe_in", 1288, 2048),
        ("dn_out", 2048, 4096),
    ] {
        let w_bytes = (n as usize * k as usize * 2).next_multiple_of(256);
        let copies = pool_bytes / w_bytes;
        for (pdl, prefetch, gemm) in [
            (false, false, &plain),
            (true, false, &late),
            (true, true, &dependent),
        ] {
            for between in ["none", "dn_widen", "route"] {
                let us = replayed(&q4, it, 80, &mut |i| {
                    let args = GemmArgs {
                        m: 1,
                        n,
                        k,
                        a: x,
                        b: pool + ((i % copies) * w_bytes) as u64,
                        d: out,
                        sfa: 0,
                        sfb: 0,
                        alpha: 1.0,
                    };
                    match between {
                        // SAFETY: 128 values of each widened.
                        "dn_widen" => ok(unsafe { q4.q4_dn_widen(&wp) }),
                        // SAFETY: one row of logits, its experts and weights.
                        "route" => ok(unsafe { q4.q4_route(&rp) }),
                        _ => {}
                    }
                    // SAFETY: one row of x, a weight copy inside the pool, one row out.
                    ok(unsafe { gemm.launch(gpu, &args) });
                });
                println!(
                    "{{\"bench\":\"gemm_chain\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"pdl\":{pdl},\"prefetch\":{prefetch},\"between\":\"{between}\",\"us_per_gemm\":{us:.2}}}"
                );
            }
        }
    }
}

/// The MoE activation and quantisation at the released intermediate width and top
/// eight routing, with every launch replayed as it is in a serving step.
fn moe_quant(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let moe = Qwen4Moe::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let status = a.zeroed(4);
    for rows in FORM_ROWS {
        if std::env::var("BENCH_ROWS").is_ok_and(|v| v.parse() != Ok(rows)) {
            continue;
        }
        let pairs = rows * 8;
        let m_pad = pairs.next_multiple_of(128);
        let row_of: Vec<i32> = (0..pairs)
            .map(|i| i32::try_from((i * 7) % pairs).unwrap())
            .collect();
        let p = SwigluQuantParams {
            gu: a.noise((m_pad * 1024) as usize * 2, 63),
            row_of: a.put(&bytes_of(&row_of)),
            codes: a.zeroed((m_pad * 512) as usize),
            scales: a.zeroed((m_pad * 4) as usize * 4),
            status,
            pairs,
            inter: 512,
            gu_stride: 1024,
            m_pad,
        };
        for fast in [false, true] {
            // SAFETY: every pair, input row, code and scale is allocated above.
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                (if fast {
                    moe.swiglu_quant_fast(gpu, &p)
                } else {
                    moe.swiglu_quant(gpu, &p)
                })
                .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"q4_swiglu_quant\",\"rows\":{rows},\"pairs\":{pairs},\"fast\":{fast},\"us\":{us:.2}}}"
            );
        }
    }
}

/// Recurrence launches at 128 seats with the production state-image stride. The
/// prefill-containing shape fills 2,048 target rows beside decode verification runs;
/// fold positions are staged before their four outputs, without extra state reloads.
fn dn_rows(dir: &KernelDir, it: u32, entry: Option<&str>) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let rec = Qwen4DnRec::load(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    let module = KernelModule::load(gpu, dir, Qwen4DnRec::IMAGE).unwrap_or_else(|e| fail(e));
    let selected = entry.map(|name| module.kernel(name).unwrap_or_else(|e| fail(e)));
    let (kh, vh) = DN_HEADS;
    let layer_bytes = (3 * CONV_DIM + (vh * KEY_DIM * KEY_DIM) as usize) * 4;
    let stride = (DN_LAYERS * layer_bytes + 9 * 8192 * 4 + 4).next_multiple_of(CONV_DIM * 4);
    let source = a.zeroed(128 * stride);
    let live = a.zeroed(128 * stride);
    let positions = 2432usize;
    let q = a.zeroed(positions * (kh * KEY_DIM) as usize * 4);
    let k = a.zeroed(positions * (kh * KEY_DIM) as usize * 4);
    let v = a.zeroed(positions * (vh * KEY_DIM) as usize * 4);
    let alpha = a.put(&bytes_of(&vec![0.99f32; positions * vh as usize]));
    let beta = a.put(&bytes_of(&vec![0.5f32; positions * vh as usize]));
    let out = a.zeroed(positions * (vh * KEY_DIM) as usize * 4);
    for (rows, drafted, prefill) in [
        (128usize, false, false),
        (512, true, false),
        (2048, true, true),
    ] {
        let mut first = 0usize;
        let seqs: Vec<DnSeq> = (0..128usize)
            .map(|r| {
                let n = if prefill && r < 3 {
                    512
                } else if prefill && r == 3 {
                    16
                } else if drafted {
                    4
                } else {
                    1
                };
                let fold = if drafted && !(prefill && r < 4) { 3 } else { 0 };
                let s = DnSeq {
                    src: source + (r * stride) as u64,
                    live: live + (r * stride) as u64,
                    first: w32(first),
                    count: w32(fold + n),
                    out_from: w32(fold),
                    live_after: w32(if fold > 0 { fold + 1 } else { n }),
                    ..DnSeq::default()
                };
                first += fold + n;
                s
            })
            .collect();
        assert!(first <= positions);
        let p = DnRecParams {
            seqs: a.put(&bytes_of(&seqs)),
            q,
            k,
            v,
            alpha,
            beta,
            out,
            state_offset: (3 * CONV_DIM * 4) as u64,
            seq_count: 128,
            k_heads: kh,
            v_heads: vh,
            k_dim: KEY_DIM,
            v_dim: KEY_DIM,
            reserved: 0,
        };
        if let Some(kernel) = &selected {
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                // SAFETY: this entry uses the recurrence ABI and the allocated arrays.
                kernel
                    .launch_dependent(
                        gpu.stream(),
                        eidola_engine_cuda::deltanet::dn_rec_grid(&p).unwrap_or_else(|e| fail(e)),
                        &mut [std::ptr::from_ref(&p).cast_mut().cast::<std::ffi::c_void>()],
                    )
                    .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"q4_dn_rows\",\"rows\":{rows},\"positions\":{first},\"entry\":\"{}\",\"us\":{us:.2}}}",
                entry.unwrap_or_default()
            );
            continue;
        }
        for short in [false, true] {
            // SAFETY: all rows and state images named by the descriptors are allocated.
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                (if short {
                    rec.rec_short(gpu, &p)
                } else {
                    rec.rec(gpu, &p)
                })
                .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"q4_dn_rows\",\"rows\":{rows},\"positions\":{first},\"drafted\":{drafted},\"short\":{short},\"us\":{us:.2}}}"
            );
        }
    }
}

/// Raw-key writes and group compression at the released index dimension,
/// group size, block size and layer stride. A decode closes one group per row;
/// prefill rows share their block and close one group per four positions.
fn index_prepare(dir: &KernelDir, it: u32) {
    use eidola_engine_cuda::qwen4::abi::IndexKeyParams;
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let module = KernelModule::load(gpu, dir, Qwen4Index::IMAGE).unwrap_or_else(|e| fail(e));
    let reference = module
        .kernel("eidola_qwen4_index_compress_reference")
        .unwrap_or_else(|e| fail(e));
    let index = Qwen4Index::from_module(module).unwrap_or_else(|e| fail(e));
    for rows in [1u32, 128, 512, 2048] {
        for prefill in [false, true] {
            let mut a = Arena {
                d: &q4,
                keep: Vec::new(),
            };
            let blocks = if prefill { rows.div_ceil(256) } else { rows };
            let positions: Vec<u32> = (0..rows)
                .map(|r| if prefill { r % 256 } else { 3 })
                .collect();
            let row_table: Vec<u32> = (0..rows)
                .map(|r| if prefill { r / 256 } else { r })
                .collect();
            let tables: Vec<i32> = (0..blocks)
                .map(|r| i32::try_from(blocks - r - 1).unwrap())
                .collect();
            let p = IndexKeyParams {
                raw: a.put(&bytes_of(&vec![0x3e80u16; rows as usize * 128])),
                x: a.put(&bytes_of(&vec![
                    0x3e80u16;
                    blocks as usize * 10 * 320 * 128
                ])),
                tables: a.put(&bytes_of(&tables)),
                positions: a.put(&bytes_of(&positions)),
                norm: a.put(&bytes_of(&[1.0f32; 128])),
                rope_cos: a.put(&bytes_of(&vec![1.0f32; 256 * 128])),
                rope_sin: a.put(&bytes_of(&vec![0.0f32; 256 * 128])),
                status: a.zeroed(4),
                rows,
                dim: 128,
                raw_stride: 128,
                table_stride: 1,
                layer: 2,
                layers: 10,
                block_size: 256,
                group: 4,
                rotary: 64,
                eps: 1e-6,
                row_table: a.put(&bytes_of(&row_table)),
            };
            for part in ["raw", "compress_reference", "compress"] {
                // SAFETY: every parameter refers to a live allocation in this arena.
                let us = replayed(&q4, it, 20, &mut |_| unsafe {
                    match part {
                        "raw" => index.index_raw(gpu, &p),
                        "compress" => index.index_compress(gpu, &p),
                        _ => reference.launch_dependent(
                            gpu.stream(),
                            [rows.div_ceil(128), 1, 1],
                            &mut [std::ptr::from_ref(&p).cast_mut().cast::<std::ffi::c_void>()],
                        ),
                    }
                    .unwrap_or_else(|e| fail(e));
                });
                println!(
                    "{{\"bench\":\"q4_index_prepare\",\"part\":\"{part}\",\"rows\":{rows},\"prefill\":{prefill},\"us\":{us:.2}}}"
                );
            }
        }
    }
}

/// The merge alone at the fixed list partitions and serving row counts.
fn attention_merge(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let module = KernelModule::load(gpu, dir, fa2_d256::IMAGE).unwrap_or_else(|e| fail(e));
    let symbol = &module
        .cubin()
        .entry_for_meta("eidola_fa2_merge_states_bf16_d256_meta")
        .unwrap()
        .symbol;
    let old = module.kernel(symbol).unwrap_or_else(|e| fail(e));
    let new = module
        .kernel("eidola_fa2_merge_direct_bf16_d256")
        .unwrap_or_else(|e| fail(e));
    for rows in [1u32, 128, 512, 2048] {
        for parts in [1u32, 4, 9, 17] {
            let mut a = Arena {
                d: &q4,
                keep: Vec::new(),
            };
            let heads = 16u32;
            let values = a.put(&bytes_of(&vec![
                0x3e80u16;
                (rows * parts * heads * 256) as usize
            ]));
            let scores = a.put(&bytes_of(&vec![0.5f32; (rows * parts * heads) as usize]));
            let indptr = a.put(&bytes_of(
                &(0..=rows).map(|r| r * parts).collect::<Vec<_>>(),
            ));
            let out = a.zeroed((rows * heads * 256 * 2) as usize);
            for (name, kernel) in [("reference", &old), ("direct", &new)] {
                // SAFETY: the argument arrays cover all named partials and rows.
                let us = replayed(&q4, it, 20, &mut |_| unsafe {
                    eidola_engine_cuda::launch!(
                        gpu,
                        kernel,
                        [(rows * heads).min(592), 1, 1],
                        values,
                        scores,
                        indptr,
                        out,
                        0u64,
                        rows,
                        0u64,
                        heads
                    )
                    .unwrap_or_else(|e| fail(e));
                });
                println!(
                    "{{\"bench\":\"attention_merge\",\"form\":\"{name}\",\"rows\":{rows},\"parts\":{parts},\"us\":{us:.2}}}"
                );
            }
        }
    }
}

/// Greedy probability writes at the released vocabulary and drafted row counts.
fn sample_norm(dir: &KernelDir, it: u32) {
    use eidola_engine_cuda::qwen_sampler::SAMPLE_WORK_ROW;
    use eidola_engine_cuda::sampler::SampleRow;
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let module = KernelModule::load(gpu, dir, "qwen_sampling").unwrap_or_else(|e| fail(e));
    let n = 248_320u32;
    for rows in [1u32, 128, 512, 2048] {
        let mut a = Arena {
            d: &q4,
            keep: Vec::new(),
        };
        let params = a.put(&bytes_of(&vec![SampleRow::default(); rows as usize]));
        let probs = a.zeroed(n as usize * rows as usize * 8);
        let work = a.zeroed(
            (SAMPLE_WORK_ROW + eidola_engine_cuda::qwen_sampler::PICK_WORK_ROW) * rows as usize,
        );
        for name in [
            "eidola_qwen_sample_norm_reference",
            "eidola_qwen_sample_norm",
        ] {
            let kernel = module.kernel(name).unwrap_or_else(|e| fail(e));
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                // SAFETY: every row, probability and work record is allocated.
                eidola_engine_cuda::launch!(
                    gpu,
                    kernel,
                    [n.div_ceil(1024), rows, 1],
                    n,
                    params,
                    probs,
                    work
                )
                .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"sample_norm\",\"rows\":{rows},\"n\":{n},\"entry\":\"{name}\",\"us\":{us:.2}}}"
            );
        }
    }
}

/// Router selection with its production logit stride and eight experts per row.
fn router(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let module = KernelModule::load(gpu, dir, "qwen4_moe").unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    for rows in [1u32, 128, 512, 2048] {
        let p = RouteParams {
            logits: a.noise(rows as usize * 1288 * 2, 11),
            experts: a.zeroed(rows as usize * 8 * 4),
            weights: a.zeroed(rows as usize * 8 * 4),
            rows,
            num_experts: 256,
            top_k: 8,
            logits_stride: 1288,
            norm_topk: 1,
            reserved: 0,
        };
        for name in ["eidola_qwen4_route_reference", "eidola_qwen4_route"] {
            let kernel = module.kernel(name).unwrap_or_else(|e| fail(e));
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                // SAFETY: all logit, selected-expert and weight rows are allocated.
                kernel
                    .launch_dependent(
                        gpu.stream(),
                        [rows, 1, 1],
                        &mut [std::ptr::from_ref(&p).cast_mut().cast::<std::ffi::c_void>()],
                    )
                    .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"router\",\"rows\":{rows},\"entry\":\"{name}\",\"us\":{us:.2}}}"
            );
        }
    }
}

/// Sparse-index scoring at short and long serving contexts with shared row tables.
fn index_score(dir: &KernelDir, it: u32) {
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let module = KernelModule::load(gpu, dir, "qwen4_index").unwrap_or_else(|e| fail(e));
    for rows in [128u32, 512, 2048] {
        for groups in [2048u32, 16384] {
            let mut a = Arena {
                d: &q4,
                keep: Vec::new(),
            };
            let seats = if rows == 2048 { 4 } else { 128 };
            let blocks = groups / 64;
            let p = IndexScoreParams {
                q: a.put(&bytes_of(&vec![0x3e80u16; rows as usize * 512])),
                x: a.zeroed(seats as usize * blocks as usize * 10 * 320 * 128 * 2),
                tables: a.put(&bytes_of(
                    &(0..seats * blocks)
                        .map(|i| i32::try_from((i * 37) % (seats * blocks)).unwrap())
                        .collect::<Vec<_>>(),
                )),
                positions: a.put(&bytes_of(&vec![groups * 4 - 1; rows as usize])),
                scores: a.zeroed(rows as usize * groups as usize * 4),
                status: a.zeroed(4),
                rows,
                heads: 4,
                dim: 128,
                q_stride: 512,
                table_stride: blocks,
                layer: 2,
                layers: 10,
                block_size: 256,
                group: 4,
                score_stride: groups,
                root: 128f32.sqrt(),
                budget: 512,
                row_table: a.put(&bytes_of(&(0..rows).map(|r| r % seats).collect::<Vec<_>>())),
            };
            for name in [
                "eidola_qwen4_index_score_groups_reference",
                "eidola_qwen4_index_score_groups",
            ] {
                let kernel = module.kernel(name).unwrap_or_else(|e| fail(e));
                let us = replayed(&q4, it, 20, &mut |_| unsafe {
                    // SAFETY: all queries, group keys, tables, scores and status are allocated.
                    kernel
                        .launch_dependent(
                            gpu.stream(),
                            eidola_engine_cuda::qwen4::kernels::index_score_groups_grid(&p)
                                .unwrap(),
                            &mut [std::ptr::from_ref(&p).cast_mut().cast::<std::ffi::c_void>()],
                        )
                        .unwrap_or_else(|e| fail(e));
                });
                println!(
                    "{{\"bench\":\"index_score\",\"rows\":{rows},\"groups\":{groups},\"entry\":\"{name}\",\"us\":{us:.2}}}"
                );
            }
        }
    }
}

/// Page preparation and stable expert permutation at serving row counts.
fn lists_permute(dir: &KernelDir, it: u32) {
    use eidola_engine_cuda::mimo::engine_ops::{PERMUTE_SCRATCH_WORDS, permute_grid, psum_rows};
    use eidola_engine_cuda::qwen4::abi::ListPagesParams;
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let gpu = q4.gpu();
    let index = KernelModule::load(gpu, dir, "qwen4_index").unwrap_or_else(|e| fail(e));
    let moe = KernelModule::load(gpu, dir, "engine_ops").unwrap_or_else(|e| fail(e));
    for rows in [1u32, 128, 512, 2048] {
        let mut a = Arena {
            d: &q4,
            keep: Vec::new(),
        };
        for page_size in [1u32, 4] {
            let pages = 2052 / page_size;
            let p = ListPagesParams {
                groups: a.put(&bytes_of(
                    &(0..rows * 513)
                        .map(|i| i32::try_from(i % 513).unwrap())
                        .collect::<Vec<_>>(),
                )),
                counts: a.put(&bytes_of(&vec![513u32; rows as usize])),
                positions: a.put(&bytes_of(&vec![2051u32; rows as usize])),
                tables: a.put(&bytes_of(
                    &(0..rows * 9)
                        .map(|i| i32::try_from((i * 37) % (rows * 9)).unwrap())
                        .collect::<Vec<_>>(),
                )),
                indptr: a.put(&bytes_of(
                    &(0..=rows).map(|r| r * pages).collect::<Vec<_>>(),
                )),
                indices: a.zeroed(rows as usize * pages as usize * 4),
                rows,
                list_stride: 513,
                table_stride: 9,
                group: 4,
                key_off: u32::from(page_size == 1),
                page_size,
                block_size: 256,
                layers: 10,
                status: a.zeroed(4),
                row_table: a.put(&bytes_of(&(0..rows).collect::<Vec<_>>())),
            };
            for name in [
                "eidola_qwen4_list_pages_reference",
                "eidola_qwen4_list_pages",
            ] {
                let kernel = index.kernel(name).unwrap_or_else(|e| fail(e));
                let us = replayed(&q4, it, 20, &mut |_| unsafe {
                    // SAFETY: each row's selection, mapped table and page output is allocated.
                    kernel
                        .launch_dependent(
                            gpu.stream(),
                            [rows, 1, 1],
                            &mut [std::ptr::from_ref(&p).cast_mut().cast::<std::ffi::c_void>()],
                        )
                        .unwrap_or_else(|e| fail(e));
                });
                println!(
                    "{{\"bench\":\"list_pages\",\"rows\":{rows},\"page_size\":{page_size},\"entry\":\"{name}\",\"us\":{us:.2}}}"
                );
            }
        }
        let ids = a.put(&bytes_of(
            &(0..rows * 8)
                .map(|i| i32::try_from((i * 37) % 256).unwrap())
                .collect::<Vec<_>>(),
        ));
        let scratch = a.zeroed(PERMUTE_SCRATCH_WORDS * 4);
        let grouped = a.zeroed(256 * 4);
        let row_of = a.zeroed(rows as usize * 8 * 4);
        let grid = permute_grid(rows, 8, w32(psum_rows(rows as usize, 8)), scratch).unwrap();
        let count = moe
            .kernel("eidola_moe_permute_count")
            .unwrap_or_else(|e| fail(e));
        if grid[0] > 1 {
            // SAFETY: the scratch and routed-ID arrays cover every grid block.
            unsafe {
                eidola_engine_cuda::launch!(gpu, count, grid, scratch, ids, rows, 8u32)
                    .unwrap_or_else(|e| fail(e));
            }
        }
        for name in ["eidola_moe_permute_reference", "eidola_moe_permute"] {
            let kernel = moe.kernel(name).unwrap_or_else(|e| fail(e));
            let us = replayed(&q4, it, 20, &mut |_| unsafe {
                // SAFETY: the stable placement arrays and all count records are live.
                eidola_engine_cuda::launch!(
                    gpu, kernel, grid, grouped, row_of, ids, scratch, rows, 8u32
                )
                .unwrap_or_else(|e| fail(e));
            });
            println!(
                "{{\"bench\":\"permutation\",\"rows\":{rows},\"entry\":\"{name}\",\"us\":{us:.2}}}"
            );
        }
    }
}

/// Fixed KV partitions with different numbers of independent persistent CTAs.
fn attention_schedule(dir: &KernelDir, it: u32, only_rows: Option<u32>, only_blocks: Option<u32>) {
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let module = KernelModule::load(&gpu, dir, fa2_d256::IMAGE).unwrap_or_else(|e| fail(e));
    let attn = Fa2D256::from_module(module).unwrap_or_else(|e| fail(e));
    let mem = GpuMemory::new(gpu, dir).unwrap_or_else(|e| fail(e));
    for (rows, queries, keys, page_size, split) in [
        (1u32, 1u32, 2052u32, 4u32, LIST_SPLIT_KEYS),
        (128, 1, 2052, 4, LIST_SPLIT_KEYS),
        (256, 1, 2052, 4, LIST_SPLIT_KEYS),
        (512, 1, 2052, 4, LIST_SPLIT_KEYS),
        (1024, 1, 2052, 4, LIST_SPLIT_KEYS),
        (2048, 1, 2052, 4, LIST_SPLIT_KEYS),
        (512, 1, 2052, 1, LIST_SPLIT_KEYS),
        (2048, 1, 2052, 1, LIST_SPLIT_KEYS),
        (128, 4, 8192, 256, SPLIT_KEYS),
        (32, 64, 8192, 256, SPLIT_KEYS),
    ] {
        if only_rows.is_some_and(|v| v != rows) {
            continue;
        }
        let mut a = Arena {
            d: &mem,
            keep: Vec::new(),
        };
        let pages = keys.div_ceil(page_size);
        let page_elems = page_size * 2 * HEAD_DIM;
        let pool = a.noise(
            rows as usize * pages as usize * page_elems as usize * 4,
            0xfa42,
        );
        let total_rows = rows * queries;
        let row_bytes = (16 * HEAD_DIM * 2) as usize;
        let q = a.noise(total_rows as usize * row_bytes, 0xfa43);
        let o = a.zeroed(total_rows as usize * row_bytes);
        let sink = a.put(&bytes_of(&[f32::NEG_INFINITY; 16]));
        let requests: Vec<AttnRequest> = (0..rows)
            .map(|r| AttnRequest {
                q_start: r * queries,
                qo_len: queries,
                pages: (r * pages..(r + 1) * pages).collect(),
                kv_start: 0,
                kv_len: keys,
            })
            .collect();
        let partial_rows = total_rows * keys.div_ceil(split);
        let caps = PassCaps::with_split_keys(
            Reduction::Split,
            rows,
            queries,
            8,
            page_size,
            pages,
            keys,
            MAX_TILE,
            split,
        )
        .unwrap_or_else(|e| fail(e));
        let plan = HostPlan::with_split_keys(
            &requests,
            8,
            page_size,
            Reduction::Split,
            partial_rows,
            MAX_TILE,
            split,
        )
        .unwrap_or_else(|e| fail(e));
        assert_eq!(plan.passes().len(), 1);
        let words = a.zeroed(64 << 20);
        let (table, view) = pass_words(&plan, 0, &caps, words).unwrap_or_else(|e| fail(e));
        // SAFETY: the table fits its 64 MiB allocation.
        unsafe { mem.upload(words, &bytes_of(&table)) }.unwrap_or_else(|e| fail(e));
        let mut args = Fa2Args {
            view,
            layer: AttnLayer {
                k_base: pool,
                v_base: pool + u64::from(page_elems) * 2,
                k_page_stride: page_elems * 2,
                v_page_stride: page_elems * 2,
                num_kv_heads: 2,
                page_size,
                window_left: -1,
                sink,
            },
            num_qo_heads: 16,
            q,
            o,
            partials: Partials {
                v: a.zeroed(partial_rows as usize * row_bytes),
                s: a.zeroed(partial_rows as usize * 16 * 4),
                rows: partial_rows,
                heads: 16,
            },
            scale: 1.0 / 16.0,
        };
        let mut reference = Vec::new();
        for blocks in [148u32, 296, 592, 1184, 2368, 4736, 9472, 18432] {
            if only_blocks.is_some_and(|v| v != blocks) {
                continue;
            }
            let mut scheduled = caps;
            scheduled.shape.grid = blocks.min(caps.work_items.max(1));
            let (_, view) = pass_words(&plan, 0, &scheduled, words).unwrap_or_else(|e| fail(e));
            args.view = view;
            // SAFETY: every plan index and partial lies in the allocations above.
            let us = replayed(&mem, it, 20, &mut |_| unsafe {
                attn.run(mem.gpu(), &args).unwrap_or_else(|e| fail(e));
            });
            let mut output = vec![0u8; total_rows as usize * row_bytes];
            // SAFETY: the whole output allocation is read after synchronization.
            unsafe { mem.download(o, &mut output) }.unwrap_or_else(|e| fail(e));
            if reference.is_empty() {
                reference = output;
            } else {
                assert!(reference == output, "attention scheduling changed bits");
            }
            let identical = if only_blocks.is_none() {
                "true"
            } else {
                "null"
            };
            let grid = scheduled.shape.grid;
            println!(
                "{{\"bench\":\"fa2_schedule\",\"rows\":{rows},\"queries\":{queries},\"keys\":{keys},\"page_size\":{page_size},\"split\":{split},\"blocks\":{blocks},\"grid\":{grid},\"us\":{us:.2},\"identical\":{identical}}}"
            );
        }
    }
}

/// Replay captured page lists with their original overlap and per-row lengths.
///
/// Each pass runs as the host chooses its staging, or with `LIST_STAGINGS=both` in each
/// 16-row staging. `LIST_COPIES=n` holds `n` copies of the KV pool and walks them in
/// turn, one a launch, so a pass reads its keys and values from device memory rather
/// than from L2 when the copies outgrow it, as a decode step finds them.
fn attention_lists(dir: &KernelDir, path: &str, it: u32) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| fail(e));
    assert_eq!(bytes.len() % 4, 0);
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let rows = words[0] as usize;
    let page_size = words[1];
    let positions = &words[8..8 + rows];
    let indptr = &words[8 + 2 * rows..9 + 3 * rows];
    let indices = &words[9 + 3 * rows..];
    assert_eq!(indices.len(), words[7] as usize);
    let mut remap = std::collections::BTreeMap::new();
    let mut pages = Vec::with_capacity(indices.len());
    for &page in indices {
        let next = u32::try_from(remap.len()).unwrap();
        pages.push(*remap.entry(page).or_insert(next));
    }
    let requests: Vec<AttnRequest> = (0..rows)
        .map(|r| AttnRequest {
            q_start: u32::try_from(r).unwrap(),
            qo_len: 1,
            pages: pages[indptr[r] as usize..indptr[r + 1] as usize].to_vec(),
            kv_start: 0,
            kv_len: eidola_engine_cuda::qwen4::list::list_len(positions[r], words[2], 512),
        })
        .collect();
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    // `LIST_FAMILY_IMAGE=1` replays on the family image (sm_100f) instead of the
    // device's own.
    let module = if std::env::var_os("LIST_FAMILY_IMAGE").is_some() {
        KernelModule::load_from(
            &gpu,
            dir,
            fa2_d256::IMAGE,
            eidola_engine_cuda::ImageSource::Cubin(eidola_engine_cuda::ImageArch::Sm100f),
        )
    } else {
        KernelModule::load(&gpu, dir, fa2_d256::IMAGE)
    }
    .unwrap_or_else(|e| fail(e));
    let attn = Fa2D256::from_module(module).unwrap_or_else(|e| fail(e));
    let mem = GpuMemory::new(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &mem,
        keep: Vec::new(),
    };
    let page_elems = page_size * 2 * HEAD_DIM;
    let copies: usize = std::env::var("LIST_COPIES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    let pools: Vec<u64> = (0..copies)
        .map(|_| a.noise(remap.len() * page_elems as usize * 4, 0xfa42))
        .collect();
    let pool = pools[0];
    let row_bytes = (16 * HEAD_DIM * 2) as usize;
    let partial_rows = u32::try_from(rows).unwrap() * 9;
    let plan = HostPlan::with_split_keys(
        &requests,
        8,
        page_size,
        Reduction::Split,
        partial_rows,
        MAX_TILE,
        LIST_SPLIT_KEYS,
    )
    .unwrap_or_else(|e| fail(e));
    let [pass] = fa2_d256::own_passes(&plan).unwrap()[..] else {
        fail("one list pass")
    };
    let table = a.zeroed(64 << 20);
    let (table_words, view) = pass_words(&plan, 0, &pass.caps, table).unwrap();
    unsafe { mem.upload(table, &bytes_of(&table_words)) }.unwrap();
    let args = Fa2Args {
        view,
        layer: AttnLayer {
            k_base: pool,
            v_base: pool + u64::from(page_elems) * 2,
            k_page_stride: page_elems * 2,
            v_page_stride: page_elems * 2,
            num_kv_heads: 2,
            page_size,
            window_left: -1,
            sink: a.put(&bytes_of(&[f32::NEG_INFINITY; 16])),
        },
        num_qo_heads: 16,
        q: a.noise(rows * row_bytes, 0xfa43),
        o: a.zeroed(rows * row_bytes),
        partials: Partials {
            v: a.zeroed(partial_rows as usize * row_bytes),
            s: a.zeroed(partial_rows as usize * 16 * 4),
            rows: partial_rows,
            heads: 16,
        },
        scale: 1.0 / 16.0,
    };
    let stagings: &[Option<KvStaging>] = if std::env::var("LIST_STAGINGS").as_deref() == Ok("both")
    {
        &[Some(KvStaging::TimeShared), Some(KvStaging::Separate)]
    } else {
        &[None]
    };
    let mut reference = Vec::new();
    for (shared, staging) in [false, true]
        .into_iter()
        .flat_map(|s| stagings.iter().map(move |&g| (s, g)))
    {
        let us = replayed(&mem, it, copies.max(20), &mut |i| unsafe {
            let mut args = args;
            args.layer.k_base = pools[i % copies];
            args.layer.v_base = pools[i % copies] + u64::from(page_elems) * 2;
            match staging {
                Some(g) => attn.run_staged(mem.gpu(), &args, shared, g),
                None if shared => attn.run_shared(mem.gpu(), &args),
                None => attn.run(mem.gpu(), &args),
            }
            .unwrap();
        });
        let mut output = vec![0u8; rows * row_bytes];
        unsafe { mem.download(args.o, &mut output) }.unwrap();
        let mut partial_v = vec![0u8; partial_rows as usize * row_bytes];
        unsafe { mem.download(args.partials.v, &mut partial_v) }.unwrap();
        let mut partial_s = vec![0u8; partial_rows as usize * 16 * 4];
        unsafe { mem.download(args.partials.s, &mut partial_s) }.unwrap();
        // Digests of the output and of the partial rows and LSEs, for comparing two
        // images' runs of the same capture.
        let digests = [&output, &partial_v, &partial_s].map(|b| list_digest(b));
        if reference.is_empty() {
            reference = output;
        } else {
            assert_eq!(reference, output, "list attention output");
        }
        println!(
            "{}",
            serde_json::json!({
                "bench": "attention_lists", "rows": rows, "unique_pages": remap.len(),
                "list_pages": pages.len(), "page_size": page_size, "grid": pass.caps.shape.grid,
                "shared": shared, "us": us, "output": digests[0], "partials": digests[1],
                "lse": digests[2], "copies": copies,
                "staging": staging.map_or("auto", |g| match g {
                    KvStaging::TimeShared => "time_shared",
                    KvStaging::Separate => "separate",
                }),
            })
        );
    }
}

/// A 64-bit digest of `bytes`, eight bytes at a time.
fn list_digest(bytes: &[u8]) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in bytes.chunks(8) {
        let mut b = [0u8; 8];
        b[..w.len()].copy_from_slice(w);
        h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    format!("{h:016x}")
}

/// The sampler's passes over serving and edge settings: each case's outputs as digests
/// (probabilities, work areas, tokens, status) and each pass's cumulative time, for
/// comparing two images' runs of the same cases.
fn sample_passes(dir: &KernelDir, it: u32) {
    use eidola_engine_cuda::qwen_sampler::SAMPLE_WORK_ROW;
    use eidola_engine_cuda::sampler::SampleRow;
    fn digest(bytes: &[u8]) -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for w in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..w.len()].copy_from_slice(w);
            h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        }
        format!("{h:016x}")
    }
    let gpu = Gpu::open(0).unwrap();
    let module = KernelModule::load(&gpu, dir, "qwen_sampling").unwrap();
    let k = |name: &str| module.kernel(name).unwrap();
    let (top, exp, norm, pick) = (
        k("eidola_qwen_sample_top"),
        k("eidola_qwen_sample_exp"),
        k("eidola_qwen_sample_norm"),
        k("eidola_qwen_sample_pick"),
    );
    // `SAMPLE_TOTAL=1`: the norm pass as the rows' total then `..._norm_total`.
    let totals = std::env::var_os("SAMPLE_TOTAL").map(|_| {
        (
            k("eidola_qwen_sample_total"),
            k("eidola_qwen_sample_norm_total"),
        )
    });
    let parallel = std::env::var_os("SAMPLE_PICK_CHUNKS")
        .map(|_| eidola_engine_cuda::qwen_sampler::QwenSampler::load(&gpu, dir).unwrap());
    let mem = GpuMemory::new(gpu, dir).unwrap();
    type MakeRow = fn(u32, u32) -> SampleRow;
    let settings: [(&str, MakeRow); 5] = [
        ("greedy", |r, _| row(r, 0.0, 0, 1.0, 0.0)),
        ("plain", |r, _| row(r, 1.0, 0, 1.0, 0.0)),
        ("serving", |r, _| row(r, 1.0, 20, 0.95, 0.0)),
        ("top_p", |r, _| row(r, 0.7, 0, 0.8, 0.0)),
        ("mixed", |r, n| {
            let m = (r % 7) as usize;
            row(
                r,
                [0.0, 0.1, 1.0, 1.7, 4.0, 1.0, 0.7][m],
                [0, 1, 20, 0, 2049, n, 0][m],
                [1.0, 1.0, 0.95, 0.6, 1.0, 1.0, 1.0][m],
                if m == 6 { 0.15 } else { 0.0 },
            )
        }),
    ];
    fn row(r: u32, temperature: f32, top_k: u32, top_p: f32, min_p: f32) -> SampleRow {
        SampleRow {
            temperature,
            top_k,
            top_p,
            min_p,
            seed: u64::from(r) * 7 + 192,
            position: r + 71,
            logit_row: r,
        }
    }
    let selected = |key: &str, value: u32| {
        std::env::var(key)
            .ok()
            .is_none_or(|v| v.parse() == Ok(value))
    };
    for n in [248_320u32, 151_936, 1_025] {
        if !selected("SAMPLE_VOCAB", n) {
            continue;
        }
        for rows in [1u32, 4, 16, 128, 512, 2048] {
            if !selected("SAMPLE_ROWS", rows) {
                continue;
            }
            if n != 248_320 && rows > 128 {
                continue;
            }
            let mut a = Arena {
                d: &mem,
                keep: Vec::new(),
            };
            let logits: Vec<f32> = (0..u64::from(rows) * u64::from(n))
                .map(|i| {
                    if i % 1009 == 5 {
                        f32::NEG_INFINITY
                    } else {
                        ((i * 104_729 % 1_000_003) as f32 - 500_000.0) / 50_000.0
                    }
                })
                .collect();
            let logits = a.put(&bytes_of(&logits));
            let probs_bytes = n as usize * rows as usize * 8;
            let probs = a.zeroed(probs_bytes);
            let work = a.zeroed(
                (SAMPLE_WORK_ROW + eidola_engine_cuda::qwen_sampler::PICK_WORK_ROW) * rows as usize,
            );
            let tokens = a.zeroed(rows as usize * 4);
            let status = a.zeroed(4);
            let chunks = n.div_ceil(1024);
            for (label, make) in &settings {
                if std::env::var("SAMPLE_SETTING").is_ok_and(|v| v != *label) {
                    continue;
                }
                let params: Vec<SampleRow> = (0..rows).map(|r| make(r, n)).collect();
                let params = a.put(&bytes_of(&params));
                let gpu = mem.gpu();
                let launch = |passes: u32| unsafe {
                    eidola_engine_cuda::launch!(
                        gpu,
                        top,
                        [rows, 1, 1],
                        logits,
                        u64::from(n),
                        n,
                        params,
                        0u32,
                        tokens,
                        work,
                        status
                    )
                    .unwrap();
                    if passes >= 2 {
                        eidola_engine_cuda::launch!(
                            gpu,
                            exp,
                            [chunks, rows, 1],
                            logits,
                            u64::from(n),
                            n,
                            params,
                            probs,
                            work
                        )
                        .unwrap();
                    }
                    if passes >= 3 {
                        if let Some((total, norm_total)) = &totals {
                            eidola_engine_cuda::launch!(gpu, total, [rows, 1, 1], n, params, work)
                                .unwrap();
                            eidola_engine_cuda::launch!(
                                gpu,
                                norm_total,
                                [chunks, rows, 1],
                                n,
                                params,
                                probs,
                                work
                            )
                            .unwrap();
                        } else {
                            eidola_engine_cuda::launch!(
                                gpu,
                                norm,
                                [chunks, rows, 1],
                                n,
                                params,
                                probs,
                                work
                            )
                            .unwrap();
                        }
                    }
                    if passes >= 4 {
                        if let Some(sampler) = &parallel {
                            sampler
                                .pick_chunks(
                                    gpu,
                                    &eidola_engine_cuda::qwen_sampler::SampleArgs {
                                        logits,
                                        logits_stride: u64::from(n),
                                        n,
                                        rows: params,
                                        num_rows: rows,
                                        draw: Some(eidola_engine::sampling::Stream::Sample),
                                        probs,
                                        tokens,
                                        status,
                                        work,
                                    },
                                )
                                .unwrap();
                            return;
                        }
                        eidola_engine_cuda::launch!(
                            gpu,
                            pick,
                            [rows, 1, 1],
                            n,
                            params,
                            0u32,
                            probs,
                            tokens,
                            work,
                            status
                        )
                        .unwrap();
                    }
                };
                // One clean run for the outputs.
                unsafe {
                    mem.upload(probs, &vec![0xa5u8; probs_bytes]).unwrap();
                    mem.upload(work, &vec![0u8; SAMPLE_WORK_ROW * rows as usize])
                        .unwrap();
                    mem.upload(tokens, &vec![0xa5u8; rows as usize * 4])
                        .unwrap();
                    mem.upload(status, &[0u8; 4]).unwrap();
                }
                launch(4);
                let read = |addr: u64, bytes: usize| {
                    let mut b = vec![0u8; bytes];
                    unsafe { mem.download(addr, &mut b) }.unwrap();
                    b
                };
                let work_bytes = read(work, SAMPLE_WORK_ROW * rows as usize);
                // The work area without the row's total (bytes 20,484 .. 20,496 of a row),
                // for comparing with a launch that leaves them clear.
                let mut retained = work_bytes.clone();
                for row in retained.chunks_mut(SAMPLE_WORK_ROW) {
                    row[20_484..20_496].fill(0);
                }
                let out = serde_json::json!({
                    "probs": digest(&read(probs, probs_bytes)),
                    "work": digest(&work_bytes),
                    "work_retained": digest(&retained),
                    "tokens": digest(&read(tokens, rows as usize * 4)),
                    "status": digest(&read(status, 4)),
                });
                // The filtering rows' slow selection takes milliseconds a row: one replay.
                let slow = rows >= 128 && matches!(*label, "top_p" | "mixed");
                let (it, launches) = if slow { (1, 1) } else { (it, 10) };
                let us: Vec<f64> = (1..=4)
                    .map(|passes| replayed(&mem, it, launches, &mut |_| launch(passes)))
                    .collect();
                println!(
                    "{}",
                    serde_json::json!({
                        "bench": "sample_passes", "n": n, "rows": rows, "setting": label,
                        "outputs": out, "cumulative_us": us,
                        "pass_us": [us[0], us[1] - us[0], us[2] - us[1], us[3] - us[2]],
                    })
                );
            }
        }
    }
}

/// Placement and input quantisation alone or fused at narrow expert row counts.
fn permute_quant(dir: &KernelDir, it: u32) {
    use eidola_engine_cuda::mimo::engine_ops::PERMUTE_SCRATCH_WORDS;
    use eidola_engine_cuda::qwen4::abi::PermuteGatherParams;
    use eidola_engine_cuda::qwen4::cutlass::PermuteArgs;
    let q4 = eidola_engine_cuda::qwen4::cuda::open_profile(0, dir, QwenProfile::Fast)
        .unwrap_or_else(|e| fail(e));
    let moe = Qwen4Moe::load(q4.gpu(), dir).unwrap_or_else(|e| fail(e));
    let mut a = Arena {
        d: &q4,
        keep: Vec::new(),
    };
    for rows in [1u32, 2, 4, 8, 16] {
        let top_k = 8;
        let pairs = rows * top_k;
        let m_pad = pairs * 128;
        let ids: Vec<i32> = (0..pairs)
            .map(|i| i32::try_from((i * 37) % 256).unwrap())
            .collect();
        let placement = PermuteArgs {
            ends: a.zeroed(256 * 4),
            row_of: a.zeroed(pairs as usize * 4),
            experts: a.put(&bytes_of(&ids)),
            scratch: a.zeroed(PERMUTE_SCRATCH_WORDS * 4),
            rows,
            top_k,
            m_pad,
        };
        let gather = QuantGatherParams {
            x: a.noise(rows as usize * 2048 * 2, 19),
            row_of: placement.row_of,
            codes: a.zeroed(m_pad as usize * 2048),
            scales: a.zeroed(m_pad as usize * 16 * 4),
            status: a.zeroed(4),
            rows,
            k: 2048,
            top_k,
            x_stride: 2048,
            m_pad,
            reserved: 0,
        };
        let p = PermuteGatherParams {
            gather,
            experts: placement.experts,
            ends: placement.ends,
        };
        for fused in [false, true] {
            let us = replayed(&q4, it, 100, &mut |_| {
                // SAFETY: the placement, input and quantised arrays cover every pair.
                unsafe {
                    if fused {
                        moe.permute_gather(q4.gpu(), &p).unwrap_or_else(|e| fail(e));
                    } else {
                        q4.q4_permute(&placement).unwrap_or_else(|e| fail(e));
                        q4.q4_quant_gather(&gather).unwrap_or_else(|e| fail(e));
                    }
                }
            });
            println!(
                "{}",
                serde_json::json!({"bench":"permute_quant","rows":rows,"fused":fused,"us":us})
            );
        }
    }
}
