//! The chunked DeltaNet forward (`qwen4_gdn_chunk`) at prefill steps' piece mixes, beside
//! the fused serial recurrence (`qwen4_dn_rec`) the steps run today, one JSON line each.
//!
//! A mix file (`scripts/qwen4_gdn_mix/*.json`) lists steps: each its chunked pieces
//! (`[offset in span, positions]`, the offset a multiple of 64), the serial runs beside
//! them and its decoding seats (each a run of `1 + draft` positions after a fold of
//! `draft`, as a drafted decode row's recurrence runs). Every run reads and writes a seat's
//! state image at the executor's strides (30 DeltaNet layers of conv rows and state, the
//! first layer's state), every piece starts from a stored state and stores its state at
//! its end. Inputs are unit-length keys and queries (the queries scaled), values of order
//! one, write strengths in (0.3, 0.95) and decays near 0.99.
//!
//! Per step, one line per variant, each launch inside a replayed graph of 20:
//!
//! - `chunk`, at each value slice width (`v128`, `v64`, `v32`): the pieces in one launch,
//!   with each part of the chunk loop's share of the time (`stages_us`, from the blocks'
//!   cycle sums in a separate launch scaled to the graph's time), the pieces' chunks, the
//!   bytes it must move (inputs, outputs, states in and out) and its tensor-core FLOPs;
//! - `rec_all`: today's step, the fused recurrence over the pieces, serial runs and
//!   decoding seats, with its bytes and FLOPs (7 a state element and position);
//! - `rec_rest`: the fused recurrence over the serial runs and decoding seats alone;
//!
//! each recurrence in the form the executor picks (the short form when its runs average
//! at most `DN_SHORT_RUN` positions);
//! - `hybrid`: `chunk` at the widest slice then `rec_rest`, the two launches back to back;
//! - `hybrid_overlap`: as the executor runs a layer of such a step with its recurrence
//!   overlapped, `rec_rest` on a side stream forked after the inputs and joined before the
//!   outputs, `chunk` beside it at the slice the executor picks for the step's pieces
//!   (`gdn_chunk::slice_for`).
//!
//! Then per mix the mean of each over its steps (`"step":"mean"`), and the chunked
//! outputs' distance from the serial recurrence's over every piece of the mix's first
//! step (relative RMS and largest difference): a check that the device computes the
//! form, not a bound on it.

use std::path::Path;

use eidola_engine_cuda::SideStream;
use eidola_engine_cuda::deltanet::{DN_SHORT_RUN, DnRecParams, DnSeq, KEY_DIM};
use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::qwen4::gdn_chunk::{
    self as gc, CLOCK_SLOTS, CLOCKS, GdnChunkParams, Qwen4GdnChunk, Slice,
};
use eidola_engine_cuda::qwen4::kernels::Qwen4DnRec;
use eidola_engine_cuda::{Gpu, KernelDir};

use super::{Arena, CONV_DIM, DN_HEADS, DN_LAYERS, bytes_of, fail, replayed, w32};

/// One step of a mix.
struct Step {
    name: String,
    /// Chunked pieces' positions.
    pieces: Vec<usize>,
    /// Serial runs' positions.
    serial: Vec<usize>,
    decode_seats: usize,
}

struct Mix {
    name: String,
    draft: usize,
    steps: Vec<Step>,
}

fn counts(v: &serde_json::Value, what: &str) -> Vec<usize> {
    v.as_array()
        .unwrap_or_else(|| fail(format!("{what}: not a list")))
        .iter()
        .map(|x| {
            usize::try_from(
                x.as_u64()
                    .unwrap_or_else(|| fail(format!("{what}: a count"))),
            )
            .unwrap_or_else(|_| fail(what))
        })
        .collect()
}

fn load_mix(path: &Path) -> Mix {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(format!("{path:?}: {e}")));
    let v: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| fail(format!("{path:?}: {e}")));
    let draft = usize::try_from(v["draft"].as_u64().unwrap_or(3)).unwrap_or(3);
    let steps = v["steps"]
        .as_array()
        .unwrap_or_else(|| fail(format!("{path:?}: no steps")))
        .iter()
        .map(|s| {
            let pieces = s["pieces"]
                .as_array()
                .unwrap_or_else(|| fail("pieces"))
                .iter()
                .map(|p| {
                    let p = counts(p, "piece");
                    if p.len() != 2 || !p[0].is_multiple_of(64) || p[1] == 0 {
                        fail(format!(
                            "{path:?}: piece {p:?} is not [grid offset, positions]"
                        ));
                    }
                    p[1]
                })
                .collect();
            Step {
                name: s["step"].to_string(),
                pieces,
                serial: counts(&s["serial"], "serial"),
                decode_seats: usize::try_from(s["decode_seats"].as_u64().unwrap_or(0)).unwrap_or(0),
            }
        })
        .collect();
    Mix {
        name: path
            .file_stem()
            .map_or_else(|| "mix".into(), |s| s.to_string_lossy().into_owned()),
        draft,
        steps,
    }
}

/// Unit-length rows of `width` (scaled by `scale`), `rows` of them, from a seeded LCG.
fn unit_rows(rows: usize, width: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        #[allow(clippy::cast_precision_loss)]
        let x = (s >> 40) as f32 / (1u64 << 24) as f32;
        x * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(rows * width);
    for _ in 0..rows {
        let row: Vec<f32> = (0..width).map(|_| next()).collect();
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        out.extend(row.iter().map(|x| x / norm * scale));
    }
    out
}

/// The runs of a step as descriptors: pieces first (their seats `0 ..`), then serial runs,
/// then decoding seats; every run from its seat's source image into its live image.
struct Runs {
    pieces: Vec<DnSeq>,
    rest: Vec<DnSeq>,
    positions: usize,
}

fn runs(step: &Step, draft: usize, source: u64, live: u64, stride: usize) -> Runs {
    let mut first = 0usize;
    let mut seat = 0usize;
    let mut run = |count: usize, fold: usize| {
        let s = DnSeq {
            src: source + (seat * stride) as u64,
            live: live + (seat * stride) as u64,
            first: w32(first),
            count: w32(count),
            out_from: w32(fold),
            live_after: w32(if fold > 0 { fold + 1 } else { count }),
            ..DnSeq::default()
        };
        first += count;
        seat += 1;
        s
    };
    let pieces: Vec<DnSeq> = step.pieces.iter().map(|&n| run(n, 0)).collect();
    let mut rest: Vec<DnSeq> = step.serial.iter().map(|&n| run(n, 0)).collect();
    rest.extend((0..step.decode_seats).map(|_| run(2 * draft + 1, draft)));
    Runs {
        pieces,
        rest,
        positions: first,
    }
}

/// Tensor-core FLOPs of a chunk of one value head: K Kᵀ, Q Kᵀ, W, U, W S, (γQ) S, L D and
/// the state's update.
const CHUNK_FLOPS: f64 = 2.0 * 5_767_168.0;
/// Bytes of one value head's state.
const HEAD_STATE: f64 = (128 * 128 * 4) as f64;

fn rec_flops(positions: usize) -> f64 {
    7.0 * positions as f64 * f64::from(DN_HEADS.1) * HEAD_STATE / 4.0
}

/// Bytes a launch over `runs` of `positions` must move: its inputs, its outputs and each
/// run's state in and out.
fn io_bytes(positions: usize, runs: usize) -> f64 {
    let (kh, vh) = (DN_HEADS.0 as usize, DN_HEADS.1 as usize);
    let d = KEY_DIM as usize;
    let per_position = (2 * kh * d + 2 * vh * d + 2 * vh) * 4;
    (positions * per_position) as f64 + 2.0 * runs as f64 * f64::from(DN_HEADS.1) * HEAD_STATE
}

/// The chunked forward at the mix files given, or at every committed mix.
pub fn gdn_chunk(dir: &KernelDir, it: u32, files: &[String]) {
    let files: Vec<std::path::PathBuf> = if files.is_empty() {
        let mixes = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/qwen4_gdn_mix");
        ["one-512", "one-2k", "eight-2k", "b", "c"]
            .iter()
            .map(|m| mixes.join(format!("{m}.json")))
            .collect()
    } else {
        files.iter().map(Into::into).collect()
    };
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let chunk = Qwen4GdnChunk::load(&gpu, dir).unwrap_or_else(|e| fail(e));
    let rec = Qwen4DnRec::load(&gpu, dir).unwrap_or_else(|e| fail(e));
    // Only the cipher's image besides these two: a kernel directory built with just the
    // three serves.
    let mem = GpuMemory::new(gpu, dir).unwrap_or_else(|e| fail(e));
    let gpu = mem.gpu();
    let side = SideStream::new(gpu).unwrap_or_else(|e| fail(e));
    for slice in Slice::ALL {
        println!(
            "{{\"bench\":\"gdn_chunk_entry\",\"slice\":\"{}\",\"shared_bytes\":{}}}",
            slice.name(),
            chunk.shared_bytes(slice)
        );
    }
    let mut a = Arena {
        d: &mem,
        keep: Vec::new(),
    };
    let (kh, vh) = (DN_HEADS.0 as usize, DN_HEADS.1 as usize);
    let d = KEY_DIM as usize;
    let layer_bytes = (3 * CONV_DIM + vh * d * d) * 4;
    let stride = (DN_LAYERS * layer_bytes + 9 * 8192 * 4 + 4).next_multiple_of(CONV_DIM * 4);
    let state_offset = (3 * CONV_DIM * 4) as u64;
    let mixes: Vec<Mix> = files.iter().map(|f| load_mix(f)).collect();
    let seats = mixes
        .iter()
        .flat_map(|m| {
            m.steps
                .iter()
                .map(|s| s.pieces.len() + s.serial.len() + s.decode_seats)
        })
        .max()
        .unwrap_or(1);
    let positions = mixes
        .iter()
        .flat_map(|m| {
            m.steps.iter().map(|s| {
                s.pieces.iter().sum::<usize>()
                    + s.serial.iter().sum::<usize>()
                    + s.decode_seats * (2 * m.draft + 1)
            })
        })
        .max()
        .unwrap_or(1);
    let source = a.zeroed(seats * stride);
    let live = a.zeroed(seats * stride);
    let q_scale = 1.0 / (d as f32).sqrt();
    let q = a.put(&bytes_of(&unit_rows(positions * kh, d, q_scale, 11)));
    let k = a.put(&bytes_of(&unit_rows(positions * kh, d, 1.0, 12)));
    let v = a.put(&bytes_of(&unit_rows(positions * vh, d, 11.0, 13)));
    let beta: Vec<f32> = (0..positions * vh)
        .map(|i| 0.3 + 0.65 * ((i * 7919 % 1000) as f32 / 1000.0))
        .collect();
    let alpha: Vec<f32> = (0..positions * vh)
        .map(|i| 0.98 + 0.019 * ((i * 104_729 % 1000) as f32 / 1000.0))
        .collect();
    let beta = a.put(&bytes_of(&beta));
    let alpha = a.put(&bytes_of(&alpha));
    let out = a.zeroed(positions * vh * d * 4);
    let out_rec = a.zeroed(positions * vh * d * 4);
    let max_pieces = mixes
        .iter()
        .flat_map(|m| m.steps.iter().map(|s| s.pieces.len()))
        .max()
        .unwrap_or(1);
    let clocks = a.zeroed(max_pieces * 4 * vh * CLOCK_SLOTS * 8);
    let rec_params = |seqs: &[DnSeq], arena: &mut Arena, out: u64| DnRecParams {
        seqs: arena.put(&bytes_of(seqs)),
        q,
        k,
        v,
        beta,
        alpha,
        out,
        state_offset,
        seq_count: w32(seqs.len()),
        k_heads: DN_HEADS.0,
        v_heads: DN_HEADS.1,
        k_dim: KEY_DIM,
        v_dim: KEY_DIM,
        reserved: 0,
    };
    for mix in &mixes {
        let mut sums: Vec<(String, f64)> = Vec::new();
        let mut add = |name: String, us: f64| match sums.iter_mut().find(|(n, _)| *n == name) {
            Some((_, s)) => *s += us,
            None => sums.push((name, us)),
        };
        for (si, step) in mix.steps.iter().enumerate() {
            let r = runs(step, mix.draft, source, live, stride);
            for s in &r.pieces {
                gc::check_piece(s).unwrap_or_else(|e| fail(e));
            }
            let chunks: usize = step.pieces.iter().map(|n| n.div_ceil(64)).sum();
            let piece_positions: usize = step.pieces.iter().sum();
            let rest_positions = r.positions - piece_positions;
            let mut all = r.pieces.clone();
            all.extend(&r.rest);
            let head = format!(
                "\"bench\":\"gdn_chunk\",\"mix\":\"{}\",\"step\":{},\"pieces\":{},\"chunks\":{chunks},\"piece_positions\":{piece_positions},\"rest_runs\":{},\"rest_positions\":{rest_positions}",
                mix.name,
                step.name,
                r.pieces.len(),
                r.rest.len()
            );
            let cp = |clocks: u64, arena: &mut Arena| GdnChunkParams {
                pieces: arena.put(&bytes_of(&r.pieces)),
                q,
                k,
                v,
                beta,
                alpha,
                out,
                state_offset,
                clocks,
                piece_count: w32(r.pieces.len()),
                ..GdnChunkParams::default()
            };
            let p = cp(0, &mut a);
            let timed = cp(clocks, &mut a);
            let chunk_bytes = io_bytes(piece_positions, r.pieces.len());
            let chunk_flops = CHUNK_FLOPS * chunks as f64 * vh as f64;
            for slice in Slice::ALL {
                // SAFETY: every position and state image the pieces name is allocated.
                let us = replayed(&mem, it, 20, &mut |_| unsafe {
                    chunk.forward(gpu, &p, slice).unwrap_or_else(|e| fail(e));
                });
                // SAFETY: as above, with the clocks array sized for the widest grid.
                unsafe { chunk.forward(gpu, &timed, slice) }.unwrap_or_else(|e| fail(e));
                mem.synchronize().unwrap_or_else(|e| fail(e));
                let blocks = r.pieces.len() * slice.blocks() as usize * vh;
                let mut raw = vec![0u8; blocks * CLOCK_SLOTS * 8];
                // SAFETY: the clocks array holds at least these words.
                unsafe { mem.download(clocks, &mut raw) }.unwrap_or_else(|e| fail(e));
                let mut per = [0f64; CLOCK_SLOTS];
                for (i, w) in raw.chunks_exact(8).enumerate() {
                    per[i % CLOCK_SLOTS] +=
                        u64::from_le_bytes(w.try_into().expect("eight bytes")) as f64;
                }
                let total: f64 = per.iter().sum();
                let stages: Vec<String> = CLOCKS
                    .iter()
                    .enumerate()
                    .map(|(i, n)| format!("\"{n}\":{:.1}", us * per[i] / total.max(1.0)))
                    .collect();
                println!(
                    "{{{head},\"variant\":\"chunk\",\"slice\":\"{}\",\"blocks\":{blocks},\"us\":{us:.2},\"stages_us\":{{{}}},\"mean_block_mcycles\":{:.3},\"bytes\":{chunk_bytes:.0},\"flops\":{chunk_flops:.0},\"tb_per_s\":{:.2},\"tflops\":{:.1}}}",
                    slice.name(),
                    stages.join(","),
                    total / blocks as f64 / 1e6,
                    chunk_bytes / us / 1e6,
                    chunk_flops / us / 1e6
                );
                add(format!("chunk_{}", slice.name()), us);
            }
            let launch_rec = |pr: &DnRecParams, runs: usize, positions: usize| {
                // SAFETY: every position and state image the runs name is allocated.
                unsafe {
                    if positions <= DN_SHORT_RUN * runs {
                        rec.rec_short(gpu, pr)
                    } else {
                        rec.rec(gpu, pr)
                    }
                }
                .unwrap_or_else(|e| fail(e));
            };
            let pa = rec_params(&all, &mut a, out_rec);
            let us_all = replayed(&mem, it, 20, &mut |_| {
                launch_rec(&pa, all.len(), r.positions)
            });
            let all_bytes = io_bytes(r.positions, all.len());
            println!(
                "{{{head},\"variant\":\"rec_all\",\"us\":{us_all:.2},\"bytes\":{all_bytes:.0},\"flops\":{:.0},\"tb_per_s\":{:.2}}}",
                rec_flops(r.positions),
                all_bytes / us_all / 1e6
            );
            add("rec_all".into(), us_all);
            if !r.rest.is_empty() {
                let pr = rec_params(&r.rest, &mut a, out_rec);
                let short = rest_positions <= DN_SHORT_RUN * r.rest.len();
                let launch_rest = |pr: &DnRecParams| launch_rec(pr, r.rest.len(), rest_positions);
                let us_rest = replayed(&mem, it, 20, &mut |_| launch_rest(&pr));
                let rest_bytes = io_bytes(rest_positions, r.rest.len());
                println!(
                    "{{{head},\"variant\":\"rec_rest\",\"short\":{short},\"us\":{us_rest:.2},\"bytes\":{rest_bytes:.0},\"flops\":{:.0}}}",
                    rec_flops(rest_positions)
                );
                add("rec_rest".into(), us_rest);
                let us_pair = 2.0
                    * replayed(&mem, it, 20, &mut |i| {
                        if i % 2 == 0 {
                            // SAFETY: as above.
                            unsafe { chunk.forward(gpu, &p, Slice::V128) }
                                .unwrap_or_else(|e| fail(e));
                        } else {
                            launch_rest(&pr);
                        }
                    });
                println!("{{{head},\"variant\":\"hybrid\",\"us\":{us_pair:.2}}}");
                add("hybrid".into(), us_pair);
                let slice = gc::slice_for(r.pieces.len());
                let us_overlap = replayed(&mem, it, 20, &mut |_| {
                    side.fork(gpu).unwrap_or_else(|e| fail(e));
                    // SAFETY: as above; the side stream's runs and the pieces read the same
                    // inputs and write disjoint seats and outputs.
                    unsafe {
                        if short {
                            rec.rec_short(side.gpu(), &pr)
                        } else {
                            rec.rec(side.gpu(), &pr)
                        }
                        .unwrap_or_else(|e| fail(e));
                        chunk.forward(gpu, &p, slice).unwrap_or_else(|e| fail(e));
                    }
                    side.join(gpu).unwrap_or_else(|e| fail(e));
                });
                println!(
                    "{{{head},\"variant\":\"hybrid_overlap\",\"slice\":\"{}\",\"us\":{us_overlap:.2}}}",
                    slice.name()
                );
                add("hybrid_overlap".into(), us_overlap);
            } else {
                add("rec_rest".into(), 0.0);
                add("hybrid".into(), 0.0);
                add("hybrid_overlap".into(), 0.0);
            }
            if si == 0 {
                let pp = rec_params(&r.pieces, &mut a, out_rec);
                distance(
                    &mem,
                    gpu,
                    (&chunk, &rec),
                    (&p, &pp),
                    r.pieces.len(),
                    (out, out_rec),
                    &head,
                );
            }
        }
        let n = mix.steps.len() as f64;
        for (name, s) in &sums {
            println!(
                "{{\"bench\":\"gdn_chunk\",\"mix\":\"{}\",\"step\":\"mean\",\"variant\":\"{name}\",\"us\":{:.2}}}",
                mix.name,
                s / n
            );
        }
    }
}

/// The chunked forward's outputs over the pieces against the fused recurrence's.
fn distance(
    mem: &dyn DeviceMemory,
    gpu: &Gpu,
    (chunk, rec): (&Qwen4GdnChunk, &Qwen4DnRec),
    (p, pr): (&GdnChunkParams, &DnRecParams),
    pieces: usize,
    (out, out_rec): (u64, u64),
    head: &str,
) {
    if pieces == 0 {
        return;
    }
    let seqs = {
        let mut raw = vec![0u8; pieces * std::mem::size_of::<DnSeq>()];
        // SAFETY: the descriptor array the parameters name.
        unsafe { mem.download(p.pieces, &mut raw) }.unwrap_or_else(|e| fail(e));
        raw
    };
    let last = {
        // SAFETY: `DnSeq` is plain data and the bytes are whole descriptors.
        let s: Vec<DnSeq> = (0..pieces)
            .map(|i| unsafe {
                std::ptr::read_unaligned(seqs[i * std::mem::size_of::<DnSeq>()..].as_ptr().cast())
            })
            .collect();
        s.iter()
            .map(|s| (s.first + s.count) as usize)
            .max()
            .unwrap_or(0)
    };
    // SAFETY: as the timed launches.
    unsafe {
        chunk
            .forward(gpu, p, Slice::V128)
            .unwrap_or_else(|e| fail(e));
        rec.rec(gpu, pr).unwrap_or_else(|e| fail(e));
    }
    mem.synchronize().unwrap_or_else(|e| fail(e));
    let words = last * (DN_HEADS.1 * KEY_DIM) as usize;
    let fetch = |addr: u64| {
        let mut raw = vec![0u8; words * 4];
        // SAFETY: the output array holds these positions.
        unsafe { mem.download(addr, &mut raw) }.unwrap_or_else(|e| fail(e));
        raw.chunks_exact(4)
            .map(|w| f64::from(f32::from_le_bytes(w.try_into().expect("four bytes"))))
            .collect::<Vec<f64>>()
    };
    let (a, b) = (fetch(out), fetch(out_rec));
    let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(&b) {
        num += (x - y) * (x - y);
        den += y * y;
        max = max.max((x - y).abs());
    }
    println!(
        "{{{head},\"variant\":\"distance\",\"rel_rms\":{:.3e},\"max_abs\":{max:.3e}}}",
        (num / den.max(f64::MIN_POSITIVE)).sqrt()
    );
}
