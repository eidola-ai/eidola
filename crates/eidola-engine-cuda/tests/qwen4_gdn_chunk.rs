//! The chunked Gated DeltaNet forward over prompt pieces (`qwen4_gdn_chunk`).
//!
//! - `host_body_is_the_reference`: the kernel's body compiled for the host gives
//!   `gdn_chunk::reference`'s bits, outputs and every named state store, for pieces in one
//!   launch that start from the zero state, from a stored state and in place, that fold
//!   positions before their outputs, end in a partial chunk or are one position long, at
//!   every value slice width; and leaves every other byte as it was.
//! - `pieces_and_slices_change_no_bit`: each piece alone in its own launch gives the bits
//!   it gives batched with the others, at every slice width.
//! - `a_piece_cut_at_grid_points_is_the_whole`: a piece cut at chunk boundaries, each
//!   part resumed from the state the one before stored, gives the uncut piece's outputs
//!   and final state, on the host and in the reference.
//! - `the_chunked_form_is_near_the_serial_recurrence`: over 1,024 positions of every value
//!   head, the chunked form's outputs and state against the model's serial f32 recurrence
//!   (`eidola_engine_model::deltanet::recurrent_step`) directly and with both measured from
//!   an f64 recurrence; the distances are printed.
//! - `committed_mixes_are_grid_pieces`: the bench's piece mixes (`scripts/qwen4_gdn_mix/`)
//!   name pieces that start on their span's grid, at most a prefill chunk long in the
//!   served workloads, beside serial runs and decoding seats.
//! - `chunked_forward_on_the_device`: on a device, every slice width within a tensor-core
//!   accumulation's distance of the reference, and batching and cutting at grid points
//!   changing no bit. Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use cudarc::driver::CudaSlice;
use eidola_engine_cuda::deltanet::DnSeq;
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen4::gdn_chunk::{
    self as gc, GdnChunkParams, Qwen4GdnChunk, Slice, reference,
};
use eidola_engine_cuda::{Gpu, ImageSource, KernelModule};
use eidola_engine_model::deltanet::recurrent_step;
use eidola_engine_model::rounding::bf16_round;
use qwen4_common::{Lcg, call_host, library, setup};

const D: usize = 128;
const KH: usize = 16;
const VH: usize = 32;
const HEAD: usize = D * D;
const STATE: usize = VH * HEAD;
/// Words before each state image, the launch's `state_offset`.
const OFF: usize = 4;
/// What untouched output and state words hold.
const SENTINEL: f32 = -1234.5;

/// One layer's `dn_in` arrays.
struct Layer {
    positions: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

fn unit(x: &[f32], scale: f32) -> Vec<f32> {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    x.iter().map(|v| v / norm * scale).collect()
}

impl Layer {
    /// Keys that share a direction with their head's earlier keys to a degree that varies
    /// by head (the inverse's hard case), queries alike, values of order one, write
    /// strengths in (0.3, 0.95) and decays whose rate varies a hundredfold across heads.
    fn new(seed: u64, positions: usize) -> Layer {
        let mut g = Lcg(seed);
        #[allow(clippy::cast_precision_loss)]
        let q_scale = 1.0 / (D as f32).sqrt();
        let dirs: Vec<Vec<f32>> = (0..KH).map(|_| (0..D).map(|_| g.f32()).collect()).collect();
        let (mut q, mut k) = (Vec::new(), Vec::new());
        for _ in 0..positions {
            for (h, dir) in dirs.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let shared = 0.15 * (h % 6) as f32;
                let mut row = |scale: f32| -> Vec<f32> {
                    let x: Vec<f32> = dir.iter().map(|&d| shared * d + g.f32()).collect();
                    unit(&x, scale)
                };
                k.extend(row(1.0));
                q.extend(row(q_scale));
            }
        }
        let v = g.bf16s(positions * VH * D, 1.5);
        let beta = (0..positions * VH)
            .map(|_| bf16_round(0.625 + 0.3 * g.f32()))
            .collect();
        let mut alpha = Vec::with_capacity(positions * VH);
        for _ in 0..positions {
            for h in 0..VH {
                let rate = 0.003 * 1.17f32.powi(i32::try_from(h).unwrap());
                alpha.push((-rate * (1.0 + 0.5 * g.f32())).exp());
            }
        }
        Layer {
            positions,
            q,
            k,
            v,
            beta,
            alpha,
        }
    }

    fn inputs(&self) -> reference::Inputs<'_> {
        reference::Inputs {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            beta: &self.beta,
            alpha: &self.alpha,
        }
    }
}

/// A piece: its positions, folded prefix, the state it starts from (an image index, or
/// the zero state) and its stores `(image, after positions)`.
#[derive(Clone, Debug)]
struct Piece {
    first: usize,
    count: usize,
    out_from: usize,
    src: Option<usize>,
    live: Option<(usize, usize)>,
    writes: Vec<(usize, usize)>,
}

impl Piece {
    fn new(first: usize, count: usize) -> Piece {
        Piece {
            first,
            count,
            out_from: 0,
            src: None,
            live: None,
            writes: Vec::new(),
        }
    }

    fn stores(&self) -> Vec<(usize, usize)> {
        self.live
            .iter()
            .copied()
            .chain(self.writes.clone())
            .collect()
    }
}

fn u32_of(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

fn u64_of(n: usize) -> u64 {
    u64::try_from(n).unwrap()
}

/// The descriptors of `pieces` with state image `i` at `base(i)`.
fn seqs(pieces: &[Piece], base: impl Fn(usize) -> u64) -> Vec<DnSeq> {
    pieces
        .iter()
        .map(|p| {
            let mut s = DnSeq {
                src: p.src.map_or(0, &base),
                first: u32_of(p.first),
                count: u32_of(p.count),
                out_from: u32_of(p.out_from),
                live_after: u32_of(p.count + 1),
                writes: u32_of(p.writes.len()),
                ..DnSeq::default()
            };
            if let Some((i, after)) = p.live {
                s.live = base(i);
                s.live_after = u32_of(after);
            }
            for (w, &(i, after)) in p.writes.iter().enumerate() {
                s.write_dst[w] = base(i);
                s.write_after[w] = u32_of(after);
            }
            gc::check_piece(&s).unwrap();
            s
        })
        .collect()
}

/// Every output word and every state image after a launch.
#[derive(Clone, PartialEq)]
struct Run {
    out: Vec<f32>,
    states: Vec<Vec<f32>>,
}

impl Run {
    /// `images` state images, the first `sources` of them seeded states, the rest
    /// sentinels; the outputs sentinels.
    fn start(layer: &Layer, images: usize, seed: u64) -> Run {
        let mut g = Lcg(seed);
        let states = (0..images)
            .map(|i| {
                let mut s = vec![SENTINEL; OFF + STATE];
                if i % 2 == 0 {
                    s[OFF..].copy_from_slice(&g.bf16s(STATE, 0.5));
                }
                s
            })
            .collect();
        Run {
            out: vec![SENTINEL; layer.positions * VH * D],
            states,
        }
    }

    /// The first word at which two runs differ.
    fn first_difference(&self, other: &Run) -> Option<String> {
        if let Some(i) =
            (0..self.out.len()).find(|&i| self.out[i].to_bits() != other.out[i].to_bits())
        {
            return Some(format!(
                "output word {i} (position {}, head {}, column {}): {} vs {}",
                i / (VH * D),
                i / D % VH,
                i % D,
                self.out[i],
                other.out[i]
            ));
        }
        for (s, (a, b)) in self.states.iter().zip(&other.states).enumerate() {
            if let Some(i) = (0..a.len()).find(|&i| a[i].to_bits() != b[i].to_bits()) {
                return Some(format!("state {s} word {i}: {} vs {}", a[i], b[i]));
            }
        }
        None
    }
}

/// A head's outputs over a piece and its state stores `(image, state)`.
type HeadRun = (Vec<f32>, Vec<(usize, Vec<f32>)>);

/// `gdn_chunk::reference` over `pieces` from `run`, each piece reading the states as they
/// were before it.
fn reference_run(layer: &Layer, pieces: &[Piece], mut run: Run) -> Run {
    let before = run.states.clone();
    let inp = layer.inputs();
    for p in pieces {
        let heads: Vec<HeadRun> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..VH)
                .map(|head| {
                    let (inp, before) = (&inp, &before);
                    scope.spawn(move || {
                        let mut st = p.src.map_or_else(
                            || vec![0.0; HEAD],
                            |i| before[i][OFF + head * HEAD..][..HEAD].to_vec(),
                        );
                        let mut stores = Vec::new();
                        for &(i, after) in &p.stores() {
                            if after == 0 {
                                stores.push((i, st.clone()));
                            }
                        }
                        let out =
                            reference::piece(inp, head, p.first, p.count, &mut st, |done, s| {
                                for &(i, after) in &p.stores() {
                                    if after == done {
                                        stores.push((i, s.to_vec()));
                                    }
                                }
                            });
                        (out, stores)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (head, (out, stores)) in heads.into_iter().enumerate() {
            for r in p.out_from..p.count {
                run.out[((p.first + r) * VH + head) * D..][..D].copy_from_slice(&out[r * D..][..D]);
            }
            for (i, s) in stores {
                run.states[i][OFF + head * HEAD..][..HEAD].copy_from_slice(&s);
            }
        }
    }
    run
}

/// The kernel's body on the host: `launches` one after another, each over its pieces.
fn host_run(layer: &Layer, launches: &[Vec<Piece>], slice: Slice, mut run: Run) -> Option<Run> {
    let lib = library()?;
    let bases: Vec<u64> = run
        .states
        .iter_mut()
        .map(|s| s.as_mut_ptr() as u64)
        .collect();
    for pieces in launches {
        let seqs = seqs(pieces, |i| bases[i]);
        let p = GdnChunkParams {
            pieces: seqs.as_ptr() as u64,
            q: layer.q.as_ptr() as u64,
            k: layer.k.as_ptr() as u64,
            v: layer.v.as_ptr() as u64,
            beta: layer.beta.as_ptr() as u64,
            alpha: layer.alpha.as_ptr() as u64,
            out: run.out.as_mut_ptr() as u64,
            state_offset: u64_of(OFF * 4),
            piece_count: u32_of(pieces.len()),
            ..GdnChunkParams::default()
        };
        let grid = gc::gdn_chunk_grid(&p, slice).unwrap();
        // SAFETY: every address names a live host buffer of the documented size; the
        // states are written only through `bases` while `run` is not otherwise touched.
        unsafe { call_host(&lib, "qwen4_host_gdn_chunk", &p, grid[0], grid[1]) };
    }
    Some(run)
}

/// Pieces of every kind in one launch, over 400 positions and ten state images.
fn mixed() -> Vec<Piece> {
    vec![
        // From the zero state, ending in a partial chunk, stored at both chunk ends, at
        // its start and at its end.
        Piece {
            live: Some((0, 150)),
            writes: vec![(1, 64), (3, 128), (5, 0)],
            ..Piece::new(0, 150)
        },
        // One whole chunk in place, its first ten positions folded.
        Piece {
            out_from: 10,
            src: Some(4),
            live: Some((4, 64)),
            ..Piece::new(150, 64)
        },
        // One position.
        Piece {
            src: Some(6),
            live: Some((7, 1)),
            ..Piece::new(214, 1)
        },
        // Three chunks and a partial one, never stored live, written at its end and at
        // a chunk end, nearly all folded.
        Piece {
            out_from: 180,
            src: Some(8),
            live: Some((8, 186)),
            writes: vec![(9, 185), (2, 128)],
            ..Piece::new(215, 185)
        },
    ]
}

#[test]
fn host_body_is_the_reference() {
    let layer = Layer::new(0x9d1, 400);
    let start = Run::start(&layer, 10, 0x51);
    let pieces = mixed();
    let want = reference_run(&layer, &pieces, start.clone());
    assert!(want.first_difference(&start).is_some());
    for slice in Slice::ALL {
        let Some(got) = host_run(&layer, std::slice::from_ref(&pieces), slice, start.clone())
        else {
            return;
        };
        if let Some(d) = got.first_difference(&want) {
            panic!("{slice:?}: {d}");
        }
        println!("{slice:?}: the host body gives the reference's bits");
    }
}

#[test]
fn pieces_and_slices_change_no_bit() {
    let layer = Layer::new(0x9d2, 400);
    let start = Run::start(&layer, 10, 0x52);
    let pieces = mixed();
    let alone: Vec<Vec<Piece>> = pieces.iter().map(|p| vec![p.clone()]).collect();
    let Some(batched) = host_run(
        &layer,
        std::slice::from_ref(&pieces),
        Slice::V128,
        start.clone(),
    ) else {
        return;
    };
    for slice in Slice::ALL {
        let one_by_one = host_run(&layer, &alone, slice, start.clone()).unwrap();
        if let Some(d) = one_by_one.first_difference(&batched) {
            panic!("{slice:?} alone: {d}");
        }
    }
}

/// A piece of `count` from image 0 stored live into image 1, and the same piece cut at
/// `cuts`, each part a launch resumed from the image the part before wrote.
fn whole_and_cut(count: usize, cuts: &[usize]) -> (Vec<Vec<Piece>>, Vec<Vec<Piece>>) {
    let whole = vec![vec![Piece {
        src: Some(0),
        live: Some((1, count)),
        ..Piece::new(0, count)
    }]];
    let mut ends = cuts.to_vec();
    ends.push(count);
    let mut parts = Vec::new();
    let mut from = 0;
    for (n, &end) in ends.iter().enumerate() {
        // Parts hand over through images 2, 3, …; the last stores into image 1.
        let dst = if end == count { 1 } else { 2 + n };
        parts.push(vec![Piece {
            src: Some(if n == 0 { 0 } else { 1 + n }),
            live: Some((dst, end - from)),
            ..Piece::new(from, end - from)
        }]);
        from = end;
    }
    (whole, parts)
}

#[test]
fn a_piece_cut_at_grid_points_is_the_whole() {
    let layer = Layer::new(0x9d3, 300);
    for cuts in [&[128][..], &[64, 256], &[192]] {
        let (whole, parts) = whole_and_cut(300, cuts);
        let start = Run::start(&layer, 2 + cuts.len(), 0x53);
        let a = reference_run(&layer, &whole[0], start.clone());
        let mut b = start.clone();
        for part in &parts {
            b = reference_run(&layer, part, b);
        }
        // The handover images differ; the outputs and the final state may not.
        let same = |x: &Run, y: &Run| {
            x.out
                .iter()
                .zip(&y.out)
                .all(|(p, q)| p.to_bits() == q.to_bits())
                && x.states[1]
                    .iter()
                    .zip(&y.states[1])
                    .all(|(p, q)| p.to_bits() == q.to_bits())
        };
        assert!(same(&a, &b), "reference cut at {cuts:?}");
        let Some(h) = host_run(&layer, &whole, Slice::V64, start.clone()) else {
            return;
        };
        let hc = host_run(&layer, &parts, Slice::V64, start).unwrap();
        assert!(same(&h, &hc), "host cut at {cuts:?}");
        assert!(same(&h, &a), "host against the reference, cut at {cuts:?}");
    }
}

/// `(first, prefix, full)`: pieces from `first` of `prefix` and of `full` positions, the
/// shorter ending inside a chunk the longer runs whole or past: one position, a chunk but
/// one, one past a chunk, and ends that cross two chunks, from the grid and off it.
const PREFIXES: [(usize, usize, usize); 9] = [
    (0, 1, 64),
    (0, 63, 64),
    (0, 1, 2),
    (0, 65, 128),
    (0, 63, 100),
    (0, 65, 130),
    (0, 100, 192),
    (0, 130, 192),
    (37, 191, 300),
];

/// The pieces of [`PREFIXES`]' `(first, n)` from state image 0, stored nowhere.
fn prefix_piece(first: usize, n: usize) -> Vec<Piece> {
    vec![Piece {
        src: Some(0),
        ..Piece::new(first, n)
    }]
}

/// The first output word of positions `first .. first + prefix` at which two runs differ.
fn prefix_difference(a: &Run, b: &Run, first: usize, prefix: usize) -> Option<String> {
    (first * VH * D..(first + prefix) * VH * D)
        .find(|&i| a.out[i].to_bits() != b.out[i].to_bits())
        .map(|i| {
            format!(
                "position {} head {} column {}: {} vs {}",
                i / (VH * D),
                i / D % VH,
                i % D,
                a.out[i],
                b.out[i]
            )
        })
}

/// A piece ending inside a chunk gives the same output bits over its positions as a
/// longer piece over the same inputs, whose chunk runs on past them: its padded rows add
/// exact zeros to the rows before them. Block hashes cannot tell the two apart, so the KV
/// a prefix's blocks hold must not either.
#[test]
fn a_partial_chunk_is_the_longer_pieces_prefix() {
    let layer = Layer::new(0x9d7, 400);
    let start = Run::start(&layer, 1, 0x57);
    let lib = library().is_some();
    for (first, prefix, full) in PREFIXES {
        let short = reference_run(&layer, &prefix_piece(first, prefix), start.clone());
        let long = reference_run(&layer, &prefix_piece(first, full), start.clone());
        if let Some(d) = prefix_difference(&short, &long, first, prefix) {
            panic!("reference, {prefix} of {full} from {first}: {d}");
        }
        if !lib {
            continue;
        }
        for slice in Slice::ALL {
            let piece = |n| vec![prefix_piece(first, n)];
            let short = host_run(&layer, &piece(prefix), slice, start.clone()).unwrap();
            let long = host_run(&layer, &piece(full), slice, start.clone()).unwrap();
            if let Some(d) = prefix_difference(&short, &long, first, prefix) {
                panic!("host {slice:?}, {prefix} of {full} from {first}: {d}");
            }
        }
    }
}

/// Root-mean-square of `a − b` over that of `b`, and the largest `|a − b|`.
fn distance(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += (x - y) * (x - y);
        den += y * y;
        max = max.max((x - y).abs());
    }
    ((num / den).sqrt(), max)
}

#[test]
fn the_chunked_form_is_near_the_serial_recurrence() {
    const N: usize = 1024;
    let layer = Layer::new(0x9d4, N);
    let inp = layer.inputs();
    let per_head: Vec<[(f64, f64); 6]> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..VH)
            .map(|head| {
                let (inp, layer) = (&inp, &layer);
                scope.spawn(move || {
                    let kh = head / 2;
                    // The chunked form.
                    let mut chunked_state = vec![0.0f32; HEAD];
                    let chunked = reference::piece(inp, head, 0, N, &mut chunked_state, |_, _| {});
                    // The model's serial f32 recurrence, outputs rounded as the kernels'.
                    let mut serial_state = vec![0.0f32; HEAD];
                    let mut serial = vec![0.0f32; N * D];
                    // An f64 recurrence.
                    let mut exact_state = vec![0.0f64; HEAD];
                    let mut exact = vec![0.0f64; N * D];
                    for pos in 0..N {
                        let q = &layer.q[(pos * KH + kh) * D..][..D];
                        let k = &layer.k[(pos * KH + kh) * D..][..D];
                        let v = &layer.v[(pos * VH + head) * D..][..D];
                        let (alpha, beta) =
                            (layer.alpha[pos * VH + head], layer.beta[pos * VH + head]);
                        let out = &mut serial[pos * D..][..D];
                        recurrent_step(&mut serial_state, q, k, v, alpha, beta, out);
                        for o in out.iter_mut() {
                            *o = bf16_round(*o);
                        }
                        let s = &mut exact_state;
                        for x in s.iter_mut() {
                            *x *= f64::from(alpha);
                        }
                        for j in 0..D {
                            let r: f64 = (0..D).map(|i| s[i * D + j] * f64::from(k[i])).sum();
                            let delta = (f64::from(v[j]) - r) * f64::from(beta);
                            for i in 0..D {
                                s[i * D + j] += f64::from(k[i]) * delta;
                            }
                        }
                        for j in 0..D {
                            exact[pos * D + j] =
                                (0..D).map(|i| s[i * D + j] * f64::from(q[i])).sum();
                        }
                    }
                    let f = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>();
                    [
                        distance(&f(&chunked), &exact),
                        distance(&f(&serial), &exact),
                        distance(&f(&chunked_state), &exact_state),
                        distance(&f(&serial_state), &exact_state),
                        distance(&f(&chunked), &f(&serial)),
                        distance(&f(&chunked_state), &f(&serial_state)),
                    ]
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let worst = |i: usize| {
        per_head
            .iter()
            .fold((0.0f64, 0.0f64), |(r, m), h| (r.max(h[i].0), m.max(h[i].1)))
    };
    let names = [
        "chunked outputs",
        "serial f32 outputs",
        "chunked state",
        "serial f32 state",
        "chunked outputs from the serial f32 recurrence's",
        "chunked state from the serial f32 recurrence's",
    ];
    for (i, name) in names.iter().enumerate() {
        let (rel, max) = worst(i);
        let from = if i < 4 { " from f64" } else { "" };
        println!(
            "{name}{from} over {N} positions: worst head rel. RMS {rel:.3e}, max |d| {max:.3e}"
        );
    }
    // BF16 operands put the chunked form within a few BF16 roundings of the recurrence;
    // the serial form's outputs carry one.
    assert!(worst(0).0 < 1.5e-2, "{:?}", worst(0));
    assert!(worst(2).0 < 1.5e-2, "{:?}", worst(2));
    assert!(worst(1).0 < 5e-3, "{:?}", worst(1));
    assert!(worst(4).0 < 1.5e-2, "{:?}", worst(4));
}

#[test]
fn committed_mixes_are_grid_pieces() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/qwen4_gdn_mix");
    for (name, cap, steps) in [
        ("b", 512, 16),
        ("c", 512, 16),
        ("one-512", 512, 1),
        ("one-2k", 2048, 1),
        ("eight-2k", 2048, 1),
    ] {
        let text = std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["draft"], 3, "{name}");
        let list = v["steps"].as_array().unwrap();
        assert_eq!(list.len(), steps, "{name}");
        for step in list {
            let pieces = step["pieces"].as_array().unwrap();
            assert!(!pieces.is_empty(), "{name}");
            for p in pieces {
                let (offset, n) = (p[0].as_u64().unwrap(), p[1].as_u64().unwrap());
                assert!(offset % 64 == 0 && n > 0 && n <= cap, "{name}: {p}");
            }
            assert!(
                step["serial"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|n| n.as_u64().unwrap() > 0)
            );
            assert!(step["decode_seats"].as_u64().unwrap() <= 128, "{name}");
        }
    }
}

// ---- the device ----

struct OnDevice<'a> {
    gpu: &'a Gpu,
    chunk: &'a Qwen4GdnChunk,
}

impl OnDevice<'_> {
    fn run(&self, layer: &Layer, launches: &[Vec<Piece>], slice: Slice, run: &Run) -> Run {
        let stream = self.gpu.stream();
        let q = stream.clone_htod(&layer.q).unwrap();
        let k = stream.clone_htod(&layer.k).unwrap();
        let v = stream.clone_htod(&layer.v).unwrap();
        let beta = stream.clone_htod(&layer.beta).unwrap();
        let alpha = stream.clone_htod(&layer.alpha).unwrap();
        let out = stream.clone_htod(&run.out).unwrap();
        let flat: Vec<f32> = run.states.concat();
        let states: CudaSlice<f32> = stream.clone_htod(&flat).unwrap();
        let base = dptr(&states, stream);
        let image = |i: usize| base + u64_of(i * (OFF + STATE) * 4);
        let mut keep = Vec::new();
        for pieces in launches {
            let seqs = seqs(pieces, image);
            // SAFETY: DnSeq is plain repr(C) data without padding.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    seqs.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(seqs.as_slice()),
                )
            };
            let seqs = stream.clone_htod(bytes).unwrap();
            let p = GdnChunkParams {
                pieces: dptr(&seqs, stream),
                q: dptr(&q, stream),
                k: dptr(&k, stream),
                v: dptr(&v, stream),
                beta: dptr(&beta, stream),
                alpha: dptr(&alpha, stream),
                out: dptr(&out, stream),
                state_offset: u64_of(OFF * 4),
                piece_count: u32_of(pieces.len()),
                ..GdnChunkParams::default()
            };
            // SAFETY: every address names a live allocation of this context; the readback
            // below drains the stream before any is dropped.
            unsafe { self.chunk.forward(self.gpu, &p, slice).unwrap() };
            keep.push(seqs);
        }
        let flat = stream.clone_dtoh(&states).unwrap();
        Run {
            out: stream.clone_dtoh(&out).unwrap(),
            states: flat.chunks(OFF + STATE).map(<[f32]>::to_vec).collect(),
        }
    }
}

/// The relative RMS and largest distance of `got` from `want` over the words `want`
/// changed from `start`; every other word must be as it was.
fn written_distance(got: &Run, want: &Run, start: &Run) -> (f64, f64) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut take = |g: &[f32], w: &[f32], s: &[f32], what: &str| {
        for i in 0..w.len() {
            if w[i].to_bits() == s[i].to_bits() {
                assert_eq!(g[i].to_bits(), s[i].to_bits(), "{what} word {i} written");
            } else {
                a.push(f64::from(g[i]));
                b.push(f64::from(w[i]));
            }
        }
    };
    take(&got.out, &want.out, &start.out, "output");
    for (i, ((g, w), s)) in got
        .states
        .iter()
        .zip(&want.states)
        .zip(&start.states)
        .enumerate()
    {
        take(g, w, s, &format!("state {i}"));
    }
    distance(&a, &b)
}

/// [`a_partial_chunk_is_the_longer_pieces_prefix`] on the device, at every slice width.
#[test]
fn partial_chunks_on_the_device() {
    let Some(su) = setup("partial_chunks_on_the_device") else {
        return;
    };
    let layer = Layer::new(0x9d8, 400);
    let start = Run::start(&layer, 1, 0x58);
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            Qwen4GdnChunk::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
        let chunk = Qwen4GdnChunk::from_module(module).unwrap();
        let d = OnDevice {
            gpu: &su.gpu,
            chunk: &chunk,
        };
        for (first, prefix, full) in PREFIXES {
            for slice in Slice::ALL {
                let short = d.run(&layer, &[prefix_piece(first, prefix)], slice, &start);
                let long = d.run(&layer, &[prefix_piece(first, full)], slice, &start);
                if let Some(diff) = prefix_difference(&short, &long, first, prefix) {
                    panic!("{arch:?} {slice:?}, {prefix} of {full} from {first}: {diff}");
                }
            }
        }
        println!("{arch:?}: a partial chunk gives its longer piece's bits over its positions");
    }
}

#[test]
fn chunked_forward_on_the_device() {
    let Some(su) = setup("chunked_forward_on_the_device") else {
        return;
    };
    let layer = Layer::new(0x9d5, 400);
    let start = Run::start(&layer, 10, 0x55);
    let pieces = mixed();
    let want = reference_run(&layer, &pieces, start.clone());
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            Qwen4GdnChunk::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
        let chunk = Qwen4GdnChunk::from_module(module).unwrap();
        let d = OnDevice {
            gpu: &su.gpu,
            chunk: &chunk,
        };
        let mut by_slice = Vec::new();
        for slice in Slice::ALL {
            let got = d.run(&layer, std::slice::from_ref(&pieces), slice, &start);
            let (rel, max) = written_distance(&got, &want, &start);
            println!(
                "{arch:?} {slice:?}: from the reference rel. RMS {rel:.3e}, max |d| {max:.3e}"
            );
            assert!(rel < 2e-3, "{arch:?} {slice:?}: {rel} {max}");
            let alone: Vec<Vec<Piece>> = pieces.iter().map(|p| vec![p.clone()]).collect();
            let one_by_one = d.run(&layer, &alone, slice, &start);
            if let Some(diff) = one_by_one.first_difference(&got) {
                panic!("{arch:?} {slice:?}: pieces alone differ: {diff}");
            }
            by_slice.push(got);
        }
        let same_slices = by_slice
            .windows(2)
            .all(|w| w[0].first_difference(&w[1]).is_none());
        println!("{arch:?}: the slice widths give the same bits: {same_slices}");
        let cut_layer = Layer::new(0x9d6, 300);
        for cuts in [&[128][..], &[64, 256]] {
            let (whole, parts) = whole_and_cut(300, cuts);
            let start = Run::start(&cut_layer, 2 + cuts.len(), 0x56);
            let a = d.run(&cut_layer, &whole, Slice::V128, &start);
            let b = d.run(&cut_layer, &parts, Slice::V128, &start);
            assert!(
                a.out
                    .iter()
                    .zip(&b.out)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                    && a.states[1]
                        .iter()
                        .zip(&b.states[1])
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{arch:?}: cut at {cuts:?}"
            );
        }
        println!("{arch:?}: batching and cutting at grid points change no bit");
    }
}
