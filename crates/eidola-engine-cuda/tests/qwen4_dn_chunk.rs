//! The Qwen4 fast profile's DeltaNet recurrence in chunks (`qwen4_dn_chunk`).
//!
//! - `chunked_recurrence_on_the_host`: the kernel's body compiled for the host (its
//!   tensor-core products' steps each the exact sum rounded once), held to the f64
//!   recurrence ([`STATE_BOUND`], [`OUT_BOUND`]) over random runs, near-parallel keys
//!   with `β` near 1, decays that underflow, no decay, zero keys, and 32,768 positions;
//!   each position's outputs the same bits whatever the later positions of its chunk hold
//!   (none, other values, values whose updates overflow); a run split at every position
//!   and resumed from the state its first part stored at the chunk boundary before the
//!   split, the same bits as the whole run; runs batched in one launch at other offsets
//!   of the staged arrays, the same bits as alone; a state asked off a chunk boundary, or
//!   a live store, refused. Each body that is wrong in one way (the substitution without
//!   a term, the decays' exponents negated, the decays summed across chunks, the outputs'
//!   sums over later rows masked by a product, a reduction whose order follows the
//!   chunk's row count) fails the check that shows it.
//! - `chunked_recurrence_on_the_device`: the same on a device for the device's own image
//!   and the family image, and the error of one TF32 product in place of three, beside
//!   the serial recurrence's (`qwen4_dn_rec`). `EIDOLA_QWEN4_DEVICE_ONLY` narrows a run
//!   to the parts it names (`bounds`, `rows`, `splits`, `batch`, `refusals`, `tf32`), as a
//!   sanitizer's run does. Skipped, saying so, without a device or
//!   `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use std::ffi::c_void;

use cudarc::driver::CudaSlice;
use eidola_engine_cuda::deltanet::{DnRecParams, DnSeq, KEY_DIM, dn_rec_grid};
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen4::abi::{DN_CHUNK, DnChunkParams};
use eidola_engine_cuda::qwen4::kernels::{Qwen4DnChunk, Qwen4DnRec, dn_chunk_grid};
use eidola_engine_cuda::{Gpu, ImageSource, KernelModule};
use eidola_engine_model::rounding::{bf16_round, exp32};
use qwen4_common::{Lcg, library, setup};

const DK: usize = KEY_DIM as usize;
const C: usize = DN_CHUNK as usize;

/// The largest relative (Frobenius) error of a run's state against the f64 recurrence,
/// at any depth.
const STATE_BOUND: f64 = 1e-5;
/// The largest relative error of a run's outputs (BF16) against the f64 recurrence's.
const OUT_BOUND: f64 = 4e-3;

/// The body variants of `qwen4_host_dn_chunk_variant` (`csrc/qwen4_dn_chunk.cuh`).
const FORM: u32 = 0;
const TF32: u32 = 1;
const TOOTH_SUBST: u32 = 2;
const TOOTH_DECAY: u32 = 3;
const TOOTH_CARRY: u32 = 4;
const TOOTH_MASK: u32 = 5;
const TOOTH_WIDTH: u32 = 6;
/// With any variant: its outputs stored unrounded, for the bitwise comparisons (a BF16
/// rounding hides most differences of an ulp).
const RAW: u32 = 0x100;
const BAD_INDEX: u32 = 4;

/// One layer's inputs: keys and queries (`[pos][k_heads][128]`, unit length, the queries
/// scaled as the model's), values (`[pos][v_heads][v_dim]`), gates and log decays
/// (`[pos][v_heads]`).
#[derive(Clone)]
struct Inputs {
    k_heads: usize,
    v_heads: usize,
    v_dim: usize,
    positions: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    g: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Random keys, `β` in [0.5, 1), decays from barely to fast.
    Random,
    /// Near-parallel keys and `β` near 1: the substitution's hardest case.
    Parallel,
    /// Decays of `e^-30`: every state nearly forgotten each position.
    Underflow,
    /// No decay at all.
    NoDecay,
    /// Every third key zero.
    ZeroKeys,
}

fn unit(x: &[f32], scale: f32) -> Vec<f32> {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    x.iter().map(|v| v / norm * scale).collect()
}

impl Inputs {
    fn new(kind: Kind, seed: u64, heads: (usize, usize), v_dim: usize, positions: usize) -> Self {
        let (k_heads, v_heads) = heads;
        let mut r = Lcg(seed);
        #[allow(clippy::cast_precision_loss)]
        let q_scale = 1.0 / (DK as f32).sqrt();
        let anchor: Vec<f32> = (0..DK).map(|_| r.f32()).collect();
        let (mut q, mut k) = (Vec::new(), Vec::new());
        for pos in 0..positions {
            for _ in 0..k_heads {
                let qr: Vec<f32> = (0..DK).map(|_| r.f32()).collect();
                q.extend(unit(&qr, q_scale));
                let kr: Vec<f32> = match kind {
                    Kind::Parallel => anchor.iter().map(|a| a + 0.01 * r.f32()).collect(),
                    _ => (0..DK).map(|_| r.f32()).collect(),
                };
                if kind == Kind::ZeroKeys && pos % 3 == 0 {
                    k.extend(vec![0.0f32; DK]);
                } else {
                    k.extend(unit(&kr, 1.0));
                }
            }
        }
        let v = r.bf16s(positions * v_heads * v_dim, 2.0);
        let beta = (0..positions * v_heads)
            .map(|_| match kind {
                Kind::Parallel => bf16_round(0.995 + 0.004 * r.f32().abs()),
                _ => bf16_round(0.75 + 0.25 * r.f32()),
            })
            .collect();
        let g = (0..positions * v_heads)
            .map(|_| match kind {
                Kind::Underflow => -30.0,
                Kind::NoDecay => 0.0,
                // `-e^u`, `u` in [-6, 0): decays from 0.9975 to 0.37.
                _ => -exp32(3.0 * r.f32() - 3.0),
            })
            .collect();
        Inputs {
            k_heads,
            v_heads,
            v_dim,
            positions,
            q,
            k,
            v,
            beta,
            g,
        }
    }

    fn state_len(&self) -> usize {
        self.v_heads * DK * self.v_dim
    }

    /// The serial recurrence's decays (`exp32(g)`).
    fn alpha(&self) -> Vec<f32> {
        self.g.iter().map(|&g| exp32(g)).collect()
    }
}

/// The recurrence in f64 from `from` over `count` positions from `first`: the state
/// after each of `keep` positions (relative), and every output.
fn reference(
    inp: &Inputs,
    from: &[f64],
    first: usize,
    count: usize,
    keep: &[usize],
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let (vh, vd) = (inp.v_heads, inp.v_dim);
    let mut st = from.to_vec();
    let mut out = vec![0.0f64; count * vh * vd];
    let mut kept = Vec::new();
    if keep.contains(&0) {
        kept.push(st.clone());
    }
    for u in 0..count {
        let pos = first + u;
        for h in 0..vh {
            let kh = h / (vh / inp.k_heads);
            let at = (pos * inp.k_heads + kh) * DK;
            let alpha = f64::from(inp.g[pos * vh + h]).exp();
            let beta = f64::from(inp.beta[pos * vh + h]);
            for j in 0..vd {
                let mut r = 0.0;
                for i in 0..DK {
                    let s = &mut st[(h * DK + i) * vd + j];
                    *s *= alpha;
                    r += *s * f64::from(inp.k[at + i]);
                }
                let delta = (f64::from(inp.v[(pos * vh + h) * vd + j]) - r) * beta;
                let mut o = 0.0;
                for i in 0..DK {
                    let s = &mut st[(h * DK + i) * vd + j];
                    *s += f64::from(inp.k[at + i]) * delta;
                    o += *s * f64::from(inp.q[at + i]);
                }
                out[(u * vh + h) * vd + j] = o;
            }
        }
        if keep.contains(&(u + 1)) {
            kept.push(st.clone());
        }
    }
    (kept, out)
}

/// `‖got − want‖ / ‖want‖` (infinite for a non-finite value).
fn rel(got: &[f32], want: &[f64]) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() {
            return f64::INFINITY;
        }
        d += (f64::from(g) - w).powi(2);
        n += w * w;
    }
    (d / n).sqrt()
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn u32_of(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

fn same(what: &str, got: &[f32], want: &[f32]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{what}: {} values against {}",
            got.len(),
            want.len()
        ));
    }
    match got
        .iter()
        .zip(want)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        Some(i) => Err(format!(
            "{what}: element {i} of {}: {} against {}",
            want.len(),
            got[i],
            want[i]
        )),
        None => Ok(()),
    }
}

// ---- launches ----

/// Where a case's launches run.
trait Backend {
    /// A buffer holding `bytes`: its index and address.
    fn put(&mut self, bytes: &[u8]) -> (usize, u64);
    fn read(&self, i: usize) -> Vec<u8>;
    /// The chunked recurrence's `variant` over `p`.
    fn chunk(&self, variant: u32, p: &DnChunkParams);
    /// The serial fast recurrence over `p`.
    fn serial(&self, p: &DnRecParams);
    /// The variants this backend runs.
    fn variants(&self) -> &'static [u32];
}

/// A case's inputs on a backend.
struct Placed {
    q: u64,
    k: u64,
    v: u64,
    beta: u64,
    alpha: u64,
    g: u64,
}

fn place(b: &mut dyn Backend, inp: &Inputs) -> Placed {
    Placed {
        q: b.put(&le_f32(&inp.q)).1,
        k: b.put(&le_f32(&inp.k)).1,
        v: b.put(&le_f32(&inp.v)).1,
        beta: b.put(&le_f32(&inp.beta)).1,
        alpha: b.put(&le_f32(&inp.alpha())).1,
        g: b.put(&le_f32(&inp.g)).1,
    }
}

/// One run of a launch: positions `first .. first + count` from the state at `src`
/// (none: zero), outputs from `out_from` on, the states after `writes` positions stored.
#[derive(Clone)]
struct Run {
    src: Option<u64>,
    first: usize,
    count: usize,
    out_from: usize,
    writes: Vec<usize>,
    live: bool,
}

impl Run {
    fn new(first: usize, count: usize) -> Run {
        Run {
            src: None,
            first,
            count,
            out_from: 0,
            writes: Vec::new(),
            live: false,
        }
    }
}

/// What a launch left: the output buffer, each run's writes (buffer indices), the live
/// stores' and the status word's buffers.
struct Ran {
    out: usize,
    writes: Vec<Vec<usize>>,
    live: Vec<usize>,
    status: usize,
}

/// Which recurrence a launch runs.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Chunk(u32),
    Serial,
}

fn launch(b: &mut dyn Backend, inp: &Inputs, at: &Placed, entry: Entry, runs: &[Run]) -> Ran {
    let bytes = inp.state_len() * 4;
    let (out, out_addr) = b.put(&vec![0u8; inp.positions * inp.v_heads * inp.v_dim * 4]);
    let (status, status_addr) = b.put(&[0u8; 4]);
    let mut seqs = Vec::new();
    let (mut writes, mut live) = (Vec::new(), Vec::new());
    for r in runs {
        let (li, la) = b.put(&vec![0u8; bytes]);
        live.push(li);
        let mut seq = DnSeq {
            src: r.src.unwrap_or(0),
            live: if r.live { la } else { 0 },
            first: u32_of(r.first),
            count: u32_of(r.count),
            out_from: u32_of(r.out_from),
            live_after: u32_of(if r.live { r.count } else { r.count + 1 }),
            writes: u32_of(r.writes.len()),
            ..DnSeq::default()
        };
        let mut w = Vec::new();
        for (x, &after) in r.writes.iter().enumerate() {
            let (wi, wa) = b.put(&vec![0u8; bytes]);
            seq.write_dst[x] = wa;
            seq.write_after[x] = u32_of(after);
            w.push(wi);
        }
        writes.push(w);
        seqs.push(seq);
    }
    let seq_bytes: Vec<u8> = seqs
        .iter()
        .flat_map(|s| {
            // SAFETY: `DnSeq` is `repr(C)` plain data of 88 bytes.
            unsafe {
                std::slice::from_raw_parts(std::ptr::from_ref(s).cast::<u8>(), size_of::<DnSeq>())
            }
            .to_vec()
        })
        .collect();
    let (_, seqs_addr) = b.put(&seq_bytes);
    let rec = DnRecParams {
        seqs: seqs_addr,
        q: at.q,
        k: at.k,
        v: at.v,
        beta: at.beta,
        alpha: at.alpha,
        out: out_addr,
        state_offset: 0,
        seq_count: u32_of(runs.len()),
        k_heads: u32_of(inp.k_heads),
        v_heads: u32_of(inp.v_heads),
        k_dim: KEY_DIM,
        v_dim: u32_of(inp.v_dim),
        reserved: 0,
    };
    match entry {
        Entry::Chunk(v) => b.chunk(
            v,
            &DnChunkParams {
                rec,
                g: at.g,
                status: status_addr,
            },
        ),
        Entry::Serial => b.serial(&rec),
    }
    Ran {
        out,
        writes,
        live,
        status,
    }
}

fn state(b: &dyn Backend, inp: &Inputs, i: usize) -> Vec<f32> {
    f32s(&b.read(i)[..inp.state_len() * 4])
}

/// The outputs of positions `from .. to` of a launch.
fn outs(b: &dyn Backend, inp: &Inputs, ran: &Ran, from: usize, to: usize) -> Vec<f32> {
    let w = inp.v_heads * inp.v_dim;
    f32s(&b.read(ran.out))[from * w..to * w].to_vec()
}

fn status(b: &dyn Backend, ran: &Ran) -> u32 {
    u32::from_le_bytes(b.read(ran.status)[..4].try_into().unwrap())
}

// ---- the checks ----

/// A run of `inp` from the zero state, its states stored after `writes` positions: the
/// largest state error against the f64 recurrence among them, and its outputs' error.
fn errors(b: &mut dyn Backend, inp: &Inputs, entry: Entry, writes: &[usize]) -> (f64, f64) {
    let at = place(b, inp);
    let run = Run {
        writes: writes.to_vec(),
        ..Run::new(0, inp.positions)
    };
    let ran = launch(b, inp, &at, entry, &[run]);
    let zero = vec![0.0f64; inp.state_len()];
    let (kept, out64) = reference(inp, &zero, 0, inp.positions, writes);
    let mut st = 0.0f64;
    for (x, want) in kept.iter().enumerate() {
        st = st.max(rel(&state(b, inp, ran.writes[0][x]), want));
    }
    (st, rel(&outs(b, inp, &ran, 0, inp.positions), &out64))
}

/// The cases the bounds hold over: each kind at 2,048 positions (two value heads of one
/// key head, two slices of columns each), and random inputs at 32,768.
fn bound_cases() -> Vec<(String, Inputs, Vec<usize>)> {
    let mut v = Vec::new();
    for (i, kind) in [
        Kind::Random,
        Kind::Parallel,
        Kind::Underflow,
        Kind::NoDecay,
        Kind::ZeroKeys,
    ]
    .into_iter()
    .enumerate()
    {
        v.push((
            format!("{kind:?}"),
            Inputs::new(kind, 0xc0 + i as u64, (1, 2), 48, 2048),
            vec![16, 512, 1024, 2048],
        ));
    }
    v.push((
        "Random, 32,768 positions".into(),
        Inputs::new(Kind::Random, 0xc9, (1, 1), 32, 32_768),
        vec![1024, 8192, 16_384, 32_768],
    ));
    v
}

/// The bounds: every case's state and outputs within [`STATE_BOUND`] and [`OUT_BOUND`]
/// for `variant`, printing each case's errors beside the serial recurrence's.
fn check_bounds(b: &mut dyn Backend, variant: u32, label: &str) -> Result<(), String> {
    for (name, inp, writes) in bound_cases() {
        let (st, out) = errors(b, &inp, Entry::Chunk(variant), &writes);
        let (sst, sout) = errors(b, &inp, Entry::Serial, &writes);
        println!(
            "{label} variant {variant}, {name}: state {st:.3e}, outputs {out:.3e} (serial: \
             state {sst:.3e}, outputs {sout:.3e})"
        );
        if !(st <= STATE_BOUND && out <= OUT_BOUND) {
            return Err(format!(
                "{name}: state error {st:.3e}, outputs {out:.3e} past the bounds"
            ));
        }
    }
    Ok(())
}

/// Each position's outputs the same bits whatever the later rows of its chunk hold: for
/// every row count `n`, a run of `n` positions from a stored state against a run of 16
/// whose rows from `n` on hold other values, or values whose updates overflow.
fn check_rows(b: &mut dyn Backend, variant: u32) -> Result<(), String> {
    let base = Inputs::new(Kind::Random, 0xd0, (1, 2), 48, 3 * C);
    let zero = vec![0.0f64; base.state_len()];
    let (kept, _) = reference(&base, &zero, 0, C, &[C]);
    #[allow(clippy::cast_possible_truncation)]
    let from: Vec<f32> = kept[0].iter().map(|&x| x as f32).collect();
    // Positions `C .. 2C` the chunk under test; `2C .. 3C` the other values, copied in.
    let mut other = base.clone();
    let (vh, vd) = (base.v_heads, base.v_dim);
    let mut huge = base.clone();
    for pos in C..2 * C {
        let src = pos + C;
        let at = |p: usize| p * DK..(p + 1) * DK;
        other.k.splice(at(pos), base.k[at(src)].to_vec());
        other.q.splice(at(pos), base.q[at(src)].to_vec());
        for x in 0..vh * vd {
            other.v[pos * vh * vd + x] = base.v[src * vh * vd + x];
        }
        for h in 0..vh {
            other.beta[pos * vh + h] = base.beta[src * vh + h];
            other.g[pos * vh + h] = base.g[src * vh + h];
            huge.beta[pos * vh + h] = 1.0;
            huge.g[pos * vh + h] = 0.0;
        }
        // One key, its sign alternating, and the largest value: each row's `U` adds the
        // last's, and overflows.
        let sign = if pos % 2 == 0 { 1.0 } else { -1.0 };
        let key: Vec<f32> = base.k[at(C)].iter().map(|x| x * sign).collect();
        huge.k.splice(at(pos), key);
        for x in 0..vh * vd {
            huge.v[pos * vh * vd + x] = f32::MAX;
        }
    }
    for n in 1..=C {
        // The row-`n` inputs alone, then each filling.
        let mut want: Option<Vec<f32>> = None;
        for (fill, inp) in [
            ("none", &base),
            ("other values", &other),
            ("overflow", &huge),
        ] {
            let mut inp = inp.clone();
            // Rows before `n` are the base's.
            for pos in C..C + n {
                let at = pos * DK..(pos + 1) * DK;
                inp.k.splice(at.clone(), base.k[at.clone()].to_vec());
                inp.q.splice(at.clone(), base.q[at].to_vec());
                for x in 0..vh * vd {
                    inp.v[pos * vh * vd + x] = base.v[pos * vh * vd + x];
                }
                for h in 0..vh {
                    inp.beta[pos * vh + h] = base.beta[pos * vh + h];
                    inp.g[pos * vh + h] = base.g[pos * vh + h];
                }
            }
            let at = place(b, &inp);
            let src = b.put(&le_f32(&from)).1;
            let run = Run {
                src: Some(src),
                ..Run::new(C, if fill == "none" { n } else { C })
            };
            let ran = launch(b, &inp, &at, Entry::Chunk(variant | RAW), &[run]);
            let got = outs(b, &inp, &ran, C, C + n);
            match &want {
                None => want = Some(got),
                Some(w) => same(&format!("{n} rows, later rows {fill}"), &got, w)?,
            }
        }
    }
    Ok(())
}

/// A run split at every position, its second part resumed from the state its first part
/// stored at the chunk boundary before the split (outputs from the split on): the whole
/// run's outputs and final state.
fn check_splits(b: &mut dyn Backend, variant: u32, every: bool) -> Result<(), String> {
    let n = 10 * C;
    let inp = Inputs::new(Kind::Random, 0xd5, (1, 2), 48, n);
    let at = place(b, &inp);
    let whole = launch(
        b,
        &inp,
        &at,
        Entry::Chunk(variant | RAW),
        &[Run {
            writes: vec![3 * C, 6 * C, n],
            ..Run::new(0, n)
        }],
    );
    let want_out = outs(b, &inp, &whole, 0, n);
    let want_state = state(b, &inp, whole.writes[0][2]);
    let w = inp.v_heads * inp.v_dim;
    let points: Vec<usize> = if every {
        (1..n).collect()
    } else {
        vec![1, 15, 16, 17, 31, 47, 48, 100, 159]
    };
    for p in points {
        let bnd = p / C * C;
        let first = launch(
            b,
            &inp,
            &at,
            Entry::Chunk(variant | RAW),
            &[Run {
                writes: if bnd > 0 { vec![bnd] } else { vec![] },
                ..Run::new(0, p)
            }],
        );
        same(
            &format!("split at {p}: outputs before it"),
            &outs(b, &inp, &first, 0, p),
            &want_out[..p * w],
        )?;
        let src = (bnd > 0).then(|| {
            let s = state(b, &inp, first.writes[0][0]);
            b.put(&le_f32(&s)).1
        });
        let second = launch(
            b,
            &inp,
            &at,
            Entry::Chunk(variant | RAW),
            &[Run {
                src,
                out_from: p - bnd,
                writes: vec![n - bnd],
                ..Run::new(bnd, n - bnd)
            }],
        );
        same(
            &format!("split at {p}: outputs after it"),
            &outs(b, &inp, &second, p, n),
            &want_out[p * w..],
        )?;
        same(
            &format!("split at {p}: the final state"),
            &state(b, &inp, second.writes[0][0]),
            &want_state,
        )?;
    }
    Ok(())
}

/// Runs batched in one launch, at offsets of the staged arrays that are no multiple of a
/// chunk, each the same bits as alone.
fn check_batch(b: &mut dyn Backend, variant: u32) -> Result<(), String> {
    let inp = Inputs::new(Kind::Random, 0xd9, (1, 2), 48, 200);
    let at = place(b, &inp);
    let alone_a = launch(
        b,
        &inp,
        &at,
        Entry::Chunk(variant | RAW),
        &[Run {
            writes: vec![32],
            ..Run::new(7, 40)
        }],
    );
    let stored = state(b, &inp, alone_a.writes[0][0]);
    let src = b.put(&le_f32(&stored)).1;
    let runs = [
        Run {
            writes: vec![32],
            ..Run::new(7, 40)
        },
        Run {
            out_from: 50,
            writes: vec![48, 96],
            ..Run::new(50, 99)
        },
        Run {
            src: Some(src),
            out_from: 5,
            writes: vec![32],
            ..Run::new(160, 33)
        },
    ];
    let batched = launch(b, &inp, &at, Entry::Chunk(variant | RAW), &runs);
    for (x, r) in runs.iter().enumerate() {
        let alone = launch(
            b,
            &inp,
            &at,
            Entry::Chunk(variant | RAW),
            std::slice::from_ref(r),
        );
        let (from, to) = (r.first + r.out_from, r.first + r.count);
        same(
            &format!("run {x} batched: outputs"),
            &outs(b, &inp, &batched, from, to),
            &outs(b, &inp, &alone, from, to),
        )?;
        for (y, _) in r.writes.iter().enumerate() {
            same(
                &format!("run {x} batched: write {y}"),
                &state(b, &inp, batched.writes[x][y]),
                &state(b, &inp, alone.writes[0][y]),
            )?;
        }
    }
    Ok(())
}

/// A state asked after a count of positions that is no whole number of chunks, or past
/// the run, or a live store: the bad-index status, and nothing stored.
fn check_refusals(b: &mut dyn Backend) -> Result<(), String> {
    let inp = Inputs::new(Kind::Random, 0xdd, (1, 2), 48, 64);
    let at = place(b, &inp);
    for (what, run) in [
        (
            "a write inside a chunk",
            Run {
                writes: vec![20],
                ..Run::new(0, 40)
            },
        ),
        (
            "a write past the run",
            Run {
                writes: vec![48],
                ..Run::new(0, 40)
            },
        ),
        (
            "a live store",
            Run {
                live: true,
                ..Run::new(0, 32)
            },
        ),
    ] {
        let ran = launch(b, &inp, &at, Entry::Chunk(FORM), std::slice::from_ref(&run));
        if status(b, &ran) != BAD_INDEX {
            return Err(format!("{what}: status {}", status(b, &ran)));
        }
        let stored = ran
            .writes
            .iter()
            .flatten()
            .chain(&ran.live)
            .any(|&i| b.read(i).iter().any(|&x| x != 0));
        if stored {
            return Err(format!("{what}: a state stored"));
        }
    }
    // A write at the run's last chunk boundary is no refusal.
    let ran = launch(
        b,
        &inp,
        &at,
        Entry::Chunk(FORM),
        &[Run {
            writes: vec![0, 32],
            ..Run::new(0, 40)
        }],
    );
    if status(b, &ran) != 0 {
        return Err("a write at a chunk boundary refused".into());
    }
    Ok(())
}

// ---- on the host ----

struct Host {
    lib: std::sync::Arc<libloading::Library>,
    bufs: Vec<Vec<u128>>,
}

impl Backend for Host {
    fn put(&mut self, bytes: &[u8]) -> (usize, u64) {
        let mut v = vec![0u128; bytes.len().div_ceil(16).max(1)];
        // SAFETY: `v` holds at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr().cast::<u8>(), bytes.len());
        }
        let addr = v.as_ptr() as u64;
        self.bufs.push(v);
        (self.bufs.len() - 1, addr)
    }
    fn read(&self, i: usize) -> Vec<u8> {
        let v = &self.bufs[i];
        // SAFETY: `v`'s bytes.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 16) }.to_vec()
    }
    fn chunk(&self, variant: u32, p: &DnChunkParams) {
        type F = unsafe extern "C" fn(*const c_void, u32, u32, u32);
        let grid = dn_chunk_grid(p).unwrap();
        // SAFETY: every address of `p` is one of this backend's live buffers, holding what
        // the struct names; the symbol takes a `Qw4DnChunkParams` and a variant.
        unsafe {
            let f: libloading::Symbol<F> = self
                .lib
                .get(b"qwen4_host_dn_chunk_variant\0")
                .expect("the chunked body");
            f(std::ptr::from_ref(p).cast(), grid[0], grid[1], variant);
        }
    }
    fn serial(&self, p: &DnRecParams) {
        let grid = dn_rec_grid(p).unwrap();
        // SAFETY: as `chunk`'s.
        unsafe { qwen4_common::call_host(&self.lib, "qwen4_host_dn_rec", p, grid[0], grid[1]) };
    }
    fn variants(&self) -> &'static [u32] {
        &[FORM, TF32]
    }
}

/// Every check of the production body, then the measured one-product variant's bounds
/// (printed), then each wrong body's failure.
#[test]
fn chunked_recurrence_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let mut h = Host {
        lib,
        bufs: Vec::new(),
    };
    check_bounds(&mut h, FORM, "host").unwrap();
    h.bufs.clear();
    check_rows(&mut h, FORM).unwrap();
    h.bufs.clear();
    check_splits(&mut h, FORM, true).unwrap();
    h.bufs.clear();
    check_batch(&mut h, FORM).unwrap();
    check_refusals(&mut h).unwrap();
    h.bufs.clear();
    println!("host: the chunked body holds its bounds and its invariances");
    if let Err(e) = check_bounds(&mut h, TF32, "host") {
        println!("host: one TF32 product: {e}");
    }
    h.bufs.clear();
    for (tooth, what) in [
        (TOOTH_SUBST, "the substitution without a term"),
        (TOOTH_DECAY, "the decays' exponents negated"),
        (TOOTH_CARRY, "the decays summed across chunks"),
    ] {
        let e = check_bounds(&mut h, tooth, "host tooth").expect_err(what);
        println!("host: {what}: {e}");
        h.bufs.clear();
    }
    for (tooth, what) in [
        (TOOTH_MASK, "the outputs' sums masked by a product"),
        (TOOTH_WIDTH, "a reduction ordered by the row count"),
    ] {
        let e = check_rows(&mut h, tooth).expect_err(what);
        println!("host: {what}: {e}");
        h.bufs.clear();
    }
    let e = check_splits(&mut h, TOOTH_CARRY, false).expect_err("decays summed across chunks");
    println!("host: the decays summed across chunks: {e}");
}

// ---- on a device ----

struct Device<'g> {
    gpu: &'g Gpu,
    chunk: Qwen4DnChunk,
    serial: Qwen4DnRec,
    bufs: Vec<CudaSlice<u8>>,
}

impl Backend for Device<'_> {
    fn put(&mut self, bytes: &[u8]) -> (usize, u64) {
        let s = self.gpu.stream();
        let b = s.clone_htod(bytes).unwrap();
        let addr = dptr(&b, s);
        self.bufs.push(b);
        (self.bufs.len() - 1, addr)
    }
    fn read(&self, i: usize) -> Vec<u8> {
        self.gpu.stream().clone_dtoh(&self.bufs[i]).unwrap()
    }
    fn chunk(&self, variant: u32, p: &DnChunkParams) {
        // SAFETY: every address of `p` is one of this backend's live buffers, holding what
        // the struct names; the read-backs synchronise before they are dropped.
        unsafe {
            match variant {
                FORM => self.chunk.chunk(self.gpu, p),
                TF32 => self.chunk.chunk_tf32(self.gpu, p),
                v if v == FORM | RAW => self.chunk.chunk_raw(self.gpu, p),
                _ => unreachable!("the wrong bodies are the host's"),
            }
        }
        .unwrap();
    }
    fn serial(&self, p: &DnRecParams) {
        // SAFETY: as `chunk`'s.
        unsafe { self.serial.rec(self.gpu, p) }.unwrap();
    }
    fn variants(&self) -> &'static [u32] {
        &[FORM, TF32, FORM | RAW]
    }
}

#[test]
fn chunked_recurrence_on_the_device() {
    let Some(su) = setup("chunked_recurrence_on_the_device") else {
        return;
    };
    for &arch in &su.archs {
        let load = |image| {
            KernelModule::load_from(&su.gpu, &su.dir, image, ImageSource::Cubin(arch))
                .unwrap_or_else(|e| panic!("{arch:?} {image}: {e}"))
        };
        let mut d = Device {
            gpu: &su.gpu,
            chunk: Qwen4DnChunk::from_module(load(Qwen4DnChunk::IMAGE)).unwrap(),
            serial: Qwen4DnRec::from_module(load(Qwen4DnRec::IMAGE)).unwrap(),
            bufs: Vec::new(),
        };
        assert_eq!(d.variants(), [FORM, TF32, FORM | RAW]);
        let label = format!("{arch:?}");
        let part = qwen4_common::device_part;
        if part("bounds") {
            check_bounds(&mut d, FORM, &label).unwrap_or_else(|e| panic!("{label}: {e}"));
            d.bufs.clear();
        }
        if part("rows") {
            check_rows(&mut d, FORM).unwrap_or_else(|e| panic!("{label}: {e}"));
            d.bufs.clear();
        }
        if part("splits") {
            check_splits(&mut d, FORM, true).unwrap_or_else(|e| panic!("{label}: {e}"));
            d.bufs.clear();
        }
        if part("batch") {
            check_batch(&mut d, FORM).unwrap_or_else(|e| panic!("{label}: {e}"));
            d.bufs.clear();
        }
        if part("refusals") {
            check_refusals(&mut d).unwrap_or_else(|e| panic!("{label}: {e}"));
            d.bufs.clear();
        }
        // The measurement the three-product default rests on.
        if part("tf32") {
            if let Err(e) = check_bounds(&mut d, TF32, &label) {
                println!("{label}: one TF32 product: {e}");
            }
            d.bufs.clear();
        }
        let parts = ["bounds", "rows", "splits", "batch", "refusals", "tf32"];
        if parts.iter().all(|p| part(p)) {
            println!("{label}: the chunked recurrence holds its bounds and its invariances");
        } else {
            let ran: Vec<_> = parts.iter().filter(|p| part(p)).collect();
            println!("{label}: the chunked recurrence holds its parts {ran:?}");
        }
    }
}
