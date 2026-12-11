//! The Qwen4 fast profile's DeltaNet recurrence (`qwen4_dn_rec`): the shared recurrence's
//! lanes and tree with each product fused into the sum it joins.
//!
//! - `fused_model_bounds`: over 4,096 positions the fused order's state and outputs stay
//!   as close to the f64 recurrence as the exact order's do.
//! - `fast_recurrence_on_the_host`: the kernel's body compiled for the host gives the
//!   fused model's bits (outputs, every named state write and the live state) for a whole
//!   run, for the run split at any points and each part resumed from the state the one
//!   before stored, for a run resumed from a block's stored state with a fold before its
//!   outputs, and for runs batched in one launch; the exact recurrence's body gives the
//!   exact model's bits there (so the model is the kernels' arithmetic), and the
//!   entry over each lane's terms in reverse does not give the fused bits.
//! - `fast_recurrence_on_the_device`: the same on a device for the device's own image
//!   and the family image, both forms of the recurrence, and the reversed entry
//!   differing. Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.
//!
//! Each holds for state images whose rows move in 16-byte quads (the short form's
//! tile copies) and for images that do not: value heads of a width no multiple of four,
//! and every state address four bytes past a 16-byte boundary.

mod qwen4_common;

use cudarc::driver::CudaSlice;
use eidola_engine_cuda::deltanet::{DnRecParams, DnSeq, KEY_DIM, dn_rec_grid};
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen4::kernels::Qwen4DnRec;
use eidola_engine_cuda::{Gpu, ImageSource, KernelModule};
use eidola_engine_model::rounding::bf16_round;
use qwen4_common::{Lcg, call_host, library, setup};

const DK: usize = KEY_DIM as usize;

/// One layer's inputs: `positions` of keys and queries (`[pos][k_heads][128]`, unit
/// length, the queries scaled as the model's), values (`[pos][v_heads][v_dim]`), and
/// gates (`[pos][v_heads]`).
struct Inputs {
    k_heads: usize,
    v_heads: usize,
    v_dim: usize,
    positions: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    alpha: Vec<f32>,
}

fn unit(g: &mut Lcg, n: usize, scale: f32) -> Vec<f32> {
    let x: Vec<f32> = (0..n).map(|_| g.f32()).collect();
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    x.iter().map(|v| v / norm * scale).collect()
}

impl Inputs {
    fn new(seed: u64, k_heads: usize, v_heads: usize, v_dim: usize, positions: usize) -> Self {
        let mut g = Lcg(seed);
        let (mut q, mut k) = (Vec::new(), Vec::new());
        #[allow(clippy::cast_precision_loss)]
        let q_scale = 1.0 / (DK as f32).sqrt();
        for _ in 0..positions * k_heads {
            q.extend(unit(&mut g, DK, q_scale));
            k.extend(unit(&mut g, DK, 1.0));
        }
        let v = g.bf16s(positions * v_heads * v_dim, 2.0);
        let beta = (0..positions * v_heads)
            .map(|_| bf16_round(0.5 + 0.5 * g.f32()))
            .collect();
        // Decays from 0.6 to 1: some heads forget fast, some barely.
        let alpha = (0..positions * v_heads)
            .map(|_| (-0.25 * (1.0 + g.f32())).exp())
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
            alpha,
        }
    }

    fn state_len(&self) -> usize {
        self.v_heads * DK * self.v_dim
    }
}

/// How a column's sums take their products.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    /// The exact recurrence: each product rounded, then added.
    Exact,
    /// The fast recurrence: each product fused into its lane's sum.
    Fused,
}

/// A column's dot in the kernels' order: thread `l` of four holds values `l + 4n`; its
/// lane `a` takes `n = 4m + a` from +0 in ascending `m`; the thread's lanes are summed
/// `(0 + 2) + (1 + 3)`, the threads `(0 + 2) + (1 + 3)`, then +0.
fn dot(s: &[f32], x: &[f32], order: Order) -> f32 {
    let mut t = [0.0f32; 4];
    for (l, tl) in t.iter_mut().enumerate() {
        let mut acc = [0.0f32; 4];
        for m in 0..DK / 16 {
            for (a, acc_a) in acc.iter_mut().enumerate() {
                let i = l + 4 * (4 * m + a);
                *acc_a = match order {
                    Order::Exact => *acc_a + s[i] * x[i],
                    Order::Fused => s[i].mul_add(x[i], *acc_a),
                };
            }
        }
        *tl = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    }
    ((t[0] + t[2]) + (t[1] + t[3])) + 0.0
}

/// The recurrence over `positions` from `state`: every position's state (`[pos + 1]`, the
/// state after it) and output (BF16-rounded).
fn model(inp: &Inputs, order: Order, from: &[f32], first: usize, count: usize) -> Model {
    let (vh, vd) = (inp.v_heads, inp.v_dim);
    let mut st = from.to_vec();
    let mut states = vec![st.clone()];
    let mut out = vec![0.0f32; count * vh * vd];
    let mut col = vec![0.0f32; DK];
    for u in 0..count {
        let pos = first + u;
        for h in 0..vh {
            let kh = h / (vh / inp.k_heads);
            let at = (pos * inp.k_heads + kh) * DK;
            let (k, q) = (&inp.k[at..at + DK], &inp.q[at..at + DK]);
            let (alpha, beta) = (inp.alpha[pos * vh + h], inp.beta[pos * vh + h]);
            for j in 0..vd {
                for (i, c) in col.iter_mut().enumerate() {
                    *c = st[(h * DK + i) * vd + j] * alpha;
                }
                let r = dot(&col, k, order);
                let delta = (inp.v[(pos * vh + h) * vd + j] - r) * beta;
                for (i, c) in col.iter_mut().enumerate() {
                    *c = match order {
                        Order::Exact => *c + k[i] * delta,
                        Order::Fused => k[i].mul_add(delta, *c),
                    };
                    st[(h * DK + i) * vd + j] = *c;
                }
                out[(u * vh + h) * vd + j] = bf16_round(dot(&col, q, order));
            }
        }
        states.push(st.clone());
    }
    Model { states, out }
}

struct Model {
    states: Vec<Vec<f32>>,
    out: Vec<f32>,
}

/// The recurrence in f64 from the zero state: the final state and every output.
fn model_f64(inp: &Inputs) -> (Vec<f64>, Vec<f64>) {
    let (vh, vd) = (inp.v_heads, inp.v_dim);
    let mut st = vec![0.0f64; inp.state_len()];
    let mut out = vec![0.0f64; inp.positions * vh * vd];
    for pos in 0..inp.positions {
        for h in 0..vh {
            let kh = h / (vh / inp.k_heads);
            let at = (pos * inp.k_heads + kh) * DK;
            let alpha = f64::from(inp.alpha[pos * vh + h]);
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
                out[(pos * vh + h) * vd + j] = o;
            }
        }
    }
    (st, out)
}

/// `‖got − want‖ / ‖want‖`.
fn rel(got: &[f32], want: &[f64]) -> f64 {
    let (mut d, mut n) = (0.0, 0.0);
    for (&g, &w) in got.iter().zip(want) {
        d += (f64::from(g) - w).powi(2);
        n += w * w;
    }
    (d / n).sqrt()
}

/// The largest state and output relative errors the fused order may make over 4,096
/// positions, and how much larger than the exact order's they may be.
const STATE_BOUND: f64 = 1e-6;
const OUT_BOUND: f64 = 1e-5;
const OVER_EXACT: f64 = 1.5;

#[test]
fn fused_model_bounds() {
    for (seed, v_dim) in [(0xd17, 32usize), (0xd18, 64)] {
        let inp = Inputs::new(seed, 1, 2, v_dim, 4096);
        let zero = vec![0.0f32; inp.state_len()];
        let (st64, out64) = model_f64(&inp);
        let mut errs = Vec::new();
        for order in [Order::Exact, Order::Fused] {
            let m = model(&inp, order, &zero, 0, inp.positions);
            // Outputs before their BF16 rounding are not kept; the rounded ones carry
            // BF16's error, so the state is the bound that shows the order.
            let state = rel(m.states.last().unwrap(), &st64);
            let out = rel(&m.out, &out64);
            println!("{order:?}, v_dim {v_dim}: state {state:.3e}, outputs {out:.3e}");
            errs.push((state, out));
        }
        let ((se, oe), (sf, of)) = (errs[0], errs[1]);
        assert!(sf <= STATE_BOUND, "fused state error {sf:.3e}");
        assert!(
            sf <= OVER_EXACT * se,
            "fused {sf:.3e} against exact {se:.3e}"
        );
        // Both are BF16's rounding of nearly the same values.
        assert!(
            (of - oe).abs() <= OUT_BOUND,
            "outputs {of:.3e} against {oe:.3e}"
        );
    }
}

// ---- the kernels ----

/// Where a case's launches run.
trait Backend {
    /// A buffer holding `bytes`: its index and address.
    fn put(&mut self, bytes: &[u8]) -> (usize, u64);
    fn read(&self, i: usize) -> Vec<u8>;
    /// The recurrence entry `entry` over `p`.
    fn launch(&self, entry: Entry, p: &DnRecParams);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Entry {
    Fast,
    FastShort,
    Reversed,
    Exact,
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

/// A case's value head width and the bytes every state address is offset by
/// (`state_offset`).
#[derive(Clone, Copy, Debug)]
struct Shape {
    v_dim: usize,
    off: usize,
}

/// Value heads of whole quads, state images 16-byte aligned.
const QUADS: Shape = Shape { v_dim: 48, off: 0 };

/// The shapes every strict check runs: [`QUADS`], the state images four bytes past
/// alignment, and value heads ending in a partial quad.
const SHAPES: [Shape; 3] = [
    QUADS,
    Shape { v_dim: 48, off: 4 },
    Shape { v_dim: 46, off: 0 },
];

/// A state image holding `v` at `off` bytes into a new buffer: its address.
fn put_state(b: &mut dyn Backend, v: &[f32], off: usize) -> u64 {
    let mut bytes = vec![0u8; off];
    bytes.extend(le_f32(v));
    b.put(&bytes).1
}

/// The state image in buffer `i`, `off` bytes in.
fn state(b: &dyn Backend, inp: &Inputs, i: usize, off: usize) -> Vec<f32> {
    f32s(&b.read(i)[off..off + inp.state_len() * 4])
}

/// A case's inputs on a backend.
struct Placed {
    q: u64,
    k: u64,
    v: u64,
    beta: u64,
    alpha: u64,
}

fn place(b: &mut dyn Backend, inp: &Inputs) -> Placed {
    Placed {
        q: b.put(&le_f32(&inp.q)).1,
        k: b.put(&le_f32(&inp.k)).1,
        v: b.put(&le_f32(&inp.v)).1,
        beta: b.put(&le_f32(&inp.beta)).1,
        alpha: b.put(&le_f32(&inp.alpha)).1,
    }
}

/// One run of a launch: positions `first .. first + count` from the state at `src`
/// (none: zero), outputs from `out_from` on, the states after `writes` positions
/// stored, and the state after the run.
struct Run {
    src: Option<usize>,
    first: usize,
    count: usize,
    out_from: usize,
    writes: Vec<usize>,
}

/// What a launch's runs left: each run's live state and writes (buffer indices) and the
/// output buffer.
struct Ran {
    out: usize,
    live: Vec<usize>,
    writes: Vec<Vec<usize>>,
}

/// Launches `runs` (sources indexing `states`) through `entry`, every state image `off`
/// bytes into its buffer.
fn launch(
    b: &mut dyn Backend,
    inp: &Inputs,
    at: &Placed,
    (entry, off): (Entry, usize),
    runs: &[Run],
    states: &[u64],
) -> Ran {
    let bytes = inp.state_len() * 4 + off;
    let (out, out_addr) = b.put(&vec![0u8; inp.positions * inp.v_heads * inp.v_dim * 4]);
    let mut seqs = Vec::new();
    let (mut live, mut writes) = (Vec::new(), Vec::new());
    for r in runs {
        let (li, la) = b.put(&vec![0u8; bytes]);
        live.push(li);
        let mut seq = DnSeq {
            src: r.src.map_or(0, |s| states[s]),
            live: la,
            first: u32_of(r.first),
            count: u32_of(r.count),
            out_from: u32_of(r.out_from),
            live_after: u32_of(r.count),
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
    let p = DnRecParams {
        seqs: seqs_addr,
        q: at.q,
        k: at.k,
        v: at.v,
        beta: at.beta,
        alpha: at.alpha,
        out: out_addr,
        state_offset: off as u64,
        seq_count: u32_of(runs.len()),
        k_heads: u32_of(inp.k_heads),
        v_heads: u32_of(inp.v_heads),
        k_dim: KEY_DIM,
        v_dim: u32_of(inp.v_dim),
        reserved: 0,
    };
    b.launch(entry, &p);
    Ran { out, live, writes }
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    let g: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
    let w: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
    if let Some(i) = g.iter().zip(&w).position(|(a, b)| a != b) {
        panic!(
            "{what}: element {i} of {}: {} against {}",
            w.len(),
            got[i],
            want[i]
        );
    }
    assert_eq!(g.len(), w.len(), "{what}");
}

/// The outputs of positions `from .. to` of a launch's output buffer.
fn outs(b: &dyn Backend, inp: &Inputs, ran: &Ran, from: usize, to: usize) -> Vec<f32> {
    let w = inp.v_heads * inp.v_dim;
    f32s(&b.read(ran.out))[from * w..to * w].to_vec()
}

/// Every check of one entry on one backend for `shape`: the whole run, the run split at
/// each point set, a resumption from a stored state with a fold, and runs batched in one
/// launch, each output and state required to be `order`'s model's. Unless `strict`, only
/// the whole run, returning whether it equals the model.
fn check(
    b: &mut dyn Backend,
    (entry, shape): (Entry, Shape),
    order: Order,
    label: &str,
    strict: bool,
) -> bool {
    let off = shape.off;
    let label = format!("{label} {shape:?}");
    let inp = Inputs::new(0xd1c, 2, 4, shape.v_dim, 100);
    let at = place(b, &inp);
    let zero = vec![0.0f32; inp.state_len()];
    let whole = model(&inp, order, &zero, 0, inp.positions);
    let w = inp.v_heads * inp.v_dim;
    let mut equal = true;
    let mut cmp = |what: String, got: &[f32], want: &[f32]| {
        if !strict {
            equal &= got
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        } else {
            same(&format!("{label} {entry:?}: {what}"), got, want);
        }
    };
    // The whole run, storing at three block boundaries.
    let ran = launch(
        b,
        &inp,
        &at,
        (entry, off),
        &[Run {
            src: None,
            first: 0,
            count: 100,
            out_from: 0,
            writes: vec![16, 32, 48],
        }],
        &[],
    );
    cmp("outputs".into(), &outs(b, &inp, &ran, 0, 100), &whole.out);
    cmp(
        "live state".into(),
        &state(b, &inp, ran.live[0], off),
        &whole.states[100],
    );
    for (x, after) in [16usize, 32, 48].into_iter().enumerate() {
        cmp(
            format!("state after {after}"),
            &state(b, &inp, ran.writes[0][x], off),
            &whole.states[after],
        );
    }
    if !strict {
        return equal;
    }
    // Split at each point set, each part from the state the one before left.
    for points in [
        vec![37usize],
        vec![16, 64],
        vec![1, 2, 3, 50, 99],
        vec![8, 9, 17],
    ] {
        let mut src: Option<u64> = None;
        let mut bounds = vec![0];
        bounds.extend(&points);
        bounds.push(100);
        for pair in bounds.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            let states: Vec<u64> = src.into_iter().collect();
            let ran = launch(
                b,
                &inp,
                &at,
                (entry, off),
                &[Run {
                    src: src.map(|_| 0),
                    first: from,
                    count: to - from,
                    out_from: 0,
                    writes: vec![],
                }],
                &states,
            );
            let got = f32s(&b.read(ran.out));
            cmp(
                format!("split at {points:?}: outputs {from}..{to}"),
                &got[from * w..to * w],
                &whole.out[from * w..to * w],
            );
            let live = state(b, &inp, ran.live[0], off);
            cmp(
                format!("split at {points:?}: state after {to}"),
                &live,
                &whole.states[to],
            );
            src = Some(put_state(b, &live, off));
        }
    }
    // A block's stored state (a cache hit at 32): fold to 40, then outputs to 100.
    let hit = put_state(b, &whole.states[32], off);
    let ran = launch(
        b,
        &inp,
        &at,
        (entry, off),
        &[Run {
            src: Some(0),
            first: 32,
            count: 68,
            out_from: 8,
            writes: vec![32],
        }],
        &[hit],
    );
    let got = f32s(&b.read(ran.out));
    cmp(
        "resumed at 32: outputs 40..100".into(),
        &got[40 * w..100 * w],
        &whole.out[40 * w..100 * w],
    );
    cmp(
        "resumed at 32: state after 64".into(),
        &state(b, &inp, ran.writes[0][0], off),
        &whole.states[64],
    );
    // Three runs batched in one launch, each as it runs alone.
    let from_20 = put_state(b, &whole.states[20], off);
    let runs = [
        Run {
            src: None,
            first: 0,
            count: 5,
            out_from: 0,
            writes: vec![],
        },
        Run {
            src: Some(0),
            first: 20,
            count: 1,
            out_from: 0,
            writes: vec![],
        },
        Run {
            src: Some(0),
            first: 20,
            count: 60,
            out_from: 59,
            writes: vec![],
        },
    ];
    let ran = launch(b, &inp, &at, (entry, off), &runs, &[from_20]);
    cmp(
        "batched: live states".into(),
        &[
            state(b, &inp, ran.live[0], off),
            state(b, &inp, ran.live[1], off),
            state(b, &inp, ran.live[2], off),
        ]
        .concat(),
        &[
            whole.states[5].clone(),
            whole.states[21].clone(),
            whole.states[80].clone(),
        ]
        .concat(),
    );
    let got = f32s(&b.read(ran.out));
    cmp(
        "batched: outputs".into(),
        &[&got[..5 * w], &got[20 * w..21 * w], &got[79 * w..80 * w]].concat(),
        &[
            &whole.out[..5 * w],
            &whole.out[20 * w..21 * w],
            &whole.out[79 * w..80 * w],
        ]
        .concat(),
    );
    equal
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
    fn launch(&self, entry: Entry, p: &DnRecParams) {
        let symbol = match entry {
            Entry::Fast | Entry::FastShort => "qwen4_host_dn_rec",
            Entry::Reversed => "qwen4_host_dn_rec_reversed",
            Entry::Exact => "qwen_host_dn_rec",
        };
        let grid = dn_rec_grid(p).unwrap();
        // SAFETY: every address of `p` is one of this backend's live buffers, holding what
        // the struct names.
        unsafe { call_host(&self.lib, symbol, p, grid[0], grid[1]) };
    }
}

#[test]
fn fast_recurrence_on_the_host() {
    let Some(lib) = library() else {
        return;
    };
    let mut h = Host {
        lib,
        bufs: Vec::new(),
    };
    for shape in SHAPES {
        check(&mut h, (Entry::Exact, shape), Order::Exact, "host", true);
        check(&mut h, (Entry::Fast, shape), Order::Fused, "host", true);
    }
    assert!(
        !check(
            &mut h,
            (Entry::Reversed, QUADS),
            Order::Fused,
            "host",
            false
        ),
        "host: the reversed lanes gave the fused bits"
    );
    assert!(
        !check(&mut h, (Entry::Exact, QUADS), Order::Fused, "host", false),
        "host: the exact recurrence gave the fused bits"
    );
    println!("host: the fast recurrence's body gives the fused model's bits");
}

// ---- on a device ----

struct Device<'g> {
    gpu: &'g Gpu,
    rec: Qwen4DnRec,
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
    fn launch(&self, entry: Entry, p: &DnRecParams) {
        // SAFETY: every address of `p` is one of this backend's live buffers, holding what
        // the struct names; the read-backs synchronise before they are dropped.
        unsafe {
            match entry {
                Entry::Fast => self.rec.rec(self.gpu, p),
                Entry::FastShort => self.rec.rec_short(self.gpu, p),
                Entry::Reversed => self.rec.rec_reversed(self.gpu, p),
                Entry::Exact => unreachable!("the exact recurrence is held by its own tests"),
            }
        }
        .unwrap();
    }
}

#[test]
fn fast_recurrence_on_the_device() {
    let Some(su) = setup("fast_recurrence_on_the_device") else {
        return;
    };
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            Qwen4DnRec::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
        let mut d = Device {
            gpu: &su.gpu,
            rec: Qwen4DnRec::from_module(module).unwrap(),
            bufs: Vec::new(),
        };
        let label = format!("{arch:?}");
        for shape in SHAPES {
            check(&mut d, (Entry::Fast, shape), Order::Fused, &label, true);
            check(
                &mut d,
                (Entry::FastShort, shape),
                Order::Fused,
                &label,
                true,
            );
        }
        assert!(
            !check(
                &mut d,
                (Entry::Reversed, QUADS),
                Order::Fused,
                &label,
                false
            ),
            "{arch:?}: the reversed lanes gave the fused bits"
        );
        println!("{arch:?}: both forms give the fused model's bits; the reversed lanes do not");
    }
}

/// The retained short recurrence and its production forms see the same inputs, including
/// every store before, within and after a run. Compare complete output allocations so
/// untouched positions, unaligned state prefixes and column tails are checked too.
fn retained_case(
    gpu: &Gpu,
    (rec, reference, general): (&Qwen4DnRec, &eidola_engine_cuda::Kernel, bool),
    inp: &Inputs,
    counts: &[usize],
    drafted: bool,
    folds: Option<&[usize]>,
    (off, input_pad, in_place): (usize, usize, bool),
) {
    use std::ffi::c_void;

    let stream = gpu.stream();
    let padded = |v: &[f32]| {
        let mut values = vec![0.0; input_pad];
        values.extend_from_slice(v);
        values
    };
    let q = stream.clone_htod(&padded(&inp.q)).unwrap();
    let k = stream.clone_htod(&padded(&inp.k)).unwrap();
    let v = stream.clone_htod(&inp.v).unwrap();
    let alpha = stream.clone_htod(&inp.alpha).unwrap();
    let beta = stream.clone_htod(&inp.beta).unwrap();
    let mut g = Lcg(0x5a7e);
    let state_bytes = off + inp.state_len() * 4 + 16;
    let source: Vec<u8> = (0..counts.len())
        .flat_map(|_| {
            let mut b = vec![0x91; off];
            b.extend(le_f32(&g.bf16s(inp.state_len(), 0.25)));
            b.extend([0x91; 16]);
            b
        })
        .collect();
    let mut sentinel = vec![0x6bu8; (5 * counts.len() * state_bytes).max(16)];
    if in_place {
        for i in 0..counts.len() {
            sentinel[i * 5 * state_bytes..(i * 5 + 1) * state_bytes]
                .copy_from_slice(&source[i * state_bytes..(i + 1) * state_bytes]);
        }
    }
    let source = stream.clone_htod(&source).unwrap();
    let output = vec![0x39u8; (inp.positions * inp.v_heads * inp.v_dim * 4).max(16)];
    let mut result = Vec::new();
    for old in [true, false] {
        let state = stream.clone_htod(&sentinel).unwrap();
        let out = stream.clone_htod(&output).unwrap();
        let base = dptr(&state, stream);
        let mut first = 0;
        let seqs: Vec<DnSeq> = counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let dst = base + (i * 5 * state_bytes) as u64;
                let fold = folds.map_or_else(
                    || if drafted { count.saturating_sub(4) } else { 0 },
                    |folds| folds[i],
                );
                let s = DnSeq {
                    src: if i % 3 == 0 {
                        0
                    } else if in_place {
                        dst
                    } else {
                        dptr(&source, stream) + (i * state_bytes) as u64
                    },
                    live: dst,
                    write_dst: std::array::from_fn(|w| dst + ((w + 1) * state_bytes) as u64),
                    first: u32_of(first),
                    count: u32_of(count),
                    out_from: u32_of(fold),
                    live_after: u32_of(if drafted {
                        (fold + 1).min(count)
                    } else {
                        count
                    }),
                    write_after: [
                        0,
                        u32_of(count / 2),
                        u32_of(count.saturating_sub(1)),
                        u32_of(count),
                    ],
                    writes: 4,
                    ..DnSeq::default()
                };
                first += count;
                s
            })
            .collect();
        assert!(first <= inp.positions);
        // SAFETY: DnSeq is plain repr(C) data without uninitialized padding.
        let seq_bytes = unsafe {
            std::slice::from_raw_parts(
                seqs.as_ptr().cast::<u8>(),
                std::mem::size_of_val(seqs.as_slice()),
            )
        };
        let seqs = stream
            .clone_htod(if seq_bytes.is_empty() {
                &[0u8; 96][..]
            } else {
                seq_bytes
            })
            .unwrap();
        let p = DnRecParams {
            seqs: dptr(&seqs, stream),
            q: dptr(&q, stream) + (input_pad * 4) as u64,
            k: dptr(&k, stream) + (input_pad * 4) as u64,
            v: dptr(&v, stream),
            beta: dptr(&beta, stream),
            alpha: dptr(&alpha, stream),
            out: dptr(&out, stream),
            state_offset: off as u64,
            seq_count: u32_of(counts.len()),
            k_heads: u32_of(inp.k_heads),
            v_heads: u32_of(inp.v_heads),
            k_dim: KEY_DIM,
            v_dim: u32_of(inp.v_dim),
            reserved: 0,
        };
        // SAFETY: all descriptors refer to these live allocations. Readback drains
        // the stream before any allocation is dropped. Empty grids are wrapper no-ops.
        unsafe {
            if old {
                if !counts.is_empty() {
                    reference
                        .launch_dependent(
                            stream,
                            dn_rec_grid(&p).unwrap(),
                            &mut [std::ptr::from_ref(&p).cast_mut().cast::<c_void>()],
                        )
                        .unwrap();
                }
            } else if general {
                rec.rec(gpu, &p).unwrap();
            } else {
                rec.rec_short(gpu, &p).unwrap();
            }
        }
        result.push((
            stream.clone_dtoh(&out).unwrap(),
            stream.clone_dtoh(&state).unwrap(),
        ));
    }
    for (label, before, after) in [
        ("outputs", &result[0].0, &result[1].0),
        ("states", &result[0].1, &result[1].1),
    ] {
        if let Some(i) = before.iter().zip(after).position(|(a, b)| a != b) {
            panic!(
                "{label} byte {i}, counts {counts:?}, drafted {drafted}, width {}, offset {off}",
                inp.v_dim
            );
        }
    }
}

#[test]
fn coalesced_recurrence_matches_retained_bits() {
    retained_recurrence_sweep(false);
}

#[test]
fn general_recurrence_matches_retained_bits() {
    retained_recurrence_sweep(true);
}

fn retained_recurrence_sweep(general: bool) {
    let Some(su) = setup("retained_recurrence_sweep") else {
        return;
    };
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            Qwen4DnRec::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap();
        let short_reference = module
            .kernel(if general {
                "eidola_qwen4_dn_rec_reference"
            } else {
                "eidola_qwen4_dn_rec_short_reference"
            })
            .unwrap();
        let rec = Qwen4DnRec::from_module(module).unwrap();
        let reference = &short_reference;
        // Every serving row count, partitioned across up to 128 independent runs.
        // Both profiles retain their own arithmetic; this image is the fused one.
        for drafted in [false, true] {
            for rows in 0usize..=2048 {
                let mut left = rows;
                let mut counts = Vec::new();
                let mut folds = Vec::new();
                let decode = if drafted { 4 } else { 1 };
                while left > 0 {
                    let slots = 128 - counts.len();
                    let n = if left > slots * decode {
                        (left - (slots - 1) * decode).min(512)
                    } else {
                        left.min(decode)
                    };
                    let fold = if drafted && n <= 4 { 3 } else { 0 };
                    counts.push(n + fold);
                    folds.push(fold);
                    left -= n;
                }
                let inp = Inputs::new(0xa4, 1, 1, 32, counts.iter().sum::<usize>().max(1));
                retained_case(
                    &su.gpu,
                    (&rec, reference, general),
                    &inp,
                    &counts,
                    drafted,
                    Some(&folds),
                    (0, 0, false),
                );
            }
        }
        // Released heads and width at decode, drafted decode and prefill shapes.
        for count in [0, 1, 4, 7, 13, 16] {
            let inp = Inputs::new(0x41, 16, 32, 128, (128 * count).max(1));
            for drafted in [false, true] {
                retained_case(
                    &su.gpu,
                    (&rec, reference, general),
                    &inp,
                    &vec![count; 128],
                    drafted,
                    None,
                    (0, 0, false),
                );
            }
        }
        // A full prefill-containing serving step with the released state prefix.
        let mut counts = vec![512, 512, 512, 16];
        counts.extend([7; 124]);
        let inp = Inputs::new(0x53, 16, 32, 128, counts.iter().sum());
        for drafted in [false, true] {
            retained_case(
                &su.gpu,
                (&rec, reference, general),
                &inp,
                &counts,
                drafted,
                Some(&[vec![0; 4], vec![if drafted { 3 } else { 0 }; 124]].concat()),
                (3 * (2 * 16 * 128 + 32 * 128) * 4, 0, false),
            );
        }
        for (width, off, input_pad, in_place) in [
            (1, 0, 0, false),
            (31, 4, 0, false),
            (33, 0, 0, false),
            (46, 4, 0, false),
            (48, 0, 0, false),
            (127, 4, 0, false),
            (128, 4, 0, false),
            (32, 8, 1, false),
            (128, 8, 1, false),
            (128, 12, 0, true),
        ] {
            let counts = [0, 1, 4, 7, 8, 9, 13, 16, 17, 31, 127, 512, 1024].repeat(3);
            let mut inp = Inputs::new(0x47, 2, 4, width, counts.iter().sum());
            inp.q[0] = -0.0;
            inp.k[1] = f32::from_bits(1);
            inp.v[2] = f32::INFINITY;
            inp.v[3] = f32::from_bits(0x7fc0_1234);
            for drafted in [false, true] {
                retained_case(
                    &su.gpu,
                    (&rec, reference, general),
                    &inp,
                    &counts,
                    drafted,
                    None,
                    (off, input_pad, in_place),
                );
            }
        }
        println!(
            "{arch:?}: retained recurrence bits match all row counts 0..=2048, drafted and undrafted, released and edge shapes"
        );
    }
}
