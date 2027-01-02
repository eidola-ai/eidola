//! The Muse kernels on the device.
//!
//! - Our own kernels against the model crate bit for bit: the cases
//!   `tests/muse_kernels_host.rs` runs on the host.
//! - The NVFP4 GEMM: a row's bits at every row count, place and tile (`fp4_configs_agree`),
//!   and its distance from the reference product.
//! - Attention at head dimension 128: a row's bits however its positions are cut into
//!   launches and whoever shares them, and its distance from the reference.
//! - With `EIDOLA_MUSE_DIR` (the released checkpoint) and `EIDOLA_MUSE_STEPS` (a
//!   safetensors file of the reference's states, `tests/muse_states.rs` of the CPU crate),
//!   the released layers' products from the reference's own inputs; without them that test
//!   says it is skipped, as does the one that needs the states alone.
//!
//! Measurements are printed as JSON lines beginning `{"muse":`.

// Counts here are small constants.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

mod common;
mod muse_common;

use std::cell::RefCell;

use common::device;
use eidola_engine_cuda::cutlass::gemm::{Gemm, GemmArgs, GemmKind};
use eidola_engine_cuda::cutlass::nvfp4::{self, Nvfp4, Nvfp4Args, Nvfp4Tile, pack_scales};
use eidola_engine_cuda::fa2::d128::{self, BLOCK_ROWS, Fa2D128, HEAD_DIM, SPLIT_KEYS};
use eidola_engine_cuda::fa2::d256::{Fa2Args, own_passes, pass_words};
use eidola_engine_cuda::fa2::plan::{AttnLayer, AttnRequest, HostPlan, Partials, Reduction};
use eidola_engine_cuda::memory::DeviceMemory;
use eidola_engine_cuda::muse::abi::Lin4Params;
use eidola_engine_cuda::muse::kernels::{Launch, MuseOps};
use eidola_engine_cuda::profile::QwenProfile;
use eidola_engine_cuda::qwen::abi::{GateParams, NormParams};
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen::kernels::QwenKernels;
use eidola_engine_cuda::{Gpu, KernelDir, KernelModule};
use eidola_engine_model::WeightSet;
use eidola_engine_model::attention::attend;
use eidola_engine_model::muse::nvfp4::{Linear, Nvfp4Matrix, widen};
use eidola_engine_model::tensor::Matrix;
use muse_common::cases::{self, Rng, bits};
use muse_common::{HostRig, Rig, get, put};

/// The GPU, every buffer put there kept until the test ends.
struct GpuRig {
    dev: CudaDevice,
    ops: MuseOps,
    dir: KernelDir,
    held: RefCell<Vec<(u64, Box<dyn std::any::Any>)>>,
}

impl GpuRig {
    fn new() -> Option<GpuRig> {
        let dir = device::kernels(&device::this_test(), Gpu::available())?;
        let dir = KernelDir::new(dir);
        // Qwen's exact profile: its norm and gate kernels are Muse's too.
        let dev = CudaDevice::open(0, &dir, QwenProfile::Exact).expect("open device 0");
        let ops = MuseOps::load(dev.gpu(), &dir).expect("the Muse images");
        Some(GpuRig {
            dev,
            ops,
            dir,
            held: RefCell::default(),
        })
    }

    fn module(&self, name: &str) -> KernelModule {
        KernelModule::load(self.dev.gpu(), &self.dir, name).expect(name)
    }

    /// Frees every buffer.
    fn clear(&self) {
        self.dev.synchronize().expect("synchronize");
        self.held.borrow_mut().clear();
    }
}

impl Rig for GpuRig {
    fn put(&self, bytes: &[u8]) -> u64 {
        let (at, keep) = self.dev.alloc(bytes.len().max(1)).expect("device memory");
        // SAFETY: the allocation just made, `bytes` long.
        unsafe { self.dev.upload(at, bytes) }.expect("upload");
        self.held.borrow_mut().push((at, keep));
        at
    }

    fn get(&self, at: u64, len: usize) -> Vec<u8> {
        let mut v = vec![0; len];
        // SAFETY: a buffer of this rig, at least `len` long.
        unsafe { self.dev.download(at, &mut v) }.expect("download");
        v
    }

    fn run(&self, l: &Launch) {
        // SAFETY: the cases size every buffer for the counts they give.
        unsafe { self.ops.launch(self.dev.gpu(), l) }
            .unwrap_or_else(|e| panic!("{}: {e}", l.name()));
        self.dev.synchronize().expect("synchronize");
    }

    fn norm(&self, p: &NormParams) {
        // SAFETY: as above.
        unsafe { self.dev.norm(p) }.expect("norm");
        self.dev.synchronize().expect("synchronize");
    }

    fn gate(&self, p: &GateParams) {
        // SAFETY: as above.
        unsafe { self.dev.gate(p) }.expect("gate");
        self.dev.synchronize().expect("synchronize");
    }
}

#[test]
fn kernels_equal_the_model_crate() {
    let Some(rig) = GpuRig::new() else { return };
    type Case = (&'static str, fn(&dyn Rig));
    let cases: [Case; 14] = [
        ("quantiser", cases::quant),
        ("sixths", cases::quant_sixths),
        ("swiglu", cases::swiglu),
        ("gates", cases::gates),
        ("norms", cases::norms),
        ("joins", cases::joins),
        ("heads", cases::heads),
        ("attention", cases::attention),
        ("cap", cases::cap),
        ("convolution", cases::conv),
        ("candidates", cases::top),
        ("selector", cases::selector),
        ("paths", cases::paths),
        ("products", cases::products),
    ];
    let mut failed = Vec::new();
    for (name, case) in cases {
        let run = std::panic::AssertUnwindSafe(|| case(&rig));
        let ok = std::panic::catch_unwind(run).is_ok();
        println!("{{\"muse\":\"equal\",\"kernel\":\"{name}\",\"equal\":{ok}}}");
        if !ok {
            failed.push(name);
        }
        rig.clear();
    }
    assert!(failed.is_empty(), "{failed:?}");
}

#[test]
fn every_bf16_value_quantises_to_the_references_code() {
    let Some(rig) = GpuRig::new() else { return };
    let ties = cases::quant_sweep(&rig, &[0.001_953_125, 0.0123, 7.4e-4], -4..3);
    println!("{{\"muse\":\"quantiser sweep\",\"ties\":{ties},\"equal\":true}}");
    assert!(ties > 1000, "{ties}");
}

/// The two kernels for many rows beside their reference forms on the host, over values of
/// any bits: NaNs and infinities among them, which the model crate's cases have none of.
#[test]
fn fused_kernels_equal_the_reference_forms() {
    let Some(rig) = GpuRig::new() else { return };
    let host = HostRig::new().expect("a C++ compiler");
    cases::quant_forms(&rig, &host);
    rig.clear();
    cases::norms_forms(&rig, &host);
    println!("{{\"muse\":\"forms\",\"equal\":true}}");
}

/// The same over the released model's states.
#[test]
fn fused_kernels_equal_the_reference_forms_on_real_states() {
    let test = device::this_test();
    let Some(file) = std::env::var_os("EIDOLA_MUSE_STEPS") else {
        eprintln!("SKIPPED {test}: EIDOLA_MUSE_STEPS is not set");
        return;
    };
    let Some(rig) = GpuRig::new() else { return };
    let host = HostRig::new().expect("a C++ compiler");
    cases::states_forms(&rig, &host, file.into());
    println!("{{\"muse\":\"forms on real states\",\"equal\":true}}");
}

/// A product's operands on the device.
struct Product {
    n: u32,
    k: u32,
    w: u64,
    w_scales: u64,
    alpha: f32,
}

impl Product {
    fn put(rig: &GpuRig, w: &Nvfp4Matrix, input_scale: f32) -> Product {
        let (n, k) = (w.rows as u32, w.cols as u32);
        Product {
            n,
            k,
            w: put(rig, w.codes.bytes()),
            w_scales: put(rig, &pack_scales(w.scales.bytes(), n, k).expect("scales")),
            alpha: input_scale * w.scale,
        }
    }

    /// `m` rows of packed codes at `x`, by the tile.
    fn run(&self, rig: &GpuRig, g: &Nvfp4, tile: Nvfp4Tile, m: u32, at: (u64, u64), out: u64) {
        let args = Nvfp4Args {
            m,
            n: self.n,
            k: self.k,
            x: at.0,
            x_scales: at.1,
            w: self.w,
            w_scales: self.w_scales,
            out,
            alpha: self.alpha,
        };
        // SAFETY: the operands are this product's and the caller's, sized for `m` rows.
        unsafe { g.launch(rig.dev.gpu(), tile, &args) }.expect("the NVFP4 GEMM");
        rig.dev.synchronize().expect("synchronize");
    }
}

/// Activation codes of any value, their scales spread over eight powers of two so that a
/// scale read from a wrong place moves the sum.
struct Codes {
    codes: Vec<u8>,
    scales: Vec<u8>,
}

fn codes(rng: &mut Rng, rows: usize, k: usize) -> Codes {
    Codes {
        codes: (0..rows * k / 2).map(|_| rng.next() as u8).collect(),
        scales: (0..rows * k / 16)
            .map(|_| 0x10 + (rng.next() % 0x40) as u8)
            .collect(),
    }
}

/// The tiles and counts whose rows were not the reference's, for every tile.
fn sweep(
    rig: &GpuRig,
    g: &Nvfp4,
    p: &Product,
    x: &Codes,
    counts: &[u32],
    from: &[u32],
) -> Vec<String> {
    let (k, n) = (p.k as usize, p.n as usize);
    let most = *counts.iter().max().expect("a count") as usize;
    let rows = x.codes.len() / (k / 2);
    let dx = put(rig, &x.codes);
    let out = rig.put(&vec![0u8; rows * n * 2]);
    let packed = |from: u32, m: u32| {
        let of = &x.scales[from as usize * k / 16..(from + m) as usize * k / 16];
        pack_scales(of, m, p.k).expect("scales")
    };
    // Scales laid out from every first row, at the largest count: fewer rows leave the
    // later ones in place beside them.
    let scales: Vec<(u32, u64)> = from
        .iter()
        .map(|&f| (f, put(rig, &packed(f, (most as u32).min(rows as u32 - f)))))
        .collect();
    p.run(
        rig,
        g,
        Nvfp4Tile::Swap64,
        most as u32,
        (dx, scales[0].1),
        out,
    );
    let want = get::<u16>(rig, out, rows.min(most) * n);
    let mut bad = Vec::new();
    for tile in Nvfp4Tile::ALL {
        for &m in counts {
            for &(f, s) in &scales {
                // A later first row at small counts alone: it moves rows within a tile.
                if (f > 0 && m > 300) || (f + m) as usize > most {
                    continue;
                }
                let at = dx + u64::from(f) * k as u64 / 2;
                p.run(rig, g, tile, m, (at, s), out);
                let got = get::<u16>(rig, out, m as usize * n);
                let want = &want[f as usize * n..(f + m) as usize * n];
                let differ = got.iter().zip(want).filter(|(a, b)| a != b).count();
                if differ > 0 {
                    bad.push(format!(
                        "{tile:?} {m} rows from {f}: {differ} of {}",
                        got.len()
                    ));
                }
            }
        }
    }
    bad
}

/// A row's output has one value: at every count of rows from 1 to 2,048, at every place
/// in a tile, beside any neighbours and in every tile.
#[test]
fn fp4_configs_agree() {
    let Some(rig) = GpuRig::new() else { return };
    let g = Nvfp4::from_module(&rig.module(nvfp4::IMAGE)).expect("the NVFP4 GEMM");
    let mut rng = Rng(21);
    let all: Vec<u32> = (1..=2048).collect();
    let places: Vec<u32> = (0..257).collect();
    let few = [
        1, 2, 15, 16, 17, 31, 33, 63, 64, 65, 127, 128, 129, 192, 255, 256, 257, 511, 513, 1024,
        1500, 2047, 2048,
    ];
    // The released shapes at the counts around every tile, and a small one at all of them.
    type Shape<'a> = (&'a str, usize, usize, &'a [u32], &'a [u32]);
    let shapes: [Shape; 4] = [
        ("every count", 1024, 1664, &all, &[0]),
        ("every place", 1024, 1664, &[1, 5, 300, 2048], &places),
        ("gate and up", 39_936, 6656, &few, &[0, 1, 37, 64, 128, 200]),
        ("down", 6656, 19_968, &few, &[0, 1, 37, 64, 128, 200]),
    ];
    let mut failed = Vec::new();
    for (name, n, k, counts, from) in shapes {
        let w = cases::weight(&mut rng, n, k, Some(0.002));
        let p = Product::put(&rig, &w, 1e-6 / w.scale);
        let x = codes(&mut rng, 2048, k);
        let bad = sweep(&rig, &g, &p, &x, counts, from);
        println!(
            "{{\"muse\":\"fp4 configs\",\"shape\":\"{name}\",\"n\":{n},\"k\":{k},\"differ\":{}}}",
            bad.len()
        );
        bad.iter().take(40).for_each(|b| println!("  {name}: {b}"));
        failed.extend(bad);
        rig.clear();
    }
    assert!(failed.is_empty(), "{} configurations differ", failed.len());
}

/// How far `got` is from `want`, in steps of `want`'s BF16 value.
#[derive(Default)]
struct Apart {
    values: usize,
    differ: usize,
    most_steps: u32,
    signed: f64,
    size: f64,
}

/// A BF16 pattern on the number line.
fn ordinal(b: u16) -> i32 {
    let m = i32::from(b & 0x7fff);
    if b >> 15 == 1 { -m } else { m }
}

fn value(b: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(b) << 16))
}

impl Apart {
    fn of(got: &[u16], want: &[u16]) -> Apart {
        assert_eq!(got.len(), want.len());
        let mut a = Apart::default();
        for (&g, &w) in got.iter().zip(want) {
            a.values += 1;
            a.differ += usize::from(g != w);
            a.most_steps = a.most_steps.max(ordinal(g).abs_diff(ordinal(w)));
            // The error along the value: its mean is a bias in scale.
            a.signed += (value(g) - value(w)) * value(w);
            a.size += value(w) * value(w);
        }
        a
    }

    fn print(&self, what: &str) {
        println!(
            "{{\"muse\":\"apart\",\"what\":\"{what}\",\"values\":{},\"differ\":{},\"share\":{:.6},\
             \"most_steps\":{},\"scale_bias\":{:.3e}}}",
            self.values,
            self.differ,
            self.differ as f64 / self.values as f64,
            self.most_steps,
            self.signed / self.size.max(f64::MIN_POSITIVE)
        );
    }
}

/// The tensor cores' sum against the pinned one, over codes of every value: each output
/// within one step of the output and the error 32-bit sums of its terms may have.
#[test]
fn fp4_products_stay_near_the_reference() {
    let Some(rig) = GpuRig::new() else { return };
    let g = Nvfp4::from_module(&rig.module(nvfp4::IMAGE)).expect("the NVFP4 GEMM");
    let mut rng = Rng(22);
    for (n, k) in [(1024usize, 6656usize), (1024, 19_968)] {
        let w = cases::weight(&mut rng, n, k, Some(0.002));
        let p = Product::put(&rig, &w, 1e-6 / w.scale);
        let (rows, x) = (300u32, codes(&mut rng, 300, k));
        let scales = put(&rig, &pack_scales(&x.scales, rows, p.k).expect("scales"));
        // The reference over the operands, and over their magnitudes: what may cancel.
        let reference = |x: &[u8], w: &[u8]| {
            let out = put(&rig, &vec![0u16; rows as usize * n]);
            rig.run(&Launch::Lin4(&Lin4Params {
                x: put(&rig, x),
                x_scales: scales,
                w: put(&rig, w),
                w_scales: p.w_scales,
                out,
                rows,
                n: p.n,
                k: p.k,
                alpha: p.alpha,
            }));
            get::<u16>(&rig, out, rows as usize * n)
        };
        let want = reference(&x.codes, w.codes.bytes());
        let size = |v: &[u8]| v.iter().map(|b| b & 0x77).collect::<Vec<u8>>();
        let terms = reference(&size(&x.codes), &size(w.codes.bytes()));
        let out = put(&rig, &vec![0u16; rows as usize * n]);
        p.run(
            &rig,
            &g,
            Nvfp4Tile::Pair,
            rows,
            (put(&rig, &x.codes), scales),
            out,
        );
        let got = get::<u16>(&rig, out, rows as usize * n);
        Apart::of(&got, &want).print(&format!("fp4 {n} by {k}"));
        let sums = (k / 16) as f64 * f64::from(f32::EPSILON);
        for ((&g, &w), &t) in got.iter().zip(&want).zip(&terms) {
            let allowed = value(w).abs() / 128.0 + value(t) * sums;
            assert!(
                (value(g) - value(w)).abs() <= allowed,
                "{} against {}, terms {}",
                value(g),
                value(w),
                value(t)
            );
        }
        rig.clear();
    }
}

/// Query heads, KV heads, and positions of a page.
const QUERIES: u32 = 32;
const PAGE: u32 = 16;

/// One sequence's keys, values and queries, and their paged KV.
struct Sequence {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    pages: Vec<u32>,
}

/// One launch's request: rows `from .. from + rows` of sequence `of`.
#[derive(Clone, Copy, Debug)]
struct Cut {
    of: usize,
    from: u32,
    rows: u32,
}

/// Attention over device KV: one layer, any cut of its sequences into requests.
struct Attention<'a> {
    rig: &'a GpuRig,
    fa2: Fa2D128,
    kv_heads: u32,
    window: Option<u32>,
    /// Keys a window is split at.
    split: Option<u32>,
    sequences: Vec<Sequence>,
    layer: AttnLayer,
    partials: Partials,
}

const PARTIAL_ROWS: u32 = 16_384;

impl<'a> Attention<'a> {
    fn new(
        rig: &'a GpuRig,
        kv_heads: u32,
        window: Option<u32>,
        rows: Vec<[Vec<u16>; 3]>,
    ) -> Attention<'a> {
        let width = (kv_heads * HEAD_DIM) as usize;
        let plane = PAGE as usize * width;
        let lengths: Vec<usize> = rows.iter().map(|[_, k, _]| k.len() / width).collect();
        let total: u32 = lengths
            .iter()
            .map(|n| n.div_ceil(PAGE as usize) as u32)
            .sum();
        let total = total.next_power_of_two().max(4);
        // Page 0 is the one masked positions read: zeros. The rest in a scattered order.
        let mut next = 0u32;
        let mut pool = vec![0u16; (total as usize + 1) * 2 * plane];
        let mut sequences = Vec::new();
        for [q, k, v] in rows {
            let pages: Vec<u32> = (0..(k.len() / width).div_ceil(PAGE as usize))
                .map(|_| {
                    next += 1;
                    next.wrapping_mul(0x9e35) % total + 1
                })
                .collect();
            for (at, (k, v)) in k.chunks(width).zip(v.chunks(width)).enumerate() {
                let page = pages[at / PAGE as usize] as usize * 2 * plane;
                let row = page + at % PAGE as usize * width;
                pool[row..row + width].copy_from_slice(k);
                pool[row + plane..row + plane + width].copy_from_slice(v);
            }
            sequences.push(Sequence { q, k, v, pages });
        }
        let base = put(rig, &pool);
        let layer = AttnLayer {
            k_base: base,
            v_base: base + 2 * plane as u64,
            k_page_stride: 2 * plane as u32,
            v_page_stride: 2 * plane as u32,
            num_kv_heads: kv_heads,
            page_size: PAGE,
            window_left: window.map_or(-1, |w| w as i32 - 1),
            sink: put(rig, &[f32::NEG_INFINITY; QUERIES as usize]),
        };
        let heads = (PARTIAL_ROWS * QUERIES) as usize;
        let partials = Partials {
            v: rig.put(&vec![0; heads * HEAD_DIM as usize * 2]),
            s: rig.put(&vec![0; heads * 4]),
            rows: PARTIAL_ROWS,
            heads: QUERIES,
        };
        let module = rig.module(d128::IMAGE);
        Attention {
            rig,
            fa2: Fa2D128::from_module(&module).expect("the attention image"),
            kv_heads,
            window,
            split: None,
            sequences,
            layer,
            partials,
        }
    }

    fn reduction(&self) -> Reduction {
        match (self.window, self.split) {
            (Some(window), Some(keys)) => Reduction::WindowSplit { window, keys },
            (Some(_), None) => Reduction::Anchored { origin: 0 },
            (None, _) => Reduction::Split,
        }
    }

    /// The rows of `cuts` in one launch of query tiles up to `tile`, in their order.
    fn run(&self, cuts: &[Cut], tile: u32) -> Vec<u16> {
        let width = (QUERIES * HEAD_DIM) as usize;
        let mut q: Vec<u16> = Vec::new();
        let mut requests = Vec::new();
        let mut q_start = 0;
        for c in cuts {
            let s = &self.sequences[c.of];
            q.extend(&s.q[c.from as usize * width..(c.from + c.rows) as usize * width]);
            requests.push(self.request(c, q_start, c.from + c.rows));
            q_start += c.rows;
        }
        self.launch(&q, &requests, tile, false)
    }

    /// The rows of `cut` as query rows from `q_start`, over their windows up to key `end`.
    fn request(&self, cut: &Cut, q_start: u32, end: u32) -> AttnRequest {
        let first = self.window.map_or(0, |w| (cut.from + 1).saturating_sub(w));
        let start = self.reduction().kv_start(first, PAGE);
        AttnRequest {
            q_start,
            qo_len: cut.rows,
            // Pages wholly before the first row's window are the masked one.
            pages: (start / PAGE..end.div_ceil(PAGE))
                .map(|p| {
                    if p < first / PAGE {
                        0
                    } else {
                        self.sequences[cut.of].pages[p as usize]
                    }
                })
                .collect(),
            kv_start: start,
            kv_len: end - start,
        }
    }

    /// Draft blocks: the last [`BLOCK_ROWS`] rows of each of `of`, in one launch.
    fn blocks(&self, of: &[usize]) -> Vec<u16> {
        let width = (QUERIES * HEAD_DIM) as usize;
        let (mut q, mut requests) = (Vec::new(), Vec::new());
        for (i, &of) in of.iter().enumerate() {
            let s = &self.sequences[of];
            let end = (s.q.len() / width) as u32;
            let from = end - BLOCK_ROWS;
            q.extend(&s.q[from as usize * width..]);
            requests.extend((0..BLOCK_ROWS).map(|r| {
                let row = Cut {
                    of,
                    from: from + r,
                    rows: 1,
                };
                self.request(&row, i as u32 * BLOCK_ROWS + r, end)
            }));
        }
        self.launch(&q, &requests, 128, true)
    }

    /// `requests` over the query rows `q`, by the draft blocks' entry or the others.
    fn launch(&self, q: &[u16], requests: &[AttnRequest], tile: u32, block: bool) -> Vec<u16> {
        let n = q.len();
        let plan = HostPlan::new(
            requests,
            QUERIES / self.kv_heads,
            PAGE,
            self.reduction(),
            PARTIAL_ROWS,
            tile,
            self.split.unwrap_or(SPLIT_KEYS),
        )
        .expect("a plan");
        let held = self.rig.held.borrow().len();
        let (q, o) = (put(self.rig, q), put(self.rig, &vec![0x7fffu16; n]));
        for (i, pass) in own_passes(&plan).expect("passes").iter().enumerate() {
            let (words, _) = pass_words(&plan, i, &pass.caps, 0).expect("a pass");
            let at = put(self.rig, &words);
            let (_, view) = pass_words(&plan, i, &pass.caps, at).expect("a pass");
            let args = Fa2Args {
                view,
                layer: self.layer,
                num_qo_heads: QUERIES,
                q,
                o,
                partials: self.partials,
                scale: (HEAD_DIM as f32).powf(-0.5),
            };
            // SAFETY: the plan's pages lie in the pool, its rows in `q` and `o`.
            unsafe {
                if block {
                    self.fa2.run_block(self.rig.dev.gpu(), &args)
                } else {
                    self.fa2.run(self.rig.dev.gpu(), &args)
                }
            }
            .expect("attention");
        }
        let got = get::<u16>(self.rig, o, n);
        self.rig.held.borrow_mut().truncate(held);
        got
    }

    /// The reference's row `at` of sequence `of`, over its window up to key `end`.
    fn reference(&self, of: usize, at: usize, end: usize) -> Vec<f32> {
        let s = &self.sequences[of];
        let d = HEAD_DIM as usize;
        let wide = |v: &[u16]| -> Vec<f32> {
            v.iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect()
        };
        let width = self.kv_heads as usize * d;
        let first = self
            .window
            .map_or(0, |w| (at + 1).saturating_sub(w as usize));
        let (k, v) = (
            wide(&s.k[first * width..end * width]),
            wide(&s.v[first * width..end * width]),
        );
        let q = wide(&s.q[at * QUERIES as usize * d..(at + 1) * QUERIES as usize * d]);
        let mut out = vec![0.0; q.len()];
        for (h, (q, out)) in q.chunks(d).zip(out.chunks_mut(d)).enumerate() {
            let g = h / (QUERIES / self.kv_heads) as usize * d;
            let of = |m: &'_ [f32]| -> Vec<Vec<f32>> {
                m.chunks(width).map(|r| r[g..g + d].to_vec()).collect()
            };
            let (k, v) = (of(&k), of(&v));
            let (k, v): (Vec<&[f32]>, Vec<&[f32]>) = (
                k.iter().map(Vec::as_slice).collect(),
                v.iter().map(Vec::as_slice).collect(),
            );
            attend(q, &k, &v, (HEAD_DIM as f32).powf(-0.5), out);
        }
        out
    }
}

/// Random rows of a sequence: queries of the model's size (norm 3.87 a unit), unit keys.
fn rows(rng: &mut Rng, len: usize, kv_heads: u32) -> [Vec<u16>; 3] {
    let kv = len * (kv_heads * HEAD_DIM) as usize;
    let of = |rng: &mut Rng, n: usize, size: f32| bits(&rng.matrix(1, n, size, 6).data);
    [
        of(rng, len * (QUERIES * HEAD_DIM) as usize, 8.0),
        of(rng, kv, 2.0),
        of(rng, kv, 2.0),
    ]
}

/// A row's attention has one value however its sequence is cut into launches and whoever
/// shares them, in every query tile, for sliding layers in one reduction and split at two
/// widths and for global ones, for the target's two KV heads and the drafter's eight, past
/// the window's edge and across split boundaries.
#[test]
fn attention_cuts_agree() {
    let Some(rig) = GpuRig::new() else { return };
    let width = (QUERIES * HEAD_DIM) as usize;
    let mut failed = Vec::new();
    for (kv_heads, window, split) in [
        (2, Some(2048), None),
        (2, Some(2048), Some(512)),
        (2, Some(2048), Some(256)),
        (2, None, None),
        (8, Some(2048), None),
    ] {
        let mut rng = Rng(23);
        let lengths = [4300usize, 130, 2100];
        let seqs = lengths.map(|n| rows(&mut rng, n, kv_heads)).to_vec();
        let mut a = Attention::new(&rig, kv_heads, window, seqs);
        a.split = split;
        let whole = |of: usize| Cut {
            of,
            from: 0,
            rows: lengths[of] as u32,
        };
        let want: Vec<Vec<u16>> = (0..3).map(|i| a.run(&[whole(i)], 128)).collect();
        let mut check = |what: String, cuts: &[Cut], tile: u32| {
            let got = a.run(cuts, tile);
            let want: Vec<u16> = cuts
                .iter()
                .flat_map(|c| {
                    &want[c.of][c.from as usize * width..(c.from + c.rows) as usize * width]
                })
                .copied()
                .collect();
            let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            if differ > 0 {
                failed.push(format!(
                    "{kv_heads} KV heads, window {window:?} split {split:?}, {what}, tile {tile}: {differ}"
                ));
            }
        };
        for tile in d128::TILES {
            check("all three".into(), &[whole(0), whole(1), whole(2)], tile);
            // Chunks at lengths that fit no tile, and the decoded tail.
            for step in [1u32, 7, 64, 511, 2048] {
                let from = if step < 64 { 2000 } else { 0 };
                let to = if step < 64 { 2100 } else { 4300 };
                let mut at = from;
                while at < to {
                    let n = step.min(to - at);
                    let cuts = [
                        Cut {
                            of: 0,
                            from: at,
                            rows: n,
                        },
                        // A neighbour of another length beside it.
                        Cut {
                            of: 1,
                            from: at % 128,
                            rows: 1 + at % 2,
                        },
                    ];
                    check(format!("{n} rows at {at}"), &cuts, tile);
                    at += n;
                }
            }
            // Single rows of every sequence in one launch.
            let cuts: Vec<Cut> = [
                0u32, 1, 63, 64, 1023, 1024, 2047, 2048, 2049, 2558, 2559, 2560, 4299,
            ]
            .into_iter()
            .flat_map(|at| {
                (0..3).map(move |of| Cut {
                    of,
                    from: at,
                    rows: 1,
                })
            })
            .filter(|c| (c.from as usize) < lengths[c.of])
            .collect();
            check("single rows".into(), &cuts, tile);
            // A step's decoding rows and prefill chunks: in one launch, and each in theirs.
            for each in [1u32, 4, 8] {
                let cut = |of, from, rows| Cut { of, from, rows };
                let decoding: Vec<Cut> = [60u32, 1020, 2045, 2558, 4290]
                    .into_iter()
                    .flat_map(|at| (0..3).map(move |of| cut(of, at, each)))
                    .filter(|c| (c.from + c.rows) as usize <= lengths[c.of])
                    .collect();
                let chunks = [cut(0, 900, 300), cut(2, 1990, 97), cut(0, 4000, 129)];
                let step = [&decoding[..], &chunks].concat();
                check(format!("{each} rows beside chunks"), &step, tile);
                check(format!("{each} rows apart"), &decoding, tile);
                check(format!("chunks apart from {each} rows"), &chunks, tile);
            }
        }
        let mut worst = 0f64;
        for at in [0usize, 1, 100, 1024, 2047, 2048, 3000, 4299] {
            let got = &want[0][at * width..(at + 1) * width];
            for (&g, w) in got.iter().zip(a.reference(0, at, at + 1)) {
                worst = worst.max((value(g) - f64::from(w)).abs());
            }
        }
        println!(
            "{{\"muse\":\"attention\",\"kv_heads\":{kv_heads},\"window\":{},\"split\":{},\"worst_error\":{worst:.3e}}}",
            window.unwrap_or(0),
            split.unwrap_or(0)
        );
        // Values up to 2; FA2 rounds each probability to BF16 before it multiplies.
        assert!(worst < 2e-2, "{worst}");
        rig.clear();
    }
    failed.iter().take(40).for_each(|f| println!("  {f}"));
    println!(
        "{{\"muse\":\"attention cuts\",\"differ\":{}}}",
        failed.len()
    );
    assert!(failed.is_empty(), "{} cuts differ", failed.len());
}

/// A draft block's rows see one another both ways and the context in their own windows, and
/// are the same whichever blocks share the launch.
#[test]
fn draft_blocks_see_themselves_whole() {
    let Some(rig) = GpuRig::new() else { return };
    let width = (QUERIES * HEAD_DIM) as usize;
    for window in [2048usize, 24] {
        let mut rng = Rng(29);
        // Blocks at position 0, over a tile's edge, at the window's, and past it.
        let lengths = [16usize, 70, 128, 2047, 2048, 2060, 3001];
        let seqs = lengths.map(|n| rows(&mut rng, n, 8)).to_vec();
        let a = Attention::new(&rig, 8, Some(window as u32), seqs);
        let all = a.blocks(&[0, 1, 2, 3, 4, 5, 6]);
        let mut worst = 0f64;
        for (i, (got, len)) in all
            .chunks(BLOCK_ROWS as usize * width)
            .zip(lengths)
            .enumerate()
        {
            assert!(got == a.blocks(&[i]), "window {window}, block {i} alone");
            for (r, got) in got.chunks(width).enumerate() {
                let want = a.reference(i, len - BLOCK_ROWS as usize + r, len);
                for (&g, w) in got.iter().zip(want) {
                    worst = worst.max((value(g) - f64::from(w)).abs());
                }
            }
        }
        println!("{{\"muse\":\"draft blocks\",\"window\":{window},\"worst_error\":{worst:.3e}}}");
        assert!(worst < 2e-2, "{worst}");
        rig.clear();
    }
}

/// The reference's states.
struct States(WeightSet);

impl States {
    fn get(&self, layer: usize, name: &str) -> Vec<u16> {
        let name = format!("L{layer}.{name}");
        bits(&self.0.get(&name).expect(&name).to_f32(&name).expect(&name))
    }
}

fn nvfp4(l: &Linear) -> &Nvfp4Matrix {
    match l {
        Linear::Nvfp4(w) => w,
        Linear::Bf16(_) => panic!("an NVFP4 checkpoint"),
    }
}

/// The released layers from the reference's own inputs: the MLP's two products (quantised
/// by our kernel), the attention's as BF16 over widened weights, and the attention itself.
/// Every state is the reference's; what is printed is how far the device lands from it.
#[test]
fn released_layers_from_the_references_inputs() {
    let test = device::this_test();
    let (Some(dir), Some(steps)) = (
        std::env::var_os("EIDOLA_MUSE_DIR"),
        std::env::var_os("EIDOLA_MUSE_STEPS"),
    ) else {
        eprintln!("SKIPPED {test}: EIDOLA_MUSE_DIR and EIDOLA_MUSE_STEPS are not both set");
        return;
    };
    let Some(rig) = GpuRig::new() else { return };
    let model = eidola_engine_model::muse::load_reference(dir.as_ref()).expect("the checkpoint");
    let states = States(WeightSet::open_files(&[steps.into()]).expect("the states"));
    let g = Nvfp4::from_module(&rig.module(nvfp4::IMAGE)).expect("the NVFP4 GEMM");
    let kind = GemmKind::Bf16Out;
    let bf16 = Gemm::from_module(kind, &rig.module(kind.kernel().0)).expect("the BF16 GEMM");
    let layers: Vec<usize> = (0..model.weights.layers.len())
        .filter(|i| states.0.contains(&format!("L{i}.in")))
        .collect();
    assert!(!layers.is_empty(), "no layer in the states");
    for i in layers {
        let w = &model.weights.layers[i];
        for (input, outputs) in [
            (
                "mlp_norm",
                vec![("gate_proj", &w.mlp.gate_proj), ("up_proj", &w.mlp.up_proj)],
            ),
            ("act", vec![("down_proj", &w.mlp.down_proj)]),
        ] {
            for (name, l) in outputs {
                let (w, x) = (nvfp4(l), states.get(i, input));
                let rows = x.len() / w.cols;
                let s = w.input_scale.expect("FP4 inputs");
                let wide = x
                    .iter()
                    .map(|&b| f32::from_bits(u32::from(b) << 16))
                    .collect();
                let m = Matrix::from_vec(rows, w.cols, wide);
                let (codes, scales) = cases::run_quant(&rig, &m, None, s);
                let want = cases::quantised(&m, s);
                assert!((&codes, &scales) == (&want.0, &want.1), "layer {i} {input}");
                let p = Product::put(&rig, w, s);
                let at = (put(&rig, &codes), put(&rig, &scales));
                let out = put(&rig, &vec![0u16; rows * w.rows]);
                p.run(&rig, &g, Nvfp4Tile::Wide, rows as u32, at, out);
                let a = Apart::of(&get::<u16>(&rig, out, rows * w.rows), &states.get(i, name));
                a.print(&format!("layer {i} {name}"));
                rig.clear();
            }
        }
        for (input, name, l) in [
            ("attn_norm", "q_proj", &w.attention.q_proj),
            ("attn_norm", "v_proj", &w.attention.v_proj),
            ("gated", "o_proj", &w.attention.o_proj),
        ] {
            let (w, x) = (nvfp4(l), states.get(i, input));
            let rows = x.len() / w.cols;
            let mut wide = vec![0u16; w.rows * w.cols];
            for (r, out) in wide.chunks_mut(w.cols).enumerate() {
                let mut row = vec![0.0; w.cols];
                let (c, s) = (w.cols / 2, w.cols / 16);
                widen(
                    &w.codes.bytes()[r * c..(r + 1) * c],
                    &w.scales.bytes()[r * s..(r + 1) * s],
                    &mut row,
                );
                out.copy_from_slice(&bits(&row));
            }
            let d = put(&rig, &vec![0u16; rows * w.rows]);
            let args = GemmArgs {
                m: rows as u32,
                n: w.rows as u32,
                k: w.cols as u32,
                a: put(&rig, &x),
                b: put(&rig, &wide),
                d,
                sfa: 0,
                sfb: 0,
                alpha: w.scale,
            };
            // SAFETY: the operands just put there, of these shapes.
            unsafe { bf16.launch(rig.dev.gpu(), &args) }.expect("the BF16 GEMM");
            let a = Apart::of(&get::<u16>(&rig, d, rows * w.rows), &states.get(i, name));
            a.print(&format!("layer {i} {name}"));
            rig.clear();
        }
        // The attention over the reference's queries, keys and values.
        let window = match w.kind {
            eidola_engine_model::muse::LayerKind::Global => None,
            eidola_engine_model::muse::LayerKind::Sliding => {
                Some(model.config().attention.window as u32)
            }
        };
        let [q, k, v] = ["q", "k", "v_proj"].map(|n| states.get(i, n));
        let rows = k.len() / (2 * HEAD_DIM) as usize;
        let a = Attention::new(&rig, 2, window, vec![[q, k, v]]);
        let got = a.run(
            &[Cut {
                of: 0,
                from: 0,
                rows: rows as u32,
            }],
            128,
        );
        Apart::of(&got, &states.get(i, "attn")).print(&format!("layer {i} attention"));
        rig.clear();
    }
}
