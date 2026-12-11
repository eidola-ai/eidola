//! What the Qwen4 kernel tests share: a case as one buffer holding every array its
//! launches name, the launches' parameter structs addressed into it, and the bytes the
//! model crate's reference expects where the kernels write. A job runs unchanged on the
//! host, through the kernels' bodies compiled with the system C++ compiler
//! (`oracle/qwen4_launch_host.cc`), and on a device (the buffer uploaded, the addresses
//! moved to it). Either run also requires every byte outside the outputs to be as it was.
#![allow(dead_code)]

pub mod cases;
pub mod fast;
pub mod hybrid;
pub mod pair;
pub mod scenarios;

use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use eidola_engine_cuda::deltanet::{DnRecParams, dn_rec_grid};
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen::abi::CopyGroup;
use eidola_engine_cuda::qwen4::abi::*;
use eidola_engine_cuda::qwen4::kernels::{
    self as k, Qwen4Dn, Qwen4DnRec, Qwen4Index, Qwen4Moe, Qwen4Ops, Qwen4Skinny,
};
use eidola_engine_cuda::{Gpu, ImageArch, ImageSource, KernelDir, KernelModule};

/// The address a job's parameters give its buffer's first byte.
pub const BASE: u64 = 1 << 40;
/// Bytes between arrays, never written.
const GAP: usize = 24;
const GAP_FILL: u8 = 0xc7;

/// One kernel launch.
#[derive(Clone, Copy, Debug)]
pub enum Call {
    NgramGather(NgramGatherParams),
    NgramGate(NgramGateParams),
    NgramInject(NgramInjectParams),
    MixIn(MixInParams),
    MixAct(MixActParams),
    MixOut(MixOutParams),
    MixerUp(MixerUpParams),
    DnNorm(DnNormParams),
    DnWiden(DnWidenParams),
    DnIn(DnInParams),
    DnOut(DnOutParams),
    DnRec(DnRecParams),
    Route(RouteParams),
    QuantGather(QuantGatherParams),
    SwigluQuant(SwigluQuantParams),
    Lin8Expert(Lin8ExpertParams),
    MoeFinalize(MoeFinalizeParams),
    IndexRaw(IndexKeyParams),
    IndexCompress(IndexKeyParams),
    IndexScore(IndexScoreParams),
    IndexSelect(IndexSelectParams),
    ListPages(ListPagesParams),
    AttendPages(AttendPagesParams),
}

/// A form of the residual combine and norm (`eidola_qwen4_mix_in*`) and of the MoE
/// finalize (`eidola_qwen4_moe_finalize*`): a block a (row, stream) or a cluster a row
/// (`Block`), the many-row form (`Rows`), a block a row eight elements a thread (`Vec`,
/// the executor's). For the DeltaNet's step around its recurrence (`eidola_qwen4_dn_in*`,
/// `eidola_qwen4_dn_out*`) `Vec` is the vector form and either other the form a block a
/// (position, key head) and a warp a (row, head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowForm {
    Block,
    Rows,
    Vec,
}

impl RowForm {
    pub const ALL: [RowForm; 3] = [RowForm::Block, RowForm::Rows, RowForm::Vec];
}

fn at(a: u64, from: u64, to: u64) -> u64 {
    if a == 0 { 0 } else { a - from + to }
}

impl Call {
    /// The grid the wrapper launches it over.
    pub fn grid(&self) -> [u32; 3] {
        self.grid_in(RowForm::Vec)
    }

    /// [`Call::grid`] with the combine and the finalize in `form`.
    pub fn grid_in(&self, form: RowForm) -> [u32; 3] {
        match self {
            Call::NgramGather(p) => k::ngram_gather_grid(p),
            Call::NgramGate(p) => k::ngram_gate_grid(p),
            Call::NgramInject(p) => k::ngram_inject_grid(p),
            Call::MixIn(p) => match form {
                RowForm::Block => k::mix_in_grid(p),
                RowForm::Rows => k::mix_in_rows_grid(p),
                RowForm::Vec => k::mix_in_vec_grid(p),
            },
            Call::MixAct(p) => k::mix_act_grid(p),
            Call::MixOut(p) => k::mix_out_grid(p),
            Call::MixerUp(p) => k::mixer_up_grid(p),
            Call::DnNorm(p) => k::dn_norm_grid(p),
            Call::DnWiden(p) => k::dn_widen_grid(p),
            Call::DnIn(p) if form == RowForm::Vec => k::dn_in_vec_grid(p),
            Call::DnIn(p) => k::dn_in_grid(p),
            Call::DnOut(p) if form == RowForm::Vec => k::dn_out_vec_grid(p),
            Call::DnOut(p) => k::dn_out_grid(p),
            Call::DnRec(p) => dn_rec_grid(p),
            Call::Route(p) => k::route_grid(p),
            Call::QuantGather(p) => k::quant_gather_grid(p),
            Call::SwigluQuant(p) => k::swiglu_quant_grid(p),
            Call::Lin8Expert(p) => k::lin8_expert_grid(p),
            Call::MoeFinalize(p) => match form {
                RowForm::Block => k::moe_finalize_grid(p),
                RowForm::Rows => k::moe_finalize_rows_grid(p),
                RowForm::Vec => k::moe_finalize_vec_grid(p),
            },
            Call::IndexRaw(p) => k::index_raw_grid(p),
            Call::IndexCompress(p) => k::index_compress_grid(p),
            Call::IndexScore(p) if k::index_score_takes_groups(p) => k::index_score_groups_grid(p),
            Call::IndexScore(p) => k::index_score_grid(p),
            Call::IndexSelect(p) => k::index_select_grid(p),
            Call::ListPages(p) => k::list_pages_grid(p),
            Call::AttendPages(p) => k::attend_pages_grid(p),
        }
        .unwrap_or_else(|e| panic!("{self:?}: {e}"))
    }

    /// The host library's function for it, and its parameters' address, the combine and
    /// the finalize in `form`.
    fn host(&self, form: RowForm) -> (&'static str, *const c_void) {
        fn p<T>(x: &T) -> *const c_void {
            (x as *const T).cast()
        }
        match self {
            Call::NgramGather(x) => ("qwen4_host_ngram_gather", p(x)),
            Call::NgramGate(x) => ("qwen4_host_ngram_gate", p(x)),
            Call::NgramInject(x) => ("qwen4_host_ngram_inject", p(x)),
            Call::MixIn(x) => match form {
                RowForm::Block => ("qwen4_host_mix_in", p(x)),
                RowForm::Rows => ("qwen4_host_mix_in_rows", p(x)),
                RowForm::Vec => ("qwen4_host_mix_in_vec", p(x)),
            },
            Call::MixAct(x) => ("qwen4_host_mix_act", p(x)),
            Call::MixOut(x) => ("qwen4_host_mix_out", p(x)),
            Call::MixerUp(x) => ("qwen4_host_mixer_up", p(x)),
            Call::DnNorm(x) => ("qwen4_host_dn_norm", p(x)),
            Call::DnWiden(x) => ("qwen4_host_dn_widen", p(x)),
            Call::DnIn(x) if form == RowForm::Vec => ("qwen4_host_dn_in_vec", p(x)),
            Call::DnIn(x) => ("qwen4_host_dn_in", p(x)),
            Call::DnOut(x) if form == RowForm::Vec => ("qwen4_host_dn_out_vec", p(x)),
            Call::DnOut(x) => ("qwen4_host_dn_out", p(x)),
            Call::DnRec(x) => ("qwen4_host_dn_rec", p(x)),
            Call::Route(x) => ("qwen4_host_route", p(x)),
            Call::QuantGather(x) => ("qwen4_host_quant_gather", p(x)),
            Call::SwigluQuant(x) => ("qwen4_host_swiglu_quant", p(x)),
            Call::Lin8Expert(x) => ("qwen4_host_lin8_expert", p(x)),
            Call::MoeFinalize(x) => match form {
                RowForm::Block => ("qwen4_host_moe_finalize", p(x)),
                RowForm::Rows => ("qwen4_host_moe_finalize_rows", p(x)),
                RowForm::Vec => ("qwen4_host_moe_finalize_vec", p(x)),
            },
            Call::IndexRaw(x) => ("qwen4_host_index_raw", p(x)),
            Call::IndexCompress(x) => ("qwen4_host_index_compress", p(x)),
            Call::IndexScore(x) if k::index_score_takes_groups(x) => {
                ("qwen4_host_index_score_groups", p(x))
            }
            Call::IndexScore(x) => ("qwen4_host_index_score", p(x)),
            Call::IndexSelect(x) => ("qwen4_host_index_select", p(x)),
            Call::ListPages(x) => ("qwen4_host_list_pages", p(x)),
            Call::AttendPages(x) => ("qwen4_host_attend_pages", p(x)),
        }
    }

    /// The launch with its arrays in a buffer at `base`.
    pub fn moved_to(&self, base: u64) -> Call {
        let m = |a: u64| at(a, BASE, base);
        match *self {
            Call::NgramGather(p) => Call::NgramGather(NgramGatherParams {
                tokens: m(p.tokens),
                context: m(p.context),
                table: m(p.table),
                multipliers: m(p.multipliers),
                sizes: m(p.sizes),
                offsets: m(p.offsets),
                out: m(p.out),
                status: m(p.status),
                ..p
            }),
            Call::NgramGate(p) => Call::NgramGate(NgramGateParams {
                key: m(p.key),
                value: m(p.value),
                h: m(p.h),
                norm_key: m(p.norm_key),
                norm_query: m(p.norm_query),
                norm_conv: m(p.norm_conv),
                window: m(p.window),
                g: m(p.g),
                conv: m(p.conv),
                ..p
            }),
            Call::NgramInject(p) => Call::NgramInject(NgramInjectParams {
                conv: m(p.conv),
                window: m(p.window),
                conv_w: m(p.conv_w),
                g: m(p.g),
                h: m(p.h),
                ..p
            }),
            Call::MixIn(p) => Call::MixIn(MixInParams {
                h: m(p.h),
                y: m(p.y),
                y_parts: m(p.y_parts),
                beta: m(p.beta),
                norm: m(p.norm),
                hn: m(p.hn),
                ..p
            }),
            Call::MixAct(p) => Call::MixAct(MixActParams {
                x: m(p.x),
                parts: m(p.parts),
                a: m(p.a),
                beta: m(p.beta),
                ..p
            }),
            Call::MixOut(p) => Call::MixOut(MixOutParams {
                u: m(p.u),
                hn: m(p.hn),
                x: m(p.x),
                ..p
            }),
            Call::MixerUp(p) => Call::MixerUp(MixerUpParams {
                act: MixActParams {
                    x: m(p.act.x),
                    parts: m(p.act.parts),
                    a: m(p.act.a),
                    beta: m(p.act.beta),
                    ..p.act
                },
                out: MixOutParams {
                    u: m(p.out.u),
                    hn: m(p.out.hn),
                    x: m(p.out.x),
                    ..p.out
                },
                w: m(p.w),
            }),
            Call::DnNorm(p) => Call::DnNorm(DnNormParams {
                o: m(p.o),
                z: m(p.z),
                weight: m(p.weight),
                out: m(p.out),
                ..p
            }),
            Call::DnWiden(p) => Call::DnWiden(DnWidenParams {
                a_log: m(p.a_log),
                dt_bias: m(p.dt_bias),
                exp_a_log: m(p.exp_a_log),
                dt_bias_f32: m(p.dt_bias_f32),
                ..p
            }),
            Call::DnIn(p) => Call::DnIn(DnInParams {
                prep: eidola_engine_cuda::deltanet::DnPrepParams {
                    window: m(p.prep.window),
                    conv_w: m(p.prep.conv_w),
                    exp_a_log: m(p.prep.exp_a_log),
                    dt_bias: m(p.prep.dt_bias),
                    q: m(p.prep.q),
                    k: m(p.prep.k),
                    v: m(p.prep.v),
                    beta: m(p.prep.beta),
                    alpha: m(p.prep.alpha),
                    ..p.prep
                },
                conv: DnRows {
                    g: group_moved(&p.conv.g, &m),
                    ..p.conv
                },
                ab: DnRows {
                    g: group_moved(&p.ab.g, &m),
                    ..p.ab
                },
                status: m(p.status),
            }),
            Call::DnOut(p) => {
                let mut copy = p.copy;
                for g in &mut copy.group {
                    *g = group_moved(g, &m);
                }
                copy.status = m(p.copy.status);
                Call::DnOut(DnOutParams {
                    copy,
                    norm: DnNormParams {
                        o: m(p.norm.o),
                        z: m(p.norm.z),
                        weight: m(p.norm.weight),
                        out: m(p.norm.out),
                        ..p.norm
                    },
                    o_rows: m(p.o_rows),
                    ..p
                })
            }
            Call::DnRec(p) => Call::DnRec(DnRecParams {
                seqs: m(p.seqs),
                q: m(p.q),
                k: m(p.k),
                v: m(p.v),
                beta: m(p.beta),
                alpha: m(p.alpha),
                out: m(p.out),
                ..p
            }),
            Call::Route(p) => Call::Route(RouteParams {
                logits: m(p.logits),
                experts: m(p.experts),
                weights: m(p.weights),
                ..p
            }),
            Call::QuantGather(p) => Call::QuantGather(QuantGatherParams {
                x: m(p.x),
                row_of: m(p.row_of),
                codes: m(p.codes),
                scales: m(p.scales),
                status: m(p.status),
                ..p
            }),
            Call::SwigluQuant(p) => Call::SwigluQuant(SwigluQuantParams {
                gu: m(p.gu),
                row_of: m(p.row_of),
                codes: m(p.codes),
                scales: m(p.scales),
                status: m(p.status),
                ..p
            }),
            Call::Lin8Expert(p) => Call::Lin8Expert(Lin8ExpertParams {
                a: m(p.a),
                a_scales: m(p.a_scales),
                w: m(p.w),
                w_scales: m(p.w_scales),
                row_of: m(p.row_of),
                experts: m(p.experts),
                out: m(p.out),
                status: m(p.status),
                ..p
            }),
            Call::MoeFinalize(p) => Call::MoeFinalize(MoeFinalizeParams {
                h: m(p.h),
                y: m(p.y),
                row_of: m(p.row_of),
                weights: m(p.weights),
                z: m(p.z),
                gate: m(p.gate),
                beta: m(p.beta),
                norm: m(p.norm),
                hn: m(p.hn),
                status: m(p.status),
                ..p
            }),
            Call::IndexRaw(p) => Call::IndexRaw(key_moved(&p, m)),
            Call::IndexCompress(p) => Call::IndexCompress(key_moved(&p, m)),
            Call::IndexScore(p) => Call::IndexScore(IndexScoreParams {
                q: m(p.q),
                x: m(p.x),
                tables: m(p.tables),
                row_table: m(p.row_table),
                positions: m(p.positions),
                scores: m(p.scores),
                status: m(p.status),
                ..p
            }),
            Call::IndexSelect(p) => Call::IndexSelect(IndexSelectParams {
                scores: m(p.scores),
                positions: m(p.positions),
                groups: m(p.groups),
                counts: m(p.counts),
                status: m(p.status),
                ..p
            }),
            Call::ListPages(p) => Call::ListPages(ListPagesParams {
                groups: m(p.groups),
                counts: m(p.counts),
                positions: m(p.positions),
                tables: m(p.tables),
                row_table: m(p.row_table),
                indptr: m(p.indptr),
                indices: m(p.indices),
                status: m(p.status),
                ..p
            }),
            Call::AttendPages(p) => Call::AttendPages(AttendPagesParams {
                q: m(p.q),
                o: m(p.o),
                k_base: m(p.k_base),
                v_base: m(p.v_base),
                indptr: m(p.indptr),
                indices: m(p.indices),
                last_page_len: m(p.last_page_len),
                scores: m(p.scores),
                status: m(p.status),
                ..p
            }),
        }
    }
}

/// A copy group with its buffers and item arrays moved.
fn group_moved(g: &CopyGroup, m: &impl Fn(u64) -> u64) -> CopyGroup {
    let mut out = *g;
    for b in &mut out.buf {
        *b = m(*b);
    }
    out.src_buf = m(g.src_buf);
    out.src_row = m(g.src_row);
    out.dst_buf = m(g.dst_buf);
    out.dst_row = m(g.dst_row);
    out
}

fn key_moved(p: &IndexKeyParams, m: impl Fn(u64) -> u64) -> IndexKeyParams {
    IndexKeyParams {
        raw: m(p.raw),
        x: m(p.x),
        tables: m(p.tables),
        row_table: m(p.row_table),
        positions: m(p.positions),
        norm: m(p.norm),
        rope_cos: m(p.rope_cos),
        rope_sin: m(p.rope_sin),
        status: m(p.status),
        ..*p
    }
}

pub trait Word: Copy {
    fn put(self, out: &mut Vec<u8>);
}
macro_rules! word {
    ($($t:ty),*) => {$(
        impl Word for $t {
            fn put(self, out: &mut Vec<u8>) {
                out.extend(self.to_le_bytes());
            }
        }
    )*};
}
word!(u8, u16, u32, i32, u64, f32);

pub fn le_bytes<T: Word>(data: &[T]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in data {
        x.put(&mut out);
    }
    out
}

/// The buffer of a job under construction.
#[derive(Default)]
pub struct Arena {
    pub bytes: Vec<u8>,
}

impl Arena {
    /// Appends `data` behind a gap, at a multiple of 16, and returns its address.
    pub fn put<T: Word>(&mut self, data: &[T]) -> u64 {
        let at = (self.bytes.len() + GAP).next_multiple_of(16);
        self.bytes.resize(at, GAP_FILL);
        self.bytes.extend_from_slice(&le_bytes(data));
        BASE + at as u64
    }

    /// Appends `n` bytes of `fill`, an output's contents before the launches.
    pub fn space(&mut self, n: usize, fill: u8) -> u64 {
        let at = (self.bytes.len() + GAP).next_multiple_of(16);
        self.bytes.resize(at, GAP_FILL);
        self.bytes.resize(at + n, fill);
        BASE + at as u64
    }
}

/// Bytes a job must leave at an address.
pub struct Output {
    pub what: String,
    pub at: usize,
    pub want: Vec<u8>,
}

/// Launches over one buffer, and what they must leave in it.
pub struct Job {
    pub label: String,
    pub calls: Vec<Call>,
    pub arena: Vec<u8>,
    pub outputs: Vec<Output>,
    /// Byte ranges the launches may leave anything in (a kernel's scratch).
    pub scratch: Vec<(usize, usize)>,
    /// Whether its outputs hold on the host alone: a launch with a tensor-core GEMM, which
    /// the host computes as the exact linear (`tests/qwen4_cutlass.rs` holds the device's).
    pub host_only: bool,
}

impl Job {
    pub fn new(label: impl Into<String>, mut arena: Arena) -> Job {
        let end = (arena.bytes.len() + GAP).next_multiple_of(16);
        arena.bytes.resize(end, GAP_FILL);
        Job {
            label: label.into(),
            calls: Vec::new(),
            arena: arena.bytes,
            outputs: Vec::new(),
            scratch: Vec::new(),
            host_only: false,
        }
    }

    /// `len` bytes at `addr` the launches may leave anything in.
    pub fn scratch(&mut self, addr: u64, len: usize) {
        self.scratch
            .push((usize::try_from(addr - BASE).unwrap(), len));
    }

    pub fn expect<T: Word>(&mut self, what: impl Into<String>, addr: u64, want: &[T]) {
        self.outputs.push(Output {
            what: what.into(),
            at: usize::try_from(addr - BASE).unwrap(),
            want: le_bytes(want),
        });
    }

    /// Requires `got` (the buffer after the launches) to hold every expected output and,
    /// everywhere else but the scratch, exactly what the buffer held before.
    pub fn verify(&self, got: &[u8], run: &str) {
        assert_eq!(got.len(), self.arena.len(), "{} ({run})", self.label);
        let mut written = vec![false; got.len()];
        for o in &self.outputs {
            let range = o.at..o.at + o.want.len();
            if let Some(i) = (0..o.want.len()).find(|i| got[o.at + i] != o.want[*i]) {
                let lo = i - i % 4;
                let hi = (lo + 8).min(o.want.len());
                panic!(
                    "{} ({run}): {} differs at byte {i} of {}: got {:02x?}, want {:02x?}",
                    self.label,
                    o.what,
                    o.want.len(),
                    &got[o.at + lo..o.at + hi],
                    &o.want[lo..hi]
                );
            }
            written[range].fill(true);
        }
        for &(at, len) in &self.scratch {
            written[at..at + len].fill(true);
        }
        if let Some(i) = (0..got.len()).find(|i| !written[*i] && got[*i] != self.arena[*i]) {
            panic!(
                "{} ({run}): byte {i} of the buffer changed outside every output",
                self.label
            );
        }
    }
}

// ---- the host run ----

/// Whether a device suite runs its part `name`: every part, unless
/// `EIDOLA_QWEN4_DEVICE_ONLY` lists the parts to run (comma-separated; `rungs` for the
/// rung paths), as a sanitizer's run over a few parts does.
pub fn device_part(name: &str) -> bool {
    match std::env::var("EIDOLA_QWEN4_DEVICE_ONLY") {
        Ok(list) if !list.trim().is_empty() => list.split(',').any(|p| p.trim() == name),
        _ => true,
    }
}

/// The kernels' bodies compiled for the host, or `None` (after saying why) without a C++
/// compiler. Built once per test process, always afresh.
pub fn library() -> Option<Arc<libloading::Library>> {
    static BUILT: OnceLock<Option<PathBuf>> = OnceLock::new();
    let out = BUILT
        .get_or_init(|| {
            let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
            if Command::new(&cxx).arg("--version").output().is_err() {
                eprintln!("no C++ compiler ({cxx}): the kernel bodies did not run on the host");
                return None;
            }
            let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
                "libqwen4_launch_host-{}-{nanos}.{}",
                std::process::id(),
                std::env::consts::DLL_EXTENSION
            ));
            let status = Command::new(&cxx)
                // No contraction, as the device build.
                .args([
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    // Bodies view one shared region through several element types.
                    "-fno-strict-aliasing",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                ])
                .arg("-I")
                .arg(crate_dir.join("../eidola-engine-kernels/csrc"))
                .arg(crate_dir.join("oracle/qwen4_launch_host.cc"))
                .arg(crate_dir.join("oracle/qwen_launch_host.cc"))
                .arg("-o")
                .arg(&out)
                .status()
                .expect("run the C++ compiler");
            assert!(status.success(), "{cxx} failed on the host bodies");
            Some(out)
        })
        .clone()?;
    // SAFETY: a library this test process just built from the crate's own source; it has
    // no initialisers.
    Some(Arc::new(
        unsafe { libloading::Library::new(&out) }.expect("load the kernel bodies"),
    ))
}

type HostFn = unsafe extern "C" fn(*const c_void, u32, u32);

/// Calls host function `symbol` with `params` over the grid `(gx, gy)`.
///
/// # Safety
///
/// `symbol` takes a `P`, and every address of `params` is a host buffer holding what it
/// names.
pub unsafe fn call_host<P>(lib: &libloading::Library, symbol: &str, params: &P, gx: u32, gy: u32) {
    let name = format!("{symbol}\0");
    // SAFETY: the caller's contract.
    unsafe {
        let f: libloading::Symbol<HostFn> = lib.get(name.as_bytes()).expect("a host body");
        f((params as *const P).cast(), gx, gy);
    }
}

/// Runs every job on the host and verifies each. Returns `false` without a C++ compiler.
pub fn run_on_host(jobs: &[Job]) -> bool {
    run_on_host_with(jobs, Call::grid)
}

/// [`run_on_host`] with each call over the grid `grid` gives it.
pub fn run_on_host_with(jobs: &[Job], grid: impl Fn(&Call) -> [u32; 3]) -> bool {
    let Some(lib) = library() else {
        return false;
    };
    for job in jobs {
        job.verify(&host_bytes(&lib, job, &grid), "host");
    }
    true
}

/// The job's buffer after its launches on the host, each over the grid `grid` gives it.
pub fn host_bytes(
    lib: &libloading::Library,
    job: &Job,
    grid: &impl Fn(&Call) -> [u32; 3],
) -> Vec<u8> {
    host_bytes_in(lib, job, grid, RowForm::Vec)
}

/// [`host_bytes`] with the combine and the finalize in `form` (over `grid`'s grids, which
/// must be that form's).
pub fn host_bytes_in(
    lib: &libloading::Library,
    job: &Job,
    grid: &impl Fn(&Call) -> [u32; 3],
    form: RowForm,
) -> Vec<u8> {
    // 16-aligned host memory holding the job's buffer.
    let mut words = vec![0u128; job.arena.len().div_ceil(16)];
    // SAFETY: `words` is at least `arena.len()` bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), job.arena.len()) };
    bytes.copy_from_slice(&job.arena);
    let base = bytes.as_mut_ptr() as u64;
    for call in &job.calls {
        let grid = grid(call);
        let moved = call.moved_to(base);
        let (symbol, params) = moved.host(form);
        let name = format!("{symbol}\0");
        // SAFETY: every array of the call lies in `bytes`, which outlives it.
        unsafe {
            let f: libloading::Symbol<HostFn> = lib.get(name.as_bytes()).expect("a host body");
            f(params, grid[0], grid[1]);
        }
    }
    bytes.to_vec()
}

// ---- the device run ----

/// A device test's device, kernel directory and the image architectures it runs (the
/// device's own and the family image), or `None` after saying loudly why it does not run.
pub struct Setup {
    pub gpu: Gpu,
    pub dir: KernelDir,
    pub archs: Vec<ImageArch>,
}

pub fn setup(test: &str) -> Option<Setup> {
    if !Gpu::available() {
        eprintln!("SKIPPED {test}: no CUDA device on this machine (a GPU session runs it)");
        return None;
    }
    let Some(dir) = std::env::var_os("EIDOLA_ENGINE_KERNELS_DIR") else {
        eprintln!("SKIPPED {test}: EIDOLA_ENGINE_KERNELS_DIR is not set");
        return None;
    };
    let gpu = Gpu::open(0).expect("open device 0");
    let exact = gpu.image_arch()?;
    let mut archs = vec![exact];
    if exact != ImageArch::Sm100f {
        archs.push(ImageArch::Sm100f);
    }
    Some(Setup {
        gpu,
        dir: KernelDir::new(dir),
        archs,
    })
}

/// The kernels of one image architecture.
pub struct Ops {
    pub arch: ImageArch,
    /// Whether the launches take the `_fast` entries (the fast profile's logistic
    /// functions) where an entry has one.
    pub fast: bool,
    /// The residual combine and norm's form, or the executor's (`None`).
    pub mix_in_form: Option<RowForm>,
    /// The MoE finalize's form, or the executor's (`None`).
    pub finalize_form: Option<RowForm>,
    /// The DeltaNet step's forms around its recurrence, or the executor's (`None`).
    pub dn_form: Option<RowForm>,
    /// The indexer's scores' form: 16 lanes a group (`Some(false)`), a thread a group
    /// (`Some(true)`), or the executor's choice by rows.
    pub score_groups: Option<bool>,
    pub ops: Qwen4Ops,
    pub moe: Qwen4Moe,
    pub index: Qwen4Index,
    pub skinny: Qwen4Skinny,
    pub dn: Qwen4Dn,
    pub dn_rec: Qwen4DnRec,
}

impl Ops {
    pub fn load(gpu: &Gpu, dir: &KernelDir, arch: ImageArch) -> Ops {
        let module = |name: &str| {
            KernelModule::load_from(gpu, dir, name, ImageSource::Cubin(arch))
                .unwrap_or_else(|e| panic!("{name} {arch:?}: {e}"))
        };
        Ops {
            arch,
            fast: false,
            mix_in_form: None,
            finalize_form: None,
            dn_form: None,
            score_groups: None,
            ops: Qwen4Ops::from_module(module(Qwen4Ops::IMAGE)).unwrap(),
            moe: Qwen4Moe::from_module(module(Qwen4Moe::IMAGE)).unwrap(),
            index: Qwen4Index::from_module(module(Qwen4Index::IMAGE)).unwrap(),
            skinny: Qwen4Skinny::from_module(module(Qwen4Skinny::IMAGE)).unwrap(),
            dn: Qwen4Dn::from_module(module(Qwen4Dn::IMAGE)).unwrap(),
            dn_rec: Qwen4DnRec::from_module(module(Qwen4DnRec::IMAGE)).unwrap(),
        }
    }

    /// Launches `call` through the library's wrapper.
    ///
    /// # Safety
    ///
    /// The call's arrays must be live device memory holding what its parameters say.
    pub unsafe fn launch(&self, gpu: &Gpu, call: &Call) {
        let (o, e, x, f) = (&self.ops, &self.moe, &self.index, self.fast);
        // SAFETY: the caller's contract.
        unsafe {
            match call {
                Call::NgramGather(p) => o.ngram_gather(gpu, p),
                Call::NgramGate(p) => o.ngram_gate(gpu, p),
                Call::NgramInject(p) if f => o.ngram_inject_fast(gpu, p),
                Call::NgramInject(p) => o.ngram_inject(gpu, p),
                Call::MixIn(p) => match self.mix_in_form {
                    Some(RowForm::Block) => o.mix_in_block(gpu, p),
                    Some(RowForm::Rows) => o.mix_in_rows(gpu, p),
                    Some(RowForm::Vec) => o.mix_in_vec(gpu, p),
                    None => o.mix_in(gpu, p),
                },
                Call::MixAct(p) if f => o.mix_act_fast(gpu, p),
                Call::MixAct(p) => o.mix_act(gpu, p),
                Call::MixOut(p) if f => o.mix_out_fast(gpu, p),
                Call::MixOut(p) => o.mix_out(gpu, p),
                Call::MixerUp(p) => self.skinny.mixer_up(gpu, p),
                Call::DnNorm(p) if f => o.dn_norm_fast(gpu, p),
                Call::DnNorm(p) => o.dn_norm(gpu, p),
                Call::DnWiden(p) => o.dn_widen(gpu, p),
                Call::DnIn(p) => match (self.dn_form, f) {
                    (None, true) => self.dn.dn_in_fast(gpu, p),
                    (None, false) => self.dn.dn_in(gpu, p),
                    (Some(RowForm::Vec), true) => self.dn.dn_in_vec_fast(gpu, p),
                    (Some(RowForm::Vec), false) => self.dn.dn_in_vec(gpu, p),
                    (Some(_), true) => self.dn.dn_in_heads_fast(gpu, p),
                    (Some(_), false) => self.dn.dn_in_heads(gpu, p),
                },
                Call::DnOut(p) => match (self.dn_form, f) {
                    (None, true) => self.dn.dn_out_fast(gpu, p),
                    (None, false) => self.dn.dn_out(gpu, p),
                    (Some(RowForm::Vec), true) => self.dn.dn_out_vec_fast(gpu, p),
                    (Some(RowForm::Vec), false) => self.dn.dn_out_vec(gpu, p),
                    (Some(_), true) => self.dn.dn_out_warps_fast(gpu, p),
                    (Some(_), false) => self.dn.dn_out_warps(gpu, p),
                },
                Call::DnRec(p) => self.dn_rec.rec(gpu, p),
                Call::Route(p) => e.route(gpu, p),
                Call::QuantGather(p) => e.quant_gather(gpu, p),
                Call::SwigluQuant(p) if f => e.swiglu_quant_fast(gpu, p),
                Call::SwigluQuant(p) => e.swiglu_quant(gpu, p),
                Call::Lin8Expert(p) => e.lin8_expert(gpu, p),
                Call::MoeFinalize(p) => match self.finalize_form {
                    Some(RowForm::Block) => e.moe_finalize_block(gpu, p),
                    Some(RowForm::Rows) => e.moe_finalize_rows(gpu, p),
                    Some(RowForm::Vec) => e.moe_finalize_vec(gpu, p),
                    None => e.moe_finalize(gpu, p),
                },
                Call::IndexRaw(p) => x.index_raw(gpu, p),
                Call::IndexCompress(p) => x.index_compress(gpu, p),
                Call::IndexScore(p) => match self.score_groups {
                    Some(true) => x.index_score_groups(gpu, p),
                    Some(false) => x.index_score_lanes(gpu, p),
                    None => x.index_score(gpu, p),
                },
                Call::IndexSelect(p) => x.index_select(gpu, p),
                Call::ListPages(p) => x.list_pages(gpu, p),
                Call::AttendPages(p) => x.attend_pages(gpu, p),
            }
        }
        .unwrap_or_else(|e| panic!("{call:?}: {e}"));
    }
}

/// Runs every job on the device with one image's kernels and verifies each.
pub fn run_on_device(gpu: &Gpu, ops: &Ops, jobs: &[Job]) {
    for job in jobs.iter().filter(|j| !j.host_only) {
        job.verify(
            &device_bytes(gpu, ops, job),
            &format!("device, {:?}", ops.arch),
        );
    }
}

/// The job's buffer after its launches on the device, one after another on its stream.
pub fn device_bytes(gpu: &Gpu, ops: &Ops, job: &Job) -> Vec<u8> {
    let s = gpu.stream();
    let buffer = s.clone_htod(&job.arena).unwrap();
    let base = dptr(&buffer, s);
    for call in &job.calls {
        // SAFETY: every array of the call lies in `buffer` (the job's buffer, moved),
        // which lives until the read-back below has synchronised.
        unsafe { ops.launch(gpu, &call.moved_to(base)) };
    }
    s.clone_dtoh(&buffer).unwrap()
}

/// A seeded LCG, drawing from the state's high bits.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// Uniform in [-1, 1).
    pub fn f32(&mut self) -> f32 {
        let top = u32::try_from(self.next_u64() >> 40).unwrap();
        // 24 bits: exact in f32.
        #[allow(clippy::cast_precision_loss)]
        let v = top as f32 / (1u32 << 24) as f32;
        v * 2.0 - 1.0
    }

    pub fn below(&mut self, n: u64) -> u64 {
        (self.next_u64() >> 33) % n
    }

    /// A BF16 value of magnitude up to `scale`.
    pub fn bf16(&mut self, scale: f32) -> f32 {
        eidola_engine_model::rounding::bf16_round(self.f32() * scale)
    }

    pub fn bf16s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.bf16(scale)).collect()
    }
}

/// The stored bits of BF16 values.
pub fn bits(x: &[f32]) -> Vec<u16> {
    x.iter()
        .map(|&v| eidola_engine_cuda::bf16::from_f32(v))
        .collect()
}

/// Raises the soft memory-lock limit to the hard one, for the reference executor's
/// locked host tier, and serializes the tests of one binary that build one.
pub fn memlock_guard() -> std::sync::MutexGuard<'static, ()> {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let l = getrlimit(Resource::Memlock);
    if l.current.is_some() && l.current != l.maximum {
        let _ = setrlimit(
            Resource::Memlock,
            Rlimit {
                current: l.maximum,
                maximum: l.maximum,
            },
        );
    }
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}
