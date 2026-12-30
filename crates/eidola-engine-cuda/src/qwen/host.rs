//! [`HostDevice`]: host memory ([`crate::memory::HostMemory`]), each kernel launch run by
//! a host function.
//!
//! The executor's tests give it the kernels' own bodies compiled for the host
//! (`oracle/qwen_launch_host.cc`): every launch first goes through its family's grid
//! function ([`super::kernels`]), exactly as a device launch does, and then runs the body
//! over that grid. So without a GPU the executor's scenarios exercise the structs it
//! fills, the wrappers' preconditions, the grids and the C++ a GPU compiles. It computes
//! only the exact profile. The row copy, the sampler and chain acceptance have no host
//! body: here they are this device's reading of `eidola_qwen_copy_rows` (every index
//! bounded, as the kernel bounds it) and of Qwen's sampler and chain acceptance (`qwen_sampling`:
//! `eidola_engine::sampling`, which the device sampler equals bit for bit given equal
//! logits), refusing what the device's kernels refuse. It captures graphs as a list of its
//! calls, each with its arguments, which a replay runs again in order; while it captures,
//! any call it does not record (a memory call) is refused.

use std::ffi::c_void;
use std::sync::Arc;

use eidola_engine::sampling::{self, Logits, SamplingParams};

use super::abi::*;
use super::device::QwenDevice;
use super::kernels::*;
use crate::fa2::d256::Fa2Args;
pub use crate::memory::HostCounters;
use crate::memory::{HostMemory, forward_memory, host_slice as wr};
use crate::profile::QwenProfile;
use crate::sampler::{STATUS_BAD_TOKEN as SAMPLE_BAD_TOKEN, STATUS_NON_FINITE, SampleRow};
use crate::{CudaError, Result};

/// Runs one launch: the family's name (the oracle's `qwen_host_<family>`), its parameter
/// struct, and the grid's x and y.
pub type HostLaunch = dyn Fn(&'static str, *const c_void, u32, u32) + Send + Sync;

/// Host memory with a host function per kernel family.
pub struct HostDevice {
    launch: Box<HostLaunch>,
    profile: QwenProfile,
    mem: HostMemory,
    log: std::sync::Mutex<Log>,
    /// A launch family every launch of which fails ([`HostDevice::refuse_family`]).
    refused: std::sync::Mutex<Option<&'static str>>,
}

/// The device calls asked of a [`HostDevice`] while it logs: each call's name and
/// arguments (a launch's grid with them), the calls a call makes itself left out.
#[derive(Default)]
struct Log {
    on: bool,
    depth: u32,
    calls: Vec<String>,
    /// While capturing: the calls recorded so far.
    recording: Option<Vec<Recorded>>,
}

/// A recorded call: run again, on the device that recorded it, by each replay.
type Recorded = Box<dyn Fn(&HostDevice) -> Result<()> + Send + Sync>;

/// A graph a [`HostDevice`] captured: its calls in order, each with the arguments it was
/// asked with.
struct HostGraph(Vec<Recorded>);

impl HostDevice {
    pub fn new(launch: Box<HostLaunch>) -> HostDevice {
        HostDevice {
            launch,
            profile: QwenProfile::Exact,
            mem: HostMemory::new(),
            log: std::sync::Mutex::default(),
            refused: std::sync::Mutex::default(),
        }
    }

    /// The device's counters.
    pub fn counters(&self) -> Arc<HostCounters> {
        self.mem.counters()
    }

    /// A device that plans as the fast profile does, for the plans' tests: every
    /// launch but FA2 computes as in the exact profile, and each FA2 launch is checked
    /// (its plan against its layer and scratch) and computes nothing, leaving its output
    /// as it was.
    pub fn planning_fast(launch: Box<HostLaunch>) -> HostDevice {
        HostDevice {
            launch,
            profile: QwenProfile::Fast,
            mem: HostMemory::new(),
            log: std::sync::Mutex::default(),
            refused: std::sync::Mutex::default(),
        }
    }

    /// Makes every launch of `family` fail after it is logged (none with `None`), for
    /// tests of what a launch's failure leaves.
    pub fn refuse_family(&self, family: Option<&'static str>) {
        *self.refused.lock().expect("the refused family") = family;
    }

    /// Starts logging the device calls asked of it (dropping any logged before).
    pub fn start_log(&self) {
        let mut l = self.log.lock().expect("the log");
        l.on = true;
        l.calls.clear();
    }

    /// Stops logging, and the calls logged: what a graph captured over them would hold,
    /// for tests that hold a launch sequence to its shape.
    pub fn take_log(&self) -> Vec<String> {
        let mut l = self.log.lock().expect("the log");
        l.on = false;
        std::mem::take(&mut l.calls)
    }

    /// Logs a call (unless made by a logged call).
    pub(crate) fn note(&self, name: &str, args: &dyn std::fmt::Debug) {
        let mut l = self.log.lock().expect("the log");
        if l.on && l.depth == 0 {
            l.calls.push(format!("{name} {args:?}"));
        }
    }

    /// Logs a call, and runs its body with the calls it makes left out.
    pub(crate) fn nested<R>(
        &self,
        name: &str,
        args: &dyn std::fmt::Debug,
        body: impl FnOnce() -> R,
    ) -> R {
        self.note(name, args);
        self.log.lock().expect("the log").depth += 1;
        let r = body();
        self.log.lock().expect("the log").depth -= 1;
        r
    }

    /// A call that orders the launches around it (a fork or join of streams): logged, and
    /// refused while the device captures (a graph holds no such call of this device's).
    pub(crate) fn order(&self, what: &'static str) -> Result<()> {
        self.live()?;
        self.note(what, &());
        Ok(())
    }

    /// Refuses a device call while the device is failed ([`HostCounters::set_failed`]),
    /// and any call left unrecorded while it captures.
    fn live(&self) -> Result<()> {
        self.mem.live()
    }

    /// While capturing (and not inside a recorded call), records `call` over a copy of
    /// `p` for each replay to run, and says so; the call itself then returns at once.
    pub(crate) fn record<P: Clone + Send + Sync + 'static>(
        &self,
        p: &P,
        call: fn(&HostDevice, &P) -> Result<()>,
    ) -> bool {
        let mut l = self.log.lock().expect("the log");
        if l.depth > 0 {
            return false;
        }
        let Some(r) = l.recording.as_mut() else {
            return false;
        };
        let p = p.clone();
        r.push(Box::new(move |d| call(d, &p)));
        true
    }

    /// The calls `run` asks for, recorded instead of run, as a graph: a launch's grid is
    /// checked as it is recorded, and every call that is not a launch is refused.
    fn capture_graph(&self, run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn std::any::Any>> {
        self.live()?;
        self.log.lock().expect("the log").recording = Some(Vec::new());
        self.mem.begin_capture();
        let r = run();
        self.mem.end_capture();
        let calls = self
            .log
            .lock()
            .expect("the log")
            .recording
            .take()
            .unwrap_or_default();
        r?;
        if calls.is_empty() {
            return Err(CudaError::new("the capture is empty"));
        }
        Ok(Box::new(HostGraph(calls)))
    }

    /// Runs a captured graph's calls in order.
    fn replay_graph(&self, graph: &dyn std::any::Any) -> Result<()> {
        let g = graph
            .downcast_ref::<HostGraph>()
            .ok_or_else(|| CudaError::new("not a graph this device captured"))?;
        self.live()?;
        self.note("replay", &g.0.len());
        for call in &g.0 {
            call(self)?;
        }
        Ok(())
    }

    pub(crate) fn run<T: std::fmt::Debug + Copy + Send + Sync + 'static>(
        &self,
        family: &'static str,
        p: &T,
        grid: Result<[u32; 3]>,
    ) -> Result<()> {
        {
            let l = self.log.lock().expect("the log");
            if l.depth == 0 && l.recording.is_some() {
                drop(l);
                let g = grid?;
                self.record(&(family, *p, g), |d, &(family, p, g)| {
                    d.run(family, &p, Ok(g))
                });
                return Ok(());
            }
        }
        self.live()?;
        let g = grid?;
        self.note(family, &(g, p));
        if *self.refused.lock().expect("the refused family") == Some(family) {
            return Err(CudaError::new(format!("{family}: the launch was refused")));
        }
        (self.launch)(family, (p as *const T).cast(), g[0], g[1]);
        Ok(())
    }
}

impl QwenKernels for HostDevice {
    unsafe fn embed(&self, p: &EmbedParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("embed", p, embed_grid(p))
    }
    unsafe fn norm(&self, p: &NormParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let family = if norm_is_fused(p) {
            "norm_fused"
        } else {
            "norm"
        };
        self.run(family, p, norm_grid(p))
    }
    unsafe fn quant(&self, p: &QuantParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("quant", p, quant_grid(p))
    }
    unsafe fn lin8(&self, p: &Lin8Params, parts: Option<u64>) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        // The fast profile's split shapes need their partials' scratch: planning as that
        // profile does refuses a launch without it, as the GPU would.
        if self.profile == QwenProfile::Fast && fp8_splits(p.n, p.k) > 1 && parts.is_none() {
            return Err(CudaError::new(
                "a split FP8 GEMM needs the partial sums' scratch",
            ));
        }
        self.run("lin8", p, lin8_grid(p))
    }
    /// Planning as the fast profile does: the exact linear's rows as the first split's
    /// partials and zeros as the others, so the norm's sum of them is those rows.
    unsafe fn lin8_parts(&self, p: &Lin8Params, parts: u64) -> Result<()> {
        if self.record(&(*p, parts), |d, &(p, parts)| unsafe {
            d.lin8_parts(&p, parts)
        }) {
            return Ok(());
        }
        if p.rows == 0 {
            return Ok(());
        }
        let splits = fp8_splits(p.n, p.k);
        if self.profile != QwenProfile::Fast || splits < 2 {
            return Err(CudaError::new(
                "partial sums are the fast profile's split linears'",
            ));
        }
        let (rows, n, m_pad) = (p.rows as usize, p.n as usize, p.m_pad as usize);
        let mut out = vec![0u16; rows * n];
        let q = Lin8Params {
            out: out.as_mut_ptr() as u64,
            out_stride: p.n,
            ..*p
        };
        self.run("lin8", &q, lin8_grid(&q))?;
        // SAFETY: the caller's `splits · m_pad · n` f32 at `parts`.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(parts as *mut f32, splits as usize * m_pad * n)
        };
        dst.fill(0.0);
        for (d, &v) in dst.iter_mut().zip(&out) {
            *d = f32::from_bits(u32::from(v) << 16);
        }
        Ok(())
    }
    unsafe fn linear(&self, p: &LinearParams, _fast: Option<u64>) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("linear", p, linear_grid(p))
    }
    unsafe fn gemm_bf16(&self, p: &LinearParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        if p.x_stride != p.k || p.out_stride != p.n || p.out_f32 != 1 {
            return Err(CudaError::new(
                "the fast BF16 GEMM reads and writes dense rows, to f32",
            ));
        }
        self.run("linear", p, linear_grid(p))
    }
    unsafe fn gate(&self, p: &GateParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("gate", p, gate_grid(p))
    }
    unsafe fn kv_write(&self, p: &KvWriteParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("kv_write", p, kv_write_grid(p))
    }
    unsafe fn attention(&self, p: &AttnParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("attn", p, attention_grid(p))
    }
    unsafe fn dn_prep(&self, p: &DnPrepParams) -> Result<()> {
        if p.positions == 0 {
            return Ok(());
        }
        self.run("dn_prep", p, dn_prep_grid(p))
    }
    unsafe fn dn_rec(&self, p: &DnRecParams) -> Result<()> {
        if p.seq_count == 0 {
            return Ok(());
        }
        self.run("dn_rec", p, dn_rec_grid(p))
    }
    /// The short form computes the general form's bits: the same host body.
    unsafe fn dn_rec_short(&self, p: &DnRecParams) -> Result<()> {
        if p.seq_count == 0 {
            return Ok(());
        }
        self.run("dn_rec", p, dn_rec_grid(p))
    }
    unsafe fn dn_norm(&self, p: &DnNormParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("dn_norm", p, dn_norm_grid(p))
    }
    unsafe fn widen(&self, p: &WidenParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("widen", p, widen_grid(p))
    }
    unsafe fn round(&self, p: &RoundParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("round", p, round_grid(p))
    }
    unsafe fn copy_rows(&self, p: &CopyParams) -> Result<()> {
        if self.record(p, |d, p| unsafe { d.copy_rows(p) }) {
            return Ok(());
        }
        self.live()?;
        self.note("copy_rows", p);
        copy_grid(p)?;
        for a in &p.group[..p.groups as usize] {
            let w = a.width as usize;
            for i in 0..a.items as usize {
                // SAFETY: the caller's item arrays of `items` words and buffers of
                // `rows[b] · width` words; every index is bounded below as the kernel does.
                unsafe {
                    let sb = rd::<u32>(a.src_buf, i) as usize;
                    let db = rd::<u32>(a.dst_buf, i) as usize;
                    let sr = u64::from(rd::<u32>(a.src_row, i));
                    let dr = u64::from(rd::<u32>(a.dst_row, i));
                    if sb >= COPY_BUFFERS
                        || db >= COPY_BUFFERS
                        || sr >= a.rows[sb]
                        || dr >= a.rows[db]
                    {
                        *wr::<u32>(p.status, 1).first_mut().expect("a word") |= STATUS_BAD_INDEX;
                        continue;
                    }
                    let src = a.buf[sb] + sr * w as u64 * 4;
                    let dst = a.buf[db] + dr * w as u64 * 4;
                    std::ptr::copy(src as *const u32, dst as *mut u32, w);
                }
            }
        }
        Ok(())
    }
    unsafe fn sample(&self, a: &SampleArgs) -> Result<()> {
        if self.record(a, |d, p| unsafe { d.sample(p) }) {
            return Ok(());
        }
        self.live()?;
        self.note("sample", a);
        let n = a.n as usize;
        if a.num_rows == 0 {
            return Ok(());
        }
        crate::qwen_sampler::sample_check(a)?;
        for r in 0..a.num_rows as usize {
            // SAFETY: the caller's rows, logits, distributions and tokens.
            unsafe {
                let row = rd::<SampleRow>(a.rows, r);
                let params = params_of(&row)?;
                let at = a.logits + u64::from(row.logit_row) * a.logits_stride * 4;
                let logits = wr::<f32>(at, n);
                if logits.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
                    || (!params.is_greedy() && logits.iter().all(|v| *v == f32::NEG_INFINITY))
                {
                    *wr::<u32>(a.status, 1).first_mut().expect("a word") |= STATUS_NON_FINITE;
                    continue;
                }
                let l = Logits::new(logits, a.n);
                let probs = sampling::processed_probs(l, &params);
                wr::<f64>(a.probs + (r * n * 8) as u64, n).copy_from_slice(&probs);
                if let Some(stream) = a.draw {
                    let t = if params.is_greedy() {
                        sampling::argmax(l)
                    } else {
                        let u = sampling::uniform(params.seed(), u64::from(row.position), stream);
                        sampling::sample_from(&probs, u)
                    };
                    wr::<u32>(a.tokens + (r * 4) as u64, 1)[0] = t;
                }
            }
        }
        Ok(())
    }
    unsafe fn accept(&self, a: &AcceptLaunch) -> Result<()> {
        if self.record(a, |d, p| unsafe { d.accept(p) }) {
            return Ok(());
        }
        self.live()?;
        self.note("accept", a);
        if a.num_rows == 0 {
            return Ok(());
        }
        crate::qwen_sampler::accept_check(a)?;
        let n = a.n as usize;
        for r in 0..a.num_rows as usize {
            // SAFETY: the caller's rows, distributions, ids and outputs.
            unsafe {
                let row = rd::<SampleRow>(a.rows, r);
                let params = params_of(&row)?;
                let k = rd::<u32>(a.num_drafts, r) as usize;
                let t0 = rd::<u32>(a.target_row, r) as usize;
                let d0 = rd::<u32>(a.draft_row, r) as usize;
                let step = a.draft_step as usize;
                let dist = |base: u64, i: usize| wr::<f64>(base + (i * n * 8) as u64, n).to_vec();
                let mut ids = Vec::with_capacity(k);
                let mut bad = false;
                for i in 0..k {
                    let id = rd::<u32>(a.drafts, d0 + i * step);
                    bad |= id >= a.n;
                    ids.push(id);
                }
                let count = wr::<u32>(a.counts + (r * 4) as u64, 1);
                if bad {
                    *wr::<u32>(a.status, 1).first_mut().expect("a word") |= SAMPLE_BAD_TOKEN;
                    count[0] = 0;
                    continue;
                }
                let target: Vec<Vec<f64>> = (0..=k).map(|i| dist(a.target, t0 + i)).collect();
                let out = sampling::chain_accept(&target, &ids, &params, u64::from(row.position));
                let dst = wr::<u32>(a.out + (r * a.stride as usize * 4) as u64, out.len());
                dst.copy_from_slice(&out);
                count[0] = u32::try_from(out.len()).expect("at most k + 1 tokens");
            }
        }
        Ok(())
    }
    unsafe fn fa2(&self, a: &Fa2Args) -> Result<()> {
        if self.record(a, |d, p| unsafe { d.fa2(p) }) {
            return Ok(());
        }
        self.live()?;
        self.note("fa2", a);
        if self.profile != QwenProfile::Fast {
            return Err(CudaError::new(
                "FA2 has no host body: the host device runs the exact profile",
            ));
        }
        let s = &a.view.shape;
        let l = &a.layer;
        let ok = s.split
            && l.window_left < 0
            && (s.tile == 16 || s.tile == 64)
            && l.num_kv_heads > 0
            && a.num_qo_heads / l.num_kv_heads == s.group_size
            && l.page_size == s.page_size
            && s.partial_rows <= a.partials.rows
            && a.partials.heads == a.num_qo_heads;
        if !ok {
            return Err(CudaError::new(format!("FA2 launch refused: {a:?}")));
        }
        // SAFETY: the view's work-item count and chunk-size words, in the table.
        let work = unsafe { rd::<u32>(a.view.work_items, 0) };
        if work > s.grid.max(1) * 1_000_000 {
            return Err(CudaError::new("FA2 work items past any plan"));
        }
        let chunk = unsafe { rd::<u32>(a.view.kv_chunk_size, 0) };
        if chunk != s.split_keys {
            return Err(CudaError::new(format!(
                "FA2 chunk size {chunk} disagrees with plan split_keys {}",
                s.split_keys
            )));
        }
        Ok(())
    }
}

/// Element `i` of a host array at `addr`.
///
/// # Safety
///
/// `addr` holds at least `i + 1` values of `T`, aligned.
unsafe fn rd<T: Copy>(addr: u64, i: usize) -> T {
    // SAFETY: the caller's.
    unsafe { *(addr as *const T).add(i) }
}

fn params_of(row: &SampleRow) -> Result<SamplingParams> {
    SamplingParams::new(row.temperature, row.top_k, row.top_p, row.min_p, row.seed)
        .map_err(|e| CudaError::new(format!("a sample row's parameters: {e:?}")))
}

forward_memory!(HostDevice, mem, graphs);

impl QwenDevice for HostDevice {
    fn profile(&self) -> QwenProfile {
        self.profile
    }
}
