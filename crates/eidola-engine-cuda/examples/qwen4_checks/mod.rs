//! The whole-model checks of the Qwen4 CUDA executor on a checkpoint, over any device it
//! runs on: `examples/qwen4_whole.rs` runs them on a GPU over the released checkpoint, and
//! `tests/qwen4_whole.rs` on the host device over a small checkpoint in the released
//! layout.
//!
//! Every executor here serves through the real engine. A tap ([`Tap`]) asks each step
//! for the logits of every produced token and keys them by position; given a passage it
//! also replaces each produced token with the passage's next one, so one request walks
//! the whole passage, a decode step a position, and the logits at every position are the
//! executor's own serving path's. Each phase returns its report and what failed.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eidola_engine::engine::{CacheScope, Engine, Request, SchedulerConfig};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cpu::qwen4::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{
    CudaGraphs, DecodePath, Qwen4CudaExecutor, Qwen4CudaExecutorConfig, StateStrategy,
};
use eidola_engine_cuda::qwen4::gdn_chunk::CHUNK;
use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{LogitRows, Qwen4ForwardOptions, Qwen4Model};
use serde_json::{Value, json};

pub type Res<T> = Result<T, String>;

/// A phase's report and its failures (none: the phase passed).
pub type Outcome = (Value, Vec<String>);

/// The tail of the passage the goldens keep logits for, and the fast profile is measured
/// over beside the whole passage.
pub const TAIL: usize = 32;

/// The executors' memory and the engine's step.
#[derive(Clone, Debug)]
pub struct Geometry {
    pub block_size: u32,
    pub num_blocks: u32,
    pub state_buffers: u32,
    pub num_state_slots: u32,
    pub max_model_len: u32,
    pub max_seqs: u32,
    pub max_tokens: u32,
    pub prefill_chunk: u32,
}

/// What the checks run on.
pub struct Setup<'a, D> {
    pub model: Arc<Qwen4Model>,
    /// A device in a profile.
    pub open: &'a dyn Fn(QwenProfile) -> Res<D>,
    pub geometry: Geometry,
    /// How uniform decode steps run.
    pub path: DecodePath,
    pub bf16_splits: Vec<((u32, u32), u32)>,
    pub sampleable: u32,
    /// The first position whose sparse-attention queries select.
    pub sparse_from: usize,
    /// Next-token accuracy a healthy model reaches.
    pub floor: f64,
    /// The fast profile computes prompt positions in chunked spans, as the node serves it.
    pub span_hybrid: bool,
    /// With [`Self::span_hybrid`], runs the serial recurrence on a side stream beside the
    /// chunked forward.
    pub dn_overlap: bool,
}

pub fn ids(set: &WeightSet, name: &str) -> Res<Vec<u32>> {
    set.get(name)
        .and_then(|t| t.to_i64(name))
        .map_err(|e| format!("{name}: {e}"))?
        .into_iter()
        .map(|t| u32::try_from(t).map_err(|_| format!("{name}: a token id")))
        .collect()
}

/// The lowest index of a row's largest value.
pub fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    u32::try_from(best).expect("a vocabulary index")
}

/// The share of positions `i >= start`, bar `skip`, whose most likely next token
/// `top1[i]` is `tokens[i + 1]`.
pub fn accuracy(top1: &[u32], tokens: &[u32], start: usize, skip: &[usize]) -> f64 {
    let at: Vec<usize> = (start..tokens.len() - 1)
        .filter(|i| !skip.contains(i))
        .collect();
    let hits = at.iter().filter(|&&i| top1[i] == tokens[i + 1]).count();
    hits as f64 / at.len().max(1) as f64
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// `got` against `want`, row for row: top-1 agreement, the mean and largest KL of `got`'s
/// distribution from `want`'s, and the largest difference of a logit.
pub fn deviation(got: &[&[f32]], want: &[&[f32]]) -> Value {
    let (mut top, mut kl_sum, mut kl_max, mut worst) = (0usize, 0f64, 0f64, 0f32);
    let lse = |v: &[f32]| {
        let m = f64::from(v.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)));
        m + v
            .iter()
            .map(|&x| (f64::from(x) - m).exp())
            .sum::<f64>()
            .ln()
    };
    for (x, y) in got.iter().zip(want) {
        top += usize::from(argmax(x) == argmax(y));
        let (lx, ly) = (lse(x), lse(y));
        let kl: f64 = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| {
                let lp = f64::from(b) - ly;
                lp.exp() * (lp - (f64::from(a) - lx))
            })
            .sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        for (a, b) in x.iter().zip(y.iter()) {
            worst = worst.max((a - b).abs());
        }
    }
    json!({
        "positions": got.len(),
        "top1_agree": top,
        "top1_agreement": top as f64 / got.len().max(1) as f64,
        "kl_mean": kl_sum / got.len().max(1) as f64,
        "kl_max": kl_max,
        "max_abs_diff": worst,
    })
}

/// Counts of chunked prompt rows and mixed steps observed on an executor.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ChunkStats {
    pub chunked_steps: u64,
    pub chunked_rows: u64,
    pub chunked_tokens: u64,
    pub hybrid_mixed_steps: u64,
}

impl ChunkStats {
    fn observe(&mut self, step: &StepInput) {
        if step.seqs.is_empty() {
            return;
        }
        let mut rows = 0u64;
        let mut tokens = 0u64;
        let mut has_serial = false;
        for (i, e) in step.seqs.iter().enumerate() {
            if step.aux.chunked.get(i).copied().unwrap_or(false) {
                rows += 1;
                tokens += u64::from(e.num_tokens);
            } else {
                has_serial = true;
            }
        }
        if rows > 0 {
            self.chunked_steps += 1;
            self.chunked_rows += rows;
            self.chunked_tokens += tokens;
            if has_serial {
                self.hybrid_mixed_steps += 1;
            }
        }
    }
}

/// Lightweight executor wrapper that forwards `chunk_grid` and counts chunked rows
/// without requesting logits.
struct ChunkCounter<E> {
    inner: E,
    stats: ChunkStats,
}

impl<E> ChunkCounter<E> {
    fn new(inner: E) -> Self {
        ChunkCounter {
            inner,
            stats: ChunkStats::default(),
        }
    }
}

impl<E: Executor> Executor for ChunkCounter<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.inner.chunk_grid()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.stats.observe(step);
        self.inner.execute(step)
    }
}

/// An executor whose every produced token's logits are kept by position, and, while a
/// passage is set, whose produced tokens are the passage's next ones. It counts the rows
/// the engine runs chunked.
pub struct Tap<E> {
    pub inner: E,
    forced: Mutex<Option<Vec<u32>>>,
    rows: Mutex<Vec<Kept>>,
    stats: ChunkStats,
}

impl<E> Tap<E> {
    pub fn new(inner: E) -> Self {
        Tap {
            inner,
            forced: Mutex::new(None),
            rows: Mutex::new(Vec::new()),
            stats: ChunkStats::default(),
        }
    }

    fn chunk_stats(&self) -> ChunkStats {
        self.stats
    }

    fn force(&self, passage: Option<Vec<u32>>) {
        *self.forced.lock().expect("the tap") = passage;
    }

    /// The logits kept since the last call, by position.
    fn take(&self) -> Vec<Kept> {
        let mut rows = std::mem::take(&mut *self.rows.lock().expect("the tap"));
        rows.sort_by_key(|r| r.0);
        rows
    }
}

impl<E: Executor> Executor for Tap<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.inner.chunk_grid()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.stats.observe(step);
        let mut s = step.clone();
        s.return_logits = true;
        let mut out = self.inner.execute(&s)?;
        let logits = out
            .logits
            .take()
            .ok_or_else(|| ExecutorError("the executor returned no logits".into()))?;
        let forced = self.forced.lock().expect("the tap").clone();
        let mut rows = self.rows.lock().expect("the tap");
        for (i, (e, row)) in step.seqs.iter().zip(logits).enumerate() {
            if !e.sample {
                continue;
            }
            let last = e.context_len + e.num_tokens - 1;
            for (j, l) in (0u32..).zip(row) {
                rows.push((last + j, l));
            }
            if let Some(p) = &forced {
                if e.num_drafts != 0 {
                    return Err(ExecutorError("a passage is walked undrafted".into()));
                }
                if let Some(&t) = p.get(last as usize + 1) {
                    out.tokens[i * out.stride as usize] = t;
                }
            }
        }
        Ok(out)
    }
}

/// The device executor beside the reference executor, step for step: the same tokens,
/// every produced token's logits and every drafting row's drafts and the drafter's logits
/// each was drawn from, bit for bit.
pub struct Twin<D: Qwen4Device> {
    pub cpu: Qwen4CpuExecutor,
    pub cuda: Qwen4CudaExecutor<D>,
    pub steps: u64,
    pub logits: u64,
    pub drafts: u64,
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

impl<D: Qwen4Device> Executor for Twin<D> {
    fn spec(&self) -> &ModelSpec {
        self.cpu.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.steps += 1;
        let n = self.steps;
        let differ = |what: String| Err(ExecutorError(format!("step {n}: {what} differ")));
        let mut s = step.clone();
        s.return_logits = true;
        let a = self.cpu.execute(&s)?;
        let b = self.cuda.execute(&s)?;
        if a.num_tokens != b.num_tokens || a.tokens != b.tokens {
            return differ("the tokens".into());
        }
        let (la, lb) = (a.logits.as_ref(), b.logits.as_ref());
        let (Some(la), Some(lb)) = (la, lb) else {
            return differ("the logits returned".into());
        };
        for (r, (x, y)) in la.iter().zip(lb).enumerate() {
            if x.len() != y.len() {
                return differ(format!("row {r}'s logit rows"));
            }
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                if bits(u) != bits(v) {
                    return differ(format!("row {r}'s logits of produced token {j}"));
                }
                self.logits += 1;
            }
        }
        let want: Vec<_> = self
            .cpu
            .take_records()
            .into_iter()
            .filter(|r| !r.drafts.is_empty())
            .collect();
        let got = self.cuda.take_records();
        if want.len() != got.len() {
            return differ("the drafting rows".into());
        }
        for (w, g) in want.iter().zip(&got) {
            if w.slot != g.slot || w.drafts != g.drafts {
                return differ(format!("slot {}'s drafts", w.slot));
            }
            if w.chain_logits.len() != g.chain_logits.len()
                || w.chain_logits
                    .iter()
                    .zip(&g.chain_logits)
                    .any(|(u, v)| bits(u) != bits(v))
            {
                return differ(format!("slot {}'s drafter logits", w.slot));
            }
            self.drafts += w.drafts.len() as u64;
        }
        let mut out = a;
        if !step.return_logits {
            out.logits = None;
        }
        Ok(out)
    }
}

/// A row of logits kept, by position.
pub type Kept = (u32, Vec<f32>);

/// Outputs by request, and the steps taken.
pub type Driven = (BTreeMap<u64, Vec<u32>>, u64);

/// Runs every request to its end.
pub fn drive<E: Executor>(eng: &mut Engine<E>, reqs: Vec<Request>) -> Res<Driven> {
    let mut out = BTreeMap::new();
    for r in reqs {
        out.insert(r.id, Vec::new());
        eng.submit(r).map_err(|e| format!("{e:?}"))?;
    }
    let (mut now, mut steps) = (0, 0);
    while eng.unfinished() > 0 {
        for e in eng.step(now).map_err(|e| e.0)? {
            out.get_mut(&e.id)
                .ok_or("an event of an unknown request")?
                .extend(e.tokens);
        }
        now += 1;
        steps += 1;
    }
    eng.flush().map_err(|e| e.0)?;
    Ok((out, steps))
}

pub fn request(id: u64, prompt: &[u32], sampling: SamplingParams, max_tokens: u32) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        sampling,
        max_tokens,
        required_cached_tokens: 0,
        generated_spans: Vec::new(),
        stop_token_ids: Vec::new(),
        cache: CacheScope::Private,
    }
}

impl<D: Qwen4Device> Setup<'_, D> {
    fn buckets(&self) -> Vec<Bucket> {
        vec![Bucket {
            max_seqs: self.geometry.max_seqs,
            max_tokens: self.geometry.max_tokens,
        }]
    }

    pub fn cuda_config(&self, k: u32, record: bool) -> Qwen4CudaExecutorConfig {
        let g = &self.geometry;
        Qwen4CudaExecutorConfig {
            block_size: g.block_size,
            num_blocks: g.num_blocks,
            host_blocks: 0,
            state_buffers: g.state_buffers,
            host_state_buffers: 0,
            num_state_slots: g.num_state_slots,
            max_model_len: g.max_model_len,
            buckets: self.buckets(),
            draft_tokens: k,
            sampleable_vocab_size: self.sampleable,
            strategy: StateStrategy::Live,
            bf16_splits: self.bf16_splits.clone(),
            graphs: CudaGraphs::Off,
            record,
            span_hybrid: false,
            dn_overlap: false,
        }
    }

    fn cpu_config(&self, k: u32) -> Qwen4CpuExecutorConfig {
        let g = &self.geometry;
        Qwen4CpuExecutorConfig {
            block_size: g.block_size,
            num_blocks: g.num_blocks,
            host_blocks: 0,
            state_buffers: g.state_buffers,
            host_state_buffers: 0,
            num_state_slots: g.num_state_slots,
            max_model_len: g.max_model_len,
            buckets: self.buckets(),
            draft_tokens: k,
            sampleable_vocab_size: self.sampleable,
            record: true,
        }
    }

    pub fn sched(&self, k: u32) -> SchedulerConfig {
        SchedulerConfig {
            max_batched_tokens: self.geometry.max_tokens,
            max_seqs: self.geometry.max_seqs,
            max_prefill_chunk: self.geometry.prefill_chunk,
            eos_token_ids: Vec::new(),
            speculative: k > 0,
            cache: CachePolicy::default(),
            sweep_interval_ms: 1000,
        }
    }

    /// An executor in `profile` drafting `k`, on the setup's decode path.
    pub fn executor(
        &self,
        profile: QwenProfile,
        k: u32,
        record: bool,
    ) -> Res<Qwen4CudaExecutor<D>> {
        if self.dn_overlap && !self.span_hybrid {
            return Err("dn_overlap requires span_hybrid".into());
        }
        let t = Instant::now();
        let dev = (self.open)(profile)?;
        let mut cfg = self.cuda_config(k, record);
        if profile == QwenProfile::Fast && self.span_hybrid {
            cfg.span_hybrid = true;
            cfg.dn_overlap = self.dn_overlap;
        }
        let mut ex = Qwen4CudaExecutor::new(dev, &self.model, cfg).map_err(|e| e.to_string())?;
        ex.set_decode_path(self.path).map_err(|e| e.to_string())?;
        eprintln!(
            "{} executor, draft {k}: loaded in {:.0} s",
            profile.name(),
            t.elapsed().as_secs_f64()
        );
        Ok(ex)
    }

    /// Verifies that the executor's chunk grid and chunked-row counts match `span_hybrid`.
    fn verify_chunked(
        &self,
        profile: QwenProfile,
        grid: Option<u32>,
        stats: ChunkStats,
        require_nonzero: bool,
    ) -> Res<()> {
        let want = profile == QwenProfile::Fast && self.span_hybrid;
        let want_grid = want.then_some(CHUNK);
        if grid != want_grid {
            return Err(format!(
                "{}: chunk_grid was {grid:?}, expected {want_grid:?}",
                profile.name()
            ));
        }
        let ok = if require_nonzero {
            want == (stats.chunked_rows > 0)
        } else {
            want || stats.chunked_rows == 0
        };
        if ok {
            Ok(())
        } else {
            Err(format!(
                "{}: {} rows ran chunked with the chunked spans {}",
                profile.name(),
                stats.chunked_rows,
                if want { "on" } else { "off" }
            ))
        }
    }

    fn insert_chunk_metrics(
        &self,
        map: &mut serde_json::Map<String, Value>,
        profile: QwenProfile,
        grid: Option<u32>,
        stats: ChunkStats,
    ) {
        let overlap = profile == QwenProfile::Fast && self.span_hybrid && self.dn_overlap;
        map.insert("chunk_grid".into(), json!(grid));
        map.insert("chunked_steps".into(), json!(stats.chunked_steps));
        map.insert("chunked_rows".into(), json!(stats.chunked_rows));
        map.insert("chunked_tokens".into(), json!(stats.chunked_tokens));
        map.insert("hybrid_mixed_steps".into(), json!(stats.hybrid_mixed_steps));
        map.insert(
            "dn_overlap_eligible_steps".into(),
            json!(if overlap { stats.hybrid_mixed_steps } else { 0 }),
        );
    }

    fn engine<E: Executor>(&self, ex: E, k: u32) -> Res<Engine<E>> {
        Engine::new(ex, self.sched(k)).map_err(|e| format!("{e:?}"))
    }

    /// The logits at every position of `passage`, one request walking it; and at each
    /// of `ends`, the last position of a prefill of the passage to there, all prefilled
    /// together.
    pub fn walk(
        &self,
        eng: &mut Engine<Tap<Qwen4CudaExecutor<D>>>,
        passage: &[u32],
        ends: &[usize],
    ) -> Res<(Vec<Vec<f32>>, Vec<Kept>)> {
        let greedy = SamplingParams::greedy;
        let reqs = (0u64..)
            .zip(ends)
            .map(|(i, &p)| request(100 + i, &passage[..p], greedy(), 1))
            .collect();
        let t = Instant::now();
        drive(eng, reqs)?;
        let prefills = eng.executor().take();
        let n = passage.len();
        let max = u32::try_from(n).map_err(|_| "a passage length")?;
        eng.executor().force(Some(passage.to_vec()));
        let walked = drive(eng, vec![request(1, &passage[..1], greedy(), max)]);
        eng.executor().force(None);
        walked?;
        let rows = eng.executor().take();
        if rows.len() != n || rows.iter().zip(0u32..).any(|(r, p)| r.0 != p) {
            return Err(format!(
                "the walk kept {} rows, not one a position",
                rows.len()
            ));
        }
        eprintln!(
            "walked {n} positions and {} prefills in {:.0} s",
            ends.len(),
            t.elapsed().as_secs_f64()
        );
        Ok((rows.into_iter().map(|r| r.1).collect(), prefills))
    }

    /// Ends of prefills across the passage: chunk and block edges, the sparse threshold
    /// and the end.
    fn ends(&self, n: usize) -> Vec<usize> {
        let c = self.geometry.prefill_chunk as usize;
        let mut e = vec![
            1,
            7,
            c - 1,
            c,
            c + 1,
            self.sparse_from - 1,
            self.sparse_from,
            self.sparse_from + 1,
            n,
        ];
        e.retain(|&p| p >= 1 && p <= n);
        e.sort_unstable();
        e.dedup();
        e
    }

    /// The exact profile against the model crate's forward (and the pinned reference's
    /// golden, when given) bit for bit over the passage, at every position walked and at
    /// every prefill's end; the fast profile against the exact one; the drafter of the
    /// exact profile against the reference executor's.
    pub fn compare(&self, health: &WeightSet, golden: Option<&WeightSet>) -> Res<Outcome> {
        let mut fails = Vec::new();
        let passage = ids(health, "long.tokens")?;
        let n = passage.len();
        let v = self.model.config().vocab_size;
        let mut report = serde_json::Map::new();
        report.insert("tokens".into(), json!(n));

        let t = Instant::now();
        let cpu = self
            .model
            .forward(
                &mut self.model.new_state(),
                &passage,
                &Qwen4ForwardOptions {
                    logits: LogitRows::All,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
        let cpu_rows: Vec<&[f32]> = cpu.logits.data.chunks_exact(v).collect();
        report.insert("cpu_seconds".into(), json!(t.elapsed().as_secs_f64()));
        eprintln!(
            "the model crate's forward: {:.0} s",
            t.elapsed().as_secs_f64()
        );

        if let Some(g) = golden {
            let mut r = serde_json::Map::new();
            if ids(g, "tokens")? != passage {
                fails.push("the golden's passage is not the health check's".into());
            }
            let top1: Vec<u32> = cpu_rows.iter().map(|r| argmax(r)).collect();
            let want = ids(g, "top1")?;
            let same = top1.iter().zip(&want).filter(|(a, b)| a == b).count();
            r.insert("top1_equal".into(), json!(same));
            let tail = g
                .get("logits")
                .and_then(|t| t.to_f32("logits"))
                .map_err(|e| e.to_string())?;
            let rows = tail.len() / v;
            let tail_equal = same_bits(&cpu.logits.data[(n - rows) * v..], &tail);
            r.insert("tail_logits_equal".into(), json!(tail_equal));
            if same != want.len() || !tail_equal {
                fails.push("the model crate's forward differs from the pinned reference".into());
            }
            report.insert("pinned_golden".into(), Value::Object(r));
        }

        let ends = self.ends(n);
        let mut exact: Vec<Vec<f32>> = Vec::new();
        for profile in [QwenProfile::Exact, QwenProfile::Fast] {
            let ex = self.executor(profile, 0, false)?;
            let mut eng = self.engine(Tap::new(ex), 0)?;
            let (walked, prefills) = self.walk(&mut eng, &passage, &ends)?;
            let s = eng.executor().inner.decode_stats();
            let grid = eng.executor().chunk_grid();
            let cs = eng.executor().chunk_stats();
            self.verify_chunked(profile, grid, cs, true)?;
            let mut r = serde_json::Map::new();
            self.insert_chunk_metrics(&mut r, profile, grid, cs);
            r.insert(
                "decode_steps".into(),
                json!({"eager": s.eager, "direct": s.direct, "replay": s.replay}),
            );
            if profile == QwenProfile::Exact {
                let differ: Vec<usize> = (0..n)
                    .filter(|&q| !same_bits(&walked[q], cpu_rows[q]))
                    .collect();
                let pdiffer: Vec<u32> = prefills
                    .iter()
                    .filter(|(p, l)| !same_bits(l, cpu_rows[*p as usize]))
                    .map(|r| r.0)
                    .collect();
                r.insert("walked_positions_differing".into(), json!(differ.len()));
                r.insert("first_differing".into(), json!(differ.first()));
                r.insert("prefill_ends_differing".into(), json!(pdiffer));
                if !differ.is_empty() || !pdiffer.is_empty() {
                    fails.push(format!(
                        "the exact profile differs from the model crate's forward at {} \
                         positions walked and {} prefill ends",
                        differ.len(),
                        pdiffer.len()
                    ));
                }
                exact = walked;
            } else {
                let f: Vec<&[f32]> = walked.iter().map(Vec::as_slice).collect();
                let e: Vec<&[f32]> = exact.iter().map(Vec::as_slice).collect();
                r.insert("against_exact".into(), deviation(&f, &e));
                let k = n.saturating_sub(TAIL);
                r.insert("against_exact_tail".into(), deviation(&f[k..], &e[k..]));
                let pf: Vec<&[f32]> = prefills.iter().map(|p| p.1.as_slice()).collect();
                let pw: Vec<&[f32]> = prefills.iter().map(|p| f[p.0 as usize]).collect();
                r.insert("prefill_ends_against_walked".into(), deviation(&pf, &pw));
                let pe: Vec<&[f32]> = prefills.iter().map(|p| e[p.0 as usize]).collect();
                r.insert("prefill_ends_against_exact".into(), deviation(&pf, &pe));
            }
            report.insert(profile.name().into(), Value::Object(r));
        }
        drop(exact);

        let (r, f) = self.twin(&passage, health)?;
        report.insert("drafter".into(), r);
        fails.extend(f);
        Ok((Value::Object(report), fails))
    }

    /// The exact profile drafting three beside the reference executor through the engine:
    /// greedy and sampled requests, one decoding past the sparse threshold.
    fn twin(&self, passage: &[u32], health: &WeightSet) -> Res<Outcome> {
        let k = 3;
        let t = Instant::now();
        let cpu = Qwen4CpuExecutor::new(self.model.clone(), self.cpu_config(k));
        let cuda = self.executor(QwenProfile::Exact, k, true)?;
        if cpu.spec() != cuda.spec() {
            return Err("the executors give the engine different specs".into());
        }
        let mut eng = self.engine(
            Twin {
                cpu,
                cuda,
                steps: 0,
                logits: 0,
                drafts: 0,
            },
            k,
        )?;
        let sampled = SamplingParams::new(1.0, 20, 0.95, 0.0, 7).map_err(|e| e.0)?;
        let past = self.sparse_from.saturating_sub(8).min(passage.len());
        let reqs = vec![
            request(
                1,
                &ids(health, "capital.prompt")?,
                SamplingParams::greedy(),
                24,
            ),
            request(
                2,
                &passage[..200.min(passage.len())],
                SamplingParams::greedy(),
                32,
            ),
            request(3, &passage[..200.min(passage.len())], sampled, 32),
            request(4, &passage[..past], SamplingParams::greedy(), 24),
        ];
        let driven = drive(&mut eng, reqs);
        let tw = eng.executor();
        let r = json!({
            "steps": tw.steps, "logits_compared": tw.logits, "drafts_compared": tw.drafts,
            "seconds": t.elapsed().as_secs_f64(),
        });
        match driven {
            Ok(_) if tw.drafts > 0 => Ok((r, Vec::new())),
            Ok(_) => Ok((r, vec!["the drafter drafted nothing".into()])),
            Err(e) => Ok((r, vec![format!("the drafter: {e}")])),
        }
    }

    /// Each profile: next-token accuracy over the licence and the long passage (overall
    /// and from the sparse threshold on) at the floor, and "Paris" in the greedy reply.
    pub fn health(&self, health: &WeightSet) -> Res<Outcome> {
        let mut fails = Vec::new();
        let lic = ids(health, "license.tokens")?;
        let long = ids(health, "long.tokens")?;
        let reset = *ids(health, "long.reset")?.first().ok_or("long.reset")? as usize;
        let skip = [reset - 1, reset];
        let prompt = ids(health, "capital.prompt")?;
        let mut stops = ids(health, "capital.stop")?;
        stops.sort_unstable();
        let answer = ids(health, "capital.answer")?;
        let mut report = serde_json::Map::new();
        for profile in [QwenProfile::Exact, QwenProfile::Fast] {
            let ex = self.executor(profile, 0, false)?;
            let mut eng = self.engine(Tap::new(ex), 0)?;
            let (walked, _) = self.walk(&mut eng, &long, &[])?;
            let top1: Vec<u32> = walked.iter().map(|r| argmax(r)).collect();
            let lic_top1 = if long.starts_with(&lic) {
                top1[..lic.len()].to_vec()
            } else {
                let (w, _) = self.walk(&mut eng, &lic, &[])?;
                w.iter().map(|r| argmax(r)).collect()
            };
            let scores = [
                ("licence", accuracy(&lic_top1, &lic, 0, &[])),
                ("long", accuracy(&top1, &long, 0, &skip)),
                (
                    "long_sparse",
                    accuracy(&top1, &long, self.sparse_from, &skip),
                ),
            ];
            let mut req = request(1, &prompt, SamplingParams::greedy(), 16);
            req.stop_token_ids = stops.clone();
            let (out, _) = drive(&mut eng, vec![req])?;
            eng.executor().take();
            // The walks are generated positions and the question may be shorter than a
            // chunk, so health records the chunked rows without requiring any.
            let grid = eng.executor().chunk_grid();
            let cs = eng.executor().chunk_stats();
            self.verify_chunked(profile, grid, cs, false)?;
            let reply = out.get(&1).cloned().unwrap_or_default();
            let paris = !answer.is_empty() && reply.windows(answer.len()).any(|w| w == answer);
            let name = profile.name();
            for (what, acc) in scores {
                eprintln!(
                    "{name}: {what} next-token accuracy {acc:.4} (floor {})",
                    self.floor
                );
                if acc < self.floor {
                    fails.push(format!(
                        "{name}: {what} accuracy {acc:.4} under {}",
                        self.floor
                    ));
                }
            }
            eprintln!("{name}: reply {reply:?} (\"Paris\" is {answer:?})");
            if !paris {
                fails.push(format!(
                    "{name}: the reply {reply:?} does not contain \"Paris\""
                ));
            }
            let mut r: serde_json::Map<String, Value> = scores
                .iter()
                .map(|(w, a)| ((*w).to_string(), json!(a)))
                .collect();
            r.insert("reply".into(), json!(reply));
            r.insert("paris".into(), json!(paris));
            self.insert_chunk_metrics(&mut r, profile, grid, cs);
            report.insert(name.into(), Value::Object(r));
        }
        Ok((Value::Object(report), fails))
    }

    /// Fixed greedy requests with every returned target logit's raw bits saved for
    /// comparison across kernel builds. Both profiles and draft widths run through
    /// the selected decode path; the report records tokens separately from logits.
    #[allow(
        dead_code,
        reason = "The device example uses this phase; host suites use the other phases."
    )]
    pub fn fingerprint(&self, health: &WeightSet, out: &std::path::Path) -> Res<Outcome> {
        use std::io::Write;

        let prompt = ids(health, "capital.prompt")?;
        let long = ids(health, "long.tokens")?;
        let past = self.sparse_from.saturating_sub(8).clamp(1, long.len());
        let mut report = serde_json::Map::new();
        for profile in [QwenProfile::Fast, QwenProfile::Exact] {
            for k in [0, 3] {
                let ex = Tap::new(self.executor(profile, k, false)?);
                let mut eng = self.engine(ex, k)?;
                for (name, tokens, count, requests) in [
                    ("capital", prompt.as_slice(), 24, 1),
                    ("long", &long[..past], 24, 1),
                    ("batch", &long[..16], 2, 128),
                ] {
                    let (outputs, steps) = drive(
                        &mut eng,
                        (1..=requests)
                            .map(|id| request(id, tokens, SamplingParams::greedy(), count))
                            .collect(),
                    )?;
                    let rows = eng.executor().take();
                    let hybrid = if profile == QwenProfile::Fast && self.span_hybrid {
                        "_hybrid"
                    } else {
                        ""
                    };
                    let label = format!("{}{hybrid}_{k}_{name}", profile.name());
                    let mut file = std::io::BufWriter::new(
                        std::fs::File::create(out.join(format!("{label}.bits")))
                            .map_err(|e| e.to_string())?,
                    );
                    for (position, row) in &rows {
                        file.write_all(&position.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                        for value in row {
                            file.write_all(&value.to_bits().to_le_bytes())
                                .map_err(|e| e.to_string())?;
                        }
                    }
                    file.flush().map_err(|e| e.to_string())?;
                    report.insert(
                        label,
                        json!({"outputs": outputs, "steps": steps,
                        "logit_rows": rows.len(), "vocab": self.sampleable}),
                    );
                }
                let grid = eng.executor().chunk_grid();
                let cs = eng.executor().chunk_stats();
                self.verify_chunked(profile, grid, cs, true)?;
                report.insert(
                    format!("{}_{k}_chunked_rows", profile.name()),
                    json!(cs.chunked_rows),
                );
                let mut metrics = serde_json::Map::new();
                self.insert_chunk_metrics(&mut metrics, profile, grid, cs);
                report.insert(
                    format!("{}_{k}_exercise", profile.name()),
                    Value::Object(metrics),
                );
            }
        }
        Ok((Value::Object(report), Vec::new()))
    }

    /// Each profile, greedily at draft widths 0 to 3: the same tokens at every width.
    pub fn generate(&self, health: &WeightSet) -> Res<Outcome> {
        let mut fails = Vec::new();
        let prompt = ids(health, "capital.prompt")?;
        let long = ids(health, "long.tokens")?;
        let past = self.sparse_from.saturating_sub(40).clamp(1, long.len());
        let greedy = SamplingParams::greedy;
        let mut report = serde_json::Map::new();
        let mut by_profile: HashMap<&str, BTreeMap<u64, Vec<u32>>> = HashMap::new();
        for profile in [QwenProfile::Fast, QwenProfile::Exact] {
            let name = profile.name();
            let mut first: Option<BTreeMap<u64, Vec<u32>>> = None;
            for k in 0..=3u32 {
                let ex = ChunkCounter::new(self.executor(profile, k, false)?);
                let mut eng = self.engine(ex, k)?;
                let reqs = vec![
                    request(1, &prompt, greedy(), 48),
                    request(2, &long[..200.min(long.len())], greedy(), 96),
                    request(3, &long[..past], greedy(), 80),
                ];
                let t = Instant::now();
                let (out, steps) = drive(&mut eng, reqs)?;
                let s = eng.executor().inner.decode_stats();
                let grid = eng.executor().chunk_grid();
                let cs = eng.executor().stats;
                self.verify_chunked(profile, grid, cs, true)?;
                let tokens: usize = out.values().map(Vec::len).sum();
                let mut entry = serde_json::Map::new();
                entry.insert("steps".into(), json!(steps));
                entry.insert("tokens".into(), json!(tokens));
                entry.insert("seconds".into(), json!(t.elapsed().as_secs_f64()));
                entry.insert(
                    "decode_steps".into(),
                    json!({"eager": s.eager, "direct": s.direct, "replay": s.replay}),
                );
                self.insert_chunk_metrics(&mut entry, profile, grid, cs);
                entry.insert("outputs".into(), json!(out));
                report.insert(format!("{name}_k{k}"), Value::Object(entry));
                match &first {
                    Some(f) if f != &out => {
                        fails.push(format!(
                            "{name}: greedy tokens at draft width {k} differ from width 0"
                        ));
                    }
                    Some(_) => {}
                    None => first = Some(out),
                }
            }
            by_profile.insert(name, first.unwrap_or_default());
        }
        let agree = by_profile.get("fast") == by_profile.get("exact");
        report.insert("fast_equals_exact".into(), json!(agree));
        Ok((Value::Object(report), fails))
    }
}
