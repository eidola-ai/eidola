//! The released Qwen4 checkpoint served through the engine (dev-only): the throughput and
//! latency workloads a reference serving stack is measured on.
//!
//!     qwen4_serve_bench <kernel dir> <checkpoint dir> <out.jsonl> <B|C|L|X|XH|XS|XB>
//!         [--executor cuda|cpu] [--concurrency 1,8,32,64] [--draft K]
//!         [--profile fast|exact] [--graphs on|off] [--path eager|direct|replay]
//!         [--kv-gb G] [--prompts prompts.json] [--prefill-chunk N] [--step-tokens N]
//!         [--max-model-len N] [--kv-blocks N] [--state-buffers N] [--host-blocks N]
//!         [--host-state-buffers N] [--layers N] [--output-spread S] [--overlap on|off]
//!         [--seats N] [--idle-clock on|off] [--pinned-tables on|off]
//!         [--hybrid on|off] [--dn-overlap on|off]
//!
//! The workloads are `scripts/qwen4_workloads.json`:
//!
//! - **B**: unique prompts of 1,024 tokens, 256 output tokens, greedy, `max(4, 2c)`
//!   requests at concurrency `c`.
//! - **C**: conversations of 7 turns, `max(2, c)` at concurrency `c` (one turn of each in
//!   flight at a time): turn 1 is 1,760 tokens; each later turn is the previous prompt,
//!   its 256 generated tokens and new tokens to 1,760 more. The mean prompt is 7,040
//!   tokens, 27.5 a generated token, and three quarters of all input is a previous
//!   turn's prompt (the prefix cache's to hit, with the output after it). Sampled at temperature 1,
//!   top-p 0.95, top-k 20, a seed per turn.
//! - **L**: long contexts: unique prompts of four lengths (3,700 to 30,900 tokens) and ten
//!   output lengths (25 to 16,384 tokens, one for each tenth of the outputs), the length
//!   mix of a long-context quality set (prompts of 4k to 32k, thinking at effort high) as
//!   the node served it. Request `i` takes the `i mod 4`-th prompt length and the
//!   `(i div 4) mod 10`-th output length; `max(40, 6c)` requests at concurrency `c`,
//!   sampled as C. Its prompts are seeded ids, so drafts are accepted at another rate than
//!   over the set's text.
//! - **X**: the longest context, alone: one prompt of 1,048,000 tokens, 64 output tokens,
//!   greedy (the time to a fresh long prompt's first token). **XH**: X at 524,288.
//! - **XS**: one prompt of 1,048,000 tokens among 63 of 2,048, 256 output tokens each,
//!   greedy, at concurrency 64: the step cost of a batch that shares a long prompt.
//! - **XB**: XS without its long prompt (64 prompts of 2,048): its steps' cost alone.
//!
//! Every request of a workload generates its whole output, so the requests of a run start
//! and end together, turn by turn. `--output-spread S` gives each request instead an
//! output of `out - S` to `out + S` tokens (uniform, fixed by its seed; the mean is
//! unchanged), so they start and end apart, as served traffic does.
//!
//! `--executor` picks what serves: `cuda` (the default) is the CUDA executor on GPU 0 in
//! `--profile`, its uniform decode steps replayed from graphs (`--graphs on`, the
//! default), run eagerly (`off`), or by `--path` (`direct`: the graphs' launches without
//! the graphs); its KV pool takes `--kv-gb` (by default 60) GB, or `--kv-blocks` blocks of
//! 16 positions, and its state pool `--state-buffers` buffers (by default a seat's one
//! more, two in conversations, and 8); a deployment's sizing is its blocks and state
//! buffers as the node derives them from its KV budget. `--host-blocks` and
//! `--host-state-buffers` give it a host tier of that many KV blocks and state buffers
//! (by default none), as the node derives them from its host budget: the core then
//! demotes idle blocks and snapshots there under pressure rather than dropping them, and
//! promotes them back on a hit. `cpu` is the reference
//! executor on this machine's CPU, which runs the bench's whole flow on a small
//! checkpoint (the model crate's `tests/fixtures/qwen4_tiny/`) without a GPU, its KV pool
//! every seat's longest sequence (twice in conversations) unless `--kv-blocks`.
//! `--overlap off` has the CUDA executor build every table of an eager step before its
//! first launch, rather than launch each pass as its table is built (`on`, the default).
//! `--hybrid on` (the default for `--executor cuda --profile fast`, matching the B200
//! deployment) runs the CUDA executor's chunked prompt spans: every prompt position
//! outside a turn's generated spans on the chunked DeltaNet forward, on the 64-position
//! grid; `--dn-overlap on` (the default with `--hybrid on`) runs the serial recurrence on
//! a side stream beside it (`off` keeps it inline). Pass `--hybrid off` for the serial
//! control. Conflicting flags (`--hybrid off --dn-overlap on`, `--hybrid on` with `--executor
//! cpu`, `--profile exact`, or a prefill chunk / step under 64, or conflicting `--graphs`
//! and `--path`) and unknown/duplicate options are refused rather than silently falling
//! back. A later turn of a conversation marks the earlier turns' generated tokens as such,
//! whatever `--hybrid`.
//! `--pinned-tables off` copies each table to the device from pageable memory as it is
//! built, rather than through the table ring's page-locked mirror (`on`, the default).
//! `--idle-clock on` times the device's waits on the host (the executor's idle clock):
//! each line's `device_idle` is the device's idle time by the host stage it waited on
//! (and `between`, the engine's time between steps) and `device_idle_ms` their sum.
//! `--seats N` (by default the highest concurrency, and at least 2; the B200 deployment's
//! is 128) is the sequences a step may hold, as a node's `MAX_SEQS`: at a concurrency
//! above it the requests past the seats wait in the engine's queue. Profile, graphs, path,
//! hybrid, dn_overlap, overlap, block size, prompt source, actual chunked exercise and
//! seats are recorded in each line, with what the run completed: the workload's
//! `expected_requests` and `expected_output_tokens`, the `complete_requests` that ran to
//! their `max_tokens`, `finish_reasons` by name, and `workload_complete` (a request cut
//! short, say by an exhausted KV pool, still counts toward `requests` and the output hash).
//!
//! The scheduler takes steps of `--step-tokens` tokens (by default 2,048, the
//! deployment's) and prefill chunks of `--prefill-chunk` positions (by default 512, the
//! deployment's). The executor is configured for sequences of `--max-model-len` positions
//! (by default the workload's longest to a power of two; the B200 deployment's is
//! 1,048,576), which sizes the tables a step builds. Prompts come from `--prompts`
//! (`{"b": [[ids]], "conversations": [{"first": [ids], "later": [[ids]]}]}`, text tokenised
//! as the reference's runs were: acceptance of drafts depends on the text, recorded as
//! `prompt_source: "prompts_file"`, `smoke_random: false` with `prompts_sha256`), else
//! seeded random ids below the model's vocabulary (explicitly recorded as
//! `prompt_source: "random_ids"`, `smoke_random: true`). `--layers N` keeps only the
//! checkpoint's first `N` layers (the model crate's truncation): the step's cost a layer
//! of each kind, from runs at counts that differ by one layer of that kind (the fourth is
//! the first attention layer), its tokens meaningless. One executor and engine serve every
//! concurrency in turn. Each run is one JSON line: output and input tokens per second, the
//! time to the first token, the decode rate per stream, the time between a stream's
//! deliveries of tokens (`itl_median_ms`, `itl_p99_ms`, `itl_max_ms`), the drafted tokens
//! per step, the drafts proposed and accepted at each depth and the share accepted, the
//! steps each path ran, the observed chunk grid and chunked/mixed-step exercise counts
//! (`chunk_grid`, `chunked_steps`, `chunked_rows`, `chunked_tokens`, `hybrid_mixed_steps`,
//! `dn_overlap_eligible_steps`), and the CUDA executor's graph captures and steps that fit a rung
//! but ran eagerly. The CUDA executor's lines also carry the host's CPU model and cores
//! (`host_cpu`), the engine's step wall summed (`step_wall_ms`), and the executor's host
//! time in each stage of its steps during the run, by the steps' target rows (`host_times`:
//! per bucket and stage the steps, the sum and the 50th, 90th and 99th percentiles and the
//! most, in microseconds; `HostTimes`).

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eidola_engine::engine::{
    CacheScope, DRAFT_DEPTHS, Engine, FinishReason, Request, SchedulerConfig,
};
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::{BootKey, CacheKey, SaltDeriver};
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cpu::qwen4::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::memory::{IDLE_KINDS, IdleTimes};
use eidola_engine_cuda::mimo::graph::CudaGraphs;
use eidola_engine_cuda::profile::QwenProfile;
use eidola_engine_cuda::qwen4::cutlass::BF16_SPLITS;
use eidola_engine_cuda::qwen4::executor::{
    DecodePath, Qwen4CudaExecutor, Qwen4CudaExecutorConfig, StateStrategy, chunked_widths,
};
use eidola_engine_cuda::qwen4::gdn_chunk::CHUNK;
use eidola_engine_cuda::qwen4::host_times::{HostTimes, idle_kind_name};
use eidola_engine_cuda::rungs::DecodeStats;
use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{Qwen4Config, Qwen4Model, Qwen4Weights, config_of};
use serde_json::json;

/// The yardstick workloads.
const WORKLOADS: &str = include_str!("../scripts/qwen4_workloads.json");

/// One workload of the file.
#[derive(Debug)]
struct Workload {
    /// A unique prompt's tokens (B), or a turn's tokens past the last (C); the first of
    /// `prompts`.
    prompt: usize,
    /// The output's tokens; the first of `outs`.
    out: u32,
    /// The prompt lengths requests take in turn (one but in L).
    prompts: Vec<usize>,
    /// The output lengths requests take in turn, each over every prompt length (one but
    /// in L).
    outs: Vec<u32>,
    turns: usize,
    concurrency: Vec<usize>,
    per_concurrent: usize,
    at_least: usize,
    temperature: f32,
    top_p: f32,
    top_k: u32,
}

impl Workload {
    /// Conversations (or requests) at concurrency `c`.
    fn runs_at(&self, c: usize) -> usize {
        (self.per_concurrent * c).max(self.at_least)
    }

    /// Request (or conversation) `i`'s prompt length: a unique prompt's, or a turn's past
    /// the last.
    fn prompt_of(&self, i: usize) -> usize {
        self.prompts[i % self.prompts.len()]
    }

    /// Request (or conversation) `i`'s output length before any spread.
    fn out_of(&self, i: usize) -> u32 {
        self.outs[(i / self.prompts.len()) % self.outs.len()]
    }

    /// The shortest output a request takes, which a spread must stay below.
    fn shortest_out(&self) -> u32 {
        self.outs.iter().copied().min().unwrap_or(self.out)
    }

    /// The longest sequence a turn reaches: the last turn's prompt and its output, each
    /// turn's output at most `spread` longer than the workload's.
    fn longest(&self, spread: u32) -> usize {
        let prompt = self.prompts.iter().copied().max().unwrap_or(self.prompt);
        let out = self.outs.iter().copied().max().unwrap_or(self.out);
        prompt * self.turns + out as usize + self.turns * spread as usize
    }
}

/// A request's output length: `out` with no spread, else `out - spread ..= out + spread`
/// by its `seed`.
fn output_of(out: u32, spread: u32, seed: u64) -> u32 {
    if spread == 0 {
        return out;
    }
    let mixed = seed.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    #[allow(clippy::cast_possible_truncation)]
    let offset = (mixed % (2 * u64::from(spread) + 1)) as u32;
    out - spread + offset
}

/// The sampling seed of conversation `conv`'s turn `turn` at concurrency `c`, which also
/// fixes its spread output length.
fn seed_of(c: usize, conv: usize, turn: usize) -> u64 {
    7919 * c as u64 + 31 * conv as u64 + turn as u64
}

/// The requests a run at concurrency `c` must complete and the output tokens they must
/// generate, from the workload alone (no EOS or stop tokens are set, so every request
/// runs to its `max_tokens`).
fn expected_run(wl: &Workload, c: usize, spread: u32) -> (usize, u64) {
    let n = wl.runs_at(c);
    let output = (0..n)
        .flat_map(|conv| (0..wl.turns).map(move |turn| (conv, turn)))
        .map(|(conv, turn)| u64::from(output_of(wl.out_of(conv), spread, seed_of(c, conv, turn))))
        .sum();
    (n * wl.turns, output)
}

fn finish_name(f: FinishReason) -> &'static str {
    match f {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::KvExhausted => "kv_exhausted",
        FinishReason::Cancelled => "cancelled",
        FinishReason::CachedPrefixMissing => "cached_prefix_missing",
    }
}

/// Whether a run generated its whole workload: every expected request finished by length
/// with all its `max_tokens`. `finished` holds each finished request's reason, tokens
/// generated, and `max_tokens`.
fn completion(
    expected_requests: usize,
    expected_output_tokens: u64,
    finished: &[(FinishReason, usize, u32)],
) -> serde_json::Value {
    let mut reasons = std::collections::BTreeMap::<&str, usize>::new();
    for &(f, ..) in finished {
        *reasons.entry(finish_name(f)).or_default() += 1;
    }
    let complete = finished
        .iter()
        .filter(|&&(f, got, max)| f == FinishReason::Length && got == max as usize)
        .count();
    let output: u64 = finished.iter().map(|&(_, got, _)| got as u64).sum();
    json!({
        "expected_requests": expected_requests,
        "expected_output_tokens": expected_output_tokens,
        "complete_requests": complete,
        "finish_reasons": reasons,
        "workload_complete": complete == expected_requests
            && finished.len() == expected_requests
            && output == expected_output_tokens,
    })
}

fn load_workload(name: &str) -> Result<Workload, String> {
    let w: serde_json::Value = serde_json::from_str(WORKLOADS).map_err(|e| e.to_string())?;
    let w = &w[name];
    if w.is_null() {
        return Err(format!("qwen4_workloads.json: no workload {name}"));
    }
    let count = |k: &str| -> Result<usize, String> {
        w[k].as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("qwen4_workloads.json: {name}.{k} is a count"))
    };
    // Sampling parameters, which f32 holds as the file writes them.
    #[allow(clippy::cast_possible_truncation)]
    let real = |k: &str, default: f64| -> f32 { w[k].as_f64().unwrap_or(default) as f32 };
    let conversation = w.get("turns").is_some();
    let concurrency = w["concurrency"]
        .as_array()
        .ok_or("qwen4_workloads.json: no concurrency")?
        .iter()
        .map(|c| {
            c.as_u64()
                .and_then(|c| usize::try_from(c).ok())
                .ok_or("qwen4_workloads.json: a concurrency")
        })
        .collect::<Result<Vec<_>, _>>()?;
    // A count, or a list of counts that requests take in turn.
    let counts = |k: &str| -> Result<Vec<usize>, String> {
        let one = |v: &serde_json::Value| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("qwen4_workloads.json: {name}.{k}: counts above 0"))
        };
        match w[k].as_array() {
            Some(list) if !list.is_empty() => list.iter().map(one).collect(),
            Some(_) => Err(format!("qwen4_workloads.json: {name}.{k} is empty")),
            None => one(&w[k]).map(|n| vec![n]),
        }
    };
    let prompts = counts(if conversation {
        "turn_tokens"
    } else {
        "prompt_tokens"
    })?;
    let outs = counts("output_tokens")?
        .into_iter()
        .map(|n| u32::try_from(n).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if conversation && (prompts.len() > 1 || outs.len() > 1) {
        return Err(format!(
            "qwen4_workloads.json: {name}: a conversation takes one turn and output length"
        ));
    }
    let wl = Workload {
        prompt: prompts[0],
        out: outs[0],
        prompts,
        outs,
        turns: if conversation { count("turns")? } else { 1 },
        concurrency,
        per_concurrent: count(if conversation {
            "conversations_per_concurrent"
        } else {
            "requests_per_concurrent"
        })?,
        at_least: count(if conversation {
            "conversations_at_least"
        } else {
            "requests_at_least"
        })?,
        temperature: real("temperature", 0.0),
        top_p: real("top_p", 1.0),
        top_k: w["top_k"]
            .as_u64()
            .and_then(|k| u32::try_from(k).ok())
            .unwrap_or(0),
    };
    if wl.turns == 0 || (wl.turns > 1 && wl.prompt <= wl.out as usize) {
        return Err(format!(
            "qwen4_workloads.json: {name}: a conversation's turns must each add more than a reply"
        ));
    }
    Ok(wl)
}

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

struct Lcg(u64);

impl Lcg {
    /// `n` ids below `vocab`.
    fn ids(&mut self, n: usize, vocab: u32) -> Vec<u32> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                u32::try_from((self.0 >> 33) % u64::from(vocab)).unwrap_or(0)
            })
            .collect()
    }
}

/// A turn waiting to be submitted: its conversation, its turn index, its prompt and the
/// earlier turns' generated spans in it.
struct Pending {
    conv: usize,
    turn: usize,
    prompt: Vec<u32>,
    spans: Vec<std::ops::Range<u32>>,
}

struct Live {
    conv: usize,
    turn: usize,
    prompt: Vec<u32>,
    spans: Vec<std::ops::Range<u32>>,
    submitted: f64,
    max_tokens: u32,
    finish: Option<FinishReason>,
    first: Option<f64>,
    last: f64,
    tokens: Vec<u32>,
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let i = ((q * v.len() as f64) as usize).min(v.len() - 1);
    v[i]
}

/// Actual fast-path exercise observed across steps submitted to an executor.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct ExerciseStats {
    chunked_steps: u64,
    chunked_rows: u64,
    chunked_tokens: u64,
    hybrid_mixed_steps: u64,
}

/// Thin executor wrapper that forwards `chunk_grid` and counts chunked prompt rows and
/// mixed (chunked + serial) steps without altering execution.
struct ObservedExecutor<E> {
    inner: E,
    exercise: ExerciseStats,
}

impl<E> ObservedExecutor<E> {
    fn new(inner: E) -> Self {
        ObservedExecutor {
            inner,
            exercise: ExerciseStats::default(),
        }
    }
}

impl<E: Executor> Executor for ObservedExecutor<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn chunk_grid(&self) -> Option<u32> {
        self.inner.chunk_grid()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        if !step.seqs.is_empty() {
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
                self.exercise.chunked_steps += 1;
                self.exercise.chunked_rows += rows;
                self.exercise.chunked_tokens += tokens;
                if has_serial {
                    self.exercise.hybrid_mixed_steps += 1;
                }
            }
        }
        self.inner.execute(step)
    }
}

/// What every run of the bench shares, whichever executor serves.
struct Bench {
    workload: String,
    wl: Workload,
    conc: Vec<usize>,
    draft: u32,
    profile: QwenProfile,
    graphs: CudaGraphs,
    path: DecodePath,
    block_size: u32,
    prefill_chunk: u32,
    step_tokens: u32,
    max_model_len: u32,
    hybrid: bool,
    dn_overlap: bool,
    executor: String,
    prompts: Option<serde_json::Value>,
    prompts_sha256: Option<String>,
    vocab: u32,
    out: PathBuf,
    layers: Option<usize>,
    output_spread: u32,
    seats: u32,
}

fn ids_of(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap_or_else(|| fail("prompts: arrays of ids"))
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .unwrap_or_else(|| fail("prompts: a token id"))
        })
        .collect()
}

/// Serves every concurrency of the bench on `ex`, `stats` reading its steps per path and
/// `extra` what else each line records of it.
fn serve<E: Executor>(
    b: &Bench,
    ex: E,
    stats: impl Fn(&E) -> DecodeStats,
    extra: impl Fn(&E) -> serde_json::Value,
) {
    let seats = b.seats;
    let mut eng = Engine::new(
        ObservedExecutor::new(ex),
        SchedulerConfig {
            max_batched_tokens: b.step_tokens,
            max_seqs: seats,
            max_prefill_chunk: b.prefill_chunk,
            eos_token_ids: Vec::new(),
            speculative: b.draft > 0,
            cache: CachePolicy::default(),
            sweep_interval_ms: 1000,
        },
    )
    .unwrap_or_else(|e| fail(format!("{e:?}")));
    let deriver = SaltDeriver::with_boot_key(BootKey::from_bytes([7; 32]));
    let wl = &b.wl;
    let conversation = wl.turns > 1;

    let mut rng = Lcg(12_345);
    let mut b_cursor = 0usize;
    let mut c_cursor = 0usize;
    let mut lines = Vec::new();
    let mut now = 0u64;
    let mut next_id = 0u64;
    for &c in &b.conc {
        // The run's turns: B's requests are one-turn conversations.
        let n = wl.runs_at(c);
        let mut later: Vec<Vec<Vec<u32>>> = Vec::with_capacity(n);
        let mut queue: VecDeque<Pending> = VecDeque::new();
        for conv in 0..n {
            let (first, rest) = match (&b.prompts, conversation) {
                (Some(p), false) => {
                    let one = p["b"]
                        .get(b_cursor)
                        .unwrap_or_else(|| fail("prompts: too few B prompts"));
                    b_cursor += 1;
                    (ids_of(one), Vec::new())
                }
                (Some(p), true) => {
                    let cv = p["conversations"]
                        .get(c_cursor)
                        .unwrap_or_else(|| fail("prompts: too few conversations"));
                    c_cursor += 1;
                    let rest = cv["later"]
                        .as_array()
                        .unwrap_or_else(|| fail("prompts: later turns"))
                        .iter()
                        .map(ids_of)
                        .collect();
                    (ids_of(&cv["first"]), rest)
                }
                (None, false) => (rng.ids(wl.prompt_of(conv), b.vocab), Vec::new()),
                (None, true) => (
                    rng.ids(wl.prompt, b.vocab),
                    (1..wl.turns)
                        .map(|_| rng.ids(wl.prompt - wl.out as usize, b.vocab))
                        .collect(),
                ),
            };
            later.push(rest);
            queue.push_back(Pending {
                conv,
                turn: 0,
                prompt: first,
                spans: Vec::new(),
            });
        }
        let stats0 = stats(&eng.executor().inner);
        let ex0 = eng.executor().exercise;
        let (core0, tier0, stripped0) = (
            eng.stats(),
            eng.kv().tier_stats(),
            eng.kv().stripped_states(),
        );
        let t0 = Instant::now();
        let mut live: HashMap<u64, Live> = HashMap::new();
        let mut done: Vec<Live> = Vec::new();
        let (mut steps, mut step_s, mut produced_steps) = (0u64, Vec::new(), 0u64);
        // Seconds between a stream's successive deliveries of tokens.
        let mut gaps: Vec<f64> = Vec::new();
        while !queue.is_empty() || !live.is_empty() {
            while live.len() < c
                && let Some(p) = queue.pop_front()
            {
                let id = next_id;
                next_id += 1;
                let seed = seed_of(c, p.conv, p.turn);
                let sampling = SamplingParams::new(wl.temperature, wl.top_k, wl.top_p, 0.0, seed)
                    .unwrap_or_else(|e| fail(e.0));
                let max_tokens = output_of(wl.out_of(p.conv), b.output_spread, seed);
                let mut kb = [1u8; 32];
                kb[..8].copy_from_slice(&(p.conv as u64 + 1000 * c as u64).to_le_bytes());
                let key = deriver.lineage(&CacheKey::from_bytes(kb));
                eng.submit(Request {
                    id,
                    prompt: p.prompt.clone(),
                    sampling,
                    max_tokens,
                    required_cached_tokens: 0,
                    generated_spans: p.spans.clone(),
                    stop_token_ids: Vec::new(),
                    cache: CacheScope::Keyed(key),
                })
                .unwrap_or_else(|e| fail(format!("{e:?}")));
                live.insert(
                    id,
                    Live {
                        conv: p.conv,
                        turn: p.turn,
                        prompt: p.prompt,
                        spans: p.spans,
                        submitted: t0.elapsed().as_secs_f64(),
                        max_tokens,
                        finish: None,
                        first: None,
                        last: 0.0,
                        tokens: Vec::new(),
                    },
                );
            }
            let ts = Instant::now();
            let events = eng.step(now).unwrap_or_else(|e| fail(e.0));
            now += 1;
            steps += 1;
            step_s.push(ts.elapsed().as_secs_f64());
            let at = t0.elapsed().as_secs_f64();
            let mut any = false;
            for e in events {
                let l = live
                    .get_mut(&e.id)
                    .unwrap_or_else(|| fail("an unknown request"));
                if !e.tokens.is_empty() {
                    any = true;
                    if l.first.is_some() {
                        gaps.push(at - l.last);
                    }
                    l.first.get_or_insert(at);
                    l.last = at;
                    l.tokens.extend(&e.tokens);
                }
                if let Some(finish) = e.finish {
                    let mut l = live.remove(&e.id).unwrap_or_else(|| fail("a request"));
                    l.finish = Some(finish);
                    if l.turn + 1 < wl.turns {
                        let mut prompt = l.prompt.clone();
                        prompt.extend(&l.tokens);
                        let mut spans = l.spans.clone();
                        let at = |n: usize| u32::try_from(n).unwrap_or_else(|_| fail("a position"));
                        spans.push(at(l.prompt.len())..at(prompt.len()));
                        prompt.extend(&later[l.conv][l.turn]);
                        queue.push_back(Pending {
                            conv: l.conv,
                            turn: l.turn + 1,
                            prompt,
                            spans,
                        });
                    }
                    done.push(l);
                }
            }
            produced_steps += u64::from(any);
        }
        let wall = t0.elapsed().as_secs_f64();
        let st = stats(&eng.executor().inner);
        let ex1 = eng.executor().exercise;
        let chunked_steps = ex1.chunked_steps - ex0.chunked_steps;
        let chunked_rows = ex1.chunked_rows - ex0.chunked_rows;
        let chunked_tokens = ex1.chunked_tokens - ex0.chunked_tokens;
        let hybrid_mixed_steps = ex1.hybrid_mixed_steps - ex0.hybrid_mixed_steps;
        // Counts submitted mixed steps with overlap enabled. Only a device trace
        // can show whether the two streams actually overlapped.
        let dn_overlap_eligible_steps = if b.dn_overlap { hybrid_mixed_steps } else { 0 };
        let chunk_grid = eng.executor().chunk_grid();
        // Hash complete streams in conversation/turn order outside the timed region.
        let mut ordered: Vec<&Live> = done.iter().collect();
        ordered.sort_unstable_by_key(|l| (l.conv, l.turn));
        let mut token_bytes = Vec::new();
        for l in ordered {
            for n in [l.conv, l.turn, l.tokens.len()] {
                token_bytes
                    .extend_from_slice(&u64::try_from(n).unwrap_or_else(|e| fail(e)).to_le_bytes());
            }
            for token in &l.tokens {
                token_bytes.extend_from_slice(&token.to_le_bytes());
            }
        }
        let output_tokens_sha256 = eidola_engine_kernels::sha256_hex(&token_bytes);
        let output: usize = done.iter().map(|l| l.tokens.len()).sum();
        // Fail-closed evidence that the run generated its whole workload: a request cut
        // short (KV exhausted, say) still lands in `done`, its partial stream hashed.
        let (expected_requests, expected_output_tokens) = expected_run(wl, c, b.output_spread);
        let finished: Vec<(FinishReason, usize, u32)> = done
            .iter()
            .map(|l| {
                let f = l
                    .finish
                    .unwrap_or_else(|| fail("a finished request without its reason"));
                (f, l.tokens.len(), l.max_tokens)
            })
            .collect();
        let completion = completion(expected_requests, expected_output_tokens, &finished);
        if completion["workload_complete"] != json!(true) {
            eprintln!("INCOMPLETE WORKLOAD at concurrency {c}: {completion}");
        }
        let input: usize = done.iter().map(|l| l.prompt.len()).sum();
        let mut ttft: Vec<f64> = done
            .iter()
            .map(|l| l.first.unwrap_or(wall) - l.submitted)
            .collect();
        let mut decode: Vec<f64> = done
            .iter()
            .filter_map(|l| {
                let f = l.first?;
                (l.last > f).then(|| (l.tokens.len() - 1) as f64 / (l.last - f))
            })
            .collect();
        let mut line = json!({
            "workload": b.workload, "executor": b.executor, "profile": b.profile.name(),
            "graphs": b.graphs.as_str(), "block_size": b.block_size,
            "prefill_chunk": b.prefill_chunk, "step_tokens": b.step_tokens,
            "max_model_len": b.max_model_len, "layers": b.layers,
            "draft": b.draft, "concurrency": c, "requests": done.len(),
            "output_spread": b.output_spread, "seats": b.seats,
            "wall_seconds": wall, "output_tokens": output, "input_tokens": input,
            "output_tokens_sha256": output_tokens_sha256,
            "output_tokens_per_second": output as f64 / wall,
            "input_tokens_per_second": input as f64 / wall,
            "ttft_median": pct(&mut ttft, 0.5), "ttft_p90": pct(&mut ttft, 0.9),
            "decode_median": pct(&mut decode, 0.5), "decode_p10": pct(&mut decode, 0.1),
            "ms_per_token_c1": if c == 1 { 1000.0 / pct(&mut decode, 0.5).max(1e-9) } else { 0.0 },
            "itl_median_ms": 1000.0 * pct(&mut gaps, 0.5),
            "itl_p99_ms": 1000.0 * pct(&mut gaps, 0.99),
            "itl_max_ms": 1000.0 * pct(&mut gaps, 1.0),
            "steps": steps, "step_wall_ms": 1000.0 * step_s.iter().sum::<f64>(),
            "median_step_ms": 1000.0 * pct(&mut step_s, 0.5),
            "tokens_per_producing_step": output as f64 / produced_steps.max(1) as f64,
            "eager_steps": st.eager - stats0.eager,
            "direct_steps": st.direct - stats0.direct,
            "replayed_steps": st.replay - stats0.replay,
            "path": format!("{:?}", b.path),
        });
        let exercise = json!({
            "hybrid": if b.hybrid { "on" } else { "off" },
            "dn_overlap": if b.dn_overlap { "on" } else { "off" },
            "chunk_grid": chunk_grid,
            "chunked_steps": chunked_steps,
            "chunked_rows": chunked_rows,
            "chunked_tokens": chunked_tokens,
            "hybrid_mixed_steps": hybrid_mixed_steps,
            "dn_overlap_eligible_steps": dn_overlap_eligible_steps,
            "prompt_source": if b.prompts.is_some() { "prompts_file" } else { "random_ids" },
            "smoke_random": b.prompts.is_none(),
            "prompts_sha256": b.prompts_sha256,
        });
        if let (Some(l), serde_json::Value::Object(x)) = (line.as_object_mut(), exercise) {
            l.extend(x);
        }
        if let (Some(l), serde_json::Value::Object(x)) = (line.as_object_mut(), completion) {
            l.extend(x);
        }
        // What pressure on the pools cost the run: preemptions and the positions they
        // recomputed, the prefix cache's hits, and the host tier's moves.
        let (core, tier) = (eng.stats(), eng.kv().tier_stats());
        let pressure = json!({
            "preemptions": core.preemptions - core0.preemptions,
            "prefill_tokens": core.prefill_tokens - core0.prefill_tokens,
            "prefix_hit_tokens": core.prefix_hit_tokens - core0.prefix_hit_tokens,
            "prefix_miss_tokens": core.prefix_miss_tokens - core0.prefix_miss_tokens,
            "stripped_states": eng.kv().stripped_states() - stripped0,
            "demoted_blocks": tier.demoted_blocks - tier0.demoted_blocks,
            "promoted_blocks": tier.promoted_blocks - tier0.promoted_blocks,
            "host_drops": tier.host_drops - tier0.host_drops,
            "device_drops": tier.device_drops - tier0.device_drops,
        });
        if let (Some(l), serde_json::Value::Object(x)) = (line.as_object_mut(), pressure) {
            l.extend(x);
        }
        // The drafts by depth from 1: proposed, accepted, and the share accepted.
        let depths = (b.draft as usize).min(DRAFT_DEPTHS);
        let by = |now: &[u64], then: &[u64]| -> Vec<u64> {
            now[..depths].iter().zip(then).map(|(n, t)| n - t).collect()
        };
        let drafted = by(&core.drafted_by_depth, &core0.drafted_by_depth);
        let accepted = by(&core.accepted_by_depth, &core0.accepted_by_depth);
        #[allow(clippy::cast_precision_loss)]
        let share: Vec<f64> = drafted
            .iter()
            .zip(&accepted)
            .map(|(&d, &a)| if d == 0 { 0.0 } else { a as f64 / d as f64 })
            .collect();
        if let Some(l) = line.as_object_mut() {
            l.insert("drafted_by_depth".into(), json!(drafted));
            l.insert("accepted_by_depth".into(), json!(accepted));
            l.insert("acceptance_by_depth".into(), json!(share));
        }
        if let (Some(l), serde_json::Value::Object(x)) =
            (line.as_object_mut(), extra(&eng.executor().inner))
        {
            l.extend(x);
        }
        println!("{line}");
        lines.push(line.to_string());
        std::fs::write(&b.out, lines.join("\n") + "\n").unwrap_or_else(|e| fail(e));
    }
    eng.flush().unwrap_or_else(|e| fail(e.0));
}

/// The host's CPU model (Linux's `/proc/cpuinfo`, else unknown) and the threads this
/// process may run on.
fn host_cpu() -> serde_json::Value {
    let model = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, m)| m.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let cores = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    json!({ "model": model, "cores": cores })
}

/// A run's step timers as JSON: one entry per row bucket and stage.
fn host_times_json(t: &HostTimes) -> serde_json::Value {
    let round = |x: f64| (x * 100.0).round() / 100.0;
    t.summary()
        .iter()
        .map(|s| {
            json!({
                "rows": [s.rows.0, s.rows.1], "stage": s.stage, "steps": s.steps,
                "sum_us": round(s.sum_us), "p50_us": round(s.p50_us),
                "p90_us": round(s.p90_us), "p99_us": round(s.p99_us),
                "max_us": round(s.max_us),
            })
        })
        .collect()
}

const KNOWN_OPTIONS: &[&str] = &[
    "executor",
    "concurrency",
    "draft",
    "profile",
    "graphs",
    "path",
    "kv-gb",
    "prompts",
    "prefill-chunk",
    "step-tokens",
    "max-model-len",
    "kv-blocks",
    "state-buffers",
    "host-blocks",
    "host-state-buffers",
    "layers",
    "output-spread",
    "overlap",
    "seats",
    "idle-clock",
    "pinned-tables",
    "hybrid",
    "dn-overlap",
];

fn parse_on_off(name: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("{name}: on or off")),
    }
}

fn parse_options(args: &[String]) -> Result<HashMap<String, String>, String> {
    let mut opt = HashMap::new();
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let Some(name) = k.strip_prefix("--") else {
            return Err(format!("unexpected argument {k} (expected --option value)"));
        };
        if !KNOWN_OPTIONS.contains(&name) {
            return Err(format!("unknown option --{name}"));
        }
        let v = it.next().ok_or_else(|| format!("{k} needs a value"))?;
        if opt.insert(name.to_string(), v.clone()).is_some() {
            return Err(format!("duplicate option --{name}"));
        }
    }
    Ok(opt)
}

#[derive(Debug, PartialEq)]
struct RunConfig {
    executor: String,
    conc: Vec<usize>,
    draft: u32,
    profile: QwenProfile,
    graphs: CudaGraphs,
    path: DecodePath,
    overlap: bool,
    hybrid: bool,
    dn_overlap: bool,
    pinned_tables: bool,
    idle_clock: bool,
    block_size: u32,
    prefill_chunk: u32,
    step_tokens: u32,
    kv_gb: f64,
    layers: Option<usize>,
    seats: u32,
    output_spread: u32,
    max_model_len: u32,
    state_buffers: u32,
    kv_blocks: Option<u32>,
    host_blocks: u32,
    host_state_buffers: u32,
    prompts_path: Option<String>,
}

fn resolve_run_config(wl: &Workload, opt: &HashMap<String, String>) -> Result<RunConfig, String> {
    let conc: Vec<usize> = match opt.get("concurrency") {
        None => wl.concurrency.clone(),
        Some(l) => l
            .split(',')
            .map(|c| c.parse::<usize>().map_err(|_| "concurrency".to_string()))
            .collect::<Result<Vec<_>, _>>()?,
    };
    if conc.is_empty() || conc.contains(&0) {
        return Err("concurrency: positive integers".into());
    }
    let draft: u32 = opt
        .get("draft")
        .map_or(Ok(0), |s| s.parse().map_err(|_| "draft".to_string()))?;
    let profile = QwenProfile::parse(opt.get("profile").map_or("fast", String::as_str))
        .ok_or_else(|| "profile: fast or exact".to_string())?;
    let graphs_opt = opt
        .get("graphs")
        .map(|s| CudaGraphs::parse(s))
        .transpose()?;
    let path_opt = match opt.get("path").map(String::as_str) {
        None => None,
        Some("eager") => Some(DecodePath::Eager),
        Some("direct") => Some(DecodePath::Direct),
        Some("replay") => Some(DecodePath::Replay),
        Some(p) => return Err(format!("path {p}: eager, direct or replay")),
    };
    let (graphs, path) = match (graphs_opt, path_opt) {
        (None, None) => (CudaGraphs::On, DecodePath::Replay),
        (Some(CudaGraphs::On), None) => (CudaGraphs::On, DecodePath::Replay),
        (Some(CudaGraphs::Off), None) => (CudaGraphs::Off, DecodePath::Eager),
        (None, Some(DecodePath::Replay)) => (CudaGraphs::On, DecodePath::Replay),
        (None, Some(p @ (DecodePath::Eager | DecodePath::Direct))) => (CudaGraphs::Off, p),
        (Some(CudaGraphs::On), Some(DecodePath::Replay)) => (CudaGraphs::On, DecodePath::Replay),
        (Some(CudaGraphs::Off), Some(p @ (DecodePath::Eager | DecodePath::Direct))) => {
            (CudaGraphs::Off, p)
        }
        (Some(g), Some(p)) => {
            return Err(format!(
                "--graphs {} conflicts with --path {p:?}",
                g.as_str()
            ));
        }
    };
    let executor = opt
        .get("executor")
        .map_or("cuda", String::as_str)
        .to_string();
    if executor != "cpu" && executor != "cuda" {
        return Err(format!("executor {executor}: cuda or cpu"));
    }
    let overlap = match opt.get("overlap") {
        Some(v) => parse_on_off("overlap", v)?,
        None => true,
    };
    let hybrid_opt = opt
        .get("hybrid")
        .map(|v| parse_on_off("hybrid", v))
        .transpose()?;
    if hybrid_opt == Some(true) && (executor != "cuda" || profile != QwenProfile::Fast) {
        return Err("--hybrid on requires --executor cuda --profile fast".into());
    }
    let hybrid = hybrid_opt.unwrap_or(executor == "cuda" && profile == QwenProfile::Fast);
    let dn_overlap_opt = opt
        .get("dn-overlap")
        .map(|v| parse_on_off("dn-overlap", v))
        .transpose()?;
    if dn_overlap_opt == Some(true) && !hybrid {
        return Err("--dn-overlap on conflicts with --hybrid off".into());
    }
    let dn_overlap = dn_overlap_opt.unwrap_or(hybrid);
    let pinned_tables = match opt.get("pinned-tables") {
        Some(v) => parse_on_off("pinned-tables", v)?,
        None => true,
    };
    let idle_clock = match opt.get("idle-clock") {
        Some(v) => parse_on_off("idle-clock", v)?,
        None => false,
    };
    let block_size = 16u32;
    let prefill_chunk: u32 = opt.get("prefill-chunk").map_or(Ok(512), |s| {
        s.parse().map_err(|_| "prefill-chunk".to_string())
    })?;
    let step_tokens: u32 = opt.get("step-tokens").map_or(Ok(2048), |s| {
        s.parse().map_err(|_| "step-tokens".to_string())
    })?;
    if prefill_chunk == 0 {
        return Err("prefill-chunk must be positive".into());
    }
    if step_tokens < prefill_chunk {
        return Err("step-tokens below prefill-chunk".into());
    }
    if hybrid {
        if block_size < 2 || !CHUNK.is_multiple_of(block_size) {
            return Err(format!(
                "--hybrid on requires block_size dividing {CHUNK}, got {block_size}"
            ));
        }
        if prefill_chunk < CHUNK || step_tokens < CHUNK {
            return Err(format!(
                "--hybrid on requires --prefill-chunk ({prefill_chunk}) and --step-tokens \
                 ({step_tokens}) at least {CHUNK} (pass --hybrid off for serial)"
            ));
        }
    }
    let prompts_path = opt.get("prompts").cloned();
    if prompts_path.is_some() && wl.prompts.len() > 1 {
        return Err("--prompts: a workload of several prompt lengths takes seeded ids".into());
    }
    let kv_gb: f64 = opt
        .get("kv-gb")
        .map_or(Ok(60.0), |s| s.parse().map_err(|_| "kv-gb".to_string()))?;
    let layers: Option<usize> = opt
        .get("layers")
        .map(|s| s.parse().map_err(|_| "layers".to_string()))
        .transpose()?;
    let max_c = conc.iter().copied().max().unwrap_or(1);
    let seats: u32 = match opt.get("seats") {
        Some(n) => n.parse().map_err(|_| "seats".to_string())?,
        None => u32::try_from(max_c.max(2)).map_err(|_| "concurrency".to_string())?,
    };
    if seats < 2 {
        return Err("seats: at least 2".into());
    }
    let output_spread: u32 = opt.get("output-spread").map_or(Ok(0), |s| {
        s.parse().map_err(|_| "output-spread".to_string())
    })?;
    if output_spread >= wl.shortest_out() {
        return Err("output-spread must be below the workload's shortest output".into());
    }
    let longest = wl.longest(output_spread);
    let max_model_len: u32 = match opt.get("max-model-len") {
        Some(n) => n.parse().map_err(|_| "max-model-len".to_string())?,
        None => u32::try_from(longest.next_power_of_two().max(2048))
            .map_err(|_| "a sequence length".to_string())?,
    };
    if (max_model_len as usize) < longest {
        return Err("max-model-len below the workload's longest sequence".into());
    }
    let conversation = wl.turns > 1;
    let state_buffers: u32 = match opt.get("state-buffers") {
        Some(n) => n.parse().map_err(|_| "state-buffers".to_string())?,
        None if conversation => 2 * seats + 8,
        None => seats + 8,
    };
    let kv_blocks: Option<u32> = opt
        .get("kv-blocks")
        .map(|n| n.parse().map_err(|_| "kv-blocks".to_string()))
        .transpose()?;
    let count = |name: &str| -> Result<u32, String> {
        opt.get(name)
            .map_or(Ok(0), |n| n.parse().map_err(|_| name.to_string()))
    };
    let (host_blocks, host_state_buffers) = (count("host-blocks")?, count("host-state-buffers")?);
    Ok(RunConfig {
        executor,
        conc,
        draft,
        profile,
        graphs,
        path,
        overlap,
        hybrid,
        dn_overlap,
        pinned_tables,
        idle_clock,
        block_size,
        prefill_chunk,
        step_tokens,
        kv_gb,
        layers,
        seats,
        output_spread,
        max_model_len,
        state_buffers,
        kv_blocks,
        host_blocks,
        host_state_buffers,
        prompts_path,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        fail(
            "usage: qwen4_serve_bench <kernels> <checkpoint> <out.jsonl> <B|C|L|X|XH|XS|XB> \
             [--executor cuda|cpu] [--concurrency L] [--draft K] [--profile fast|exact] \
             [--graphs on|off] [--path eager|direct|replay] [--kv-gb G] [--prompts F] \
             [--prefill-chunk N] [--step-tokens N] [--max-model-len N] [--kv-blocks N] \
             [--state-buffers N] [--host-blocks N] [--host-state-buffers N] [--layers N] \
             [--output-spread S] [--overlap on|off] [--seats N] [--idle-clock on|off] \
             [--pinned-tables on|off] [--hybrid on|off] [--dn-overlap on|off]",
        );
    }
    let (kdir, ckpt, out, workload) = (
        PathBuf::from(&args[1]),
        PathBuf::from(&args[2]),
        PathBuf::from(&args[3]),
        args[4].clone(),
    );
    let opt = parse_options(&args[5..]).unwrap_or_else(|e| fail(e));
    let wl = load_workload(&workload).unwrap_or_else(|e| fail(e));
    let rc = resolve_run_config(&wl, &opt).unwrap_or_else(|e| fail(e));
    let (prompts, prompts_sha256) = match &rc.prompts_path {
        Some(p) => {
            let bytes = std::fs::read(p).unwrap_or_else(|e| fail(e));
            let sha = eidola_engine_kernels::sha256_hex(&bytes);
            let parsed: serde_json::Value =
                serde_json::from_slice(&bytes).unwrap_or_else(|e| fail(e));
            (Some(parsed), Some(sha))
        }
        None => (None, None),
    };

    let t = Instant::now();
    let store = Arc::new(WeightSet::open_dir(&ckpt).unwrap_or_else(|e| fail(e)));
    let mut cfg = config_of(&store).unwrap_or_else(|e| fail(e));
    if let Some(n) = rc.layers {
        cfg = cfg.truncated(n).unwrap_or_else(|e| fail(e));
    }
    if rc.hybrid && !chunked_widths(&cfg) {
        fail(
            "--hybrid on requires a model with the chunked DeltaNet widths (pass --hybrid off for serial)",
        );
    }
    let vocab = u32::try_from(cfg.vocab_size).unwrap_or_else(|_| fail("vocabulary"));
    let model = Arc::new(Qwen4Model::new(
        Qwen4Weights::load(store, cfg).unwrap_or_else(|e| fail(e)),
    ));
    let conversation = wl.turns > 1;
    let bench = Bench {
        workload,
        wl,
        conc: rc.conc,
        draft: rc.draft,
        profile: rc.profile,
        graphs: rc.graphs,
        path: rc.path,
        block_size: rc.block_size,
        prefill_chunk: rc.prefill_chunk,
        step_tokens: rc.step_tokens,
        max_model_len: rc.max_model_len,
        hybrid: rc.hybrid,
        dn_overlap: rc.dn_overlap,
        executor: rc.executor.clone(),
        prompts,
        prompts_sha256,
        vocab,
        out,
        layers: rc.layers,
        output_spread: rc.output_spread,
        seats: rc.seats,
    };
    let prompt_label = if bench.prompts.is_some() {
        "prompts_file"
    } else {
        "smoke/random_ids"
    };
    if rc.executor == "cuda" {
        let blocks =
            rc.kv_gb * 1e9 / block_bytes(model.config(), rc.block_size, rc.draft > 0) as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let num_blocks = rc.kv_blocks.unwrap_or((blocks as u32).max(2));
        let cfg = Qwen4CudaExecutorConfig {
            block_size: rc.block_size,
            num_blocks,
            host_blocks: rc.host_blocks,
            state_buffers: rc.state_buffers,
            host_state_buffers: rc.host_state_buffers,
            num_state_slots: rc.seats,
            max_model_len: rc.max_model_len,
            buckets: vec![Bucket {
                max_seqs: rc.seats,
                max_tokens: rc.step_tokens,
            }],
            draft_tokens: rc.draft,
            sampleable_vocab_size: vocab,
            strategy: StateStrategy::Live,
            bf16_splits: BF16_SPLITS.to_vec(),
            graphs: CudaGraphs::Off,
            record: false,
            span_hybrid: rc.hybrid,
            dn_overlap: rc.dn_overlap,
        };
        let dev =
            eidola_engine_cuda::qwen4::cuda::open_profile(0, &KernelDir::new(&kdir), rc.profile)
                .unwrap_or_else(|e| fail(e));
        let mut ex = Qwen4CudaExecutor::new(dev, &model, cfg).unwrap_or_else(|e| fail(e));
        ex.set_decode_path(rc.path).unwrap_or_else(|e| fail(e));
        ex.set_overlap(rc.overlap);
        ex.set_pinned_tables(rc.pinned_tables);
        ex.set_idle_clock(rc.idle_clock).unwrap_or_else(|e| fail(e));
        eprintln!(
            "cuda executor ({}, {:?}, hybrid={}, dn_overlap={}, block={}, chunk={}, step={}, \
             ctx={}, seats={}, prompts={}), draft {}, {num_blocks} KV blocks: loaded in {:.0} s",
            bench.profile.name(),
            rc.path,
            if rc.hybrid { "on" } else { "off" },
            if rc.dn_overlap { "on" } else { "off" },
            rc.block_size,
            rc.prefill_chunk,
            rc.step_tokens,
            rc.max_model_len,
            rc.seats,
            prompt_label,
            rc.draft,
            t.elapsed().as_secs_f64()
        );
        let cpu = host_cpu();
        // The timers at the end of the run before: runs follow one another with no step
        // between them.
        let last = std::cell::RefCell::new(HostTimes::default());
        let last_idle = std::cell::RefCell::new(IdleTimes::default());
        let (overlap, pinned_tables, idle_clock) = (rc.overlap, rc.pinned_tables, rc.idle_clock);
        let (state_buffers, host_blocks, host_state_buffers) =
            (rc.state_buffers, rc.host_blocks, rc.host_state_buffers);
        serve(&bench, ex, Qwen4CudaExecutor::decode_stats, |e| {
            let now = e.host_times().clone();
            let run = now.since(&last.replace(now.clone()));
            let idle = e.idle_times();
            let was = last_idle.replace(idle);
            let mut by_stage = serde_json::Map::new();
            let mut idle_ms = 0.0;
            for k in 0..IDLE_KINDS {
                #[allow(clippy::cast_precision_loss)]
                let ms = (idle.ns[k] - was.ns[k]) as f64 / 1e6;
                idle_ms += ms;
                by_stage.insert(
                    idle_kind_name(k).into(),
                    json!({ "ms": ms, "intervals": idle.intervals[k] - was.intervals[k] }),
                );
            }
            json!({
                "host_cpu": cpu,
                "host_times": host_times_json(&run),
                "overlap": if overlap { "on" } else { "off" },
                "pinned_tables": if pinned_tables { "on" } else { "off" },
                "idle_clock": if idle_clock { "on" } else { "off" },
                "device_idle": by_stage,
                "device_idle_ms": idle_ms,
                "graph_captures": e.graph_captures(),
                "rung_misfits": e.rung_misfits(),
                "kv_blocks": num_blocks,
                "state_buffers": state_buffers,
                "host_blocks": host_blocks,
                "host_state_buffers": host_state_buffers,
            })
        });
        return;
    }
    let ex_cfg = Qwen4CpuExecutorConfig {
        block_size: rc.block_size,
        // Every seat's longest sequence, the cached turns of a conversation besides.
        num_blocks: rc.kv_blocks.unwrap_or(
            (1 + u32::from(conversation)) * rc.seats * rc.max_model_len.div_ceil(rc.block_size) + 1,
        ),
        host_blocks: rc.host_blocks,
        state_buffers: rc.state_buffers,
        host_state_buffers: rc.host_state_buffers,
        num_state_slots: rc.seats,
        max_model_len: rc.max_model_len,
        buckets: vec![Bucket {
            max_seqs: rc.seats,
            max_tokens: rc.step_tokens,
        }],
        draft_tokens: rc.draft,
        sampleable_vocab_size: vocab,
        record: false,
    };
    let ex = Qwen4CpuExecutor::new(model, ex_cfg);
    eprintln!(
        "{} executor (prompts={}), draft {}: loaded in {:.0} s",
        rc.executor,
        prompt_label,
        rc.draft,
        t.elapsed().as_secs_f64()
    );
    let (state_buffers, host_blocks, host_state_buffers) =
        (rc.state_buffers, rc.host_blocks, rc.host_state_buffers);
    serve(
        &bench,
        ex,
        |_| DecodeStats::default(),
        |_| {
            json!({
                "state_buffers": state_buffers,
                "host_blocks": host_blocks,
                "host_state_buffers": host_state_buffers,
            })
        },
    );
}

/// The device bytes of a KV block: the target's attention layers' keys and values and
/// their indexer keys (each group of positions' raw keys and its compressed one), and the
/// drafter's layer alike with the block's tap (one stream-width row) when drafting.
fn block_bytes(c: &Qwen4Config, block_size: u32, drafting: bool) -> usize {
    let bs = block_size as usize;
    let attn = c
        .layers
        .iter()
        .filter(|l| l.kind == eidola_engine_model::qwen4::LayerKind::Attention)
        .count();
    let g = c.indexer.group;
    let layer = |layers: usize| {
        layers * 2 * bs * c.attention.num_kv_heads * c.attention.head_dim * 2
            + bs / g * layers * (g + 1) * c.indexer.head_dim * 2
    };
    let mut b = layer(attn);
    if drafting {
        b += layer(1) + c.stream_width() * 2;
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_workloads_are_the_reference_runs_shapes() {
        let b = load_workload("B").expect("B");
        assert_eq!((b.prompt, b.out, b.turns), (1024, 256, 1));
        assert_eq!(b.temperature, 0.0);
        assert_eq!(b.concurrency, [1, 8, 32, 64, 128, 256]);
        assert_eq!(b.runs_at(1), 4);
        assert_eq!(b.runs_at(64), 128);

        let c = load_workload("C").expect("C");
        assert_eq!((c.prompt, c.out, c.turns), (1760, 256, 7));
        assert_eq!((c.temperature, c.top_p, c.top_k), (1.0, 0.95, 20));
        assert_eq!(c.concurrency, [1, 8, 32, 64, 128, 256]);
        assert_eq!(c.runs_at(1), 2);
        assert_eq!(c.runs_at(64), 64);
    }

    /// Workload C's turn `t` (from 1) is `t · turn_tokens` long: over its turns a mean
    /// prompt of 7,040, 27.5 input tokens a generated token, and three quarters of all
    /// input a previous turn's prompt.
    #[test]
    fn the_conversation_workload_is_mostly_cached_input() {
        let c = load_workload("C").expect("C");
        let out = c.out as usize;
        // Turn t + 1 is turn t's prompt, its output and the new tokens.
        let mut prompts = vec![c.prompt];
        for _ in 1..c.turns {
            prompts.push(prompts[prompts.len() - 1] + out + (c.prompt - out));
        }
        let input: usize = prompts.iter().sum();
        let reused: usize = prompts[..c.turns - 1].iter().sum();
        assert_eq!(input / c.turns, 7040);
        assert!((input as f64 / (c.turns * out) as f64 - 27.5).abs() < 1e-9);
        assert!((reused as f64 / input as f64 - 0.75).abs() < 1e-9);
        assert_eq!(c.longest(0), prompts[c.turns - 1] + out);
        // Each turn's output up to the spread longer, the next turn's prompt with it.
        assert_eq!(c.longest(16), prompts[c.turns - 1] + out + 16 * c.turns);
    }

    /// A spread output stays within `out ± spread`, is fixed by the seed, reaches both
    /// ends, and keeps the mean over the bench's seeds; no spread is the workload's own.
    #[test]
    fn a_spread_output_keeps_the_mean() {
        assert!((0..1000).all(|seed| output_of(256, 0, seed) == 256));
        let outs: Vec<u32> = (0..64u64)
            .flat_map(|conv| (0..7u64).map(move |turn| 7919 * 64 + 31 * conv + turn))
            .map(|seed| output_of(256, 192, seed))
            .collect();
        assert!(outs.iter().all(|o| (64..=448).contains(o)));
        assert_eq!(output_of(256, 192, 99), output_of(256, 192, 99));
        let mut all: Vec<u32> = (0..20_000).map(|s| output_of(256, 192, s)).collect();
        all.sort_unstable();
        assert_eq!((all[0], all[all.len() - 1]), (64, 448));
        #[allow(clippy::cast_precision_loss)]
        let mean = outs.iter().map(|&o| f64::from(o)).sum::<f64>() / outs.len() as f64;
        assert!((mean - 256.0).abs() < 12.0, "{mean}");
    }

    /// Workload L: every prompt length with every output length, the mix's means, and its
    /// longest sequence.
    #[test]
    fn the_long_context_workload_covers_its_length_mix() {
        let l = load_workload("L").expect("L");
        assert_eq!(l.turns, 1);
        assert_eq!(l.prompts, [3700, 7500, 15_400, 30_900]);
        assert_eq!(l.outs, [25, 41, 62, 90, 139, 276, 667, 2445, 8616, 16_384]);
        assert_eq!((l.runs_at(1), l.runs_at(64)), (40, 384));
        let pairs: std::collections::BTreeSet<(usize, u32)> =
            (0..40).map(|i| (l.prompt_of(i), l.out_of(i))).collect();
        assert_eq!(pairs.len(), 40);
        assert_eq!((l.prompt_of(41), l.out_of(41)), (7500, 25));
        assert_eq!(l.shortest_out(), 25);
        assert_eq!(l.longest(0), 30_900 + 16_384);
        #[allow(clippy::cast_precision_loss)]
        let mean_out = (0..40).map(|i| f64::from(l.out_of(i))).sum::<f64>() / 40.0;
        assert!((mean_out - 2874.5).abs() < 1e-9, "{mean_out}");
        // B and C keep their one length.
        let b = load_workload("B").expect("B");
        assert_eq!((b.prompt_of(5), b.out_of(5)), (1024, 256));
    }

    /// Drafting adds the drafter's one attention layer (keys, values and indexer keys) and
    /// the block's tap, one stream-width row of BF16.
    #[test]
    fn a_drafting_block_holds_one_tap() {
        let c = Qwen4Config::from_json_bytes(
            include_bytes!("../../eidola-engine-model/tests/fixtures/qwen4_tiny/config.json"),
            "config.json",
        )
        .expect("the fixture's config");
        let bs = 8usize;
        let g = c.indexer.group;
        let layer = 2 * bs * c.attention.num_kv_heads * c.attention.head_dim * 2
            + bs / g * (g + 1) * c.indexer.head_dim * 2;
        assert_eq!(
            block_bytes(&c, 8, true) - block_bytes(&c, 8, false),
            layer + c.stream_width() * 2
        );
    }

    /// The expected counts come from the workload: B and C at the matched 128 seats.
    #[test]
    fn a_run_expects_its_whole_workload() {
        let b = load_workload("B").expect("B");
        assert_eq!(expected_run(&b, 128, 0), (256, 256 * 256));
        let c = load_workload("C").expect("C");
        assert_eq!(expected_run(&c, 128, 0), (128 * 7, 128 * 7 * 256));
        let (n, out) = expected_run(&c, 64, 192);
        let direct: u64 = (0..64)
            .flat_map(|conv| (0..7).map(move |turn| (conv, turn)))
            .map(|(conv, turn)| u64::from(output_of(256, 192, seed_of(64, conv, turn))))
            .sum();
        assert_eq!((n, out), (64 * 7, direct));
        // The values `scripts/qwen4_drafts_check.py` computes from the workload file.
        assert_eq!(out, 114_962);
        let l = load_workload("L").expect("L");
        assert_eq!(expected_run(&l, 64, 10), (384, 1_037_323));
    }

    /// A run is complete only when every expected request ran to its `max_tokens`: an
    /// exhausted KV pool, a model-length cut, a missing request or a short total is not.
    #[test]
    fn an_incomplete_run_is_not_complete() {
        let full = vec![(FinishReason::Length, 4, 4); 3];
        let ok = completion(3, 12, &full);
        assert_eq!(ok["workload_complete"], json!(true), "{ok}");
        assert_eq!(ok["complete_requests"], json!(3));
        assert_eq!(ok["finish_reasons"], json!({"length": 3}));

        let mut kv = full.clone();
        kv[1] = (FinishReason::KvExhausted, 0, 4);
        let bad = completion(3, 12, &kv);
        assert_eq!(bad["workload_complete"], json!(false), "{bad}");
        assert_eq!(
            bad["finish_reasons"],
            json!({"length": 2, "kv_exhausted": 1})
        );

        let mut short = full.clone();
        short[0] = (FinishReason::Length, 3, 4);
        assert_eq!(completion(3, 12, &short)["workload_complete"], json!(false));
        assert_eq!(
            completion(3, 12, &full[..2])["workload_complete"],
            json!(false)
        );
        assert_eq!(completion(3, 13, &full)["workload_complete"], json!(false));
        let none: Vec<(FinishReason, usize, u32)> = vec![(FinishReason::KvExhausted, 0, 4); 3];
        assert_eq!(completion(3, 12, &none)["complete_requests"], json!(0));
    }

    #[test]
    fn a_workload_the_file_lacks_is_refused() {
        assert!(load_workload("Q").is_err());
    }

    fn opts(pairs: &[&str]) -> HashMap<String, String> {
        let args: Vec<String> = pairs.iter().map(|s| (*s).to_string()).collect();
        parse_options(&args).expect("valid options")
    }

    #[test]
    fn default_cuda_fast_config_matches_deployed_fast_path() {
        let b = load_workload("B").expect("B");
        let rc = resolve_run_config(&b, &opts(&[])).expect("default config");
        assert_eq!(rc.executor, "cuda");
        assert_eq!(rc.profile, QwenProfile::Fast);
        assert_eq!(rc.graphs, CudaGraphs::On);
        assert_eq!(rc.path, DecodePath::Replay);
        assert!(rc.hybrid);
        assert!(rc.dn_overlap);
        assert_eq!(rc.block_size, 16);
        assert_eq!(rc.prefill_chunk, 512);
        assert_eq!(rc.step_tokens, 2048);
    }

    #[test]
    fn serial_control_and_overlap_controls_are_explicit() {
        let b = load_workload("B").expect("B");
        let serial = resolve_run_config(&b, &opts(&["--hybrid", "off"])).expect("serial");
        assert!(!serial.hybrid);
        assert!(!serial.dn_overlap);

        // Sub-64 prefill chunks are allowed only when serial is explicitly requested.
        let small = resolve_run_config(&b, &opts(&["--hybrid", "off", "--prefill-chunk", "32"]))
            .expect("explicit serial small chunk");
        assert!(!small.hybrid);
        assert_eq!(small.prefill_chunk, 32);

        // Hybrid without side-stream overlap is explicit.
        let no_ov = resolve_run_config(&b, &opts(&["--hybrid", "on", "--dn-overlap", "off"]))
            .expect("hybrid without overlap");
        assert!(no_ov.hybrid);
        assert!(!no_ov.dn_overlap);

        // CPU and exact profile default to serial without requiring --hybrid off.
        let cpu = resolve_run_config(&b, &opts(&["--executor", "cpu"])).expect("cpu");
        assert!(!cpu.hybrid && !cpu.dn_overlap);
        let exact = resolve_run_config(&b, &opts(&["--profile", "exact"])).expect("exact");
        assert!(!exact.hybrid && !exact.dn_overlap);
    }

    #[test]
    fn conflicting_and_malformed_options_are_refused() {
        let b = load_workload("B").expect("B");
        for bad in [
            &["--hybrid", "off", "--dn-overlap", "on"][..],
            &["--executor", "cpu", "--hybrid", "on"][..],
            &["--profile", "exact", "--hybrid", "on"][..],
            &["--executor", "cpu", "--dn-overlap", "on"][..],
            &["--profile", "exact", "--dn-overlap", "on"][..],
            // Default hybrid=on must not silently fall back to serial when chunk < 64.
            &["--prefill-chunk", "32"][..],
            &["--hybrid", "on", "--prefill-chunk", "32"][..],
            &["--graphs", "on", "--path", "eager"][..],
            &["--graphs", "on", "--path", "direct"][..],
            &["--graphs", "off", "--path", "replay"][..],
        ] {
            let o = opts(bad);
            assert!(
                resolve_run_config(&b, &o).is_err(),
                "expected refusal for {bad:?}"
            );
        }
        // Unknown, duplicate, and bare arguments are refused by parse_options.
        for bad in [
            &["--hybird", "on"][..],
            &["--hybrid", "on", "--hybrid", "off"][..],
            &["--prefill-chunk", "512", "--prefill-chunk", "256"][..],
            &["bare", "value"][..],
        ] {
            let args: Vec<String> = bad.iter().map(|s| (*s).to_string()).collect();
            assert!(
                parse_options(&args).is_err(),
                "expected parse error for {bad:?}"
            );
        }
    }

    #[test]
    fn observed_executor_forwards_chunk_grid_and_counts_exercise() {
        use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, qwen4_like_spec};

        let run = |grid: Option<u32>| -> ExerciseStats {
            let mut spec = qwen4_like_spec(
                Geometry::default().vocab(64).block_size(16).num_blocks(128),
                16,
            );
            spec.max_model_len = 512;
            spec.buckets = vec![Bucket {
                max_seqs: 4,
                max_tokens: 256,
            }];
            let mut mock = MockExecutor::new(spec, MockConfig::default());
            if let Some(g) = grid {
                mock = mock.with_chunk_grid(g);
            }
            let obs = ObservedExecutor::new(mock);
            assert_eq!(obs.chunk_grid(), grid);
            let mut eng = Engine::new(
                obs,
                SchedulerConfig {
                    max_batched_tokens: 256,
                    max_seqs: 4,
                    max_prefill_chunk: 64,
                    eos_token_ids: Vec::new(),
                    speculative: false,
                    cache: CachePolicy::default(),
                    sweep_interval_ms: 1000,
                },
            )
            .expect("engine");
            // Short request decodes serially while long request prefills in 64-token chunks.
            for (id, len, max_tokens) in [(1u64, 4usize, 6u32), (2u64, 192usize, 2u32)] {
                eng.submit(Request {
                    id,
                    prompt: vec![1; len],
                    sampling: SamplingParams::greedy(),
                    max_tokens,
                    required_cached_tokens: 0,
                    generated_spans: Vec::new(),
                    stop_token_ids: Vec::new(),
                    cache: CacheScope::Private,
                })
                .expect("submit");
            }
            let mut now = 0u64;
            while eng.unfinished() > 0 {
                eng.step(now).expect("step");
                now += 1;
            }
            eng.executor().exercise
        };

        let hybrid = run(Some(CHUNK));
        assert!(hybrid.chunked_steps > 0, "{hybrid:?}");
        assert!(hybrid.chunked_rows > 0, "{hybrid:?}");
        assert!(hybrid.chunked_tokens >= u64::from(CHUNK), "{hybrid:?}");
        assert!(hybrid.hybrid_mixed_steps > 0, "{hybrid:?}");

        let serial = run(None);
        assert_eq!(serial, ExerciseStats::default());
    }
}
