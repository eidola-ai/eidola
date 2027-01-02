//! Muse Glimmer 1.5 on one GPU, whole (dev-only): the CUDA executor on the released
//! checkpoint against the reference's recorded results, and against itself.
//!
//!     muse_whole <needle|layers|score|blocks|reproduce|pace> --kernels <dir> --model <dir>
//!         --out <dir> [--drafter <dir>] [--sequences <json>] [--texts <json>] [--needle <json>]
//!         [--profile fast|exact] [--max-len N] [--positions N] [--seqs N] [--step-tokens N] [--tokens N] [--lanes a,b,…]
//!         [--window-split N] [--decode-launch N] [--on gpu|host]
//!
//! Each phase writes `<out>/<phase>.json` and exits non-zero on a failure:
//!
//! - `needle`: the fast profile, greedily, says what `--needle` (`tokens`, and the `want`
//!   its reply starts with) hides in a long prompt: a broken model or checkpoint ends here;
//! - `layers`: the exact profile over the model's first four layers equals the model
//!   crate's forward at every position, bit for bit, walked and prefilled;
//! - `score`: the fast profile's probability of every given token of `--sequences`, a
//!   position a step, in the form the reference's scores have; and the same bits at the
//!   ends of prompts prefilled in chunks. With `--profile exact`, the exact profile's,
//!   which should be the reference's own;
//! - `blocks`: the fast profile's greedy drafts at every anchor of `--texts`;
//! - `reproduce`: the fast profile's tokens and logits bits for real prompts one at a time,
//!   and then under each of the schedules that may not change them: together, in other
//!   chunks, beside other traffic, drafting, after a cache hit, preempted, and without
//!   graphs;
//! - `pace`: how long steps take, prefilling and decoding, at each of `--lanes`. Steps
//!   made here, without a scheduler: a first look and not a serving rate.
//!
//! The exact profile is for a few layers, or some hundreds of positions of the whole
//! model. Its products compute one output a thread, in the reference's order: every row
//! reads all of the weights again, some 23 GB a position, and decodes the FP4 ones a
//! nibble at a time, so eight lanes take over a second a step. For long texts, score the
//! fast profile against the CPU reference instead.
//!
//! `--window-split` has the sliding layers split their windows at that many keys; without
//! it each window is one reduction. `--decode-launch` is the fewest decoding rows whose
//! attention is a launch of its own beside a prefill, 0 for never.
//!
//! `--on host` runs the kernels' bodies compiled for the host instead, for a model of a
//! fixture's size: a run of this program with no GPU.

#[path = "../tests/muse_exec/mod.rs"]
mod muse_exec;
#[path = "muse_checks/walk.rs"]
mod walk;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use eidola_engine::engine::Engine;
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::{Bucket, ModelSpec};
use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::muse::cuda::CudaDevice;
use eidola_engine_cuda::muse::executor::{CudaGraphs, DECODE_LAUNCH, DecodePath};
use eidola_engine_cuda::muse::{MuseCudaExecutor, MuseCudaExecutorConfig, MuseDevice};
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{
    LogitRows, MuseDrafter, MuseModel, MuseOptions, load_drafter, model_of,
};
use muse_exec::invariance::{Ask, Book, Recorder, compare};
use serde_json::{Value, json};
use walk::{Row, Walk};

type Res<T> = Result<T, String>;

/// Logits kept a scored position, as the reference's scores keep.
const TOP: usize = 80;
/// Drafts a step, the drafter's whole block.
const DRAFTS: u32 = 15;
/// A prompt's chunk.
const CHUNK: u32 = 512;
/// Sequences the exact profile steps at once.
const EXACT_LANES: u32 = 8;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

struct Options(BTreeMap<String, String>);

impl Options {
    fn get(&self, name: &str) -> Res<&str> {
        (self.0.get(name).map(String::as_str)).ok_or(format!("--{name} is missing"))
    }
    fn path(&self, name: &str) -> Res<PathBuf> {
        self.get(name).map(PathBuf::from)
    }
    fn number(&self, name: &str, default: u32) -> Res<u32> {
        match self.0.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|e| format!("--{name} {v}: {e}")),
        }
    }
    fn lanes(&self) -> Res<Vec<u32>> {
        let given = self.0.get("lanes").map_or("1,8,64,128", String::as_str);
        (given.split(','))
            .map(|v| v.parse().map_err(|e| format!("--lanes {v}: {e}")))
            .collect()
    }
    fn json(&self, name: &str) -> Res<Value> {
        let path = self.path(name)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&bytes).map_err(text)
    }
}

/// A named sequence and where its interesting positions start.
struct Sequence {
    name: String,
    tokens: Vec<u32>,
    start: usize,
}

fn numbers(v: &Value) -> Res<Vec<u32>> {
    (v.as_array().ok_or("not a list")?.iter())
        .map(|t| (t.as_u64().and_then(|t| u32::try_from(t).ok())).ok_or("not an id".into()))
        .collect()
}

fn sequences(o: &Options) -> Res<Vec<Sequence>> {
    let v = o.json("sequences")?;
    (v.as_array().ok_or("sequences: not a list")?.iter())
        .map(|s| {
            let start = s["start"].as_u64().ok_or("a sequence without a start")?;
            Ok(Sequence {
                name: s["name"].as_str().ok_or("no name")?.to_owned(),
                tokens: numbers(&s["tokens"])?,
                start: usize::try_from(start).map_err(text)?,
            })
        })
        .collect()
}

fn n32(x: usize) -> u32 {
    u32::try_from(x).expect("a small count")
}

/// The logits' own bits, in two words.
fn digest(row: &[f32]) -> Vec<u32> {
    let mut h = 0u64;
    for v in row {
        h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 32;
    }
    let h = h.to_le_bytes();
    let word = |i: usize| u32::from_le_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]]);
    vec![word(0), word(4)]
}

// ---- the executor ----

struct Loaded {
    model: Arc<MuseModel>,
    drafter: Option<MuseDrafter>,
}

fn load(o: &Options, layers: Option<usize>) -> Res<Loaded> {
    let store = Arc::new(WeightSet::open_dir(&o.path("model")?).map_err(text)?);
    let cut = |c: eidola_engine_model::muse::MuseConfig| match layers {
        Some(n) => c.truncated(n),
        None => Ok(c),
    };
    let model = Arc::new(model_of(store, cut).map_err(text)?);
    let drafter = (o.0.get("drafter").filter(|_| layers.is_none()))
        .map(|d| load_drafter(Path::new(d), &model).map_err(text))
        .transpose()?;
    Ok(Loaded { model, drafter })
}

fn config(o: &Options, l: &Loaded, exact: bool) -> Res<MuseCudaExecutorConfig> {
    let max_model_len = o.number("max-len", 8192)?;
    let (seqs, tokens) = (o.number("seqs", 128)?, o.number("step-tokens", 2048)?);
    let bucket = |max_seqs, max_tokens| Bucket {
        max_seqs,
        max_tokens,
    };
    // The exact profile's scores are a key a row and head: small steps.
    let (seqs, tokens) = if exact {
        (EXACT_LANES, 64)
    } else {
        (seqs, tokens)
    };
    Ok(MuseCudaExecutorConfig {
        block_size: 16,
        num_blocks: 12_288,
        window_blocks: 12_288,
        host_blocks: 0,
        window_host_blocks: 0,
        num_state_slots: seqs,
        max_model_len,
        buckets: vec![bucket(1, tokens), bucket(seqs, tokens)],
        draft_tokens: if l.drafter.is_some() { DRAFTS } else { 0 },
        draft_steps: None,
        sampleable_vocab_size: n32(l.model.config().vocab_size),
        window_split: match o.number("window-split", 0)? {
            0 => None,
            keys => Some(keys),
        },
        decode_launch: match o.number("decode-launch", DECODE_LAUNCH)? {
            0 => None,
            rows => Some(rows),
        },
        graphs: CudaGraphs::On,
    })
}

fn executor<D: MuseDevice>(
    o: &Options,
    l: &Loaded,
    dev: D,
    exact: bool,
) -> Res<MuseCudaExecutor<D>> {
    let t = Instant::now();
    let cfg = config(o, l, exact)?;
    let ex = MuseCudaExecutor::new(dev, &l.model, l.drafter.as_ref(), cfg).map_err(text)?;
    eprintln!("the executor is up in {:.0} s", t.elapsed().as_secs_f64());
    Ok(ex)
}

// ---- needle ----

fn needle<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    let v = o.json("needle")?;
    let (tokens, want) = (numbers(&v["tokens"])?, numbers(&v["want"])?);
    let (last, body) = tokens.split_last().ok_or("no tokens")?;
    let l = load(o, None)?;
    let mut ex = executor(o, &l, open(QwenProfile::Fast)?, false)?;
    let mut w = Walk::default();
    let t = Instant::now();
    w.prefill(&mut ex, 0, 0, body, o.number("step-tokens", 2048)?)?;
    let prefill = t.elapsed().as_secs_f64();
    let (mut at, mut next, mut reply) = (n32(body.len()), *last, Vec::new());
    while reply.len() < want.len().max(16) {
        let out = w.step(&mut ex, &[Row::greedy(0, at, &[next], 0)], false)?;
        next = out.tokens[0];
        reply.push(next);
        at += 1;
    }
    w.end(&mut ex)?;
    let failed: &[&str] = match reply.starts_with(&want) {
        true => &[],
        false => &["the needle is not found"],
    };
    Ok(json!({"tokens": tokens.len(), "prefill_s": prefill, "reply": reply, "failed": failed}))
}

// ---- layers ----

fn layers<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    let l = load(o, Some(4))?;
    let all = sequences(o)?;
    let n = all[0].tokens.len().min(o.number("positions", 96)? as usize);
    let tokens = &all[0].tokens[..n];
    let opts = MuseOptions {
        logits: LogitRows::All,
        streams: vec![],
    };
    let want = (l.model.forward(&mut l.model.new_state(), tokens, &opts)).map_err(text)?;
    let mut ex = executor(o, &l, open(QwenProfile::Exact)?, true)?;
    let mut differ = Vec::new();
    let mut compare = |how: String, q: usize, got: &[f32]| {
        let want = want.logits.row(q);
        if want
            .iter()
            .zip(got)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            differ.push(json!({"how": how, "position": q}));
        }
    };
    let mut w = Walk::default();
    for (q, t) in tokens.chunks(1).enumerate() {
        let out = w.step(&mut ex, &[Row::greedy(0, n32(q), t, 0)], true)?;
        compare("walked".into(), q, &out.logits.ok_or("no logits")?[0][0]);
    }
    w.end(&mut ex)?;
    for chunk in [7, 32, 64] {
        let mut w = Walk::default();
        let (body, last) = tokens.split_at(tokens.len() - 1);
        w.prefill(&mut ex, 0, 0, body, chunk)?;
        let out = w.step(&mut ex, &[Row::greedy(0, n32(body.len()), last, 0)], true)?;
        let got = &out.logits.ok_or("no logits")?[0][0];
        compare(format!("chunks of {chunk}"), body.len(), got);
        w.end(&mut ex)?;
    }
    Ok(json!({"positions": tokens.len(), "failed": differ}))
}

// ---- score ----

/// A position's score, in the form of the reference's: `row` chose `token`.
fn score(row: &[f32], token: u32) -> Value {
    let by_rank = |a: &u32, b: &u32| {
        let (x, y) = (row[*a as usize], row[*b as usize]);
        y.total_cmp(&x).then(a.cmp(b))
    };
    let mut ids: Vec<u32> = (0..n32(row.len())).collect();
    let before = |i: &&u32| by_rank(i, &token) == std::cmp::Ordering::Less;
    let rank = 1 + ids.iter().filter(before).count();
    let top = TOP.min(row.len());
    if top < ids.len() {
        ids.select_nth_unstable_by(top, by_rank);
        ids.truncate(top);
    }
    ids.sort_by(by_rank);
    let max = f64::from(row[ids[0] as usize]);
    let sum: f64 = row.iter().map(|l| (f64::from(*l) - max).exp()).sum();
    let log_sum = max + sum.ln();
    json!({
        "token": token,
        "logprob": f64::from(row[token as usize]) - log_sum,
        "rank": rank,
        "log_sum": log_sum,
        "top_ids": ids,
        "top_logits": ids.iter().map(|i| row[*i as usize]).collect::<Vec<_>>(),
    })
}

fn scores<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    let l = load(o, None)?;
    let all = sequences(o)?;
    let exact = match o.0.get("profile").map(String::as_str) {
        None | Some("fast") => false,
        Some("exact") => true,
        Some(p) => return Err(format!("--profile {p}: fast or exact")),
    };
    let (profile, chunk, most) = if exact {
        (QwenProfile::Exact, 64, EXACT_LANES)
    } else {
        (QwenProfile::Fast, CHUNK, 16)
    };
    let mut ex = executor(o, &l, open(profile)?, exact)?;
    let lanes = o.number("seqs", 128)?.min(most) as usize;
    let (mut out, mut failed) = (serde_json::Map::new(), Vec::new());
    for group in all.chunks(lanes) {
        let t = Instant::now();
        let mut w = Walk::default();
        // The logits at a position choose the token after it.
        let mut at: Vec<usize> = group.iter().map(|s| s.start - 1).collect();
        for (slot, s) in (0..).zip(group) {
            w.prefill(&mut ex, slot, 0, &s.tokens[..s.start - 1], chunk)?;
        }
        let mut kept: Vec<Vec<Value>> = vec![Vec::new(); group.len()];
        let mut bits: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
        loop {
            let live: Vec<usize> = (0..group.len())
                .filter(|&i| at[i] + 1 < group[i].tokens.len())
                .collect();
            if live.is_empty() {
                break;
            }
            let rows: Vec<Row> = (live.iter())
                .map(|&i| {
                    let q = at[i];
                    Row::greedy(n32(i), n32(q), &group[i].tokens[q..=q], 0)
                })
                .collect();
            let logits = w.step(&mut ex, &rows, true)?.logits.ok_or("no logits")?;
            let scored: Vec<Value> = std::thread::scope(|s| {
                let of = |(&i, row): (&usize, &'_ Vec<Vec<f32>>)| {
                    let token = group[i].tokens[at[i] + 1];
                    let row = row[0].clone();
                    s.spawn(move || score(&row, token))
                };
                let running: Vec<_> = live.iter().zip(&logits).map(of).collect();
                (running.into_iter())
                    .map(|t| t.join().expect("a score"))
                    .collect()
            });
            for ((&i, row), v) in live.iter().zip(&logits).zip(scored) {
                bits.insert((i, at[i]), digest(&row[0]));
                kept[i].push(v);
                at[i] += 1;
            }
        }
        w.end(&mut ex)?;
        for (s, positions) in group.iter().zip(kept) {
            let n = positions.len();
            out.insert(
                s.name.clone(),
                json!({"start": s.start, "positions": positions}),
            );
            eprintln!("{}: {n} positions", s.name);
        }
        // The same positions at the end of a prompt, about the window's edge and the
        // places the global layers' keys are cut.
        for (i, s) in group.iter().enumerate() {
            let last = s.tokens.len() - 2;
            for q in [s.start, 1023, 1024, 2046, 2047, 2048, 2049, 3000, last] {
                let Some(walked) = bits.get(&(i, q)) else {
                    continue;
                };
                let mut w = Walk::default();
                let cut = q - q.min(chunk as usize - 1);
                w.prefill(&mut ex, 0, 0, &s.tokens[..cut], chunk)?;
                let end = Row::greedy(0, n32(cut), &s.tokens[cut..=q], 0);
                let row = w.step(&mut ex, &[end], true)?.logits.ok_or("no logits")?;
                if digest(&row[0][0]) != *walked {
                    failed.push(json!({"sequence": s.name, "prefilled to": q}));
                }
                w.end(&mut ex)?;
            }
        }
        eprintln!("{:.0} s", t.elapsed().as_secs_f64());
    }
    Ok(json!({"scores": out, "failed": failed}))
}

// ---- blocks ----

fn blocks<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    let l = load(o, None)?;
    if l.drafter.is_none() {
        return Err("--drafter is missing".into());
    }
    let mut ex = executor(o, &l, open(QwenProfile::Fast)?, false)?;
    ex.record_drafts();
    let mut out = serde_json::Map::new();
    for s in o.json("texts")?.as_array().ok_or("texts: not a list")? {
        let (tokens, anchors) = (numbers(&s["tokens"])?, numbers(&s["anchors"])?);
        let mut w = Walk::default();
        let (mut at, mut drafts) = (0, Vec::new());
        for &p in &anchors {
            let (from, to) = (at as usize, p as usize);
            w.prefill(&mut ex, 0, at, &tokens[from..to], CHUNK)?;
            w.step(
                &mut ex,
                &[Row::greedy(0, p, &tokens[to..=to], DRAFTS)],
                false,
            )?;
            drafts.push(ex.take_drafts().swap_remove(0));
            // The text goes on from the anchor, over the drafts.
            at = p;
        }
        w.end(&mut ex)?;
        let name = s["name"].as_str().ok_or("no name")?;
        out.insert(
            name.to_owned(),
            json!({"anchors": anchors, "drafts": drafts}),
        );
    }
    Ok(json!({"blocks": out, "failed": []}))
}

// ---- reproduce ----

/// One executor under one engine after another, each over a spec of its own: drafting no
/// wider, and pools no larger, than the executor's.
struct Shared<D: MuseDevice> {
    ex: Rc<RefCell<MuseCudaExecutor<D>>>,
    spec: ModelSpec,
}

impl<D: MuseDevice> Executor for Shared<D> {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        self.ex.borrow_mut().execute(step)
    }
}

/// A schedule the requests may run under.
struct Schedule {
    name: &'static str,
    drafts: u32,
    chunk: u32,
    /// One after another, or as they come.
    alone: bool,
    /// Other requests beside them.
    crowd: bool,
    /// The same prompts a second time, from the cache.
    again: bool,
    /// Blocks of the global and the other pools.
    blocks: Option<u32>,
    path: DecodePath,
}

const PLAIN: Schedule = Schedule {
    name: "one at a time",
    drafts: 0,
    chunk: CHUNK,
    alone: true,
    crowd: false,
    again: false,
    blocks: None,
    path: DecodePath::Replay,
};

fn schedules(blocks: u32) -> Vec<Schedule> {
    let together = Schedule {
        name: "together",
        alone: false,
        ..PLAIN
    };
    let with = |name, f: &dyn Fn(&mut Schedule)| {
        let mut s = Schedule { name, ..together };
        f(&mut s);
        s
    };
    vec![
        with("together", &|_| ()),
        with("chunks of 100", &|s| s.chunk = 100),
        with("beside others", &|s| s.crowd = true),
        with("without graphs", &|s| {
            (s.crowd, s.path) = (true, DecodePath::Eager);
        }),
        with("from the cache", &|s| s.again = true),
        with("preempted", &|s| s.blocks = Some(blocks)),
        with("3 drafts", &|s| s.drafts = 3),
        with("7 drafts", &|s| (s.drafts, s.crowd) = (7, true)),
        with("15 drafts", &|s| s.drafts = 15),
        with("15 drafts one at a time", &|s| {
            (s.drafts, s.alone) = (15, true);
        }),
        with("15 drafts beside others, in chunks of 77", &|s| {
            (s.drafts, s.crowd, s.chunk) = (15, true, 77);
        }),
        with("15 drafts from the cache", &|s| {
            (s.drafts, s.again) = (15, true);
        }),
        with("15 drafts, preempted", &|s| {
            (s.drafts, s.blocks) = (15, Some(blocks));
        }),
        with("15 drafts without graphs", &|s| {
            (s.drafts, s.path) = (15, DecodePath::Eager);
        }),
    ]
}

struct Ran {
    outputs: HashMap<u32, Vec<u32>>,
    book: Book,
    conflicts: u32,
    cached: u32,
    stats: eidola_engine::engine::Stats,
}

/// Ids of the other requests, and of the prompts asked a second time.
const OTHERS: u32 = 1000;
const AGAIN: u32 = 500;

fn run<D: MuseDevice>(
    ex: &Rc<RefCell<MuseCudaExecutor<D>>>,
    s: &Schedule,
    asks: &[Ask],
    others: &[Ask],
    texts: Vec<Vec<u32>>,
) -> Res<Ran> {
    use muse_exec::pair::{keyed, request};
    let mut spec = {
        let mut ex = ex.borrow_mut();
        ex.scrub_all().map_err(text)?;
        ex.set_decode_path(s.path).map_err(text)?;
        ex.spec().clone()
    };
    spec.max_draft_tokens = s.drafts;
    for g in &mut spec.kv_groups {
        g.num_blocks = s.blocks.map_or(g.num_blocks, |n| n.min(g.num_blocks));
    }
    let budget = spec.buckets.iter().map(|b| b.max_tokens).max();
    let sched = eidola_engine::engine::SchedulerConfig {
        max_batched_tokens: budget.ok_or("no buckets")?,
        max_seqs: spec.num_state_slots,
        ..muse_exec::pair::sched(s.chunk, s.drafts > 0)
    };
    let shared = Shared {
        ex: ex.clone(),
        spec,
    };
    let mut eng = Engine::new(Recorder::new(shared, digest, texts), sched).map_err(text)?;
    let mut outputs: HashMap<u32, Vec<u32>> = HashMap::new();
    let (mut cached, mut now) = (0, 0);
    let mut ask = |eng: &mut Engine<_>, a: &Ask, id: u32| -> Res<()> {
        outputs.insert(id, Vec::new());
        let key = a.4.ok_or("a request without a key")?;
        let r = request(id, a.1.clone(), a.2, a.3, keyed(key));
        eng.submit(r).map_err(|e| format!("{e:?}"))
    };
    let mut rounds: Vec<Vec<(&Ask, u32)>> = Vec::new();
    for a in asks {
        match rounds.last_mut() {
            Some(w) if !s.alone => w.push((a, a.0)),
            _ => rounds.push(vec![(a, a.0)]),
        }
    }
    if s.crowd {
        rounds[0].extend(others.iter().map(|a| (a, a.0)));
    }
    if s.again {
        rounds.push(asks.iter().map(|a| (a, a.0 + AGAIN)).collect());
    }
    let mut events = Vec::new();
    for round in rounds {
        for (a, id) in round {
            ask(&mut eng, a, id)?;
            events.extend(eng.step(now).map_err(text)?);
            now += 1;
        }
        while eng.unfinished() > 0 {
            events.extend(eng.step(now).map_err(text)?);
            now += 1;
        }
    }
    for e in events {
        let id = n32(usize::try_from(e.id).map_err(text)?);
        outputs.entry(id).or_default().extend(&e.tokens);
        if e.finish.is_some() && (AGAIN..OTHERS).contains(&id) {
            cached += e.cached_prompt_tokens;
        }
    }
    eng.flush().map_err(text)?;
    Ok(Ran {
        outputs,
        cached,
        stats: eng.stats(),
        conflicts: eng.executor().conflicts,
        book: eng.executor().book.clone(),
    })
}

fn reproduce<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    let l = load(o, None)?;
    let all = sequences(o)?;
    let ex = executor(o, &l, open(QwenProfile::Fast)?, false)?;
    let (max_len, block) = (ex.config().max_model_len, ex.config().block_size);
    let ex = Rc::new(RefCell::new(ex));
    let params = |i: u32| match i % 3 {
        0 => SamplingParams::greedy(),
        1 => SamplingParams::random(1.0, 40 + u64::from(i)).expect("params"),
        _ => SamplingParams::new(0.8, 40, 0.95, 0.0, 40 + u64::from(i)).expect("params"),
    };
    let cut = |i: u32, n: usize, key: u32, tokens: u32, skip: usize| -> Ask {
        // A text that is long enough, or any.
        let long: Vec<&Sequence> = all.iter().filter(|s| s.tokens.len() > skip + n).collect();
        let of = match long.len() {
            0 => &all[i as usize % all.len()].tokens,
            some => &long[i as usize % some].tokens,
        };
        let skip = skip.min(of.len() / 2);
        let n = n.min(of.len() - skip).min((max_len - tokens - 16) as usize);
        (i, of[skip..skip + n].to_vec(), params(i), tokens, Some(key))
    };
    let reply = o.number("tokens", 64)?;
    let lengths = [40, 700, 1500, 2040, 3000, 300, 1020, 90, 2500];
    let asks: Vec<Ask> = (0..)
        .zip(lengths)
        .map(|(i, n)| cut(i, n, i + 1, reply, 0))
        .collect();
    let others: Vec<Ask> = (0..40)
        .map(|i| {
            let mut a = cut(
                i,
                25 + 37 * (i as usize % 11),
                100 + i,
                40,
                200 + i as usize,
            );
            a.0 = OTHERS + i;
            a
        })
        .collect();
    // Blocks for the longest request and a little more.
    let longest = asks.iter().map(|a| n32(a.1.len())).max().unwrap_or(0) + reply + DRAFTS;
    let small = longest.div_ceil(block) * 3 / 2 + 8;
    let prompts: Vec<_> = asks.iter().chain(&others).map(|a| a.1.clone()).collect();
    let first = run(&ex, &PLAIN, &asks, &[], prompts.clone())?;
    if first.conflicts > 0 {
        return Err(format!(
            "{} prefixes with two logits, one at a time",
            first.conflicts
        ));
    }
    // A preempted request starts again past its prompt: its whole text tells its tokens.
    let mut texts = prompts;
    for a in &asks {
        let mut whole = a.1.clone();
        whole.extend(&first.outputs[&a.0]);
        texts.push(whole);
    }
    let (mut ran, mut failed) = (Vec::new(), Vec::new());
    for s in schedules(small) {
        if s.drafts > 0 && l.drafter.is_none() {
            continue;
        }
        let t = Instant::now();
        let r = run(&ex, &s, &asks, &others, texts.clone())?;
        let mut wrong = Vec::new();
        for a in &asks {
            for id in [a.0, a.0 + AGAIN] {
                if r.outputs
                    .get(&id)
                    .is_some_and(|out| *out != first.outputs[&a.0])
                {
                    wrong.push(format!("request {id} has other tokens"));
                }
            }
        }
        let compared = compare(&first.book, &r.book);
        match &compared {
            // A slot that starts past position 0 with too few tokens to know is skipped.
            Ok(n) if *n < first.book.len() * 9 / 10 => {
                wrong.push(format!("only {n} prefixes compared"));
            }
            Ok(_) => {}
            Err(e) => wrong.push(e.clone()),
        }
        if r.conflicts > 0 {
            wrong.push(format!("{} prefixes with two logits", r.conflicts));
        }
        if s.again && r.cached == 0 {
            wrong.push("nothing came from the cache".into());
        }
        if s.blocks.is_some() && r.stats.preemptions == 0 {
            wrong.push("nothing was preempted".into());
        }
        if s.drafts > 0 && r.stats.drafted == 0 {
            wrong.push("nothing was drafted".into());
        }
        eprintln!(
            "{}: {} in {:.0} s",
            s.name,
            if wrong.is_empty() {
                "ok".into()
            } else {
                format!("FAILED, {}", wrong.join("; "))
            },
            t.elapsed().as_secs_f64()
        );
        ran.push(json!({
            "schedule": s.name,
            "prefixes": compared.unwrap_or(0),
            "cached": r.cached,
            "preemptions": r.stats.preemptions,
            "drafted": r.stats.drafted,
            "accepted": r.stats.accepted,
            "steps": r.stats.forward_steps,
        }));
        if !wrong.is_empty() {
            failed.push(json!({"schedule": s.name, "wrong": wrong}));
        }
    }
    Ok(json!({"schedules": ran, "failed": failed}))
}

// ---- pace ----

fn pace<D: MuseDevice>(o: &Options, open: &dyn Fn(QwenProfile) -> Res<D>) -> Res<Value> {
    const STEPS: u32 = 40;
    let l = load(o, None)?;
    let all = sequences(o)?;
    let longest = all
        .iter()
        .max_by_key(|s| s.tokens.len())
        .ok_or("no sequences")?;
    let text = &longest.tokens;
    let mut ex = executor(o, &l, open(QwenProfile::Fast)?, false)?;
    let prompt = text.len().min(1000);
    let mut out = Vec::new();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for lanes in o.lanes()? {
        let mut w = Walk::default();
        let budget = (o.number("step-tokens", 2048)? / CHUNK).max(1) as usize;
        let t = Instant::now();
        for slots in (0..lanes).collect::<Vec<_>>().chunks(budget) {
            for (i, part) in text[..prompt].chunks(CHUNK as usize).enumerate() {
                let rows: Vec<Row> = (slots.iter())
                    .map(|&s| Row::prefill(s, n32(i) * CHUNK, part))
                    .collect();
                w.step(&mut ex, &rows, false)?;
            }
        }
        let prefill = ms(t);
        let mut decode = Vec::new();
        let widths: &[u32] = if l.drafter.is_some() {
            &[0, DRAFTS]
        } else {
            &[0]
        };
        let mut at = n32(prompt);
        for &k in widths {
            let mut took = Vec::new();
            for _ in 0..STEPS {
                let token = [text[at as usize % text.len()]];
                let rows: Vec<Row> = (0..lanes).map(|s| Row::greedy(s, at, &token, k)).collect();
                let t = Instant::now();
                w.step(&mut ex, &rows, false)?;
                took.push(ms(t));
                at += 1;
            }
            // The first step maps blocks.
            let mut rest = took.split_off(1);
            rest.sort_by(f64::total_cmp);
            decode.push(json!({
                "drafts": k,
                "ms_median": rest[rest.len() / 2],
                "ms_least": rest[0],
                "ms_most": rest[rest.len() - 1],
            }));
        }
        w.end(&mut ex)?;
        let tokens = lanes as usize * prompt;
        let line = json!({
            "lanes": lanes,
            "prefill_tokens": tokens,
            "prefill_ms": prefill,
            "decode": decode,
        });
        println!("{line}");
        out.push(line);
    }
    let stats = ex.decode_stats();
    Ok(json!({"pace": out, "replayed": stats.replay, "eager": stats.eager, "failed": []}))
}

// ---- main ----

fn phase<D: MuseDevice>(
    name: &str,
    o: &Options,
    open: &dyn Fn(QwenProfile) -> Res<D>,
) -> Res<Value> {
    match name {
        "needle" => needle(o, open),
        "layers" => layers(o, open),
        "score" => scores(o, open),
        "blocks" => blocks(o, open),
        "reproduce" => reproduce(o, open),
        "pace" => pace(o, open),
        _ => Err(format!("no phase {name}")),
    }
}

fn main_() -> Res<()> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("which phase?")?;
    let mut o = BTreeMap::new();
    while let Some(k) = args.next() {
        let k = k.strip_prefix("--").ok_or(format!("{k}: not an option"))?;
        let v = args.next().ok_or(format!("--{k} has no value"))?;
        o.insert(k.to_owned(), v);
    }
    let o = Options(o);
    let out = o.path("out")?;
    std::fs::create_dir_all(&out).map_err(text)?;
    let t = Instant::now();
    let mut result = if o.0.get("on").is_some_and(|v| v == "host") {
        let lib = muse_exec::library().ok_or("no host bodies")?;
        phase(&name, &o, &|p| {
            Ok(match p {
                QwenProfile::Exact => muse_exec::exact(&lib),
                QwenProfile::Fast => muse_exec::planning_fast(&lib),
            })
        })?
    } else {
        let kernels = KernelDir::new(o.path("kernels")?);
        phase(&name, &o, &|p| {
            CudaDevice::open(0, &kernels, p).map_err(text)
        })?
    };
    let seconds = t.elapsed().as_secs_f64();
    result["seconds"] = json!(seconds);
    let to = out.join(format!("{name}.json"));
    let partial = to.with_extension("partial");
    std::fs::write(&partial, serde_json::to_vec(&result).map_err(text)?).map_err(text)?;
    std::fs::rename(&partial, &to).map_err(text)?;
    let failed = result["failed"].as_array().map_or(1, Vec::len);
    let said = json!({"muse": name, "failed": failed, "seconds": seconds});
    println!("{said}");
    if failed > 0 {
        return Err(format!("{name}: {failed} failed, see {}", to.display()));
    }
    Ok(())
}

fn main() {
    if let Err(e) = main_() {
        eprintln!("FAILED: {e}");
        std::process::exit(1);
    }
}
