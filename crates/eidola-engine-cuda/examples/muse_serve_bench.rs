//! Muse Glimmer 1.5 served through the engine (dev-only): output rate and latency under the
//! workloads a reference serving stack is measured on, from token ids, with the real
//! scheduler, prefix cache and executor and no HTTP, tokeniser or chat layer.
//!
//!     muse_serve_bench --kernels <dir> --model <dir> --levels <json> --out <jsonl>
//!         [--drafter <dir> (--draft K | --draft-steps S)] [--seats N] [--step-tokens N]
//!         [--prefill-chunk N] [--max-len N] [--blocks N] [--window-blocks N] [--window-split N]
//!         [--decode-launch N]
//!         [--only name,…] [--on gpu|host]
//!
//! `--levels` is a list of runs, served in turn by one executor and engine:
//!
//! ```json
//! [{"name": "C64", "workload": "C", "concurrency": 64, "output": 256, "passes": 1,
//!   "temperature": 1.0, "top_p": 0.95, "top_k": 64,
//!   "items": [{"seed": 1, "first": [ids], "later": [[ids], …]}, …]}]
//! ```
//!
//! `--draft-steps` has the draft width follow the load, by steps such as `7:6-8,3:48-64,0`
//! (`eidola_common::engine_deployment::DraftSteps`); `default` names the steps a deployment
//! starts from. A level with `"loads": [n, …]` moves its load: its requests are served in
//! as many equal parts, at most `n` conversations at once in each.
//!
//! An item is a conversation: its first prompt, then for each later turn the prompt so far,
//! the tokens generated and the turn's own, one turn of an item in flight at a time and at
//! most `concurrency` items. Turn `t` samples with `seed + t`. Every request generates
//! `output` tokens, whatever they are. Each pass over the items has cache keys of its own,
//! so none finds another's prefixes. A level complete in `--out` already is not run again,
//! one that was cut short is, and its new line takes the old one's place. `--only` runs the
//! levels named.
//!
//! Each run is a line of `--out`. `outputs` digests every generated token by item and turn:
//! a run's tokens do not depend on the draft width, the seats or the step's size, so lines
//! of one level under other settings have the same one. A run that did not generate every
//! token it should is a failure: its line says `"complete": false`.

#[path = "../tests/muse_exec/mod.rs"]
mod muse_exec;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use eidola_engine::engine::{
    CacheScope, DRAFT_DEPTHS, Engine, FinishReason, Request, SchedulerConfig,
};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::{BootKey, CacheKey, SaltDeriver};
use eidola_engine::spec::{Bucket, DraftSteps};
use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::muse::cuda::CudaDevice;
use eidola_engine_cuda::muse::executor::{CudaGraphs, DECODE_LAUNCH};
use eidola_engine_cuda::muse::{MuseCudaExecutor, MuseCudaExecutorConfig, MuseDevice};
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{load_drafter, model_of};
use serde_json::{Value, json};

type Res<T> = Result<T, String>;

/// Positions a block.
const BLOCK: u32 = 16;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

struct Options(BTreeMap<String, String>);

const KNOWN: [&str; 17] = [
    "kernels",
    "model",
    "levels",
    "out",
    "drafter",
    "draft",
    "draft-steps",
    "seats",
    "step-tokens",
    "prefill-chunk",
    "max-len",
    "blocks",
    "window-blocks",
    "window-split",
    "decode-launch",
    "only",
    "on",
];

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Res<Options> {
        let mut o = BTreeMap::new();
        while let Some(k) = args.next() {
            let k = (k.strip_prefix("--").filter(|k| KNOWN.contains(k)))
                .ok_or(format!("{k}: not an option"))?;
            let v = args.next().ok_or(format!("--{k} has no value"))?;
            o.insert(k.to_owned(), v);
        }
        Ok(Options(o))
    }
    fn path(&self, name: &str) -> Res<PathBuf> {
        (self.0.get(name).map(PathBuf::from)).ok_or(format!("--{name} is missing"))
    }
    fn number(&self, name: &str, default: u32) -> Res<u32> {
        match self.0.get(name) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|e| format!("--{name} {v}: {e}")),
        }
    }
}

struct Item {
    seed: u64,
    first: Vec<u32>,
    later: Vec<Vec<u32>>,
}

struct Level {
    name: String,
    workload: String,
    concurrency: usize,
    /// The most conversations at once in each equal part of the requests; the
    /// concurrency throughout where the level names none.
    loads: Vec<usize>,
    output: u32,
    passes: usize,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    items: Vec<Item>,
}

fn whole(v: &Value, what: &str) -> Res<u64> {
    v[what].as_u64().ok_or(format!("{what}: not a count"))
}

fn ids(v: &Value) -> Res<Vec<u32>> {
    (v.as_array().ok_or("not a list")?.iter())
        .map(|t| (t.as_u64().and_then(|t| u32::try_from(t).ok())).ok_or("not an id".into()))
        .collect()
}

fn level(v: &Value) -> Res<Level> {
    let name = v["name"].as_str().ok_or("a level without a name")?;
    // Sampling parameters, which f32 holds as the file writes them.
    #[allow(clippy::cast_possible_truncation)]
    let real = |k: &str| (v[k].as_f64().map(|x| x as f32)).ok_or(format!("{name}: {k}"));
    let count = |k: &str| whole(v, k).and_then(|n| usize::try_from(n).map_err(text));
    let items = (v["items"].as_array().ok_or("a level without items")?.iter())
        .map(|i| {
            let later = i["later"].as_array().ok_or("an item's later turns")?;
            Ok(Item {
                seed: whole(i, "seed")?,
                first: ids(&i["first"])?,
                later: later.iter().map(ids).collect::<Res<_>>()?,
            })
        })
        .collect::<Res<Vec<_>>>()?;
    let concurrency = count("concurrency")?;
    let loads = match v["loads"].as_array() {
        None => vec![concurrency],
        Some(l) => (l.iter())
            .map(|n| n.as_u64().and_then(|n| usize::try_from(n).ok()))
            .collect::<Option<Vec<_>>>()
            .filter(|l| !l.is_empty() && l.iter().all(|n| (1..=concurrency).contains(n)))
            .ok_or(format!("{name}: loads of 1 to its concurrency"))?,
    };
    let l = Level {
        name: name.to_owned(),
        workload: v["workload"].as_str().unwrap_or(name).to_owned(),
        concurrency,
        loads,
        output: u32::try_from(whole(v, "output")?).map_err(text)?,
        passes: count("passes")?,
        temperature: real("temperature")?,
        top_p: real("top_p")?,
        top_k: u32::try_from(whole(v, "top_k")?).map_err(text)?,
        items,
    };
    if l.concurrency == 0 || l.passes == 0 || l.items.is_empty() || l.output == 0 {
        return Err(format!("{name}: nothing to run"));
    }
    Ok(l)
}

impl Level {
    /// Conversations at once after `done` requests of `all`.
    fn load(&self, done: usize, all: usize) -> usize {
        self.loads[(done * self.loads.len() / all.max(1)).min(self.loads.len() - 1)]
    }

    /// The most positions one of its sequences reaches.
    fn longest(&self) -> usize {
        let out = self.output as usize;
        (self.items.iter())
            .map(|i| i.first.len() + out + i.later.iter().map(|t| t.len() + out).sum::<usize>())
            .max()
            .unwrap_or(0)
    }
}

/// A turn to submit, or in flight.
struct Turn {
    item: usize,
    turn: usize,
    prompt: Vec<u32>,
    submitted: f64,
    first: Option<f64>,
    last: f64,
    tokens: Vec<u32>,
    finish: Option<FinishReason>,
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    // A rank within the list.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let i = (q * v.len() as f64) as usize;
    v.get(i.min(v.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0)
}

fn unix() -> f64 {
    (SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)).map_or(0.0, |d| d.as_secs_f64())
}

/// Serves `l`; `id` counts requests and `now` steps over every level.
fn run<D: MuseDevice>(
    eng: &mut Engine<MuseCudaExecutor<D>>,
    l: &Level,
    (id, now): (&mut u64, &mut u64),
) -> Res<Value> {
    let deriver = SaltDeriver::with_boot_key(BootKey::from_bytes([7; 32]));
    let scope = *id;
    let turn = |item: usize, turn: usize, prompt: Vec<u32>| Turn {
        item,
        turn,
        prompt,
        submitted: 0.0,
        first: None,
        last: 0.0,
        tokens: Vec::new(),
        finish: None,
    };
    let of = |item: usize| &l.items[item % l.items.len()];
    let mut queue: VecDeque<Turn> = (0..l.passes * l.items.len())
        .map(|i| turn(i, 0, of(i).first.clone()))
        .collect();
    let (core0, path0) = (eng.stats(), eng.executor().decode_stats());
    let apart0 = eng.executor().apart_steps();
    let (mut live, mut done) = (HashMap::<u64, Turn>::new(), Vec::<Turn>::new());
    let (mut steps, mut gaps) = (Vec::new(), Vec::new());
    let turns: usize = l.items.iter().map(|i| 1 + i.later.len()).sum();
    let mut widths = BTreeMap::<u32, (u64, f64, usize)>::new();
    let (mut width, mut switches) = (None, 0u64);
    let (began, t0) = (unix(), Instant::now());
    while !queue.is_empty() || !live.is_empty() {
        while live.len() < l.load(done.len(), turns * l.passes)
            && let Some(mut t) = queue.pop_front()
        {
            let seed = of(t.item).seed + t.turn as u64;
            let sampling =
                SamplingParams::new(l.temperature, l.top_k, l.top_p, 0.0, seed).map_err(|e| e.0)?;
            let mut key = [1u8; 32];
            key[..8].copy_from_slice(&(scope + t.item as u64).to_le_bytes());
            t.submitted = t0.elapsed().as_secs_f64();
            eng.submit(Request {
                id: *id,
                prompt: t.prompt.clone(),
                sampling,
                max_tokens: l.output,
                required_cached_tokens: 0,
                generated_spans: Vec::new(),
                resumed_prompt_tokens: 0,
                stop_token_ids: Vec::new(),
                cache: CacheScope::Keyed(deriver.lineage(&CacheKey::from_bytes(key))),
            })
            .map_err(|e| format!("{e:?}"))?;
            live.insert(*id, t);
            *id += 1;
        }
        let t = Instant::now();
        let events = eng.step(*now).map_err(|e| e.0.to_string())?;
        *now += 1;
        let took = t.elapsed().as_secs_f64();
        steps.push(took);
        let now_at = eng.draft_width();
        switches += u64::from(width.replace(now_at).is_some_and(|w| w != now_at));
        let at_width = widths.entry(now_at).or_default();
        at_width.0 += 1;
        at_width.1 += took;
        at_width.2 += events.iter().map(|e| e.tokens.len()).sum::<usize>();
        let at = t0.elapsed().as_secs_f64();
        for e in events {
            let t = live.get_mut(&e.id).ok_or("an unknown request")?;
            if !e.tokens.is_empty() {
                match t.first {
                    Some(_) => gaps.push(at - t.last),
                    None => t.first = Some(at),
                }
                t.last = at;
                t.tokens.extend(&e.tokens);
            }
            if let Some(finish) = e.finish {
                let mut t = live.remove(&e.id).ok_or("an unknown request")?;
                t.finish = Some(finish);
                if let Some(more) = of(t.item).later.get(t.turn) {
                    let prompt = [&t.prompt[..], &t.tokens, more].concat();
                    // The conversation goes on before another begins.
                    queue.push_front(turn(t.item, t.turn + 1, prompt));
                }
                done.push(t);
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    done.sort_by_key(|t| (t.item, t.turn));
    let complete = done.len() == turns * l.passes
        && (done.iter())
            .all(|t| t.finish == Some(FinishReason::Length) && t.tokens.len() == l.output as usize);
    let bytes: Vec<u8> = (done.iter().flat_map(|t| &t.tokens))
        .flat_map(|t| t.to_le_bytes())
        .collect();
    let (core, path) = (eng.stats(), eng.executor().decode_stats());
    let depths = eng.executor().config().draft_tokens as usize;
    let by = |a: &[u64], b: &[u64]| -> Vec<u64> {
        let n = depths.min(DRAFT_DEPTHS);
        a.iter().zip(b).take(n).map(|(a, b)| a - b).collect()
    };
    let (drafted, accepted) = (core.drafted - core0.drafted, core.accepted - core0.accepted);
    let generated = core.generated_tokens - core0.generated_tokens;
    // A row's tokens a step: those of its step, accepted drafts and the one after them.
    let own = generated.saturating_sub(accepted);
    let output: usize = done.iter().map(|t| t.tokens.len()).sum();
    let input: usize = done.iter().map(|t| t.prompt.len()).sum();
    let mut ttft: Vec<f64> = (done.iter())
        .map(|t| t.first.unwrap_or(wall) - t.submitted)
        .collect();
    let mut rate: Vec<f64> = (done.iter())
        .filter_map(|t| {
            let first = t.first?;
            (t.last > first).then(|| (t.tokens.len() - 1) as f64 / (t.last - first))
        })
        .collect();
    let decode = pct(&mut rate, 0.5);
    Ok(json!({
        "name": l.name, "workload": l.workload, "concurrency": l.concurrency,
        "complete": complete, "requests": done.len(), "began": began, "wall_seconds": wall,
        "output_tokens": output, "input_tokens": input,
        "output_tokens_per_second": output as f64 / wall,
        "input_tokens_per_second": input as f64 / wall,
        "ttft_median": pct(&mut ttft, 0.5), "ttft_p90": pct(&mut ttft, 0.9),
        "decode_median": decode, "decode_p10": pct(&mut rate, 0.1),
        "ms_per_token_median": if decode > 0.0 { 1e3 / decode } else { 0.0 },
        "gap_median_ms": 1e3 * pct(&mut gaps, 0.5), "gap_p99_ms": 1e3 * pct(&mut gaps, 0.99),
        "steps": steps.len(), "step_seconds": steps.iter().sum::<f64>(),
        "step_median_ms": 1e3 * pct(&mut steps, 0.5),
        "rows_a_step": (core.step_rows - core0.step_rows) as f64
            / (core.forward_steps - core0.forward_steps).max(1) as f64,
        "eager": path.eager - path0.eager, "direct": path.direct - path0.direct,
        "replay": path.replay - path0.replay,
        "apart": eng.executor().apart_steps() - apart0,
        "preemptions": core.preemptions - core0.preemptions,
        "prefill_tokens": core.prefill_tokens - core0.prefill_tokens,
        "prefix_hit_tokens": core.prefix_hit_tokens - core0.prefix_hit_tokens,
        "prefix_miss_tokens": core.prefix_miss_tokens - core0.prefix_miss_tokens,
        "drafted": drafted, "accepted": accepted,
        "loads": l.loads, "width_switches": switches,
        "by_width": (widths.iter())
            .map(|(w, (steps, seconds, tokens))| (w.to_string(), json!({
                "steps": steps, "seconds": seconds, "tokens": tokens,
            })))
            .collect::<serde_json::Map<_, _>>(),
        "tokens_a_row_step": generated as f64 / own.max(1) as f64,
        "drafted_by_depth": by(&core.drafted_by_depth, &core0.drafted_by_depth),
        "accepted_by_depth": by(&core.accepted_by_depth, &core0.accepted_by_depth),
        "outputs": eidola_engine_kernels::sha256_hex(&bytes),
    }))
}

fn serve<D: MuseDevice>(o: &Options, dev: D, mut levels: Vec<Level>) -> Res<()> {
    let out = o.path("out")?;
    let mut lines: Vec<Value> = match std::fs::read_to_string(&out) {
        Ok(s) => (s.lines().map(|l| serde_json::from_str(l).map_err(text))).collect::<Res<_>>()?,
        Err(_) => Vec::new(),
    };
    let longest = levels.iter().map(Level::longest).max().unwrap_or(0);
    let ran = |l: &Level, h: &Value| h["name"] == l.name.as_str() && h["complete"] == json!(true);
    levels.retain(|l| !lines.iter().any(|h| ran(l, h)));
    if levels.is_empty() {
        return Ok(());
    }
    let seats = levels.iter().map(|l| l.concurrency).max().unwrap_or(1);
    let seats = o.number("seats", u32::try_from(seats).map_err(text)?)?;
    let step_tokens = o.number("step-tokens", 2048)?;
    let draft_steps = match o.0.get("draft-steps").map(String::as_str) {
        None => None,
        Some("default") => Some(DraftSteps::default()),
        Some(s) => Some(DraftSteps::parse(s).map_err(|e| format!("--draft-steps {s}: {e}"))?),
    };
    let draft = match &draft_steps {
        None => o.number("draft", 0)?,
        Some(_) if o.0.contains_key("draft") => {
            return Err("--draft beside --draft-steps, which name the widths".into());
        }
        Some(steps) => steps.widest(),
    };
    let max_len = u32::try_from(longest.next_multiple_of(1024)).map_err(text)?;
    let max_len = o.number("max-len", max_len)?;
    let t = Instant::now();
    let store = Arc::new(WeightSet::open_dir(&o.path("model")?).map_err(text)?);
    let model = Arc::new(model_of(store, Ok).map_err(text)?);
    let drafter = match draft {
        0 => None,
        _ => Some(load_drafter(&o.path("drafter")?, &model).map_err(text)?),
    };
    let bucket = |max_seqs| Bucket {
        max_seqs,
        max_tokens: step_tokens,
    };
    let mut buckets: Vec<Bucket> = [1, 8, 64, 128, 256]
        .into_iter()
        .filter(|&s| s < seats)
        .map(bucket)
        .collect();
    buckets.push(bucket(seats));
    let window_split = match o.number("window-split", 0)? {
        0 => None,
        keys => Some(keys),
    };
    let decode_launch = match o.number("decode-launch", DECODE_LAUNCH)? {
        0 => None,
        rows => Some(rows),
    };
    let blocks = o.number("blocks", seats * max_len.div_ceil(BLOCK) + 64)?;
    let cfg = MuseCudaExecutorConfig {
        block_size: BLOCK,
        num_blocks: blocks,
        window_blocks: o.number("window-blocks", blocks)?,
        host_blocks: 0,
        window_host_blocks: 0,
        num_state_slots: seats,
        max_model_len: max_len,
        buckets,
        draft_tokens: draft,
        draft_steps: draft_steps.clone(),
        sampleable_vocab_size: u32::try_from(model.config().vocab_size).map_err(text)?,
        window_split,
        decode_launch,
        graphs: CudaGraphs::On,
    };
    let settings = json!({
        "draft": draft, "draft_steps": draft_steps.map(|s| s.to_string()),
        "seats": seats, "step_tokens": step_tokens,
        "prefill_chunk": o.number("prefill-chunk", 512)?, "max_len": max_len,
        "blocks": cfg.num_blocks, "window_blocks": cfg.window_blocks,
        "window_split": window_split, "decode_launch": decode_launch,
    });
    let ex = MuseCudaExecutor::new(dev, &model, drafter.as_ref(), cfg).map_err(text)?;
    eprintln!("the executor is up in {:.0} s", t.elapsed().as_secs_f64());
    let sched = SchedulerConfig {
        max_batched_tokens: step_tokens,
        max_seqs: seats,
        max_prefill_chunk: o.number("prefill-chunk", 512)?,
        eos_token_ids: Vec::new(),
        speculative: draft > 0,
        cache: CachePolicy::default(),
        sweep_interval_ms: 1000,
    };
    let mut eng = Engine::new(ex, sched).map_err(text)?;
    let (mut id, mut now, mut cut) = (0, 0, Vec::new());
    for l in &levels {
        let mut line = run(&mut eng, l, (&mut id, &mut now))?;
        line["settings"] = settings.clone();
        println!("{line}");
        if line["complete"] != json!(true) {
            cut.push(l.name.clone());
        }
        lines.retain(|h| h["name"] != line["name"]);
        lines.push(line);
        let partial = out.with_extension("partial");
        let all: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(&partial, all).map_err(text)?;
        std::fs::rename(&partial, &out).map_err(text)?;
    }
    eng.flush().map_err(|e| e.0.to_string())?;
    if !cut.is_empty() {
        return Err(format!("requests cut short in {cut:?}"));
    }
    Ok(())
}

fn levels(path: &Path, only: Option<&String>) -> Res<Vec<Level>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_json::from_slice(&bytes).map_err(text)?;
    let mut all = (v.as_array().ok_or("levels: not a list")?.iter())
        .map(level)
        .collect::<Res<Vec<_>>>()?;
    if let Some(only) = only {
        let names: Vec<&str> = only.split(',').collect();
        if let Some(n) = names.iter().find(|n| !all.iter().any(|l| l.name == **n)) {
            return Err(format!("no level {n}"));
        }
        all.retain(|l| names.contains(&l.name.as_str()));
    }
    Ok(all)
}

fn main_() -> Res<()> {
    let o = Options::parse(std::env::args().skip(1))?;
    let levels = levels(&o.path("levels")?, o.0.get("only"))?;
    if o.0.get("on").is_some_and(|v| v == "host") {
        let lib = muse_exec::library().ok_or("no host bodies")?;
        return serve(&o, muse_exec::planning_fast(&lib), levels);
    }
    let kernels = KernelDir::new(o.path("kernels")?);
    let dev = CudaDevice::open(0, &kernels, QwenProfile::Fast).map_err(text)?;
    serve(&o, dev, levels)
}

fn main() {
    if let Err(e) = main_() {
        eprintln!("FAILED: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level that was cut short fails its run, and every later one until it is complete:
    /// it runs again, and its new line takes the old one's place. A complete one stays as it
    /// is.
    #[test]
    fn a_level_cut_short_runs_again() {
        let Some(lib) = muse_exec::library() else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("muse-serve-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, out) = (dir.join("levels.json"), dir.join("out.jsonl"));
        // 40 tokens of prompt, and 8 or 40 to generate: a model of 64 positions ends the
        // second early.
        let prompt: Vec<u32> = (10..50).collect();
        let level = |name: &str, output: u32| {
            json!({
                "name": name, "concurrency": 1, "output": output, "passes": 1,
                "temperature": 0.0, "top_p": 1.0, "top_k": 0,
                "items": [{"seed": 1, "first": prompt, "later": []}],
            })
        };
        std::fs::write(
            &path,
            json!([level("short", 8), level("long", 40)]).to_string(),
        )
        .unwrap();
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../eidola-engine-model/tests/fixtures/muse_tiny_d128"
        );
        let serve_at = |max_len: &str| {
            let given = [
                ("--model", model),
                ("--out", out.to_str().unwrap()),
                ("--max-len", max_len),
                ("--step-tokens", "64"),
            ];
            let o = Options::parse(
                given
                    .iter()
                    .flat_map(|(k, v)| [k.to_string(), v.to_string()]),
            );
            let dev = muse_exec::planning_fast(&lib);
            serve(&o.unwrap(), dev, levels(&path, None).unwrap())
        };
        let lines = || -> Vec<Value> {
            (std::fs::read_to_string(&out).unwrap().lines())
                .map(|l| serde_json::from_str(l).unwrap())
                .collect()
        };
        let complete = |v: &[Value]| -> Vec<(String, bool)> {
            (v.iter())
                .map(|l| {
                    let name = l["name"].as_str().unwrap().to_owned();
                    (name, l["complete"].as_bool().unwrap())
                })
                .collect()
        };
        let cut = [("short".to_owned(), true), ("long".to_owned(), false)];

        assert!(serve_at("64").unwrap_err().contains("long"));
        let first = lines();
        assert_eq!(complete(&first), cut);
        // The same again is the same failure, not a pass.
        assert!(serve_at("64").unwrap_err().contains("long"));
        assert_eq!(complete(&lines()), cut);
        // With room for it, its line is replaced, and the complete one's is the first run's.
        serve_at("128").unwrap();
        let last = lines();
        assert_eq!(complete(&last), cut.map(|(n, _)| (n, true)));
        assert_eq!(last[0], first[0]);
        // And now nothing is left to run.
        serve_at("128").unwrap();
        assert_eq!(lines(), last);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
