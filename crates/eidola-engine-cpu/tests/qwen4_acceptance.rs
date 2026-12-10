//! How often Qwen4's drafts are accepted on the released checkpoint, by proposal rule
//! (ignored: needs the whole checkpoint and a file of chat requests).
//!
//!     EIDOLA_QWEN4_DIR=<checkpoint> EIDOLA_QWEN4_REQUESTS=<requests.jsonl> \
//!         cargo test --release -p eidola-engine-cpu --test qwen4_acceptance \
//!         -- --ignored --nocapture
//!
//! Each line of the requests file is a JSON object whose `messages` is a chat
//! conversation; the first `EIDOLA_QWEN4_ACCEPT_PROMPTS` (32) are rendered with thinking
//! on and a generation prompt, and each generates `EIDOLA_QWEN4_ACCEPT_TOKENS` (512)
//! tokens, or up to its end-of-sequence token, at temperature 1, top-p 0.95 and top-k 20
//! with seed `1000 + i`, `EIDOLA_QWEN4_ACCEPT_JOBS` (4) prompts at a time. Every
//! checkpoint file is checked against its recorded upstream hash first.
//!
//! Under coupled acceptance a request's tokens are its undrafted sample, whatever its
//! drafts, and a draft at depth `j` counts only when the drafts before it were accepted,
//! that is, equal to the request's own tokens. So the target and the drafter run once
//! over each sampled sequence, the chain at every position fed the sequence's own
//! tokens, and every proposal rule is scored on the same rows:
//!
//! * `argmax`: the drafter's argmax;
//! * `shared draw`: `sampling::propose`, the drafter's own sample with the uniform the
//!   target's sample at that position uses;
//! * `other draw`: the drafter's own sample with an unrelated uniform (another seed);
//! * `shared at 1`: the shared draw at depth 1 and the argmax deeper;
//! * `ratio`: the expected acceptance of the ratio rule (a draft sampled from the
//!   drafter's distribution `q`, kept with probability `min(1, p / q)`): `Σ min(p, q)` at
//!   each depth, multiplied along the chain, on the same sequences.
//!
//! The rules' drafting rows are simulated step by step at three drafts (a step from the
//! last token `t` keeps its accepted drafts and one more token, and the next step starts
//! after them), from the first generated token to the last position whose three drafts
//! can be scored. Per depth: the share of rows that accepted at least that many drafts;
//! and the tokens a drafting row produces, with the standard error over prompts of its
//! difference from the argmax rule's. With `EIDOLA_QWEN4_ACCEPT_OUT` set, each prompt's
//! scored positions are written there as JSON lines.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_chat::ChatInput;
use eidola_engine_chat::qwen4::{EncodeOptions, Qwen4Tokenizer, encode};
use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::attention::AttentionState;
use eidola_engine_model::qwen4::{
    LogitRows, Qwen4ForwardOptions, Qwen4Model, Qwen4Weights, config_of,
};
use eidola_engine_model::safetensors::SEMANTIC_FILES;

const RECORDED: &str = include_str!("../../eidola-engine-model/golden/qwen4/upstream-sha256.json");

/// Drafts a row carries.
const K: usize = 3;

/// The rules scored by draw.
const RULES: [&str; 4] = ["argmax", "shared draw", "other draw", "shared at 1"];

fn env_or(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

fn model(dir: &Path) -> Qwen4Model {
    let store = WeightSet::open_dir(dir).unwrap();
    let recorded: serde_json::Value = serde_json::from_str(RECORDED).unwrap();
    let mut manifest = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if !name.ends_with(".safetensors") && !SEMANTIC_FILES.contains(&name.as_str()) {
            continue;
        }
        let digest = recorded["files"][&name]["sha256"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} is not a recorded file with a SHA-256"));
        manifest.insert(name, digest.to_owned());
    }
    store
        .verify_sha256(&manifest)
        .expect("every checkpoint file is the recorded upstream one");
    let store = Arc::new(store);
    let config = config_of(&store).unwrap();
    Qwen4Model::new(Qwen4Weights::load(store, config).unwrap())
}

/// One sequence's scored positions: at each step start `t`, the three drafts' rows.
struct Scored {
    /// Per position from the first generated token: per rule, whether the draft at each
    /// depth equals the sequence's token there.
    hits: Vec<[[bool; K]; 4]>,
    /// Per position: the ratio rule's `Σ min(p, q)` at each depth.
    overlap: Vec<[f64; K]>,
}

fn score(
    m: &Qwen4Model,
    tok: &Qwen4Tokenizer,
    messages: &str,
    seed: u64,
    max_tokens: usize,
) -> (usize, usize, Scored) {
    let sampleable = tok.vocab_size().min(m.config().vocab_size) as u32;
    let logits = |row: &[f32]| Logits::new(row, sampleable).as_slice().to_vec();
    let input = ChatInput::from_json(messages, None).unwrap();
    let options = EncodeOptions {
        add_generation_prompt: true,
        ..Default::default()
    };
    let prompt = tok
        .encode_prompt(&encode(&input, &options).unwrap(), usize::MAX)
        .unwrap()
        .unwrap();
    let params = SamplingParams::new(1.0, 20, 0.95, 0.0, seed).unwrap();
    let other = params.with_seed(seed ^ 0x9e37_79b9_7f4a_7c15);
    let n = prompt.len();

    // The target: the prompt, then one sampled token at a time. `target[i]` is the row at
    // position `n - 1 + i`, which the token at `n + i` is sampled from.
    let mut state = m.new_state();
    let last = Qwen4ForwardOptions {
        logits: LogitRows::Last,
        ..Default::default()
    };
    let out = m.forward(&mut state, &prompt, &last).unwrap();
    let mut streams = out.streams;
    let mut target = vec![out.logits.row(0).to_vec()];
    let mut tokens = prompt.clone();
    loop {
        let pos = tokens.len();
        let t = sampling::sample(
            Logits::new(target.last().unwrap(), sampleable),
            &params,
            pos as u64,
        );
        tokens.push(t);
        if tokens.len() - n >= max_tokens || tok.is_eos(t) {
            break;
        }
        let out = m.forward(&mut state, &[t], &last).unwrap();
        streams.data.extend_from_slice(&out.streams.data);
        streams.rows += 1;
        target.push(out.logits.row(0).to_vec());
    }
    let generated = tokens.len() - n;

    // The drafter's canonical rows through position `n - 1`, then at each position `t`
    // from `n` its row (draft 1, for `t + 1`) and the chain fed the sequence's tokens.
    let mut dstate = AttentionState::default();
    let rows: Vec<usize> = (0..n - 1).collect();
    m.mtp_forward(
        0,
        &mut dstate,
        0,
        &tokens[1..n],
        &streams.select_rows(&rows),
        &LogitRows::At(Vec::new()),
    )
    .unwrap();
    let mut scored = Scored {
        hits: Vec::new(),
        overlap: Vec::new(),
    };
    let end = tokens.len() - 1;
    for t in n..end {
        let first = m
            .mtp_forward(
                0,
                &mut dstate,
                t - 1,
                &[tokens[t]],
                &streams.select_rows(&[t - 1]),
                &LogitRows::Last,
            )
            .unwrap();
        if t + K > end {
            continue;
        }
        let mut chain = vec![first.logits.row(0).to_vec()];
        let mut prev = first.streams;
        let mut copy = dstate.clone();
        for i in 1..K {
            let step = m
                .mtp_forward(
                    0,
                    &mut copy,
                    t + i - 1,
                    &[tokens[t + i]],
                    &prev,
                    &LogitRows::Last,
                )
                .unwrap();
            chain.push(step.logits.row(0).to_vec());
            prev = step.streams;
        }
        let mut hits = [[false; K]; 4];
        let mut overlap = [0.0; K];
        for (j, q) in chain.iter().enumerate() {
            let pos = t + 1 + j;
            let want = tokens[pos];
            let q = logits(q);
            let ql = Logits::new(&q, sampleable);
            hits[0][j] = sampling::argmax(ql) == want;
            hits[1][j] = sampling::propose(ql, &params, pos as u64) == want;
            hits[2][j] = sampling::propose(ql, &other, pos as u64) == want;
            let p = sampling::processed_probs(Logits::new(&target[pos - n], sampleable), &params);
            let qp = sampling::processed_probs(ql, &params);
            overlap[j] = p.iter().zip(&qp).map(|(a, b)| a.min(*b)).sum();
        }
        hits[3] = [hits[1][0], hits[0][1], hits[0][2]];
        scored.hits.push(hits);
        scored.overlap.push(overlap);
    }
    (n, generated, scored)
}

/// Totals over sequences for one rule: drafting rows, rows accepting at least `d` drafts,
/// and tokens produced.
#[derive(Clone, Copy, Default)]
struct Steps {
    rows: u64,
    at_least: [u64; K],
    tokens: u64,
}

fn simulate(hits: &[[[bool; K]; 4]], rule: usize, into: &mut Steps) {
    let mut t = 0;
    while t < hits.len() {
        let a = hits[t][rule].iter().take_while(|h| **h).count();
        into.rows += 1;
        for d in into.at_least.iter_mut().take(a) {
            *d += 1;
        }
        into.tokens += a as u64 + 1;
        t += a + 1;
    }
}

#[test]
#[ignore = "needs the whole checkpoint and a requests file"]
fn draft_acceptance_by_proposal_rule() {
    let dir = PathBuf::from(std::env::var("EIDOLA_QWEN4_DIR").expect("set EIDOLA_QWEN4_DIR"));
    let requests = std::env::var("EIDOLA_QWEN4_REQUESTS").expect("set EIDOLA_QWEN4_REQUESTS");
    let count = env_or("EIDOLA_QWEN4_ACCEPT_PROMPTS", 32);
    let max_tokens = env_or("EIDOLA_QWEN4_ACCEPT_TOKENS", 512);
    let jobs = env_or("EIDOLA_QWEN4_ACCEPT_JOBS", 4);
    let began = Instant::now();
    let m = model(&dir);
    let tok = Qwen4Tokenizer::from_model_dir(&dir).unwrap();
    println!("[{:.0}s] model loaded", began.elapsed().as_secs_f64());
    let lines: Vec<String> = std::fs::read_to_string(&requests)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(count)
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            v["messages"].to_string()
        })
        .collect();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= lines.len() {
                        break;
                    }
                    let t0 = Instant::now();
                    let (n, generated, scored) =
                        score(&m, &tok, &lines[i], 1000 + i as u64, max_tokens);
                    println!(
                        "[{:.0}s] prompt {i}: {n} prompt tokens, {generated} generated, {} \
                         positions scored in {:.0} s",
                        began.elapsed().as_secs_f64(),
                        scored.hits.len(),
                        t0.elapsed().as_secs_f64()
                    );
                    results.lock().unwrap().push((i, scored));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.0);
    if let Ok(path) = std::env::var("EIDOLA_QWEN4_ACCEPT_OUT") {
        let mut out = String::new();
        for (i, s) in &results {
            let line = serde_json::json!({ "prompt": i, "hits": s.hits, "overlap": s.overlap });
            out.push_str(&line.to_string());
            out.push('\n');
        }
        std::fs::write(path, out).unwrap();
    }

    let positions: usize = results.iter().map(|r| r.1.hits.len()).sum();
    println!(
        "\n{} prompts, {positions} scored positions, k = {K}, temperature 1, top-p 0.95, \
         top-k 20",
        results.len()
    );
    println!(
        "rule          rows    depth 1  depth 2  depth 3  tokens/row  (per position: d1 d2 d3)"
    );
    let per_prompt = |r: usize| -> Vec<f64> {
        results
            .iter()
            .map(|(_, s)| {
                let mut steps = Steps::default();
                simulate(&s.hits, r, &mut steps);
                steps.tokens as f64 / steps.rows.max(1) as f64
            })
            .collect()
    };
    let base = per_prompt(0);
    for (r, name) in RULES.iter().enumerate() {
        let diffs: Vec<f64> = per_prompt(r)
            .iter()
            .zip(&base)
            .map(|(a, b)| a - b)
            .collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let var = diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>()
            / (diffs.len() as f64 - 1.0).max(1.0);
        let se = (var / diffs.len() as f64).sqrt();
        let mut steps = Steps::default();
        let mut chain = [0u64; K];
        for (_, s) in &results {
            simulate(&s.hits, r, &mut steps);
            for h in &s.hits {
                let a = h[r].iter().take_while(|x| **x).count();
                for c in chain.iter_mut().take(a) {
                    *c += 1;
                }
            }
        }
        let rows = steps.rows as f64;
        println!(
            "{name:<12} {:>6}    {:.3}    {:.3}    {:.3}    {:.3}       ({:.3} {:.3} {:.3})  \
             per prompt vs argmax {mean:+.3} ± {se:.3}",
            steps.rows,
            steps.at_least[0] as f64 / rows,
            steps.at_least[1] as f64 / rows,
            steps.at_least[2] as f64 / rows,
            steps.tokens as f64 / rows,
            chain[0] as f64 / positions as f64,
            chain[1] as f64 / positions as f64,
            chain[2] as f64 / positions as f64,
        );
    }
    let mut expect = [0.0f64; K];
    for (_, s) in &results {
        for o in &s.overlap {
            let mut run = 1.0;
            for (e, x) in expect.iter_mut().zip(o) {
                run *= x;
                *e += run;
            }
        }
    }
    let e: Vec<f64> = expect.iter().map(|x| x / positions as f64).collect();
    println!(
        "ratio (expected, per position): {:.3} {:.3} {:.3}, tokens/row {:.3}",
        e[0],
        e[1],
        e[2],
        1.0 + e.iter().sum::<f64>()
    );
    println!("[{:.0}s] done", began.elapsed().as_secs_f64());
}
