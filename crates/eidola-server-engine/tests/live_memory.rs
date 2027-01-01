//! The host memory a live request keeps once it is prepared, measured.
//!
//! A request holds its preparation slot only while its body is read, parsed and its
//! prompt rendered and tokenized; from then until its last token it keeps what
//! `eidola_common::engine_deployment::live_request_bytes` reserves for it, and each part
//! of that is held here to its measure with a counting allocator:
//!
//! - its output's reading ([`pipeline::Decoder`]), which keeps text that may still be
//!   needed (a tool call's text until the call closes, MiMo's continuation texts), and
//!   the chunks that give it out, encoded and queued for their frames: at most
//!   [`Shape::output_bytes_per_token`] a token, over every format's parse (plain text,
//!   reasoning and content, a call closed and a call cut off by the response's end) and
//!   the costliest token of each tokenizer (the longest, the longest once escaped as
//!   JSON, the longest once decoded with replacement characters, the longest once a
//!   call's arguments are escaped and framed), at a count just past a buffer's doubling.
//!   An items response is held to the same: its items, the ids it was generated in and
//!   the check made of them when it ends are all part of it;
//! - what the prepared request keeps beside its prompt ids (its tool schemas, stop
//!   sequences and sampling): [`LIVE_PER_BODY_BYTE`] a byte of its body and
//!   [`LIVE_PER_VALUE_BYTES`] a JSON value, over bodies of tools up to the body cap;
//! - the engine's record of it (its prompt and its tokens, grown one at a time, and the
//!   prompt ids the prepared request carries in): [`LIVE_IDS_PER_POSITION`] a position of
//!   the window.
//!
//! [`Shape::output_bytes_per_token`]: eidola_common::architecture::Shape::output_bytes_per_token
//! [`LIVE_PER_BODY_BYTE`]: eidola_common::engine_deployment::LIVE_PER_BODY_BYTE
//! [`LIVE_PER_VALUE_BYTES`]: eidola_common::engine_deployment::LIVE_PER_VALUE_BYTES
//! [`LIVE_IDS_PER_POSITION`]: eidola_common::engine_deployment::LIVE_IDS_PER_POSITION
mod common;
#[path = "../../eidola-engine-chat/tests/support/counting.rs"]
mod counting;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use counting::{CURRENT, PEAK};
use eidola_common::architecture::Architecture;
use eidola_common::engine_deployment::{
    LIVE_IDS_PER_POSITION, LIVE_PER_BODY_BYTE, LIVE_PER_VALUE_BYTES, caps,
};
use eidola_common::engine_protocol::{
    GATEWAY_MAX_REQUEST_BODY_BYTES, MAX_COMPLETION_TOKENS, STREAM_CADENCE, check_request_json,
};
use eidola_common::stream_shape::{Framer, StreamEvent};
use eidola_engine::engine::FinishReason as EngineFinish;
use eidola_engine::engine::{CacheScope, Request, SchedulerConfig};
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec};
use eidola_engine::sampling::SamplingParams;
use eidola_engine::secret::SaltDeriver;
use eidola_server_engine::api::parse_request;
use eidola_server_engine::http::{ResponseMeta, delta_event};
use eidola_server_engine::items::{self, Answer};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::pipeline::{self, Decoder};
use eidola_server_engine::replay::{CHECKED_BYTES_PER_TOKEN, Checked};
use eidola_server_engine::worker::{self, Admission, Output};

// All measurements in this binary share one allocator's counters: every test holds this
// lock, so none allocates while another measures.
static MEASUREMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

type Load = fn() -> Arc<LoadedModel>;

/// Every served format's dev model and the architecture whose shape budgets it.
fn models() -> [(&'static str, Load, Architecture); 5] {
    [
        ("mimo", common::loaded, Architecture::MimoV26Flash),
        (
            "deepseek",
            common::deepseek_loaded,
            Architecture::DeepSeekV41Flash,
        ),
        ("qwen", common::qwen_loaded, Architecture::Qwen38Dense27B),
        ("qwen35", common::qwen35_loaded, Architecture::Qwen35Dense2B),
        ("qwen4", common::qwen4_loaded, Architecture::Qwen4Moe35BA3B),
    ]
}

/// A tool to call, so every format parses calls.
const TOOLS: &str = r#"[{"type":"function","function":{"name":"run","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}]"#;

fn body(tools: &str) -> String {
    format!(
        r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{{"role":"user","content":"hi"}}],"tools":{tools}}}"#
    )
}

/// The model's ordinary tokens' texts, by id.
fn ordinary_tokens(model: &LoadedModel) -> Vec<(u32, Vec<u8>)> {
    match model.codec() {
        Codec::Qwen4(tokenizer) => (0..u32::MAX)
            .map_while(|id| tokenizer.token_bytes(id).map(|b| (id, b.to_vec())))
            .filter(|(id, _)| !tokenizer.is_special(*id))
            .collect(),
        Codec::Text { tokenizer: t, .. } => (0..t.vocab_size() as u32)
            .filter(|&id| !t.is_added(id))
            .filter_map(|id| t.token_bytes(id).map(|b| (id, b.to_vec())))
            .collect(),
    }
}

/// The costliest tokens to keep: the longest, the longest escaped as JSON, the longest
/// decoded with replacement characters, and the longest once a call's arguments are
/// escaped and framed.
fn costly_tokens(model: &LoadedModel) -> Vec<(u32, usize)> {
    let tokens = ordinary_tokens(model);
    let longest = |cost: &dyn Fn(&[u8]) -> usize| {
        tokens
            .iter()
            .map(|(id, b)| (*id, cost(b)))
            .max_by_key(|&(id, c)| (c, std::cmp::Reverse(id)))
            .unwrap()
    };
    let lossy = |b: &[u8]| String::from_utf8_lossy(b).len();
    let escaped = |b: &[u8]| {
        serde_json::to_string(&String::from_utf8_lossy(b))
            .unwrap()
            .len()
            - 2
    };
    // A call's argument text once in its arguments (Python's `json.dumps`, which escapes
    // control characters as `\u00XX`) and again in the chunk that gives it out.
    let framed = |b: &[u8]| {
        String::from_utf8_lossy(b)
            .chars()
            .map(|c| match c {
                '"' | '\\' => 4,
                '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 3,
                c if (c as u32) < 0x20 => 7,
                c => c.len_utf8(),
            })
            .sum()
    };
    let mut ids = vec![
        longest(&|b: &[u8]| b.len()),
        longest(&escaped),
        longest(&lossy),
        longest(&framed),
    ];
    ids.sort();
    ids.dedup_by_key(|(id, _)| *id);
    ids
}

/// The ids that open a call of `run` with its `cmd` parameter, after the reasoning.
fn call_opening(name: &str, model: &LoadedModel) -> Vec<u32> {
    let text = match name {
        "deepseek" => {
            "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">"
        }
        "mimo" => "</think><tool_call><function=run><parameter=cmd>",
        _ => "</think>\n\n<tool_call>\n<function=run>\n<parameter=cmd>\n",
    };
    encode(model, text)
}

/// The ids that close that call.
fn call_closing(name: &str, model: &LoadedModel) -> Vec<u32> {
    let text = match name {
        "deepseek" => "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        "mimo" => "</parameter></function></tool_call>",
        _ => "\n</parameter>\n</function>\n</tool_call>",
    };
    encode(model, text)
}

fn encode(model: &LoadedModel, text: &str) -> Vec<u32> {
    match model.codec() {
        Codec::Qwen4(tokenizer) => tokenizer.encode_with_specials(text).unwrap(),
        Codec::Text { tokenizer, .. } => tokenizer.encode(text).unwrap(),
    }
}

/// The most a decoder holds at once over `n` repeats of each costly token after each
/// opening, per token.
fn output_peaks(n_text_bytes: usize) {
    let _measurement = MEASUREMENT.lock().unwrap_or_else(|p| p.into_inner());
    let salts = SaltDeriver::new();
    let meta = ResponseMeta {
        id: "chatcmpl-0".into(),
        created: 0,
        model: "m".into(),
        prompt_tokens: 1,
    };
    for (name, load, arch) in models() {
        let model = load();
        let budget = arch.devices()[0].output_bytes_per_token;
        for (token, cost) in costly_tokens(&model) {
            // Just past a doubling of the text a buffer holds, where it is twice what it
            // needs.
            let n = (n_text_bytes.next_power_of_two() / cost.max(1)) + 1;
            for (shape, opening, closing, finish) in [
                ("plain", Vec::new(), Vec::new(), EngineFinish::Length),
                (
                    "content",
                    encode(&model, "</think>"),
                    Vec::new(),
                    EngineFinish::Length,
                ),
                (
                    "call",
                    call_opening(name, &model),
                    call_closing(name, &model),
                    EngineFinish::Stop,
                ),
                (
                    "cut",
                    call_opening(name, &model),
                    Vec::new(),
                    EngineFinish::Length,
                ),
            ] {
                let req = parse_request(body(TOOLS).as_bytes(), "m").unwrap();
                let prepared =
                    pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req).unwrap();
                let ids: Vec<u32> = opening
                    .iter()
                    .copied()
                    .chain(std::iter::repeat_n(token, n))
                    .chain(closing.iter().copied())
                    .collect();
                let before = CURRENT.load(Ordering::SeqCst);
                PEAK.store(before, Ordering::SeqCst);
                let mut decoder =
                    Decoder::new(model.clone(), prepared.output, prepared.stop, "c".into());
                let mut framer = Framer::new(STREAM_CADENCE);
                let (mut calls, mut given) = (0, 0);
                let chunks = ids.chunks(4).count();
                for (i, chunk) in ids.chunks(4).enumerate() {
                    let last = i + 1 == chunks;
                    let step = decoder.push(chunk, last.then_some(finish)).unwrap();
                    // As the response's stream queues it: the chunk is encoded while the
                    // step is held, and waits in the framer for its frames.
                    if !step.delta.is_empty() {
                        let usage = serde_json::json!({"completion_tokens": i});
                        framer.push(&delta_event(&meta, &step.delta, usage));
                    }
                    calls += step.delta.tool_calls.len();
                    given += step.delta.content.len() + step.delta.reasoning_content.len();
                    drop(step);
                    while framer.backlog() > 0 {
                        drop(framer.frame());
                    }
                }
                let peak = PEAK.load(Ordering::SeqCst) - before;
                let per_token = peak as f64 / n as f64;
                println!("OUTPUT {name} {shape} token={token} cost={cost} n={n} {per_token:.1}");
                match shape {
                    "call" => assert_eq!(calls, 1, "{name}/{token}: the call is parsed"),
                    _ => assert!(given >= n, "{name}/{shape}/{token}: the text is given out"),
                }
                assert!(
                    peak as u64 <= budget * n as u64 + 64 * 1024,
                    "{name}/{shape}/{token}: {peak} > {budget} × {n}"
                );
                drop((decoder, framer));
                drop(prepared.request);

                let asked = items_body(TOOLS);
                let (req, answer_of) = items::parse_request(asked.as_bytes(), "m").unwrap();
                let prepared =
                    pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req).unwrap();
                let checked = Checked::new(&model, answer_of, &prepared.request.prompt).unwrap();
                let before = CURRENT.load(Ordering::SeqCst);
                PEAK.store(before, Ordering::SeqCst);
                let (read, checking) = item_output(&model, prepared, checked, &ids, finish);
                let peak = PEAK.load(Ordering::SeqCst) - before;
                println!(
                    "ITEMS {name} {shape} token={token} cost={cost} n={n} {:.1}, {:.1} checking",
                    read as f64 / n as f64,
                    checking as f64 / n as f64
                );
                assert!(
                    peak as u64 <= budget * n as u64 + 64 * 1024,
                    "items {name}/{shape}/{token}: {peak} > {budget} × {n}"
                );
                drop(ids);
            }
        }
    }
}

/// An items request with these tools.
fn items_body(tools: &str) -> String {
    let chat: serde_json::Value = serde_json::from_str(&body(tools)).unwrap();
    let mut tools = chat["tools"].clone();
    for tool in tools.as_array_mut().unwrap() {
        let mut function = tool["function"].take();
        function["type"] = "function".into();
        *tool = function;
    }
    serde_json::json!({
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
        "tools": tools,
    })
    .to_string()
}

/// Reads `ids` into an answer's items as their stream does, its events queued for their
/// frames and the ids kept, then checks it, a whole answer or not. Returns the most the
/// reading held, and the most the check did beside what was still held.
fn item_output(
    model: &Arc<LoadedModel>,
    prepared: pipeline::Prepared,
    mut checked: Checked,
    ids: &[u32],
    finish: EngineFinish,
) -> (usize, usize) {
    let start = CURRENT.load(Ordering::SeqCst);
    let mut decoder = Decoder::new(model.clone(), prepared.output, prepared.stop, "c".into());
    let mut framer = Framer::new(STREAM_CADENCE);
    let mut answer = Answer::default();
    for (i, id) in ids.iter().enumerate() {
        let last = i + 1 == ids.len();
        let mut events = Vec::new();
        checked.sampled(&[*id]);
        let step = decoder.push(&[*id], last.then_some(finish)).unwrap();
        answer.push(step.delta, &mut events);
        if last {
            answer.finish(&mut events);
        }
        for event in &events {
            framer.push(&StreamEvent::Json(serde_json::to_string(event).unwrap()));
        }
        drop(events);
        while framer.backlog() > 0 {
            drop(framer.frame());
        }
    }
    let read = PEAK.load(Ordering::SeqCst) - start;
    drop(decoder);
    let held = CURRENT.load(Ordering::SeqCst);
    PEAK.store(held, Ordering::SeqCst);
    let items = answer.into_items();
    let replay = checked.replay(model, items, &|| false);
    let done = replay.map(|replay| serde_json::to_string(&replay).unwrap());
    if let Some(done) = done {
        framer.push(&StreamEvent::Json(done));
        while framer.backlog() > 0 {
            drop(framer.frame());
        }
    }
    let checking = PEAK.load(Ordering::SeqCst) - held;
    PEAK.fetch_max(start + read, Ordering::SeqCst);
    (read, checking)
}

/// An answer as dense as one that is checked may be, `tokens` long: reasoning and a
/// message, each the longest word of at most [`CHECKED_BYTES_PER_TOKEN`] over and over,
/// its tokens the tokenizer's own or, `split`, each run's first one in its bytes, which
/// makes the whole run's lengths part of its `replay`.
fn dense_answer(model: &LoadedModel, asked: &str, tokens: usize, split: bool) -> Vec<u32> {
    let salts = SaltDeriver::new();
    let prompt = |body: &str| {
        let (request, _) = items::parse_request(body.as_bytes(), "m").unwrap();
        let prepared = pipeline::prepare(model, &salts, caps::MAX_MODEL_LEN, 1, request);
        prepared.unwrap().request.prompt
    };
    let word = ordinary_tokens(model)
        .into_iter()
        .filter(|(_, bytes)| bytes.len() <= CHECKED_BYTES_PER_TOKEN)
        .filter(|(_, bytes)| bytes.iter().all(u8::is_ascii_alphabetic))
        // One that does not run into the next.
        .filter(|(id, bytes)| {
            let twice = String::from_utf8(bytes.repeat(2)).unwrap();
            encode(model, &twice) == [*id, *id]
        })
        .max_by_key(|(_, bytes)| bytes.len())
        .unwrap();
    let text = String::from_utf8(word.1.repeat(tokens / 2)).unwrap();
    let mut whole: serde_json::Value = serde_json::from_str(asked).unwrap();
    whole["input"].as_array_mut().unwrap().extend([
        serde_json::json!({"type": "reasoning", "content": text}),
        serde_json::json!({"type": "message", "role": "assistant", "content": text}),
        serde_json::json!({"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}),
        serde_json::json!({"type": "function_call_output", "call_id": "c", "output": "x"}),
    ]);
    let whole = prompt(&whole.to_string());
    let turn = whole
        .strip_prefix(&prompt(asked)[..])
        .expect("the turn is kept");
    let eos = match model.codec() {
        Codec::Text { tokenizer, .. } => tokenizer.eos_token_ids().to_vec(),
        Codec::Qwen4(tokenizer) => tokenizer.eos_token_ids().to_vec(),
    };
    let end = turn.iter().position(|id| eos.contains(id)).unwrap();
    let in_bytes: Vec<u32> = word
        .1
        .iter()
        .map(|byte| encode(model, std::str::from_utf8(&[*byte]).unwrap())[0])
        .collect();
    let mut out = Vec::new();
    for (at, id) in turn[..=end].iter().enumerate() {
        if split && *id == word.0 && (at == 0 || turn[at - 1] != word.0) {
            out.extend(&in_bytes);
        } else {
            out.push(*id);
        }
    }
    out
}

/// What the check of an answer holds, beside the answer itself, is within what the
/// answer's reading was reserved: the check is made once that is over.
#[test]
fn a_check_is_within_the_output_it_checks() {
    let _measurement = MEASUREMENT.lock().unwrap_or_else(|p| p.into_inner());
    let salts = SaltDeriver::new();
    for (name, load, arch) in models() {
        let model = load();
        let budget = arch.devices()[0].output_bytes_per_token;
        let mut asked: serde_json::Value = serde_json::from_str(&items_body(TOOLS)).unwrap();
        asked["reasoning_effort"] = "high".into();
        let asked = asked.to_string();
        for split in [false, true] {
            let ids = dense_answer(&model, &asked, (1 << 15) + 2, split);
            let (req, answer_of) = items::parse_request(asked.as_bytes(), "m").unwrap();
            let prepared = pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req).unwrap();
            let checked = Checked::new(&model, answer_of, &prepared.request.prompt).unwrap();
            let before = CURRENT.load(Ordering::SeqCst);
            PEAK.store(before, Ordering::SeqCst);
            let (read, checking) = item_output(&model, prepared, checked, &ids, EngineFinish::Stop);
            let peak = PEAK.load(Ordering::SeqCst) - before;
            let n = ids.len();
            println!(
                "CHECK {name} split={split} n={n} {:.1}, {:.1} checking, {:.1} in all",
                read as f64 / n as f64,
                checking as f64 / n as f64,
                peak as f64 / n as f64
            );
            assert!(checking > 32 * n, "{name}/{split}: it was checked");
            assert!(
                peak as u64 <= budget * n as u64 + 64 * 1024,
                "{name}/{split}: {peak} > {budget} × {n}"
            );
        }
    }
}

fn plain_request() -> serde_json::Value {
    serde_json::json!({
        "model": "m", "stream": true, "stream_options": {"include_usage": true},
        "messages": [{"role": "user", "content": "hi"}]
    })
}

/// A node generates at most `MAX_COMPLETION_TOKENS` for a request, whatever it asks for
/// and whatever its window leaves: the most output a live request's reservation counts.
#[test]
fn generation_is_capped_at_the_node() {
    // Loading the model allocates beside the other tests' measurements.
    let _measurement = MEASUREMENT.lock().unwrap_or_else(|p| p.into_inner());
    let salts = SaltDeriver::new();
    let model = common::qwen4_loaded();
    let cap = MAX_COMPLETION_TOKENS;
    for (asked, given, window_bound) in [
        (None, cap, false),
        (Some(cap + 1), cap, false),
        (Some(u32::MAX), cap, false),
        (Some(cap), cap, false),
        (Some(10), 10, false),
    ] {
        let mut request = plain_request();
        if let Some(n) = asked {
            request["max_completion_tokens"] = n.into();
        }
        let req = parse_request(request.to_string().as_bytes(), "m").unwrap();
        let prepared = pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req).unwrap();
        assert_eq!(prepared.request.max_tokens, given, "{asked:?}");
        assert_eq!(prepared.window_bound, window_bound, "{asked:?}");
    }
    // A window that leaves less is what bounds it, and the ending is the window's.
    let req = parse_request(plain_request().to_string().as_bytes(), "m").unwrap();
    let prepared = pipeline::prepare(&model, &salts, 4096, 1, req).unwrap();
    assert_eq!(prepared.request.max_tokens, 4096 - prepared.prompt_tokens);
    assert!(prepared.window_bound);
}

#[test]
fn output_reading_is_reserved() {
    output_peaks(1 << 20);
}

#[test]
#[ignore = "output reading over 64 MiB of text a response"]
fn output_reading_at_scale() {
    output_peaks(64 << 20);
}

/// A request of `count` repeats of `shape`'s costliest part to keep: tools with long
/// descriptions (of spaces, the cheapest text to tokenize, so the most fits the window),
/// one tool with many parameters, many tools, and the most and longest stop sequences.
fn shaped_request(shape: &str, count: usize) -> String {
    let tool = |i: usize, properties: &str, description: &str| {
        format!(
            r#"{{"type":"function","function":{{"name":"t{i}","description":"{description}","parameters":{{"type":"object","properties":{{{properties}}}}}}}}}"#
        )
    };
    match shape {
        "description" => body(&format!(
            "[{}]",
            tool(0, r#""a":{"type":"string"}"#, &" ".repeat(count))
        )),
        "parameters" => {
            let props: Vec<String> = (0..count)
                .map(|p| format!(r#""p{p}":{{"type":"string"}}"#))
                .collect();
            body(&format!("[{}]", tool(0, &props.join(","), "")))
        }
        "tools" => {
            let tools: Vec<String> = (0..count).map(|i| tool(i, "", "")).collect();
            body(&format!("[{}]", tools.join(",")))
        }
        "names" => {
            let props: Vec<String> = (0..count.div_ceil(200))
                .map(|p| format!(r#""{p}{}":{{"type":"string"}}"#, " ".repeat(200)))
                .collect();
            body(&format!("[{}]", tool(0, &props.join(","), "")))
        }
        "enum" => {
            let values: Vec<String> = (0..count.div_ceil(200))
                .map(|v| format!(r#""{v}{}""#, " ".repeat(200)))
                .collect();
            let property = format!(r#""a":{{"type":"string","enum":[{}]}}"#, values.join(","));
            body(&format!("[{}]", tool(0, &property, "")))
        }
        _ => {
            let stop: Vec<String> = (0..4)
                .map(|i| format!(r#""{}{i}""#, "s".repeat(count.min(255))))
                .collect();
            format!(
                r#"{{"model":"m","stream":true,"stream_options":{{"include_usage":true}},"messages":[{{"role":"user","content":"hi"}}],"stop":[{}]}}"#,
                stop.join(",")
            )
        }
    }
}

/// What a prepared request keeps beside its prompt ids, against its body's bytes and JSON
/// values, at the largest count of each shape at most `size` bytes that the model
/// prepares.
fn prepared_peaks(size: usize) {
    let _measurement = MEASUREMENT.lock().unwrap_or_else(|p| p.into_inner());
    let salts = SaltDeriver::new();
    for (name, load, _) in models() {
        let model = load();
        for shape in [
            "description",
            "parameters",
            "tools",
            "names",
            "enum",
            "stop",
        ] {
            let prepare = |count: usize| {
                let text = shaped_request(shape, count);
                if text.len() > size {
                    return None;
                }
                let req = parse_request(text.as_bytes(), "m").ok()?;
                let prepared =
                    pipeline::prepare(&model, &salts, caps::MAX_MODEL_LEN, 1, req).ok()?;
                Some((text.len(), prepared))
            };
            // The largest count it prepares.
            let (mut lo, mut hi) = (1usize, size);
            if prepare(lo).is_none() {
                println!("PREPARED {name} {shape} refused");
                continue;
            }
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if prepare(mid).is_some() {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let (len, prepared) = prepare(lo).unwrap();
            let values = check_request_json(shaped_request(shape, lo).as_bytes())
                .unwrap()
                .values;
            let ids = prepared.request.prompt.capacity() * 4;
            let with = CURRENT.load(Ordering::SeqCst);
            drop(prepared);
            let kept = (with - CURRENT.load(Ordering::SeqCst)).saturating_sub(ids);
            let reserved = len as u64 * LIVE_PER_BODY_BYTE + values as u64 * LIVE_PER_VALUE_BYTES;
            println!(
                "PREPARED {name} {shape} count={lo} body={len} values={values} kept={kept} \
                 reserved={reserved}"
            );
            assert!(
                kept as u64 <= reserved + 64 * 1024,
                "{name}/{shape}/{len}: {kept} > {reserved}"
            );
            assert!(
                ids as u64 <= 4 * u64::from(caps::MAX_MODEL_LEN) + 64,
                "{name}/{shape}/{len}: {ids}"
            );
        }
    }
}

#[test]
fn prepared_requests_keep_what_is_reserved() {
    prepared_peaks(64 << 10);
}

#[test]
#[ignore = "prepared requests up to the gateway's body cap"]
fn prepared_requests_at_scale() {
    prepared_peaks(GATEWAY_MAX_REQUEST_BODY_BYTES);
}

/// The engine's record of a request that fills its window: its prompt, carried in by the
/// prepared request, and its tokens, grown one step at a time to the window.
#[test]
fn the_engine_record_is_reserved() {
    let _measurement = MEASUREMENT.lock().unwrap_or_else(|p| p.into_inner());
    let window = 1u32 << 16;
    // Blocks of 1,024 positions keep the mock executor's own per-block records (its
    // tables and logs) small beside the engine's per-position ones.
    let block = 1024;
    // Drafts the mock always accepts make four tokens a step, so its own per-step
    // records stay small too; what is measured bounds the engine's record from above.
    let mut spec = mimo_like_spec(
        Geometry::default()
            .block_size(block)
            .num_blocks(window / block + 8)
            .slots(8)
            .drafts(3),
        6,
        10,
    );
    spec.max_model_len = window;
    let (stopped_tx, _stopped_rx) = tokio::sync::oneshot::channel();
    let handle = worker::spawn(
        move || {
            Ok(MockExecutor::new(
                spec,
                MockConfig {
                    draft_agreement: 1.0,
                    ..MockConfig::default()
                },
            ))
        },
        SchedulerConfig {
            eos_token_ids: Vec::new(),
            ..SchedulerConfig::default()
        },
        Duration::from_secs(5),
        stopped_tx,
    )
    .unwrap();
    let admission = Admission::new(1);
    for prompt_len in [1usize, window as usize / 2 + 1, window as usize - 2] {
        // The prompt ids as preparation leaves them: a window-sized vector.
        let before = CURRENT.load(Ordering::SeqCst);
        let mut prompt = Vec::with_capacity(window as usize);
        prompt.extend((0..prompt_len).map(|i| (i % 30) as u32 + 1));
        PEAK.store(before, Ordering::SeqCst);
        let (guard, mut events) = handle
            .submit(
                Request {
                    id: handle.next_id(),
                    prompt,
                    sampling: SamplingParams::greedy(),
                    max_tokens: window - prompt_len as u32,
                    required_cached_tokens: 0,
                    generated_spans: Vec::new(),
                    stop_token_ids: Vec::new(),
                    cache: CacheScope::Private,
                },
                admission.try_acquire().unwrap(),
            )
            .unwrap();
        let mut generated = 0u32;
        while let Some(out) = events.blocking_recv() {
            if let Output::Tokens { tokens, finish, .. } = out {
                generated += tokens.len() as u32;
                if finish.is_some() {
                    break;
                }
            }
        }
        let peak = PEAK.load(Ordering::SeqCst) - before;
        println!(
            "ENGINE prompt={prompt_len} generated={generated} peak={peak} per_position={:.2}",
            peak as f64 / f64::from(window)
        );
        assert_eq!(prompt_len as u32 + generated, window);
        assert!(
            peak as u64 <= LIVE_IDS_PER_POSITION * u64::from(window) + 256 * 1024,
            "{prompt_len}: {peak}"
        );
        drop((guard, events));
        // The engine thread drops the request's record, and the permit in it,
        // after sending the finish: wait for it, so the next measurement
        // neither finds the slot taken nor counts the record's release.
        let deadline = Instant::now() + Duration::from_secs(60);
        while admission.in_flight() > 0 {
            assert!(
                Instant::now() < deadline,
                "the finished request's record outlived it"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
