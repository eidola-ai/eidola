//! How often a model writes a tool call otherwise than its format writes the same call
//! when it is sent back (development only; nothing in it is part of the node or its
//! image). An answer with such a call cannot be continued past it, nor repeated from a
//! prefix cache.
//!
//! ```sh
//! set -a; . scripts/dev-engine.env; set +a
//! MODEL_ID=m WEIGHTS_DIR=<dir> WEIGHTS_SHA256=<hash> cargo run --release \
//!     -p eidola-server-engine --example calls_sent_back -- <requests.jsonl> <out.jsonl>
//! ```
//!
//! It runs the model in process, on the executor the node's own environment names (build
//! with `--features cuda` for a GPU). Each input line is a request body without `model`.
//! Each output line has the request's line number, what was sampled (`text`, control
//! tokens by name, and `ids`), how it ended, whether the answer sent back is the tokens
//! sampled (`replays`), and its `calls`, each with what it was written as, what it is
//! written as when sent back, and why the two differ. The totals go to standard error.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::Arc;

use eidola_common::items::Item;
use eidola_engine::engine::FinishReason;
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_engine_chat::replay::Codec as _;
use eidola_server_engine::config::Config;
use eidola_server_engine::items::{self, Answer};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::pipeline::{self, Decoder};
use eidola_server_engine::replay::{Checked, SentBack};
use eidola_server_engine::worker::Output;
use eidola_server_engine::{Node, start};
use serde_json::{Value, json};

fn text_of(model: &LoadedModel, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for id in ids {
        let token = match model.codec() {
            Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer.token(*id),
            Codec::Qwen4(tokenizer) => tokenizer.token(*id),
        };
        bytes.extend_from_slice(token.expect("a token of the model's").0);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The markup of each call in `text`, in any of the forms the formats have.
fn calls(text: &str) -> Vec<&str> {
    let forms = [
        ("<tool_call>", "</tool_call>"),
        ("<｜DSML｜ invoke", "</｜DSML｜ invoke>"),
        ("<atem:invoke", "</atem:invoke>"),
    ];
    let mut found = Vec::new();
    for (open, close) in forms {
        let mut rest = text;
        while let Some(at) = rest.find(open) {
            rest = &rest[at..];
            let Some(end) = rest.find(close) else { break };
            found.push(&rest[..end + close.len()]);
            rest = &rest[end + close.len()..];
        }
    }
    found
}

/// The values of a call's parameters.
fn values(call: &str) -> Vec<&str> {
    let forms = [
        ("<parameter=", "</parameter>"),
        ("<｜DSML｜ parameter", "</｜DSML｜ parameter>"),
        ("<atem:parameter", "</atem:parameter>"),
    ];
    let mut found = Vec::new();
    for (open, close) in forms {
        for part in call.split(open).skip(1) {
            let value = part.split_once('>').map_or(part, |(_, value)| value);
            found.push(value.split(close).next().unwrap_or(value));
        }
    }
    found
}

/// Why `written` is not `back`, by its first value that differs.
fn why(written: &str, back: &str) -> &'static str {
    let (ours, theirs) = (values(written), values(back));
    if ours.len() != theirs.len() {
        return "other parameters";
    }
    let Some((ours, theirs)) = ours.iter().zip(&theirs).find(|(a, b)| a != b) else {
        return "the markup around the values";
    };
    let (ours, theirs) = (ours.trim(), theirs.trim());
    if ours == theirs {
        return "whitespace around a value";
    }
    if matches!(ours, "True" | "False" | "None") {
        return "a Python literal";
    }
    match chat_json::parse_strict(ours) {
        Ok(Json::Array(_) | Json::Object(_)) => {
            let bare = |text: &str| text.split_whitespace().collect::<String>();
            if bare(ours) != bare(theirs) {
                "JSON with other numbers or escapes"
            } else if ours.contains('\n') {
                "indented JSON"
            } else {
                "JSON spaced otherwise"
            }
        }
        Ok(Json::Int(_) | Json::Float(_)) => "a number spelled otherwise",
        _ => "another value",
    }
}

/// One request's line of the output.
async fn answer(node: &Node, model: &Arc<LoadedModel>, max_len: u32, line: &str) -> Value {
    let mut body: Value = serde_json::from_str(line).expect("a request");
    body["model"] = "m".into();
    let sent = body.to_string();
    let (request, answer_of) = items::parse_request(sent.as_bytes(), "m").expect("a request");
    let id = node.engine.next_id();
    let prepared =
        pipeline::prepare(model, &SaltDeriver::new(), max_len, id, request).expect("renders");
    let prompt = prepared.request.prompt.clone();
    let mut checked = Checked::new(model, answer_of, &prompt).expect("a turn");

    let permit = loop {
        match node.admission.try_acquire() {
            Ok(permit) => break permit,
            Err(_) => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    };
    let (mut guard, mut outputs) = node.engine.submit(prepared.request, permit).expect("runs");
    let (mut ids, mut ended) = (Vec::new(), None);
    while let Some(output) = outputs.recv().await {
        match output {
            Output::Tokens { tokens, finish, .. } => {
                ids.extend(tokens);
                if finish.is_some() {
                    ended = finish;
                    guard.finished();
                    break;
                }
            }
            Output::Accepted | Output::Admitted => {}
            Output::Rejected(_) | Output::Failed => panic!("the engine refused or failed"),
        }
    }

    let mut decoder = Decoder::new(model.clone(), prepared.output, Vec::new(), "call_".into());
    let (mut read, mut events) = (Answer::default(), Vec::new());
    read.read(&mut decoder, &ids, ended, &mut events)
        .expect("reads");
    read.finish(&mut events);
    let given = read.items().to_vec();
    checked.sampled(&ids);
    let replays = checked
        .replay(model, given.clone(), SentBack::Ended, &|| false)
        .is_some();

    // The same answer in a later request, which answers its calls.
    let text = text_of(model, &ids);
    let mut later = body.clone();
    let input = later["input"].as_array_mut().expect("items");
    let mut parsed = 0;
    for item in &given {
        input.push(serde_json::to_value(item).expect("an item"));
    }
    for item in &given {
        if let Item::FunctionCall { call_id, .. } = item {
            parsed += 1;
            input.push(json!({"type": "function_call_output", "call_id": call_id, "output": "ok"}));
        }
    }
    let mut compared = Vec::new();
    if parsed > 0 {
        let (request, _) =
            items::parse_request(later.to_string().as_bytes(), "m").expect("an answer sent back");
        let back =
            pipeline::prepare(model, &SaltDeriver::new(), 1 << 20, 0, request).expect("renders");
        // What both prompts begin with holds the format's example of a call.
        let common = (prompt.iter().zip(&back.request.prompt))
            .take_while(|(a, b)| a == b)
            .count();
        let back = text_of(model, &back.request.prompt[common..]);
        let back = calls(&back);
        for (at, written) in calls(&text).into_iter().enumerate() {
            let sent_back = back.get(at).copied();
            let differs = match sent_back {
                Some(back) if back == written => None,
                Some(back) => Some(why(written, back)),
                None => Some("not a call"),
            };
            compared.push(json!({"written": written, "sent_back": sent_back, "why": differs}));
        }
    } else {
        for written in calls(&text) {
            compared.push(json!({"written": written, "sent_back": null, "why": "not a call"}));
        }
    }
    json!({
        "prompt_tokens": prompt.len(),
        "text": text,
        "ids": ids,
        "ended": matches!(ended, Some(FinishReason::Stop)),
        "replays": replays,
        "calls": compared,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [requests, out] = args.as_slice() else {
        panic!("usage: calls_sent_back <requests.jsonl> <out.jsonl>");
    };
    let lines: Vec<String> = std::io::BufReader::new(std::fs::File::open(requests).unwrap())
        .lines()
        .map(Result::unwrap)
        .filter(|line| !line.trim().is_empty())
        .collect();
    let mut out = std::fs::File::create_new(out).expect("a new output file");
    let config = Config::from_env().expect("the node's environment");
    let max_len = config.sizing.max_model_len;
    let model = LoadedModel::load(
        &config.weights_dir,
        &config.expected_weights_sha256,
        config.weights_storage,
        config.executor.kind(),
    )
    .expect("the model loads");
    let model = Arc::new(model);
    let node = Arc::new(start(config, model.clone()).expect("the node starts"));

    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let (mut whole, mut replayed, mut written) = (0, 0, 0);
    let mut causes: BTreeMap<String, usize> = BTreeMap::new();
    runtime.block_on(async {
        let mut running = tokio::task::JoinSet::new();
        for (at, line) in lines.into_iter().enumerate() {
            let (node, model) = (node.clone(), model.clone());
            running.spawn(async move { (at, answer(&node, &model, max_len, &line).await) });
        }
        while let Some(done) = running.join_next().await {
            let (at, mut answer) = done.expect("a request");
            answer["line"] = at.into();
            writeln!(out, "{answer}").expect("written");
            let calls = answer["calls"].as_array().expect("calls");
            if answer["ended"] == true && !calls.is_empty() {
                whole += 1;
                replayed += usize::from(answer["replays"] == true);
            }
            for call in calls {
                written += 1;
                if let Some(why) = call["why"].as_str() {
                    *causes.entry(why.to_string()).or_default() += 1;
                }
            }
        }
    });
    let differ: usize = causes.values().sum();
    eprintln!("{written} calls, {differ} written otherwise: {causes:#?}");
    eprintln!("{whole} answers that ended with calls, {replayed} sent back as sampled");
}
