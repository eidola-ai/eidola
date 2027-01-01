//! `POST /v1/responses` on a node, end to end and in process: the real pipeline of every
//! model, over an engine whose model says what a test tells it to, or over the dev
//! model's own.

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{DEEPSEEK, DevModel, MIMO, QWEN, QWEN4, QWEN35, TestNode};
use eidola_common::items::Phase;
use eidola_common::items::events::{Event, IncompleteReason, StartedItem, Status, Usage};
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::SchedulerConfig;
use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::mock::{Geometry, MockConfig, MockExecutor, mimo_like_spec};
use eidola_engine::secret::SaltDeriver;
use eidola_engine::spec::ModelSpec;
use eidola_engine_chat::replay::Codec as _;
use eidola_server_engine::auth::CallerTokens;
use eidola_server_engine::drain::{Drain, DrainConfig};
use eidola_server_engine::http::{self, AppState};
use eidola_server_engine::model::{Codec, LoadedModel};
use eidola_server_engine::worker::{self, Admission};
use eidola_server_engine::{items, pipeline, telemetry};
use serde_json::{Value, json};

const MODELS: [&DevModel; 5] = [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4];
const BLOCK: u32 = 16;

// ---------------------------------------------------------------------------------------
// A model that says what it is told.
// ---------------------------------------------------------------------------------------

/// What the model says next; past its end, its last id again.
type Script = Arc<Mutex<Vec<u32>>>;

/// The mock executor, its one request's output replaced by the script.
struct Scripted(MockExecutor, Script, Duration);

impl Executor for Scripted {
    fn spec(&self) -> &ModelSpec {
        self.0.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        let mut out = self.0.execute(step)?;
        let mut script = self.1.lock().unwrap();
        for row in 0..out.num_tokens.len() {
            let at = row * out.stride as usize;
            for token in &mut out.tokens[at..at + out.num_tokens[row] as usize] {
                *token = if script.len() > 1 {
                    script.remove(0)
                } else {
                    script[0]
                };
            }
        }
        if !step.seqs.is_empty() {
            std::thread::sleep(self.2);
        }
        Ok(out)
    }
}

struct Node {
    node: TestNode,
    script: Script,
    drain: Arc<Drain>,
}

/// A node over `dev`'s pipeline and a scripted model, `step` a step, with `checks` slots
/// and a window of 1,024 positions.
async fn scripted(dev: &DevModel, step: Duration, checks: usize) -> Node {
    scripted_within(dev, step, checks, 1024).await
}

/// [`scripted`], with a window of `window` positions.
async fn scripted_within(dev: &DevModel, step: Duration, checks: usize, window: u32) -> Node {
    let blocks = 2 * window / BLOCK;
    scripted_with(dev, step, checks, window, blocks, DrainConfig::DEFAULT).await
}

/// [`scripted_within`], with KV memory of `blocks` blocks and a drain of its own timing.
async fn scripted_with(
    dev: &DevModel,
    step: Duration,
    checks: usize,
    window: u32,
    blocks: u32,
    draining: DrainConfig,
) -> Node {
    let model = dev.loaded();
    let (vocab, eos) = match model.codec() {
        Codec::Text { tokenizer, .. } => (tokenizer.vocab_size(), tokenizer.eos_token_ids()),
        Codec::Qwen4(tokenizer) => (tokenizer.vocab_size(), tokenizer.eos_token_ids()),
    };
    let geometry = Geometry::default().vocab(vocab as u32).block_size(BLOCK);
    let mut spec = mimo_like_spec(geometry.num_blocks(blocks), 128, 128);
    spec.max_model_len = window;
    let script: Script = Arc::new(Mutex::new(vec![eos[0]]));
    let said = script.clone();
    let config = SchedulerConfig {
        max_seqs: 4,
        max_prefill_chunk: 256,
        max_batched_tokens: 256,
        eos_token_ids: eos.to_vec(),
        speculative: false,
        ..SchedulerConfig::default()
    };
    let (stopped, _) = tokio::sync::oneshot::channel();
    let engine = worker::spawn(
        move || {
            let mock = MockExecutor::new(spec, MockConfig::default());
            Ok(Scripted(mock, said, step))
        },
        config,
        Duration::from_secs(60),
        stopped,
    )
    .unwrap();
    let admission = Admission::new(8);
    let preparing = Arc::new(tokio::sync::Semaphore::new(4));
    let checks = Arc::new(tokio::sync::Semaphore::new(checks));
    let drain = Drain::new(admission.clone(), draining);
    let state = Arc::new(AppState {
        model_id: dev.id.into(),
        executor: "cpu",
        device: None,
        max_model_len: window,
        model,
        token: CallerTokens::new(common::TOKEN.into(), "GATEWAY_TOKEN").unwrap(),
        salts: SaltDeriver::new(),
        engine: engine.clone(),
        admission: admission.clone(),
        preparing: preparing.clone(),
        checks: checks.clone(),
        drain: drain.clone(),
        body_read_deadline: http::BODY_READ_DEADLINE,
        overloaded: Default::default(),
        failed: Default::default(),
        streams_failed: Default::default(),
    });
    let node = TestNode::serve(eidola_server_engine::Node {
        telemetry: telemetry::Source::new(&state),
        router: http::router(state),
        engine,
        admission,
        preparing,
        checks,
        drain: drain.clone(),
        weights_hash: dev.hash().into(),
        engine_stopped: tokio::sync::oneshot::channel().1,
    })
    .await;
    Node {
        node,
        script,
        drain,
    }
}

impl Node {
    async fn says(&self, ids: &[u32], body: &Value) -> Answer {
        *self.script.lock().unwrap() = ids.to_vec();
        Answer::read(self.node.answer(body).await)
    }
}

// ---------------------------------------------------------------------------------------
// What an answer is.
// ---------------------------------------------------------------------------------------

/// An answer's events, put together as a client does, in the one order they may come in.
#[derive(Debug)]
struct Answer {
    created: (u32, u32),
    /// The output items, as they are sent back but for `tokens`.
    items: Vec<Value>,
    /// The running counts, in order.
    counts: Vec<u32>,
    status: Status,
    reason: Option<IncompleteReason>,
    usage: Usage,
    continuable: Option<bool>,
    replay: Option<Vec<Option<String>>>,
}

impl Answer {
    fn read(events: Vec<Event>) -> Answer {
        let mut events = events.into_iter();
        let Some(Event::Created {
            id,
            input_tokens,
            cached_tokens,
            ..
        }) = events.next()
        else {
            panic!("the answer opens with its creation");
        };
        assert!(id.starts_with("resp_"), "{id}");
        let (mut items, mut counts): (Vec<Value>, Vec<u32>) = (Vec::new(), Vec::new());
        let mut open = false;
        while let Some(event) = events.next() {
            match event {
                Event::ItemStarted { index, item } => {
                    assert!(!open && index as usize == items.len(), "{index} {items:?}");
                    open = true;
                    items.push(match item {
                        StartedItem::Message => {
                            json!({"type": "message", "role": "assistant", "content": ""})
                        }
                        StartedItem::Reasoning => json!({"type": "reasoning", "content": ""}),
                        StartedItem::FunctionCall { call_id, name, .. } => {
                            json!({"type": "function_call", "call_id": call_id, "name": name, "arguments": ""})
                        }
                    });
                }
                Event::ItemDelta {
                    index,
                    delta,
                    output_tokens,
                } => {
                    assert!(open && index as usize + 1 == items.len(), "{index}");
                    counts.push(output_tokens.expect("a node's delta carries the count"));
                    let item = items.last_mut().unwrap();
                    let name = match item["type"].as_str() {
                        Some("function_call") => "arguments",
                        _ => "content",
                    };
                    item[name] = (item[name].as_str().unwrap().to_string() + &delta).into();
                }
                Event::ItemDone { index, phase } => {
                    assert!(open && index as usize + 1 == items.len(), "{index}");
                    open = false;
                    let item = items.last_mut().unwrap();
                    assert_eq!(phase.is_some(), item["type"] == "message", "{item}");
                    if let Some(phase) = phase {
                        item["phase"] = json!(phase);
                    }
                }
                Event::Usage { output_tokens } => counts.push(output_tokens),
                Event::Done {
                    status,
                    reason,
                    usage,
                    continuable,
                    replay,
                } => {
                    assert_eq!(continuable.is_some(), status == Status::Incomplete);
                    assert!(!open, "every item is done: {items:?}");
                    assert!(events.next().is_none(), "nothing follows the end");
                    assert!(counts.is_sorted(), "{counts:?}");
                    // Told before the end, which a long `replay` can hold up.
                    assert_eq!(counts.last().copied().unwrap_or(0), usage.output_tokens);
                    let replay = replay.map(|replay| {
                        assert_eq!(replay.tokens.len(), items.len());
                        let tokens = replay.tokens.into_iter();
                        tokens.map(|t| t.map(|t| t.as_str().to_string())).collect()
                    });
                    return Answer {
                        created: (input_tokens, cached_tokens),
                        items,
                        counts,
                        status,
                        reason,
                        usage,
                        continuable,
                        replay,
                    };
                }
                Event::Created { .. } | Event::Refund { .. } => panic!("{event:?}"),
            }
        }
        panic!("the answer ends with its usage")
    }

    /// The items as a client sends them back, with their `replay`.
    fn sent_back(&self) -> Vec<Value> {
        let mut items = self.items.clone();
        for (item, tokens) in items.iter_mut().zip(self.replay.iter().flatten()) {
            if let Some(tokens) = tokens {
                item["tokens"] = tokens.clone().into();
            }
        }
        items
    }

    fn lengths(&self) -> usize {
        self.replay.iter().flatten().flatten().count()
    }
}

// ---------------------------------------------------------------------------------------
// Requests, and the ids a model answers them in.
// ---------------------------------------------------------------------------------------

fn message(role: &str, content: &str) -> Value {
    json!({"type": "message", "role": role, "content": content})
}

fn request(dev: &DevModel, input: Vec<Value>) -> Value {
    json!({
        "model": dev.id,
        "input": input,
        "tools": [{
            "type": "function",
            "name": "weather",
            "description": "The weather.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }],
        "reasoning_effort": "high",
        "temperature": 0.0,
        "max_output_tokens": 2000,
    })
}

fn prompt(model: &LoadedModel, body: &Value) -> Vec<u32> {
    let (request, _) =
        items::parse_request(body.to_string().as_bytes(), &body_model(body)).unwrap();
    let salts = SaltDeriver::new();
    let prepared = pipeline::prepare(model, &salts, 1 << 20, 1, request);
    prepared.unwrap().request.prompt
}

fn body_model(body: &Value) -> String {
    body["model"].as_str().unwrap().to_string()
}

fn token_of(model: &LoadedModel, id: u32) -> (Vec<u8>, bool) {
    let token = match model.codec() {
        Codec::Text { tokenizer, .. } => tokenizer.token(id),
        Codec::Qwen4(tokenizer) => tokenizer.token(id),
    };
    let (bytes, added) = token.unwrap();
    (bytes.to_vec(), added)
}

fn ordinary(model: &LoadedModel, bytes: &[u8]) -> u32 {
    match model.codec() {
        Codec::Text { tokenizer, .. } => tokenizer.ordinary_token(bytes),
        Codec::Qwen4(tokenizer) => tokenizer.ordinary_token(bytes),
    }
    .unwrap()
}

const REASONING: &str = "The café wants a forecast, naïvely put.";
const CONTENT: &str = "Let me look — über quickly.";

fn answer_items(call: bool) -> Vec<Value> {
    let mut items = vec![
        json!({"type": "reasoning", "content": REASONING}),
        message("assistant", CONTENT),
    ];
    if call {
        items.push(json!({"type": "function_call", "call_id": "c0", "name": "weather", "arguments": "{\"city\": \"Zürich\"}"}));
    }
    items
}

/// The ids a model writes `answer` in after `asked`, its end-of-sequence included: what
/// the two render to as an earlier turn.
fn said(model: &LoadedModel, asked: &Value, answer: &[Value]) -> Vec<u32> {
    let before = prompt(model, asked);
    let mut whole = asked.clone();
    let input = whole["input"].as_array_mut().unwrap();
    input.extend_from_slice(answer);
    input.push(match answer.last().unwrap()["call_id"].as_str() {
        Some(id) => json!({"type": "function_call_output", "call_id": id, "output": "sun"}),
        None => message("user", "Go on."),
    });
    let whole = prompt(model, &whole);
    let turn = whole.strip_prefix(&before[..]).expect("the turn is kept");
    let eos = match model.codec() {
        Codec::Text { tokenizer, .. } => tokenizer.eos_token_ids().to_vec(),
        Codec::Qwen4(tokenizer) => tokenizer.eos_token_ids().to_vec(),
    };
    let end = turn.iter().position(|id| eos.contains(id)).unwrap();
    turn[..=end].to_vec()
}

/// The ids a model writes [`CONTENT`] in and ends.
fn plainly(model: &LoadedModel) -> Vec<u32> {
    let (mut ids, eos) = match model.codec() {
        Codec::Qwen4(tokenizer) => (
            tokenizer.encode_with_specials(CONTENT).unwrap(),
            tokenizer.eos_token_ids()[0],
        ),
        Codec::Text { tokenizer, .. } => (
            tokenizer.encode(CONTENT).unwrap(),
            tokenizer.eos_token_ids()[0],
        ),
    };
    ids.push(eos);
    ids
}

/// `ids` with every ordinary token that `split` picks, by its place, sampled as its
/// bytes instead.
fn in_bytes(model: &LoadedModel, ids: &[u32], split: impl Fn(usize) -> bool) -> Vec<u32> {
    let mut out = Vec::new();
    for (at, &id) in ids.iter().enumerate() {
        match token_of(model, id) {
            (bytes, false) if split(at) => {
                out.extend(bytes.iter().map(|b| ordinary(model, &[*b])));
            }
            _ => out.push(id),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------------------

/// An answer's items are what the model said, in the order it said it, each message's
/// phase by what follows it; and sent back with their `replay` they are the ids the
/// model generated, canonical or not, which the prefix cache then holds.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_sent_back_is_the_tokens_it_was_generated_in() {
    for dev in MODELS {
        let model = dev.loaded();
        let node = scripted(dev, Duration::ZERO, 1).await;
        let format = model.codec().format();
        // A call's text has no lengths of its own on DeepSeek, whose calls are written in
        // another syntax than their arguments are sent in.
        let calls_split = format != PromptFormat::DeepSeekV41;
        let mut asked = request(
            dev,
            vec![message("user", &"What of the weather? ".repeat(8))],
        );
        asked["cache_key"] = common::api_suite::key(7).into();
        let canonical = said(&model, &asked, &answer_items(true));
        let mut read = Vec::new();
        let text = canonical.iter().position(|id| {
            read.extend(token_of(&model, *id).0);
            String::from_utf8_lossy(&read).contains(CONTENT)
        });
        let text = text.unwrap();
        for split in 0..4 {
            let picked = |at: usize| (calls_split || at < text) && split > 0 && at % 4 < split;
            let ids = in_bytes(&model, &canonical, picked);
            let answer = node.says(&ids, &asked).await;
            assert_eq!(answer.status, Status::Completed, "{format:?}");
            assert_eq!(answer.usage.output_tokens as usize, ids.len());
            assert_eq!(answer.created.0, answer.usage.input_tokens);
            assert!(answer.usage.reasoning_tokens > 0);
            let kinds: Vec<&str> = answer
                .items
                .iter()
                .map(|i| i["type"].as_str().unwrap())
                .collect();
            assert_eq!(
                kinds,
                ["reasoning", "message", "function_call"],
                "{format:?}"
            );
            assert_eq!(
                answer.items[0]["content"].as_str().unwrap().trim(),
                REASONING
            );
            assert_eq!(answer.items[1]["content"].as_str().unwrap().trim(), CONTENT);
            assert_eq!(answer.items[1]["phase"], json!(Phase::Commentary));
            assert_eq!(answer.items[2]["name"], "weather");
            assert!(
                answer.replay.is_some(),
                "{format:?} split {split}: {answer:?}"
            );
            assert_eq!(
                answer.lengths() > 0,
                ids != canonical,
                "{format:?} {answer:?}"
            );

            let mut next = asked.clone();
            let input = next["input"].as_array_mut().unwrap();
            input.extend(answer.sent_back());
            let call = &answer.items[2]["call_id"];
            input.push(json!({"type": "function_call_output", "call_id": call, "output": "sun"}));
            let held = [prompt(&model, &asked), ids.clone()].concat();
            assert!(
                prompt(&model, &next).starts_with(&held),
                "{format:?} split {split}"
            );
            let eos = *ids.last().unwrap();
            let again = node.says(&[eos], &next).await;
            let whole_blocks = (held.len() as u32 - 1) / BLOCK * BLOCK;
            assert_eq!(
                again.usage.cached_tokens, whole_blocks,
                "{format:?} split {split}"
            );
        }
    }
}

/// A message no call follows is the final answer.
#[tokio::test(flavor = "multi_thread")]
async fn the_last_message_is_the_final_answer() {
    for dev in MODELS {
        let model = dev.loaded();
        let node = scripted(dev, Duration::ZERO, 1).await;
        // Without reasoning, which some formats drop before a user's message.
        let mut asked = request(dev, vec![message("user", "Hello?")]);
        asked["reasoning_effort"] = "none".into();
        let ids = plainly(&model);
        let answer = node.says(&ids, &asked).await;
        assert_eq!(answer.items.len(), 1, "{answer:?}");
        assert_eq!(answer.items[0]["phase"], json!(Phase::FinalAnswer));
        let mut next = asked.clone();
        let input = next["input"].as_array_mut().unwrap();
        input.extend(answer.sent_back());
        input.push(message("user", "Go on."));
        let held = [prompt(&model, &asked), ids].concat();
        // Sent back, it is its own tokens in the formats that write a past answer as they
        // wrote the prompt it answered; where that holds there is a `replay`, and where
        // there is none the text was all there was to keep.
        let kept = prompt(&model, &next).starts_with(&held);
        let format = model.codec().format();
        let keeps = [
            PromptFormat::DeepSeekV41,
            PromptFormat::Qwen38,
            PromptFormat::Qwen4,
        ];
        assert_eq!(kept, keeps.contains(&format), "{format:?}");
        assert!(!kept || answer.replay == Some(vec![None]), "{format:?}");
    }
}

/// No text waits: each step's is in the answer before the next step's is computed, a
/// message's too, though what ends it is not known.
#[tokio::test(flavor = "multi_thread")]
async fn text_goes_out_as_it_is_generated() {
    use eidola_common::stream_shape::{StreamEvent, StreamReader};
    use futures_util::StreamExt;
    const STEP: Duration = Duration::from_millis(150);
    let model = MIMO.loaded();
    let node = scripted(&MIMO, STEP, 1).await;
    let mut asked = request(&MIMO, vec![message("user", "Hello?")]);
    asked["reasoning_effort"] = "none".into();
    let ids = plainly(&model);
    *node.script.lock().unwrap() = ids.clone();
    let mut body = node
        .node
        .respond(&asked)
        .send()
        .await
        .unwrap()
        .bytes_stream();
    let mut reader = StreamReader::new();
    let (mut seen, mut done): (Vec<(u32, Instant)>, Option<Instant>) = (Vec::new(), None);
    while let Some(bytes) = body.next().await {
        reader.push(&bytes.unwrap());
        while let Some(event) = reader.next_event().unwrap() {
            let StreamEvent::Json(data) = event else {
                continue;
            };
            match serde_json::from_str(data.trim_end()).unwrap() {
                Event::ItemDelta { output_tokens, .. } => {
                    seen.push((output_tokens.unwrap(), Instant::now()));
                }
                Event::ItemDone { .. } => done = Some(Instant::now()),
                _ => {}
            }
        }
    }
    let done = done.expect("the message ended");
    assert!(seen.len() >= 5, "a delta per step: {seen:?}");
    for (count, at) in &seen {
        // `count` tokens were out while the rest were still to be computed.
        let left = (ids.len() as u32).saturating_sub(*count + 2);
        assert!(
            done - *at >= STEP * left / 2,
            "{count} of {}: {seen:?}",
            ids.len()
        );
    }
}

/// An answer the model did not end is `incomplete`, for its limit or for want of room,
/// and is counted to the token.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_cut_off_says_why() {
    for dev in MODELS {
        let model = dev.loaded();
        let node = scripted(dev, Duration::from_micros(300), 1).await;
        let mut asked = request(dev, vec![message("user", "Hello?")]);
        asked["reasoning_effort"] = "none".into();
        let ids = plainly(&model);
        asked["max_output_tokens"] = 5.into();
        let answer = node.says(&ids, &asked).await;
        assert_eq!(answer.status, Status::Incomplete);
        assert_eq!(answer.reason, Some(IncompleteReason::MaxOutputTokens));
        assert_eq!(answer.usage.output_tokens, 5);
        assert!(CONTENT.starts_with(answer.items[0]["content"].as_str().unwrap().trim()));

        // The node's window: 1024 positions.
        let room = 1024 - prompt(&model, &asked).len() as u32;
        asked.as_object_mut().unwrap().remove("max_output_tokens");
        let a = ordinary(&model, b"a");
        let answer = node.says(&[a], &asked).await;
        assert_eq!(answer.reason, Some(IncompleteReason::Context), "{}", dev.id);
        assert_eq!(answer.usage.output_tokens, room);
    }
}

/// Where a format continues an answer, the one cut off and sent back `incomplete` goes on
/// as output item 0, whose `replay` covers the whole of it.
#[tokio::test(flavor = "multi_thread")]
async fn a_continued_item_is_the_first_output_item() {
    for dev in [&MIMO, &DEEPSEEK] {
        let model = dev.loaded();
        assert!(model.codec().format().continues_messages());
        let node = scripted(dev, Duration::ZERO, 1).await;
        let mut asked = request(dev, vec![message("user", "What of the weather?")]);
        let canonical = said(&model, &asked, &answer_items(true));
        let ids = in_bytes(&model, &canonical, |at| at % 3 == 0 && at < 20);
        for cut in 3..ids.len() - 1 {
            asked["max_output_tokens"] = cut.into();
            let first = node.says(&ids, &asked).await;
            assert_eq!(first.reason, Some(IncompleteReason::MaxOutputTokens));
            let (Some(_), Some(last)) = (&first.replay, first.items.last()) else {
                continue;
            };
            if last["type"] == "function_call" {
                continue;
            }
            let mut next = asked.clone();
            next["max_output_tokens"] = 2000.into();
            let mut sent = first.sent_back();
            let last = sent.last_mut().unwrap();
            last["status"] = "incomplete".into();
            next["input"].as_array_mut().unwrap().extend(sent);
            let held = [prompt(&model, &asked), ids[..cut].to_vec()].concat();
            assert_eq!(prompt(&model, &next), held, "{} cut at {cut}", dev.id);

            let rest = node.says(&ids[cut..], &next).await;
            assert_eq!(rest.status, Status::Completed);
            assert_eq!(rest.items[0]["type"], first.items.last().unwrap()["type"]);
            let replay = rest.replay.as_ref().expect("the whole answer replays");

            // The two halves, put together as a client keeps them, are the whole answer.
            let mut whole = first.sent_back();
            let mut continued = whole.pop().unwrap();
            let text = continued["content"].as_str().unwrap().to_string();
            let more = rest.items[0]["content"].as_str().unwrap();
            continued["content"] = (text + more).into();
            continued.as_object_mut().unwrap().remove("tokens");
            if let Some(tokens) = &replay[0] {
                continued["tokens"] = tokens.clone().into();
            }
            if let Some(phase) = rest.items[0].get("phase") {
                continued["phase"] = phase.clone();
            }
            whole.push(continued);
            whole.extend(rest.sent_back().into_iter().skip(1));
            let mut after = asked.clone();
            let input = after["input"].as_array_mut().unwrap();
            let call = whole.last().unwrap()["call_id"].clone();
            input.extend(whole);
            input.push(json!({"type": "function_call_output", "call_id": call, "output": "sun"}));
            let held = [prompt(&model, &asked), ids.clone()].concat();
            assert!(
                prompt(&model, &after).starts_with(&held),
                "{} cut at {cut}",
                dev.id
            );
        }
    }
}

/// `asked`, whose input is one user's message and an answer to continue if there is one,
/// as the chat route is asked it.
fn as_chat(asked: &Value) -> Value {
    let mut chat = json!({
        "model": asked["model"],
        "messages": [{"role": "user", "content": asked["input"][0]["content"]}],
        "temperature": 0.0,
        "reasoning_effort": asked["reasoning_effort"],
    });
    // In the order asked: another is another prompt, and may be longer.
    let members = asked["tools"][0].as_object().unwrap().iter();
    let function: serde_json::Map<String, Value> = members
        .filter(|(name, _)| *name != "type")
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    chat["tools"] = json!([{"type": "function", "function": function}]);
    for (name, chat_name) in [
        ("max_output_tokens", "max_completion_tokens"),
        ("stop", "stop"),
    ] {
        if let Some(value) = asked.get(name) {
            chat[chat_name] = value.clone();
        }
    }
    let answered = &asked["input"].as_array().unwrap()[1..];
    if let Some(last) = answered.last() {
        let field = |item: &Value| match item["type"].as_str() {
            Some("reasoning") => "reasoning_content",
            _ => "content",
        };
        let mut message = json!({"role": "assistant"});
        for item in answered {
            message[field(item)] = item["content"].clone();
        }
        chat["messages"].as_array_mut().unwrap().push(message);
        chat["continue_final_message"] = field(last).into();
        chat["add_generation_prompt"] = false.into();
    }
    chat
}

/// The length of the prompt the chat route is asked `chat` with.
fn chat_prompt_len(model: &LoadedModel, chat: &Value) -> usize {
    let mut chat = chat.clone();
    chat["stream"] = true.into();
    chat["stream_options"] = json!({"include_usage": true});
    let request =
        eidola_server_engine::api::parse_request(chat.to_string().as_bytes(), &body_model(&chat));
    let prepared = pipeline::prepare(model, &SaltDeriver::new(), 1 << 20, 1, request.unwrap());
    prepared.unwrap().request.prompt.len()
}

/// The request that continues `answer`, sent back as its text alone.
fn continuing(asked: &Value, answer: &Answer) -> Value {
    let mut next = asked.clone();
    let mut items = answer.items.clone();
    let input = next["input"].as_array_mut().unwrap();
    // A continued item is the answer's first, of which the answer gave only what is new.
    if let Some(begun) = input.pop_if(|item| item.get("status").is_some()) {
        let text = |item: &Value| item["content"].as_str().unwrap().to_string();
        items[0]["content"] = (text(&begun) + &text(&items[0])).into();
    }
    items.last_mut().expect("something to continue")["status"] = "incomplete".into();
    input.extend(items);
    next
}

/// What a model reads `ids` as: its text, and each added token in its place.
fn read_as(model: &LoadedModel, ids: &[u32]) -> Vec<(Vec<u8>, bool)> {
    let mut out: Vec<(Vec<u8>, bool)> = Vec::new();
    for id in ids {
        let (bytes, added) = token_of(model, *id);
        match out.last_mut() {
            Some((text, false)) if !added => text.extend(bytes),
            _ => out.push((bytes, added)),
        }
    }
    out
}

impl Node {
    /// What the chat route says of whether `ids`, its answer to `asked`, continue.
    async fn chat_continuable(&self, ids: &[u32], asked: &Value) -> Option<bool> {
        *self.script.lock().unwrap() = ids.to_vec();
        let (status, chat) = self.node.chat_json(&as_chat(asked)).await;
        assert_eq!(status, 200, "{chat}");
        let verdict = chat["choices"][0].get("continuable");
        verdict.map(|v| v.as_bool().unwrap())
    }

    /// The answer `ids` are to `asked`, held to the chat route's verdict on the same ids;
    /// and where it is said to continue, sent back it is the text and the added tokens
    /// the model generated.
    async fn agrees(&self, model: &LoadedModel, ids: &[u32], asked: &Value) -> Answer {
        // Prompts of one length leave one room: what either answer runs out of.
        let room = prompt(model, asked).len();
        assert_eq!(chat_prompt_len(model, &as_chat(asked)), room, "{asked}");
        let answer = self.says(ids, asked).await;
        let chat = self.chat_continuable(ids, asked).await;
        assert_eq!(answer.continuable, chat, "{asked}: {answer:?}");
        if answer.continuable == Some(true) {
            let generated = &ids[..answer.usage.output_tokens as usize];
            let held = [prompt(model, asked), generated.to_vec()].concat();
            let next = prompt(model, &continuing(asked, &answer));
            assert_eq!(read_as(model, &next), read_as(model, &held), "{answer:?}");
        }
        answer
    }
}

/// `text`, a token to each of its bytes: a tag so written is text that looks like one.
fn spelled(model: &LoadedModel, text: &str) -> Vec<u32> {
    text.bytes().map(|b| ordinary(model, &[b])).collect()
}

/// **Whether an answer continues is what the chat route says of the same tokens**, in
/// every format and at every ending: cut after each token of a whole turn, sampled as
/// its text encodes and not; inside a tag or a stop sequence, held back until the cut;
/// ended by the model or by a stop sequence; and out of the window or of KV memory.
#[tokio::test(flavor = "multi_thread")]
async fn whether_an_answer_continues_is_the_chat_routes() {
    futures_util::future::join_all(MODELS.map(|dev| async move {
        let model = dev.loaded();
        let node = scripted(dev, Duration::from_micros(300), 1).await;
        let asked = request(dev, vec![message("user", "What of the weather?")]);
        let mut plain = asked.clone();
        plain["reasoning_effort"] = "none".into();
        let canonical = said(&model, &asked, &answer_items(true));
        let split = in_bytes(&model, &canonical, |at| at % 3 == 0 && at < 20);
        let mut text = plainly(&model);
        text.pop();
        let tagged = |tag: &str| [text.clone(), spelled(&model, tag)].concat();
        let scripts = [
            (&asked, canonical.clone()),
            (&asked, split),
            (&asked, tagged("</think>")),
            (&plain, tagged("<tool_call>\n")),
            (&plain, tagged("<｜DSML｜ ")),
            (&plain, tagged("")),
        ];
        let mut verdicts = BTreeMap::new();
        for (asked, ids) in scripts {
            for cut in 1..=ids.len() {
                let mut asked = asked.clone();
                asked["max_output_tokens"] = cut.into();
                let answer = node.agrees(&model, &ids, &asked).await;
                *verdicts.entry(answer.continuable).or_insert(0) += 1;
                // And cut again, soon after it goes on.
                if answer.continuable == Some(true) && cut % 3 == 0 {
                    let mut next = continuing(&asked, &answer);
                    let rest = &ids[cut..];
                    for more in [1, 4].into_iter().filter(|more| *more <= rest.len()) {
                        next["max_output_tokens"] = more.into();
                        let answer = node.agrees(&model, rest, &next).await;
                        *verdicts.entry(answer.continuable).or_insert(0) += 1;
                    }
                }
            }
        }

        // Cut where a stop sequence has begun, and ended by one.
        let mut stopping = plain.clone();
        stopping["stop"] = json!(["über quicksand"]);
        for cut in 1..=text.len() {
            stopping["max_output_tokens"] = cut.into();
            let answer = node.agrees(&model, &text, &stopping).await;
            *verdicts.entry(answer.continuable).or_insert(0) += 1;
        }
        stopping["stop"] = json!(["über"]);
        let answer = node.agrees(&model, &text, &stopping).await;
        assert_eq!(answer.continuable, None, "{}", dev.id);

        // Out of room, by the window or by memory, the same text has nowhere to go on.
        let a = ordinary(&model, b"a");
        let mut long = plain.clone();
        long.as_object_mut().unwrap().remove("max_output_tokens");
        let prompt_blocks = prompt(&model, &plain).len() as u32 / BLOCK;
        let small = scripted_with(
            dev,
            Duration::from_micros(300),
            1,
            1024,
            prompt_blocks + 8,
            DrainConfig::DEFAULT,
        )
        .await;
        for (node, room) in [(&node, "the window"), (&small, "memory")] {
            let answer = node.agrees(&model, &vec![a; 1024], &long).await;
            assert_eq!(answer.reason, Some(IncompleteReason::Context), "{room}");
            assert_eq!(answer.continuable, Some(false), "{} {room}", dev.id);
            let mut limited = long.clone();
            limited["max_output_tokens"] = (answer.usage.output_tokens - 1).into();
            let answer = node.agrees(&model, &vec![a; 1024], &limited).await;
            assert_eq!(answer.reason, Some(IncompleteReason::MaxOutputTokens));
            let continues = model.codec().format().continues_messages();
            assert_eq!(answer.continuable, Some(continues), "{} {room}", dev.id);
        }

        let continues = model.codec().format().continues_messages();
        assert_eq!(
            verdicts.contains_key(&Some(true)),
            continues,
            "{} {verdicts:?}",
            dev.id
        );
        assert!(verdicts.contains_key(&Some(false)) && verdicts.contains_key(&None));
    }))
    .await;
}

/// **An answer a stopping node cuts off can be continued, on another**: it is never
/// checked, so it has no `replay`, and says it continues wherever the chat route would of
/// the same tokens. Its request named no limit, so what the drain leaves is room.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_the_drain_cuts_continues_elsewhere() {
    futures_util::future::join_all(MODELS.map(|dev| async move {
        let model = dev.loaded();
        let draining = DrainConfig {
            withdrawal: Duration::ZERO,
            deadline: Duration::from_millis(300),
            flush: Duration::from_millis(700),
        };
        let step = Duration::from_millis(5);
        let node = scripted_with(dev, step, 1, 1024, 128, draining).await;
        let mut asked = request(dev, vec![message("user", "Hello?")]);
        asked["reasoning_effort"] = "none".into();
        asked.as_object_mut().unwrap().remove("max_output_tokens");
        let mut ids = spelled(&model, "So");
        ids.extend(spelled(&model, &" on and on".repeat(60)));
        ids.extend(plainly(&model).last());
        *node.script.lock().unwrap() = ids.clone();
        let open = node.node.respond(&asked).send().await.unwrap();
        let drain = node.drain.clone();
        let stopping = tokio::spawn(async move { drain.run().await });
        let wire = open.bytes().await.unwrap();
        stopping.abort();
        let mut events = common::events_of(&wire);
        assert_eq!(events.pop().as_deref(), Some("[DONE]"));
        let events = events.iter().map(|e| serde_json::from_str(e).unwrap());
        let cut = Answer::read(events.collect());
        let generated = cut.usage.output_tokens as usize;
        assert!((1..ids.len() - 1).contains(&generated), "{cut:?}");
        assert_eq!(cut.status, Status::Incomplete);
        assert_eq!(cut.replay, None, "{}", dev.id);

        let other = scripted(dev, step / 10, 1).await;
        let mut limited = asked.clone();
        limited["max_output_tokens"] = generated.into();
        let chat = other.chat_continuable(&ids, &limited).await;
        assert_eq!(cut.continuable, chat, "{}", dev.id);
        let continues = model.codec().format().continues_messages();
        assert_eq!(cut.continuable, Some(continues), "{}", dev.id);
        if !continues {
            return;
        }
        let next = continuing(&asked, &cut);
        let held = [prompt(&model, &asked), ids[..generated].to_vec()].concat();
        assert_eq!(
            read_as(&model, &prompt(&model, &next)),
            read_as(&model, &held)
        );
        let rest = other.says(&ids[generated..], &next).await;
        assert_eq!(rest.status, Status::Completed);
        let text = |answer: &Answer| answer.items[0]["content"].as_str().unwrap().to_string();
        assert_eq!(text(&cut) + &text(&rest), read_text(&model, &ids));
    }))
    .await;
}

/// The text of `ids`, less the end-of-sequence they end with.
fn read_text(model: &LoadedModel, ids: &[u32]) -> String {
    let (_, text) = ids.split_last().unwrap();
    let bytes = text.iter().flat_map(|id| token_of(model, *id).0).collect();
    String::from_utf8(bytes).unwrap()
}

/// An answer that is not checked, for want of a turn or for tools too long to keep, has
/// no `replay` and continues as it would with one.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_that_is_not_checked_still_continues() {
    futures_util::future::join_all(MODELS.map(|dev| async move {
        let model = dev.loaded();
        let continues = Some(model.codec().format().continues_messages());
        let node = scripted_within(dev, Duration::from_micros(300), 1, 1 << 16).await;
        let mut asked = request(dev, vec![message("user", "Hello?")]);
        asked["reasoning_effort"] = "none".into();
        asked["max_output_tokens"] = 9.into();
        let ids = spelled(&model, "So on and on and on.");
        let checked = node.agrees(&model, &ids, &asked).await;
        assert!(checked.replay.is_some(), "{} {checked:?}", dev.id);
        assert_eq!(checked.continuable, continues, "{}", dev.id);

        let busy = node.node.checks.clone().acquire_owned().await.unwrap();
        let waited = node.agrees(&model, &ids, &asked).await;
        assert_eq!(waited.replay, None, "{}", dev.id);
        assert_eq!(waited.continuable, continues, "{}", dev.id);
        drop(busy);

        let mut tooled = asked.clone();
        tooled["tools"][0]["description"] = " ".repeat(items::CHECKED_TOOLS_BYTES).into();
        let unkept = node.agrees(&model, &ids, &tooled).await;
        assert_eq!(unkept.replay, None, "{}", dev.id);
        assert_eq!(unkept.continuable, continues, "{}", dev.id);
    }))
    .await;
}

/// Of an answer a stop sequence ended, what was generated was not all given out: it has
/// no `replay`.
#[tokio::test(flavor = "multi_thread")]
async fn a_stopped_answer_has_no_replay() {
    for dev in MODELS {
        let model = dev.loaded();
        let node = scripted(dev, Duration::ZERO, 1).await;
        let mut asked = request(dev, vec![message("user", "Hello?")]);
        asked["reasoning_effort"] = "none".into();
        asked["stop"] = json!(["über"]);
        let ids = plainly(&model);
        let answer = node.says(&ids, &asked).await;
        assert_eq!(answer.status, Status::Completed);
        assert_eq!(
            answer.items[0]["content"].as_str().unwrap().trim(),
            "Let me look —"
        );
        assert_eq!(answer.replay, None, "{}", dev.id);
    }
}

/// The running count is told with text and without it: every step moves it, and a call
/// being read, which shows nothing, is told too.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_being_read_is_counted() {
    for dev in MODELS {
        let model = dev.loaded();
        let node = scripted(dev, Duration::ZERO, 1).await;
        let asked = request(dev, vec![message("user", "What of the weather?")]);
        let ids = said(&model, &asked, &answer_items(true));
        let answer = node.says(&ids, &asked).await;
        let told: BTreeMap<u32, ()> = answer.counts.iter().map(|n| (*n, ())).collect();
        // A step a token.
        assert!(
            told.len() >= ids.len(),
            "{}: {} of {}",
            dev.id,
            told.len(),
            ids.len()
        );
    }
}

/// While an answer waits to be checked, it is out of the engine and others are served; and it waits a second, then ends without `replay`.
#[tokio::test(flavor = "multi_thread")]
async fn a_check_that_gets_no_turn_holds_nothing_and_ends() {
    let model = MIMO.loaded();
    let node = scripted(&MIMO, Duration::ZERO, 1).await;
    let busy = node.node.checks.clone().acquire_owned().await.unwrap();
    let asked = request(&MIMO, vec![message("user", "Hello?")]);
    let ids = said(&model, &asked, &answer_items(true));
    *node.script.lock().unwrap() = ids.clone();
    let start = Instant::now();
    let open = node.node.respond(&asked).send().await.unwrap();
    let left = |s: &worker::Stats| s.finished == 1 && s.in_engine == 0;
    node.node.wait_for(Duration::from_millis(900), left).await;
    let other = json!({"model": MIMO.id, "messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": 3});
    let (status, _) = node.node.chat_json(&other).await;
    assert_eq!(status, 200);
    let during = start.elapsed();

    let wire = open.bytes().await.unwrap();
    let took = start.elapsed();
    assert!(during < took, "the other was served while this one waited");
    let mut events = common::events_of(&wire);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let events = events
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let answer = Answer::read(events);
    assert_eq!(answer.status, Status::Completed);
    assert_eq!(answer.replay, None);
    assert!(took >= Duration::from_secs(1), "{took:?}");
    assert!(took < Duration::from_secs(4), "{took:?}");

    drop(busy);
    assert!(node.says(&ids, &asked).await.replay.is_some());
}

/// A `replay` longer than a frame goes out in frames of the one size, on their tick, as
/// any event does, and is whole when it is read.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_replay_is_in_whole_frames() {
    use eidola_common::engine_protocol::STREAM_CADENCE;
    const TOKENS: usize = 12_000;
    let model = MIMO.loaded();
    // Slow enough that the stream's reader keeps up with it.
    let step = Duration::from_micros(200);
    let node = scripted_within(&MIMO, step, 1, 16_384).await;
    let mut asked = request(&MIMO, vec![message("user", "Hello?")]);
    asked["max_output_tokens"] = 16_000.into();
    let text = "a lighthouse keeper writes ".repeat(TOKENS / 27);
    let answer = [
        json!({"type": "reasoning", "content": "So."}),
        message("assistant", text.trim()),
        json!({"type": "function_call", "call_id": "c0", "name": "weather", "arguments": "{}"}),
    ];
    let canonical = said(&model, &asked, &answer);
    let ids = in_bytes(&model, &canonical, |_| true);
    *node.script.lock().unwrap() = ids.clone();
    let wire = node.node.respond(&asked).send().await.unwrap();
    let wire = wire.bytes().await.unwrap();
    // `events_of` holds the stream to whole frames.
    let mut events = common::events_of(&wire);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let last = events.last().unwrap();
    assert!(
        last.len() > 2 * STREAM_CADENCE.frame_bytes(),
        "{}",
        last.len()
    );
    let events = events.iter().map(|e| serde_json::from_str(e).unwrap());
    let answer = Answer::read(events.collect());
    assert!(answer.lengths() > 0);
    let mut next = asked.clone();
    let input = next["input"].as_array_mut().unwrap();
    input.extend(answer.sent_back());
    let call = &answer.items.last().unwrap()["call_id"];
    input.push(json!({"type": "function_call_output", "call_id": call, "output": "sun"}));
    let held = [prompt(&model, &asked), ids].concat();
    assert!(prompt(&model, &next).starts_with(&held));
}

/// A client that leaves ends its request in the engine.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_ends_its_request() {
    let model = MIMO.loaded();
    let node = scripted(&MIMO, Duration::from_millis(5), 1).await;
    let mut asked = request(&MIMO, vec![message("user", "Hello?")]);
    asked["max_output_tokens"] = 900.into();
    *node.script.lock().unwrap() = vec![ordinary(&model, b"a")];
    let mut open = node.node.respond(&asked).send().await.unwrap();
    open.chunk().await.unwrap().expect("the answer opened");
    drop(open);
    let left = |s: &worker::Stats| s.cancelled == 1 && s.in_engine == 0;
    node.node.wait_for(Duration::from_secs(3), left).await;
}

/// A node that is stopping ends its answers without checking them.
#[tokio::test(flavor = "multi_thread")]
async fn a_draining_node_checks_nothing() {
    let model = MIMO.loaded();
    let node = scripted(&MIMO, Duration::from_millis(30), 1).await;
    let asked = request(&MIMO, vec![message("user", "Hello?")]);
    let ids = said(&model, &asked, &answer_items(true));
    *node.script.lock().unwrap() = ids.clone();
    let open = node.node.respond(&asked).send().await.unwrap();
    let drain = node.drain.clone();
    let stopping = tokio::spawn(async move { drain.run().await });
    let wire = open.bytes().await.unwrap();
    let mut events = common::events_of(&wire);
    assert_eq!(events.pop().as_deref(), Some("[DONE]"));
    let events = events
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let answer = Answer::read(events);
    assert_eq!(answer.usage.output_tokens as usize, ids.len());
    assert_eq!(answer.replay, None);
    stopping.abort();
}

/// The dev model's own answer, a random one, is the chat route's: the same text, counts
/// and ending.
#[tokio::test(flavor = "multi_thread")]
async fn the_answer_is_the_chat_routes() {
    for dev in MODELS {
        let node = dev.start(&[]).await;
        for (text, limit) in [("Hello there", 16), ("And what of the sea?", 5)] {
            let chat = dev.user(text, limit);
            let (status, chat) = node.chat_json(&chat).await;
            assert_eq!(status, 200, "{chat}");
            let body = json!({"model": dev.id, "input": [message("user", text)], "max_output_tokens": limit, "temperature": 0.0});
            let answer = Answer::read(node.answer(&body).await);
            let of = |kind: &str| -> String {
                let items = answer.items.iter().filter(|i| i["type"] == kind);
                items.map(|i| i["content"].as_str().unwrap()).collect()
            };
            let message = &chat["choices"][0]["message"];
            let chat_text = |name: &str| message[name].as_str().unwrap_or("").to_string();
            assert_eq!(of("message"), chat_text("content"));
            assert_eq!(of("reasoning"), chat_text("reasoning_content"));
            let usage = &chat["usage"];
            assert_eq!(usage["prompt_tokens"], answer.usage.input_tokens);
            assert_eq!(usage["completion_tokens"], answer.usage.output_tokens);
            let ended = chat["choices"][0]["finish_reason"] != "length";
            assert_eq!(answer.status == Status::Completed, ended);
        }
    }
}

/// A node is not paid: a request that still has its credentials is refused, as is one in
/// the chat route's shape, and neither reaches the engine.
#[tokio::test(flavor = "multi_thread")]
async fn what_is_not_an_items_request_is_refused() {
    let node = MIMO.start(&[]).await;
    let good = json!({"model": MIMO.id, "input": [message("user", "Hi")]});
    let with = |name: &str, value: Value| {
        let mut body = good.clone();
        body[name] = value;
        body
    };
    for (body, needle) in [
        (
            with(
                "credentials",
                json!([{"token": "c3BlbmQ", "refund_key": "c3BlbmQ"}]),
            ),
            "credentials",
        ),
        (with("stream", json!(true)), "stream"),
        (
            with("max_completion_tokens", json!(3)),
            "max_completion_tokens",
        ),
        (with("max_output_tokens", json!(0)), "max_output_tokens"),
        (MIMO.user("Hi", 3), "unknown field"),
    ] {
        let response = node.respond(&body).send().await.unwrap();
        let status = response.status().as_u16();
        let refusal: Value = response.json().await.unwrap();
        common::api_suite::assert_invalid(status, &refusal, needle);
        assert!(!refusal.to_string().contains("c3BlbmQ"), "{refusal}");
    }
    assert_eq!(node.stats().submitted, 0);
}
