//! A conversation is the same prompt as items as it is as chat messages, token for
//! token, in every format: every conversation of the formats' fixtures, and generated
//! ones. What items cannot say is counted by name ([`Unsayable`]).
//!
//! The ids the chat route renders some of them to are frozen in `fixtures/items/`, which
//! the items route is held to by itself. `EIDOLA_WRITE_ITEM_FIXTURES=1` writes them again.

#[path = "support/chat_requests.rs"]
mod chat_requests;
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use common::{DEEPSEEK, DevModel, MIMO, QWEN, QWEN4, QWEN35};
use eidola_common::chat_request::ReasoningEffort;
use eidola_common::items::TokenLengths;
use eidola_common::pricing::{Prompt, PromptTier, TokenPricing, TokenRates};
use eidola_common::prompt_rules::{self, PromptFormat, Thinking};
use eidola_common::{SAFE_COST_FACTOR_DEN, SAFE_COST_FACTOR_NUM};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_server_engine::model::LoadedModel;
use eidola_server_engine::{api, items, pipeline};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;
use serde_json::{Value, json};

/// What a chat request can say and items cannot.
type Unsayable = &'static str;

const NAMESPACE_OBJECT: Unsayable = "a call whose namespace is an object";
const NAMESPACE_SCALAR: Unsayable = "a call whose namespace is a number";
const ARGUMENTS: Unsayable = "a call whose arguments are not a string";
const NO_CALL_ID: Unsayable = "a call without an id";
const NO_ANSWERED_CALL: Unsayable = "a tool message that names no call";
const NO_CONTENT: Unsayable = "a system, user or tool message without content";
const OTHERS_REASONING: Unsayable = "reasoning on a message that is not the assistant's";
const OTHERS_CALLS: Unsayable = "calls on a message that is not the assistant's";
const TOOL_ORDER: Unsayable = "a tool whose `function` does not come last, after its `type`";
const TWO_SETTINGS: Unsayable = "`enable_thinking` and a `reasoning_effort` that disagree";
const CONTINUED_PARTS: Unsayable = "a continued message whose content is a list of parts";

fn object(members: Vec<(&str, Json)>) -> Json {
    let members = members.into_iter();
    Json::Object(
        members
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

fn string(text: &str) -> Json {
    Json::Str(text.to_string())
}

/// A member, where it is given and not `null`.
fn given<'a>(object: &'a Json, name: &str) -> Option<&'a Json> {
    object.get(name).filter(|value| **value != Json::Null)
}

/// Chat messages as items that group back into them, the last left open where the
/// request continues it. `null` content is the empty text where a boundary must be
/// written out.
fn input(messages: &[Json], continues: Option<&str>) -> Result<Vec<Json>, Unsayable> {
    let mut items = Vec::new();
    let mut after_calls = false;
    for (m, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Json::as_str).unwrap();
        let continued = continues.filter(|_| m + 1 == messages.len());
        let content = given(message, "content");
        let reasoning = given(message, "reasoning_content");
        let calls = given(message, "tool_calls")
            .and_then(Json::as_array)
            .unwrap_or_default();
        if role != "assistant" {
            if reasoning.is_some() {
                return Err(OTHERS_REASONING);
            }
            if !calls.is_empty() {
                return Err(OTHERS_CALLS);
            }
            let content = content.ok_or(NO_CONTENT)?.clone();
            items.push(if role == "tool" {
                let call = given(message, "tool_call_id").ok_or(NO_ANSWERED_CALL)?;
                object(vec![
                    ("type", string("function_call_output")),
                    ("call_id", call.clone()),
                    ("output", content),
                ])
            } else {
                object(vec![
                    ("type", string("message")),
                    ("role", string(role)),
                    ("content", content),
                ])
            });
            after_calls = false;
            continue;
        }
        if let Some(reasoning) = reasoning {
            let mut item = vec![
                ("type", string("reasoning")),
                ("content", reasoning.clone()),
            ];
            if continued == Some("reasoning_content") {
                item.push(("status", string("incomplete")));
                items.push(object(item));
                break;
            }
            items.push(object(item));
        }
        let boundary = calls.is_empty() || (after_calls && reasoning.is_none());
        if content.is_some() || boundary {
            let mut item = vec![
                ("type", string("message")),
                ("role", string("assistant")),
                ("content", content.cloned().unwrap_or(string(""))),
            ];
            if calls.is_empty() {
                item.push(("phase", string("final_answer")));
            }
            if continued.is_some() {
                if matches!(content, Some(Json::Array(_))) {
                    return Err(CONTINUED_PARTS);
                }
                item.push(("status", string("incomplete")));
            }
            items.push(object(item));
        }
        for call in calls {
            let function = call.get("function").unwrap();
            let arguments = function
                .get("arguments")
                .filter(|a| matches!(a, Json::Str(_)));
            let mut item = vec![
                ("type", string("function_call")),
                ("call_id", given(call, "id").ok_or(NO_CALL_ID)?.clone()),
                ("name", function.get("name").unwrap().clone()),
                ("arguments", arguments.ok_or(ARGUMENTS)?.clone()),
            ];
            match given(call, "namespace") {
                Some(Json::Object(_)) => return Err(NAMESPACE_OBJECT),
                Some(Json::Str(namespace)) => item.push(("namespace", string(namespace))),
                Some(_) => return Err(NAMESPACE_SCALAR),
                None => {}
            }
            items.push(object(item));
        }
        after_calls = !calls.is_empty();
    }
    Ok(items)
}

/// A chat format's tool as a flat one, its members in the order they came in.
fn flat_tool(tool: &Json) -> Result<Json, Unsayable> {
    let members = tool.as_object().unwrap();
    let order: Vec<&str> = members.iter().map(|(name, _)| name.as_str()).collect();
    if !matches!(
        order[..],
        ["type", "function"] | ["type", "namespace", "function"]
    ) {
        return Err(TOOL_ORDER);
    }
    let mut flat = vec![members[0].clone()];
    flat.extend(
        tool.get("function")
            .unwrap()
            .as_object()
            .unwrap()
            .iter()
            .cloned(),
    );
    flat.extend(members[1..members.len() - 1].iter().cloned());
    Ok(Json::Object(flat))
}

/// The items request that asks what the chat request `body` asks, one the chat route
/// takes, of a model of `format`.
fn items_request(format: PromptFormat, body: &str) -> Result<String, Unsayable> {
    let chat = chat_json::parse(body).unwrap();
    let continues = match given(&chat, "continue_final_message") {
        None | Some(Json::Bool(false)) => None,
        Some(Json::Bool(true)) => Some("content"),
        Some(field) => field.as_str(),
    };
    let messages = chat.get("messages").and_then(Json::as_array).unwrap();
    let mut request = vec![
        ("model", chat.get("model").unwrap().clone()),
        ("input", Json::Array(input(messages, continues)?)),
    ];
    if let Some(tools) = given(&chat, "tools") {
        let tools = tools.as_array().unwrap().iter().map(flat_tool);
        request.push(("tools", Json::Array(tools.collect::<Result<_, _>>()?)));
    }
    for name in ["tool_choice", "stop"] {
        if let Some(value) = given(&chat, name) {
            request.push((name, value.clone()));
        }
    }
    let thinking = |enable_thinking, reasoning_effort| {
        let setting = Thinking {
            enable_thinking,
            reasoning_effort,
            continuation: None,
        };
        prompt_rules::thinking(format, setting).unwrap()
    };
    let enable = match given(&chat, "enable_thinking") {
        Some(Json::Bool(enable)) => Some(*enable),
        _ => None,
    };
    let effort = given(&chat, "reasoning_effort").and_then(Json::as_str);
    if let (Some(effort), Some(enable)) = (effort, enable)
        && (effort != "none") != enable
    {
        return Err(TWO_SETTINGS);
    }
    let effort = match (effort, enable) {
        (Some(effort), _) => Some(effort.to_string()),
        (None, Some(false)) => Some("none".to_string()),
        // On, at the format's own level.
        (None, Some(true)) => {
            let on = ReasoningEffort::ALL
                .into_iter()
                .find(|effort| thinking(None, Some(*effort)) == thinking(Some(true), None));
            Some(
                on.expect("an effort that is the format's own")
                    .as_str()
                    .to_string(),
            )
        }
        (None, None) => None,
    };
    if let Some(effort) = effort {
        request.push(("reasoning_effort", string(&effort)));
    }
    Ok(chat_json::dumps_default(&object(request)))
}

/// What `request` renders to, or how it is refused.
fn rendered(
    model: &LoadedModel,
    salts: &SaltDeriver,
    request: Result<api::ValidRequest, eidola_server_engine::error::ApiError>,
) -> Result<(Vec<u32>, Vec<std::ops::Range<u32>>), String> {
    request
        .and_then(|request| pipeline::prepare(model, salts, 1 << 24, 1, request))
        .map(|prepared| (prepared.request.prompt, prepared.request.generated_spans))
        .map_err(|e| format!("{e:?}"))
}

/// The conversations of `format`'s fixtures as chat request bodies, arguments written as
/// the strings a client sends, each once.
fn fixture_bodies(format: PromptFormat) -> Vec<(String, String)> {
    let (dir, file) = match format {
        PromptFormat::MimoV26 => ("mimo", "template_cases.json"),
        PromptFormat::DeepSeekV41 => ("deepseek", "encoding_cases.json"),
        PromptFormat::Qwen38 => ("qwen", "template_cases.json"),
        PromptFormat::Qwen35 => ("qwen35", "template_cases.json"),
        PromptFormat::Qwen4 => ("qwen4", "encoding_cases.json"),
    };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-chat/tests/fixtures")
        .join(dir)
        .join(file);
    let corpus: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut bodies: BTreeMap<String, String> = BTreeMap::new();
    for case in corpus["cases"].as_array().unwrap() {
        let Ok(mut messages) = chat_json::parse(case["messages"].as_str().unwrap()) else {
            continue;
        };
        strings_for_arguments(&mut messages);
        let mut request = vec![
            ("model", string("m")),
            ("stream", Json::Bool(true)),
            (
                "stream_options",
                object(vec![("include_usage", Json::Bool(true))]),
            ),
            ("messages", messages),
        ];
        let Ok(tools) = case["tools"].as_str().map(chat_json::parse).transpose() else {
            continue;
        };
        request.extend(tools.map(|tools| ("tools", tools)));
        let enable = case["enable_thinking"]
            .as_bool()
            .or(case["thinking"].as_bool());
        request.extend(enable.map(|on| ("enable_thinking", Json::Bool(on))));
        // The references ignore the effort with thinking off; the routes refuse the two.
        if let Some(effort) = case["reasoning_effort"]
            .as_str()
            .filter(|_| enable != Some(false))
        {
            request.push(("reasoning_effort", string(effort)));
        }
        if let Some(field) = case["continue_final_message"].as_str() {
            request.push(("continue_final_message", string(field)));
        }
        if case["continue_final_message"] == json!(true) {
            request.push(("continue_final_message", Json::Bool(true)));
        }
        let body = chat_json::dumps_default(&object(request));
        bodies
            .entry(body)
            .or_insert_with(|| case["name"].as_str().unwrap().to_string());
    }
    bodies
        .into_iter()
        .map(|(body, name)| (name, body))
        .collect()
}

fn strings_for_arguments(messages: &mut Json) {
    let Json::Array(messages) = messages else {
        return;
    };
    for message in messages {
        let Json::Object(members) = message else {
            continue;
        };
        let calls = members.iter_mut().find(|(name, _)| name == "tool_calls");
        let Some((_, Json::Array(calls))) = calls else {
            continue;
        };
        for call in calls {
            let Json::Object(call) = call else {
                continue;
            };
            let function = call.iter_mut().find(|(name, _)| name == "function");
            let Some((_, Json::Object(function))) = function else {
                continue;
            };
            for (name, value) in function {
                if name == "arguments" && matches!(value, Json::Object(_)) {
                    *value = Json::Str(chat_json::dumps_default(value));
                }
            }
        }
    }
}

/// `body` with what most often keeps a generated one from being items put right: calls
/// answered by id, a tool's `function` last, reasoning and calls on the assistant's messages alone, and content
/// where there is none. What is left unsayable or refused is left.
fn put_right(body: &str) -> String {
    let mut request = chat_json::parse(body).unwrap();
    let Json::Object(members) = &mut request else {
        unreachable!("a request is an object");
    };
    for (name, value) in members.iter_mut() {
        if let ("messages", Json::Array(messages)) = (name.as_str(), &mut *value) {
            messages.iter_mut().for_each(put_message_right);
        }
        if let ("tools", Json::Array(tools)) = (name.as_str(), value) {
            tools.retain(|tool| tool.get("type").is_some());
            for tool in tools {
                if let Json::Object(members) = tool {
                    members.sort_by_key(|(name, _)| {
                        ["type", "namespace", "function"]
                            .iter()
                            .position(|held| held == name)
                    });
                }
            }
        }
    }
    chat_json::dumps_default(&request)
}

fn put_message_right(message: &mut Json) {
    let role = message
        .get("role")
        .and_then(Json::as_str)
        .unwrap()
        .to_string();
    let content = given(message, "content").is_some();
    let answers = given(message, "tool_call_id").is_some();
    let Json::Object(members) = message else {
        unreachable!("a message is an object");
    };
    members.retain(|(name, _)| name != "name");
    if role != "assistant" {
        members.retain(|(name, _)| !matches!(name.as_str(), "reasoning_content" | "tool_calls"));
        if !content {
            members.retain(|(name, _)| name != "content");
            members.push(("content".to_string(), string("q")));
        }
        if role == "tool" && !answers {
            members.push(("tool_call_id".to_string(), string("c1")));
        }
    }
    for (name, calls) in members {
        let ("tool_calls", Json::Array(calls)) = (name.as_str(), calls) else {
            continue;
        };
        calls.retain(|call| matches!(call.get("function"), Some(Json::Object(_))));
        for call in calls {
            let Json::Object(call) = call else {
                continue;
            };
            call.retain(|(name, _)| matches!(name.as_str(), "function" | "type" | "namespace"));
            call.push(("id".to_string(), string("c1")));
            for (name, function) in call {
                if let ("function", Json::Object(function)) = (name.as_str(), function) {
                    function.retain(|(name, value)| {
                        name == "name" || (name == "arguments" && matches!(value, Json::Str(_)))
                    });
                    if !function.iter().any(|(name, _)| name == "arguments") {
                        function.push(("arguments".to_string(), string("{}")));
                    }
                }
            }
        }
    }
}

#[derive(Debug, Default)]
struct Tally {
    same: usize,
    refused_alike: usize,
    /// What the chat route's own request type refuses.
    not_chat: BTreeMap<String, usize>,
    unsayable: BTreeMap<Unsayable, usize>,
    differ: Vec<String>,
}

/// Compares the two routes' prompts for a chat request, and returns the items request
/// and ids where both render it.
fn compare(
    model: &LoadedModel,
    salts: &SaltDeriver,
    body: &str,
    tally: &mut Tally,
) -> Option<(String, Vec<u32>)> {
    let chat = match api::parse_request(body.as_bytes(), "m") {
        Ok(chat) => chat,
        Err(e) => {
            let why = format!("{e:?}");
            let why = why.split(" at line ").next().unwrap().to_string();
            *tally.not_chat.entry(why).or_default() += 1;
            return None;
        }
    };
    let chat = rendered(model, salts, Ok(chat));
    let request = match items_request(model.codec().format(), body) {
        Ok(request) => request,
        Err(what) => {
            *tally.unsayable.entry(what).or_default() += 1;
            return None;
        }
    };
    let parsed = items::parse_request(request.as_bytes(), "m").map(|(request, _)| request);
    match (chat, rendered(model, salts, parsed)) {
        (Ok(chat), Ok(items)) if chat == items => {
            tally.same += 1;
            return Some((request, chat.0));
        }
        // One setting turns thinking off where chat has two.
        (Err(chat), Err(items))
            if chat.replace("enable_thinking: ", "reasoning_effort: ") == items =>
        {
            tally.refused_alike += 1;
        }
        (chat, items) => tally.differ.push(format!(
            "{body}\n{request}\nchat:  {}\nitems: {}",
            describe(&chat),
            describe(&items)
        )),
    }
    None
}

fn describe(rendered: &Result<(Vec<u32>, Vec<std::ops::Range<u32>>), String>) -> String {
    match rendered {
        Ok((ids, spans)) => format!("{} ids, {} spans", ids.len(), spans.len()),
        Err(e) => e.clone(),
    }
}

/// A frozen conversation: its name, its items request and the ids it renders to.
type Frozen = (String, String, Vec<u32>);

fn fixture_path(format: PromptFormat) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/items")
        .join(format!("{format:?}.json.gz").to_lowercase())
}

fn frozen(format: PromptFormat) -> Vec<Frozen> {
    let file = std::fs::read(fixture_path(format)).unwrap();
    let mut json = Vec::new();
    flate2::read::GzDecoder::new(file.as_slice())
        .read_to_end(&mut json)
        .unwrap();
    serde_json::from_slice(&json).unwrap()
}

/// How many generated conversations are frozen, beside every fixture's.
const FROZEN_GENERATED: usize = 200;

fn holds(dev: &DevModel) {
    let model: Arc<LoadedModel> = dev.loaded();
    let format = model.codec().format();
    let salts = SaltDeriver::new();
    let mut kept: Vec<Frozen> = Vec::new();

    let mut fixtures = Tally::default();
    for (name, body) in fixture_bodies(format) {
        let same = compare(&model, &salts, &body, &mut fixtures);
        kept.extend(same.map(|(request, ids)| (name, request, ids)));
    }
    eprintln!("{format:?} fixtures: {fixtures:#?}");
    assert!(
        fixtures.differ.is_empty(),
        "{}",
        fixtures.differ.join("\n\n")
    );
    assert!(
        fixtures.same > 100,
        "only {} fixtures rendered",
        fixtures.same
    );

    // The first ones are the same on every run, to be frozen and to say that enough of
    // them render; the rest are not.
    for (mut runner, cases, same_every_run) in [
        (TestRunner::deterministic(), 1500, true),
        (TestRunner::default(), 1500, false),
    ] {
        let (mut generated, mut sayable) = (Tally::default(), Tally::default());
        for case in 0..cases {
            let body = chat_requests::request()
                .new_tree(&mut runner)
                .unwrap()
                .current();
            compare(&model, &salts, &body, &mut generated);
            let same = compare(&model, &salts, &put_right(&body), &mut sayable);
            if same_every_run && kept.len() < fixtures.same + FROZEN_GENERATED {
                let name = format!("generated/{case}");
                kept.extend(same.map(|(request, ids)| (name, request, ids)));
            }
        }
        for (name, tally) in [("generated", generated), ("put right", sayable)] {
            eprintln!("{format:?} {name}: {tally:#?}");
            assert!(tally.differ.is_empty(), "{}", tally.differ[0]);
            if same_every_run {
                assert!(tally.same > 40, "only {} {name} rendered", tally.same);
            }
        }
    }

    if std::env::var_os("EIDOLA_WRITE_ITEM_FIXTURES").is_some() {
        let path = fixture_path(format);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut out = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
        out.write_all(&serde_json::to_vec(&kept).unwrap()).unwrap();
        std::fs::write(path, out.finish().unwrap()).unwrap();
    }

    let frozen = frozen(format);
    assert!(
        frozen.len() > 100 + FROZEN_GENERATED,
        "{} frozen",
        frozen.len()
    );
    for (name, request, ids) in frozen {
        let parsed = items::parse_request(request.as_bytes(), "m").map(|(request, _)| request);
        let (got, _) = rendered(&model, &salts, parsed).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got, ids, "{name}");
    }
}

#[test]
fn mimo_items_are_the_prompt_their_messages_are() {
    holds(&MIMO);
}

#[test]
fn deepseek_items_are_the_prompt_their_messages_are() {
    holds(&DEEPSEEK);
}

#[test]
fn qwen38_items_are_the_prompt_their_messages_are() {
    holds(&QWEN);
}

#[test]
fn qwen35_items_are_the_prompt_their_messages_are() {
    holds(&QWEN35);
}

#[test]
fn qwen4_items_are_the_prompt_their_messages_are() {
    holds(&QWEN4);
}

/// The one thing that is not written alike by both: an assistant message with no content
/// is an empty one where its boundary is written out. They are one prompt wherever it
/// stands, with calls or without, after reasoning or not.
#[test]
fn empty_content_is_no_content() {
    let salts = SaltDeriver::new();
    for dev in [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4] {
        let model = dev.loaded();
        let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}});
        let text = |role: &str| json!({"role": role, "content": "x"});
        let befores = [
            vec![],
            vec![text("assistant")],
            vec![json!({"role": "assistant", "content": null, "tool_calls": [call("b")]})],
        ];
        let afters = [
            vec![],
            vec![text("user")],
            vec![json!({"role": "tool", "tool_call_id": "c0", "content": "t"})],
            vec![text("assistant"), text("user")],
        ];
        let mut rendered_alike = 0;
        for before in &befores {
            for after in &afters {
                for (calls, reasoning, tools, effort) in settings(3) {
                    let prompt = |content: Value| {
                        let mut message = json!({"role": "assistant", "content": content});
                        if let Some(reasoning) = reasoning {
                            message["reasoning_content"] = json!(reasoning);
                        }
                        if calls > 0 {
                            message["tool_calls"] =
                                (0..calls).map(|c| call(&format!("c{c}"))).collect();
                        }
                        let messages = [
                            vec![text("user")],
                            before.clone(),
                            vec![message],
                            after.clone(),
                        ]
                        .concat();
                        let mut body = json!({"model": "m", "stream": true, "stream_options": {"include_usage": true}, "messages": messages});
                        if tools {
                            body["tools"] =
                                json!([{"type": "function", "function": {"name": "f"}}]);
                        }
                        if let Some(effort) = effort {
                            body["reasoning_effort"] = json!(effort);
                        }
                        rendered(
                            &model,
                            &salts,
                            api::parse_request(body.to_string().as_bytes(), "m"),
                        )
                    };
                    let (null, empty) = (prompt(Value::Null), prompt(json!("")));
                    rendered_alike += usize::from(null.is_ok());
                    assert_eq!(null, empty, "{}", dev.id);
                }
            }
        }
        assert!(rendered_alike > 400, "{}: {rendered_alike}", dev.id);
    }
}

/// **Token lengths that are not their text's are as good as none**: whether they do not
/// add up to it or cut a piece that is no token, the prompt is the one without them, and
/// a window that one fits is enough however many ids the wrong ones began with.
#[test]
fn lengths_that_are_not_the_texts_change_nothing() {
    let salts = SaltDeriver::new();
    let text = "hello there zqxjkvwy";
    for (dev, around) in [
        (&MIMO, 0),
        (&DEEPSEEK, 0),
        // These write a blank line before an answer's text, which its tokens cover too.
        (&QWEN, 2),
        (&QWEN35, 2),
        (&QWEN4, 0),
    ] {
        let bytes = text.len() + around;
        let model = dev.loaded();
        let prompt = |lengths: Option<Vec<usize>>, window: u32| {
            let mut answer = json!({"type": "message", "role": "assistant", "content": text});
            if let Some(lengths) = lengths {
                answer["tokens"] = json!(TokenLengths::from_lengths(lengths).unwrap().as_str());
            }
            let body = json!({"model": "m", "input": [
                {"type": "message", "role": "user", "content": "q"},
                {"type": "reasoning", "content": "r"},
                answer,
                {"type": "function_call_output", "call_id": "c", "output": "t"},
            ]});
            let (request, _) = items::parse_request(body.to_string().as_bytes(), "m").unwrap();
            pipeline::prepare(&model, &salts, window, 1, request)
                .map(|prepared| prepared.request.prompt)
                .map_err(|e| format!("{e:?}"))
        };
        let plain = prompt(None, 1 << 20).unwrap();
        // A token a byte is a split of it, and another prompt.
        let split = prompt(Some(vec![1; bytes]), 1 << 20).unwrap();
        assert!(split.len() > plain.len(), "{}", dev.id);
        let window = plain.len() as u32 + 1;
        assert!(prompt(Some(vec![1; bytes]), window).is_err(), "{}", dev.id);
        for lengths in [
            vec![1],
            vec![1; bytes - 1],
            vec![1; bytes + 1],
            vec![255; 40],
            vec![bytes],
            [vec![1; bytes - 8], vec![8]].concat(),
        ] {
            for window in [1 << 20, window] {
                let same = prompt(Some(lengths.clone()), window);
                assert_eq!(same.as_ref(), Ok(&plain), "{}: {lengths:?}", dev.id);
            }
        }
    }
}

/// Every count of calls below `calls`, with each reasoning, tools and effort.
fn settings(calls: usize) -> Vec<(usize, Option<&'static str>, bool, Option<&'static str>)> {
    let mut all = Vec::new();
    for call in 0..calls {
        for reasoning in [None, Some(""), Some("r")] {
            for tools in [false, true] {
                for effort in [None, Some("none"), Some("high")] {
                    all.push((call, reasoning, tools, effort));
                }
            }
        }
    }
    all
}

/// `request` with the token lengths `lengths` gives for each assistant item's text.
fn with_lengths(
    request: &str,
    mut lengths: impl FnMut(&str) -> Option<TokenLengths>,
) -> eidola_common::items::Request {
    use eidola_common::items::{Content, Item, Role};
    let mut request: eidola_common::items::Request = serde_json::from_str(request).unwrap();
    for item in &mut request.input {
        match item {
            Item::Message {
                role: Role::Assistant,
                content: Content::Text(text),
                tokens,
                ..
            }
            | Item::Reasoning {
                content: text,
                tokens,
                ..
            } => *tokens = lengths(text),
            Item::FunctionCall {
                arguments, tokens, ..
            } => *tokens = lengths(arguments),
            _ => {}
        }
    }
    request
}

/// Prices that go up with the prompt's length, down with it, and stay.
fn pricings() -> [TokenPricing; 3] {
    let rates = |prompt: u64, completion: u64| TokenRates {
        prompt,
        cached_prompt: Some(prompt / 10),
        completion,
    };
    let tier = |prompt_tokens_gte, rates| PromptTier {
        prompt_tokens_gte,
        rates,
    };
    [
        TokenPricing::flat(rates(150_001, 2_500_003)),
        TokenPricing::new(
            rates(150_001, 2_500_003),
            &[
                tier(60, rates(900_007, 100)),
                tier(400, rates(50, 9_000_001)),
            ],
        )
        .unwrap(),
        TokenPricing::new(rates(7_000_000, 5), &[tier(90, rates(11, 3))]).unwrap(),
    ]
}

/// The most tokens a format writes of its own where a request has tools.
const TOOLS_PREAMBLE: u64 = 400;

/// The most tokens a call costs as part of a chat message beyond what it does as an item:
/// the 21 bytes more of its JSON, with a `namespace` of `null`.
const CHAT_CALL_TOKENS: i64 = 14;

/// Holds every price of `request` to what the node counted of it.
fn priced(request: &eidola_common::items::Request, tokens: u64, name: &str) -> u64 {
    let chargeable = eidola_common::items::prompt_tokens(&request.input, request.tools.as_deref());
    for pricing in pricings() {
        for prompt in [
            Prompt::counted(chargeable, 1 << 20),
            // A window the prompt fills.
            Prompt::counted(chargeable, tokens),
            Prompt::Declared {
                cached_tokens: tokens / 2,
                new_tokens: tokens - tokens / 2,
            },
        ] {
            for ceiling in [0, 1, 4096] {
                let hold = pricing.hold(prompt, ceiling).unwrap();
                for output in [0, 1, ceiling, ceiling + 9] {
                    let charge = pricing.charge(prompt, ceiling, tokens, output).unwrap();
                    assert!(charge <= hold, "{name}: {charge} > {hold}, {prompt:?}");
                }
            }
        }
    }
    chargeable
}

/// **No request the node renders is charged past its hold**, by the node's own count of
/// its prompt, whatever token lengths it gives: every fixture's conversation and
/// generated ones, each as it is, with a length for every byte (and for the blank line
/// some formats write before an answer's text), and with lengths that are not its text's.
fn prices(dev: &DevModel) {
    let model: Arc<LoadedModel> = dev.loaded();
    let format = model.codec().format();
    let salts = SaltDeriver::new();
    let mut bodies = fixture_bodies(format);
    let chat = |messages: Value| {
        json!({"model": "m", "stream": true, "stream_options": {"include_usage": true},
               "messages": messages})
        .to_string()
    };
    let long = "a b".repeat(2000);
    bodies.push((
        "long".into(),
        chat(json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": long, "content": long},
            {"role": "user", "content": "q"},
        ])),
    ));
    // Turns still going on, which every format writes whole, so that a token a byte makes
    // each of them longer.
    let denser = [("a turn", "hello there"), ("a long turn", &long)];
    for (name, text) in denser {
        let call = json!({"id": "c", "type": "function",
                          "function": {"name": "look", "arguments": "{\"q\": \"the tides\"}"}});
        let turn = chat(json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": text, "content": text,
             "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": "q"},
        ]));
        bodies.push((name.into(), turn));
    }
    // The call that costs the most more as a chat message.
    bodies.push((
        "a bare call".into(),
        chat(json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                "namespace": null, "function": {"name": "f", "arguments": "{}"}}]},
        ])),
    ));
    let same_every_run = bodies.len();
    let mut runner = TestRunner::default();
    for case in 0..1000 {
        let body = chat_requests::request().new_tree(&mut runner).unwrap();
        bodies.push((format!("generated/{case}"), put_right(&body.current())));
    }
    let count = |request: &str| {
        let parsed = items::parse_request(request.as_bytes(), "m").map(|(request, _)| request);
        rendered(&model, &salts, parsed).map(|(ids, _)| ids.len() as u64)
    };
    let (mut counted, mut priced_every_run) = (0, 0);
    let mut found_denser = BTreeSet::new();
    let mut worst = (0i64, 0u64, String::new());
    let mut against_chat = (i64::MAX, String::new());
    for (at, (case, body)) in bodies.into_iter().enumerate() {
        let chat = api::parse_request(body.as_bytes(), "m");
        if rendered(&model, &salts, chat).is_err() {
            continue;
        }
        let Ok(request) = items_request(format, &body) else {
            continue;
        };
        let Ok(plain) = count(&request) else { continue };
        for (kind, sent) in [
            ("plain", with_lengths(&request, |_| None)),
            (
                "dense",
                with_lengths(&request, |text| {
                    TokenLengths::from_lengths(text.bytes().map(|_| 1))
                }),
            ),
            (
                "dense after a blank line",
                with_lengths(&request, |text| {
                    TokenLengths::from_lengths((0..text.len() + 2).map(|_| 1))
                }),
            ),
            (
                "odd",
                with_lengths(&request, |text| {
                    TokenLengths::from_lengths((0..text.len() * 2).map(|i| i % 7 + 1))
                }),
            ),
        ] {
            // Generated cases differ by run, so a failure says what was sent.
            let name = format!("{case}, {kind}: {body}");
            let tokens = count(&serde_json::to_string(&sent).unwrap())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let chargeable = priced(&sent, tokens, &name);
            counted += 1;
            priced_every_run += usize::from(at < same_every_run);
            if kind.starts_with("dense") && tokens > plain {
                found_denser.insert(case.clone());
            }
            // What the contract says of a prompt's count: the clamp lets through at most
            // half again what is charged, and a format's own words about tools.
            let tools = if sent.tools.is_some() {
                TOOLS_PREAMBLE
            } else {
                0
            };
            assert!(
                tokens.saturating_sub(tools) * SAFE_COST_FACTOR_DEN
                    <= chargeable * SAFE_COST_FACTOR_NUM,
                "{name}: {tokens} tokens charged as {chargeable}"
            );
            // Every token a length says there is, is paid for.
            let said: u64 = sent
                .input
                .iter()
                .filter_map(|item| item.tokens())
                .map(TokenLengths::count)
                .sum();
            assert!(chargeable >= said, "{name}: {said} lengths, {chargeable}");
            let under = tokens as i64 - chargeable as i64;
            if under > worst.0 {
                worst = (under, tokens, format!("{case}, {kind}"));
            }
            if kind == "plain" {
                let chat: Value = serde_json::from_str(&body).unwrap();
                let as_chat = eidola_common::prompt_charge(
                    chat["messages"].as_array().unwrap(),
                    chat["tools"].as_array().map(Vec::as_slice),
                );
                let over = chargeable as i64 - as_chat.chargeable_prompt_tokens() as i64;
                // The same conversation costs no less than it does as chat messages, but
                // for what a call is written with there and not here.
                let calls: usize = chat["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|message| message["tool_calls"].as_array().map_or(0, Vec::len))
                    .sum();
                assert!(over >= -CHAT_CALL_TOKENS * calls as i64, "{name}: {over}");
                if over < against_chat.0 {
                    against_chat = (over, case.clone());
                }
            }
        }
    }
    eprintln!(
        "{format:?}: {counted} priced, {} requests denser; most under {worst:?}; least against chat {against_chat:?}",
        found_denser.len()
    );
    assert!(priced_every_run > 300, "{priced_every_run}");
    for (name, _) in denser {
        assert!(
            found_denser.contains(name),
            "{format:?}: {name} is no denser"
        );
    }
}

#[test]
fn no_rendered_items_are_charged_past_their_hold() {
    for dev in [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4] {
        prices(dev);
    }
}
