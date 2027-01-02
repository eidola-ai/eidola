//! A conversation is the same prompt as items as it is as chat messages, token for
//! token, in every format: every conversation of the formats' fixtures, and generated
//! ones, given to the prompt's renderer as they are and as the items request that says
//! the same. What items cannot say is counted by name ([`Unsayable`]).
//!
//! The ids some of them render to as messages are frozen in `fixtures/items/`, which the
//! items are held to by themselves. `EIDOLA_WRITE_ITEM_FIXTURES=1` writes them again.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use common::as_items::{Unsayable, given, items_request, strings_for_arguments};
use common::conversations::{self, put_right};
use common::{DEEPSEEK, DevModel, MIMO, MUSE, QWEN, QWEN4, QWEN35};
use eidola_common::engine_protocol::{ContinueField, SubsetError};
use eidola_common::items::TokenLengths;
use eidola_common::pricing::{Prompt, PromptTier, TokenPricing, TokenRates};
use eidola_common::prompt_rules::{self, PromptFormat, ReasoningEffort, Thinking, Thinks};
use eidola_common::{SAFE_COST_FACTOR_DEN, SAFE_COST_FACTOR_NUM};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_server_engine::error::ApiError;
use eidola_server_engine::items::{self, ValidRequest};
use eidola_server_engine::model::LoadedModel;
use eidola_server_engine::pipeline::{self, Prepared};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::TestRunner;
use serde_json::{Value, json};

/// What `request` renders to, or how it is refused.
fn rendered(
    model: &LoadedModel,
    salts: &SaltDeriver,
    request: Result<ValidRequest, ApiError>,
) -> Result<(Vec<u32>, Vec<std::ops::Range<u32>>), String> {
    outcome(request.and_then(|request| pipeline::prepare(model, salts, 1 << 24, 1, request)))
}

/// What the conversation of `messages` renders to, or how it is refused.
fn rendered_messages(
    model: &LoadedModel,
    salts: &SaltDeriver,
    (request, messages): (ValidRequest, Json),
) -> Result<(Vec<u32>, Vec<std::ops::Range<u32>>), String> {
    outcome(pipeline::prepare_messages(
        model,
        salts,
        1 << 24,
        1,
        request,
        messages,
    ))
}

fn outcome(
    prepared: Result<Prepared, ApiError>,
) -> Result<(Vec<u32>, Vec<std::ops::Range<u32>>), String> {
    prepared
        .map(|prepared| (prepared.request.prompt, prepared.request.generated_spans))
        .map_err(|e| format!("{e:?}"))
}

/// The request of the conversation `body` asks about, and its messages, which are given to
/// the renderer as they are. `None` where no request may ask it, whatever its
/// messages: its effort is no level, or a tool asks for structured outputs.
fn as_messages(body: &str) -> Option<(ValidRequest, Json)> {
    let asked = chat_json::parse(body).unwrap();
    let text = |name: &str| given(&asked, name).and_then(Json::as_str);
    let tools = given(&asked, "tools").filter(|_| text("tool_choice") != Some("none"));
    let strict = |tool: &Json| tool.get("function")?.get("strict").cloned();
    let defined = given(&asked, "tools").and_then(Json::as_array);
    if (defined.unwrap_or_default().iter()).any(|tool| strict(tool) == Some(Json::Bool(true))) {
        return None;
    }
    let stop = given(&asked, "stop").and_then(Json::as_array);
    let reasoning_effort = match text("reasoning_effort") {
        Some(effort) => Some(ReasoningEffort::parse(effort)?),
        None => None,
    };
    let request = ValidRequest {
        items: Vec::new(),
        parse_tools: tools
            .and_then(Json::as_array)
            .is_some_and(|tools| !tools.is_empty()),
        tools: tools.cloned(),
        max_output_tokens: None,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        seed: None,
        stop: stop
            .unwrap_or_default()
            .iter()
            .map(|stop| stop.as_str().unwrap().to_string())
            .collect(),
        cache_key: None,
        continuation: match given(&asked, "continue_final_message") {
            None | Some(Json::Bool(false)) => None,
            Some(Json::Str(field)) if field == "reasoning_content" => {
                Some(ContinueField::ReasoningContent)
            }
            Some(_) => Some(ContinueField::Content),
        },
        cached_prefix: None,
        reasoning_effort,
    };
    Some((request, asked.get("messages").unwrap().clone()))
}

/// An effort that is `format`'s own level, which its template reasons at where it is
/// told only to reason.
fn own_effort(format: PromptFormat) -> ReasoningEffort {
    let rendered = |effort| {
        let setting = Thinking {
            reasoning_effort: Some(effort),
            continuation: None,
        };
        prompt_rules::thinking(format, setting).unwrap().unwrap()
    };
    let own = match prompt_rules::default_thinking(format) {
        Thinks::Off => Thinks::On(None),
        own => own,
    };
    ReasoningEffort::ALL
        .into_iter()
        .find(|effort| rendered(*effort) == own)
        .expect("an effort that is the format's own")
}

/// The items requests of Muse's fixtures, which are items themselves.
fn muse_fixture_requests() -> Vec<(String, String)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-chat/tests/fixtures/muse/encoding_cases.json");
    let corpus: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = corpus["cases"].as_array().unwrap().iter();
    let requests = cases.map(|case| {
        let mut request = json!({"model": "m", "input": case["items"]});
        if let Some(tools) = case["tools"].as_str() {
            let mut tools: Vec<Value> = serde_json::from_str(tools).unwrap();
            for tool in &mut tools {
                let tool = tool.as_object_mut().unwrap();
                let Some(Value::Object(function)) = tool.remove("function") else {
                    panic!("a tool that is no function");
                };
                tool.extend(function);
            }
            request["tools"] = tools.into();
        }
        if let Some(effort) = case["effort"].as_str() {
            request["reasoning_effort"] = effort.into();
        }
        let name = case["name"].as_str().unwrap().to_string();
        (name, request.to_string())
    });
    requests.collect()
}

/// The conversations of `format`'s fixtures as their templates take them, arguments written as
/// the strings a client sends, each once; none of a format's that is written for items.
fn fixture_bodies(format: PromptFormat) -> Vec<(String, String)> {
    let (dir, file) = match format {
        PromptFormat::MimoV26 => ("mimo", "template_cases.json"),
        PromptFormat::DeepSeekV41 => ("deepseek", "encoding_cases.json"),
        PromptFormat::Qwen38 => ("qwen", "template_cases.json"),
        PromptFormat::Qwen35 => ("qwen35", "template_cases.json"),
        PromptFormat::Qwen4 => ("qwen4", "encoding_cases.json"),
        PromptFormat::MuseGlimmer15 => return Vec::new(),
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
            ("model".to_string(), Json::Str("m".into())),
            ("messages".to_string(), messages),
        ];
        let Ok(tools) = case["tools"].as_str().map(chat_json::parse).transpose() else {
            continue;
        };
        request.extend(tools.map(|tools| ("tools".to_string(), tools)));
        let mut set = |name: &str, value: &str| {
            request.push((name.to_string(), Json::Str(value.to_string())));
        };
        let enable = case["enable_thinking"]
            .as_bool()
            .or(case["thinking"].as_bool());
        // The references ignore the effort with thinking off.
        match (case["reasoning_effort"].as_str(), enable) {
            (_, Some(false)) => set("reasoning_effort", "none"),
            (Some(effort), _) => set("reasoning_effort", effort),
            (None, Some(true)) => set("reasoning_effort", own_effort(format).as_str()),
            (None, None) => {}
        }
        if let Some(field) = case["continue_final_message"].as_str() {
            set("continue_final_message", field);
        }
        if case["continue_final_message"] == json!(true) {
            request.push(("continue_final_message".to_string(), Json::Bool(true)));
        }
        let body = chat_json::dumps_default(&Json::Object(request));
        bodies
            .entry(body)
            .or_insert_with(|| case["name"].as_str().unwrap().to_string());
    }
    bodies
        .into_iter()
        .map(|(body, name)| (name, body))
        .collect()
}

#[derive(Debug, Default)]
struct Tally {
    same: usize,
    refused_alike: usize,
    unsayable: BTreeMap<Unsayable, usize>,
    differ: Vec<String>,
}

/// Compares a conversation's prompt as messages with its prompt as items, and returns
/// the items request and ids where both render it.
fn compare(
    model: &LoadedModel,
    salts: &SaltDeriver,
    body: &str,
    tally: &mut Tally,
) -> Option<(String, Vec<u32>)> {
    let request = match items_request(body) {
        Ok(request) => request,
        Err(what) => {
            *tally.unsayable.entry(what).or_default() += 1;
            return None;
        }
    };
    let Some(messages) = as_messages(body) else {
        let parsed = items::parse_request(request.as_bytes(), "m");
        assert!(parsed.is_err(), "{request}");
        tally.refused_alike += 1;
        return None;
    };
    let messages = rendered_messages(model, salts, messages);
    let parsed = items::parse_request(request.as_bytes(), "m").map(|(request, _)| request);
    match (messages, rendered(model, salts, parsed)) {
        (Ok(messages), Ok(items)) if messages == items => {
            tally.same += 1;
            return Some((request, messages.0));
        }
        // What a request is read by comes before its format's own rules.
        (Err(messages), Err(items))
            if messages == items
                || items.contains("invalid request body")
                || items.contains(&SubsetError::ArgumentsTooDeep.to_string()) =>
        {
            tally.refused_alike += 1;
        }
        (messages, items) => tally.differ.push(format!(
            "{body}\n{request}\nmessages: {}\nitems: {}",
            describe(&messages),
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
            let body = conversations::request()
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
                        let mut body = json!({"model": "m", "messages": messages});
                        if tools {
                            body["tools"] =
                                json!([{"type": "function", "function": {"name": "f"}}]);
                        }
                        if let Some(effort) = effort {
                            body["reasoning_effort"] = json!(effort);
                        }
                        rendered_messages(&model, &salts, as_messages(&body.to_string()).unwrap())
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
        (&MUSE, 0),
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
            Item::Unfinished { content, tokens } => *tokens = lengths(content),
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

/// The most tokens `format` writes of its own in every prompt, past what a request's
/// allowance covers: Muse's system message names its model and its recipients.
fn preamble(format: PromptFormat) -> u64 {
    match format {
        PromptFormat::MuseGlimmer15 => 128,
        _ => 0,
    }
}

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
    let chat = |messages: Value| json!({"model": "m", "messages": messages}).to_string();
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
    bodies.push((
        "a bare call".into(),
        chat(json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                "namespace": null, "function": {"name": "f", "arguments": "{}"}}]},
        ])),
    ));
    let said = |(name, body): (String, String)| Some((name, items_request(&body).ok()?));
    let mut requests: Vec<_> = bodies.into_iter().filter_map(said).collect();
    if format == PromptFormat::MuseGlimmer15 {
        requests.extend(muse_fixture_requests());
    }
    let same_every_run = requests.len();
    let mut runner = TestRunner::default();
    requests.extend((0..1000).filter_map(|case| {
        let body = conversations::request().new_tree(&mut runner).unwrap();
        said((format!("generated/{case}"), put_right(&body.current())))
    }));
    // Going on from a half-written call: of everything a format writes there, of as many
    // tags as its text can have, and of no tag at all.
    let parameter = "<｜DSML｜ parameter name=\"a\" string=\"true\"></｜DSML｜ parameter>";
    let dsml = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n".to_string();
    let raws = [
        String::new(),
        "\n".into(),
        format!("<tool_call>\n<function=look>\n<parameter=q>\n{long}"),
        format!("{dsml}{}", parameter.repeat(400)),
        format!("{dsml}<｜DSML｜ parameter name=\"a\" string=\"true\">{long}"),
        long.clone(),
    ];
    let says = |role: &str, text: &str| json!({"type": "message", "role": role, "content": text});
    for raw in &raws {
        for said in ["", "Let me look."] {
            let mut input = vec![says("user", "q")];
            if !said.is_empty() {
                input.push(json!({"type": "reasoning", "content": said}));
                input.push(says("assistant", said));
            }
            input.push(json!({"type": "unfinished", "content": raw}));
            let request = json!({"model": "m", "input": input}).to_string();
            requests.push((format!("unfinished/{}", requests.len()), request));
        }
    }
    let count = |request: &str| {
        let parsed = items::parse_request(request.as_bytes(), "m").map(|(request, _)| request);
        rendered(&model, &salts, parsed).map(|(ids, _)| ids.len() as u64)
    };
    let (mut counted, mut priced_every_run) = (0, 0);
    let mut found_denser = BTreeSet::new();
    let mut worst = (0i64, 0u64, String::new());
    let mut unfinished_counted = 0;
    for (at, (case, request)) in requests.into_iter().enumerate() {
        let Ok(plain) = count(&request) else { continue };
        unfinished_counted += usize::from(case.starts_with("unfinished"));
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
            let name = format!("{case}, {kind}: {request}");
            let tokens = count(&serde_json::to_string(&sent).unwrap())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let chargeable = priced(&sent, tokens, &name);
            counted += 1;
            priced_every_run += usize::from(at < same_every_run);
            if kind.starts_with("dense") && tokens > plain {
                found_denser.insert(case.clone());
            }
            // What the contract says of a prompt's count: the clamp lets through at most
            // half again what is charged, and a format's own words.
            let own = match sent.tools {
                Some(_) => TOOLS_PREAMBLE,
                None => 0,
            } + preamble(format);
            assert!(
                tokens.saturating_sub(own) * SAFE_COST_FACTOR_DEN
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
        }
    }
    eprintln!(
        "{format:?}: {counted} priced, {} requests denser; most under {worst:?}",
        found_denser.len()
    );
    assert!(priced_every_run > 300, "{priced_every_run}");
    let takes = usize::from(format.continues_unfinished());
    assert_eq!(unfinished_counted, takes * 2 * raws.len());
    for (name, _) in denser {
        assert!(
            found_denser.contains(name),
            "{format:?}: {name} is no denser"
        );
    }
}

#[test]
fn no_rendered_items_are_charged_past_their_hold() {
    for dev in [&MIMO, &DEEPSEEK, &QWEN, &QWEN35, &QWEN4, &MUSE] {
        prices(dev);
    }
}
