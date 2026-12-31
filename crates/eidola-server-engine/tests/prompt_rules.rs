//! The node's renderers are held to the shared prompt rules
//! (`eidola_common::prompt_rules`), both ways: for every request generated that the
//! node's wire subset accepts, the rules accept it exactly when its format renders it.
//! A request the rules accept and the renderer refuses would be refused after it was
//! paid for; one the rules refuse and the renderer would render is refused for nothing.
//!
//! The requests are generated where the formats differ: tool definitions and replayed
//! tool calls with nested, odd or doubly encoded arguments, role orders and system
//! placement, whitespace-only, `null` and split content, reasoning, stop sequences and
//! continuations. Each runs through the node's own parse (`api::parse_request`), then
//! [`pipeline::check_format`] and the renderer and tokenizer behind it
//! ([`pipeline::prepare_checked`]). `PROPTEST_CASES` sets the cases per format (256 by
//! default).
//!
//! The generated requests carry thinking settings too (`enable_thinking`,
//! `reasoning_effort`). What each renders is enumerated against the formats' references
//! ([`thinking_settings_render_as_their_references_do`]).

mod common;

use common::ChatParts as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::chat_request::ReasoningEffort;
use eidola_common::prompt_rules::{self, PromptFormat, Thinking};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json as chat_json;
use eidola_engine_chat::{ChatInput, deepseek, mimo, qwen, qwen4};
use eidola_server_engine::api::parse_request;
use eidola_server_engine::error::ApiError;
use eidola_server_engine::model::{Codec, LoadedModel, Served, TextPrompt};
use eidola_server_engine::pipeline;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
use serde_json::{Value, json};

/// A JSON tree that can repeat a key, written as text.
#[derive(Clone, Debug)]
enum T {
    Null,
    Bool(bool),
    Num(&'static str),
    Str(String),
    Arr(Vec<T>),
    Obj(Vec<(&'static str, T)>),
}

impl T {
    fn write(&self, out: &mut String) {
        match self {
            T::Null => out.push_str("null"),
            T::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            T::Num(n) => out.push_str(n),
            T::Str(s) => out.push_str(&serde_json::to_string(s).unwrap()),
            T::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write(out);
                }
                out.push(']');
            }
            T::Obj(members) => {
                out.push('{');
                for (i, (key, value)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).unwrap());
                    out.push(':');
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// Text the formats read differently: Python's whitespace, the Qwen templates' markers,
/// DeepSeek's image placeholder and DSML token, private-use characters.
const TEXT: &[&str] = &[
    "",
    "a",
    "hi",
    " ",
    "\n",
    "\u{1c}",
    "\u{a0}",
    "\u{3000}",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "</thi",
    "nk>",
    "<\u{ff5c}deepseek_image\u{ff5c}>",
    "\u{ff5c}DSML",
    "\u{ff5c}DSML\u{ff5c}",
    "\u{ff5c}",
    "<\u{ff5c}DSML\u{ff5c} invoke",
    "::",
    "\u{e000}",
    "<|im_end|>",
    "\"",
    "{",
];

fn text() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::sample::select(TEXT), 0..4).prop_map(|parts| parts.concat())
}

/// Encoded arguments: JSON fragments, and whole texts at the decoders' bounds.
const ENCODED: &[&str] = &[
    "{",
    "}",
    "[",
    "]",
    ":",
    ",",
    " ",
    "\u{a0}",
    "\u{1c}",
    "\"a\"",
    "\"k\":",
    "1",
    "-",
    "1.",
    "1e400",
    "null",
    "true",
    "NaN",
    "Infinity",
    "-Infinity",
    "\"\\ud800\"",
    "\"\\udc00\"",
    "\\ud800",
    "\"\\ud83d\\ude00\"",
    "x",
];

/// Whole encoded texts at the decoder's edges: each is also replayed in every
/// format's tool-call shapes on every run ([`edges`]).
fn encoded_edges() -> Vec<String> {
    vec![
        String::new(),
        "  ".into(),
        "{}".into(),
        "{\"a\": 1, \"a\": [2]}".into(),
        "{\"a\": {\"b\": [1, {\"c\": null}]}}".into(),
        "[{}, {\"a\": 1}]".into(),
        "[{}, 1]".into(),
        "[]".into(),
        "42".into(),
        "\"{\\\"a\\\": 1}\"".into(),
        "\"\\\"\\\\ud800\\\"\"".into(),
        "\"\\ud800\"".into(),
        "{\"a\": NaN}".into(),
        "{\"a\": 1e400}".into(),
        "\u{a0}{\"a\": 1}\u{3000}".into(),
        format!("{{\"a\": {}}}", "7".repeat(4300)),
        format!("{{\"a\": {}}}", "7".repeat(4301)),
        format!("{{\"a\": {}{}}}", "[".repeat(253), "]".repeat(253)),
        format!("{{\"a\": {}1{}}}", "[".repeat(254), "]".repeat(254)),
        format!("{{\"a\": {}{}}}", "[".repeat(255), "]".repeat(255)),
        format!("{{\"a\": {}1{}}}", "[".repeat(255), "]".repeat(255)),
        format!("{}{}", "[".repeat(257), "]".repeat(257)),
    ]
}

fn encoded() -> impl Strategy<Value = String> {
    let whole = prop::sample::select(encoded_edges());
    let pieces =
        prop::collection::vec(prop::sample::select(ENCODED), 0..6).prop_map(|parts| parts.concat());
    prop_oneof![6 => whole, 1 => pieces]
}

fn scalar() -> impl Strategy<Value = T> {
    prop_oneof![
        Just(T::Null),
        any::<bool>().prop_map(T::Bool),
        prop::sample::select(vec!["0", "5", "-1", "1.5", "0.0"]).prop_map(T::Num),
        text().prop_map(T::Str),
    ]
}

/// Any small JSON value, nested a little.
fn value() -> impl Strategy<Value = T> {
    scalar().prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..3).prop_map(T::Arr),
            prop::collection::vec((prop::sample::select(vec!["a", "b", "a"]), inner), 0..3)
                .prop_map(T::Obj),
        ]
    })
}

/// A member, or its absence.
type Member = Option<(&'static str, T)>;

fn member(key: &'static str, value: impl Strategy<Value = T>) -> impl Strategy<Value = Member> {
    prop::option::weighted(0.6, value.prop_map(move |v| (key, v)))
}

fn object(members: Vec<Member>) -> T {
    T::Obj(members.into_iter().flatten().collect())
}

fn arguments() -> impl Strategy<Value = T> {
    prop_oneof![
        4 => encoded().prop_map(T::Str),
        1 => Just(T::Null),
        1 => value(),
        1 => prop::collection::vec(value(), 0..3).prop_map(|items| {
            T::Arr(items.into_iter().map(|v| T::Obj(vec![("k", v)])).collect())
        }),
        1 => prop::collection::vec(value(), 0..3).prop_map(|items| T::Obj(
            items.into_iter().map(|v| ("k", v)).collect()
        )),
    ]
}

fn name() -> impl Strategy<Value = T> {
    prop_oneof![
        16 => prop::sample::select(vec!["f", "f", "f", "n::f", "m::f", "a::b::c", "", "::"])
            .prop_map(|n| T::Str(n.into())),
        1 => text().prop_map(T::Str),
        1 => scalar(),
    ]
}

fn namespace() -> impl Strategy<Value = T> {
    prop_oneof![
        3 => prop::sample::select(vec!["n", "", "a::b"]).prop_map(|n| T::Str(n.into())),
        1 => Just(T::Null),
        1 => Just(T::Num("5")),
        2 => (member("name", prop_oneof![
                Just(T::Str("n".into())), Just(T::Null), Just(T::Num("1"))
            ]), member("description", prop_oneof![
                Just(T::Str("d".into())), Just(T::Str(String::new())), Just(T::Num("1"))
            ])).prop_map(|(n, d)| object(vec![n, d])),
    ]
}

fn id() -> impl Strategy<Value = T> {
    prop_oneof![
        12 => prop::sample::select(vec!["c1", "c2", ""]).prop_map(|i| T::Str(i.into())),
        1 => Just(T::Null),
        1 => Just(T::Num("7")),
        1 => Just(T::Arr(vec![T::Num("1")])),
        1 => Just(T::Obj(vec![])),
    ]
}

/// A replayed tool call, in the shapes the formats read differently: a `function`
/// object, the call itself, `custom`, a string `input`, and members of every type.
fn tool_call() -> impl Strategy<Value = T> {
    let body = (
        prop::option::weighted(0.85, name().prop_map(|n| ("name", n))),
        prop::option::weighted(0.85, arguments().prop_map(|a| ("arguments", a))),
        prop::option::weighted(0.15, namespace().prop_map(|n| ("namespace", n))),
        prop::option::weighted(0.4, id().prop_map(|i| ("id", i))),
        member(
            "input",
            prop_oneof![text().prop_map(T::Str), Just(T::Num("1"))],
        ),
    )
        .prop_map(|(n, a, ns, i, input)| object(vec![n, a, ns, i, input]));
    let holder = prop::sample::select(vec![
        "function", "function", "function", "function", "function", "function", "custom", "",
    ]);
    (
        holder,
        prop_oneof![20 => body, 1 => scalar()],
        prop::option::weighted(0.4, id().prop_map(|i| ("id", i))),
        member("type", Just(T::Str("function".into()))),
        prop::option::weighted(0.15, namespace().prop_map(|n| ("namespace", n))),
        prop::option::weighted(0.03, scalar().prop_map(|v| ("function", v))),
    )
        .prop_map(
            |(holder, body, id, kind, namespace, extra)| match (holder, body) {
                ("", T::Obj(mut members)) => {
                    members.extend([id, kind].into_iter().flatten());
                    T::Obj(members)
                }
                (holder, body) => object(vec![Some((holder, body)), id, kind, namespace, extra]),
            },
        )
}

fn parts_of(texts: Vec<String>) -> T {
    T::Arr(
        texts
            .into_iter()
            .map(|t| T::Obj(vec![("type", T::Str("text".into())), ("text", T::Str(t))]))
            .collect(),
    )
}

fn content() -> impl Strategy<Value = T> {
    prop_oneof![
        1 => Just(T::Null),
        4 => text().prop_map(T::Str),
        // A `</think>` spelled across two parts, maybe with an empty one between.
        1 => (text(), any::<bool>(), text()).prop_map(|(before, gap, after)| {
            let mut parts = vec![before + "</thi"];
            if gap {
                parts.push(String::new());
            }
            parts.push(format!("nk>{after}"));
            parts_of(parts)
        }),
        2 => prop::collection::vec(text(), 0..4).prop_map(|parts| T::Arr(
            parts.into_iter().map(|t| T::Obj(vec![("type", T::Str("text".into())), ("text", T::Str(t))])).collect()
        )),
    ]
}

fn message() -> impl Strategy<Value = T> {
    role_message(prop::sample::select(vec![
        "user",
        "user",
        "user",
        "assistant",
        "assistant",
        "tool",
        "system",
    ]))
}

fn role_message(role: impl Strategy<Value = &'static str>) -> impl Strategy<Value = T> {
    (
        role,
        member("content", content()),
        member(
            "reasoning_content",
            prop_oneof![text().prop_map(T::Str), Just(T::Null)],
        ),
        member(
            "tool_calls",
            prop_oneof![
                1 => Just(T::Null),
                4 => prop::collection::vec(tool_call(), 0..3).prop_map(T::Arr),
            ],
        ),
        member(
            "tool_call_id",
            prop_oneof![Just(T::Str("c1".into())), Just(T::Str("c2".into()))],
        ),
        prop::option::weighted(0.1, Just(("name", T::Str("n".into())))),
    )
        .prop_map(|(role, content, reasoning, calls, call_id, name)| {
            let mut members = vec![("role", T::Str(role.into()))];
            members.extend([content, reasoning, name].into_iter().flatten());
            // Most messages carry calls only where a format reads them.
            if role == "assistant" || matches!(calls, Some((_, T::Null))) {
                members.extend(calls);
            }
            if role == "tool" {
                members.extend(call_id);
            }
            T::Obj(members)
        })
}

fn tool() -> impl Strategy<Value = T> {
    let function = (
        member("name", name()),
        member(
            "description",
            prop_oneof![
                Just(T::Str("d".into())),
                Just(T::Num("5")),
                Just(T::Obj(vec![])),
                Just(T::Str(String::new()))
            ],
        ),
        member("parameters", value()),
        prop::option::weighted(0.15, namespace().prop_map(|n| ("namespace", n))),
    )
        .prop_map(|(n, d, p, ns)| object(vec![n, d, p, ns]));
    prop_oneof![
        8 => (
            member("type", Just(T::Str("function".into()))),
            prop_oneof![6 => function, 1 => scalar()].prop_map(|f| Some(("function", f))),
            prop::option::weighted(0.15, namespace().prop_map(|n| ("namespace", n))),
        ).prop_map(|(t, f, ns)| object(vec![t, f, ns])),
        1 => scalar(),
        1 => Just(T::Obj(vec![])),
    ]
}

/// A request body, as a client writes it.
/// A final assistant message a continuation extends: its content, or its reasoning
/// alone.
fn continued() -> impl Strategy<Value = (&'static str, T)> {
    prop_oneof![
        text().prop_map(|t| (
            "true",
            T::Obj(vec![
                ("role", T::Str("assistant".into())),
                ("content", T::Str(t)),
            ])
        )),
        text().prop_map(|t| (
            "\"reasoning_content\"",
            T::Obj(vec![
                ("role", T::Str("assistant".into())),
                ("reasoning_content", T::Str(t)),
            ])
        )),
    ]
}

fn request() -> impl Strategy<Value = String> {
    (
        (
            prop::option::weighted(0.5, role_message(Just("system"))),
            prop::collection::vec(message(), 1..5),
        )
            .prop_map(|(system, rest)| system.into_iter().chain(rest).collect::<Vec<_>>()),
        prop::option::weighted(0.4, prop::collection::vec(tool(), 0..3)),
        prop::sample::select(vec![None, Some("auto"), Some("none")]),
        prop::option::weighted(0.15, Just(())),
        prop::option::weighted(0.15, (continued(), any::<bool>())),
        prop::option::weighted(0.3, prop::sample::select(vec!["true", "false", "null"])),
        prop::option::weighted(
            0.3,
            prop::sample::select(vec![
                "\"none\"",
                "\"minimal\"",
                "\"low\"",
                "\"medium\"",
                "\"high\"",
                "\"xhigh\"",
                "null",
            ]),
        ),
    )
        .prop_map(|(mut messages, tools, choice, stop, continuation, enable, effort)| {
            let continuation = continuation.map(|((field, last), explicit)| {
                messages.push(last);
                (field, explicit.then_some(false))
            });
            let mut body = String::from(
                r#"{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":"#,
            );
            T::Arr(messages).write(&mut body);
            if let Some(tools) = tools {
                body.push_str(",\"tools\":");
                T::Arr(tools).write(&mut body);
            }
            if let Some(choice) = choice {
                body.push_str(&format!(",\"tool_choice\":\"{choice}\""));
            }
            if stop.is_some() {
                body.push_str(",\"stop\":[\"x\"]");
            }
            if let Some((field, generation)) = continuation {
                body.push_str(&format!(",\"continue_final_message\":{field}"));
                if let Some(generation) = generation {
                    body.push_str(&format!(",\"add_generation_prompt\":{generation}"));
                }
            }
            if let Some(enable) = enable {
                body.push_str(&format!(",\"enable_thinking\":{enable}"));
            }
            if let Some(effort) = effort {
                body.push_str(&format!(",\"reasoning_effort\":{effort}"));
            }
            body.push('}');
            body
        })
}

/// Every [`encoded_edges`] text as a replayed call's `arguments`, in each shape a
/// format reads a call in (`function`, `custom`, the call itself), and as a string
/// encoding it once more.
fn edges() -> Vec<String> {
    let mut bodies = Vec::new();
    for text in encoded_edges() {
        let twice = serde_json::to_string(&text).unwrap();
        for arguments in [text, twice] {
            let arguments = serde_json::Value::String(arguments);
            for call in [
                json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}),
                json!({"id": "c", "custom": {"name": "f", "arguments": arguments}}),
                json!({"id": "c", "name": "f", "arguments": arguments}),
            ] {
                bodies.push(
                    json!({
                        "model": "m",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "tool_calls": [call]},
                            {"role": "tool", "tool_call_id": "c", "content": "r"},
                        ],
                    })
                    .to_string(),
                );
            }
        }
    }
    bodies
}

/// The rules' verdict on `body` and the renderer's, or `None` for a body outside the
/// wire subset.
#[allow(clippy::type_complexity)]
fn verdicts(
    model: &LoadedModel,
    salts: &SaltDeriver,
    body: &str,
) -> Option<(Result<(), ApiError>, Result<(), ApiError>)> {
    let req = match parse_request(body.as_bytes(), "m") {
        Ok(req) => req,
        Err(e) => {
            if std::env::var_os("PROMPT_RULES_DEBUG").is_some() {
                eprintln!("outside the subset: {e:?}");
            }
            return None;
        }
    };
    let rules = pipeline::check_format(model, &req);
    let continues = req.continuation.is_some();
    let stops = req.stop.clone();
    // A window no generated prompt fills: the length of a prompt is not its format's
    // to refuse.
    let rendered = match pipeline::prepare_checked(model, salts, 1 << 24, 1, req) {
        // What a renderer can do at all: only MiMo's template and DeepSeek's encoder
        // take a continuation (their options name the field). A prompt rendered without
        // what the request asks for is not the request's. Every decoding ends at a stop
        // sequence: the prepared request carries the request's, for the decoder.
        Ok(prepared) => {
            let continued = matches!(
                model.served(),
                Served::Mimo { .. } | Served::DeepSeek { .. }
            );
            if continues && !continued {
                Err(ApiError::invalid("the renderer cannot do what is asked"))
            } else {
                assert_eq!(prepared.stop, stops, "the stop sequences reach the decoder");
                Ok(())
            }
        }
        Err(ApiError::ContextLengthExceeded(_)) => Ok(()),
        Err(e) => Err(e),
    };
    Some((rules, rendered))
}

/// Holds `model`'s renderer to the rules: on every [`edges`] body, then on generated
/// requests.
fn holds(model: Arc<LoadedModel>, format: PromptFormat) {
    assert_eq!(model.codec().format(), format);
    let salts = SaltDeriver::new();
    let mut runner = TestRunner::new(Config {
        failure_persistence: None,
        ..Config::default()
    });
    // A call in a shape the request type does not name (`custom`, or the call
    // itself) never reaches a format, nor does a text the wire subset refuses
    // (nested past its bound); of the `function`-shaped calls, most are judged.
    let (mut judged, mut typed) = (0, 0);
    for body in edges() {
        let function_shaped = body.contains(r#""function":"#);
        typed += usize::from(function_shaped);
        let Some((rules, rendered)) = verdicts(&model, &salts, &body) else {
            continue;
        };
        assert!(
            function_shaped,
            "{format:?}: read outside the type's shape\n{body}"
        );
        judged += 1;
        assert_eq!(
            rules.is_ok(),
            rendered.is_ok(),
            "{format:?}: rules {:?}, renderer {:?}\n{body}",
            rules.err(),
            rendered.err(),
        );
    }
    assert!(judged > typed / 2, "{judged} of {typed} edge bodies judged");
    let (subset, accepted) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let outcome = runner.run(&request(), |body| {
        let Some((rules, rendered)) = verdicts(&model, &salts, &body) else {
            return Ok(());
        };
        subset.fetch_add(1, Ordering::Relaxed);
        if rules.is_ok() {
            accepted.fetch_add(1, Ordering::Relaxed);
        }
        prop_assert_eq!(
            rules.is_ok(),
            rendered.is_ok(),
            "{:?}: rules {:?}, renderer {:?}\n{}",
            format,
            rules.err(),
            rendered.err(),
            body
        );
        Ok(())
    });
    eprintln!(
        "{format:?}: {} requests in the subset, {} of them accepted",
        subset.into_inner(),
        accepted.into_inner()
    );
    outcome.unwrap();
}

#[test]
fn mimo_renders_exactly_what_the_rules_accept() {
    holds(common::loaded(), PromptFormat::MimoV26);
}

#[test]
fn deepseek_renders_exactly_what_the_rules_accept() {
    holds(common::deepseek_loaded(), PromptFormat::DeepSeekV41);
}

#[test]
fn qwen38_renders_exactly_what_the_rules_accept() {
    holds(common::qwen_loaded(), PromptFormat::Qwen38);
}

#[test]
fn qwen35_renders_exactly_what_the_rules_accept() {
    holds(common::qwen35_loaded(), PromptFormat::Qwen35);
}

#[test]
fn qwen4_renders_exactly_what_the_rules_accept() {
    holds(common::qwen4_loaded(), PromptFormat::Qwen4);
}

/// A reference's own thinking keyword arguments: `enable_thinking`, and its
/// `reasoning_effort` as its template or encoder spells it.
#[derive(Clone, Copy, Debug, Default)]
struct Kwargs {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&'static str>,
}

/// The tokens `model`'s reference renders `input` in under `kwargs` (MiMo's and the
/// Qwen templates' keyword arguments; the Qwen4 and DeepSeek encoders' request
/// options), or `None` where it refuses them.
fn reference_tokens(model: &LoadedModel, input: &ChatInput, kwargs: Kwargs) -> Option<Vec<u32>> {
    let effort = kwargs
        .reasoning_effort
        .map(|e| chat_json::parse(&json!(e).to_string()).unwrap());
    let enable = kwargs.enable_thinking.map(chat_json::Json::Bool);
    let (tokenizer, prompt) = match model.codec() {
        Codec::Text { tokenizer, prompt } => (tokenizer, prompt),
        Codec::Qwen4(tokenizer) => {
            let options =
                qwen4::EncodeOptions::from_request(enable.as_ref(), effort.as_ref(), None).ok()?;
            let prompt = qwen4::encode(input, &options).ok()?;
            return tokenizer.encode_prompt(&prompt, usize::MAX).unwrap();
        }
    };
    let prompt = match prompt {
        TextPrompt::Qwen(template) => {
            let options = qwen::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: kwargs.enable_thinking,
                preserve_thinking: None,
                reasoning_effort: kwargs.reasoning_effort.map(str::to_string),
            };
            template.render_prompt(input, &options).ok()?
        }
        TextPrompt::Mimo(template) => {
            assert!(
                kwargs.reasoning_effort.is_none(),
                "MiMo's template has no effort"
            );
            let options = mimo::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: kwargs.enable_thinking,
                continue_final_message: None,
            };
            template.render_prompt(input, options).ok()?
        }
        TextPrompt::DeepSeek => {
            let options =
                deepseek::EncodeOptions::from_request(kwargs.enable_thinking, effort.as_ref())
                    .ok()?;
            deepseek::encode(input, options).ok()?
        }
    };
    Some(tokenizer.encode_prompt(&prompt).unwrap())
}

/// What a reference is asked for each thinking member alone: the table of
/// `eidola_common::prompt_rules::thinking`, written as each reference's own arguments
/// (DeepSeek-V4.1's reference reads OpenAI's levels itself).
fn kwargs_of(format: PromptFormat, member: (&str, &Value)) -> Kwargs {
    let enable = |on: bool| Kwargs {
        enable_thinking: Some(on),
        reasoning_effort: None,
    };
    let effort = |name: &'static str| Kwargs {
        enable_thinking: None,
        reasoning_effort: Some(name),
    };
    match member {
        ("enable_thinking", Value::Bool(on)) => enable(*on),
        ("reasoning_effort", Value::String(level)) => match (format, level.as_str()) {
            (PromptFormat::DeepSeekV41, level) => effort(
                ["none", "minimal", "low", "medium", "high", "xhigh"]
                    .into_iter()
                    .find(|l| *l == level)
                    .unwrap(),
            ),
            (PromptFormat::Qwen4, "none") => effort("off"),
            (_, "none") => enable(false),
            (PromptFormat::Qwen38, "minimal" | "low") => effort("low"),
            (PromptFormat::Qwen38, "medium") => effort("medium"),
            (PromptFormat::Qwen38, "high" | "xhigh") => effort("xhigh"),
            (PromptFormat::Qwen4, "minimal" | "low") => effort("low"),
            (PromptFormat::Qwen4, "medium" | "high") => effort("high"),
            (PromptFormat::Qwen4, "xhigh") => effort("xhigh"),
            (PromptFormat::Qwen35 | PromptFormat::MimoV26, _) => enable(true),
            other => panic!("no reference reading of {other:?}"),
        },
        other => panic!("not a thinking member: {other:?}"),
    }
}

/// The node's prompt tokens for `body`, or its refusal.
fn node_tokens(model: &LoadedModel, salts: &SaltDeriver, body: &Value) -> Result<Vec<u32>, String> {
    let message = |e: ApiError| match e {
        ApiError::InvalidRequest(message) => message,
        other => other.to_string(),
    };
    let req = parse_request(body.to_string().as_bytes(), "m").map_err(message)?;
    // Refused at admission, before the node queues it, or rendered.
    pipeline::check_format(model, &req).map_err(message)?;
    let prepared = pipeline::prepare_checked(model, salts, 1 << 24, 1, req)
        .expect("what admission accepts renders");
    Ok(prepared.request.prompt)
}

/// Every thinking setting renders as its format's reference does: each member alone
/// renders as the reference's own arguments for it (`kwargs_of`), and a non-default one
/// changes the prompt; two members are accepted exactly when each alone agrees on whether
/// the model reasons (renders `enable_thinking: false`'s prompt or not), and then render
/// the effort's prompt. A value outside OpenAI's levels is no request's.
#[test]
fn thinking_settings_render_as_their_references_do() {
    let messages = json!([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "r", "content": "a"},
        {"role": "user", "content": "again"},
    ]);
    let input = ChatInput {
        messages: chat_json::parse(&messages.to_string()).unwrap(),
        tools: None,
    };
    let body = |members: &[(&str, &Value)]| {
        let mut body = json!({
            "model": "m",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": messages,
        });
        for (key, value) in members {
            body[*key] = (*value).clone();
        }
        body
    };
    let enables = [json!(null), json!(true), json!(false)];
    let efforts: Vec<Value> = ["none", "minimal", "low", "medium", "high", "xhigh"]
        .into_iter()
        .map(|e| json!(e))
        .chain([json!(null)])
        .collect();
    let salts = SaltDeriver::new();
    for (model, format) in [
        (common::loaded(), PromptFormat::MimoV26),
        (common::deepseek_loaded(), PromptFormat::DeepSeekV41),
        (common::qwen_loaded(), PromptFormat::Qwen38),
        (common::qwen35_loaded(), PromptFormat::Qwen35),
        (common::qwen4_loaded(), PromptFormat::Qwen4),
    ] {
        let default = node_tokens(&model, &salts, &body(&[])).unwrap();
        assert_eq!(
            Some(&default),
            reference_tokens(&model, &input, Kwargs::default()).as_ref(),
            "{format:?}"
        );
        // Each member alone.
        let mut alone = Vec::new();
        for (key, values) in [
            ("enable_thinking", &enables[..]),
            ("reasoning_effort", &efforts),
        ] {
            for value in values {
                let node = node_tokens(&model, &salts, &body(&[(key, value)]))
                    .unwrap_or_else(|e| panic!("{format:?} {key} {value}: {e}"));
                if value.is_null() {
                    assert_eq!(node, default, "{format:?} {key} null");
                    continue;
                }
                let reference = reference_tokens(&model, &input, kwargs_of(format, (key, value)))
                    .unwrap_or_else(|| panic!("{format:?}: the reference refuses {key} {value}"));
                assert_eq!(node, reference, "{format:?} {key} {value}");
                let thinks = prompt_rules::thinking(
                    format,
                    Thinking {
                        enable_thinking: value.as_bool(),
                        reasoning_effort: value.as_str().and_then(ReasoningEffort::parse),
                        continuation: None,
                    },
                )
                .unwrap()
                .unwrap();
                assert_eq!(
                    node == default,
                    thinks == prompt_rules::default_thinking(format),
                    "{format:?} {key} {value}: a setting changes the prompt exactly when it is not the default"
                );
                alone.push(((key, value), node));
            }
        }
        // Both members.
        for enable in &enables {
            for effort in &efforts {
                let node = node_tokens(
                    &model,
                    &salts,
                    &body(&[("enable_thinking", enable), ("reasoning_effort", effort)]),
                );
                // A member sent as `null` is one left out; one that is sent says
                // whether the model reasons, and the two must say the same.
                let of = |key: &str, value: &Value| {
                    alone
                        .iter()
                        .find(|((k, v), _)| *k == key && *v == value)
                        .map(|(_, tokens)| tokens)
                };
                let off = of("enable_thinking", &enables[2]).unwrap();
                let agree = match (
                    of("enable_thinking", enable),
                    of("reasoning_effort", effort),
                ) {
                    (Some(a), Some(b)) => (a == off) == (b == off),
                    _ => true,
                };
                assert_eq!(
                    node.is_ok(),
                    agree,
                    "{format:?} enable_thinking {enable} reasoning_effort {effort}: {node:?}"
                );
                if let Ok(tokens) = node {
                    let expected = of("reasoning_effort", effort)
                        .or(of("enable_thinking", enable))
                        .unwrap_or(&default);
                    assert_eq!(&tokens, expected, "{format:?} {enable} {effort}");
                }
            }
        }
        // Outside the type: refused before any rule reads it.
        for (key, value) in [
            ("reasoning_effort", json!("max")),
            ("reasoning_effort", json!("off")),
            ("reasoning_effort", json!("HIGH")),
            ("reasoning_effort", json!(75)),
            ("enable_thinking", json!("on")),
        ] {
            assert!(
                parse_request(body(&[(key, &value)]).to_string().as_bytes(), "m").is_err(),
                "{format:?} {key} {value}"
            );
        }
    }
}

/// On a continuation a thinking setting renders nothing: MiMo's template reads
/// `enable_thinking` only in the generation header a continuation leaves off. So it is
/// taken where it agrees with the field continued, and turning reasoning off for a
/// continuation of the reasoning is refused.
#[test]
fn a_continuation_renders_the_same_prompt_whatever_its_setting() {
    let model = common::loaded();
    let salts = SaltDeriver::new();
    for (field, last) in [
        (json!(true), json!({"role": "assistant", "content": "a"})),
        (
            json!("reasoning_content"),
            json!({"role": "assistant", "reasoning_content": "r"}),
        ),
    ] {
        let body = |effort: Option<&str>| {
            let mut body = json!({
                "model": "m",
                "stream": true,
                "stream_options": {"include_usage": true},
                "messages": [{"role": "user", "content": "hi"}, last],
                "continue_final_message": field,
                "add_generation_prompt": false,
            });
            if let Some(effort) = effort {
                body["reasoning_effort"] = json!(effort);
            }
            body
        };
        let plain = node_tokens(&model, &salts, &body(None)).unwrap();
        assert_eq!(
            node_tokens(&model, &salts, &body(Some("high"))),
            Ok(plain.clone())
        );
        let off = node_tokens(&model, &salts, &body(Some("none")));
        if field == json!(true) {
            assert_eq!(off, Ok(plain));
        } else {
            let refusal = off.unwrap_err();
            assert!(refusal.contains("cannot turn reasoning off"), "{refusal}");
        }
    }
}

/// On DeepSeek-V4.1 a continuation's thinking setting renders: it picks the generation
/// header the continued message follows (`<think>` or `</think>`) and the effort written
/// at the prompt's start. So a continuation's prompt is the new turn's prompt under the
/// same setting followed by the message, the settings that agree with the field
/// continued are each taken, and turning reasoning off for a continuation of the
/// reasoning is refused.
#[test]
fn a_deepseek_continuation_extends_the_new_turn_under_its_own_setting() {
    let model = common::deepseek_loaded();
    let salts = SaltDeriver::new();
    let body = |last: Option<&Value>, field: Option<Value>, effort: Option<&str>| {
        let mut messages = vec![json!({"role": "user", "content": "hi"})];
        messages.extend(last.cloned());
        let mut body = json!({
            "model": "m",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": messages,
        });
        if let Some(field) = field {
            body["continue_final_message"] = field;
            body["add_generation_prompt"] = false.into();
        }
        if let Some(effort) = effort {
            body["reasoning_effort"] = json!(effort);
        }
        body
    };
    let tokens = |text: &str| model.tokenizer().encode(text).unwrap();
    for (field, last, tail) in [
        (
            json!(true),
            json!({"role": "assistant", "reasoning_content": "r", "content": "a"}),
            "r</think>a",
        ),
        (
            json!("reasoning_content"),
            json!({"role": "assistant", "reasoning_content": "r"}),
            "r",
        ),
    ] {
        let mut prompts = Vec::new();
        for effort in [None, Some("high"), Some("low"), Some("none")] {
            let continued = node_tokens(
                &model,
                &salts,
                &body(Some(&last), Some(field.clone()), effort),
            );
            let new_turn = node_tokens(&model, &salts, &body(None, None, effort)).unwrap();
            if effort == Some("none") && field != json!(true) {
                let refusal = continued.unwrap_err();
                assert!(refusal.contains("cannot turn reasoning off"), "{refusal}");
                continue;
            }
            // Chat mode writes the answer alone after its `</think>` header.
            let tail = if effort == Some("none") { "a" } else { tail };
            let expected = [new_turn, tokens(tail)].concat();
            let continued = continued.unwrap();
            assert_eq!(continued, expected, "{field} at {effort:?}");
            prompts.push(continued);
        }
        // Absent and `high` are the same setting; `low` and `none` are others.
        assert_eq!(prompts[0], prompts[1]);
        assert_ne!(prompts[0], prompts[2]);
        if prompts.len() == 4 {
            assert_ne!(prompts[0], prompts[3]);
        }
    }
}
