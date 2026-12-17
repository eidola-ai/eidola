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
//! Thinking settings, which the node does not take, are enumerated instead
//! ([`thinking_settings_are_accepted_exactly_where_they_render_the_default`]): the
//! rules accept one exactly when the format renders it as its default.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::prompt_rules::{self, PromptFormat, Thinking};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json as chat_json;
use eidola_engine_chat::{ChatInput, deepseek, mimo, qwen, qwen4};
use eidola_server_engine::api::parse_request;
use eidola_server_engine::error::ApiError;
use eidola_server_engine::model::{LoadedModel, Served};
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
    )
        .prop_map(|(mut messages, tools, choice, stop, continuation)| {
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
    let (continues, stops) = (req.continuation.is_some(), !req.stop.is_empty());
    // A window no generated prompt fills: the length of a prompt is not its format's
    // to refuse.
    let rendered = match pipeline::prepare_checked(model, salts, 1 << 24, 1, req) {
        // What a renderer can do at all: only MiMo's template takes a continuation
        // (its options name the field), and only output decoded to text meets a stop
        // sequence (Qwen4's is parsed from ids). A prompt rendered without what the
        // request asks for is not the request's.
        Ok(prepared) => {
            let continued = matches!(model.served(), Served::Mimo { .. });
            let stopped = matches!(prepared.output, pipeline::Decoding::Text(_));
            if (continues && !continued) || (stops && !stopped) {
                Err(ApiError::invalid("the renderer cannot do what is asked"))
            } else {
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
    assert_eq!(model.prompt_format(), format);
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

/// The prompt `model` renders for `input` under a thinking setting, or `None` where its
/// format refuses the setting or cannot take it at all.
fn render_thinking(
    model: &LoadedModel,
    input: &ChatInput,
    enable: Option<&Value>,
    effort: Option<&Value>,
) -> Option<String> {
    let json = |v: Option<&Value>| v.map(|v| chat_json::parse(&v.to_string()).unwrap());
    let flag = match enable {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(()),
    };
    let effort = effort.filter(|e| !e.is_null());
    match model.served() {
        Served::Qwen { template, .. } => {
            let options = qwen::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: flag.ok()?,
                preserve_thinking: None,
                reasoning_effort: match effort {
                    None => None,
                    Some(e) => Some(e.as_str()?.to_string()),
                },
            };
            template.render(input, &options).ok()
        }
        Served::Qwen4 { .. } => {
            let options = qwen4::EncodeOptions::from_request(
                json(enable).as_ref(),
                json(effort).as_ref(),
                None,
            )
            .ok()?;
            Some(qwen4::encode(input, &options).ok()?.text().to_string())
        }
        Served::DeepSeek { .. } => {
            let options =
                deepseek::EncodeOptions::from_request(flag.ok()?, json(effort).as_ref()).ok()?;
            Some(deepseek::encode(input, options).ok()?.into_text())
        }
        Served::Mimo { template, .. } => {
            if effort.is_some() {
                return None;
            }
            let options = mimo::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: flag.ok()?,
                continue_final_message: None,
            };
            Some(template.render_prompt(input, options).ok()?.into_text())
        }
    }
}

#[test]
fn thinking_settings_are_accepted_exactly_where_they_render_the_default() {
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
    let enables = [
        None,
        Some(json!(null)),
        Some(json!(true)),
        Some(json!(false)),
        Some(json!("on")),
    ];
    let efforts = [
        None,
        Some(json!(null)),
        Some(json!("xhigh")),
        Some(json!("high")),
        Some(json!("medium")),
        Some(json!("low")),
        Some(json!("minimal")),
        Some(json!("none")),
        Some(json!("max")),
        Some(json!("off")),
        Some(json!("")),
        Some(json!("HIGH")),
        Some(json!(0)),
        Some(json!(1)),
        Some(json!(50)),
        Some(json!(75)),
        Some(json!(100)),
        Some(json!(101)),
        Some(json!(75.5)),
        Some(json!(true)),
    ];
    for (model, format) in [
        (common::loaded(), PromptFormat::MimoV26),
        (common::deepseek_loaded(), PromptFormat::DeepSeekV41),
        (common::qwen_loaded(), PromptFormat::Qwen38),
        (common::qwen35_loaded(), PromptFormat::Qwen35),
        (common::qwen4_loaded(), PromptFormat::Qwen4),
    ] {
        let default = render_thinking(&model, &input, None, None).expect("the default renders");
        for enable in &enables {
            for effort in &efforts {
                let rendered = render_thinking(&model, &input, enable.as_ref(), effort.as_ref());
                let rules = prompt_rules::check_thinking(
                    format,
                    Thinking {
                        enable_thinking: enable.as_ref(),
                        reasoning_effort: effort.as_ref(),
                    },
                );
                assert_eq!(
                    rules.is_ok(),
                    rendered.as_deref() == Some(default.as_str()),
                    "{format:?} enable_thinking {enable:?} reasoning_effort {effort:?}: {rules:?}"
                );
            }
        }
    }
}
