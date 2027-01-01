//! Conversations in the shape the chat templates take them in (`messages`, `tools`,
//! `continue_final_message`), generated where the prompt formats differ.
//!
//! They have tool definitions and replayed tool calls with nested, odd or
//! doubly encoded arguments, role orders and system placement, whitespace-only, `null`
//! and split content, reasoning, stop sequences, continuations and efforts.

#![allow(dead_code)]

use eidola_engine_chat::json::{self as chat_json, Json};
use proptest::prelude::*;

use super::as_items::{given, string};

/// A JSON tree that can repeat a key, written as text.
#[derive(Clone, Debug)]
pub enum T {
    Null,
    Bool(bool),
    Num(&'static str),
    Str(String),
    Arr(Vec<T>),
    Obj(Vec<(&'static str, T)>),
}

impl T {
    pub fn write(&self, out: &mut String) {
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
pub const TEXT: &[&str] = &[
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

pub fn text() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::sample::select(TEXT), 0..4).prop_map(|parts| parts.concat())
}

/// Encoded arguments: JSON fragments, and whole texts at the decoders' bounds.
pub const ENCODED: &[&str] = &[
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
pub fn encoded_edges() -> Vec<String> {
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

pub fn encoded() -> impl Strategy<Value = String> {
    let whole = prop::sample::select(encoded_edges());
    let pieces =
        prop::collection::vec(prop::sample::select(ENCODED), 0..6).prop_map(|parts| parts.concat());
    prop_oneof![6 => whole, 1 => pieces]
}

pub fn scalar() -> impl Strategy<Value = T> {
    prop_oneof![
        Just(T::Null),
        any::<bool>().prop_map(T::Bool),
        prop::sample::select(vec!["0", "5", "-1", "1.5", "0.0"]).prop_map(T::Num),
        text().prop_map(T::Str),
    ]
}

/// Any small JSON value, nested a little.
pub fn value() -> impl Strategy<Value = T> {
    scalar().prop_recursive(2, 8, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..3).prop_map(T::Arr),
            prop::collection::vec((prop::sample::select(vec!["a", "b", "a"]), inner), 0..3)
                .prop_map(T::Obj),
        ]
    })
}

/// A member, or its absence.
pub type Member = Option<(&'static str, T)>;

pub fn member(key: &'static str, value: impl Strategy<Value = T>) -> impl Strategy<Value = Member> {
    prop::option::weighted(0.6, value.prop_map(move |v| (key, v)))
}

pub fn object(members: Vec<Member>) -> T {
    T::Obj(members.into_iter().flatten().collect())
}

pub fn arguments() -> impl Strategy<Value = T> {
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

pub fn name() -> impl Strategy<Value = T> {
    prop_oneof![
        16 => prop::sample::select(vec!["f", "f", "f", "n::f", "m::f", "a::b::c", "", "::"])
            .prop_map(|n| T::Str(n.into())),
        1 => text().prop_map(T::Str),
        1 => scalar(),
    ]
}

pub fn namespace() -> impl Strategy<Value = T> {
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

pub fn id() -> impl Strategy<Value = T> {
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
pub fn tool_call() -> impl Strategy<Value = T> {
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

pub fn parts_of(texts: Vec<String>) -> T {
    T::Arr(
        texts
            .into_iter()
            .map(|t| T::Obj(vec![("type", T::Str("text".into())), ("text", T::Str(t))]))
            .collect(),
    )
}

pub fn content() -> impl Strategy<Value = T> {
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

pub fn message() -> impl Strategy<Value = T> {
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

pub fn role_message(role: impl Strategy<Value = &'static str>) -> impl Strategy<Value = T> {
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

pub fn tool() -> impl Strategy<Value = T> {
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

/// A final assistant message a continuation extends: its content, or its reasoning
/// alone.
pub fn continued() -> impl Strategy<Value = (&'static str, T)> {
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

/// A conversation and what it is asked with.
pub fn request() -> impl Strategy<Value = String> {
    (
        (
            prop::option::weighted(0.5, role_message(Just("system"))),
            prop::collection::vec(message(), 1..5),
        )
            .prop_map(|(system, rest)| system.into_iter().chain(rest).collect::<Vec<_>>()),
        prop::option::weighted(0.4, prop::collection::vec(tool(), 0..3)),
        prop::sample::select(vec![None, Some("auto"), Some("none")]),
        prop::option::weighted(0.15, Just(())),
        prop::option::weighted(0.15, continued()),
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
        .prop_map(
            |(mut messages, tools, choice, stop, continuation, effort)| {
                let continuation = continuation.map(|(field, last)| {
                    messages.push(last);
                    field
                });
                let mut body = String::from(r#"{"model":"m","messages":"#);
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
                if let Some(field) = continuation {
                    body.push_str(&format!(",\"continue_final_message\":{field}"));
                }
                if let Some(effort) = effort {
                    body.push_str(&format!(",\"reasoning_effort\":{effort}"));
                }
                body.push('}');
                body
            },
        )
}

/// `body` with what most often keeps a generated one from being items put right: calls
/// answered by id, a tool's `function` last, reasoning and calls on the assistant's messages alone, and content
/// where there is none. What is left unsayable or refused is left.
pub fn put_right(body: &str) -> String {
    let mut request = chat_json::parse(body).unwrap();
    let Json::Object(members) = &mut request else {
        unreachable!("a request is an object");
    };
    for (name, value) in members.iter_mut() {
        if let ("messages", Json::Array(messages)) = (name.as_str(), &mut *value) {
            messages.iter_mut().for_each(put_message_right);
        }
        if let ("tools", Json::Array(tools)) = (name.as_str(), value) {
            tools.retain(|tool| {
                tool.get("type").is_some() && matches!(tool.get("function"), Some(Json::Object(_)))
            });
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
