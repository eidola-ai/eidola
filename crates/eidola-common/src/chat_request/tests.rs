use serde_json::{Value, json};

use super::*;

fn parse(body: Value) -> Result<ChatCompletionRequest, String> {
    serde_json::from_value(body).map_err(|e| e.to_string())
}

fn base() -> Value {
    json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": true})
}

/// `base()` with `value` at `path` (object keys, array indices).
fn with(path: &[&str], value: Value) -> Value {
    let mut body = base();
    let mut at = &mut body;
    for (i, key) in path.iter().enumerate() {
        if i + 1 == path.len() {
            match at {
                Value::Array(items) => items[key.parse::<usize>().unwrap()] = value.clone(),
                _ => at[*key] = value.clone(),
            }
        } else {
            at = match at {
                Value::Array(items) => &mut items[key.parse::<usize>().unwrap()],
                _ => &mut at[*key],
            };
        }
    }
    body
}

const TOOL: fn() -> Value = || {
    json!({"type": "function", "function": {"name": "f", "description": "d",
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}})
};

const CALL: fn() -> Value = || json!({"id": "call_0", "type": "function", "function": {"name": "f", "arguments": "{\"x\":\"y\"}"}});

fn with_call(call: Value) -> Value {
    with(
        &["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
        ]),
    )
}

#[test]
fn every_level_accepts_its_own_shape() {
    for body in [
        base(),
        with(&["tools"], json!([TOOL()])),
        with(
            &["tools"],
            json!([{"type": "function", "function": {"name": "f", "strict": false,
            "description": null, "parameters": null}, "namespace": "n"}]),
        ),
        with(&["tool_choice"], json!("none")),
        with(
            &["tool_choice"],
            json!({"type": "function", "function": {"name": "f"}}),
        ),
        with(&["stream_options"], json!({"include_usage": true})),
        with(&["stop"], json!("x")),
        with(&["stop"], json!(["x", "y"])),
        with(
            &["messages", "0", "content"],
            json!([{"type": "text", "text": "a"}]),
        ),
        with(
            &["messages", "0", "content"],
            json!([{"type": "image_url", "image_url": {"url": "u", "detail": "low"}}]),
        ),
        with(&["messages", "0", "content"], Value::Null),
        with(&["messages", "0", "name"], json!("n")),
        with_call(CALL()),
        with_call(json!({"function": {"name": "f", "arguments": {"x": 1}}, "namespace": "n"})),
    ] {
        parse(body.clone()).unwrap_or_else(|e| panic!("{body}: {e}"));
    }
}

/// An unknown member is refused at every depth: the derived structs by
/// `deny_unknown_fields`, the hand-read content parts and image URLs by their
/// member lists, the JSON-kept tools and calls through their strict shapes.
#[test]
fn an_unknown_member_is_refused_at_every_depth() {
    for body in [
        with(&["n"], json!(1)),
        with(&["best_of"], Value::Null),
        with(&["messages", "0", "refusal"], Value::Null),
        with(
            &["messages", "0", "cache_control"],
            json!({"type": "ephemeral"}),
        ),
        with(&["stream_options"], json!({"include_usage": true, "x": 1})),
        with(
            &["messages", "0", "content"],
            json!([{"type": "text", "text": "a", "cache_control": {}}]),
        ),
        with(
            &["messages", "0", "content"],
            json!([{"type": "image_url", "image_url": {"url": "u", "x": 1}}]),
        ),
        with(
            &["tools"],
            json!([{"type": "function", "function": {"name": "f"}, "x": 1}]),
        ),
        with(
            &["tools"],
            json!([{"type": "function", "function": {"name": "f", "x": 1}}]),
        ),
        with(
            &["tool_choice"],
            json!({"type": "function", "function": {"name": "f", "x": 1}}),
        ),
        with(
            &["tool_choice"],
            json!({"type": "function", "function": {"name": "f"}, "x": 1}),
        ),
        with_call(json!({"id": "c", "type": "function", "index": 0,
            "function": {"name": "f", "arguments": "{}"}})),
        with_call(json!({"id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{}", "x": 1}})),
    ] {
        assert!(parse(body.clone()).is_err(), "{body}");
    }
}

#[test]
fn what_is_not_the_contract_is_refused_by_value() {
    for body in [
        with(&["messages", "0", "role"], json!("developer")),
        with(&["messages", "0", "role"], json!("function")),
        with(
            &["tools"],
            json!([{"type": "custom", "function": {"name": "f"}}]),
        ),
        with(&["tools"], json!([{"type": "function"}])),
        with(
            &["tools"],
            json!([{"type": "function", "function": {"name": 5}}]),
        ),
        with(
            &["tools"],
            json!([{"type": "function", "function": {"name": "f", "strict": 1}}]),
        ),
        with(&["tool_choice"], json!(5)),
        with(&["tool_choice"], json!({"type": "allowed_tools"})),
        with_call(json!({"type": "function", "name": "f", "arguments": "{}"})),
        with_call(json!({"id": 5, "function": {"name": "f"}})),
        // A part is an object of its variant's members, each once, its type a
        // name: never a list, an index, or a repeat.
        with(&["messages", "0", "content"], json!([["text", "a"]])),
        with(
            &["messages", "0", "content"],
            json!([{"type": 0, "text": "a"}]),
        ),
        with(&["messages", "0", "content"], json!([{"type": "text"}])),
        with(
            &["messages", "0", "content"],
            json!([{"type": "text", "image_url": {"url": "u"}}]),
        ),
        with(&["messages", "0", "content"], json!(5)),
        with(&["stop"], json!(["x", 5])),
        with(&["stop"], json!({})),
    ] {
        assert!(parse(body.clone()).is_err(), "{body}");
    }
    let repeated = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}"#;
    assert!(serde_json::from_str::<ChatCompletionRequest>(repeated).is_err());
    let surrogate = r#"{"model":"m","messages":[{"role":"user","content":"\ud800"}]}"#;
    assert!(serde_json::from_str::<ChatCompletionRequest>(surrogate).is_err());
}

/// A tool and a tool call serialize as the JSON they arrived as, explicit
/// `null`s and all: the pricing walk measures that serialization, and the
/// client measured the `Value` it sent.
#[test]
fn tools_and_calls_keep_their_json() {
    let tool = json!({"type": "function", "function": {"name": "f", "description": null,
        "parameters": {"b": 1.5, "a": [1, {"z": null}]}, "strict": null}, "namespace": null});
    let call = json!({"id": "c", "type": "function", "namespace": null,
        "function": {"name": "f", "arguments": "{\"x\": 1}"}});
    let mut body = with_call(call.clone());
    body["tools"] = json!([tool.clone()]);
    let request = parse(body).unwrap();
    let back = serde_json::to_value(&request).unwrap();
    assert_eq!(back["tools"][0], tool);
    assert_eq!(back["messages"][1]["tool_calls"][0], call);
    assert_eq!(
        serde_json::to_string(&back["tools"][0]).unwrap().len(),
        serde_json::to_string(&tool).unwrap().len()
    );
}

/// The shared body builder's output is accepted, tools and a continuation
/// included.
#[test]
fn the_shared_body_is_accepted() {
    use crate::engine_protocol::ContinueField;
    let messages = [
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "a", "reasoning_content": "r"}),
    ];
    for continuation in [None, Some(ContinueField::Content)] {
        let body = crate::chat_completion_request_body(
            "m",
            &messages,
            16,
            &[TOOL()],
            true,
            true,
            Some("AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"),
            continuation,
        );
        let request = parse(body).unwrap();
        check_subset(&request, 0).unwrap();
    }
}

#[test]
fn member_lists_are_read_from_the_derived_types() {
    let request = members::<ChatCompletionRequest>();
    for m in [
        "model",
        "messages",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stream",
        "stream_options",
        "stop",
        "tools",
        "tool_choice",
        "add_generation_prompt",
        "continue_final_message",
        "cache_key",
        "credentials",
        "cached_prefix",
        "reasoning_effort",
        "enable_thinking",
    ] {
        assert!(request.contains(&m), "{m}");
    }
    assert_eq!(request.len(), 20);
    assert_eq!(
        members::<Message>(),
        &[
            "role",
            "content",
            "name",
            "tool_calls",
            "tool_call_id",
            "reasoning_content"
        ]
    );
    assert_eq!(
        members::<FunctionTool>(),
        &["type", "function", "namespace"]
    );
    assert_eq!(
        members::<FunctionDefinition>(),
        &["name", "description", "parameters", "strict"]
    );
    assert_eq!(
        members::<FunctionToolCall>(),
        &["id", "type", "function", "namespace"]
    );
    assert_eq!(members::<FunctionCall>(), &["name", "arguments"]);
    assert_eq!(members::<StreamOptions>(), &["include_usage"]);
}

#[test]
fn the_subset_refuses_by_member() {
    let refusal = |body: Value| check_subset(&parse(body).unwrap(), 0).unwrap_err();
    for (body, param, error) in [
        (
            with(&["messages"], json!([])),
            "messages",
            SubsetError::EmptyMessages,
        ),
        (
            with(
                &["messages", "0", "content"],
                json!([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "u"}}]),
            ),
            "messages[0].content[1]",
            SubsetError::ImageContent,
        ),
        (
            with(&["max_completion_tokens"], json!(0)),
            "max_completion_tokens",
            SubsetError::ZeroMaxCompletionTokens,
        ),
        (
            with(&["stop"], json!(["a", "b", "c", "d", "e"])),
            "stop",
            SubsetError::TooManyStops,
        ),
        (
            with(&["temperature"], json!(-1)),
            "temperature",
            SubsetError::Temperature,
        ),
        (
            with(&["temperature"], json!(1e39)),
            "temperature",
            SubsetError::Temperature,
        ),
        (with(&["top_p"], json!(0)), "top_p", SubsetError::TopP),
        (with(&["min_p"], json!(-0.01)), "min_p", SubsetError::MinP),
        (with(&["min_p"], json!(1.01)), "min_p", SubsetError::MinP),
        (
            with(
                &["tools"],
                json!([TOOL(), {"type": "function", "function": {"name": "g", "strict": true}}]),
            ),
            "tools[1].function.strict",
            SubsetError::StrictTool,
        ),
        (
            with(&["tool_choice"], json!("required")),
            "tool_choice",
            SubsetError::UnsupportedToolChoice,
        ),
        (
            with(
                &["tool_choice"],
                json!({"type": "function", "function": {"name": "f"}}),
            ),
            "tool_choice",
            SubsetError::UnsupportedToolChoice,
        ),
        (
            with(&["add_generation_prompt"], json!(false)),
            "add_generation_prompt",
            SubsetError::GenerationPromptMismatch,
        ),
        (
            with(&["continue_final_message"], json!(true)),
            "continue_final_message",
            SubsetError::UncontinuableFinalMessage,
        ),
        (
            with(
                &["cached_prefix"],
                json!({"cached_tokens": 256, "new_tokens": 0}),
            ),
            "cached_prefix",
            SubsetError::CachedPrefixWithoutKey,
        ),
    ] {
        let got = refusal(body.clone());
        assert_eq!((got.param.as_str(), got.error), (param, error), "{body}");
    }
}

#[test]
fn secrets_never_print_or_serialize() {
    let key = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
    let refund_key = "ab".repeat(32);
    let mut body = with(&["cache_key"], json!(key));
    body["credentials"] = json!([{"token": "AAAA", "refund_key": refund_key}]);
    let request = parse(body).unwrap();
    assert_eq!(request.credentials().len(), 1);
    let printed = format!("{request:?}");
    assert!(
        !printed.contains(key) && !printed.contains(&refund_key),
        "{printed}"
    );
    let serialized = serde_json::to_string(&request).unwrap();
    assert!(!serialized.contains("cache_key") && !serialized.contains("credentials"));
    assert!(serde_json::to_string(request.cache_key.as_ref().unwrap()).is_err());
    assert!(serde_json::to_string(request.credentials.as_ref().unwrap()).is_err());
}

#[test]
fn reasoning_effort_is_one_of_openais_levels_and_enable_thinking_a_flag() {
    for effort in ReasoningEffort::ALL {
        let request = parse(with(&["reasoning_effort"], json!(effort.as_str()))).unwrap();
        assert_eq!(request.reasoning_effort, Some(effort));
        assert_eq!(
            serde_json::to_value(effort).unwrap(),
            json!(effort.as_str())
        );
        assert_eq!(ReasoningEffort::parse(effort.as_str()), Some(effort));
    }
    for refused in [
        json!("max"),
        json!("HIGH"),
        json!("off"),
        json!(75),
        json!(true),
    ] {
        assert!(
            parse(with(&["reasoning_effort"], refused.clone())).is_err(),
            "{refused}"
        );
    }
    assert_eq!(
        parse(with(&["reasoning_effort"], json!(null)))
            .unwrap()
            .reasoning_effort,
        None
    );
    assert_eq!(
        parse(with(&["enable_thinking"], json!(false)))
            .unwrap()
            .enable_thinking,
        Some(false)
    );
    assert!(parse(with(&["enable_thinking"], json!("false"))).is_err());
}

/// A seed is an integer from 0 to `MAX_SEED`; anything else is refused with
/// the fixed message, which quotes nothing of what was sent.
#[test]
fn a_seed_is_a_non_negative_64_bit_signed_integer() {
    for (value, expected) in [
        (json!(0), Some(0)),
        (json!(7), Some(7)),
        (json!(i64::MAX), Some(MAX_SEED)),
        (Value::Null, None),
    ] {
        let request = parse(with(&["seed"], value.clone())).unwrap();
        assert_eq!(request.seed.map(Seed::get), expected, "{value}");
    }
    for text in [
        "-1",
        "-9223372036854775808",
        "9223372036854775808",
        "18446744073709551615",
        "18446744073709551616",
        "1e3",
        "7.0",
        "7.5",
        "\"7\"",
        "true",
        "[7]",
        "{\"seed\":7}",
    ] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"seed":{text}}}"#
        );
        let error = serde_json::from_str::<ChatCompletionRequest>(&body)
            .unwrap_err()
            .to_string();
        // The message is the fixed one, and only `serde_json`'s position
        // follows it.
        let (message, at) = error.split_once(" at line ").unwrap();
        assert_eq!(message, SEED_SHAPE, "{text}");
        assert!(at.starts_with("1 column "), "{text}: {error}");
    }
    assert_eq!(Seed::new(MAX_SEED + 1), None);
}

/// A seed prints redacted and never serializes, so neither a request's
/// `Debug` nor any re-serialization of it carries the value.
#[test]
fn a_seed_never_prints_or_serializes() {
    let request = parse(with(&["seed"], json!(8_675_309_123_u64))).unwrap();
    let printed = format!("{request:?}");
    assert!(!printed.contains("8675309123"), "{printed}");
    assert!(printed.contains("Seed(<redacted>)"), "{printed}");
    let serialized = serde_json::to_string(&request).unwrap();
    assert!(!serialized.contains("seed"), "{serialized}");
    assert!(serde_json::to_string(request.seed.as_ref().unwrap()).is_err());
}

/// `top_k` reads vLLM's member: an integer from -1 to `MAX_TOP_K`, 0 and -1
/// both every token, absent or `null` the model's default. Anything else is
/// refused with the fixed message, which quotes nothing of what was sent. It
/// serializes as the engine's number.
#[test]
fn a_top_k_is_an_integer_from_minus_one_to_the_samplers_bound() {
    for (value, expected) in [
        (json!(1), Some(1)),
        (json!(40), Some(40)),
        (json!(0), Some(0)),
        (json!(-1), Some(0)),
        (json!(u32::MAX), Some(MAX_TOP_K)),
        (Value::Null, None),
    ] {
        let request = parse(with(&["top_k"], value.clone())).unwrap();
        assert_eq!(request.top_k.map(TopK::get), expected, "{value}");
        check_subset(&request, 0).unwrap();
    }
    assert_eq!(parse(base()).unwrap().top_k, None);
    for text in [
        "-2",
        "-9223372036854775808",
        "4294967296",
        "18446744073709551615",
        "1e3",
        "40.0",
        "0.5",
        "\"40\"",
        "true",
        "[40]",
        "{\"top_k\":40}",
    ] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"top_k":{text}}}"#
        );
        let error = serde_json::from_str::<ChatCompletionRequest>(&body)
            .unwrap_err()
            .to_string();
        let (message, at) = error.split_once(" at line ").unwrap();
        assert_eq!(message, TOP_K_SHAPE, "{text}");
        assert!(at.starts_with("1 column "), "{text}: {error}");
    }
    let minus_one = parse(with(&["top_k"], json!(-1))).unwrap();
    let written = serde_json::to_value(&minus_one).unwrap();
    assert_eq!(written["top_k"], json!(0));
    let absent = serde_json::to_value(parse(base()).unwrap()).unwrap();
    assert!(absent.get("top_k").is_none() && absent.get("min_p").is_none());
}

/// `min_p` is a number from 0 to 1, held there by the shared sampling rule.
#[test]
fn a_min_p_is_from_zero_to_one() {
    for value in [json!(0), json!(0.0), json!(0.05), json!(1), Value::Null] {
        let request = parse(with(&["min_p"], value.clone())).unwrap();
        check_subset(&request, 0).unwrap();
    }
    assert_eq!(
        parse(with(&["min_p"], json!(0.05))).unwrap().min_p,
        Some(0.05)
    );
    for value in [json!(-0.5), json!(1.5), json!(1e39)] {
        let refusal =
            check_subset(&parse(with(&["min_p"], value.clone())).unwrap(), 0).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.error),
            ("min_p", SubsetError::MinP),
            "{value}"
        );
    }
    assert!(parse(with(&["min_p"], json!("0.1"))).is_err());
}
