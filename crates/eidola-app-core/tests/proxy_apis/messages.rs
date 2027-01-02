//! `/v1/messages`, end to end, as Claude Code asks it. What the API shares with
//! the others past its reader and its writer is tested in the parent module.

use super::*;
use serde_json::{Value, json};

const SESSION: &str = "00000000-0000-4000-8000-000000000000";

/// A `POST /v1/messages` with `headers`, each a whole line.
fn ask(headers: &[String], body: &Value) -> String {
    let body = body.to_string();
    format!(
        "POST /v1/messages?beta=true HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nanthropic-version: 2023-06-01\r\n{}\
         Content-Length: {}\r\n\r\n{body}",
        headers
            .iter()
            .map(|header| format!("{header}\r\n"))
            .collect::<String>(),
        body.len()
    )
}

fn bearer(key: &str) -> String {
    format!("Authorization: Bearer {key}")
}

fn in_session(key: &str) -> Vec<String> {
    vec![bearer(key), format!("X-Claude-Code-Session-Id: {SESSION}")]
}

fn body(messages: Value, extra: Value) -> Value {
    let mut body = json!({"model": MODEL, "max_tokens": 4096, "messages": messages});
    for (name, value) in extra.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}

/// The message `request` is answered with, built of the events where it is
/// streamed.
fn message(core: &Arc<AppCore>, headers: &[String], request: &Value) -> Value {
    let (status, answer) = core
        .runtime()
        .block_on(exchange(core, &ask(headers, request)));
    assert_eq!(status, 200, "{answer}");
    if request["stream"] != true {
        return serde_json::from_str(&answer).expect("a message");
    }
    let mut message = Value::Null;
    let mut text = String::new();
    for data in data_payloads(&answer) {
        let event: Value = serde_json::from_str(&data).unwrap();
        let add = |to: &mut Value, more: &Value| {
            *to = format!("{}{}", to.as_str().unwrap(), more.as_str().unwrap()).into();
        };
        match event["type"].as_str().unwrap() {
            "message_start" => message = event["message"].clone(),
            "content_block_start" => {
                text.clear();
                let block = event["content_block"].clone();
                message["content"].as_array_mut().unwrap().push(block);
            }
            "content_block_delta" => {
                let block = message["content"].as_array_mut().unwrap().last_mut();
                let (block, delta) = (block.unwrap(), &event["delta"]);
                match delta["type"].as_str().unwrap() {
                    "text_delta" => add(&mut block["text"], &delta["text"]),
                    "thinking_delta" => add(&mut block["thinking"], &delta["thinking"]),
                    "signature_delta" => add(&mut block["signature"], &delta["signature"]),
                    _ => {
                        text += delta["partial_json"].as_str().unwrap();
                        if let Ok(input) = serde_json::from_str(&text) {
                            block["input"] = input;
                        }
                    }
                }
            }
            "message_delta" => {
                message["stop_reason"] = event["delta"]["stop_reason"].clone();
                message["usage"] = event["usage"].clone();
            }
            "content_block_stop" | "ping" => {}
            "message_stop" => return message,
            other => panic!("{other}: {answer}"),
        }
    }
    panic!("the stream does not end: {answer}")
}

/// The status, `error.type` and `error.message` `request` is refused with, and
/// whether it says not to send it again.
fn refusal(
    core: &Arc<AppCore>,
    headers: &[String],
    request: &Value,
) -> (u16, String, String, bool) {
    let answer = core
        .runtime()
        .block_on(exchange_text(core, &ask(headers, request)));
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    let document: Value = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {answer}"));
    assert_eq!(document["type"], "error", "{answer}");
    let said = |member: &str| document["error"][member].as_str().unwrap().to_string();
    (
        status,
        said("type"),
        said("message"),
        head.to_lowercase().contains("x-should-retry: false"),
    )
}

/// **Either header holds the key**, and a failure is in the API's own shape
/// from the door on.
#[test]
fn a_key_is_taken_from_either_header() {
    run(|| {
        let (_mock, core, _dir) = core_for(MockConfig::default());
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let request = body(json!([{"role": "user", "content": "hi"}]), json!({}));
        let other = "x-api-key: sk-ant-of-another-server".to_string();
        for headers in [
            vec![bearer(&key)],
            vec![format!("x-api-key: {key}")],
            vec![bearer(&key), other.clone()],
            vec![bearer("sk-ant-oat-other"), format!("x-api-key: {key}")],
        ] {
            let answer = message(&core, &headers, &request);
            assert_eq!(answer["type"], "message", "{answer}");
        }
        for headers in [vec![], vec![bearer("eid-wrong")], vec![other]] {
            let (status, kind, _, final_) = refusal(&core, &headers, &request);
            assert_eq!((status, kind.as_str()), (401, "authentication_error"));
            assert!(final_, "Claude Code repeats a 401 that does not say so");
        }
        let (status, answer) = core.runtime().block_on(exchange(
            &core,
            &post("/v1/messages/count_tokens", &key, "{}"),
        ));
        assert_eq!(status, 404);
        let answer: Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(answer["error"]["type"], "not_found_error");
    });
}

/// The answer of a turn with one tool call, whose arguments are `arguments`.
pub fn tool_turn(arguments: &str) -> chat_harness::items::Script {
    chat_harness::items::Script {
        items: vec![
            json!({"type": "reasoning", "content": "Hm.\n", "tokens": "BB"}),
            json!({"type": "message", "content": "Looking.", "phase": "commentary", "tokens": "BBH"}),
            json!({"type": "function_call", "call_id": "c1", "name": "look",
                "arguments": arguments, "tokens": "CD"}),
        ],
        output_tokens: 1_300,
        cut: false,
    }
}

/// **The turn after a tool call hits the cache past the answer**, though Claude
/// Code gives back no phase and no reasoning text, and writes the arguments
/// and its own text another way. Only the session's name is needed for it, and
/// that name goes nowhere.
#[test]
fn a_second_turn_declares_the_answer_before_it() {
    for (arguments, parsed, stream, later) in [
        (r#"{"q":  "tides"}"#, json!({"q": "tides"}), false, false),
        (r#"{"q":  "tides"}"#, json!({"q": "tides"}), true, false),
        // A later system message, which this format is given as the user's.
        (r#"{"q":  "tides"}"#, json!({"q": "tides"}), true, true),
        // In an order of the caller's own.
        (
            r#"{"q": "tides", "in": {"b": 1, "a": 2}}"#,
            json!({"in": {"a": 2, "b": 1}, "q": "tides"}),
            true,
            false,
        ),
        // The same, of what the model wrote without spaces and by name.
        (
            r#"{"a":1,"b":{"c":2,"d":3}}"#,
            json!({"b": {"d": 3, "c": 2}, "a": 1}),
            true,
            false,
        ),
        // As JavaScript writes the same numbers.
        (
            r#"{"n": [1.0, 1e5, -2.50]}"#,
            json!({"n": [1, 100_000, -2.5]}),
            true,
            false,
        ),
    ] {
        run(move || {
            let mut config = scripted(vec![tool_turn(arguments)], true);
            if later {
                config.declared_architecture = Some("Qwen38Dense27B");
            }
            let (mock, core, _dir) = core_for(config);
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let headers = in_session(&key);
            let extra = json!({
                "stream": stream,
                "system": [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
                "thinking": {"type": "adaptive", "display": "omitted"},
                "output_config": {"effort": "high"},
                "metadata": {"user_id": "device-of-the-user"},
                "tools": [{"name": "look", "input_schema": {"type": "object", "properties": {}}}],
            });
            let mut messages = vec![json!({"role": "user", "content": long_prompt("one")})];
            if later {
                messages.push(json!({"role": "system", "content": [
                    {"type": "text", "text": "Be kind.", "cache_control": {"type": "ephemeral"}},
                ]}));
            }
            let answer = message(&core, &headers, &body(json!(messages), extra.clone()));
            assert_eq!(answer["stop_reason"], "tool_use", "{answer}");
            let mut content = answer["content"].clone();
            assert_eq!(content[0]["thinking"], "");
            assert!(
                content[0]["signature"]
                    .as_str()
                    .unwrap()
                    .starts_with("eidola1.")
            );
            content[2]["input"] = parsed.clone();
            if later {
                messages[1]["content"] = "Be kind.".into();
            }
            messages.push(json!({"role": "assistant", "content": content}));
            messages.push(json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "high"},
            ]}));
            message(&core, &headers, &body(json!(messages), extra));

            let bodies = mock.items_bodies();
            let sent = bodies[1]["input"].as_array().unwrap();
            let sent = &sent[sent.len() - 4..];
            assert_eq!(sent[0]["content"], "Hm.\n");
            assert_eq!(sent[1]["phase"], "commentary");
            assert_eq!(sent[2]["arguments"], arguments);
            let tokens: Vec<_> = sent[..3].iter().map(|i| i["tokens"].as_str()).collect();
            assert_eq!(tokens, [Some("BB"), Some("BBH"), Some("CD")]);
            let usage = &answer["usage"];
            let before = ["input_tokens", "cache_read_input_tokens"]
                .map(|count| usage[count].as_u64().unwrap())
                .iter()
                .sum::<u64>();
            let declared = bodies[1]["cached_prefix"]["cached_tokens"]
                .as_u64()
                .expect("a declaration");
            assert!(declared + 256 > before + 1_300, "{declared} of {before}");
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.hold_mismatches(), 0);

            let keys = sent_keys(&mock);
            assert!(keys[0].is_some() && keys[0] == keys[1]);
            for raw in mock.chat_raw_bodies() {
                let text = String::from_utf8(raw).unwrap();
                for private in [SESSION, "device-of-the-user"] {
                    assert!(!text.contains(private), "{private} went upstream");
                }
            }
        });
    }
}

/// **The turn after a failed tool hits the cache past it**: what the model is
/// told of the failure is the same in every turn.
#[test]
fn a_failed_tool_is_told_alike_in_every_turn() {
    run(|| {
        let answers = vec![tool_turn(r#"{"q":"a"}"#), tool_turn(r#"{"q":"b"}"#)];
        let (mock, core, _dir) = core_for(scripted(answers, true));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let headers = in_session(&key);
        let extra = json!({"tools": [{"name": "look", "input_schema": {"type": "object"}}]});
        let mut messages = vec![json!({"role": "user", "content": long_prompt("one")})];
        let mut before = 0;
        for turn in 0..3 {
            let answer = message(&core, &headers, &body(json!(messages), extra.clone()));
            let sent = mock.items_bodies().pop().unwrap();
            if turn > 0 {
                let told = sent["input"].as_array().unwrap().last().unwrap()["output"].clone();
                assert_eq!(told, "[This tool call failed.]\n3 passed");
                let declared = sent["cached_prefix"]["cached_tokens"].as_u64().unwrap();
                assert!(declared + 256 > before + 1_300, "{declared} of {before}");
            }
            before = ["input_tokens", "cache_read_input_tokens"]
                .iter()
                .map(|count| answer["usage"][count].as_u64().unwrap())
                .sum();
            messages.push(json!({"role": "assistant", "content": answer["content"]}));
            messages.push(json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "3 passed", "is_error": true},
            ]}));
        }
        let bodies = mock.items_bodies();
        let first = bodies[1]["input"].as_array().unwrap();
        let second = bodies[2]["input"].as_array().unwrap();
        assert_eq!(second[..first.len()], first[..]);
        assert_eq!(mock.declaration_mismatches(), 0);
        assert_eq!(mock.declared_refusals(), 0);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// A request that names no session is cached only where its key says, and two
/// sessions are two caches.
#[test]
fn a_session_names_a_cache() {
    run(|| {
        let (mock, core, _dir) = core_for(caching_config(ChatBehavior::OkBlocking));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let request = body(json!([{"role": "user", "content": "hi"}]), json!({}));
        let other = vec![bearer(&key), "x-claude-code-session-id: another".into()];
        for headers in [
            vec![bearer(&key)],
            in_session(&key),
            in_session(&key),
            other,
        ] {
            message(&core, &headers, &request);
        }
        let keys = sent_keys(&mock);
        assert_eq!(keys[0], None);
        assert!(keys[1].is_some() && keys[1] == keys[2]);
        assert!(keys[3].is_some() && keys[3] != keys[1]);
        for row in completion_rows(&core) {
            let detail = core
                .runtime()
                .block_on(core.request_detail(row.id))
                .unwrap()
                .unwrap();
            let headers = format!("{:?}", detail.request_headers);
            assert!(!headers.contains(SESSION) && !headers.contains("anthropic"));
        }
    });
}

/// **The same conversation is the same request upstream, held the same**,
/// whichever API it was asked in.
#[test]
fn one_conversation_is_one_request_by_either_api() {
    run(|| {
        let (mock, core, _dir) = core_for(scripted(Vec::new(), true));
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let schema = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let messages = body(
            json!([
                {"role": "user", "content": "Why tides?"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "id": "c1", "name": "look", "input": {"q": "moon"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": "pull"},
                    {"type": "text", "text": "And?"},
                ]},
            ]),
            json!({
                "system": "Be brief.", "output_config": {"effort": "low"}, "temperature": 0.5,
                "stop_sequences": ["END"],
                "tools": [{"name": "look", "description": "d", "input_schema": schema}],
            }),
        );
        message(&core, &[bearer(&key)], &messages);
        let input = json!([
            {"role": "user", "content": "Why tides?"},
            {"role": "assistant", "content": "Looking.", "phase": "commentary"},
            {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{\"q\":\"moon\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "pull"},
            {"role": "user", "content": "And?"},
        ]);
        let extra = json!({
            "instructions": "Be brief.", "reasoning": {"effort": "low"}, "temperature": 0.5,
            "stop": ["END"], "max_output_tokens": 4096,
            "tools": [{"type": "function", "name": "look", "description": "d", "parameters": schema}],
        });
        complete(&core, &key, &completion_body(&input, extra));
        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0]["input"].as_array().unwrap().len() == 6);
        assert_eq!(bodies[0], bodies[1]);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// **A conversation that does not fit is refused in the words Claude Code
/// shortens one at**, by the server or before it is asked, and streamed or not.
#[test]
fn a_conversation_too_long_is_said_as_claude_code_reads_it() {
    run(|| {
        let refused = [
            (
                400,
                r#"{"message":"too long","type":"context_length_exceeded","code":null}"#,
            ),
            (
                413,
                r#"{"message":"too big","type":"request_too_large","code":null}"#,
            ),
        ];
        for (status, error) in refused {
            let (_mock, core, _dir) = core_for(MockConfig {
                chat: ChatBehavior::Refusal(status, error),
                ..MockConfig::default()
            });
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            for stream in [false, true] {
                let request = body(
                    json!([{"role": "user", "content": "hi"}]),
                    json!({"stream": stream}),
                );
                let (status, kind, message, final_) = refusal(&core, &[bearer(&key)], &request);
                assert_eq!((status, kind.as_str()), (400, "invalid_request_error"));
                assert!(message.starts_with("prompt is too long: "), "{message}");
                assert!(final_);
            }
        }
        // One that would cost more than a request may hold.
        let (mock, core, _dir) = core_for(MockConfig {
            mimo_priced: true,
            context_length: Some(chat_harness::WIDE_CONTEXT_LENGTH),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let request = body(
            json!([{"role": "user", "content": "x".repeat(2_400_000)}]),
            json!({}),
        );
        let (status, _, message, _) = refusal(&core, &[bearer(&key)], &request);
        assert_eq!(status, 400);
        assert!(message.starts_with("prompt is too long: "), "{message}");
        assert_eq!(mock.chat_hits(), 0, "nothing was sent");
    });
}

/// What a route cannot honor is left out for a flexible key and refused for a
/// strict one: an image, whose note the model is shown, and an effort where the
/// route takes none.
#[test]
fn a_flexible_key_goes_on_without_what_a_strict_one_refuses() {
    run(|| {
        let (mock, core, _dir) = core_for(MockConfig {
            declared_architecture: None,
            chat: ChatBehavior::OkBlocking,
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}});
        let pictured = body(json!([{"role": "user", "content": [image]}]), json!({}));
        let effort = body(
            json!([{"role": "user", "content": "hi"}]),
            json!({"output_config": {"effort": "high"}}),
        );
        message(&core, &[bearer(&key)], &pictured);
        message(&core, &[bearer(&key)], &effort);
        let sent = mock.chat_bodies();
        let text = sent[0]["messages"].to_string();
        assert!(text.contains("[An image was here."), "{text}");
        assert!(!text.contains("AAAA"));
        assert_eq!(sent[1].get("reasoning_effort"), None, "{}", sent[1]);

        set_strict(&core, true);
        for (request, member) in [
            (&pictured, "messages.0.content.0"),
            (&effort, "output_config.effort"),
        ] {
            let (status, kind, message, _) = refusal(&core, &[bearer(&key)], request);
            assert_eq!((status, kind.as_str()), (400, "invalid_request_error"));
            assert!(message.contains(member), "{message}");
        }
        assert_eq!(mock.chat_bodies().len(), 2, "nothing more was sent");
    });
}

/// **A caller that leaves partway loses its answer and nothing else**: the
/// turn is read on to its refunds and settles.
#[test]
fn a_turn_whose_caller_leaves_partway_still_settles() {
    run(|| {
        let hold = chat_harness::StreamHold::default();
        let (mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::StreamingHeld,
            stream_hold: hold.clone(),
            ..Default::default()
        });
        with_account(&core);
        let key = armed(&core);
        let core = Arc::new(core);
        let request = body(
            json!([{"role": "user", "content": "hold on"}]),
            json!({"stream": true}),
        );
        core.runtime().block_on(async {
            let request = ask(&in_session(&key), &request);
            let open = read_until(&core, &request, "text_delta").await;
            let seen = String::from_utf8_lossy(&open.seen).to_string();
            assert!(seen.contains("event: message_start"), "{seen}");
            open.serving.abort();
            drop(open);
            hold.release();
            until("the turn settles", || core.proxy_work().running() == 0).await;
        });
        assert_eq!(spending(&core), 0);
        assert_eq!(mock.chat_hits(), 1);
    });
}
