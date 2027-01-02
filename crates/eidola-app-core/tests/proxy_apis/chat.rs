//! `/v1/chat/completions`, end to end, as the agents that speak only it ask it.
//! What the API shares with the others past its reader and its writer is tested
//! in the parent module.

use super::*;
use serde_json::{Value, json};

const PATH: &str = "/v1/chat/completions";

fn body(messages: Value, extra: Value) -> Value {
    let mut body = json!({"model": MODEL, "messages": messages});
    for (name, value) in extra.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}

fn ask(core: &Arc<AppCore>, key: &str, request: &Value) -> (u16, String) {
    core.runtime()
        .block_on(exchange(core, &post(PATH, key, &request.to_string())))
}

/// The message `request` is answered with and its token counts, built of the
/// chunks where it is streamed.
fn message(core: &Arc<AppCore>, key: &str, request: &Value) -> (Value, Value) {
    let (status, answer) = ask(core, key, request);
    assert_eq!(status, 200, "{answer}");
    if request["stream"] != true {
        let answer: Value = serde_json::from_str(&answer).expect("a completion");
        return (
            answer["choices"][0]["message"].clone(),
            answer["usage"].clone(),
        );
    }
    assert!(answer.contains("data: [DONE]\n\n"), "{answer}");
    let (mut message, mut usage) = (json!({"role": "assistant"}), Value::Null);
    let add = |to: &mut Value, more: &Value| {
        *to = format!(
            "{}{}",
            to.as_str().unwrap_or_default(),
            more.as_str().unwrap()
        )
        .into();
    };
    for data in data_payloads(&answer)
        .iter()
        .filter(|data| *data != "[DONE]")
    {
        let chunk: Value = serde_json::from_str(data).unwrap();
        if let Some(counts) = chunk.get("usage") {
            usage = counts.clone();
        }
        let delta = &chunk["choices"][0]["delta"];
        for member in ["content", "reasoning_content"] {
            if let Some(more) = delta.get(member) {
                add(&mut message[member], more);
            }
        }
        if let Some(call) = delta["tool_calls"].get(0) {
            if call.get("id").is_some() {
                assert_eq!(call["index"], 0);
                message["tool_calls"] = json!([call]);
            } else {
                add(
                    &mut message["tool_calls"][0]["function"]["arguments"],
                    &call["function"]["arguments"],
                );
            }
        }
    }
    (message, usage)
}

/// **The turn after a tool call hits the cache past the answer**, though the API
/// gives back no phase and a JavaScript agent writes the arguments another way.
#[test]
fn a_second_turn_declares_the_answer_before_it() {
    for stream in [false, true] {
        run(move || {
            let arguments = r#"{"q":  "tides", "n": 1.0}"#;
            let (mock, core, _dir) = core_for(scripted(vec![messages::tool_turn(arguments)], true));
            with_account(&core);
            let key = armed(&core);
            let core = Arc::new(core);
            let extra = json!({
                "stream": stream, "stream_options": {"include_usage": true},
                "prompt_cache_key": "my-session-1", "reasoning_effort": "high",
                "tools": [{"type": "function", "function": {"name": "look", "parameters": {"type": "object"}}}],
            });
            let mut messages = vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": long_prompt("one")}),
            ];
            let (mut answer, before) = message(&core, &key, &body(json!(messages), extra.clone()));
            assert_eq!(answer["reasoning_content"], "Hm.\n");
            assert_eq!(answer["content"], "Looking.");
            assert_eq!(answer["tool_calls"][0]["function"]["arguments"], arguments);
            answer["tool_calls"][0]["function"]["arguments"] = r#"{"q":"tides","n":1}"#.into();
            messages.push(answer);
            messages.push(json!({"role": "tool", "tool_call_id": "c1", "content": "high"}));
            message(&core, &key, &body(json!(messages), extra));

            let bodies = mock.items_bodies();
            let sent = bodies[1]["input"].as_array().unwrap();
            let sent = &sent[sent.len() - 4..];
            assert_eq!(sent[1]["phase"], "commentary");
            assert_eq!(sent[2]["arguments"], arguments);
            let tokens: Vec<_> = sent[..3].iter().map(|i| i["tokens"].as_str()).collect();
            assert_eq!(tokens, [Some("BB"), Some("BBH"), Some("CD")]);
            let declared = bodies[1]["cached_prefix"]["cached_tokens"]
                .as_u64()
                .unwrap();
            let before = before["prompt_tokens"].as_u64().unwrap();
            assert!(declared + 256 > before + 1_300, "{declared} of {before}");
            assert_eq!(mock.declaration_mismatches(), 0);
            assert_eq!(mock.declared_refusals(), 0);
            assert_eq!(mock.hold_mismatches(), 0);
            for raw in mock.chat_raw_bodies() {
                assert!(!String::from_utf8(raw).unwrap().contains("my-session-1"));
            }
        });
    }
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
        let request = body(
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Why tides?"},
                {"role": "assistant", "content": "Looking.", "reasoning_content": "Hm.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{\"q\":\"moon\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "pull"},
                {"role": "user", "content": "And?"},
            ]),
            json!({
                "reasoning_effort": "low", "temperature": 0.5, "stop": ["END"],
                "max_completion_tokens": 4096, "tool_choice": "auto",
                "tools": [{"type": "function", "function": {"name": "look", "description": "d", "parameters": schema}}],
            }),
        );
        message(&core, &key, &request);
        let input = json!([
            {"role": "user", "content": "Why tides?"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Hm."}]},
            {"role": "assistant", "content": "Looking.", "phase": "commentary"},
            {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{\"q\":\"moon\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "pull"},
            {"role": "user", "content": "And?"},
        ]);
        let extra = json!({
            "instructions": "Be brief.", "reasoning": {"effort": "low"}, "temperature": 0.5,
            "stop": ["END"], "max_output_tokens": 4096, "tool_choice": "auto",
            "tools": [{"type": "function", "name": "look", "description": "d", "parameters": schema}],
        });
        complete(&core, &key, &completion_body(&input, extra));
        let bodies = mock.items_bodies();
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["input"].as_array().unwrap().len(), 7);
        assert_eq!(bodies[0], bodies[1]);
        assert_eq!(mock.hold_mismatches(), 0);
    });
}

/// A conversation that does not fit is refused with OpenAI's code and, for the
/// agents that read only the message, in the words they know it by.
#[test]
fn a_conversation_too_long_is_said_as_agents_read_it() {
    run(|| {
        let error = r#"{"message":"too long","type":"context_length_exceeded","code":null}"#;
        let (_mock, core, _dir) = core_for(MockConfig {
            chat: ChatBehavior::Refusal(400, error),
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
            let (status, answer) = ask(&core, &key, &request);
            assert_eq!(status, 400);
            let answer: Value = serde_json::from_str(&answer).unwrap();
            assert_eq!(answer["error"]["code"], "context_length_exceeded");
            let message = answer["error"]["message"].as_str().unwrap();
            assert!(message.starts_with("prompt is too long: "), "{message}");
        }
        let (status, answer) = ask(&core, "eid-wrong", &json!({}));
        assert_eq!(status, 401);
        let answer: Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(answer["error"]["code"], "invalid_api_key");
    });
}

/// What a route cannot honor is left out for a flexible key and refused for a
/// strict one, by the API's own names.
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
        let image =
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let pictured = body(json!([{"role": "user", "content": [image]}]), json!({}));
        let effort = body(
            json!([{"role": "user", "content": "hi"}]),
            json!({"reasoning_effort": "high"}),
        );
        message(&core, &key, &pictured);
        message(&core, &key, &effort);
        let sent = mock.chat_bodies();
        let text = sent[0]["messages"].to_string();
        assert!(text.contains("[An image was here."), "{text}");
        assert!(!text.contains("AAAA"));
        assert_eq!(sent[1].get("reasoning_effort"), None, "{}", sent[1]);

        set_strict(&core, true);
        for (request, member) in [
            (&pictured, "messages[0].content[0]"),
            (&effort, "reasoning_effort"),
        ] {
            let (status, answer) = ask(&core, &key, request);
            assert_eq!(status, 400, "{answer}");
            let answer: Value = serde_json::from_str(&answer).unwrap();
            assert_eq!(answer["error"]["param"], member);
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
            let request = post(PATH, &key, &request.to_string());
            let open = read_until(&core, &request, "chat.completion.chunk").await;
            open.serving.abort();
            drop(open);
            hold.release();
            until("the turn settles", || core.proxy_work().running() == 0).await;
        });
        assert_eq!(spending(&core), 0);
        assert_eq!(mock.chat_hits(), 1);
    });
}
