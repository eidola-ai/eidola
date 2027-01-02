use super::super::contract::RefusalKind;
use super::super::http::error_answer;
use super::*;
use crate::error::AppError;
use crate::turn_items::Wire;
use api::Writer as _;

fn read_ok(body: &Value) -> ProxyRequest {
    read(body).unwrap_or_else(|refusal| panic!("{body}: {refusal}"))
}

fn with(member: &str, value: Value) -> Value {
    let mut body = json!({
        "model": "m", "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}],
    });
    body[member] = value;
    body
}

fn items(body: &Value) -> Value {
    serde_json::to_value(&read_ok(body).input).unwrap()
}

/// The member the request was noted for, where something was left out.
fn left_out(request: &ProxyRequest) -> Option<&str> {
    request.left_out.as_ref().map(|left| left.param.as_str())
}

fn names(request: &ProxyRequest) -> Vec<&str> {
    let tools = request.tools.iter();
    tools
        .map(|tool| tool.as_value()["name"].as_str().unwrap())
        .collect()
}

/// The requests of a recorded session: a turn with a tool call, and the same
/// session resumed.
fn recorded() -> Vec<Value> {
    let recorded: Value =
        serde_json::from_str(include_str!("fixtures/claude-code-2.1.358.json")).unwrap();
    recorded["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|request| request["body"].clone())
        .collect()
}

// ---- requests ----

/// Each request of a session repeats the one before it and adds to it, item for
/// item, though Claude Code writes the same text as blocks in one and as a
/// string in the next.
#[test]
fn a_recorded_session_reads_as_one_growing_conversation() {
    let bodies = recorded();
    let read: Vec<ProxyRequest> = bodies.iter().map(read_ok).collect();
    // The recording is of what it is here to show.
    let system = |body: &Value| body["messages"][1]["content"].is_string();
    assert_eq!(
        bodies.iter().map(system).collect::<Vec<_>>(),
        [false, true, true, true]
    );
    for (before, after) in read.iter().zip(&read[1..]) {
        assert!(after.input.len() > before.input.len());
        assert_eq!(after.input[..before.input.len()], before.input);
        assert_eq!(after.tools, before.tools);
    }
    let last = &read[3];
    assert_eq!(left_out(last), None, "{:?}", last.left_out);
    assert_eq!(last.max_output_tokens, Some(32_000));
    assert_eq!(last.reasoning_effort, Some("high".into()));
    assert!(last.stream && last.effort_is_optional);
    // The placeholder is never offered.
    assert_eq!(names(last), ["Edit", "Read", "ToolSearch"]);

    let input = serde_json::to_value(&last.input).unwrap();
    let kinds: Vec<&str> = input
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["role"].as_str().or(item["type"].as_str()).unwrap())
        .collect();
    let turn = ["reasoning", "assistant", "reasoning", "function_call"];
    let mut expected = vec!["system", "user", "system"];
    expected.extend(turn);
    expected.extend(["function_call_output", "reasoning", "assistant", "user"]);
    expected.extend(turn);
    expected.push("function_call_output");
    assert_eq!(kinds, expected);
    // The reasoning is its signature's, whatever its text says.
    assert_eq!(input[3]["content"], "\n raw reasoning one  \n");
    assert_eq!(input[5]["content"], " raw two <|x|> \n\n");
    assert_eq!(input[4]["content"], "  Looking now. \n\n");
    assert_eq!(input[4]["phase"], "final_answer", "reasoning follows it");

    for request in &read {
        let body = request.body(Wire::Items, "m", 64, true);
        super::super::contract::check_items(&body, 0, None)
            .unwrap_or_else(|refusal| panic!("{refusal}"));
    }
}

#[test]
fn a_conversation_is_its_blocks_in_order() {
    let body = with(
        "messages",
        json!([
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Look."},
                {"type": "tool_use", "id": "c1", "name": "f", "input": {"q": 1.5}},
                {"type": "tool_use", "id": "c2", "name": "g", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": [{"type": "text", "text": "r"}]},
                {"type": "tool_result", "tool_use_id": "c2", "is_error": true},
                {"type": "text", "text": "go on"},
            ]},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "ok"},
        ]),
    );
    assert_eq!(
        items(&body),
        json!([
            {"type": "message", "role": "user", "content": [
                {"type": "text", "text": "a"}, {"type": "text", "text": "b"},
            ]},
            {"type": "message", "role": "assistant", "content": "Look.", "phase": "commentary"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"q\":1.5}"},
            {"type": "function_call", "call_id": "c2", "name": "g", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "r"},
            {"type": "function_call_output", "call_id": "c2", "output": "[This tool call failed.]"},
            {"type": "message", "role": "user", "content": "go on"},
            {"type": "message", "role": "assistant", "content": "Done.", "phase": "final_answer"},
            {"type": "message", "role": "user", "content": "ok"},
        ])
    );
}

/// **A failed call never reads as one that worked**, whatever it printed.
#[test]
fn a_failed_result_says_so_before_its_text() {
    let output = |result: Value| {
        let mut block = json!({"type": "tool_result", "tool_use_id": "c"});
        block
            .as_object_mut()
            .unwrap()
            .extend(result.as_object().unwrap().clone());
        let request = read_ok(&with(
            "messages",
            json!([{"role": "user", "content": [block]}]),
        ));
        assert_eq!(left_out(&request), None);
        serde_json::to_value(&request.input[0]).unwrap()["output"].clone()
    };
    let parts = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
    for (content, failed) in [
        (
            json!("3 passed"),
            json!("[This tool call failed.]\n3 passed"),
        ),
        (
            json!("Error: no"),
            json!("[This tool call failed.]\nError: no"),
        ),
        (
            parts.clone(),
            json!([{"type": "text", "text": "[This tool call failed.]\na"}, {"type": "text", "text": "b"}]),
        ),
        (json!([]), json!("[This tool call failed.]")),
    ] {
        assert_eq!(
            output(json!({"content": content, "is_error": true})),
            failed
        );
        let worked = output(json!({"content": content}));
        assert_eq!(
            output(json!({"content": content, "is_error": false})),
            worked
        );
        assert!(!worked.to_string().contains("failed"), "{worked}");
    }
}

/// Messages of one role in a row are one turn, as the API has it, so text is
/// said before a call whichever message the call is in.
#[test]
fn an_assistants_messages_in_a_row_are_one_turn() {
    let text = json!({"type": "text", "text": "Looking."});
    let call = json!({"type": "tool_use", "id": "c", "name": "f", "input": {}});
    let asked = |turn: &[Value]| {
        let mut messages = vec![json!({"role": "user", "content": "q"})];
        messages.extend(
            turn.iter()
                .map(|content| json!({"role": "assistant", "content": content})),
        );
        messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": "r"}]}));
        items(&with("messages", json!(messages)))
    };
    let one = asked(&[json!([text, call])]);
    assert_eq!(one[1]["phase"], "commentary");
    assert_eq!(asked(&[json!([text]), json!([call])]), one);
}

/// The same system prompt is one item however it is cut and marked.
#[test]
fn a_system_prompt_is_one_item_and_cache_control_says_nothing() {
    let marked =
        json!([{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]);
    for system in [json!("Be brief."), marked] {
        let request = read_ok(&with("system", system));
        assert_eq!(left_out(&request), None);
        assert_eq!(
            serde_json::to_value(&request.input[0]).unwrap(),
            json!({"type": "message", "role": "system", "content": "Be brief."})
        );
    }
    // One that opens the messages joins it, and a later one does not.
    let mut body = with(
        "messages",
        json!([
            {"role": "system", "content": "Two."},
            {"role": "user", "content": "q"},
            {"role": "system", "content": "Three."},
        ]),
    );
    body["system"] = "One.".into();
    let input = items(&body);
    assert_eq!(input.as_array().unwrap().len(), 3);
    assert_eq!(input[0]["content"][1]["text"], "\n\nTwo.");
    assert_eq!(input[2]["content"], "Three.");
}

/// **No signature but this proxy's is read as reasoning**, and the text beside
/// one is not taken for it either.
#[test]
fn a_foreign_signature_is_never_reasoning() {
    let sealed = seal("Hm.");
    for (thinking, signature, read) in [
        ("", json!(sealed), Some("Hm.")),
        ("something else", json!(sealed), Some("Hm.")),
        ("Hm.", json!("EqQBCgIYAhIM"), None),
        ("Hm.", json!("eidola1.%%"), None),
        ("Hm.", json!(""), None),
        ("Hm.", Value::Null, None),
    ] {
        let request = read_ok(&with(
            "messages",
            json!([
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": thinking, "signature": signature},
                    {"type": "text", "text": "a"},
                ]},
                {"role": "user", "content": "q"},
            ]),
        ));
        let reasoning = match &request.input[1] {
            Item::Reasoning { content, .. } => Some(content.as_str()),
            _ => None,
        };
        assert_eq!(reasoning, read, "{signature}");
        let noted = read.is_none().then_some("messages.1.content.0.signature");
        assert_eq!(left_out(&request), noted);
    }
    let redacted = read_ok(&with(
        "messages",
        json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "redacted_thinking", "data": seal("x")}]},
            {"role": "user", "content": "q"},
        ]),
    ));
    assert_eq!(redacted.input.len(), 2);
    assert_eq!(left_out(&redacted), Some("messages.1.content.0"));
}

/// An image is the same words wherever it is, and noted for a key that refuses
/// what cannot be honored.
#[test]
fn an_image_or_a_file_is_a_note_in_its_place() {
    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}});
    let file = json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AA"}});
    let body = with(
        "messages",
        json!([
            {"role": "user", "content": [{"type": "text", "text": "see"}, image]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": [file]}]},
        ]),
    );
    let request = read_ok(&body);
    let input = items(&body);
    assert_eq!(input[0]["content"][1]["text"], Unseen::Image.note());
    assert_eq!(input[2]["output"], Unseen::File.note());
    assert_eq!(left_out(&request), Some("messages.0.content.1"));
    // A file that is text is its text.
    let text = json!([{"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "notes"}}]);
    let request = read_ok(&with(
        "messages",
        json!([{"role": "user", "content": text}]),
    ));
    assert_eq!(left_out(&request), None);
    assert_eq!(crate::turn_items::said(&request.input[0]), Some("notes"));
}

#[test]
fn a_deferred_tool_is_offered_from_where_it_is_brought_up() {
    let tool = |name: &str, deferred: bool| json!({"name": name, "description": "d", "input_schema": {"type": "object"}, "defer_loading": deferred});
    let asked = |messages: Value| {
        let mut body = with("messages", messages);
        body["tools"] = json!([tool("late", true), tool("now", false), tool("never", true)]);
        read_ok(&body)
    };
    let ask = json!({"role": "user", "content": "q"});
    let request = asked(json!([ask]));
    assert_eq!(names(&request), ["now"]);
    assert_eq!(left_out(&request), None);
    assert_eq!(
        request.tools[0].as_value(),
        &json!({"type": "function", "name": "now", "description": "d", "parameters": {"type": "object"}})
    );
    assert_eq!(request.param("tools[0].name"), "tools.1.name");

    let found = json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c",
        "content": [{"type": "tool_reference", "tool_name": "late"}]}]});
    let request = asked(json!([ask, found]));
    assert_eq!(names(&request), ["now", "late"]);
    assert_eq!(left_out(&request), None);
    let shown = serde_json::to_value(&request.input[1]).unwrap();
    assert_eq!(shown["output"], "The tool `late` can be called now.");

    let change = |kind: &str, tool: Value| json!({"role": "system", "content": [{"type": kind, "tool": tool}]});
    let refer = |name: &str| json!({"type": "tool_reference", "name": name});
    let request = asked(json!([
        ask,
        change("tool_addition", refer("late")),
        change("tool_removal", refer("now")),
        change(
            "tool_addition",
            json!({"type": "tool_definition", "definition": tool("new", false)})
        ),
    ]));
    assert_eq!(names(&request), ["late", "new"]);
    assert_eq!(request.input.len(), 1, "a change of tools says nothing");
    assert_eq!(left_out(&request), None);
    let request = asked(json!([ask, change("tool_addition", refer("unknown"))]));
    assert_eq!(left_out(&request), Some("messages.1.content.0.tool"));
}

#[test]
fn an_effort_is_read_from_every_place_it_is_said_in() {
    let effort = |thinking: Value, output: Value| {
        let mut body = with("thinking", thinking);
        body["output_config"] = output;
        let request = read_ok(&body);
        let effort = request.reasoning_effort.clone();
        (effort.unwrap_or_default(), left_out(&request).is_some())
    };
    let at = |level: &str| json!({"effort": level});
    let adaptive = json!({"type": "adaptive"});
    for (thinking, output, expected, noted) in [
        (Value::Null, Value::Null, Value::Null, false),
        (adaptive.clone(), Value::Null, Value::Null, false),
        (Value::Null, at("low"), json!("low"), false),
        (adaptive.clone(), at("medium"), json!("medium"), false),
        (adaptive, at("max"), json!("xhigh"), false),
        (
            json!({"type": "disabled"}),
            at("high"),
            json!("none"),
            false,
        ),
        (
            json!({"type": "between_tools"}),
            at("high"),
            json!("none"),
            true,
        ),
        (
            json!({"type": "enabled", "budget_tokens": 1024}),
            Value::Null,
            json!("low"),
            true,
        ),
        (
            json!({"type": "enabled", "budget_tokens": 8000}),
            Value::Null,
            json!("medium"),
            true,
        ),
        (
            json!({"type": "enabled", "budget_tokens": 31999}),
            Value::Null,
            json!("high"),
            true,
        ),
        (
            json!({"type": "enabled", "budget_tokens": 31999}),
            at("low"),
            json!("low"),
            true,
        ),
    ] {
        assert_eq!(
            effort(thinking.clone(), output.clone()),
            (expected, noted),
            "{thinking} {output}"
        );
    }
    // A later message's holds from there on, and a message may say only that.
    let mut body = with(
        "messages",
        json!([
            {"role": "user", "content": "q"},
            {"role": "system", "content": [], "output_config": at("low")},
        ]),
    );
    body["output_config"] = at("high");
    let request = read_ok(&body);
    assert_eq!(request.reasoning_effort, Some("low".into()));
    assert_eq!(request.input.len(), 1);
}

#[test]
fn what_would_change_the_answer_is_refused_under_any_key() {
    for (member, value, param) in [
        (
            "output_config",
            json!({"format": {"type": "json_schema", "schema": {}}}),
            "output_config.format",
        ),
        ("max_tokens", json!(0), "max_tokens"),
        (
            "messages",
            json!([{"role": "assistant", "content": [{"type": "compaction", "content": "s"}]}]),
            "messages.0.content.0",
        ),
    ] {
        let refusal = read(&with(member, value)).expect_err(param);
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (param, RefusalKind::Unsupported)
        );
    }
    let mut body = with("tools", json!([{"name": "f", "input_schema": {}}]));
    body["tool_choice"] = json!({"type": "auto", "disable_parallel_tool_use": true});
    assert_eq!(
        read(&body).unwrap_err().param,
        "tool_choice.disable_parallel_tool_use"
    );
    for (choice, read_as) in [
        (json!({"type": "auto"}), json!("auto")),
        (
            json!({"type": "none", "disable_parallel_tool_use": true}),
            json!("none"),
        ),
        (json!({"type": "any"}), json!("required")),
        (
            json!({"type": "tool", "name": "f"}),
            json!({"type": "function", "name": "f"}),
        ),
    ] {
        body["tool_choice"] = choice;
        assert_eq!(read_ok(&body).tool_choice, Some(read_as));
    }
}

#[test]
fn a_member_of_the_wrong_type_is_refused_by_its_path() {
    let user = |content: Value| json!([{"role": "user", "content": content}]);
    for (member, value, param) in [
        ("model", json!(1), "model"),
        ("messages", json!("hi"), "messages"),
        ("messages", json!([1]), "messages.0"),
        (
            "messages",
            json!([{"role": "tool", "content": "x"}]),
            "messages.0.role",
        ),
        ("messages", user(json!(1)), "messages.0.content"),
        ("messages", user(json!(["x"])), "messages.0.content.0"),
        (
            "messages",
            user(json!([{"type": "text"}])),
            "messages.0.content.0.text",
        ),
        (
            "messages",
            user(json!([{"type": "tool_result", "content": "x"}])),
            "messages.0.content.0.tool_use_id",
        ),
        ("system", json!(1), "system"),
        ("max_tokens", json!("9"), "max_tokens"),
        ("max_tokens", json!(-1), "max_tokens"),
        ("stop_sequences", json!("x"), "stop_sequences"),
        ("thinking", json!({"type": "sometimes"}), "thinking.type"),
        (
            "output_config",
            json!({"effort": "huge"}),
            "output_config.effort",
        ),
        ("tools", json!([{"description": "d"}]), "tools.0.name"),
        (
            "tools",
            json!([{"name": "f"}, {"name": "f"}]),
            "tools.1.name",
        ),
        ("stream", json!("yes"), "stream"),
        ("tool_choice", json!({"type": "maybe"}), "tool_choice"),
    ] {
        let refusal = read(&with(member, value.clone())).expect_err(&value.to_string());
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (param, RefusalKind::Invalid)
        );
    }
}

#[test]
fn what_an_answer_can_do_without_is_left_out_and_noted() {
    for (member, value, param) in [
        ("container", json!("c"), "container"),
        ("speed", json!("fast"), "speed"),
        ("service_tier", json!("priority"), "service_tier"),
        (
            "context_management",
            json!({"edits": [{"type": "clear_tool_uses_20250919"}]}),
            "context_management.edits.0",
        ),
        (
            "tools",
            json!([{"type": "web_search_20250305", "name": "web_search"}]),
            "tools.0",
        ),
        (
            "tools",
            json!([{"name": "f", "input_schema": {}, "strict": true}]),
            "tools.0.strict",
        ),
        (
            "messages",
            json!([{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "novel"}]}]),
            "messages.0.content.1",
        ),
    ] {
        assert_eq!(left_out(&read_ok(&with(member, value))), Some(param));
    }
    for (member, value) in [
        ("metadata", json!({"user_id": "u"})),
        ("speed", json!("standard")),
        ("service_tier", json!("standard_only")),
        ("stop_sequences", json!(["END"])),
        (
            "context_management",
            json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}),
        ),
    ] {
        assert_eq!(left_out(&read_ok(&with(member, value))), None, "{member}");
    }
    assert_eq!(
        read_ok(&with("stop_sequences", json!(["END"]))).sampling["stop"],
        json!(["END"])
    );
}

// ---- answers ----

fn events(bytes: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(bytes).unwrap();
    text.split_terminator("\n\n")
        .map(|event| {
            let (name, data) = event.split_once('\n').unwrap();
            let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(name, format!("event: {}", data["type"].as_str().unwrap()));
            data
        })
        .collect()
}

/// A whole stream of `chunks`, by the writer of `request`'s answer, and the
/// same answer as one message.
fn answered(wire: Wire, request: &ProxyRequest, chunks: &[Value]) -> (Vec<Value>, Value) {
    let mut reader = super::super::answer::AnswerReader::new(wire, request.begun(), "m");
    let mut writer = request.reply.writer("m@b");
    let mut out = writer.open();
    for chunk in chunks {
        reader
            .read(chunk, |event, items| out.extend(writer.write(event, items)))
            .unwrap();
    }
    reader
        .end(true, |event, items| out.extend(writer.write(event, items)))
        .unwrap();
    let answer = reader.finish().unwrap();
    out.extend(writer.finish(&answer));
    (events(&out), request.reply.writer("m@b").whole(&answer))
}

/// The message a client builds of a stream's events, as Anthropic's SDKs do.
fn built(events: &[Value]) -> Value {
    let mut message = Value::Null;
    let mut inputs = String::new();
    let mut open = None;
    for event in events {
        let index = event["index"].as_u64().map(|i| i as usize);
        match event["type"].as_str().unwrap() {
            "message_start" => message = event["message"].clone(),
            "content_block_start" => {
                assert_eq!(
                    (open, index),
                    (None, message["content"].as_array().map(Vec::len))
                );
                open = index;
                inputs.clear();
                message["content"]
                    .as_array_mut()
                    .unwrap()
                    .push(event["content_block"].clone());
            }
            "content_block_delta" => {
                assert_eq!(open, index);
                let block = &mut message["content"][index.unwrap()];
                let delta = &event["delta"];
                let add = |to: &mut Value, more: &Value| {
                    *to = format!("{}{}", to.as_str().unwrap(), more.as_str().unwrap()).into();
                };
                match delta["type"].as_str().unwrap() {
                    "text_delta" => add(&mut block["text"], &delta["text"]),
                    "thinking_delta" => add(&mut block["thinking"], &delta["thinking"]),
                    "signature_delta" => block["signature"] = delta["signature"].clone(),
                    "input_json_delta" => {
                        inputs += delta["partial_json"].as_str().unwrap();
                        if let Ok(input) = serde_json::from_str(&inputs) {
                            block["input"] = input;
                        }
                    }
                    other => panic!("{other}"),
                }
            }
            "content_block_stop" => {
                assert_eq!(open.take(), index);
            }
            "message_delta" => {
                for (name, value) in event["delta"].as_object().unwrap() {
                    message[name] = value.clone();
                }
                message["usage"] = event["usage"].clone();
            }
            "message_stop" => {}
            other => panic!("{other}"),
        }
    }
    assert_eq!(open, None);
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    message["id"] = Value::Null;
    message
}

fn said(whole: &Value) -> Value {
    let mut whole = whole.clone();
    assert!(whole["id"].as_str().unwrap().starts_with("msg_"));
    whole["id"] = Value::Null;
    whole
}

fn tool_turn() -> Vec<Value> {
    vec![
        json!({"type": "response.created", "id": "r", "model": "m", "input_tokens": 50, "cached_tokens": 0}),
        json!({"type": "item.started", "index": 0, "item": {"type": "reasoning"}}),
        json!({"type": "item.delta", "index": 0, "delta": "Hm"}),
        json!({"type": "item.delta", "index": 0, "delta": ".\n"}),
        json!({"type": "item.done", "index": 0}),
        json!({"type": "item.started", "index": 1, "item": {"type": "message"}}),
        json!({"type": "item.delta", "index": 1, "delta": "Look"}),
        json!({"type": "item.delta", "index": 1, "delta": "ing."}),
        json!({"type": "item.done", "index": 1, "phase": "commentary"}),
        json!({"type": "item.started", "index": 2, "item":
            {"type": "function_call", "call_id": "c1", "name": "f"}}),
        json!({"type": "item.delta", "index": 2, "delta": "{\"a\":  "}),
        json!({"type": "item.delta", "index": 2, "delta": "1.0}"}),
        json!({"type": "item.done", "index": 2}),
        json!({"type": "response.done", "status": "completed", "usage":
            {"input_tokens": 50, "cached_tokens": 20, "output_tokens": 12, "reasoning_tokens": 3}}),
    ]
}

/// What a client that reads only the events ends up with is the answer, in the
/// API's order of events.
#[test]
fn a_stream_adds_up_to_its_answer() {
    for omitted in [false, true] {
        let display = if omitted { "omitted" } else { "summarized" };
        let request = read_ok(&with(
            "thinking",
            json!({"type": "adaptive", "display": display}),
        ));
        let (events, whole) = answered(Wire::Items, &request, &tool_turn());
        assert_eq!(built(&events), said(&whole));
        assert_eq!(
            said(&whole),
            json!({
                "id": null, "type": "message", "role": "assistant", "model": "m@b",
                "content": [
                    {"type": "thinking", "thinking": if omitted { "" } else { "Hm.\n" },
                        "signature": seal("Hm.\n")},
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1.0}},
                ],
                "stop_reason": "tool_use",
                "stop_sequence": null,
                "usage": {
                    "input_tokens": 30, "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 20, "output_tokens": 12,
                    "output_tokens_details": {"thinking_tokens": 3},
                },
            })
        );
        let text = serde_json::to_string(&events).unwrap();
        assert_eq!(text.contains("Hm"), !omitted, "{text}");
    }
}

/// **An answer sent back is the items it was**, phases included, so that the
/// next prompt repeats what was generated.
#[test]
fn an_answer_sent_back_is_the_items_it_was() {
    let request = read_ok(&with("max_tokens", json!(9)));
    let mut reader = super::super::answer::AnswerReader::new(Wire::Items, None, "m");
    for event in tool_turn() {
        reader.read(&event, |_, _| {}).unwrap();
    }
    let answer = reader.finish().unwrap();
    let whole = request.reply.writer("m@b").whole(&answer);
    let back = read_ok(&with(
        "messages",
        json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": whole["content"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "r"}]},
        ]),
    ));
    let mut given = answer.answer.items.clone();
    // Parsed and written again.
    if let Item::FunctionCall { arguments, .. } = &mut given[2] {
        assert_eq!(arguments, "{\"a\":  1.0}");
        *arguments = "{\"a\":1.0}".into();
    }
    assert_eq!(back.input[1..4], given);
}

/// A chat-completions backend's tool call comes whole at the end, and arguments
/// that are no JSON are given as they are.
#[test]
fn a_call_that_is_no_json_keeps_its_text() {
    let chunks = |arguments: &str| {
        [
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function":
                {"name": "f", "arguments": arguments}}]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        ]
    };
    let request = read_ok(&with("max_tokens", json!(9)));
    let (events, whole) = answered(Wire::Chat, &request, &chunks("{\"a\": "));
    assert_eq!(whole["content"][0]["input"], "{\"a\": ");
    let parts: String = events
        .iter()
        .filter_map(|event| event["delta"]["partial_json"].as_str())
        .collect();
    assert_eq!(parts, "{\"a\": ");
    let back = read_ok(&with(
        "messages",
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": whole["content"]}]),
    ));
    assert!(
        matches!(&back.input[1], Item::FunctionCall { arguments, .. } if arguments == "{\"a\": ")
    );
    let (_, whole) = answered(Wire::Chat, &request, &chunks("{}"));
    assert_eq!(whole["content"][0]["input"], json!({}));
}

/// A last assistant message is gone on with, and only what is new is given.
#[test]
fn a_prefilled_answer_is_gone_on_with() {
    let request = read_ok(&with(
        "messages",
        json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "The moon"}]),
    ));
    assert!(request.begun().is_some());
    let chunks = [
        json!({"type": "response.created", "id": "r", "model": "m", "input_tokens": 5, "cached_tokens": 0}),
        json!({"type": "item.started", "index": 0, "item": {"type": "message"}}),
        json!({"type": "item.delta", "index": 0, "delta": " pulls."}),
        json!({"type": "item.done", "index": 0, "phase": "final_answer"}),
        json!({"type": "response.done", "status": "completed", "usage":
            {"input_tokens": 5, "cached_tokens": 0, "output_tokens": 2, "reasoning_tokens": 0}}),
    ];
    let (events, whole) = answered(Wire::Items, &request, &chunks);
    assert_eq!(
        whole["content"],
        json!([{"type": "text", "text": " pulls."}])
    );
    assert_eq!(built(&events), said(&whole));
}

#[test]
fn an_answer_cut_short_says_what_stopped_it() {
    let request = read_ok(&with("max_tokens", json!(9)));
    for (finish, reason) in [
        ("length", "max_tokens"),
        ("content_filter", "refusal"),
        ("stop", "end_turn"),
    ] {
        let chunks = [
            json!({"choices": [{"delta": {"content": "a"}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": finish}]}),
        ];
        let (events, whole) = answered(Wire::Chat, &request, &chunks);
        assert_eq!(whole["stop_reason"], reason);
        assert_eq!(built(&events), said(&whole));
    }
}

// ---- errors ----

/// Every failure has the type Anthropic's clients know its status by, and **a
/// conversation that does not fit is said in the words Claude Code shortens one
/// at**.
#[test]
fn a_failure_is_said_as_the_api_says_it() {
    let server = |status: u16, code: Option<&str>| AppError::Server {
        status,
        message: "said".into(),
        code: code.map(str::to_string),
    };
    for (failure, status, kind) in [
        (server(400, None), 400, "invalid_request_error"),
        (server(404, Some("model_not_found")), 404, "not_found_error"),
        (server(429, None), 429, "rate_limit_error"),
        (server(500, None), 500, "api_error"),
        (server(503, None), 503, "overloaded_error"),
        (AppError::NoAccount, 402, "billing_error"),
        (
            AppError::TermsAcceptanceRequired {
                message: "m".into(),
            },
            428,
            "invalid_request_error",
        ),
        (
            AppError::ModelUnavailable { model: "m".into() },
            404,
            "not_found_error",
        ),
    ] {
        let (answered, document) = error(&error_answer(&failure));
        assert_eq!(answered.as_u16(), status, "{failure:?}");
        assert_eq!(document["type"], "error");
        assert_eq!(document["error"]["type"], kind, "{failure:?}");
    }
    for failure in [
        server(400, Some("context_length_exceeded")),
        server(413, Some("request_too_large")),
        AppError::HoldExceedsDenomination {
            hold: 2,
            denomination: 1,
        },
    ] {
        let (status, document) = error(&error_answer(&failure));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(document["error"]["type"], "invalid_request_error");
        let message = document["error"]["message"].as_str().unwrap();
        assert!(message.starts_with("prompt is too long: "), "{message}");
    }
    let mut writer = Writer::new(&Reply::default(), "m");
    let failed = events(&writer.fail(&error_answer(&server(503, None))));
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["error"]["type"], "overloaded_error");
    assert_eq!(events(&writer.keep_alive()), [json!({"type": "ping"})]);
}
