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
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    body[member] = value;
    body
}

fn items(messages: Value) -> Value {
    serde_json::to_value(&read_ok(&with("messages", messages)).input).unwrap()
}

/// The member the request was noted for, where something was left out.
fn left_out(request: &ProxyRequest) -> Option<&str> {
    request.left_out.as_ref().map(|left| left.param.as_str())
}

// ---- requests ----

/// Every program's way of writing one conversation is the same items, and every
/// shorter form of it the start of them. Nothing any of them sends is refused,
/// under a strict key either.
#[test]
fn every_programs_conversation_reads_the_same() {
    let sent: Value = serde_json::from_str(include_str!("fixtures/harnesses.json")).unwrap();
    let call = json!({"type": "function_call", "call_id": "call_1", "name": "read",
        "arguments": "{\"path\":\"a.txt\"}"});
    let expected = json!([
        {"type": "message", "role": "system", "content": "You are a coding agent."},
        {"type": "message", "role": "user", "content": "read a.txt"},
        {"type": "reasoning", "content": "I will read it.\n"},
        {"type": "message", "role": "assistant", "content": "Reading.", "phase": "commentary"},
        call,
        {"type": "function_call_output", "call_id": "call_1", "output": "hello"},
        {"type": "reasoning", "content": "It says hello.\n"},
        {"type": "message", "role": "assistant", "content": "It says hello.", "phase": "final_answer"},
        {"type": "message", "role": "user", "content": "and b.txt?"},
    ]);
    let programs = sent["programs"].as_object().unwrap();
    assert_eq!(programs.len(), 4);
    for (program, body) in programs {
        let request = read_ok(body);
        assert_eq!(
            serde_json::to_value(&request.input).unwrap(),
            expected,
            "{program}"
        );
        assert_eq!(request.left_out, None, "{program}");
        assert_eq!(request.max_output_tokens, Some(16_384), "{program}");
        assert!(request.stream, "{program}");
        assert!(request.tools[0].as_value().get("strict").is_none());
        let names_a_cache = request.prompt_cache_key.is_some();
        assert_eq!(names_a_cache, !program.starts_with("goose"), "{program}");
        for n in 1..body["messages"].as_array().unwrap().len() {
            let mut shorter = body.clone();
            shorter["messages"].as_array_mut().unwrap().truncate(n);
            let shorter = read_ok(&shorter).input;
            assert_eq!(request.input[..shorter.len()], shorter, "{program} {n}");
        }
        let body = request.body(Wire::Items, "m", 64, true);
        super::super::contract::check_items(&body, 0, None)
            .unwrap_or_else(|refusal| panic!("{program}: {refusal}"));
    }
}

#[test]
fn a_message_is_what_it_says_and_nothing_empty() {
    let call = json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}});
    for empty in [json!(null), json!(""), json!([])] {
        let read = items(json!([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": empty, "reasoning_content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c", "content": null},
        ]));
        assert_eq!(read.as_array().unwrap().len(), 3, "{read}");
        assert_eq!(read[1]["type"], "function_call");
        assert_eq!(read[2]["output"], "");
    }
    // The opening system messages are one, and a later one stays.
    let read = items(json!([
        {"role": "system", "content": "a"},
        {"role": "developer", "content": [{"type": "text", "text": "b"}]},
        {"role": "user", "content": [{"type": "text", "text": "c", "cache_control": {"type": "ephemeral"}}]},
        {"role": "system", "content": "d"},
        {"role": "assistant", "content": [{"type": "text", "text": "e"}, {"type": "text", "text": "f"}],
            "reasoning": "r"},
    ]));
    let said: Vec<&Value> = read
        .as_array()
        .unwrap()
        .iter()
        .map(|i| &i["content"])
        .collect();
    assert_eq!(
        said[1..],
        [&json!("c"), &json!("d"), &json!("r"), &json!("ef")]
    );
    assert_eq!(said[0][0]["text"], "a");
    assert_eq!(said[0][1]["text"], "\n\nb");
}

/// The note is the same one every API gives a model, and a strict key refuses it.
#[test]
fn an_image_or_a_file_is_a_note_in_its_place() {
    for (part, what) in [
        (
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
            Unseen::Image,
        ),
        (
            json!({"type": "file", "file": {"file_data": "AAAA"}}),
            Unseen::File,
        ),
        (
            json!({"type": "input_audio", "input_audio": {"data": "AAAA"}}),
            Unseen::File,
        ),
    ] {
        let request = read_ok(&with(
            "messages",
            json!([{"role": "user", "content": [{"type": "text", "text": "see"}, part]}]),
        ));
        assert_eq!(left_out(&request), Some("messages[0].content[1]"));
        let item = serde_json::to_value(&request.input[0]).unwrap();
        assert_eq!(item["content"][1]["text"], what.note());
        assert!(!item.to_string().contains("AAAA"));
    }
}

#[test]
fn an_effort_is_read_from_every_place_it_is_said_in() {
    let effort = |members: Value| {
        let mut body = with("model", json!("m"));
        for (name, value) in members.as_object().unwrap() {
            body[name] = value.clone();
        }
        read(&body).map(|request| {
            assert!(request.effort_is_optional);
            request.reasoning_effort
        })
    };
    let switch = |on: bool| json!({"enable_thinking": on});
    for (members, expected) in [
        (json!({}), None),
        (json!({"reasoning_effort": "low"}), Some("low")),
        (
            json!({"reasoning_effort": "low", "enable_thinking": true}),
            Some("low"),
        ),
        (json!({"enable_thinking": true}), Some("high")),
        (json!({"enable_thinking": false}), Some("none")),
        (json!({"chat_template_kwargs": switch(false)}), Some("none")),
        (
            json!({"chat_template_kwargs": switch(true), "enable_thinking": true}),
            Some("high"),
        ),
    ] {
        let read = effort(members.clone()).unwrap();
        assert_eq!(read, expected.map(Value::from), "{members}");
    }
    for members in [
        json!({"reasoning_effort": "none", "enable_thinking": true}),
        json!({"reasoning_effort": "low", "enable_thinking": false}),
        json!({"chat_template_kwargs": switch(false), "enable_thinking": true}),
        json!({"reasoning_effort": 3}),
    ] {
        assert_eq!(effort(members).unwrap_err().kind, RefusalKind::Invalid);
    }
}

#[test]
fn a_tool_is_chosen_by_name() {
    let choice = json!({"type": "function", "function": {"name": "f"}});
    let request = read_ok(&with("tool_choice", choice));
    assert_eq!(
        request.tool_choice,
        Some(json!({"type": "function", "name": "f"}))
    );
}

#[test]
fn a_cap_is_read_by_either_name() {
    let cap = |new: Value, old: Value| {
        let mut body = with("max_completion_tokens", new);
        body["max_tokens"] = old;
        read(&body).map(|request| request.max_output_tokens)
    };
    assert_eq!(cap(json!(5), json!(9)).unwrap(), Some(5));
    assert_eq!(cap(json!(null), json!(9)).unwrap(), Some(9));
    assert_eq!(cap(json!(null), json!(null)).unwrap(), None);
    for wrong in [json!(0), json!(-1), json!("9"), json!(1.5)] {
        assert_eq!(cap(json!(5), wrong).unwrap_err().param, "max_tokens");
    }
}

#[test]
fn what_would_change_the_answer_is_refused_under_any_key() {
    for (member, value) in [
        ("n", json!(2)),
        ("response_format", json!({"type": "json_object"})),
        ("presence_penalty", json!(0.5)),
        ("logprobs", json!(true)),
        ("logit_bias", json!({"1": 1})),
        ("modalities", json!(["text", "audio"])),
        ("reasoning", json!({"effort": "low"})),
        ("thinking", json!({"type": "enabled"})),
        ("functions", json!([{"name": "f"}])),
        ("function_call", json!({"name": "f"})),
        ("input", json!("hi")),
        ("max_output_tokens", json!(5)),
        ("add_generation_prompt", json!(false)),
        ("tool_choice", json!({"type": "allowed_tools"})),
    ] {
        let refusal = read(&with(member, value.clone())).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (member, RefusalKind::Unsupported),
            "{value}"
        );
    }
    let tool = json!({"type": "function", "function": {"name": "f"}});
    let mut body = with("tools", json!([tool]));
    body["parallel_tool_calls"] = json!(false);
    assert_eq!(read(&body).unwrap_err().param, "parallel_tool_calls");
    // The values that change nothing are taken.
    for (member, value) in [
        ("n", json!(1)),
        ("response_format", json!({"type": "text"})),
        ("presence_penalty", json!(0)),
        ("logprobs", json!(false)),
        ("store", json!(false)),
        ("function_call", json!("auto")),
        ("function_call", json!("none")),
        ("add_generation_prompt", json!(true)),
        ("parallel_tool_calls", json!(false)),
        ("service_tier", json!("auto")),
    ] {
        assert_eq!(left_out(&read_ok(&with(member, value))), None, "{member}");
    }
}

/// **`function_call` is never taken and then not done**: it is the choice of
/// tool where `tool_choice` is not sent, and refused where the two disagree.
#[test]
fn the_older_choice_of_tool_counts_where_the_newer_is_not_sent() {
    let choice = |older: Value, newer: Value| {
        let mut body = with(
            "tools",
            json!([{"type": "function", "function": {"name": "f"}}]),
        );
        body["function_call"] = older;
        body["tool_choice"] = newer;
        read(&body).map(|request| {
            assert_eq!(left_out(&request), None);
            let sent = request.body(Wire::Items, "m", 64, true);
            (request.tool_choice.clone(), sent["tool_choice"].clone())
        })
    };
    for (older, newer, sent) in [
        (json!("none"), json!(null), json!("none")),
        (json!("none"), json!("none"), json!("none")),
        (json!("auto"), json!(null), json!("auto")),
        (json!(null), json!("none"), json!("none")),
    ] {
        assert_eq!(choice(older, newer).unwrap(), (Some(sent.clone()), sent));
    }
    let named = json!({"type": "function", "function": {"name": "f"}});
    for (older, newer) in [
        (json!("none"), json!("auto")),
        (json!("auto"), json!("none")),
        (json!("auto"), named),
        (json!({"name": "f"}), json!("none")),
        (json!({"name": "f"}), json!(null)),
        (json!("f"), json!(null)),
    ] {
        let refusal = choice(older, newer).unwrap_err();
        assert_eq!(refusal.param, "function_call");
    }
    // Nothing is called in parallel where nothing is called.
    let mut body = with(
        "tools",
        json!([{"type": "function", "function": {"name": "f"}}]),
    );
    body["function_call"] = "none".into();
    body["parallel_tool_calls"] = false.into();
    read_ok(&body);
}

/// A text and the calls of the message after it stay two messages, as sent:
/// the prompt formats join a text to calls by its phase.
#[test]
fn a_text_is_not_joined_to_the_next_messages_calls() {
    let call = json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}});
    let asked = |turn: Value| {
        let mut messages = vec![json!({"role": "user", "content": "q"})];
        messages.extend(turn.as_array().unwrap().clone());
        messages.push(json!({"role": "tool", "tool_call_id": "c", "content": "r"}));
        let input = read_ok(&with("messages", json!(messages))).input;
        let phase = serde_json::to_value(&input[1]).unwrap()["phase"].clone();
        let roles: Vec<String> =
            crate::turn_items::chat_messages(&input, &std::collections::BTreeMap::new())
                .iter()
                .map(|message| message["role"].as_str().unwrap().into())
                .collect();
        (phase, roles)
    };
    let (phase, roles) = asked(json!([
        {"role": "assistant", "content": "Done."},
        {"role": "assistant", "content": null, "tool_calls": [call]},
    ]));
    assert_eq!(phase, "final_answer");
    assert_eq!(roles, ["user", "assistant", "assistant", "tool"]);
    let (phase, roles) = asked(json!([
        {"role": "assistant", "content": "Looking.", "tool_calls": [call]},
    ]));
    assert_eq!(phase, "commentary");
    assert_eq!(roles, ["user", "assistant", "tool"]);
}

#[test]
fn a_member_of_the_wrong_type_is_refused_by_its_path() {
    for (message, param) in [
        (json!("hi"), "messages[0]"),
        (
            json!({"role": "function", "content": "x"}),
            "messages[0].role",
        ),
        (json!({"role": "user"}), "messages[0].content"),
        (
            json!({"role": "user", "content": [{"type": "text"}]}),
            "messages[0].content[0].text",
        ),
        (
            json!({"role": "tool", "content": "x"}),
            "messages[0].tool_call_id",
        ),
        (
            json!({"role": "assistant", "reasoning_content": 3}),
            "messages[0].reasoning_content",
        ),
        (
            json!({"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": {}}}]}),
            "messages[0].tool_calls[0].function.arguments",
        ),
    ] {
        let refusal = read(&with("messages", json!([message]))).unwrap_err();
        assert_eq!(
            (refusal.param.as_str(), refusal.kind),
            (param, RefusalKind::Invalid)
        );
    }
    for (member, value) in [
        ("messages", json!(null)),
        ("model", json!(3)),
        ("stream", json!("yes")),
        ("temperature", json!("hot")),
        ("tools", json!({})),
        ("stream_options.include_usage", json!({"include_usage": 1})),
    ] {
        let name = member.split('.').next().unwrap();
        assert_eq!(read(&with(name, value)).unwrap_err().param, member);
    }
}

#[test]
fn what_an_answer_can_do_without_is_left_out_and_noted() {
    let call = json!({"id": "c", "type": "function", "extra_content": {"a": 1},
        "function": {"name": "f", "arguments": "{}"}});
    for (member, value, param) in [
        ("user", json!("someone"), "user"),
        ("store", json!(true), "store"),
        ("service_tier", json!("priority"), "service_tier"),
        (
            "prompt_cache_retention",
            json!("24h"),
            "prompt_cache_retention",
        ),
        (
            "chat_template_kwargs",
            json!({"a": 1}),
            "chat_template_kwargs.a",
        ),
        (
            "tools",
            json!([{"type": "custom", "custom": {"name": "c"}}]),
            "tools[0]",
        ),
        (
            "messages",
            json!([{"role": "assistant", "content": "a", "reasoning_details": [{"type": "x"}]}]),
            "messages[0].reasoning_details",
        ),
        (
            "messages",
            json!([{"role": "assistant", "tool_calls": [call]}]),
            "messages[0].tool_calls[0].extra_content",
        ),
    ] {
        assert_eq!(left_out(&read_ok(&with(member, value))), Some(param));
    }
}

// ---- answers ----

/// A whole stream of `chunks`, by the writer of `request`'s answer, and the
/// same answer as one completion.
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
    let text = String::from_utf8(out).unwrap();
    let text = text
        .strip_suffix("data: [DONE]\n\n")
        .expect("it says it is whole");
    let events = text
        .split_terminator("\n\n")
        .map(|event| serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    (events, request.reply.writer("m@b").whole(&answer))
}

/// The message and finish reason a client builds of a stream's chunks.
fn built(chunks: &[Value]) -> (Value, Value) {
    let (mut message, mut finish) = (json!({}), Value::Null);
    let add = |to: &mut Value, more: &Value| {
        *to = format!(
            "{}{}",
            to.as_str().unwrap_or_default(),
            more.as_str().unwrap()
        )
        .into();
    };
    for chunk in chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["id"], chunks[0]["id"]);
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        assert_eq!(finish, Value::Null, "nothing after the reason");
        finish = choice["finish_reason"].clone();
        for (name, value) in choice["delta"].as_object().unwrap() {
            if name != "tool_calls" {
                add(&mut message[name], value);
                continue;
            }
            let call = &value[0];
            let index = call["index"].as_u64().unwrap() as usize;
            if message.get("tool_calls").is_none() {
                message["tool_calls"] = json!([]);
            }
            let calls = message["tool_calls"].as_array_mut().unwrap();
            if index == calls.len() {
                let mut call = call.clone();
                call.as_object_mut().unwrap().remove("index");
                calls.push(call);
            } else {
                assert!(call.get("id").is_none());
                add(
                    &mut calls[index]["function"]["arguments"],
                    &call["function"]["arguments"],
                );
            }
        }
    }
    (message, finish)
}

fn item(index: usize, started: Value, deltas: &[&str]) -> Vec<Value> {
    let mut events = vec![json!({"type": "item.started", "index": index, "item": started})];
    events.extend(
        deltas
            .iter()
            .map(|d| json!({"type": "item.delta", "index": index, "delta": d})),
    );
    events.push(json!({"type": "item.done", "index": index}));
    events
}

fn turn(items: Vec<Vec<Value>>) -> Vec<Value> {
    let mut events = vec![
        json!({"type": "response.created", "id": "r", "model": "m", "input_tokens": 50, "cached_tokens": 0}),
    ];
    events.extend(items.concat());
    events.push(
        json!({"type": "response.done", "status": "completed", "usage":
        {"input_tokens": 50, "cached_tokens": 20, "output_tokens": 12, "reasoning_tokens": 3}}),
    );
    events
}

fn called(id: &str) -> Value {
    json!({"type": "function_call", "call_id": id, "name": "f"})
}

#[test]
fn a_stream_adds_up_to_its_answer() {
    let usage = json!({
        "prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62,
        "prompt_tokens_details": {"cached_tokens": 20},
        "completion_tokens_details": {"reasoning_tokens": 3},
    });
    for counts in [false, true] {
        let request = read_ok(&with("stream_options", json!({"include_usage": counts})));
        let chunks = turn(vec![
            item(0, json!({"type": "reasoning"}), &["Hm", ".\n"]),
            item(1, json!({"type": "message"}), &["Look", "ing."]),
            item(2, called("c1"), &["{\"a\":  ", "1.0}"]),
            item(3, called("c2"), &["{}"]),
        ]);
        let (events, whole) = answered(Wire::Items, &request, &chunks);
        let message = json!({
            "role": "assistant", "content": "Looking.", "reasoning_content": "Hm.\n",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":  1.0}"}},
                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ],
        });
        assert_eq!(whole["object"], "chat.completion");
        assert_eq!(
            whole["choices"],
            json!([{"index": 0, "message": message, "finish_reason": "tool_calls"}])
        );
        assert_eq!(whole["usage"], usage);
        assert_eq!(built(&events), (message, json!("tool_calls")));
        let counted: Vec<&Value> = events.iter().filter_map(|e| e.get("usage")).collect();
        assert_eq!(counted, if counts { vec![&usage] } else { vec![] });
        if counts {
            assert_eq!(events.last().unwrap()["choices"], json!([]));
        }
    }
}

/// An answer in the one order the API has is read back as the items it was. One
/// in another order is joined by kind, and read back as what that says.
#[test]
fn an_answer_sent_back_is_what_the_api_can_say_of_it() {
    let back = |chunks: &[Value]| {
        let request = read_ok(&with("stream", json!(true)));
        let mut reader = super::super::answer::AnswerReader::new(Wire::Items, None, "m");
        for event in chunks {
            reader.read(event, |_, _| {}).unwrap();
        }
        let answer = reader.finish().unwrap();
        let whole = request.reply.writer("m@b").whole(&answer);
        let message = &whole["choices"][0]["message"];
        let read = items(json!([{"role": "user", "content": "q"}, message]));
        (
            read.as_array().unwrap()[1..].to_vec(),
            crate::turn_items::values(&answer.answer.items),
        )
    };
    let mut said = item(1, json!({"type": "message"}), &["Looking."]);
    said[2]["phase"] = "commentary".into();
    let (read, given) = back(&turn(vec![
        item(0, json!({"type": "reasoning"}), &["Hm."]),
        said.clone(),
        item(2, called("c1"), &["{\"a\":  1.0}"]),
    ]));
    assert_eq!(read, given);

    let (read, given) = back(&turn(vec![
        item(0, json!({"type": "reasoning"}), &["One."]),
        said,
        item(2, json!({"type": "reasoning"}), &["Two."]),
        item(3, called("c1"), &["{}"]),
    ]));
    assert_eq!(given.len(), 4);
    let texts: Vec<&Value> = read.iter().map(|i| &i["content"]).collect();
    assert_eq!(
        texts,
        [&json!("One.Two."), &json!("Looking."), &Value::Null]
    );
}

/// A last message is gone on with where the request says so, and only what is
/// new is given.
#[test]
fn a_continued_answer_is_gone_on_with() {
    let begun = |message: Value, field: Value| {
        let mut body = with(
            "messages",
            json!([{"role": "user", "content": "q"}, message]),
        );
        body["continue_final_message"] = field;
        read(&body)
    };
    let text = json!({"role": "assistant", "content": "The moon"});
    let reasoning = json!({"role": "assistant", "reasoning_content": "The moon"});
    for (message, field, kind, member) in [
        (&text, json!(true), "message", "content"),
        (&text, json!("content"), "message", "content"),
        (&reasoning, json!(true), "reasoning", "reasoning_content"),
        (
            &reasoning,
            json!("reasoning_content"),
            "reasoning",
            "reasoning_content",
        ),
    ] {
        let request = begun(message.clone(), field).unwrap();
        assert!(request.begun().is_some());
        let chunks = turn(vec![item(0, json!({"type": kind}), &[" pulls."])]);
        let (events, whole) = answered(Wire::Items, &request, &chunks);
        assert_eq!(whole["choices"][0]["message"][member], " pulls.");
        assert_eq!(built(&events).0[member], " pulls.");
    }
    for (message, field) in [
        (&text, json!("reasoning_content")),
        (&reasoning, json!("content")),
        (&json!({"role": "user", "content": "x"}), json!(true)),
    ] {
        let refusal = begun(message.clone(), field).unwrap_err();
        assert_eq!(refusal.param, "continue_final_message");
    }
    for field in [json!(false), json!(null)] {
        assert!(begun(text.clone(), field).unwrap().begun().is_none());
    }
}

#[test]
fn an_answer_cut_short_says_what_stopped_it() {
    for finish in ["length", "content_filter", "stop"] {
        let chunks = [
            json!({"choices": [{"delta": {"content": "a"}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": finish}]}),
        ];
        let (events, whole) = answered(Wire::Chat, &read_ok(&with("n", json!(1))), &chunks);
        assert_eq!(whole["choices"][0]["finish_reason"], finish);
        assert_eq!(built(&events).1, finish);
    }
}

/// The document is OpenAI's, and **a conversation that does not fit says so in
/// the message too**, where pi and OpenClaw look.
#[test]
fn a_failure_is_said_as_the_api_says_it() {
    let overflow = AppError::Server {
        status: 400,
        message: "said".into(),
        code: Some("context_length_exceeded".into()),
    };
    let overflow = error_answer(&overflow);
    let (status, document) = api::Api::Chat.error(&overflow);
    assert_eq!(status, 400);
    assert_eq!(document["error"]["code"], "context_length_exceeded");
    let message = document["error"]["message"].as_str().unwrap();
    assert!(message.starts_with("prompt is too long: "), "{message}");
    let failed = Writer::new(&Reply::default(), "m").fail(&overflow);
    let failed = String::from_utf8(failed).unwrap();
    assert!(failed.starts_with("data: {\"error\":"), "{failed}");
    assert!(!failed.contains("[DONE]"));
    let other = error_answer(&AppError::NoAccount);
    assert_eq!(
        api::Api::Chat.error(&other),
        api::Api::Responses.error(&other)
    );
}
