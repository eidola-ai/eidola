use super::super::contract::RefusalKind;
use super::super::reading::SEALED;
use super::*;
use crate::turn_items::Wire;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;

fn read_ok(body: &Value) -> ProxyRequest {
    read(body).unwrap_or_else(|refusal| panic!("{body}: {refusal}"))
}

fn with(member: &str, value: Value) -> Value {
    let mut body = json!({"model": "m", "input": "hi"});
    body[member] = value;
    body
}

fn input(items: Value) -> Value {
    json!({"model": "m", "input": items})
}

fn reply(request: &ProxyRequest) -> &Reply {
    match &request.reply {
        api::Reply::Responses(reply) => reply,
        other => panic!("{other:?}"),
    }
}

fn items(request: &ProxyRequest) -> Value {
    serde_json::to_value(&request.input).unwrap()
}

/// The member the request was noted for, where something was left out.
fn left_out(request: &ProxyRequest) -> Option<&str> {
    request.left_out.as_ref().map(|left| left.param.as_str())
}

// ---- requests ----

#[test]
fn a_member_no_route_honors_is_refused_unless_it_changes_nothing() {
    for (member, neutral, honored) in [
        ("store", json!(false), json!(true)),
        ("background", json!(false), json!(true)),
        ("previous_response_id", Value::Null, json!("resp_1")),
        ("conversation", Value::Null, json!({"id": "c"})),
        ("truncation", json!("disabled"), json!("auto")),
        ("max_tool_calls", Value::Null, json!(3)),
        ("top_logprobs", json!(0), json!(5)),
        ("presence_penalty", json!(0.0), json!(0.5)),
        (
            "text",
            json!({"format": {"type": "text"}, "verbosity": "medium"}),
            Value::Null,
        ),
        // The other API's names for what this one has.
        ("messages", Value::Null, json!([])),
        ("max_tokens", Value::Null, json!(5)),
        ("max_completion_tokens", Value::Null, json!(5)),
        ("reasoning_effort", Value::Null, json!("low")),
        ("enable_thinking", Value::Null, json!(false)),
        (
            "response_format",
            Value::Null,
            json!({"type": "json_object"}),
        ),
        ("n", json!(1), json!(2)),
        ("functions", json!([]), json!([{"name": "f"}])),
    ] {
        assert_eq!(left_out(&read_ok(&with(member, neutral))), None, "{member}");
        if honored.is_null() {
            continue;
        }
        let refusal = read(&with(member, honored)).unwrap_err();
        assert_eq!(refusal.param, member);
        assert_eq!(refusal.kind, RefusalKind::Unsupported, "{member}");
    }
    for (settings, param) in [
        (json!({"format": {"type": "json_schema"}}), "text.format"),
        (json!({"verbosity": "low"}), "text.verbosity"),
    ] {
        assert_eq!(read(&with("text", settings)).unwrap_err().param, param);
    }
    let one_call = |choice: &str| {
        json!({"model": "m", "input": "hi", "parallel_tool_calls": false, "tool_choice": choice,
            "tools": [{"type": "function", "name": "f"}]})
    };
    assert_eq!(
        read(&one_call("auto")).unwrap_err().param,
        "parallel_tool_calls"
    );
    read_ok(&one_call("none"));
    read_ok(&with("parallel_tool_calls", json!(false)));
}

#[test]
fn members_of_the_wrong_type_are_refused() {
    for (member, value) in [
        ("model", json!(1)),
        ("input", json!({})),
        ("instructions", json!(["a"])),
        ("tools", json!({})),
        ("tools", json!(["f"])),
        ("tool_choice", json!(1)),
        ("stream", json!("yes")),
        ("include", json!("all")),
        ("reasoning", json!("low")),
        ("reasoning", json!({"effort": 3})),
        ("text", json!("x")),
        ("max_output_tokens", json!(0)),
        ("max_output_tokens", json!(1.5)),
        ("temperature", json!("hot")),
        ("top_k", json!(4.5)),
        ("seed", json!("7")),
        ("stop", json!([1])),
        ("prompt_cache_key", json!(7)),
        ("parallel_tool_calls", json!("no")),
    ] {
        let refusal = read(&with(member, value.clone())).unwrap_err();
        assert!(
            refusal.param.starts_with(member),
            "{member}: {value}: {refusal}"
        );
        assert_eq!(refusal.kind, RefusalKind::Invalid, "{member}: {value}");
    }
    assert_eq!(read(&json!("no object")).unwrap_err().param, "");
    assert_eq!(read(&json!({"input": "q"})).unwrap_err().param, "model");
    assert_eq!(read(&json!({"model": "m"})).unwrap_err().param, "input");
    // An integer of any size, for the route to judge.
    for seed in [json!(-1), json!(u64::MAX)] {
        assert_eq!(read_ok(&with("seed", seed.clone())).sampling["seed"], seed);
    }
}

/// What a route can answer without is left out, and named for a key that
/// refuses it.
#[test]
fn what_is_left_out_is_named() {
    let message = |extra: Value| {
        let mut item = json!({"role": "user", "content": "q"});
        item.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        input(json!([item]))
    };
    for (body, param) in [
        (with("user", json!("u")), "user"),
        (with("service_tier", json!("priority")), "service_tier"),
        (
            with("include", json!(["web_search_call.results"])),
            "include[0]",
        ),
        (with("stream_options", json!({"x": 1})), "stream_options.x"),
        (with("reasoning", json!({"x": 1})), "reasoning.x"),
        (with("tools", json!([{"type": "web_search"}])), "tools[0]"),
        (
            with(
                "tools",
                json!([{"type": "namespace", "name": "n", "tools": [{"type": "custom"}]}]),
            ),
            "tools[0].tools[0]",
        ),
        (
            with("tools", json!([{"type": "function", "name": "f", "x": 1}])),
            "tools[0].x",
        ),
        (message(json!({"x": 1})), "input[0].x"),
        (message(json!({"phase": "commentary"})), "input[0].phase"),
        (
            message(json!({"content": [{"type": "input_text", "text": "q", "x": 1}]})),
            "input[0].content[0].x",
        ),
        (
            input(
                json!([{"role": "user", "content": "q"}, {"type": "web_search_call", "id": "w"}]),
            ),
            "input[1]",
        ),
        (
            input(json!([{"type": "reasoning", "summary": [], "encrypted_content": "theirs"}])),
            "input[0].encrypted_content",
        ),
    ] {
        assert_eq!(left_out(&read_ok(&body)), Some(param), "{body}");
    }
    // What says nothing, or is only the caller's own, is passed over.
    for body in [
        with("metadata", json!({})),
        with("user", Value::Null),
        with("client_metadata", json!({"a": "b"})),
        with("service_tier", json!("auto")),
        with("reasoning", json!({"summary": "auto"})),
        message(json!({"id": "msg_1", "status": "completed", "cache_control": {"type": "e"}})),
    ] {
        assert_eq!(left_out(&read_ok(&body)), None, "{body}");
    }
    // Nothing left out is sent, by either API.
    let request = read_ok(&json!({
        "model": "m", "input": [{"role": "user", "content": "q", "marker": 1}],
        "marker": 1, "tools": [{"type": "function", "name": "f", "marker": 1}],
    }));
    for wire in [Wire::Items, Wire::Chat] {
        let body = request.body(wire, "m", 64, true).to_string();
        assert!(!body.contains("marker"), "{body}");
    }
}

/// What stands for a conversation held elsewhere, or for what is no text,
/// cannot be left out without answering another question.
#[test]
fn an_item_that_cannot_be_read_is_refused_under_any_key() {
    for (item, param) in [
        (json!({"type": "item_reference", "id": "msg_1"}), "input[0]"),
        (
            json!({"type": "compaction", "encrypted_content": "x"}),
            "input[0]",
        ),
        (
            json!({"role": "user", "content": [{"type": "input_image", "image_url": "u"}]}),
            "input[0].content[0]",
        ),
        (
            json!({"type": "function_call_output", "call_id": "c",
                "output": [{"type": "input_file", "file_id": "f"}]}),
            "input[0].output[0]",
        ),
        (json!({"role": "tool", "content": "q"}), "input[0].role"),
        (json!({"role": "user"}), "input[0].content"),
        (
            json!({"type": "function_call", "name": "f", "arguments": "{}"}),
            "input[0].call_id",
        ),
        (json!("q"), "input[0]"),
    ] {
        assert_eq!(
            read(&input(json!([item.clone()]))).unwrap_err().param,
            param,
            "{item}"
        );
    }
}

/// The system messages that open a conversation are one; a later one stays
/// where it is.
#[test]
fn opening_system_messages_are_joined() {
    let request = read_ok(&json!({"model": "m", "instructions": "one", "input": [
        {"role": "developer", "content": [
            {"type": "input_text", "text": "two"}, {"type": "input_text", "text": "three"}]},
        {"role": "system", "content": "four"},
        {"role": "user", "content": "q"},
        {"role": "developer", "content": "later"},
    ]}));
    assert_eq!(
        items(&request),
        json!([
            {"type": "message", "role": "system", "content": [
                {"type": "text", "text": "one"},
                {"type": "text", "text": "\n\ntwo"},
                {"type": "text", "text": "three"},
                {"type": "text", "text": "\n\nfour"},
            ]},
            {"type": "message", "role": "user", "content": "q"},
            {"type": "message", "role": "system", "content": "later"},
        ])
    );
    // A refusal of what was built names what the caller wrote.
    assert_eq!(request.param("input[0].content"), "instructions.content");
    assert_eq!(request.param("input[1].content"), "input[2].content");
    assert_eq!(request.param("reasoning_effort"), "reasoning.effort");
    assert_eq!(request.param("top_p"), "top_p");
    // One alone is as it came.
    let alone = read_ok(&json!({"model": "m", "instructions": "one", "input": "q"}));
    assert_eq!(items(&alone)[0]["content"], "one");
}

/// A model whose format renders no later system message is shown it as the
/// user's, and any other as it is.
#[test]
fn a_later_system_message_is_softened_where_the_format_has_none() {
    use eidola_common::prompt_rules::PromptFormat;
    let body = input(json!([
        {"role": "system", "content": "s"}, {"role": "user", "content": "q"},
        {"role": "system", "content": "later"},
    ]));
    for (format, role) in [
        (None, "user"),
        (Some(PromptFormat::Qwen38), "user"),
        (Some(PromptFormat::Qwen35), "user"),
    ] {
        let mut request = read_ok(&body);
        request.soften_later_system(format);
        assert_eq!(items(&request)[2]["role"], role, "{format:?}");
        assert_eq!(items(&request)[0]["role"], "system");
    }
}

#[test]
fn reasoning_is_read_from_what_says_it_best() {
    let sealed = seal("sealed");
    for (item, text) in [
        (
            json!({"content": [{"type": "reasoning_text", "text": " a "}, {"text": "b"}],
                "summary": [{"text": "s"}], "encrypted_content": sealed}),
            Some(" a b"),
        ),
        (
            json!({"content": null, "summary": [{"text": "s"}], "encrypted_content": sealed}),
            Some("sealed"),
        ),
        (
            json!({"summary": [{"text": "s"}, {"text": "t"}], "encrypted_content": "theirs"}),
            Some("s\n\nt"),
        ),
        (json!({"summary": []}), None),
        (json!({"summary": [], "encrypted_content": "theirs"}), None),
    ] {
        let mut item = item;
        item["type"] = "reasoning".into();
        let request = read_ok(&input(json!([item, {"role": "user", "content": "q"}])));
        let read = items(&request);
        match text {
            Some(text) => assert_eq!(read[0]["content"], text),
            None => assert_eq!(read[0]["role"], "user"),
        }
    }
}

/// The last item is continued where it says it is unfinished, and no other.
#[test]
fn an_incomplete_last_item_is_continued() {
    let said =
        json!({"type": "message", "role": "assistant", "content": "a", "status": "incomplete"});
    let last = read_ok(&input(json!([{"role": "user", "content": "q"}, said])));
    assert!(last.begun().is_some());
    let earlier = read_ok(&input(json!([said, {"role": "user", "content": "q"}])));
    assert!(earlier.begun().is_none());
    let users = json!([{"role": "user", "content": "q", "status": "incomplete"}]);
    assert!(read_ok(&input(users)).begun().is_none());
}

#[test]
fn a_namespace_s_tools_are_named_by_it_both_ways() {
    let request = read_ok(&json!({
        "model": "m",
        "input": [{"type": "function_call", "call_id": "c", "namespace": "n", "name": "f",
            "arguments": "{ }"}],
        "tools": [
            {"type": "function", "name": "f", "strict": false},
            {"type": "namespace", "name": "n", "description": "About n.", "tools": [
                {"type": "function", "name": "f", "description": "F."},
                {"type": "function", "name": "g", "description": "G."},
            ]},
        ],
        "tool_choice": {"type": "function", "namespace": "n", "name": "g"},
    }));
    let tools: Vec<&Value> = request.tools.iter().map(Tool::as_value).collect();
    assert_eq!(*tools[0], json!({"type": "function", "name": "f"}));
    assert_eq!(tools[1]["name"], "n__f");
    assert_eq!(tools[1]["description"], "`n` tools: About n.\n\nF.");
    assert_eq!(tools[2]["description"], "G.");
    assert_eq!(items(&request)[0]["name"], "n__f");
    assert_eq!(items(&request)[0]["arguments"], "{ }", "kept exactly");
    assert_eq!(
        request.tool_choice,
        Some(json!({"type": "function", "name": "n__g"}))
    );
    assert_eq!(request.param("tools[2].name"), "tools[1].tools[1].name");
    let chat = request.body(Wire::Chat, "m", 64, true);
    assert_eq!(
        chat["tool_choice"],
        json!({"type": "function", "function": {"name": "n__g"}})
    );

    let call: Item = serde_json::from_value(json!({
        "type": "function_call", "call_id": "c", "name": "n__f", "arguments": "{}",
    }))
    .unwrap();
    let writer = Writer::new(reply(&request), "m");
    let said = writer.item(&call, "fc_1", "completed");
    assert_eq!(
        (&said["namespace"], &said["name"]),
        (&json!("n"), &json!("f"))
    );

    let twice = json!([{"type": "function", "name": "n__f"},
        {"type": "namespace", "name": "n", "tools": [{"type": "function", "name": "f"}]}]);
    assert_eq!(
        read(&with("tools", twice)).unwrap_err().param,
        "tools[1].tools[0].name"
    );
}

/// A namespace and a name that say nothing are refused before they are joined,
/// and a choice is held to its members as a tool is.
#[test]
fn a_name_says_something() {
    let tool = |name: &str| json!({"type": "function", "name": name});
    let space =
        |name: &str, tool: Value| json!([{"type": "namespace", "name": name, "tools": [tool]}]);
    for (tools, param) in [
        (json!([tool("")]), "tools[0].name"),
        (space("n", tool("")), "tools[0].tools[0].name"),
        (space("", tool("f")), "tools[0]"),
    ] {
        assert_eq!(read(&with("tools", tools)).unwrap_err().param, param);
    }
    for namespace in [json!(""), json!(1)] {
        let choice = json!({"type": "function", "name": "f", "namespace": namespace});
        let refused = read(&with("tool_choice", choice)).unwrap_err();
        assert_eq!(refused.param, "tool_choice.namespace");
        let call = json!([{"type": "function_call", "call_id": "c", "name": "f",
            "arguments": "{}", "namespace": namespace}]);
        assert_eq!(read(&input(call)).unwrap_err().param, "input[0].namespace");
    }
    for (name, namespace) in [
        (json!(""), json!(null)),
        (json!(""), json!("n")),
        (json!(1), json!(null)),
    ] {
        let call = json!([{"type": "function_call", "call_id": "c", "name": name,
            "arguments": "{}", "namespace": namespace}]);
        assert_eq!(read(&input(call)).unwrap_err().param, "input[0].name");
    }
    let choice = json!({"type": "function", "name": "f", "namespace": null, "extra": true});
    let mut request = with("tool_choice", choice);
    request["tools"] = json!([tool("f")]);
    assert_eq!(left_out(&read_ok(&request)), Some("tool_choice.extra"));
    assert_eq!(
        read_ok(&request).tool_choice,
        Some(json!({"type": "function", "name": "f"}))
    );
}

/// Requests recorded from the tools themselves, shortened: what each says is
/// read whole, and what is left out is what it can do without.
#[test]
fn recorded_requests_are_read() {
    let codex: Value = serde_json::from_str(include_str!("fixtures/codex-0.180.0.json")).unwrap();
    let request = read_ok(&codex);
    assert!(request.stream && reply(&request).seals);
    assert!(request.prompt_cache_key.is_some());
    let read = items(&request);
    let kinds: Vec<&str> = read
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["role"].as_str().or(item["type"].as_str()).unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "system",
            "user",
            "user",
            "reasoning",
            "assistant",
            // The next held reasoning only another server could read.
            "function_call",
            "function_call_output",
            "reasoning",
            "assistant",
            "user",
            "reasoning",
            "assistant",
            "function_call",
            "function_call_output",
        ]
    );
    assert_eq!(read[3]["content"], "\n raw reasoning one  \n");
    assert_eq!(read[4]["phase"], "commentary");
    assert_eq!(read[5]["arguments"], "{\"cmd\" :  \"cat a.txt\" }");
    assert_eq!(left_out(&request), Some("input[6].encrypted_content"));
    let names: Vec<&Value> = request
        .tools
        .iter()
        .map(|t| &t.as_value()["name"])
        .collect();
    assert!(names.contains(&&json!("exec_command")) && names.contains(&&json!("goals__get_goal")));
    // Its hosted tool is all else it can do without.
    let mut own = codex.clone();
    for item in own["input"].as_array_mut().unwrap() {
        if item["type"] == "reasoning" {
            item["encrypted_content"] = seal("mine").into();
        }
    }
    let hosted = codex["tools"].as_array().unwrap().len() - 1;
    assert_eq!(left_out(&read_ok(&own)), Some(&*format!("tools[{hosted}]")));
    own["tools"].as_array_mut().unwrap().pop();
    assert_eq!(left_out(&read_ok(&own)), None, "served whole under any key");

    let opencode: Value =
        serde_json::from_str(include_str!("fixtures/opencode-2.5.1.json")).unwrap();
    let request = read_ok(&opencode);
    let read = items(&request);
    assert_eq!(read[0]["role"], "system");
    assert_eq!(
        read[2]["content"], "\n raw reasoning one  \n",
        "from its summary"
    );
    assert_eq!(read[3]["phase"], "commentary");
    assert_eq!(request.max_output_tokens, Some(65536));

    // Each is a request an Eidola route takes.
    for request in [read_ok(&codex), request] {
        let body = request.body(Wire::Items, "m", 64, true);
        super::super::contract::check_items(&body, 0, None)
            .unwrap_or_else(|refusal| panic!("{refusal}"));
    }
}

// ---- answers ----

/// A stream's events, each named on both of its lines and counted from 0.
fn events(bytes: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(bytes).unwrap();
    text.split_terminator("\n\n")
        .enumerate()
        .map(|(i, event)| {
            let (name, data) = event.split_once('\n').unwrap();
            let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(name, format!("event: {}", data["type"].as_str().unwrap()));
            assert_eq!(data["sequence_number"], i);
            data
        })
        .collect()
}

/// A whole stream of `chunks`, by the writer of `request`'s answer, and the
/// same answer as one object.
fn answered(request: &ProxyRequest, chunks: &[Value]) -> (Vec<Value>, Value) {
    answered_by(Wire::Chat, request, chunks)
}

fn answered_by(wire: Wire, request: &ProxyRequest, chunks: &[Value]) -> (Vec<Value>, Value) {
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

fn delta(delta: Value) -> Value {
    json!({"choices": [{"delta": delta}]})
}

/// What a client that reads only the events ends up with is the answer, and
/// the last event holds it whole.
#[test]
fn a_stream_adds_up_to_its_answer() {
    let request = read_ok(&json!({
        "model": "m", "input": "q", "include": ["reasoning.encrypted_content"],
        "temperature": 0.5, "max_output_tokens": 99,
        "tools": [{"type": "namespace", "name": "n", "tools": [{"type": "function", "name": "f"}]}],
    }));
    let chunks = [
        delta(json!({"reasoning_content": "th"})),
        delta(json!({"reasoning_content": "ink"})),
        // The item it opens and its first text, in one chunk.
        delta(json!({"content": "hi "})),
        delta(json!({"content": "there"})),
        delta(json!({"tool_calls": [{"index": 0, "id": "c1", "function":
            {"name": "n__f", "arguments": "{\"a\": 1}"}}]})),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}}),
    ];
    let (events, whole) = answered(&request, &chunks);
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| {
            event["type"]
                .as_str()
                .unwrap()
                .strip_prefix("response.")
                .unwrap()
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "created",
            "in_progress",
            "output_item.added",
            "content_part.added",
            "reasoning_text.delta",
            "reasoning_text.delta",
            "reasoning_text.done",
            "content_part.done",
            "output_item.done",
            "output_item.added",
            "content_part.added",
            "output_text.delta",
            "output_text.delta",
            "output_text.done",
            "content_part.done",
            "output_item.done",
            "output_item.added",
            "function_call_arguments.delta",
            "function_call_arguments.done",
            "output_item.done",
            "completed",
        ]
    );
    // An item opens with nothing of what its deltas are about to say.
    for added in events
        .iter()
        .filter(|e| e["type"] == "response.content_part.added")
    {
        assert_eq!(added["part"]["text"], "");
    }
    assert_eq!(events[2]["item"]["content"], json!([]));
    assert_eq!(events[16]["item"]["arguments"], "");

    let response = &events.last().unwrap()["response"];
    let done: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "response.output_item.done")
        .map(|event| &event["item"])
        .collect();
    let output = response["output"].as_array().unwrap();
    assert_eq!(done, output.iter().collect::<Vec<_>>());
    assert_eq!(output[0]["content"][0]["text"], "think");
    assert_eq!(
        unseal(output[0]["encrypted_content"].as_str().unwrap()).as_deref(),
        Some("think")
    );
    assert_eq!(output[1]["content"][0]["text"], "hi there");
    assert_eq!(
        (&output[2]["namespace"], &output[2]["name"]),
        (&json!("n"), &json!("f"))
    );
    assert_eq!(output[2]["arguments"], "{\"a\": 1}");
    for (event, item) in [(4, 0), (11, 1), (17, 2)] {
        assert_eq!(events[event]["item_id"], output[item]["id"]);
        assert_eq!(events[event]["output_index"], item);
    }
    assert_eq!(response["status"], "completed");
    assert_eq!(response["usage"]["total_tokens"], 7);
    assert_eq!(response["temperature"], 0.5);
    assert_eq!(response["max_output_tokens"], 99);
    assert_eq!(
        (&response["model"], &response["store"]),
        (&json!("m@b"), &json!(false))
    );
    assert_eq!(whole["output"].as_array().unwrap().len(), 3);
    assert_eq!(whole["output"][1]["content"], output[1]["content"]);

    // What came back reads as what was said.
    let mut back = vec![json!({"role": "user", "content": "q"})];
    back.extend(output.iter().cloned());
    back.push(json!({"type": "function_call_output", "call_id": "c1", "output": "r"}));
    let again = read_ok(&input(json!(back)));
    assert_eq!(left_out(&again), None);
    assert_eq!(items(&again)[3]["name"], "n__f");
}

/// An answer a length ended says so of itself and of its last item, which a
/// caller may then send back to go on with.
#[test]
fn a_cut_answer_can_be_sent_back_to_go_on_with() {
    let request = read_ok(&with("stream", json!(true)));
    let cut = json!({"choices": [{"delta": {}, "finish_reason": "length"}]});
    let chunks = [
        delta(json!({"reasoning_content": "think"})),
        delta(json!({"content": "one "})),
        cut,
    ];
    let (events, whole) = answered(&request, &chunks);
    for response in [&events.last().unwrap()["response"], &whole] {
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(response["output"][0]["status"], "completed");
        assert_eq!(response["output"][1]["status"], "incomplete");
        assert_eq!(response["usage"], Value::Null, "none was given");
        assert!(
            response["output"][0].get("encrypted_content").is_none(),
            "not asked for"
        );
    }
    assert_eq!(events.last().unwrap()["type"], "response.incomplete");
    let done = &events[events.len() - 2]["item"];
    assert_eq!(done["status"], "incomplete");

    let mut back = vec![json!({"role": "user", "content": "q"})];
    back.extend(whole["output"].as_array().unwrap().iter().cloned());
    let again = read_ok(&input(json!(back)));
    assert!(again.begun().is_some());
    let more = [
        delta(json!({"content": "two"})),
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
    ];
    let (events, whole) = answered(&again, &more);
    assert_eq!(
        events[3]["part"]["text"], "one ",
        "opens with what it goes on from"
    );
    assert_eq!(events[4]["delta"], "two");
    assert_eq!(whole["output"][0]["content"][0]["text"], "one two");
    assert_eq!(whole["status"], "completed");
}

/// **What a length left of a call is not shown to another app**, as text or as a
/// call: the response is `incomplete`, and the items before it are whole.
#[test]
fn an_unfinished_item_is_left_out_of_a_response() {
    const RAW: &str = "<tool_call>\n<function=f>";
    let request = read_ok(&with("stream", json!(true)));
    let item = |index: u32, item: Value, text: &str| {
        [
            json!({"type": "item.started", "index": index, "item": item}),
            json!({"type": "item.delta", "index": index, "delta": text}),
            json!({"type": "item.done", "index": index}),
        ]
    };
    let message = item(0, json!({"type": "message"}), "Looking.");
    let call = json!({"type": "function_call", "call_id": "c1", "name": "f"});
    let call = item(1, call, "{}");
    for before in [vec![], message.to_vec(), [message, call].concat()] {
        let count = before.len() / 3;
        let mut chunks = vec![json!({"type": "response.created", "id": "r", "model": "m",
            "input_tokens": 3, "cached_tokens": 0})];
        chunks.extend(before);
        chunks.push(json!({"type": "response.not_continuable"}));
        chunks.extend(item(count as u32, json!({"type": "unfinished"}), RAW));
        chunks.push(json!({"type": "response.done", "status": "incomplete",
            "reason": "max_output_tokens", "continuable": true,
            "usage": {"input_tokens": 3, "cached_tokens": 0, "output_tokens": 9,
                "reasoning_tokens": 0}}));
        let (events, whole) = answered_by(Wire::Items, &request, &chunks);

        assert!(!json!([events, whole]).to_string().contains("tool_call>"));
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        for response in [&last["response"], &whole] {
            assert_eq!(response["status"], "incomplete");
            assert_eq!(
                response["incomplete_details"]["reason"],
                "max_output_tokens"
            );
            let output = response["output"].as_array().unwrap();
            assert_eq!(output.len(), count);
            assert!(output.iter().all(|item| item["status"] == "completed"));
        }
        // Every item that was opened was closed, as the response has it.
        let of = |kind: &str| -> Vec<&Value> {
            let events = events.iter().filter(|event| event["type"] == kind);
            events.map(|event| &event["item"]).collect()
        };
        assert_eq!(of("response.output_item.added").len(), count);
        let output = last["response"]["output"].as_array().unwrap();
        assert_eq!(
            of("response.output_item.done"),
            output.iter().collect::<Vec<_>>()
        );
    }
}

#[test]
fn a_filtered_answer_and_a_failed_one_say_so() {
    let request = read_ok(&with("stream", json!(true)));
    let chunks =
        [json!({"choices": [{"delta": {"content": "x"}, "finish_reason": "content_filter"}]})];
    let (events, _) = answered(&request, &chunks);
    let response = &events.last().unwrap()["response"];
    assert_eq!(response["incomplete_details"]["reason"], "content_filter");

    let mut writer = request.reply.writer("m");
    let error = crate::error::AppError::Network {
        message: "gone".into(),
    };
    let failed = self::events(&writer.fail(&super::super::http::error_answer(&error)));
    assert_eq!(failed[0]["type"], "response.failed");
    assert_eq!(failed[0]["response"]["status"], "failed");
    let message = failed[0]["response"]["error"]["message"].as_str().unwrap();
    assert!(message.contains("gone"), "{message}");
}

/// The member is the text, readable by whoever holds it.
#[test]
fn encrypted_content_is_only_encoded() {
    let sealed = seal("plain é");
    let text = sealed.strip_prefix(SEALED).unwrap();
    assert_eq!(URL_SAFE_NO_PAD.decode(text).unwrap(), "plain é".as_bytes());
    assert_eq!(unseal(&sealed).as_deref(), Some("plain é"));
    assert_eq!(unseal("gAAAAA"), None);
    assert_eq!(unseal("eidola1.%%"), None);
}
