use proptest::prelude::*;
use serde_json::json;

use super::events::{Event, IncompleteReason, Refund, Replay, StartedItem, Status, Usage};
use super::*;
use crate::pricing::{Prompt, PromptTier, TokenPricing, TokenRates};
use crate::prompt_rules::{self, PromptFormat};

fn parse(body: Value) -> Result<Request, String> {
    // From text, as every reader has it, and again from a parsed value, as a
    // client holds what it builds: the two agree.
    let text = serde_json::from_str::<Request>(&body.to_string()).map_err(|e| e.to_string());
    let value = serde_json::from_value::<Request>(body);
    assert_eq!(text.is_ok(), value.is_ok(), "{text:?} {value:?}");
    text
}

fn request(input: Value) -> Value {
    json!({"model": "m", "input": input})
}

fn items(input: Value) -> Vec<Item> {
    serde_json::from_value(input).unwrap()
}

fn user(text: &str) -> Value {
    json!({"type": "message", "role": "user", "content": text})
}

fn assistant(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "content": text})
}

fn answer(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "content": text, "phase": "final_answer"})
}

fn reasoning(text: &str) -> Value {
    json!({"type": "reasoning", "content": text})
}

fn call(id: &str) -> Value {
    json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"})
}

fn unfinished(text: &str) -> Value {
    json!({"type": "unfinished", "content": text})
}

fn output(id: &str) -> Value {
    json!({"type": "function_call_output", "call_id": id, "output": "ok"})
}

fn tool() -> Value {
    json!({"type": "function", "name": "f", "description": "d", "strict": false,
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        "namespace": {"name": "n", "description": "d"}})
}

/// Each item of `input` as `name(texts)`, and each message as what it holds.
fn grouped(input: Value) -> Vec<String> {
    let items = items(input);
    chat_messages(&items)
        .iter()
        .map(|m| {
            let mut out = m.role.as_str().to_string();
            for (kind, text) in [
                ("reasoning", m.reasoning.map(str::to_string)),
                ("content", m.content.map(|c| c.texts().collect())),
                ("answers", m.call_id.map(str::to_string)),
            ] {
                out += &text.map_or(String::new(), |t| format!(" {kind}={t}"));
            }
            for call in &m.calls {
                out += &format!(" call={}", call.call_id);
            }
            out
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The type
// ---------------------------------------------------------------------------

#[test]
fn a_request_with_every_member_reads_and_writes_back() {
    let key = "A".repeat(43);
    let mut body = request(json!([
        {"type": "message", "role": "system", "content": [{"type": "text", "text": "s"}]},
        user("q"),
        {"type": "reasoning", "content": "r", "tokens": "B"},
        {"type": "message", "role": "assistant", "content": "c", "phase": "commentary", "tokens": "B"},
        {"type": "function_call", "call_id": "1", "name": "f", "arguments": "{}", "namespace": "n", "tokens": "C"},
        {"type": "function_call_output", "call_id": "1", "output": [{"type": "text", "text": "o"}]},
        {"type": "message", "role": "assistant", "content": "a", "phase": "final_answer", "status": "incomplete", "tokens": "B"},
    ]));
    for (member, value) in [
        ("tools", json!([tool()])),
        ("tool_choice", json!("none")),
        ("max_output_tokens", json!(5)),
        ("temperature", json!(0.5)),
        ("top_p", json!(0.5)),
        ("top_k", json!(3)),
        ("min_p", json!(0.25)),
        ("stop", json!(["x"])),
        ("reasoning_effort", json!("low")),
        (
            "cached_prefix",
            json!({"cached_tokens": 256, "new_tokens": 9}),
        ),
    ] {
        body[member] = value;
    }
    let mut secret = body.clone();
    secret["seed"] = json!(7);
    secret["cache_key"] = json!(key);
    secret["credentials"] = json!([{"token": "AAAA", "refund_key": "0".repeat(64)}]);

    let request = parse(secret).unwrap();
    assert_eq!(request.seed.map(Seed::get), Some(7));
    assert!(request.cache_key.is_some() && request.credentials.is_some());
    // Everything but the secrets and the seed is written back as it was read.
    assert_eq!(serde_json::to_value(&request).unwrap(), body);
    let subset = check(&request, 100).unwrap();
    assert_eq!(subset.tool_choice, ToolChoice::None);
    assert_eq!(subset.continuation, Some(ContinueField::Content));
}

#[test]
fn an_items_members_may_come_in_any_order() {
    let last = r#"{"content":"x","role":"assistant","phase":"commentary","type":"message"}"#;
    let first = r#"{"type":"message","phase":"commentary","role":"assistant","content":"x"}"#;
    let read = |text| serde_json::from_str::<Item>(text).unwrap();
    assert_eq!(read(last), read(first));
}

#[test]
fn a_member_no_level_names_is_refused_at_every_depth() {
    let good = request(
        json!([user("q"), assistant("a"), reasoning("r"), call("1"), output("1"),
        {"type": "message", "role": "user", "content": [{"type": "text", "text": "t"}]}]),
    );
    let mut good = good;
    good["tools"] = json!([tool()]);
    good["cached_prefix"] = json!({"cached_tokens": 1, "new_tokens": 1});
    parse(good.clone()).unwrap();
    for at in [
        "",
        "/input/0",
        "/input/1",
        "/input/2",
        "/input/3",
        "/input/4",
        "/input/5/content/0",
        "/tools/0",
        "/cached_prefix",
    ] {
        for value in [json!(1), Value::Null] {
            let mut body = good.clone();
            body.pointer_mut(at).unwrap()["surprise"] = value;
            assert!(parse(body).is_err(), "{at}");
        }
    }
    // The chat completion's members are none of this type's.
    for member in [
        "messages",
        "stream",
        "stream_options",
        "enable_thinking",
        "max_completion_tokens",
        "continue_final_message",
        "add_generation_prompt",
    ] {
        let mut body = good.clone();
        body[member] = Value::Null;
        assert!(parse(body).is_err(), "{member}");
    }
}

#[test]
fn an_item_takes_exactly_its_own_types_members() {
    let members = [
        ("role", json!("assistant")),
        ("content", json!("c")),
        ("phase", json!("commentary")),
        ("status", json!("incomplete")),
        ("tokens", json!("B")),
        ("call_id", json!("1")),
        ("name", json!("f")),
        ("arguments", json!("{}")),
        ("namespace", json!("n")),
        ("output", json!("o")),
    ];
    // Each type's required members, then its optional ones.
    let types: [(&str, &[&str], &[&str]); 5] = [
        (
            "message",
            &["role", "content"],
            &["phase", "status", "tokens"],
        ),
        ("reasoning", &["content"], &["status", "tokens"]),
        (
            "function_call",
            &["call_id", "name", "arguments"],
            &["namespace", "tokens"],
        ),
        ("function_call_output", &["call_id", "output"], &[]),
        ("unfinished", &["content"], &["tokens"]),
    ];
    for (kind, required, optional) in types {
        let mut whole = json!({"type": kind});
        for (name, value) in &members {
            if required.contains(name) {
                whole[*name] = value.clone();
            }
        }
        let reads = |item: &Value| serde_json::from_value::<Item>(item.clone()).is_ok();
        assert!(reads(&whole), "{whole}");
        for (name, value) in &members {
            let mut item = whole.clone();
            if required.contains(name) {
                item.as_object_mut().unwrap().remove(*name);
                assert!(!reads(&item), "{kind} without {name}");
                item[*name] = Value::Null;
                assert!(!reads(&item), "{kind} with a null {name}");
            } else {
                for value in [value.clone(), Value::Null] {
                    item[*name] = value;
                    assert_eq!(reads(&item), optional.contains(name), "{item}");
                }
            }
        }
    }
}

#[test]
fn what_is_not_an_item_is_refused() {
    for item in [
        json!({"role": "user", "content": "no type"}),
        json!({"type": "message", "role": "tool", "content": "x"}),
        json!({"type": "message", "role": "developer", "content": "x"}),
        json!({"type": "message", "role": "user", "content": 1}),
        json!({"type": "message", "role": "user", "content": {"text": "x"}}),
        json!({"type": "message", "role": "user", "content": [{"type": "image_url", "text": "x"}]}),
        json!({"type": "message", "role": "user", "content": [{"text": "x"}]}),
        json!({"type": "message", "role": "user", "content": ["x"]}),
        json!({"type": "message", "role": "assistant", "content": "x", "status": "completed"}),
        json!({"type": "message", "role": "assistant", "content": "x", "phase": "analysis"}),
        json!({"type": "message", "role": "assistant", "content": "x", "tokens": "_"}),
        json!({"type": "message", "role": "assistant", "content": "x", "tokens": ["B"]}),
        json!({"type": "reasoning", "content": [{"type": "text", "text": "x"}]}),
        json!({"type": "function_call", "call_id": "1", "name": "f", "arguments": {}}),
        json!({"type": "unfinished", "content": [{"type": "text", "text": "x"}]}),
        json!({"type": "web_search_call"}),
        json!("x"),
    ] {
        assert!(
            serde_json::from_value::<Item>(item.clone()).is_err(),
            "{item}"
        );
    }
    // A refusal names the member as the wire does.
    for (item, why) in [
        (r#"{"content":"x"}"#, "missing field `type`"),
        (r#"{"type":null,"content":"x"}"#, "missing field `type`"),
        (
            r#"{"type":"reasoning","type":"reasoning","content":"x"}"#,
            "duplicate field `type`",
        ),
        (
            r#"{"type":"reasoning","content":"a","content":"b"}"#,
            "duplicate field `content`",
        ),
        (r#"{"type":"reasoning"}"#, "missing field `content`"),
    ] {
        let error = serde_json::from_str::<Item>(item).unwrap_err().to_string();
        assert!(error.starts_with(why), "{item}: {error}");
    }
    let mut body = request(json!([user("q")]));
    body["tool_choice"] = json!("required");
    assert!(parse(body).is_err());
}

#[test]
fn check_refuses_by_member() {
    let set = |member: &str, value: Value| {
        let mut body = request(json!([user("q")]));
        body[member] = value;
        body
    };
    let input = |last: Value| request(json!([user("q"), last]));
    let with = |mut item: Value, member: &str, value: Value| {
        item[member] = value;
        item
    };
    let parts = json!([{"type": "text", "text": "x"}]);
    let cases = [
        (request(json!([])), "input"),
        (
            input(with(user("x"), "phase", json!("commentary"))),
            "input[1].phase",
        ),
        (
            input(with(user("x"), "status", json!("incomplete"))),
            "input[1].status",
        ),
        (
            input(with(user("x"), "tokens", json!("B"))),
            "input[1].tokens",
        ),
        (
            request(json!([
                with(reasoning("r"), "status", json!("incomplete")),
                user("q")
            ])),
            "input[0].status",
        ),
        (
            request(json!([
                with(assistant("r"), "status", json!("incomplete")),
                user("q")
            ])),
            "input[0].status",
        ),
        (
            input(with(
                with(assistant(""), "content", parts.clone()),
                "tokens",
                json!("B"),
            )),
            "input[1].tokens",
        ),
        (
            input(with(
                with(assistant(""), "content", parts),
                "status",
                json!("incomplete"),
            )),
            "input[1].status",
        ),
        (
            request(json!([unfinished("<"), user("q")])),
            "input[0].type",
        ),
        (
            request(json!([user("q"), unfinished("<"), unfinished("<")])),
            "input[1].type",
        ),
        (set("max_output_tokens", json!(0)), "max_output_tokens"),
        (set("stop", json!([""])), "stop"),
        (set("temperature", json!(-1)), "temperature"),
        (set("top_p", json!(0)), "top_p"),
        (set("min_p", json!(2)), "min_p"),
        (
            set(
                "tools",
                json!([{"type": "function", "name": "f", "strict": true}]),
            ),
            "tools[0].strict",
        ),
        (
            set(
                "cached_prefix",
                json!({"cached_tokens": 1, "new_tokens": 1}),
            ),
            "cached_prefix",
        ),
        (
            input(with(call("1"), "arguments", json!("[".repeat(5000)))),
            "input",
        ),
    ];
    for (body, param) in cases {
        let request = parse(body.clone()).unwrap();
        assert_eq!(check(&request, 1).unwrap_err().param, param, "{body}");
    }

    for (last, continuation) in [
        (user("x"), None),
        (assistant("x"), None),
        (unfinished("<"), None),
        (
            with(reasoning("r"), "status", json!("incomplete")),
            Some(ContinueField::ReasoningContent),
        ),
        (
            with(assistant(""), "status", json!("incomplete")),
            Some(ContinueField::Content),
        ),
    ] {
        let subset = check(&parse(input(last)).unwrap(), 1).unwrap();
        assert_eq!(subset.continuation, continuation);
        assert_eq!(subset.tool_choice, ToolChoice::Auto);
    }
}

// ---------------------------------------------------------------------------
// Token lengths
// ---------------------------------------------------------------------------

fn lengths(text: &str) -> Option<Vec<usize>> {
    TokenLengths::parse(text.to_string()).map(|t| t.iter().collect())
}

#[test]
fn token_lengths_are_written_in_one_way() {
    for (text, read) in [
        ("CDB", vec![2, 3, 1]),
        ("-", vec![62]),
        ("_A", vec![63]),
        ("_B", vec![64]),
        ("_-", vec![125]),
        ("__A", vec![126]),
        ("__CB", vec![128, 1]),
        ("____A", vec![252]),
        ("____D", vec![255]),
    ] {
        assert_eq!(lengths(text), Some(read.clone()), "{text}");
        assert_eq!(TokenLengths::from_lengths(read).unwrap().as_str(), text);
    }
    for text in [
        "", "A", "BA", "_", "B_", "B__", "B=", "B B", "B+", "B/", "é", "_AA", "____E", "____-",
        "_____A", "B____E", "____EB",
    ] {
        assert_eq!(lengths(text), None, "{text:?}");
    }
    assert_eq!(TokenLengths::from_lengths([]), None);
    assert_eq!(TokenLengths::from_lengths([1, 0]), None);
    assert_eq!(TokenLengths::from_lengths([1, 256]), None);
    assert_eq!(lengths(&"_".repeat(1 << 20)), None);
    assert_eq!(lengths(&format!("{}A", "_".repeat(1 << 20))), None);
    let shown = format!("{:?}", TokenLengths::from_lengths([5, 70]).unwrap());
    assert_eq!(shown, "TokenLengths(<2>)");
}

proptest! {
    #[test]
    fn token_lengths_round_trip(read in prop::collection::vec(
        prop_oneof![8 => 1usize..63, 2 => 63usize..=255], 1..40)) {
        let written = TokenLengths::from_lengths(read.iter().copied()).unwrap();
        prop_assert_eq!(written.count(), read.len() as u64);
        prop_assert_eq!(written.iter().collect::<Vec<_>>(), read);
        prop_assert_eq!(TokenLengths::parse(written.as_str().to_string()), Some(written));
    }

    /// Whatever is read writes back as the same text, and nothing else is read.
    #[test]
    fn token_lengths_have_one_spelling(text in "[A-C_\\-=]{0,8}") {
        let digits = text.chars().all(|c| c != '=');
        let whole = !text.is_empty() && !text.ends_with('_');
        let long = text.contains("_____") || text.contains("____-");
        let empty = text.starts_with('A')
            || text.as_bytes().windows(2).any(|w| w[0] != b'_' && w[1] == b'A');
        match lengths(&text) {
            Some(read) => {
                prop_assert!(digits && whole && !empty && !long);
                let written = TokenLengths::from_lengths(read).unwrap();
                prop_assert_eq!(written.as_str(), text);
            }
            None => prop_assert!(!digits || !whole || empty || long),
        }
    }
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

#[test]
fn a_turn_groups_into_one_message() {
    assert_eq!(
        grouped(json!([
            user("q"),
            reasoning("r"),
            assistant("t"),
            call("1"),
            call("2"),
            output("1"),
            output("2"),
            answer("a"),
            user("q2"),
        ])),
        [
            "user content=q",
            "assistant reasoning=r content=t call=1 call=2",
            "tool content=ok answers=1",
            "tool content=ok answers=2",
            "assistant content=a",
            "user content=q2",
        ]
    );
}

/// What an interrupted round, several of an assistant's own posts, and an
/// interleaved turn look like: none is refused, and nothing moves.
#[test]
fn what_does_not_fit_a_message_starts_another() {
    // Calls that were never answered, then what the assistant said next.
    assert_eq!(
        grouped(json!([call("1"), call("2"), answer("a")])),
        ["assistant call=1 call=2", "assistant content=a"]
    );
    assert_eq!(
        grouped(json!([call("1"), user("stop"), output("1")])),
        [
            "assistant call=1",
            "user content=stop",
            "tool content=ok answers=1"
        ]
    );
    assert_eq!(
        grouped(json!([answer("a"), assistant("b"), assistant("c")])),
        [
            "assistant content=a",
            "assistant content=b",
            "assistant content=c"
        ]
    );
    assert_eq!(
        grouped(json!([
            reasoning("r"),
            call("1"),
            reasoning("s"),
            call("2"),
            output("1"),
            output("2")
        ])),
        [
            "assistant reasoning=r call=1",
            "assistant reasoning=s call=2",
            "tool content=ok answers=1",
            "tool content=ok answers=2",
        ]
    );
    assert_eq!(
        grouped(json!([assistant("t"), reasoning("r"), reasoning("s")])),
        [
            "assistant content=t",
            "assistant reasoning=r",
            "assistant reasoning=s"
        ]
    );
}

#[test]
fn an_answer_ends_its_message_and_commentary_does_not() {
    assert_eq!(
        grouped(json!([answer("a"), call("1")])),
        ["assistant content=a", "assistant call=1"]
    );
    let mut commentary = assistant("t");
    commentary["phase"] = json!("commentary");
    for text in [commentary, assistant("t")] {
        assert_eq!(
            grouped(json!([text, call("1")])),
            ["assistant content=t call=1"]
        );
    }
}

fn any_text() -> impl Strategy<Value = String> {
    "[a-c]{0,3}"
}

fn any_content() -> impl Strategy<Value = Content> {
    prop_oneof![
        3 => any_text().prop_map(Content::Text),
        1 => prop::collection::vec(any_text(), 0..3).prop_map(|texts| Content::Parts(
            texts.into_iter().map(|text| Part { kind: PartKind::Text, text }).collect()
        )),
    ]
}

fn any_tokens() -> impl Strategy<Value = Option<TokenLengths>> {
    prop::option::of(
        prop::collection::vec(1usize..80, 1..12)
            .prop_map(|lengths| TokenLengths::from_lengths(lengths).unwrap()),
    )
}

fn any_unfinished() -> impl Strategy<Value = Item> {
    (any_text(), any_tokens()).prop_map(|(content, tokens)| Item::Unfinished { content, tokens })
}

/// Any item a request can hold before its last, in any order: the last may be
/// cut off, which changes no grouping, or an [`any_unfinished`].
fn any_item() -> impl Strategy<Value = Item> {
    let phase = prop::option::of(prop_oneof![
        Just(Phase::Commentary),
        Just(Phase::FinalAnswer)
    ]);
    prop_oneof![
        (
            prop_oneof![Just(Role::System), Just(Role::User)],
            any_content()
        )
            .prop_map(|(role, content)| Item::Message {
                role,
                content,
                phase: None,
                status: None,
                tokens: None
            }),
        (any_text(), phase, any_tokens()).prop_map(|(text, phase, tokens)| Item::Message {
            role: Role::Assistant,
            content: Content::Text(text),
            phase,
            status: None,
            tokens,
        }),
        (any_text(), any_tokens()).prop_map(|(content, tokens)| Item::Reasoning {
            content,
            status: None,
            tokens
        }),
        (
            any_text(),
            any_text(),
            prop::option::of(any_text()),
            any_tokens()
        )
            .prop_map(|(call_id, name, namespace, tokens)| Item::FunctionCall {
                call_id,
                name,
                arguments: "{}".into(),
                namespace,
                tokens,
            }),
        (any_text(), any_content())
            .prop_map(|(call_id, output)| Item::FunctionCallOutput { call_id, output }),
    ]
}

/// What a chat message keeps of an item.
fn stripped(item: &Item) -> Item {
    let mut item = item.clone();
    match &mut item {
        Item::Message {
            phase,
            status,
            tokens,
            ..
        } => (*phase, *status, *tokens) = (None, None, None),
        Item::Reasoning { status, tokens, .. } => (*status, *tokens) = (None, None),
        Item::FunctionCall { tokens, .. } | Item::Unfinished { tokens, .. } => *tokens = None,
        Item::FunctionCallOutput { .. } => {}
    }
    item
}

/// The items of `message`, in order.
fn flattened(message: &ChatMessage<'_>) -> Vec<Item> {
    let mut items = Vec::new();
    if let Some(call_id) = message.call_id {
        let (call_id, output) = (call_id.to_string(), message.content.unwrap().clone());
        return vec![Item::FunctionCallOutput { call_id, output }];
    }
    items.extend(message.reasoning.map(|text| Item::Reasoning {
        content: text.to_string(),
        status: None,
        tokens: None,
    }));
    items.extend(message.content.map(|content| Item::Message {
        role: match message.role {
            ChatRole::System => Role::System,
            ChatRole::User => Role::User,
            _ => Role::Assistant,
        },
        content: content.clone(),
        phase: None,
        status: None,
        tokens: None,
    }));
    items.extend(message.calls.iter().map(|call| Item::FunctionCall {
        call_id: call.call_id.to_string(),
        name: call.name.to_string(),
        arguments: call.arguments.to_string(),
        namespace: call.namespace.map(str::to_string),
        tokens: None,
    }));
    items
}

/// One chat message of an app's or a caller's history, for any order of them:
/// an assistant's may hold any of reasoning, text and calls, or nothing.
fn any_chat() -> impl Strategy<Value = (Option<ChatRole>, Option<String>, String, usize)> {
    (
        prop_oneof![
            4 => Just(None),
            1 => Just(Some(ChatRole::User)),
            1 => Just(Some(ChatRole::Tool)),
        ],
        prop::option::of(any_text()),
        any_text(),
        0usize..3,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// Every item is in exactly one message, in the order it came.
    #[test]
    fn grouping_then_flattening_returns_the_items(
        items in prop::collection::vec(any_item(), 0..12)
    ) {
        let messages = chat_messages(&items);
        let back: Vec<Item> = messages.iter().flat_map(flattened).collect();
        prop_assert_eq!(back, items.iter().map(stripped).collect::<Vec<_>>());
        let mut at = 0;
        for message in &messages {
            prop_assert_eq!(message.first_item, at);
            at += flattened(message).len();
        }
    }

    /// No list of chat messages is out of reach: written as items with the
    /// boundaries the module documents, it groups back into itself. Tool
    /// results without calls, calls without results and assistants in a row
    /// are all among them.
    #[test]
    fn every_chat_history_can_be_written_as_items(
        history in prop::collection::vec(any_chat(), 0..8)
    ) {
        let message = |role, text: &str, phase| Item::Message {
            role, content: text.to_string().into(), phase, status: None, tokens: None,
        };
        let mut items = Vec::new();
        let mut want = Vec::new();
        let mut open_calls = false;
        for (m, (role, thought, text, calls)) in history.iter().enumerate() {
            let content = Some(text.clone());
            match role {
                Some(ChatRole::Tool) => {
                    items.push(Item::FunctionCallOutput { call_id: "c".into(), output: text.clone().into() });
                    want.push((ChatRole::Tool, None, content, 0));
                    open_calls = false;
                }
                Some(_) => {
                    items.push(message(Role::User, text, None));
                    want.push((ChatRole::User, None, content, 0));
                    open_calls = false;
                }
                None => {
                    items.extend(thought.clone().map(|content| Item::Reasoning {
                        content, status: None, tokens: None,
                    }));
                    let ends = *calls == 0;
                    // An empty text is written only where it marks a boundary.
                    let written = ends || !text.is_empty() || (open_calls && thought.is_none());
                    if written {
                        items.push(message(Role::Assistant, text, ends.then_some(Phase::FinalAnswer)));
                    }
                    items.extend((0..*calls).map(|c| Item::FunctionCall {
                        call_id: format!("{m}.{c}"), name: "f".into(), arguments: "{}".into(),
                        namespace: None, tokens: None,
                    }));
                    want.push((ChatRole::Assistant, thought.clone(), written.then(|| text.clone()), *calls));
                    open_calls = !ends;
                }
            }
        }
        let got: Vec<_> = chat_messages(&items).iter().map(|m| (
            m.role,
            m.reasoning.map(str::to_string),
            m.content.map(|c| c.texts().collect::<String>()),
            m.calls.len(),
        )).collect();
        prop_assert_eq!(got, want);
    }

    /// The rules read the same conversation whether it is lent from the items
    /// or written out as a chat completion, and a refusal names a member the
    /// request has.
    #[test]
    fn the_rules_read_items_as_the_chat_they_group_into(
        items in prop::collection::vec(any_item(), 1..8),
        with_tools in any::<bool>(),
        arguments in prop_oneof![Just("{}"), Just(""), Just("[1]"), Just("{\"a\":1}")],
    ) {
        let mut items = items;
        for item in &mut items {
            if let Item::FunctionCall { arguments: a, .. } = item {
                *a = arguments.to_string();
            }
        }
        let tools = with_tools.then(|| vec![Tool::new(tool()).unwrap()]);
        let messages: Vec<Value> = chat_messages(&items).iter().map(ChatMessage::to_value).collect();
        let chat_tools = tools.as_ref().map(|t| Value::Array(t.iter().map(Tool::to_chat).collect()));
        for format in PromptFormat::ALL {
            let lent = check_prompt(format, &items, tools.as_deref(), None);
            let written = prompt_rules::check(format, &prompt_rules::Conversation {
                messages: &messages, tools: chat_tools.as_ref(), continuation: None,
                unfinished: false,
            });
            prop_assert_eq!(
                lent.as_ref().map_err(|r| r.reason),
                written.as_ref().map_err(|r| r.reason)
            );
            if let Err(refusal) = lent {
                let request = json!({"input": items, "tools": tools});
                let pointer = format!("/{}", refusal.param.replace('[', "/").replace(']', "").replace('.', "/"));
                prop_assert!(request.pointer(&pointer).is_some(), "{format:?} {refusal}: {request}");
            }
        }
    }
}

/// Which formats take a later system message is what their rules say.
#[test]
fn a_later_system_message_is_refused_by_the_formats_that_say_so() {
    let say = |role| json!({"type": "message", "role": role, "content": "x"});
    let input = items(json!([
        say("system"),
        say("user"),
        say("system"),
        say("user")
    ]));
    for format in PromptFormat::ALL {
        let refused = check_prompt(format, &input, None, None).is_err();
        assert_eq!(refused, format.system_only_first(), "{format:?}");
    }
}

#[test]
fn a_refusal_names_the_item() {
    let bad = json!({"type": "function_call", "call_id": "2", "name": "f", "arguments": "[1]"});
    let input = items(json!([
        user("q"),
        reasoning("r"),
        assistant("t"),
        call("1"),
        bad
    ]));
    let refusal = check_prompt(PromptFormat::MimoV26, &input, None, None).unwrap_err();
    assert_eq!(refusal.param, "input[4].arguments");
    let image = "<\u{ff5c}deepseek_image\u{ff5c}>";
    for (input, param) in [
        (
            json!([user("q"), reasoning(image), user("q")]),
            "input[1].content",
        ),
        (
            json!([user("q"), reasoning("r"), assistant(image), user("q")]),
            "input[2].content",
        ),
        (
            json!([user("q"), call("1"), {"type": "function_call_output", "call_id": "1",
                "output": [{"type": "text", "text": "x"}, {"type": "text", "text": image}]}]),
            "input[2].output[1].text",
        ),
    ] {
        let refusal = check_prompt(PromptFormat::DeepSeekV41, &items(input), None, None);
        assert_eq!(refusal.unwrap_err().param, param);
    }
    // One about the order of the items names them all.
    let order = check_prompt(
        PromptFormat::DeepSeekV41,
        &items(json!([{"type": "message", "role": "system", "content": "s"}, assistant("a")])),
        None,
        Some(ContinueField::Content),
    );
    assert_eq!(order.unwrap_err().param, "input");
    let tools = [Tool::new(json!({"type": "function", "name": "a::b::c"})).unwrap()];
    let refusal = check_prompt(
        PromptFormat::DeepSeekV41,
        &items(json!([user("q")])),
        Some(&tools),
        None,
    );
    assert_eq!(refusal.unwrap_err().param, "tools[0]");
}

/// Only some formats take a request that ends with an unfinished item, and they take it
/// whatever it says and wherever in the turn it is. It is in no message, and a refusal
/// names it.
#[test]
fn an_unfinished_item_is_taken_or_refused_by_format() {
    for before in [
        json!([user("q")]),
        json!([user("q"), reasoning("r")]),
        json!([user("q"), call("1")]),
    ] {
        for text in ["", "<tool_call>\n<fun"] {
            let without = items(before.clone());
            let mut input = without.clone();
            input.extend(items(json!([unfinished(text)])));
            assert_eq!(chat_messages(&input), chat_messages(&without));
            for format in PromptFormat::ALL {
                let checked = check_prompt(format, &input, None, None);
                if format.continues_unfinished() {
                    assert_eq!(checked, Ok(()), "{format:?}");
                    continue;
                }
                let refusal = checked.unwrap_err();
                let last = without.len();
                assert_eq!(refusal.param, format!("input[{last}]"), "{format:?}");
                assert!(refusal.reason.contains("unfinished"), "{format:?}");
            }
        }
    }
}

#[test]
fn an_answer_is_kept_by_format_and_by_what_follows() {
    let after = |input: Value| follows(&items(input));
    assert_eq!(after(json!([])), Some(Follows::Nothing));
    assert_eq!(
        after(json!([output("1"), output("2")])),
        Some(Follows::ToolResults)
    );
    assert_eq!(
        after(json!([output("1"), user("q"), user("q")])),
        Some(Follows::User)
    );
    for other in [
        json!([assistant("a")]),
        json!([reasoning("a")]),
        json!([call("1")]),
        json!([user("q"), output("1")]),
        json!([{"type": "message", "role": "system", "content": "s"}]),
    ] {
        assert_eq!(after(other), None);
    }

    use PromptFormat as F;
    let keeps = prompt_rules::keeps_answer;
    for (thinks, tools) in [(true, true), (true, false), (false, true), (false, false)] {
        for follows in [Follows::ToolResults, Follows::User] {
            for format in [F::MimoV26, F::Qwen38, F::Qwen4, F::MuseGlimmer15] {
                assert!(keeps(format, thinks, tools, follows));
            }
            assert_eq!(
                keeps(F::Qwen35, thinks, tools, follows),
                follows == Follows::ToolResults
            );
            assert_eq!(
                keeps(F::DeepSeekV41, thinks, tools, follows),
                tools || !thinks
            );
        }
        for format in F::ALL {
            assert_eq!(
                keeps(format, thinks, tools, Follows::Nothing),
                format.continues_messages()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The members beside the conversation
// ---------------------------------------------------------------------------

fn asking(member: &str, value: Value) -> Result<Request, String> {
    let mut body = request(json!([user("q")]));
    body[member] = value;
    parse(body)
}

const KEY: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";

/// Each member's refusal is its fixed message, which quotes nothing of what
/// was sent; only `serde_json`'s position follows it.
#[test]
fn a_members_refusal_never_quotes_what_was_sent() {
    let not_numbers = ["1e3", "7.0", "7.5", "\"7\"", "true", "[7]", "{\"seed\":7}"];
    let refused = [
        (
            "seed",
            SEED_SHAPE,
            &["-1", "9223372036854775808", "18446744073709551616"][..],
        ),
        (
            "top_k",
            TOP_K_SHAPE,
            &[
                "-2",
                "-9223372036854775808",
                "4294967296",
                "18446744073709551615",
            ],
        ),
    ];
    for (member, shape, numbers) in refused {
        for text in numbers.iter().chain(&not_numbers) {
            refuses(member, shape, text);
        }
    }
    for text in [
        "5",
        "-5",
        "0.5",
        "true",
        "{\"a\":1}",
        "[\"x\",5]",
        "[[\"x\"]]",
        "[null]",
    ] {
        refuses("stop", "stop must be a string or a list of strings", text);
    }
    for text in [
        "{}",
        "\"512\"",
        "{\"cached_tokens\":512}",
        "{\"cached_tokens\":512,\"new_tokens\":-1}",
        "{\"cached_tokens\":512,\"new_tokens\":4294967296}",
        "{\"cached_tokens\":512,\"new_tokens\":1,\"x\":1}",
    ] {
        refuses("cached_prefix", CACHED_PREFIX_SHAPE, text);
    }
    for text in [
        format!("\"{}\"", &KEY[1..]),
        format!("\"{KEY}=\""),
        format!("\"{KEY}A\""),
        format!("\"+{}\"", &KEY[1..]),
        // The last character's low bits are not the key's.
        format!("\"{}9\"", &KEY[..42]),
    ] {
        refuses("cache_key", CACHE_KEY_SHAPE, &text);
    }
}

fn refuses(member: &str, shape: &str, text: &str) {
    let body = format!(r#"{{"model":"m","input":[],"{member}":{text}}}"#);
    let error = serde_json::from_str::<Request>(&body)
        .unwrap_err()
        .to_string();
    let (message, at) = error.split_once(" at line ").unwrap();
    assert_eq!(message, shape, "{member}: {text}");
    assert!(at.starts_with("1 column "), "{member}: {text}: {error}");
}

#[test]
fn the_members_read_their_range() {
    for (value, seed) in [
        (json!(0), Some(0)),
        (json!(i64::MAX), Some(MAX_SEED)),
        (Value::Null, None),
    ] {
        assert_eq!(asking("seed", value).unwrap().seed.map(Seed::get), seed);
    }
    assert_eq!(Seed::new(MAX_SEED + 1), None);
    for (value, top_k) in [
        (json!(1), Some(1)),
        (json!(0), Some(0)),
        (json!(-1), Some(0)),
        (json!(u32::MAX), Some(MAX_TOP_K)),
        (Value::Null, None),
    ] {
        let request = asking("top_k", value).unwrap();
        assert_eq!(request.top_k.map(TopK::get), top_k);
        // Written as the engine's number.
        let written = serde_json::to_value(&request).unwrap();
        assert_eq!(written.get("top_k").cloned(), top_k.map(Value::from));
    }
    for (value, stops) in [
        (json!("x"), vec!["x"]),
        (json!(["x", "y"]), vec!["x", "y"]),
        (json!([]), vec![]),
    ] {
        assert_eq!(
            asking("stop", value).unwrap().stop.unwrap().as_slice(),
            stops
        );
    }
    for (value, served) in [
        (0.0, true),
        (0.05, true),
        (1.0, true),
        (-0.01, false),
        (1.01, false),
    ] {
        let verdict = check(&asking("min_p", json!(value)).unwrap(), 0);
        assert_eq!(verdict.map_err(|r| r.param).is_ok(), served, "{value}");
    }
    // Past an `f32`, a number is infinite or unreadable by how `serde_json`
    // is built; it is refused either way.
    let served = |min_p: &str| {
        let body = request(json!([user("q")])).to_string();
        let text = body.replacen('{', &format!("{{\"min_p\":{min_p},"), 1);
        serde_json::from_str::<Request>(&text).is_ok_and(|read| check(&read, 0).is_ok())
    };
    assert!(served("1") && !served("1e39"));
    for effort in ReasoningEffort::ALL {
        let request = asking("reasoning_effort", json!(effort.as_str())).unwrap();
        assert_eq!(request.reasoning_effort, Some(effort));
        assert_eq!(serde_json::to_value(effort).unwrap(), effort.as_str());
    }
    for refused in [
        json!("max"),
        json!("HIGH"),
        json!("off"),
        json!(75),
        json!(true),
    ] {
        assert!(asking("reasoning_effort", refused).is_err());
    }
}

/// A key reads as the bytes its encoder wrote.
#[test]
fn a_cache_key_reads_back_as_its_bytes() {
    for bytes in [[0; 32], [0xff; 32], std::array::from_fn(|i| i as u8)] {
        let text = String::from_utf8(protocol::encode_cache_key(&bytes).to_vec()).unwrap();
        let key = asking("cache_key", json!(text)).unwrap().cache_key.unwrap();
        assert_eq!(key.as_bytes(), &bytes);
        assert_eq!(CacheKey::from_bytes(bytes).as_bytes(), &bytes);
    }
}

/// A request's secrets and its seed are in neither its `Debug` nor any
/// serialization of it, and refuse to be serialized alone.
#[test]
fn secrets_never_print_or_serialize() {
    let refund_key = "ab".repeat(32);
    let mut body = request(json!([user("q")]));
    body["cache_key"] = json!(KEY);
    body["seed"] = json!(8_675_309_123_u64);
    body["credentials"] = json!([{"token": "AAAA", "refund_key": refund_key}]);
    let read = parse(body).unwrap();
    let printed = format!("{read:?}");
    for secret in [KEY, &refund_key, "AAAA", "8675309123"] {
        assert!(!printed.contains(secret), "{printed}");
    }
    assert!(printed.contains("Seed(<redacted>)") && printed.contains("CacheKey(<redacted>)"));
    assert_eq!(
        serde_json::to_value(&read).unwrap(),
        request(json!([user("q")]))
    );
    assert!(serde_json::to_string(&read.cache_key).is_err());
    assert!(serde_json::to_string(&read.seed).is_err());
    assert!(serde_json::to_string(&read.credentials).is_err());
}

// ---------------------------------------------------------------------------
// Prices
// ---------------------------------------------------------------------------

#[test]
fn a_prompt_is_counted_by_the_contracts_formula() {
    // 32 for the request, and 8 for each item beside its text.
    assert_eq!(
        prompt_tokens(&items(json!([user("abc")])), None),
        32 + 8 + 2
    );
    assert_eq!(
        prompt_tokens(&items(json!([user("abc"), user("a")])), None),
        32 + 16 + 2 + 1
    );
    // Token lengths count where there are more of them than the bytes price.
    let with = |tokens: &str| {
        let mut item = answer("abc");
        item["tokens"] = json!(tokens);
        prompt_tokens(&items(json!([item])), None)
    };
    assert_eq!(with("D"), 32 + 8 + 2);
    assert_eq!(with("BC"), 32 + 8 + 2);
    assert_eq!(with("BBB"), 32 + 8 + 3);
    // One that takes two digits is one token.
    assert_eq!(with("_A_A"), 32 + 8 + 2);

    let quoted = json!({"type": "function_call", "call_id": "1", "name": "f",
        "arguments": "{\"é\":\"\\n\"}", "namespace": "n"});
    let bytes = quoted.to_string().len() as u64;
    let quoted = items(json!([quoted]));
    assert_eq!(quoted[0].priced_bytes(), bytes);
    assert_eq!(
        prompt_tokens(&quoted, None),
        32 + 8 + (bytes * 2).div_ceil(3)
    );

    let plain = Tool::new(json!({"type": "function", "name": "f", "parameters": {}})).unwrap();
    let tools = [plain.clone(), plain];
    let bytes: usize = tools.iter().map(|t| t.to_chat().to_string().len()).sum();
    let input = items(json!([user("")]));
    assert_eq!(
        prompt_tokens(&input, Some(&tools)),
        32 + 8 + (bytes as u64 * 2).div_ceil(3)
    );
}

/// An unfinished item is priced for no fewer tokens than it is: its text may be
/// all one-byte tokens, and its control tokens are counted beside them. Left out
/// of its lengths, they would be priced at less than they are.
#[test]
fn an_unfinished_item_is_held_for_all_its_tokens() {
    const CONTROL: &str = "\u{ff5c}DSML\u{ff5c}";
    let rates = TokenRates {
        prompt: 1_000_000,
        cached_prompt: None,
        completion: 1_000_000,
    };
    let pricing = TokenPricing::new(rates, &[]).unwrap();
    for (controls, letters) in [(0, 0), (1, 0), (1, 1), (802, 126), (5_000, 300)] {
        let (mut content, mut lengths) = (String::new(), Vec::new());
        for _ in 0..controls {
            content.push_str(CONTROL);
            lengths.push(CONTROL.len());
            content.push_str(&"a".repeat(letters));
            lengths.extend(vec![1; letters]);
        }
        let real = lengths.len() as u64;
        let item = |lengths: Vec<usize>| Item::Unfinished {
            content: content.clone(),
            tokens: TokenLengths::from_lengths(lengths),
        };
        let counted = prompt_tokens(&[item(lengths.clone())], None);
        assert!(counted >= 32 + 8 + real, "{controls} {letters}");

        let prompt = Prompt::counted(counted, u64::MAX);
        let hold = pricing.hold(prompt, 10).unwrap();
        let worst = pricing.charge(prompt, 10, 32 + 8 + real, 10).unwrap();
        assert!(hold >= worst);
        // And the charge is for all of them: none is above what it is clamped to.
        assert!(prompt.token_limit() >= 32 + 8 + real);

        lengths.retain(|length| *length == 1);
        let without = prompt_tokens(&[item(lengths)], None);
        assert_eq!(without < 32 + 8 + real, controls > 1 && letters > 100);
    }
}

#[test]
fn a_declaration_budgets_the_items_after_its_anchor() {
    let added = items(json!([output("1"), user("abc")]));
    let declared = declared_prompt(1000, &added, 0).unwrap();
    assert_eq!(declared.cached_tokens, 768);
    assert_eq!(
        u64::from(declared.new_tokens),
        1000 - 768 + prompt_tokens(&added, None)
    );
    // Never past the window.
    let capped = declared_prompt(1000, &added, 1010).unwrap();
    assert_eq!(capped.prompt_limit(), 1010);
    assert_eq!(declared_prompt(256, &added, 0), None);
}

fn pricing() -> impl Strategy<Value = TokenPricing> {
    let rates = || {
        (1u64..4_000_000, 1u64..=100, 1u64..9_000_000).prop_map(|(prompt, share, completion)| {
            TokenRates {
                prompt,
                cached_prompt: Some(prompt * share / 100),
                completion,
            }
        })
    };
    (rates(), rates(), rates(), 1u64..200, 1u64..200, 0usize..=2).prop_map(
        |(base, first, second, from, more, tiers)| {
            let tiers = &[
                PromptTier {
                    prompt_tokens_gte: from,
                    rates: first,
                },
                PromptTier {
                    prompt_tokens_gte: from + more,
                    rates: second,
                },
            ][..tiers];
            TokenPricing::new(base, tiers).unwrap()
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// The hold covers the charge at every tier, for whatever an engine
    /// reports, counted and declared, with and without token lengths.
    #[test]
    fn a_hold_covers_every_charge(
        items in prop::collection::vec(any_item(), 1..6),
        unfinished in prop::option::of(any_unfinished()),
        pricing in pricing(),
        context in 1u64..400,
        anchor in 257u64..600,
        ceiling in 0u64..50,
        reported in 0u64..1000,
        generated in 0u64..100,
    ) {
        let items: Vec<Item> = items.into_iter().chain(unfinished).collect();
        let counted = Prompt::counted(prompt_tokens(&items, None), context);
        let declared = declared_prompt(anchor, &items, 0).unwrap();
        let declared = Prompt::Declared {
            cached_tokens: declared.cached_tokens.into(),
            new_tokens: declared.new_tokens.into(),
        };
        for prompt in [counted, declared] {
            let hold = pricing.hold(prompt, ceiling).unwrap();
            // The report given, and every one around a tier's edge.
            for tokens in std::iter::once(reported).chain(0..=prompt.token_limit() + 1) {
                prop_assert!(hold >= pricing.charge(prompt, ceiling, tokens, generated).unwrap());
            }
        }
    }

    /// Nothing sent beside an item makes the request count for less: a longer
    /// text, another item, token lengths, or more of them. And a request never
    /// counts less than the tokens it names, or than its bytes are priced at.
    #[test]
    fn a_count_never_falls(
        items in prop::collection::vec(any_item(), 1..6),
        unfinished in prop::option::of(any_unfinished()),
        at in any::<prop::sample::Index>(),
        extra in any_item(),
    ) {
        let items: Vec<Item> = items.into_iter().chain(unfinished).collect();
        let count = prompt_tokens(&items, None);
        let named: u64 = items.iter().filter_map(Item::tokens).map(TokenLengths::count).sum();
        let bytes: u64 = items.iter().map(Item::priced_bytes).sum();
        prop_assert!(count >= named + 8 * items.len() as u64 + 32);
        prop_assert!(count >= crate::byte_tokens(bytes) + 8 * items.len() as u64 + 32);

        let at = at.index(items.len());
        let mut more = items.clone();
        more.insert(at, extra);
        prop_assert!(prompt_tokens(&more, None) >= count + 8);

        let bare: Vec<Item> = items.iter().map(stripped).collect();
        prop_assert!(prompt_tokens(&bare, None) <= count);

        let mut longer = items.clone();
        match &mut longer[at] {
            Item::Message { content: Content::Text(text), tokens, .. }
            | Item::Reasoning { content: text, tokens, .. }
            | Item::Unfinished { content: text, tokens }
            | Item::FunctionCall { arguments: text, tokens, .. } => {
                text.push('x');
                let lengths = tokens.iter().flat_map(TokenLengths::iter).chain([1]);
                *tokens = TokenLengths::from_lengths(lengths.collect::<Vec<_>>());
            }
            _ => {}
        }
        prop_assert!(prompt_tokens(&longer, None) >= count);
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

#[test]
fn events_are_exactly_this() {
    let usage = Usage {
        input_tokens: 3,
        cached_tokens: 2,
        output_tokens: 4,
        reasoning_tokens: 1,
    };
    let cases = [
        (
            Event::Created {
                id: "r".into(),
                model: "m".into(),
                input_tokens: 3,
                cached_tokens: 2,
            },
            json!({"type": "response.created", "id": "r", "model": "m", "input_tokens": 3, "cached_tokens": 2}),
        ),
        (
            Event::ItemStarted {
                index: 0,
                item: StartedItem::Reasoning,
            },
            json!({"type": "item.started", "index": 0, "item": {"type": "reasoning"}}),
        ),
        (
            Event::ItemStarted {
                index: 1,
                item: StartedItem::Message { phase: None },
            },
            json!({"type": "item.started", "index": 1, "item": {"type": "message"}}),
        ),
        (
            Event::ItemStarted {
                index: 1,
                item: StartedItem::Message {
                    phase: Some(Phase::Commentary),
                },
            },
            json!({"type": "item.started", "index": 1, "item": {"type": "message", "phase": "commentary"}}),
        ),
        (
            Event::ItemStarted {
                index: 2,
                item: StartedItem::FunctionCall {
                    call_id: "c".into(),
                    name: "f".into(),
                    namespace: None,
                },
            },
            json!({"type": "item.started", "index": 2, "item": {"type": "function_call", "call_id": "c", "name": "f"}}),
        ),
        (
            Event::ItemDelta {
                index: 1,
                delta: " w".into(),
                output_tokens: None,
            },
            json!({"type": "item.delta", "index": 1, "delta": " w"}),
        ),
        (
            Event::ItemDelta {
                index: 1,
                delta: " w".into(),
                output_tokens: Some(4),
            },
            json!({"type": "item.delta", "index": 1, "delta": " w", "output_tokens": 4}),
        ),
        (
            Event::ItemDone {
                index: 1,
                phase: Some(Phase::FinalAnswer),
            },
            json!({"type": "item.done", "index": 1, "phase": "final_answer"}),
        ),
        (
            Event::ItemDone {
                index: 0,
                phase: None,
            },
            json!({"type": "item.done", "index": 0}),
        ),
        (
            Event::ItemStarted {
                index: 3,
                item: StartedItem::Unfinished,
            },
            json!({"type": "item.started", "index": 3, "item": {"type": "unfinished"}}),
        ),
        (
            Event::NotContinuable,
            json!({"type": "response.not_continuable"}),
        ),
        (
            Event::Usage { output_tokens: 4 },
            json!({"type": "usage", "output_tokens": 4}),
        ),
        (
            Event::Done {
                status: Status::Completed,
                reason: None,
                usage,
                continuable: None,
                replay: Some(Replay {
                    tokens: vec![None, TokenLengths::from_lengths([2, 3])],
                }),
            },
            json!({"type": "response.done", "status": "completed",
                "usage": {"input_tokens": 3, "cached_tokens": 2, "output_tokens": 4, "reasoning_tokens": 1},
                "replay": {"tokens": [null, "CD"]}}),
        ),
        (
            Event::Done {
                status: Status::Incomplete,
                reason: Some(IncompleteReason::MaxOutputTokens),
                usage,
                continuable: Some(true),
                replay: None,
            },
            json!({"type": "response.done", "status": "incomplete", "reason": "max_output_tokens",
                "usage": {"input_tokens": 3, "cached_tokens": 2, "output_tokens": 4, "reasoning_tokens": 1},
                "continuable": true}),
        ),
        (
            Event::Refund {
                id: "r".into(),
                privacy: json!({"a": 1}),
                verification: json!({}),
                refunds: vec![Refund {
                    refund: "x".into(),
                    issuer_key_id: "k".into(),
                }],
            },
            json!({"type": "response.refund", "id": "r", "privacy": {"a": 1}, "verification": {},
                "refunds": [{"refund": "x", "issuer_key_id": "k"}]}),
        ),
    ];
    for (event, wire) in cases {
        assert_eq!(serde_json::to_value(&event).unwrap(), wire);
        assert_eq!(
            serde_json::from_str::<Event>(&wire.to_string()).unwrap(),
            event
        );
    }
}

/// Holds more where `serde_json` keeps a map's order, as a whole-workspace build has it.
#[test]
fn a_tools_members_keep_their_order_as_chat_json() {
    let tool: Tool = serde_json::from_str(
        r#"{"type":"function","namespace":"n","name":"f","description":"d","strict":true,"parameters":{"b":1,"a":2}}"#,
    )
    .unwrap();
    let names = |value: &Value| {
        let members = value.as_object().unwrap().keys();
        members.cloned().collect::<Vec<String>>()
    };
    let mut kept = names(tool.as_value());
    kept.retain(|name| name != "type" && name != "namespace");
    let chat = tool.to_chat();
    assert_eq!(names(&chat["function"]), kept);
    assert_eq!(
        chat["function"]["parameters"],
        tool.as_value()["parameters"]
    );
    assert_eq!(chat["namespace"], "n");
}

#[cfg(feature = "openapi")]
#[test]
fn a_clients_schema_has_only_what_it_is_sent() {
    use utoipa::{PartialSchema, ToSchema};
    let schema = serde_json::to_value(super::events::ClientEvent::schema()).unwrap();
    let events = schema["oneOf"].as_array().unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| event["properties"]["type"]["enum"][0].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        [
            "response.created",
            "item.started",
            "item.delta",
            "item.done",
            "response.not_continuable",
            "response.done",
            "response.refund"
        ]
    );
    assert_eq!(events[2]["properties"].get("output_tokens"), None);
    assert_eq!(super::events::ClientEvent::name(), "ResponseEvent");
    let replay = serde_json::to_value(Replay::schema()).unwrap();
    assert!(
        replay["properties"]["tokens"]["items"]
            .to_string()
            .contains("TokenLengths"),
        "{replay}"
    );
}
