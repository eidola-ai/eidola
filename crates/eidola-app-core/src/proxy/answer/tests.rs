use super::*;
use serde_json::json;

/// Everything `chunks` come to: each event, with the text its item had by then.
fn read(
    wire: Wire,
    begun: Option<&Item>,
    chunks: &[Value],
    done: bool,
) -> (Vec<String>, Result<WholeAnswer, AppError>) {
    let mut seen = Vec::new();
    let mut reader = AnswerReader::new(wire, begun, "m");
    let mut each = |event: &Event, items: &[Item]| {
        let text = |index: &u32| {
            items
                .get(*index as usize)
                .and_then(crate::turn_items::said)
                .unwrap_or_default()
                .to_string()
        };
        seen.push(match event {
            Event::Created { .. } => "created".into(),
            Event::ItemStarted { index, item } => format!("{index} {item:?} {:?}", text(index)),
            Event::ItemDelta { index, delta, .. } => format!("{index} +{delta} {:?}", text(index)),
            Event::ItemDone { index, .. } => format!("{index} done"),
            Event::Done { status, .. } => format!("{status:?}"),
            other => format!("{other:?}"),
        });
    };
    let answer = chunks
        .iter()
        .try_for_each(|chunk| reader.read(chunk, &mut each))
        .and_then(|()| reader.end(done, &mut each))
        .and_then(|()| reader.finish());
    (seen, answer)
}

fn delta(delta: Value) -> Value {
    json!({"model": "whatever", "choices": [{"delta": delta, "finish_reason": null}]})
}

fn finish(reason: &str) -> Value {
    json!({"choices": [{"delta": {}, "finish_reason": reason}]})
}

/// Text and reasoning are items as they come, in the order they came, and a
/// call is one once it is whole, however its chunks interleave with another's.
#[test]
fn chunks_are_read_as_items_in_the_order_they_came() {
    let call = |index: u32, id: Value, name: Value, arguments: &str| {
        delta(json!({"tool_calls": [{
            "index": index, "id": id, "function": {"name": name, "arguments": arguments},
        }]}))
    };
    let chunks = [
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"reasoning_content": "th", "reasoning": "th"})),
        delta(json!({"reasoning": "ink"})),
        delta(json!({"content": "hi"})),
        delta(json!({"reasoning_content": "more"})),
        call(0, json!("a"), json!("f"), "{\"x\""),
        call(1, json!("b"), json!("g"), "{}"),
        call(0, Value::Null, Value::Null, ":1}"),
        finish("tool_calls"),
        json!({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 3}}}),
    ];
    let (seen, answer) = read(Wire::Chat, None, &chunks, true);
    let answer = answer.expect("a whole answer");
    assert_eq!(
        seen[..8],
        [
            "created",
            "0 Reasoning \"\"",
            "0 +th \"th\"",
            "0 +ink \"think\"",
            "0 done",
            "1 Message { phase: None } \"\"",
            "1 +hi \"hi\"",
            "1 done",
        ]
    );
    assert_eq!(
        serde_json::to_value(&answer.answer.items).unwrap(),
        json!([
            {"type": "reasoning", "content": "think"},
            {"type": "message", "role": "assistant", "content": "hi"},
            {"type": "reasoning", "content": "more"},
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{\"x\":1}"},
            {"type": "function_call", "call_id": "b", "name": "g", "arguments": "{}"},
        ])
    );
    let usage = answer.usage.expect("the counts");
    assert_eq!(
        (
            usage.input_tokens,
            usage.cached_tokens,
            usage.output_tokens,
            usage.reasoning_tokens
        ),
        (9, 4, 7, 3)
    );
    assert!(!answer.answer.ending.truncated && !answer.filtered);
    // The same answer whole.
    let whole = json!({
        "choices": [{"finish_reason": "tool_calls", "message": {
            "reasoning_content": "think", "content": "hi", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ],
        }}],
    });
    let whole = WholeAnswer::of_completion(&whole, None).expect("a whole answer");
    assert_eq!(whole.answer.items.len(), 3);
    assert!(whole.usage.is_none(), "none were given");
}

/// An answer that goes on with an item starts with the whole of it, and what is
/// new is added to it.
#[test]
fn a_continuation_starts_with_what_it_goes_on_from() {
    let begun: Item = serde_json::from_value(json!({
        "type": "message", "role": "assistant", "content": "one ", "status": "incomplete",
    }))
    .unwrap();
    let chunks = [delta(json!({"content": "two"})), finish("stop")];
    let (seen, answer) = read(Wire::Chat, Some(&begun), &chunks, true);
    assert_eq!(
        seen[1..3],
        ["0 Message { phase: None } \"one \"", "0 +two \"one two\""]
    );
    let items = answer.expect("whole").answer.items;
    assert_eq!(items.len(), 1);
    assert_eq!(crate::turn_items::said(&items[0]), Some("one two"));
}

/// **A stream that did not say it was over is no answer**, and a length or a
/// filter that ended one is said.
#[test]
fn an_answer_s_end_is_read_from_its_stream() {
    let said = delta(json!({"content": "hi"}));
    for (chunks, done, ok) in [
        (vec![said.clone()], false, false),
        (vec![said.clone()], true, true),
        (vec![said.clone(), finish("stop")], false, true),
    ] {
        let (_, answer) = read(Wire::Chat, None, &chunks, done);
        assert_eq!(answer.is_ok(), ok, "{chunks:?} {done}");
    }
    let end = |reason: &str| {
        let chunks = [said.clone(), finish(reason)];
        read(Wire::Chat, None, &chunks, true).1.expect("whole")
    };
    assert!(end("length").answer.ending.truncated);
    assert!(end("content_filter").filtered);

    let calls = [delta(json!({"tool_calls": {"id": "a"}}))];
    assert!(read(Wire::Chat, None, &calls, true).1.is_err());
}

/// **Fragments of calls are counted as they arrive**, whatever they hold: a
/// backend that only ever sends more of them, or opens more calls that say
/// nothing, is refused at the ceiling and not held until its stream ends.
#[test]
fn a_call_that_never_ends_is_refused_at_the_ceiling() {
    let mut n = 0u64;
    let mut fragments: [Box<dyn FnMut() -> Value>; 3] = [
        Box::new(|| json!({"index": 0, "function": {"arguments": "x".repeat(4096)}})),
        Box::new(|| json!({"index": 0, "id": "i".repeat(4096)})),
        Box::new(move || {
            n += 1;
            json!({"index": n, "function": {"name": ""}})
        }),
    ];
    for fragment in &mut fragments {
        let mut reader = AnswerReader::new(Wire::Chat, None, "m");
        let text = delta(json!({"content": "x".repeat(MAX_RESPONSE_BYTES / 2)}));
        reader.read(&text, |_, _| {}).expect("half the ceiling");
        let mut sent = 0;
        let refused = loop {
            let calls = json!([fragment()]);
            sent += calls.to_string().len();
            assert!(sent <= MAX_RESPONSE_BYTES, "{sent} bytes of calls are held");
            if let Err(error) = reader.read(&delta(json!({"tool_calls": calls})), |_, _| {}) {
                break error;
            }
        };
        assert!(
            sent > MAX_RESPONSE_BYTES / 4,
            "refused after {sent} bytes: {refused}"
        );
        assert!(refused.to_string().contains("larger than this app reads"));
    }
}

/// **What a model says in refusing reaches the caller**, as a message of its
/// own after any text, in a stream and in a whole answer.
#[test]
fn a_refusal_is_said() {
    let messages = |answer: WholeAnswer| -> Vec<String> {
        let said = answer.answer.items.iter().map(|item| {
            assert!(matches!(item, Item::Message { .. }), "{item:?}");
            crate::turn_items::said(item).expect("text").to_string()
        });
        said.collect()
    };
    let streamed = |chunks: &[Value]| messages(read(Wire::Chat, None, chunks, true).1.unwrap());
    let whole = |message: Value| {
        let body = json!({"choices": [{"finish_reason": "stop", "message": message}]});
        messages(WholeAnswer::of_completion(&body, None).unwrap())
    };
    let refusal = [
        delta(json!({"role": "assistant", "content": null, "refusal": ""})),
        delta(json!({"refusal": "I can"})),
        delta(json!({"refusal": "not."})),
        finish("stop"),
    ];
    assert_eq!(streamed(&refusal), ["I cannot."]);
    assert_eq!(
        whole(json!({"content": null, "refusal": "I cannot."})),
        ["I cannot."]
    );
    let after_text = [
        delta(json!({"content": "Well, "})),
        delta(json!({"content": "no."})),
        refusal[1].clone(),
        refusal[2].clone(),
        finish("stop"),
    ];
    assert_eq!(streamed(&after_text), ["Well, no.", "I cannot."]);
    assert_eq!(
        whole(json!({"content": "Well, no.", "refusal": "I cannot."})),
        ["Well, no.", "I cannot."]
    );
    // No refusal is no message.
    assert_eq!(whole(json!({"content": "Yes.", "refusal": null})), ["Yes."]);
}

/// An Eidola route's events are the answer's own; the gateway's metadata is no
/// part of it, and only `[DONE]` ends it.
#[test]
fn items_are_read_as_they_come() {
    let events = [
        json!({"type": "response.created", "id": "r", "model": "m", "input_tokens": 5, "cached_tokens": 0}),
        json!({"type": "item.started", "index": 0, "item": {"type": "message"}}),
        json!({"type": "item.delta", "index": 0, "delta": "hi"}),
        json!({"type": "item.done", "index": 0, "phase": "final_answer"}),
        json!({"type": "response.done", "status": "completed", "usage":
            {"input_tokens": 5, "cached_tokens": 0, "output_tokens": 1, "reasoning_tokens": 0}}),
        json!({"object": "gateway.metadata"}),
    ];
    let parsed: Vec<Event> = events[..5]
        .iter()
        .map(|event| items_answer::parse(event).expect("an event"))
        .collect();
    assert!(matches!(parsed[0], Event::Created { .. }));
    let (seen, answer) = read(Wire::Items, None, &events, true);
    assert_eq!(seen.len(), 5, "{seen:?}");
    assert_eq!(answer.expect("whole").usage.unwrap().input_tokens, 5);
    assert!(read(Wire::Items, None, &events, false).1.is_err());
}
