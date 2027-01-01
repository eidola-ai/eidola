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
            "1 Message \"\"",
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
    assert_eq!(seen[1..3], ["0 Message \"one \"", "0 +two \"one two\""]);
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
