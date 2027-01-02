use eidola_common::items::events::{StartedItem, Status, Usage};
use proptest::prelude::*;
use serde_json::Value;

use super::*;
use crate::answer::Chunk;

/// Any text, including what JSON escapes and multi-byte characters.
fn text() -> impl Strategy<Value = String> {
    prop_oneof![
        proptest::collection::vec(any::<char>(), 0..12).prop_map(|c| c.into_iter().collect()),
        "[a-z \"\\\\\n\t]{0,8}",
    ]
}

pub(crate) fn delta(index: u32, text: &str) -> Event {
    Event::ItemDelta {
        index,
        delta: text.to_string(),
        output_tokens: None,
    }
}

/// An answer's end.
pub(crate) fn done() -> Event {
    Event::Done {
        status: Status::Completed,
        reason: None,
        usage: Usage {
            input_tokens: 12_000,
            cached_tokens: 0,
            output_tokens: 1_000,
            reasoning_tokens: 400,
        },
        continuable: None,
        replay: None,
    }
}

/// Any event a client is sent, text more often than not.
pub(crate) fn event() -> impl Strategy<Value = Event> {
    let index = 0u32..3;
    prop_oneof![
        8 => (index.clone(), text()).prop_map(|(index, text)| delta(index, &text)),
        1 => index.clone().prop_map(|index| Event::ItemDone { index, phase: None }),
        1 => (index, text(), prop_oneof![
            Just("reasoning"), Just("message"), Just("unfinished"), Just("call")
        ])
            .prop_map(|(index, text, kind)| Event::ItemStarted {
                index,
                item: match kind {
                    "reasoning" => StartedItem::Reasoning,
                    "message" => StartedItem::Message { phase: None },
                    "unfinished" => StartedItem::Unfinished,
                    _ => serde_json::from_value(serde_json::json!({
                        "type": "function_call", "call_id": "c", "name": text,
                    }))
                    .unwrap(),
                },
            }),
        1 => Just(Event::NotContinuable),
        1 => Just(done()),
    ]
}

/// What a client assembles from a stream's events: each run of text of one
/// item joined, and every other event, all in order.
pub(crate) fn assemble<'a>(events: impl IntoIterator<Item = &'a Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for next in events {
        match out.last_mut() {
            Some(tail)
                if next["type"] == "item.delta"
                    && tail["type"] == "item.delta"
                    && tail["index"] == next["index"] =>
            {
                let text = [&tail["delta"], &next["delta"]].map(|d| d.as_str().unwrap());
                tail["delta"] = text.concat().into();
            }
            _ => out.push(next.clone()),
        }
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// Events merge only where one gives out more of the same item's text
    /// right after another, all of those do, and by as many bytes as
    /// [`text_len`] says.
    #[test]
    fn only_runs_of_one_items_text_merge(
        events in proptest::collection::vec(event(), 0..40),
    ) {
        let chunk = |event: &Event| Chunk { event: event.clone(), count: None };
        let mut merged: Vec<Chunk> = Vec::new();
        for next in events.iter().map(chunk) {
            if let Some(tail) = merged.last_mut()
                && let Some(added) = tail.extended_by(&next)
            {
                prop_assert!(tail.extendable());
                let before = encoded_len(tail);
                tail.extend(&next);
                prop_assert_eq!(encoded_len(tail), before + added);
            } else {
                merged.push(next);
            }
        }
        let sent: Vec<Value> = events.iter().map(|e| serde_json::to_value(e).unwrap()).collect();
        prop_assert_eq!(
            merged.iter().map(|c| serde_json::to_value(c).unwrap()).collect::<Vec<_>>(),
            assemble(&sent)
        );
    }
}

/// A node's delta says what was generated, which is taken off before it can
/// wait to be merged; one that still says so is merged with nothing.
#[test]
fn a_delta_with_a_count_is_not_merged() {
    let delta = |output_tokens| Event::ItemDelta {
        index: 0,
        delta: "a".into(),
        output_tokens,
    };
    assert!(extension(&delta(None), &delta(None)).is_some());
    assert!(extension(&delta(Some(1)), &delta(None)).is_none());
    assert!(extension(&delta(None), &delta(Some(2))).is_none());
}
