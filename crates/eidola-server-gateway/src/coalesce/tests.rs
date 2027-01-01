use std::collections::BTreeMap;

use proptest::prelude::*;
use serde_json::{Value, json};

use super::*;
use crate::types::{ChunkDelta, FinishReason, Role, Usage};

/// One chunk of a stream, by what it is.
#[derive(Debug, Clone)]
pub(crate) enum Piece {
    Role,
    Content(String),
    ReasoningContent(String),
    Reasoning(String),
    /// Reasoning and answer text in one delta: a step that crossed from one
    /// to the other.
    Crossing(String, String),
    /// A tool call's first entry: `index`, `id`, `type`, `name`, `arguments`.
    ToolCall(u64, String),
    /// More of a tool call's `arguments`.
    ToolArguments(u64, String),
    /// More of a tool call's name.
    ToolName(u64, String),
    /// Answer text from a chunk naming another time.
    OtherCreated(String),
    /// Answer text on a chunk carrying usage.
    ContentWithUsage(String),
    Finish(bool),
    Usage,
}

impl Piece {
    pub(crate) fn chunk(&self) -> ChatCompletionChunk {
        let mut delta = ChunkDelta {
            role: None,
            content: None,
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
        };
        let mut finish_reason = None;
        let mut continuable = None;
        let mut created = 1_766_300_000;
        let mut usage = None;
        match self {
            Piece::Role => {
                delta.role = Some(Role::Assistant);
                delta.content = Some(String::new());
            }
            Piece::Content(s) => delta.content = Some(s.clone()),
            Piece::ReasoningContent(s) => delta.reasoning_content = Some(s.clone()),
            Piece::Reasoning(s) => delta.reasoning = Some(s.clone()),
            Piece::Crossing(r, c) => {
                delta.reasoning_content = Some(r.clone());
                delta.content = Some(c.clone());
            }
            Piece::ToolCall(i, args) => {
                delta.tool_calls = Some(vec![json!({
                    "index": i, "id": format!("call_{i}"), "type": "function",
                    "function": {"name": format!("tool_{i}"), "arguments": args},
                })]);
            }
            Piece::ToolArguments(i, s) => {
                delta.tool_calls = Some(vec![json!({"index": i, "function": {"arguments": s}})]);
            }
            Piece::ToolName(i, s) => {
                delta.tool_calls = Some(vec![json!({"index": i, "function": {"name": s}})]);
            }
            Piece::OtherCreated(s) => {
                delta.content = Some(s.clone());
                created += 1;
            }
            Piece::ContentWithUsage(s) => {
                delta.content = Some(s.clone());
                usage = Some(Usage {
                    prompt_tokens: 3,
                    completion_tokens: 4,
                    total_tokens: 7,
                    completion_tokens_details: None,
                });
            }
            Piece::Finish(length) => {
                finish_reason = Some(if *length {
                    FinishReason::Length
                } else {
                    FinishReason::ToolCalls
                });
                continuable = length.then_some(true);
            }
            Piece::Usage => {
                return ChatCompletionChunk {
                    id: "chatcmpl-0".to_string(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: "m@sha256:00".to_string(),
                    choices: vec![],
                    usage: Some(Usage {
                        prompt_tokens: 10,
                        completion_tokens: 20,
                        total_tokens: 30,
                        completion_tokens_details: None,
                    }),
                };
            }
        }
        ChatCompletionChunk {
            id: "chatcmpl-0".to_string(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: "m@sha256:00".to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta,
                finish_reason,
                continuable,
            }],
            usage,
        }
    }

    /// What this piece may be merged with: its kind of plain text, or none.
    fn merges_as(&self) -> Option<(&'static str, u64)> {
        match self {
            Piece::Content(_) => Some(("content", 0)),
            Piece::OtherCreated(_) => Some(("content, another time", 0)),
            Piece::ReasoningContent(_) => Some(("reasoning_content", 0)),
            Piece::Reasoning(_) => Some(("reasoning", 0)),
            Piece::ToolCall(i, _) | Piece::ToolArguments(i, _) => Some(("tool", *i)),
            _ => None,
        }
    }
}

/// Any text, including what JSON escapes and multi-byte characters.
fn text() -> impl Strategy<Value = String> {
    prop_oneof![
        proptest::collection::vec(any::<char>(), 0..12).prop_map(|c| c.into_iter().collect()),
        "[a-z \"\\\\\n\t]{0,8}",
    ]
}

pub(crate) fn piece() -> impl Strategy<Value = Piece> {
    let index = 0u64..3;
    prop_oneof![
        1 => Just(Piece::Role),
        6 => text().prop_map(Piece::Content),
        6 => text().prop_map(Piece::ReasoningContent),
        2 => text().prop_map(Piece::Reasoning),
        1 => (text(), text()).prop_map(|(r, c)| Piece::Crossing(r, c)),
        2 => (index.clone(), text()).prop_map(|(i, s)| Piece::ToolCall(i, s)),
        5 => (index.clone(), text()).prop_map(|(i, s)| Piece::ToolArguments(i, s)),
        1 => (index, text()).prop_map(|(i, s)| Piece::ToolName(i, s)),
        1 => text().prop_map(Piece::OtherCreated),
        1 => text().prop_map(Piece::ContentWithUsage),
        1 => any::<bool>().prop_map(Piece::Finish),
        1 => Just(Piece::Usage),
    ]
}

/// What a client assembles from a stream's chunks, the way OpenAI-style
/// clients do: each kind of text appended to its own, tool calls by `index`
/// (`id` and `type` taken, `name` and `arguments` appended), plus everything
/// else in order, and the order in which kinds of text alternate.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Assembled {
    role: Vec<String>,
    content: String,
    reasoning_content: String,
    reasoning: String,
    tool_calls: BTreeMap<u64, (Vec<Value>, String, String)>,
    /// Finish reasons, `continuable`, usage, envelopes: every non-text field
    /// of every chunk, in order.
    rest: Vec<Value>,
    /// The kinds of text, run-length collapsed, in the order they arrived.
    kinds: Vec<String>,
}

impl Assembled {
    fn kind(&mut self, kind: String) {
        if self.kinds.last() != Some(&kind) {
            self.kinds.push(kind);
        }
    }

    pub(crate) fn push(&mut self, chunk: &Value) {
        let envelope = json!([
            chunk["id"],
            chunk["object"],
            chunk["created"],
            chunk["model"]
        ]);
        if self.rest.last() != Some(&envelope) {
            self.rest.push(envelope);
        }
        if let Some(usage) = chunk.get("usage") {
            self.rest.push(json!({"usage": usage}));
        }
        for choice in chunk["choices"].as_array().unwrap() {
            let d = &choice["delta"];
            if let Some(role) = d.get("role") {
                self.role.push(role.to_string());
            }
            if let Some(s) = d.get("reasoning_content").and_then(Value::as_str) {
                self.reasoning_content.push_str(s);
                self.kind("reasoning_content".into());
            }
            if let Some(s) = d.get("reasoning").and_then(Value::as_str) {
                self.reasoning.push_str(s);
                self.kind("reasoning".into());
            }
            if let Some(s) = d.get("content").and_then(Value::as_str) {
                self.content.push_str(s);
                self.kind("content".into());
            }
            for call in d
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let index = call["index"].as_u64().unwrap();
                let entry = self.tool_calls.entry(index).or_default();
                for key in ["id", "type"] {
                    if let Some(v) = call.get(key) {
                        entry.0.push(v.clone());
                    }
                }
                if let Some(s) = call["function"].get("name").and_then(Value::as_str) {
                    entry.1.push_str(s);
                }
                if let Some(s) = call["function"].get("arguments").and_then(Value::as_str) {
                    entry.2.push_str(s);
                }
                self.kind(format!("tool {index}"));
            }
            for key in ["finish_reason", "continuable"] {
                if let Some(v) = choice.get(key).filter(|v| !v.is_null()) {
                    self.rest.push(json!({ key: v }));
                }
            }
        }
    }
}

pub(crate) fn assemble<'a>(chunks: impl IntoIterator<Item = &'a Value>) -> Assembled {
    let mut out = Assembled::default();
    for c in chunks {
        out.push(c);
    }
    out
}

/// Every chunk merged into the one before it that it can be: what the
/// stream does when all of them wait together, without its length cap.
/// Each output chunk, with the pieces it came from.
fn merge_all(pieces: &[Piece]) -> Vec<(ChatCompletionChunk, Vec<Piece>)> {
    let mut out: Vec<(ChatCompletionChunk, Vec<Piece>)> = Vec::new();
    for piece in pieces {
        let next = piece.chunk();
        if let Some((tail, from)) = out.last_mut()
            && let Some(extension) = extension(tail, &next)
        {
            let before = encoded_len(tail);
            let added = extension.encoded_len();
            extension.apply(tail);
            assert_eq!(encoded_len(tail), before + added, "exact merged length");
            from.push(piece.clone());
            continue;
        }
        out.push((next, vec![piece.clone()]));
    }
    out
}

fn values(chunks: impl IntoIterator<Item = ChatCompletionChunk>) -> Vec<Value> {
    chunks
        .into_iter()
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// However the chunks merge, the client assembles exactly the same
    /// message, with the kinds of text in the same order.
    #[test]
    fn merged_chunks_assemble_to_the_same_message(
        pieces in proptest::collection::vec(piece(), 0..40),
    ) {
        let plain = values(pieces.iter().map(Piece::chunk));
        let merged = values(merge_all(&pieces).into_iter().map(|(c, _)| c));
        prop_assert_eq!(assemble(&merged), assemble(&plain));
    }

    /// Only runs of plain text of one kind merge, a tool call's only with
    /// argument fragments of its own index; every other chunk stays whole and
    /// alone. And every such run is merged.
    #[test]
    fn only_runs_of_one_kind_of_text_merge(
        pieces in proptest::collection::vec(piece(), 0..40),
    ) {
        let merged = merge_all(&pieces);
        for (_, from) in &merged {
            let [first, rest @ ..] = from.as_slice() else { unreachable!() };
            if rest.is_empty() {
                continue;
            }
            let kind = first.merges_as();
            prop_assert!(kind.is_some(), "{first:?} merged");
            for piece in rest {
                prop_assert_eq!(piece.merges_as(), kind, "{:?} onto {:?}", piece, first);
                prop_assert!(!matches!(piece, Piece::ToolCall(..)), "a new call merged");
            }
        }
        for pair in merged.windows(2) {
            let (last, next) = (pair[0].1.last().unwrap(), &pair[1].1[0]);
            let joins = last.merges_as().is_some()
                && last.merges_as() == next.merges_as()
                && !matches!(next, Piece::ToolCall(..));
            prop_assert!(!joins, "{last:?} then {next:?} left apart");
        }
    }
}

#[test]
fn a_chunk_naming_another_response_or_choice_is_not_merged() {
    let tail = Piece::Content("a".into()).chunk();
    let changes: [fn(&mut ChatCompletionChunk); 5] = [
        |c: &mut ChatCompletionChunk| c.id.push('x'),
        |c: &mut ChatCompletionChunk| c.model.push('x'),
        |c: &mut ChatCompletionChunk| c.object.push('x'),
        |c: &mut ChatCompletionChunk| c.created += 1,
        |c: &mut ChatCompletionChunk| c.choices[0].index = 1,
    ];
    for change in changes {
        let mut next = Piece::Content("b".into()).chunk();
        change(&mut next);
        assert!(extension(&tail, &next).is_none());
    }
    assert!(extension(&tail, &Piece::Content("b".into()).chunk()).is_some());
}

/// A tool call entry with anything but `index` and `function.arguments` is
/// not a fragment, and a call carrying anything unknown is not extended.
#[test]
fn only_a_bare_argument_fragment_extends_a_tool_call() {
    let call = Piece::ToolCall(1, "{".into()).chunk();
    let fragment = |entry: Value| {
        let mut c = Piece::ToolArguments(1, String::new()).chunk();
        c.choices[0].delta.tool_calls = Some(vec![entry]);
        c
    };
    assert!(
        extension(
            &call,
            &fragment(json!({"index": 1, "function": {"arguments": "}"}}))
        )
        .is_some()
    );
    for entry in [
        json!({"index": 2, "function": {"arguments": "}"}}),
        json!({"index": 1, "id": "call_9", "function": {"arguments": "}"}}),
        json!({"index": 1, "type": "function", "function": {"arguments": "}"}}),
        json!({"index": 1, "function": {"arguments": "}", "name": "x"}}),
        json!({"index": 1, "function": {"arguments": 5}}),
        json!({"index": 1, "function": {}}),
        json!({"function": {"arguments": "}"}}),
    ] {
        assert!(
            extension(&call, &fragment(entry.clone())).is_none(),
            "{entry}"
        );
    }
    let mut odd = call.clone();
    odd.choices[0].delta.tool_calls.as_mut().unwrap()[0]["extra"] = json!(1);
    assert!(!extendable(&odd));
    let mut two = call.clone();
    let first = two.choices[0].delta.tool_calls.as_ref().unwrap()[0].clone();
    two.choices[0]
        .delta
        .tool_calls
        .as_mut()
        .unwrap()
        .push(first);
    assert!(!extendable(&two));
}

fn item_event() -> impl Strategy<Value = Event> {
    let delta = (0u32..3, text()).prop_map(|(index, delta)| Event::ItemDelta {
        index,
        delta,
        output_tokens: None,
    });
    prop_oneof![
        8 => delta,
        1 => (0u32..3).prop_map(|index| Event::ItemDone { index, phase: None }),
        1 => Just(Event::ItemStarted {
            index: 1,
            item: eidola_common::items::events::StartedItem::Reasoning,
        }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    /// The events of an items answer merge only where one gives out more of
    /// the same item's text next after another, all of those do, and by as
    /// many bytes as [`text_len`] says.
    #[test]
    fn only_runs_of_one_items_text_merge(
        events in proptest::collection::vec(item_event(), 0..40),
    ) {
        use crate::answer::Chunk;
        let chunk = |event: &Event| Chunk::Item { event: event.clone(), count: None };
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
        let mut expected: Vec<Value> = Vec::new();
        for event in &events {
            let next = serde_json::to_value(event).unwrap();
            match expected.last_mut() {
                Some(tail)
                    if next["type"] == "item.delta"
                        && tail["type"] == "item.delta"
                        && tail["index"] == next["index"] =>
                {
                    let text = [&tail["delta"], &next["delta"]].map(|d| d.as_str().unwrap());
                    tail["delta"] = text.concat().into();
                }
                _ => expected.push(next),
            }
        }
        prop_assert_eq!(
            merged.iter().map(|c| serde_json::to_value(c).unwrap()).collect::<Vec<_>>(),
            expected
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
    assert!(item_extension(&delta(None), &delta(None)).is_some());
    assert!(item_extension(&delta(Some(1)), &delta(None)).is_none());
    assert!(item_extension(&delta(None), &delta(Some(2))).is_none());
}
