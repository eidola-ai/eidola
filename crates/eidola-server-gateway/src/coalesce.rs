//! Merging adjacent chunks of a streamed answer that wait for the same frame.
//!
//! The client's stream goes out at a fixed rate ([`crate::padding`]), and
//! every chunk repeats the response's envelope (its id, the model reference,
//! the choice) around a token or two of text: some 280 bytes on the wire for
//! about 5 of text. When chunks arrive faster than frames take them, two that
//! wait together and give out the same kind of text are written as one chunk
//! carrying both texts, joined. Frames keep their size and schedule; more of
//! the answer fits in them.
//!
//! A client reassembles exactly the same message: it appends each delta's
//! text to the text of the same kind it holds, and a merged chunk appends the
//! same text in the same order. So only chunks that do nothing but append
//! text are merged:
//!
//! - of the same response and choice (`id`, `object`, `created`, `model`,
//!   choice `index`);
//! - carrying one choice, with no role, finish reason, `continuable` or
//!   usage;
//! - each giving out one kind of text, the same kind: answer text onto answer
//!   text, reasoning onto reasoning in the same spelling, or a fragment of a
//!   tool call's `arguments` (`index` and `function.arguments` alone) onto
//!   the call with that `index`.
//!
//! Nothing is merged across a change of kind, a new tool call, a finish, the
//! usage chunk, the metadata event, an error or `[DONE]`: each of those
//! starts a chunk of its own, so every event keeps its place.

use std::io;

use eidola_common::items::events::Event;
use serde_json::Value;

use crate::types::{ChatCompletionChunk, ChunkChoice};

/// The kind of text a chunk gives out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Content,
    ReasoningContent,
    Reasoning,
    /// The `arguments` of the tool call with this `index`.
    ToolArguments(u64),
}

/// The text `next` appends to a chunk it can be merged into
/// ([`extension`]).
#[derive(Debug)]
pub struct Extension<'a> {
    kind: Kind,
    text: &'a str,
}

/// The one choice of a chunk that only gives out text, and its kind and text.
/// `fragment`: the shape a chunk extending another must have; otherwise the
/// shape of one that can be extended.
fn text_chunk(chunk: &ChatCompletionChunk, fragment: bool) -> Option<(&ChunkChoice, Kind, &str)> {
    let [choice] = chunk.choices.as_slice() else {
        return None;
    };
    if chunk.usage.is_some()
        || choice.finish_reason.is_some()
        || choice.continuable.is_some()
        || choice.delta.role.is_some()
    {
        return None;
    }
    let d = &choice.delta;
    let (kind, text) = match (
        &d.content,
        &d.reasoning_content,
        &d.reasoning,
        &d.tool_calls,
    ) {
        (Some(text), None, None, None) => (Kind::Content, text.as_str()),
        (None, Some(text), None, None) => (Kind::ReasoningContent, text.as_str()),
        (None, None, Some(text), None) => (Kind::Reasoning, text.as_str()),
        (None, None, None, Some(calls)) => {
            let [call] = calls.as_slice() else {
                return None;
            };
            let (index, arguments) = tool_arguments(call, fragment)?;
            (Kind::ToolArguments(index), arguments)
        }
        _ => return None,
    };
    Some((choice, kind, text))
}

/// A tool call entry's `index` and `arguments`. A fragment has nothing else;
/// a call that can be extended may also carry its `id`, `type` and
/// `function.name`.
fn tool_arguments(call: &Value, fragment: bool) -> Option<(u64, &str)> {
    let call = call.as_object()?;
    let function = call.get("function")?.as_object()?;
    let call_keys: &[&str] = if fragment {
        &["index", "function"]
    } else {
        &["index", "id", "type", "function"]
    };
    let function_keys: &[&str] = if fragment {
        &["arguments"]
    } else {
        &["name", "arguments"]
    };
    if !call.keys().all(|k| call_keys.contains(&k.as_str()))
        || !function.keys().all(|k| function_keys.contains(&k.as_str()))
    {
        return None;
    }
    Some((
        call.get("index")?.as_u64()?,
        function.get("arguments")?.as_str()?,
    ))
}

/// Whether a later chunk could be merged into `chunk`.
pub fn extendable(chunk: &ChatCompletionChunk) -> bool {
    text_chunk(chunk, false).is_some()
}

/// What `next` appends to `tail`, if `next` can be merged into it.
pub fn extension<'a>(
    tail: &ChatCompletionChunk,
    next: &'a ChatCompletionChunk,
) -> Option<Extension<'a>> {
    let (tail_choice, tail_kind, _) = text_chunk(tail, false)?;
    let (next_choice, kind, text) = text_chunk(next, true)?;
    (kind == tail_kind
        && tail_choice.index == next_choice.index
        && tail.id == next.id
        && tail.object == next.object
        && tail.created == next.created
        && tail.model == next.model)
        .then_some(Extension { kind, text })
}

impl Extension<'_> {
    /// The bytes it adds to the tail's serialization: its text as a JSON
    /// string's contents, since escaping is per character.
    pub fn encoded_len(&self) -> usize {
        text_len(self.text)
    }

    /// Append it to `tail`, which [`extension`] found it extends.
    pub fn apply(self, tail: &mut ChatCompletionChunk) {
        let delta = &mut tail.choices[0].delta;
        let field = match self.kind {
            Kind::Content => delta.content.as_mut(),
            Kind::ReasoningContent => delta.reasoning_content.as_mut(),
            Kind::Reasoning => delta.reasoning.as_mut(),
            Kind::ToolArguments(_) => match delta
                .tool_calls
                .as_mut()
                .and_then(|calls| calls.first_mut())
                .and_then(|call| call.get_mut("function"))
                .and_then(|function| function.get_mut("arguments"))
            {
                Some(Value::String(arguments)) => Some(arguments),
                _ => None,
            },
        };
        field
            .expect("an extension applies to the chunk it was found for")
            .push_str(self.text);
    }
}

/// The text `next` appends to `tail`, if it only gives out more of the same
/// item: the same rule for an items answer, whose events carry no envelope.
pub fn item_extension<'a>(tail: &Event, next: &'a Event) -> Option<&'a str> {
    match (tail, next) {
        (
            Event::ItemDelta {
                index: of,
                output_tokens: None,
                ..
            },
            Event::ItemDelta {
                index,
                delta,
                output_tokens: None,
            },
        ) if of == index => Some(delta),
        _ => None,
    }
}

/// The bytes `text` takes inside a JSON string: escaping is per character, so
/// a string's length is the sum of its parts'.
pub fn text_len(text: &str) -> usize {
    encoded_len(text) - 2
}

/// The length of `value`'s compact JSON serialization, written nowhere.
pub fn encoded_len<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    struct Count(usize);
    impl io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).expect("a chunk serializes");
    count.0
}

#[cfg(test)]
pub(crate) mod tests;
