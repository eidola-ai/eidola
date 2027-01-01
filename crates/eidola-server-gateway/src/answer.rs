//! An engine's answer as the relay reads it and the client is given it: the
//! events of either route, and what the gateway bills by.
//!
//! A node tells the gateway more than a client is told: a running count of
//! the tokens generated, on every event that gives out text and alone where
//! none did. The gateway keeps the last one ([`Chunk::count`]) and takes it
//! off what it passes on ([`Chunk::for_client`]); a count alone goes no
//! further ([`Chunk::counts_only`]).

use eidola_common::items::events::{Event, Replay};
use serde::{Serialize, Serializer};

use crate::coalesce;
use crate::error::ServerError;
use crate::types::{ChatCompletionChunk, Usage};

/// One event of an answer.
#[derive(Debug, Clone)]
pub enum Chunk {
    Chat(ChatCompletionChunk),
    Item {
        event: Event,
        /// What the answer has come to, where the event moved it.
        count: Option<Usage>,
    },
}

impl From<ChatCompletionChunk> for Chunk {
    fn from(chunk: ChatCompletionChunk) -> Self {
        Chunk::Chat(chunk)
    }
}

impl Serialize for Chunk {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Chunk::Chat(chunk) => chunk.serialize(serializer),
            Chunk::Item { event, .. } => event.serialize(serializer),
        }
    }
}

impl Chunk {
    /// The answer's id, where the event gives it.
    pub fn id(&self) -> Option<&str> {
        match self {
            Chunk::Chat(chunk) => Some(&chunk.id),
            Chunk::Item {
                event: Event::Created { id, .. },
                ..
            } => Some(id),
            Chunk::Item { .. } => None,
        }
    }

    /// The prompt and the output generated so far, where the event says.
    pub fn count(&self) -> Option<&Usage> {
        match self {
            Chunk::Chat(chunk) => chunk.usage.as_ref(),
            Chunk::Item { count, .. } => count.as_ref(),
        }
    }

    /// Whether the event is the engine's running count and nothing else: the
    /// node sends one for a step that generated tokens and gave out no text
    /// (a tool call still being read, held-back text). Kept for billing and
    /// never offered to the client.
    pub fn counts_only(&self) -> bool {
        match self {
            Chunk::Chat(chunk) => carries_only_a_count(chunk),
            Chunk::Item { event, .. } => matches!(event, Event::Usage { .. }),
        }
    }

    /// Whether the event gives out generated text: an answer, reasoning or a
    /// tool call's. What opens, closes or counts an answer does not, and must
    /// not feed the stream's timing: it would start the time-to-first-token
    /// clock before the first generated token and stretch the window the
    /// output rate and the largest gap are measured over.
    pub fn carries_output(&self) -> bool {
        match self {
            Chunk::Chat(chunk) => carries_output(chunk),
            Chunk::Item { event, .. } => {
                matches!(event, Event::ItemDelta { delta, .. } if !delta.is_empty())
            }
        }
    }

    /// The event as the client is given it: the model named as `echo`, the
    /// client's reference resolved, and no running count.
    pub fn for_client(mut self, echo: &str) -> Chunk {
        match &mut self {
            Chunk::Chat(chunk) => {
                echo.clone_into(&mut chunk.model);
                // The final usage chunk, which has no choices, is the
                // client's.
                if !chunk.choices.is_empty() {
                    chunk.usage = None;
                }
            }
            Chunk::Item { event, .. } => match event {
                Event::Created { model, .. } => echo.clone_into(model),
                Event::ItemDelta { output_tokens, .. } => *output_tokens = None,
                _ => {}
            },
        }
        self
    }

    /// Whether a later event could be merged into this one.
    pub fn extendable(&self) -> bool {
        match self {
            Chunk::Chat(chunk) => coalesce::extendable(chunk),
            Chunk::Item { event, .. } => matches!(event, Event::ItemDelta { .. }),
        }
    }

    /// The bytes merging `next` into this event adds to its serialization, if
    /// `next` only gives out more of the same text.
    pub fn extended_by(&self, next: &Chunk) -> Option<usize> {
        match (self, next) {
            (Chunk::Chat(tail), Chunk::Chat(next)) => {
                coalesce::extension(tail, next).map(|extension| extension.encoded_len())
            }
            (Chunk::Item { event: tail, .. }, Chunk::Item { event: next, .. }) => {
                coalesce::item_extension(tail, next).map(coalesce::text_len)
            }
            _ => None,
        }
    }

    /// Merge `next`, which [`Chunk::extended_by`] said extends this event.
    pub fn extend(&mut self, next: &Chunk) {
        match (self, next) {
            (Chunk::Chat(tail), Chunk::Chat(next)) => {
                if let Some(extension) = coalesce::extension(tail, next) {
                    extension.apply(tail);
                }
            }
            (Chunk::Item { event: tail, .. }, Chunk::Item { event: next, .. }) => {
                if let Some(more) = coalesce::item_extension(tail, next).map(str::to_owned)
                    && let Event::ItemDelta { delta, .. } = tail
                {
                    delta.push_str(&more);
                }
            }
            _ => {}
        }
    }
}

/// Whether a streamed chunk carries generated output: content, reasoning, or
/// tool-call fragments. The role preamble, the bare finish-reason chunk, and
/// the usage-only final chunk carry none.
fn carries_output(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.iter().any(|choice| {
        let delta = &choice.delta;
        delta.content.as_deref().is_some_and(|s| !s.is_empty())
            || delta
                .reasoning_content
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || delta.reasoning.as_deref().is_some_and(|s| !s.is_empty())
            || delta.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
    })
}

/// [`Chunk::counts_only`] of a chat chunk: `usage`, on choices that say
/// nothing (no role, output, finish reason or `continuable`). The final usage
/// chunk has no choices and is not one of these.
fn carries_only_a_count(chunk: &ChatCompletionChunk) -> bool {
    chunk.usage.is_some()
        && !chunk.choices.is_empty()
        && chunk.choices.iter().all(|choice| {
            let delta = &choice.delta;
            choice.finish_reason.is_none()
                && choice.continuable.is_none()
                && delta.role.is_none()
                && delta.content.is_none()
                && delta.reasoning_content.is_none()
                && delta.reasoning.is_none()
                && delta.tool_calls.is_none()
        })
}

/// Why an event of an engine's stream ends it: the failure's label
/// (`engine.stream.failures`) and the error the request ends with.
#[derive(Debug)]
pub struct Unread {
    pub reason: &'static str,
    pub error: ServerError,
}

/// An engine's stream as it is read, event by event.
pub struct Reading(Kind);

enum Kind {
    Chat,
    Items(Items),
}

/// Where an items answer has got to.
#[derive(Default)]
struct Items {
    /// The prompt's length, once the answer has begun.
    input_tokens: Option<u32>,
    output_tokens: u32,
    /// How many items have started.
    items: u32,
    /// The last of them has not ended.
    open: bool,
    done: bool,
}

impl Reading {
    pub fn chat() -> Self {
        Self(Kind::Chat)
    }

    pub fn items() -> Self {
        Self(Kind::Items(Items::default()))
    }

    /// The event `data` is.
    ///
    /// An event that is none of its route's, or is not where a node writes
    /// it, ends the stream: passing it over, or on, would give the client a
    /// broken answer, and a later `[DONE]` would bill it as a whole one.
    pub fn read(&mut self, data: &str) -> Result<Chunk, Unread> {
        let unparsed = |e: serde_json::Error| Unread {
            reason: "unparsed_chunk",
            error: ServerError::Parse(crate::error::parse_error_summary(&e)),
        };
        match &mut self.0 {
            Kind::Chat => serde_json::from_str(data)
                .map(Chunk::Chat)
                .map_err(unparsed),
            Kind::Items(answer) => {
                let event: Event = serde_json::from_str(data).map_err(unparsed)?;
                match answer.take(&event) {
                    Some(count) => Ok(Chunk::Item { event, count }),
                    None => Err(out_of_order()),
                }
            }
        }
    }

    /// The engine said its stream is over (`[DONE]`).
    pub fn done(&self) -> Result<(), Unread> {
        match &self.0 {
            Kind::Items(answer) if !answer.done => Err(out_of_order()),
            _ => Ok(()),
        }
    }
}

fn out_of_order() -> Unread {
    Unread {
        reason: "out_of_order",
        error: ServerError::Parse("the engine's events were out of order".to_string()),
    }
}

impl Items {
    /// Takes `event`, and says what the answer has come to where it moved
    /// that; `None` where a node writes no such event.
    fn take(&mut self, event: &Event) -> Option<Option<Usage>> {
        if self.done {
            return None;
        }
        if let Event::Created { input_tokens, .. } = event {
            if self.input_tokens.replace(*input_tokens).is_some() {
                return None;
            }
            return Some(Some(self.usage(*input_tokens)));
        }
        let input_tokens = self.input_tokens?;
        let counted = match event {
            Event::ItemStarted { index, .. } => {
                if self.open || *index != self.items {
                    return None;
                }
                self.items = self.items.checked_add(1)?;
                self.open = true;
                None
            }
            Event::ItemDelta {
                index,
                output_tokens,
                ..
            } => {
                self.is_open(*index)?;
                Some((*output_tokens)?)
            }
            Event::ItemDone { index, .. } => {
                self.is_open(*index)?;
                self.open = false;
                None
            }
            Event::Usage { output_tokens } => Some(*output_tokens),
            Event::Done { usage, replay, .. } => {
                // A replay says what to send back with each item.
                let whole = |replay: &Replay| replay.tokens.len() == self.items as usize;
                if self.open
                    || usage.input_tokens != input_tokens
                    || !replay.as_ref().is_none_or(whole)
                {
                    return None;
                }
                Some(usage.output_tokens)
            }
            Event::Created { .. } | Event::Refund { .. } => return None,
        };
        let Some(output_tokens) = counted else {
            return Some(None);
        };
        // A count that goes down is no count of what was generated.
        if output_tokens < self.output_tokens {
            return None;
        }
        self.output_tokens = output_tokens;
        self.done = matches!(event, Event::Done { .. });
        Some(Some(self.usage(input_tokens)))
    }

    fn is_open(&self, index: u32) -> Option<()> {
        (self.open && index.checked_add(1) == Some(self.items)).then_some(())
    }

    fn usage(&self, input_tokens: u32) -> Usage {
        Usage {
            prompt_tokens: input_tokens,
            completion_tokens: self.output_tokens,
            total_tokens: input_tokens.saturating_add(self.output_tokens),
            completion_tokens_details: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse a chunk from the exact JSON shape the upstream sends.
    fn chunk(json: serde_json::Value) -> ChatCompletionChunk {
        serde_json::from_value(json).expect("valid chunk")
    }

    #[test]
    fn carries_output_ignores_non_token_chunks() {
        // Role preamble with an empty content string.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        }))));
        // Bare finish-reason chunk.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }))));
        // Forced usage-only final chunk (empty choices).
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }))));
    }

    #[test]
    fn carries_output_accepts_content_reasoning_and_tool_calls() {
        for delta in [
            serde_json::json!({"content": "Hi"}),
            serde_json::json!({"reasoning_content": "hmm"}),
            serde_json::json!({"reasoning": "hmm"}),
            serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
        ] {
            assert!(
                carries_output(&chunk(serde_json::json!({
                    "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                }))),
                "delta should count as output: {delta}"
            );
        }
    }
}
