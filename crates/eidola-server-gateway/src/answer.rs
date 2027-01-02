//! An engine's answer as the relay reads it and the client is given it, and
//! what the gateway bills by.
//!
//! A node tells the gateway more than a client is told: a running count of
//! the tokens generated, on every event that gives out text and alone where
//! none did. The gateway keeps the last one ([`Chunk::count`]) and takes it
//! off what it passes on ([`Chunk::for_client`]); a count alone goes no
//! further ([`Chunk::counts_only`]).

use eidola_common::items::events::{Event, Replay, StartedItem, Status};
use serde::{Serialize, Serializer};

use crate::coalesce;
use crate::error::ServerError;

/// The tokens an engine counts for an answer: what it is billed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

/// One event of an answer.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub event: Event,
    /// What the answer has come to, where the event moved it.
    pub count: Option<Usage>,
}

impl Serialize for Chunk {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.event.serialize(serializer)
    }
}

impl Chunk {
    /// The answer's id, where the event gives it.
    pub fn id(&self) -> Option<&str> {
        match &self.event {
            Event::Created { id, .. } => Some(id),
            _ => None,
        }
    }

    /// Whether the event is the engine's running count and nothing else: the
    /// node sends one for a step that generated tokens and gave out no text
    /// (a tool call still being read, held-back text). Kept for billing and
    /// never offered to the client.
    pub fn counts_only(&self) -> bool {
        matches!(self.event, Event::Usage { .. })
    }

    /// Whether the event gives out generated text: an answer, reasoning or a
    /// tool call's. What opens, closes or counts an answer does not, and must
    /// not feed the stream's timing: it would start the time-to-first-token
    /// clock before the first generated token and stretch the window the
    /// output rate and the largest gap are measured over.
    pub fn carries_output(&self) -> bool {
        matches!(&self.event, Event::ItemDelta { delta, .. } if !delta.is_empty())
    }

    /// The event as the client is given it: the model named as `echo`, the
    /// client's reference resolved, and no running count.
    pub fn for_client(mut self, echo: &str) -> Chunk {
        match &mut self.event {
            Event::Created { model, .. } => echo.clone_into(model),
            Event::ItemDelta { output_tokens, .. } => *output_tokens = None,
            _ => {}
        }
        self
    }

    /// Whether a later event could be merged into this one.
    pub fn extendable(&self) -> bool {
        matches!(self.event, Event::ItemDelta { .. })
    }

    /// The bytes merging `next` into this event adds to its serialization, if
    /// `next` only gives out more of the same text.
    pub fn extended_by(&self, next: &Chunk) -> Option<usize> {
        coalesce::extension(&self.event, &next.event).map(coalesce::text_len)
    }

    /// Merge `next`, which [`Chunk::extended_by`] said extends this event.
    pub fn extend(&mut self, next: &Chunk) {
        if let Some(more) = coalesce::extension(&self.event, &next.event)
            && let Event::ItemDelta { delta, .. } = &mut self.event
        {
            delta.push_str(more);
        }
    }
}

/// Why an event of an engine's stream ends it: the failure's label
/// (`engine.stream.failures`) and the error the request ends with.
#[derive(Debug)]
pub struct Unread {
    pub reason: &'static str,
    pub error: ServerError,
}

/// An engine's stream as it is read, event by event: where its answer has
/// got to.
#[derive(Default)]
pub struct Reading {
    /// The prompt's length, once the answer has begun.
    input_tokens: Option<u32>,
    output_tokens: u32,
    /// How many items have started.
    items: u32,
    /// The last of them has not ended.
    open: bool,
    /// The last of them is unfinished, which ends the answer's items.
    unfinished: bool,
    /// The answer has said it can no longer be continued.
    not_continuable: bool,
    done: bool,
}

impl Reading {
    /// The event `data` is.
    ///
    /// One that is no event of an answer, or is not where a node writes it,
    /// ends the stream: passing it over, or on, would give the client a broken
    /// answer, and a later `[DONE]` would bill it as a whole one.
    pub fn read(&mut self, data: &str) -> Result<Chunk, Unread> {
        let event: Event = serde_json::from_str(data).map_err(|e| Unread {
            reason: "unparsed_chunk",
            error: ServerError::Parse(crate::error::parse_error_summary(&e)),
        })?;
        match self.take(&event) {
            Some(count) => Ok(Chunk { event, count }),
            None => Err(out_of_order()),
        }
    }

    /// The engine said its stream is over (`[DONE]`).
    pub fn done(&self) -> Result<(), Unread> {
        if self.done {
            Ok(())
        } else {
            Err(out_of_order())
        }
    }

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
            Event::ItemStarted { index, item } => {
                if self.open || self.unfinished || *index != self.items {
                    return None;
                }
                self.unfinished = *item == StartedItem::Unfinished;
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
            Event::NotContinuable => {
                if std::mem::replace(&mut self.not_continuable, true) {
                    return None;
                }
                None
            }
            Event::Usage { output_tokens } => Some(*output_tokens),
            Event::Done {
                status,
                usage,
                replay,
                ..
            } => {
                // A replay says what to send back with each item.
                let whole = |replay: &Replay| replay.tokens.len() == self.items as usize;
                if self.open
                    || (self.unfinished && *status != Status::Incomplete)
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
            input_tokens,
            output_tokens: self.output_tokens,
        }
    }
}

fn out_of_order() -> Unread {
    Unread {
        reason: "out_of_order",
        error: ServerError::Parse("the engine's events were out of order".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an engine opens, closes and counts an answer with gives out no
    /// text, and only a count alone is kept from the client whole.
    #[test]
    fn only_text_is_output_and_only_a_count_is_kept_back() {
        for (event, output, count) in [
            (
                r#"{"type":"response.created","id":"r","model":"m","input_tokens":1,"cached_tokens":0}"#,
                false,
                false,
            ),
            (
                r#"{"type":"item.started","index":0,"item":{"type":"message"}}"#,
                false,
                false,
            ),
            (
                r#"{"type":"item.delta","index":0,"delta":"","output_tokens":1}"#,
                false,
                false,
            ),
            (
                r#"{"type":"item.delta","index":0,"delta":"Hi","output_tokens":1}"#,
                true,
                false,
            ),
            (r#"{"type":"usage","output_tokens":4}"#, false, true),
        ] {
            let chunk = Chunk {
                event: serde_json::from_str(event).expect(event),
                count: None,
            };
            assert_eq!(
                (chunk.carries_output(), chunk.counts_only()),
                (output, count),
                "{event}"
            );
        }
    }
}
