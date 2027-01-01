//! A route's answer, read as items whatever API the route is asked through.
//!
//! An Eidola route asked for items answers with their events
//! ([`eidola_common::items::events`]). Every other answer is a chat completion,
//! whose chunks are read here into the same events: text and reasoning as they
//! arrive, each run of either one item, a refusal as a message of its own, and
//! the tool calls once they are whole, since chunks of several calls may
//! interleave. Both then pass through the
//! reader the app's own turns use ([`crate::items_answer::Reader`]), so a
//! caller is sent one kind of answer from every route.

use eidola_common::items::Item;
use eidola_common::items::events::{Event, IncompleteReason, StartedItem, Status, Usage};
use serde_json::Value;

use crate::ToolCallAssembler;
use crate::error::AppError;
use crate::items_answer::{self, ItemsAnswer, Reader};
use crate::peer_read::MAX_RESPONSE_BYTES;
use crate::turn_items::Wire;
use crate::whole_answer::AnswerHold;

/// An answer, and what its route said of its end.
#[derive(Debug)]
pub(crate) struct WholeAnswer {
    pub(crate) answer: ItemsAnswer,
    /// Its token counts, where the route gave them.
    pub(crate) usage: Option<Usage>,
    /// Whether a content filter ended it.
    pub(crate) filtered: bool,
}

/// One answer being read from a route's events.
pub(crate) struct AnswerReader {
    reader: Reader,
    /// The chunks' reader, where the route answers in chat completions.
    chat: Option<ChatReader>,
}

/// The model a chat completion's events say they come from: its chunks name it
/// however their server does, which is not judged.
const CHAT_MODEL: &str = "chat";

impl AnswerReader {
    /// A reader of the answer to a request made through `wire` for `model`, as
    /// the request named it. `begun` is the item the request asked to continue.
    pub(crate) fn new(wire: Wire, begun: Option<&Item>, model: &str) -> Self {
        let (asked, chat) = match wire {
            Wire::Items => (model, None),
            Wire::Chat => (CHAT_MODEL, Some(ChatReader::new(begun))),
        };
        Self {
            reader: Reader::verbatim(
                begun.map(std::slice::from_ref).unwrap_or_default(),
                asked,
                MAX_RESPONSE_BYTES,
            ),
            chat,
        }
    }

    /// Read the JSON of one event of the route's stream. `each` is given every
    /// event of the answer it comes to, and the items as that event leaves
    /// them.
    pub(crate) fn read(
        &mut self,
        json: &Value,
        each: impl FnMut(&Event, &[Item]),
    ) -> Result<(), AppError> {
        let events = match &mut self.chat {
            Some(chat) => chat.read(json, "delta")?,
            // An event of the gateway's own that is none of an answer's.
            None if json.get("type").is_none() => Vec::new(),
            None => vec![items_answer::parse(json)?],
        };
        self.take(events, each)
    }

    /// The stream is over, and `said_so` is whether `[DONE]` ended it. `each`
    /// is given the answer's last events, as [`Self::read`] gives them.
    ///
    /// **A stream that ended without saying it was over is a failed one**: a
    /// node and the gateway end theirs with `[DONE]`, and any other backend
    /// with that or a finish reason.
    pub(crate) fn end(
        &mut self,
        said_so: bool,
        each: impl FnMut(&Event, &[Item]),
    ) -> Result<(), AppError> {
        let events = match self.chat.take() {
            Some(chat) if said_so || chat.finish_reason.is_some() => {
                let (events, chat) = chat.end()?;
                self.chat = Some(chat);
                events
            }
            None if said_so => Vec::new(),
            _ => return Err(crate::whole_answer::stream_ended_unfinished()),
        };
        self.take(events, each)
    }

    /// The whole answer.
    pub(crate) fn finish(self) -> Result<WholeAnswer, AppError> {
        let answer = self.reader.finish()?;
        Ok(match self.chat {
            Some(chat) => WholeAnswer {
                answer,
                usage: chat.usage,
                filtered: chat.finish_reason.as_deref() == Some("content_filter"),
            },
            None => WholeAnswer::of_items(answer),
        })
    }

    fn take(
        &mut self,
        events: Vec<Event>,
        mut each: impl FnMut(&Event, &[Item]),
    ) -> Result<(), AppError> {
        for event in events {
            self.reader.take(event.clone())?;
            if self.reader.past_ceiling() {
                return Err(too_large());
            }
            each(&event, self.reader.items());
        }
        Ok(())
    }
}

impl WholeAnswer {
    pub(crate) fn of_items(answer: ItemsAnswer) -> Self {
        Self {
            usage: Some(answer.ending.usage),
            filtered: false,
            answer,
        }
    }

    /// The answer a whole chat completion `body` holds, which continued
    /// `begun`.
    pub(crate) fn of_completion(body: &Value, begun: Option<&Item>) -> Result<Self, AppError> {
        let mut reader = AnswerReader::new(Wire::Chat, begun, CHAT_MODEL);
        if let Some(chat) = &mut reader.chat {
            let events = chat.read(body, "message")?;
            reader.take(events, |_, _| {})?;
        }
        reader.end(true, |_, _| {})?;
        reader.finish()
    }
}

fn too_large() -> AppError {
    AppError::Network {
        message: "the model's answer is larger than this app reads".into(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Text {
    Reasoning,
    Said,
    /// What a model says of declining to answer, which a chat completion keeps
    /// apart from what it answers: a message of its own, after any text.
    Refused,
}

/// A chat completion's chunks, read into events.
struct ChatReader {
    created: bool,
    /// The item text is being added to.
    open: Option<Text>,
    /// The kind of the item the answer goes on with.
    resumed: Option<Text>,
    /// The next item's index.
    next: u32,
    calls: ToolCallAssembler,
    /// Tool calls that are no list of them.
    unusable_calls: Option<AppError>,
    /// What the chunks have said, under the answer's ceiling: fragments of
    /// calls are kept until the end, and nothing else counts them before.
    hold: AnswerHold,
    finish_reason: Option<String>,
    continuable: Option<bool>,
    usage: Option<Usage>,
}

impl ChatReader {
    fn new(begun: Option<&Item>) -> Self {
        Self {
            created: false,
            open: None,
            resumed: begun.map(|item| match item {
                Item::Reasoning { .. } => Text::Reasoning,
                _ => Text::Said,
            }),
            next: 0,
            calls: ToolCallAssembler::default(),
            unusable_calls: None,
            hold: AnswerHold::under(MAX_RESPONSE_BYTES),
            finish_reason: None,
            continuable: None,
            usage: None,
        }
    }

    /// The events that come before any text: an answer that goes on with an
    /// item starts with it, whatever is added to it.
    fn open(&mut self, out: &mut Vec<Event>) {
        if std::mem::replace(&mut self.created, true) {
            return;
        }
        out.push(Event::Created {
            id: String::new(),
            model: CHAT_MODEL.into(),
            input_tokens: 0,
            cached_tokens: 0,
        });
        if let Some(kind) = self.resumed {
            self.start(kind, out);
        }
    }

    /// Read a chunk, whose first choice's `member` is its `delta`, or the
    /// `message` of a whole completion. An error once the answer is larger
    /// than this app reads.
    fn read(&mut self, chunk: &Value, member: &str) -> Result<Vec<Event>, AppError> {
        let mut out = Vec::new();
        self.open(&mut out);
        if let Some(usage) = chunk.get("usage").and_then(usage) {
            self.usage = Some(usage);
        }
        if let Some(reason) = crate::choice_finish_reason(chunk) {
            self.finish_reason = Some(reason.to_string());
        }
        if let Some(continuable) = crate::choice_continuable(chunk) {
            self.continuable = Some(continuable);
        }
        let Some(said) = chunk["choices"].get(0).and_then(|c| c.get(member)) else {
            return Ok(out);
        };
        if !self.hold.take(said) {
            return Err(too_large());
        }
        let text = |name: &str| {
            said.get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        };
        // Two spellings of one text, which some relays both send.
        if let Some(text) = text("reasoning_content").or_else(|| text("reasoning")) {
            self.add(Text::Reasoning, text, &mut out);
        }
        if let Some(text) = text("content") {
            self.add(Text::Said, text, &mut out);
        }
        if let Some(text) = text("refusal") {
            self.add(Text::Refused, text, &mut out);
        }
        match said.get("tool_calls") {
            None | Some(Value::Null) => {}
            Some(Value::Array(calls)) => self.calls.push(calls),
            Some(_) => {
                self.unusable_calls
                    .get_or_insert_with(|| AppError::ToolLoop {
                        message: "the model's `tool_calls` are not a list".into(),
                    });
            }
        }
        Ok(out)
    }

    fn start(&mut self, kind: Text, out: &mut Vec<Event>) {
        out.push(Event::ItemStarted {
            index: self.next,
            item: match kind {
                Text::Reasoning => StartedItem::Reasoning,
                Text::Said | Text::Refused => StartedItem::Message,
            },
        });
        self.next += 1;
        self.open = Some(kind);
    }

    fn close(&mut self, out: &mut Vec<Event>) {
        if self.open.take().is_some() {
            out.push(Event::ItemDone {
                index: self.next - 1,
                phase: None,
            });
        }
    }

    fn add(&mut self, kind: Text, delta: &str, out: &mut Vec<Event>) {
        if self.open != Some(kind) {
            self.close(out);
            self.start(kind, out);
        }
        out.push(Event::ItemDelta {
            index: self.next - 1,
            delta: delta.to_string(),
            output_tokens: None,
        });
    }

    /// The events that end the answer: its tool calls, whole, and its end.
    fn end(mut self) -> Result<(Vec<Event>, Self), AppError> {
        let mut out = Vec::new();
        self.open(&mut out);
        self.close(&mut out);
        if let Some(error) = self.unusable_calls.take() {
            return Err(error);
        }
        for call in std::mem::take(&mut self.calls).finish()? {
            let index = self.next;
            self.next += 1;
            out.extend([
                Event::ItemStarted {
                    index,
                    item: StartedItem::FunctionCall {
                        call_id: call.id,
                        name: call.name,
                        namespace: None,
                    },
                },
                Event::ItemDelta {
                    index,
                    delta: call.arguments,
                    output_tokens: None,
                },
                Event::ItemDone { index, phase: None },
            ]);
        }
        let cut = crate::stopped_at_ceiling(self.finish_reason.as_deref());
        out.push(Event::Done {
            status: if cut {
                Status::Incomplete
            } else {
                Status::Completed
            },
            reason: cut.then_some(IncompleteReason::MaxOutputTokens),
            usage: self.usage.unwrap_or(Usage {
                input_tokens: 0,
                cached_tokens: 0,
                output_tokens: 0,
                reasoning_tokens: 0,
            }),
            continuable: self.continuable.filter(|_| cut),
            replay: None,
        });
        Ok((out, self))
    }
}

/// A chat completion's `usage`, where it counts both sides.
fn usage(usage: &Value) -> Option<Usage> {
    let count = |path: &str| {
        let count = usage.pointer(path)?.as_u64()?;
        Some(u32::try_from(count).unwrap_or(u32::MAX))
    };
    Some(Usage {
        input_tokens: count("/prompt_tokens")?,
        cached_tokens: count("/prompt_tokens_details/cached_tokens").unwrap_or(0),
        output_tokens: count("/completion_tokens")?,
        reasoning_tokens: count("/completion_tokens_details/reasoning_tokens").unwrap_or(0),
    })
}

#[cfg(test)]
mod tests;
