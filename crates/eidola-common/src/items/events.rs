//! The events an answer is streamed as.
//!
//! `response.created` comes first. Each output item is then an `item.started`,
//! its text in `item.delta`s and an `item.done`, one item at a time and in
//! order; `response.done` ends the answer, and the gateway's `response.refund`
//! follows it. An answer that fails instead ends with the API's error object,
//! which has no `type` and is not one of these.
//!
//! Where a request continues its last item, output item 0 is that item: its
//! deltas carry only what is new, and its token lengths cover the whole of it.
//! An unfinished item is replaced instead: the client drops the one it sent, and
//! output item 0 is what it became, its text and lengths whole.
//!
//! # The unfinished item
//!
//! What a node owes an [`Item::Unfinished`](super::Item::Unfinished):
//!
//! - **When.** As the last output item, where a length ended the answer and the
//!   model's format takes one back
//!   ([`PromptFormat::continues_unfinished`](crate::prompt_rules::PromptFormat::continues_unfinished)).
//!   Never mid-stream, nor in an answer that ended any other way.
//! - **What.** Every token sampled since the last item given out, as text: the
//!   segment's opening tag too, and each control token by its name. A cut inside
//!   a message's or reasoning's text is that item's, as `incomplete`; the
//!   unfinished item begins with the segment's first control token and what the
//!   format writes before it, or in a header before any.
//! - **Empty.** Every item before it is finished and nothing has begun: a cut
//!   right after a call, or after the end of reasoning. Given out only where it
//!   makes the answer `continuable`.
//! - **Token lengths** count every token of the text, control tokens included: a
//!   request is priced by their number, and a declared prefix by the same. Where
//!   no control token stands between a message and the raw text after it, a token
//!   can hold some of both: the lengths of both up to the next control token are
//!   then the message's, and the raw text's begin there.
//! - **Taken back,** its control tokens are where the format's own grammar puts
//!   them in the text, and nowhere else. Whatever leaves the grammar is
//!   ordinary text, whatever it spells. Where that is not what was sampled, the
//!   answer is not `continuable`.
//!
//! # When an answer can no longer be continued
//!
//! [`Event::NotContinuable`] says so as soon as it is true, once, and **before
//! the event that makes it true**: everything ahead of it can be resumed from,
//! whether or not the stream lives to its end. It is sent for what never
//! passes:
//!
//! - bytes given out that are not UTF-8;
//! - a control token sampled where the format writes none, or one left out of
//!   the text;
//! - a tag spelled in ordinary tokens and read as the tag;
//! - reasoning that ended without its closing tag;
//! - a malformed block, or a call of a tool that was not declared, given out as
//!   text;
//! - a finished call that does not render back, from its name and arguments, to
//!   the text and control tokens it was sampled in: checked when the call
//!   closes, and said **before the call is given out**;
//! - whitespace dropped for good;
//! - text the format's tokenizer writes otherwise in a prompt, as one does that
//!   composes characters;
//! - an image placeholder completed, in a format that refuses one;
//! - text after calls that the format renders elsewhere.
//!
//! Never for what may pass while a node holds the text back: half a character,
//! tag or stop sequence, whitespace not yet decided, or no room left. At an
//! ending nothing passes any more, so held text that cannot be resumed is given
//! out after the event. So where a format takes an unfinished item back,
//! `continuable` is true exactly when a length ended the answer, this was never
//! said and there is room. Where a format takes none back, that holds as well,
//! and what only such an item could carry is said too: the first finished call,
//! and, where a length ends the answer, a call begun or reasoning that had just
//! ended. A format that never continues says it right after `response.created`,
//! and so does an answer that goes on with an item whose own text does not come
//! back.
//!
//! A client that lost the stream goes on from the last thing it can be sure of:
//! a run of calls at the end may be part of a block still being written, and is
//! whole only once a later item starts or the answer ends.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Phase, TokenLengths};

/// One event of an answer's stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ResponseEvent))]
#[serde(tag = "type")]
pub enum Event {
    /// The request was admitted.
    #[serde(rename = "response.created")]
    Created {
        id: String,
        /// The weights that answer, `sha256:<hex>`.
        model: String,
        /// The prompt's length.
        input_tokens: u32,
        /// How many of them the request declared cached, and were. What the prefix
        /// cache held beyond that is known only once the prompt is computed
        /// ([`Usage::cached_tokens`]).
        cached_tokens: u32,
    },
    #[serde(rename = "item.started")]
    ItemStarted { index: u32, item: StartedItem },
    /// More of an item's text: a call's is its `arguments`.
    #[serde(rename = "item.delta")]
    ItemDelta {
        index: u32,
        delta: String,
        /// The tokens generated so far. A node tells the gateway, which bills
        /// an answer that ends early by it and never passes it on.
        #[cfg_attr(feature = "openapi", schema(ignore))]
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_tokens: Option<u32>,
    },
    #[serde(rename = "item.done")]
    ItemDone {
        index: u32,
        /// A message's place in its turn.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<Phase>,
    },
    /// The answer cannot be continued from here on. What came before it can
    /// still be resumed from; what follows cannot. At most once.
    #[serde(rename = "response.not_continuable")]
    NotContinuable,
    /// The tokens generated so far, where no text came of them. Only a node
    /// sends it, to the gateway.
    #[serde(rename = "usage")]
    Usage { output_tokens: u32 },
    #[serde(rename = "response.done")]
    Done {
        status: Status,
        /// Why an `incomplete` answer stopped.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<IncompleteReason>,
        usage: Usage,
        /// Whether the answer can be continued, where a length ended it: the
        /// output items, sent back with a last message or reasoning
        /// `incomplete` and an unfinished item as it came, resume it
        /// exactly, by its text and its format's added tokens, and there is room
        /// to. Absent on any other ending.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        continuable: Option<bool>,
        /// Present where the output items, sent back as they were given out,
        /// are known to render to exactly the tokens that were generated, so a
        /// declared cached prefix may reach past them. An answer without one is
        /// sent back as its text, and may still be `continuable`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replay: Option<Replay>,
    },
    /// The request's refunds, and what was done to keep it private.
    #[serde(rename = "response.refund")]
    Refund {
        id: String,
        #[cfg_attr(feature = "openapi", schema(value_type = Object))]
        privacy: Value,
        #[cfg_attr(feature = "openapi", schema(value_type = Object))]
        verification: Value,
        /// One per spend, in the order the request presented them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        refunds: Vec<Refund>,
    },
}

/// The events a client is sent, for the gateway's schema: every [`Event`] but
/// `usage`.
#[cfg(feature = "openapi")]
pub struct ClientEvent;

#[cfg(feature = "openapi")]
impl utoipa::PartialSchema for ClientEvent {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        use utoipa::openapi::{RefOr, schema::Schema};
        let mut schema = Event::schema();
        if let RefOr::T(Schema::OneOf(events)) = &mut schema {
            events.items.retain(|event| {
                serde_json::to_value(event)
                    .is_ok_and(|event| event["properties"]["type"]["enum"][0] != "usage")
            });
        }
        schema
    }
}

#[cfg(feature = "openapi")]
impl utoipa::ToSchema for ClientEvent {
    fn name() -> std::borrow::Cow<'static, str> {
        Event::name()
    }

    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        Event::schemas(schemas);
    }
}

/// An output item as it starts, before any of its text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StartedItem {
    Message {
        /// Its place in its turn, where the model's format says so before the text: a
        /// message whose [`Event::ItemDone`] never came is sent back with it. The same
        /// as that event's. Absent where only what follows the message says, and of one
        /// that the request continues, which the client has.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<Phase>,
    },
    Reasoning,
    FunctionCall {
        call_id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
    },
    /// The raw text of a segment a length cut off: always the last item.
    Unfinished,
}

/// Whether the model ended its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ResponseStatus))]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Completed,
    Incomplete,
}

/// What stopped an answer the model had not ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum IncompleteReason {
    /// The request's `max_output_tokens`, or the most a node generates.
    MaxOutputTokens,
    /// The model's context window.
    Context,
}

/// An answer's token counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ResponseUsage))]
pub struct Usage {
    pub input_tokens: u32,
    /// Those of `input_tokens` the prefix cache held.
    pub cached_tokens: u32,
    pub output_tokens: u32,
    /// Those of `output_tokens` spent on reasoning.
    pub reasoning_tokens: u32,
}

/// What makes an answer's items render to the tokens that were generated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct Replay {
    /// For each output item, the `tokens` to send back with it, or `null`
    /// where its text alone encodes to them.
    pub tokens: Vec<Option<TokenLengths>>,
}

/// The refund of one spend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ResponseRefund))]
pub struct Refund {
    /// The base64url CBOR `Refund` message.
    pub refund: String,
    /// The issuer key that signed it.
    pub issuer_key_id: String,
}
