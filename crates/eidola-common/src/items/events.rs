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
        /// output items, sent back with the last one `incomplete`, resume it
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
    Message,
    Reasoning,
    FunctionCall {
        call_id: String,
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
    },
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
