//! The wire contract of `POST /v1/responses`: a request as a list of items, and its
//! answer as the items it grows by (`eidola_common::items`, the one type the gateway and
//! its clients use).
//!
//! Unknown members are refused at every depth, and the rules over a parsed request
//! (`items::check`) are the ones the gateway refuses by before it verifies a spend. A node
//! adds its own: no `credentials` (the gateway's, never forwarded). Anything else is
//! refused, so the engine's own parameter surface is not reachable from outside. A
//! continuation (a last item whose `status` is `incomplete`) is part of the subset: its
//! prompt ends inside that item. So is a last item that is `unfinished`, in the formats that
//! take one: its prompt ends with that item's raw text, and the answer's first item is what
//! the text became.
//!
//! For the prompt formats written for chat messages the items are grouped into those
//! (`items::chat_messages`, the only grouping); Muse Glimmer 1.5's is rendered from the
//! items. The strict type only validates `tools`: what is rendered is their text in the
//! same body, parsed by the chat crate's order-preserving parser, because
//! `serde_json::Value` sorts object keys and rounds large integers, and the templates print
//! both (`eidola-engine-chat/AGENTS.md`).

use eidola_common::engine_protocol::{CachedPrefix, ContinueField, ToolChoice};
use eidola_common::items::events::{Event, StartedItem};
use eidola_common::items::{
    self, ChatMessage, Content, FunctionCall, Item, Phase, Request, Role, TokenLengths,
};
use eidola_common::prompt_rules::ReasoningEffort;
use eidola_engine::engine::FinishReason;
use eidola_engine::secret::CacheKey;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_engine_chat::muse::Part;
use eidola_engine_chat::replay::{Lengths, Slot, TurnLengths, run_lengths};
use eidola_engine_chat::{ChatDelta, ToolCall};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::error::ApiError;
use crate::pipeline::{Decoder, Step};

/// Most stop sequences a request may carry, and the longest one in UTF-8 bytes. Stop
/// sequences are delimiters (`"\n\n"`, `"Observation:"`, an end marker); Eidola's own
/// chat path sends none, and its local proxy relays only what a local caller sets. The
/// byte cap is far above any delimiter while bounding the matcher
/// (`pipeline::StopMatcher`, a pattern copy plus a `usize` table per byte, plus the
/// held-back text) to a few kilobytes per request, so a body cannot turn its 32 MiB into
/// hundreds of MiB of matcher state. Both live in `eidola_common::engine_protocol` with
/// the rest of the subset's rules, which the gateway applies before routing.
pub use eidola_common::engine_protocol::{MAX_STOP_BYTES, MAX_STOP_SEQUENCES};

// The shared rule refuses string arguments nested deeper than the chat formats decode
// (`check_tool_call_arguments`), so it must know their decoder's bound.
const _: () = assert!(
    chat_json::MAX_DEPTH == eidola_common::engine_protocol::MAX_ENCODED_JSON_DEPTH,
    "the shared depth bound of decoded arguments is the chat parser's"
);

/// A request that passed every check that needs no model: what the pipeline runs.
pub struct ValidRequest {
    /// The conversation.
    pub items: Vec<Item>,
    /// The tools, their key order and number spelling as sent.
    pub tools: Option<Json>,
    /// Whether tool calls are parsed out of the output (`tools` given and `tool_choice`
    /// not `"none"`).
    pub parse_tools: bool,
    pub max_output_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// The client's `top_k` (0 for every token), or `None` for the model's default.
    pub top_k: Option<u32>,
    /// The client's `min_p`, or `None` for none.
    pub min_p: Option<f32>,
    /// The client's seed (`eidola_common::items::Seed`), or `None` for a fresh random one. The
    /// struct's `Debug` prints none of its fields.
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub cache_key: Option<CacheKey>,
    /// The final message's field the prompt continues, or `None` for a new assistant
    /// turn.
    pub continuation: Option<ContinueField>,
    /// The declared cached prefix, checked against the tokenized prompt and then by the
    /// engine at admission.
    pub cached_prefix: Option<CachedPrefix>,
    /// Which the model's prompt format renders (`prompt_rules::thinking`).
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl ValidRequest {
    /// Whether the request ends with an unfinished item.
    pub fn ends_unfinished(&self) -> bool {
        matches!(self.items.last(), Some(Item::Unfinished { .. }))
    }
}

impl std::fmt::Debug for ValidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ValidRequest(<content>)")
    }
}

/// The most text a request's tools may have for its answer to be checked against them
/// (`crate::replay`), as it was sent: it is kept until the answer ends, beside what every live
/// request keeps (`engine_deployment::live_request_bytes`).
pub const CHECKED_TOOLS_BYTES: usize = 256 << 10;

/// What of a request its answer's check needs once the answer ends.
pub struct AnswerOf {
    /// The tools shown to the model, as they were sent ([`chat_tools`]); `Err` where they are more than
    /// [`CHECKED_TOOLS_BYTES`], and the answer is not checked.
    pub tools: Result<Option<String>, TooLarge>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The item the answer continues, as the request sent it but for its `status` and
    /// `tokens`.
    pub continued: Option<Item>,
    /// Where the answer goes on from an unfinished item, the items of its turn before that
    /// one.
    pub before: Option<Vec<Item>>,
}

/// More than is kept.
#[derive(Clone, Copy, Debug)]
pub struct TooLarge;

/// Parses and validates a request body for the model `model_id`. Refusals happen here,
/// before anything is rendered, tokenized or scheduled.
pub fn parse_request(body: &[u8], model_id: &str) -> Result<(ValidRequest, AnswerOf), ApiError> {
    // The value count and depth first, with nothing allocated: the parses below allocate
    // per value, and the host-memory budget per request counts at most
    // `MAX_REQUEST_JSON_VALUES` of them.
    let shape = eidola_common::engine_protocol::check_request_json(body)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let mut req: Request = serde_json::from_slice(body).map_err(ApiError::from_serde)?;
    if req.model != model_id {
        return Err(ApiError::ModelNotFound);
    }
    // The spends paid the gateway; one that reaches a node was not sent by it.
    if req.credentials.is_some() {
        return Err(ApiError::invalid(NO_CREDENTIALS));
    }
    // The rules the gateway refuses by before any spend.
    let subset = items::check(&req, shape.values)
        .map_err(|refusal| ApiError::invalid(refusal.error.to_string()))?;
    // The shared key type scrubs itself whenever it is dropped, an early return
    // included; its bytes become the engine's own scrubbed key here.
    let cache_key = req.cache_key.take().map(|key| {
        let mut bytes = *key.as_bytes();
        CacheKey::from_buffer(&mut bytes)
    });
    let cached_prefix: Option<CachedPrefix> = req.cached_prefix.map(|p| p.0);
    let stop = req.stop.take().map(|s| s.into_vec()).unwrap_or_default();
    // `"none"` withholds the tools from the prompt, so the model is never offered one it
    // may not call, and there is nothing to parse either (this changes the prompt, and
    // with it the reusable cache prefix, relative to the same request under "auto").
    let shown = subset.tool_choice == ToolChoice::Auto && req.tools.is_some();

    // What the answer's check renders with it, where that is one message: the running
    // answer's items before the unfinished one.
    let before = match req.input.split_last() {
        Some((Item::Unfinished { .. }, before)) => {
            let messages = items::chat_messages(before);
            let answer = messages
                .last()
                .filter(|message| message.role == items::ChatRole::Assistant)
                .map_or(before.len(), |message| message.first_item);
            Some(before[answer..].to_vec())
        }
        _ => None,
    };
    let continued = subset.continuation.and_then(|_| {
        let mut item = req.input.last()?.clone();
        match &mut item {
            Item::Message { status, tokens, .. } | Item::Reasoning { status, tokens, .. } => {
                (*status, *tokens) = (None, None);
            }
            Item::FunctionCall { .. }
            | Item::FunctionCallOutput { .. }
            | Item::Unfinished { .. } => {}
        }
        Some(item)
    });
    let request = ValidRequest {
        items: req.input,
        tools: None,
        parse_tools: false,
        max_output_tokens: req.max_output_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k.map(|k| k.get()),
        min_p: req.min_p,
        seed: req.seed.map(|s| s.get()),
        stop,
        cache_key,
        continuation: subset.continuation,
        cached_prefix,
        reasoning_effort: req.reasoning_effort,
    };
    // The strict tools have said all they can: they are dropped before the second parse,
    // so the two are never held at once.
    drop(req.tools);
    let sent = if shown { tools_text(body)? } else { None };
    let tools = sent.map(chat_tools).transpose()?;
    let answer = AnswerOf {
        tools: match sent {
            Some(text) if text.len() > CHECKED_TOOLS_BYTES => Err(TooLarge),
            text => Ok(text.map(str::to_string)),
        },
        reasoning_effort: request.reasoning_effort,
        continued,
        before,
    };
    let parse_tools = tools
        .as_ref()
        .and_then(Json::as_array)
        .is_some_and(|tools| !tools.is_empty());
    Ok((
        ValidRequest {
            tools,
            parse_tools,
            ..request
        },
        answer,
    ))
}

const NO_CREDENTIALS: &str = "a node takes no credentials: they pay the gateway";

fn member(name: &str, value: Json) -> (String, Json) {
    (name.to_string(), value)
}

fn text(text: &str) -> Json {
    Json::Str(text.to_string())
}

/// A message as the chat templates are given one (`ChatMessage::to_value`, in the type the
/// renderers read).
fn message(message: &ChatMessage<'_>) -> Json {
    let content = match message.content {
        None => Json::Null,
        Some(Content::Text(content)) => text(content),
        Some(Content::Parts(parts)) => Json::Array(
            parts
                .iter()
                .map(|part| {
                    Json::Object(vec![
                        member("type", text("text")),
                        member("text", text(&part.text)),
                    ])
                })
                .collect(),
        ),
    };
    let mut members = vec![
        member("role", text(message.role.as_str())),
        member("content", content),
    ];
    if let Some(reasoning) = message.reasoning {
        members.push(member("reasoning_content", text(reasoning)));
    }
    if let Some(call_id) = message.call_id {
        members.push(member("tool_call_id", text(call_id)));
    }
    if !message.calls.is_empty() {
        let calls = message.calls.iter().map(call).collect();
        members.push(member("tool_calls", Json::Array(calls)));
    }
    Json::Object(members)
}

/// The assistant's message where an unfinished item is the first of its turn.
pub(crate) fn nothing_said() -> Json {
    Json::Object(vec![
        member("role", text(items::ChatRole::Assistant.as_str())),
        member("content", Json::Null),
    ])
}

fn call(call: &FunctionCall<'_>) -> Json {
    let mut members = vec![
        member("id", text(call.call_id)),
        member("type", text("function")),
        member(
            "function",
            Json::Object(vec![
                member("name", text(call.name)),
                member("arguments", text(call.arguments)),
            ]),
        ),
    ];
    if let Some(namespace) = call.namespace {
        members.push(member("namespace", text(namespace)));
    }
    Json::Object(members)
}

/// A request's items as the chat formats take them.
pub struct Chat {
    /// The messages the prompt formats are written for.
    pub messages: Json,
    /// The token lengths of each assistant message, in order
    /// (`eidola_engine_chat::replay`).
    pub turns: Vec<TurnLengths>,
    /// The raw text of the unfinished item the request ends with. The last of `messages`
    /// is then the assistant's it goes on from, which may say nothing.
    pub unfinished: Option<String>,
}

pub fn conversation(mut items: Vec<Item>) -> Chat {
    let grouped = items::chat_messages(&items);
    let mut turns = turn_lengths(&grouped, &items);
    let answers = grouped
        .last()
        .is_some_and(|message| message.role == items::ChatRole::Assistant);
    let mut messages: Vec<Json> = grouped.iter().map(message).collect();
    let mut unfinished = None;
    if let Some(Item::Unfinished { content, tokens }) = items.pop() {
        if !answers {
            messages.push(nothing_said());
            turns.push(TurnLengths::default());
        }
        if let Some(turn) = turns.last_mut() {
            turn.unfinished = tokens.and_then(|tokens| run_lengths(tokens.iter()));
        }
        unfinished = Some(content);
    }
    Chat {
        messages: Json::Array(messages),
        turns,
        unfinished,
    }
}

/// The conversation `input` is, as the messages the chat templates are given.
pub(crate) fn chat_messages(input: &[Item]) -> Vec<Json> {
    items::chat_messages(input).iter().map(message).collect()
}

/// The token lengths of each assistant message in `messages`, from the items it was
/// grouped from. Lengths no token has are as good as none.
fn turn_lengths(messages: &[ChatMessage<'_>], input: &[Item]) -> Vec<TurnLengths> {
    let given = |item: usize| -> Option<Lengths> { run_lengths(input.get(item)?.tokens()?.iter()) };
    messages
        .iter()
        .filter(|message| message.role == items::ChatRole::Assistant)
        .map(|message| {
            let content = message.first_item + usize::from(message.reasoning.is_some());
            let calls = content + usize::from(message.content.is_some());
            TurnLengths {
                reasoning: message.reasoning.and_then(|_| given(message.first_item)),
                content: message.content.and_then(|_| given(content)),
                calls: (calls..calls + message.calls.len()).map(given).collect(),
                unfinished: None,
            }
        })
        .collect()
}

/// The text of the body's `tools`, where it stands in the body: nothing else is copied or
/// read into a tree.
fn tools_text(body: &[u8]) -> Result<Option<&str>, ApiError> {
    #[derive(Deserialize)]
    struct Tools<'a> {
        #[serde(borrow)]
        tools: Option<&'a RawValue>,
    }
    let body: Tools<'_> = serde_json::from_slice(body).map_err(ApiError::from_serde)?;
    Ok(body.tools.map(RawValue::get))
}

/// A request's `tools` as a chat format is shown them (`Tool::to_chat`), every member in
/// the order it was sent in.
pub(crate) fn chat_tools(text: &str) -> Result<Json, ApiError> {
    match chat_json::parse(text) {
        Ok(Json::Array(tools)) => Ok(Json::Array(tools.into_iter().map(chat_tool).collect())),
        _ => Err(ApiError::invalid("tools is not an array of JSON")),
    }
}

fn chat_tool(tool: Json) -> Json {
    let Json::Object(mut function) = tool else {
        return tool;
    };
    let mut tool = vec![member("type", text("function"))];
    function.retain(|(name, _)| name != "type");
    if let Some(at) = function.iter().position(|(name, _)| name == "namespace") {
        tool.push(function.remove(at));
    }
    tool.push(member("function", Json::Object(function)));
    Json::Object(tool)
}

/// An answer's items as they are given out, and the events that say so.
///
/// One item is open at a time. Text goes out as soon as it is read; only an item's end
/// waits, for what comes after it says whether it was the answer.
#[derive(Default)]
pub struct Answer {
    /// The items so far; the last is open unless it is a call, which comes whole.
    items: Vec<Item>,
    /// The last item is open.
    open: bool,
}

impl Answer {
    /// An answer to a request that continues `item`: it is the first output item, and
    /// starts before anything new is read.
    pub fn continuing(mut item: Item, events: &mut Vec<Event>) -> Answer {
        let mut answer = Answer::default();
        // What it was as far as it went: more may follow it now.
        if let Item::Message { phase, .. } = &mut item {
            *phase = None;
        }
        answer.start(item, events);
        answer
    }

    /// Gives out what the answer starts with, before its first step.
    pub fn open(&mut self, decoder: &mut Decoder, events: &mut Vec<Event>) {
        self.give(decoder.opening(), events);
    }

    /// The items given out, each with the whole of its text.
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// Takes them, once the answer has ended.
    pub fn into_items(self) -> Vec<Item> {
        self.items
    }

    /// Opens `item`, of whose text nothing is given out.
    fn start(&mut self, item: Item, events: &mut Vec<Event>) {
        // What is unfinished after a message is a call.
        let called = matches!(item, Item::FunctionCall { .. } | Item::Unfinished { .. });
        self.close(Some(phase_before(called)), events);
        let started = match &item {
            Item::Message { phase, .. } => StartedItem::Message { phase: *phase },
            Item::Reasoning { .. } => StartedItem::Reasoning,
            Item::FunctionCall {
                call_id,
                name,
                namespace,
                ..
            } => StartedItem::FunctionCall {
                call_id: call_id.clone(),
                name: name.clone(),
                namespace: namespace.clone(),
            },
            Item::Unfinished { .. } => StartedItem::Unfinished,
            Item::FunctionCallOutput { .. } => return,
        };
        events.push(Event::ItemStarted {
            index: self.items.len() as u32,
            item: started,
        });
        self.items.push(item);
        self.open = true;
    }

    /// Ends the open item, a message as `said`.
    fn close(&mut self, said: Option<Phase>, events: &mut Vec<Event>) {
        if !std::mem::take(&mut self.open) {
            return;
        }
        let index = self.items.len().saturating_sub(1) as u32;
        let phase = match self.items.last_mut() {
            Some(Item::Message { phase, .. }) => {
                *phase = said;
                said
            }
            _ => None,
        };
        events.push(Event::ItemDone { index, phase });
    }

    /// Reads what one engine event generated, a token at a time: the events are then the
    /// same however the engine grouped its steps, and [`Event::NotContinuable`] is just
    /// before what makes it true.
    pub fn read(
        &mut self,
        decoder: &mut Decoder,
        tokens: &[u32],
        finish: Option<FinishReason>,
        events: &mut Vec<Event>,
    ) -> Result<Step, ApiError> {
        let (last, before) = match tokens.split_last() {
            // An end-of-sequence token is read as the end it is. Any other ending comes
            // after the last token, whose own text may be resumed from though what the
            // ending gives out is not.
            Some((last, before)) if finish == Some(FinishReason::Stop) => {
                (std::slice::from_ref(last), before)
            }
            _ => (&[][..], tokens),
        };
        for token in before {
            let step = self.give(decoder.push(std::slice::from_ref(token), None)?, events);
            if step.finish.is_some() {
                return Ok(step);
            }
        }
        Ok(self.give(decoder.push(last, finish)?, events))
    }

    /// Gives out what `step` read, and first that the answer can no longer be continued
    /// where that makes it so; the rest of the step.
    fn give(&mut self, mut step: Step, events: &mut Vec<Event>) -> Step {
        if step.not_continuable {
            events.push(Event::NotContinuable);
        }
        self.push(std::mem::take(&mut step.delta), events);
        self.take(std::mem::take(&mut step.parts), events);
        if let Some(raw) = step.unfinished.take() {
            let item = Item::Unfinished {
                content: String::new(),
                tokens: None,
            };
            self.start(item, events);
            if !raw.is_empty() {
                self.text(raw, events);
            }
            self.close(None, events);
        }
        step
    }

    /// Gives out `parts`, which begin and end their items themselves.
    fn take(&mut self, parts: Vec<Part>, events: &mut Vec<Event>) {
        for part in parts {
            match part {
                Part::Reasoning => self.start(reasoning(), events),
                Part::Message(phase) => self.start(said(phase), events),
                Part::Text(text) => self.text(text, events),
                Part::End(phase) => self.close(phase, events),
                Part::Call { call, namespace } => self.call(call, namespace, events),
            }
        }
    }

    /// Gives out `delta`, which the answer's next token gave: its text, in the order a
    /// turn has it.
    pub fn push(&mut self, delta: ChatDelta, events: &mut Vec<Event>) {
        if !delta.reasoning_content.is_empty() {
            if !(self.open && matches!(self.items.last(), Some(Item::Reasoning { .. }))) {
                self.start(reasoning(), events);
            }
            self.text(delta.reasoning_content, events);
        }
        if !delta.content.is_empty() {
            if !(self.open && matches!(self.items.last(), Some(Item::Message { .. }))) {
                self.start(said(None), events);
            }
            self.text(delta.content, events);
        }
        for call in delta.tool_calls {
            self.call(call, None, events);
        }
    }

    fn call(&mut self, call: ToolCall, namespace: Option<String>, events: &mut Vec<Event>) {
        let ToolCall {
            id,
            name,
            arguments,
            ..
        } = call;
        self.start(
            Item::FunctionCall {
                call_id: id,
                name,
                arguments: String::new(),
                namespace,
                tokens: None,
            },
            events,
        );
        self.text(arguments, events);
        self.close(None, events);
    }

    /// More of the open item's text, joined to what the same step already gave of it.
    fn text(&mut self, delta: String, events: &mut Vec<Event>) {
        let index = self.items.len().saturating_sub(1) as u32;
        if let Some(
            Item::Reasoning { content, .. }
            | Item::Unfinished { content, .. }
            | Item::FunctionCall {
                arguments: content, ..
            }
            | Item::Message {
                content: Content::Text(content),
                ..
            },
        ) = self.items.last_mut()
        {
            content.push_str(&delta);
        }
        match events.last_mut() {
            Some(Event::ItemDelta {
                index: last,
                delta: text,
                ..
            }) if *last == index => text.push_str(&delta),
            _ => events.push(Event::ItemDelta {
                index,
                delta,
                output_tokens: None,
            }),
        }
    }

    /// Ends the answer.
    pub fn finish(&mut self, events: &mut Vec<Event>) {
        self.close(Some(phase_before(false)), events);
    }
}

/// What a chat format's message is: said on the way where a call follows it.
fn phase_before(called: bool) -> Phase {
    if called {
        Phase::Commentary
    } else {
        Phase::FinalAnswer
    }
}

/// Reasoning with no text yet.
fn reasoning() -> Item {
    Item::Reasoning {
        content: String::new(),
        status: None,
        tokens: None,
    }
}

/// A message with no text yet, and its phase where that is known.
fn said(phase: Option<Phase>) -> Item {
    Item::Message {
        role: Role::Assistant,
        content: Content::Text(String::new()),
        phase,
        status: None,
        tokens: None,
    }
}

/// Which of their one assistant message's texts each of `items` is, or the raw text after
/// them.
pub(crate) fn slots(items: &[Item]) -> Vec<Slot> {
    let mut calls = 0;
    items
        .iter()
        .map(|item| match item {
            Item::Reasoning { .. } => Slot::Reasoning,
            Item::Message { .. } | Item::FunctionCallOutput { .. } => Slot::Content,
            Item::FunctionCall { .. } => {
                calls += 1;
                Slot::Call(calls - 1)
            }
            Item::Unfinished { .. } => Slot::Unfinished,
        })
        .collect()
}

/// The lengths to send back with each of the items that are `slots`. `None` where a text
/// that is no item (an empty reasoning split some other way) has some: nothing carries
/// them.
pub(crate) fn item_lengths(
    slots: &[Slot],
    lengths: Vec<(Slot, Lengths)>,
) -> Option<Vec<Option<TokenLengths>>> {
    let mut tokens = vec![None; slots.len()];
    for (slot, run) in lengths {
        let at = slots.iter().position(|held| *held == slot)?;
        tokens[at] = Some(TokenLengths::from_lengths(
            run.into_iter().map(usize::from),
        )?);
    }
    Some(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    fn body(extra: &str) -> String {
        let asks = r#"{"type":"message","role":"user","content":"hi"}"#;
        format!(r#"{{"model":"m","input":[{asks}]{extra}}}"#)
    }

    fn parse(body: &str) -> Result<ValidRequest, ApiError> {
        parse_request(body.as_bytes(), "m").map(|(request, _)| request)
    }

    /// A field after `cache_key` failing to parse refuses the request as invalid (the
    /// shared key type scrubs its text and bytes whenever it is dropped).
    #[test]
    fn a_failure_after_the_cache_key_is_invalid() {
        for body in [
            format!(r#"{{"cache_key":"{KEY}","model":5}}"#),
            format!(r#"{{"cache_key":"{KEY}","unknown":1}}"#),
            format!(
                r#"{{"cache_key":"{KEY}","input":[{{"type":"message","role":"nobody","content":""}}]}}"#
            ),
            format!(r#"{{"cache_key":"{KEY}","cache_key":"{KEY}"}}"#),
        ] {
            let e = parse(&body).unwrap_err();
            assert!(matches!(e, ApiError::InvalidRequest(_)), "{body}: {e}");
        }
    }

    #[test]
    fn a_decoded_cache_key_reaches_the_request() {
        let req = parse(&body(&format!(r#","cache_key":"{KEY}""#))).unwrap();
        assert!(req.cache_key.is_some());
        for bad in ["AAAA", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB"] {
            let e = parse(&body(&format!(r#","cache_key":"{bad}""#)));
            assert!(matches!(e, Err(ApiError::InvalidRequest(_))), "{bad}");
        }
    }

    /// The gateway never forwards the spends that paid it, so a node refuses a request
    /// that carries any, and every member at any depth the shared type does not name.
    #[test]
    fn credentials_and_unknown_members_are_refused() {
        let refund_key = "ab".repeat(32);
        for extra in [
            format!(r#","credentials":[{{"token":"AAAA","refund_key":"{refund_key}"}}]"#),
            r#","credentials":[]"#.to_string(),
            r#","seed":-1"#.to_string(),
            r#","n":1"#.to_string(),
            r#","stream":true"#.to_string(),
            r#","tools":[{"type":"function","name":"f","x":1}]"#.to_string(),
            r#","tools":[{"type":"function","name":"f","strict":true}]"#.to_string(),
        ] {
            let e = parse(&body(&extra));
            assert!(matches!(e, Err(ApiError::InvalidRequest(_))), "{extra}");
        }
        let call =
            r#"{"type":"function_call","call_id":"c","name":"f","arguments":"{}","index":0}"#;
        let text = format!(r#"{{"model":"m","input":[{call}]}}"#);
        assert!(parse(&text).is_err());
        assert!(parse(&text.replace(r#","index":0"#, "")).is_ok());
    }

    /// A seed reaches the pipeline as the integer sent; none asks for a random one.
    #[test]
    fn a_seed_reaches_the_request() {
        let req = parse(&body(r#","seed":9223372036854775807"#)).unwrap();
        assert_eq!(req.seed, Some(i64::MAX as u64));
        assert_eq!(parse(&body("")).unwrap().seed, None);
        let null = parse(&body(r#","seed":null"#)).unwrap();
        assert_eq!(null.seed, None);
    }

    /// `top_k` and `min_p` reach the pipeline as sent, `top_k` -1 as 0 (every token);
    /// none leaves each to the model's default.
    #[test]
    fn top_k_and_min_p_reach_the_request() {
        let req = parse(&body(r#","top_k":7,"min_p":0.25"#)).unwrap();
        assert_eq!((req.top_k, req.min_p), (Some(7), Some(0.25)));
        let req = parse(&body(r#","top_k":-1,"min_p":0"#)).unwrap();
        assert_eq!((req.top_k, req.min_p), (Some(0), Some(0.0)));
        let req = parse(&body(r#","top_k":null,"min_p":null"#)).unwrap();
        assert_eq!((req.top_k, req.min_p), (None, None));
        let req = parse(&body("")).unwrap();
        assert_eq!((req.top_k, req.min_p), (None, None));
        for refused in [r#","top_k":-2"#, r#","top_k":4.5"#, r#","min_p":1.5"#] {
            assert!(parse(&body(refused)).is_err(), "{refused}");
        }
    }

    /// The shared sampling rule, which the gateway refuses by before any
    /// spend, refuses exactly what the engine's own sampler would.
    #[test]
    fn the_shared_sampling_rule_is_the_samplers() {
        let values = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            0.5,
            1.0,
            1.0 + f32::EPSILON,
            2.0,
        ];
        for temperature in values {
            for top_p in values {
                for min_p in values {
                    let shared = eidola_common::engine_protocol::check_sampling(
                        Some(temperature),
                        Some(top_p),
                        Some(min_p),
                    )
                    .is_ok();
                    let sampler = eidola_engine::sampling::SamplingParams::new(
                        temperature,
                        0,
                        top_p,
                        min_p,
                        0,
                    )
                    .is_ok();
                    assert_eq!(
                        shared, sampler,
                        "temperature {temperature}, top_p {top_p}, min_p {min_p}"
                    );
                }
            }
        }
        // Every `top_k` the request type reads, the sampler takes.
        for top_k in [0, 1, u32::MAX] {
            assert!(eidola_engine::sampling::SamplingParams::new(1.0, top_k, 1.0, 0.0, 0).is_ok());
        }
    }

    /// A body the gateway padded to its size bucket (`engine_wire_body`; trailing
    /// spaces to `stream_shape::request_bucket`) reads as the body it pads.
    #[test]
    fn a_padded_body_reads_as_the_body_it_pads() {
        let body = format!(
            r#"{{"model":"m","input":[{{"type":"message","role":"user","content":"hi"}}],"tools":[{{"type":"function","name":"f","parameters":{{"b":1,"a":2}}}}],"max_output_tokens":16,"cache_key":"{KEY}"}}"#
        );
        let size = eidola_common::stream_shape::request_bucket(
            body.len(),
            eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES,
        );
        let mut padded = body.clone().into_bytes();
        padded.resize(size, b' ');
        assert!(padded.len() > body.len());

        let plain = parse(&body).unwrap();
        let read = parse_request(&padded, "m").unwrap().0;
        assert_eq!(read.items, plain.items);
        assert_eq!(read.tools, plain.tools);
        assert_eq!(read.max_output_tokens, plain.max_output_tokens);
        assert_eq!(read.cache_key.is_some(), plain.cache_key.is_some());
    }
}
