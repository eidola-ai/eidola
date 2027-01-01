//! A request as a list of items, and its answer as the items it grows by: the wire
//! contract of `POST /v1/responses` (`eidola_common::items`, the one type the gateway and
//! its clients use).
//!
//! The items are grouped into the chat messages the prompt formats are written for
//! (`items::chat_messages`, the only grouping) and rendered by the same renderers as a
//! chat request, so a conversation is the same prompt by either route. The strict type
//! only validates `tools`: what is rendered is their text in the same body, parsed by the
//! chat crate's order-preserving parser.

use eidola_common::engine_protocol::{CachedPrefix, ToolChoice};
use eidola_common::items::events::{Event, StartedItem};
use eidola_common::items::{
    self, ChatMessage, Content, FunctionCall, Item, Phase, Request, Role, TokenLengths,
};
use eidola_common::prompt_rules::ReasoningEffort;
use eidola_engine::secret::CacheKey;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_engine_chat::replay::{Lengths, Slot, TurnLengths, run_lengths};
use eidola_engine_chat::{ChatDelta, ToolCall};
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::api::ValidRequest;
use crate::error::ApiError;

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
}

/// More than is kept.
#[derive(Clone, Copy, Debug)]
pub struct TooLarge;

/// Parses and validates a request body for the model `model_id`, as
/// [`crate::api::parse_request`] does a chat request.
pub fn parse_request(body: &[u8], model_id: &str) -> Result<(ValidRequest, AnswerOf), ApiError> {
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
    let cache_key = req.cache_key.take().map(|key| {
        let mut bytes = *key.as_bytes();
        CacheKey::from_buffer(&mut bytes)
    });
    let cached_prefix: Option<CachedPrefix> = req.cached_prefix.map(|p| p.0);
    let stop = req.stop.take().map(|s| s.into_vec()).unwrap_or_default();
    // `"none"` withholds the tools from the prompt, so there is nothing to parse either.
    let shown = subset.tool_choice == ToolChoice::Auto && req.tools.is_some();

    let (messages, turns) = {
        let messages = items::chat_messages(&req.input);
        let turns = turn_lengths(&messages, &req.input);
        (Json::Array(messages.iter().map(message).collect()), turns)
    };
    let continued = subset.continuation.and_then(|_| {
        let mut item = req.input.pop()?;
        match &mut item {
            Item::Message { status, tokens, .. } | Item::Reasoning { status, tokens, .. } => {
                (*status, *tokens) = (None, None);
            }
            Item::FunctionCall { .. } | Item::FunctionCallOutput { .. } => {}
        }
        Some(item)
    });
    let request = ValidRequest {
        messages,
        tools: None,
        parse_tools: false,
        max_completion_tokens: req.max_output_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k.map(|k| k.get()),
        min_p: req.min_p,
        seed: req.seed.map(|s| s.get()),
        stop,
        cache_key,
        continuation: subset.continuation,
        cached_prefix,
        enable_thinking: None,
        reasoning_effort: req.reasoning_effort,
        turns,
    };
    // The strict tree is dropped before the second parse, as in `api`, and that parse is
    // of the tools alone.
    drop(req);
    let sent = if shown { tools_text(body)? } else { None };
    let tools = sent.map(chat_tools).transpose()?;
    let answer = AnswerOf {
        tools: match sent {
            Some(text) if text.len() > CHECKED_TOOLS_BYTES => Err(TooLarge),
            text => Ok(text.map(str::to_string)),
        },
        reasoning_effort: request.reasoning_effort,
        continued,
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

/// A message as a chat request's JSON has it (`ChatMessage::to_value`, in the type the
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

/// The conversation `input` is, as a chat request's `messages`.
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
    pub fn continuing(item: Item, events: &mut Vec<Event>) -> Answer {
        let mut answer = Answer::default();
        answer.start(item, events);
        answer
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
        self.close(matches!(item, Item::FunctionCall { .. }), events);
        let started = match &item {
            Item::Message { .. } => StartedItem::Message,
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
            Item::FunctionCallOutput { .. } => return,
        };
        events.push(Event::ItemStarted {
            index: self.items.len() as u32,
            item: started,
        });
        self.items.push(item);
        self.open = true;
    }

    /// Ends the open item: `called` if a call follows it.
    fn close(&mut self, called: bool, events: &mut Vec<Event>) {
        if !std::mem::take(&mut self.open) {
            return;
        }
        let index = self.items.len().saturating_sub(1) as u32;
        let phase = match self.items.last_mut() {
            Some(Item::Message { phase, .. }) => {
                *phase = Some(if called {
                    Phase::Commentary
                } else {
                    Phase::FinalAnswer
                });
                *phase
            }
            _ => None,
        };
        events.push(Event::ItemDone { index, phase });
    }

    /// Gives out `delta`, which the answer's next token gave: its text, in the order a
    /// turn has it.
    pub fn push(&mut self, delta: ChatDelta, events: &mut Vec<Event>) {
        if !delta.reasoning_content.is_empty() {
            if !(self.open && matches!(self.items.last(), Some(Item::Reasoning { .. }))) {
                self.start(
                    Item::Reasoning {
                        content: String::new(),
                        status: None,
                        tokens: None,
                    },
                    events,
                );
            }
            self.text(delta.reasoning_content, events);
        }
        if !delta.content.is_empty() {
            if !(self.open && matches!(self.items.last(), Some(Item::Message { .. }))) {
                self.start(
                    Item::Message {
                        role: Role::Assistant,
                        content: Content::Text(String::new()),
                        phase: None,
                        status: None,
                        tokens: None,
                    },
                    events,
                );
            }
            self.text(delta.content, events);
        }
        for call in delta.tool_calls {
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
                    namespace: None,
                    tokens: None,
                },
                events,
            );
            self.text(arguments, events);
            self.close(false, events);
        }
    }

    /// More of the open item's text, joined to what the same step already gave of it.
    fn text(&mut self, delta: String, events: &mut Vec<Event>) {
        let index = self.items.len().saturating_sub(1) as u32;
        if let Some(
            Item::Reasoning { content, .. }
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
        self.close(false, events);
    }
}

/// Which of their one assistant message's texts each of `items` is.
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
