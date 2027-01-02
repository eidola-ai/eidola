//! `POST /v1/chat/completions`: the Chat Completions API, translated to and
//! from items, for the tools that speak nothing newer.
//!
//! [`read`] turns a caller's body into a [`ProxyRequest`], and [`Writer`] an
//! answer's items into the API's completion and its stream of chunks. A value
//! that would change the answer and that no route honors ([`NOT_HONORED`]) is
//! refused; what a route can answer without is left out and noted
//! ([`ProxyRequest::left_out`]).
//!
//! # Reading the conversation
//!
//! - The `system` and `developer` messages a conversation opens with are one
//!   system message; a later one stays where it is.
//! - An assistant's message is up to three kinds of item, in the order every
//!   prompt format has them: its `reasoning_content` (or `reasoning`, as some
//!   servers name it), its `content`, and its `tool_calls`.
//! - The API has no place for a message's phase, so it is worked out
//!   ([`super::reading::place_phases`]) within each message: a text whose calls
//!   are in the next message is a message of its own, as it was sent.
//! - An image or a file becomes a note in its place ([`Unseen`]).
//! - `continue_final_message`, vLLM's member, continues the last message, and the
//!   answer is what is new.
//!
//! # What the API cannot say
//!
//! **A message has one reasoning, one text and one list of calls, in no order
//! between them.** An answer with more, such as text, reasoning, more text and a
//! call, is given as each kind joined together, in the order written; its stream
//! has the order, and a tool that sends the answer back loses it. Such an answer
//! is read back as the three items it says it is, not guessed at, so the cache
//! holds the conversation only up to it. The Responses API keeps the order.
//!
//! There is no name for what ended an answer but its `finish_reason`, and no
//! place for reasoning in the API itself: `reasoning_content` is how servers of
//! open models give it, and how tools give it back. It is plain text.

use eidola_common::items::events::{Event, StartedItem, Usage};
use eidola_common::items::{Content, Incomplete, Item, Part, Role, Tool};
use serde_json::{Map, Value, json};

use super::answer::WholeAnswer;
use super::api;
use super::contract::{RequestRefusal, null, null_or_false, says_nothing};
use super::http::ErrorAnswer;
use super::reading::{
    Read, Reading, Rule, Unseen, content_of, object_of, part, place_phases, said, sampling, system,
    text,
};
use super::request::ProxyRequest;

/// The members [`read`] reads.
const READ: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "function_call",
    "parallel_tool_calls",
    "max_completion_tokens",
    "max_tokens",
    "reasoning_effort",
    "enable_thinking",
    "chat_template_kwargs",
    "continue_final_message",
    "add_generation_prompt",
    "stream",
    "stream_options",
    "prompt_cache_key",
    "service_tier",
    "store",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
];

/// Members of this API's, or of another's, that no route honors, besides those
/// of every API ([`super::reading::NOT_HONORED`]).
const NOT_HONORED: &[Rule] = &[
    ("response_format", text_format, r#"{"type": "text"}"#),
    ("modalities", text_modality, r#"["text"]"#),
    ("web_search_options", null, "null"),
    ("reasoning", null, "`reasoning_effort`"),
    ("thinking", null, "`reasoning_effort`"),
    ("input", null, "`messages`"),
    ("instructions", null, "a `system` message"),
    ("max_output_tokens", null, "`max_completion_tokens`"),
    ("previous_response_id", null, "the whole conversation"),
];

fn text_format(v: &Value) -> bool {
    v.is_null() || *v == json!({"type": "text"})
}
fn text_modality(v: &Value) -> bool {
    v.is_null() || *v == json!(["text"])
}

/// What the answer to a request is written by.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reply {
    /// The length of the text the answer goes on from, which the caller has.
    continued: usize,
    /// Whether the stream ends with a chunk of its token counts
    /// (`stream_options.include_usage`).
    counts: bool,
}

/// The caller's name for the member the proxy's request calls `member`.
pub(crate) fn member(member: &str) -> &str {
    match member {
        "input" => "messages",
        "max_output_tokens" => "max_completion_tokens",
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// Read a caller's body. Refuses what makes it unanswerable, a member of the
/// wrong type, and a value no route honors that would change the answer.
pub(crate) fn read(body: &Value) -> Read<ProxyRequest> {
    let invalid = RequestRefusal::invalid;
    let object = body
        .as_object()
        .ok_or_else(|| invalid("", "the request body must be a JSON object"))?;
    let mut reading = Reading::<Reply>::default();
    reading.members(object, READ, NOT_HONORED)?;
    let typed = |name: &str, ok: fn(&Value) -> bool, what: &str| match object
        .get(name)
        .filter(|value| !value.is_null())
    {
        Some(value) if !ok(value) => Err(RequestRefusal::invalid(
            name,
            format!("`{name}` must be {what}"),
        )),
        value => Ok(value),
    };
    let on = |name: &str| typed(name, Value::is_boolean, "a boolean").map(|v| v?.as_bool());

    let model = typed("model", Value::is_string, "a string")?
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("model", "`model` is required"))?
        .to_string();
    let messages = typed("messages", Value::is_array, "a list of messages")?
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("messages", "`messages` is required"))?;
    for (i, message) in messages.iter().enumerate() {
        reading.message(&format!("messages[{i}]"), message)?;
    }
    let continues = typed(
        "continue_final_message",
        |v| v.is_boolean() || v == "content" || v == "reasoning_content",
        "a boolean, \"content\" or \"reasoning_content\"",
    )?
    .filter(|continues| **continues != false);
    if let Some(field) = continues {
        reading.continue_last(field)?;
    }
    if on("add_generation_prompt")?.is_some_and(|adds| adds == continues.is_some()) {
        return Err(RequestRefusal::unsupported(
            "add_generation_prompt",
            "an answer is begun unless `continue_final_message` continues one: leave this out",
        ));
    }

    for (i, tool) in typed("tools", Value::is_array, "a list")?
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        reading.tool(&format!("tools[{i}]"), tool)?;
    }
    let tool_choice = typed(
        "tool_choice",
        |v| v.is_string() || v.is_object(),
        "a string or an object",
    )?
    .map(|choice| reading.tool_choice(choice))
    .transpose()?;
    let tool_choice = older_choice(object.get("function_call"), tool_choice)?;
    if on("parallel_tool_calls")? == Some(false)
        && !reading.tools.is_empty()
        && tool_choice.as_ref().and_then(Value::as_str) != Some("none")
    {
        return Err(RequestRefusal::unsupported(
            "parallel_tool_calls",
            "this proxy cannot honor `parallel_tool_calls: false`: a model may answer with \
             several tool calls; leave it out, or send true",
        ));
    }

    // The older name counts where the newer is not sent.
    let mut max_output_tokens = None;
    for name in ["max_tokens", "max_completion_tokens"] {
        let whole = |v: &Value| v.as_u64().is_some_and(|cap| cap > 0);
        if let Some(cap) = typed(name, whole, "a whole number of at least 1")? {
            let cap = cap.as_u64().unwrap_or_default();
            max_output_tokens = Some(u32::try_from(cap).unwrap_or(u32::MAX));
        }
    }
    let sampling = sampling(object)?;
    let effort = typed("reasoning_effort", Value::is_string, "a string")?.cloned();
    let reasoning_effort = reading.effort(
        effort,
        on("enable_thinking")?,
        typed("chat_template_kwargs", Value::is_object, "an object")?,
    )?;
    if let Some(Value::Object(options)) = typed("stream_options", Value::is_object, "an object")? {
        reading.unknown(
            "stream_options",
            options,
            &["include_usage", "include_obfuscation"],
        );
        reading.reply.counts = match options.get("include_usage") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(counts)) => *counts,
            Some(_) => {
                return Err(invalid(
                    "stream_options.include_usage",
                    "`include_usage` must be a boolean",
                ));
            }
        };
    }
    if typed("service_tier", Value::is_string, "a string")?
        .is_some_and(|tier| tier != "auto" && tier != "default")
    {
        reading.leave_out(
            "service_tier",
            "every request here is served alike: leave `service_tier` out",
        );
    }
    if on("store")? == Some(true) {
        reading.leave_out("store", "this proxy stores no answer: leave `store` out");
    }
    let prompt_cache_key = typed("prompt_cache_key", Value::is_string, "a string")?
        .and_then(Value::as_str)
        .map(str::to_string);
    let stream = on("stream")? == Some(true);

    Ok(ProxyRequest {
        model,
        input: reading.input,
        tools: reading.tools,
        tool_choice,
        max_output_tokens,
        reasoning_effort,
        effort_is_optional: true,
        sampling,
        prompt_cache_key,
        stream,
        caller: None,
        left_out: reading.left_out,
        paths: reading.paths,
        reply: api::Reply::Chat(reading.reply),
    })
}

/// The choice of tool a body asks for: `choice`, or what `function_call`, the
/// member before it, says where there is none.
fn older_choice(older: Option<&Value>, choice: Option<Value>) -> Read<Option<Value>> {
    match (older, choice) {
        (None | Some(Value::Null), choice) => Ok(choice),
        (Some(older), None) if older == "none" || older == "auto" => Ok(Some(older.clone())),
        (Some(older), Some(choice)) if *older == choice => Ok(Some(choice)),
        (Some(older), Some(_)) if older.is_string() => Err(RequestRefusal::invalid(
            "function_call",
            "`function_call` and `tool_choice` disagree",
        )),
        _ => Err(RequestRefusal::unsupported(
            "function_call",
            "this proxy reads `tool_choice`: send it in place of `function_call`",
        )),
    }
}

impl Reading<Reply> {
    fn message(&mut self, at: &str, value: &Value) -> Read<()> {
        let object = object_of(at, value)?;
        let content = object.get("content");
        match object.get("role").and_then(Value::as_str) {
            Some("system" | "developer") => {
                self.unknown(at, object, &["role", "content"]);
                let content = content_of(self.parts(at, content)?);
                if !self.join_system(&content) {
                    self.push(at.to_string(), system(content));
                }
                Ok(())
            }
            Some("user") => {
                self.unknown(at, object, &["role", "content"]);
                let content = content_of(self.parts(at, content)?);
                let item = Item::Message {
                    role: Role::User,
                    content,
                    phase: None,
                    status: None,
                    tokens: None,
                };
                self.push(at.to_string(), item);
                Ok(())
            }
            Some("assistant") => {
                let from = self.input.len();
                self.assistant(at, object)?;
                place_phases(&mut self.input[from..]);
                Ok(())
            }
            Some("tool") => {
                self.unknown(at, object, &["role", "content", "tool_call_id", "name"]);
                let output = match content {
                    None | Some(Value::Null) => Content::Text(String::new()),
                    content => content_of(self.parts(at, content)?),
                };
                let item = Item::FunctionCallOutput {
                    call_id: text(at, object, "tool_call_id")?,
                    output,
                };
                self.push(at.to_string(), item);
                Ok(())
            }
            _ => Err(RequestRefusal::invalid(
                format!("{at}.role"),
                r#"a message's `role` must be "system", "developer", "user", "assistant" or "tool""#,
            )),
        }
    }

    /// An assistant's message: what it reasoned, said and called, each left out
    /// where it is empty.
    fn assistant(&mut self, at: &str, object: &Map<String, Value>) -> Read<()> {
        const REASONING: [&str; 2] = ["reasoning_content", "reasoning"];
        self.unknown(
            at,
            object,
            &[
                "role",
                "content",
                "reasoning_content",
                "reasoning",
                "tool_calls",
                "function_call",
            ],
        );
        if object
            .get("function_call")
            .is_some_and(|call| !says_nothing(call))
        {
            return Err(RequestRefusal::unsupported(
                format!("{at}.function_call"),
                "this proxy reads calls from `tool_calls`",
            ));
        }
        for name in REASONING {
            match object.get(name) {
                None | Some(Value::Null) => {}
                Some(Value::String(reasoning)) if reasoning.is_empty() => {}
                Some(Value::String(reasoning)) => {
                    let item = Item::Reasoning {
                        content: reasoning.clone(),
                        status: None,
                        tokens: None,
                    };
                    self.push(at.to_string(), item);
                    break;
                }
                Some(_) => {
                    return Err(RequestRefusal::invalid(
                        format!("{at}.{name}"),
                        format!("`{name}` must be a string"),
                    ));
                }
            }
        }
        let content = match object.get("content") {
            None | Some(Value::Null) => Vec::new(),
            content => self.parts(at, content)?,
        };
        let content: String = content.into_iter().map(|part| part.text).collect();
        if !content.is_empty() {
            self.push(
                at.to_string(),
                crate::turn_items::message(Role::Assistant, content),
            );
        }
        let calls = match object.get("tool_calls") {
            None | Some(Value::Null) => return Ok(()),
            Some(Value::Array(calls)) => calls,
            Some(_) => {
                return Err(RequestRefusal::invalid(
                    format!("{at}.tool_calls"),
                    "`tool_calls` must be a list",
                ));
            }
        };
        for (i, call) in calls.iter().enumerate() {
            let at = format!("{at}.tool_calls[{i}]");
            let call = object_of(&at, call)?;
            self.unknown(&at, call, &["id", "type", "function", "index"]);
            let Some(Value::Object(function)) = call.get("function") else {
                return Err(RequestRefusal::unsupported(
                    at,
                    "this proxy reads only calls of function tools",
                ));
            };
            let call_id = text(&at, call, "id")?;
            let at = format!("{at}.function");
            self.unknown(&at, function, &["name", "arguments"]);
            let item = Item::FunctionCall {
                call_id,
                name: said(function.get("name"))
                    .ok_or_else(|| {
                        RequestRefusal::invalid(format!("{at}.name"), "a call must have a `name`")
                    })?
                    .to_string(),
                arguments: text(&at, function, "arguments")?,
                namespace: None,
                tokens: None,
            };
            self.push(at, item);
        }
        Ok(())
    }

    /// The text of the message at `at`.
    fn parts(&mut self, at: &str, content: Option<&Value>) -> Read<Vec<Part>> {
        let at = format!("{at}.content");
        let parts = match content {
            Some(Value::String(text)) => return Ok(vec![part(text.clone())]),
            Some(Value::Array(parts)) => parts,
            _ => {
                return Err(RequestRefusal::invalid(
                    at,
                    "this must be a string or a list of parts",
                ));
            }
        };
        let mut shown = Vec::with_capacity(parts.len());
        for (i, value) in parts.iter().enumerate() {
            let at = format!("{at}[{i}]");
            let object = object_of(&at, value)?;
            let text = match object.get("type").and_then(Value::as_str) {
                Some("text") => {
                    self.unknown(&at, object, &["type", "text"]);
                    text(&at, object, "text")?
                }
                Some("image_url") => self.unseen(&at, Unseen::Image),
                Some("file" | "input_audio" | "video_url") => self.unseen(&at, Unseen::File),
                _ => {
                    self.leave_out(at, "this proxy has no such content part: leave it out");
                    continue;
                }
            };
            shown.push(part(text));
        }
        Ok(shown)
    }

    /// Mark the last item as the one the answer goes on with.
    fn continue_last(&mut self, field: &Value) -> Read<()> {
        let length = match self.input.last_mut() {
            Some(Item::Message {
                role: Role::Assistant,
                content: Content::Text(text),
                phase,
                status,
                ..
            }) if field != "reasoning_content" => {
                (*phase, *status) = (None, Some(Incomplete::Incomplete));
                text.len()
            }
            Some(Item::Reasoning {
                content, status, ..
            }) if field != "content" => {
                *status = Some(Incomplete::Incomplete);
                content.len()
            }
            _ => {
                return Err(RequestRefusal::invalid(
                    "continue_final_message",
                    "the last message must be an assistant's that ends with the text to continue",
                ));
            }
        };
        self.reply.continued = length;
        Ok(())
    }

    fn tool(&mut self, at: &str, value: &Value) -> Read<()> {
        const KNOWN: &[&str] = &["name", "description", "parameters", "strict"];
        let object = object_of(at, value)?;
        let (Some("function"), Some(Value::Object(function))) = (
            object.get("type").and_then(Value::as_str),
            object.get("function"),
        ) else {
            self.leave_out(
                at,
                "this proxy runs no tools of its own, and offers a model only function tools the \
                 caller runs: leave it out",
            );
            return Ok(());
        };
        self.unknown(at, object, &["type", "function"]);
        let at = format!("{at}.function");
        self.unknown(&at, function, KNOWN);
        // In the caller's order, which the model is shown them in.
        let mut tool = Map::from_iter([("type".to_string(), "function".into())]);
        for (name, value) in function {
            if KNOWN.contains(&name.as_str()) && !value.is_null() {
                tool.insert(name.clone(), value.clone());
            }
        }
        // `false` is how every tool is served, and nothing to tell a model.
        if tool.get("strict").is_some_and(null_or_false) {
            tool.remove("strict");
        }
        let tool = Tool::new(Value::Object(tool)).map_err(|_| {
            RequestRefusal::invalid(
                &at,
                "a function tool has a `name`, a `description` and `parameters`",
            )
        })?;
        if self
            .tools
            .iter()
            .any(|known| known.as_value()["name"] == tool.as_value()["name"])
        {
            return Err(RequestRefusal::invalid(
                format!("{at}.name"),
                "another tool has this name",
            ));
        }
        self.push_tool(at, tool);
        Ok(())
    }

    fn tool_choice(&mut self, choice: &Value) -> Read<Value> {
        if choice.is_string() {
            return Ok(choice.clone());
        }
        match (
            choice["type"].as_str(),
            said(choice["function"].get("name")),
        ) {
            (Some("function"), Some(name)) => Ok(json!({"type": "function", "name": name})),
            _ => Err(RequestRefusal::unsupported(
                "tool_choice",
                "this proxy cannot honor this choice: send \"auto\", \"none\", \"required\" or a \
                 function's name",
            )),
        }
    }

    /// The effort to reason at: `effort`, or what the thinking switch of vLLM's
    /// and Qwen's comes to, `enable_thinking`, on its own or in
    /// `chat_template_kwargs`.
    fn effort(
        &mut self,
        effort: Option<Value>,
        switch: Option<bool>,
        kwargs: Option<&Value>,
    ) -> Read<Option<Value>> {
        let mut switch = switch;
        if let Some(Value::Object(kwargs)) = kwargs {
            self.unknown("chat_template_kwargs", kwargs, &["enable_thinking"]);
            match kwargs.get("enable_thinking") {
                None | Some(Value::Null) => {}
                Some(Value::Bool(on)) if switch.is_none_or(|switch| switch == *on) => {
                    switch = Some(*on);
                }
                Some(_) => {
                    return Err(RequestRefusal::invalid(
                        "chat_template_kwargs.enable_thinking",
                        "this must be a boolean, and the same as `enable_thinking`",
                    ));
                }
            }
        }
        match (effort, switch) {
            (Some(effort), Some(on)) if (effort == "none") == on => Err(RequestRefusal::invalid(
                "enable_thinking",
                "`enable_thinking` and `reasoning_effort` disagree",
            )),
            (Some(effort), _) => Ok(Some(effort)),
            (None, Some(true)) => Ok(Some("high".into())),
            (None, Some(false)) => Ok(Some("none".into())),
            (None, None) => Ok(None),
        }
    }
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

/// The writer of one answer.
pub(crate) struct Writer {
    reply: Reply,
    /// The model, as the caller is told it.
    model: String,
    id: String,
    created: i64,
    /// The calls begun so far.
    calls: usize,
}

fn data(event: &Value) -> Vec<u8> {
    format!("data: {event}\n\n").into_bytes()
}

impl Writer {
    pub(crate) fn new(reply: &Reply, model: &str) -> Self {
        Self {
            reply: reply.clone(),
            model: model.to_string(),
            id: format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
            created: crate::now_ms() / 1000,
            calls: 0,
        }
    }

    fn document(&self, object: &str, choices: Value) -> Value {
        json!({
            "id": self.id,
            "object": object,
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Vec<u8> {
        let choice = json!({"index": 0, "delta": delta, "finish_reason": finish_reason});
        data(&self.document("chat.completion.chunk", json!([choice])))
    }
}

fn counted(usage: Usage) -> Value {
    json!({
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.input_tokens.saturating_add(usage.output_tokens),
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    })
}

fn finish_reason(answer: &WholeAnswer) -> &'static str {
    let calls = |item: &Item| matches!(item, Item::FunctionCall { .. });
    if answer.answer.ending.truncated {
        "length"
    } else if answer.filtered {
        "content_filter"
    } else if answer.answer.items.iter().any(calls) {
        "tool_calls"
    } else {
        "stop"
    }
}

impl api::Writer for Writer {
    fn open(&mut self) -> Vec<u8> {
        self.chunk(json!({"role": "assistant", "content": ""}), None)
    }

    fn write(&mut self, event: &Event, items: &[Item]) -> Vec<u8> {
        match event {
            Event::ItemStarted {
                item: StartedItem::FunctionCall { call_id, name, .. },
                ..
            } => {
                self.calls += 1;
                let call = json!({
                    "index": self.calls - 1,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                });
                self.chunk(json!({"tool_calls": [call]}), None)
            }
            Event::ItemDelta { index, delta, .. } if !delta.is_empty() => {
                let delta = match items.get(*index as usize) {
                    Some(Item::Message { .. }) => json!({"content": delta}),
                    Some(Item::Reasoning { .. }) => json!({"reasoning_content": delta}),
                    Some(Item::FunctionCall { .. }) => json!({"tool_calls": [{
                        "index": self.calls.saturating_sub(1),
                        "function": {"arguments": delta},
                    }]}),
                    // The model's markup, which is not shown.
                    _ => return Vec::new(),
                };
                self.chunk(delta, None)
            }
            _ => Vec::new(),
        }
    }

    fn finish(&mut self, answer: &WholeAnswer) -> Vec<u8> {
        let mut out = self.chunk(json!({}), Some(finish_reason(answer)));
        if let Some(usage) = answer.usage.filter(|_| self.reply.counts) {
            let mut counts = self.document("chat.completion.chunk", json!([]));
            counts["usage"] = counted(usage);
            out.extend(data(&counts));
        }
        out.extend(b"data: [DONE]\n\n");
        out
    }

    /// The error, and no `[DONE]` after it, which would say the answer is whole.
    fn fail(&mut self, error: &ErrorAnswer<'_>) -> Vec<u8> {
        data(&api::Api::Chat.error(error).1)
    }

    fn whole(&mut self, answer: &WholeAnswer) -> Value {
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for (i, item) in answer.answer.items.iter().enumerate() {
            let from = if i == 0 { self.reply.continued } else { 0 };
            let text = crate::turn_items::said(item).and_then(|text| text.get(from..));
            match item {
                Item::Message { .. } => content += text.unwrap_or_default(),
                Item::Reasoning { .. } => reasoning += text.unwrap_or_default(),
                Item::FunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                } => calls.push(json!({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                })),
                // No answer holds one.
                Item::FunctionCallOutput { .. } | Item::Unfinished { .. } => {}
            }
        }
        let mut message = json!({"role": "assistant", "content": content});
        if content.is_empty() && !calls.is_empty() {
            message["content"] = Value::Null;
        }
        if !reasoning.is_empty() {
            message["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls.into();
        }
        let choice = json!({
            "index": 0, "message": message, "finish_reason": finish_reason(answer),
        });
        let mut document = self.document("chat.completion", json!([choice]));
        if let Some(usage) = answer.usage {
            document["usage"] = counted(usage);
        }
        document
    }
}

#[cfg(test)]
mod tests;
