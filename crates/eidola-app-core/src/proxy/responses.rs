//! `POST /v1/responses`: the Responses API, translated to and from items.
//!
//! [`read`] turns a caller's body into a [`ProxyRequest`], and [`Writer`] an
//! answer's items into the API's response object and its stream of events.
//! Nothing outside this module knows the API's shapes.
//!
//! The endpoint is **stateless**: a caller sends the whole conversation every
//! time. What would make the proxy keep one (`store: true`,
//! `previous_response_id`, `conversation`, `background`, an `item_reference`)
//! is refused, as is any other value that would change the answer and that no
//! route honors ([`NOT_HONORED`]). What a route can answer without (a member
//! the API does not have, a hosted tool such as `web_search`, an item of a kind
//! only another server writes) is left out and noted
//! ([`ProxyRequest::left_out`]), and refuses the request under a key that
//! refuses what cannot be honored.
//!
//! # Reading the conversation
//!
//! - `instructions` and the `system` and `developer` messages that open the
//!   input are one system message, since some models render only one, and only
//!   first. A later one stays where it is; where the model renders none there,
//!   a flexible key's is said as the user's and a strict key's is refused.
//! - Text is kept exactly: an item's order and `phase`, a call's `arguments`, a
//!   message's parts. Images and files are refused.
//! - A reasoning item's text is its `content`, else its `encrypted_content`
//!   where this proxy wrote it, else its `summary`.
//! - The tools in a `namespace` are named `namespace__name`, and a call of one is
//!   given back in the two members it came in.
//! - A last item whose `status` is `incomplete` is continued: the answer's first
//!   item is that item, whole, and its deltas are what is new.
//!
//! # `encrypted_content` is not encrypted
//!
//! Where `include` asks for `reasoning.encrypted_content`, each reasoning item
//! carries one: [`SEALED`], then the reasoning's text in base64url. **Anyone who
//! holds it can read it.** It hides nothing, for the same text is in the item's
//! `content` beside it. It is there because some tools keep this member of a
//! reasoning item and drop the text, and the model is then shown its own
//! reasoning all the same.

use std::collections::BTreeMap;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::items::events::{Event, StartedItem, Usage};
use eidola_common::items::{Content, Incomplete, Item, Part, PartKind, Phase, Role, Tool};
use serde_json::{Map, Value, json};

use super::answer::WholeAnswer;
use super::contract::{
    RequestRefusal, null, null_or_false, null_or_one, null_or_zero, says_nothing,
};
use super::http::ErrorAnswer;
use super::request::ProxyRequest;

/// What opens an `encrypted_content` of this proxy's.
pub(crate) const SEALED: &str = "eidola1.";

const SEALED_REASONING: &str = "reasoning.encrypted_content";

/// The members [`read`] reads.
const READ: &[&str] = &[
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "max_output_tokens",
    "stream",
    "stream_options",
    "include",
    "reasoning",
    "text",
    "parallel_tool_calls",
    "prompt_cache_key",
    "service_tier",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    // A tool's notes to itself about the request.
    "client_metadata",
];

/// A member, whether a value of it is taken, and what to send instead of one
/// that is not.
type Rule = (&'static str, fn(&Value) -> bool, &'static str);

/// The sampling members, each passed on as it came.
const SAMPLING: &[Rule] = &[
    ("temperature", Value::is_number, "a number"),
    ("top_p", Value::is_number, "a number"),
    ("top_k", is_integer, "an integer"),
    ("min_p", Value::is_number, "a number"),
    ("seed", is_integer, "an integer"),
    ("stop", is_stop, "a string or a list of strings"),
];

/// Members that would change the answer if they were honored, which no route
/// does: the values that change nothing, and how to say them. Any other value is
/// refused under any key. The chat completions API's own members are among them,
/// so a cap or a setting sent by its other name is not taken for none.
const NOT_HONORED: &[Rule] = &[
    ("store", null_or_false, "false"),
    ("background", null_or_false, "false"),
    (
        "previous_response_id",
        null,
        "the whole conversation in `input`",
    ),
    ("conversation", null, "the whole conversation in `input`"),
    ("prompt", null, "its text in `instructions`"),
    ("truncation", no_truncation, r#""disabled""#),
    ("context_management", says_nothing, "null"),
    ("max_tool_calls", null, "null"),
    ("top_logprobs", null_or_zero, "0"),
    ("presence_penalty", null_or_zero, "0"),
    ("frequency_penalty", null_or_zero, "0"),
    ("repetition_penalty", null_or_one, "1"),
    ("messages", null, "`input`"),
    ("max_tokens", null, "`max_output_tokens`"),
    ("max_completion_tokens", null, "`max_output_tokens`"),
    ("reasoning_effort", null, "`reasoning.effort`"),
    ("enable_thinking", null, "`reasoning.effort`"),
    ("chat_template_kwargs", says_nothing, "`reasoning.effort`"),
    ("thinking", null, "`reasoning.effort`"),
    ("response_format", null, "null"),
    ("functions", says_nothing, "`tools`"),
    ("function_call", null, "`tool_choice`"),
    ("verbosity", null, "null"),
    ("n", null_or_one, "1"),
    ("best_of", null_or_one, "1"),
    ("logprobs", null_or_false, "false"),
    ("logit_bias", says_nothing, "an empty object"),
    ("min_tokens", null_or_zero, "0"),
    ("ignore_eos", null_or_false, "false"),
    ("stop_token_ids", says_nothing, "an empty list"),
    ("modalities", null, "null"),
    ("audio", null, "null"),
    ("prediction", null, "null"),
    ("guided_json", null, "null"),
    ("guided_regex", null, "null"),
    ("guided_choice", null, "null"),
    ("guided_grammar", null, "null"),
    ("structured_outputs", null, "null"),
    ("json_schema", null, "null"),
    ("grammar", null, "null"),
];

fn no_truncation(v: &Value) -> bool {
    v.is_null() || v == "disabled"
}
fn is_integer(v: &Value) -> bool {
    v.is_i64() || v.is_u64()
}
fn is_stop(v: &Value) -> bool {
    v.is_string() || v.as_array().is_some_and(|s| s.iter().all(Value::is_string))
}

/// What the answer to a request is written by.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reply {
    /// Where each item of the request's `input`, and each of its tools, came
    /// from in the caller's body.
    input_from: Vec<String>,
    tools_from: Vec<String>,
    /// The namespace and name of each tool that was named in one, by the name
    /// the model is shown.
    namespaced: BTreeMap<String, (String, String)>,
    /// Whether reasoning items carry an `encrypted_content`.
    seals: bool,
    /// The request's members a response repeats.
    echo: Map<String, Value>,
}

impl Reply {
    /// The caller's own path to what the proxy's request calls `param`.
    pub(crate) fn param(&self, param: &str) -> String {
        for (list, from) in [("input", &self.input_from), ("tools", &self.tools_from)] {
            if let Some((index, rest)) = param
                .strip_prefix(list)
                .and_then(|p| p.strip_prefix('['))
                .and_then(|p| p.split_once(']'))
                && let Some(from) = index.parse::<usize>().ok().and_then(|i| from.get(i))
            {
                return format!("{from}{rest}");
            }
        }
        match param {
            "reasoning_effort" => "reasoning.effort".to_string(),
            other => other.to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// What has been read of a body.
#[derive(Default)]
struct Reading {
    input: Vec<Item>,
    tools: Vec<Tool>,
    left_out: Option<RequestRefusal>,
    reply: Reply,
}

type Read<T> = Result<T, RequestRefusal>;

/// Read a caller's body. Refuses what makes it unanswerable, a member of the
/// wrong type, and a value no route honors that would change the answer.
pub(crate) fn read(body: &Value) -> Read<ProxyRequest> {
    let invalid = RequestRefusal::invalid;
    let object = body
        .as_object()
        .ok_or_else(|| invalid("", "the request body must be a JSON object"))?;
    let mut reading = Reading::default();
    for (name, value) in object {
        if READ.contains(&name.as_str()) {
            continue;
        }
        match NOT_HONORED.iter().find(|(known, ..)| known == name) {
            Some((_, neutral, _)) if neutral(value) => {}
            Some((_, _, instead)) => {
                return Err(RequestRefusal::unsupported(
                    name.as_str(),
                    format!("this proxy cannot honor `{name}`: leave it out, or send {instead}"),
                ));
            }
            None if says_nothing(value) => {}
            None => reading.leave(|| RequestRefusal::unknown("", name)),
        }
    }
    let given = |name: &str| object.get(name).filter(|value| !value.is_null());
    let typed = |name: &str, ok: fn(&Value) -> bool, what: &str| match given(name) {
        Some(value) if !ok(value) => Err(RequestRefusal::invalid(
            name,
            format!("`{name}` must be {what}"),
        )),
        value => Ok(value),
    };

    let model = given("model")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("model", "`model` is required and must be a string"))?
        .to_string();

    if let Some(text) = typed("instructions", Value::is_string, "a string")?
        && let Some(text) = text.as_str().filter(|text| !text.is_empty())
    {
        let text = Content::Text(text.to_string());
        reading.push("instructions".into(), system(text));
    }
    match given("input") {
        Some(Value::String(text)) => {
            reading.push("input".into(), crate::turn_items::message(Role::User, text));
        }
        Some(Value::Array(items)) => {
            for (i, item) in items.iter().enumerate() {
                reading.item(&format!("input[{i}]"), item, i + 1 == items.len())?;
            }
        }
        _ => {
            return Err(invalid(
                "input",
                "`input` is required and must be a string or a list of items",
            ));
        }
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

    typed("parallel_tool_calls", Value::is_boolean, "a boolean")?;
    if object.get("parallel_tool_calls") == Some(&Value::Bool(false))
        && !reading.tools.is_empty()
        && tool_choice.as_ref().and_then(Value::as_str) != Some("none")
    {
        return Err(RequestRefusal::unsupported(
            "parallel_tool_calls",
            "this proxy cannot honor `parallel_tool_calls: false`: a model may answer with \
             several tool calls; leave it out, or send true",
        ));
    }
    let max_output_tokens = given("max_output_tokens")
        .map(|cap| match cap.as_u64() {
            Some(cap @ 1..) => Ok(u32::try_from(cap).unwrap_or(u32::MAX)),
            // Read as none, it would be answered, and billed, at the route's
            // default.
            _ => Err(invalid(
                "max_output_tokens",
                "`max_output_tokens` must be a whole number of at least 1",
            )),
        })
        .transpose()?;
    let mut sampling = Map::new();
    for (name, ok, what) in SAMPLING {
        if let Some(value) = typed(name, *ok, what)? {
            sampling.insert(name.to_string(), value.clone());
        }
    }
    let reasoning = typed("reasoning", Value::is_object, "an object")?;
    let reasoning_effort = reading.reasoning_settings(reasoning)?;
    reading.text_settings(typed("text", Value::is_object, "an object")?)?;
    reading.include(typed("include", Value::is_array, "a list")?);
    if let Some(Value::Object(options)) = typed("stream_options", Value::is_object, "an object")? {
        // Padding a stream's events is nothing between two programs here.
        reading.unknown("stream_options", options, &["include_obfuscation"]);
    }
    match typed("service_tier", Value::is_string, "a string")? {
        Some(tier) if tier != "auto" && tier != "default" => {
            reading.leave_out(
                "service_tier",
                "every request here is served alike: leave `service_tier` out",
            );
        }
        _ => {}
    }
    let prompt_cache_key = typed("prompt_cache_key", Value::is_string, "a string")?
        .and_then(Value::as_str)
        .map(str::to_string);
    let stream = typed("stream", Value::is_boolean, "a boolean")? == Some(&Value::Bool(true));

    let Reading {
        input,
        tools,
        left_out,
        mut reply,
    } = reading;
    for name in [
        "instructions",
        "tools",
        "tool_choice",
        "temperature",
        "top_p",
        "max_output_tokens",
        "prompt_cache_key",
    ] {
        if let Some(value) = given(name) {
            reply.echo.insert(name.to_string(), value.clone());
        }
    }
    if let Some(effort) = &reasoning_effort {
        reply.echo.insert("effort".into(), effort.clone());
    }
    Ok(ProxyRequest {
        model,
        input,
        tools,
        tool_choice,
        max_output_tokens,
        reasoning_effort,
        sampling,
        prompt_cache_key,
        stream,
        caller: None,
        left_out,
        reply,
    })
}

fn system(content: Content) -> Item {
    Item::Message {
        role: Role::System,
        content,
        phase: None,
        status: None,
        tokens: None,
    }
}

/// The parts of a message's content, the first of them after a blank line: what
/// a message joined to one before it adds.
fn joined(content: Content) -> impl Iterator<Item = Part> {
    let parts = match content {
        Content::Text(text) => vec![part(text)],
        Content::Parts(parts) => parts,
    };
    parts.into_iter().enumerate().map(|(i, mut part)| {
        if i == 0 {
            part.text.insert_str(0, "\n\n");
        }
        part
    })
}

fn part(text: String) -> Part {
    Part {
        kind: PartKind::Text,
        text,
    }
}

impl Reading {
    fn push(&mut self, from: String, item: Item) {
        self.input.push(item);
        self.reply.input_from.push(from);
    }

    /// Note the members of the object at `at` that are none of `known`.
    fn unknown(&mut self, at: &str, object: &Map<String, Value>, known: &[&str]) {
        for (name, value) in object {
            if !known.contains(&name.as_str()) && name != "cache_control" && !says_nothing(value) {
                self.leave(|| RequestRefusal::unknown(at, name));
            }
        }
    }

    fn leave_out(&mut self, param: impl Into<String>, why: impl Into<String>) {
        self.leave(|| RequestRefusal::unsupported(param, why));
    }

    /// Note what is left out of what is sent: the first is all a caller is
    /// told.
    fn leave(&mut self, refusal: impl FnOnce() -> RequestRefusal) {
        self.left_out.get_or_insert_with(refusal);
    }

    fn item(&mut self, at: &str, value: &Value, last: bool) -> Read<()> {
        let invalid = |member: &str, what: &str| {
            RequestRefusal::invalid(
                format!("{at}{member}"),
                format!(
                    "an item's `{}` must be {what}",
                    member.trim_start_matches('.')
                ),
            )
        };
        let object = value
            .as_object()
            .ok_or_else(|| RequestRefusal::invalid(at, "an item must be an object"))?;
        let text = |member: &str| {
            object
                .get(member)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| invalid(&format!(".{member}"), "a string"))
        };
        let status = (last && object.get("status").is_some_and(|s| s == "incomplete"))
            .then_some(Incomplete::Incomplete);
        let kind = match object.get("type") {
            // A message may leave its type out.
            None | Some(Value::Null) => "message",
            Some(Value::String(kind)) => kind,
            Some(_) => return Err(invalid(".type", "a string")),
        };
        match kind {
            "message" => {
                self.unknown(
                    at,
                    object,
                    &["type", "id", "role", "content", "status", "phase"],
                );
                let role = match object.get("role").and_then(Value::as_str) {
                    Some("system" | "developer") => Role::System,
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    _ => {
                        return Err(invalid(
                            ".role",
                            r#""system", "developer", "user" or "assistant""#,
                        ));
                    }
                };
                let content = self.content(&format!("{at}.content"), object.get("content"))?;
                if role == Role::System && self.join_system(&content) {
                    return Ok(());
                }
                let said = role == Role::Assistant;
                let phase = match object.get("phase").filter(|phase| !phase.is_null()) {
                    Some(phase) if said && phase == "commentary" => Some(Phase::Commentary),
                    Some(phase) if said && phase == "final_answer" => Some(Phase::FinalAnswer),
                    Some(_) => {
                        self.leave_out(
                            format!("{at}.phase"),
                            "only an assistant's message has a `phase`, `commentary` or \
                             `final_answer`",
                        );
                        None
                    }
                    None => None,
                };
                self.push(
                    at.to_string(),
                    Item::Message {
                        role,
                        content: match content {
                            // What a model said is one text.
                            Content::Parts(parts) if said => {
                                Content::Text(parts.into_iter().map(|part| part.text).collect())
                            }
                            content => content,
                        },
                        phase,
                        status: status.filter(|_| said),
                        tokens: None,
                    },
                );
            }
            "reasoning" => {
                self.unknown(
                    at,
                    object,
                    &[
                        "type",
                        "id",
                        "content",
                        "summary",
                        "encrypted_content",
                        "status",
                    ],
                );
                if let Some(content) = self.reasoning(at, object)? {
                    self.push(
                        at.to_string(),
                        Item::Reasoning {
                            content,
                            status,
                            tokens: None,
                        },
                    );
                }
            }
            "function_call" => {
                self.unknown(
                    at,
                    object,
                    &[
                        "type",
                        "id",
                        "call_id",
                        "name",
                        "namespace",
                        "arguments",
                        "status",
                    ],
                );
                let name = said(object.get("name")).ok_or_else(|| invalid(".name", "a name"))?;
                let name = match object.get("namespace") {
                    None | Some(Value::Null) => name.to_string(),
                    namespace => within(
                        said(namespace).ok_or_else(|| invalid(".namespace", "a name"))?,
                        name,
                    ),
                };
                let item = Item::FunctionCall {
                    call_id: text("call_id")?,
                    name,
                    arguments: text("arguments")?,
                    namespace: None,
                    tokens: None,
                };
                self.push(at.to_string(), item);
            }
            "function_call_output" => {
                self.unknown(at, object, &["type", "id", "call_id", "output", "status"]);
                let item = Item::FunctionCallOutput {
                    call_id: text("call_id")?,
                    output: self.content(&format!("{at}.output"), object.get("output"))?,
                };
                self.push(at.to_string(), item);
            }
            // Each stands for a conversation the proxy was never sent.
            "item_reference" | "compaction" | "compaction_summary" | "context_compaction" => {
                return Err(RequestRefusal::unsupported(
                    at,
                    "this proxy keeps no conversation, and cannot read what this item stands \
                     for: send the items themselves",
                ));
            }
            _ => self.leave_out(at, "this proxy has no such item: leave it out"),
        }
        Ok(())
    }

    /// Join a system message to the one the input opens with, where nothing
    /// else has been said since; false where it stands on its own.
    fn join_system(&mut self, content: &Content) -> bool {
        let [
            Item::Message {
                role: Role::System,
                content: first,
                ..
            },
        ] = self.input.as_mut_slice()
        else {
            return false;
        };
        let mut parts = match std::mem::replace(first, Content::Parts(Vec::new())) {
            Content::Text(text) => vec![part(text)],
            Content::Parts(parts) => parts,
        };
        parts.extend(joined(content.clone()));
        *first = Content::Parts(parts);
        true
    }

    /// A message's or an output's text. One part is its text.
    fn content(&mut self, at: &str, value: Option<&Value>) -> Read<Content> {
        let parts = match value {
            Some(Value::String(text)) => return Ok(Content::Text(text.clone())),
            Some(Value::Array(parts)) => parts,
            _ => {
                return Err(RequestRefusal::invalid(
                    at,
                    "this must be a string or a list of text parts",
                ));
            }
        };
        let mut texts = Vec::with_capacity(parts.len());
        for (i, value) in parts.iter().enumerate() {
            let at = format!("{at}[{i}]");
            match value.get("type").and_then(Value::as_str) {
                Some("input_text" | "output_text" | "text") => {}
                _ => {
                    return Err(RequestRefusal::unsupported(
                        at,
                        "this proxy takes only text: send `input_text` or `output_text` parts",
                    ));
                }
            }
            let text = value.get("text").and_then(Value::as_str).ok_or_else(|| {
                RequestRefusal::invalid(format!("{at}.text"), "a part's `text` must be a string")
            })?;
            if let Some(object) = value.as_object() {
                self.unknown(&at, object, &["type", "text", "annotations", "logprobs"]);
            }
            texts.push(part(text.to_string()));
        }
        Ok(match texts.len() {
            1 => Content::Text(texts.remove(0).text),
            _ => Content::Parts(texts),
        })
    }

    /// A reasoning item's text, or `None` where it has none the proxy can
    /// read.
    fn reasoning(&mut self, at: &str, object: &Map<String, Value>) -> Read<Option<String>> {
        let texts = |member: &str| -> Read<Option<Vec<&str>>> {
            let unreadable = || {
                RequestRefusal::invalid(
                    format!("{at}.{member}"),
                    "this must be a list of parts with a `text`",
                )
            };
            match object.get(member) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Array(parts)) if parts.is_empty() => Ok(None),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .map(|part| part.get("text").and_then(Value::as_str))
                    .collect::<Option<Vec<_>>>()
                    .map(Some)
                    .ok_or_else(unreadable),
                Some(_) => Err(unreadable()),
            }
        };
        let summary = texts("summary")?;
        if let Some(content) = texts("content")? {
            return Ok(Some(content.concat()));
        }
        let sealed = object
            .get("encrypted_content")
            .filter(|sealed| !says_nothing(sealed) && *sealed != "");
        if let Some(text) = sealed.and_then(Value::as_str).and_then(unseal) {
            return Ok(Some(text));
        }
        if let Some(summary) = summary {
            return Ok(Some(summary.join("\n\n")));
        }
        if sealed.is_some() {
            self.leave_out(
                format!("{at}.encrypted_content"),
                "another server wrote this reasoning, and this proxy cannot read it: leave the \
                 item out",
            );
        }
        Ok(None)
    }

    fn tool(&mut self, at: &str, value: &Value) -> Read<()> {
        let object = value
            .as_object()
            .ok_or_else(|| RequestRefusal::invalid(at, "a tool must be an object"))?;
        match object.get("type").and_then(Value::as_str) {
            Some("function") => self.function(at, object, None, None),
            Some("namespace") => {
                self.unknown(at, object, &["type", "name", "description", "tools"]);
                let (Some(namespace), Some(tools)) = (
                    said(object.get("name")),
                    object.get("tools").and_then(Value::as_array),
                ) else {
                    return Err(RequestRefusal::invalid(
                        at,
                        "a namespace must have a `name` and a list of `tools`",
                    ));
                };
                // Said once, with the first of its tools.
                let mut about = object
                    .get("description")
                    .and_then(Value::as_str)
                    .filter(|about| !about.is_empty());
                for (i, tool) in tools.iter().enumerate() {
                    let at = format!("{at}.tools[{i}]");
                    match tool.as_object() {
                        Some(object) if tool["type"] == "function" => {
                            self.function(&at, object, Some(namespace), about.take())?;
                        }
                        _ => self.leave_out(at, NOT_A_FUNCTION),
                    }
                }
                Ok(())
            }
            _ => {
                self.leave_out(at, NOT_A_FUNCTION);
                Ok(())
            }
        }
    }

    /// A function tool, its members in the caller's order, which the model is
    /// shown them in.
    fn function(
        &mut self,
        at: &str,
        object: &Map<String, Value>,
        namespace: Option<&str>,
        about: Option<&str>,
    ) -> Read<()> {
        const KNOWN: &[&str] = &["type", "name", "description", "parameters", "strict"];
        self.unknown(at, object, KNOWN);
        let mut tool = object.clone();
        // `false` is how every tool is served, and nothing to tell a model.
        tool.retain(|name, value| {
            KNOWN.contains(&name.as_str()) && !(name == "strict" && null_or_false(value))
        });
        let name = said(object.get("name")).ok_or_else(|| {
            RequestRefusal::invalid(format!("{at}.name"), "a function tool must have a `name`")
        })?;
        if let Some(namespace) = namespace {
            let flat = within(namespace, name);
            self.reply
                .namespaced
                .insert(flat.clone(), (namespace.to_string(), name.to_string()));
            if let Some(about) = about {
                let own = object
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                tool.insert(
                    "description".into(),
                    format!("`{namespace}` tools: {about}\n\n{own}").into(),
                );
            }
            tool.insert("name".into(), flat.into());
        }
        let tool = Tool::new(Value::Object(tool)).map_err(|_| {
            RequestRefusal::invalid(
                at,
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
                "another tool has this name; a namespace's tools are named `namespace__name`",
            ));
        }
        self.tools.push(tool);
        self.reply.tools_from.push(at.to_string());
        Ok(())
    }

    fn tool_choice(&mut self, choice: &Value) -> Read<Value> {
        if choice.is_string() {
            return Ok(choice.clone());
        }
        match (choice["type"].as_str(), said(choice.get("name"))) {
            (Some("function"), Some(name)) => {
                if let Some(choice) = choice.as_object() {
                    self.unknown("tool_choice", choice, &["type", "name", "namespace"]);
                }
                let name = match choice.get("namespace") {
                    None | Some(Value::Null) => name.to_string(),
                    namespace => within(
                        said(namespace).ok_or_else(|| {
                            RequestRefusal::invalid(
                                "tool_choice.namespace",
                                "a namespace must be a name",
                            )
                        })?,
                        name,
                    ),
                };
                Ok(json!({"type": "function", "name": name}))
            }
            _ => Err(RequestRefusal::unsupported(
                "tool_choice",
                "this proxy cannot honor this choice: send \"auto\", \"none\" or a function's \
                 name",
            )),
        }
    }

    /// `reasoning.effort`. A summary is accepted and none is written: the
    /// reasoning itself is given.
    fn reasoning_settings(&mut self, settings: Option<&Value>) -> Read<Option<Value>> {
        let Some(settings) = settings.and_then(Value::as_object) else {
            return Ok(None);
        };
        self.unknown(
            "reasoning",
            settings,
            &["effort", "summary", "generate_summary"],
        );
        match settings.get("effort") {
            None | Some(Value::Null) => Ok(None),
            Some(effort @ Value::String(_)) => Ok(Some(effort.clone())),
            Some(_) => Err(RequestRefusal::invalid(
                "reasoning.effort",
                "`reasoning.effort` must be a string",
            )),
        }
    }

    fn text_settings(&mut self, settings: Option<&Value>) -> Read<()> {
        let Some(settings) = settings.and_then(Value::as_object) else {
            return Ok(());
        };
        self.unknown("text", settings, &["format", "verbosity"]);
        let set = |name: &str| settings.get(name).filter(|value| !value.is_null());
        if set("format").is_some_and(|format| *format != json!({"type": "text"})) {
            return Err(RequestRefusal::unsupported(
                "text.format",
                r#"this proxy cannot hold an answer to a format: leave it out, or send {"type": "text"}"#,
            ));
        }
        if set("verbosity").is_some_and(|verbosity| verbosity != "medium") {
            return Err(RequestRefusal::unsupported(
                "text.verbosity",
                r#"this proxy cannot honor `text.verbosity`: leave it out, or send "medium""#,
            ));
        }
        Ok(())
    }

    fn include(&mut self, include: Option<&Value>) {
        for (i, asked) in include
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            if asked == SEALED_REASONING {
                self.reply.seals = true;
            } else {
                self.leave_out(
                    format!("include[{i}]"),
                    format!("this proxy can include only `{SEALED_REASONING}`"),
                );
            }
        }
    }
}

const NOT_A_FUNCTION: &str =
    "this proxy runs no tools of its own, and offers a model only `function` tools: leave it out";

/// A name that says something.
fn said(name: Option<&Value>) -> Option<&str> {
    name?.as_str().filter(|name| !name.is_empty())
}

/// The name a model knows a namespace's tool by.
fn within(namespace: &str, name: &str) -> String {
    format!("{namespace}__{name}")
}

/// `text` as an `encrypted_content`, which is **not encrypted** (module docs).
fn seal(text: &str) -> String {
    format!("{SEALED}{}", URL_SAFE_NO_PAD.encode(text))
}

fn unseal(sealed: &str) -> Option<String> {
    let text = URL_SAFE_NO_PAD.decode(sealed.strip_prefix(SEALED)?).ok()?;
    String::from_utf8(text).ok()
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

/// The writer of one answer: of its stream's events as the items come, or of
/// the whole response object.
pub(crate) struct Writer {
    reply: Reply,
    /// The model, as the caller is told it.
    model: String,
    id: String,
    created_at: i64,
    sequence: u64,
    /// Each output item's id.
    ids: Vec<String>,
    /// Whether the last item is done but not yet said to be: whether it was cut
    /// off is known by what follows it.
    closing: bool,
}

/// The proxy's own ids name nothing a caller could ask for again.
fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

impl Writer {
    pub(crate) fn new(reply: &Reply, model: &str) -> Self {
        Self {
            reply: reply.clone(),
            model: model.to_string(),
            id: new_id("resp"),
            created_at: crate::now_ms() / 1000,
            sequence: 0,
            ids: Vec::new(),
            closing: false,
        }
    }

    /// One event's bytes.
    fn event(&mut self, kind: &str, mut event: Value) -> Vec<u8> {
        event["type"] = kind.into();
        event["sequence_number"] = self.sequence.into();
        self.sequence += 1;
        format!("event: {kind}\ndata: {event}\n\n").into_bytes()
    }

    /// The events a stream opens with.
    pub(crate) fn open(&mut self) -> Vec<u8> {
        let response = self.response("in_progress", Vec::new(), None);
        let mut out = self.event("response.created", json!({"response": response}));
        out.extend(self.event("response.in_progress", json!({"response": response})));
        out
    }

    /// The events `event` comes to, where `items` is the whole answer as far as
    /// it has been read, `event` included.
    pub(crate) fn write(&mut self, event: &Event, items: &[Item]) -> Vec<u8> {
        match event {
            // An unfinished item is the model's markup, which a caller is not shown:
            // the item before it is whole, and the response ends `incomplete`.
            Event::ItemStarted {
                item: StartedItem::Unfinished,
                ..
            } => self.close(items, false),
            Event::ItemStarted { index, item } => {
                let mut out = self.close(items, false);
                let id = new_id(match item {
                    StartedItem::Message { .. } => "msg",
                    StartedItem::Reasoning => "rs",
                    StartedItem::FunctionCall { .. } => "fc",
                    StartedItem::Unfinished => "",
                });
                self.ids.push(id.clone());
                let Some(begun) = items.get(*index as usize) else {
                    return out;
                };
                let mut value = self.item(begun, &id, "in_progress");
                // With the text it goes on from, where it is continued.
                let part = value.pointer_mut("/content/0").map(Value::take);
                if part.is_some() {
                    value["content"] = json!([]);
                }
                if let Some(object) = value.as_object_mut() {
                    object.remove("encrypted_content");
                }
                out.extend(self.event(
                    "response.output_item.added",
                    json!({"output_index": index, "item": value}),
                ));
                if let Some(part) = part {
                    out.extend(self.event(
                        "response.content_part.added",
                        json!({"item_id": id, "output_index": index, "content_index": 0, "part": part}),
                    ));
                }
                out
            }
            Event::ItemDelta { index, delta, .. } => {
                let (Some(item), Some(id)) =
                    (items.get(*index as usize), self.ids.get(*index as usize))
                else {
                    return Vec::new();
                };
                let mut event = json!({"item_id": id, "output_index": index, "delta": delta});
                let kind = match item {
                    Item::Reasoning { .. } => "response.reasoning_text.delta",
                    Item::FunctionCall { .. } => "response.function_call_arguments.delta",
                    _ => {
                        event["logprobs"] = json!([]);
                        "response.output_text.delta"
                    }
                };
                if !matches!(item, Item::FunctionCall { .. }) {
                    event["content_index"] = 0.into();
                }
                self.event(kind, event)
            }
            Event::ItemDone { index, .. } => {
                // One for which there is an item.
                self.closing = self.ids.len() > *index as usize;
                Vec::new()
            }
            Event::Created { .. }
            | Event::NotContinuable
            | Event::Usage { .. }
            | Event::Done { .. }
            | Event::Refund { .. } => Vec::new(),
        }
    }

    /// The events that end the last item, where it is done; `cut` is whether a
    /// length stopped the answer in it.
    fn close(&mut self, items: &[Item], cut: bool) -> Vec<u8> {
        let index = self.ids.len().wrapping_sub(1);
        let (Some(item), true) = (items.get(index), std::mem::take(&mut self.closing)) else {
            return Vec::new();
        };
        let id = self.ids[index].clone();
        let value = self.item(item, &id, if cut { "incomplete" } else { "completed" });
        let mut said = json!({"item_id": id, "output_index": index});
        let mut out = Vec::new();
        if let Item::FunctionCall { .. } = item {
            said["name"] = value["name"].clone();
            said["arguments"] = value["arguments"].clone();
            out.extend(self.event("response.function_call_arguments.done", said));
        } else {
            said["content_index"] = 0.into();
            let mut text = said.clone();
            text["text"] = value["content"][0]["text"].clone();
            let kind = if matches!(item, Item::Reasoning { .. }) {
                "response.reasoning_text.done"
            } else {
                text["logprobs"] = json!([]);
                "response.output_text.done"
            };
            out.extend(self.event(kind, text));
            said["part"] = value["content"][0].clone();
            out.extend(self.event("response.content_part.done", said));
        }
        out.extend(self.event(
            "response.output_item.done",
            json!({"output_index": index, "item": value}),
        ));
        out
    }

    /// The events that end the stream of a whole `answer`.
    pub(crate) fn finish(&mut self, answer: &WholeAnswer) -> Vec<u8> {
        let mut out = self.close(
            &answer.answer.items,
            answer.answer.ending.cut_its_last_item(),
        );
        let response = self.whole(answer);
        let kind = match response["status"].as_str() {
            Some("incomplete") => "response.incomplete",
            _ => "response.completed",
        };
        out.extend(self.event(kind, json!({"response": response})));
        out
    }

    /// The event that ends the stream of an answer that failed.
    pub(crate) fn fail(&mut self, error: &ErrorAnswer<'_>) -> Vec<u8> {
        let mut response = self.response("failed", Vec::new(), None);
        response["error"] = json!({
            "code": error.code.unwrap_or(error.kind),
            "message": error.message,
        });
        self.event("response.failed", json!({"response": response}))
    }

    /// The response object of a whole `answer`.
    pub(crate) fn whole(&mut self, answer: &WholeAnswer) -> Value {
        let items = &answer.answer.items;
        let truncated = answer.answer.ending.truncated;
        let cut = answer.answer.ending.cut_its_last_item();
        let output = items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let id = match self.ids.get(i) {
                    Some(id) => id.clone(),
                    None => new_id(match item {
                        Item::Reasoning { .. } => "rs",
                        Item::FunctionCall { .. } => "fc",
                        _ => "msg",
                    }),
                };
                let cut = cut && i + 1 == items.len();
                self.item(item, &id, if cut { "incomplete" } else { "completed" })
            })
            .collect();
        let why = match (truncated, answer.filtered) {
            (true, _) => Some("max_output_tokens"),
            (false, true) => Some("content_filter"),
            (false, false) => None,
        };
        let status = if why.is_some() {
            "incomplete"
        } else {
            "completed"
        };
        let mut response = self.response(status, output, answer.usage);
        if let Some(why) = why {
            response["incomplete_details"] = json!({"reason": why});
        } else {
            response["completed_at"] = (crate::now_ms() / 1000).into();
        }
        response
    }

    /// An item of the answer as the API says it.
    fn item(&self, item: &Item, id: &str, status: &str) -> Value {
        match item {
            Item::Message { phase, .. } => {
                let mut value = json!({
                    "id": id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": text_of(item),
                        "annotations": [],
                        "logprobs": [],
                    }],
                });
                if let Some(phase) = phase {
                    value["phase"] = json!(phase);
                }
                value
            }
            Item::Reasoning { content, .. } => {
                let mut value = json!({
                    "id": id,
                    "type": "reasoning",
                    "status": status,
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": content}],
                });
                if self.reply.seals {
                    value["encrypted_content"] = seal(content).into();
                }
                value
            }
            Item::FunctionCall {
                call_id,
                name,
                arguments,
                ..
            } => {
                let mut value = json!({
                    "id": id,
                    "type": "function_call",
                    "status": status,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                });
                if let Some((namespace, name)) = self.reply.namespaced.get(name) {
                    value["name"] = json!(name);
                    value["namespace"] = json!(namespace);
                }
                value
            }
            // No answer holds one.
            Item::FunctionCallOutput { .. } | Item::Unfinished { .. } => Value::Null,
        }
    }

    fn response(&self, status: &str, output: Vec<Value>, usage: Option<Usage>) -> Value {
        let echo = |name: &str, otherwise: Value| match self.reply.echo.get(name) {
            Some(value) => value.clone(),
            None => otherwise,
        };
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "completed_at": null,
            "status": status,
            "incomplete_details": null,
            "error": null,
            "model": self.model,
            "output": output,
            "usage": usage.map(|usage| json!({
                "input_tokens": usage.input_tokens,
                "input_tokens_details": {"cached_tokens": usage.cached_tokens},
                "output_tokens": usage.output_tokens,
                "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
                "total_tokens": u64::from(usage.input_tokens) + u64::from(usage.output_tokens),
            })),
            "instructions": echo("instructions", Value::Null),
            "tools": echo("tools", json!([])),
            "tool_choice": echo("tool_choice", "auto".into()),
            "parallel_tool_calls": true,
            "max_output_tokens": echo("max_output_tokens", Value::Null),
            "max_tool_calls": null,
            "temperature": echo("temperature", Value::Null),
            "top_p": echo("top_p", Value::Null),
            "top_logprobs": 0,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "reasoning": {"effort": echo("effort", Value::Null), "summary": null},
            "text": {"format": {"type": "text"}},
            "truncation": "disabled",
            "previous_response_id": null,
            "prompt_cache_key": echo("prompt_cache_key", Value::Null),
            "store": false,
            "background": false,
            "service_tier": "default",
            "metadata": {},
        })
    }
}

fn text_of(item: &Item) -> &str {
    crate::turn_items::said(item).unwrap_or_default()
}

#[cfg(test)]
mod tests;
