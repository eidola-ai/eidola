//! `POST /v1/messages`: Anthropic's Messages API, translated to and from items.
//!
//! [`read`] turns a caller's body into a [`ProxyRequest`], and [`Writer`] an
//! answer's items into the API's message and its stream of events. It is made
//! for Claude Code, and for any tool that can be given another address for
//! Anthropic's API.
//!
//! A value that would change the answer and that no route honors (an
//! `output_config.format`, a forced single tool call) is refused. What a route
//! can answer without (a hosted tool, a block only Anthropic's servers write,
//! a member this module does not know) is left out and noted
//! ([`ProxyRequest::left_out`]), and refuses the request under a key that
//! refuses what cannot be honored.
//!
//! # Reading the conversation
//!
//! - Each block is an item, in order: an assistant's `text`, `thinking` and
//!   `tool_use`, and a user's `tool_result`. The text between two of a user's
//!   results is one message.
//! - Claude Code writes the same text as a list of one block in one turn and as
//!   a string in the next. Both are the same item, so the prompt stays the same.
//! - `system`, and the `system` messages that open the conversation, are one
//!   system message; a later one stays where it is.
//! - The API has no place for a message's [`Phase`], so it is worked out by the
//!   rule an engine gives one by ([`place_phases`]). An assistant's messages in a
//!   row are one turn, as the API has it.
//! - A last assistant message is continued, and the answer is what is new.
//! - An image or a file becomes a note in its place ([`Unseen`]).
//! - A `tool_result` whose `is_error` is true says so in a line ahead of its text
//!   ([`FAILED`]).
//! - A tool that says `defer_loading` is offered from where the conversation
//!   brings it up: in a `tool_result`'s `tool_reference` or a system message's
//!   `tool_addition`.
//!
//! # `signature` carries the reasoning
//!
//! The proxy keeps no conversation, so a `thinking` block's `signature` is the
//! reasoning's own text, marked as this proxy's ([`seal`]). It is **encoded, not
//! encrypted**, and signs nothing. Where a caller asks for `display: omitted` it
//! is the only place the text is. A signature that is not this proxy's is
//! another model's, and its block is left out.
//!
//! # What the API can say that an answer does not
//!
//! Which `stop_sequences` ended an answer is not known: it ends as `end_turn`.

use eidola_common::items::events::{Event, StartedItem, Usage};
use eidola_common::items::{Content, Incomplete, Item, Part, Phase, Role, Tool};
use eidola_common::prompt_rules::ReasoningEffort;
use hyper::StatusCode;
use serde_json::{Map, Value, json};

use super::answer::WholeAnswer;
use super::api;
use super::contract::{RequestRefusal, says_nothing};
use super::http::ErrorAnswer;
use super::reading::{
    Read, Reading, Rule, Unseen, content_of, is_integer, part, said, seal, system, unseal,
};
use super::request::ProxyRequest;

/// The header Claude Code names its session in, which names the request's
/// cache ([`ProxyRequest::prompt_cache_key`]).
pub(crate) const SESSION_HEADER: &str = "x-claude-code-session-id";

/// The members [`read`] reads.
const READ: &[&str] = &[
    "model",
    "messages",
    "system",
    "max_tokens",
    "tools",
    "tool_choice",
    "thinking",
    "output_config",
    "context_management",
    "stop_sequences",
    "temperature",
    "top_p",
    "top_k",
    "stream",
    "service_tier",
    "speed",
    // A tool's notes to itself about the request.
    "metadata",
];

/// The sampling members, by what the proxy's request calls each.
const SAMPLING: &[(&str, Rule)] = &[
    ("temperature", ("temperature", Value::is_number, "a number")),
    ("top_p", ("top_p", Value::is_number, "a number")),
    ("top_k", ("top_k", is_integer, "an integer")),
    ("stop", ("stop_sequences", is_strings, "a list of strings")),
];

fn is_strings(v: &Value) -> bool {
    v.as_array().is_some_and(|s| s.iter().all(Value::is_string))
}

/// What the answer to a request is written by.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reply {
    /// Whether a `thinking` block's text is left empty.
    omits_thinking: bool,
    /// The length of the text the answer goes on from, which the caller has.
    continued: usize,
}

/// The caller's name for the member the proxy's request calls `member`.
pub(crate) fn member(member: &str) -> &str {
    match member {
        "input" => "messages",
        "max_output_tokens" => "max_tokens",
        "reasoning_effort" => "output_config.effort",
        "stop" => "stop_sequences",
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// What is known of a request until all of it is read.
#[derive(Default)]
struct Draft {
    /// The tools the model is offered, and those it is not yet, or no longer,
    /// each with where it was declared.
    offered: Vec<(String, Tool)>,
    withheld: Vec<(String, Tool)>,
    /// The last effort asked for.
    effort: Option<&'static str>,
}

/// Read a caller's body. Refuses what makes it unanswerable, a member of the
/// wrong type, and a value no route honors that would change the answer.
pub(crate) fn read(body: &Value) -> Read<ProxyRequest> {
    let invalid = RequestRefusal::invalid;
    let object = body
        .as_object()
        .ok_or_else(|| invalid("", "the request body must be a JSON object"))?;
    let mut reading = Reading::<Draft>::default();
    reading.unknown_members(object);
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
    let model = typed("model", Value::is_string, "a string")?
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("model", "`model` is required"))?
        .to_string();
    let thinking = typed("thinking", Value::is_object, "an object")?.and_then(Value::as_object);
    if let Some(Value::Object(output)) = typed("output_config", Value::is_object, "an object")? {
        reading.output_config("output_config", output)?;
    }
    for (i, tool) in typed("tools", Value::is_array, "a list")?
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        reading.tool(&format!("tools.{i}"), tool)?;
    }
    if let Some(text) = typed("system", |v| v.is_string() || v.is_array(), "text")? {
        let parts = reading.parts("system", text)?;
        if !parts.is_empty() {
            reading.push("system".into(), system(content_of(parts)));
        }
    }
    let messages = typed("messages", Value::is_array, "a list of messages")?
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("messages", "`messages` is required"))?;
    for (i, message) in messages.iter().enumerate() {
        reading.message(&format!("messages.{i}"), message)?;
    }
    let mut reply = Reply::default();
    place_phases(&mut reading.input);
    if let Some(Item::Message {
        role: Role::Assistant,
        content: Content::Text(text),
        phase,
        status,
        ..
    }) = reading.input.last_mut()
    {
        (*phase, *status) = (None, Some(Incomplete::Incomplete));
        reply.continued = text.len();
    }

    let tool_choice = typed("tool_choice", Value::is_object, "an object")?
        .and_then(Value::as_object)
        .map(|choice| reading.tool_choice(choice))
        .transpose()?;
    let max_output_tokens = typed("max_tokens", Value::is_u64, "a whole number")?
        .and_then(Value::as_u64)
        .map(|cap| match cap {
            0 => Err(RequestRefusal::unsupported(
                "max_tokens",
                "this proxy cannot fill a cache without an answer: `max_tokens` must be at least 1",
            )),
            cap => Ok(u32::try_from(cap).unwrap_or(u32::MAX)),
        })
        .transpose()?;
    let mut sampling = Map::new();
    for (name, (member, ok, what)) in SAMPLING {
        if let Some(value) = typed(member, *ok, what)? {
            sampling.insert(name.to_string(), value.clone());
        }
    }
    let effort = reading.effort(thinking, &mut reply)?;
    let stream = typed("stream", Value::is_boolean, "a boolean")? == Some(&Value::Bool(true));

    for (from, tool) in std::mem::take(&mut reading.reply.offered) {
        reading.push_tool(from, tool);
    }
    Ok(ProxyRequest {
        model,
        input: reading.input,
        tools: reading.tools,
        tool_choice,
        max_output_tokens,
        reasoning_effort: effort.map(Value::from),
        effort_is_optional: true,
        sampling,
        // Named by a header, which the body's reader is not given.
        prompt_cache_key: None,
        stream,
        caller: None,
        left_out: reading.left_out,
        paths: reading.paths,
        reply: api::Reply::Messages(reply),
    })
}

/// Give each message of the assistant's the phase the engine that wrote it
/// gave it: `commentary` where a call comes right after it, and `final_answer`
/// anywhere else. The API loses it, and a prompt that is to repeat what was
/// generated needs it.
fn place_phases(items: &mut [Item]) {
    for i in 0..items.len() {
        let called = matches!(items.get(i + 1), Some(Item::FunctionCall { .. }));
        if let Item::Message {
            role: Role::Assistant,
            phase,
            ..
        } = &mut items[i]
        {
            *phase = Some(if called {
                Phase::Commentary
            } else {
                Phase::FinalAnswer
            });
        }
    }
}

const NOT_THE_CALLERS: &str = "this proxy runs no tools of its own, and offers a model only \
                               those the caller runs: leave it out";
/// The line ahead of a result whose `is_error` is true, which the model is told
/// no other way. **The same text every time**, whatever the result says: it is
/// part of the prompt, so the turns after it find the same prefix.
const FAILED: &str = "[This tool call failed.]";
const NO_SUCH_BLOCK: &str = "this proxy has no such content block: leave it out";

/// The name of a tool a `tool_reference` refers to: `tool_name` in a result,
/// `name` in a system message.
fn referred(block: &Value) -> Option<&str> {
    said(block.get("tool_name").or_else(|| block.get("name")))
}

impl Reading<Draft> {
    /// Note the body's own members that are left out.
    fn unknown_members(&mut self, object: &Map<String, Value>) {
        self.unknown("", object, READ);
        for (name, taken) in [
            ("service_tier", &["auto", "standard_only"][..]),
            ("speed", &["standard"][..]),
        ] {
            let value = object.get(name).filter(|value| !value.is_null());
            if value.is_some_and(|value| !taken.iter().any(|taken| value == taken)) {
                self.leave_out(
                    name,
                    format!("every request here is served alike: leave `{name}` out"),
                );
            }
        }
        // Keeping all the reasoning is what is done with it.
        let edits = object
            .get("context_management")
            .and_then(|settings| settings.get("edits"))
            .and_then(Value::as_array);
        for (i, edit) in edits.into_iter().flatten().enumerate() {
            if edit["type"] != "clear_thinking_20251015" || edit["keep"] != "all" {
                self.leave_out(
                    format!("context_management.edits.{i}"),
                    "this proxy shows a model the whole conversation: leave this edit out",
                );
            }
        }
    }

    fn message(&mut self, at: &str, message: &Value) -> Read<()> {
        let object = message
            .as_object()
            .ok_or_else(|| RequestRefusal::invalid(at, "a message must be an object"))?;
        let content = object.get("content").unwrap_or(&Value::Null);
        match object.get("role").and_then(Value::as_str) {
            Some("user") => {
                self.unknown(at, object, &["role", "content"]);
                self.user(at, content)
            }
            Some("assistant") => {
                self.unknown(at, object, &["role", "content"]);
                self.assistant(at, content)
            }
            Some("system") => {
                self.unknown(at, object, &["role", "content", "output_config"]);
                if let Some(Value::Object(output)) = object.get("output_config") {
                    self.output_config(&format!("{at}.output_config"), output)?;
                }
                let parts = self.parts(&format!("{at}.content"), content)?;
                if !parts.is_empty() {
                    let content = content_of(parts);
                    if !self.join_system(&content) {
                        self.push(at.to_string(), system(content));
                    }
                }
                Ok(())
            }
            _ => Err(RequestRefusal::invalid(
                format!("{at}.role"),
                r#"a message's `role` must be "user", "assistant" or "system""#,
            )),
        }
    }

    fn user(&mut self, at: &str, content: &Value) -> Read<()> {
        let said = |reading: &mut Self, parts: &mut Vec<Part>| {
            if !parts.is_empty() {
                let content = content_of(std::mem::take(parts));
                let item = Item::Message {
                    role: Role::User,
                    content,
                    phase: None,
                    status: None,
                    tokens: None,
                };
                reading.push(at.to_string(), item);
            }
        };
        let mut parts = Vec::new();
        for (i, block) in blocks(&format!("{at}.content"), content)?
            .iter()
            .enumerate()
        {
            let at = format!("{at}.content.{i}");
            let Some(result) = block
                .as_object()
                .filter(|block| block.get("type").is_some_and(|kind| kind == "tool_result"))
            else {
                parts.extend(self.shown(&at, block)?);
                continue;
            };
            said(self, &mut parts);
            self.unknown(&at, result, &["type", "tool_use_id", "content", "is_error"]);
            let mut output = match result.get("content") {
                None | Some(Value::Null) => Vec::new(),
                Some(content) => self.parts(&format!("{at}.content"), content)?,
            };
            if result.get("is_error") == Some(&Value::Bool(true)) {
                match output.first_mut() {
                    Some(first) => first.text.insert_str(0, &format!("{FAILED}\n")),
                    None => output.push(part(FAILED.into())),
                }
            }
            let output = match output.is_empty() {
                true => Content::Text(String::new()),
                false => content_of(output),
            };
            let item = Item::FunctionCallOutput {
                call_id: text(&at, result, "tool_use_id")?,
                output,
            };
            self.push(at, item);
        }
        said(self, &mut parts);
        Ok(())
    }

    fn assistant(&mut self, at: &str, content: &Value) -> Read<()> {
        for (i, block) in blocks(&format!("{at}.content"), content)?
            .iter()
            .enumerate()
        {
            let at = format!("{at}.content.{i}");
            let object = object_of(&at, block)?;
            let item = match object.get("type").and_then(Value::as_str) {
                Some("text") => match self.shown(&at, block)? {
                    Some(said) => Item::Message {
                        role: Role::Assistant,
                        content: Content::Text(said.text),
                        phase: None,
                        status: None,
                        tokens: None,
                    },
                    None => continue,
                },
                Some("thinking") => {
                    self.unknown(&at, object, &["type", "thinking", "signature"]);
                    let signature = object.get("signature").and_then(Value::as_str);
                    match signature.and_then(unseal) {
                        Some(content) => Item::Reasoning {
                            content,
                            status: None,
                            tokens: None,
                        },
                        None => {
                            self.leave_out(
                                format!("{at}.signature"),
                                "Invalid `signature` in `thinking` block: another server wrote \
                                 this reasoning, and this proxy cannot read it",
                            );
                            continue;
                        }
                    }
                }
                Some("tool_use") => {
                    self.unknown(&at, object, &["type", "id", "name", "input", "caller"]);
                    Item::FunctionCall {
                        call_id: text(&at, object, "id")?,
                        name: said(object.get("name"))
                            .ok_or_else(|| {
                                RequestRefusal::invalid(
                                    format!("{at}.name"),
                                    "a `tool_use` block must have a `name`",
                                )
                            })?
                            .to_string(),
                        arguments: match object.get("input") {
                            None | Some(Value::Null) => "{}".to_string(),
                            // Arguments that were no JSON, as this proxy gives
                            // them out.
                            Some(Value::String(arguments)) => arguments.clone(),
                            Some(input) => input.to_string(),
                        },
                        namespace: None,
                        tokens: None,
                    }
                }
                Some("compaction") => {
                    return Err(RequestRefusal::unsupported(
                        at,
                        "this block stands for a conversation this proxy was never sent: send \
                         the messages themselves",
                    ));
                }
                _ => {
                    self.leave_out(at, NO_SUCH_BLOCK);
                    continue;
                }
            };
            self.push(at, item);
        }
        Ok(())
    }

    /// What `content`, a string or a list of blocks, shows a model.
    fn parts(&mut self, at: &str, content: &Value) -> Read<Vec<Part>> {
        let mut parts = Vec::new();
        for (i, block) in blocks(at, content)?.iter().enumerate() {
            parts.extend(self.shown(&format!("{at}.{i}"), block)?);
        }
        Ok(parts)
    }

    /// What one block of a message, a result or the system prompt shows a
    /// model, if anything. Empty text is no text, as the API has it.
    fn shown(&mut self, at: &str, block: &Value) -> Read<Option<Part>> {
        let object = object_of(at, block)?;
        let source = |member: &str| block["source"][member].as_str();
        let text = match object.get("type").and_then(Value::as_str) {
            Some("text") => {
                self.unknown(at, object, &["type", "text", "citations"]);
                text(at, object, "text")?
            }
            Some("image") => self.unseen(at, Unseen::Image),
            Some("document") if source("type") == Some("text") => {
                source("data").unwrap_or_default().to_string()
            }
            Some("document" | "container_upload") => self.unseen(at, Unseen::File),
            Some("tool_reference") => {
                let name = referred(block).unwrap_or_default().to_string();
                if self.offer(&name) {
                    format!("The tool `{name}` can be called now.")
                } else {
                    self.leave_out(at, "no tool of this name is in `tools`");
                    String::new()
                }
            }
            Some("tool_addition" | "tool_removal") => {
                self.change_tools(at, object)?;
                String::new()
            }
            _ => {
                self.leave_out(at, NO_SUCH_BLOCK);
                String::new()
            }
        };
        Ok((!text.is_empty()).then(|| part(text)))
    }

    /// A tool of the body's, offered now or, where it says `defer_loading`,
    /// once the conversation brings it up.
    fn tool(&mut self, at: &str, value: &Value) -> Read<()> {
        let Some((name, tool)) = self.function(at, value)? else {
            return Ok(());
        };
        let draft = &self.reply;
        if draft
            .offered
            .iter()
            .chain(&draft.withheld)
            .any(|(_, known)| known.as_value()["name"] == name)
        {
            return Err(RequestRefusal::invalid(
                format!("{at}.name"),
                "another tool has this name",
            ));
        }
        let list = if value["defer_loading"] == true {
            &mut self.reply.withheld
        } else {
            &mut self.reply.offered
        };
        list.push((at.to_string(), tool));
        Ok(())
    }

    /// A tool the caller runs, with its name; `None` for one Anthropic's servers
    /// do, which is left out.
    fn function(&mut self, at: &str, value: &Value) -> Read<Option<(String, Tool)>> {
        let object = object_of(at, value)?;
        if object
            .get("type")
            .is_some_and(|kind| !kind.is_null() && kind != "custom")
        {
            self.leave_out(at, NOT_THE_CALLERS);
            return Ok(None);
        }
        self.unknown(
            at,
            object,
            &[
                "type",
                "name",
                "description",
                "input_schema",
                "strict",
                "defer_loading",
                "eager_input_streaming",
                "allowed_callers",
            ],
        );
        if object.get("strict") == Some(&Value::Bool(true)) {
            self.leave_out(
                format!("{at}.strict"),
                "this proxy cannot hold a call to its tool's schema: leave `strict` out",
            );
        }
        let callers = object.get("allowed_callers").and_then(Value::as_array);
        if callers.is_some_and(|callers| !callers.iter().any(|caller| caller == "direct")) {
            self.leave_out(
                format!("{at}.allowed_callers"),
                "this proxy offers a tool only to the model itself",
            );
            return Ok(None);
        }
        let name = text(at, object, "name")?;
        let mut tool = json!({"type": "function", "name": name});
        for (from, to) in [
            ("description", "description"),
            ("input_schema", "parameters"),
        ] {
            if let Some(value) = object.get(from).filter(|value| !value.is_null()) {
                tool[to] = value.clone();
            }
        }
        let tool = Tool::new(tool).map_err(|_| {
            RequestRefusal::invalid(
                at,
                "a tool has a `name`, a `description` and an `input_schema`",
            )
        })?;
        Ok(Some((name, tool)))
    }

    /// Offer the tool named `name`; false where there is none.
    fn offer(&mut self, name: &str) -> bool {
        let draft = &mut self.reply;
        if let Some(tool) = taken(&mut draft.withheld, name) {
            draft.offered.push(tool);
            return true;
        }
        draft
            .offered
            .iter()
            .any(|(_, tool)| tool.as_value()["name"] == name)
    }

    /// A system message's `tool_addition` or `tool_removal`. What is offered at
    /// the end of the conversation is what the model is shown, from its start.
    fn change_tools(&mut self, at: &str, block: &Map<String, Value>) -> Read<()> {
        let tool = block.get("tool").unwrap_or(&Value::Null);
        let adds = block["type"] == "tool_addition";
        if adds && tool["type"] == "tool_definition" {
            let at = format!("{at}.tool.definition");
            if let Some((name, tool)) = self.function(&at, &tool["definition"])? {
                let draft = &mut self.reply;
                taken(&mut draft.withheld, &name);
                let known = draft
                    .offered
                    .iter_mut()
                    .find(|(_, known)| known.as_value()["name"] == name);
                match known {
                    Some(known) => *known = (at, tool),
                    None => draft.offered.push((at, tool)),
                }
            }
            return Ok(());
        }
        let name = referred(tool).filter(|_| tool["type"] == "tool_reference");
        let changed = match name {
            Some(name) if adds => self.offer(name),
            Some(name) => {
                let draft = &mut self.reply;
                match taken(&mut draft.offered, name) {
                    Some(tool) => {
                        draft.withheld.push(tool);
                        true
                    }
                    None => false,
                }
            }
            None => false,
        };
        if !changed {
            self.leave_out(
                format!("{at}.tool"),
                "this refers to no tool this proxy can offer: leave it out",
            );
        }
        Ok(())
    }

    fn tool_choice(&mut self, choice: &Map<String, Value>) -> Read<Value> {
        self.unknown(
            "tool_choice",
            choice,
            &["type", "name", "disable_parallel_tool_use"],
        );
        let kind = choice.get("type").and_then(Value::as_str);
        if choice.get("disable_parallel_tool_use") == Some(&Value::Bool(true))
            && kind != Some("none")
            && !self.reply.offered.is_empty()
        {
            return Err(RequestRefusal::unsupported(
                "tool_choice.disable_parallel_tool_use",
                "this proxy cannot honor this: a model may answer with several tool calls; \
                 leave it out",
            ));
        }
        match (kind, said(choice.get("name"))) {
            (Some("auto"), _) => Ok("auto".into()),
            (Some("none"), _) => Ok("none".into()),
            (Some("any"), _) => Ok("required".into()),
            (Some("tool"), Some(name)) => Ok(json!({"type": "function", "name": name})),
            _ => Err(RequestRefusal::invalid(
                "tool_choice",
                r#"`type` must be "auto", "none", "any", or "tool" with a `name`"#,
            )),
        }
    }

    /// The body's `output_config`, or a system message's, whose effort holds
    /// from there on.
    fn output_config(&mut self, at: &str, output: &Map<String, Value>) -> Read<()> {
        self.unknown(at, output, &["effort", "format"]);
        if output
            .get("format")
            .is_some_and(|format| !says_nothing(format))
        {
            return Err(RequestRefusal::unsupported(
                format!("{at}.format"),
                "this proxy cannot hold an answer to a format: leave it out",
            ));
        }
        if let Some(effort) = output.get("effort").filter(|effort| !effort.is_null()) {
            let effort = match effort.as_str() {
                Some("max") => Some(ReasoningEffort::Xhigh),
                Some(effort) => ReasoningEffort::parse(effort),
                None => None,
            };
            let effort = effort.ok_or_else(|| {
                RequestRefusal::invalid(
                    format!("{at}.effort"),
                    r#"`effort` must be "low", "medium", "high", "xhigh" or "max""#,
                )
            })?;
            self.reply.effort = Some(effort.as_str());
        }
        Ok(())
    }

    /// The effort to reason at, by `thinking` and the effort asked for.
    fn effort(
        &mut self,
        thinking: Option<&Map<String, Value>>,
        reply: &mut Reply,
    ) -> Read<Option<&'static str>> {
        let asked = self.reply.effort;
        let Some(thinking) = thinking else {
            return Ok(asked);
        };
        self.unknown("thinking", thinking, &["type", "display", "budget_tokens"]);
        reply.omits_thinking = thinking.get("display").is_some_and(|d| d == "omitted");
        let budget = thinking.get("budget_tokens").and_then(Value::as_u64);
        if budget.is_some() {
            self.leave_out(
                "thinking.budget_tokens",
                "this proxy cannot hold reasoning to a budget: send `output_config.effort`",
            );
        }
        match thinking.get("type").and_then(Value::as_str) {
            Some("adaptive") => Ok(asked),
            Some("disabled") => Ok(Some("none")),
            Some("between_tools") => {
                self.leave_out(
                    "thinking.type",
                    "this proxy cannot have a model reason only between tool calls: send \
                     \"adaptive\" or \"disabled\"",
                );
                Ok(Some("none"))
            }
            Some("enabled") => Ok(asked.or(Some(match budget {
                Some(..4_096) => "low",
                Some(..16_384) => "medium",
                _ => "high",
            }))),
            _ => Err(RequestRefusal::invalid(
                "thinking.type",
                r#"`type` must be "adaptive", "enabled", "disabled" or "between_tools""#,
            )),
        }
    }
}

/// Take the tool named `name` out of `tools`.
fn taken(tools: &mut Vec<(String, Tool)>, name: &str) -> Option<(String, Tool)> {
    let at = tools
        .iter()
        .position(|(_, tool)| tool.as_value()["name"] == name)?;
    Some(tools.remove(at))
}

/// The blocks a message's content is; a string is one of text.
fn blocks<'a>(at: &str, content: &'a Value) -> Read<std::borrow::Cow<'a, [Value]>> {
    match content {
        Value::String(text) => Ok(vec![json!({"type": "text", "text": text})].into()),
        Value::Array(blocks) => Ok(blocks.into()),
        _ => Err(RequestRefusal::invalid(
            at,
            "this must be a string or a list of content blocks",
        )),
    }
}

fn object_of<'a>(at: &str, value: &'a Value) -> Read<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| RequestRefusal::invalid(at, "this must be an object"))
}

fn text(at: &str, object: &Map<String, Value>, member: &str) -> Read<String> {
    object
        .get(member)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| {
            RequestRefusal::invalid(
                format!("{at}.{member}"),
                format!("`{member}` must be a string"),
            )
        })
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A failure as the API says it: its status and its document.
///
/// **A conversation that does not fit is said as Anthropic says it**, `prompt
/// is too long`, which is what Claude Code looks for before it shortens one by
/// itself. So is one whose cost is more than a request may hold, which a
/// shorter conversation mends too.
pub(crate) fn error(answer: &ErrorAnswer<'_>) -> (StatusCode, Value) {
    let (status, message) = match answer.code {
        Some("context_length_exceeded" | "request_too_large") => (
            StatusCode::BAD_REQUEST,
            format!("prompt is too long: {}", answer.message),
        ),
        _ => (answer.status, answer.message.clone()),
    };
    let kind = match status.as_u16() {
        401 => "authentication_error",
        402 => "billing_error",
        403 => "permission_error",
        404 => "not_found_error",
        408 | 504 => "timeout_error",
        409 => "conflict_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        400..500 => "invalid_request_error",
        _ => "api_error",
    };
    let document = json!({"type": "error", "error": {"type": kind, "message": message}});
    (status, document)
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
    /// The next block's index.
    next: usize,
    /// Whether the last block begun is still open.
    open: bool,
}

/// One event's bytes.
fn event(event: Value) -> Vec<u8> {
    let kind = event["type"].as_str().unwrap_or_default();
    format!("event: {kind}\ndata: {event}\n\n").into_bytes()
}

impl Writer {
    pub(crate) fn new(reply: &Reply, model: &str) -> Self {
        Self {
            reply: reply.clone(),
            model: model.to_string(),
            id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
            next: 0,
            open: false,
        }
    }

    fn start(&mut self, block: Value) -> Vec<u8> {
        self.open = true;
        self.next += 1;
        event(json!({
            "type": "content_block_start", "index": self.next - 1, "content_block": block,
        }))
    }

    fn delta(&self, delta: Value) -> Vec<u8> {
        event(json!({
            "type": "content_block_delta", "index": self.next - 1, "delta": delta,
        }))
    }

    /// End the open block, if one is; `item` is what it was of.
    fn stop(&mut self, item: Option<&Item>) -> Vec<u8> {
        if !std::mem::take(&mut self.open) {
            return Vec::new();
        }
        let mut out = match item {
            Some(Item::Reasoning { content, .. }) => {
                self.delta(json!({"type": "signature_delta", "signature": seal(content)}))
            }
            _ => Vec::new(),
        };
        out.extend(event(
            json!({"type": "content_block_stop", "index": self.next - 1}),
        ));
        out
    }

    /// An item of the answer as a block, or `None` where it says nothing.
    fn block(&self, index: usize, item: &Item) -> Option<Value> {
        match item {
            Item::Message { .. } => {
                let text = crate::turn_items::said(item).unwrap_or_default();
                let text = match index {
                    0 => text.get(self.reply.continued..).unwrap_or_default(),
                    _ => text,
                };
                (!text.is_empty()).then(|| json!({"type": "text", "text": text}))
            }
            Item::Reasoning { content, .. } => Some(json!({
                "type": "thinking",
                "thinking": if self.reply.omits_thinking { "" } else { content.as_str() },
                "signature": seal(content),
            })),
            Item::FunctionCall {
                call_id,
                name,
                arguments,
                ..
            } => Some(json!({
                "type": "tool_use",
                "id": call_id,
                "name": name,
                // Arguments that are no JSON are given as they are, for the
                // caller to tell the model of.
                "input": match arguments.as_str() {
                    "" => json!({}),
                    text => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
                },
            })),
            // No answer holds one.
            Item::FunctionCallOutput { .. } | Item::Unfinished { .. } => None,
        }
    }

    fn message(&self, content: Vec<Value>, stop_reason: Value, usage: Option<Usage>) -> Value {
        json!({
            "id": self.id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": null,
            "usage": counted(usage),
        })
    }
}

/// An answer's token counts. `input_tokens` are those the cache did not hold,
/// as the API counts them.
fn counted(usage: Option<Usage>) -> Value {
    let usage = usage.unwrap_or(Usage {
        input_tokens: 0,
        cached_tokens: 0,
        output_tokens: 0,
        reasoning_tokens: 0,
    });
    json!({
        "input_tokens": usage.input_tokens.saturating_sub(usage.cached_tokens),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": usage.cached_tokens,
        "output_tokens": usage.output_tokens,
        "output_tokens_details": {"thinking_tokens": usage.reasoning_tokens},
    })
}

fn stop_reason(answer: &WholeAnswer) -> &'static str {
    let calls = |item: &Item| matches!(item, Item::FunctionCall { .. });
    if answer.answer.ending.truncated {
        "max_tokens"
    } else if answer.filtered {
        "refusal"
    } else if answer.answer.items.iter().any(calls) {
        "tool_use"
    } else {
        "end_turn"
    }
}

impl api::Writer for Writer {
    fn open(&mut self) -> Vec<u8> {
        // The counts are in the last event, which has them all.
        let message = self.message(Vec::new(), Value::Null, None);
        event(json!({"type": "message_start", "message": message}))
    }

    fn write(&mut self, event: &Event, items: &[Item]) -> Vec<u8> {
        match event {
            Event::ItemStarted { item, .. } => match item {
                StartedItem::Reasoning => {
                    self.start(json!({"type": "thinking", "thinking": "", "signature": ""}))
                }
                StartedItem::FunctionCall { call_id, name, .. } => self
                    .start(json!({"type": "tool_use", "id": call_id, "name": name, "input": {}})),
                // Begun with its first text, since a block may not be empty. An
                // unfinished item is the model's markup, which is not shown.
                StartedItem::Message | StartedItem::Unfinished => Vec::new(),
            },
            Event::ItemDelta { index, delta, .. } => match items.get(*index as usize) {
                _ if delta.is_empty() => Vec::new(),
                Some(Item::Message { .. }) => {
                    let mut out = match self.open {
                        true => Vec::new(),
                        false => self.start(json!({"type": "text", "text": ""})),
                    };
                    out.extend(self.delta(json!({"type": "text_delta", "text": delta})));
                    out
                }
                Some(Item::Reasoning { .. }) if self.reply.omits_thinking => Vec::new(),
                Some(Item::Reasoning { .. }) => {
                    self.delta(json!({"type": "thinking_delta", "thinking": delta}))
                }
                Some(Item::FunctionCall { .. }) => {
                    self.delta(json!({"type": "input_json_delta", "partial_json": delta}))
                }
                _ => Vec::new(),
            },
            Event::ItemDone { index, .. } => self.stop(items.get(*index as usize)),
            Event::Created { .. }
            | Event::NotContinuable
            | Event::Usage { .. }
            | Event::Done { .. }
            | Event::Refund { .. } => Vec::new(),
        }
    }

    fn finish(&mut self, answer: &WholeAnswer) -> Vec<u8> {
        let mut out = self.stop(answer.answer.items.last());
        out.extend(event(json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason(answer), "stop_sequence": null},
            "usage": counted(answer.usage),
        })));
        out.extend(event(json!({"type": "message_stop"})));
        out
    }

    fn fail(&mut self, error: &ErrorAnswer<'_>) -> Vec<u8> {
        event(self::error(error).1)
    }

    fn whole(&mut self, answer: &WholeAnswer) -> Value {
        let content = answer
            .answer
            .items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| self.block(i, item))
            .collect();
        self.message(content, stop_reason(answer).into(), answer.usage)
    }

    fn keep_alive(&self) -> Vec<u8> {
        event(json!({"type": "ping"}))
    }
}

#[cfg(test)]
mod tests;
