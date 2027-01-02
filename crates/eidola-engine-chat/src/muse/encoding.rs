//! Muse Glimmer 1.5's prompt encoder.
//!
//! # Items, not chat messages
//!
//! The template is given chat messages and turns each into the format's own messages:
//! its reasoning, its text, its calls. An [`Item`] is one of those already, so the
//! items are rendered one by one. What the format says with a message's end, whether
//! the turn goes on, follows from the item and the one after it, as it does in the
//! template.
//!
//! An empty reasoning item, and an empty message before a call, are left out, as the
//! template leaves them out, and the prompt is the same as without them: what comes after
//! an item is the next one that is not left out. The last item is not where it is to be
//! continued.
//!
//! # Where this is not the template
//!
//! - **No text is rewritten.** The template writes `< |` for `<|` in every text it is
//!   given, and breaks up `<image>` and `<video>` the same way, so that no text can spell
//!   a control token. Here a text never becomes one whatever it spells
//!   ([`crate::Tokenizer::encode_prompt`]), and a model shown `xs < | f` for the
//!   F# `xs <| f` would write edits that do not match the file.
//! - **"Reasoning effort" stays as written** in the first system message, where the
//!   template writes "reasoning strength". So only a message that spells "Reasoning
//!   strength:" itself takes the place of the effort's line.
//! - **No date.** The template writes today's unless it is given none. A prompt must not
//!   depend on the node's clock, and a date would end a cached prefix at midnight.
//! - **An output is named after the last call before it** with its id, where the
//!   template takes the last one in the conversation: a later call never changes an
//!   earlier part of the prompt.
//!
//! Names keep the template's own quoting: a line break in one is a space, and in an
//! attribute `&`, `<`, `>` and quotes are XML's entities.
//!
//! # An answer that is continued
//!
//! The template always closes a message. Here a last item marked incomplete is left
//! open: the prompt ends with its text, as the model wrote it. And an unfinished item is
//! what the model wrote from the last end of a message on, its control tokens where
//! [`controls`] finds an answer's own header in the text.

use std::borrow::Cow;
use std::collections::HashMap;

use eidola_common::items::{Content, Incomplete, Item, Phase, Role, TokenLengths};
use eidola_common::prompt_rules::py_strip;

use super::grammar::controls;
use super::{ASSISTANT, BEGIN_OF_TEXT, EOM, EOT, MESSAGE, START};
use crate::args::ToolSchemas;
use crate::error::ChatError;
use crate::json::{self, Json};
use crate::prompt::{Prompt, Writer};
use crate::replay::{RunLengths, run_lengths};

/// How long the model is to reason, by the template's names.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    /// The template's default.
    #[default]
    Xhigh,
}

impl ReasoningEffort {
    pub const ALL: [ReasoningEffort; 4] = [
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ];

    /// The effort the template calls `name`.
    pub fn level(name: &str) -> Option<ReasoningEffort> {
        Self::ALL.into_iter().find(|effort| effort.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::Xhigh => "xhigh",
        }
    }

    /// The number the model is told.
    const fn strength(self) -> &'static str {
        match self {
            ReasoningEffort::Low => "8",
            ReasoningEffort::Medium => "32",
            ReasoningEffort::High => "256",
            ReasoningEffort::Xhigh => "512",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Written unless the first system message names a strength of its own.
    pub reasoning_effort: ReasoningEffort,
    /// End the prompt with the header of a new answer. A last item that is to be
    /// continued has one already.
    pub add_generation_prompt: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            reasoning_effort: ReasoningEffort::default(),
            add_generation_prompt: true,
        }
    }
}

/// A rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MusePrompt {
    pub prompt: Prompt,
    /// The token lengths the items were sent with, for
    /// [`crate::Tokenizer::encode_runs_as_sampled`].
    pub lengths: RunLengths,
    pub(super) ending: Ending,
    /// Where each item's message starts, and where its own text does.
    pub(super) items: Vec<(usize, usize)>,
}

/// What a prompt ends in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Ending {
    /// The header of a new answer.
    Turn,
    /// A finished message.
    Closed,
    /// The text of an item that is continued, which starts at `start`: reasoning, or a
    /// message that is `phase`.
    Text { start: usize, phase: Option<Phase> },
    /// An unfinished item's text, which starts at `start`; `first` where nothing of its
    /// answer is before it.
    Unfinished { start: usize, first: bool },
}

/// Renders `items` and the `tools` shown to the model, each a chat completion's
/// (`eidola_common::items::Tool::to_chat`).
pub fn encode(
    items: &[Item],
    tools: Option<&Json>,
    options: &EncodeOptions,
) -> Result<MusePrompt, ChatError> {
    let tools = declared(tools)?;
    let (instructions, rest) = match items.split_first() {
        Some((
            Item::Message {
                role: Role::System,
                content,
                ..
            },
            rest,
        )) => (Some(content), rest),
        _ => (None, items),
    };
    let mut out = Encoder::default();
    out.text.own(BEGIN_OF_TEXT);
    out.header("system");
    out.system(instructions, &tools, options.reasoning_effort);
    out.text.own(EOT);

    let first = items.len() - rest.len();
    out.items = vec![(0, 0); first];
    let following = following(rest);
    // The last call so far with each id.
    let mut calls: HashMap<&str, Cow<'_, str>> = HashMap::new();
    for (at, (item, next)) in rest.iter().zip(following).enumerate() {
        let from = out.text.text.len();
        out.items.push((from, from));
        if !is_rendered(item, next) {
            continue;
        }
        out.item(item, next, &calls, first + at)?;
        if let Item::FunctionCall {
            call_id,
            name,
            namespace,
            ..
        } = item
        {
            calls.insert(call_id, qualified(namespace.as_deref(), name));
        }
    }
    let start = out.items.last().map_or(0, |(_, text)| *text);
    let ending = match rest.last() {
        Some(Item::Unfinished { .. }) => Ending::Unfinished {
            start,
            first: !out.answered,
        },
        Some(item) if is_incomplete(item) => Ending::Text {
            start,
            phase: match item {
                Item::Message { phase, .. } => Some(phase.unwrap_or(Phase::FinalAnswer)),
                _ => None,
            },
        },
        _ if options.add_generation_prompt => {
            out.text.own(START);
            out.text.own(ASSISTANT);
            Ending::Turn
        }
        _ => Ending::Closed,
    };
    let prompt = out.text.finish();
    Ok(MusePrompt {
        prompt: match out.raw {
            Some(from) => prompt.ending_in(from),
            None => prompt,
        },
        lengths: out.lengths,
        ending,
        items: out.items,
    })
}

fn is_incomplete(item: &Item) -> bool {
    item.status() == Some(Incomplete::Incomplete)
}

/// Whether the prompt has a message for `item`, where `next` is the first item after it
/// that has one: not for reasoning that is empty, nor for an empty message before a call,
/// unless it is the answer. An item to be continued has one, whatever it holds.
fn is_rendered(item: &Item, next: Option<&Item>) -> bool {
    match item {
        _ if is_incomplete(item) => true,
        Item::Reasoning { content, .. } => !content.is_empty(),
        Item::Message {
            role: Role::Assistant,
            content,
            phase,
            ..
        } => {
            *phase == Some(Phase::FinalAnswer)
                || !matches!(next, Some(Item::FunctionCall { .. }))
                || content.texts().any(|text| !text.is_empty())
        }
        _ => true,
    }
}

/// For each of `items`, the first after it that the prompt has a message for: what
/// decides how its own message is written. In one pass from the end, however many are
/// left out.
fn following(items: &[Item]) -> Vec<Option<&Item>> {
    let mut next = None;
    let mut out: Vec<Option<&Item>> = items
        .iter()
        .rev()
        .map(|item| {
            let after = next;
            if is_rendered(item, after) {
                next = Some(item);
            }
            after
        })
        .collect();
    out.reverse();
    out
}

/// Whether the assistant says `item`.
fn is_assistants(item: &Item) -> bool {
    match item {
        Item::Message { role, .. } => *role == Role::Assistant,
        Item::Reasoning { .. } | Item::FunctionCall { .. } | Item::Unfinished { .. } => true,
        Item::FunctionCallOutput { .. } => false,
    }
}

#[derive(Default)]
struct Encoder {
    text: Writer,
    lengths: RunLengths,
    /// Where the run an unfinished item's text begins in starts.
    raw: Option<usize>,
    /// The last message is the assistant's.
    answered: bool,
    items: Vec<(usize, usize)>,
}

impl Encoder {
    /// The header of a message by `role`, which is not the assistant.
    fn header(&mut self, role: &str) {
        self.text.own(START);
        self.text.own(role);
        self.text.own(MESSAGE);
        self.answered = false;
    }

    /// The header of an assistant's message to `recipient`.
    fn header_to(&mut self, recipient: &str) {
        self.text.own(START);
        self.text.own(ASSISTANT);
        self.text.own(" to=");
        self.text.data(&one_line(recipient));
        self.text.own(MESSAGE);
        self.answered = true;
    }

    fn content(&mut self, content: &Content) {
        for text in content.texts() {
            self.text.data(text);
        }
    }

    /// `input[index]` of the request, which [`is_rendered`] before `next`, and the names
    /// of the `calls` before it by their ids.
    fn item(
        &mut self,
        item: &Item,
        next: Option<&Item>,
        calls: &HashMap<&str, Cow<'_, str>>,
        index: usize,
    ) -> Result<(), ChatError> {
        let goes_on = next.is_some_and(is_assistants);
        let calls_next = matches!(next, Some(Item::FunctionCall { .. }));
        let open = is_incomplete(item);
        // Where the item's text starts, and what ends its message.
        let (start, end) = match item {
            Item::Message {
                role: Role::Assistant,
                content,
                phase,
                ..
            } => {
                let (recipient, end) = match phase {
                    Some(Phase::Commentary) => ("commentary", EOM),
                    None if calls_next => ("commentary", EOM),
                    Some(Phase::FinalAnswer) | None => ("user", EOT),
                };
                self.header_to(recipient);
                let start = self.text.text.len();
                self.content(content);
                (start, end)
            }
            Item::Message { role, content, .. } => {
                self.header(match role {
                    Role::System => "system",
                    _ => "user",
                });
                let start = self.text.text.len();
                self.content(content);
                (start, EOT)
            }
            Item::Reasoning { content, .. } => {
                self.header_to("self");
                let start = self.text.text.len();
                self.text.data(content);
                (start, EOM)
            }
            Item::FunctionCall {
                name,
                arguments,
                namespace,
                ..
            } => {
                let name = qualified(namespace.as_deref(), name);
                let arguments = call_arguments(arguments).ok_or_else(|| {
                    ChatError::InvalidInput(format!(
                        "input[{index}].arguments must encode a JSON object"
                    ))
                })?;
                self.header_to(&name);
                let start = self.text.text.len();
                self.call(&name, &arguments);
                (start, if goes_on { EOM } else { EOT })
            }
            Item::FunctionCallOutput { call_id, output } => {
                // Under its call's name, or without one its id.
                let name = calls.get(call_id.as_str()).map_or(call_id.as_str(), |n| n);
                self.answered = false;
                self.text.own(START);
                self.text.own("tool ");
                self.text.data(&one_line(name));
                self.text.own(MESSAGE);
                let start = self.text.text.len();
                self.text.own("<tool_output name=\"");
                self.text.data(&attribute(name));
                self.text.own("\">\n");
                self.content(output);
                self.text.own("\n</tool_output>");
                (start, EOT)
            }
            Item::Unfinished { content, tokens } => {
                if next.is_some() {
                    return Err(ChatError::InvalidInput(format!(
                        "input[{index}]: an unfinished item is the last"
                    )));
                }
                self.unfinished(content, tokens.as_ref());
                return Ok(());
            }
        };
        self.items[index].1 = start;
        if self.text.text.len() > start
            && let Some(lengths) = item.tokens().and_then(|tokens| run_lengths(tokens.iter()))
        {
            self.lengths.push(start, lengths);
        }
        if !open {
            self.text.own(end);
        }
        Ok(())
    }

    /// The unfinished `text`, whose control tokens are where [`controls`] has them. Each
    /// of `tokens` is a token of it, a control token too.
    fn unfinished(&mut self, text: &str, tokens: Option<&TokenLengths>) {
        let first = !self.answered;
        if first {
            self.text.own(START);
            self.text.own(ASSISTANT);
        }
        let at = self.text.text.len();
        if let Some(last) = self.items.last_mut() {
            last.1 = at;
        }
        // The prompt's own `assistant` and the text after it are one run.
        let role = first.then_some(ASSISTANT.len());
        self.raw = Some(at - role.unwrap_or(0));
        if let Some(tokens) = tokens
            && let Some(lengths) = run_lengths(role.into_iter().chain(tokens.iter()))
        {
            self.lengths.end_in(lengths);
        }
        let mut from = 0;
        for control in controls(text, first) {
            self.text.data(&text[from..control.start]);
            self.text.own(&text[control.clone()]);
            from = control.end;
        }
        self.text.data(&text[from..]);
    }

    /// A call, as the template's `render_atem` writes one.
    fn call(&mut self, name: &str, arguments: &[(String, Json)]) {
        self.text.own("<atem:function_calls>\n<atem:invoke name=\"");
        self.text.data(&attribute(name));
        self.text.own("\">\n");
        for (name, value) in arguments {
            self.text.own("<atem:parameter name=\"");
            self.text.data(&attribute(name));
            self.text.own("\">");
            self.text.data(&argument(value));
            self.text.own("</atem:parameter>\n");
        }
        self.text.own("</atem:invoke>\n</atem:function_calls>");
    }

    /// The first message's text.
    fn system(
        &mut self,
        instructions: Option<&Content>,
        tools: &[Declared<'_>],
        effort: ReasoningEffort,
    ) {
        self.text.own(PREAMBLE);
        let instructions = instructions.filter(|content| !content.texts().all(str::is_empty));
        if let Some(content) = instructions {
            self.text.own("\n\n");
            self.content(content);
        }
        if !tools.is_empty() {
            self.text.own("\n\n");
            self.tools(tools);
        }
        let names_a_strength = instructions.is_some_and(|content| {
            let text: String = content.texts().collect();
            text.to_lowercase().contains("reasoning strength:")
        });
        if !names_a_strength {
            self.text.own("\n\nReasoning strength: ");
            self.text.own(effort.strength());
            self.text.own(".");
        }
        self.text.own("\n\n");
        self.recipients(tools);
    }

    /// The template's `render_tool_defs`: a line for each namespace, one for the tools in
    /// none, and then one for each tool.
    fn tools(&mut self, tools: &[Declared<'_>]) {
        self.text.own(TOOLS_HEAD);
        for declared in tools {
            let (name, description) = match declared {
                Declared::Namespace(namespace) => (namespace.name, namespace.description),
                Declared::Tool { first: true, .. } => ("", ""),
                Declared::Tool { .. } => continue,
            };
            self.text.own("\n{\"name\": ");
            self.string(name);
            self.text.own(", \"description\": ");
            self.string(description);
            self.text.own("}");
        }
        self.text.own("\n// Function schemas");
        for declared in tools {
            match declared {
                Declared::Namespace(namespace) => {
                    for tool in &namespace.tools {
                        self.tool(&qualified(Some(namespace.name), tool.name), tool);
                    }
                }
                Declared::Tool { tool, .. } => self.tool(tool.name, tool),
            }
        }
        self.text.own(TOOLS_TAIL);
    }

    fn tool(&mut self, name: &str, tool: &Tool<'_>) {
        self.text.own("\n{\"name\": ");
        self.string(name);
        self.text.own(", \"description\": ");
        self.string(tool.description);
        self.text.own(", \"parameters\": ");
        match tool.parameters {
            None => self
                .text
                .own("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"),
            Some(schema @ Json::Object(_)) if schema.get("additionalProperties").is_none() => {
                let schema = json::dumps_default(schema);
                self.text.data(&schema[..schema.len() - 1]);
                self.text.own(", \"additionalProperties\": false}");
            }
            Some(schema) => self.text.data(&json::dumps_default(schema)),
        }
        self.text.own("}");
    }

    /// `text` as a JSON string.
    fn string(&mut self, text: &str) {
        self.text
            .data(&json::dumps_default(&Json::Str(text.to_string())));
    }

    /// The template's `render_valid_recipients`.
    fn recipients(&mut self, tools: &[Declared<'_>]) {
        self.text.own(RECIPIENTS_HEAD);
        if !tools.is_empty() {
            self.text.own(RECIPIENTS_TOOL);
        }
        self.text.own(RECIPIENTS_TAIL);
        // In the order of their code points, which is their bytes'.
        let mut names: Vec<String> = tools
            .iter()
            .filter_map(|declared| match declared {
                Declared::Namespace(namespace) => Some(format!("{}.*", namespace.name)),
                Declared::Tool { tool, first: true } => {
                    Some(format!("[func_name] (e.g., {})", tool.name))
                }
                Declared::Tool { .. } => None,
            })
            .collect();
        names.sort_unstable();
        names.dedup();
        self.text.own("\"self\", \"commentary\", ");
        for name in names {
            self.text.own("\"");
            self.text.data(&one_line(&name));
            self.text.own("\", ");
        }
        self.text.own("\"user\".");
    }
}

/// A tool shown to the model.
struct Tool<'a> {
    name: &'a str,
    description: &'a str,
    /// `None` for none, or an empty one.
    parameters: Option<&'a Json>,
}

/// What the request declares, in the template's own terms: a tool in no namespace, or a
/// namespace with its tools.
enum Declared<'a> {
    Tool {
        tool: Tool<'a>,
        /// The first that is in no namespace.
        first: bool,
    },
    Namespace(Namespace<'a>),
}

struct Namespace<'a> {
    name: &'a str,
    description: &'a str,
    tools: Vec<Tool<'a>>,
}

/// The request's tools. The ones of a namespace are together, where its first one is, and
/// the first description given for it is its own. Two that differ and that the model would
/// call by one name are refused: nobody could say whose a call is.
fn declared(tools: Option<&Json>) -> Result<Vec<Declared<'_>>, ChatError> {
    let invalid = |t: usize, what: &str| ChatError::InvalidInput(format!("tools[{t}]{what}"));
    let tools = match tools {
        None | Some(Json::Null) => &[],
        Some(Json::Array(tools)) => tools.as_slice(),
        Some(_) => return Err(ChatError::InvalidInput("tools must be an array".into())),
    };
    let mut out: Vec<Declared<'_>> = Vec::new();
    let mut names = HashMap::new();
    for (t, tool) in tools.iter().enumerate() {
        let function = tool
            .get("function")
            .filter(|function| function.as_object().is_some())
            .ok_or_else(|| invalid(t, ".function must be an object"))?;
        let described = |of: &Json| {
            let given = of.get("description");
            matches!(given, None | Some(Json::Null | Json::Str(_)))
        };
        let name = function
            .get("name")
            .and_then(Json::as_str)
            .ok_or_else(|| invalid(t, ".name must be a string"))?;
        if !described(function) {
            return Err(invalid(t, ".description must be a string"));
        }
        let (namespace, about) = match tool.get("namespace") {
            None | Some(Json::Null) => ("", ""),
            Some(Json::Str(name)) => (name.as_str(), ""),
            Some(namespace) => {
                let name = namespace.get("name").and_then(Json::as_str);
                let Some(name) = name.filter(|_| described(namespace)) else {
                    return Err(invalid(
                        t,
                        ".namespace must be a string, or an object with a name and a description",
                    ));
                };
                (name, optional(namespace, "description"))
            }
        };
        let own = (namespace, name);
        if *names.entry(qualified(Some(namespace), name)).or_insert(own) != own {
            return Err(invalid(t, " is called by the name of another tool"));
        }
        let tool = Tool {
            name,
            description: optional(function, "description"),
            parameters: function.get("parameters").filter(|schema| says(schema)),
        };
        if namespace.is_empty() {
            let first = !out.iter().any(|d| matches!(d, Declared::Tool { .. }));
            out.push(Declared::Tool { tool, first });
            continue;
        }
        let known = out.iter_mut().find_map(|declared| match declared {
            Declared::Namespace(known) if known.name == namespace => Some(known),
            _ => None,
        });
        match known {
            Some(known) => {
                if known.description.is_empty() {
                    known.description = about;
                }
                known.tools.push(tool);
            }
            None => out.push(Declared::Namespace(Namespace {
                name: namespace,
                description: about,
                tools: vec![tool],
            })),
        }
    }
    Ok(out)
}

/// An object's string member, or nothing.
fn optional<'a>(object: &'a Json, member: &str) -> &'a str {
    object
        .get(member)
        .and_then(Json::as_str)
        .unwrap_or_default()
}

/// Whether the template takes `schema` for one: Python's truth value.
fn says(schema: &Json) -> bool {
    use eidola_common::prompt_rules::JsonView;
    match schema {
        Json::Null | Json::Bool(false) => false,
        Json::Bool(true) => true,
        Json::Int(_) | Json::Float(_) => !schema.is_zero(),
        Json::Str(text) => !text.is_empty(),
        Json::Array(items) => !items.is_empty(),
        Json::Object(members) => !members.is_empty(),
    }
}

/// The message a call with these `arguments` is written as, without its end; `None` where
/// they are no JSON object.
pub(super) fn call_message(name: &str, arguments: &str) -> Option<String> {
    let arguments = call_arguments(arguments)?;
    let mut out = Encoder::default();
    out.header_to(name);
    out.call(name, &arguments);
    Some(out.text.text)
}

/// The tools a request declares, by the names the model calls them by: what
/// [`super::OutputParser`] takes calls of.
#[derive(Clone, Debug)]
pub struct Tools {
    pub(super) schemas: ToolSchemas,
    /// The namespace and the name each tool of a namespace is declared with.
    pub(super) within: HashMap<String, (String, String)>,
}

/// The request's `tools`, for the parser.
pub fn tool_schemas(tools: Option<&Json>) -> Result<Tools, ChatError> {
    let mut functions = Vec::new();
    let mut within = HashMap::new();
    let mut add = |name: Cow<'_, str>, tool: &Tool<'_>| {
        let mut function = vec![("name".to_string(), Json::Str(name.into_owned()))];
        if let Some(parameters) = tool.parameters {
            function.push(("parameters".to_string(), parameters.clone()));
        }
        let function = ("function".to_string(), Json::Object(function));
        functions.push(Json::Object(vec![function]));
    };
    for declared in &declared(tools)? {
        match declared {
            Declared::Tool { tool, .. } => add(Cow::Borrowed(tool.name), tool),
            Declared::Namespace(namespace) => {
                for tool in &namespace.tools {
                    let name = qualified(Some(namespace.name), tool.name);
                    let declared = (namespace.name.to_string(), tool.name.to_string());
                    within.insert(name.to_string(), declared);
                    add(name, tool);
                }
            }
        }
    }
    Ok(Tools {
        schemas: ToolSchemas::from_tools(&Json::Array(functions)),
        within,
    })
}

/// The name the model calls a tool by.
fn qualified<'a>(namespace: Option<&str>, name: &'a str) -> Cow<'a, str> {
    match namespace {
        None | Some("") => Cow::Borrowed(name),
        Some(namespace) => Cow::Owned(format!("{namespace}.{name}")),
    }
}

/// A call's arguments; nothing at all is none.
fn call_arguments(text: &str) -> Option<Vec<(String, Json)>> {
    if py_strip(text).is_empty() {
        return Some(Vec::new());
    }
    match json::parse(text).ok()? {
        Json::Object(arguments) => Some(arguments),
        _ => None,
    }
}

/// An argument's value: a string as it is, and anything else as Python prints it, which
/// for lists and objects is their JSON.
fn argument(value: &Json) -> Cow<'_, str> {
    match value {
        Json::Str(text) => Cow::Borrowed(text),
        Json::Float(number) => Cow::Owned(json::py_float_repr(*number)),
        other => Cow::Owned(json::dumps_default(other)),
    }
}

/// The template's `esc_header`, but for its rewriting of text (module docs).
fn one_line(name: &str) -> Cow<'_, str> {
    if name.contains(['\r', '\n']) {
        Cow::Owned(name.replace(['\r', '\n'], " "))
    } else {
        Cow::Borrowed(name)
    }
}

/// The template's `esc_attr`, likewise.
pub(super) fn attribute(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '\r' | '\n' => out.push(' '),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

const PREAMBLE: &str = "You are an open source large language model trained by Meta \
Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.";

const TOOLS_HEAD: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata"#;

const TOOLS_TAIL: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

const RECIPIENTS_HEAD: &str = r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"#;

const RECIPIENTS_TOOL: &str = "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";

const RECIPIENTS_TAIL: &str = r#"- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "#;
