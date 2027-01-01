//! Items as the chat messages a prompt format is written for.
//!
//! The formats served today take turns: an assistant message is its reasoning,
//! then its text, then its calls. [`chat_messages`] is the one grouping of items
//! into such messages, for the node's renderers, for the rules of what each
//! format renders ([`check_prompt`]), and for a backend that speaks chat
//! completions.
//!
//! # The grouping
//!
//! It never changes the order of anything and never refuses an order. An
//! assistant's item joins the message before it only where it can come next in
//! one, and otherwise starts a message of its own:
//!
//! - reasoning always starts one;
//! - a message joins reasoning only;
//! - a call joins anything but a message whose phase is `final_answer`, which
//!   ended its turn.
//!
//! So a call with no output, which an interrupted tool round leaves behind,
//! stands as it is, and what the assistant said next is a message after it.
//! Reasoning between two calls likewise starts a second message, and the
//! outputs of both follow it in the order they were sent.
//!
//! Any list of chat messages can be written as items that group back into it.
//! Where two assistant messages in a row would join, the boundary is written
//! out: an answer's phase is `final_answer`, and calls that follow another
//! message's calls come after a message with empty content.

use serde_json::{Value, json};

use super::{Content, Item, Phase, Role, Tool};
use crate::engine_protocol::ContinueField;
use crate::prompt_rules::{self, Conversation, JsonKind, JsonView, PromptFormat, Refusal};

/// The author of a [`ChatMessage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    /// The output of a call.
    Tool,
}

impl ChatRole {
    /// Its spelling in a chat completion.
    pub const fn as_str(self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }
}

/// A function call of a [`ChatMessage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionCall<'a> {
    pub call_id: &'a str,
    pub name: &'a str,
    pub arguments: &'a str,
    pub namespace: Option<&'a str>,
}

/// One message, its texts borrowed from the items it was grouped from: they are
/// a run, in the order reasoning, content, calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage<'a> {
    pub role: ChatRole,
    pub reasoning: Option<&'a str>,
    /// `None` only for an assistant's that said nothing.
    pub content: Option<&'a Content>,
    pub calls: Vec<FunctionCall<'a>>,
    /// The call a tool message answers.
    pub call_id: Option<&'a str>,
    /// The index of its first item.
    pub first_item: usize,
}

impl ChatMessage<'_> {
    /// The message as a chat completion request carries it.
    pub fn to_value(&self) -> Value {
        let mut message = json!({"role": self.role.as_str(), "content": self.content});
        if let Some(reasoning) = self.reasoning {
            message["reasoning_content"] = json!(reasoning);
        }
        if let Some(call_id) = self.call_id {
            message["tool_call_id"] = json!(call_id);
        }
        if !self.calls.is_empty() {
            message["tool_calls"] = self
                .calls
                .iter()
                .map(|call| {
                    let mut value = json!({
                        "id": call.call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments},
                    });
                    if let Some(namespace) = call.namespace {
                        value["namespace"] = json!(namespace);
                    }
                    value
                })
                .collect();
        }
        message
    }
}

/// `items` grouped into chat messages (module docs).
pub fn chat_messages(items: &[Item]) -> Vec<ChatMessage<'_>> {
    let mut messages: Vec<ChatMessage<'_>> = Vec::new();
    // Whether the last message's content ended its turn.
    let mut ended = false;
    for (first_item, item) in items.iter().enumerate() {
        let new = |role| ChatMessage {
            role,
            reasoning: None,
            content: None,
            calls: Vec::new(),
            call_id: None,
            first_item,
        };
        let open = messages
            .last_mut()
            .filter(|message| message.role == ChatRole::Assistant && !ended);
        match item {
            Item::Message {
                role: Role::Assistant,
                content,
                phase,
                ..
            } => {
                match open {
                    Some(message) if message.content.is_none() && message.calls.is_empty() => {
                        message.content = Some(content);
                    }
                    _ => messages.push(ChatMessage {
                        content: Some(content),
                        ..new(ChatRole::Assistant)
                    }),
                }
                ended = *phase == Some(Phase::FinalAnswer);
            }
            Item::Message { role, content, .. } => messages.push(ChatMessage {
                content: Some(content),
                ..new(match role {
                    Role::System => ChatRole::System,
                    _ => ChatRole::User,
                })
            }),
            Item::Reasoning { content, .. } => {
                messages.push(ChatMessage {
                    reasoning: Some(content),
                    ..new(ChatRole::Assistant)
                });
                ended = false;
            }
            Item::FunctionCall {
                call_id,
                name,
                arguments,
                namespace,
                ..
            } => {
                let call = FunctionCall {
                    call_id,
                    name,
                    arguments,
                    namespace: namespace.as_deref(),
                };
                match open {
                    Some(message) => message.calls.push(call),
                    None => messages.push(ChatMessage {
                        calls: vec![call],
                        ..new(ChatRole::Assistant)
                    }),
                }
                ended = false;
            }
            Item::FunctionCallOutput { call_id, output } => messages.push(ChatMessage {
                content: Some(output),
                call_id: Some(call_id),
                ..new(ChatRole::Tool)
            }),
        }
    }
    messages
}

/// Whether `format` renders `input` with the `tools` shown to the model:
/// [`prompt_rules::check`] on the messages it groups into, refusing by the
/// members of the items. `continuation` is [`super::check`]'s.
pub fn check_prompt(
    format: PromptFormat,
    input: &[Item],
    tools: Option<&[Tool]>,
    continuation: Option<ContinueField>,
) -> Result<(), Refusal> {
    let messages = chat_messages(input);
    let views: Vec<View<'_>> = messages.iter().map(View::message).collect();
    let tools = tools.map(|tools| View::Array(tools.iter().map(View::tool).collect()));
    prompt_rules::check(
        format,
        &Conversation {
            messages: &views,
            tools: tools.as_ref(),
            continuation,
        },
    )
    .map_err(|refusal| Refusal {
        param: item_param(&messages, input.len(), &refusal.param),
        reason: refusal.reason,
    })
}

/// The path in the request of what the rules call `param` in its chat form.
fn item_param(messages: &[ChatMessage<'_>], items: usize, param: &str) -> String {
    /// `param` past `name[index]`, and the index.
    fn indexed<'p>(param: &'p str, name: &str) -> Option<(usize, &'p str)> {
        let (index, rest) = param
            .strip_prefix(name)?
            .strip_prefix('[')?
            .split_once(']')?;
        Some((index.parse().ok()?, rest))
    }
    let flat = |rest: &str| rest.strip_prefix(".function").unwrap_or(rest).to_string();

    if param == "continue_final_message" {
        return format!("input[{}].status", items.saturating_sub(1));
    }
    if let Some((t, rest)) = indexed(param, "tools") {
        return format!("tools[{t}]{}", flat(rest));
    }
    let Some((message, rest)) =
        indexed(param, "messages").and_then(|(m, rest)| Some((messages.get(m)?, rest)))
    else {
        return param.replacen("messages", "input", 1);
    };
    let first = message.first_item;
    let content = first + usize::from(message.reasoning.is_some());
    if let Some((c, rest)) = indexed(rest, ".tool_calls") {
        let call = content + usize::from(message.content.is_some()) + c;
        return format!("input[{call}]{}", flat(rest));
    }
    if rest == ".reasoning_content" {
        return format!("input[{first}].content");
    }
    match rest.strip_prefix(".content") {
        Some(rest) if message.role == ChatRole::Tool => format!("input[{content}].output{rest}"),
        Some(rest) => format!("input[{content}].content{rest}"),
        None => format!("input[{first}]{rest}"),
    }
}

/// A chat message or a tool as the rules read JSON, with no copy of a text.
#[derive(Debug)]
enum View<'a> {
    Null,
    Str(&'a str),
    Array(Vec<View<'a>>),
    Object(Vec<(&'a str, View<'a>)>),
    /// A value the rules do not look inside.
    Opaque(&'a Value),
}

impl<'a> View<'a> {
    fn message(message: &ChatMessage<'a>) -> View<'a> {
        let content = match message.content {
            None => View::Null,
            Some(Content::Text(text)) => View::Str(text),
            Some(Content::Parts(parts)) => View::Array(
                parts
                    .iter()
                    .map(|part| {
                        View::Object(vec![
                            ("type", View::Str("text")),
                            ("text", View::Str(&part.text)),
                        ])
                    })
                    .collect(),
            ),
        };
        let mut members = vec![
            ("role", View::Str(message.role.as_str())),
            ("content", content),
        ];
        members.extend(
            message
                .reasoning
                .map(|text| ("reasoning_content", View::Str(text))),
        );
        members.extend(message.call_id.map(|id| ("tool_call_id", View::Str(id))));
        if !message.calls.is_empty() {
            let calls = message.calls.iter().map(View::call).collect();
            members.push(("tool_calls", View::Array(calls)));
        }
        View::Object(members)
    }

    fn call(call: &FunctionCall<'a>) -> View<'a> {
        let mut members = vec![
            ("id", View::Str(call.call_id)),
            (
                "function",
                View::Object(vec![
                    ("name", View::Str(call.name)),
                    ("arguments", View::Str(call.arguments)),
                ]),
            ),
        ];
        members.extend(call.namespace.map(|n| ("namespace", View::Str(n))));
        View::Object(members)
    }

    fn tool(tool: &'a Tool) -> View<'a> {
        // As `Tool::to_chat` lays it out.
        let members = tool.as_value().as_object().into_iter().flatten();
        let (beside, within): (Vec<_>, Vec<_>) = members
            .filter(|(name, _)| *name != "type")
            .map(|(name, value)| (name.as_str(), View::value(name, value)))
            .partition(|(name, _)| *name == "namespace");
        let mut tool = beside;
        tool.push(("function", View::Object(within)));
        View::Object(tool)
    }

    /// A tool's member: its namespace may be an object the rules read, its
    /// schema is not.
    fn value(name: &str, value: &'a Value) -> View<'a> {
        match value {
            Value::Null => View::Null,
            Value::String(text) => View::Str(text),
            Value::Object(members) if name == "namespace" => View::Object(
                members
                    .iter()
                    .map(|(name, value)| (name.as_str(), View::value("", value)))
                    .collect(),
            ),
            _ => View::Opaque(value),
        }
    }
}

impl JsonView for View<'_> {
    fn kind(&self) -> JsonKind {
        match self {
            View::Null => JsonKind::Null,
            View::Str(_) => JsonKind::String,
            View::Array(_) => JsonKind::Array,
            View::Object(_) => JsonKind::Object,
            View::Opaque(value) => value.kind(),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            View::Str(text) => Some(text),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Self]> {
        match self {
            View::Array(values) => Some(values),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            View::Object(members) => members
                .iter()
                .find_map(|(name, value)| (*name == key).then_some(value)),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            View::Opaque(value) => JsonView::as_u64(*value),
            _ => None,
        }
    }

    fn is_zero(&self) -> bool {
        matches!(self, View::Opaque(value) if value.is_zero())
    }

    fn is_empty_object(&self) -> bool {
        match self {
            View::Object(members) => members.is_empty(),
            View::Opaque(value) => value.is_empty_object(),
            _ => false,
        }
    }
}
