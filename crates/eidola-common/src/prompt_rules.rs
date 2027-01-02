//! What each prompt format accepts: the one definition of which conversations
//! an inference node renders, per format.
//!
//! A node renders a request in its model's own prompt format (the model's
//! chat template, or an encoder written to the model's reference), and a
//! format refuses some conversations the wire subset
//! ([`crate::engine_protocol`]) lets through: a system message after the
//! first, a conversation with no user query, a replayed tool call whose
//! `arguments` it cannot read, a continuation of a
//! message that does not follow its generation header. A node
//! that finds that out while rendering has already been paid for the request,
//! so the rule is stated once, here, and read twice:
//!
//! - **by the node, before it renders**: `eidola-server-engine`'s pipeline
//!   refuses a request with [`check`]'s answer and only then hands it to its
//!   renderer, which never refuses a request [`check`] accepts (its property
//!   tests generate conversations and hold the two to the same verdict, both
//!   ways);
//! - **by a client, before it pays**: the local proxy reads its route's
//!   architecture from the catalog row it priced, and refuses with the same
//!   answer before anything is issued, spent or sent.
//!
//! The domain is the wire subset: [`check`] assumes a request the gateway's
//! and the node's strict request types accept (roles `system`, `user`,
//! `assistant` and `tool`; text content; the subset's members), and is exact
//! there. Outside it, it never panics, and its answer does not matter: the
//! gateway refuses such a request before anything is spent.
//!
//! The rules read JSON through [`JsonView`], which the node's
//! order-preserving tree and `serde_json::Value` both implement, so the two
//! readers apply them to the request as each holds it. A string that encodes
//! JSON (a replayed tool call's `arguments`) is read by the node's own decoder
//! ([`crate::py_json`]).
//!
//! [`thinking`] is the same kind of rule for a request's thinking setting
//! (`reasoning_effort`): what it renders on a format, or
//! the refusal of one that would not apply as sent. The node renders with its
//! answer, and the property tests hold the two to each other as they do
//! [`check`].

use std::collections::HashMap;

use crate::architecture::Architecture;
use crate::engine_protocol::ContinueField;
use crate::py_json::{self, Json};

/// A prompt format: how a node renders a conversation for one family of
/// models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PromptFormat {
    /// MiMo-V2.6's chat template, which continues a message.
    MimoV26,
    /// DeepSeek-V4.1's prompt encoder, which continues a message.
    DeepSeekV41,
    /// Qwen3.8's chat template, which the node goes on from to continue a message.
    Qwen38,
    /// Qwen3.5's chat template, continued as Qwen3.8's is.
    Qwen35,
    /// Qwen4's prompt encoder, which continues a message.
    Qwen4,
    /// Muse Glimmer 1.5's prompt encoder, which continues a message or an
    /// unfinished item.
    MuseGlimmer15,
}

impl PromptFormat {
    /// Every format.
    pub const ALL: [PromptFormat; 6] = [
        PromptFormat::MimoV26,
        PromptFormat::DeepSeekV41,
        PromptFormat::Qwen38,
        PromptFormat::Qwen35,
        PromptFormat::Qwen4,
        PromptFormat::MuseGlimmer15,
    ];

    /// Whether a request may continue a final message in this format
    /// (`continue_final_message`), which its renderer then writes exactly as the
    /// model wrote it. [`check`] refuses a continuation in a format that cannot.
    /// Whether one answer can go on is the engine's to say.
    pub const fn continues_messages(self) -> bool {
        match self {
            PromptFormat::MimoV26
            | PromptFormat::DeepSeekV41
            | PromptFormat::Qwen38
            | PromptFormat::Qwen35
            | PromptFormat::Qwen4
            | PromptFormat::MuseGlimmer15 => true,
        }
    }

    /// Whether a request may end with an unfinished item
    /// ([`crate::items::Item::Unfinished`]) in this format, and so whether a
    /// node gives one out. [`check`] refuses one in every other format: in the
    /// client before it pays, in the gateway before it takes a spend, and in
    /// the node before it renders.
    pub const fn continues_unfinished(self) -> bool {
        match self {
            PromptFormat::DeepSeekV41 | PromptFormat::Qwen4 | PromptFormat::MuseGlimmer15 => true,
            PromptFormat::MimoV26 | PromptFormat::Qwen38 | PromptFormat::Qwen35 => false,
        }
    }

    /// Whether the format can be told not to reason. [`thinking`] refuses
    /// `none` in one that cannot, and [`offered_efforts`] leaves it out.
    pub const fn can_go_without_reasoning(self) -> bool {
        !matches!(self, PromptFormat::MuseGlimmer15)
    }

    /// Whether the format renders a system message only as the first message
    /// ([`check`] refuses a later one).
    pub const fn system_only_first(self) -> bool {
        matches!(self, PromptFormat::Qwen38 | PromptFormat::Qwen35)
    }
}

impl Architecture {
    /// The prompt format a node renders this architecture's requests in.
    pub const fn prompt_format(self) -> PromptFormat {
        match self {
            Architecture::MimoV26Flash | Architecture::MimoV26Pro => PromptFormat::MimoV26,
            Architecture::DeepSeekV41Flash => PromptFormat::DeepSeekV41,
            Architecture::Qwen38Dense27B => PromptFormat::Qwen38,
            Architecture::Qwen35Dense2B | Architecture::Qwen35Dense08B => PromptFormat::Qwen35,
            Architecture::Qwen4Moe35BA3B => PromptFormat::Qwen4,
            Architecture::MuseGlimmer15Dense30B => PromptFormat::MuseGlimmer15,
        }
    }
}

/// A JSON value's type, with a boolean's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonKind {
    Null,
    Bool(bool),
    Number,
    String,
    Array,
    Object,
}

/// A JSON value as the rules read it.
pub trait JsonView: Sized {
    fn kind(&self) -> JsonKind;
    fn as_str(&self) -> Option<&str>;
    fn as_array(&self) -> Option<&[Self]>;
    /// An object's member `key` (its last value, where the key is repeated);
    /// `None` when it has none, or is not an object.
    fn get(&self, key: &str) -> Option<&Self>;
    /// An integer from 0 to `u64::MAX`; `None` for any other value, a float
    /// included.
    fn as_u64(&self) -> Option<u64>;
    /// Whether a number is zero.
    fn is_zero(&self) -> bool;
    /// Whether an object has no member.
    fn is_empty_object(&self) -> bool;
}

impl JsonView for serde_json::Value {
    fn kind(&self) -> JsonKind {
        use serde_json::Value;
        match self {
            Value::Null => JsonKind::Null,
            Value::Bool(b) => JsonKind::Bool(*b),
            Value::Number(_) => JsonKind::Number,
            Value::String(_) => JsonKind::String,
            Value::Array(_) => JsonKind::Array,
            Value::Object(_) => JsonKind::Object,
        }
    }

    fn as_str(&self) -> Option<&str> {
        serde_json::Value::as_str(self)
    }

    fn as_array(&self) -> Option<&[Self]> {
        serde_json::Value::as_array(self).map(Vec::as_slice)
    }

    fn get(&self, key: &str) -> Option<&Self> {
        self.as_object()?.get(key)
    }

    fn as_u64(&self) -> Option<u64> {
        serde_json::Value::as_u64(self)
    }

    fn is_zero(&self) -> bool {
        // Integers first: an `f64` cannot tell a large one from zero's
        // neighbours, though it never rounds one to zero.
        match self {
            serde_json::Value::Number(n) => {
                n.as_u64() == Some(0)
                    || n.as_i64() == Some(0)
                    || (n.is_f64() && n.as_f64() == Some(0.0))
            }
            _ => false,
        }
    }

    fn is_empty_object(&self) -> bool {
        self.as_object().is_some_and(serde_json::Map::is_empty)
    }
}

fn is_null<J: JsonView>(value: Option<&J>) -> bool {
    value.is_none_or(|v| v.kind() == JsonKind::Null)
}

fn is_object<J: JsonView>(value: &J) -> bool {
    value.kind() == JsonKind::Object
}

/// Python's truth value of a JSON value.
fn truthy<J: JsonView>(value: &J) -> bool {
    match value.kind() {
        JsonKind::Null => false,
        JsonKind::Bool(b) => b,
        JsonKind::Number => !value.is_zero(),
        JsonKind::String => !value.as_str().unwrap_or_default().is_empty(),
        JsonKind::Array => !value.as_array().unwrap_or_default().is_empty(),
        JsonKind::Object => !value.is_empty_object(),
    }
}

/// Python's `str.isspace` for one character: what `str.strip()` strips, and
/// so what the chat templates' `trim` strips.
pub fn is_py_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{9}'..='\u{d}'
            | '\u{1c}'..='\u{20}'
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_whitespace)
}

/// A conversation as a node renders it: what the rules read of a request.
#[derive(Clone, Copy, Debug)]
pub struct Conversation<'a, J> {
    /// `messages`.
    pub messages: &'a [J],
    /// The tools shown to the model: the request's `tools`, `None` when it
    /// has none or its `tool_choice` is `"none"` (a node then renders none).
    pub tools: Option<&'a J>,
    /// The final message's field a continuation extends
    /// ([`crate::engine_protocol::check_continuation`]), or `None`.
    pub continuation: Option<ContinueField>,
    /// The request ends with an unfinished item, which is in no message. It goes on
    /// from the last one where that is an assistant's, and is the first of its turn
    /// after any other.
    pub unfinished: bool,
}

/// Why a format refuses a request: the member refused, by its path in the
/// request (`messages[2].tool_calls[0]`), and a fixed sentence that never
/// quotes the request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub param: String,
    pub reason: &'static str,
}

impl Refusal {
    fn new(param: impl Into<String>, reason: &'static str) -> Refusal {
        Refusal {
            param: param.into(),
            reason,
        }
    }
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.param, self.reason)
    }
}

impl std::error::Error for Refusal {}

const NEVER_CONTINUES: &str =
    "this model's format cannot continue a message: its answers are never continuable";
const NEVER_UNFINISHED: &str = "this model's format cannot continue an unfinished item";
const TOOLS_ARRAY: &str = "tools must be an array";
const TOOL_OBJECT: &str = "a tool must be an object";
const CALLS_ARRAY: &str = "tool_calls must be an array";
const CALL_OBJECT: &str = "a tool call must be an object";
const FUNCTION_OBJECT: &str = "a tool call's function must be an object";
const NAME_STRING: &str = "a tool call's name must be a string";
const LATER_SYSTEM: &str =
    "this model takes a system message only first: merge the instruction into the leading one";
const NO_USER_QUERY: &str =
    "this model answers a user's query: send a user message that is not a tool response";
const QWEN_ARGUMENTS: &str = "this model replays a tool call's arguments only as an object, or \
                              a string that encodes one";
const QWEN35_EMPTY_ARGUMENTS: &str = "this model replays a tool call's arguments only as an object, or a non-empty string that \
     encodes one";
const THINK_ACROSS_PARTS: &str = "this model reads an assistant's reasoning out of a `</think>` in \
                                  its content: spell it within one content part, or send the \
                                  reasoning as reasoning_content";
const QWEN4_ARGUMENTS: &str = "this model replays a tool call's arguments only as an object or a \
                               list of objects, or a string that encodes one";
const QWEN4_ID: &str = "a tool call's id must not be an array or an object";
const DEEPSEEK_IMAGE: &str = "this model is served text only: its image placeholder is refused";
const DEEPSEEK_NULL_CONTENT: &str = "this model takes no null content for a user or tool message";
const DEEPSEEK_ENDING: &str = "this model answers a user, tool or mid-conversation system \
                               message: the last message must be one";
const DEEPSEEK_CONTINUED: &str = "this model continues an assistant message only where it \
                                  answers a user, tool or mid-conversation system message: the \
                                  message before the continued one must be one";
const DEEPSEEK_STRING: &str = "this member must be a string";
const DEEPSEEK_NAMESPACE: &str = "a tool's namespace must be a string, or an object with a name";
const DEEPSEEK_NAME_PARTS: &str =
    "a tool name holds at most one \"::\", agreeing with the tool's namespace";
const DEEPSEEK_ARGUMENTS_MISSING: &str = "this model replays a tool call only with its arguments";
const DEEPSEEK_ARGUMENTS: &str = "a tool call's string arguments must decode without a lone \
                                  surrogate or nesting deeper than the model reads";
const DEEPSEEK_DESCRIPTION: &str = "a namespaced tool's description must be a string";
const MUSE_ARGUMENTS: &str =
    "this model replays a tool call's arguments only as a string that encodes an object";
const MUSE_NAMESPACE: &str =
    "a tool's namespace must be a string, or an object with a name and a description";
const MUSE_NAME: &str = "this model calls a tool by a name of one word without `<`, and `self`, \
                         `user` and `commentary` are its own";
const MUSE_AMBIGUOUS: &str = "this model would call this tool by the name of another one";
const MIMO_ARGUMENTS: &str =
    "this model replays a tool call's arguments only as an object, or a string that encodes one";

/// Whether `format` renders `request`: `Ok`, or the refusal a node answers
/// it with. Exact on the wire subset (module docs).
pub fn check<J: JsonView>(
    format: PromptFormat,
    request: &Conversation<'_, J>,
) -> Result<(), Refusal> {
    if request.continuation.is_some() && !format.continues_messages() {
        return Err(Refusal::new("continue_final_message", NEVER_CONTINUES));
    }
    if request.unfinished && !format.continues_unfinished() {
        return Err(Refusal::new("unfinished", NEVER_UNFINISHED));
    }
    match format {
        PromptFormat::MimoV26 => mimo(request),
        PromptFormat::DeepSeekV41 => deepseek(request),
        PromptFormat::Qwen38 => qwen(request, true),
        PromptFormat::Qwen35 => qwen(request, false),
        PromptFormat::Qwen4 => qwen4(request),
        PromptFormat::MuseGlimmer15 => muse(request),
    }
}

fn role<J: JsonView>(message: &J) -> Option<&str> {
    message.get("role")?.as_str()
}

/// `tool_calls` that must be an array, its calls, or none.
fn calls<'a, J: JsonView>(message: &'a J, at: &str) -> Result<&'a [J], Refusal> {
    match message.get("tool_calls") {
        None => Ok(&[]),
        Some(calls) if calls.kind() == JsonKind::Null => Ok(&[]),
        Some(calls) => calls
            .as_array()
            .ok_or_else(|| Refusal::new(format!("{at}.tool_calls"), CALLS_ARRAY)),
    }
}

/// A message's content as the Qwen templates' `render_content` writes it:
/// a string, or its parts' texts joined; nothing when absent or `null`.
fn content_text<J: JsonView>(message: &J) -> String {
    match message.get("content") {
        Some(content) => match (content.as_str(), content.as_array()) {
            (Some(text), _) => text.to_string(),
            (_, Some(parts)) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(J::as_str))
                .collect(),
            _ => String::new(),
        },
        None => String::new(),
    }
}

/// Whether a user message's content is a query rather than a turn of tool
/// results, as the Qwen templates tell them apart: stripped, it is not
/// wrapped in `<tool_response>` … `</tool_response>`.
fn is_user_query(text: &str) -> bool {
    let text = py_strip(text);
    !(text.starts_with("<tool_response>") && text.ends_with("</tool_response>"))
}

/// Qwen3.8's and Qwen3.5's templates, and the domain the node renders them
/// in.
fn qwen<J: JsonView>(request: &Conversation<'_, J>, qwen38: bool) -> Result<(), Refusal> {
    if let Some(tools) = request.tools.filter(|t| t.kind() != JsonKind::Null) {
        let tools = tools
            .as_array()
            .ok_or_else(|| Refusal::new("tools", TOOLS_ARRAY))?;
        if let Some(t) = tools.iter().position(|tool| !is_object(tool)) {
            return Err(Refusal::new(format!("tools[{t}]"), TOOL_OBJECT));
        }
    }
    let mut query = false;
    for (m, message) in request.messages.iter().enumerate() {
        let at = format!("messages[{m}]");
        match role(message) {
            Some("system") if m > 0 => return Err(Refusal::new(at, LATER_SYSTEM)),
            Some("user") => query |= is_user_query(&content_text(message)),
            Some("assistant") => {
                for (c, call) in calls(message, &at)?.iter().enumerate() {
                    qwen_call(call, &format!("{at}.tool_calls[{c}]"), qwen38)?;
                }
                if !qwen38 {
                    qwen35_reasoning(message, &at)?;
                }
            }
            _ => {}
        }
    }
    if !query {
        return Err(Refusal::new("messages", NO_USER_QUERY));
    }
    Ok(())
}

fn qwen_call<J: JsonView>(call: &J, at: &str, qwen38: bool) -> Result<(), Refusal> {
    if !is_object(call) {
        return Err(Refusal::new(at, CALL_OBJECT));
    }
    // The template reads the call's `function` when it has one, else the
    // call itself.
    let (body, at) = match call.get("function") {
        Some(function) => (function, format!("{at}.function")),
        None => (call, at.to_string()),
    };
    if !is_object(body) {
        return Err(Refusal::new(at, FUNCTION_OBJECT));
    }
    if body.get("name").and_then(J::as_str).is_none() {
        return Err(Refusal::new(format!("{at}.name"), NAME_STRING));
    }
    let at = format!("{at}.arguments");
    match body.get("arguments") {
        None => Ok(()),
        Some(arguments) => match (arguments.kind(), arguments.as_str()) {
            (JsonKind::Object, _) => Ok(()),
            (_, Some("")) if qwen38 => Ok(()),
            (_, Some("")) => Err(Refusal::new(at, QWEN35_EMPTY_ARGUMENTS)),
            (_, Some(text)) => match py_json::parse(text) {
                Ok(Json::Object(_)) => Ok(()),
                _ => Err(Refusal::new(at, QWEN_ARGUMENTS)),
            },
            _ => Err(Refusal::new(at, QWEN_ARGUMENTS)),
        },
    }
}

/// Qwen3.5's template reads an assistant's reasoning out of its content when
/// it has no `reasoning_content` string, testing the content for `</think>`.
/// The node finds the request's data in the prompt by rendering it again
/// with each content part marked, and a `</think>` spelled only across two
/// parts is no longer one there: the two renders differ, and the node
/// cannot tell the data from the template's text.
fn qwen35_reasoning<J: JsonView>(message: &J, at: &str) -> Result<(), Refusal> {
    const THINK_END: &str = "</think>";
    if message
        .get("reasoning_content")
        .is_some_and(|r| r.kind() == JsonKind::String)
    {
        return Ok(());
    }
    let Some(parts) = message.get("content").and_then(J::as_array) else {
        return Ok(());
    };
    let texts = || {
        parts
            .iter()
            .filter_map(|p| p.get("text").and_then(J::as_str))
    };
    let joined: String = texts().collect();
    if joined.contains(THINK_END) && !texts().any(|t| t.contains(THINK_END)) {
        return Err(Refusal::new(format!("{at}.content"), THINK_ACROSS_PARTS));
    }
    Ok(())
}

/// Qwen4's encoder.
fn qwen4<J: JsonView>(request: &Conversation<'_, J>) -> Result<(), Refusal> {
    if let Some(tools) = request.tools.filter(|t| truthy(*t)) {
        let tools = tools
            .as_array()
            .ok_or_else(|| Refusal::new("tools", TOOLS_ARRAY))?;
        if let Some(t) = tools.iter().position(|tool| !is_object(tool)) {
            return Err(Refusal::new(format!("tools[{t}]"), TOOL_OBJECT));
        }
    }
    // Python's `str()` of an id an array or an object would match on its
    // `repr`, which the encoder refuses rather than imitates.
    let plain_id = |id: Option<&J>, at: String| match id {
        Some(id) if matches!(id.kind(), JsonKind::Array | JsonKind::Object) => {
            Err(Refusal::new(at, QWEN4_ID))
        }
        _ => Ok(()),
    };
    for (m, message) in request.messages.iter().enumerate() {
        let at = format!("messages[{m}]");
        match role(message) {
            Some("assistant") => {
                let given = message.get("tool_calls");
                // The ids order the tool results after it, read from any
                // array of calls.
                for (c, call) in given
                    .and_then(J::as_array)
                    .unwrap_or_default()
                    .iter()
                    .enumerate()
                {
                    if is_object(call) {
                        plain_id(call.get("id"), format!("{at}.tool_calls[{c}].id"))?;
                    }
                }
                let Some(given) = given.filter(|calls| truthy(*calls)) else {
                    continue;
                };
                let calls = given
                    .as_array()
                    .ok_or_else(|| Refusal::new(format!("{at}.tool_calls"), CALLS_ARRAY))?;
                for (c, call) in calls.iter().enumerate() {
                    qwen4_call(call, &format!("{at}.tool_calls[{c}]"))?;
                }
            }
            Some("tool") => {
                let (id, key) = match message.get("tool_call_id") {
                    Some(id) => (Some(id), "tool_call_id"),
                    None => (message.get("id"), "id"),
                };
                plain_id(id, format!("{at}.{key}"))?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn qwen4_call<J: JsonView>(call: &J, at: &str) -> Result<(), Refusal> {
    if !is_object(call) {
        return Err(Refusal::new(at, CALL_OBJECT));
    }
    // A `function` object holds the call; anything else in its place leaves
    // the call itself to.
    let body = call
        .get("function")
        .filter(|f| is_object(*f))
        .unwrap_or(call);
    if body
        .get("name")
        .is_some_and(|n| n.kind() != JsonKind::String)
    {
        return Err(Refusal::new(format!("{at}.name"), NAME_STRING));
    }
    let arguments = body.get("arguments");
    let accepted = match arguments.map(|a| (a.kind(), a)) {
        None | Some((JsonKind::Null | JsonKind::Object, _)) => true,
        Some((JsonKind::String, text)) => {
            let text = py_strip(text.as_str().unwrap_or_default());
            text.is_empty()
                || match py_json::parse_python_lenient(text) {
                    Ok(Json::Object(_)) => true,
                    Ok(Json::Array(items)) => items.iter().all(|i| matches!(i, Json::Object(_))),
                    _ => false,
                }
        }
        Some((JsonKind::Array, items)) => {
            items.as_array().unwrap_or_default().iter().all(is_object)
        }
        Some(_) => false,
    };
    if !accepted {
        return Err(Refusal::new(format!("{at}.arguments"), QWEN4_ARGUMENTS));
    }
    Ok(())
}

/// DeepSeek-V4.1's encoder, and the prompt ending the node answers.
fn deepseek<J: JsonView>(request: &Conversation<'_, J>) -> Result<(), Refusal> {
    const IMAGE_PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
    let image = |text: &str, at: String| {
        if text.contains(IMAGE_PLACEHOLDER) {
            Err(Refusal::new(at, DEEPSEEK_IMAGE))
        } else {
            Ok(())
        }
    };
    for (m, message) in request.messages.iter().enumerate() {
        let at = format!("messages[{m}]");
        let role = role(message);
        match message.get("content") {
            None => {}
            Some(content) => match content.kind() {
                JsonKind::Null => {
                    if matches!(role, Some("user" | "tool")) {
                        return Err(Refusal::new(format!("{at}.content"), DEEPSEEK_NULL_CONTENT));
                    }
                }
                JsonKind::String => {
                    image(
                        content.as_str().unwrap_or_default(),
                        format!("{at}.content"),
                    )?;
                }
                JsonKind::Array => {
                    for (p, part) in content.as_array().unwrap_or_default().iter().enumerate() {
                        if let Some(text) = part.get("text").and_then(J::as_str) {
                            image(text, format!("{at}.content[{p}].text"))?;
                        }
                    }
                }
                _ => {}
            },
        }
        let reasoning = format!("{at}.reasoning_content");
        match message.get("reasoning_content") {
            None => {}
            Some(r) if r.kind() == JsonKind::Null => {}
            Some(r) => match r.as_str() {
                Some(text) => image(text, reasoning)?,
                None => return Err(Refusal::new(reasoning, DEEPSEEK_STRING)),
            },
        }
        // The encoder reads every message's calls, whatever its role.
        for (c, call) in calls(message, &at)?.iter().enumerate() {
            deepseek_call(call, &format!("{at}.tool_calls[{c}]"))?;
        }
    }
    if let Some(tools) = request.tools.filter(|t| truthy(*t)) {
        let tools = tools
            .as_array()
            .ok_or_else(|| Refusal::new("tools", TOOLS_ARRAY))?;
        for (t, tool) in tools.iter().enumerate() {
            deepseek_tool(tool, &format!("tools[{t}]"))?;
        }
    }
    // The encoder opens a new assistant turn only after a user turn (tool
    // results join one) or a system message after the first. Request tools
    // add a system message first only where there is none, so a lone system
    // message stays the first, and a system message after another message
    // is never the first. A new turn's prompt ends with that opening; a
    // continuation's ends inside the assistant message right after it.
    let opens_a_turn = |at: usize| match request.messages.get(at).and_then(role) {
        Some("user" | "tool") => true,
        Some("system") => at > 0,
        _ => false,
    };
    let count = request.messages.len();
    let last = request.messages.last().and_then(role);
    if request.unfinished {
        // In the last message, or in one of its own after it.
        let opener = match last {
            Some("assistant") => count.checked_sub(2),
            _ => count.checked_sub(1),
        };
        return match opener {
            Some(at) if opens_a_turn(at) => Ok(()),
            _ => Err(Refusal::new("messages", DEEPSEEK_CONTINUED)),
        };
    }
    match request.continuation {
        None if last == Some("assistant") || (count == 1 && last == Some("system")) => {
            Err(Refusal::new("messages", DEEPSEEK_ENDING))
        }
        Some(_) if last != Some("assistant") || count < 2 || !opens_a_turn(count - 2) => {
            Err(Refusal::new("messages", DEEPSEEK_CONTINUED))
        }
        _ => Ok(()),
    }
}

/// A member that must be a string when present and not `null`.
fn optional_str<'a, J: JsonView>(
    object: &'a J,
    key: &str,
    at: &str,
) -> Result<Option<&'a str>, Refusal> {
    match object.get(key) {
        None => Ok(None),
        Some(value) if value.kind() == JsonKind::Null => Ok(None),
        Some(value) => value
            .as_str()
            .map(Some)
            .ok_or_else(|| Refusal::new(format!("{at}.{key}"), DEEPSEEK_STRING)),
    }
}

/// The encoder's `_split_tool_name`: a `namespace::name` agrees with a
/// namespace given beside it, and neither part holds a further `::`.
fn deepseek_name(name: &str, namespace: Option<&str>, at: &str) -> Result<(), Refusal> {
    let (namespace, name) = match name.split_once("::") {
        Some((prefix, bare)) => {
            if namespace.is_some_and(|n| n != prefix) {
                return Err(Refusal::new(at, DEEPSEEK_NAME_PARTS));
            }
            (Some(prefix), bare)
        }
        None => (namespace, name),
    };
    if name.contains("::") || namespace.is_some_and(|n| n.contains("::")) {
        return Err(Refusal::new(at, DEEPSEEK_NAME_PARTS));
    }
    Ok(())
}

fn deepseek_call<J: JsonView>(call: &J, at: &str) -> Result<(), Refusal> {
    let Some(function) = call
        .get("function")
        .filter(|f| is_object(call) && is_object(*f))
    else {
        return Err(Refusal::new(format!("{at}.function"), FUNCTION_OBJECT));
    };
    let function_at = format!("{at}.function");
    let Some(name) = function.get("name").and_then(J::as_str) else {
        return Err(Refusal::new(format!("{function_at}.name"), NAME_STRING));
    };
    // A namespace on the call wins over the function's unless it is empty.
    let namespace = match optional_str(call, "namespace", at)? {
        Some(namespace) if !namespace.is_empty() => Some(namespace),
        _ => optional_str(function, "namespace", &function_at)?,
    };
    deepseek_name(name, namespace, at)?;
    match optional_str(call, "id", at)? {
        Some(id) if !id.is_empty() => {}
        _ => {
            optional_str(function, "id", &function_at)?;
        }
    }
    let Some(arguments) = function.get("arguments") else {
        return Err(Refusal::new(
            format!("{function_at}.arguments"),
            DEEPSEEK_ARGUMENTS_MISSING,
        ));
    };
    // A string is decoded, twice if it encodes another; one that is not
    // JSON is a parameter of its own, but one Python reads and the node
    // cannot hold is refused.
    let mut text = arguments.as_str().map(str::to_string);
    for _ in 0..2 {
        let Some(given) = text.take() else {
            break;
        };
        match py_json::parse_python_lenient(&given) {
            Ok(Json::Str(inner)) => text = Some(inner),
            Err(e) if e.is_lone_surrogate() || e.is_too_deep() => {
                return Err(Refusal::new(
                    format!("{function_at}.arguments"),
                    DEEPSEEK_ARGUMENTS,
                ));
            }
            Ok(_) | Err(_) => {}
        }
    }
    Ok(())
}

fn deepseek_tool<J: JsonView>(tool: &J, at: &str) -> Result<(), Refusal> {
    let Some(function) = tool
        .get("function")
        .filter(|f| is_object(tool) && is_object(*f))
    else {
        return Err(Refusal::new(format!("{at}.function"), FUNCTION_OBJECT));
    };
    let Some(name) = function.get("name").and_then(J::as_str) else {
        return Err(Refusal::new(format!("{at}.function.name"), NAME_STRING));
    };
    // The tool's own namespace wins over its function's.
    let namespace = match tool.get("namespace") {
        given if is_null(given) => function.get("namespace"),
        given => given,
    };
    let namespace_at = format!("{at}.namespace");
    let (namespace, description) = match namespace.map(|n| (n.kind(), n)) {
        None | Some((JsonKind::Null, _)) => (None, None),
        Some((JsonKind::String, name)) => (name.as_str(), None),
        Some((JsonKind::Object, namespace)) => {
            if namespace.get("name").is_none() {
                return Err(Refusal::new(namespace_at, DEEPSEEK_NAMESPACE));
            }
            (
                optional_str(namespace, "name", &namespace_at)?,
                optional_str(namespace, "description", &namespace_at)?.filter(|d| !d.is_empty()),
            )
        }
        Some(_) => return Err(Refusal::new(namespace_at, DEEPSEEK_NAMESPACE)),
    };
    deepseek_name(name, namespace, at)?;
    if description.is_some()
        && let Some(own) = function.get("description").filter(|d| truthy(*d))
        && own.kind() != JsonKind::String
    {
        return Err(Refusal::new(
            format!("{at}.function.description"),
            DEEPSEEK_DESCRIPTION,
        ));
    }
    Ok(())
}

/// MiMo-V2.6's template, and the domain the node renders it in.
fn mimo<J: JsonView>(request: &Conversation<'_, J>) -> Result<(), Refusal> {
    if let Some(tools) = request.tools
        && !matches!(tools.kind(), JsonKind::Null | JsonKind::Array)
    {
        return Err(Refusal::new("tools", TOOLS_ARRAY));
    }
    for (m, message) in request.messages.iter().enumerate() {
        if role(message) != Some("assistant") {
            continue;
        }
        let at = format!("messages[{m}]");
        for (c, call) in calls(message, &at)?.iter().enumerate() {
            mimo_call(call, &format!("{at}.tool_calls[{c}]"))?;
        }
    }
    Ok(())
}

fn mimo_call<J: JsonView>(call: &J, at: &str) -> Result<(), Refusal> {
    if !is_object(call) {
        return Err(Refusal::new(at, CALL_OBJECT));
    }
    // The template reads the call's `function`, else its `custom`, else the
    // call itself.
    let (body, at) = match ["function", "custom"]
        .into_iter()
        .find_map(|key| call.get(key).map(|body| (body, key)))
    {
        Some((body, key)) => (body, format!("{at}.{key}")),
        None => (call, at.to_string()),
    };
    if !is_object(body) {
        return Err(Refusal::new(at, FUNCTION_OBJECT));
    }
    if body
        .get("name")
        .is_some_and(|n| n.kind() != JsonKind::String)
    {
        return Err(Refusal::new(format!("{at}.name"), NAME_STRING));
    }
    // A string `input` is rendered in the arguments' place, and leaves them
    // as they are.
    let input = body
        .get("input")
        .is_some_and(|i| i.kind() == JsonKind::String);
    let accepted = match body.get("arguments").map(|a| (a.kind(), a)) {
        None | Some((JsonKind::Null | JsonKind::Object, _)) => true,
        Some((JsonKind::String, _)) if input => true,
        Some((JsonKind::String, text)) => {
            matches!(
                py_json::parse(text.as_str().unwrap_or_default()),
                Ok(Json::Object(_))
            )
        }
        Some(_) => false,
    };
    if !accepted {
        return Err(Refusal::new(format!("{at}.arguments"), MIMO_ARGUMENTS));
    }
    Ok(())
}

/// Muse Glimmer 1.5's encoder, which renders any order of items.
fn muse<J: JsonView>(request: &Conversation<'_, J>) -> Result<(), Refusal> {
    for (m, message) in request.messages.iter().enumerate() {
        if role(message) != Some("assistant") {
            continue;
        }
        let at = format!("messages[{m}]");
        for (c, call) in calls(message, &at)?.iter().enumerate() {
            let arguments = call.get("function").and_then(|f| f.get("arguments"));
            let arguments = arguments.and_then(J::as_str).unwrap_or_default();
            let blank = py_strip(arguments).is_empty();
            if !blank && !matches!(py_json::parse(arguments), Ok(Json::Object(_))) {
                return Err(Refusal::new(
                    format!("{at}.tool_calls[{c}].function.arguments"),
                    MUSE_ARGUMENTS,
                ));
            }
        }
    }
    let Some(tools) = request.tools.filter(|t| t.kind() != JsonKind::Null) else {
        return Ok(());
    };
    let tools = tools
        .as_array()
        .ok_or_else(|| Refusal::new("tools", TOOLS_ARRAY))?;
    let mut called = HashMap::new();
    for (t, tool) in tools.iter().enumerate() {
        let at = format!("tools[{t}]");
        let declared @ (namespace, name) = muse_tool(tool, &at)?;
        let joined = match namespace {
            "" => name.to_string(),
            _ => format!("{namespace}.{name}"),
        };
        if *called.entry(joined).or_insert(declared) != declared {
            return Err(Refusal::new(at, MUSE_AMBIGUOUS));
        }
    }
    Ok(())
}

/// A tool is called by naming it as the recipient of a message, so one whose
/// name ends a header early, or is another recipient's, would never be. Its
/// namespace (empty for none) and its name.
fn muse_tool<'a, J: JsonView>(tool: &'a J, at: &str) -> Result<(&'a str, &'a str), Refusal> {
    let Some(name) = tool
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(J::as_str)
    else {
        return Err(Refusal::new(format!("{at}.function.name"), NAME_STRING));
    };
    let namespace_at = format!("{at}.namespace");
    let namespace = match tool.get("namespace").map(|n| (n.kind(), n)) {
        None | Some((JsonKind::Null, _)) => "",
        Some((JsonKind::String, name)) => name.as_str().unwrap_or_default(),
        Some((JsonKind::Object, namespace)) => {
            let text = |key| namespace.get(key).map(|v| (v.kind(), v.as_str()));
            match (text("name"), text("description")) {
                (Some((_, Some(name))), None | Some((JsonKind::Null | JsonKind::String, _))) => {
                    name
                }
                _ => return Err(Refusal::new(namespace_at, MUSE_NAMESPACE)),
            }
        }
        Some(_) => return Err(Refusal::new(namespace_at, MUSE_NAMESPACE)),
    };
    let word = |name: &str| {
        !name
            .chars()
            .any(|c| c == '<' || c.is_whitespace() || c.is_control())
    };
    if !word(namespace) {
        return Err(Refusal::new(namespace_at, MUSE_NAME));
    }
    let own = namespace.is_empty() && matches!(name, "" | "self" | "user" | "commentary");
    if own || !word(name) {
        return Err(Refusal::new(format!("{at}.function.name"), MUSE_NAME));
    }
    Ok((namespace, name))
}

/// OpenAI's `reasoning_effort` levels. What each renders is its model's prompt
/// format's ([`crate::prompt_rules::thinking`]); a value outside these is
/// refused as a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "items",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "lowercase")
)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub enum ReasoningEffort {
    /// No reasoning.
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ReasoningEffort {
    /// Every level, lowest first.
    pub const ALL: [ReasoningEffort; 6] = [
        ReasoningEffort::None,
        ReasoningEffort::Minimal,
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Xhigh,
    ];

    /// Its wire spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::Xhigh => "xhigh",
        }
    }

    /// The level spelled `text`, or `None`.
    pub fn parse(text: &str) -> Option<ReasoningEffort> {
        ReasoningEffort::ALL
            .into_iter()
            .find(|effort| effort.as_str() == text)
    }
}

/// A request's thinking setting, as the request type reads them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thinking {
    /// `reasoning_effort`.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The final message's field a continuation extends, or `None` for a
    /// new assistant turn.
    pub continuation: Option<ContinueField>,
}

/// What a format renders for a request's thinking setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Thinks {
    /// No reasoning: the prompt closes the think block.
    Off,
    /// Reasoning at the format's level of this name (its template's or
    /// encoder's own spelling), or `None` on a format with one level.
    On(Option<&'static str>),
}

impl Thinks {
    /// Whether the model reasons.
    pub fn thinks(self) -> bool {
        self != Thinks::Off
    }
}

const ALWAYS_REASONS: &str = "this model always reasons: it takes the efforts minimal and low \
                              (which are one), medium, high and xhigh";
const NO_THINKING_TO_CONTINUE: &str = "a continuation of the reasoning cannot turn reasoning off";

/// The levels a format reasons at, lowest first, and its default: what its
/// template or encoder renders with no setting.
const fn levels(format: PromptFormat) -> (&'static [&'static str], Option<&'static str>) {
    match format {
        PromptFormat::Qwen38 => (&["low", "medium", "xhigh"], Some("xhigh")),
        PromptFormat::Qwen4 => (&["low", "high", "xhigh"], Some("high")),
        PromptFormat::MuseGlimmer15 => (&["low", "medium", "high", "xhigh"], Some("xhigh")),
        PromptFormat::DeepSeekV41 => (&["low", "high"], Some("high")),
        PromptFormat::Qwen35 | PromptFormat::MimoV26 => (&[], None),
    }
}

/// Whether a format reasons when the request sets nothing.
const fn thinks_by_default(format: PromptFormat) -> bool {
    !matches!(format, PromptFormat::Qwen35)
}

/// The level `effort` (above `none`) renders at on `format`. The one table of
/// what each OpenAI level means on each model (`docs/guide/tools-and-cli.md`
/// repeats it for callers):
///
/// | Format | `minimal` | `low` | `medium` | `high` | `xhigh` |
/// | --- | --- | --- | --- | --- | --- |
/// | Qwen3.8 | `low` | `low` | `medium` | `xhigh` | `xhigh` |
/// | Qwen4 | `low` | `low` | `high` | `high` | `xhigh` |
/// | Muse Glimmer 1.5 | `low` (8) | `low` (8) | `medium` (32) | `high` (256) | `xhigh` (512) |
/// | DeepSeek-V4.1 | `low` (50) | `low` (50) | `high` (75) | `high` (75) | `high` (75) |
/// | Qwen3.5, MiMo-V2.6 | on | on | on | on | on |
///
/// A level renders at the model's own nearest level at or above it, so a
/// request never reasons less than it asked; a model with one level reasons
/// at it for every level. DeepSeek-V4.1's levels are its reference
/// template's own reading of OpenAI's (its `max`, 100, is no OpenAI level's).
/// `none` is no reasoning, on every format but Muse Glimmer 1.5's, which has none such.
fn level(format: PromptFormat, effort: ReasoningEffort) -> Option<&'static str> {
    use PromptFormat as F;
    use ReasoningEffort as E;
    match (format, effort) {
        (_, E::None) | (F::Qwen35 | F::MimoV26, _) => None,
        (F::Qwen38, E::Minimal | E::Low) => Some("low"),
        (F::Qwen38, E::Medium) => Some("medium"),
        (F::Qwen38, E::High | E::Xhigh) => Some("xhigh"),
        (F::Qwen4, E::Minimal | E::Low) => Some("low"),
        (F::Qwen4, E::Medium | E::High) => Some("high"),
        (F::Qwen4, E::Xhigh) => Some("xhigh"),
        (F::MuseGlimmer15, E::Minimal | E::Low) => Some("low"),
        (F::MuseGlimmer15, E::Medium) => Some("medium"),
        (F::MuseGlimmer15, E::High) => Some("high"),
        (F::MuseGlimmer15, E::Xhigh) => Some("xhigh"),
        (F::DeepSeekV41, E::Minimal | E::Low) => Some("low"),
        (F::DeepSeekV41, E::Medium | E::High | E::Xhigh) => Some("high"),
    }
}

/// What `format` renders for `thinking`: `None` when it sets nothing (the
/// format's default renders), the setting it renders otherwise, or the
/// refusal of one that would not apply as sent.
///
/// - `reasoning_effort` `none`: no reasoning, and refused in a format that always reasons
///   ([`PromptFormat::can_go_without_reasoning`]).
/// - Any other level: reasoning at the level [`level`]'s table names.
///
/// Refused: turning reasoning off for a continuation of the reasoning. On MiMo-V2.6 a
/// continuation renders no setting (the prompt ends inside the final message,
/// after the template's generation header). On DeepSeek-V4.1 the setting still
/// picks the generation header the continued message follows (`<think>` or
/// `</think>`) and the effort written at the prompt's start, so a continuation
/// repeats the prompt it extends only under the setting the answer began
/// with. So it does on the Qwen formats, whose setting picks the header too, and on
/// Qwen3.8 and Qwen4 is written in the first system turn. On each, a setting is
/// accepted only where it agrees with the field continued.
pub fn thinking(format: PromptFormat, thinking: Thinking) -> Result<Option<Thinks>, Refusal> {
    let Some(effort) = thinking.reasoning_effort else {
        return Ok(None);
    };
    let on = effort != ReasoningEffort::None;
    if !on && !format.can_go_without_reasoning() {
        return Err(Refusal::new("reasoning_effort", ALWAYS_REASONS));
    }
    if !on && thinking.continuation == Some(ContinueField::ReasoningContent) {
        return Err(Refusal::new("reasoning_effort", NO_THINKING_TO_CONTINUE));
    }
    if !on {
        return Ok(Some(Thinks::Off));
    }
    Ok(Some(Thinks::On(level(format, effort))))
}

/// What `format` renders with no thinking setting.
pub fn default_thinking(format: PromptFormat) -> Thinks {
    if thinks_by_default(format) {
        Thinks::On(levels(format).1)
    } else {
        Thinks::Off
    }
}

/// What a prompt holds after an earlier answer of its conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Follows {
    /// Nothing: the answer is the last item, and is continued, be it from an
    /// unfinished item it ends with.
    Nothing,
    /// The results of the answer's tool calls, and nothing else.
    ToolResults,
    /// A user message, after any tool results.
    User,
}

/// Whether `format` renders an earlier answer as it was generated, given what
/// `follows` it, so that a prompt which repeats the answer begins with the
/// tokens of the answer's own prompt and output. Some formats drop the
/// reasoning of an answer a user message follows.
///
/// `thinks` is whether the request reasons, and `tools` whether it shows the
/// model any.
pub const fn keeps_answer(
    format: PromptFormat,
    thinks: bool,
    tools: bool,
    follows: Follows,
) -> bool {
    match (format, follows) {
        (_, Follows::Nothing) => format.continues_messages(),
        (
            PromptFormat::MimoV26
            | PromptFormat::Qwen38
            | PromptFormat::Qwen4
            | PromptFormat::MuseGlimmer15,
            _,
        ) => true,
        (PromptFormat::Qwen35, Follows::ToolResults) => true,
        (PromptFormat::Qwen35, Follows::User) => false,
        (PromptFormat::DeepSeekV41, _) => tools || !thinks,
    }
}

/// The levels a client offers for `format`, lowest first: `none`, where the
/// format can go without reasoning, then for each level the format reasons at
/// the effort of its name, else the lowest that renders it (for a format with
/// one level, `medium`, OpenAI's default). Each renders a different prompt.
pub fn offered_efforts(format: PromptFormat) -> Vec<ReasoningEffort> {
    let mut offered = Vec::new();
    if format.can_go_without_reasoning() {
        offered.push(ReasoningEffort::None);
    }
    match levels(format).0 {
        [] => offered.push(ReasoningEffort::Medium),
        named => {
            for name in named {
                let renders = |e: &ReasoningEffort| level(format, *e) == Some(*name);
                let named = ReasoningEffort::parse(name).filter(renders);
                if let Some(effort) =
                    named.or_else(|| ReasoningEffort::ALL.into_iter().find(renders))
                {
                    offered.push(effort);
                }
            }
        }
    }
    offered
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn verdict(format: PromptFormat, messages: Value) -> Result<(), Refusal> {
        verdict_with(format, messages, None, None)
    }

    fn verdict_with(
        format: PromptFormat,
        messages: Value,
        tools: Option<Value>,
        continuation: Option<ContinueField>,
    ) -> Result<(), Refusal> {
        let messages = messages.as_array().unwrap().clone();
        check(
            format,
            &Conversation {
                messages: &messages,
                tools: tools.as_ref(),
                continuation,
                unfinished: false,
            },
        )
    }

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    fn call(arguments: Value) -> Value {
        json!({"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
        ]})
    }

    /// A request that goes on from an unfinished item declares the answer it ends
    /// by the rule of one that goes on from a message.
    #[test]
    fn a_format_that_takes_an_unfinished_item_back_keeps_the_answer_before_it() {
        for format in PromptFormat::ALL {
            let keeps = keeps_answer(format, true, true, Follows::Nothing);
            assert!(keeps || !format.continues_unfinished(), "{format:?}");
        }
    }

    #[test]
    fn every_architecture_has_a_format() {
        for architecture in Architecture::ALL {
            let _ = architecture.prompt_format();
        }
        assert_eq!(
            Architecture::Qwen35Dense08B.prompt_format(),
            PromptFormat::Qwen35
        );
    }

    #[test]
    fn every_format_continues_a_message() {
        for format in PromptFormat::ALL {
            let continued = verdict_with(
                format,
                json!([user("hi"), {"role": "assistant", "content": "a"}]),
                None,
                Some(ContinueField::Content),
            );
            assert_eq!(continued, Ok(()), "{format:?}");
            assert!(format.continues_messages(), "{format:?}");
        }
    }

    #[test]
    fn qwen_needs_a_query_and_a_leading_system_message() {
        for format in [PromptFormat::Qwen38, PromptFormat::Qwen35] {
            assert!(
                verdict(
                    format,
                    json!([{"role": "system", "content": "s"}, user("hi")])
                )
                .is_ok()
            );
            assert_eq!(
                verdict(
                    format,
                    json!([user("hi"), {"role": "system", "content": "s"}])
                )
                .unwrap_err()
                .param,
                "messages[1]"
            );
            for query in ["", " \u{1c} "] {
                assert!(verdict(format, json!([user(query)])).is_ok());
            }
            assert!(verdict(format, json!([user("<tool_response>x</tool_response>")])).is_err());
            assert!(
                verdict(
                    format,
                    json!([user("\u{a0}<tool_response>x</tool_response>\u{3000}")])
                )
                .is_err()
            );
            assert!(verdict(format, json!([{"role": "tool", "content": "x"}])).is_err());
        }
    }

    #[test]
    fn qwen_replays_object_arguments_and_qwen38_an_empty_string() {
        let q = |format, arguments| verdict(format, json!([user("hi"), call(arguments)])).is_ok();
        for format in [PromptFormat::Qwen38, PromptFormat::Qwen35] {
            assert!(q(format, json!({"a": 1})));
            assert!(q(format, json!("{\"a\": [1, 2.5e400]}")));
            assert!(!q(format, json!("[{}]")));
            assert!(!q(format, json!("NaN")));
            assert!(!q(format, json!("{\"a\": NaN}")));
            assert!(!q(format, json!(null)));
            assert!(!q(format, json!(5)));
        }
        assert!(q(PromptFormat::Qwen38, json!("")));
        assert!(!q(PromptFormat::Qwen35, json!("")));
    }

    #[test]
    fn qwen4_replays_objects_and_lists_of_objects() {
        let q =
            |arguments| verdict(PromptFormat::Qwen4, json!([user("hi"), call(arguments)])).is_ok();
        assert!(q(json!({"a": 1})));
        assert!(q(json!([{"a": 1}, {}])));
        assert!(q(json!(null)));
        assert!(q(json!(" \u{1c} ")));
        assert!(q(json!("[{\"a\": NaN}]")));
        assert!(q(json!("\u{a0}{}\u{3000}")));
        assert!(!q(json!("42")));
        assert!(!q(json!("[1]")));
        assert!(!q(json!(42)));
        assert!(!q(json!([1])));
        let id = |id: Value| {
            verdict(
                PromptFormat::Qwen4,
                json!([user("hi"), {"role": "assistant", "tool_calls": [{"id": id, "function": {"name": "f"}}]}]),
            )
            .is_ok()
        };
        assert!(id(json!(5)));
        assert!(!id(json!([5])));
    }

    #[test]
    fn deepseek_answers_a_user_tool_or_later_system_message() {
        let d = |messages| verdict(PromptFormat::DeepSeekV41, messages).is_ok();
        let system = json!({"role": "system", "content": "s"});
        let assistant = json!({"role": "assistant", "content": "a"});
        assert!(!d(json!([system])));
        assert!(d(json!([system, system])));
        assert!(d(json!([user("hi"), system])));
        assert!(!d(json!([user("hi"), assistant])));
        assert!(d(json!([{"role": "tool", "content": "r"}])));
        assert!(!d(json!([{"role": "user", "content": null}])));
        assert!(d(json!([{"role": "user"}])));
        assert!(!d(json!([user("<\u{ff5c}deepseek_image\u{ff5c}>")])));
    }

    /// A continued message must be the assistant message the encoder's
    /// generation header opens: right after a user turn (tool results join
    /// one) or a system message after the first, with or without request
    /// tools (which put a system message first only where there is none).
    #[test]
    fn deepseek_continues_only_a_message_that_follows_its_generation_header() {
        let d = |messages: Value, tools: Option<Value>, field| {
            verdict_with(PromptFormat::DeepSeekV41, messages, tools, Some(field))
        };
        let system = json!({"role": "system", "content": "s"});
        let partial = json!({"role": "assistant", "reasoning_content": "r", "content": "a"});
        let tool = json!({"role": "tool", "tool_call_id": "c", "content": "r"});
        let tools = Some(json!([{"type": "function", "function": {"name": "f"}}]));
        for field in [ContinueField::Content, ContinueField::ReasoningContent] {
            for tools in [None, tools.clone()] {
                let ok = |messages: Value| d(messages, tools.clone(), field).is_ok();
                assert!(ok(json!([user("hi"), partial])));
                assert!(ok(json!([system, user("hi"), partial])));
                assert!(ok(json!([user("hi"), system, partial])));
                assert!(ok(json!([user("hi"), call(json!({})), tool, partial])));
                assert!(ok(json!([tool, partial])));
                assert!(ok(json!([user("a"), partial, user("b"), partial])));
                assert!(!ok(json!([partial])));
                assert!(!ok(json!([system, partial])));
                assert!(!ok(json!([user("hi"), partial, partial])));
                assert!(!ok(json!([user("hi")])));
                assert!(!ok(json!([user("hi"), system])));
                let refused = d(json!([system, partial]), tools.clone(), field).unwrap_err();
                assert_eq!(refused.param, "messages");
                assert_eq!(refused.reason, DEEPSEEK_CONTINUED);
            }
        }
    }

    #[test]
    fn deepseek_decodes_string_arguments_twice_and_refuses_what_it_cannot_hold() {
        let d = |arguments| {
            verdict(
                PromptFormat::DeepSeekV41,
                json!([call(arguments), user("hi")]),
            )
            .is_ok()
        };
        assert!(d(json!("{\"a\": 1}")));
        assert!(d(json!("not json")));
        assert!(d(json!(42)));
        assert!(d(json!(null)));
        assert!(!d(json!("\"\\ud800\"")));
        assert!(!d(json!("\"\\\"\\\\ud800\\\"\"")));
        assert!(d(json!("[1, ,\"\\ud800\"]")));
        let deep = format!("{}{}", "[".repeat(257), "]".repeat(257));
        assert!(!d(json!(deep)));
        let shallow = format!("{}{}", "[".repeat(256), "]".repeat(256));
        assert!(d(json!(shallow)));
    }

    #[test]
    fn deepseek_tools_need_a_named_function_and_agreeing_namespaces() {
        let d = |tool: Value| {
            verdict_with(
                PromptFormat::DeepSeekV41,
                json!([user("hi")]),
                Some(json!([tool])),
                None,
            )
            .is_ok()
        };
        assert!(d(json!({"type": "function", "function": {"name": "f"}})));
        assert!(!d(json!({"type": "function", "function": {}})));
        assert!(!d(json!({"type": "function"})));
        assert!(d(json!({"function": {"name": "n::f"}, "namespace": "n"})));
        assert!(!d(json!({"function": {"name": "m::f"}, "namespace": "n"})));
        assert!(!d(json!({"function": {"name": "a::b::c"}})));
        assert!(d(
            json!({"function": {"name": "f"}, "namespace": {"name": null}})
        ));
        assert!(!d(json!({"function": {"name": "f"}, "namespace": {}})));
        assert!(!d(
            json!({"function": {"name": "f", "description": 5}, "namespace": {"name": "n", "description": "d"}})
        ));
    }

    #[test]
    fn thinking_settings_render_at_the_nearest_level_at_or_above() {
        use PromptFormat::*;
        use ReasoningEffort as E;
        let t = |format, reasoning_effort| {
            thinking(
                format,
                Thinking {
                    reasoning_effort,
                    continuation: None,
                },
            )
        };
        let on = |level| Ok(Some(Thinks::On(level)));
        for format in PromptFormat::ALL {
            assert_eq!(t(format, None), Ok(None), "{format:?}");
            let none = t(format, Some(E::None));
            if format == MuseGlimmer15 {
                let refused = none.unwrap_err();
                assert_eq!(refused.param, "reasoning_effort");
                for effort in &E::ALL[1..] {
                    assert!(refused.reason.contains(effort.as_str()));
                }
            } else {
                assert_eq!(none, Ok(Some(Thinks::Off)));
            }
        }
        assert_eq!(t(Qwen38, Some(E::Minimal)), on(Some("low")));
        assert_eq!(t(Qwen38, Some(E::Medium)), on(Some("medium")));
        assert_eq!(t(Qwen38, Some(E::High)), on(Some("xhigh")));
        assert_eq!(t(Qwen4, Some(E::Medium)), on(Some("high")));
        assert_eq!(t(Qwen4, Some(E::Xhigh)), on(Some("xhigh")));
        assert_eq!(t(DeepSeekV41, Some(E::Xhigh)), on(Some("high")));
        assert_eq!(t(DeepSeekV41, Some(E::Minimal)), on(Some("low")));
        assert_eq!(t(Qwen35, Some(E::Low)), on(None));
        assert_eq!(t(Qwen35, Some(E::Medium)), on(None));
        assert_eq!(t(MimoV26, Some(E::Xhigh)), on(None));
        assert_eq!(t(MuseGlimmer15, Some(E::Minimal)), on(Some("low")));
        for effort in &E::ALL[2..] {
            assert_eq!(t(MuseGlimmer15, Some(*effort)), on(Some(effort.as_str())));
        }
        assert_eq!(default_thinking(MuseGlimmer15), Thinks::On(Some("xhigh")));
        assert_eq!(default_thinking(Qwen35), Thinks::Off);
        assert_eq!(default_thinking(Qwen4), Thinks::On(Some("high")));
    }

    /// Muse's own recipients and names that end a header are no tools' names, and a
    /// replayed call's arguments encode an object.
    #[test]
    fn muse_takes_tools_it_can_call_and_calls_it_can_write() {
        let tool = |tool: Value| {
            let tools = Some(json!([tool]));
            verdict_with(PromptFormat::MuseGlimmer15, json!([user("q")]), tools, None)
                .map_err(|refusal| refusal.param)
        };
        let named = |name: &str| tool(json!({"function": {"name": name}}));
        for name in ["f", "get_weather", "a.b", "selfie", "ünï", "a::b"] {
            assert_eq!(named(name), Ok(()), "{name}");
        }
        for name in [
            "",
            "self",
            "user",
            "commentary",
            "a b",
            "a<b",
            "a\nb",
            "a\u{0}",
        ] {
            let at = "tools[0].function.name".to_string();
            assert_eq!(named(name), Err(at), "{name:?}");
        }
        let within = |namespace: Value| {
            tool(json!({"function": {"name": "self"}, "namespace": namespace})).is_ok()
        };
        for namespace in [
            json!("n"),
            json!({"name": "n"}),
            json!({"name": "n", "description": null}),
            json!({"name": "n", "description": "d"}),
        ] {
            assert!(within(namespace));
        }
        for namespace in [
            json!(null),
            json!(""),
            json!("a b"),
            json!(5),
            json!({}),
            json!({"name": null}),
            json!({"name": "n", "description": 5}),
        ] {
            assert!(!within(namespace.clone()), "{namespace}");
        }
        // A call is told whose it is by the joined name alone.
        let plain = json!({"function": {"name": "n.f"}});
        let inside = json!({"function": {"name": "f"}, "namespace": "n"});
        let deeper = json!({"function": {"name": "m.f"}, "namespace": "n"});
        let split = json!({"function": {"name": "f"}, "namespace": {"name": "n.m"}});
        for (tools, taken) in [
            (json!([plain, inside]), false),
            (json!([inside, plain]), false),
            (json!([deeper, split]), false),
            (json!([inside, inside]), true),
            (json!([plain, deeper]), true),
        ] {
            let muse = PromptFormat::MuseGlimmer15;
            let verdict = verdict_with(muse, json!([user("q")]), Some(tools), None);
            let expected = if taken {
                Ok(())
            } else {
                Err("tools[1]".into())
            };
            assert_eq!(verdict.map_err(|refusal| refusal.param), expected);
        }
        for (arguments, taken) in [
            ("{}", true),
            ("", true),
            (" ", true),
            (r#"{"a": [1]}"#, true),
            (" {}\n", true),
            // Blank to Python, and not to JSON.
            ("\u{3000}", true),
            ("{}\u{3000}", false),
            ("[]", false),
            ("null", false),
            ("{", false),
        ] {
            let message = call(json!(arguments));
            let verdict = verdict(PromptFormat::MuseGlimmer15, json!([user("q"), message]));
            assert_eq!(verdict.is_ok(), taken, "{arguments:?}");
        }
    }

    #[test]
    fn a_continuation_of_the_reasoning_keeps_it_on() {
        for format in [PromptFormat::MimoV26, PromptFormat::DeepSeekV41] {
            let t = |reasoning_effort, continuation| {
                thinking(
                    format,
                    Thinking {
                        reasoning_effort,
                        continuation,
                    },
                )
                .is_ok()
            };
            let reasoning = Some(ContinueField::ReasoningContent);
            let none = Some(ReasoningEffort::None);
            assert!(!t(none, reasoning), "{format:?}");
            assert!(t(Some(ReasoningEffort::Low), reasoning));
            assert!(t(None, reasoning));
            assert!(t(none, Some(ContinueField::Content)));
        }
    }

    #[test]
    fn each_offered_effort_renders_its_own_level() {
        for format in PromptFormat::ALL {
            let goes_without = usize::from(format.can_go_without_reasoning());
            let offered = offered_efforts(format);
            let rendered: Vec<_> = offered
                .iter()
                .map(|e| {
                    thinking(
                        format,
                        Thinking {
                            reasoning_effort: Some(*e),
                            ..Thinking::default()
                        },
                    )
                    .unwrap()
                    .unwrap()
                })
                .collect();
            let mut distinct = rendered.clone();
            distinct.dedup();
            assert_eq!(distinct, rendered, "{format:?}");
            let levels = levels(format).0.len().max(1);
            assert_eq!(offered.len(), goes_without + levels);
            assert!(offered.windows(2).all(|w| w[0] < w[1]));
        }
        assert_eq!(
            offered_efforts(PromptFormat::Qwen35),
            [ReasoningEffort::None, ReasoningEffort::Medium]
        );
        assert_eq!(
            offered_efforts(PromptFormat::Qwen38),
            [
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::Xhigh
            ]
        );
        assert_eq!(
            offered_efforts(PromptFormat::MuseGlimmer15),
            [
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh
            ]
        );
    }
}
