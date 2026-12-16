//! What each prompt format accepts: the one definition of which conversations
//! an inference node renders, per format.
//!
//! A node renders a request in its model's own prompt format (the model's
//! chat template, or an encoder written to the model's reference), and a
//! format refuses some conversations the wire subset
//! ([`crate::engine_protocol`]) lets through: a system message after the
//! first, a conversation with no user query, a replayed tool call whose
//! `arguments` it cannot read, a continuation of an answer it trims. A node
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
//! JSON (a replayed tool call's `arguments`) is read as the node's decoder
//! reads it ([`decode`]), down to the first error it stops at.
//!
//! [`check_thinking`] is the same kind of rule for a request's thinking
//! settings, which a node does not take: a setting is accepted only when its
//! format renders it exactly as its default, so dropping it changes nothing.

use crate::architecture::Architecture;
use crate::engine_protocol::{ContinueField, MAX_ENCODED_JSON_DEPTH};

/// A prompt format: how a node renders a conversation for one family of
/// models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PromptFormat {
    /// MiMo-V2.6's chat template: the only format that continues a message.
    MimoV26,
    /// DeepSeek-V4.1's prompt encoder.
    DeepSeekV41,
    /// Qwen3.8's chat template.
    Qwen38,
    /// Qwen3.5's chat template.
    Qwen35,
    /// Qwen4's prompt encoder.
    Qwen4,
}

impl PromptFormat {
    /// Every format.
    pub const ALL: [PromptFormat; 5] = [
        PromptFormat::MimoV26,
        PromptFormat::DeepSeekV41,
        PromptFormat::Qwen38,
        PromptFormat::Qwen35,
        PromptFormat::Qwen4,
    ];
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

/// CPython's limit on the digits of an integer converted from text
/// (`sys.int_info.default_max_str_digits`), which the node's decoder enforces
/// on an integer in a JSON text.
pub const PY_MAX_INT_DIGITS: usize = 4300;

/// What a JSON text holds at its top, as the node's decoder reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decoded {
    Object,
    /// An array, and whether every item is an object (an empty one's are).
    Array {
        all_objects: bool,
    },
    /// A string, decoded.
    String(String),
    /// `null`, a boolean or a number.
    Scalar,
}

/// Why the node's decoder refuses a JSON text: the first error it meets,
/// reading from the start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// An escaped UTF-16 surrogate without its pair (`"\ud800"`), which a
    /// Rust string cannot hold.
    LoneSurrogate,
    /// A value nested [`MAX_ENCODED_JSON_DEPTH`] containers deep.
    TooDeep,
    /// Anything else: not JSON, or an integer of more than
    /// [`PY_MAX_INT_DIGITS`] digits.
    Malformed,
}

/// Reads a JSON text as the node's decoder (`eidola-engine-chat`'s
/// `json::parse`, or with `constants` its `parse_python_lenient`, which also
/// reads `NaN`, `Infinity` and `-Infinity`) reads it: RFC 8259 with Python's
/// limits, the first error stopping it. Its tests hold the two to the same
/// answer on every text.
pub fn decode(text: &str, constants: bool) -> Result<Decoded, DecodeError> {
    let mut scanner = Scanner {
        text,
        bytes: text.as_bytes(),
        pos: 0,
        constants,
    };
    scanner.skip_ws();
    let value = scanner.value(0, true)?;
    scanner.skip_ws();
    if scanner.pos != scanner.bytes.len() {
        return Err(DecodeError::Malformed);
    }
    Ok(value)
}

struct Scanner<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
    constants: bool,
}

impl Scanner<'_> {
    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, literal: &str) -> bool {
        let found = self.bytes[self.pos..].starts_with(literal.as_bytes());
        if found {
            self.pos += literal.len();
        }
        found
    }

    /// The value here; a string's text is kept only at the top.
    fn value(&mut self, depth: usize, top: bool) -> Result<Decoded, DecodeError> {
        if depth >= MAX_ENCODED_JSON_DEPTH {
            return Err(DecodeError::TooDeep);
        }
        match self.bytes.get(self.pos) {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Decoded::String(self.string(top)?)),
            Some(b'n') if self.eat("null") => Ok(Decoded::Scalar),
            Some(b't') if self.eat("true") => Ok(Decoded::Scalar),
            Some(b'f') if self.eat("false") => Ok(Decoded::Scalar),
            Some(b'N') if self.constants && self.eat("NaN") => Ok(Decoded::Scalar),
            Some(b'I') if self.constants && self.eat("Infinity") => Ok(Decoded::Scalar),
            Some(b'-') if self.constants && self.eat("-Infinity") => Ok(Decoded::Scalar),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(DecodeError::Malformed),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Decoded, DecodeError> {
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Decoded::Object);
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(DecodeError::Malformed);
            }
            self.string(false)?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(DecodeError::Malformed);
            }
            self.pos += 1;
            self.skip_ws();
            self.value(depth + 1, false)?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Decoded::Object);
                }
                _ => return Err(DecodeError::Malformed),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Decoded, DecodeError> {
        self.pos += 1;
        let mut all_objects = true;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Decoded::Array { all_objects });
        }
        loop {
            self.skip_ws();
            all_objects &= self.value(depth + 1, false)? == Decoded::Object;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Decoded::Array { all_objects });
                }
                _ => return Err(DecodeError::Malformed),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, DecodeError> {
        let Some(hex) = self.text.get(self.pos..self.pos + 4) else {
            return Err(DecodeError::Malformed);
        };
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(DecodeError::Malformed);
        }
        self.pos += 4;
        u32::from_str_radix(hex, 16).map_err(|_| DecodeError::Malformed)
    }

    /// The string here, decoded when `keep`.
    fn string(&mut self, keep: bool) -> Result<String, DecodeError> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if keep {
                out.push_str(&self.text[start..self.pos]);
            }
            match self.bytes.get(self.pos) {
                None => return Err(DecodeError::Malformed),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let Some(&escape) = self.bytes.get(self.pos) else {
                        return Err(DecodeError::Malformed);
                    };
                    self.pos += 1;
                    let c = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let first = self.hex4()?;
                            let code = if (0xd800..0xdc00).contains(&first) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err(DecodeError::LoneSurrogate);
                                }
                                self.pos += 2;
                                let second = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&second) {
                                    return Err(DecodeError::LoneSurrogate);
                                }
                                0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00)
                            } else if (0xdc00..0xe000).contains(&first) {
                                return Err(DecodeError::LoneSurrogate);
                            } else {
                                first
                            };
                            char::from_u32(code).ok_or(DecodeError::Malformed)?
                        }
                        _ => return Err(DecodeError::Malformed),
                    };
                    if keep {
                        out.push(c);
                    }
                }
                Some(_) => return Err(DecodeError::Malformed),
            }
        }
    }

    fn number(&mut self) -> Result<Decoded, DecodeError> {
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.bytes.get(self.pos) {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
            }
            _ => return Err(DecodeError::Malformed),
        }
        let int_digits = self.pos - int_start;
        let mut is_float = false;
        // A fraction or an exponent counts only when complete; the decoder
        // otherwise stops before it, and what follows is extra data.
        if self.bytes.get(self.pos) == Some(&b'.')
            && self.bytes.get(self.pos + 1).is_some_and(u8::is_ascii_digit)
        {
            is_float = true;
            self.pos += 1;
            while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            let mut look = self.pos + 1;
            if matches!(self.bytes.get(look), Some(b'+' | b'-')) {
                look += 1;
            }
            if self.bytes.get(look).is_some_and(u8::is_ascii_digit) {
                is_float = true;
                self.pos = look;
                while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
                    self.pos += 1;
                }
            }
        }
        if !is_float && int_digits > PY_MAX_INT_DIGITS {
            return Err(DecodeError::Malformed);
        }
        Ok(Decoded::Scalar)
    }
}

/// A conversation as a node renders it: what the rules read of a request.
#[derive(Clone, Copy, Debug)]
pub struct Conversation<'a, J> {
    /// `messages`.
    pub messages: &'a [J],
    /// The tools shown to the model: the request's `tools`, `None` when it
    /// has none or its `tool_choice` is `"none"` (a node then renders none).
    pub tools: Option<&'a J>,
    /// Whether the request carries a stop sequence.
    pub stop: bool,
    /// The final message's field a continuation extends
    /// ([`crate::engine_protocol::check_continuation`]), or `None`.
    pub continuation: Option<ContinueField>,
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
const NO_STOP: &str = "this model takes no stop sequences: its output is parsed from token ids";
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
const DEEPSEEK_STRING: &str = "this member must be a string";
const DEEPSEEK_NAMESPACE: &str = "a tool's namespace must be a string, or an object with a name";
const DEEPSEEK_NAME_PARTS: &str =
    "a tool name holds at most one \"::\", agreeing with the tool's namespace";
const DEEPSEEK_ARGUMENTS_MISSING: &str = "this model replays a tool call only with its arguments";
const DEEPSEEK_ARGUMENTS: &str = "a tool call's string arguments must decode without a lone \
                                  surrogate or nesting deeper than the model reads";
const DEEPSEEK_DESCRIPTION: &str = "a namespaced tool's description must be a string";
const MIMO_ARGUMENTS: &str =
    "this model replays a tool call's arguments only as an object, or a string that encodes one";

/// Whether `format` renders `request`: `Ok`, or the refusal a node answers
/// it with. Exact on the wire subset (module docs).
pub fn check<J: JsonView>(
    format: PromptFormat,
    request: &Conversation<'_, J>,
) -> Result<(), Refusal> {
    if request.continuation.is_some() && format != PromptFormat::MimoV26 {
        return Err(Refusal::new("continue_final_message", NEVER_CONTINUES));
    }
    if request.stop && format == PromptFormat::Qwen4 {
        return Err(Refusal::new("stop", NO_STOP));
    }
    match format {
        PromptFormat::MimoV26 => mimo(request),
        PromptFormat::DeepSeekV41 => deepseek(request),
        PromptFormat::Qwen38 => qwen(request, true),
        PromptFormat::Qwen35 => qwen(request, false),
        PromptFormat::Qwen4 => qwen4(request),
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
            (_, Some(text)) => match decode(text, false) {
                Ok(Decoded::Object) => Ok(()),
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
                || matches!(
                    decode(text, true),
                    Ok(Decoded::Object | Decoded::Array { all_objects: true })
                )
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
    // The prompt ends with a new assistant turn only after a user turn (tool
    // results join one) or a system message after the first. Request tools
    // add a system message first only where there is none, so a lone system
    // message stays the first.
    let last = request.messages.last().and_then(role);
    if last == Some("assistant") || (request.messages.len() == 1 && last == Some("system")) {
        return Err(Refusal::new("messages", DEEPSEEK_ENDING));
    }
    Ok(())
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
        match decode(&given, true) {
            Ok(Decoded::String(inner)) => text = Some(inner),
            Ok(_) | Err(DecodeError::Malformed) => {}
            Err(DecodeError::LoneSurrogate | DecodeError::TooDeep) => {
                return Err(Refusal::new(
                    format!("{function_at}.arguments"),
                    DEEPSEEK_ARGUMENTS,
                ));
            }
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
            decode(text.as_str().unwrap_or_default(), false) == Ok(Decoded::Object)
        }
        Some(_) => false,
    };
    if !accepted {
        return Err(Refusal::new(format!("{at}.arguments"), MIMO_ARGUMENTS));
    }
    Ok(())
}

/// A request's thinking settings: `enable_thinking`, and `reasoning_effort`
/// (as given; `None` when absent).
#[derive(Clone, Copy, Debug)]
pub struct Thinking<'a, J> {
    pub enable_thinking: Option<&'a J>,
    pub reasoning_effort: Option<&'a J>,
}

const ENABLE_THINKING_SHAPE: &str = "enable_thinking must be true, false or null";
const THINKING_FIXED_ON: &str = "this model is served thinking: it cannot be switched off";
const THINKING_FIXED_OFF: &str = "this model is served without thinking: it cannot be switched on";
const EFFORT_FIXED: &str = "this model is served at its default reasoning effort only";
const NO_EFFORT: &str = "this model takes no reasoning effort";

/// Whether `format` renders `thinking` exactly as it renders its default (a
/// node takes no thinking setting): `Ok` when it does, so the setting can be
/// dropped, and the refusal otherwise.
///
/// - **Qwen3.8** thinks at effort `xhigh`: `enable_thinking` `true`, and
///   `reasoning_effort` `xhigh`, are its default.
/// - **Qwen3.5** does not think, and has no effort: `enable_thinking` `false`
///   is its default.
/// - **Qwen4** thinks at effort `high`: `enable_thinking` `true` and
///   `reasoning_effort` `high` are its default.
/// - **DeepSeek-V4.1** thinks at a budget of 75, which `high`, `medium`,
///   `xhigh` and `75` name; its `none` turns thinking off unless
///   `enable_thinking` is `true`.
/// - **MiMo-V2.6** thinks, and has no effort: `enable_thinking` `true` is its
///   default.
pub fn check_thinking<J: JsonView>(
    format: PromptFormat,
    thinking: Thinking<'_, J>,
) -> Result<(), Refusal> {
    let enable = match thinking.enable_thinking.map(J::kind) {
        None | Some(JsonKind::Null) => None,
        Some(JsonKind::Bool(b)) => Some(b),
        Some(_) => return Err(Refusal::new("enable_thinking", ENABLE_THINKING_SHAPE)),
    };
    let effort = thinking
        .reasoning_effort
        .filter(|e| e.kind() != JsonKind::Null);
    let named =
        |names: &[&str]| effort.is_none_or(|e| e.as_str().is_some_and(|n| names.contains(&n)));
    let (thinks, effort_ok) = match format {
        PromptFormat::Qwen38 => (true, named(&["xhigh"])),
        PromptFormat::Qwen35 => (false, effort.is_none()),
        PromptFormat::Qwen4 => (true, named(&["high"])),
        PromptFormat::MimoV26 => (true, effort.is_none()),
        PromptFormat::DeepSeekV41 => {
            // The encoder's reading: `none` turns thinking off by default,
            // and the levels are budgets.
            let none = effort.and_then(J::as_str) == Some("none");
            if enable.unwrap_or(!none) {
                let budget = match effort {
                    None => Some(75),
                    Some(e) => match e.as_str() {
                        Some("none" | "medium" | "xhigh" | "high") => Some(75),
                        Some("minimal" | "low") => Some(50),
                        Some("max") => Some(100),
                        Some(_) => None,
                        None => e.as_u64().filter(|b| (1..=100).contains(b)),
                    },
                };
                return match budget {
                    Some(75) => Ok(()),
                    _ => Err(Refusal::new("reasoning_effort", EFFORT_FIXED)),
                };
            }
            return Err(Refusal::new(
                if enable == Some(false) {
                    "enable_thinking"
                } else {
                    "reasoning_effort"
                },
                THINKING_FIXED_ON,
            ));
        }
    };
    if enable.is_some_and(|e| e != thinks) {
        return Err(Refusal::new(
            "enable_thinking",
            if thinks {
                THINKING_FIXED_ON
            } else {
                THINKING_FIXED_OFF
            },
        ));
    }
    if !effort_ok {
        let reason = match format {
            PromptFormat::Qwen35 | PromptFormat::MimoV26 => NO_EFFORT,
            _ => EFFORT_FIXED,
        };
        return Err(Refusal::new("reasoning_effort", reason));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn verdict(format: PromptFormat, messages: Value) -> Result<(), Refusal> {
        verdict_with(format, messages, None, false, None)
    }

    fn verdict_with(
        format: PromptFormat,
        messages: Value,
        tools: Option<Value>,
        stop: bool,
        continuation: Option<ContinueField>,
    ) -> Result<(), Refusal> {
        let messages = messages.as_array().unwrap().clone();
        check(
            format,
            &Conversation {
                messages: &messages,
                tools: tools.as_ref(),
                stop,
                continuation,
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
    fn only_mimo_continues_and_only_qwen4_refuses_a_stop() {
        for format in PromptFormat::ALL {
            let continued = verdict_with(
                format,
                json!([user("hi"), {"role": "assistant", "content": "a"}]),
                None,
                false,
                Some(ContinueField::Content),
            );
            assert_eq!(
                continued.is_ok(),
                format == PromptFormat::MimoV26,
                "{format:?}"
            );
            let stopped = verdict_with(format, json!([user("hi")]), None, true, None);
            assert_eq!(stopped.is_ok(), format != PromptFormat::Qwen4, "{format:?}");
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
                false,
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
    fn the_decoder_stops_at_its_first_error() {
        assert_eq!(decode("{}", false), Ok(Decoded::Object));
        assert_eq!(
            decode(" [ {} , {} ] ", false),
            Ok(Decoded::Array { all_objects: true })
        );
        assert_eq!(
            decode("[{}, 1]", false),
            Ok(Decoded::Array { all_objects: false })
        );
        assert_eq!(
            decode("\"a\\u00e9\"", false),
            Ok(Decoded::String("a\u{e9}".into()))
        );
        assert_eq!(decode("NaN", false), Err(DecodeError::Malformed));
        assert_eq!(decode("-Infinity", true), Ok(Decoded::Scalar));
        assert_eq!(decode("1.", false), Err(DecodeError::Malformed));
        assert_eq!(
            decode("\"\\udc00\"", false),
            Err(DecodeError::LoneSurrogate)
        );
        assert_eq!(
            decode("\"\\ud800\\u0041\"", false),
            Err(DecodeError::LoneSurrogate)
        );
        assert_eq!(
            decode("\"\\ud800\\uZZZZ\"", false),
            Err(DecodeError::Malformed)
        );
        assert_eq!(decode(&"7".repeat(4300), false), Ok(Decoded::Scalar));
        assert_eq!(
            decode(&"7".repeat(4301), false),
            Err(DecodeError::Malformed)
        );
        assert_eq!(
            decode(&format!("{}.5", "7".repeat(5000)), false),
            Ok(Decoded::Scalar)
        );
        let open = "[".repeat(255);
        assert_eq!(
            decode(&format!("{open}1"), false),
            Err(DecodeError::Malformed)
        );
        assert_eq!(
            decode(&format!("{open}[1"), false),
            Err(DecodeError::TooDeep)
        );
        assert_eq!(
            decode(&format!("{open}[]"), false),
            Err(DecodeError::Malformed)
        );
    }

    #[test]
    fn a_thinking_setting_is_accepted_only_as_its_formats_default() {
        let t = |format, enable: Value, effort: Value| {
            check_thinking(
                format,
                Thinking {
                    enable_thinking: Some(&enable),
                    reasoning_effort: Some(&effort),
                },
            )
            .is_ok()
        };
        use PromptFormat::*;
        assert!(t(Qwen38, json!(true), json!("xhigh")));
        assert!(!t(Qwen38, json!(false), json!(null)));
        assert!(!t(Qwen38, json!(null), json!("low")));
        assert!(t(Qwen35, json!(false), json!(null)));
        assert!(!t(Qwen35, json!(true), json!(null)));
        assert!(!t(Qwen35, json!(null), json!("xhigh")));
        assert!(t(Qwen4, json!(true), json!("high")));
        assert!(!t(Qwen4, json!(null), json!("xhigh")));
        assert!(t(MimoV26, json!(true), json!(null)));
        assert!(!t(MimoV26, json!(null), json!("high")));
        assert!(t(DeepSeekV41, json!(null), json!(75)));
        assert!(t(DeepSeekV41, json!(true), json!("none")));
        assert!(!t(DeepSeekV41, json!(null), json!("none")));
        assert!(!t(DeepSeekV41, json!(null), json!(75.0)));
        assert!(!t(DeepSeekV41, json!(null), json!("max")));
        assert!(!t(Qwen4, json!("yes"), json!(null)));
    }
}
