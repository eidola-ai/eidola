//! What a proxied request may ask for, decided **before anything is issued,
//! spent or sent**.
//!
//! The proxy builds its upstream body from an allowlist ([`super::route`]), so
//! a member it does not forward never reaches a model. A member that asks for
//! nothing — absent, `null`, or the value the route would apply anyway — loses
//! nothing by staying behind, and harmless metadata (`user`, `metadata`,
//! `store`, `service_tier`, a field no one has defined) is dropped as before.
//! A member that asks for *behavior* the route will not deliver is different:
//! dropping it answers a different request than the one sent, and bills for
//! it. Such a request is refused here with a `400` naming the member
//! ([`Unsupported`]).
//!
//! Each check runs as soon as what it reads is known, and every one of them
//! before the hold is taken:
//!
//! - [`check_body`], as the body is read: members no route forwards, and the
//!   types of the ones every route does. A malformed explicit token cap is
//!   refused rather than read as no cap ([`token_cap`]).
//! - [`for_eidola`], once the reference resolves to an Eidola backend and
//!   before its route is opened: the node's request subset
//!   (`eidola_common::engine_protocol`, the rules the gateway and the node
//!   apply), so a request either would refuse after it was paid for is refused
//!   here. Message members that say nothing (`null`, an empty list) and
//!   `cache_control` hints are removed first, as forms equivalent to their
//!   absence.
//! - [`check_model`] and [`check_wire`], once the route is open, against its
//!   catalog row and the bytes its reader accepts: a `stop` or a continuation
//!   the model's architecture does not do, and a body past the reader's size or
//!   JSON-shape limits, with room left for the spend this request would carry.

use serde_json::{Map, Value};

use eidola_common::architecture::Architecture;
use eidola_common::engine_protocol::{self as protocol, FinalContent, FinalMessage, SubsetError};

/// A request this proxy refuses rather than answer without what it asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    /// The member refused, as a path into the body: `n`,
    /// `messages[2].role`, `messages[0].content[1]`.
    pub param: String,
    pub kind: UnsupportedKind,
    /// What the caller is told; never quotes the request's values.
    pub message: String,
}

/// Why a member is refused, as OpenAI's error `code` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedKind {
    /// Well formed, but asking for what the route will not do.
    Unsupported,
    /// Not of the type or range the member takes.
    Invalid,
    /// Past the size or JSON-shape limits of the route's reader.
    TooLarge,
}

impl UnsupportedKind {
    pub(crate) fn code(self) -> &'static str {
        match self {
            UnsupportedKind::Unsupported => "unsupported_value",
            UnsupportedKind::Invalid => "invalid_value",
            UnsupportedKind::TooLarge => "request_too_large",
        }
    }
}

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl Unsupported {
    fn not_honored(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: UnsupportedKind::Unsupported,
            message: message.into(),
        }
    }

    fn invalid(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: UnsupportedKind::Invalid,
            message: message.into(),
        }
    }

    fn too_large(message: impl Into<String>) -> Self {
        Self {
            param: "messages".into(),
            kind: UnsupportedKind::TooLarge,
            message: message.into(),
        }
    }
}

/// A member the proxy forwards on no route: its name, the values that ask for
/// nothing beyond what every route does anyway, and those values described
/// for the refusal.
type Dropped = (&'static str, fn(&Value) -> bool, &'static str);

fn null(v: &Value) -> bool {
    v.is_null()
}
fn null_or_false(v: &Value) -> bool {
    v.is_null() || *v == Value::Bool(false)
}
fn null_or_zero(v: &Value) -> bool {
    v.is_null() || v.as_f64() == Some(0.0)
}
fn null_or_one(v: &Value) -> bool {
    v.is_null() || v.as_f64() == Some(1.0)
}
fn null_or_empty(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}
fn null_or_string(v: &Value) -> bool {
    v.is_null() || v.is_string()
}
fn text_format(v: &Value) -> bool {
    v.is_null() || *v == serde_json::json!({"type": "text"})
}
fn text_modality(v: &Value) -> bool {
    v.is_null() || *v == serde_json::json!(["text"])
}
fn no_function_call(v: &Value) -> bool {
    v.is_null() || v.as_str().is_some_and(|s| s == "none" || s == "auto")
}

/// Members that change what an answer is — how many, in what format, by what
/// sampling, with what tools — which no route this proxy builds forwards.
/// OpenAI's own, and the common extensions of vLLM, SGLang and llama.cpp.
const DROPPED: &[Dropped] = &[
    ("n", null_or_one, "1"),
    ("best_of", null_or_one, "1"),
    ("response_format", text_format, r#"{"type": "text"}"#),
    ("seed", null, "null"),
    // An effort its model renders at anyway is dropped ([`check_effort`]).
    ("reasoning_effort", null_or_string, "null"),
    ("reasoning", null, "null"),
    ("verbosity", null, "null"),
    ("logprobs", null_or_false, "false"),
    ("top_logprobs", null_or_zero, "0"),
    ("logit_bias", null_or_empty, "an empty object"),
    ("presence_penalty", null_or_zero, "0"),
    ("frequency_penalty", null_or_zero, "0"),
    ("repetition_penalty", null_or_one, "1"),
    ("top_k", null, "null"),
    ("min_p", null_or_zero, "0"),
    ("min_tokens", null_or_zero, "0"),
    ("ignore_eos", null_or_false, "false"),
    ("stop_token_ids", null_or_empty, "an empty list"),
    ("echo", null_or_false, "false"),
    ("modalities", text_modality, r#"["text"]"#),
    ("audio", null, "null"),
    ("functions", null_or_empty, "an empty list (send `tools`)"),
    (
        "function_call",
        no_function_call,
        r#""none" (send `tool_choice`)"#,
    ),
    ("web_search_options", null, "null"),
    ("chat_template_kwargs", null_or_empty, "an empty object"),
    ("enable_thinking", null, "null"),
    ("thinking", null, "null"),
    ("guided_json", null, "null"),
    ("guided_regex", null, "null"),
    ("guided_choice", null, "null"),
    ("guided_grammar", null, "null"),
    ("structured_outputs", null, "null"),
    ("json_schema", null, "null"),
    ("grammar", null, "null"),
];

/// Refuse a body asking for what no route of this proxy delivers, or whose
/// forwarded members are not of the type they take. `model` and `messages`
/// are the caller's to check ([`super::route::ProxyChatRequest::from_json`]).
pub(crate) fn check_body(object: &Map<String, Value>) -> Result<(), Unsupported> {
    for &(name, accepts, expects) in DROPPED {
        if let Some(value) = object.get(name)
            && !accepts(value)
        {
            return Err(Unsupported::not_honored(
                name,
                format!("this proxy cannot honor `{name}`: omit it or send {expects}"),
            ));
        }
    }
    // Asking for one call at a time asks for nothing where no call can be made
    // (no tools, or `tool_choice: "none"`); where one can, a route may answer
    // with several.
    let may_call_tools = object
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && object.get("tool_choice").and_then(Value::as_str) != Some("none");
    if object.get("parallel_tool_calls") == Some(&Value::Bool(false)) && may_call_tools {
        return Err(Unsupported::not_honored(
            "parallel_tool_calls",
            "this proxy cannot honor `parallel_tool_calls: false`: a model may answer with \
             several tool calls; omit it or send true",
        ));
    }
    let typed = |name: &str, ok: fn(&Value) -> bool, what: &str| match object.get(name) {
        Some(value) if !value.is_null() && !ok(value) => Err(Unsupported::invalid(
            name,
            format!("`{name}` must be {what}"),
        )),
        _ => Ok(()),
    };
    typed("parallel_tool_calls", Value::is_boolean, "a boolean")?;
    typed("temperature", Value::is_number, "a number")?;
    typed("top_p", Value::is_number, "a number")?;
    typed("stream", Value::is_boolean, "a boolean")?;
    typed("stream_options", Value::is_object, "an object")?;
    typed("tools", is_tool_list, "a list of objects")?;
    typed(
        "tool_choice",
        |v| v.is_string() || v.is_object(),
        "a string or an object",
    )?;
    typed("stop", is_stop, "a string or a list of strings")?;
    typed("add_generation_prompt", Value::is_boolean, "a boolean")?;
    typed(
        "continue_final_message",
        |v| v.is_boolean() || v.is_string(),
        "a boolean or a string",
    )?;
    typed("prompt_cache_key", Value::is_string, "a string")?;
    if let Some(usage) = object
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        && !usage.is_null()
        && !usage.is_boolean()
    {
        return Err(Unsupported::invalid(
            "stream_options.include_usage",
            "`stream_options.include_usage` must be a boolean",
        ));
    }
    token_cap(object).map(|_| ())
}

fn is_tool_list(v: &Value) -> bool {
    v.as_array()
        .is_some_and(|tools| tools.iter().all(Value::is_object))
}

fn is_stop(v: &Value) -> bool {
    v.is_string()
        || v.as_array()
            .is_some_and(|stops| stops.iter().all(Value::is_string))
}

/// The completion cap the caller set: `max_completion_tokens`, or the older
/// `max_tokens` when the newer is absent or `null`. A cap that is present and
/// not `null` must be a whole number of at least 1 — anything else is
/// refused, never read as no cap, which would hold and generate the model's
/// whole default instead. A cap past `u32` saturates: it is a ceiling, and
/// the route's own ceiling applies below it.
pub(crate) fn token_cap(object: &Map<String, Value>) -> Result<Option<u32>, Unsupported> {
    let read = |name: &str| -> Result<Option<u32>, Unsupported> {
        match object.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => match value.as_u64() {
                Some(0) => Err(Unsupported::invalid(
                    name,
                    format!("`{name}` must be at least 1"),
                )),
                Some(n) => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
                None => Err(Unsupported::invalid(
                    name,
                    format!("`{name}` must be a whole number of at least 1"),
                )),
            },
        }
    };
    let newer = read("max_completion_tokens")?;
    let older = read("max_tokens")?;
    Ok(newer.or(older))
}

/// A prompt-caching hint for another provider's cache: it never changes an
/// answer, and an Eidola route caches by its own key.
const CACHE_HINT: &str = "cache_control";

/// Hold `messages` and the forwarded members to the request subset every
/// Eidola route accepts, then remove the members that say nothing from the
/// messages in place, so the request is priced, keyed and sent without them.
/// Every check runs before anything is removed: a refused request is left as
/// it arrived.
///
/// The `developer` role is refused rather than renamed: the node's chat
/// templates place a system message differently (Qwen3.5's and Qwen3.8's
/// accept one only first, Qwen4's and DeepSeek's anywhere), so no one renaming
/// means what the caller's `developer` message meant on every model.
pub(crate) fn for_eidola(
    messages: &mut [Value],
    forwarded: &Forwarded<'_>,
) -> Result<(), Unsupported> {
    if messages.is_empty() {
        return Err(Unsupported::invalid(
            "messages",
            SubsetError::EmptyMessages.to_string(),
        ));
    }
    let mut strip = false;
    for (i, message) in messages.iter().enumerate() {
        strip |= eidola_message(message, &format!("messages[{i}]"))?;
    }

    if let Some(choice) = forwarded.tool_choice.filter(|v| !v.is_null()) {
        protocol::check_tool_choice(Some(choice))
            .map_err(|e| Unsupported::not_honored("tool_choice", e.to_string()))?;
    }
    let stops = stop_list(forwarded.stop);
    protocol::check_stop(&stops).map_err(|e| Unsupported::invalid("stop", e.to_string()))?;
    check_sampling(forwarded.temperature, forwarded.top_p)?;
    let final_message = messages.last().map(final_message);
    protocol::check_continuation(
        forwarded.continue_final_message.filter(|v| !v.is_null()),
        forwarded.add_generation_prompt.and_then(Value::as_bool),
        final_message,
    )
    .map_err(|e| {
        let param = match e {
            SubsetError::GenerationPromptMismatch => "add_generation_prompt",
            _ => "continue_final_message",
        };
        Unsupported::not_honored(param, e.to_string())
    })?;
    if strip {
        messages.iter_mut().for_each(strip_message);
    }
    Ok(())
}

/// The forwarded members [`for_eidola`] reads, as the caller sent them.
pub(crate) struct Forwarded<'a> {
    pub tool_choice: Option<&'a Value>,
    pub stop: Option<&'a Value>,
    pub temperature: Option<&'a Value>,
    pub top_p: Option<&'a Value>,
    pub continue_final_message: Option<&'a Value>,
    pub add_generation_prompt: Option<&'a Value>,
}

/// One message held to an Eidola route's shape: the members of the gateway's
/// `Message` ([`protocol::MESSAGE_MEMBERS`]). `true` when it carries members
/// that say nothing, for [`strip_message`] to remove.
fn eidola_message(message: &Value, at: &str) -> Result<bool, Unsupported> {
    let Some(object) = message.as_object() else {
        return Err(Unsupported::invalid(
            at,
            format!("`{at}` must be an object"),
        ));
    };
    match object.get("role").and_then(Value::as_str) {
        Some("system" | "user" | "assistant" | "tool") => {}
        Some("developer") => {
            return Err(Unsupported::not_honored(
                format!("{at}.role"),
                "Eidola's models take no `developer` role: put the instruction in the \
                 leading `system` message",
            ));
        }
        _ => {
            return Err(Unsupported::not_honored(
                format!("{at}.role"),
                "a message's `role` must be `system`, `user`, `assistant` or `tool`",
            ));
        }
    }
    let mut strip = false;
    for (key, value) in object {
        let path = format!("{at}.{key}");
        let typed = |ok: bool, what: &str| {
            if ok || value.is_null() {
                Ok(())
            } else {
                Err(Unsupported::invalid(
                    &path,
                    format!("`{path}` must be {what}"),
                ))
            }
        };
        match key.as_str() {
            "role" => {}
            "content" => strip |= eidola_content(value, &path)?,
            "name" | "tool_call_id" | "reasoning_content" => typed(value.is_string(), "a string")?,
            "tool_calls" => typed(value.is_array(), "a list")?,
            // A member both readers take, left to them to read.
            _ if protocol::MESSAGE_MEMBERS.contains(&key.as_str()) => {}
            _ if key == CACHE_HINT || says_nothing(value) => strip = true,
            _ => {
                return Err(match quotable(key) {
                    Some(key) => Unsupported::not_honored(
                        path.clone(),
                        format!("Eidola's models take no `{key}` on a message"),
                    ),
                    None => Unsupported::not_honored(
                        at,
                        "Eidola's models take no such member on a message",
                    ),
                });
            }
        }
    }
    Ok(strip)
}

/// A message [`eidola_message`] accepted, without the members that say
/// nothing: what it keeps is what both readers take, and in its content's
/// parts, their `type` and `text`.
fn strip_message(message: &mut Value) {
    let Some(object) = message.as_object_mut() else {
        return;
    };
    object.retain(|key, _| protocol::MESSAGE_MEMBERS.contains(&key.as_str()));
    if let Some(Value::Array(parts)) = object.get_mut("content") {
        for part in parts.iter_mut().filter_map(Value::as_object_mut) {
            part.retain(|key, _| key == "type" || key == "text");
        }
    }
}

/// The longest member name a refusal names; a longer one is refused by the
/// path of what holds it, so a refusal (and the Record row keeping it) never
/// carries an arbitrarily long name from the request.
const MAX_QUOTED_NAME_BYTES: usize = 64;

/// `key`, when it is short enough to name in a refusal.
fn quotable(key: &str) -> Option<&str> {
    (key.len() <= MAX_QUOTED_NAME_BYTES).then_some(key)
}

/// `null`, or an empty list or object: a member that is there and asks for
/// nothing (`"refusal": null`, `"annotations": []` as SDKs replay them).
fn says_nothing(value: &Value) -> bool {
    null_or_empty(value)
}

/// A message's `content` held to the node's: `null`, a string, or a list of
/// parts each exactly `{type: "text", text}`. `true` when a part carries
/// members that say nothing, for [`strip_message`] to remove.
fn eidola_content(content: &Value, at: &str) -> Result<bool, Unsupported> {
    let parts = match content {
        Value::Null | Value::String(_) => return Ok(false),
        Value::Array(parts) => parts,
        _ => {
            return Err(Unsupported::invalid(
                at,
                format!("`{at}` must be a string, a list of parts, or null"),
            ));
        }
    };
    let mut strip = false;
    for (j, part) in parts.iter().enumerate() {
        let path = format!("{at}[{j}]");
        let Some(object) = part.as_object() else {
            return Err(Unsupported::invalid(
                &path,
                format!("`{path}` must be an object"),
            ));
        };
        if object.get("type").and_then(Value::as_str) != Some("text") {
            return Err(Unsupported::not_honored(
                path,
                format!("{}: send text parts only", SubsetError::ImageContent),
            ));
        }
        if !object.get("text").is_some_and(Value::is_string) {
            return Err(Unsupported::invalid(
                format!("{path}.text"),
                format!("`{path}.text` must be a string"),
            ));
        }
        for (key, value) in object {
            match key.as_str() {
                "type" | "text" => {}
                _ if key == CACHE_HINT || says_nothing(value) => strip = true,
                _ => {
                    return Err(Unsupported::not_honored(
                        quotable(key).map_or_else(|| path.clone(), |key| format!("{path}.{key}")),
                        "a content part may carry only `type` and `text`",
                    ));
                }
            }
        }
    }
    Ok(strip)
}

/// A message as the continuation rule reads a final one.
fn final_message(message: &Value) -> FinalMessage<'_> {
    FinalMessage {
        is_assistant: message.get("role").and_then(Value::as_str) == Some("assistant"),
        content: match message.get("content") {
            None | Some(Value::Null) => FinalContent::Absent,
            Some(Value::String(text)) => FinalContent::Text(text),
            Some(_) => FinalContent::Parts,
        },
        has_tool_calls: message
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|calls| !calls.is_empty()),
        reasoning_content: message.get("reasoning_content").and_then(Value::as_str),
    }
}

/// `stop` as a list ([`check_body`] has held it to a string or strings).
fn stop_list(stop: Option<&Value>) -> Vec<&str> {
    match stop {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(stops)) => stops.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// The node's sampling ranges ([`protocol::check_sampling`]), over the values
/// as the gateway reads them (an `f32`).
fn check_sampling(temperature: Option<&Value>, top_p: Option<&Value>) -> Result<(), Unsupported> {
    let as_f32 = |v: Option<&Value>| v.and_then(Value::as_f64).map(|x| x as f32);
    protocol::check_sampling(as_f32(temperature), as_f32(top_p)).map_err(|e| {
        let param = match e {
            SubsetError::TopP => "top_p",
            _ => "temperature",
        };
        Unsupported::invalid(param, e.to_string())
    })
}

/// Refuse what the selected model's architecture does not do: a conversation
/// without a user's query ([`Architecture::needs_a_user_query`]), a replayed
/// tool call outside its format's shape ([`Architecture::object_tool_calls`]),
/// an ending the format does not answer ([`Architecture::answers_any_ending`]),
/// `null` user or tool content ([`Architecture::takes_null_user_content`]),
/// text the format reserves ([`Architecture::reserved_text`]), a `system`
/// message after the first ([`Architecture::takes_later_system_messages`]), a
/// `stop` ([`Architecture::takes_stop_sequences`]) or a continuation of the
/// final message ([`Architecture::continues_messages`]), the node's own rules.
/// An architecture this build does not know is left to the route to judge.
pub(crate) fn check_model(
    messages: &[Value],
    stop: Option<&Value>,
    continue_final_message: Option<&Value>,
    architecture: Option<Architecture>,
) -> Result<(), Unsupported> {
    let Some(architecture) = architecture else {
        return Ok(());
    };
    if !architecture.takes_later_system_messages()
        && let Some(i) = messages
            .iter()
            .skip(1)
            .position(|m| m.get("role").and_then(Value::as_str) == Some("system"))
    {
        return Err(Unsupported::not_honored(
            format!("messages[{}].role", i + 1),
            "this model takes a system message only first: merge the instruction into the \
             leading system message",
        ));
    }
    if architecture.needs_a_user_query() && !messages.iter().any(is_user_query) {
        return Err(Unsupported::not_honored(
            "messages",
            "this model answers a user's query: send a user message that is not a tool \
             response",
        ));
    }
    if let Some(empty_arguments) = architecture.object_tool_calls() {
        for (i, message) in messages.iter().enumerate() {
            if message.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            let calls = message.get("tool_calls").and_then(Value::as_array);
            for (c, call) in calls.into_iter().flatten().enumerate() {
                protocol::check_object_tool_call(call, empty_arguments).map_err(|e| {
                    Unsupported::not_honored(
                        format!("messages[{i}].tool_calls[{c}]"),
                        e.to_string(),
                    )
                })?;
            }
        }
    }
    let last = messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str);
    if !architecture.answers_any_ending() && !protocol::ends_answerable(last, messages.len()) {
        return Err(Unsupported::not_honored(
            "messages",
            "this model answers a user's, a tool's or a later system message: end the \
             conversation with one",
        ));
    }
    for (i, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str);
        if !architecture.takes_null_user_content()
            && matches!(role, Some("user" | "tool"))
            && message.get("content").is_some_and(Value::is_null)
        {
            return Err(Unsupported::not_honored(
                format!("messages[{i}].content"),
                "this model takes no `null` content on a user or tool message: send text, or \
                 leave `content` out",
            ));
        }
        if let Some(reserved) = architecture.reserved_text() {
            let parts = message.get("content").and_then(Value::as_array);
            let spelled = [message.get("content"), message.get("reasoning_content")]
                .into_iter()
                .chain(parts.into_iter().flatten().map(|part| part.get("text")))
                .flatten()
                .filter_map(Value::as_str)
                .any(|text| text.contains(reserved));
            if spelled {
                return Err(Unsupported::not_honored(
                    format!("messages[{i}]"),
                    "this model reserves its image placeholder: a message may not spell it",
                ));
            }
        }
    }
    if !architecture.takes_stop_sequences() && !stop_list(stop).is_empty() {
        return Err(Unsupported::not_honored(
            "stop",
            "this model takes no stop sequences: its output is parsed from token ids",
        ));
    }
    let continues =
        continue_final_message.is_some_and(|v| !v.is_null() && *v != Value::Bool(false));
    if !architecture.continues_messages() && continues {
        return Err(Unsupported::not_honored(
            "continue_final_message",
            "this model's format cannot continue a message: its answers are never continuable",
        ));
    }
    Ok(())
}

/// Whether `message` is a user's query ([`protocol::is_user_query`]), its
/// content read as the templates read it: a string, or its text parts joined.
fn is_user_query(message: &Value) -> bool {
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    let text: std::borrow::Cow<'_, str> = match message.get("content") {
        Some(Value::String(text)) => text.into(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<String>()
            .into(),
        _ => "".into(),
    };
    protocol::is_user_query(&text)
}

/// Refuse a `reasoning_effort` other than the one the selected model renders
/// at without it ([`Architecture::default_reasoning_effort`]): that one asks
/// for nothing and is dropped, as no route forwards an effort. On a route
/// whose model's architecture is unknown, every effort is refused.
pub(crate) fn check_effort(
    reasoning_effort: Option<&str>,
    architecture: Option<Architecture>,
) -> Result<(), Unsupported> {
    let Some(effort) = reasoning_effort else {
        return Ok(());
    };
    match architecture.and_then(Architecture::default_reasoning_effort) {
        Some(default) if default == effort => Ok(()),
        Some(default) => Err(Unsupported::not_honored(
            "reasoning_effort",
            format!("this model reasons at its own effort, `{default}`: send that, or none"),
        )),
        None => Err(Unsupported::not_honored(
            "reasoning_effort",
            "this model's route takes no `reasoning_effort`",
        )),
    }
}

/// The most text one spend's Token may take in the `credentials` member, in
/// bytes: room reserved in a body measured before its spend exists. A Token
/// at [`eidola_common::spend_credentials::ACT_L`] is a few kilobytes of
/// base64url; the reservation is several times that.
pub const SPEND_TOKEN_TEXT_ALLOWANCE: usize = 16 * 1024;

/// Refuse a body its reader would refuse for its size or JSON shape: more
/// bytes than `limit` (the reader's, [`crate::Padding`]'s cap) or more values
/// or depth than `eidola_common::engine_protocol` allows, counting those its
/// tool calls' string arguments encode. When the request `spends`, its
/// `credentials` member is counted too, at its most inputs and with
/// [`SPEND_TOKEN_TEXT_ALLOWANCE`] for each Token, so a body that passes here is
/// not refused once its spend is added.
pub(crate) fn check_wire(body: &Value, limit: usize, spends: bool) -> Result<(), Unsupported> {
    let bytes = serde_json::to_vec(body).expect("a JSON value serializes");
    let (spend_bytes, spend_values) = if spends { spend_allowance() } else { (0, 0) };
    if bytes.len().saturating_add(spend_bytes) > limit {
        return Err(Unsupported::too_large(format!(
            "the request is larger than this model's route accepts ({} MiB with its payment)",
            limit / (1024 * 1024)
        )));
    }
    let shape =
        protocol::check_request_json(&bytes).map_err(|e| Unsupported::too_large(e.to_string()))?;
    let values = shape.values + spend_values;
    if values > protocol::MAX_REQUEST_JSON_VALUES {
        return Err(Unsupported::too_large(
            protocol::JsonShapeError::TooManyValues.to_string(),
        ));
    }
    let calls = body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("tool_calls").and_then(Value::as_array))
        .flatten();
    protocol::check_tool_call_arguments(values, calls)
        .map_err(|e| Unsupported::too_large(e.to_string()))?;
    Ok(())
}

/// What a spend adds to a body, in bytes and JSON values: its `credentials`
/// member at [`MAX_CREDENTIALS_PER_REQUEST`] inputs, each refund key at its
/// fixed text and each Token at [`SPEND_TOKEN_TEXT_ALLOWANCE`], with the comma
/// joining it to the body's other members. Measured apart from the body, so a
/// prompt is never copied to be measured.
///
/// [`MAX_CREDENTIALS_PER_REQUEST`]: eidola_common::spend_credentials::MAX_CREDENTIALS_PER_REQUEST
fn spend_allowance() -> (usize, usize) {
    use eidola_common::spend_credentials::{CREDENTIALS_MEMBER, MAX_CREDENTIALS_PER_REQUEST};
    let placeholder = serde_json::json!({
        "token": "",
        "refund_key": "0".repeat(eidola_common::refund_key::REFUND_KEY_TEXT_LEN),
    });
    let mut member = serde_json::Map::new();
    member.insert(
        CREDENTIALS_MEMBER.to_string(),
        Value::Array(vec![placeholder; MAX_CREDENTIALS_PER_REQUEST]),
    );
    let alone = serde_json::to_vec(&Value::Object(member)).expect("a JSON value serializes");
    let values = protocol::check_request_json(&alone)
        .expect("a credentials member is small JSON")
        .values;
    // Without the braces of the object it was measured in, with a comma;
    // without that object's own value.
    let bytes = alone.len() - 1 + MAX_CREDENTIALS_PER_REQUEST * SPEND_TOKEN_TEXT_ALLOWANCE;
    (bytes, values - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES;
    use serde_json::json;

    fn body(extra: Value) -> Map<String, Value> {
        let mut object = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            .as_object()
            .unwrap()
            .clone();
        object.extend(extra.as_object().unwrap().clone());
        object
    }

    #[test]
    fn what_changes_an_answer_and_is_never_forwarded_is_refused_by_name() {
        for (extra, param) in [
            (json!({"n": 2}), "n"),
            (
                json!({"response_format": {"type": "json_object"}}),
                "response_format",
            ),
            (
                json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}),
                "response_format",
            ),
            (json!({"seed": 7}), "seed"),
            (json!({"reasoning_effort": 3}), "reasoning_effort"),
            (json!({"logprobs": true}), "logprobs"),
            (json!({"logit_bias": {"1": 2}}), "logit_bias"),
            (json!({"presence_penalty": 0.5}), "presence_penalty"),
            (json!({"functions": [{"name": "f"}]}), "functions"),
            (
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
                "chat_template_kwargs",
            ),
            (
                json!({"parallel_tool_calls": false, "tools": [{"type": "function"}]}),
                "parallel_tool_calls",
            ),
        ] {
            let refused = check_body(&body(extra.clone())).expect_err(&extra.to_string());
            assert_eq!(refused.param, param, "{extra}");
            assert_eq!(refused.kind, UnsupportedKind::Unsupported, "{extra}");
        }
    }

    #[test]
    fn defaults_nulls_and_metadata_pass() {
        for extra in [
            json!({"n": 1}),
            json!({"n": null, "seed": null, "reasoning_effort": null}),
            json!({"response_format": {"type": "text"}}),
            json!({"parallel_tool_calls": true, "tools": [{"type": "function"}]}),
            json!({"parallel_tool_calls": false}),
            json!({"parallel_tool_calls": false, "tools": [{"type": "function"}], "tool_choice": "none"}),
            json!({"logprobs": false, "top_logprobs": 0, "logit_bias": {}}),
            json!({"presence_penalty": 0, "frequency_penalty": 0.0}),
            json!({"modalities": ["text"], "functions": [], "function_call": "none"}),
            json!({"user": "u-1", "metadata": {"a": "b"}, "store": true, "service_tier": "auto"}),
            json!({"x-vendor-extension": "whatever a future SDK sends"}),
            json!({"max_completion_tokens": null, "max_tokens": 64}),
        ] {
            check_body(&body(extra.clone())).unwrap_or_else(|e| panic!("{extra}: {e:?}"));
        }
    }

    #[test]
    fn a_forwarded_member_of_the_wrong_type_is_refused() {
        for (extra, param) in [
            (json!({"temperature": "hot"}), "temperature"),
            (json!({"stream": "yes"}), "stream"),
            (json!({"tools": {"type": "function"}}), "tools"),
            (json!({"stop": 3}), "stop"),
            (json!({"stop": ["a", 1]}), "stop"),
            (
                json!({"stream_options": {"include_usage": "yes"}}),
                "stream_options.include_usage",
            ),
        ] {
            let refused = check_body(&body(extra.clone())).expect_err(&extra.to_string());
            assert_eq!(refused.param, param, "{extra}");
            assert_eq!(refused.kind, UnsupportedKind::Invalid, "{extra}");
        }
    }

    /// A cap the caller set is never read as no cap: a malformed one is
    /// refused, a `null` newer field leaves the older one in force.
    #[test]
    fn a_malformed_token_cap_is_an_error_not_an_omission() {
        for (extra, param) in [
            (
                json!({"max_completion_tokens": "64"}),
                "max_completion_tokens",
            ),
            (
                json!({"max_completion_tokens": -1}),
                "max_completion_tokens",
            ),
            (
                json!({"max_completion_tokens": 1.5}),
                "max_completion_tokens",
            ),
            (json!({"max_completion_tokens": 0}), "max_completion_tokens"),
            (json!({"max_tokens": "lots"}), "max_tokens"),
            (
                json!({"max_completion_tokens": 64, "max_tokens": "lots"}),
                "max_tokens",
            ),
        ] {
            let refused = token_cap(&body(extra.clone())).expect_err(&extra.to_string());
            assert_eq!(refused.param, param, "{extra}");
        }
        let cap = |extra: Value| token_cap(&body(extra)).unwrap();
        assert_eq!(
            cap(json!({"max_completion_tokens": null, "max_tokens": 128})),
            Some(128)
        );
        assert_eq!(
            cap(json!({"max_completion_tokens": 64, "max_tokens": 128})),
            Some(64)
        );
        assert_eq!(
            cap(json!({"max_completion_tokens": 1u64 << 40})),
            Some(u32::MAX)
        );
        assert_eq!(cap(json!({})), None);
    }

    fn forwarded(extra: &Value) -> Forwarded<'_> {
        Forwarded {
            tool_choice: extra.get("tool_choice"),
            stop: extra.get("stop"),
            temperature: extra.get("temperature"),
            top_p: extra.get("top_p"),
            continue_final_message: extra.get("continue_final_message"),
            add_generation_prompt: extra.get("add_generation_prompt"),
        }
    }

    /// [`for_eidola`] over `messages`: the messages it normalized, or `None`
    /// when it left them as they were.
    fn eidola(messages: Value, extra: Value) -> Result<Option<Vec<Value>>, Unsupported> {
        let mut normalized = messages.as_array().unwrap().clone();
        for_eidola(&mut normalized, &forwarded(&extra))?;
        Ok((Value::Array(normalized.clone()) != messages).then_some(normalized))
    }

    #[test]
    fn what_an_eidola_route_would_refuse_after_payment_is_refused_first() {
        let hi = json!([{"role": "user", "content": "hi"}]);
        for (messages, extra, param) in [
            (json!([]), json!({}), "messages"),
            (
                hi.clone(),
                json!({"tool_choice": "required"}),
                "tool_choice",
            ),
            (
                hi.clone(),
                json!({"tool_choice": {"type": "function", "function": {"name": "f"}}}),
                "tool_choice",
            ),
            (
                hi.clone(),
                json!({"stop": ["a", "b", "c", "d", "e"]}),
                "stop",
            ),
            (hi.clone(), json!({"stop": ""}), "stop"),
            (hi.clone(), json!({"temperature": -0.5}), "temperature"),
            (hi.clone(), json!({"temperature": 1e39}), "temperature"),
            (hi.clone(), json!({"top_p": 0}), "top_p"),
            (
                hi.clone(),
                json!({"continue_final_message": true}),
                "continue_final_message",
            ),
            (
                json!([{"role": "assistant", "content": "a"}]),
                json!({"continue_final_message": true, "add_generation_prompt": true}),
                "add_generation_prompt",
            ),
            (
                json!([{"role": "developer", "content": "be brief"}]),
                json!({}),
                "messages[0].role",
            ),
            (
                json!([{"role": "function", "content": "x"}]),
                json!({}),
                "messages[0].role",
            ),
            (
                json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x"}}]}]),
                json!({}),
                "messages[0].content[0]",
            ),
            (
                json!([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]),
                json!({}),
                "messages[0].content[0]",
            ),
            (
                json!([{"role": "user", "content": [{"type": "text", "text": "a", "image": "x"}]}]),
                json!({}),
                "messages[0].content[0].image",
            ),
            (
                json!([{"role": "assistant", "content": null, "refusal": "no"}]),
                json!({}),
                "messages[0].refusal",
            ),
            (
                json!([{"role": "assistant", "content": "a", "reasoning_details": [{"type": "x"}]}]),
                json!({}),
                "messages[0].reasoning_details",
            ),
            (
                json!([{"role": "user", "content": 3}]),
                json!({}),
                "messages[0].content",
            ),
            (json!(["hi"]), json!({}), "messages[0]"),
        ] {
            let refused =
                eidola(messages.clone(), extra.clone()).expect_err(&format!("{messages} {extra}"));
            assert_eq!(refused.param, param, "{messages} {extra}");
        }
    }

    /// A member name too long to quote is refused by the path holding it.
    #[test]
    fn a_long_member_name_is_never_quoted() {
        let long = "k".repeat(MAX_QUOTED_NAME_BYTES + 1);
        let mut message = json!({"role": "user", "content": "hi"});
        message[&long] = json!(1);
        let refused = eidola(Value::Array(vec![message]), json!({})).unwrap_err();
        assert_eq!(refused.param, "messages[0]");
        assert!(!refused.message.contains(&long), "{}", refused.message);
        let mut part = json!({"type": "text", "text": "a"});
        part[&long] = json!(1);
        let message = json!({"role": "user", "content": [part]});
        let refused = eidola(Value::Array(vec![message]), json!({})).unwrap_err();
        assert_eq!(refused.param, "messages[0].content[0]");
        let mut part = json!({"type": "text", "text": "a"});
        part[&long[..MAX_QUOTED_NAME_BYTES]] = json!(1);
        let message = json!({"role": "user", "content": [part]});
        let refused = eidola(Value::Array(vec![message]), json!({})).unwrap_err();
        assert_eq!(
            refused.param,
            format!("messages[0].content[0].{}", &long[..MAX_QUOTED_NAME_BYTES])
        );
    }

    #[test]
    fn what_says_nothing_is_removed_and_what_says_something_is_kept() {
        let messages = json!([
            {"role": "system", "content": "s", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "a", "refusal": null, "annotations": [], "audio": null,
             "reasoning_content": "r", "tool_calls": []},
            {"role": "tool", "content": "t", "tool_call_id": "c"},
        ]);
        let normalized = eidola(messages, json!({}))
            .unwrap()
            .expect("something removed");
        assert_eq!(
            Value::Array(normalized),
            json!([
                {"role": "system", "content": "s"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": "a", "reasoning_content": "r", "tool_calls": []},
                {"role": "tool", "content": "t", "tool_call_id": "c"},
            ])
        );
        let plain = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(
            eidola(
                plain,
                json!({"tool_choice": "none", "stop": ["x"], "temperature": 0, "top_p": 1})
            )
            .unwrap(),
            None,
            "a request already in shape is used as it is"
        );
        let continued =
            json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]);
        assert_eq!(
            eidola(
                continued,
                json!({"continue_final_message": true, "add_generation_prompt": false})
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn a_stop_or_continuation_is_refused_only_where_the_architecture_has_none() {
        let hi = [json!({"role": "user", "content": "hi"})];
        let qwen4 = Some(Architecture::Qwen4Moe35BA3B);
        let stop = json!(["\n"]);
        let refused = check_model(&hi, Some(&stop), None, qwen4).unwrap_err();
        assert_eq!(refused.param, "stop");
        check_model(&hi, Some(&json!([])), None, qwen4).unwrap();
        check_model(&hi, None, None, qwen4).unwrap();
        check_model(&hi, Some(&stop), None, Some(Architecture::Qwen35Dense2B)).unwrap();
        check_model(&hi, Some(&stop), None, None).unwrap();

        for continues in [json!(true), json!("content"), json!("reasoning_content")] {
            for architecture in [Architecture::Qwen4Moe35BA3B, Architecture::Qwen38Dense27B] {
                let refused =
                    check_model(&hi, None, Some(&continues), Some(architecture)).unwrap_err();
                assert_eq!(refused.param, "continue_final_message", "{architecture}");
            }
            check_model(
                &[],
                None,
                Some(&continues),
                Some(Architecture::MimoV26Flash),
            )
            .unwrap();
            check_model(&hi, None, Some(&continues), None).unwrap();
        }
        check_model(&hi, None, Some(&json!(false)), qwen4).unwrap();
        check_model(&hi, None, Some(&Value::Null), qwen4).unwrap();
    }

    #[test]
    fn a_later_system_message_is_refused_only_where_the_architecture_takes_none() {
        let first = [
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "u"}),
        ];
        let later = [
            json!({"role": "user", "content": "u"}),
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": "u"}),
        ];
        for architecture in [Architecture::Qwen35Dense2B, Architecture::Qwen38Dense27B] {
            check_model(&first, None, None, Some(architecture)).unwrap();
            let refused = check_model(&later, None, None, Some(architecture)).unwrap_err();
            assert_eq!(refused.param, "messages[1].role", "{architecture}");
            assert!(
                refused.message.contains("leading system message"),
                "{}",
                refused.message
            );
        }
        for architecture in [Architecture::Qwen4Moe35BA3B, Architecture::MimoV26Flash] {
            check_model(&later, None, None, Some(architecture)).unwrap();
        }
        check_model(&later, None, None, None).unwrap();
    }

    #[test]
    fn a_replayed_tool_call_outside_the_formats_shape_is_refused_where_it_has_one() {
        let replay = |call: Value| {
            [
                json!({"role": "user", "content": "hi"}),
                json!({"role": "assistant", "content": null, "tool_calls": [call]}),
                json!({"role": "tool", "tool_call_id": "c", "content": "r"}),
            ]
        };
        let named = |arguments: Value| json!({"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}});
        for call in [
            named(json!("[]")),
            named(json!(r#"{"a": "\ud800"}"#)),
            named(json!("1")),
            named(json!("{")),
            named(Value::Null),
            json!({"id": "c", "type": "function", "function": {"arguments": "{}"}}),
            json!({"id": "c", "type": "function", "function": "f"}),
        ] {
            for architecture in [Architecture::Qwen35Dense2B, Architecture::Qwen38Dense27B] {
                let refused =
                    check_model(&replay(call.clone()), None, None, Some(architecture)).unwrap_err();
                assert_eq!(refused.param, "messages[1].tool_calls[0]", "{call}");
            }
            check_model(
                &replay(call.clone()),
                None,
                None,
                Some(Architecture::Qwen4Moe35BA3B),
            )
            .unwrap();
        }
        for call in [
            named(json!("{\"a\": 1}")),
            named(json!(r#"{"a": "\ud83d\ude00"}"#)),
            named(json!({"a": 1})),
            named(json!(format!("{{\"a\": 1{}}}", "0".repeat(310)))),
            json!({"name": "f"}),
        ] {
            for architecture in [Architecture::Qwen35Dense2B, Architecture::Qwen38Dense27B] {
                check_model(&replay(call.clone()), None, None, Some(architecture)).unwrap();
            }
        }
        // An empty string is no arguments to Qwen3.8's template, not to Qwen3.5's.
        let empty = replay(named(json!("")));
        check_model(&empty, None, None, Some(Architecture::Qwen38Dense27B)).unwrap();
        check_model(&empty, None, None, Some(Architecture::Qwen35Dense2B)).unwrap_err();
    }

    #[test]
    fn only_the_effort_a_model_renders_at_anyway_is_taken() {
        check_effort(None, None).unwrap();
        check_effort(Some("high"), Some(Architecture::Qwen4Moe35BA3B)).unwrap();
        check_effort(Some("high"), Some(Architecture::DeepSeekV41Flash)).unwrap();
        check_effort(Some("xhigh"), Some(Architecture::Qwen38Dense27B)).unwrap();
        for (effort, architecture) in [
            ("low", Some(Architecture::Qwen4Moe35BA3B)),
            ("xhigh", Some(Architecture::Qwen4Moe35BA3B)),
            ("high", Some(Architecture::Qwen38Dense27B)),
            ("high", Some(Architecture::Qwen35Dense2B)),
            ("high", Some(Architecture::MimoV26Flash)),
            ("high", None),
        ] {
            let refused = check_effort(Some(effort), architecture).unwrap_err();
            assert_eq!(
                refused.param, "reasoning_effort",
                "{effort} {architecture:?}"
            );
        }
    }

    #[test]
    fn what_deepseeks_encoder_refuses_in_a_message_is_refused_for_it() {
        let deepseek = Some(Architecture::DeepSeekV41Flash);
        let placeholder = Architecture::DeepSeekV41Flash.reserved_text().unwrap();
        for (messages, param) in [
            (
                vec![json!({"role": "user", "content": null})],
                "messages[0].content",
            ),
            (
                vec![
                    json!({"role": "user", "content": "hi"}),
                    json!({"role": "assistant", "content": null, "tool_calls": []}),
                    json!({"role": "tool", "tool_call_id": "c", "content": null}),
                ],
                "messages[2].content",
            ),
            (
                vec![json!({"role": "user", "content": format!("see {placeholder}")})],
                "messages[0]",
            ),
            (
                vec![json!({"role": "user", "content": [{"type": "text", "text": placeholder}]})],
                "messages[0]",
            ),
            (
                vec![
                    json!({"role": "user", "content": "hi"}),
                    json!({"role": "assistant", "content": "a", "reasoning_content": placeholder}),
                    json!({"role": "user", "content": "again"}),
                ],
                "messages[1]",
            ),
        ] {
            let refused = check_model(&messages, None, None, deepseek).unwrap_err();
            assert_eq!(refused.param, param, "{messages:?}");
            check_model(&messages, None, None, Some(Architecture::Qwen4Moe35BA3B)).unwrap();
        }
        for ending in [
            vec![json!({"role": "system", "content": "s"})],
            vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "assistant", "content": "x"}),
            ],
        ] {
            let refused = check_model(&ending, None, None, deepseek).unwrap_err();
            assert_eq!(refused.param, "messages", "{ending:?}");
            check_model(&ending, None, None, Some(Architecture::MimoV26Flash)).unwrap();
        }
        // An assistant's null content, and content left out, are DeepSeek's to read.
        check_model(
            &[
                json!({"role": "user", "content": "hi"}),
                json!({"role": "assistant", "content": null}),
                json!({"role": "user"}),
            ],
            None,
            None,
            deepseek,
        )
        .unwrap();
    }

    #[test]
    fn a_conversation_without_a_users_query_is_refused_where_the_architecture_needs_one() {
        let system_only = [json!({"role": "system", "content": "s"})];
        let tool_answers_only = [
            json!({"role": "system", "content": "s"}),
            json!({"role": "user", "content": " <tool_response>42</tool_response>\n"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "<tool_response>4"},
                {"type": "text", "text": "2</tool_response>"},
            ]}),
        ];
        let asked = [
            json!({"role": "user", "content": [{"type": "text", "text": "what is 6 x 7?"}]}),
            json!({"role": "user", "content": "<tool_response>42</tool_response>"}),
        ];
        let empty = [json!({"role": "user", "content": null})];
        // Python's whitespace, which the templates strip, is wider than Rust's.
        let separated =
            [json!({"role": "user", "content": "\u{1c}<tool_response>42</tool_response>"})];
        for architecture in [Architecture::Qwen35Dense2B, Architecture::Qwen38Dense27B] {
            for refused in [&system_only[..], &tool_answers_only[..], &separated[..]] {
                let refused = check_model(refused, None, None, Some(architecture)).unwrap_err();
                assert_eq!(refused.param, "messages", "{architecture}");
            }
            check_model(&asked, None, None, Some(architecture)).unwrap();
            check_model(&empty, None, None, Some(architecture)).unwrap();
        }
        for architecture in [Architecture::Qwen4Moe35BA3B, Architecture::MimoV26Flash] {
            check_model(&system_only, None, None, Some(architecture)).unwrap();
        }
        check_model(&system_only, None, None, None).unwrap();
    }

    #[test]
    fn a_body_past_its_readers_limits_is_refused_with_room_for_its_spend() {
        let body_of =
            |text: &str| json!({"model": "m", "messages": [{"role": "user", "content": text}]});
        let limit = 64 * 1024;
        let empty = serde_json::to_vec(&body_of("")).unwrap().len();
        // Exactly at the limit with nothing to spend.
        let full = body_of(&"x".repeat(limit - empty));
        check_wire(&full, limit, false).unwrap();
        assert_eq!(
            check_wire(&body_of(&"x".repeat(limit - empty + 1)), limit, false)
                .unwrap_err()
                .kind,
            UnsupportedKind::TooLarge
        );
        // A spend needs its room.
        assert_eq!(
            check_wire(&full, limit, true).unwrap_err().kind,
            UnsupportedKind::TooLarge
        );
        check_wire(&body_of("hi"), limit, true).unwrap();
        // The spend's room is what its member adds to a body, measured apart.
        let body = body_of("hi");
        let mut with = body.clone();
        with["credentials"] = json!(
            vec![
                json!({"token": "", "refund_key": "0".repeat(eidola_common::refund_key::REFUND_KEY_TEXT_LEN)});
                eidola_common::spend_credentials::MAX_CREDENTIALS_PER_REQUEST
            ]
        );
        let measure = |v: &Value| {
            let bytes = serde_json::to_vec(v).unwrap();
            (
                bytes.len(),
                protocol::check_request_json(&bytes).unwrap().values,
            )
        };
        let (with_bytes, with_values) = measure(&with);
        let (bare_bytes, bare_values) = measure(&body);
        let reserved = eidola_common::spend_credentials::MAX_CREDENTIALS_PER_REQUEST
            * SPEND_TOKEN_TEXT_ALLOWANCE;
        assert_eq!(
            spend_allowance(),
            (
                with_bytes - bare_bytes + reserved,
                with_values - bare_values
            )
        );
        // Values and depth, the tool calls' arguments counted.
        let many =
            json!({"messages": [{"role": "user", "content": vec![0; MAX_REQUEST_JSON_VALUES]}]});
        assert_eq!(
            check_wire(&many, usize::MAX, false).unwrap_err().kind,
            UnsupportedKind::TooLarge
        );
        let arguments = format!("[{}0]", "0,".repeat(MAX_REQUEST_JSON_VALUES));
        let calls = json!({"messages": [{"role": "assistant", "content": null, "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
        ]}]});
        assert_eq!(
            check_wire(&calls, usize::MAX, false).unwrap_err().kind,
            UnsupportedKind::TooLarge
        );
    }
}
