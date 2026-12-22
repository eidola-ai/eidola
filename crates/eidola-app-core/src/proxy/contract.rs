//! What the proxy sends, held to the request type the Eidola gateway and its
//! nodes read ([`eidola_common::chat_request`]) before anything is spent.
//!
//! A caller's request is read in two passes:
//!
//! - **The body's own members** ([`read_members`], every route). A member the
//!   proxy reads is checked for its type. A member whose value would change
//!   the answer if it were honored, and that no route honors (`n: 2`,
//!   `response_format: json_object`, penalties, `logit_bias`, …:
//!   [`NOT_HONORED`]), refuses the request, whatever the key says: a caller
//!   that asked for one would otherwise be answered as if it had not. Sent at
//!   the value that changes nothing, it is dropped. Any other member is
//!   unknown: dropped from what is sent, unless the caller's key refuses
//!   unknown members ([`super::ProxyCaller::strict_fields`]), when the
//!   request is refused naming it. A member whose value says nothing (`null`,
//!   `[]`, `{}`) is dropped either way.
//! - **What goes to an Eidola route** ([`hold_to_contract`]). The messages
//!   and tools the proxy forwards are walked by the members the shared type
//!   names at each depth: an unknown one is dropped or refused by the same
//!   rule, and `cache_control` (a hint another provider's caching reads,
//!   which changes nothing here) is dropped either way. The body that results
//!   is then read by the shared type itself and held to its subset
//!   ([`eidola_common::chat_request::check_subset`]) and to the size the
//!   route's reader takes once its padding and payment are added, so a
//!   request the gateway would refuse after verifying its spend is refused
//!   here first, for free.
//!
//! An external backend is sent the caller's messages and tools as they came:
//! its own reader is the one that judges them.

use serde_json::{Map, Value};

use eidola_common::chat_request::{
    self as contract, ChatCompletionRequest, Message, StopSequence, StreamOptions, Tool,
    ToolChoice, UnknownMember,
};
use eidola_common::engine_protocol::{self as protocol, SubsetError};

/// A proxied request refused before anything was issued, spent or sent: the
/// member refused, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestRefusal {
    /// The member, as a path into the request (`messages[2].content[0]`).
    pub param: String,
    pub kind: RefusalKind,
    pub message: String,
}

/// What a refusal says about the request, as the OpenAI error `code`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalKind {
    /// A member or value the route would not honor.
    Unsupported,
    /// A member of the wrong type or out of its range.
    Invalid,
    /// More than the route's reader takes.
    TooLarge,
}

impl RefusalKind {
    pub(crate) fn code(self) -> &'static str {
        match self {
            RefusalKind::Unsupported => "unsupported_value",
            RefusalKind::Invalid => "invalid_value",
            RefusalKind::TooLarge => "request_too_large",
        }
    }
}

impl std::fmt::Display for RequestRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.param.is_empty() {
            f.write_str(&self.message)
        } else {
            write!(f, "{}: {}", self.param, self.message)
        }
    }
}

impl From<eidola_common::prompt_rules::Refusal> for RequestRefusal {
    fn from(refusal: eidola_common::prompt_rules::Refusal) -> Self {
        RequestRefusal {
            param: refusal.param,
            kind: RefusalKind::Unsupported,
            message: refusal.reason.to_string(),
        }
    }
}

impl RequestRefusal {
    fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: RefusalKind::Unsupported,
            message: message.into(),
        }
    }

    fn invalid(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: RefusalKind::Invalid,
            message: message.into(),
        }
    }

    fn too_large(message: impl Into<String>) -> Self {
        Self {
            param: "messages".into(),
            kind: RefusalKind::TooLarge,
            message: message.into(),
        }
    }

    /// An unknown member, under a key that refuses them. A name longer than
    /// [`MAX_QUOTED_NAME_BYTES`] is refused by the path of what holds it (the
    /// request's own being empty), so a refusal, and the Record row keeping
    /// it, never carries an arbitrarily long name from the request.
    fn unknown(mut param: String) -> Self {
        let name_at = param.rfind('.').map_or(0, |dot| dot + 1);
        if param.len() - name_at > MAX_QUOTED_NAME_BYTES {
            param.truncate(name_at.saturating_sub(1));
        }
        Self::unsupported(
            param,
            "Eidola's request type has no such member, and this key refuses what it does not \
             name: leave it out",
        )
    }
}

/// The longest member name a refusal names.
const MAX_QUOTED_NAME_BYTES: usize = 64;

/// What the proxy does with a member Eidola's request type does not name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnknownMembers {
    /// Dropped from what is sent.
    Drop,
    /// The request is refused, naming the member.
    Refuse,
}

impl UnknownMembers {
    pub(crate) fn of(caller: Option<&super::ProxyCaller>) -> Self {
        if caller.is_some_and(|c| c.strict_fields) {
            UnknownMembers::Refuse
        } else {
            UnknownMembers::Drop
        }
    }
}

/// The top-level members the proxy reads ([`super::route::ProxyChatRequest`]).
/// `max_tokens` is the older spelling of `max_completion_tokens`;
/// `enable_thinking` and `reasoning_effort` are judged by the route
/// ([`thinking_enable`] reads `chat_template_kwargs.enable_thinking`, vLLM's
/// spelling, as the first); `prompt_cache_key` names the caller's
/// prefix-cache lineage; `parallel_tool_calls` is honored at `true`, the only
/// way a model answers; `seed`, `top_k` and `min_p` are forwarded where the
/// route's backend honors them ([`local_sampling`]).
pub(crate) const READ_MEMBERS: &[&str] = &[
    "model",
    "messages",
    "max_completion_tokens",
    "max_tokens",
    "temperature",
    "top_p",
    "stop",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "continue_final_message",
    "add_generation_prompt",
    "enable_thinking",
    "reasoning_effort",
    "chat_template_kwargs",
    "prompt_cache_key",
    "parallel_tool_calls",
    "seed",
    "top_k",
    "min_p",
];

/// A member no route honors, the values that change nothing, and how to say
/// them.
type NotHonored = (&'static str, fn(&Value) -> bool, &'static str);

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
fn says_nothing(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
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

/// Members that would change the answer if honored and that no route
/// honors: a value other than the neutral one is refused, under any key.
pub(crate) const NOT_HONORED: &[NotHonored] = &[
    ("n", null_or_one, "1"),
    ("best_of", null_or_one, "1"),
    ("response_format", text_format, r#"{"type": "text"}"#),
    ("reasoning", null, "null"),
    ("verbosity", null, "null"),
    ("logprobs", null_or_false, "false"),
    ("top_logprobs", null_or_zero, "0"),
    ("logit_bias", says_nothing, "an empty object"),
    ("presence_penalty", null_or_zero, "0"),
    ("frequency_penalty", null_or_zero, "0"),
    ("repetition_penalty", null_or_one, "1"),
    ("min_tokens", null_or_zero, "0"),
    ("ignore_eos", null_or_false, "false"),
    ("stop_token_ids", says_nothing, "an empty list"),
    ("echo", null_or_false, "false"),
    ("modalities", text_modality, r#"["text"]"#),
    ("audio", null, "null"),
    ("prediction", null, "null"),
    ("functions", says_nothing, "an empty list (send `tools`)"),
    (
        "function_call",
        no_function_call,
        r#""none" (send `tool_choice`)"#,
    ),
    ("web_search_options", null, "null"),
    ("thinking", null, "null"),
    ("guided_json", null, "null"),
    ("guided_regex", null, "null"),
    ("guided_choice", null, "null"),
    ("guided_grammar", null, "null"),
    ("structured_outputs", null, "null"),
    ("json_schema", null, "null"),
    ("grammar", null, "null"),
];

/// A caller's top-level members, read: every member the proxy reads checked
/// for its type, every one no route honors refused unless it is neutral, and
/// the unknown ones (other than those that say nothing) listed, in the body's
/// order, for the caller's key to judge ([`refuse_unknown`]).
pub(crate) fn read_members(object: &Map<String, Value>) -> Result<Vec<String>, RequestRefusal> {
    let mut unknown = Vec::new();
    for (key, value) in object {
        if key == "stream_options"
            && let Some(options) = value.as_object()
        {
            // Read for `include_usage` alone; the proxy sends its own.
            unknown.extend(
                options
                    .iter()
                    .filter(|(k, v)| *k != "include_usage" && !says_nothing(v))
                    .map(|(k, _)| format!("stream_options.{k}")),
            );
        }
        if READ_MEMBERS.contains(&key.as_str()) {
            continue;
        }
        if let Some(&(_, neutral, expects)) = NOT_HONORED.iter().find(|(name, ..)| name == key) {
            if !neutral(value) {
                return Err(RequestRefusal::unsupported(
                    key.as_str(),
                    format!("this proxy cannot honor `{key}`: omit it or send {expects}"),
                ));
            }
            continue;
        }
        if !says_nothing(value) {
            unknown.push(key.clone());
        }
    }
    check_types(object)?;
    Ok(unknown)
}

/// The first unknown member, refused, when `mode` refuses them.
pub(crate) fn refuse_unknown(
    unknown: &[String],
    mode: UnknownMembers,
) -> Result<(), RequestRefusal> {
    match (mode, unknown.first()) {
        (UnknownMembers::Refuse, Some(key)) => Err(RequestRefusal::unknown(key.clone())),
        _ => Ok(()),
    }
}

fn check_types(object: &Map<String, Value>) -> Result<(), RequestRefusal> {
    let may_call_tools = object
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && object.get("tool_choice").and_then(Value::as_str) != Some("none");
    if object.get("parallel_tool_calls") == Some(&Value::Bool(false)) && may_call_tools {
        return Err(RequestRefusal::unsupported(
            "parallel_tool_calls",
            "this proxy cannot honor `parallel_tool_calls: false`: a model may answer with \
             several tool calls; omit it or send true",
        ));
    }
    let typed = |name: &str, ok: fn(&Value) -> bool, what: &str| match object.get(name) {
        Some(value) if !value.is_null() && !ok(value) => Err(RequestRefusal::invalid(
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
    typed(
        "tools",
        |v| {
            v.as_array()
                .is_some_and(|tools| tools.iter().all(Value::is_object))
        },
        "a list of objects",
    )?;
    typed(
        "tool_choice",
        |v| v.is_string() || v.is_object(),
        "a string or an object",
    )?;
    typed(
        "stop",
        |v| v.is_string() || v.as_array().is_some_and(|s| s.iter().all(Value::is_string)),
        "a string or a list of strings",
    )?;
    typed("add_generation_prompt", Value::is_boolean, "a boolean")?;
    typed(
        "continue_final_message",
        |v| v.is_boolean() || v.is_string(),
        "a boolean or a string",
    )?;
    typed("prompt_cache_key", Value::is_string, "a string")?;
    typed("enable_thinking", Value::is_boolean, "a boolean")?;
    typed("reasoning_effort", Value::is_string, "a string")?;
    typed("chat_template_kwargs", Value::is_object, "an object")?;
    typed("seed", |v| v.is_i64() || v.is_u64(), "an integer")?;
    typed("top_k", |v| v.is_i64() || v.is_u64(), "an integer")?;
    typed("min_p", Value::is_number, "a number")?;
    thinking_enable(object)?;
    if let Some(usage) = object
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        && !usage.is_null()
        && !usage.is_boolean()
    {
        return Err(RequestRefusal::invalid(
            "stream_options.include_usage",
            "`stream_options.include_usage` must be a boolean",
        ));
    }
    token_cap(object).map(|_| ())
}

/// The caller's thinking switch: `enable_thinking`, or vLLM's spelling of it in
/// `chat_template_kwargs`, the one template argument the proxy reads. A `null`
/// reads as absent. Refused: the two spellings disagreeing, and any other
/// template argument that says something, which no route honors.
pub(crate) fn thinking_enable(object: &Map<String, Value>) -> Result<Option<bool>, RequestRefusal> {
    const KWARGS: &str = "chat_template_kwargs";
    let mut kwarg = None;
    if let Some(Value::Object(kwargs)) = object.get(KWARGS) {
        for (key, value) in kwargs {
            match (key.as_str(), value) {
                ("enable_thinking", Value::Bool(on)) => kwarg = Some(*on),
                ("enable_thinking", Value::Null) => {}
                ("enable_thinking", _) => {
                    return Err(RequestRefusal::invalid(
                        format!("{KWARGS}.enable_thinking"),
                        "`chat_template_kwargs.enable_thinking` must be a boolean",
                    ));
                }
                (_, value) if says_nothing(value) => {}
                _ => {
                    return Err(RequestRefusal::unsupported(
                        if key.len() > MAX_QUOTED_NAME_BYTES {
                            KWARGS.to_string()
                        } else {
                            format!("{KWARGS}.{key}")
                        },
                        "this proxy reads only `enable_thinking` from `chat_template_kwargs`: \
                         omit the others",
                    ));
                }
            }
        }
    }
    let top = object.get("enable_thinking").and_then(Value::as_bool);
    match (top, kwarg) {
        (Some(a), Some(b)) if a != b => Err(RequestRefusal::invalid(
            "enable_thinking",
            "`enable_thinking` and `chat_template_kwargs.enable_thinking` disagree",
        )),
        _ => Ok(top.or(kwarg)),
    }
}

/// The caller's completion cap: `max_completion_tokens`, or the older
/// `max_tokens` when it sent only that. A `null` reads as absent, so an SDK
/// that writes `null` for "unset" in one spelling keeps the cap it set in the
/// other. A cap that is not a whole number of at least 1 is refused: read as
/// absent, it would be answered at the route's default, more output than
/// asked for, and billed.
pub(crate) fn token_cap(object: &Map<String, Value>) -> Result<Option<u32>, RequestRefusal> {
    let read = |name: &str| -> Result<Option<u32>, RequestRefusal> {
        match object.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => match value.as_u64() {
                Some(0) => Err(RequestRefusal::invalid(
                    name,
                    format!("`{name}` must be at least 1"),
                )),
                Some(n) => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
                None => Err(RequestRefusal::invalid(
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

/// The largest `top_k` `llama-server` takes as one: it reads a 32-bit signed
/// integer (and any value up to 0 as every token, as vLLM's -1 and 0 are).
pub(crate) const LOCAL_MAX_TOP_K: i64 = i32::MAX as i64;

/// A caller's sampling members, held to what a local model's `llama-server`
/// takes: the seed by [`local_seed`]; `top_k` and `min_p` by the shared type's
/// ranges, and `top_k` within the 32 bits llama.cpp reads (a larger one would
/// be truncated there, answered as another `top_k` than asked for).
pub(crate) fn local_sampling(
    seed: Option<&Value>,
    top_k: Option<&Value>,
    min_p: Option<&Value>,
) -> Result<(), RequestRefusal> {
    local_seed(seed)?;
    if let Some(value) = top_k.filter(|v| !v.is_null()) {
        let Some(read) = value.as_i64().and_then(contract::TopK::from_member) else {
            return Err(RequestRefusal::invalid("top_k", contract::TOP_K_SHAPE));
        };
        if i64::from(read.get()) > LOCAL_MAX_TOP_K {
            return Err(RequestRefusal::unsupported(
                "top_k",
                format!("a local model takes a top_k from -1 to {LOCAL_MAX_TOP_K}"),
            ));
        }
    }
    if let Some(value) = min_p.filter(|v| !v.is_null()) {
        let read = value.as_f64().map(|m| m as f32);
        if read.is_none() || protocol::check_sampling(None, None, read).is_err() {
            return Err(RequestRefusal::invalid(
                "min_p",
                SubsetError::MinP.to_string(),
            ));
        }
    }
    Ok(())
}

/// The largest seed `llama-server` takes as one: its seed is 32 bits, and
/// `u32::MAX` asks it for a random one.
pub(crate) const LOCAL_MAX_SEED: u64 = u32::MAX as u64 - 1;

/// A caller's `seed`, held to what a local model's `llama-server` takes as
/// one: an integer from 0 to [`LOCAL_MAX_SEED`]. A larger one would be
/// truncated to 32 bits there (or read as "random"), answered as another seed
/// than the caller asked for, so it is refused.
pub(crate) fn local_seed(seed: Option<&Value>) -> Result<(), RequestRefusal> {
    match seed {
        None | Some(Value::Null) => Ok(()),
        Some(value) if value.as_u64().is_some_and(|s| s <= LOCAL_MAX_SEED) => Ok(()),
        Some(_) => Err(RequestRefusal::unsupported(
            "seed",
            format!("a local model takes a seed from 0 to {LOCAL_MAX_SEED}"),
        )),
    }
}

/// `body`'s messages and tools, as the proxy built it for an Eidola route,
/// walked by the members the shared type names at each depth: an unknown one
/// is dropped, or refused under `mode`. Then the body is read by the shared
/// type and held to its subset, and to the size `limit` the route's reader
/// takes once `spends` (a payment) is added. Nothing is refused here that the
/// gateway or its node would take.
pub(crate) fn hold_to_contract(
    body: &mut Value,
    mode: UnknownMembers,
    limit: usize,
    spends: bool,
) -> Result<(), RequestRefusal> {
    let Some(object) = body.as_object_mut() else {
        return Err(RequestRefusal::invalid("", "the request must be an object"));
    };
    let rule = match mode {
        UnknownMembers::Drop => UnknownMember::Drop,
        UnknownMembers::Refuse => UnknownMember::Refuse,
    };
    for (list, prune) in [
        (
            "messages",
            contract::prune_message as fn(&mut Value, UnknownMember) -> _,
        ),
        ("tools", contract::prune_tool),
    ] {
        if let Some(Value::Array(items)) = object.get_mut(list) {
            for (i, item) in items.iter_mut().enumerate() {
                prune(item, rule)
                    .map_err(|at| RequestRefusal::unknown(format!("{list}[{i}]{at}")))?;
            }
        }
    }
    check_body(body, limit, spends)
}

/// The space a prefix-cache key and a declared cached prefix add, at their
/// largest.
fn keyed_allowance() -> (usize, usize) {
    let member = serde_json::json!({
        "cache_key": "A".repeat(43),
        protocol::CACHED_PREFIX_MEMBER: {"cached_tokens": u32::MAX, "new_tokens": u32::MAX},
    });
    let text = serde_json::to_vec(&member).expect("a JSON value serializes");
    let values = protocol::check_request_json(&text)
        .expect("the allowance is one small JSON text")
        .values;
    (text.len(), values)
}

/// `body` read by the shared type and held to its subset and to `limit`.
fn check_body(body: &Value, limit: usize, spends: bool) -> Result<(), RequestRefusal> {
    let bytes = serde_json::to_vec(body).expect("a JSON value serializes");
    let (spend_bytes, spend_values) = if spends {
        crate::eidola_spend_allowance()
    } else {
        (0, 0)
    };
    let (key_bytes, key_values) = keyed_allowance();
    if bytes
        .len()
        .saturating_add(spend_bytes)
        .saturating_add(key_bytes)
        > limit
    {
        return Err(RequestRefusal::too_large(format!(
            "the request is larger than this model's route accepts ({} MiB with its payment)",
            limit / (1024 * 1024)
        )));
    }
    let shape = protocol::check_request_json(&bytes)
        .map_err(|e| RequestRefusal::too_large(e.to_string()))?;
    let values = shape.values + spend_values + key_values;
    if values > protocol::MAX_REQUEST_JSON_VALUES {
        return Err(RequestRefusal::too_large(
            protocol::JsonShapeError::TooManyValues.to_string(),
        ));
    }
    let request: ChatCompletionRequest = serde_json::from_slice(&bytes)
        .map_err(|e| RequestRefusal::invalid(member_refused(body), quoted(e.to_string())))?;
    let subset = contract::check_subset(&request, values).map_err(|refusal| {
        let kind = match refusal.error {
            SubsetError::Temperature
            | SubsetError::TopP
            | SubsetError::MinP
            | SubsetError::ZeroMaxCompletionTokens
            | SubsetError::EmptyStop
            | SubsetError::EmptyMessages => RefusalKind::Invalid,
            SubsetError::ArgumentsTooDeep | SubsetError::ArgumentsTooManyValues => {
                RefusalKind::TooLarge
            }
            _ => RefusalKind::Unsupported,
        };
        RequestRefusal {
            param: refusal.param,
            kind,
            message: refusal.error.to_string(),
        }
    });
    subset.map(|_| ())
}

/// The longest reason a refusal quotes from the reader: its reasons quote
/// what they refused (`unknown variant `…``), which the request chose.
const MAX_QUOTED_REASON_BYTES: usize = 256;

fn quoted(mut reason: String) -> String {
    if reason.len() > MAX_QUOTED_REASON_BYTES {
        let mut end = MAX_QUOTED_REASON_BYTES;
        while !reason.is_char_boundary(end) {
            end -= 1;
        }
        reason.truncate(end);
        reason.push('…');
    }
    reason
}

/// The member the shared type refused `body` for: each member read alone by
/// its own type, and a list's elements one by one. The body's own reading is
/// what decides; this only names where.
fn member_refused(body: &Value) -> String {
    fn reads<T: serde::de::DeserializeOwned>(value: &Value) -> bool {
        T::deserialize(value).is_ok()
    }
    fn first_refused<T: serde::de::DeserializeOwned>(key: &str, value: &Value) -> String {
        match value.as_array() {
            Some(items) => items
                .iter()
                .position(|item| !reads::<T>(item))
                .map_or_else(|| key.to_string(), |i| format!("{key}[{i}]")),
            None => key.to_string(),
        }
    }
    let Some(object) = body.as_object() else {
        return String::new();
    };
    for (key, value) in object {
        let ok = match key.as_str() {
            "model" => reads::<String>(value),
            "messages" => {
                if !reads::<Vec<Message>>(value) {
                    return first_refused::<Message>(key, value);
                }
                true
            }
            "tools" => {
                if !reads::<Option<Vec<Tool>>>(value) {
                    return first_refused::<Tool>(key, value);
                }
                true
            }
            "max_completion_tokens" => reads::<Option<u32>>(value),
            "temperature" | "top_p" | "min_p" => reads::<Option<f32>>(value),
            "top_k" => reads::<Option<contract::TopK>>(value),
            "seed" => reads::<Option<contract::Seed>>(value),
            "stream" => reads::<bool>(value),
            "add_generation_prompt" => reads::<Option<bool>>(value),
            "stream_options" => reads::<Option<StreamOptions>>(value),
            "stop" => reads::<Option<StopSequence>>(value),
            "tool_choice" => reads::<Option<ToolChoice>>(value),
            "continue_final_message" => reads::<Option<contract::ContinueFinalMessage>>(value),
            "reasoning_effort" => reads::<Option<contract::ReasoningEffort>>(value),
            "enable_thinking" => reads::<Option<bool>>(value),
            _ => true,
        };
        if !ok {
            return key.clone();
        }
    }
    "messages".to_string()
}

#[cfg(test)]
mod tests;
