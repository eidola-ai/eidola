//! What the proxy will send, judged before anything is spent.
//!
//! A caller's body is read by the module for its API ([`super::responses`]),
//! which refuses what no route honors and notes what it left out. What is built
//! of it for an Eidola route is then held to the request type the gateway and
//! its nodes read ([`eidola_common::items`]), its subset, its model's prompt
//! format and the size its reader takes, so a request the gateway would refuse
//! after verifying its spend is refused here first, for free. A local route
//! holds the sampling members to what its `llama-server` takes
//! ([`local_sampling`]), and an external backend's own reader is the one that
//! judges what it is sent.

use serde::Deserialize;
use serde_json::Value;

use eidola_common::chat_request as contract;
use eidola_common::engine_protocol::{self as protocol, SubsetError, ToolChoice};
use eidola_common::items::{self, ItemsError};
use eidola_common::prompt_rules::{self, PromptFormat};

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
    pub(super) fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: RefusalKind::Unsupported,
            message: message.into(),
        }
    }

    pub(super) fn invalid(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            param: param.into(),
            kind: RefusalKind::Invalid,
            message: message.into(),
        }
    }

    fn too_large(message: impl Into<String>) -> Self {
        Self {
            param: "input".into(),
            kind: RefusalKind::TooLarge,
            message: message.into(),
        }
    }

    /// A member that is none of the API's. A name longer than
    /// [`MAX_QUOTED_NAME_BYTES`] is refused by the path of what holds it (the
    /// request's own being empty), so a refusal, and the Record row keeping
    /// it, never carries an arbitrarily long name from the request.
    pub(super) fn unknown(at: &str, name: &str) -> Self {
        Self::unsupported(
            match (at, name) {
                (at, name) if name.len() > MAX_QUOTED_NAME_BYTES => at.to_string(),
                ("", name) => name.to_string(),
                (at, name) => format!("{at}.{name}"),
            },
            "this proxy knows no such member, and this key refuses what it cannot honor: leave it \
             out",
        )
    }
}

/// The longest member name a refusal names.
const MAX_QUOTED_NAME_BYTES: usize = 64;

pub(super) fn null(v: &Value) -> bool {
    v.is_null()
}
pub(super) fn null_or_false(v: &Value) -> bool {
    v.is_null() || *v == Value::Bool(false)
}
pub(super) fn null_or_zero(v: &Value) -> bool {
    v.is_null() || v.as_f64() == Some(0.0)
}
pub(super) fn null_or_one(v: &Value) -> bool {
    v.is_null() || v.as_f64() == Some(1.0)
}
pub(super) fn says_nothing(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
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

/// `body` within the size `limit` the route's reader takes once its key, its
/// declared prefix and, where it `spends`, its payment are added; the JSON
/// values it then holds.
pub(super) fn check_size(
    body: &Value,
    limit: usize,
    spends: bool,
) -> Result<usize, RequestRefusal> {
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
    Ok(values)
}

/// A request for items, `body`, as the gateway and its node read it: by the
/// shared type, its subset, and the rules of `format`, the model's. `values` is
/// [`check_size`]'s.
pub(super) fn check_items(
    body: &Value,
    values: usize,
    format: Option<PromptFormat>,
) -> Result<(), RequestRefusal> {
    let request = items::Request::deserialize(body).map_err(|e| match member_refused(body) {
        // A choice the API has and no Eidola model is held to.
        "tool_choice" => {
            RequestRefusal::unsupported("tool_choice", "this model takes only \"auto\" or \"none\"")
        }
        param => RequestRefusal::invalid(param, quoted(e.to_string())),
    })?;
    let subset = items::check(&request, values).map_err(|refusal| {
        let kind = match refusal.error {
            ItemsError::EmptyInput
            | ItemsError::ZeroMaxOutputTokens
            | ItemsError::Subset(
                SubsetError::Temperature
                | SubsetError::TopP
                | SubsetError::MinP
                | SubsetError::EmptyStop,
            ) => RefusalKind::Invalid,
            ItemsError::Subset(
                SubsetError::ArgumentsTooDeep | SubsetError::ArgumentsTooManyValues,
            ) => RefusalKind::TooLarge,
            _ => RefusalKind::Unsupported,
        };
        RequestRefusal {
            param: refusal.param,
            kind,
            message: refusal.error.to_string(),
        }
    })?;
    let Some(format) = format else {
        return Ok(());
    };
    let tools = request
        .tools
        .as_deref()
        .filter(|_| subset.tool_choice != ToolChoice::None);
    items::check_prompt(format, &request.input, tools, subset.continuation)?;
    prompt_rules::thinking(
        format,
        prompt_rules::Thinking {
            enable_thinking: None,
            reasoning_effort: request.reasoning_effort,
            continuation: subset.continuation,
        },
    )?;
    Ok(())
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

/// The member the shared type refused `body` for, each read alone by its own
/// type. The body's own reading is what decides; this only names where. Its
/// items and tools were built as what they are.
fn member_refused(body: &Value) -> &'static str {
    fn reads<T: serde::de::DeserializeOwned>(value: &Value) -> bool {
        T::deserialize(value).is_ok()
    }
    type Reads = fn(&Value) -> bool;
    const MEMBERS: &[(&str, Reads)] = &[
        ("temperature", reads::<f32>),
        ("top_p", reads::<f32>),
        ("top_k", reads::<contract::TopK>),
        ("min_p", reads::<f32>),
        ("seed", reads::<contract::Seed>),
        ("stop", reads::<contract::StopSequence>),
        ("tool_choice", reads::<ToolChoice>),
        ("reasoning_effort", reads::<contract::ReasoningEffort>),
    ];
    MEMBERS
        .iter()
        .find(|(name, reads)| body.get(name).is_some_and(|value| !reads(value)))
        .map_or("input", |(name, _)| name)
}

#[cfg(test)]
mod tests;
