//! The outer chat-completion request: one strict type, read by the gateway
//! and by the inference node, and built and checked by the client.
//!
//! [`ChatCompletionRequest`] is what the gateway deserializes from a client
//! and what a node deserializes from the gateway. Every object in it denies
//! unknown members, at every depth: the request, its messages, their content
//! parts, the tools and their functions, the replayed tool calls, and a named
//! `tool_choice`. A member no level names is refused, never ignored, so a
//! request is answered as sent or not at all. The client holds what it builds
//! to the same type before it pays ([`members`] names each level's members for
//! its own walk), so there is no second description of the shape anywhere to
//! drift from this one.
//!
//! What the type cannot say is a rule over a parsed request:
//! [`check_subset`] holds a parsed request to the part of the type a node
//! serves (text only, `tool_choice` `auto` or `none`, a node's stop and
//! sampling bounds, a continuation of a final message that can be
//! continued). The gateway, the node and the client call it alike, and the
//! gateway before it verifies any spend.
//!
//! # Tools and tool calls keep their JSON
//!
//! A tool definition and a replayed tool call are checked against their
//! strict shapes ([`FunctionTool`], [`FunctionToolCall`]) and then kept as the
//! JSON they arrived as ([`Tool`], [`ToolCall`]). The pricing contract
//! ([`crate::prompt_charge`]) measures each as its compact serialization, and a
//! client measures the `Value` it sends: a typed copy would drop an explicit
//! `null` member and serialize shorter than what was priced. A tool's
//! `parameters` is a JSON Schema, opaque here, and a call's `arguments` take
//! the forms each prompt format reads ([`crate::prompt_rules`]).
//!
//! # Secrets
//!
//! `cache_key` and `credentials` deserialize into types that print redacted,
//! refuse to serialize, and scrub their text when dropped: no re-serialization
//! of a request (the pricing walk's, say) can carry either anywhere. `seed` is
//! no secret, but it is request content, and is held the same way ([`Seed`]),
//! short of the scrub.
//!
//! # Content and stop sequences are read once
//!
//! `content` and `stop` take more than one JSON shape. A derived untagged enum
//! buffers its whole value, every string with it, before choosing a variant;
//! for a long text that is two copies beside `serde_json`'s own, where a node's
//! preparation slot (`engine_deployment::read_slot_bytes`) counts one. Their
//! deserializers ([`shapes`]) read each value once, straight from the
//! deserializer.

use serde::de::{self, Deserializer, IgnoredAny};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

pub use crate::prompt_rules::ReasoningEffort;

use crate::engine_protocol::{
    self as protocol, CACHE_KEY_BYTES, CachedPrefix, ContinueField, FinalContent, FinalMessage,
    SubsetError,
};

mod shapes;

/// A chat completion request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    /// The model: `tag`, `tag@sha256:<hex>` or `sha256:<hex>`.
    pub model: String,

    /// The conversation.
    pub messages: Vec<Message>,

    /// The most tokens to generate.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,

    /// Sampling temperature: finite and at least 0.
    #[serde(default)]
    pub temperature: Option<f32>,

    /// Nucleus sampling: greater than 0 and at most 1.
    #[serde(default)]
    pub top_p: Option<f32>,

    /// Top-k sampling (vLLM's and SGLang's member): an integer from -1 to
    /// 2^32 − 1, sampling among the `top_k` most likely tokens. 0 and -1
    /// consider every token. Without one (or `null`), the model's default
    /// applies, as vLLM applies a model's generation config: some models'
    /// is a top-k, so an explicit 0 differs from leaving it out. See [`TopK`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<i64>, minimum = -1, maximum = 4294967295_u64)
    )]
    pub top_k: Option<TopK>,

    /// Min-p sampling (vLLM's and SGLang's member): from 0 to 1, keeping only
    /// tokens at least `min_p` times as likely as the most likely one. 0, or
    /// none given, keeps every token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// The sampler's seed: an integer from 0 to 2^63 − 1. Without one, each
    /// request draws a fresh random seed. The same request with the same seed,
    /// to the same pinned model on the same executor, is answered with the
    /// same tokens, however busy the engine is; executors of one model agree
    /// only within their numeric tolerance. A continuation sent with the same
    /// seed draws where the uninterrupted answer would have. At temperature 0
    /// the seed changes nothing. See [`Seed`].
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<u64>, minimum = 0, maximum = 9223372036854775807_u64)
    )]
    pub seed: Option<Seed>,

    /// Whether to stream the answer. The gateway serves chat only as a
    /// stream, and refuses a request without `"stream": true` before
    /// anything is spent.
    #[serde(default)]
    pub stream: bool,

    /// Streaming options. The gateway asks its engine for usage whatever a
    /// client sends here, and the final usage chunk reaches the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Up to four sequences that end the answer.
    #[serde(default)]
    pub stop: Option<StopSequence>,

    /// Function tools the model may call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,

    /// How the model chooses among `tools`: `"auto"` (also the meaning of
    /// none given) or `"none"`, which withholds them from the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Whether the prompt ends with the header of a new assistant turn. Omit
    /// it, or send `false` with `continue_final_message` (vLLM's convention:
    /// its default is `true`, and it refuses the two together).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub add_generation_prompt: Option<bool>,

    /// Continue the final assistant message instead of answering it: `true`
    /// (or `"content"`) continues its `content`, `"reasoning_content"` its
    /// reasoning ([`protocol::check_continuation`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continue_final_message: Option<ContinueFinalMessage>,

    /// The client's prefix-cache key: 32 bytes, base64url without padding
    /// ([`protocol`]). The engine scopes prefix-cache reuse to requests
    /// carrying the same key; without one, nothing a request computes is
    /// reused by any other. Secret, and never serialized.
    // `skip_serializing_if` with a predicate that always skips, rather than
    // `skip_serializing`, so the OpenAPI schema (which drops a
    // `skip_serializing` field) still documents the member clients may send.
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<String>, min_length = 43, max_length = 43, pattern = "^[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]$")
    )]
    pub cache_key: Option<CacheKey>,

    /// The anonymous credits paying for this request: one element per spend
    /// (one, or two: a drain and a fill), each an ACT Token and its refund
    /// recovery key ([`crate::spend_credentials`]), in the order the charge is
    /// consumed from them. The gateway requires it; it never reaches a node.
    /// Secret, and never serialized.
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Vec<SpendCredential>, min_items = 1, max_items = 2)
    )]
    pub credentials: Option<Credentials>,

    /// The prompt's declared cached prefix ([`CachedPrefix`]): its first
    /// `cached_tokens` tokens are in the engine's prefix cache under this
    /// request's `cache_key`, and it has at most `new_tokens` after them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<CachedPrefixSchema>))]
    pub cached_prefix: Option<CachedPrefixMember>,

    /// How much the model reasons before it answers: OpenAI's levels, each
    /// rendered at the model's own nearest level at or above it, and `none`
    /// with no reasoning ([`crate::prompt_rules::thinking`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// Whether the model reasons before it answers, at its default level
    /// when `true` (vLLM's and SGLang's switch). Refused beside a
    /// `reasoning_effort` that says otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
}

impl ChatCompletionRequest {
    /// The credentials as presented: none when the member is absent.
    pub fn credentials(&self) -> &[crate::spend_credentials::CredentialWire] {
        self.credentials.as_ref().map_or(&[], |c| &c.0)
    }
}

/// The `skip_serializing_if` predicate of a member that is never serialized.
pub(crate) fn never_serialized<T>(_: &T) -> bool {
    true
}

/// Streaming options.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    /// Include token usage in the final chunk.
    #[serde(default)]
    pub include_usage: bool,
}

/// `stop`: one sequence, or a list of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum StopSequence {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequence {
    /// The sequences, one or many.
    pub fn as_slice(&self) -> &[String] {
        match self {
            StopSequence::Single(s) => std::slice::from_ref(s),
            StopSequence::Multiple(v) => v,
        }
    }

    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopSequence::Single(s) => vec![s],
            StopSequence::Multiple(v) => v,
        }
    }
}

/// A message in the conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct Message {
    /// The author's role.
    pub role: Role,

    /// The message's content. Nullable: an assistant message that only
    /// called tools carries `"content": null`. Always serialized (several
    /// chat templates require the key, and clients send the `null`).
    #[serde(default)]
    pub content: Option<MessageContent>,

    /// A name for the participant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// The tool calls an assistant made, replayed as they were received.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,

    /// The id of the tool call this message answers (`role: "tool"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,

    /// An assistant message's reasoning, rendered before its content: what a
    /// continuation of a message that stopped mid-reasoning carries, and
    /// charged as prompt text ([`crate::prompt_charge`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl Message {
    /// This message as the continuation rule reads a final message.
    pub fn as_final(&self) -> FinalMessage<'_> {
        FinalMessage {
            is_assistant: self.role == Role::Assistant,
            content: match &self.content {
                None => FinalContent::Absent,
                Some(MessageContent::Text(text)) => FinalContent::Text(text),
                Some(MessageContent::Parts(_)) => FinalContent::Parts,
            },
            has_tool_calls: self.tool_calls.as_ref().is_some_and(|c| !c.is_empty()),
            reasoning_content: self.reasoning_content.as_deref(),
        }
    }

    /// UTF-8 byte length of the message's text content: 0 when it is absent
    /// or `null`.
    pub fn content_byte_len(&self) -> usize {
        self.content.as_ref().map_or(0, MessageContent::byte_len)
    }
}

/// A message author's role. A role outside these four (`developer`
/// included) is refused: the formats place a system message differently, so
/// no renaming of one means the same thing on every model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool call, keyed by `tool_call_id`.
    Tool,
}

/// A message's content: a string, or a list of parts.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Total byte length of the text.
    pub fn byte_len(&self) -> usize {
        match self {
            MessageContent::Text(s) => s.len(),
            MessageContent::Parts(parts) => parts
                .iter()
                .map(|p| match p {
                    ContentPart::Text { text } => text.len(),
                    ContentPart::ImageUrl { .. } => 0,
                })
                .sum(),
        }
    }
}

/// A content part, tagged by its `type`, with exactly its variant's members.
/// A node serves text only, so an image part is refused by
/// [`check_subset`] with that reason rather than as a shape.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

/// The members of a text part.
pub const TEXT_PART_MEMBERS: &[&str] = &["type", "text"];

/// The members of an image part.
pub const IMAGE_PART_MEMBERS: &[&str] = &["type", "image_url"];

/// The members of an image part's `image_url`.
pub const IMAGE_URL_MEMBERS: &[&str] = &["url", "detail"];

/// An image URL.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// The one kind of tool and tool call: `"function"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum FunctionKind {
    Function,
}

/// A tool definition's strict shape: what a [`Tool`] must be.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct FunctionTool {
    #[serde(rename = "type")]
    pub kind: FunctionKind,
    pub function: FunctionDefinition,
    /// The tool's namespace, as DeepSeek's prompt format reads it: a string,
    /// or an object with a `name` and a `description`
    /// ([`crate::prompt_rules`] holds it to that).
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<serde_json::Value>))]
    pub namespace: Option<IgnoredAny>,
}

/// A function tool's function.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// The JSON Schema of the function's arguments, shown to the model as
    /// given.
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<Object>))]
    pub parameters: Option<IgnoredAny>,
    /// Structured outputs: only `false` (or none) is served, since a node
    /// has no constrained decoding ([`check_subset`]).
    #[serde(default)]
    pub strict: Option<bool>,
}

/// A replayed tool call's strict shape: what a [`ToolCall`] must be.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct FunctionToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default)]
    pub kind: Option<FunctionKind>,
    pub function: FunctionCall,
    /// The call's namespace, as DeepSeek's prompt format reads it.
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<serde_json::Value>))]
    pub namespace: Option<IgnoredAny>,
}

/// A replayed tool call's function.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct FunctionCall {
    pub name: String,
    /// The arguments, as the model wrote them: usually a string encoding an
    /// object. Which forms a model reads is its format's
    /// ([`crate::prompt_rules`]).
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<serde_json::Value>))]
    pub arguments: Option<IgnoredAny>,
}

/// A `tool_choice` naming one function: refused by [`check_subset`] (a node
/// has no constrained decoding), but a shape the type names.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct NamedToolChoice {
    #[serde(rename = "type")]
    pub kind: FunctionKind,
    pub function: NamedFunction,
}

/// The function a [`NamedToolChoice`] names.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct NamedFunction {
    pub name: String,
}

/// A JSON value held to a strict shape `S`, kept as it arrived.
macro_rules! shaped_value {
    ($(#[$doc:meta])* $name:ident, $shape:ty, $schema:ty) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Serialize)]
        #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
        #[cfg_attr(feature = "openapi", schema(value_type = $schema))]
        #[serde(transparent)]
        pub struct $name(pub Value);

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let value = Value::deserialize(d)?;
                <$shape>::deserialize(&value).map_err(de::Error::custom)?;
                Ok($name(value))
            }
        }

        impl $name {
            /// The strict shape of `value`, or why it is not one.
            pub fn check(value: &Value) -> Result<(), serde_json::Error> {
                <$shape>::deserialize(value).map(|_| ())
            }
        }
    };
}

shaped_value!(
    /// A tool definition: a [`FunctionTool`], kept as the JSON it arrived as.
    Tool,
    FunctionTool,
    FunctionTool
);

shaped_value!(
    /// A replayed tool call: a [`FunctionToolCall`], kept as the JSON it
    /// arrived as.
    ToolCall,
    FunctionToolCall,
    FunctionToolCall
);

/// `tool_choice`: a string, or a [`NamedToolChoice`], kept as the JSON it
/// arrived as. Which values a node serves is [`check_subset`]'s.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(value_type = Object))]
#[serde(transparent)]
pub struct ToolChoice(pub Value);

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(d)?;
        ToolChoice::check(&value).map_err(de::Error::custom)?;
        Ok(ToolChoice(value))
    }
}

impl ToolChoice {
    /// A string, or a [`NamedToolChoice`].
    pub fn check(value: &Value) -> Result<(), serde_json::Error> {
        if value.is_string() {
            return Ok(());
        }
        NamedToolChoice::deserialize(value).map(|_| ())
    }
}

/// What `continue_final_message` may carry: a flag, or the name of the final
/// message's field to continue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum ContinueFinalMessage {
    Flag(bool),
    Field(String),
}

impl ContinueFinalMessage {
    /// The member as the shared continuation rule reads it.
    pub fn to_value(&self) -> Value {
        match self {
            ContinueFinalMessage::Flag(b) => Value::Bool(*b),
            ContinueFinalMessage::Field(s) => Value::String(s.clone()),
        }
    }
}

/// A client's decoded prefix-cache key.
///
/// Deserialized from its wire text, which must satisfy
/// [`protocol::is_cache_key_text`]; the text is scrubbed once decoded, and a
/// refusal names the rule, never the value. Copies out of reach here: the
/// request body's bytes in the HTTP stack's buffers, and `serde_json`'s
/// scratch buffer when the JSON string uses escapes.
#[derive(Clone)]
pub struct CacheKey(Box<zeroize::Zeroizing<[u8; CACHE_KEY_BYTES]>>);

/// The refusal of a `cache_key` that is not one: fixed, quoting nothing.
pub const CACHE_KEY_SHAPE: &str = "cache_key must be 32 bytes, base64url without padding";

impl CacheKey {
    /// The key's bytes.
    pub fn as_bytes(&self) -> &[u8; CACHE_KEY_BYTES] {
        &self.0
    }

    /// A key from its bytes.
    pub fn from_bytes(bytes: [u8; CACHE_KEY_BYTES]) -> Self {
        Self(Box::new(zeroize::Zeroizing::new(bytes)))
    }
}

impl std::fmt::Debug for CacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CacheKey(<redacted>)")
    }
}

/// Refuses, always: a request's `cache_key` is skipped when the request
/// serializes, and this impl exists only because that skip is spelled as a
/// predicate. Nothing may serialize a key by accident.
impl Serialize for CacheKey {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("a cache key is never serialized"))
    }
}

impl<'de> Deserialize<'de> for CacheKey {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use base64::Engine as _;

        let text = zeroize::Zeroizing::new(String::deserialize(d)?);
        if !protocol::is_cache_key_text(&text) {
            return Err(de::Error::custom(CACHE_KEY_SHAPE));
        }
        let mut key = Box::new(zeroize::Zeroizing::new([0u8; CACHE_KEY_BYTES]));
        // The decoder wants room for its length estimate; the slack is
        // scrubbed with the buffer.
        let mut buf = zeroize::Zeroizing::new([0u8; CACHE_KEY_BYTES + 3]);
        let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode_slice(text.as_bytes(), &mut buf[..]);
        if decoded != Ok(CACHE_KEY_BYTES) {
            return Err(de::Error::custom(CACHE_KEY_SHAPE));
        }
        key.copy_from_slice(&buf[..CACHE_KEY_BYTES]);
        Ok(Self(key))
    }
}

/// A request's `seed`: an integer from 0 to [`MAX_SEED`].
///
/// The engine's sampler draws each token from a counter-based generator keyed
/// on this seed and the token's position in the sequence, so the seed decides
/// a sampled answer's random draws and nothing else. For one model pin served
/// by one executor, the same request with the same seed is answered with the
/// same tokens, whatever else the engine is serving, however the work is
/// scheduled, chunked, drafted or preempted, and whether or not a prefix was
/// cached. Executors of one model (CPU and GPU, or two GPU profiles) agree
/// only within their documented numeric tolerance, so the promise does not
/// span them. A continuation of a length-cut answer, sent with the same seed,
/// draws its tokens at the positions the uninterrupted answer would have; it
/// reproduces that answer's remainder when its prompt tokenizes to the first
/// prompt followed by the tokens generated so far. At temperature 0 the
/// answer is greedy and the seed changes nothing.
///
/// The value is request content, like the prompt, and lives only as long as
/// its request. It prints redacted, is never serialized (the gateway writes
/// it into the node's body itself), and a refusal names the rule, never the
/// value. Negative seeds are refused rather than mapped: one convention reads
/// `-1` as "random", and a request answered under another reading than the
/// caller's would be answered as if it had asked for something else.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Seed(u64);

/// The largest seed: every value up to it is a seed OpenAI's API takes (a
/// 64-bit signed integer) and a distinct engine seed.
pub const MAX_SEED: u64 = i64::MAX as u64;

/// The refusal of a `seed` that is not one: fixed, quoting nothing.
pub const SEED_SHAPE: &str = "seed must be an integer from 0 to 9223372036854775807";

impl Seed {
    /// A seed, if `value` is at most [`MAX_SEED`].
    pub fn new(value: u64) -> Option<Self> {
        (value <= MAX_SEED).then_some(Self(value))
    }

    /// The engine seed.
    pub fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Debug for Seed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Seed(<redacted>)")
    }
}

/// Refuses, always, as [`CacheKey`]'s does.
impl Serialize for Seed {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom("a seed is never serialized"))
    }
}

impl<'de> Deserialize<'de> for Seed {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // Every visit refuses with the fixed message: serde's own would quote
        // the value (`invalid value: integer `-5``).
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = Seed;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(SEED_SHAPE)
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Seed, E> {
                Seed::new(v).ok_or_else(|| E::custom(SEED_SHAPE))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Seed, E> {
                u64::try_from(v)
                    .ok()
                    .and_then(Seed::new)
                    .ok_or_else(|| E::custom(SEED_SHAPE))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Seed, E> {
                Err(E::custom(SEED_SHAPE))
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Seed, E> {
                Err(E::custom(SEED_SHAPE))
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Seed, E> {
                Err(E::custom(SEED_SHAPE))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, _: A) -> Result<Seed, A::Error> {
                Err(de::Error::custom(SEED_SHAPE))
            }
            fn visit_map<A: de::MapAccess<'de>>(self, _: A) -> Result<Seed, A::Error> {
                Err(de::Error::custom(SEED_SHAPE))
            }
        }
        d.deserialize_any(Visitor)
    }
}

/// A request's `top_k`: the number of most likely tokens sampled among, 0 for
/// every token.
///
/// It reads vLLM's and SGLang's member: an integer from -1 to [`MAX_TOP_K`],
/// where both 0 and -1 consider every token (llama.cpp reads any value up to 0
/// so too). A `top_k` at or above the vocabulary's size also keeps every token.
/// Anything else (a fraction, a larger or more negative integer, another type)
/// is refused with a fixed message ([`TOP_K_SHAPE`]). It serializes as the
/// number the engine samples with, so `-1` is written as 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopK(u32);

/// The largest `top_k`: the engine sampler's own bound.
pub const MAX_TOP_K: u32 = u32::MAX;

/// The refusal of a `top_k` that is not one: fixed, quoting nothing.
pub const TOP_K_SHAPE: &str =
    "top_k must be an integer from -1 to 4294967295 (0 and -1 consider every token)";

impl TopK {
    /// Every token.
    pub const ALL: TopK = TopK(0);

    /// The `top_k` a request member reads as, if it is one.
    pub fn from_member(value: i64) -> Option<Self> {
        match value {
            -1 => Some(Self::ALL),
            v => u32::try_from(v).ok().map(Self),
        }
    }

    /// The engine's `top_k`: 0 for every token.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl Serialize for TopK {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u32(self.0)
    }
}

impl<'de> Deserialize<'de> for TopK {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = TopK;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(TOP_K_SHAPE)
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<TopK, E> {
                i64::try_from(v)
                    .ok()
                    .and_then(TopK::from_member)
                    .ok_or_else(|| E::custom(TOP_K_SHAPE))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<TopK, E> {
                TopK::from_member(v).ok_or_else(|| E::custom(TOP_K_SHAPE))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<TopK, E> {
                Err(E::custom(TOP_K_SHAPE))
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<TopK, E> {
                Err(E::custom(TOP_K_SHAPE))
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<TopK, E> {
                Err(E::custom(TOP_K_SHAPE))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, _: A) -> Result<TopK, A::Error> {
                Err(de::Error::custom(TOP_K_SHAPE))
            }
            fn visit_map<A: de::MapAccess<'de>>(self, _: A) -> Result<TopK, A::Error> {
                Err(de::Error::custom(TOP_K_SHAPE))
            }
        }
        d.deserialize_any(Visitor)
    }
}

/// A request's `credentials` member, as it arrived: each element held to its
/// strict shape ([`crate::spend_credentials::CredentialWire`]), its values
/// decoded only by [`crate::spend_credentials::decode_credentials`].
#[derive(Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct Credentials(pub Vec<crate::spend_credentials::CredentialWire>);

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Credentials(<{} redacted>)", self.0.len())
    }
}

/// Refuses, always, as [`CacheKey`]'s does.
impl Serialize for Credentials {
    fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom(
            "credentials are never serialized",
        ))
    }
}

/// One element of a request's `credentials` member, as documented.
#[cfg(feature = "openapi")]
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
pub struct SpendCredential {
    /// One ACT Token (`token_type`, `challenge_digest`, `issuer_key_id`, the
    /// encoded spend proof) as base64url with padding: the one spelling, so a
    /// value that does not re-encode to itself is refused.
    #[schema(pattern = "^[A-Za-z0-9_-]*={0,2}$")]
    pub token: String,
    /// The spend's refund recovery key: exactly 64 lowercase hex digits. The
    /// stored copy of the spend's refund is sealed under it, and recovery
    /// must present it again.
    #[schema(min_length = 64, max_length = 64, pattern = "^[0-9a-f]{64}$")]
    pub refund_key: String,
}

/// A request's declared cached prefix, as documented: exactly these two
/// members.
#[cfg(feature = "openapi")]
#[derive(utoipa::ToSchema)]
#[schema(as = CachedPrefix)]
#[allow(dead_code)]
pub struct CachedPrefixSchema {
    /// Leading prompt tokens held in the prefix cache under the request's
    /// `cache_key`. At least 1.
    #[schema(minimum = 1)]
    pub cached_tokens: u32,
    /// The most prompt tokens the request may have after them.
    pub new_tokens: u32,
}

/// A request's `cached_prefix` member, read by the shared rule
/// ([`CachedPrefix::from_value`]): an object of exactly `cached_tokens` and
/// `new_tokens`, each an integer that fits `u32`. Anything else is refused at
/// deserialization with a fixed message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedPrefixMember(pub CachedPrefix);

/// The refusal of a `cached_prefix` that is not one: fixed, quoting nothing.
pub const CACHED_PREFIX_SHAPE: &str =
    "cached_prefix must be {\"cached_tokens\": <u32>, \"new_tokens\": <u32>} and nothing else";

impl Serialize for CachedPrefixMember {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.to_value().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CachedPrefixMember {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(d)?;
        CachedPrefix::from_value(&value)
            .map(Self)
            .ok_or_else(|| de::Error::custom(CACHED_PREFIX_SHAPE))
    }
}

/// The members a strictly derived type `T` takes, read from its derived
/// deserializer: the one list a client's walk over a request reads, so it can
/// never name a member the type refuses, nor miss one it takes.
///
/// Panics for a type whose deserializer is not a derived struct's.
pub fn members<T: for<'de> Deserialize<'de>>() -> &'static [&'static str] {
    let mut fields = None;
    let _ = T::deserialize(shapes::Introspect(&mut fields));
    fields.expect("a derived struct names its members")
}

/// What [`prune_message`] and [`prune_tool`] do with a member the type does
/// not name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownMember {
    /// Dropped.
    Drop,
    /// Named: the walk stops at the first one whose value says something.
    Refuse,
}

/// The hint another provider's prompt caching reads on a message or a content
/// part. It changes nothing a node answers, so a walk drops it under any rule.
pub const CACHE_HINT: &str = "cache_control";

/// `message`'s members the type does not name, at every depth it reads (its
/// text parts, its tool calls and their functions), dropped. Under
/// [`UnknownMember::Refuse`], the first one whose value says something (not
/// `null`, `[]` or `{}`, and not [`CACHE_HINT`]) is answered instead, as its
/// path under the message (`.tool_calls[0].index`). A member of the wrong
/// type is left for the type to refuse.
pub fn prune_message(message: &mut Value, unknown: UnknownMember) -> Result<(), String> {
    prune(message, members::<Message>(), "", unknown)?;
    if let Some(Value::Array(parts)) = message.get_mut("content") {
        for (j, part) in parts.iter_mut().enumerate() {
            // An image part is the subset's to refuse, by name.
            if part.get("type").and_then(Value::as_str) == Some("text") {
                prune(part, TEXT_PART_MEMBERS, &format!(".content[{j}]"), unknown)?;
            }
        }
    }
    if let Some(Value::Array(calls)) = message.get_mut("tool_calls") {
        for (c, call) in calls.iter_mut().enumerate() {
            let at = format!(".tool_calls[{c}]");
            prune(call, members::<FunctionToolCall>(), &at, unknown)?;
            if let Some(function) = call.get_mut("function") {
                prune(
                    function,
                    members::<FunctionCall>(),
                    &format!("{at}.function"),
                    unknown,
                )?;
            }
        }
    }
    Ok(())
}

/// [`prune_message`]'s walk, over a tool and its function.
pub fn prune_tool(tool: &mut Value, unknown: UnknownMember) -> Result<(), String> {
    prune(tool, members::<FunctionTool>(), "", unknown)?;
    if let Some(function) = tool.get_mut("function") {
        prune(
            function,
            members::<FunctionDefinition>(),
            ".function",
            unknown,
        )?;
    }
    Ok(())
}

fn prune(
    value: &mut Value,
    known: &[&str],
    at: &str,
    unknown: UnknownMember,
) -> Result<(), String> {
    let Some(object) = value.as_object_mut() else {
        return Ok(());
    };
    let says_something = |v: &Value| match v {
        Value::Null => false,
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        _ => true,
    };
    if unknown == UnknownMember::Refuse
        && let Some((key, _)) = object.iter().find(|(key, value)| {
            !known.contains(&key.as_str()) && key.as_str() != CACHE_HINT && says_something(value)
        })
    {
        return Err(format!("{at}.{key}"));
    }
    object.retain(|key, _| known.contains(&key.as_str()));
    Ok(())
}

/// Why [`check_subset`] refuses a request: the member refused, by its path in
/// the request (`messages[2].content[0]`), and the node's fixed reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubsetRefusal {
    pub param: String,
    pub error: SubsetError,
}

impl core::fmt::Display for SubsetRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for SubsetRefusal {}

/// What [`check_subset`] read of an accepted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subset {
    pub tool_choice: protocol::ToolChoice,
    /// The final message's field the prompt continues, or `None` for a new
    /// assistant turn.
    pub continuation: Option<ContinueField>,
}

/// The node's accepted subset of the type: the rules over a parsed request,
/// which the gateway applies before it verifies any spend, the node again on
/// arrival, and a client before it pays. `values` is the request's JSON value
/// count ([`protocol::check_request_json`]), which the values its tool calls'
/// string arguments encode must fit beside.
pub fn check_subset(
    request: &ChatCompletionRequest,
    values: usize,
) -> Result<Subset, SubsetRefusal> {
    let refuse = |param: &str, error| SubsetRefusal {
        param: param.to_string(),
        error,
    };
    if request.messages.is_empty() {
        return Err(refuse("messages", SubsetError::EmptyMessages));
    }
    for (i, message) in request.messages.iter().enumerate() {
        if let Some(MessageContent::Parts(parts)) = &message.content
            && let Some(j) = parts
                .iter()
                .position(|p| matches!(p, ContentPart::ImageUrl { .. }))
        {
            return Err(refuse(
                &format!("messages[{i}].content[{j}]"),
                SubsetError::ImageContent,
            ));
        }
    }
    protocol::check_max_completion_tokens(request.max_completion_tokens)
        .map_err(|e| refuse("max_completion_tokens", e))?;
    if let Some(stop) = &request.stop {
        protocol::check_stop(stop.as_slice()).map_err(|e| refuse("stop", e))?;
    }
    protocol::check_sampling(request.temperature, request.top_p, request.min_p).map_err(|e| {
        let param = match e {
            SubsetError::TopP => "top_p",
            SubsetError::MinP => "min_p",
            _ => "temperature",
        };
        refuse(param, e)
    })?;
    for (i, tool) in request.tools.iter().flatten().enumerate() {
        if tool.0["function"]["strict"] == Value::Bool(true) {
            return Err(refuse(
                &format!("tools[{i}].function.strict"),
                SubsetError::StrictTool,
            ));
        }
    }
    let tool_choice = protocol::check_tool_choice(request.tool_choice.as_ref().map(|c| &c.0))
        .map_err(|e| refuse("tool_choice", e))?;
    let continuation = protocol::check_continuation(
        request
            .continue_final_message
            .as_ref()
            .map(ContinueFinalMessage::to_value)
            .as_ref(),
        request.add_generation_prompt,
        request.messages.last().map(Message::as_final),
    )
    .map_err(|e| {
        let param = match e {
            SubsetError::GenerationPromptMismatch => "add_generation_prompt",
            _ => "continue_final_message",
        };
        refuse(param, e)
    })?;
    protocol::check_cached_prefix(
        request.cached_prefix.map(|p| p.0),
        request.cache_key.is_some(),
    )
    .map_err(|e| refuse("cached_prefix", e))?;
    protocol::check_tool_call_arguments(
        values,
        request
            .messages
            .iter()
            .flat_map(|m| m.tool_calls.iter().flatten())
            .map(|c| &c.0),
    )
    .map_err(|e| refuse("messages", e))?;
    Ok(Subset {
        tool_choice,
        continuation,
    })
}

#[cfg(test)]
mod tests;
