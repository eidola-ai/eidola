//! A request as an ordered list of items, and the events that answer it: one
//! type for client, gateway and node.
//!
//! A conversation is a flat list of [`Item`]s: messages, reasoning, function
//! calls and their outputs, in the order they came. An answer is a run of the
//! same items ([`events`]), which a client appends to its list as it got them,
//! so nothing about an answer's order or its boundaries is lost by sending it
//! back. A last item marked [`Incomplete`] is continued rather than answered,
//! and so is one of raw text ([`Item::Unfinished`]), which is what a length left
//! of a segment that is no item yet.
//!
//! Every object denies a member it does not name, at every depth, so a request
//! is answered as sent or not at all. [`check`] is the rest of what a node
//! serves and the type cannot say, and [`check_prompt`] whether its model's
//! prompt format renders the conversation; the client, the gateway and the node
//! all call both, the gateway before it verifies any spend.
//!
//! # Texts are read once
//!
//! A derived tagged or untagged enum copies its whole value into a buffer
//! before it chooses a variant, where a node's preparation slot
//! (`engine_deployment::read_slot_bytes`) counts one copy of the text. [`Item`]
//! and [`Content`] are read by hand instead, each text once, straight from the
//! deserializer and whatever the order of an item's members.
//!
//! # Prices
//!
//! [`prompt_tokens`] is the pricing contract ([`crate`]) over items: each is
//! counted by its text's bytes, or by its token lengths where it has more of
//! those ([`TokenLengths`]), so a node that takes an answer's own tokens never
//! computes more than was priced.

use std::fmt;

use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine_protocol::{self as protocol, CachedPrefix, ContinueField, SubsetError};
use crate::prompt_rules::{Follows, ReasoningEffort};

pub use crate::engine_protocol::ToolChoice;

mod chat;
pub mod events;
mod members;
mod token_lengths;

pub use chat::{ChatMessage, ChatRole, FunctionCall, chat_messages, check_prompt};
use members::never_serialized;
pub use members::{
    CACHE_KEY_SHAPE, CACHED_PREFIX_SHAPE, CacheKey, CachedPrefixMember, Credentials, FunctionKind,
    MAX_SEED, MAX_TOP_K, SEED_SHAPE, Seed, StopSequence, TOP_K_SHAPE, TopK,
};
#[cfg(feature = "openapi")]
pub use members::{CachedPrefixSchema, SpendCredential};
pub use token_lengths::{TOKEN_LENGTHS_SHAPE, TokenLengths};

/// The path a [`Request`] is posted to, at a gateway and at a node.
pub const ROUTE: &str = "/v1/responses";

/// A request for an answer to, or a continuation of, a list of items. Every
/// answer is streamed ([`events`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ResponseRequest))]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// The model: `tag`, `tag@sha256:<hex>` or `sha256:<hex>`.
    pub model: String,

    /// The conversation. If its last item is `incomplete` or `unfinished`, the
    /// answer continues it.
    pub input: Vec<Item>,

    /// Function tools the model may call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,

    /// `"auto"` (also the meaning of none given), or `"none"`, which
    /// withholds `tools` from the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// The most tokens to generate: at least 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,

    /// Sampling temperature: finite and at least 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Nucleus sampling: greater than 0 and at most 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Samples among the `top_k` most likely tokens: an integer from -1 to
    /// 2^32 − 1, where 0 and -1 consider every token. Without one, the
    /// model's default applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<i64>, minimum = -1, maximum = 4294967295_u64)
    )]
    pub top_k: Option<TopK>,

    /// Keeps only tokens at least `min_p` times as likely as the most likely
    /// one: from 0 to 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,

    /// The sampler's seed: an integer from 0 to 2^63 − 1. Without one, each
    /// request draws a fresh random seed. Never serialized.
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<u64>, minimum = 0, maximum = 9223372036854775807_u64)
    )]
    pub seed: Option<Seed>,

    /// Up to four sequences that end the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopSequence>,

    /// How much the model reasons before it answers: `none` is not at all,
    /// and any other level the model's own nearest at or above it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,

    /// The client's prefix-cache key: 32 bytes, base64url without padding. An
    /// engine reuses what it computed only between requests with the same key.
    /// Secret, and never serialized.
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<String>, min_length = 43, max_length = 43, pattern = "^[A-Za-z0-9_-]{42}[AEIMQUYcgkosw048]$")
    )]
    pub cache_key: Option<CacheKey>,

    /// The prompt's declared cached prefix: its first `cached_tokens` tokens
    /// are in the engine's prefix cache under this request's `cache_key`, and
    /// it has at most `new_tokens` after them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<CachedPrefixSchema>))]
    pub cached_prefix: Option<CachedPrefixMember>,

    /// The anonymous credits paying for this request, in the order the charge
    /// is taken from them. The gateway requires them, and they never reach a
    /// node. Secret, and never serialized.
    #[serde(default, skip_serializing_if = "never_serialized")]
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Vec<SpendCredential>, min_items = 1, max_items = 2)
    )]
    pub credentials: Option<Credentials>,
}

impl Request {
    /// [`prompt_tokens`] of its input and tools.
    pub fn prompt_tokens(&self) -> u64 {
        prompt_tokens(&self.input, self.tools.as_deref())
    }

    /// What its `cached_prefix` declares.
    pub fn declared(&self) -> Option<CachedPrefix> {
        self.cached_prefix.map(|member| member.0)
    }
}

/// One item of a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Item {
    /// Something said. `phase`, `status` and `tokens` are an assistant's only.
    Message {
        role: Role,
        content: Content,
        #[serde(skip_serializing_if = "Option::is_none")]
        phase: Option<Phase>,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<Incomplete>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tokens: Option<TokenLengths>,
    },
    /// The model's reasoning.
    Reasoning {
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<Incomplete>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tokens: Option<TokenLengths>,
    },
    /// A call of a tool.
    FunctionCall {
        /// The name its output refers to it by.
        call_id: String,
        name: String,
        /// The arguments' JSON, as the model wrote it.
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tokens: Option<TokenLengths>,
    },
    /// What a call gave.
    FunctionCallOutput { call_id: String, output: Content },
    /// What the model had generated after the last item it finished, where a
    /// length stopped it: a call half written, or a header that names no
    /// recipient yet. Only ever the last item.
    Unfinished {
        /// The raw text in the model's own format, control tokens spelled by
        /// name. Empty where every item before it is finished and nothing has
        /// begun.
        content: String,
        /// Of every token of `content`, its control tokens included, but for
        /// those before its first control token where the message before it
        /// has them.
        #[serde(skip_serializing_if = "Option::is_none")]
        tokens: Option<TokenLengths>,
    },
}

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemRole))]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

/// A message's place in its turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Said on the way: the turn goes on, usually to a call.
    Commentary,
    /// The answer: it ends the turn.
    FinalAnswer,
}

/// The one `status` an item carries: it was cut off, and is to be continued.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum Incomplete {
    Incomplete,
}

/// The text of a message or of a call's output: a string, or a list of parts,
/// which some prompt formats do not simply join.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemContent))]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

/// One part of a [`Content`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemContentPart))]
#[serde(deny_unknown_fields)]
pub struct Part {
    #[serde(rename = "type")]
    pub kind: PartKind,
    pub text: String,
}

/// What a [`Part`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemContentPartKind))]
#[serde(rename_all = "snake_case")]
pub enum PartKind {
    Text,
}

/// A tool definition's strict shape: what a [`Tool`] must be.
#[derive(Debug, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemTool))]
#[serde(deny_unknown_fields)]
pub struct FunctionTool {
    #[serde(rename = "type")]
    pub kind: FunctionKind,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// The JSON Schema of the arguments, shown to the model as given.
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<Object>))]
    pub parameters: Option<IgnoredAny>,
    /// Structured outputs: only `false` (or none) is served.
    #[serde(default)]
    pub strict: Option<bool>,
    /// A string, or an object with a `name` and a `description`.
    #[serde(default)]
    #[cfg_attr(feature = "openapi", schema(value_type = Option<serde_json::Value>))]
    pub namespace: Option<IgnoredAny>,
}

/// A tool definition: a [`FunctionTool`], kept as the JSON it arrived as, which
/// is what the model is shown and what is priced.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = ItemToolDefinition, value_type = FunctionTool))]
#[serde(transparent)]
pub struct Tool(Value);

impl Tool {
    /// `value` as a tool, or why it is not one.
    pub fn new(value: Value) -> Result<Self, serde_json::Error> {
        FunctionTool::deserialize(&value)?;
        Ok(Self(value))
    }

    /// The tool's JSON.
    pub fn as_value(&self) -> &Value {
        &self.0
    }

    /// The tool as a chat format is shown it: its members within a
    /// `function`, but for its `type` and its `namespace`, which stay beside it.
    ///
    /// Where a `Value` keeps its members in order, they stay in the tool's: the
    /// order is part of the prompt, and taking one out of a map may move another.
    pub fn to_chat(&self) -> Value {
        let mut tool = serde_json::json!({"type": "function"});
        let mut function = serde_json::Map::new();
        for (name, value) in self.0.as_object().into_iter().flatten() {
            match name.as_str() {
                "type" => {}
                "namespace" => tool["namespace"] = value.clone(),
                _ => {
                    function.insert(name.clone(), value.clone());
                }
            }
        }
        tool["function"] = function.into();
        tool
    }
}

impl<'de> Deserialize<'de> for Tool {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::new(Value::deserialize(d)?).map_err(de::Error::custom)
    }
}

impl Content {
    /// The texts, in order.
    pub fn texts(&self) -> impl Iterator<Item = &str> {
        let (one, parts) = match self {
            Content::Text(text) => (Some(text.as_str()), &[][..]),
            Content::Parts(parts) => (None, parts.as_slice()),
        };
        one.into_iter()
            .chain(parts.iter().map(|part| part.text.as_str()))
    }
}

impl From<String> for Content {
    fn from(text: String) -> Self {
        Content::Text(text)
    }
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ContentVisitor;
        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = Content;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a string, or a list of parts each exactly {\"type\": \"text\", \"text\"}",
                )
            }
            fn visit_str<E: de::Error>(self, text: &str) -> Result<Content, E> {
                Ok(Content::Text(text.to_owned()))
            }
            fn visit_string<E: de::Error>(self, text: String) -> Result<Content, E> {
                Ok(Content::Text(text))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Content, A::Error> {
                let mut parts = Vec::new();
                while let Some(part) = seq.next_element()? {
                    parts.push(part);
                }
                Ok(Content::Parts(parts))
            }
        }
        d.deserialize_any(ContentVisitor)
    }
}

/// Declares the members an item can have: their names, and the value of each
/// as it is read before the item's `type` need be known.
macro_rules! members {
    ($($member:ident $name:ident: $value:ty,)*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Member { $($member,)* }

        impl Member {
            const ALL: &[Member] = &[$(Member::$member,)*];

            fn name(self) -> &'static str {
                let name = match self { $(Member::$member => stringify!($name),)* };
                // A member that is a keyword is a raw identifier here.
                name.strip_prefix("r#").unwrap_or(name)
            }
        }

        #[derive(Default)]
        struct Members {
            /// A bit for each member given, one that is `null` included.
            given: u16,
            $($name: Option<$value>,)*
        }

        impl Members {
            /// Reads `member`'s value, once.
            fn read<'de, A: MapAccess<'de>>(
                &mut self,
                member: Member,
                map: &mut A,
            ) -> Result<(), A::Error> {
                if self.gave(member) {
                    return Err(de::Error::duplicate_field(member.name()));
                }
                self.given |= 1 << member as u16;
                match member { $(Member::$member => self.$name = map.next_value()?,)* }
                Ok(())
            }
        }
    };
}

members! {
    Type r#type: ItemType,
    Role role: Role,
    // Read as `Content` for a reasoning item too, whose content is a string.
    Content content: Content,
    Phase phase: Phase,
    Status status: Incomplete,
    Tokens tokens: TokenLengths,
    CallId call_id: String,
    Name name: String,
    Arguments arguments: String,
    Namespace namespace: String,
    Output output: Content,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ItemType {
    Message,
    Reasoning,
    FunctionCall,
    FunctionCallOutput,
    Unfinished,
}

impl ItemType {
    /// The members beside `type` an item of this type names.
    const fn members(self) -> &'static [Member] {
        use Member as M;
        match self {
            ItemType::Message => &[M::Role, M::Content, M::Phase, M::Status, M::Tokens],
            ItemType::Reasoning => &[M::Content, M::Status, M::Tokens],
            ItemType::FunctionCall => &[M::CallId, M::Name, M::Arguments, M::Namespace, M::Tokens],
            ItemType::FunctionCallOutput => &[M::CallId, M::Output],
            ItemType::Unfinished => &[M::Content, M::Tokens],
        }
    }
}

impl Members {
    fn gave(&self, member: Member) -> bool {
        self.given & (1 << member as u16) != 0
    }

    /// The item these are the members of.
    fn into_item<E: de::Error>(self) -> Result<Item, E> {
        fn need<T, E: de::Error>(value: Option<T>, member: Member) -> Result<T, E> {
            value.ok_or_else(|| E::missing_field(member.name()))
        }
        fn string<E: de::Error>(content: Content, refusal: &'static str) -> Result<String, E> {
            match content {
                Content::Text(text) => Ok(text),
                Content::Parts(_) => Err(E::custom(refusal)),
            }
        }
        let kind = need(self.r#type, Member::Type)?;
        if let Some(member) = Member::ALL.iter().find(|member| {
            self.gave(**member) && **member != Member::Type && !kind.members().contains(member)
        }) {
            return Err(E::custom(format_args!(
                "this type of item has no `{}`",
                member.name()
            )));
        }
        Ok(match kind {
            ItemType::Message => Item::Message {
                role: need(self.role, Member::Role)?,
                content: need(self.content, Member::Content)?,
                phase: self.phase,
                status: self.status,
                tokens: self.tokens,
            },
            ItemType::Reasoning => Item::Reasoning {
                content: string(
                    need(self.content, Member::Content)?,
                    "a reasoning item's content must be a string",
                )?,
                status: self.status,
                tokens: self.tokens,
            },
            ItemType::FunctionCall => Item::FunctionCall {
                call_id: need(self.call_id, Member::CallId)?,
                name: need(self.name, Member::Name)?,
                arguments: need(self.arguments, Member::Arguments)?,
                namespace: self.namespace,
                tokens: self.tokens,
            },
            ItemType::FunctionCallOutput => Item::FunctionCallOutput {
                call_id: need(self.call_id, Member::CallId)?,
                output: need(self.output, Member::Output)?,
            },
            ItemType::Unfinished => Item::Unfinished {
                content: string(
                    need(self.content, Member::Content)?,
                    "an unfinished item's content must be a string",
                )?,
                tokens: self.tokens,
            },
        })
    }
}

impl<'de> Deserialize<'de> for Item {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ItemVisitor;
        impl<'de> Visitor<'de> for ItemVisitor {
            type Value = Item;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an item")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Item, A::Error> {
                let mut members = Members::default();
                while let Some(member) = map.next_key()? {
                    members.read(member, &mut map)?;
                }
                members.into_item()
            }
        }
        d.deserialize_map(ItemVisitor)
    }
}

impl Item {
    pub fn status(&self) -> Option<Incomplete> {
        match self {
            Item::Message { status, .. } | Item::Reasoning { status, .. } => *status,
            Item::FunctionCall { .. }
            | Item::FunctionCallOutput { .. }
            | Item::Unfinished { .. } => None,
        }
    }

    /// The item's token lengths.
    pub fn tokens(&self) -> Option<&TokenLengths> {
        match self {
            Item::Message { tokens, .. }
            | Item::Reasoning { tokens, .. }
            | Item::FunctionCall { tokens, .. }
            | Item::Unfinished { tokens, .. } => tokens.as_ref(),
            Item::FunctionCallOutput { .. } => None,
        }
    }

    /// The bytes the item is priced by: its text's, or for a call those of its
    /// compact JSON without `tokens`.
    pub fn priced_bytes(&self) -> u64 {
        match self {
            Item::Message { content, .. } => content.texts().map(|t| t.len() as u64).sum(),
            Item::FunctionCallOutput { output, .. } => output.texts().map(|t| t.len() as u64).sum(),
            Item::Reasoning { content, .. } | Item::Unfinished { content, .. } => {
                content.len() as u64
            }
            Item::FunctionCall {
                call_id,
                name,
                arguments,
                namespace,
                ..
            } => {
                #[derive(Serialize)]
                struct Call<'a> {
                    r#type: &'static str,
                    call_id: &'a str,
                    name: &'a str,
                    arguments: &'a str,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    namespace: Option<&'a str>,
                }
                json_bytes(&Call {
                    r#type: "function_call",
                    call_id,
                    name,
                    arguments,
                    namespace: namespace.as_deref(),
                })
            }
        }
    }

    /// The tokens the item's text is priced as: its bytes by the pricing
    /// contract's factor, or its token lengths' number where that is more.
    fn priced_tokens(&self) -> u64 {
        crate::byte_tokens(self.priced_bytes()).max(self.tokens().map_or(0, TokenLengths::count))
    }
}

/// The length of `value`'s compact JSON, written nowhere.
fn json_bytes(value: &impl Serialize) -> u64 {
    struct Count(u64);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len() as u64;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).expect("strings and JSON values serialize");
    count.0
}

/// The bytes a chat format writes around a flat tool's members
/// ([`Tool::to_chat`]).
const TOOL_WRAPPER_BYTES: u64 = r#""function":{}"#.len() as u64;

/// The chargeable prompt tokens of `input` and the `tools` sent with it: what
/// the hold is priced on, and the most the charge is, before either is capped
/// at the model's context ([`crate::pricing::Prompt::counted`]).
///
/// Each item counts its text ([`Item::priced_bytes`], or its token lengths) and
/// [`crate::PER_MESSAGE_TOKENS`]; the tools count the JSON a chat format is
/// shown; the request counts [`crate::PER_REQUEST_TOKENS`].
pub fn prompt_tokens(input: &[Item], tools: Option<&[Tool]>) -> u64 {
    let items = input.iter().fold(0u64, |sum, item| {
        sum.saturating_add(item.priced_tokens())
            .saturating_add(crate::PER_MESSAGE_TOKENS)
    });
    let tool_bytes: u64 = tools
        .unwrap_or_default()
        .iter()
        .map(|tool| json_bytes(tool) + TOOL_WRAPPER_BYTES)
        .sum();
    items
        .saturating_add(crate::byte_tokens(tool_bytes))
        .saturating_add(crate::PER_REQUEST_TOKENS)
}

/// The declaration for a request whose prompt begins with
/// `anchor_prompt_tokens` tokens the client knows are cached, followed by the
/// items `added` ([`protocol::declared_after`], whose terms these are).
pub fn declared_prompt(
    anchor_prompt_tokens: u64,
    added: &[Item],
    context_length: u64,
) -> Option<CachedPrefix> {
    protocol::declared_after(
        anchor_prompt_tokens,
        prompt_tokens(added, None),
        context_length,
    )
}

/// What the items after an answer are, for
/// [`crate::prompt_rules::keeps_answer`]; `None` where they are neither tool
/// results alone nor tool results and user messages.
pub fn follows(after: &[Item]) -> Option<Follows> {
    after
        .iter()
        .try_fold(Follows::Nothing, |follows, item| match item {
            Item::FunctionCallOutput { .. } if follows != Follows::User => {
                Some(Follows::ToolResults)
            }
            Item::Message {
                role: Role::User, ..
            } => Some(Follows::User),
            _ => None,
        })
}

/// Why [`check`] refuses a request: the member refused, by its path in the
/// request (`input[2].tokens`), and a fixed reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub param: String,
    pub error: ItemsError,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for Refusal {}

/// A request a node refuses although its type reads it. `Display` is fixed,
/// and never quotes the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemsError {
    /// `input` is empty.
    EmptyInput,
    /// `max_output_tokens` is 0.
    ZeroMaxOutputTokens,
    /// `phase`, `status` or `tokens` on a system or user message.
    AssistantOnly,
    /// `status` on an item other than the last.
    IncompleteNotLast,
    /// An unfinished item that is not the last.
    UnfinishedNotLast,
    /// `status` or `tokens` on a message whose content is a list of parts.
    PartsNotText,
    /// A rule that is not about items.
    Subset(SubsetError),
}

impl fmt::Display for ItemsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ItemsError::EmptyInput => "input must not be empty",
            ItemsError::ZeroMaxOutputTokens => "max_output_tokens must be at least 1",
            ItemsError::AssistantOnly => {
                "only an assistant message has a phase, a status or token lengths"
            }
            ItemsError::IncompleteNotLast => "only the last item can be incomplete",
            ItemsError::UnfinishedNotLast => "only the last item can be unfinished",
            ItemsError::PartsNotText => {
                "a message that is incomplete or has token lengths needs string content"
            }
            ItemsError::Subset(error) => return error.fmt(f),
        })
    }
}

/// What [`check`] read of an accepted request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subset {
    pub tool_choice: ToolChoice,
    /// What of the last item the answer continues, or `None` for a new turn or
    /// an [`Item::Unfinished`], which [`check_prompt`] reads for itself.
    pub continuation: Option<ContinueField>,
}

/// What a node serves of the type: the rules over a parsed request. `values`
/// is the request's JSON value count ([`protocol::check_request_json`]), which
/// the values its calls' `arguments` encode must fit beside.
pub fn check(request: &Request, values: usize) -> Result<Subset, Refusal> {
    let refuse = |param: &str, error| Refusal {
        param: param.to_string(),
        error,
    };
    let subset = |param: &'static str| move |e| refuse(param, ItemsError::Subset(e));

    let Some(last) = request.input.last() else {
        return Err(refuse("input", ItemsError::EmptyInput));
    };
    for (i, item) in request.input.iter().enumerate() {
        check_item(item, i + 1 == request.input.len()).map_err(|(member, error)| Refusal {
            param: format!("input[{i}].{member}"),
            error,
        })?;
    }
    if request.max_output_tokens == Some(0) {
        return Err(refuse("max_output_tokens", ItemsError::ZeroMaxOutputTokens));
    }
    if let Some(stop) = &request.stop {
        protocol::check_stop(stop.as_slice()).map_err(subset("stop"))?;
    }
    protocol::check_sampling(request.temperature, request.top_p, request.min_p).map_err(|e| {
        let param = match e {
            SubsetError::TopP => "top_p",
            SubsetError::MinP => "min_p",
            _ => "temperature",
        };
        refuse(param, ItemsError::Subset(e))
    })?;
    for (t, tool) in request.tools.iter().flatten().enumerate() {
        if tool.0["strict"] == Value::Bool(true) {
            return Err(refuse(
                &format!("tools[{t}].strict"),
                ItemsError::Subset(SubsetError::StrictTool),
            ));
        }
    }
    protocol::check_cached_prefix(
        request.cached_prefix.map(|p| p.0),
        request.cache_key.is_some(),
    )
    .map_err(subset("cached_prefix"))?;
    let arguments = request.input.iter().filter_map(|item| match item {
        Item::FunctionCall { arguments, .. } => Some(arguments.as_str()),
        _ => None,
    });
    protocol::check_arguments_texts(values, arguments).map_err(subset("input"))?;

    Ok(Subset {
        tool_choice: request.tool_choice.unwrap_or(ToolChoice::Auto),
        continuation: last.status().map(|Incomplete::Incomplete| match last {
            Item::Reasoning { .. } => ContinueField::ReasoningContent,
            _ => ContinueField::Content,
        }),
    })
}

/// The rules over one item, naming the member refused.
fn check_item(item: &Item, last: bool) -> Result<(), (&'static str, ItemsError)> {
    if let Item::Message {
        role,
        content,
        phase,
        status,
        tokens,
    } = item
    {
        let given = [
            ("phase", phase.is_some()),
            ("status", status.is_some()),
            ("tokens", tokens.is_some()),
        ];
        let first = |members: &[(&'static str, bool)]| {
            members
                .iter()
                .find_map(|(name, given)| given.then_some(*name))
        };
        if *role != Role::Assistant
            && let Some(member) = first(&given)
        {
            return Err((member, ItemsError::AssistantOnly));
        }
        if matches!(content, Content::Parts(_))
            && let Some(member) = first(&given[1..])
        {
            return Err((member, ItemsError::PartsNotText));
        }
    }
    if item.status().is_some() && !last {
        return Err(("status", ItemsError::IncompleteNotLast));
    }
    if matches!(item, Item::Unfinished { .. }) && !last {
        return Err(("type", ItemsError::UnfinishedNotLast));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
