//! The members of a [`super::Request`] that are not its conversation, each
//! read by hand where a refusal must not quote what was sent.
//!
//! # Secrets
//!
//! `cache_key`, `credentials` and `seed` read into types that print redacted
//! and refuse to serialize, so no re-serialization of a request carries them.

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use crate::engine_protocol::{self as protocol, CACHE_KEY_BYTES, CachedPrefix};

/// The `skip_serializing_if` predicate of a member that is never serialized.
pub(super) fn never_serialized<T>(_: &T) -> bool {
    true
}

/// The one kind of tool: `"function"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum FunctionKind {
    Function,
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

/// The refusal of a `stop` that is not one: fixed, quoting nothing.
const STOP_SHAPE: &str = "stop must be a string or a list of strings";

/// Reads the value once, where a derived untagged enum would copy it whole
/// first.
impl<'de> Deserialize<'de> for StopSequence {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = StopSequence;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(STOP_SHAPE)
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<StopSequence, E> {
                Ok(StopSequence::Single(v.to_owned()))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<StopSequence, A::Error> {
                let mut stops = Vec::new();
                while let Some(stop) = seq
                    .next_element()
                    .map_err(|_| de::Error::custom(STOP_SHAPE))?
                {
                    stops.push(stop);
                }
                Ok(StopSequence::Multiple(stops))
            }
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<StopSequence, E> {
                Err(E::custom(STOP_SHAPE))
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<StopSequence, E> {
                Err(E::custom(STOP_SHAPE))
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<StopSequence, E> {
                Err(E::custom(STOP_SHAPE))
            }
            fn visit_bool<E: de::Error>(self, _: bool) -> Result<StopSequence, E> {
                Err(E::custom(STOP_SHAPE))
            }
            fn visit_map<A: de::MapAccess<'de>>(self, _: A) -> Result<StopSequence, A::Error> {
                Err(de::Error::custom(STOP_SHAPE))
            }
        }
        d.deserialize_any(Visitor)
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
