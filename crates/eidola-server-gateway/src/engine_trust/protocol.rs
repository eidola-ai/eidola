//! What the gateway sends an inference node (`eidola-server-engine`).
//!
//! Every request to a node carries:
//!
//! - `Authorization: Bearer <engine token>` — the token the node verifies
//!   against the Argon2id hash in its measured config. It keeps anyone but the
//!   gateway (which bills) from spending the node's compute; no privacy
//!   property depends on it.
//! - [`WEIGHTS_HEADER`] — the weights hash the gateway expects that node to
//!   serve, taken from the compiled-in [`PinnedModel`] and never from
//!   placement data, so a misregistered node refuses the request (412) before
//!   reading its body.
//!
//! and a body in the node's strict request subset: the client's body as sent
//! (kept with its strict parse in a [`ValidatedRequest`], because the node
//! renders the prompt from the original bytes), with the gateway's
//! `stream_options` and the client's `cache_key` written over it
//! ([`engine_request_body`]). Only this module writes the key: the request
//! type does not serialize it.
//!
//! Which node serves a model, and the attested client that reaches it, are
//! the router's concern (`crate::engine_router`), not this module's.

use base64::Engine as _;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use zeroize::{Zeroize, Zeroizing};

pub use eidola_common::engine_protocol::WEIGHTS_HEADER;

use super::PinnedModel;
use crate::request::PaidRequest;
use crate::types::ChatCompletionRequest;

/// The bearer token the gateway presents to every node. Secret: held only in
/// a scrubbed-on-drop buffer, printed redacted.
pub struct EngineToken(Zeroizing<String>);

impl EngineToken {
    /// Wrap the token. Refuses one outside the shape the node also boots
    /// with (`eidola_common::engine_deployment::is_gateway_token`: visible
    /// ASCII, bounded length), without echoing it.
    pub fn new(mut token: String) -> Result<Self, &'static str> {
        if !eidola_common::engine_deployment::is_gateway_token(&token) {
            token.zeroize();
            return Err("the engine token must be 16 to 1024 visible ASCII characters");
        }
        Ok(Self(Zeroizing::new(token)))
    }
}

impl std::fmt::Debug for EngineToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EngineToken(<redacted>)")
    }
}

/// The headers of a request to a node serving `model`.
///
/// The authorization value is marked sensitive, so `http`'s `Debug` prints it
/// redacted. The `HeaderValue` itself is an ordinary buffer the HTTP stack
/// copies and frees without scrubbing, as it does the request's body; the
/// formatted intermediate is scrubbed here.
pub fn engine_request_headers(token: &EngineToken, model: &PinnedModel) -> HeaderMap {
    let mut bearer = Zeroizing::new(String::with_capacity(7 + token.0.len()));
    bearer.push_str("Bearer ");
    bearer.push_str(&token.0);
    let mut authorization =
        HeaderValue::from_str(&bearer).expect("EngineToken::new admits only visible ASCII");
    authorization.set_sensitive(true);

    let mut headers = HeaderMap::with_capacity(2);
    headers.insert(AUTHORIZATION, authorization);
    headers.insert(
        HeaderName::from_static(WEIGHTS_HEADER),
        HeaderValue::from_static(model.weights().sha256),
    );
    headers
}

/// A paid request as the client sent it: the strict parse, and the bytes it
/// was parsed from.
///
/// The node renders its prompt from the body as sent, through an
/// order-preserving parser: object key order inside `messages` (or `input`) and `tools`
/// reaches the chat template (a tool schema's property order is part of the
/// prompt), and the gateway's parse (`serde_json`'s sorted maps) does not keep
/// it. So a request bound for a node keeps its bytes, and the only
/// constructor parses exactly those bytes, so the two cannot disagree.
#[derive(Clone)]
pub struct Validated<R> {
    raw: bytes::Bytes,
    parsed: R,
}

/// A chat completion request.
pub type ValidatedRequest = Validated<ChatCompletionRequest>;

/// A request for an answer to a list of items.
pub type ValidatedItems = Validated<eidola_common::items::Request>;

impl<R: PaidRequest> Validated<R> {
    /// Parse `raw` with the gateway's strict request type, keeping `raw`.
    pub fn from_bytes(raw: bytes::Bytes) -> Result<Self, serde_json::Error> {
        let parsed = serde_json::from_slice(&raw)?;
        Ok(Self { raw, parsed })
    }

    /// The strict parse.
    pub fn request(&self) -> &R {
        &self.parsed
    }

    /// The bytes the request was parsed from.
    pub(crate) fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// The strict parse, to lend its members ([`crate::engine_router::subset::check_prompt`]).
    pub(crate) fn request_mut(&mut self) -> &mut R {
        &mut self.parsed
    }

    /// Name the model by the weights hash its reference resolved to
    /// (`Catalog::resolve`): from here on the request, and the body the node
    /// receives ([`engine_request_body`]), carry the hash and never the
    /// client's tag.
    pub fn resolve_model(&mut self, sha256: &str) {
        self.parsed.set_model(sha256.to_owned());
    }

    /// Ask for `ceiling` tokens of output when the request names no limit:
    /// the model's declared `max_output_tokens`, so what is priced and what
    /// the node is asked for are one number. A request that names a limit,
    /// and a `None` ceiling, leave the request as it is. The body the node
    /// receives carries the value ([`engine_request_body`]).
    pub fn default_completion_ceiling(&mut self, ceiling: Option<u64>) {
        if self.parsed.ceiling().is_none()
            && let Some(ceiling) = ceiling
        {
            self.parsed
                .set_ceiling(u32::try_from(ceiling).unwrap_or(u32::MAX));
        }
    }
}

/// The body of a request to a node.
///
/// **What is forwarded is what was priced.** The pricing contract
/// (`eidola_common::prompt_charge` and `eidola_common::items::prompt_tokens`,
/// computed identically by the client and by the gateway over the parsed
/// request) measures tool schemas and tool calls
/// as their compact `serde_json` serialization. Forwarding the client's raw
/// spellings would let `1.0000000000000000000001` or an escaped string reach
/// the node at more bytes than were priced. So every scalar is re-spelled
/// exactly as `serde_json` serializes the parsed value — the same text the
/// contract measures, and the text Eidola's own client sends — while object
/// key order, the one thing the parse loses that the prompt depends on, is
/// kept from the client's bytes (a key repeated within an object keeps its
/// first position and its last value, `serde_json`'s reading of it). The
/// output is compact.
///
/// `credentials`, the anonymous credits that paid for the request, is the
/// gateway's alone and is never forwarded.
///
/// Three top-level members are the gateway's to decide, and are written last:
///
/// - `stream` / `stream_options`, of a chat request, which alone has them:
///   `"stream":true` and
///   `"stream_options":{"include_usage":true}`, whatever the client sent: a
///   node answers only streams, every chat request reaching the router is one
///   (`handlers::chat_completions` refuses any other), and usage is what the
///   refund is computed from;
/// - `cache_key`: re-encoded from the validated key, when there is one.
///
/// `model` is written from the typed request, in its place: the weights hash
/// the gateway resolved the client's reference to
/// ([`ValidatedRequest::resolve_model`]), which is the node's model id.
///
/// And the limit on the answer's length ([`PaidRequest::CEILING`]) is written from the typed request — in its
/// place when the client sent it, last when it did not — so a request the
/// gateway gave the model's declared ceiling
/// ([`ValidatedRequest::default_completion_ceiling`]) asks the node for it.
///
/// `top_k` and `min_p` are written from the typed request in their places, as
/// the engine samples with them (`top_k` -1 is vLLM's spelling of 0).
///
/// `seed` is written from the typed request in its place
/// (`eidola_common::chat_request::Seed`, which never serializes itself); a
/// `null` one asks for nothing and is not forwarded.
///
/// `cached_prefix` is written from the typed request in its place, the two
/// numbers the request was priced by in the shared shape
/// (`eidola_common::engine_protocol::CachedPrefix::to_value`); a `null` one
/// declares nothing and is not forwarded.
///
/// The returned buffer is scrubbed when dropped, and so are the copies of the
/// key made here: the re-encoded text and the client's member as parsed out
/// of `raw`. `raw` itself is an HTTP-stack buffer, out of reach like the
/// node's own read buffers.
pub fn engine_request_body<R: PaidRequest>(request: &Validated<R>) -> Zeroizing<Vec<u8>> {
    let Canonical::Object(members) =
        serde_json::from_slice(&request.raw).expect("the bytes the request was parsed from")
    else {
        unreachable!("a parsed request is a JSON object");
    };
    let mut body = Zeroizing::new(Vec::with_capacity(request.raw.len() + 96));
    body.push(b'{');
    let mut first = true;
    let mut member = |body: &mut Vec<u8>, key: &str, write: &dyn Fn(&mut Vec<u8>)| {
        if !first {
            body.push(b',');
        }
        first = false;
        serde_json::to_writer(&mut *body, key).expect("a string serializes");
        body.push(b':');
        write(body);
    };
    let parsed = &request.parsed;
    let sampling = parsed.sampling();
    let mut wrote_ceiling = false;
    for (key, mut value) in members {
        match key.as_str() {
            "stream" | "stream_options" if R::SAYS_STREAM => {}
            name if name == R::CEILING => {
                wrote_ceiling = true;
                member(&mut body, &key, &|out| {
                    serde_json::to_writer(&mut *out, &parsed.ceiling())
                        .expect("a scalar serializes")
                })
            }
            "cache_key" => value.scrub(),
            "cached_prefix" => {
                if let Some(prefix) = parsed.cached_prefix() {
                    member(&mut body, &key, &|out| {
                        serde_json::to_writer(&mut *out, &prefix.to_value())
                            .expect("a declaration serializes")
                    })
                }
            }
            // The spends paid the gateway, not the node: never forwarded.
            "credentials" => value.scrub(),
            "model" => member(&mut body, &key, &|out| {
                serde_json::to_writer(&mut *out, parsed.model()).expect("a string serializes")
            }),
            // The fields the strict type narrows (`f32` sampling values) are
            // written from the typed request, exactly as `serde_json`
            // serializes them, so the engine receives the value the gateway
            // parsed: `0.123456789` reaches it as the `f32` it parses to.
            "temperature" => member(&mut body, &key, &|out| {
                serde_json::to_writer(&mut *out, &sampling.temperature)
                    .expect("a scalar serializes")
            }),
            "top_p" => member(&mut body, &key, &|out| {
                serde_json::to_writer(&mut *out, &sampling.top_p).expect("a scalar serializes")
            }),
            "min_p" => member(&mut body, &key, &|out| {
                serde_json::to_writer(&mut *out, &sampling.min_p).expect("a scalar serializes")
            }),
            // As the engine samples with it: vLLM's `-1` is written as 0.
            "top_k" => member(&mut body, &key, &|out| {
                serde_json::to_writer(&mut *out, &sampling.top_k).expect("a scalar serializes")
            }),
            // The seed type never serializes itself; its value is written here,
            // in its place, and a `null` one is not forwarded.
            "seed" => {
                if let Some(seed) = sampling.seed {
                    member(&mut body, &key, &|out| {
                        serde_json::to_writer(&mut *out, &seed.get()).expect("a scalar serializes")
                    })
                }
            }
            _ => member(&mut body, &key, &|out| value.write(out)),
        }
    }
    if !wrote_ceiling && let Some(ceiling) = parsed.ceiling() {
        member(&mut body, R::CEILING, &|out| {
            serde_json::to_writer(&mut *out, &ceiling).expect("a scalar serializes")
        });
    }
    if R::SAYS_STREAM {
        member(&mut body, "stream", &|out| out.extend_from_slice(b"true"));
        member(&mut body, "stream_options", &|out| {
            out.extend_from_slice(br#"{"include_usage":true}"#)
        });
    }
    if let Some(key) = parsed.cache_key() {
        let text =
            Zeroizing::new(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(key.as_bytes()));
        member(&mut body, "cache_key", &|out| {
            out.push(b'"');
            out.extend_from_slice(text.as_bytes());
            out.push(b'"');
        });
    }
    body.push(b'}');
    body
}

/// The body as it travels to a node: [`engine_request_body`], padded with
/// trailing spaces to its size bucket (`docs/privacy-guarantees.md` §3.8).
///
/// A request carries the whole conversation, so its exact size is the
/// conversation's, and one request less the one before is roughly the answer
/// in between; the client pads what it sends this gateway, but the gateway
/// re-emits the body compactly, so the node's hop would carry the exact size
/// again. The bucket is `eidola_common::stream_shape::request_bucket` capped
/// at the node's `MAX_REQUEST_BODY_BYTES`, which a forwarded body never
/// exceeds (`FORWARDED_BODY_GROWTH_BYTES`), so padding never makes one the
/// node refuses. The node reads trailing whitespace as nothing
/// (`check_request_json`, then `serde_json`).
///
/// The copy is an ordinary buffer the HTTP stack owns, allocated once at its
/// padded size so no unscrubbed intermediate copy is left behind; the
/// canonical body it is copied from is scrubbed.
pub fn engine_wire_body<R: PaidRequest>(request: &Validated<R>) -> bytes::Bytes {
    let canonical = engine_request_body(request);
    let size = eidola_common::stream_shape::request_bucket(
        canonical.len(),
        eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES,
    );
    let mut wire = Vec::with_capacity(size);
    wire.extend_from_slice(&canonical);
    wire.resize(size, b' ');
    bytes::Bytes::from(wire)
}

/// A JSON value with object members in document order and scalars as
/// `serde_json` reads them.
enum Canonical {
    Scalar(serde_json::Value),
    Array(Vec<Canonical>),
    Object(Vec<(String, Canonical)>),
}

impl Canonical {
    /// The compact serialization: scalars exactly as `serde_json` writes them,
    /// objects in member order.
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Canonical::Scalar(value) => {
                serde_json::to_writer(&mut *out, value).expect("a scalar serializes")
            }
            Canonical::Array(items) => {
                out.push(b'[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    item.write(out);
                }
                out.push(b']');
            }
            Canonical::Object(members) => {
                out.push(b'{');
                for (i, (key, value)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    serde_json::to_writer(&mut *out, key).expect("a string serializes");
                    out.push(b':');
                    value.write(out);
                }
                out.push(b'}');
            }
        }
    }

    /// Zero every string this value holds.
    fn scrub(&mut self) {
        match self {
            Canonical::Scalar(serde_json::Value::String(s)) => s.zeroize(),
            Canonical::Scalar(_) => {}
            Canonical::Array(items) => items.iter_mut().for_each(Canonical::scrub),
            Canonical::Object(members) => members.iter_mut().for_each(|(k, v)| {
                k.zeroize();
                v.scrub();
            }),
        }
    }
}

impl<'de> serde::Deserialize<'de> for Canonical {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Canonical;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            // Each scalar becomes the `serde_json::Value` `serde_json`'s own
            // visitor builds from the same call, so it serializes identically.
            fn visit_bool<E>(self, v: bool) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(
                    serde_json::Number::from_f64(v).map_or(serde_json::Value::Null, Into::into),
                ))
            }
            fn visit_str<E>(self, v: &str) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(v.into()))
            }
            fn visit_string<E>(self, v: String) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(v.into()))
            }
            fn visit_unit<E>(self) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(serde_json::Value::Null))
            }
            fn visit_none<E>(self) -> Result<Canonical, E> {
                Ok(Canonical::Scalar(serde_json::Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Canonical, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Canonical::Array(items))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Canonical, A::Error> {
                // Each key's position, so a repeated key is found in constant
                // time: an opaque tool schema can carry any number of members.
                let mut members: Vec<(String, Canonical)> = Vec::new();
                let mut positions: std::collections::HashMap<String, usize> =
                    std::collections::HashMap::new();
                while let Some((key, value)) = map.next_entry::<String, Canonical>()? {
                    match positions.get(&key) {
                        Some(&i) => {
                            let previous = &mut members[i].1;
                            previous.scrub();
                            *previous = value;
                        }
                        None => {
                            positions.insert(key.clone(), members.len());
                            members.push((key, value));
                        }
                    }
                }
                Ok(Canonical::Object(members))
            }
        }
        d.deserialize_any(Visitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_trust::{PinnedWeights, PromptCachePolicy};

    const WEIGHTS: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn model() -> PinnedModel {
        PinnedModel::fixture(
            "fixture-model",
            PinnedWeights {
                sha256: WEIGHTS,
                repo: "example/fixture",
                revision: "0123456789abcdef0123456789abcdef01234567",
            },
            PromptCachePolicy {
                enabled: true,
                idle_ttl_secs: 900,
                max_age_secs: 7200,
            },
        )
    }

    /// The node reads its weights header by exactly this name, and the shared
    /// constant is what both sides spell it with.
    #[test]
    fn the_weights_header_carries_the_pinned_hash() {
        let token = EngineToken::new("dev-gateway-token".into()).unwrap();
        let headers = engine_request_headers(&token, &model());
        assert_eq!(WEIGHTS_HEADER, "x-eidola-weights-sha256");
        assert_eq!(headers[WEIGHTS_HEADER], WEIGHTS);
        assert_eq!(headers[AUTHORIZATION], "Bearer dev-gateway-token");
        assert!(headers[AUTHORIZATION].is_sensitive());
        assert_eq!(headers.len(), 2);
    }

    #[test]
    fn the_token_never_prints() {
        let token = EngineToken::new("dev-gateway-token".into()).unwrap();
        assert!(!format!("{token:?}").contains("dev-gateway-token"));
        let headers = engine_request_headers(&token, &model());
        assert!(!format!("{headers:?}").contains("dev-gateway-token"));
    }

    #[test]
    fn an_unusable_token_is_refused() {
        assert!(EngineToken::new(String::new()).is_err());
        assert!(EngineToken::new("two words".into()).is_err());
        assert!(EngineToken::new("line\nbreak".into()).is_err());
        assert!(EngineToken::new("short".into()).is_err());
        assert!(EngineToken::new("non-ascii-tøken-xxx".into()).is_err());
    }

    /// **The node is asked for what was priced.** A request naming no
    /// completion limit is given the model's declared ceiling, and the body
    /// carries it — appended, since the client sent no such member — while a
    /// request that named one keeps its own, in its own place.
    #[test]
    fn a_request_naming_no_ceiling_reaches_the_node_with_the_declared_one() {
        let mut absent = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-model","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
        absent.default_completion_ceiling(Some(4_096));
        assert_eq!(absent.request().max_completion_tokens, Some(4_096));
        let body: serde_json::Value =
            serde_json::from_slice(&engine_request_body(&absent)).unwrap();
        assert_eq!(body["max_completion_tokens"], 4_096);

        let mut null = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-model","max_completion_tokens":null,"messages":[]}"#,
        ))
        .unwrap();
        null.default_completion_ceiling(Some(4_096));
        let text = String::from_utf8(engine_request_body(&null).to_vec()).unwrap();
        assert!(
            text.starts_with(r#"{"model":"fixture-model","max_completion_tokens":4096,"#),
            "{text}"
        );
        assert_eq!(text.matches("max_completion_tokens").count(), 1, "{text}");

        let mut named = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-model","messages":[],"max_completion_tokens":16}"#,
        ))
        .unwrap();
        named.default_completion_ceiling(Some(4_096));
        assert_eq!(named.request().max_completion_tokens, Some(16));
        let body: serde_json::Value = serde_json::from_slice(&engine_request_body(&named)).unwrap();
        assert_eq!(body["max_completion_tokens"], 16);

        // No declared ceiling: nothing is invented.
        let mut undeclared = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-model","messages":[]}"#,
        ))
        .unwrap();
        undeclared.default_completion_ceiling(None);
        let body: serde_json::Value =
            serde_json::from_slice(&engine_request_body(&undeclared)).unwrap();
        assert!(body.get("max_completion_tokens").is_none(), "{body}");
    }

    /// A request carrying a key reaches the node with it, in the shape the
    /// node decodes; one without reaches it without.
    /// The node is asked for the hash the reference resolved to, never the
    /// client's tag.
    #[test]
    fn the_body_names_the_resolved_hash() {
        let hash = "3".repeat(64);
        let mut request = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-tag@sha256:9999","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
        request.resolve_model(&hash);
        assert_eq!(request.request().model, hash);
        let body = engine_request_body(&request);
        let text = std::str::from_utf8(&body).unwrap();
        assert!(
            text.starts_with(&format!(r#"{{"model":"{hash}","messages":"#)),
            "{text}"
        );
        assert!(!text.contains("fixture-tag"), "{text}");
    }

    #[test]
    fn the_body_carries_the_cache_key_only_when_the_client_sent_one() {
        let key = "_-0123456789abcdefghijklmnopqrstuvwxyzABCDE";
        let with = ValidatedRequest::from_bytes(bytes::Bytes::from(format!(
            r#"{{"model":"fixture-model","messages":[{{"role":"user","content":"hi"}}],"cache_key":"{key}"}}"#
        )))
        .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&engine_request_body(&with)).unwrap();
        assert_eq!(body["cache_key"], key);
        assert_eq!(body["model"], "fixture-model");

        let without = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"fixture-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        ))
        .unwrap();
        let body = engine_request_body(&without);
        assert_eq!(
            body.as_slice(),
            br#"{"model":"fixture-model","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
    }

    /// A declared cached prefix reaches the node in its place as the two
    /// numbers the request was priced by, in the shared shape; a `null` one
    /// declares nothing and is not forwarded.
    #[test]
    fn the_body_carries_the_declared_prefix_it_was_priced_by() {
        let body_of = |member: &str| {
            let request = ValidatedRequest::from_bytes(bytes::Bytes::from(format!(
                r#"{{"model":"fixture-model","cached_prefix":{member},"messages":[{{"role":"user","content":"hi"}}],"stream":true}}"#
            )))
            .unwrap();
            String::from_utf8(engine_request_body(&request).to_vec()).unwrap()
        };
        assert_eq!(
            body_of(r#"{ "new_tokens" : 7, "cached_tokens" : 512 }"#),
            r#"{"model":"fixture-model","cached_prefix":{"cached_tokens":512,"new_tokens":7},"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
        assert_eq!(
            body_of("null"),
            r#"{"model":"fixture-model","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
        let forwarded: serde_json::Value =
            serde_json::from_str(&body_of(r#"{"cached_tokens":256,"new_tokens":0}"#)).unwrap();
        assert_eq!(
            eidola_common::engine_protocol::CachedPrefix::from_value(&forwarded["cached_prefix"]),
            Some(eidola_common::engine_protocol::CachedPrefix {
                cached_tokens: 256,
                new_tokens: 0,
            })
        );
    }

    /// `top_k` and `min_p` reach the node in their places, as the engine samples
    /// with them: `top_k` -1 (vLLM's "every token") as 0, `min_p` as the `f32` the
    /// gateway parsed. A `null` one reaches it as `null`, the model's default.
    #[test]
    fn the_body_carries_top_k_and_min_p() {
        let body_of = |members: &str| {
            let request = ValidatedRequest::from_bytes(bytes::Bytes::from(format!(
                r#"{{"model":"fixture-model",{members},"messages":[{{"role":"user","content":"hi"}}],"stream":true}}"#
            )))
            .unwrap();
            String::from_utf8(engine_request_body(&request).to_vec()).unwrap()
        };
        let tail = r#""messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#;
        assert_eq!(
            body_of(r#""top_k":40,"min_p":0.05"#),
            format!(r#"{{"model":"fixture-model","top_k":40,"min_p":0.05,{tail}"#)
        );
        assert_eq!(
            body_of(r#""min_p":0.123456789,"top_k":-1"#),
            format!(r#"{{"model":"fixture-model","min_p":0.12345679,"top_k":0,{tail}"#)
        );
        assert_eq!(
            body_of(r#""top_k":null,"min_p":null"#),
            format!(r#"{{"model":"fixture-model","top_k":null,"min_p":null,{tail}"#)
        );
        let node: eidola_common::chat_request::ChatCompletionRequest =
            serde_json::from_str(&body_of(r#""top_k":-1,"min_p":1e-1"#)).unwrap();
        assert_eq!(
            (node.top_k.map(|k| k.get()), node.min_p),
            (Some(0), Some(0.1))
        );
    }

    /// A seed reaches the node in its place, as the integer the client sent,
    /// in the spelling the node reads; a `null` one asks for nothing and is
    /// not forwarded. The typed request never serializes it.
    #[test]
    fn the_body_carries_the_seed_the_client_sent() {
        let body_of = |member: &str| {
            let request = ValidatedRequest::from_bytes(bytes::Bytes::from(format!(
                r#"{{"model":"fixture-model","seed":{member},"messages":[{{"role":"user","content":"hi"}}],"stream":true}}"#
            )))
            .unwrap();
            assert!(
                !serde_json::to_string(request.request())
                    .unwrap()
                    .contains("seed")
            );
            String::from_utf8(engine_request_body(&request).to_vec()).unwrap()
        };
        assert_eq!(
            body_of("9223372036854775807"),
            r#"{"model":"fixture-model","seed":9223372036854775807,"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
        assert_eq!(
            body_of("0"),
            r#"{"model":"fixture-model","seed":0,"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
        assert_eq!(
            body_of("null"),
            r#"{"model":"fixture-model","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#
        );
        let node: eidola_common::chat_request::ChatCompletionRequest =
            serde_json::from_str(&body_of("42")).unwrap();
        assert_eq!(node.seed.map(|s| s.get()), Some(42));
    }

    /// A request for items reaches the node as it was priced: its members in
    /// their places and its items as sent, token lengths among them, the
    /// scalars as the gateway read them, its ceiling the one the hold was
    /// priced at, and its credentials not at all.
    #[test]
    fn a_request_for_items_reaches_the_node_as_priced() {
        let raw = r#"{"temperature":0.123456789,"credentials":[{"token":"t","refund_key":"k"}],
            "input":[{"content":"q","role":"user","type":"message"},
                     {"type":"reasoning","content":"ab","tokens":"BB","status":"incomplete"}],
            "model":"tag","max_output_tokens":null,"tools":[{"type":"function","name":"f",
            "parameters":{"zeta":1.0,"alpha":1e2}}],"tool_choice":"none","stop":["x"]}"#;
        let mut request =
            ValidatedItems::from_bytes(bytes::Bytes::from_static(raw.as_bytes())).unwrap();
        request.resolve_model("hash");
        request.default_completion_ceiling(Some(4_096));
        let body = engine_request_body(&request);
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            r#"{"temperature":0.12345679,"input":[{"content":"q","role":"user","type":"message"},{"type":"reasoning","content":"ab","tokens":"BB","status":"incomplete"}],"model":"hash","max_output_tokens":4096,"tools":[{"type":"function","name":"f","parameters":{"zeta":1.0,"alpha":100.0}}],"tool_choice":"none","stop":["x"]}"#
        );
        let node: eidola_common::items::Request = serde_json::from_slice(&body).unwrap();
        assert_eq!(node.prompt_tokens(), request.request().prompt_tokens());
        assert_eq!(node.max_output_tokens, Some(4_096));
    }

    /// The node receives the client's key order (a tool schema's property
    /// order is part of the prompt) with every scalar spelled as the pricing
    /// contract measured it: a long number spelling, an exponent, a trailing
    /// zero, an escaped string and whitespace all arrive in `serde_json`'s
    /// compact form.
    #[test]
    fn the_body_keeps_key_order_and_canonical_scalars() {
        let raw = r#"{ "stream_options":{"include_usage":false},
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",
              "properties":{"zeta":{"type":"number","default":1.0000000000000000000001},
                            "alpha":{"type":"integer","maximum":1e2,"description":"\u0041"}}}}}],
            "model":"fixture-model","messages":[{"role":"user","content":"hi","name":"z"}],
            "temperature":0.50,"stream":true,
            "cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE"}"#;
        let request =
            ValidatedRequest::from_bytes(bytes::Bytes::from_static(raw.as_bytes())).unwrap();
        let body = engine_request_body(&request);
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            r#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"zeta":{"type":"number","default":1.0},"alpha":{"type":"integer","maximum":100.0,"description":"A"}}}}}],"model":"fixture-model","messages":[{"role":"user","content":"hi","name":"z"}],"temperature":0.5,"stream":true,"stream_options":{"include_usage":true},"cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE"}"#
        );
        serde_json::from_slice::<ChatCompletionRequest>(&body).unwrap();
    }

    /// The forwarded body outgrows the client's by no more than the shared
    /// bound the gateway's body limit leaves below the node's: numbers are
    /// what grow when re-spelled, each to at most `RESPELLED_NUMBER_BYTES`,
    /// and a body at the value cap made of the numbers that grow most stays
    /// within `FORWARDED_BODY_GROWTH_BYTES`.
    #[test]
    fn forwarding_grows_a_body_within_the_shared_bound() {
        use eidola_common::engine_protocol::{
            FORWARDED_BODY_GROWTH_BYTES, MAX_REQUEST_JSON_VALUES, RESPELLED_NUMBER_BYTES,
        };
        for number in [
            "1e15",
            "-1e15",
            "1E2",
            "0",
            "-1.2345678901234567e-300",
            "1e-5",
        ] {
            let respelled =
                serde_json::to_string(&serde_json::from_str::<serde_json::Value>(number).unwrap())
                    .unwrap();
            assert!(respelled.len() <= RESPELLED_NUMBER_BYTES, "{respelled}");
        }
        let numbers = "1e15,".repeat(MAX_REQUEST_JSON_VALUES - 32);
        let raw = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":true,"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"enum":[{numbers}0]}}}}}}]}}"#
        );
        eidola_common::engine_protocol::check_request_json(raw.as_bytes()).unwrap();
        let mut request = ValidatedRequest::from_bytes(bytes::Bytes::from(raw.clone())).unwrap();
        request.resolve_model(&"a".repeat(64));
        request.default_completion_ceiling(Some(u64::from(u32::MAX)));
        let body = engine_request_body(&request);
        let growth = body.len() - raw.len();
        assert!(growth > 3 * 1024 * 1024, "the numbers grew: {growth}");
        assert!(growth <= FORWARDED_BODY_GROWTH_BYTES, "{growth}");

        let raw = format!(
            r#"{{"model":"m","input":[{{"type":"message","role":"user","content":"hi"}}],"tools":[{{"type":"function","name":"f","parameters":{{"enum":[{numbers}0]}}}}]}}"#
        );
        eidola_common::engine_protocol::check_request_json(raw.as_bytes()).unwrap();
        let mut request = ValidatedItems::from_bytes(bytes::Bytes::from(raw.clone())).unwrap();
        request.resolve_model(&"a".repeat(64));
        request.default_completion_ceiling(Some(u64::from(u32::MAX)));
        let growth = engine_request_body(&request).len() - raw.len();
        assert!(growth > 3 * 1024 * 1024, "the numbers grew: {growth}");
        assert!(growth <= FORWARDED_BODY_GROWTH_BYTES, "{growth}");
    }

    /// The member-merging rule written the obvious way (scan the members
    /// collected so far), as the reference the indexed implementation must
    /// reproduce byte for byte.
    fn reference(raw_members: &[(String, serde_json::Value)]) -> Vec<u8> {
        let mut members: Vec<(String, Vec<u8>)> = Vec::new();
        for (key, value) in raw_members {
            let text = serde_json::to_vec(value).unwrap();
            match members.iter_mut().find(|(k, _)| k == key) {
                Some((_, previous)) => *previous = text,
                None => members.push((key.clone(), text)),
            }
        }
        let mut out = b"{".to_vec();
        for (i, (key, text)) in members.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend(serde_json::to_vec(key).unwrap());
            out.push(b':');
            out.extend(text);
        }
        out.push(b'}');
        out
    }

    /// An object's members as written, duplicates included, and its JSON text.
    fn object_with_duplicates(n: usize, seed: u64) -> (Vec<(String, serde_json::Value)>, String) {
        let mut state = seed;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut members = Vec::new();
        for i in 0..n {
            // About one member in four repeats an earlier key.
            let key = if i > 0 && next() % 4 == 0 {
                format!("k{}", next() % i as u64)
            } else {
                format!("k{i}")
            };
            let value = match next() % 3 {
                0 => serde_json::json!(next() % 1000),
                1 => serde_json::json!(format!("v{}", next() % 97)),
                _ => serde_json::json!(1.5),
            };
            members.push((key, value));
        }
        let text = format!(
            "{{{}}}",
            members
                .iter()
                .map(|(k, v)| format!("{}:{}", serde_json::to_string(k).unwrap(), v))
                .collect::<Vec<_>>()
                .join(",")
        );
        (members, text)
    }

    fn canonical(text: &str) -> Vec<u8> {
        let value: Canonical = serde_json::from_str(text).unwrap();
        let mut out = Vec::new();
        value.write(&mut out);
        out
    }

    /// The indexed merge produces exactly what the scanning rule produces:
    /// same member order, first position, last value.
    #[test]
    fn indexed_member_merging_matches_the_scanning_rule() {
        for seed in 1..=50u64 {
            let (members, text) = object_with_duplicates(200, seed);
            assert_eq!(canonical(&text), reference(&members), "seed {seed}");
        }
    }

    /// Merging is linear in the number of members: a 200,000-member object
    /// with repeated keys canonicalizes well inside a bound a quadratic scan
    /// (about 10^10 key comparisons here) cannot meet.
    #[test]
    fn a_large_object_canonicalizes_in_linear_time() {
        let (members, text) = object_with_duplicates(200_000, 7);
        let started = std::time::Instant::now();
        let out = canonical(&text);
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "took {elapsed:?}"
        );
        let distinct = members
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<std::collections::HashSet<_>>()
            .len();
        let parsed: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed.len(), distinct);
    }

    /// The sampling values the strict type narrows reach the engine as the
    /// values the gateway parsed, never as the client's spelling.
    #[test]
    fn the_engine_receives_the_parsed_sampling_values() {
        // Every field the strict type narrows: the two `f32` sampling values,
        // spelled with more precision than an `f32` holds.
        let raw = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "temperature":0.123456789,"top_p":0.987654321012}"#;
        let request =
            ValidatedRequest::from_bytes(bytes::Bytes::from_static(raw.as_bytes())).unwrap();
        let engine: serde_json::Value =
            serde_json::from_slice(&engine_request_body(&request)).unwrap();
        // The typed request, serialized to bytes, read back.
        let typed: serde_json::Value =
            serde_json::from_slice(&serde_json::to_vec(request.request()).unwrap()).unwrap();
        for field in ["temperature", "top_p"] {
            assert_eq!(engine[field], typed[field], "{field}");
        }
        let text = String::from_utf8(engine_request_body(&request).to_vec()).unwrap();
        assert!(text.contains(&format!(
            "\"temperature\":{}",
            serde_json::to_string(&"0.123456789".parse::<f32>().unwrap()).unwrap()
        )));
        assert!(!text.contains("0.123456789,"), "{text}");
    }

    /// The bytes forwarded are the bytes priced: each forwarded tool schema
    /// and tool call is exactly as long as the pricing contract measured it,
    /// and the forwarded body prices to the same prompt tokens as the request
    /// the gateway charged for.
    #[test]
    fn a_continuation_reaches_the_engine_as_sent_and_priced() {
        let raw = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","reasoning_content":"weighing é","content":""}],
          "add_generation_prompt":false,"continue_final_message":"reasoning_content"}"#;
        let request =
            ValidatedRequest::from_bytes(bytes::Bytes::from_static(raw.as_bytes())).unwrap();
        let body = engine_request_body(&request);
        let forwarded: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(forwarded["add_generation_prompt"], false);
        assert_eq!(forwarded["continue_final_message"], "reasoning_content");
        assert_eq!(forwarded["messages"][1]["reasoning_content"], "weighing é");

        // The reasoning is priced on both sides of the hop, by the one walk.
        let priced = crate::charge::chargeable_prompt_tokens_for(request.request());
        let received =
            eidola_common::prompt_charge(forwarded["messages"].as_array().unwrap(), None);
        assert_eq!(received.chargeable_prompt_tokens(), priced);
        assert_eq!(
            received.total_content_bytes(),
            2 + "weighing é".len() as u64,
            "the reasoning's bytes are charged"
        );
    }

    #[test]
    fn the_engine_receives_exactly_what_was_priced() {
        let raw = r#"{"model":"m","messages":[
            {"role":"user","content":"\u0068i"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function",
              "function":{"name":"f","arguments":{"x":1.0000000000000000000001,"x":2E+0}}}]},
            {"role":"tool","tool_call_id":"c","content":"4"}],
          "tools":[{"type":"function","function":{"name":"f","parameters":{
            "properties":{"b":{"maximum":1.0000000000000000000001e0},"a":{"minimum":-0.0}}}}}]}"#;
        let request =
            ValidatedRequest::from_bytes(bytes::Bytes::from_static(raw.as_bytes())).unwrap();
        let body = engine_request_body(&request);

        // What the gateway priced, through its own pricing function.
        let priced = crate::charge::chargeable_prompt_tokens_for(request.request());
        // What the node receives, priced by the same contract.
        let forwarded: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let received = eidola_common::prompt_charge(
            forwarded["messages"].as_array().unwrap(),
            forwarded["tools"].as_array().map(Vec::as_slice),
        );
        assert_eq!(received.chargeable_prompt_tokens(), priced);

        // And byte for byte per measured entry: the text the node receives for
        // each tool and tool call is as long as its measure.
        #[derive(serde::Deserialize)]
        struct Raw<'a> {
            #[serde(borrow)]
            tools: Vec<&'a serde_json::value::RawValue>,
            #[serde(borrow)]
            messages: Vec<Message<'a>>,
        }
        #[derive(serde::Deserialize)]
        struct Message<'a> {
            #[serde(borrow, default)]
            tool_calls: Option<Vec<&'a serde_json::value::RawValue>>,
        }
        let sent: Raw<'_> = serde_json::from_slice(&body).unwrap();
        let measured = serde_json::to_value(request.request()).unwrap();
        for (text, value) in sent.tools.iter().zip(measured["tools"].as_array().unwrap()) {
            assert_eq!(
                text.get().len() as u64,
                eidola_common::json_text_bytes(value)
            );
        }
        let calls = sent.messages[1].tool_calls.as_ref().unwrap();
        let measured_calls = measured["messages"][1]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), measured_calls.len());
        for (text, value) in calls.iter().zip(measured_calls) {
            assert_eq!(
                text.get().len() as u64,
                eidola_common::json_text_bytes(value)
            );
        }
    }
}
