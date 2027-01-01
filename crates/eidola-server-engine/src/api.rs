//! The wire contract: the strict request the gateway forwards, and the response shapes.
//!
//! The request is `eidola_common::chat_request::ChatCompletionRequest`, the one type the
//! gateway reads its clients' requests with: unknown members are refused at every depth,
//! and the rules over a parsed request (`check_subset`) are the ones the gateway refuses
//! by before it verifies a spend. A node adds its own: every request asks for a stream with
//! `stream_options.include_usage`, the only answer this node gives, and carries no
//! `credentials` (the gateway's, never forwarded). Anything else is refused, so the
//! engine's own parameter surface is not reachable from outside. A continuation
//! (`continue_final_message`, with `add_generation_prompt: false`) is part of the subset:
//! its prompt ends inside the final assistant message, at the field it continues.
//!
//! The strict type only *validates* `messages` and `tools`. The prompt is rendered from
//! the same body parsed again by the chat crate's order-preserving JSON parser, because
//! `serde_json::Value` sorts object keys and rounds large integers, and the template
//! prints both (`eidola-engine-chat/AGENTS.md`).

pub use eidola_common::chat_request::ChatCompletionRequest;
use eidola_common::chat_request::{ReasoningEffort, check_subset};
use eidola_common::engine_protocol::{CachedPrefix, ContinueField, ToolChoice};
use eidola_engine::secret::CacheKey;
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_engine_chat::replay::TurnLengths;
use zeroize::Zeroize;

use crate::error::ApiError;

/// Most stop sequences a request may carry, and the longest one in UTF-8 bytes. Stop
/// sequences are delimiters (`"\n\n"`, `"Observation:"`, an end marker); Eidola's own
/// chat path sends none, and its local proxy relays only what a local caller sets. The
/// byte cap is far above any delimiter while bounding the matcher
/// (`pipeline::StopMatcher`, a pattern copy plus a `usize` table per byte, plus the
/// held-back text) to a few kilobytes per request, so a body cannot turn its 32 MiB into
/// hundreds of MiB of matcher state. Both live in `eidola_common::engine_protocol` with
/// the rest of the subset's rules, which the gateway applies before routing.
pub use eidola_common::engine_protocol::{MAX_STOP_BYTES, MAX_STOP_SEQUENCES};

// The shared rule refuses string arguments nested deeper than the chat formats decode
// (`check_tool_call_arguments`), so it must know their decoder's bound.
const _: () = assert!(
    chat_json::MAX_DEPTH == eidola_common::engine_protocol::MAX_ENCODED_JSON_DEPTH,
    "the shared depth bound of decoded arguments is the chat parser's"
);

/// A request that passed every check that needs no model: what the pipeline runs.
pub struct ValidRequest {
    /// `messages` and `tools`, key order and number spelling as sent.
    pub messages: Json,
    pub tools: Option<Json>,
    /// Whether tool calls are parsed out of the output (`tools` given and `tool_choice`
    /// not `"none"`).
    pub parse_tools: bool,
    pub max_completion_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// The client's `top_k` (0 for every token), or `None` for the model's default.
    pub top_k: Option<u32>,
    /// The client's `min_p`, or `None` for none.
    pub min_p: Option<f32>,
    /// The client's seed (`chat_request::Seed`), or `None` for a fresh random one. The
    /// struct's `Debug` prints none of its fields.
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub cache_key: Option<CacheKey>,
    /// The final message's field the prompt continues, or `None` for a new assistant
    /// turn.
    pub continuation: Option<ContinueField>,
    /// The declared cached prefix, checked against the tokenized prompt and then by the
    /// engine at admission.
    pub cached_prefix: Option<CachedPrefix>,
    /// `enable_thinking` and `reasoning_effort`, which the model's prompt format renders
    /// (`prompt_rules::thinking`).
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The token lengths of each of `messages`' assistant messages, in order, where the
    /// request has any (`eidola_engine_chat::replay`); a chat request has none.
    pub turns: Vec<TurnLengths>,
}

impl std::fmt::Debug for ValidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ValidRequest(<content>)")
    }
}

/// Parses and validates a request body for the model `model_id`. Refusals happen here,
/// before anything is rendered, tokenized or scheduled.
pub fn parse_request(body: &[u8], model_id: &str) -> Result<ValidRequest, ApiError> {
    // The value count and depth first, with nothing allocated: both parses below
    // allocate per value, and the host-memory budget per request counts at most
    // `MAX_REQUEST_JSON_VALUES` of them.
    let shape = eidola_common::engine_protocol::check_request_json(body)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let mut req: ChatCompletionRequest =
        serde_json::from_slice(body).map_err(ApiError::from_serde)?;
    if req.model != model_id {
        return Err(ApiError::ModelNotFound);
    }
    // Every answer is a stream carrying its usage, which is what the gateway bills by
    // and what bounds how long it waits on this node; it asks for one whatever its
    // own client asked for, so a request that does not is not the gateway's.
    if !req.stream || !req.stream_options.as_ref().is_some_and(|o| o.include_usage) {
        return Err(ApiError::invalid(STREAM_REQUIRED));
    }
    // The spends paid the gateway; one that reaches a node was not sent by it.
    if req.credentials.is_some() {
        return Err(ApiError::invalid(NO_CREDENTIALS));
    }
    // The subset's rules, by the function the gateway refuses with before any spend.
    let subset = check_subset(&req, shape.values)
        .map_err(|refusal| ApiError::invalid(refusal.error.to_string()))?;
    // The shared key type scrubs itself whenever it is dropped, an early return
    // included; its bytes become the engine's own scrubbed key here.
    let cache_key = req.cache_key.take().map(|key| {
        let mut bytes = *key.as_bytes();
        CacheKey::from_buffer(&mut bytes)
    });
    let tools_given = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    // "none" is honoured by not showing the model any tools (below), so there is
    // nothing to parse either.
    let parse_tools = subset.tool_choice == ToolChoice::Auto && tools_given;
    let tool_choice = subset.tool_choice;
    let continuation = subset.continuation;
    let cached_prefix: Option<CachedPrefix> = req.cached_prefix.map(|p| p.0);
    let stop = req.stop.take().map(|s| s.into_vec()).unwrap_or_default();
    // The strict tree has said all it can: it is dropped before the second parse, so the
    // two trees are never held at once.
    let (max_completion_tokens, temperature, top_p, top_k, min_p, seed) = (
        req.max_completion_tokens,
        req.temperature,
        req.top_p,
        req.top_k.map(|k| k.get()),
        req.min_p,
        req.seed.map(|s| s.get()),
    );
    let (enable_thinking, reasoning_effort) = (req.enable_thinking, req.reasoning_effort);
    drop(req);

    // The same body, parsed order-preserving for the template.
    let text = std::str::from_utf8(body).map_err(|_| ApiError::invalid("body is not UTF-8"))?;
    let mut doc =
        chat_json::parse(text).map_err(|_| ApiError::invalid("body is not valid JSON"))?;
    let mut take = |key: &str| -> Option<Json> {
        let Json::Object(fields) = &mut doc else {
            return None;
        };
        let i = fields.iter().position(|(k, _)| k == key)?;
        Some(fields.swap_remove(i).1)
    };
    let messages = take("messages").expect("validated above");
    let tools = take("tools").filter(|t| !matches!(t, Json::Null));
    // `tool_choice: "none"` renders the prompt without the tool definitions, so the model
    // is never offered a tool it may not call (this changes the prompt, and with it the
    // reusable cache prefix, relative to the same request under "auto").
    let tools = if tool_choice == ToolChoice::None {
        None
    } else {
        tools
    };
    if let Some(Json::Str(mut s)) = take("cache_key") {
        s.zeroize();
    }

    Ok(ValidRequest {
        messages,
        tools,
        parse_tools,
        max_completion_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        seed,
        stop,
        cache_key,
        continuation,
        cached_prefix,
        enable_thinking,
        reasoning_effort,
        turns: Vec::new(),
    })
}

const STREAM_REQUIRED: &str =
    "this node answers only a stream: stream must be true, with stream_options.include_usage";

const NO_CREDENTIALS: &str = "a node takes no credentials: they pay the gateway";

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

    fn body(extra: &str) -> String {
        format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":true,"stream_options":{{"include_usage":true}}{extra}}}"#
        )
    }

    /// A field after `cache_key` failing to parse refuses the request as invalid (the
    /// shared key type scrubs its text and bytes whenever it is dropped).
    #[test]
    fn a_failure_after_the_cache_key_is_invalid() {
        for body in [
            format!(r#"{{"cache_key":"{KEY}","model":5}}"#),
            format!(r#"{{"cache_key":"{KEY}","unknown":1}}"#),
            format!(r#"{{"cache_key":"{KEY}","messages":[{{"role":"nobody"}}]}}"#),
            format!(r#"{{"cache_key":"{KEY}","cache_key":"{KEY}"}}"#),
        ] {
            let e = parse_request(body.as_bytes(), "m").unwrap_err();
            assert!(matches!(e, ApiError::InvalidRequest(_)), "{body}: {e}");
        }
    }

    #[test]
    fn a_decoded_cache_key_reaches_the_request() {
        let req = parse_request(body(&format!(r#","cache_key":"{KEY}""#)).as_bytes(), "m").unwrap();
        assert!(req.cache_key.is_some());
        for bad in ["AAAA", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB"] {
            let e = parse_request(body(&format!(r#","cache_key":"{bad}""#)).as_bytes(), "m");
            assert!(matches!(e, Err(ApiError::InvalidRequest(_))), "{bad}");
        }
    }

    /// The gateway never forwards the spends that paid it, so a node refuses a request
    /// that carries any, and every member at any depth the shared type does not name.
    #[test]
    fn credentials_and_unknown_members_are_refused() {
        let refund_key = "ab".repeat(32);
        for extra in [
            format!(r#","credentials":[{{"token":"AAAA","refund_key":"{refund_key}"}}]"#),
            r#","credentials":[]"#.to_string(),
            r#","seed":-1"#.to_string(),
            r#","n":1"#.to_string(),
            r#","tools":[{"type":"function","function":{"name":"f"},"x":1}]"#.to_string(),
            r#","tools":[{"type":"function","function":{"name":"f","strict":true}}]"#.to_string(),
            r#","stream_options":{"include_usage":true,"x":1}"#.to_string(),
        ] {
            let e = parse_request(body(&extra).as_bytes(), "m");
            assert!(matches!(e, Err(ApiError::InvalidRequest(_))), "{extra}");
        }
        let call = r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","index":0,"function":{"name":"f","arguments":"{}"}}]}"#;
        let text = body("").replace(
            r#"{"role":"user","content":"hi"}"#,
            &format!(r#"{{"role":"user","content":"hi"}},{call}"#),
        );
        assert!(parse_request(text.as_bytes(), "m").is_err());
    }

    /// A seed reaches the pipeline as the integer sent; none asks for a random one.
    #[test]
    fn a_seed_reaches_the_request() {
        let req = parse_request(body(r#","seed":9223372036854775807"#).as_bytes(), "m").unwrap();
        assert_eq!(req.seed, Some(i64::MAX as u64));
        assert_eq!(parse_request(body("").as_bytes(), "m").unwrap().seed, None);
        let null = parse_request(body(r#","seed":null"#).as_bytes(), "m").unwrap();
        assert_eq!(null.seed, None);
    }

    /// `top_k` and `min_p` reach the pipeline as sent, `top_k` -1 as 0 (every token);
    /// none leaves each to the model's default.
    #[test]
    fn top_k_and_min_p_reach_the_request() {
        let req = parse_request(body(r#","top_k":7,"min_p":0.25"#).as_bytes(), "m").unwrap();
        assert_eq!((req.top_k, req.min_p), (Some(7), Some(0.25)));
        let req = parse_request(body(r#","top_k":-1,"min_p":0"#).as_bytes(), "m").unwrap();
        assert_eq!((req.top_k, req.min_p), (Some(0), Some(0.0)));
        let req = parse_request(body(r#","top_k":null,"min_p":null"#).as_bytes(), "m").unwrap();
        assert_eq!((req.top_k, req.min_p), (None, None));
        let req = parse_request(body("").as_bytes(), "m").unwrap();
        assert_eq!((req.top_k, req.min_p), (None, None));
        for refused in [r#","top_k":-2"#, r#","top_k":4.5"#, r#","min_p":1.5"#] {
            assert!(
                parse_request(body(refused).as_bytes(), "m").is_err(),
                "{refused}"
            );
        }
    }

    /// The shared sampling rule, which the gateway refuses by before any
    /// spend, refuses exactly what the engine's own sampler would.
    #[test]
    fn the_shared_sampling_rule_is_the_samplers() {
        let values = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            0.5,
            1.0,
            1.0 + f32::EPSILON,
            2.0,
        ];
        for temperature in values {
            for top_p in values {
                for min_p in values {
                    let shared = eidola_common::engine_protocol::check_sampling(
                        Some(temperature),
                        Some(top_p),
                        Some(min_p),
                    )
                    .is_ok();
                    let sampler = eidola_engine::sampling::SamplingParams::new(
                        temperature,
                        0,
                        top_p,
                        min_p,
                        0,
                    )
                    .is_ok();
                    assert_eq!(
                        shared, sampler,
                        "temperature {temperature}, top_p {top_p}, min_p {min_p}"
                    );
                }
            }
        }
        // Every `top_k` the request type reads, the sampler takes.
        for top_k in [0, 1, u32::MAX] {
            assert!(eidola_engine::sampling::SamplingParams::new(1.0, top_k, 1.0, 0.0, 0).is_ok());
        }
    }

    /// A body the gateway padded to its size bucket (`engine_wire_body`; trailing
    /// spaces to `stream_shape::request_bucket`) reads as the body it pads.
    #[test]
    fn a_padded_body_reads_as_the_body_it_pads() {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"b":1,"a":2}}}}}}],"max_completion_tokens":16,"stream":true,"stream_options":{{"include_usage":true}},"cache_key":"{KEY}"}}"#
        );
        let size = eidola_common::stream_shape::request_bucket(
            body.len(),
            eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES,
        );
        let mut padded = body.clone().into_bytes();
        padded.resize(size, b' ');
        assert!(padded.len() > body.len());

        let plain = parse_request(body.as_bytes(), "m").unwrap();
        let read = parse_request(&padded, "m").unwrap();
        assert_eq!(read.messages, plain.messages);
        assert_eq!(read.tools, plain.tools);
        assert_eq!(read.max_completion_tokens, plain.max_completion_tokens);
        assert_eq!(read.cache_key.is_some(), plain.cache_key.is_some());
    }
}
