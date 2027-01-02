//! Shared client/server contract logic for eidola.
//!
//! This crate holds the small pieces of pure logic that MUST be bit-identical
//! on both sides of a contract boundary — the request a client sends and the
//! gateway and the inference node read, an ordered list of items, with its
//! stream events and what its prompt is priced as (`items`), the credit
//! arithmetic of a request's hold and charge ([`pricing`]), the chat
//! completion a client asks a backend that is not Eidola's for
//! ([`chat_completion_request_body`]), the
//! wire contract shared by clients, the gateway and the inference nodes
//! ([`engine_protocol`]: the prefix-cache key's shape and the weights
//! header, and the cadence a node's stream is framed at), which
//! conversations each prompt format renders ([`prompt_rules`]: a node refuses
//! by them before rendering, a client before paying) and the Python-semantics
//! JSON a node reads a request with and its rules decode by ([`py_json`]),
//! the traffic shape
//! of a streamed response, its writer and its reader ([`stream_shape`]), the
//! refund recovery key's wire form ([`refund_key`]), the public
//! calendar issuer key windows are checked against ([`issuer_calendar`]), the
//! `credentials` member a spend travels in and the ACT parameter `L` and
//! domain separator (`spend_credentials`, behind the `spend-credentials`
//! feature), the
//! platform-endorsements release tag grammar every reader of a vendored
//! release and `tinfoil-verifier` parse with ([`platform_release`]), how a
//! process reads its environment under `EIDOLA_ENV_PREFIX` ([`env`]: the
//! gateway, the billing binary and the inference node read theirs through it,
//! and an engine deployment's config is read under the prefix it declares),
//! and the embed-marker recognition rule shared between the
//! markdown editor's embed plugin and app-core's upstream quote expansion
//! ([`embed`]). It is intentionally lib-only and pure Rust, and its arithmetic
//! is float-free, so `eidola-app-core`, `eidola-server-gateway`,
//! `eidola-server-engine`, and tests can depend on it and compute identical
//! results on any platform. ([`py_json`] holds a JSON number as Python does, a
//! correctly rounded `f64` where the text has a fraction or exponent; it
//! computes nothing with one.)
//!
//! # The dependency rule
//!
//! What counts in a request's price, and how each part is measured, is as
//! much of the contract as the arithmetic, so this crate reads requests
//! itself and carries what that takes:
//!
//! > **A dependency is admissible here only if it is already in every
//! > consumer's graph and is required for contract fidelity.** Today that
//! > set is `serde_json`, plus `serde_yaml`, `serde` (derive) and
//! > `unsafe-libyaml` behind the optional `deployment` feature, `base64`
//! > and `serde` behind the optional `spend-credentials` feature, and
//! > `hmac`, `sha2` and `base64` behind the optional
//! > `issuance-authorization` feature, `serde`, `zeroize` and the
//! > `spend-credentials` set behind the optional `items` feature, and
//! > `utoipa` behind the optional `openapi` feature. Any addition needs the
//! > same argument written down.
//!
//! [`env`] adds no dependency (it is `std` alone), and belongs here because
//! how a prefix applies is a contract between a measured config and the code
//! that reads it: the node boots from its environment under the prefix, and
//! the engine-deployment grammar must read a config's names by the same rule,
//! or a pin could name a configuration the node reads differently.
//!
//! `serde_yaml` is optional: `deployment` is
//! enabled by the gateway's build and tests and by `measure-enclave`, the
//! readers of engine deployment configs, so the one deployment check
//! (`engine_deployment::deployment`) parses YAML once for both; `unsafe-libyaml`
//! is the parser `serde_yaml` is built on, read directly for its event stream.
//! `base64` and `serde` are optional on the same terms: `spend-credentials` is
//! enabled by the two sides of a request's `credentials` member, app-core and
//! the gateway, both of which depend on `base64 0.23` and `serde` (derive)
//! directly, so one function writes the padded base64url a Token travels as,
//! and one strict element type and one function refuse every other spelling.
//! `issuance-authorization` is enabled by the two sides of an issuance
//! authorization, the account service that makes one and the gateway that
//! honours it: one function computes the request digest both compare, and one
//! the message both authenticate. Both already carry `hmac 0.13` (the
//! gateway through `hkdf`, the account service through `eidola-billing`),
//! `sha2 0.11` and `base64 0.23`.
//! `items` is enabled by the request's three readers and writers, the
//! gateway, the inference node and app-core, each of which depends on `serde`
//! (derive), `zeroize 1` and `base64 0.23` itself: one type is the request
//! every one of them reads, so no reader can take a member another refuses.
//! `openapi` is enabled by the gateway alone, which publishes that type's
//! schema with `utoipa 6`, a dependency of its own.
//!
//! `serde_json` qualifies on both counts: every consumer (app-core, gateway,
//! inference node, gui; cli via app-core) already carries it, so admitting it
//! adds no code, no trust surface, and no compile time to any binary.
//!
//! # The prompt-hold pricing contract
//!
//! Each inference turn is paid with an anonymous credit token (ACT): the
//! client *holds* (spends) a worst-case charge estimate up front, the server
//! computes the actual charge from real token usage, and refunds the
//! difference. Content bytes and per-message allowances bound the chargeable
//! prompt count without tokenizing at the client or gateway. Both sides use
//! the same integer arithmetic in [`pricing`].
//!
//! `items::prompt_tokens` is the one count, over the request's typed items:
//! each item's text is priced by its UTF-8 bytes, at [`SAFE_COST_FACTOR_NUM`] /
//! [`SAFE_COST_FACTOR_DEN`] bytes a token, or by the token lengths it carries
//! where they are more; the tools by the JSON the model is shown; roles and
//! structure by [`PER_MESSAGE_TOKENS`] an item and [`PER_REQUEST_TOKENS`].
//! Capped at the model's context length ([`pricing::Prompt::counted`]), since
//! no engine computes a longer prompt, it is simultaneously:
//!
//! - **(a) the client's prompt-side hold bound**: every candidate rate
//!   schedule prices this whole count. The client holds the maximum complete
//!   candidate, including the output ceiling and fee;
//! - **(b) the server's pre-flight hold bound**: before calling upstream, the
//!   server recomputes that hold and rejects any spend that differs;
//! - **(c) the server's cap on charged prompt tokens**: the actual count, or
//!   the contract's where that is less. That capped real count also selects
//!   the settlement tier. A declared prefix instead bounds the prompt by its
//!   cached tokens plus new-token budget, while fixing the number of tokens
//!   priced at the cached rate.
//!
//! # Safety invariants
//!
//! - **Hold ≥ charge by construction.** Both sides compute the same function
//!   of the same request, and the server clamps its charged prompt tokens to
//!   the function's value. No under-allocation is possible.
//! - **A bounded undercount.** For any BPE tokenizer, actual tokens ≤ content
//!   bytes. The byte term charges at least `bytes / N` where
//!   `N = SAFE_COST_FACTOR_NUM / SAFE_COST_FACTOR_DEN`, so a prompt is never
//!   charged for fewer than `1 / N` of the tokens it can become: the
//!   worst-case actual/charged token ratio on the byte term is exactly `N`.
//!   A model's per-token price is set knowing that. Words a format adds to every
//!   prompt are in neither term: Muse Glimmer 1.5's own system message is about
//!   110 tokens, so a very short prompt of its is charged for fewer than it has.

pub mod architecture;
pub mod embed;
pub mod engine_deployment;
pub mod engine_protocol;
pub mod env;
#[cfg(feature = "issuance-authorization")]
pub mod issuance_authorization;
pub mod issuer_calendar;
#[cfg(feature = "items")]
pub mod items;
#[cfg(feature = "catalog")]
pub mod model_catalog;
pub mod model_reference;
#[cfg(feature = "deployment")]
pub mod platform_config;
pub mod platform_release;
pub mod pricing;
pub mod prompt_rules;
pub mod py_json;
pub mod refund_key;
#[cfg(feature = "spend-credentials")]
pub mod spend_credentials;
pub mod stream_shape;
#[cfg(any(test, feature = "test-fixtures"))]
pub mod test_fixtures;
pub mod time;
pub mod weights_manifest;

use serde_json::Value;

/// The OpenAI-compatible chat completion a client asks of a backend that is
/// not Eidola's: one the user configured, or the engine on the device.
///
/// Messages and tool schemas are raw JSON because tool payloads must pass
/// through unchanged. An empty `tools` slice omits the field. `include_usage`
/// only matters for a streaming request, whose `stream_options` it sets.
///
/// `continuation` asks the model to continue the final message rather than
/// answer it: it adds `"add_generation_prompt": false` and
/// `"continue_final_message"`, spelled
/// [`engine_protocol::ContinueField::wire_value`].
pub fn chat_completion_request_body(
    model: &str,
    messages: &[Value],
    max_completion_tokens: u32,
    tools: &[Value],
    stream: bool,
    include_usage: bool,
    continuation: Option<engine_protocol::ContinueField>,
) -> Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
    }
    if stream {
        body["stream"] = Value::Bool(true);
        if include_usage {
            body["stream_options"] = serde_json::json!({ "include_usage": true });
        }
    }
    if let Some(field) = continuation {
        body["add_generation_prompt"] = Value::Bool(false);
        body["continue_final_message"] = field.wire_value();
    }
    body
}

/// Numerator of the safe cost factor `N = NUM/DEN = 1.5`.
///
/// Kept as an integer ratio so client and server compute identically —
/// floats are forbidden in the formula. `N` bounds how far a prompt's charged
/// tokens can fall below its actual ones (see the crate docs).
pub const SAFE_COST_FACTOR_NUM: u64 = 3;

/// Denominator of the safe cost factor `N = NUM/DEN = 1.5`.
pub const SAFE_COST_FACTOR_DEN: u64 = 2;

/// Token allowance for each item, covering a prompt format's overhead for the
/// message it is part of (role markers, message BOS/EOS, scaffolding).
pub const PER_MESSAGE_TOKENS: u64 = 8;

/// Per-request token allowance, covering BOS/system-preamble slack.
pub const PER_REQUEST_TOKENS: u64 = 32;

/// The byte term of the pricing contract: the tokens `bytes` of content are
/// priced as. Exact for any `u64` (computed in `u128`), and at most `bytes`, so
/// it always fits.
#[cfg_attr(not(any(test, feature = "items")), allow(dead_code))]
const fn byte_tokens(bytes: u64) -> u64 {
    (bytes as u128 * SAFE_COST_FACTOR_DEN as u128).div_ceil(SAFE_COST_FACTOR_NUM as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_chat_completion_has_what_it_was_asked_for_and_nothing_else() {
        let messages = [json!({"role": "user", "content": "hi"})];
        let tools = [json!({"type": "function", "function": {"name": "f"}})];
        assert_eq!(
            chat_completion_request_body("m", &messages, 256, &[], false, true, None),
            json!({"model": "m", "messages": messages, "max_completion_tokens": 256})
        );
        let mut streamed = json!({
            "model": "m", "messages": messages, "max_completion_tokens": 256,
            "tools": tools, "stream": true, "stream_options": {"include_usage": true},
        });
        let built = |continuation| {
            chat_completion_request_body("m", &messages, 256, &tools, true, true, continuation)
        };
        assert_eq!(built(None), streamed);
        for field in [
            engine_protocol::ContinueField::Content,
            engine_protocol::ContinueField::ReasoningContent,
        ] {
            streamed["add_generation_prompt"] = json!(false);
            streamed["continue_final_message"] = field.wire_value();
            assert_eq!(built(Some(field)), streamed);
        }
    }

    #[test]
    fn bytes_are_priced_at_the_safe_factor_rounded_up() {
        for (bytes, tokens) in [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3), (300, 200)] {
            assert_eq!(byte_tokens(bytes), tokens, "{bytes}");
        }
        for bytes in [0, 1, 2, 3, 100, 12_345, 1_000_000, u64::MAX] {
            let tokens = byte_tokens(bytes);
            assert!(tokens <= bytes);
            assert!(
                u128::from(tokens) * u128::from(SAFE_COST_FACTOR_NUM)
                    >= u128::from(bytes) * u128::from(SAFE_COST_FACTOR_DEN),
                "{bytes}"
            );
        }
    }
}
