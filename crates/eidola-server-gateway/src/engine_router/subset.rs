//! The node's accepted subset, checked before any spend is verified.
//!
//! The gateway's request type is the node's (`eidola_common::items`), but a
//! node serves only part of what the type can say: its bounds on the items, the
//! tools, the stop sequences and the sampling, a continuation of an item that can
//! be continued, and the conversations and reasoning efforts its model's
//! prompt format renders. Both rules are `eidola_common`'s, the functions the
//! node itself refuses by ([`items::check`], [`items::check_prompt`],
//! [`prompt_rules::thinking`]), so the two sides cannot disagree, and the
//! gateway applies them before it verifies a spend: a request refused here was
//! never paid for, and cost the gateway no proof verification.
//!
//! Every refusal is a fixed message: nothing from the request is quoted, so
//! the error is log-safe as well as client-facing.

use eidola_common::architecture::Architecture;
use eidola_common::engine_protocol::{ToolChoice, check_request_json};
use eidola_common::items;
use eidola_common::prompt_rules::{self, Thinking};

use crate::engine_trust::protocol::ValidatedRequest;
use crate::error::ServerError;

fn refused(why: impl std::fmt::Display) -> ServerError {
    ServerError::BadRequest {
        message: why.to_string(),
    }
}

/// Refuse `request` unless an inference node accepts it.
pub fn check(request: &ValidatedRequest) -> Result<items::Subset, ServerError> {
    // The values string tool-call arguments encode count toward the body's
    // cap, as the node counts them.
    let values = check_request_json(request.raw()).map_err(refused)?.values;
    items::check(request.request(), values).map_err(|refusal| refused(refusal.error))
}

/// Refuse `request`, which [`check`] accepted as `subset`, unless a node
/// serving `architecture` renders it: its conversation
/// ([`items::check_prompt`]) and its reasoning effort
/// ([`prompt_rules::thinking`]).
///
/// The rules read the parsed request where it is, so the check holds no second
/// copy of the conversation: a body is read before any spend is verified,
/// within one read slot's memory
/// (`eidola_common::engine_deployment::read_slot_bytes`; measured by
/// `tests/parse_memory.rs`).
pub fn check_prompt(
    request: &ValidatedRequest,
    subset: &items::Subset,
    architecture: Architecture,
) -> Result<(), ServerError> {
    let sent = request.request();
    let shown = subset.tool_choice == ToolChoice::Auto;
    let format = architecture.prompt_format();
    items::check_prompt(
        format,
        &sent.input,
        sent.tools.as_deref().filter(|_| shown),
        subset.continuation,
    )
    .map_err(refused)?;
    prompt_rules::thinking(
        format,
        Thinking {
            reasoning_effort: sent.reasoning_effort,
            continuation: subset.continuation,
        },
    )
    .map(|_| ())
    .map_err(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASKS: &str = r#"{"type":"message","role":"user","content":"hi"}"#;

    fn holding(input: &str, extra: &str) -> ValidatedRequest {
        let text = format!(r#"{{"model":"m","input":[{input}]{extra}}}"#);
        ValidatedRequest::from_bytes(bytes::Bytes::from(text)).expect("the gateway accepts it")
    }

    fn request(extra: &str) -> ValidatedRequest {
        holding(ASKS, extra)
    }

    fn refusal(refused: Result<(), ServerError>) -> String {
        match refused {
            Err(ServerError::BadRequest { message }) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn on(request: &ValidatedRequest, architecture: Architecture) -> Result<(), ServerError> {
        check_prompt(request, &check(request)?, architecture)
    }

    /// Every request the gateway's type accepts but the node refuses is
    /// refused here, each with the node's reason.
    #[test]
    fn what_the_node_refuses_is_refused_before_routing() {
        let key = r#","cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE""#;
        let cases = [
            (r#","max_output_tokens":0"#.to_string(), "at least 1"),
            (r#","stop":["a","b","c","d","e"]"#.to_string(), "at most 4"),
            (r#","stop":"""#.to_string(), "must not be empty"),
            (format!(r#","stop":["{}"]"#, "x".repeat(257)), "256 bytes"),
            (r#","temperature":-0.5"#.to_string(), "temperature"),
            (r#","top_p":0"#.to_string(), "top_p"),
            (r#","top_p":1.5"#.to_string(), "top_p"),
            (
                r#","tools":[{"type":"function","name":"f","strict":true}]"#.to_string(),
                "structured outputs",
            ),
            (
                r#","cached_prefix":{"cached_tokens":256,"new_tokens":1}"#.to_string(),
                "cache_key",
            ),
            (
                format!(r#"{key},"cached_prefix":{{"cached_tokens":0,"new_tokens":1}}"#),
                "at least 1",
            ),
        ];
        for (extra, reason) in cases {
            let message = refusal(check(&request(&extra)).map(|_| ()));
            assert!(message.contains(reason), "{extra}: {message}");
        }
        assert!(refusal(check(&holding("", "")).map(|_| ())).contains("must not be empty"));
        // The values a call's `arguments` encode count toward the body's cap.
        let numbers = format!(
            "{{\\\"a\\\":[{}0]}}",
            "0,".repeat(eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES)
        );
        let call = format!(
            r#"{{"type":"function_call","call_id":"c","name":"f","arguments":"{numbers}"}}"#
        );
        assert!(refusal(check(&holding(&call, "")).map(|_| ())).contains("arguments"));
    }

    /// What the node accepts passes: its whole accepted shape, explicit nulls
    /// included.
    #[test]
    fn what_the_node_accepts_passes() {
        let long_stop = format!(r#","stop":["{}"]"#, "x".repeat(256));
        for extra in [
            "",
            r#","tool_choice":"auto","tools":[]"#,
            r#","tool_choice":"none""#,
            r#","tool_choice":null"#,
            r#","max_output_tokens":1"#,
            r#","max_output_tokens":null,"stop":null"#,
            r#","stop":"\n\n""#,
            r#","stop":["a","b","c","d"]"#,
            &long_stop,
            r#","temperature":0,"top_p":1"#,
            r#","temperature":2.5,"top_p":0.01"#,
            r#","cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE","cached_prefix":{"cached_tokens":1,"new_tokens":0}"#,
            r#","cached_prefix":null"#,
        ] {
            assert!(check(&request(extra)).is_ok(), "{extra}");
        }
        for input in [
            r#"{"type":"message","role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#,
            r#"{"type":"function_call","call_id":"c","name":"f","arguments":"{\"a\":[1,2]}"}"#,
        ] {
            assert!(check(&holding(input, "")).is_ok(), "{input}");
        }
    }

    /// A refusal never quotes the request.
    #[test]
    fn a_refusal_quotes_nothing_from_the_request() {
        let secret = "do-not-echo-this";
        let request = request(&format!(
            r#","tools":[{{"type":"function","name":"{secret}","strict":true}}]"#
        ));
        assert!(!check(&request).unwrap_err().to_string().contains(secret));
    }

    /// A conversation the model's prompt format does not render is refused,
    /// with the format's reason, and one it renders passes.
    #[test]
    fn what_the_format_refuses_is_refused() {
        let later_system = holding(
            &format!(r#"{ASKS},{{"type":"message","role":"system","content":"later"}},{ASKS}"#),
            "",
        );
        let message = refusal(on(&later_system, Architecture::Qwen35Dense2B));
        assert!(message.contains("system message only first"), "{message}");
        // Every format takes a stop sequence and any reasoning effort, but one that
        // always reasons.
        for architecture in Architecture::ALL {
            let taken = |extra| on(&request(extra), architecture).is_ok();
            for extra in ["", r#","stop":"x""#, r#","reasoning_effort":"low""#] {
                assert!(taken(extra), "{architecture:?} {extra}");
            }
            assert_eq!(
                taken(r#","reasoning_effort":"none""#),
                architecture.prompt_format().can_go_without_reasoning(),
                "{architecture:?}"
            );
        }
    }

    /// What Muse Glimmer 1.5's prompts cannot say is refused here, before any spend, and
    /// what an answer of its own left unfinished is not.
    #[test]
    fn what_muse_cannot_render_is_refused() {
        let muse = Architecture::MuseGlimmer15Dense30B;
        let tool = |name: &str| format!(r#","tools":[{{"type":"function","name":"{name}"}}]"#);
        let none = || r#","reasoning_effort":"none""#.to_string();
        let two = r#","tools":[{"type":"function","name":"n.f"},{"type":"function","namespace":"n","name":"f"}]"#;
        let call = |arguments: &str| {
            format!(
                r#"{ASKS},{{"type":"function_call","call_id":"c","name":"f","arguments":"{arguments}"}},{{"type":"function_call_output","call_id":"c","output":"r"}}"#
            )
        };
        let unfinished = format!(r#"{ASKS},{{"type":"unfinished","content":" to=f<|message|>"}}"#);
        for (input, extra, reason) in [
            (ASKS, none(), "low"),
            (ASKS, tool("self"), "its own"),
            (ASKS, tool("a b"), "one word"),
            (ASKS, two.to_string(), "the name of another"),
            (&call("[1]"), tool("f"), "encodes an object"),
            (&unfinished, none(), "low"),
        ] {
            let message = refusal(on(&holding(input, &extra), muse));
            assert!(message.contains(reason), "{input} {extra}: {message}");
        }
        for (input, extra) in [
            (ASKS, tool("f")),
            (ASKS, r#","reasoning_effort":"xhigh""#.to_string()),
            (&call(r#"{\"a\":1}"#), tool("f")),
            (&unfinished, tool("f")),
        ] {
            let taken = on(&holding(input, &extra), muse);
            assert!(taken.is_ok(), "{input} {extra}: {taken:?}");
        }
        for architecture in Architecture::ALL {
            let taken = on(&holding(&unfinished, ""), architecture).is_ok();
            let takes = architecture.prompt_format().continues_unfinished();
            assert_eq!(taken, takes, "{architecture:?}");
        }
    }

    /// A request that continues reasoning the model is told not to do is
    /// refused.
    #[test]
    fn reasoning_is_not_continued_where_none_is_asked_for() {
        let cut = format!(r#"{ASKS},{{"type":"reasoning","content":"r","status":"incomplete"}}"#);
        let asks = |extra| on(&holding(&cut, extra), Architecture::MimoV26Flash);
        assert!(asks("").is_ok());
        assert!(asks(r#","reasoning_effort":"none""#).is_err());
    }
}
