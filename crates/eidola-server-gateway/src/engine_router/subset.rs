//! The node's accepted subset, checked before any spend is verified.
//!
//! The gateway's request type is the node's (`eidola_common::chat_request`),
//! but a node serves only part of what the type can say: text, `tool_choice`
//! `auto` or `none`, its stop and sampling bounds, a continuation of a final
//! message that can be continued, and the conversations and thinking settings
//! its model's prompt format renders. Both rules are `eidola_common`'s, the
//! functions the node itself refuses by
//! ([`eidola_common::chat_request::check_subset`],
//! [`eidola_common::prompt_rules::check`], [`eidola_common::prompt_rules::thinking`]),
//! so the two sides cannot disagree,
//! and the gateway applies them before it verifies a spend: a request refused
//! here was never paid for, and cost the gateway no proof verification.
//!
//! Every refusal is a fixed message: nothing from the request is quoted, so
//! the error is log-safe as well as client-facing.

use eidola_common::architecture::Architecture;
use eidola_common::chat_request::{
    ContentPart, ImageUrl, Message, MessageContent, Tool, ToolCall, check_subset,
};
use eidola_common::engine_protocol::{ToolChoice, check_request_json};
use eidola_common::items;
use eidola_common::prompt_rules::{self, Conversation, Thinking};
use serde_json::Value;

use crate::engine_trust::protocol::{ValidatedItems, ValidatedRequest};
use crate::error::ServerError;

/// Refuse `request` unless an inference node accepts it.
pub fn check(request: &ValidatedRequest) -> Result<(), ServerError> {
    // The values string tool-call arguments encode count toward the body's
    // cap, as the node counts them.
    let values = check_request_json(request.raw())
        .map_err(|e| ServerError::BadRequest {
            message: e.to_string(),
        })?
        .values;
    check_subset(request.request(), values)
        .map(|_| ())
        .map_err(|refusal| ServerError::BadRequest {
            message: refusal.error.to_string(),
        })
}

/// Refuse `request` unless a node serving `architecture` renders it: its
/// conversation ([`prompt_rules::check`]) and its thinking setting
/// ([`prompt_rules::thinking`]).
///
/// The rules read the conversation as the node does: a member sent as an
/// explicit `null` is not one left out, which the parsed request cannot tell
/// apart, so which members each message sends, and which as `null`, is read
/// from the bytes. Their values are the parsed request's own, **lent** to the
/// rules (moved into the conversation they read and back), so the check holds
/// no second copy of the conversation: a body is read before any spend is
/// verified, within one read slot's memory
/// (`eidola_common::engine_deployment::read_slot_bytes`; measured by
/// `tests/parse_memory.rs`).
pub fn check_prompt(
    request: &mut ValidatedRequest,
    architecture: Architecture,
) -> Result<(), ServerError> {
    #[derive(serde::Deserialize)]
    struct Body {
        messages: Vec<Members>,
    }
    let unreadable = || ServerError::BadRequest {
        message: "the request body could not be read".to_string(),
    };
    let sent: Body = serde_json::from_slice(request.raw()).map_err(|_| unreadable())?;
    let parsed = request.request_mut();
    if sent.messages.len() != parsed.messages.len() {
        return Err(unreadable());
    }
    let continuation = check_subset(parsed, 0)
        .map_err(|refusal| ServerError::BadRequest {
            message: refusal.error.to_string(),
        })?
        .continuation;
    let shown = parsed
        .tool_choice
        .as_ref()
        .is_none_or(|c| c.0.as_str() != Some("none"));

    let messages: Vec<Value> = parsed
        .messages
        .iter_mut()
        .zip(&sent.messages)
        .map(|(message, members)| lend_message(message, members))
        .collect();
    let tools = parsed
        .tools
        .take()
        .map(|tools| Value::Array(tools.into_iter().map(|tool| tool.0).collect()));
    let checked = prompt_rules::check(
        architecture.prompt_format(),
        &Conversation {
            messages: &messages,
            tools: tools.as_ref().filter(|_| shown),
            continuation,
        },
    );
    // Every member lent is returned before anything else is read.
    for (message, value) in parsed.messages.iter_mut().zip(messages) {
        return_message(message, value);
    }
    if let Some(Value::Array(tools)) = tools {
        parsed.tools = Some(tools.into_iter().map(Tool).collect());
    }
    checked
        .and_then(|()| {
            prompt_rules::thinking(
                architecture.prompt_format(),
                Thinking {
                    enable_thinking: parsed.enable_thinking,
                    reasoning_effort: parsed.reasoning_effort,
                    continuation,
                },
            )
        })
        .map(|_| ())
        .map_err(|refusal| ServerError::BadRequest {
            message: refusal.to_string(),
        })
}

/// [`check`] for a request of items: refuse it unless an inference node
/// accepts it.
pub fn check_items(request: &ValidatedItems) -> Result<items::Subset, ServerError> {
    let values = check_request_json(request.raw())
        .map_err(|e| ServerError::BadRequest {
            message: e.to_string(),
        })?
        .values;
    items::check(request.request(), values).map_err(|refusal| ServerError::BadRequest {
        message: refusal.error.to_string(),
    })
}

/// [`check_prompt`] for a request of items. Their type keeps every
/// distinction the rules read, so nothing is read from the bytes again.
pub fn check_items_prompt(
    request: &ValidatedItems,
    architecture: Architecture,
) -> Result<(), ServerError> {
    let refused = |message: String| ServerError::BadRequest { message };
    let subset = check_items(request)?;
    let sent = request.request();
    let shown = subset.tool_choice == ToolChoice::Auto;
    let format = architecture.prompt_format();
    items::check_prompt(
        format,
        &sent.input,
        sent.tools.as_deref().filter(|_| shown),
        subset.continuation,
    )
    .map_err(|refusal| refused(refusal.to_string()))?;
    prompt_rules::thinking(
        format,
        Thinking {
            enable_thinking: None,
            reasoning_effort: sent.reasoning_effort,
            continuation: subset.continuation,
        },
    )
    .map(|_| ())
    .map_err(|refusal| refused(refusal.to_string()))
}

/// A message's members as the bytes send them: each name, and whether its
/// value is `null`. Nothing of a value is kept.
struct Members(Vec<(String, bool)>);

impl<'de> serde::Deserialize<'de> for Members {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> serde::de::Visitor<'de> for Visit {
            type Value = Members;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a message")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Members, A::Error> {
                let mut members = Vec::new();
                while let Some(name) = map.next_key::<String>()? {
                    let value = map.next_value::<Option<serde::de::IgnoredAny>>()?;
                    members.push((name, value.is_none()));
                }
                Ok(Members(members))
            }
        }
        deserializer.deserialize_map(Visit)
    }
}

/// `message`'s members moved into the object the bytes sent, `null` where
/// they sent `null`.
fn lend_message(message: &mut Message, members: &Members) -> Value {
    let mut object = serde_json::Map::new();
    for (name, null) in &members.0 {
        let value = if *null {
            Value::Null
        } else {
            match name.as_str() {
                "role" => serde_json::to_value(message.role).unwrap_or(Value::Null),
                "content" => message
                    .content
                    .take()
                    .map_or(Value::Null, content_into_value),
                "name" => message.name.take().map_or(Value::Null, Value::String),
                "tool_calls" => message.tool_calls.take().map_or(Value::Null, |calls| {
                    Value::Array(calls.into_iter().map(|call| call.0).collect())
                }),
                "tool_call_id" => message
                    .tool_call_id
                    .take()
                    .map_or(Value::Null, Value::String),
                "reasoning_content" => message
                    .reasoning_content
                    .take()
                    .map_or(Value::Null, Value::String),
                // The strict type names every member a message may send.
                _ => Value::Null,
            }
        };
        object.insert(name.clone(), value);
    }
    Value::Object(object)
}

/// What [`lend_message`] took from `message`, given back.
fn return_message(message: &mut Message, value: Value) {
    let Value::Object(object) = value else {
        return;
    };
    for (name, value) in object {
        let text = |value: Value| match value {
            Value::String(text) => Some(text),
            _ => None,
        };
        match name.as_str() {
            "content" => message.content = content_from_value(value),
            "name" => message.name = text(value),
            "tool_calls" => {
                if let Value::Array(calls) = value {
                    message.tool_calls = Some(calls.into_iter().map(ToolCall).collect());
                }
            }
            "tool_call_id" => message.tool_call_id = text(value),
            "reasoning_content" => message.reasoning_content = text(value),
            _ => {}
        }
    }
}

fn content_into_value(content: MessageContent) -> Value {
    match content {
        MessageContent::Text(text) => Value::String(text),
        MessageContent::Parts(parts) => Value::Array(
            parts
                .into_iter()
                .map(|part| match part {
                    ContentPart::Text { text } => {
                        let mut object = serde_json::Map::new();
                        object.insert("type".into(), Value::String("text".into()));
                        object.insert("text".into(), Value::String(text));
                        Value::Object(object)
                    }
                    image => serde_json::to_value(image).unwrap_or(Value::Null),
                })
                .collect(),
        ),
    }
}

fn content_from_value(value: Value) -> Option<MessageContent> {
    match value {
        Value::String(text) => Some(MessageContent::Text(text)),
        Value::Array(parts) => Some(MessageContent::Parts(
            parts
                .into_iter()
                .filter_map(|part| {
                    let Value::Object(mut object) = part else {
                        return None;
                    };
                    let text = |value: Option<Value>| match value {
                        Some(Value::String(text)) => Some(text),
                        _ => None,
                    };
                    if object.get("type").and_then(Value::as_str) == Some("text") {
                        return text(object.remove("text")).map(|text| ContentPart::Text { text });
                    }
                    let Some(Value::Object(mut image)) = object.remove("image_url") else {
                        return None;
                    };
                    Some(ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: text(image.remove("url"))?,
                            detail: text(image.remove("detail")),
                        },
                    })
                })
                .collect(),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(extra: &str, content: &str) -> ValidatedRequest {
        let text =
            format!(r#"{{"model":"m","messages":[{{"role":"user","content":{content}}}]{extra}}}"#);
        ValidatedRequest::from_bytes(bytes::Bytes::from(text)).expect("the gateway accepts it")
    }

    fn refusal(request: &ValidatedRequest) -> String {
        match check(request) {
            Err(ServerError::BadRequest { message }) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// Every request the gateway's type accepts but the node refuses is
    /// refused here, each with the node's reason.
    #[test]
    fn what_the_node_refuses_is_refused_before_routing() {
        let cases: &[(&str, &str, &str)] = &[
            (r#","tool_choice":"required""#, r#""hi""#, "tool_choice"),
            (
                r#","tool_choice":{"type":"function","function":{"name":"f"}}"#,
                r#""hi""#,
                "tool_choice",
            ),
            (r#","max_completion_tokens":0"#, r#""hi""#, "at least 1"),
            (r#","stop":["a","b","c","d","e"]"#, r#""hi""#, "at most 4"),
            (r#","stop":"""#, r#""hi""#, "must not be empty"),
            (r#","temperature":-0.5"#, r#""hi""#, "temperature"),
            (r#","top_p":0"#, r#""hi""#, "top_p"),
            (r#","top_p":1.5"#, r#""hi""#, "top_p"),
            (
                "",
                r#"[{"type":"image_url","image_url":{"url":"https://x"}}]"#,
                "text only",
            ),
            (
                r#","tools":[{"type":"function","function":{"name":"f","strict":true}}]"#,
                r#""hi""#,
                "structured outputs",
            ),
        ];
        for (extra, content, reason) in cases {
            let message = refusal(&request(extra, content));
            assert!(message.contains(reason), "{extra} {content}: {message}");
        }
        // A temperature beyond f32's range is read by serde_json as infinity,
        // which `check` refuses, unless serde_json's `float_roundtrip` is on
        // (another crate in the build may enable it), when the type refuses
        // it instead. Either way it never reaches routing.
        let text =
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1e39}"#;
        if let Ok(request) = ValidatedRequest::from_bytes(bytes::Bytes::from(text)) {
            assert!(refusal(&request).contains("temperature"));
        }
        let prefix = r#","cached_prefix":{"cached_tokens":256,"new_tokens":1}"#;
        assert!(refusal(&request(prefix, r#""hi""#)).contains("cache_key"));
        let key = r#","cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE""#;
        let empty = format!(r#"{key},"cached_prefix":{{"cached_tokens":0,"new_tokens":1}}"#);
        assert!(refusal(&request(&empty, r#""hi""#)).contains("at least 1"));
        let long_stop = format!(r#","stop":["{}"]"#, "x".repeat(257));
        assert!(refusal(&request(&long_stop, r#""hi""#)).contains("256 bytes"));
        let empty = ValidatedRequest::from_bytes(bytes::Bytes::from_static(
            br#"{"model":"m","messages":[]}"#,
        ))
        .unwrap();
        assert!(refusal(&empty).contains("must not be empty"));
        // The values a string tool-call `arguments` encodes count toward the
        // body's cap.
        let numbers = format!(
            "{{\\\"a\\\":[{}0]}}",
            "0,".repeat(eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES)
        );
        let call = format!(
            r#"[{{"role":"assistant","tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":"{numbers}"}}}}]}}]"#
        );
        let text = format!(r#"{{"model":"m","messages":{call}}}"#);
        let request = ValidatedRequest::from_bytes(bytes::Bytes::from(text)).unwrap();
        assert!(refusal(&request).contains("string arguments"));
    }

    /// What the node accepts passes: its whole accepted shape, explicit nulls
    /// included.
    #[test]
    fn what_the_node_accepts_passes() {
        let accepted: &[(&str, &str)] = &[
            ("", r#""hi""#),
            ("", "null"),
            (
                "",
                r#"[{"type":"text","text":"a"},{"type":"text","text":"b"}]"#,
            ),
            (r#","tool_choice":"auto","tools":[]"#, r#""hi""#),
            (r#","tool_choice":"none""#, r#""hi""#),
            (r#","tool_choice":null"#, r#""hi""#),
            (r#","max_completion_tokens":1"#, r#""hi""#),
            (r#","max_completion_tokens":null,"stop":null"#, r#""hi""#),
            (r#","stop":"\n\n""#, r#""hi""#),
            (r#","stop":["a","b","c","d"]"#, r#""hi""#),
            (r#","temperature":0,"top_p":1"#, r#""hi""#),
            (r#","temperature":2.5,"top_p":0.01"#, r#""hi""#),
            (
                r#","cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE","cached_prefix":{"cached_tokens":1,"new_tokens":0}"#,
                r#""hi""#,
            ),
            (r#","cached_prefix":null"#, r#""hi""#),
            (
                r#","stream":true,"stream_options":{"include_usage":false}"#,
                r#""hi""#,
            ),
        ];
        let call = r#"{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":[1,2]}"}}]}"#;
        let text = format!(r#"{{"model":"m","messages":[{call}]}}"#);
        let history = ValidatedRequest::from_bytes(bytes::Bytes::from(text)).unwrap();
        assert!(check(&history).is_ok());
        for (extra, content) in accepted {
            let request = request(extra, content);
            assert!(check(&request).is_ok(), "{extra} {content}");
        }
        let at_cap = format!(r#","stop":["{}"]"#, "x".repeat(256));
        assert!(check(&request(&at_cap, r#""hi""#)).is_ok());
    }

    /// A key a part does not name never reaches the subset: the type refuses
    /// it, before anything else reads the request.
    #[test]
    fn a_part_with_an_unknown_key_is_refused_by_the_type() {
        let text = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a","image":"x"}]}]}"#;
        assert!(ValidatedRequest::from_bytes(bytes::Bytes::from(text)).is_err());
    }

    /// A refusal never quotes the request.
    #[test]
    fn a_refusal_quotes_nothing_from_the_request() {
        let secret = "do-not-echo-this";
        let request = request(
            &format!(
                r#","tools":[{{"type":"function","function":{{"name":"{secret}","strict":true}}}}]"#
            ),
            &format!(r#"[{{"type":"image_url","image_url":{{"url":"{secret}"}}}}]"#),
        );
        assert!(!refusal(&request).contains(secret));
        assert!(!check(&request).unwrap_err().to_string().contains(secret));
    }

    /// A conversation the model's prompt format does not render is refused,
    /// with the format's reason, and one it renders passes.
    #[test]
    fn what_the_format_refuses_is_refused() {
        let mut later_system = request(
            "",
            r#""hi"},{"role":"system","content":"later"},{"role":"user","content":"again""#,
        );
        let message = match check_prompt(&mut later_system, Architecture::Qwen35Dense2B) {
            Err(ServerError::BadRequest { message }) => message,
            other => panic!("{other:?}"),
        };
        assert!(message.contains("system message only first"), "{message}");
        assert!(check_prompt(&mut request("", r#""hi""#), Architecture::Qwen35Dense2B).is_ok());
        // Every format honors a stop sequence.
        for architecture in Architecture::ALL {
            let mut stop = request(r#","stop":"x""#, r#""hi""#);
            assert!(
                check_prompt(&mut stop, architecture).is_ok(),
                "{architecture:?}"
            );
        }
    }

    /// A thinking setting is held to the same rule: one every format renders
    /// passes, and one whose members disagree is refused, on every model.
    #[test]
    fn a_thinking_setting_is_held_to_the_format() {
        for architecture in Architecture::ALL {
            let mut omitted = request("", r#""hi""#);
            assert!(check_prompt(&mut omitted, architecture).is_ok());
            let mut enabled = request(r#","enable_thinking":true"#, r#""hi""#);
            assert!(check_prompt(&mut enabled, architecture).is_ok());
            let mut disabled = request(r#","enable_thinking":false"#, r#""hi""#);
            assert!(check_prompt(&mut disabled, architecture).is_ok());
            let mut none = request(r#","reasoning_effort":"none""#, r#""hi""#);
            assert!(check_prompt(&mut none, architecture).is_ok());
            let mut low = request(r#","reasoning_effort":"low""#, r#""hi""#);
            assert!(check_prompt(&mut low, architecture).is_ok());
            let mut both = request(
                r#","reasoning_effort":"low","enable_thinking":false"#,
                r#""hi""#,
            );
            let message = match check_prompt(&mut both, architecture) {
                Err(ServerError::BadRequest { message }) => message,
                other => panic!("{other:?}"),
            };
            assert!(message.contains("disagree"), "{message}");
            let mut conflict_on = request(
                r#","reasoning_effort":"none","enable_thinking":true"#,
                r#""hi""#,
            );
            let message = match check_prompt(&mut conflict_on, architecture) {
                Err(ServerError::BadRequest { message }) => message,
                other => panic!("{other:?}"),
            };
            assert!(message.contains("disagree"), "{message}");
        }
        let mut off = request(
            r#","reasoning_effort":"none","add_generation_prompt":false,"continue_final_message":"reasoning_content""#,
            r#""hi"},{"role":"assistant","reasoning_content":"r""#,
        );
        assert!(check_prompt(&mut off, Architecture::MimoV26Flash).is_err());
    }

    /// What the rules read is the request's own members, lent and given
    /// back: the request reads as it did, whatever they decide, and a member
    /// sent as `null` reaches them as `null`.
    #[test]
    fn the_rules_are_lent_the_request_and_give_it_back() {
        let body = r#"{"model":"m","messages":[
            {"role":"system","content":"s","name":"n"},
            {"role":"user","content":[{"type":"text","text":"q"}]},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"c","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]},
            {"role":"tool","tool_call_id":"c","content":"r"},
            {"role":"user","content":null},
            {"role":"assistant","content":"so","reasoning_content":"far"}],
            "tools":[{"type":"function","function":{"name":"f","parameters":{"b":null}}}],
            "add_generation_prompt":false,"continue_final_message":"content"}"#;
        for architecture in Architecture::ALL {
            let mut validated =
                ValidatedRequest::from_bytes(bytes::Bytes::from(body)).expect("the type reads it");
            let before = serde_json::to_string(validated.request()).unwrap();
            let _ = check_prompt(&mut validated, architecture);
            assert_eq!(serde_json::to_string(validated.request()).unwrap(), before);
        }
        // `content: null` on a user message is refused by a format that
        // takes none, and an absent one is not.
        let null = request("", "null");
        let absent = ValidatedRequest::from_bytes(bytes::Bytes::from(
            r#"{"model":"m","messages":[{"role":"user"}]}"#,
        ))
        .unwrap();
        let refused = |mut r: ValidatedRequest| {
            Architecture::ALL
                .into_iter()
                .filter(|a| check_prompt(&mut r, *a).is_err())
                .count()
        };
        assert!(refused(null) > refused(absent));
    }
}
