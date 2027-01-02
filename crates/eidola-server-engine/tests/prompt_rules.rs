//! The node's renderers are held to the shared prompt rules
//! (`eidola_common::prompt_rules`), both ways: for every request generated that the
//! node's wire subset accepts, the rules accept it exactly when its format renders it.
//! A request the rules accept and the renderer refuses would be refused after it was
//! paid for; one the rules refuse and the renderer would render is refused for nothing.
//!
//! The requests are generated where the formats differ: tool definitions and replayed
//! tool calls with nested, odd or doubly encoded arguments, role orders and system
//! placement, whitespace-only, `null` and split content, reasoning, stop sequences and
//! continuations. The one refusal a renderer does not share is of a tool's name that no
//! call could carry ([`uncallable`]). Each runs through the node's own parse (`items::parse_request`), then
//! [`pipeline::check_format`] and the renderer and tokenizer behind it
//! ([`pipeline::prepare_checked`]). `PROPTEST_CASES` sets the cases per format (256 by
//! default).
//!
//! The generated requests carry a `reasoning_effort` too. What each renders is enumerated against the formats' references
//! ([`thinking_settings_render_as_their_references_do`]).

mod common;

use common::as_items::items_request;
use common::conversations::{encoded_edges, put_right, request};

use common::ChatParts as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eidola_common::prompt_rules::{self, PromptFormat, ReasoningEffort, Thinking};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::json as chat_json;
use eidola_engine_chat::{ChatInput, deepseek, mimo, qwen, qwen4};
use eidola_server_engine::error::ApiError;
use eidola_server_engine::items::{ValidRequest, parse_request as parse};
use eidola_server_engine::model::{Codec, LoadedModel, TextPrompt};
use eidola_server_engine::pipeline;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
use serde_json::{Value, json};

/// Every [`encoded_edges`] text as a past call's `arguments`, and as a string encoding it
/// once more.
fn edges() -> Vec<String> {
    let mut bodies = Vec::new();
    for text in encoded_edges() {
        let twice = serde_json::to_string(&text).unwrap();
        for arguments in [text, twice] {
            bodies.push(
                json!({
                    "model": "m",
                    "input": [
                        {"type": "message", "role": "user", "content": "hi"},
                        {"type": "function_call", "call_id": "c", "name": "f", "arguments": arguments},
                        {"type": "function_call_output", "call_id": "c", "output": "r"},
                    ],
                })
                .to_string(),
            );
        }
    }
    bodies
}

/// The node's own parse; what the answer is checked with is not the rules'.
fn parse_request(body: &[u8], model: &str) -> Result<ValidRequest, ApiError> {
    parse(body, model).map(|(request, _)| request)
}

/// The rules' verdict on `body` and the renderer's, or `None` for a body outside the
/// wire subset.
#[allow(clippy::type_complexity)]
fn verdicts(
    model: &LoadedModel,
    salts: &SaltDeriver,
    body: &str,
) -> Option<(Result<(), ApiError>, Result<(), ApiError>)> {
    let req = match parse_request(body.as_bytes(), "m") {
        Ok(req) => req,
        Err(e) => {
            if std::env::var_os("PROMPT_RULES_DEBUG").is_some() {
                eprintln!("outside the subset: {e:?}");
            }
            return None;
        }
    };
    let rules = pipeline::check_format(model, &req);
    let stops = req.stop.clone();
    // A window no generated prompt fills: the length of a prompt is not its format's
    // to refuse.
    let rendered = match pipeline::prepare_checked(model, salts, 1 << 24, 1, req) {
        // Every decoding ends at a stop sequence: the prepared request carries the
        // request's, for the decoder.
        Ok(prepared) => {
            assert_eq!(prepared.stop, stops, "the stop sequences reach the decoder");
            Ok(())
        }
        Err(ApiError::ContextLengthExceeded(_)) => Ok(()),
        Err(e) => Err(e),
    };
    Some((rules, rendered))
}

/// `body` ending in an unfinished item of `raw`, which goes on from what its last item
/// says rather than within it.
fn with_unfinished(body: &str, raw: &str) -> String {
    let mut body: Value = serde_json::from_str(body).unwrap();
    let input = body["input"].as_array_mut().unwrap();
    if let Some(last) = input.last_mut().and_then(Value::as_object_mut) {
        last.remove("status");
    }
    input.push(json!({"type": "unfinished", "content": raw}));
    body.to_string()
}

/// A refusal of a tool that Muse Glimmer 1.5 would be told of and could never call: by its
/// name alone, since the renderer writes any.
fn uncallable(refusal: &ApiError) -> bool {
    matches!(refusal, ApiError::InvalidRequest(message)
        if message.contains("this model calls a tool by a name of one word"))
}

/// Holds `model`'s renderer to the rules: on every [`edges`] body, then on generated
/// requests, each as it is and ending in an unfinished item.
fn holds(model: Arc<LoadedModel>, format: PromptFormat) {
    assert_eq!(model.codec().format(), format);
    let salts = SaltDeriver::new();
    let mut runner = TestRunner::new(Config {
        failure_persistence: None,
        ..Config::default()
    });
    // A text the wire subset refuses (nested past its bound) never reaches a format.
    let (mut judged, edges) = (0, edges());
    for body in &edges {
        let Some((rules, rendered)) = verdicts(&model, &salts, body) else {
            continue;
        };
        judged += 1;
        assert_eq!(
            rules.is_ok(),
            rendered.is_ok(),
            "{format:?}: rules {:?}, renderer {:?}\n{body}",
            rules.err(),
            rendered.err(),
        );
    }
    let all = edges.len();
    assert!(judged > all / 2, "{judged} of {all} edge bodies judged");
    let (subset, accepted) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let unfinished = [AtomicUsize::new(0), AtomicUsize::new(0)];
    let outcome = runner.run(&request(), |body| {
        // What items cannot say is put right, and where that is not enough is not asked.
        let Ok(body) = items_request(&body).or_else(|_| items_request(&put_right(&body))) else {
            return Ok(());
        };
        let raw = [
            "",
            "\n",
            "<tool_call>\n<fun",
            "\n\n<｜DSML｜ calls>\n<｜DSML｜ inv",
            "<|im_end|></think>",
        ];
        for raw in raw {
            let body = with_unfinished(&body, raw);
            let Some((rules, rendered)) = verdicts(&model, &salts, &body) else {
                continue;
            };
            unfinished[usize::from(rules.is_ok())].fetch_add(1, Ordering::Relaxed);
            if rules.as_ref().is_err_and(uncallable) {
                continue;
            }
            prop_assert_eq!(
                rules.is_ok(),
                rendered.is_ok(),
                "{:?}: rules {:?}, renderer {:?}\n{}",
                format,
                rules.err(),
                rendered.err(),
                body
            );
        }
        let Some((rules, rendered)) = verdicts(&model, &salts, &body) else {
            return Ok(());
        };
        subset.fetch_add(1, Ordering::Relaxed);
        if rules.is_ok() {
            accepted.fetch_add(1, Ordering::Relaxed);
        }
        if rules.as_ref().is_err_and(uncallable) {
            return Ok(());
        }
        prop_assert_eq!(
            rules.is_ok(),
            rendered.is_ok(),
            "{:?}: rules {:?}, renderer {:?}\n{}",
            format,
            rules.err(),
            rendered.err(),
            body
        );
        Ok(())
    });
    eprintln!(
        "{format:?}: {} requests in the subset, {} of them accepted",
        subset.into_inner(),
        accepted.into_inner()
    );
    outcome.unwrap();
    let [refused, taken] = unfinished.map(AtomicUsize::into_inner);
    eprintln!("{format:?}: {taken} that end unfinished taken, {refused} refused");
    assert!(refused > 0 && (taken > 20) == format.continues_unfinished());
}

#[test]
fn mimo_renders_exactly_what_the_rules_accept() {
    holds(common::loaded(), PromptFormat::MimoV26);
}

#[test]
fn deepseek_renders_exactly_what_the_rules_accept() {
    holds(common::deepseek_loaded(), PromptFormat::DeepSeekV41);
}

#[test]
fn qwen38_renders_exactly_what_the_rules_accept() {
    holds(common::qwen_loaded(), PromptFormat::Qwen38);
}

#[test]
fn qwen35_renders_exactly_what_the_rules_accept() {
    holds(common::qwen35_loaded(), PromptFormat::Qwen35);
}

#[test]
fn qwen4_renders_exactly_what_the_rules_accept() {
    holds(common::qwen4_loaded(), PromptFormat::Qwen4);
}

#[test]
fn muse_renders_exactly_what_the_rules_accept() {
    holds(common::MUSE.loaded(), PromptFormat::MuseGlimmer15);
}

/// A reference's own thinking keyword arguments: `enable_thinking`, and its
/// `reasoning_effort` as its template or encoder spells it.
#[derive(Clone, Copy, Debug, Default)]
struct Kwargs {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&'static str>,
}

/// The tokens `model`'s reference renders `input` in under `kwargs` (MiMo's and the
/// Qwen templates' keyword arguments; the Qwen4 and DeepSeek encoders' request
/// options), or `None` where it refuses them.
fn reference_tokens(model: &LoadedModel, input: &ChatInput, kwargs: Kwargs) -> Option<Vec<u32>> {
    let effort = kwargs
        .reasoning_effort
        .map(|e| chat_json::parse(&json!(e).to_string()).unwrap());
    let enable = kwargs.enable_thinking.map(chat_json::Json::Bool);
    let (tokenizer, prompt) = match model.codec() {
        Codec::Text { tokenizer, prompt } => (tokenizer, prompt),
        Codec::Qwen4(tokenizer) => {
            let options =
                qwen4::EncodeOptions::from_request(enable.as_ref(), effort.as_ref(), None).ok()?;
            let prompt = qwen4::encode(input, &options).ok()?;
            return tokenizer.encode_prompt(&prompt, usize::MAX).unwrap();
        }
        Codec::Muse(_) => panic!("rendered from items"),
    };
    let prompt = match prompt {
        TextPrompt::Qwen(template) => {
            let options = qwen::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: kwargs.enable_thinking,
                preserve_thinking: None,
                reasoning_effort: kwargs.reasoning_effort.map(str::to_string),
            };
            template.render_prompt(input, &options).ok()?
        }
        TextPrompt::Mimo(template) => {
            assert!(
                kwargs.reasoning_effort.is_none(),
                "MiMo's template has no effort"
            );
            let options = mimo::RenderOptions {
                add_generation_prompt: true,
                enable_thinking: kwargs.enable_thinking,
                continue_final_message: None,
            };
            template.render_prompt(input, options).ok()?
        }
        TextPrompt::DeepSeek => {
            let options =
                deepseek::EncodeOptions::from_request(kwargs.enable_thinking, effort.as_ref())
                    .ok()?;
            deepseek::encode(input, options).ok()?
        }
    };
    Some(tokenizer.encode_prompt(&prompt).unwrap())
}

/// What a reference is asked for each `reasoning_effort`: the table of
/// `eidola_common::prompt_rules::thinking`, written as each reference's own arguments
/// (DeepSeek-V4.1's reference reads OpenAI's levels itself).
fn kwargs_of(format: PromptFormat, level: &str) -> Kwargs {
    let enable = |on: bool| Kwargs {
        enable_thinking: Some(on),
        reasoning_effort: None,
    };
    let effort = |name: &'static str| Kwargs {
        enable_thinking: None,
        reasoning_effort: Some(name),
    };
    match (format, level) {
        (PromptFormat::DeepSeekV41, level) => effort(
            ["none", "minimal", "low", "medium", "high", "xhigh"]
                .into_iter()
                .find(|l| *l == level)
                .unwrap(),
        ),
        (PromptFormat::Qwen4, "none") => effort("off"),
        (_, "none") => enable(false),
        (PromptFormat::Qwen38, "minimal" | "low") => effort("low"),
        (PromptFormat::Qwen38, "medium") => effort("medium"),
        (PromptFormat::Qwen38, "high" | "xhigh") => effort("xhigh"),
        (PromptFormat::Qwen4, "minimal" | "low") => effort("low"),
        (PromptFormat::Qwen4, "medium" | "high") => effort("high"),
        (PromptFormat::Qwen4, "xhigh") => effort("xhigh"),
        (PromptFormat::Qwen35 | PromptFormat::MimoV26, _) => enable(true),
        other => panic!("no reference reading of {other:?}"),
    }
}

/// The node's prompt tokens for `body`, or its refusal.
fn node_tokens(model: &LoadedModel, salts: &SaltDeriver, body: &Value) -> Result<Vec<u32>, String> {
    let message = |e: ApiError| match e {
        ApiError::InvalidRequest(message) => message,
        other => other.to_string(),
    };
    let body = common::asked(body).to_string();
    let req = parse_request(body.as_bytes(), "m").map_err(message)?;
    // Refused at admission, before the node queues it, or rendered.
    pipeline::check_format(model, &req).map_err(message)?;
    let prepared = pipeline::prepare_checked(model, salts, 1 << 24, 1, req)
        .expect("what admission accepts renders");
    Ok(prepared.request.prompt)
}

/// Every thinking setting renders as its format's reference does, given the reference's
/// own arguments for it (`kwargs_of`), and a non-default one changes the prompt. A value
/// outside OpenAI's levels is no request's, and neither is a template's own switch.
#[test]
fn thinking_settings_render_as_their_references_do() {
    let messages = json!([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "r", "content": "a"},
        {"role": "user", "content": "again"},
    ]);
    let input = ChatInput {
        messages: chat_json::parse(&messages.to_string()).unwrap(),
        tools: None,
    };
    let body = |member: Option<(&str, Value)>| {
        let mut body = json!({"model": "m", "messages": messages});
        if let Some((key, value)) = member {
            body[key] = value;
        }
        body
    };
    let salts = SaltDeriver::new();
    for (model, format) in [
        (common::loaded(), PromptFormat::MimoV26),
        (common::deepseek_loaded(), PromptFormat::DeepSeekV41),
        (common::qwen_loaded(), PromptFormat::Qwen38),
        (common::qwen35_loaded(), PromptFormat::Qwen35),
        (common::qwen4_loaded(), PromptFormat::Qwen4),
    ] {
        let default = node_tokens(&model, &salts, &body(None)).unwrap();
        assert_eq!(
            Some(&default),
            reference_tokens(&model, &input, Kwargs::default()).as_ref(),
            "{format:?}"
        );
        let null = node_tokens(
            &model,
            &salts,
            &body(Some(("reasoning_effort", Value::Null))),
        );
        assert_eq!(null.as_ref(), Ok(&default), "{format:?}");
        for effort in ReasoningEffort::ALL {
            let level = effort.as_str();
            let node = node_tokens(
                &model,
                &salts,
                &body(Some(("reasoning_effort", level.into()))),
            )
            .unwrap_or_else(|e| panic!("{format:?} {level}: {e}"));
            let reference = reference_tokens(&model, &input, kwargs_of(format, level))
                .unwrap_or_else(|| panic!("{format:?}: the reference refuses {level}"));
            assert_eq!(node, reference, "{format:?} {level}");
            let setting = Thinking {
                reasoning_effort: Some(effort),
                continuation: None,
            };
            let thinks = prompt_rules::thinking(format, setting).unwrap().unwrap();
            assert_eq!(
                node == default,
                thinks == prompt_rules::default_thinking(format),
                "{format:?} {level}: a setting changes the prompt exactly when it is not the default"
            );
        }
        // Outside the type: refused before any rule reads it.
        for (key, value) in [
            ("reasoning_effort", json!("max")),
            ("reasoning_effort", json!("off")),
            ("reasoning_effort", json!("HIGH")),
            ("reasoning_effort", json!(75)),
            ("enable_thinking", json!(true)),
        ] {
            let asked = common::asked(&body(Some((key, value.clone())))).to_string();
            assert!(
                parse_request(asked.as_bytes(), "m").is_err(),
                "{format:?} {key} {value}"
            );
        }
    }
}

/// On a continuation a thinking setting renders nothing: MiMo's template reads
/// `enable_thinking` only in the generation header a continuation leaves off. So it is
/// taken where it agrees with the field continued, and turning reasoning off for a
/// continuation of the reasoning is refused.
#[test]
fn a_continuation_renders_the_same_prompt_whatever_its_setting() {
    let model = common::loaded();
    let salts = SaltDeriver::new();
    for (field, last) in [
        (json!(true), json!({"role": "assistant", "content": "a"})),
        (
            json!("reasoning_content"),
            json!({"role": "assistant", "reasoning_content": "r"}),
        ),
    ] {
        let body = |effort: Option<&str>| {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}, last],
                "continue_final_message": field,
            });
            if let Some(effort) = effort {
                body["reasoning_effort"] = json!(effort);
            }
            body
        };
        let plain = node_tokens(&model, &salts, &body(None)).unwrap();
        assert_eq!(
            node_tokens(&model, &salts, &body(Some("high"))),
            Ok(plain.clone())
        );
        let off = node_tokens(&model, &salts, &body(Some("none")));
        if field == json!(true) {
            assert_eq!(off, Ok(plain));
        } else {
            let refusal = off.unwrap_err();
            assert!(refusal.contains("cannot turn reasoning off"), "{refusal}");
        }
    }
}

/// On DeepSeek-V4.1 a continuation's thinking setting renders: it picks the generation
/// header the continued message follows (`<think>` or `</think>`) and the effort written
/// at the prompt's start. So a continuation's prompt is the new turn's prompt under the
/// same setting followed by the message, the settings that agree with the field
/// continued are each taken, and turning reasoning off for a continuation of the
/// reasoning is refused.
#[test]
fn a_deepseek_continuation_extends_the_new_turn_under_its_own_setting() {
    let model = common::deepseek_loaded();
    let salts = SaltDeriver::new();
    let body = |last: Option<&Value>, field: Option<Value>, effort: Option<&str>| {
        let mut messages = vec![json!({"role": "user", "content": "hi"})];
        messages.extend(last.cloned());
        let mut body = json!({
            "model": "m",
            "messages": messages,
        });
        if let Some(field) = field {
            body["continue_final_message"] = field;
        }
        if let Some(effort) = effort {
            body["reasoning_effort"] = json!(effort);
        }
        body
    };
    let tokens = |text: &str| model.tokenizer().encode(text).unwrap();
    for (field, last, tail) in [
        (
            json!(true),
            json!({"role": "assistant", "reasoning_content": "r", "content": "a"}),
            "r</think>a",
        ),
        (
            json!("reasoning_content"),
            json!({"role": "assistant", "reasoning_content": "r"}),
            "r",
        ),
    ] {
        let mut prompts = Vec::new();
        for effort in [None, Some("high"), Some("low"), Some("none")] {
            let continued = node_tokens(
                &model,
                &salts,
                &body(Some(&last), Some(field.clone()), effort),
            );
            let new_turn = node_tokens(&model, &salts, &body(None, None, effort)).unwrap();
            if effort == Some("none") && field != json!(true) {
                let refusal = continued.unwrap_err();
                assert!(refusal.contains("cannot turn reasoning off"), "{refusal}");
                continue;
            }
            // Chat mode writes the answer alone after its `</think>` header.
            let tail = if effort == Some("none") { "a" } else { tail };
            let expected = [new_turn, tokens(tail)].concat();
            let continued = continued.unwrap();
            assert_eq!(continued, expected, "{field} at {effort:?}");
            prompts.push(continued);
        }
        // Absent and `high` are the same setting; `low` and `none` are others.
        assert_eq!(prompts[0], prompts[1]);
        assert_ne!(prompts[0], prompts[2]);
        if prompts.len() == 4 {
            assert_ne!(prompts[0], prompts[3]);
        }
    }
}
