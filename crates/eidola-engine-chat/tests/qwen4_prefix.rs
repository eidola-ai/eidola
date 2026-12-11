//! When the next Qwen4 turn's prompt extends this one's, in ids: the rule in
//! `qwen4`'s module docs, which a hybrid model's prefix cache relies on.
//!
//! A turn is simulated end to end: the prompt is encoded, the model's output
//! is what the encoder renders for the assistant turn after it (a model that
//! writes its trained form), the streaming parser reads it, and the client
//! sends back what was given out (reasoning included, calls with the
//! arguments as JSON text) with the next messages.

#[path = "support/qwen4.rs"]
mod support;

use eidola_engine_chat::qwen4::{self, EncodeOptions, OutputParser, ReasoningEffort, tool_schemas};
use eidola_engine_chat::{ChatInput, PrefixedCallIds, StopCause, json};
use serde_json::{Value, json};
use support::tokenizer;

const NEWLINE: u32 = 198;

fn tools() -> Value {
    json!([{"type": "function", "function": {"name": "run", "parameters": {"type": "object", "properties": {
        "cmd": {"type": "string"}, "zip": {"type": "string"}, "n": {"type": "integer"},
        "ratio": {"type": "number"}, "opts": {"type": "object"}, "on": {"type": "boolean"}}}}}])
}

struct Session {
    effort: ReasoningEffort,
    preserve: Option<bool>,
}

impl Session {
    fn encode(&self, messages: &Value, generation_prompt: bool) -> Vec<u32> {
        let input =
            ChatInput::from_json(&messages.to_string(), Some(&tools().to_string())).unwrap();
        let options = EncodeOptions {
            add_generation_prompt: generation_prompt,
            reasoning_effort: Some(self.effort),
            preserve_thinking: self.preserve,
            ..EncodeOptions::default()
        };
        let prompt = qwen4::encode(&input, &options).unwrap();
        tokenizer()
            .encode_prompt(&prompt, usize::MAX)
            .unwrap()
            .unwrap()
    }

    /// The generated spans of the prompt for `messages` with a generation prompt.
    fn spans(&self, messages: &Value) -> Vec<std::ops::Range<u32>> {
        let input =
            ChatInput::from_json(&messages.to_string(), Some(&tools().to_string())).unwrap();
        let options = EncodeOptions {
            add_generation_prompt: true,
            reasoning_effort: Some(self.effort),
            preserve_thinking: self.preserve,
            ..EncodeOptions::default()
        };
        let prompt = qwen4::encode(&input, &options).unwrap();
        let t = tokenizer();
        let (ids, spans) = t.encode_prompt_spans(&prompt, usize::MAX).unwrap().unwrap();
        assert_eq!(ids, t.encode_prompt(&prompt, usize::MAX).unwrap().unwrap());
        spans
    }

    /// One turn: the prompt, the ids a model in its trained form generates
    /// for `reply`, and the message the client sends back.
    fn turn(&self, messages: &Value, reply: &Value) -> (Vec<u32>, Vec<u32>, Value) {
        let prompt = self.encode(messages, true);
        let mut with_reply = messages.as_array().unwrap().clone();
        with_reply.push(reply.clone());
        let full = self.encode(&Value::Array(with_reply), false);
        assert!(
            full.starts_with(&prompt),
            "the reply's turn extends the prompt"
        );
        assert_eq!(full.last(), Some(&NEWLINE));
        let generated = full[prompt.len()..full.len() - 1].to_vec();

        let t = tokenizer();
        let schemas = tool_schemas(Some(&json::parse(&tools().to_string()).unwrap())).unwrap();
        let mut parser = OutputParser::new(
            t,
            self.effort.thinks(),
            Some(schemas),
            PrefixedCallIds("call_".into()),
        )
        .unwrap();
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for &id in &generated {
            let delta = parser.push_token(t, id).unwrap();
            reasoning.push_str(&delta.reasoning_content);
            content.push_str(&delta.content);
            calls.extend(delta.tool_calls);
        }
        let (delta, _) = parser.finish(StopCause::EndOfSequence);
        assert!(delta.is_empty());
        let mut returned = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            returned["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            returned["tool_calls"] = calls.iter().map(|c| c.to_openai()).collect();
        }
        (prompt, generated, returned)
    }
}

fn push(messages: &Value, more: &[Value]) -> Value {
    let mut out = messages.as_array().unwrap().clone();
    out.extend_from_slice(more);
    Value::Array(out)
}

fn replies() -> Vec<Value> {
    vec![
        json!({"role": "assistant", "content": "Paris.", "reasoning_content": "Capital of France."}),
        json!({"role": "assistant", "content": "答案 😀 ạ̈\n\nwith  inner   space", "reasoning_content": "多行\n思考"}),
        json!({"role": "assistant", "content": "", "reasoning_content": "Run it.", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "run", "arguments":
                r#"{"cmd": "ls -la\n", "zip": "1e3", "n": 3, "ratio": 2.5, "opts": {"b": [1, "x"], "a": null}, "on": true}"#}}]}),
        json!({"role": "assistant", "content": "Two at once.", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "run", "arguments": r#"{"cmd": "{\"looks\": \"like json\"}"}"#}},
            {"id": "b", "type": "function", "function": {"name": "run", "arguments": r#"{"undeclared": 7, "ratio": 1.0}"#}}]}),
        json!({"role": "assistant", "content": "Text that spells </think> and <tool_call> and <|im_end|>."}),
        json!({"role": "assistant", "content": "No reasoning."}),
    ]
}

/// The prompt, and the prompt plus the output, are prefixes of the next
/// prompt, whatever comes next, for every effort and `preserve_thinking`
/// setting that keeps the reasoning.
#[test]
fn next_turn_extends_prompt_and_output() {
    let start =
        json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Go."}]);
    for effort in [
        ReasoningEffort::XHigh,
        ReasoningEffort::High,
        ReasoningEffort::Low,
        ReasoningEffort::Off,
    ] {
        for preserve in [None, Some(true), Some(false)] {
            let session = Session { effort, preserve };
            for reply in replies() {
                let mut reply = reply;
                if !effort.thinks() {
                    reply.as_object_mut().unwrap().remove("reasoning_content");
                }
                let (prompt, generated, returned) = session.turn(&start, &reply);
                let calls = returned
                    .get("tool_calls")
                    .map_or(0, |c| c.as_array().unwrap().len());
                let mut after: Vec<Value> = (0..calls)
                    .map(
                        |i| json!({"role": "tool", "tool_call_id": (["a", "b"][i]), "content": "ok"}),
                    )
                    .collect();
                if calls == 0 || preserve != Some(false) {
                    after.push(json!({"role": "user", "content": "And then?"}));
                }
                let next = session.encode(
                    &push(&start, &[vec![returned.clone()], after.clone()].concat()),
                    true,
                );
                let extended = [prompt.clone(), generated.clone(), vec![NEWLINE]].concat();
                let keeps_reasoning = preserve != Some(false)
                    || calls > 0
                    || returned.get("reasoning_content").is_none();
                assert!(next.starts_with(&prompt), "{effort:?} {preserve:?} {reply}");
                assert_eq!(
                    next.starts_with(&extended),
                    keeps_reasoning,
                    "{effort:?} {preserve:?} {reply}"
                );
                // The next prompt reports exactly the ids the model generated as its
                // generated span, so an engine that runs them serially resumes there.
                if keeps_reasoning {
                    let spans = session.spans(&push(
                        &start,
                        &[vec![returned.clone()], after.clone()].concat(),
                    ));
                    let answer = prompt.len() as u32..(prompt.len() + generated.len()) as u32;
                    assert_eq!(spans, vec![answer], "{effort:?} {preserve:?} {reply}");
                }
            }
        }
    }
}

/// With `preserve_thinking: false`, a new user message empties the reasoning
/// of the tool loop before it: the next prompt extends the loop's first
/// request, not its later ones.
#[test]
fn dropped_reasoning_keeps_the_first_request_of_the_loop() {
    for effort in [ReasoningEffort::High, ReasoningEffort::Off] {
        let session = Session {
            effort,
            preserve: Some(false),
        };
        let start = json!([{"role": "user", "content": "Go."}]);
        let mut call = replies()[2].clone();
        let mut last = replies()[0].clone();
        if !effort.thinks() {
            call.as_object_mut().unwrap().remove("reasoning_content");
            last.as_object_mut().unwrap().remove("reasoning_content");
        }
        let (first, _, returned) = session.turn(&start, &call);
        let loop_messages = push(
            &start,
            &[
                returned,
                json!({"role": "tool", "tool_call_id": "a", "content": "ok"}),
            ],
        );
        let (second, generated, returned) = session.turn(&loop_messages, &last);
        let next = session.encode(
            &push(
                &loop_messages,
                &[returned, json!({"role": "user", "content": "More."})],
            ),
            true,
        );
        assert!(next.starts_with(&first), "{effort:?}");
        let extended = [second.clone(), generated, vec![NEWLINE]].concat();
        // Thinking, the loop's reasoning is dropped; off, there was none.
        assert_eq!(next.starts_with(&second), !effort.thinks(), "{effort:?}");
        assert_eq!(next.starts_with(&extended), !effort.thinks(), "{effort:?}");
    }
}

/// With the effort off, the prompt ends `<think></think>`: a reply that
/// carries reasoning anyway keeps all of it but that last id.
#[test]
fn off_with_reasoning_keeps_all_but_the_last_id() {
    let session = Session {
        effort: ReasoningEffort::Off,
        preserve: None,
    };
    let start = json!([{"role": "user", "content": "Go."}]);
    let prompt = session.encode(&start, true);
    let returned = json!({"role": "assistant", "content": "x", "reasoning_content": "thought"});
    let next = session.encode(
        &push(&start, &[returned, json!({"role": "user", "content": "?"})]),
        true,
    );
    assert!(!next.starts_with(&prompt));
    assert!(next.starts_with(&prompt[..prompt.len() - 1]));
}

/// Output not in the trained form is not extended: outer whitespace the
/// history strips, ids its text does not encode to, text after a call.
#[test]
fn output_off_the_trained_form_is_not_extended() {
    let t = tokenizer();
    let session = Session {
        effort: ReasoningEffort::High,
        preserve: None,
    };
    let start = json!([{"role": "user", "content": "Go."}]);
    let (prompt, generated, _) = session.turn(&start, &replies()[0]);
    let think_end = generated.iter().position(|&id| id == 248069).unwrap();
    let text = |s: &str| t.encode_ordinary(s).unwrap();
    let variants = [
        // A space before the reasoning.
        [text(" "), generated.clone()].concat(),
        // "Paris." written as single bytes.
        [
            generated[..=think_end].to_vec(),
            "Paris."
                .bytes()
                .map(|b| text(&(b as char).to_string())[0])
                .collect(),
            vec![248046],
        ]
        .concat(),
        // Text after a call.
        {
            let (_, call, _) = session.turn(&start, &replies()[2]);
            let end = call.len() - 1;
            [call[..end].to_vec(), text(" trailing"), vec![call[end]]].concat()
        },
    ];
    for generated in variants {
        let mut parser = OutputParser::new(
            t,
            true,
            Some(tool_schemas(Some(&json::parse(&tools().to_string()).unwrap())).unwrap()),
            PrefixedCallIds("c".into()),
        )
        .unwrap();
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        for &id in &generated {
            let d = parser.push_token(t, id).unwrap();
            reasoning.push_str(&d.reasoning_content);
            content.push_str(&d.content);
            calls.extend(d.tool_calls.iter().map(|c| c.to_openai()));
        }
        let mut returned =
            json!({"role": "assistant", "content": content, "reasoning_content": reasoning});
        if !calls.is_empty() {
            returned["tool_calls"] = Value::Array(calls);
        }
        let next = session.encode(
            &push(&start, &[returned, json!({"role": "user", "content": "?"})]),
            true,
        );
        let extended = [prompt.clone(), generated, vec![NEWLINE]].concat();
        assert!(next.starts_with(&prompt));
        assert!(!next.starts_with(&extended));
    }
}

/// A changed effort changes the first system turn a few ids in.
#[test]
fn changed_effort_shares_only_the_start() {
    let start = json!([{"role": "user", "content": "Go."}]);
    let high = Session {
        effort: ReasoningEffort::High,
        preserve: None,
    }
    .encode(&start, true);
    let low = Session {
        effort: ReasoningEffort::Low,
        preserve: None,
    }
    .encode(&start, true);
    let shared = high.iter().zip(&low).take_while(|(a, b)| a == b).count();
    assert!(shared < 12, "{shared}");
}
