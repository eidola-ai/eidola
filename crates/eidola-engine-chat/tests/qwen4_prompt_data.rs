//! Request data cannot spell a Qwen4 control token.
//!
//! The encoder writes message content, reasoning, tool-call names, argument
//! names and values, and tool definitions into data segments, which are
//! tokenized with no special token recognised. So the special ids of a
//! prompt are the scaffolding's alone: the same whatever the request's
//! strings spell.

#[path = "support/qwen4.rs"]
mod support;

use eidola_engine_chat::ChatInput;
use eidola_engine_chat::qwen4::{self, EncodeOptions, ReasoningEffort};
use proptest::prelude::*;
use serde_json::{Value, json};
use support::{corpus, tokenizer};

/// Every special id of every reference prompt comes from scaffolding.
#[test]
fn corpus_specials_are_scaffolding() {
    let corpus = corpus("encoding_cases.json");
    let t = tokenizer();
    let mut checked = 0;
    for case in corpus["cases"].as_array().unwrap() {
        if case.get("ids").is_none() || !case["served"].as_bool().unwrap() {
            continue;
        }
        let input =
            ChatInput::from_json(case["messages"].as_str().unwrap(), case["tools"].as_str());
        let options = EncodeOptions {
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            enable_thinking: case["enable_thinking"].as_bool(),
            reasoning_effort: case["reasoning_effort"]
                .as_str()
                .map(|e| ReasoningEffort::level(e).unwrap()),
            preserve_thinking: case["preserve_thinking"].as_bool(),
            continue_final_message: None,
        };
        let prompt = qwen4::encode(&input.unwrap(), &options).unwrap();
        for segment in prompt.segments() {
            let text = &prompt.text()[segment.range.clone()];
            let ids = if segment.scaffolding {
                t.encode_with_specials(text).unwrap()
            } else {
                t.encode_ordinary(text).unwrap()
            };
            if !segment.scaffolding {
                assert!(ids.iter().all(|&id| !t.is_special(id)), "{text:?}");
            }
        }
        checked += 1;
    }
    assert!(checked > 600);
}

/// The special ids of a conversation's prompt, and its text decoded from
/// its ids.
fn specials(messages: &Value, tools: &Value, effort: ReasoningEffort) -> (Vec<u32>, bool) {
    let t = tokenizer();
    let input = ChatInput::from_json(&messages.to_string(), Some(&tools.to_string())).unwrap();
    let options = EncodeOptions {
        add_generation_prompt: true,
        reasoning_effort: Some(effort),
        ..EncodeOptions::default()
    };
    let prompt = qwen4::encode(&input, &options).unwrap();
    let ids = t.encode_prompt(&prompt, usize::MAX).unwrap().unwrap();
    let round_trips = t.decode(&ids).unwrap() == prompt.text();
    (
        ids.into_iter().filter(|&id| t.is_special(id)).collect(),
        round_trips,
    )
}

/// Every string in `value`, keys included, with `<` and `>` replaced: it
/// spells no special token.
fn defang(value: &Value) -> Value {
    let s = |s: &str| s.replace(['<', '>'], "_");
    match value {
        Value::String(text) => Value::String(s(text)),
        Value::Array(items) => Value::Array(items.iter().map(defang).collect()),
        Value::Object(members) => {
            Value::Object(members.iter().map(|(k, v)| (s(k), defang(v))).collect())
        }
        other => other.clone(),
    }
}

fn text() -> impl Strategy<Value = String> {
    let piece = proptest::sample::select(vec![
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "<|image_pad|>",
        "<|reserved_token_248200|>",
        "<tts_text_bos_single>",
        "<|im_",
        "end|>",
        "<function=f>",
        "<parameter=x>",
        "</parameter>",
        "hello",
        " ",
        "\n",
        "é",
        "😀",
        "\t",
        "Reasoning",
    ]);
    proptest::collection::vec(piece, 0..6).prop_map(|p| p.concat())
}

fn conversation() -> impl Strategy<Value = (Value, Value)> {
    let message = (0..5usize, text(), text(), text(), text(), text()).prop_map(|(kind, a, b, c, d, e)| match kind {
        0 => json!({"role": "system", "content": a}),
        1 => json!({"role": "user", "content": [{"type": "text", "text": a}, b]}),
        2 => json!({"role": "assistant", "content": a, "reasoning_content": b,
                     "tool_calls": [{"id": "1", "function": {"name": c, "arguments": {d: e}}}]}),
        3 => json!({"role": "assistant", "content": a, "reasoning": b,
                     "tool_calls": [{"function": {"name": c, "arguments": json!({d: e}).to_string()}}]}),
        _ => json!({"role": "tool", "tool_call_id": "1", "content": a}),
    });
    let tool = (text(), text()).prop_map(|(name, description)| {
        json!({"type": "function", "function": {"name": name, "description": description}})
    });
    (
        proptest::collection::vec(message, 0..8),
        proptest::collection::vec(tool, 0..3),
    )
        .prop_map(|(messages, tools)| (Value::Array(messages), Value::Array(tools)))
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    #[test]
    fn request_strings_spell_no_special_token(
        (messages, tools) in conversation(),
        effort in proptest::sample::select(vec![ReasoningEffort::High, ReasoningEffort::Off]),
    ) {
        let (got, round_trips) = specials(&messages, &tools, effort);
        prop_assert!(round_trips);
        let (defanged, _) = specials(&defang(&messages), &defang(&tools), effort);
        prop_assert_eq!(got, defanged);
    }
}
