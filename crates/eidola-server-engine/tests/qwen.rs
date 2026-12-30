//! The node serving Qwen3.8, end to end and in process: real HTTP, the model's pinned
//! template and tokenizer, the engine core over the Qwen3.8 CPU executor (its recurrent
//! state through the serving core), on the Qwen dev model (`common::fixture`). The
//! model's output is gibberish; these tests assert structure, refusals, and token-level
//! equality with the engine driven directly.

mod common;

use std::sync::Arc;

use common::api_suite::*;
use common::*;
use eidola_engine::engine::FinishReason;
use eidola_engine::spec::Bucket;
use eidola_engine_chat::{
    ChatDelta, ChatFormat, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, StopCause,
    ToolSchemas,
};
use eidola_engine_cpu::qwen::{QwenCpuExecutor, QwenCpuExecutorConfig};
use eidola_engine_model::qwen::QwenModel;
use eidola_server_engine::model::{LoadedModel, Served};
use eidola_server_engine::pipeline::{Decoder, qwen_options};
use serde_json::{Value, json};

fn reference(model: &LoadedModel) -> Arc<QwenModel> {
    match model.served() {
        Served::Qwen { model, .. } => model.clone(),
        _ => panic!("the Qwen dev model"),
    }
}

/// The prompt text the template renders for `messages` and `tools` with the node's
/// options, rendered here (not by the node).
fn prompt_text(messages: &Value, tools: Option<&Value>) -> String {
    let model = QWEN.loaded();
    let Served::Qwen { template, .. } = model.served() else {
        panic!("the Qwen dev model")
    };
    let input = ChatInput::from_json(
        &messages.to_string(),
        tools.map(|t| t.to_string()).as_deref(),
    )
    .unwrap();
    template.render(&input, &qwen_options(None)).unwrap()
}

/// The prompt tokens for `messages` and `tools`, request data never a control token.
fn prompt_tokens(messages: &Value, tools: Option<&Value>) -> Vec<u32> {
    let model = QWEN.loaded();
    let Served::Qwen { template, .. } = model.served() else {
        panic!("the Qwen dev model")
    };
    let input = ChatInput::from_json(
        &messages.to_string(),
        tools.map(|t| t.to_string()).as_deref(),
    )
    .unwrap();
    let prompt = template.render_prompt(&input, &qwen_options(None)).unwrap();
    model.tokenizer().encode_prompt(&prompt).unwrap()
}

/// Greedy generation through the engine core and the Qwen3.8 CPU executor, without
/// speculation.
fn direct_greedy(prompt: Vec<u32>, max_tokens: u32) -> (Vec<u32>, FinishReason) {
    let model = QWEN.loaded();
    let exec = QwenCpuExecutor::new(
        reference(&model),
        QwenCpuExecutorConfig {
            block_size: 16,
            num_blocks: 256,
            host_blocks: 0,
            state_buffers: 21,
            host_state_buffers: 0,
            num_state_slots: 4,
            max_model_len: 1024,
            buckets: vec![Bucket {
                max_seqs: 4,
                max_tokens: 256,
            }],
            draft_tokens: 0,
            sampleable_vocab_size: model.sampleable_vocab_size(),
            record: false,
        },
    );
    engine_greedy(exec, model.tokenizer().eos_token_ids(), prompt, max_tokens)
}

/// What the format's output parser makes of `tokens` with thinking on.
fn expected_output(tokens: &[u32], finish: FinishReason) -> (ChatDelta, &'static str) {
    let model = QWEN.loaded();
    let mut parser = OutputParser::new(
        OutputConfig::qwen3_8(None, None),
        PrefixedCallIds("c".into()),
    );
    let mut all = ChatDelta::default();
    let mut text_tokens = tokens;
    if finish == FinishReason::Stop {
        assert!(model.tokenizer().is_eos(*tokens.last().unwrap()));
        text_tokens = &tokens[..tokens.len() - 1];
    }
    for &t in text_tokens {
        let d = parser.push_token(model.tokenizer(), t).unwrap();
        all.reasoning_content.push_str(&d.reasoning_content);
        all.content.push_str(&d.content);
    }
    let cause = match finish {
        FinishReason::Stop => StopCause::EndOfSequence,
        _ => StopCause::MaxTokens,
    };
    let (d, reason) = parser.finish(cause);
    all.reasoning_content.push_str(&d.reasoning_content);
    all.content.push_str(&d.content);
    (all, reason.as_str())
}

api_suite!(&QWEN, continues: false);

// ---------------------------------------------------------------------------------------
// The served model.
// ---------------------------------------------------------------------------------------

/// The node serves the architecture its verified `config.json` names, through the
/// Qwen3.8 template and tokenizer; every tokenizer id is sampleable, and the sampling
/// defaults and end-of-sequence ids are `generation_config.json`'s.
#[test]
fn the_dev_model_is_qwen() {
    let model = QWEN.loaded();
    assert_eq!(
        model.architecture(),
        eidola_common::architecture::Architecture::Qwen38Dense27B
    );
    assert_eq!(model.format(), Some(ChatFormat::Qwen3_8));
    assert_eq!(model.tokenizer().vocab_size(), 248_077);
    assert_eq!(model.sampleable_vocab_size(), 248_077);
    assert_eq!(model.max_positions(), 4096);
    assert_eq!(model.qwen_config().unwrap().vocab_size, fixture::QWEN_VOCAB);
    let d = model.defaults();
    assert_eq!((d.temperature, d.top_p, d.top_k), (1.0, 0.95, 20));
    assert_eq!(model.tokenizer().eos_token_ids(), [248_046, 248_044]);
}

/// A plain chat: the answer, joined from the stream, is the engine core's greedy
/// generation over the same prompt tokens (without speculation, while the node drafts
/// two tokens a step from the model's one MTP layer), parsed by the format's output
/// parser, with the prompt and completion counted.
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_chat_is_what_the_engine_computes() {
    let messages = json!([{"role": "user", "content": LONG_TEXT}]);
    let prompt = prompt_tokens(&messages, None);
    let (tokens, finish) = direct_greedy(prompt.clone(), 12);
    let expected = expected_output(&tokens, finish);
    api_suite::a_plain_chat_is_what_the_engine_computes(
        &QWEN, messages, &prompt, &tokens, expected,
    )
    .await;
}

/// A request that sets no thinking setting is rendered at the template's defaults
/// (`preserve_thinking` is never set): thinking on (the generation prompt opens the
/// reasoning) at the default effort, whose instructions the template writes.
#[tokio::test(flavor = "multi_thread")]
async fn every_prompt_thinks_at_the_templates_defaults() {
    let options = qwen_options(None);
    assert!(options.add_generation_prompt);
    assert_eq!(
        (
            options.enable_thinking,
            options.preserve_thinking,
            options.reasoning_effort.as_deref()
        ),
        (None, None, None)
    );
    let messages = json!([{"role": "user", "content": "hi"}]);
    let text = prompt_text(&messages, None);
    assert!(
        text.ends_with("<|im_start|>assistant\n<think>\n"),
        "{text:?}"
    );

    let node = QWEN.start(&[]).await;
    let (status, v) = node.chat_json(&QWEN.body(messages.clone(), 2)).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(
        usage(&v, "prompt_tokens"),
        prompt_tokens(&messages, None).len() as u64
    );
}

/// The reasoning of every past turn is kept (the template's `preserve_thinking`
/// default), so a new turn's prompt begins with the earlier turn's whole prompt: the
/// token prefix a client declares cached.
#[test]
fn a_new_turns_prompt_begins_with_the_last_ones() {
    let first = json!([{"role": "user", "content": "First question?"}]);
    let next = json!([
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "reasoning_content": "Some thought.", "content": "An answer."},
        {"role": "user", "content": "A second question?"},
        {"role": "assistant", "reasoning_content": "More thought.", "content": "Another."},
        {"role": "user", "content": "A third?"},
    ]);
    let earlier = prompt_tokens(&first, None);
    let later = prompt_tokens(&next, None);
    assert_eq!(&later[..earlier.len()], &earlier[..]);
    // Both earlier turns' reasoning is in the prompt.
    let text = prompt_text(&next, None);
    assert!(
        text.contains("Some thought.") && text.contains("More thought."),
        "{text}"
    );
}

// ---------------------------------------------------------------------------------------
// Tools.
// ---------------------------------------------------------------------------------------

/// The request's tools are rendered by the template, and `tool_choice: none` renders the
/// prompt without them.
#[tokio::test(flavor = "multi_thread")]
async fn tools_are_offered_unless_none_is_chosen() {
    api_suite::tools_are_offered_unless_none_is_chosen(&QWEN, prompt_tokens).await;
}

/// A tool round: the assistant's call (arguments as the client sent them, a JSON
/// string, which the template's rule decodes) and its result render as the template
/// renders them, and the turn is answered; the model's own call markup comes back as a
/// tool call of the declared function.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_round_renders_and_calls_come_back_as_tool_calls() {
    let node = QWEN.start(&[]).await;
    let messages = json!([
        {"role": "user", "content": "Find the answer."},
        {"role": "assistant", "reasoning_content": "I should look.", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\": \"answer\", \"limit\": 2}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]);
    let expected = prompt_tokens(&messages, Some(&tools()));
    assert!(prompt_text(&messages, Some(&tools())).contains("<parameter=limit>\n2\n</parameter>"));
    let mut b = QWEN.body(messages, 4);
    b["tools"] = tools();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), expected.len() as u64);

    let text = "reason\n</think>\n\nsummary\n\n<tool_call>\n<function=lookup>\n\
                <parameter=query>\nvalue\n</parameter>\n<parameter=limit>\n2\n</parameter>\n\
                </function>\n</tool_call><|im_end|>";
    let model = QWEN.loaded();
    let tokens = model.tokenizer().encode(text).unwrap();
    let declared = eidola_engine_chat::json::parse(&tools().to_string()).unwrap();
    let mut decoder = Decoder::new(
        model.clone(),
        OutputConfig::qwen3_8(None, Some(ToolSchemas::from_tools(&declared))),
        Vec::new(),
        "call_".into(),
    );
    let mut delta = ChatDelta::default();
    let mut finish = None;
    for (i, &t) in tokens.iter().enumerate() {
        let last = i + 1 == tokens.len();
        let step = decoder
            .push(&[t], last.then_some(FinishReason::Stop))
            .unwrap();
        delta
            .reasoning_content
            .push_str(&step.delta.reasoning_content);
        delta.content.push_str(&step.delta.content);
        delta.tool_calls.extend(step.delta.tool_calls);
        finish = finish.or(step.finish);
    }
    assert_eq!(delta.reasoning_content.trim(), "reason");
    assert_eq!(delta.content.trim(), "summary");
    assert_eq!(delta.tool_calls.len(), 1);
    assert_eq!(delta.tool_calls[0].name, "lookup");
    assert_eq!(
        serde_json::from_str::<Value>(&delta.tool_calls[0].arguments).unwrap(),
        json!({"query": "value", "limit": 2})
    );
    assert_eq!(finish.unwrap().as_str(), "tool_calls");
}

// ---------------------------------------------------------------------------------------
// The prefix cache.
// ---------------------------------------------------------------------------------------

/// A new turn (the answer and a new user message) declaring the last turn's prompt, by
/// the shared rule, is served with at least the declared hit and the same answer as
/// undeclared.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_turn_declaring_the_last_ones_prompt_is_served() {
    api_suite::a_new_turn_declaring_the_last_ones_prompt_is_served(&QWEN).await;
}

// ---------------------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------------------

/// A Qwen3.8 directory missing a file its node reads (the template, here) is refused
/// after the hash, naming the file.
#[test]
fn a_missing_template_is_refused() {
    let e = load_refused(copy_of(&QWEN, Some("chat_template.jinja")).path());
    assert!(e.contains("chat_template.jinja is missing"), "{e}");
}
