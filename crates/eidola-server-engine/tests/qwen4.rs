//! The node serving Qwen4, end to end and in process: real HTTP, the compiled-in encoder
//! and the pinned tiktoken tokenizer, the engine core over the Qwen4 CPU executor (its
//! recurrent state through the serving core), on the Qwen4 dev model (`common::fixture`).
//! The model's output is gibberish; these tests assert structure, refusals, and
//! token-level equality with the engine driven directly.

mod common;

use std::sync::Arc;

use common::api_suite::*;
use common::*;
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::FinishReason;
use eidola_engine::spec::Bucket;
use eidola_engine_chat::qwen4::{self, Qwen4Tokenizer, ReasoningEffort};
use eidola_engine_chat::{ChatDelta, ChatInput, PrefixedCallIds, StopCause};
use eidola_engine_cpu::qwen4::{Qwen4CpuExecutor, Qwen4CpuExecutorConfig};
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_server_engine::config::env;
use eidola_server_engine::model::{LoadedModel, Served};
use eidola_server_engine::pipeline::{Decoder, Decoding, qwen4_options};
use serde_json::{Value, json};

fn served(model: &LoadedModel) -> (Arc<Qwen4Model>, Arc<Qwen4Tokenizer>) {
    match model.served() {
        Served::Qwen4 { model: weights } => (weights.clone(), model.qwen4_tokenizer().clone()),
        _ => panic!("the Qwen4 dev model"),
    }
}

/// The prompt the encoder renders for `messages` and `tools` with the node's options,
/// rendered here (not by the node).
fn prompt(messages: &Value, tools: Option<&Value>) -> qwen4::Qwen4Prompt {
    let input = ChatInput::from_json(
        &messages.to_string(),
        tools.map(|t| t.to_string()).as_deref(),
    )
    .unwrap();
    qwen4::encode(&input, &qwen4_options(None).unwrap()).unwrap()
}

/// The prompt tokens for `messages` and `tools`, request data never a control token.
fn prompt_tokens(messages: &Value, tools: Option<&Value>) -> Vec<u32> {
    let (_, tokenizer) = served(&QWEN4.loaded());
    tokenizer
        .encode_prompt(&prompt(messages, tools), usize::MAX)
        .unwrap()
        .unwrap()
}

/// Greedy generation through the engine core and the Qwen4 CPU executor, without
/// speculation.
fn direct_greedy(prompt: Vec<u32>, max_tokens: u32) -> (Vec<u32>, FinishReason) {
    let model = QWEN4.loaded();
    let (reference, _) = served(&model);
    let exec = Qwen4CpuExecutor::new(
        reference,
        Qwen4CpuExecutorConfig {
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
    engine_greedy(exec, model.codec().eos_token_ids(), prompt, max_tokens)
}

/// What the format's output parser makes of `tokens` with thinking on.
fn expected_output(tokens: &[u32], finish: FinishReason) -> (ChatDelta, &'static str) {
    let (_, tokenizer) = served(&QWEN4.loaded());
    let mut parser =
        qwen4::OutputParser::new(&tokenizer, true, None, PrefixedCallIds("c".into())).unwrap();
    let mut all = ChatDelta::default();
    let mut text_tokens = tokens;
    if finish == FinishReason::Stop {
        assert!(tokenizer.is_eos(*tokens.last().unwrap()));
        text_tokens = &tokens[..tokens.len() - 1];
    }
    for &t in text_tokens {
        let d = parser.push_token(&tokenizer, t).unwrap();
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

api_suite!(&QWEN4, continues: false);

// ---------------------------------------------------------------------------------------
// The served model.
// ---------------------------------------------------------------------------------------

/// The node serves the architecture its verified `config.json` names, through the Qwen4
/// encoder and tiktoken tokenizer; every tokenizer id is sampleable, and the sampling
/// defaults and end-of-sequence ids are `generation_config.json`'s.
#[test]
fn the_dev_model_is_qwen4() {
    let model = QWEN4.loaded();
    assert_eq!(
        model.architecture(),
        eidola_common::architecture::Architecture::Qwen4Moe35BA3B
    );
    assert_eq!(model.codec().format(), PromptFormat::Qwen4);
    assert_eq!(model.codec().vocab_size(), 248_320);
    assert_eq!(model.sampleable_vocab_size(), 248_320);
    assert_eq!(model.max_positions(), 4096);
    assert_eq!(
        model.qwen4_config().unwrap().vocab_size,
        fixture::QWEN_VOCAB
    );
    let d = model.defaults();
    assert_eq!((d.temperature, d.top_p, d.top_k), (1.0, 0.95, 20));
    assert_eq!(model.codec().eos_token_ids(), [248_046, 248_044]);
}

/// A plain chat: the answer, joined from the stream, is the engine core's greedy
/// generation over the same prompt tokens (without speculation, while the node drafts
/// two tokens a step from the model's one MTP layer), parsed by the format's output
/// parser from the ids, with the prompt and completion counted.
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_chat_is_what_the_engine_computes() {
    let messages = json!([{"role": "user", "content": LONG_TEXT}]);
    let prompt = prompt_tokens(&messages, None);
    let (tokens, finish) = direct_greedy(prompt.clone(), 12);
    let expected = expected_output(&tokens, finish);
    api_suite::a_plain_chat_is_what_the_engine_computes(
        &QWEN4, messages, &prompt, &tokens, expected,
    )
    .await;
}

/// A request that sets no thinking setting is rendered at the encoder's defaults
/// (`preserve_thinking` is never set): thinking at effort `high`, the think block left
/// open, every past turn's reasoning kept.
#[tokio::test(flavor = "multi_thread")]
async fn every_prompt_thinks_at_the_encoders_defaults() {
    let options = qwen4_options(None).unwrap();
    assert!(options.add_generation_prompt);
    assert_eq!(
        (
            options.enable_thinking,
            options.reasoning_effort,
            options.preserve_thinking
        ),
        (None, None, None)
    );
    assert_eq!(options.effort().unwrap(), ReasoningEffort::High);
    let messages = json!([{"role": "user", "content": "hi"}]);
    let rendered = prompt(&messages, None);
    let text = rendered.text();
    assert!(
        text.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"),
        "{text:?}"
    );
    assert!(text.ends_with("<|im_start|>assistant\n<think>"), "{text:?}");

    let node = QWEN4.start(&[]).await;
    let (status, v) = node.chat_json(&QWEN4.body(messages.clone(), 2)).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(
        usage(&v, "prompt_tokens"),
        prompt_tokens(&messages, None).len() as u64
    );
}

/// The reasoning of every past turn is kept, so a new turn's prompt begins with the
/// earlier turn's whole prompt: the token prefix a client declares cached.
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
    let text = prompt(&next, None).text().to_string();
    assert!(
        text.contains("Some thought.") && text.contains("More thought."),
        "{text}"
    );
}

/// The node reports each past answer's ids (from after the generation prompt through its
/// `<|im_end|>`) as the engine request's generated spans, and a first turn none.
#[test]
fn past_answers_are_the_requests_generated_spans() {
    let model = QWEN4.loaded();
    let spans = |messages: &Value| {
        let mut body = QWEN4.body(messages.clone(), 4);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let body = body.to_string();
        let valid = eidola_server_engine::api::parse_request(body.as_bytes(), QWEN4.id).unwrap();
        eidola_server_engine::pipeline::prepare(
            &model,
            &eidola_engine::secret::SaltDeriver::new(),
            WINDOW as u32,
            1,
            valid,
        )
        .unwrap()
        .request
        .generated_spans
    };
    let first = json!([{"role": "user", "content": "First question?"}]);
    assert_eq!(spans(&first), vec![]);
    let next = json!([
        {"role": "user", "content": "First question?"},
        {"role": "assistant", "reasoning_content": "Some thought.", "content": "An answer."},
        {"role": "user", "content": "A second question?"},
    ]);
    let (_, tokenizer) = served(&model);
    let (ids, want) = tokenizer
        .encode_prompt_spans(&prompt(&next, None), usize::MAX)
        .unwrap()
        .unwrap();
    assert_eq!(spans(&next), want);
    assert_eq!(want.len(), 1);
    let answer = &ids[want[0].start as usize..want[0].end as usize];
    let earlier = prompt_tokens(&first, None);
    assert_eq!(want[0].start as usize, earlier.len());
    let im_end = tokenizer.encode_with_specials("<|im_end|>").unwrap();
    assert_eq!(answer.last(), im_end.last());
}

// ---------------------------------------------------------------------------------------
// Tools.
// ---------------------------------------------------------------------------------------

/// The request's tools are rendered on the first system turn, and `tool_choice: none`
/// renders the prompt without them.
#[tokio::test(flavor = "multi_thread")]
async fn tools_are_offered_unless_none_is_chosen() {
    api_suite::tools_are_offered_unless_none_is_chosen(&QWEN4, prompt_tokens).await;
}

/// A tool round: the assistant's call and its result render as the encoder renders
/// them, and the turn is answered; the model's own call markup, read from its ids, comes
/// back as a tool call of the declared function, its arguments typed by the schema.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_round_renders_and_calls_come_back_as_tool_calls() {
    let node = QWEN4.start(&[]).await;
    let messages = json!([
        {"role": "user", "content": "Find the answer."},
        {"role": "assistant", "reasoning_content": "I should look.", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\": \"answer\", \"limit\": 2}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]);
    let expected = prompt_tokens(&messages, Some(&tools()));
    let mut b = QWEN4.body(messages, 4);
    b["tools"] = tools();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), expected.len() as u64);

    let text = "reason</think>summary<tool_call>\n<function=lookup>\n\
                <parameter=query>\nvalue\n</parameter>\n<parameter=limit>\n2\n</parameter>\n\
                </function>\n</tool_call><|im_end|>";
    let model = QWEN4.loaded();
    let (_, tokenizer) = served(&model);
    let tokens = tokenizer.encode_with_specials(text).unwrap();
    let declared = eidola_engine_chat::json::parse(&tools().to_string()).unwrap();
    let mut decoder = Decoder::new(
        model.clone(),
        Decoding::Qwen4 {
            tokenizer: tokenizer.clone(),
            thinks: true,
            tools: Some(qwen4::tool_schemas(Some(&declared)).unwrap()),
        },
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
    assert_eq!(delta.reasoning_content, "reason");
    assert_eq!(delta.content, "summary");
    assert_eq!(delta.tool_calls.len(), 1);
    assert_eq!(delta.tool_calls[0].name, "lookup");
    assert_eq!(delta.tool_calls[0].id, "call_0");
    assert_eq!(
        serde_json::from_str::<Value>(&delta.tool_calls[0].arguments).unwrap(),
        json!({"query": "value", "limit": 2})
    );
    assert_eq!(finish.unwrap().as_str(), "tool_calls");
    assert_eq!(decoder.completion_tokens(), tokens.len() as u32);
}

/// The end-of-sequence id that ends a response is counted and not parsed, whichever of
/// the model's ids it is: `<|endoftext|>` as well as `<|im_end|>` ends an answer with
/// `stop` and nothing after it.
#[test]
fn the_final_end_of_sequence_id_is_not_parsed() {
    let model = QWEN4.loaded();
    let (_, tokenizer) = served(&model);
    for &eos in model.codec().eos_token_ids() {
        let mut tokens = tokenizer
            .encode_with_specials("reason</think>an answer")
            .unwrap();
        tokens.push(eos);
        let mut decoder = Decoder::new(
            model.clone(),
            Decoding::Qwen4 {
                tokenizer: tokenizer.clone(),
                thinks: true,
                tools: None,
            },
            Vec::new(),
            "call_".into(),
        );
        let step = decoder
            .push(&tokens, Some(FinishReason::Stop))
            .unwrap_or_else(|e| panic!("{eos}: {e:?}"));
        assert_eq!(step.delta.reasoning_content, "reason", "{eos}");
        assert_eq!(step.delta.content, "an answer", "{eos}");
        assert_eq!(step.finish.unwrap().as_str(), "stop", "{eos}");
        assert_eq!(decoder.completion_tokens(), tokens.len() as u32);
    }
}

// ---------------------------------------------------------------------------------------
// The prefix cache.
// ---------------------------------------------------------------------------------------

/// A new turn (the answer and a new user message) declaring the last turn's prompt, by
/// the shared rule, is served with at least the declared hit and the same answer as
/// undeclared.
#[tokio::test(flavor = "multi_thread")]
async fn a_new_turn_declaring_the_last_ones_prompt_is_served() {
    api_suite::a_new_turn_declaring_the_last_ones_prompt_is_served(&QWEN4).await;
}

// ---------------------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------------------

/// A block size that is not a whole number of indexer groups is refused at boot.
#[test]
fn boot_refuses_a_block_size_the_indexer_cannot_group() {
    // Without the prefix cache, whose quantum a block size must divide.
    let e = start_refused(
        &QWEN4,
        &[(env::KV_BLOCK_SIZE, "6"), (env::PREFIX_CACHE, "false")],
    );
    assert!(e.contains("indexer's group"), "{e}");
}

/// A Qwen4 directory missing a file its node reads is refused after the hash, naming
/// the file; and the special tokens are hashed only beside the vocabulary, so without
/// `tiktoken.model` the directory's hash leaves `tokenizer_config.json` out.
#[test]
fn a_missing_tokenizer_file_is_refused() {
    for missing in ["tokenizer_config.json", "tiktoken.model"] {
        let e = load_refused(copy_of(&QWEN4, Some(missing)).path());
        assert!(
            e.contains(&format!("{missing} is missing")),
            "{missing}: {e}"
        );
    }
}
