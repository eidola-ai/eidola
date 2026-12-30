//! The node serving DeepSeek-V4.1, end to end and in process: real HTTP, the format's
//! compiled-in encoder and pinned tokenizer, the engine core over the DeepSeek CPU
//! executor (two logical devices), on the DeepSeek dev model (`common::fixture`). The
//! model's output is gibberish; these tests assert structure, refusals, and token-level
//! equality with the engine driven directly.

mod common;

use std::sync::Arc;

use base64::Engine as _;
use common::*;
use eidola_common::engine_protocol::{CachedPrefix, declared_prompt};
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::Bucket;
use eidola_engine_chat::deepseek::{self, EncodeOptions, ReasoningEffort};
use eidola_engine_chat::{
    ChatDelta, ChatInput, Detokenizer, OutputConfig, OutputParser, PrefixedCallIds, StopCause,
};
use eidola_engine_cpu::deepseek::{DsCpuExecutor, DsCpuExecutorConfig};
use eidola_engine_model::deepseek::DsModel;
use eidola_server_engine::config::env;
use eidola_server_engine::model::{LoadedModel, Served};
use eidola_server_engine::pipeline::{Decoder, deepseek_options};
use serde_json::{Value, json};

const LONG_TEXT: &str = "The quick brown fox jumps over the lazy dog while the five boxing \
    wizards jump quickly, and a wizard's job is to vex chumps quickly in fog. Pack my box \
    with five dozen liquor jugs; how vexingly quick daft zebras jump!";

/// The dev model's window in tokens, which bounds what a declaration budgets.
const WINDOW: u64 = 1_024;

fn reference(model: &LoadedModel) -> Arc<DsModel> {
    match model.served() {
        Served::DeepSeek { model: Some(m), .. } => m.clone(),
        _ => panic!("the DeepSeek dev model, loaded for the cpu executor"),
    }
}

/// A greedy request for `messages`.
fn body(messages: Value, max_tokens: u32) -> Value {
    json!({
        "model": DEEPSEEK_MODEL_ID,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0.0,
    })
}

fn user(text: &str, max_tokens: u32) -> Value {
    body(json!([{"role": "user", "content": text}]), max_tokens)
}

/// The prompt tokens the format encodes for `messages` and `tools` under `options`,
/// encoded here (not by the node).
fn prompt_tokens(messages: &Value, tools: Option<&Value>, options: EncodeOptions) -> Vec<u32> {
    let model = deepseek_loaded();
    let input = ChatInput::from_json(
        &messages.to_string(),
        tools.map(|t| t.to_string()).as_deref(),
    )
    .unwrap();
    let prompt = deepseek::encode(&input, options).unwrap();
    model.tokenizer().encode_prompt(&prompt).unwrap()
}

/// Greedy generation through the engine core and the DeepSeek CPU executor, without
/// speculation.
fn direct_greedy(prompt: Vec<u32>, max_tokens: u32) -> (Vec<u32>, FinishReason) {
    let model = deepseek_loaded();
    let exec = DsCpuExecutor::new(
        reference(&model),
        DsCpuExecutorConfig {
            block_size: 16,
            num_blocks: 256,
            window_blocks: 256,
            host_blocks: 0,
            num_state_slots: 4,
            max_model_len: 1024,
            buckets: vec![Bucket {
                max_seqs: 4,
                max_tokens: 256,
            }],
            draft_width: 0,
            sampleable_vocab_size: model.sampleable_vocab_size(),
            record: false,
        },
    );
    let mut engine = Engine::new(
        exec,
        SchedulerConfig {
            max_batched_tokens: 256,
            max_seqs: 4,
            max_prefill_chunk: 256,
            eos_token_ids: model.tokenizer().eos_token_ids().to_vec(),
            speculative: false,
            cache: CachePolicy::default(),
            sweep_interval_ms: 1000,
        },
    )
    .unwrap();
    engine
        .submit(Request {
            id: 1,
            prompt,
            sampling: SamplingParams::greedy(),
            max_tokens,
            required_cached_tokens: 0,
            generated_spans: Vec::new(),
            stop_token_ids: Vec::new(),
            cache: CacheScope::Private,
        })
        .unwrap();
    let mut out = Vec::new();
    for now in 0.. {
        for ev in engine.step(now).unwrap() {
            out.extend(ev.tokens);
            if let Some(f) = ev.finish {
                return (out, f);
            }
        }
    }
    unreachable!()
}

/// What the format's output parser makes of `tokens` in thinking mode.
fn expected_output(tokens: &[u32], finish: FinishReason) -> (ChatDelta, &'static str) {
    expected_output_in(tokens, finish, true, None)
}

/// [`expected_output`] for a prompt in thinking or chat mode, or one that ended inside
/// the final message's `continuing` field.
fn expected_output_in(
    tokens: &[u32],
    finish: FinishReason,
    thinking: bool,
    continuing: Option<&'static str>,
) -> (ChatDelta, &'static str) {
    let model = deepseek_loaded();
    let mut parser = OutputParser::new(
        OutputConfig::deepseek_v4_1(thinking, None).continuing_in(continuing),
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

/// The chat layer's verdict over `tokens` cut by the token limit after a prompt in
/// thinking or chat mode, or inside `continuing`: the same text and control tokens come
/// back (`OutputParser::resumes_exactly_as_tokens`, over the added tokens sampled), and
/// no special token was dropped from the text. What the node reports when nothing else
/// of its own (the window, KV memory, a held stop sequence) makes a continuation
/// impossible.
fn chat_verdict(tokens: &[u32], thinking: bool, continuing: Option<&'static str>) -> bool {
    let model = deepseek_loaded();
    let tokenizer = model.tokenizer();
    let mut detok = Detokenizer::new(true);
    let mut parser = OutputParser::new(
        OutputConfig::deepseek_v4_1(thinking, None).continuing_in(continuing),
        PrefixedCallIds("c".into()),
    );
    let (mut added, mut decoded, mut dropped) = (Vec::new(), 0, false);
    for &t in tokens {
        let text = detok.push(tokenizer, t).unwrap();
        decoded += text.len();
        if tokenizer.is_special(t) {
            dropped = true;
        } else if tokenizer.is_added(t) {
            let len = tokenizer.token_bytes(t).unwrap().len();
            added.push(decoded - len..decoded);
        }
        parser.push_text(&text);
    }
    parser.push_text(&detok.finish());
    if detok.is_lossy() {
        parser.mark_lossy();
    }
    parser.finish(StopCause::MaxTokens);
    !dropped && parser.resumes_exactly_as_tokens(&added)
}

/// A greedy request continuing an assistant message (`content` so far, after
/// `reasoning`) to `LONG_TEXT`, asking for `field` the way a client does, at `effort`
/// (the format's default when `None`).
fn continued(content: &str, reasoning: &str, field: Value, effort: Option<&str>) -> Value {
    let mut b = body(
        json!([
            {"role": "user", "content": LONG_TEXT},
            {"role": "assistant", "reasoning_content": reasoning, "content": content},
        ]),
        6,
    );
    b["add_generation_prompt"] = false.into();
    b["continue_final_message"] = field;
    if let Some(effort) = effort {
        b["reasoning_effort"] = effort.into();
    }
    b
}

/// The field a client continues: the answer once there is any, the reasoning before.
fn field_for(content: &str) -> (Value, &'static str) {
    if content.is_empty() {
        (json!("reasoning_content"), "reasoning_content")
    } else {
        (json!(true), "content")
    }
}

/// The prompt tokens the format encodes for `body`'s messages continuing `field`, in
/// thinking or chat mode at the default effort, encoded here (not by the node).
fn continued_prompt_tokens(body: &Value, thinking: bool, field: &'static str) -> Vec<u32> {
    let options = EncodeOptions {
        continue_final_message: Some(field),
        ..EncodeOptions::new(thinking)
    };
    prompt_tokens(&body["messages"], None, options)
}

fn text_of(message: &Value, key: &str) -> String {
    message[key].as_str().unwrap_or("").to_string()
}

fn usage(v: &Value, member: &str) -> u64 {
    v["usage"][member].as_u64().unwrap()
}

fn assert_invalid(status: u16, v: &Value, needle: &str) {
    assert_eq!(status, 400, "{v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert!(
        v["error"]["message"].as_str().unwrap().contains(needle),
        "{v}"
    );
}

// ---------------------------------------------------------------------------------------
// The served model.
// ---------------------------------------------------------------------------------------

/// The node serves the architecture its verified `config.json` names, through the
/// DeepSeek format and tokenizer; the image token and the vision ids after it are never
/// sampled.
#[test]
fn the_dev_model_is_deepseek() {
    let model = deepseek_loaded();
    assert_eq!(
        model.architecture(),
        eidola_common::architecture::Architecture::DeepSeekV41Flash
    );
    assert_eq!(model.codec().format(), PromptFormat::DeepSeekV41);
    assert_eq!(model.tokenizer().vocab_size(), fixture::DEEPSEEK_VOCAB);
    assert_eq!(model.sampleable_vocab_size(), fixture::DEEPSEEK_IMAGE_TOKEN);
    assert_eq!(model.max_positions(), 1024);
    // No generation_config.json: the defaults.
    let d = model.defaults();
    assert_eq!((d.temperature, d.top_p, d.top_k), (1.0, 1.0, 0));
}

/// The Engram layers hash over the map derived from the tokenizer: the dev model's shards
/// carry none, as the released checkpoint's do not, and the rows the loaded model reads
/// are those of a hasher over the derived map.
#[test]
fn the_engram_map_is_derived_from_the_tokenizer() {
    use eidola_engine_model::deepseek::engram::EngramHasher;
    use eidola_server_engine::model::ENGRAM_TOKEN_MAP_TENSOR;

    let model = deepseek_loaded();
    assert!(model.store().get(ENGRAM_TOKEN_MAP_TENSOR).is_err());
    let reference = reference(&model);
    let spec = reference.config().engram.as_ref().expect("Engram layers");
    let derived = deepseek::compressed_vocab(model.tokenizer()).unwrap();
    assert_eq!(derived.classes, fixture::DEEPSEEK_COMPRESSED_VOCAB);
    assert_eq!(spec.compressed_vocab, derived.classes);
    // " The", "the" and "THE" are one token each, of one class.
    let words: Vec<u32> = [" The", "the", "THE"]
        .iter()
        .map(|t| match model.tokenizer().encode(t).unwrap()[..] {
            [id] => id,
            ref ids => panic!("{t:?} is {ids:?}"),
        })
        .collect();
    assert!(
        words
            .iter()
            .all(|&id| derived.map[id as usize] == derived.map[words[0] as usize])
    );
    let hasher = EngramHasher::new(spec, reference.config().vocab_size, derived.map).unwrap();
    let history: Vec<u32> = words
        .into_iter()
        .chain([0, 1, 2, 77_666, 128_799, 129_279])
        .collect();
    for slot in 0..spec.layers.len() {
        for position in 0..history.len() {
            let seen = &history[..=position];
            assert_eq!(
                reference.engram_rows(slot, seen, position).unwrap(),
                hasher.rows(&spec.layers[slot], seen, position)
            );
        }
    }
}

/// A plain chat: the answer, joined from the stream, is the engine core's greedy
/// generation over the same prompt tokens (without speculation, while the node drafts
/// two tokens a step), parsed by the format's output parser, with the prompt and
/// completion counted.
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_chat_is_what_the_engine_computes() {
    let node = TestNode::start_deepseek(&[]).await;
    let messages = json!([{"role": "user", "content": LONG_TEXT}]);
    let prompt = prompt_tokens(&messages, None, deepseek_options(None).unwrap());
    let (tokens, finish) = direct_greedy(prompt.clone(), 12);
    let (expected, reason) = expected_output(&tokens, finish);

    let (status, v) = node.chat_json(&body(messages, 12)).await;
    assert_eq!(status, 200, "{v}");
    let message = &v["choices"][0]["message"];
    assert_eq!(
        text_of(message, "reasoning_content"),
        expected.reasoning_content
    );
    assert_eq!(text_of(message, "content"), expected.content);
    assert_eq!(v["choices"][0]["finish_reason"], reason);
    assert_eq!(usage(&v, "prompt_tokens"), prompt.len() as u64);
    assert_eq!(usage(&v, "completion_tokens"), tokens.len() as u64);
    assert_eq!(v["model"], DEEPSEEK_MODEL_ID);
}

/// A request that sets no thinking setting is rendered at the format's request default:
/// thinking on, effort `high`, earlier turns' reasoning dropped without tools. It begins
/// with the BOS in its text, ends with the thinking-mode generation header, and is a
/// different prompt from chat mode's.
#[tokio::test(flavor = "multi_thread")]
async fn every_prompt_thinks_at_the_default_effort() {
    let options = deepseek_options(None).unwrap();
    assert!(options.thinking);
    assert_eq!(options.reasoning_effort, ReasoningEffort::HIGH);
    // The reference's default, which a declared prefix survives (`deepseek_options`).
    assert!(options.drop_thinking);
    assert_eq!(
        options,
        EncodeOptions::from_request(
            Some(true),
            Some(&eidola_engine_chat::json::parse("\"high\"").unwrap())
        )
        .unwrap()
    );

    let messages = json!([{"role": "user", "content": "hi"}]);
    let input = ChatInput::from_json(&messages.to_string(), None).unwrap();
    let thinking = deepseek::encode(&input, options).unwrap();
    let chat = deepseek::encode(&input, EncodeOptions::new(false)).unwrap();
    assert!(thinking.text().starts_with(deepseek::BOS_TOKEN));
    assert!(
        thinking.text().ends_with("<｜Assistant｜><think>"),
        "{}",
        thinking.text()
    );
    assert!(chat.text().ends_with("<｜Assistant｜></think>"));

    let node = TestNode::start_deepseek(&[]).await;
    let (status, v) = node.chat_json(&body(messages.clone(), 2)).await;
    assert_eq!(status, 200, "{v}");
    let on = prompt_tokens(&messages, None, options);
    let off = prompt_tokens(&messages, None, EncodeOptions::new(false));
    assert_eq!(usage(&v, "prompt_tokens"), on.len() as u64);
    assert_ne!(on, off);
    // The BOS is the prompt's own text: one, at the start.
    let bos = deepseek_loaded()
        .tokenizer()
        .encode(deepseek::BOS_TOKEN)
        .unwrap();
    assert_eq!(&on[..bos.len()], &bos[..]);
}

/// The stream has the node's shape whatever the model: a role chunk, deltas carrying the
/// running usage, a finish chunk, the usage chunk with no choices, `[DONE]`, in frames.
#[tokio::test(flavor = "multi_thread")]
async fn the_stream_is_the_nodes() {
    let node = TestNode::start_deepseek(&[]).await;
    let events = node.chat_stream(&user(LONG_TEXT, 6)).await;
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let usage_chunk = chunks.last().unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 6);
    let finish = &chunks[chunks.len() - 2]["choices"][0];
    assert_eq!(finish["finish_reason"], "length");
    assert!(finish["continuable"].is_boolean(), "{finish}");
    let mut last = 0;
    for chunk in &chunks[..chunks.len() - 2] {
        let n = chunk["usage"]["completion_tokens"].as_u64().unwrap();
        assert!(n >= last && n <= 6, "{chunk}");
        last = n;
    }
}

// ---------------------------------------------------------------------------------------
// Continuation.
// ---------------------------------------------------------------------------------------

/// A `length` ending says whether it can be continued exactly: the choice's
/// `continuable` is the chat layer's verdict over the very tokens the engine generated,
/// in thinking and chat mode, on both transports, and absent on any other ending.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_says_whether_it_can_be_continued_exactly() {
    let node = TestNode::start_deepseek(&[]).await;
    let messages = json!([{"role": "user", "content": LONG_TEXT}]);
    let (mut checked, mut continuable) = (0, 0);
    for (thinking, effort) in [(true, None), (false, Some("none"))] {
        let options = EncodeOptions::new(thinking);
        let prompt = prompt_tokens(&messages, None, options);
        for max in [1u32, 2, 3, 5, 8, 13] {
            let (tokens, finish) = direct_greedy(prompt.clone(), max);
            let mut b = body(messages.clone(), max);
            if let Some(effort) = effort {
                b["reasoning_effort"] = effort.into();
            }
            let (status, v) = node.chat_json(&b).await;
            assert_eq!(status, 200, "{v}");
            let choice = &v["choices"][0];
            if finish != FinishReason::Length {
                assert!(choice.get("continuable").is_none(), "{v}");
                continue;
            }
            let expected = chat_verdict(&tokens, thinking, None);
            assert_eq!(
                choice["continuable"], expected,
                "max {max} ({thinking}): {v}"
            );
            b["stream"] = true.into();
            let events = node.chat_stream(&b).await;
            let finish_choice = events[..events.len() - 1]
                .iter()
                .map(|e| serde_json::from_str::<Value>(e).unwrap())
                .filter_map(|c| c["choices"].get(0).cloned())
                .find(|c| c["finish_reason"] == "length")
                .expect("a finishing chunk");
            assert_eq!(finish_choice["continuable"], expected, "max {max} streamed");
            checked += 1;
            continuable += usize::from(expected);
        }
    }
    assert!(checked > 0, "some ceiling must cut the dev model off");
    assert!(continuable > 0, "some cut of the dev model must continue");
}

/// A continuation is the engine driven directly on the encoder's continued prompt: the
/// node renders the prompt ending inside the field it continues (the answer after the
/// reasoning and its `</think>`, an open reasoning block, or in chat mode the answer
/// after the `</think>` header), and parses the output from there, token for token, in
/// both spellings of a content continuation and with the generation prompt omitted.
#[tokio::test(flavor = "multi_thread")]
async fn a_continuation_resumes_inside_the_final_message() {
    let node = TestNode::start_deepseek(&[]).await;
    let cases = [
        (
            continued("The answer so far", "a thought", json!(true), None),
            true,
            "content",
        ),
        (
            continued("The answer so far", "a thought", json!("content"), None),
            true,
            "content",
        ),
        (
            continued("The answer so far", "", json!(true), Some("none")),
            false,
            "content",
        ),
        (
            continued(
                "",
                "Still reasoning about",
                json!("reasoning_content"),
                None,
            ),
            true,
            "reasoning_content",
        ),
        (
            {
                let mut b = continued("", "Still reasoning", json!("reasoning_content"), None);
                b.as_object_mut().unwrap().remove("add_generation_prompt");
                b["messages"][1].as_object_mut().unwrap().remove("content");
                b
            },
            true,
            "reasoning_content",
        ),
    ];
    for (body, thinking, field) in &cases {
        let prompt = continued_prompt_tokens(body, *thinking, field);
        let n_prompt = prompt.len();
        let (tokens, finish) = direct_greedy(prompt, 6);
        let (expected, reason) = expected_output_in(&tokens, finish, *thinking, Some(field));

        let (status, v) = node.chat_json(body).await;
        assert_eq!(status, 200, "{body}: {v}");
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], reason, "{body}");
        let message = &choice["message"];
        assert_eq!(
            text_of(message, "reasoning_content"),
            expected.reasoning_content,
            "{body}"
        );
        assert_eq!(text_of(message, "content"), expected.content, "{body}");
        assert_eq!(usage(&v, "prompt_tokens"), n_prompt as u64, "{body}");
        assert_eq!(
            usage(&v, "completion_tokens"),
            tokens.len() as u64,
            "{body}"
        );
        if finish == FinishReason::Length {
            assert_eq!(
                choice["continuable"],
                chat_verdict(&tokens, *thinking, Some(field)),
                "{body}"
            );
        }
    }
}

/// **An answer cut where the node says it continues, and continued, is the
/// uninterrupted answer.** A greedy answer is cut by `max_completion_tokens` after each
/// of its tokens, in thinking and chat mode; wherever the node reports the cut
/// continuable and the client's continuation (the answer so far, or the reasoning
/// before any) encodes to the original prompt followed by exactly the tokens generated
/// (the dev model's gibberish need not be its own canonical encoding), the
/// continuation generates the rest of the uninterrupted answer, token for token.
#[tokio::test(flavor = "multi_thread")]
async fn a_cut_answer_continues_into_the_uninterrupted_answer() {
    const MAX: u32 = 16;
    let node = TestNode::start_deepseek(&[]).await;
    let messages = json!([{"role": "user", "content": LONG_TEXT}]);
    let mut checked = 0;
    for (thinking, effort) in [(true, None), (false, Some("none"))] {
        let prompt = prompt_tokens(&messages, None, EncodeOptions::new(thinking));
        let (tokens, finish) = direct_greedy(prompt.clone(), MAX);
        let (whole, _) = expected_output_in(&tokens, finish, thinking, None);
        for cut in 1..tokens.len() as u32 {
            let mut first = body(messages.clone(), cut);
            if let Some(effort) = effort {
                first["reasoning_effort"] = effort.into();
            }
            let (status, v) = node.chat_json(&first).await;
            assert_eq!(status, 200, "{v}");
            let choice = &v["choices"][0];
            assert_eq!(
                choice["continuable"],
                chat_verdict(&tokens[..cut as usize], thinking, None),
                "cut at {cut}: {v}"
            );
            if choice["continuable"] != true {
                continue;
            }
            let message = &choice["message"];
            let (reasoning, content) = (
                text_of(message, "reasoning_content"),
                text_of(message, "content"),
            );
            let (wire_field, field) = field_for(&content);
            let mut next = continued(&content, &reasoning, wire_field, effort);
            next["messages"][0] = messages[0].clone();
            next["max_completion_tokens"] = (MAX - cut).into();
            let resumed = [&prompt[..], &tokens[..cut as usize]].concat();
            if continued_prompt_tokens(&next, thinking, field) != resumed {
                continue;
            }
            let (status, v) = node.chat_json(&next).await;
            assert_eq!(status, 200, "{v}");
            assert_eq!(usage(&v, "prompt_tokens"), resumed.len() as u64);
            assert_eq!(
                usage(&v, "completion_tokens"),
                (tokens.len() - cut as usize) as u64,
                "cut at {cut}"
            );
            let (rest, _) =
                expected_output_in(&tokens[cut as usize..], finish, thinking, Some(field));
            let message = &v["choices"][0]["message"];
            assert_eq!(
                text_of(message, "reasoning_content"),
                rest.reasoning_content
            );
            assert_eq!(text_of(message, "content"), rest.content);
            assert_eq!(
                format!("{reasoning}{}", rest.reasoning_content),
                whole.reasoning_content,
                "cut at {cut} ({thinking})"
            );
            assert_eq!(format!("{content}{}", rest.content), whole.content);
            checked += 1;
        }
    }
    assert!(checked > 0, "some cut must resume exactly");
}

/// A continuation under the key its generation ran with reuses the prefix that
/// generation left: more than its prompt alone, since the continued prompt carries the
/// generated text after it. Under another key it reuses nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_continuation_reuses_what_its_generation_cached() {
    let node = TestNode::start_deepseek(&[]).await;
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    let mut first = user(&LONG_TEXT.repeat(3), 40);
    first["cache_key"] = key(7).into();
    let (status, answered) = node.chat_json(&first).await;
    assert_eq!(status, 200, "{answered}");
    let original_prompt = usage(&answered, "prompt_tokens");
    let message = &answered["choices"][0]["message"];
    let (reasoning, content) = (
        text_of(message, "reasoning_content"),
        text_of(message, "content"),
    );
    let (field, _) = field_for(&content);
    let mut next = continued(&content, &reasoning, field, None);
    next["messages"][0] = first["messages"][0].clone();
    next["cache_key"] = key(7).into();
    let (status, resumed) = node.chat_json(&next).await;
    assert_eq!(status, 200, "{resumed}");
    let prompt = usage(&resumed, "prompt_tokens");
    assert!(prompt > original_prompt, "{prompt} vs {original_prompt}");
    // At least the original prompt's whole blocks.
    let floor = (original_prompt - 1) / 16 * 16;
    assert!(
        cached(&resumed) >= floor,
        "{} cached of {prompt}, floor {floor}",
        cached(&resumed)
    );

    next["cache_key"] = key(8).into();
    let (_, other) = node.chat_json(&next).await;
    assert_eq!(cached(&other), 0, "another key shares nothing");
}

/// A `length` ending at the **context window** is never continuable: a continuation's
/// prompt would be the whole window or more, which the node refuses. Run on a
/// continuation with the window just past its prompt: no limit, and a limit at or past
/// the room, each end at the window and report `false` although the chat layer's own
/// verdict over the same tokens is `true`; a limit below the room reports the chat
/// layer's verdict.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_at_the_context_window_is_not_continuable() {
    let base = continued("The answer so far", "a thought", json!(true), None);
    let prompt = continued_prompt_tokens(&base, true, "content");
    let room = 6u32;
    let len = (prompt.len() as u32 + room).to_string();
    let node = TestNode::start_deepseek(&[(env::MAX_MODEL_LEN, len.as_str())]).await;
    let (tokens, finish) = direct_greedy(prompt.clone(), room);
    assert_eq!(
        finish,
        FinishReason::Length,
        "the dev model runs to the window here"
    );
    assert!(
        chat_verdict(&tokens, true, Some("content")),
        "the chat layer alone would call this cut exact, so only the window can refuse it"
    );
    let with_limit = |limit: Option<u32>| {
        let mut b = base.clone();
        match limit {
            Some(m) => b["max_completion_tokens"] = m.into(),
            None => {
                b.as_object_mut().unwrap().remove("max_completion_tokens");
            }
        }
        b
    };
    for limit in [None, Some(room), Some(100)] {
        let (status, v) = node.chat_json(&with_limit(limit)).await;
        assert_eq!(status, 200, "{v}");
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "length", "{limit:?}: {v}");
        assert_eq!(choice["continuable"], false, "{limit:?}: {v}");

        let mut next = base.clone();
        next["messages"][1]["content"] = json!(format!(
            "The answer so far{}",
            text_of(&choice["message"], "content")
        ));
        next["max_completion_tokens"] = 4.into();
        let (status, v) = node.chat_json(&next).await;
        assert_eq!(
            status, 400,
            "the continuation it did not offer is refused: {v}"
        );
        assert_eq!(v["error"]["type"], "context_length_exceeded");
    }
    let (below, _) = direct_greedy(prompt, room - 2);
    let (_, v) = node.chat_json(&with_limit(Some(room - 2))).await;
    assert_eq!(
        v["choices"][0]["continuable"],
        chat_verdict(&below, true, Some("content")),
        "{v}"
    );
}

// ---------------------------------------------------------------------------------------
// Tools.
// ---------------------------------------------------------------------------------------

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look something up.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"]
            }
        }
    }])
}

/// The request's tools go on the system message the format reads them from, and
/// `tool_choice: none` encodes the prompt without them.
#[tokio::test(flavor = "multi_thread")]
async fn tools_are_offered_on_the_system_message() {
    let node = TestNode::start_deepseek(&[]).await;
    let messages = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Find the answer."},
    ]);
    let with = prompt_tokens(&messages, Some(&tools()), deepseek_options(None).unwrap());
    let without = prompt_tokens(&messages, None, deepseek_options(None).unwrap());
    assert!(with.len() > without.len());

    let mut b = body(messages.clone(), 2);
    b["tools"] = tools();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), with.len() as u64);
    b["tool_choice"] = "none".into();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), without.len() as u64);
}

/// A tool round: the assistant's call (arguments as the client sent them, a JSON
/// string, which the encoder decodes itself) and its result are encoded as the format
/// encodes them, and the turn is answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_round_is_encoded_as_the_format_does() {
    let node = TestNode::start_deepseek(&[]).await;
    let messages = json!([
        {"role": "user", "content": "Find the answer."},
        {"role": "assistant", "reasoning_content": "I should look.", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\": \"answer\", \"limit\": 2}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]);
    let expected = prompt_tokens(&messages, Some(&tools()), deepseek_options(None).unwrap());
    let mut b = body(messages, 4);
    b["tools"] = tools();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), expected.len() as u64);
    // The model's own call markup comes back as a tool call.
    let text = format!(
        "reason</think>summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
         <｜DSML｜ parameter name=\"query\" string=\"true\">value</｜DSML｜ parameter>\n\
         <｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n\
         </｜DSML｜ invoke>\n</｜DSML｜ calls>{}",
        deepseek::EOS_TOKEN
    );
    let model = deepseek_loaded();
    let tokens = model.tokenizer().encode(&text).unwrap();
    let declared = eidola_engine_chat::json::parse(&tools().to_string()).unwrap();
    let schemas = deepseek::tool_schemas(&declared).unwrap();
    let mut decoder = Decoder::new(
        model.clone(),
        OutputConfig::deepseek_v4_1(true, Some(schemas)),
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
    assert_eq!(
        serde_json::from_str::<Value>(&delta.tool_calls[0].arguments).unwrap(),
        json!({"query": "value", "limit": 2})
    );
    assert_eq!(finish.unwrap().as_str(), "tool_calls");
}

// ---------------------------------------------------------------------------------------
// The prefix cache.
// ---------------------------------------------------------------------------------------

fn key(byte: u8) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32])
}

fn declaring(mut b: Value, prefix: CachedPrefix) -> Value {
    b["cached_prefix"] = prefix.to_value();
    b
}

/// A regeneration declaring its own prompt is served from the cache with the same
/// answer; under another key it is refused before anything is computed.
#[tokio::test(flavor = "multi_thread")]
async fn a_cached_prefix_is_served_under_its_key_only() {
    let node = TestNode::start_deepseek(&[]).await;
    let mut first = user(&LONG_TEXT.repeat(6), 6);
    first["cache_key"] = key(1).into();
    let (status, answer) = node.chat_json(&first).await;
    assert_eq!(status, 200, "{answer}");
    let prompt = usage(&answer, "prompt_tokens");
    assert!(prompt > 256, "{answer}");
    let prefix = declared_prompt(prompt, 0, 0, WINDOW).unwrap();
    let (status, again) = node.chat_json(&declaring(first.clone(), prefix)).await;
    assert_eq!(status, 200, "{again}");
    let cached = again["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(cached >= u64::from(prefix.cached_tokens), "{again}");
    assert_eq!(again["choices"], answer["choices"]);

    let mut other = declaring(first, prefix);
    other["cache_key"] = key(2).into();
    let wait = std::time::Duration::from_secs(5);
    let before = node
        .wait_for(wait, |s| s.in_engine == 0 && s.kv_keys_held == 0)
        .await;
    let (status, v) = node.chat_json(&other).await;
    assert_eq!(status, 409, "{v}");
    assert_eq!(v["error"]["type"], "cached_prefix_missing", "{v}");
    let after = node.wait_for(wait, |s| s.in_engine == 0).await;
    assert_eq!(after.engine_steps, before.engine_steps, "a step ran for it");
    assert_eq!(after.prefix_refused, before.prefix_refused + 1);
}

/// What the client keeps of a lineage's last new-turn request: how many messages it
/// sent and the prompt tokens the node reported (`eidola-app-core`'s `ResumePoint`).
struct Anchor {
    messages: usize,
    prompt_tokens: u64,
}

/// One request of a conversation under `k`, declaring what `anchor` left by the
/// client's rule (`eidola-app-core`'s `prefix_cache::declaration`): the anchor's prompt
/// cached, and what the request's messages add after the anchor's priced by the byte
/// contract. It is served, at least the declared tokens come from the cache, and the
/// answer is the one the same request without a declaration gets. Returns the answer
/// and the anchor this request leaves.
async fn declared_turn(
    node: &TestNode,
    k: &str,
    messages: &Value,
    tools: Option<&Value>,
    anchor: Option<&Anchor>,
) -> (Value, Anchor) {
    let mut b = body(messages.clone(), 6);
    if let Some(tools) = tools {
        b["tools"] = tools.clone();
    }
    b["cache_key"] = k.into();
    let sent = messages.as_array().unwrap();
    let request = match anchor {
        None => b.clone(),
        Some(anchor) => {
            let added = eidola_common::prompt_charge(&sent[anchor.messages..], None);
            let prefix = declared_prompt(
                anchor.prompt_tokens,
                added.total_content_bytes(),
                added.message_count(),
                WINDOW,
            )
            .expect("the anchor spans a quantum");
            declaring(b.clone(), prefix)
        }
    };
    let (status, answer) = node.chat_json(&request).await;
    assert_eq!(status, 200, "{answer}");
    if let Some(prefix) = request.get("cached_prefix") {
        let declared = prefix["cached_tokens"].as_u64().unwrap();
        let cached = answer["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert!(cached >= declared, "{cached} cached, {declared} declared");
        let (status, undeclared) = node.chat_json(&b).await;
        assert_eq!(status, 200, "{undeclared}");
        assert_eq!(answer["choices"], undeclared["choices"]);
    }
    let anchor = Anchor {
        messages: sent.len(),
        prompt_tokens: usage(&answer, "prompt_tokens"),
    };
    (answer, anchor)
}

/// The assistant message a client sends back for an answer: its reasoning and content
/// as given out.
fn returned(answer: &Value) -> Value {
    let message = &answer["choices"][0]["message"];
    json!({
        "role": "assistant",
        "reasoning_content": text_of(message, "reasoning_content"),
        "content": text_of(message, "content"),
    })
}

fn push(messages: &Value, more: &[Value]) -> Value {
    let mut out = messages.as_array().unwrap().clone();
    out.extend_from_slice(more);
    Value::Array(out)
}

/// **A plain multi-turn chat declares each turn's anchor and is served.** No tools, at
/// the default thinking setting: turn 2 declares turn 1's prompt and turn 3 declares
/// turn 2's, each adding the answer before it and a new user message, and every
/// declaration is served from the cache with the answer an undeclared request gets.
#[tokio::test(flavor = "multi_thread")]
async fn a_plain_multi_turn_chat_declares_each_anchor() {
    let node = TestNode::start_deepseek(&[]).await;
    let k = key(3);
    let first = json!([{"role": "user", "content": LONG_TEXT.repeat(6)}]);
    let (answer, anchor) = declared_turn(&node, &k, &first, None, None).await;
    assert!(anchor.prompt_tokens > 256, "{answer}");
    let second = push(
        &first,
        &[
            returned(&answer),
            json!({"role": "user", "content": LONG_TEXT.repeat(5)}),
        ],
    );
    let (answer, next) = declared_turn(&node, &k, &second, None, Some(&anchor)).await;
    assert!(next.prompt_tokens > 512, "{answer}");
    let third = push(
        &second,
        &[
            returned(&answer),
            json!({"role": "user", "content": "And briefly?"}),
        ],
    );
    declared_turn(&node, &k, &third, None, Some(&next)).await;
}

/// **A tool conversation declares each anchor too**: a tool round (the call the client
/// sends back, with parallel calls, and their results) declares the prompt that drew
/// the call, and the follow-up user turn declares the tool round's.
#[tokio::test(flavor = "multi_thread")]
async fn a_tool_conversation_declares_each_anchor() {
    let node = TestNode::start_deepseek(&[]).await;
    let k = key(4);
    let first = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": LONG_TEXT.repeat(6)},
    ]);
    let (answer, anchor) = declared_turn(&node, &k, &first, Some(&tools()), None).await;
    assert!(anchor.prompt_tokens > 256, "{answer}");
    // The dev model's gibberish calls nothing: the call is the one a model would make.
    let call = |id: &str, query: &str| {
        json!({"id": id, "type": "function", "function": {
            "name": "lookup", "arguments": json!({"query": query}).to_string()}})
    };
    let second = push(
        &first,
        &[
            json!({"role": "assistant", "reasoning_content": "Look both up.", "content": "",
                   "tool_calls": [call("call_1", "fox"), call("call_2", "dog")]}),
            json!({"role": "tool", "tool_call_id": "call_2", "content": LONG_TEXT.repeat(2)}),
            json!({"role": "tool", "tool_call_id": "call_1", "content": LONG_TEXT.repeat(2)}),
        ],
    );
    let (answer, next) = declared_turn(&node, &k, &second, Some(&tools()), Some(&anchor)).await;
    assert!(next.prompt_tokens > 512, "{answer}");
    let third = push(
        &second,
        &[
            returned(&answer),
            json!({"role": "user", "content": "And briefly?"}),
        ],
    );
    declared_turn(&node, &k, &third, Some(&tools()), Some(&next)).await;
}

// ---------------------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------------------

/// An image part is refused by the strict subset, and text spelling the format's image
/// placeholder by the encoder: this model is text only.
#[tokio::test(flavor = "multi_thread")]
async fn images_are_refused() {
    let node = TestNode::start_deepseek(&[]).await;
    let part = body(
        json!([{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}]),
        2,
    );
    let (status, v) = node.chat_json(&part).await;
    assert_eq!(status, 400, "{v}");
    let image = body(
        json!([{"role": "user", "content": [{"type": "image", "image": "x"}]}]),
        2,
    );
    let (status, v) = node.chat_json(&image).await;
    assert_eq!(status, 400, "{v}");
    let spelled = user(&format!("look: {}", deepseek::IMAGE_PLACEHOLDER), 2);
    let (status, v) = node.chat_json(&spelled).await;
    assert_invalid(status, &v, "image placeholder");
}

/// A wrong or missing weights hash is refused on the header alone.
#[tokio::test(flavor = "multi_thread")]
async fn the_weights_hash_is_checked() {
    let node = TestNode::start_deepseek(&[]).await;
    let url = format!("{}/v1/chat/completions", node.base);
    let r = node
        .client
        .post(&url)
        .bearer_auth(TOKEN)
        .header("x-eidola-weights-sha256", weights_hash())
        .body("not json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 412);
    let r = node
        .client
        .post(&url)
        .bearer_auth(TOKEN)
        .body("not json")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 428);
    // The MiMo model's id is not this node's.
    let (status, v) = node.chat_json(&request("hi", 2)).await;
    assert_eq!(status, 404, "{v}");
}

/// Fields outside the strict subset (an effort no OpenAI level names, the template's
/// switches, a `developer` message) are refused; so is a request whose last message is
/// the assistant's, which the format does not answer, and a continuation the format
/// cannot render: of a message that does not follow the generation header, of the
/// reasoning in chat mode, or of the reasoning beside an answer or of a message with
/// tool calls (the wire subset's own refusals).
#[tokio::test(flavor = "multi_thread")]
async fn what_the_subset_or_the_format_does_not_have_is_refused() {
    let node = TestNode::start_deepseek(&[]).await;
    for (field, value) in [
        ("reasoning_effort", json!("max")),
        ("chat_template_kwargs", json!({"thinking": false})),
        ("thinking", json!(false)),
    ] {
        let mut b = user("hi", 2);
        b[field] = value;
        let (status, v) = node.chat_json(&b).await;
        assert_eq!(status, 400, "{field}: {v}");
    }
    let developer = body(json!([{"role": "developer", "content": "hi"}]), 2);
    let (status, v) = node.chat_json(&developer).await;
    assert_eq!(status, 400, "{v}");

    let continuing = |messages: Value, field: Value| {
        let mut b = body(messages, 2);
        b["continue_final_message"] = field;
        b["add_generation_prompt"] = false.into();
        b
    };
    let system = json!({"role": "system", "content": "s"});
    let partial = json!({"role": "assistant", "reasoning_content": "r", "content": "Hello"});
    let thought = json!({"role": "assistant", "reasoning_content": "r"});
    let hi = json!({"role": "user", "content": "hi"});
    let (status, v) = node
        .chat_json(&continuing(json!([hi, partial]), true.into()))
        .await;
    assert_eq!(status, 200, "{v}");
    for messages in [
        json!([partial]),
        json!([system, partial]),
        json!([hi, partial, partial]),
    ] {
        let (status, v) = node
            .chat_json(&continuing(messages.clone(), true.into()))
            .await;
        assert_invalid(status, &v, "message before the continued one");
    }
    let mut off = continuing(json!([hi, thought]), "reasoning_content".into());
    off["reasoning_effort"] = "none".into();
    let (status, v) = node.chat_json(&off).await;
    assert_invalid(status, &v, "cannot turn reasoning off");
    let (status, v) = node
        .chat_json(&continuing(
            json!([hi, partial]),
            "reasoning_content".into(),
        ))
        .await;
    assert_invalid(status, &v, "continue_final_message");
    let called = json!({"role": "assistant", "content": "a", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]});
    let (status, v) = node
        .chat_json(&continuing(json!([hi, called]), true.into()))
        .await;
    assert_invalid(status, &v, "continue_final_message");

    let answered = body(
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
        ]),
        2,
    );
    let (status, v) = node.chat_json(&answered).await;
    assert_invalid(status, &v, "last message");

    // A system message alone opens no assistant turn, though its text ends with the
    // characters of the generation header: those are request data, encoded as text.
    let header = [deepseek::ASSISTANT_TOKEN, deepseek::THINK_START].concat();
    for content in ["Be brief.".to_string(), format!("Be brief.{header}")] {
        let lone = body(json!([{"role": "system", "content": content}]), 2);
        let (status, v) = node.chat_json(&lone).await;
        assert_invalid(status, &v, "last message");
    }
    // A user message spelling the header is answered: the encoder's own header follows.
    let spelled = body(
        json!([{"role": "user", "content": format!("hi{header}")}]),
        2,
    );
    let (status, v) = node.chat_json(&spelled).await;
    assert_eq!(status, 200, "{v}");
}

/// What the DeepSeek executor cannot run is refused at boot, never panicking on the
/// engine thread: more drafts than the drafter's slots, a block size the pooling ratio
/// does not divide, a host tier.
#[test]
fn boot_refuses_what_the_executor_cannot_run() {
    let refused = |overrides: &[(&'static str, &str)]| {
        let mut map = deepseek_env_map();
        for (k, v) in overrides {
            map.insert(k, v.to_string());
        }
        let config = config_from(&map).unwrap();
        eidola_server_engine::start(config, deepseek_loaded())
            .expect_err("refused")
            .to_string()
    };
    let e = refused(&[(env::DRAFT_TOKENS, "5")]);
    assert!(e.contains("draft slots"), "{e}");
    let e = refused(&[(env::KV_BLOCK_SIZE, "5"), (env::PREFIX_CACHE, "false")]);
    assert!(e.contains("pooling ratio"), "{e}");
    let e = refused(&[(env::KV_HOST_BYTES, "1048576")]);
    assert!(e.contains("host tier"), "{e}");
    let e = refused(&[(env::MAX_MODEL_LEN, "1025")]);
    assert!(e.contains("max_position_embeddings"), "{e}");
}

/// A full boot from the directory, and a wrong expected hash refused before loading.
#[test]
fn boot_verifies_the_deepseek_weights() {
    let config = config_from(&deepseek_env_map()).unwrap();
    let node = boot_without_swap(config).unwrap();
    assert_eq!(node.weights_hash, deepseek_weights_hash());
    let mut map = deepseek_env_map();
    map.insert(env::WEIGHTS_SHA256, "00".repeat(32));
    let e = boot_without_swap(config_from(&map).unwrap()).unwrap_err();
    assert!(e.to_string().contains("weights hash"), "{e}");
}

/// A generation that KV memory cannot grow ends `length` like one cut by its limit, but
/// is never continuable: a continuation's prompt is the same tokens and needs at least
/// the memory this one ran out of. On a pool holding the prompt and a few blocks more,
/// every such ending reports `false`; where the chat layer alone would call the same
/// tokens exact (the dev model's gibberish need not be, so a few answers are tried and
/// one must be), the same tokens cut by `max_completion_tokens` instead are continuable.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_out_of_kv_memory_is_not_continuable() {
    let finishing = |events: &[String]| {
        let chunks: Vec<Value> = events[..events.len() - 1]
            .iter()
            .map(|e| serde_json::from_str(e).unwrap())
            .collect();
        let choice = chunks
            .iter()
            .filter_map(|c| c["choices"].get(0))
            .find(|c| !c["finish_reason"].is_null())
            .expect("a finishing chunk")
            .clone();
        let generated = chunks.last().unwrap()["usage"]["completion_tokens"]
            .as_u64()
            .unwrap() as u32;
        (choice, generated)
    };
    let mut exact = 0;
    for content in [
        "The answer so far",
        "The answer",
        "So the answer is",
        "In short,",
        "Here is what happens:",
        "First",
    ] {
        let base = continued(content, "a thought about it", json!(true), None);
        let prompt = continued_prompt_tokens(&base, true, "content");
        // The null block, the prompt's blocks, and two more.
        let blocks = (1 + prompt.len().div_ceil(16) + 2).to_string();
        let node = TestNode::start_deepseek(&[(env::KV_BLOCKS, blocks.as_str())]).await;
        let mut body = base.clone();
        body["stream"] = true.into();
        body["stream_options"] = json!({"include_usage": true});
        body["max_completion_tokens"] = 200.into();
        let (choice, generated) = finishing(&node.chat_stream(&body).await);
        assert_eq!(choice["finish_reason"], "length", "{choice}");
        assert_eq!(choice["continuable"], false, "{choice}");
        assert!(
            (1..200).contains(&generated),
            "memory, not the limit, ended it after {generated} tokens"
        );
        let (tokens, finish) = direct_greedy(prompt, generated);
        assert_eq!(finish, FinishReason::Length);
        if !chat_verdict(&tokens, true, Some("content")) {
            continue;
        }
        body["max_completion_tokens"] = generated.into();
        let (choice, cut) = finishing(&node.chat_stream(&body).await);
        assert_eq!(cut, generated);
        assert_eq!(choice["finish_reason"], "length", "{choice}");
        assert_eq!(
            choice["continuable"], true,
            "the same tokens, cut by the limit: {choice}"
        );
        exact += 1;
    }
    assert!(exact > 0, "some answer must be refused by memory alone");
}
