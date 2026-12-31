//! The node end to end, in process: real HTTP, the real chat pipeline (pinned MiMo
//! template and tokenizer), the engine core over the CPU executor, on the synthetic dev
//! model (`common::fixture`). The model's output is gibberish; these tests assert
//! structure, refusals, and token-level equality with the engine driven directly.

mod common;

use std::time::Duration;

use common::*;
use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine::spec::Bucket;
use eidola_engine_chat::mimo::RenderOptions;
use eidola_engine_chat::{
    ChatDelta, ChatInput, OutputConfig, OutputParser, PrefixedCallIds, StopCause,
};
use eidola_engine_cpu::mimo::{MimoCpuExecutor, MimoCpuExecutorConfig, MtpHidden};
use eidola_server_engine::api::MAX_STOP_BYTES;
use eidola_server_engine::config::env;
use eidola_server_engine::worker::Stats;
use futures_util::StreamExt;
use serde_json::{Value, json};

const LONG_TEXT: &str = "The quick brown fox jumps over the lazy dog while the five boxing \
    wizards jump quickly, and a wizard's job is to vex chumps quickly in fog. Pack my box \
    with five dozen liquor jugs; how vexingly quick daft zebras jump!";

// ---------------------------------------------------------------------------------------
// The engine driven directly: the oracle for what the node must return.
// ---------------------------------------------------------------------------------------

/// The prompt tokens for one user message, rendered and encoded here (not by the node).
fn prompt_tokens(text: &str) -> Vec<u32> {
    let model = loaded();
    let messages = json!([{"role": "user", "content": text}]).to_string();
    let input = ChatInput::from_json(&messages, None).unwrap();
    let prompt = model
        .template()
        .render(
            &input,
            RenderOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                continue_final_message: None,
            },
        )
        .unwrap();
    model.tokenizer().encode(&prompt).unwrap()
}

/// Greedy generation through the engine core and CPU executor, without speculation.
fn direct_greedy(prompt: Vec<u32>, max_tokens: u32) -> (Vec<u32>, FinishReason) {
    direct(prompt, max_tokens, SamplingParams::greedy())
}

/// Generation with `sampling` through the engine core and CPU executor, alone and
/// without speculation.
fn direct(prompt: Vec<u32>, max_tokens: u32, sampling: SamplingParams) -> (Vec<u32>, FinishReason) {
    let model = loaded();
    let exec = MimoCpuExecutor::new(
        model.reference().unwrap().clone(),
        MimoCpuExecutorConfig {
            block_size: 16,
            num_blocks: 256,
            host_blocks: 0,
            num_state_slots: 4,
            max_model_len: 1024,
            buckets: vec![Bucket {
                max_seqs: 4,
                max_tokens: 256,
            }],
            mtp_depths: Vec::new(),
            mtp_hidden: MtpHidden::Normed,
            sampleable_vocab_size: model.tokenizer().vocab_size() as u32,
            pad_batches: false,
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
            sampling,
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

/// What the chat layer makes of `tokens` (the EOS that ends a `Stop` is not text).
fn expected_output(tokens: &[u32], finish: FinishReason) -> (ChatDelta, &'static str) {
    expected_output_in(tokens, finish, None)
}

/// [`expected_output`] for the output of a prompt that ended inside the final message's
/// `continuing` field.
fn expected_output_in(
    tokens: &[u32],
    finish: FinishReason,
    continuing: Option<&'static str>,
) -> (ChatDelta, &'static str) {
    let model = loaded();
    let mut parser = OutputParser::new(
        OutputConfig::new(None, None).continuing_in(continuing),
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
        FinishReason::Length | FinishReason::KvExhausted => StopCause::MaxTokens,
        FinishReason::Cancelled | FinishReason::CachedPrefixMissing => {
            unreachable!("the direct run cancels nothing and requires no prefix")
        }
    };
    let (d, reason) = parser.finish(cause);
    all.reasoning_content.push_str(&d.reasoning_content);
    all.content.push_str(&d.content);
    (all, reason.as_str())
}

fn text_of(message: &Value, key: &str) -> String {
    message[key].as_str().unwrap_or("").to_string()
}

/// A request continuing an assistant message (`content` so far, after `reasoning`) to
/// `LONG_TEXT`, asking for `field` the way a client does.
fn continued(content: &str, reasoning: &str, field: Value) -> Value {
    json!({
        "model": MODEL_ID,
        "messages": [
            {"role": "user", "content": LONG_TEXT},
            {"role": "assistant", "reasoning_content": reasoning, "content": content},
        ],
        "max_completion_tokens": 6,
        "temperature": 0.0,
        "add_generation_prompt": false,
        "continue_final_message": field,
    })
}

/// The prompt tokens the chat crate renders for `body`'s messages, continuing `field`.
fn continued_prompt_tokens(body: &Value, field: &'static str) -> Vec<u32> {
    let model = loaded();
    let input = ChatInput::from_json(&body["messages"].to_string(), None).unwrap();
    let prompt = model
        .template()
        .render(
            &input,
            RenderOptions {
                add_generation_prompt: false,
                enable_thinking: None,
                continue_final_message: Some(field),
            },
        )
        .unwrap();
    model.tokenizer().encode(&prompt).unwrap()
}

// ---------------------------------------------------------------------------------------
// Authentication and the weights-hash check.
// ---------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn gateway_token_is_required() {
    let node = TestNode::start(&[]).await;
    let body = request("hi", 4);
    let url = format!("{}/v1/chat/completions", node.base);
    for auth in [
        None,
        Some("Bearer wrong"),
        Some(TOKEN),
        Some("Basic dGVzdA=="),
    ] {
        let mut r = node
            .client
            .post(&url)
            .header("x-eidola-weights-sha256", weights_hash())
            .json(&body);
        if let Some(a) = auth {
            r = r.header("authorization", a);
        }
        let r = r.send().await.unwrap();
        assert_eq!(r.status().as_u16(), 401, "{auth:?}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["type"], "authentication_error");
    }
    let r = node
        .client
        .get(format!("{}/v1/engine/info", node.base))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 401);
    // Authentication comes before the weights check: an unauthenticated caller learns
    // nothing about the weights.
    let r = node
        .client
        .post(&url)
        .header("x-eidola-weights-sha256", "00".repeat(32))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 401);
    // Health is unauthenticated and content-free.
    let r = node
        .client
        .get(format!("{}/healthz", node.base))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    // A dev-writable node says so, even in its health check.
    assert_eq!(
        r.text().await.unwrap().trim_end(),
        "ok; weights-storage=dev-writable"
    );
    assert_eq!(node.stats().submitted, 0);
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (1, 0),
        "nothing before reached the engine"
    );
}

/// A node configured with several caller tokens accepts each of them and nothing else.
#[tokio::test(flavor = "multi_thread")]
async fn every_listed_caller_token_is_accepted() {
    let second = "second-caller-token";
    let node = TestNode::start(&[(env::GATEWAY_TOKEN, &format!("{TOKEN} {second}"))]).await;
    let info = format!("{}/v1/engine/info", node.base);
    for (token, status) in [
        (TOKEN, 200),
        (second, 200),
        ("removed-caller-token", 401),
        (&format!("{TOKEN} {second}"), 401),
    ] {
        let r = node
            .client
            .get(&info)
            .bearer_auth(token)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), status, "{token}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn info_reports_the_node_identity() {
    let node = TestNode::start(&[]).await;
    let r = node
        .client
        .get(format!("{}/v1/engine/info", node.base))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["model"], MODEL_ID);
    assert_eq!(v["weights_sha256"], weights_hash());
    assert_eq!(v["weights_storage"], "dev-writable");
    assert_eq!(v["executor"], "cpu");
    // The key is always present; the CPU executor has no device.
    assert_eq!(v.get("device"), Some(&Value::Null));
    assert_eq!(v["build"]["crate"], "eidola-server-engine");
    assert!(v["build"].get("version").is_none());
    assert!(v["build"].get("git_sha").is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn weights_hash_mismatch_is_refused_before_admission() {
    let node = TestNode::start(&[]).await;
    let url = format!("{}/v1/chat/completions", node.base);
    let mut other = weights_hash().to_string();
    other.replace_range(..1, if other.starts_with('0') { "1" } else { "0" });
    for body in [request("hi", 4).to_string(), "this is not json".to_string()] {
        let r = node
            .client
            .post(&url)
            .bearer_auth(TOKEN)
            .header("x-eidola-weights-sha256", &other)
            .header("content-type", "application/json")
            .body(body.clone())
            .send()
            .await
            .unwrap();
        // Refused on the header alone: the body (even an unparseable one) is never read.
        assert_eq!(r.status().as_u16(), 412);
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["type"], "weights_hash_mismatch");

        let r = node
            .client
            .post(&url)
            .bearer_auth(TOKEN)
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 428);
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["type"], "weights_hash_required");
    }
    // Nothing reached the engine: no submission, no step, no admission slot held.
    assert_eq!(node.stats(), Stats::default());

    // The same request with the right hash (any case) is served.
    let r = node
        .client
        .post(&url)
        .bearer_auth(TOKEN)
        .header(
            "x-eidola-weights-sha256",
            weights_hash().to_ascii_uppercase(),
        )
        .json(&{
            let mut body = request("hi", 2);
            body["stream"] = true.into();
            body["stream_options"] = json!({"include_usage": true});
            body
        })
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    // Read to its end, the request has been submitted, and every command before it
    // handled: the engine publishes its counters before it steps.
    r.bytes().await.unwrap();
    let s = node.stats();
    assert_eq!((s.submitted, s.rejected), (1, 0));
}

// ---------------------------------------------------------------------------------------
// The strict request subset.
// ---------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn wrong_model_is_refused() {
    let node = TestNode::start(&[]).await;
    let mut body = request("hi", 4);
    body["model"] = "some-other-model".into();
    let (status, v) = node.chat_json(&body).await;
    assert_eq!(status, 404);
    assert_eq!(v["error"]["type"], "model_not_found");
    assert_eq!(node.stats(), Stats::default());
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (1, 0),
        "nothing before reached the engine"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn strict_schema_refuses_what_it_does_not_name() {
    let node = TestNode::start(&[]).await;
    let base = request("hi", 4);
    let with = |k: &str, v: Value| {
        let mut b = base.clone();
        b[k] = v;
        b
    };
    let cases = [
        with("n", 2.into()),
        with("seed", (-1).into()),
        with("seed", 7.5.into()),
        with("seed", "7".into()),
        with("seed", json!(u64::MAX)),
        with("logprobs", true.into()),
        with("chat_template_kwargs", json!({"enable_thinking": false})),
        with(
            "messages",
            json!([{"role": "user", "content": "hi", "extra": 1}]),
        ),
        with("messages", json!([{"role": "developer", "content": "hi"}])),
        with("messages", json!([])),
        with(
            "messages",
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]),
        ),
        with("stream_options", json!({"include_usage": true, "other": 1})),
        // The node answers only a stream carrying its usage.
        with("stream", false.into()),
        with("stream_options", Value::Null),
        with("stream_options", json!({"include_usage": false})),
        with("tool_choice", "required".into()),
        with(
            "tool_choice",
            json!({"type": "function", "function": {"name": "f"}}),
        ),
        with("stop", json!(["a", "b", "c", "d", "e"])),
        with("stop", "".into()),
        // One byte over the per-sequence cap, as one sequence or among four.
        with("stop", "x".repeat(MAX_STOP_BYTES + 1).into()),
        with(
            "stop",
            json!(["a", "b", "c", "é".repeat(MAX_STOP_BYTES / 2 + 1)]),
        ),
        with("max_completion_tokens", 0.into()),
        with("top_p", 0.0.into()),
        with("temperature", (-1.0).into()),
        with("cache_key", "too-short".into()),
        with("cache_key", "A".repeat(43).replace('A', "+").into()),
        with("cache_key", format!("{}=", "A".repeat(43)).into()),
        with("cache_key", 5.into()),
        // A valid key, then a field that fails to parse.
        {
            let mut b = with("cache_key", "A".repeat(43).into());
            b["best_of"] = 7.into();
            b
        },
        // Continuations outside the rule: another field, a value of another type, a
        // generation prompt asked for as well, one turned off with nothing continued,
        // a final message that is not an assistant's, one that called tools, and a
        // reasoning continued past an answer.
        with("continue_final_message", "tool_calls".into()),
        with("continue_final_message", 1.into()),
        {
            let mut b = continued("partial", "", json!(true));
            b["add_generation_prompt"] = true.into();
            b
        },
        with("add_generation_prompt", false.into()),
        with("continue_final_message", true.into()),
        {
            let mut b = continued("partial", "", json!(true));
            b["messages"][1]["tool_calls"] = json!([{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
            b
        },
        continued("an answer", "thinking", json!("reasoning_content")),
        with(
            "messages",
            json!([{"role": "assistant", "content": "x", "reasoning": "vLLM's spelling"}]),
        ),
    ];
    for body in &cases {
        let (status, v) = node.chat_json(body).await;
        assert_eq!(status, 400, "{body}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
    }
    // A refused request never reaches the engine.
    assert_eq!(node.stats(), Stats::default());
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (1, 0),
        "nothing before reached the engine"
    );

    // The fields the gateway forwards today, explicit nulls included, are accepted.
    let ok = json!({
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}], "name": "u"},
        ],
        "max_completion_tokens": 2,
        "temperature": null,
        "top_p": null,
        "stream": true,
        "stream_options": {"include_usage": true},
        "stop": null,
        "cache_key": "A".repeat(43),
    });
    let (status, v) = node.chat_json(&ok).await;
    assert_eq!(status, 200, "{v}");

    // Four sequences of exactly the cap are accepted.
    let mut at_cap = request("hi", 2);
    at_cap["stop"] =
        json!(["\u{1}", "\u{2}", "\u{3}", "é"].map(|c: &str| c.repeat(MAX_STOP_BYTES / c.len())));
    let (status, v) = node.chat_json(&at_cap).await;
    assert_eq!(status, 200, "{v}");
}

// ---------------------------------------------------------------------------------------
// Responses.
// ---------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn the_answer_matches_the_engine_token_for_token() {
    let node = TestNode::start(&[]).await;
    for (text, max) in [("Hello there", 12), (LONG_TEXT, 20), ("x", 1)] {
        let prompt = prompt_tokens(text);
        let n_prompt = prompt.len();
        let (tokens, finish) = direct_greedy(prompt, max);
        let (expected, reason) = expected_output(&tokens, finish);

        let (status, v) = node.chat_json(&request(text, max)).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["model"], MODEL_ID);
        assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert!(v["created"].as_u64().unwrap() > 0);
        let choice = &v["choices"][0];
        assert_eq!(v["choices"].as_array().unwrap().len(), 1);
        assert_eq!(choice["index"], 0);
        assert_eq!(choice["finish_reason"], reason);
        let message = &choice["message"];
        assert_eq!(message["role"], "assistant");
        assert_eq!(
            text_of(message, "reasoning_content"),
            expected.reasoning_content
        );
        assert_eq!(text_of(message, "content"), expected.content);
        assert!(message.get("tool_calls").is_none());

        let usage = &v["usage"];
        assert_eq!(usage["prompt_tokens"], n_prompt);
        assert_eq!(usage["completion_tokens"], tokens.len());
        assert_eq!(usage["total_tokens"], n_prompt + tokens.len());
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
    }
    let s = node
        .wait_for(Duration::from_secs(5), |s| s.finished == 3)
        .await;
    assert_eq!((s.submitted, s.cancelled, s.in_engine), (3, 0, 0));
}

/// A seed is the engine's: the node answers a seeded request with exactly the tokens the
/// engine alone draws with that seed (the node drafting, the direct run not), the same
/// again on every repeat, sent one after another or together. A continuation of a
/// length-cut answer with the same seed, whose prompt tokenizes to the first prompt
/// followed by the tokens generated so far, generates the rest of the uninterrupted
/// answer. Another seed answers differently.
#[tokio::test(flavor = "multi_thread")]
async fn a_seeded_answer_is_the_engines_draw_and_continues_where_it_was_cut() {
    const MAX: u32 = 16;
    const SEED: u64 = 8_675_309_000;
    let node = TestNode::start(&[]).await;
    let top_k = loaded().defaults().top_k;
    let sampled = |seed| SamplingParams::new(1.0, top_k, 1.0, 0.0, seed).unwrap();
    let ask = |content: &str, max: u32, seed: u64| {
        let mut b = continued(content, "a thought", json!(true));
        b["temperature"] = 1.0.into();
        b["top_p"] = 1.0.into();
        b["seed"] = seed.into();
        b["max_completion_tokens"] = max.into();
        b
    };
    let base = ask("The answer so far", MAX, SEED);
    let prompt = continued_prompt_tokens(&base, "content");
    let (tokens, finish) = direct(prompt.clone(), MAX, sampled(SEED));
    let (expected, reason) = expected_output_in(&tokens, finish, Some("content"));

    let alone = [node.chat_json(&base).await, node.chat_json(&base).await];
    let together = futures_util::future::join_all((0..3).map(|_| node.chat_json(&base))).await;
    for (status, v) in alone.iter().chain(&together) {
        assert_eq!(*status, 200, "{v}");
        let choice = &v["choices"][0];
        assert_eq!(
            text_of(&choice["message"], "content"),
            expected.content,
            "{v}"
        );
        assert_eq!(choice["finish_reason"], reason, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], tokens.len(), "{v}");
    }

    let other = node
        .chat_json(&ask("The answer so far", MAX, SEED + 1))
        .await
        .1;
    assert_ne!(
        text_of(&other["choices"][0]["message"], "content"),
        expected.content,
        "another seed answers differently"
    );

    let mut checked = 0;
    for cut in 1..tokens.len() as u32 {
        let (status, v) = node.chat_json(&ask("The answer so far", cut, SEED)).await;
        assert_eq!(status, 200, "{v}");
        let choice = &v["choices"][0];
        if choice["continuable"] != true {
            continue;
        }
        let so_far = format!(
            "The answer so far{}",
            text_of(&choice["message"], "content")
        );
        let next = ask(&so_far, MAX - cut, SEED);
        let mut resumed = prompt.clone();
        resumed.extend(&tokens[..cut as usize]);
        if continued_prompt_tokens(&next, "content") != resumed {
            continue;
        }
        let (status, v) = node.chat_json(&next).await;
        assert_eq!(status, 200, "{v}");
        let (rest, _) = expected_output_in(&tokens[cut as usize..], finish, Some("content"));
        assert_eq!(
            text_of(&v["choices"][0]["message"], "content"),
            rest.content,
            "cut at {cut}: {v}"
        );
        assert_eq!(
            v["usage"]["completion_tokens"],
            tokens.len() - cut as usize,
            "cut at {cut}"
        );
        checked += 1;
    }
    assert!(checked > 0, "some cut must resume exactly");
}

/// `top_k` and `min_p` are the engine's: a seeded request naming them is answered with
/// exactly the tokens the engine alone draws under those filters (the node drafting, the
/// direct run not), and the filters change the answer relative to the model's defaults.
/// `top_k` -1 is every token, as 0 is.
#[tokio::test(flavor = "multi_thread")]
async fn top_k_and_min_p_filter_the_engines_draw() {
    const MAX: u32 = 12;
    let node = TestNode::start(&[]).await;
    let defaults = loaded().defaults();
    let ask = |seed: u64, filters: Value| {
        let mut b = continued("The answer so far", "a thought", json!(true));
        b["temperature"] = 1.5.into();
        b["top_p"] = 1.0.into();
        b["seed"] = seed.into();
        b["max_completion_tokens"] = MAX.into();
        for (key, value) in filters.as_object().unwrap() {
            b[key] = value.clone();
        }
        b
    };
    let prompt = continued_prompt_tokens(&ask(0, json!({})), "content");
    let mut changed = 0;
    for seed in [3, 1_000_003, 8_675_309] {
        for (filters, top_k, min_p) in [
            (json!({"top_k": 2, "min_p": 0.0}), 2, 0.0),
            (json!({"min_p": 0.3}), defaults.top_k, 0.3),
            (json!({"top_k": -1, "min_p": 0.05}), 0, 0.05),
            (json!({"top_k": 0}), 0, 0.0),
        ] {
            let params = SamplingParams::new(1.5, top_k, 1.0, min_p, seed).unwrap();
            let (tokens, finish) = direct(prompt.clone(), MAX, params);
            let (expected, reason) = expected_output_in(&tokens, finish, Some("content"));
            let (status, v) = node.chat_json(&ask(seed, filters.clone())).await;
            assert_eq!(status, 200, "{v}");
            let choice = &v["choices"][0];
            assert_eq!(
                text_of(&choice["message"], "content"),
                expected.content,
                "seed {seed}, {filters}"
            );
            assert_eq!(choice["finish_reason"], reason, "{v}");
            let plain = SamplingParams::new(1.5, defaults.top_k, 1.0, 0.0, seed).unwrap();
            if direct(prompt.clone(), MAX, plain).0 != tokens {
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "the filters must change some answer");
}

/// One raw HTTP/1.1 exchange with the node: the response head, and each chunk of its
/// chunked body with the instant it was read.
async fn raw_exchange(
    node: &TestNode,
    request: String,
) -> (String, Vec<(std::time::Instant, Vec<u8>)>) {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    let addr = node.base.strip_prefix("http://").unwrap();
    let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
    socket.write_all(request.as_bytes()).await.unwrap();
    let mut reader = BufReader::new(socket);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        head.push_str(&line);
        if line == "\r\n" {
            break;
        }
    }
    let mut chunks = Vec::new();
    if !head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return (head, chunks);
    }
    loop {
        let mut size = String::new();
        reader.read_line(&mut size).await.unwrap();
        let size = usize::from_str_radix(size.trim(), 16).unwrap();
        let mut chunk = vec![0; size + 2];
        reader.read_exact(&mut chunk).await.unwrap();
        chunk.truncate(size);
        if size == 0 {
            return (head, chunks);
        }
        chunks.push((std::time::Instant::now(), chunk));
    }
}

/// A body that fails to arrive whole (a malformed chunked upload) is refused as a bad
/// request, not as too large.
#[tokio::test(flavor = "multi_thread")]
async fn a_broken_upload_is_not_called_too_large() {
    let node = TestNode::start(&[]).await;
    let broken = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: node\r\nauthorization: Bearer {TOKEN}\r\n\
         x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
         transfer-encoding: chunked\r\nconnection: close\r\n\r\n5\r\n{{\"mo\r\nzz\r\n",
        weights_hash()
    );
    let (refused, _) = raw_exchange(&node, broken).await;
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
}

/// A streamed answer is written as frames: every HTTP chunk is exactly the cadence's
/// frame size, padding included, the writes are at least a tick apart, and what the
/// frames carry reads back as the stream's events.
///
/// The spacing is measured by when frames arrive at the client, not when they are
/// written. A frame never arrives before it is written, so the last arrives at least
/// n - 1 ticks after the first is written; only the first frame's delivery delay can
/// shorten the measured span. The test allows that delay up to one tick and requires
/// n - 2 ticks between the first and last arrival, which frames written back to back
/// still fall far short of.
#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_answer_is_frames_of_one_size_on_a_tick() {
    use eidola_common::engine_protocol::STREAM_CADENCE;
    use eidola_common::stream_shape::{StreamEvent, StreamReader};
    let node = TestNode::start(&[]).await;
    let mut body = request(LONG_TEXT, 24);
    body["stream"] = true.into();
    body["stream_options"] = json!({"include_usage": true});
    let body = body.to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nhost: node\r\nauthorization: Bearer {TOKEN}\r\n\
         x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{body}",
        weights_hash(),
        body.len()
    );
    let (head, chunks) = raw_exchange(&node, request).await;
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    // At least three frames, so the spacing bound below asks for a tick or more.
    assert!(chunks.len() > 2, "{} frames", chunks.len());
    for (_, chunk) in &chunks {
        assert_eq!(chunk.len(), STREAM_CADENCE.frame_bytes());
    }
    // n frames are written across at least n - 1 ticks; one tick of slack absorbs a
    // late first arrival (see the doc comment).
    let span = chunks.last().unwrap().0 - chunks[0].0;
    let ticks = u32::try_from(chunks.len() - 2).unwrap();
    assert!(
        span >= STREAM_CADENCE.tick() * ticks,
        "{} frames in {span:?}",
        chunks.len()
    );
    let mut reader = StreamReader::new();
    for (_, chunk) in &chunks {
        reader.push(chunk);
    }
    let mut events = Vec::new();
    while let Some(event) = reader.next_event().unwrap() {
        events.push(event);
    }
    assert_eq!(events.last(), Some(&StreamEvent::Done));
    let chunk_count = events
        .iter()
        .filter(|e| matches!(e, StreamEvent::Json(_)))
        .count();
    assert!(
        chunk_count >= 3,
        "role, deltas, finish and usage: {events:?}"
    );
}

/// Every response that is not a stream is padded to a size bucket, with its length to
/// match: the chat handler's refusal of a body (one asking for a blocking answer), a
/// refusal before any handler runs, an unknown path, the health check.
#[tokio::test(flavor = "multi_thread")]
async fn every_other_response_is_padded_to_a_bucket() {
    let node = TestNode::start(&[]).await;
    let mut blocking = request("hi", 4);
    blocking["stream"] = false.into();
    let refused_body = node.chat(&blocking).send().await.unwrap();
    let refused = node
        .client
        .post(format!("{}/v1/chat/completions", node.base))
        .json(&request("hi", 4))
        .send()
        .await
        .unwrap();
    let missing = node
        .client
        .get(format!("{}/v1/nothing-here", node.base))
        .send()
        .await
        .unwrap();
    let health = node
        .client
        .get(format!("{}/healthz", node.base))
        .send()
        .await
        .unwrap();
    for (what, response, status) in [
        ("refused body", refused_body, 400),
        ("refusal", refused, 401),
        ("unknown path", missing, 404),
        ("health", health, 200),
    ] {
        assert_eq!(response.status().as_u16(), status, "{what}");
        let declared = response.content_length();
        let bytes = response.bytes().await.unwrap();
        assert_eq!(declared, Some(bytes.len() as u64), "{what}");
        assert!(
            bytes.len().is_power_of_two()
                && bytes.len() >= eidola_common::stream_shape::MIN_BODY_BUCKET,
            "{what}: {} bytes",
            bytes.len()
        );
        if what != "unknown path" && what != "health" {
            let _: Value = serde_json::from_slice(&bytes).expect("still JSON");
        }
    }
}

fn parse_chunks(events: &[String]) -> (Vec<Value>, bool) {
    let done = events.last().map(String::as_str) == Some("[DONE]");
    let chunks = events
        .iter()
        .filter(|e| e.as_str() != "[DONE]")
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    (chunks, done)
}

#[tokio::test(flavor = "multi_thread")]
async fn streaming_shapes_text_and_usage() {
    let node = TestNode::start(&[]).await;
    let mut body = request(LONG_TEXT, 16);
    let (_, plain) = node.chat_json(&body).await;

    body["stream"] = true.into();
    body["stream_options"] = json!({"include_usage": true});
    let events = node.chat_stream(&body).await;
    let (chunks, done) = parse_chunks(&events);
    assert!(done, "the stream ends with [DONE]");
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"));
    for c in &chunks {
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["id"], id);
        assert_eq!(c["model"], MODEL_ID);
    }
    // Role first.
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    // Then deltas; exactly one finish; then the usage chunk with no choices.
    let usage_chunk = chunks.last().unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    let finish_chunks: Vec<&Value> = chunks
        .iter()
        .filter(|c| {
            c["choices"]
                .get(0)
                .is_some_and(|ch| !ch["finish_reason"].is_null())
        })
        .collect();
    assert_eq!(finish_chunks.len(), 1);
    let finish = &finish_chunks[0]["choices"][0];
    assert_eq!(
        finish["finish_reason"],
        plain["choices"][0]["finish_reason"]
    );
    assert_eq!(finish["delta"], json!({}));
    let (mut reasoning, mut content) = (String::new(), String::new());
    for c in &chunks[1..chunks.len() - 2] {
        let delta = &c["choices"][0]["delta"];
        assert!(delta.get("role").is_none());
        let keys: Vec<&String> = delta.as_object().unwrap().keys().collect();
        assert!(
            !keys.is_empty() || c.get("usage").is_some(),
            "an empty delta carries the running count"
        );
        assert!(
            keys.iter()
                .all(|k| ["reasoning_content", "content", "tool_calls"].contains(&k.as_str()))
        );
        reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or(""));
        content.push_str(delta["content"].as_str().unwrap_or(""));
    }
    let message = &plain["choices"][0]["message"];
    assert_eq!(reasoning, text_of(message, "reasoning_content"));
    assert_eq!(content, text_of(message, "content"));
    assert_eq!(usage_chunk["usage"], plain["usage"]);

    // With include_usage the role chunk and every delta chunk carry the running
    // count, which the gateway bills a stream it cuts short by: the prompt from the
    // start, and completion tokens that only grow, up to the final count.
    assert_eq!(
        chunks[0]["usage"]["prompt_tokens"],
        plain["usage"]["prompt_tokens"]
    );
    assert_eq!(chunks[0]["usage"]["completion_tokens"], 0);
    let mut last = 0;
    for c in &chunks[1..chunks.len() - 2] {
        let running = c["usage"]["completion_tokens"]
            .as_u64()
            .expect("a delta chunk carries the running count");
        assert!(running >= last && running > 0, "{running} after {last}");
        assert_eq!(c["usage"]["prompt_tokens"], plain["usage"]["prompt_tokens"]);
        last = running;
    }
    assert!(last <= plain["usage"]["completion_tokens"].as_u64().unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_sequences_truncate_the_output_and_end_the_request() {
    let node = TestNode::start(&[]).await;
    let max = 32;
    let (_, full) = node.chat_json(&request(LONG_TEXT, max)).await;
    let message = &full["choices"][0]["message"];
    let full_text = text_of(message, "reasoning_content") + &text_of(message, "content");
    // A stop sequence taken from the middle of what the model says.
    let chars: Vec<char> = full_text.chars().collect();
    assert!(chars.len() >= 8, "{full_text:?}");
    let stop: String = chars[chars.len() / 2..chars.len() / 2 + 3].iter().collect();
    let cut = full_text.find(&stop).unwrap();

    // Room past the stop for the engine to keep generating until the cancel reaches
    // it, however late the stream's reader sees the stop: greedy, the output up to
    // the stop is the same, and a request that ran out its tokens first would end
    // `finished`, not cancelled.
    let mut body = request(LONG_TEXT, 16 * max);
    body["stop"] = json!([stop, "\u{1}never\u{1}"]);
    for stream in [false, true] {
        let (text, finish, usage) = if stream {
            body["stream"] = true.into();
            body["stream_options"] = json!({"include_usage": true});
            let (chunks, _) = parse_chunks(&node.chat_stream(&body).await);
            let mut text = String::new();
            let mut finish = Value::Null;
            for c in &chunks {
                if let Some(ch) = c["choices"].get(0) {
                    text.push_str(ch["delta"]["reasoning_content"].as_str().unwrap_or(""));
                    text.push_str(ch["delta"]["content"].as_str().unwrap_or(""));
                    if !ch["finish_reason"].is_null() {
                        finish = ch["finish_reason"].clone();
                    }
                }
            }
            (text, finish, chunks.last().unwrap()["usage"].clone())
        } else {
            let (status, v) = node.chat_json(&body).await;
            assert_eq!(status, 200);
            let m = &v["choices"][0]["message"];
            (
                text_of(m, "reasoning_content") + &text_of(m, "content"),
                v["choices"][0]["finish_reason"].clone(),
                v["usage"].clone(),
            )
        };
        assert_eq!(text, full_text[..cut], "stream={stream}");
        assert_eq!(finish, "stop");
        let used = usage["completion_tokens"].as_u64().unwrap();
        assert!(used >= 1 && used < max as u64, "{used}");
    }
    // Both stopped requests were cancelled in the engine, not run to max_tokens.
    let s = node
        .wait_for(Duration::from_secs(5), |s| s.in_engine == 0)
        .await;
    assert_eq!(s.cancelled, 2, "{s:?}");
}

/// A step that gives out no text still reports the running count: while the stop
/// matcher holds back the beginning of a stop sequence the output then departs from,
/// chunks with an empty delta carry the count, so a stream cut there is billed for the
/// tokens generated.
#[tokio::test(flavor = "multi_thread")]
async fn held_back_steps_report_the_running_count() {
    let node = TestNode::start(&[]).await;
    let max = 32;
    let mut body = request(LONG_TEXT, max);
    let (_, plain) = node.chat_json(&body).await;
    let message = &plain["choices"][0]["message"];
    let full_text = text_of(message, "reasoning_content") + &text_of(message, "content");
    // The end of the text, then a character the model never says: held back step
    // after step, and never matched.
    let chars: Vec<char> = full_text.chars().collect();
    assert!(chars.len() >= 40, "{full_text:?}");
    let held: String = chars[chars.len() - 40..].iter().collect();
    body["stop"] = json!([held + "\u{1}"]);
    body["stream"] = true.into();
    body["stream_options"] = json!({"include_usage": true});
    let (chunks, done) = parse_chunks(&node.chat_stream(&body).await);
    assert!(done);

    let mut text = String::new();
    let mut counts_alone = 0;
    let mut last = 0;
    for c in &chunks[1..chunks.len() - 2] {
        let choice = &c["choices"][0];
        assert!(choice["finish_reason"].is_null());
        let running = c["usage"]["completion_tokens"]
            .as_u64()
            .expect("every chunk before the finish carries the running count");
        if choice["delta"] == json!({}) {
            assert!(running > last, "a count alone is sent only when it moved");
            counts_alone += 1;
        }
        assert!(running >= last);
        last = running;
        text.push_str(choice["delta"]["reasoning_content"].as_str().unwrap_or(""));
        text.push_str(choice["delta"]["content"].as_str().unwrap_or(""));
    }
    assert!(
        counts_alone > 1,
        "{counts_alone} steps reported a count alone"
    );
    assert_eq!(text, full_text, "held-back text is released whole");
    assert_eq!(chunks.last().unwrap()["usage"], plain["usage"]);
}

/// A long stop sequence that the output never begins does not delay the stream: text is
/// released as it is generated.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_stop_sequence_does_not_hold_back_the_stream() {
    let node = TestNode::start(&[]).await;
    let mut body = request(LONG_TEXT, 24);
    let (_, plain) = node.chat_json(&body).await;
    body["stop"] = json!(["\u{1}".repeat(eidola_server_engine::api::MAX_STOP_BYTES)]);
    body["stream"] = true.into();
    let (chunks, _) = parse_chunks(&node.chat_stream(&body).await);
    let deltas: Vec<&Value> = chunks
        .iter()
        .filter_map(|c| c["choices"].get(0))
        .filter(|ch| ch["finish_reason"].is_null() && ch["delta"].get("role").is_none())
        .collect();
    assert!(deltas.len() > 4, "text streamed in {} deltas", deltas.len());
    let text: String = deltas
        .iter()
        .map(|d| {
            d["delta"]["reasoning_content"]
                .as_str()
                .unwrap_or("")
                .to_string()
                + d["delta"]["content"].as_str().unwrap_or("")
        })
        .collect();
    let m = &plain["choices"][0]["message"];
    assert_eq!(
        text,
        text_of(m, "reasoning_content") + &text_of(m, "content")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn max_tokens_ends_with_length() {
    let node = TestNode::start(&[]).await;
    let (tokens, finish) = direct_greedy(prompt_tokens(LONG_TEXT), 5);
    let (_, v) = node.chat_json(&request(LONG_TEXT, 5)).await;
    assert_eq!(v["usage"]["completion_tokens"], tokens.len());
    let expected = if finish == FinishReason::Length {
        "length"
    } else {
        "stop"
    };
    assert_eq!(v["choices"][0]["finish_reason"], expected);
}

/// A `length` ending says whether it can be continued exactly: the choice's
/// `continuable` is the chat layer's verdict over the very tokens the engine
/// generated (`OutputParser::resumes_exactly`, the decoder's lossy UTF-8
/// included), on both transports, and absent on any other ending.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_says_whether_it_can_be_continued_exactly() {
    let node = TestNode::start(&[]).await;
    let model = loaded();
    let mut checked = 0;
    for max in [1u32, 2, 3, 5, 8, 13] {
        let (tokens, finish) = direct_greedy(prompt_tokens(LONG_TEXT), max);
        let (_, v) = node.chat_json(&request(LONG_TEXT, max)).await;
        let choice = &v["choices"][0];
        if finish != FinishReason::Length {
            assert!(choice.get("continuable").is_none(), "{v}");
            continue;
        }
        let mut detok = eidola_engine_chat::Detokenizer::new(true);
        let mut parser =
            OutputParser::new(OutputConfig::new(None, None), PrefixedCallIds("c".into()));
        for &t in &tokens {
            parser.push_text(&detok.push(model.tokenizer(), t).unwrap());
        }
        parser.push_text(&detok.finish());
        if detok.is_lossy() {
            parser.mark_lossy();
        }
        parser.finish(StopCause::MaxTokens);
        let expected = parser.resumes_exactly();
        assert_eq!(choice["continuable"], expected, "max {max}: {v}");

        let mut body = request(LONG_TEXT, max);
        body["stream"] = true.into();
        let (chunks, _) = parse_chunks(&node.chat_stream(&body).await);
        let finish_choice = chunks
            .iter()
            .filter_map(|c| c["choices"].get(0))
            .find(|c| c["finish_reason"] == "length")
            .expect("a finishing chunk");
        assert_eq!(finish_choice["continuable"], expected, "max {max} streamed");
        checked += 1;
    }
    assert!(checked > 0, "some ceiling must cut the dev model off");
}

/// The chat layer's verdict over `tokens` generated after a prompt that ended inside
/// the final message's `continuing` field — what the node reports when nothing else of
/// its own makes a continuation impossible.
fn parser_verdict(tokens: &[u32], continuing: Option<&'static str>) -> bool {
    let model = loaded();
    let mut detok = eidola_engine_chat::Detokenizer::new(true);
    let mut parser = OutputParser::new(
        OutputConfig::new(None, None).continuing_in(continuing),
        PrefixedCallIds("c".into()),
    );
    for &t in tokens {
        parser.push_text(&detok.push(model.tokenizer(), t).unwrap());
    }
    parser.push_text(&detok.finish());
    if detok.is_lossy() {
        parser.mark_lossy();
    }
    parser.finish(StopCause::MaxTokens);
    parser.resumes_exactly()
}

/// A `length` ending at the **context window** is never continuable: a
/// continuation's prompt would be the whole window or more, which the node refuses
/// (`context_length_exceeded`). Only a request whose own `max_completion_tokens`
/// stopped it below the window's room can be. Run on a continuation of an answer
/// (whose output needs no opening `<think>`, so the dev model's text can be
/// exact), with the window just past its prompt: no limit, and a limit at or past
/// the room, each end at the window and report `false` although the chat layer's
/// own verdict over the same tokens is `true`; a limit below the room reports the
/// chat layer's verdict. The continuation the client would then send is refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_at_the_context_window_is_not_continuable() {
    let base = continued("The answer so far", "a thought", json!(true));
    let prompt = continued_prompt_tokens(&base, "content");
    let room = 6u32;
    let len = (prompt.len() as u32 + room).to_string();
    let node = TestNode::start(&[(env::MAX_MODEL_LEN, len.as_str())]).await;
    let (tokens, finish) = direct_greedy(prompt.clone(), room);
    assert_eq!(
        finish,
        FinishReason::Length,
        "the dev model runs to the window here"
    );
    assert!(
        parser_verdict(&tokens, Some("content")),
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
        let message = &choice["message"];
        next["messages"][1]["content"] = json!(format!(
            "The answer so far{}",
            message["content"].as_str().unwrap_or("")
        ));
        next["max_completion_tokens"] = 4.into();
        let (status, v) = node.chat_json(&next).await;
        assert_eq!(
            status, 400,
            "the continuation it did not offer is refused: {v}"
        );
        assert_eq!(v["error"]["type"], "context_length_exceeded");
    }

    // Below the room, the request's own limit stopped it: the chat layer decides.
    let (below, _) = direct_greedy(prompt, room - 2);
    let (_, v) = node.chat_json(&with_limit(Some(room - 2))).await;
    assert_eq!(
        v["choices"][0]["continuable"],
        parser_verdict(&below, Some("content")),
        "{v}"
    );
}

/// A generation that KV memory cannot grow ends `length` like one cut by its limit, but
/// is never continuable: a continuation's prompt is the same tokens and needs at least
/// the memory this one ran out of. On a pool holding the prompt and a few blocks more,
/// the same tokens cut by `max_completion_tokens` instead are continuable.
#[tokio::test(flavor = "multi_thread")]
async fn a_length_ending_out_of_kv_memory_is_not_continuable() {
    // A conversation whose dev-model output up to the memory bound is valid UTF-8,
    // so the chat layer alone would call the cut exact.
    let base = continued("The answer so far", "a thought about it", json!(true));
    let prompt = continued_prompt_tokens(&base, "content");
    // The null block, the prompt's blocks, and two more.
    let blocks = (1 + prompt.len().div_ceil(16) + 2).to_string();
    let node = TestNode::start(&[(env::KV_BLOCKS, blocks.as_str())]).await;
    let finishing = |events: &[String]| {
        let (chunks, done) = parse_chunks(events);
        assert!(done, "{events:?}");
        let choice = chunks
            .iter()
            .filter_map(|c| c["choices"].get(0))
            .find(|c| !c["finish_reason"].is_null())
            .expect("a finishing chunk")
            .clone();
        let usage = chunks.last().unwrap()["usage"].clone();
        (choice, usage["completion_tokens"].as_u64().unwrap() as u32)
    };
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
    assert!(
        parser_verdict(&tokens, Some("content")),
        "the chat layer alone would call this cut exact, so only memory can refuse it"
    );

    body["max_completion_tokens"] = generated.into();
    let (choice, cut) = finishing(&node.chat_stream(&body).await);
    assert_eq!(cut, generated);
    assert_eq!(choice["finish_reason"], "length", "{choice}");
    assert_eq!(
        choice["continuable"], true,
        "the same tokens, cut by the limit: {choice}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn client_disconnect_cancels_in_the_engine() {
    let node = TestNode::start(&[]).await;
    let mut body = request("Tell me a very long story.", 1000);
    body["stream"] = true.into();
    let response = node.chat(&body).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let mut stream = response.bytes_stream();
    // Read until generated text arrives, so the request is running in the engine.
    let mut seen = String::new();
    while !seen.contains("reasoning_content") && !seen.contains("\"content\":\"") {
        seen.push_str(&String::from_utf8_lossy(
            &stream.next().await.unwrap().unwrap(),
        ));
    }
    node.wait_for(Duration::from_secs(5), |s| s.in_engine == 1)
        .await;
    drop(stream);

    let s = node
        .wait_for(Duration::from_secs(10), |s| s.in_engine == 0)
        .await;
    assert_eq!((s.cancelled, s.finished), (1, 0), "{s:?}");
    // It stopped long before its 1000 tokens: steps stay far below that.
    assert!(s.engine_steps < 500, "{s:?}");
    let steps = s.engine_steps;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        node.stats().engine_steps,
        steps,
        "nothing runs after the cancel"
    );

    // The node keeps serving.
    let (status, _) = node.chat_json(&request("hi", 2)).await;
    assert_eq!(status, 200);
}

/// A request still waiting for a seat produces no events, so only dropping its guard can
/// cancel it.
#[tokio::test(flavor = "multi_thread")]
async fn disconnect_while_queued_cancels_in_the_engine() {
    let node = TestNode::start(&[(env::MAX_SEQS, "1")]).await;
    let mut long = request("Tell me a very long story.", 1000);
    long["stream"] = true.into();
    let running = node.chat(&long).send().await.unwrap();
    let mut running = running.bytes_stream();
    let mut seen = String::new();
    while !seen.contains("reasoning_content") && !seen.contains("\"content\":\"") {
        seen.push_str(&String::from_utf8_lossy(
            &running.next().await.unwrap().unwrap(),
        ));
    }
    let queued = node.chat(&long).send().await.unwrap();
    assert_eq!(queued.status().as_u16(), 200);
    let mut queued = queued.bytes_stream();
    let role = String::from_utf8_lossy(&queued.next().await.unwrap().unwrap()).to_string();
    assert!(role.contains("\"role\":\"assistant\""), "{role}");
    node.wait_for(Duration::from_secs(5), |s| s.in_engine == 2)
        .await;
    drop(queued);
    let s = node
        .wait_for(Duration::from_secs(10), |s| s.cancelled == 1)
        .await;
    assert_eq!(s.in_engine, 1, "the running request is untouched: {s:?}");
    drop(running);
    node.wait_for(Duration::from_secs(10), |s| s.in_engine == 0)
        .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn admission_is_bounded() {
    let node = TestNode::start(&[(env::MAX_REQUESTS, "1")]).await;
    let mut long = request("Tell me a very long story.", 1000);
    long["stream"] = true.into();
    let response = node.chat(&long).send().await.unwrap();
    let mut stream = response.bytes_stream();
    stream.next().await.unwrap().unwrap();

    let (status, v) = node.chat_json(&request("hi", 2)).await;
    assert_eq!(status, 503);
    assert_eq!(v["error"]["type"], "overloaded");
    // The only admission permit is busy. Neither health probe needs a permit
    // or reveals the node's occupancy.
    for path in ["/health/live", "/health/ready"] {
        let response = node
            .client
            .get(format!("{}{path}", node.base))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200, "{path}");
        assert_eq!(response.headers()["cache-control"], "no-store");
        let body = response.text().await.unwrap();
        assert_eq!(body.trim_end(), "ok");
        assert_eq!(body.len(), eidola_common::stream_shape::body_bucket(2));
    }
    // The overloaded request was never submitted.
    let s = node
        .wait_for(Duration::from_secs(5), |s| s.submitted >= 1)
        .await;
    assert_eq!(s.submitted, 1);

    drop(stream);
    node.wait_for(Duration::from_secs(10), |s| s.in_engine == 0)
        .await;
    // The slot is released with the request: the next one is admitted.
    let mut admitted = false;
    for _ in 0..100 {
        let (status, _) = node.chat_json(&request("hi", 2)).await;
        if status == 200 {
            admitted = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(admitted);
}

/// Bodies being read or parsed are bounded by the preparation slots, and a request that
/// finds them all taken waits for one rather than being refused: with every slot held by
/// an upload that never finishes, a complete request holds its admission permit and waits,
/// a request past the admission bound is refused `overloaded` unread, and the waiting one
/// is served once an upload goes away.
#[tokio::test(flavor = "multi_thread")]
async fn reading_bodies_is_bounded_by_the_preparation_slots() {
    use eidola_common::engine_deployment::PREPARATION_SLOTS;
    use std::io::Write;
    let slots = PREPARATION_SLOTS as usize;
    let permits = (slots + 1).to_string();
    let node = TestNode::start(&[(env::MAX_REQUESTS, &permits)]).await;
    let addr = node.base.strip_prefix("http://").unwrap();
    // An upload that sends its head and a few body bytes, then nothing.
    let stall = || {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: {addr}\r\nauthorization: Bearer {TOKEN}\r\n\
             x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
             content-length: 1000000\r\n\r\n{{\"model\":",
            weights_hash()
        );
        s.write_all(head.as_bytes()).unwrap();
        s
    };
    let mut stalled: Vec<_> = (0..slots).map(|_| stall()).collect();
    let start = std::time::Instant::now();
    while node.preparing.available_permits() != 0 || node.admission.in_flight() as usize != slots {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the uploads took every slot"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // A complete request takes the last permit and waits for a slot.
    let waiting = tokio::spawn({
        let send = node.chat(&request("hi", 1)).send();
        async move { send.await.unwrap().status() }
    });
    let start = std::time::Instant::now();
    while (node.admission.in_flight() as usize) != slots + 1 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the request was admitted"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!waiting.is_finished(), "it waits for a preparation slot");

    // Past the admission bound a request is refused at once, unread.
    let (status, v) = node.chat_json(&request("hi", 1)).await;
    assert_eq!(status, 503);
    assert_eq!(v["error"]["type"], "overloaded");
    assert_eq!(node.stats().submitted, 0, "nothing was submitted");

    // An upload going away frees its slot, and the waiting request is served.
    drop(stalled.pop());
    let status = tokio::time::timeout(Duration::from_secs(30), waiting)
        .await
        .expect("the waiting request was served")
        .unwrap();
    assert_eq!(status.as_u16(), 200);
    drop(stalled);
}

/// A refusal that quotes the request is small however large what it quotes: an unknown
/// field named by 31 MiB of text is refused with a message cut to `MAX_MESSAGE_BYTES`.
#[tokio::test(flavor = "multi_thread")]
async fn refusals_do_not_echo_large_input() {
    let node = TestNode::start(&[]).await;
    let mut body = request("hi", 1);
    body[&"f".repeat(31 << 20)] = 1.into();
    let response = node.chat(&body).send().await.unwrap();
    assert_eq!(response.status().as_u16(), 400);
    let bytes = response.bytes().await.unwrap();
    assert!(bytes.len() < 64 << 10, "{} bytes", bytes.len());
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("invalid request body: unknown field"),
        "{v}"
    );
}

/// An upload that stalls past the body-read deadline gives its preparation slot back:
/// with every slot held by a stalled upload, a complete request waits, and is served once
/// the deadline has refused them.
#[tokio::test(flavor = "multi_thread")]
async fn stalled_uploads_are_refused_at_the_deadline() {
    use eidola_common::engine_deployment::PREPARATION_SLOTS;
    use std::io::{Read, Write};
    let slots = PREPARATION_SLOTS as usize;
    let mut map = common::env_map();
    map.insert(env::MAX_REQUESTS, (slots + 1).to_string());
    let mut config = common::config_from(&map).unwrap();
    config.body_read_deadline = Duration::from_millis(500);
    let node =
        TestNode::serve(eidola_server_engine::start(config, common::loaded()).unwrap()).await;
    let addr = node.base.strip_prefix("http://").unwrap();
    let stalled: Vec<_> = (0..slots)
        .map(|_| {
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: {addr}\r\nauthorization: Bearer {TOKEN}\r\n\
                 x-eidola-weights-sha256: {}\r\ncontent-type: application/json\r\n\
                 content-length: 1000000\r\n\r\n{{\"model\":",
                weights_hash()
            );
            s.write_all(head.as_bytes()).unwrap();
            s
        })
        .collect();
    let start = std::time::Instant::now();
    while node.preparing.available_permits() != 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the uploads took every slot"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let (status, _) =
        tokio::time::timeout(Duration::from_secs(30), node.chat_json(&request("hi", 1)))
            .await
            .expect("the waiting request was served once the stalled uploads were refused");
    assert_eq!(status, 200);
    // Each stalled upload was answered: a broken upload.
    for mut s in stalled {
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut head = [0u8; 12];
        s.read_exact(&mut head).unwrap();
        assert_eq!(&head, b"HTTP/1.1 400");
    }
}

/// Admitted requests past the preparation slots hold no slot once prepared: with one
/// seat, every admitted request but one waits in the engine, and every slot is free.
#[tokio::test(flavor = "multi_thread")]
async fn live_requests_hold_no_preparation_slot() {
    use eidola_common::engine_deployment::PREPARATION_SLOTS;
    let live = PREPARATION_SLOTS as usize + 2;
    let node =
        TestNode::start(&[(env::MAX_SEQS, "1"), (env::MAX_REQUESTS, &live.to_string())]).await;
    let mut long = request("Tell me a very long story.", 1000);
    long["stream"] = true.into();
    let mut streams = Vec::new();
    for i in 0..live {
        // A request waiting on a slot held by a live one would never answer.
        let response = tokio::time::timeout(Duration::from_secs(20), node.chat(&long).send())
            .await
            .unwrap_or_else(|_| panic!("request {i} waited for a preparation slot"))
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        streams.push(response.bytes_stream());
    }
    let s = node
        .wait_for(Duration::from_secs(20), |s| s.in_engine as usize == live)
        .await;
    assert_eq!(s.submitted as usize, live);
    assert_eq!(node.admission.in_flight() as usize, live);
    assert_eq!(
        node.preparing.available_permits(),
        PREPARATION_SLOTS as usize,
        "no admitted request holds a preparation slot"
    );
    drop(streams);
    // Worker stats and HTTP response guards retire independently. The
    // admission permit lives until the last owner on either side drops.
    node.wait_for(Duration::from_secs(20), |s| {
        s.in_engine == 0 && node.admission.in_flight() == 0
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
async fn cache_key_reuses_the_prefix_only_for_the_same_key() {
    let node = TestNode::start(&[]).await;
    use base64::Engine as _;
    let b64 = |byte: u8| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32]);
    let (key_a, key_b) = (b64(1), b64(2));
    let keyed = |key: Option<&str>| {
        let mut b = request(LONG_TEXT, 4);
        if let Some(k) = key {
            b["cache_key"] = k.into();
        }
        b
    };
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };

    let (_, first) = node.chat_json(&keyed(Some(&key_a))).await;
    assert_eq!(cached(&first), 0);
    let prompt = first["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt > 32, "the prompt spans several KV blocks ({prompt})");

    let (_, second) = node.chat_json(&keyed(Some(&key_a))).await;
    let hit = cached(&second);
    assert!(hit > 0 && hit < prompt, "{hit} of {prompt}");
    assert_eq!(hit % 16, 0, "hits are whole blocks");
    // Reuse is exact: the same greedy output.
    assert_eq!(second["choices"], first["choices"]);

    let (_, other_key) = node.chat_json(&keyed(Some(&key_b))).await;
    assert_eq!(cached(&other_key), 0, "another key shares nothing");
    let (_, no_key) = node.chat_json(&keyed(None)).await;
    assert_eq!(cached(&no_key), 0, "no key, no reuse");
    let (_, no_key_again) = node.chat_json(&keyed(None)).await;
    assert_eq!(
        cached(&no_key_again),
        0,
        "a keyless request leaves nothing behind"
    );

    // Streaming reports it too.
    let mut body = keyed(Some(&key_a));
    body["stream"] = true.into();
    body["stream_options"] = json!({"include_usage": true});
    let (chunks, _) = parse_chunks(&node.chat_stream(&body).await);
    assert_eq!(
        chunks.last().unwrap()["usage"]["prompt_tokens_details"]["cached_tokens"],
        hit
    );
}

/// With a host tier, a conversation pushed off small KV pools by other keys' requests
/// keeps its cached prefix (demoted to host memory, promoted back) and its output; without
/// one, the same traffic drops it. The tier is sized from the executor's own block bytes.
#[tokio::test(flavor = "multi_thread")]
async fn a_host_tier_keeps_a_conversation_through_kv_pressure() {
    use base64::Engine as _;
    let b64 = |byte: u8| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32]);
    let keyed = |key: u8| {
        let mut b = request(LONG_TEXT, 4);
        b["cache_key"] = b64(key).into();
        b
    };
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    let model = loaded();
    let probe = MimoCpuExecutorConfig {
        block_size: 16,
        num_blocks: 2,
        host_blocks: 0,
        num_state_slots: 4,
        max_model_len: 1024,
        buckets: vec![Bucket {
            max_seqs: 4,
            max_tokens: 256,
        }],
        mtp_depths: vec![0, 1],
        mtp_hidden: MtpHidden::Normed,
        sampleable_vocab_size: model.tokenizer().vocab_size() as u32,
        pad_batches: false,
        record: false,
    };
    let per_block = MimoCpuExecutor::kv_block_bytes(model.reference().unwrap(), &probe);
    // Room for the pushed-out conversations and small enough to lock under an 8 MiB
    // memory-lock limit; the soft limit is raised to the hard one first.
    let host_bytes = (24 * per_block).to_string();
    assert!(
        24 * per_block < 6 << 20,
        "the host tier ({} bytes) stays under small memory-lock limits",
        24 * per_block
    );
    {
        use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};
        let l = getrlimit(Resource::Memlock);
        if l.current.is_some() && l.current != l.maximum {
            let _ = setrlimit(
                Resource::Memlock,
                Rlimit {
                    current: l.maximum,
                    maximum: l.maximum,
                },
            );
        }
    }
    let mut runs = Vec::new();
    for host in ["0", host_bytes.as_str()] {
        let node = TestNode::start(&[(env::KV_BLOCKS, "16"), (env::KV_HOST_BYTES, host)]).await;
        let (_, first) = node.chat_json(&keyed(1)).await;
        let (_, hit) = node.chat_json(&keyed(1)).await;
        assert!(cached(&hit) > 0);
        for other in 2..9u8 {
            let (status, _) = node.chat_json(&keyed(other)).await;
            assert_eq!(status, 200);
        }
        let (_, after) = node.chat_json(&keyed(1)).await;
        assert_eq!(after["choices"], first["choices"]);
        runs.push((cached(&hit), cached(&after)));
    }
    assert_eq!(
        runs[0].1, 0,
        "without a host tier the pressure drops the conversation"
    );
    assert_eq!(runs[1].1, runs[1].0, "with one it keeps the whole prefix");
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_and_tool_history_render_and_parse() {
    let node = TestNode::start(&[]).await;
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }]);
    let body = json!({
        "model": MODEL_ID,
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        "tools": tools,
        "tool_choice": "auto",
        "max_completion_tokens": 6,
        "temperature": 0,
    });
    let (status, v) = node.chat_json(&body).await;
    assert_eq!(status, 200, "{v}");
    assert!(v["usage"]["prompt_tokens"].as_u64().unwrap() > 20);

    // History arguments that are not a JSON object are refused before admission.
    let mut bad = body.clone();
    bad["messages"][1]["tool_calls"][0]["function"]["arguments"] = "[1, 2]".into();
    let (status, v) = node.chat_json(&bad).await;
    assert_eq!(status, 400, "{v}");
    assert_eq!(node.stats().submitted, 1);
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (2, 0),
        "the refused one never reached the engine"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn prompts_beyond_the_model_length_are_refused() {
    let node = TestNode::start(&[(env::MAX_MODEL_LEN, "64")]).await;
    let (status, v) = node.chat_json(&request(&LONG_TEXT.repeat(4), 4)).await;
    assert_eq!(status, 400);
    assert_eq!(v["error"]["type"], "context_length_exceeded");
    assert_eq!(node.stats().submitted, 0);
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (1, 0),
        "nothing before reached the engine"
    );
}

// ---------------------------------------------------------------------------------------
// Boot.
// ---------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn boot_verifies_loads_and_serves() {
    // Loads a second copy of the model (the only test that does).
    let config = config_from(&env_map()).unwrap();
    let node = tokio::task::spawn_blocking(|| eidola_server_engine::boot(config))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(node.weights_hash, weights_hash());
    let node = TestNode::serve(node).await;
    let (status, _) = node.chat_json(&request("hi", 2)).await;
    assert_eq!(status, 200);
}

#[test]
fn boot_refuses_a_wrong_expected_weights_hash() {
    let mut map = env_map();
    map.insert(env::WEIGHTS_SHA256, "ab".repeat(32));
    let err = eidola_server_engine::boot(config_from(&map).unwrap()).unwrap_err();
    assert!(err.to_string().contains("weights hash"), "{err}");
    assert!(err.to_string().contains(weights_hash()), "{err}");

    // A loaded model is checked against the configuration too.
    let err = eidola_server_engine::start(config_from(&map).unwrap(), loaded()).unwrap_err();
    assert!(err.to_string().contains("weights hash"), "{err}");
}

#[test]
fn configuration_refuses_anything_missing_or_malformed() {
    let full = env_map();
    assert!(config_from(&full).is_ok());
    for key in full.keys() {
        let mut map = full.clone();
        map.remove(key);
        let err = config_from(&map).unwrap_err();
        assert!(err.contains(key), "{key}: {err}");
        map.insert(key, String::new());
        assert!(config_from(&map).is_err(), "{key} empty");
    }
    let bad = [
        (env::GATEWAY_TOKEN, "not-the-token"),
        (env::WEIGHTS_SHA256, "abc"),
        (env::EXECUTOR, "gpu"),
        (env::BIND_ADDR, "localhost"),
        (env::KV_BLOCKS, "1"),
        (env::MAX_SEQS, "0"),
        (env::DRAFT_TOKENS, "-1"),
        (env::PREFIX_CACHE, "yes"),
        (env::CACHE_IDLE_TTL_SECS, "0"),
        (env::CACHE_MAX_AGE_SECS, "60"),
        (env::MODEL_ID, "has space"),
        (env::WEIGHTS_STORAGE, "readonly"),
        // A decode row with 2 drafts costs 3 query tokens: refused by the
        // configuration grammar, before any weight is loaded.
        (env::MAX_BATCHED_TOKENS, "2"),
        // Allocation-driving sizes are capped before anything is loaded.
        (env::MAX_SEQS, "4294967295"),
        (env::KV_BLOCK_SIZE, "1025"),
        (env::MAX_REQUESTS, "4097"),
    ];
    for (key, value) in bad {
        let mut map = full.clone();
        map.insert(key, value.to_string());
        let err = config_from(&map).unwrap_err();
        // Errors name the variable, never echo the secret.
        assert!(err.contains(key), "{key}: {err}");
        assert!(!err.contains(TOKEN), "{err}");
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut map = full.clone();
        map.insert(env::EXECUTOR, "cuda".into());
        assert!(config_from(&map).unwrap_err().contains("cuda"));
    }
    // The CUDA executor's settings are refused, not ignored, with the CPU executor.
    for (key, value) in [
        (env::KV_DEVICE_BYTES, "1073741824"),
        (env::KERNELS_DIR, "/k"),
        (env::CUDA_GRAPHS, "on"),
        (env::GPU_CC, "required"),
    ] {
        let mut map = full.clone();
        map.insert(key, value.to_string());
        let err = config_from(&map).unwrap_err();
        assert!(err.contains(key) && err.contains("cuda"), "{key}: {err}");
    }
}

/// Boot refuses a gateway token outside the shape the gateway holds its own
/// token to (`eidola_common::engine_deployment::is_gateway_token`).
#[test]
fn boot_refuses_a_token_of_the_wrong_shape() {
    for token in [
        "has a space in it",
        "line\nbreak-token-xx",
        "non-ascii-tøken-xxx",
        "short",
    ] {
        let mut map = env_map();
        map.insert(env::GATEWAY_TOKEN, token.to_string());
        let err = config_from(&map).unwrap_err();
        assert!(err.contains("visible ASCII characters"), "{token:?}: {err}");
        assert!(!err.contains(token), "{err}");
    }
    // A list of tokens is refused whole when any of them is malformed, repeated or one
    // too many, and the error names the variable without echoing a token.
    for list in [
        format!("{TOKEN} short"),
        format!("{TOKEN} second-caller-token {TOKEN}"),
        format!("{TOKEN} caller-token-2-xx caller-token-3-xx caller-token-4-xx caller-token-5-xx"),
    ] {
        let mut map = env_map();
        map.insert(env::GATEWAY_TOKEN, list.clone());
        let err = config_from(&map).unwrap_err();
        assert!(err.contains(env::GATEWAY_TOKEN), "{list:?}: {err}");
        for token in list.split(' ') {
            assert!(!err.contains(token), "{err}");
        }
    }
}

/// Under `EIDOLA_ENV_PREFIX` every variable, the token included, is read by its
/// prefixed name, never the bare one, and an error names the variable as read; a
/// prefix of another form refuses the boot.
#[test]
fn boot_reads_every_variable_under_the_prefix() {
    let bare = env_map();
    let prefixed: std::collections::HashMap<String, String> = bare
        .iter()
        .map(|(name, value)| (format!("ENGINE_{name}"), value.clone()))
        .chain([("EIDOLA_ENV_PREFIX".to_string(), "ENGINE_".to_string())])
        .collect();
    let read = |map: &std::collections::HashMap<String, String>| {
        eidola_server_engine::config::Config::from_lookup(|name| map.get(name).cloned())
            .map_err(|e| e.to_string())
    };
    let config = read(&prefixed).unwrap();
    assert_eq!(config.env.prefix(), "ENGINE_");
    assert!(
        config
            .caller_tokens
            .accepts(Some(format!("Bearer {TOKEN}").as_bytes()))
    );
    assert_eq!(
        config.sizing,
        config_from(&bare).unwrap().sizing,
        "the same configuration, read under the prefix"
    );

    // The bare names are not read under a prefix.
    let mut bare_too: std::collections::HashMap<String, String> = bare
        .iter()
        .map(|(name, value)| (name.to_string(), value.clone()))
        .collect();
    bare_too.insert("EIDOLA_ENV_PREFIX".into(), "ENGINE_".into());
    let err = read(&bare_too).unwrap_err();
    assert!(err.contains("ENGINE_MODEL_ID is not set"), "{err}");
    let mut no_token = prefixed.clone();
    no_token.remove("ENGINE_GATEWAY_TOKEN");
    no_token.insert("GATEWAY_TOKEN".into(), TOKEN.into());
    let err = read(&no_token).unwrap_err();
    assert!(err.contains("ENGINE_GATEWAY_TOKEN is not set"), "{err}");

    for bad in ["ENGINE", "engine_", "_ENGINE_"] {
        let mut map = prefixed.clone();
        map.insert("EIDOLA_ENV_PREFIX".into(), bad.into());
        let err = read(&map).unwrap_err();
        assert!(err.contains("EIDOLA_ENV_PREFIX must be"), "{bad}: {err}");
    }
}

#[test]
fn engine_sizing_is_checked_against_the_model() {
    for (key, value, needle) in [
        (env::DRAFT_TOKENS, "3", "MTP layers"),
        (env::MAX_MODEL_LEN, "5000", "max_position_embeddings"),
    ] {
        let mut map = env_map();
        map.insert(key, value.to_string());
        let err = eidola_server_engine::start(config_from(&map).unwrap(), loaded()).unwrap_err();
        assert!(err.to_string().contains(needle), "{key}: {err}");
    }
}

/// `tool_choice: "none"` shows the model no tools: the prompt is the one rendered
/// without them.
#[tokio::test(flavor = "multi_thread")]
async fn tool_choice_none_renders_without_tools() {
    let node = TestNode::start(&[]).await;
    let tools = json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }]);
    let prompt_tokens = |v: &Value| v["usage"]["prompt_tokens"].as_u64().unwrap();
    let (_, plain) = node.chat_json(&request("Weather in Paris?", 2)).await;
    let mut with_tools = request("Weather in Paris?", 2);
    with_tools["tools"] = tools;
    let (_, auto) = node.chat_json(&with_tools).await;
    with_tools["tool_choice"] = "none".into();
    let (status, none) = node.chat_json(&with_tools).await;
    assert_eq!(status, 200, "{none}");
    assert!(prompt_tokens(&auto) > prompt_tokens(&plain));
    assert_eq!(prompt_tokens(&none), prompt_tokens(&plain));
    assert_eq!(
        none["choices"], plain["choices"],
        "the same prompt, the same greedy output"
    );
}

/// A continuation is the engine driven directly on the chat crate's continued prompt:
/// the node renders the prompt ending inside the field it continues (the answer, or an
/// open reasoning block), and parses the output from there, token for token, in both
/// spellings of a content continuation and with the generation prompt omitted.
#[tokio::test(flavor = "multi_thread")]
async fn a_continuation_resumes_inside_the_final_message() {
    let node = TestNode::start(&[]).await;
    let cases = [
        (
            continued("The answer so far", "a thought", json!(true)),
            "content",
        ),
        (
            continued("The answer so far", "a thought", json!("content")),
            "content",
        ),
        (
            continued("", "Still reasoning about", json!("reasoning_content")),
            "reasoning_content",
        ),
        (
            {
                let mut b = continued("", "Still reasoning", json!("reasoning_content"));
                b.as_object_mut().unwrap().remove("add_generation_prompt");
                b["messages"][1].as_object_mut().unwrap().remove("content");
                b
            },
            "reasoning_content",
        ),
    ];
    for (body, field) in &cases {
        let prompt = continued_prompt_tokens(body, field);
        let n_prompt = prompt.len();
        let (tokens, finish) = direct_greedy(prompt, 6);
        let (expected, reason) = expected_output_in(&tokens, finish, Some(field));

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
        assert_eq!(v["usage"]["prompt_tokens"], n_prompt, "{body}");
        assert_eq!(v["usage"]["completion_tokens"], tokens.len(), "{body}");
    }
}

/// A continuation under the key its generation ran with reuses the prefix that
/// generation left: more than its prompt alone, since the continued prompt carries the
/// generated text after it. Under another key it reuses nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_continuation_reuses_what_its_generation_cached() {
    let node = TestNode::start(&[]).await;
    use base64::Engine as _;
    let key = |byte: u8| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32]);
    let cached = |v: &Value| {
        v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };

    let mut first = request(LONG_TEXT, 40);
    first["cache_key"] = key(7).into();
    let (status, answered) = node.chat_json(&first).await;
    assert_eq!(status, 200, "{answered}");
    let original_prompt = answered["usage"]["prompt_tokens"].as_u64().unwrap();
    let message = &answered["choices"][0]["message"];
    let (reasoning, content) = (
        text_of(message, "reasoning_content"),
        text_of(message, "content"),
    );
    let field = if content.is_empty() {
        json!("reasoning_content")
    } else {
        json!(true)
    };

    let mut next = continued(&content, &reasoning, field);
    next["cache_key"] = key(7).into();
    let (status, resumed) = node.chat_json(&next).await;
    assert_eq!(status, 200, "{resumed}");
    let prompt = resumed["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt > original_prompt, "{prompt} vs {original_prompt}");
    // At least the original prompt's whole blocks; the generation's own blocks too where
    // its text re-encodes to the tokens it was sampled as (the dev model's gibberish
    // need not, so the test asks only for the floor).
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

/// No multimodal key can ride along on a text part: every part variant denies unknown
/// fields, so the template never sees one.
#[tokio::test(flavor = "multi_thread")]
async fn multimodal_keys_in_text_parts_are_refused() {
    let node = TestNode::start(&[]).await;
    for key in [
        "image_url",
        "image",
        "audio",
        "video",
        "input_audio",
        "file",
    ] {
        let mut part = json!({"type": "text", "text": "hi"});
        part[key] = json!({"url": "data:,"});
        let body = json!({
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": [part]}],
            "max_completion_tokens": 2,
        });
        let (status, v) = node.chat_json(&body).await;
        assert_eq!(status, 400, "{key}: {v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        // And on the image part itself.
        let mut part = json!({"type": "image_url", "image_url": {"url": "data:,"}});
        part[key] = json!("x");
        let body = json!({"model": MODEL_ID, "messages": [{"role": "user", "content": [part]}]});
        let (status, _) = node.chat_json(&body).await;
        assert_eq!(status, 400, "{key} on an image part");
    }
    assert_eq!(node.stats(), Stats::default());
    let s = node.stats_after_one_more().await;
    assert_eq!(
        (s.submitted, s.rejected),
        (1, 0),
        "nothing before reached the engine"
    );
}

/// The cached dev model is rebuilt when its recorded input fingerprint does not match.
#[test]
fn a_stale_dev_model_is_rebuilt() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("model");
    fixture::ensure_dev_model(&out).unwrap();
    let hash = fixture::weights_hash_of(&out);
    assert_eq!(hash, weights_hash());
    // Tamper with the built model and mark it as built from other inputs.
    std::fs::write(out.join("config.json"), b"{}").unwrap();
    std::fs::write(out.join(fixture::FINGERPRINT_FILE), b"other inputs").unwrap();
    fixture::ensure_dev_model(&out).unwrap();
    assert_eq!(
        fixture::weights_hash_of(&out),
        hash,
        "rebuilt from the current inputs"
    );
    // A current one is reused as is.
    std::fs::write(out.join("marker"), b"").unwrap();
    fixture::ensure_dev_model(&out).unwrap();
    assert!(out.join("marker").exists());
}

/// The dev model's JSON is written in its canonical form (every object's keys sorted), so
/// its bytes, and its weights hash, do not depend on whether something else in the build
/// enabled serde_json's `preserve_order`; and the header's offsets ascend in its order.
#[test]
fn the_dev_model_json_is_canonical() {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_dev_model(dir.path()).unwrap();
    let config = std::fs::read(dir.path().join("config.json")).unwrap();
    let value: Value = serde_json::from_slice(&config).unwrap();
    let text = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
    assert_eq!(
        text(&config),
        text(&fixture::canonical_json(&value, true)),
        "config.json"
    );

    let shard = std::fs::read(dir.path().join("model.safetensors")).unwrap();
    let len = u64::from_le_bytes(shard[..8].try_into().unwrap()) as usize;
    let padded = &shard[8..8 + len];
    let header = padded.trim_ascii_end();
    assert!(len.is_multiple_of(8) && len - header.len() < 8, "padding");
    let value: Value = serde_json::from_slice(header).unwrap();
    assert_eq!(
        text(header),
        text(&fixture::canonical_json(&value, false)),
        "header"
    );
    let mut end = 0;
    for (name, entry) in value.as_object().unwrap() {
        if name != "__metadata__" {
            let offsets = &entry["data_offsets"];
            assert_eq!(offsets[0].as_u64().unwrap(), end, "{name}");
            end = offsets[1].as_u64().unwrap();
        }
    }
    assert_eq!(
        end as usize,
        shard.len() - 8 - len,
        "the data is exactly the tensors"
    );
}

/// Concurrent builders of one stale directory all return with the current model in
/// place: none moves aside a model another has just published.
#[test]
fn concurrent_dev_model_builders_never_unpublish_each_other() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("model");
    fixture::ensure_dev_model(&out).unwrap();
    std::fs::write(out.join(fixture::FINGERPRINT_FILE), b"other inputs").unwrap();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                fixture::ensure_dev_model(&out).unwrap();
                assert_eq!(fixture::weights_hash_of(&out), weights_hash());
            });
        }
    });
}

/// Production storage is checked, not assumed: a writable weights directory is refused
/// before anything is hashed or loaded, and a model loaded under one storage mode cannot
/// start a node configured for the other.
#[test]
fn verified_readonly_refuses_a_writable_weights_directory() {
    let mut map = env_map();
    map.insert(env::WEIGHTS_STORAGE, "verified-readonly".into());
    let err = boot_without_swap(config_from(&map).unwrap()).unwrap_err();
    assert!(err.to_string().contains("read-only mount"), "{err}");
    let err = eidola_server_engine::start(config_from(&map).unwrap(), loaded()).unwrap_err();
    assert!(err.to_string().contains("storage"), "{err}");
}

/// The storage check comes before any weights file is opened or parsed: an unparseable
/// shard in a writable directory is refused for its storage, never parsed.
#[test]
fn verified_readonly_checks_storage_before_parsing() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("model.safetensors"),
        b"not a safetensors file",
    )
    .unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    let mut map = env_map();
    map.insert(env::WEIGHTS_STORAGE, "verified-readonly".into());
    map.insert(env::WEIGHTS_DIR, dir.path().display().to_string());
    let err = boot_without_swap(config_from(&map).unwrap()).unwrap_err();
    assert!(err.to_string().contains("read-only mount"), "{err}");
    // The same directory in development mode does get parsed (and fails there).
    map.insert(env::WEIGHTS_STORAGE, "dev-writable".into());
    let err = boot_without_swap(config_from(&map).unwrap()).unwrap_err();
    assert!(err.to_string().contains("cannot open the weights"), "{err}");
}

/// `boot` itself, which the binary calls, reads the machine's own `/proc/swaps`: a
/// `verified-readonly` node on a writable directory is refused for swap exactly where the
/// real list names an active area (Linux), and for its storage otherwise. With a list that
/// names one (injected), the swap refusal comes first on Linux.
#[test]
fn boot_reads_the_machines_own_swap_list() {
    let mut map = env_map();
    map.insert(env::WEIGHTS_STORAGE, "verified-readonly".into());
    let err = eidola_server_engine::boot(config_from(&map).unwrap())
        .unwrap_err()
        .to_string();
    let real = eidola_server_engine::swap::check_no_swap(std::path::Path::new(
        eidola_server_engine::swap::PROC_SWAPS,
    ));
    if cfg!(target_os = "linux") && real.is_err() {
        assert!(err.contains("active swap"), "{err}");
    } else {
        assert!(err.contains("read-only mount"), "{err}");
    }
    let dir = tempfile::tempdir().unwrap();
    let swapping = dir.path().join("swaps");
    std::fs::write(
        &swapping,
        "Filename Type Size Used Priority\n/swapfile file 4194300 0 -2\n",
    )
    .unwrap();
    let err = eidola_server_engine::boot_with_swap_list(config_from(&map).unwrap(), &swapping)
        .unwrap_err()
        .to_string();
    if cfg!(target_os = "linux") {
        assert!(err.contains("1 active swap area"), "{err}");
    } else {
        assert!(err.contains("read-only mount"), "{err}");
    }
}

/// The node clamps completion length without rejecting a request outside the cap, and
/// only an ending at the context window prevents continuation for lack of room.
#[test]
fn generation_is_capped_at_the_node() {
    use eidola_common::engine_protocol::MAX_COMPLETION_TOKENS;
    use eidola_engine::secret::SaltDeriver;
    use eidola_server_engine::{api, pipeline};

    let model = loaded();
    let salts = SaltDeriver::new();
    let prepare = |asked: Option<u32>, window| {
        let mut body = request("hi", 1);
        body["stream"] = true.into();
        body["stream_options"] = json!({"include_usage": true});
        body["max_completion_tokens"] = json!(asked);
        let req = api::parse_request(body.to_string().as_bytes(), MODEL_ID).unwrap();
        pipeline::prepare(&model, &salts, window, 1, req).unwrap()
    };
    let cap = MAX_COMPLETION_TOKENS;
    for asked in [None, Some(u32::MAX), Some(cap + 1), Some(cap), Some(7)] {
        let prepared = prepare(asked, cap * 2);
        let expected = if asked == Some(7) { 7 } else { cap };
        assert_eq!(prepared.request.max_tokens, expected, "asked {asked:?}");
        assert!(
            !prepared.window_bound,
            "the cap leaves room for continuation"
        );

        let prompt = prepared.prompt_tokens;
        for room in [1, expected - 1, expected, expected + 1] {
            let prepared = prepare(asked, prompt + room);
            assert_eq!(prepared.request.max_tokens, expected.min(room));
            assert_eq!(prepared.window_bound, room <= expected);
        }
    }
}
