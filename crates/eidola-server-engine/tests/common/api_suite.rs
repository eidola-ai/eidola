//! What the node does the same whatever model it serves, as tests over a [`DevModel`]:
//! [`api_suite!`] emits one `#[test]` per case in the file that names its model. A case
//! whose expectation depends on the model's format is in that model's file, over the
//! helpers here.

#![allow(unused_macros, unused_imports)]

use base64::Engine as _;
use eidola_common::engine_protocol::{CachedPrefix, declared_prompt};
use eidola_engine::engine::{CacheScope, Engine, FinishReason, Request, SchedulerConfig};
use eidola_engine::executor::Executor;
use eidola_engine::kv::CachePolicy;
use eidola_engine::sampling::SamplingParams;
use eidola_engine_chat::ChatDelta;
use eidola_server_engine::config::{ExecutorKind, WeightsStorage, env};
use eidola_server_engine::model::LoadedModel;
use serde_json::{Value, json};

use super::{DevModel, TOKEN, boot_without_swap, config_from, fixture};

pub const LONG_TEXT: &str = "The quick brown fox jumps over the lazy dog while the five boxing \
    wizards jump quickly, and a wizard's job is to vex chumps quickly in fog. Pack my box \
    with five dozen liquor jugs; how vexingly quick daft zebras jump!";

/// The dev models' window in tokens ([`DevModel::env`]'s `MAX_MODEL_LEN`), which bounds
/// what a declaration budgets.
pub const WINDOW: u64 = 1_024;

/// Every case that holds for any model. `continues` is whether the model's format can
/// continue an answer cut by its limit.
macro_rules! api_suite {
    ($model:expr, continues: $continues:expr) => {
        #[tokio::test(flavor = "multi_thread")]
        async fn the_stream_is_the_nodes() {
            common::api_suite::the_stream_is_the_nodes($model, $continues).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn a_regeneration_is_served_under_its_key_only() {
            common::api_suite::a_regeneration_is_served_under_its_key_only($model).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn images_are_refused() {
            common::api_suite::images_are_refused($model).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn the_weights_hash_is_checked() {
            common::api_suite::the_weights_hash_is_checked($model).await;
        }

        #[tokio::test(flavor = "multi_thread")]
        async fn what_the_subset_does_not_have_is_refused() {
            common::api_suite::what_the_subset_does_not_have_is_refused($model, $continues).await;
        }

        #[test]
        fn boot_verifies_the_weights() {
            common::api_suite::boot_verifies_the_weights($model);
        }

        #[test]
        fn boot_refuses_a_host_tier_and_a_length_past_the_models_positions() {
            common::api_suite::boot_refuses_a_host_tier_and_a_length_past_the_positions($model);
        }
    };
}
pub(crate) use api_suite;

// ---------------------------------------------------------------------------------------
// Requests and answers.
// ---------------------------------------------------------------------------------------

pub fn text_of(message: &Value, key: &str) -> String {
    message[key].as_str().unwrap_or("").to_string()
}

pub fn usage(v: &Value, member: &str) -> u64 {
    v["usage"][member].as_u64().unwrap()
}

pub fn cached(v: &Value) -> u64 {
    v["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap()
}

pub fn assert_invalid(status: u16, v: &Value, needle: &str) {
    assert_eq!(status, 400, "{v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert!(
        v["error"]["message"].as_str().unwrap().contains(needle),
        "{v}"
    );
}

pub fn key(byte: u8) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32])
}

pub fn declaring(mut b: Value, prefix: CachedPrefix) -> Value {
    b["cached_prefix"] = prefix.to_value();
    b
}

pub fn tools() -> Value {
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

// ---------------------------------------------------------------------------------------
// The engine and the loader, driven directly.
// ---------------------------------------------------------------------------------------

/// Greedy generation through the engine core over `exec`, without speculation.
pub fn engine_greedy<E: Executor>(
    exec: E,
    eos_token_ids: &[u32],
    prompt: Vec<u32>,
    max_tokens: u32,
) -> (Vec<u32>, FinishReason) {
    let mut engine = Engine::new(
        exec,
        SchedulerConfig {
            max_batched_tokens: 256,
            max_seqs: 4,
            max_prefill_chunk: 256,
            eos_token_ids: eos_token_ids.to_vec(),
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

/// A copy of `model`'s directory without the file `without`.
pub fn copy_of(model: &DevModel, without: Option<&str>) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(model.dir()).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if !name.starts_with('.') && Some(name.as_str()) != without {
            std::fs::copy(entry.path(), tmp.path().join(&name)).unwrap();
        }
    }
    tmp
}

/// Why the directory `dir`, given its own hash, is refused.
pub fn load_refused(dir: &std::path::Path) -> String {
    let hash = fixture::weights_hash_of(dir);
    LoadedModel::load(dir, &hash, WeightsStorage::DevWritable, ExecutorKind::Cpu)
        .unwrap_err()
        .to_string()
}

/// Why a node over `model` with `overrides` is refused at boot, on this thread.
pub fn start_refused(model: &DevModel, overrides: &[(&'static str, &str)]) -> String {
    eidola_server_engine::start(model.config(overrides), model.loaded())
        .expect_err("refused")
        .to_string()
}

// ---------------------------------------------------------------------------------------
// Cases for any model.
// ---------------------------------------------------------------------------------------

/// A role chunk, deltas carrying the running usage, a finish chunk, the usage chunk with
/// no choices, `[DONE]`, in frames. A length ending says whether it is continuable, and
/// never is where the format cannot continue.
pub async fn the_stream_is_the_nodes(model: &DevModel, continues: bool) {
    let node = model.start(&[]).await;
    let events = node.chat_stream(&model.user(LONG_TEXT, 6)).await;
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
    let continuable = finish["continuable"].as_bool().expect("a verdict");
    assert!(continues || !continuable, "{finish}");
    let mut last = 0;
    for chunk in &chunks[..chunks.len() - 2] {
        let n = chunk["usage"]["completion_tokens"].as_u64().unwrap();
        assert!(n >= last && n <= 6, "{chunk}");
        last = n;
    }
}

/// A regeneration declaring its own prompt is served from the cache with the same
/// answer; under another key it is refused before anything is computed.
pub async fn a_regeneration_is_served_under_its_key_only(model: &DevModel) {
    let node = model.start(&[]).await;
    let mut first = model.user(&LONG_TEXT.repeat(6), 6);
    first["cache_key"] = key(1).into();
    let (status, answer) = node.chat_json(&first).await;
    assert_eq!(status, 200, "{answer}");
    let prompt = usage(&answer, "prompt_tokens");
    assert!(prompt > 256, "{answer}");
    let prefix = declared_prompt(prompt, 0, 0, WINDOW).unwrap();
    let (status, again) = node.chat_json(&declaring(first.clone(), prefix)).await;
    assert_eq!(status, 200, "{again}");
    assert!(cached(&again) >= u64::from(prefix.cached_tokens), "{again}");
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

/// An image part is refused by the strict subset: every model is served text only.
pub async fn images_are_refused(model: &DevModel) {
    let node = model.start(&[]).await;
    for content in [
        json!([
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]),
        json!([{"type": "image", "image": "x"}]),
    ] {
        let image = model.body(json!([{"role": "user", "content": content}]), 2);
        let (status, v) = node.chat_json(&image).await;
        assert_eq!(status, 400, "{v}");
    }
}

/// A wrong or missing weights hash is refused on the header alone, and another model's
/// id is not this node's.
pub async fn the_weights_hash_is_checked(model: &DevModel) {
    let node = model.start(&[]).await;
    let request = || {
        node.client
            .post(format!("{}/v1/chat/completions", node.base))
            .bearer_auth(TOKEN)
            .body("not json")
    };
    let other = "00".repeat(32);
    let r = request().header("x-eidola-weights-sha256", other).send();
    assert_eq!(r.await.unwrap().status().as_u16(), 412);
    let r = request().send().await.unwrap();
    assert_eq!(r.status().as_u16(), 428);
    let mut b = model.user("hi", 2);
    b["model"] = "another-model".into();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 404, "{v}");
}

/// Fields outside the strict subset (an effort no OpenAI level names, a template's
/// switches) are refused, and so is a continuation the format cannot do exactly.
pub async fn what_the_subset_does_not_have_is_refused(model: &DevModel, continues: bool) {
    let node = model.start(&[]).await;
    for (field, value) in [
        ("reasoning_effort", json!("max")),
        ("chat_template_kwargs", json!({"enable_thinking": false})),
        ("preserve_thinking", json!(false)),
    ] {
        let mut b = model.user("hi", 2);
        b[field] = value;
        let (status, v) = node.chat_json(&b).await;
        assert_eq!(status, 400, "{field}: {v}");
    }
    if continues {
        return;
    }
    let mut cont = model.body(
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
        ]),
        2,
    );
    cont["continue_final_message"] = true.into();
    cont["add_generation_prompt"] = false.into();
    let (status, v) = node.chat_json(&cont).await;
    assert_invalid(status, &v, "cannot continue");
}

/// A full boot from the directory, and a wrong expected hash refused before loading.
pub fn boot_verifies_the_weights(model: &DevModel) {
    let node = boot_without_swap(model.config(&[])).unwrap();
    assert_eq!(node.weights_hash, model.hash());
    let wrong = "00".repeat(32);
    let e = boot_without_swap(model.config(&[(env::WEIGHTS_SHA256, &wrong)])).unwrap_err();
    assert!(e.to_string().contains("weights hash"), "{e}");
}

/// What the model's executor cannot run is refused at boot, never panicking on the
/// engine thread: a host tier, and a length past the model's positions.
pub fn boot_refuses_a_host_tier_and_a_length_past_the_positions(model: &DevModel) {
    let e = start_refused(model, &[(env::KV_HOST_BYTES, "1048576")]);
    assert!(e.contains("host tier"), "{e}");
    let past = (model.loaded().max_positions() + 1).to_string();
    let e = start_refused(model, &[(env::MAX_MODEL_LEN, &past)]);
    assert!(e.contains("max_position_embeddings"), "{e}");
}

// ---------------------------------------------------------------------------------------
// Cases for the models whose format has the property.
// ---------------------------------------------------------------------------------------

/// A plain chat: the answer, joined from the stream, is `expected`, what the format's
/// parser makes of the engine core's greedy generation (`tokens`, without speculation,
/// while the node drafts two tokens a step) over the same `prompt`, with the prompt and
/// completion counted.
pub async fn a_plain_chat_is_what_the_engine_computes(
    model: &DevModel,
    messages: Value,
    prompt: &[u32],
    tokens: &[u32],
    expected: (ChatDelta, &str),
) {
    let node = model.start(&[]).await;
    let (status, v) = node.chat_json(&model.body(messages, 12)).await;
    assert_eq!(status, 200, "{v}");
    let (delta, reason) = expected;
    let message = &v["choices"][0]["message"];
    assert_eq!(
        text_of(message, "reasoning_content"),
        delta.reasoning_content
    );
    assert_eq!(text_of(message, "content"), delta.content);
    assert_eq!(v["choices"][0]["finish_reason"], reason);
    assert_eq!(usage(&v, "prompt_tokens"), prompt.len() as u64);
    assert_eq!(usage(&v, "completion_tokens"), tokens.len() as u64);
    assert_eq!(v["model"], model.id);
    assert!(node.stats().drafted > 0, "the node drafts");
}

/// The request's tools are in the prompt, and `tool_choice: none` renders it without
/// them. `prompt_tokens` renders messages and tools here, not by the node.
pub async fn tools_are_offered_unless_none_is_chosen(
    model: &DevModel,
    prompt_tokens: impl Fn(&Value, Option<&Value>) -> Vec<u32>,
) {
    let node = model.start(&[]).await;
    let messages = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Find the answer."},
    ]);
    let with = prompt_tokens(&messages, Some(&tools()));
    let without = prompt_tokens(&messages, None);
    assert!(with.len() > without.len());

    let mut b = model.body(messages, 2);
    b["tools"] = tools();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), with.len() as u64);
    b["tool_choice"] = "none".into();
    let (status, v) = node.chat_json(&b).await;
    assert_eq!(status, 200, "{v}");
    assert_eq!(usage(&v, "prompt_tokens"), without.len() as u64);
}

/// A new turn (the answer and a new user message) declaring the last turn's prompt, by
/// the shared rule, is served with at least the declared hit and the same answer as
/// undeclared: for a format that keeps past reasoning, whose prompts begin with the
/// earlier ones.
pub async fn a_new_turn_declaring_the_last_ones_prompt_is_served(model: &DevModel) {
    let node = model.start(&[]).await;
    let mut first = model.user(&LONG_TEXT.repeat(6), 6);
    first["cache_key"] = key(3).into();
    let (status, answer) = node.chat_json(&first).await;
    assert_eq!(status, 200, "{answer}");
    let message = &answer["choices"][0]["message"];
    let (reasoning, content) = (
        text_of(message, "reasoning_content"),
        text_of(message, "content"),
    );
    let question = "And what would a second, shorter answer say?";
    let mut messages = first["messages"].as_array().unwrap().clone();
    messages.push(json!({"role": "assistant", "reasoning_content": reasoning, "content": content}));
    messages.push(json!({"role": "user", "content": question}));
    let mut next = model.body(Value::Array(messages), 6);
    next["cache_key"] = key(3).into();
    let added = (reasoning.len() + content.len() + question.len()) as u64;
    let prefix = declared_prompt(usage(&answer, "prompt_tokens"), added, 2, WINDOW).unwrap();
    let (status, served) = node.chat_json(&declaring(next.clone(), prefix)).await;
    assert_eq!(status, 200, "{served}");
    assert!(
        cached(&served) >= u64::from(prefix.cached_tokens),
        "{served} {prefix:?}"
    );
    let (_, undeclared) = node.chat_json(&next).await;
    assert_eq!(served["choices"], undeclared["choices"]);
}
