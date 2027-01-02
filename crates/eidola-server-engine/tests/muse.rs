//! The node serving Muse Glimmer 1.5, end to end and in process: real HTTP, the compiled-in
//! encoder and the pinned tokenizer, the engine core over the Muse CPU executor with its
//! drafter, on the Muse dev model (`common::fixture`). The model's output is gibberish;
//! these tests assert structure, refusals, and token-level equality with the engine driven
//! directly. What the node makes of real output is in `responses.rs`.

mod common;

use std::sync::Arc;

use common::api_suite::*;
use common::*;
use eidola_common::architecture::Architecture;
use eidola_common::engine_deployment::{CacheConfig, Sizing};
use eidola_common::items::Item;
use eidola_common::items::events::{Event, StartedItem, Usage};
use eidola_common::prompt_rules::PromptFormat;
use eidola_engine::engine::FinishReason;
use eidola_engine_chat::json;
use eidola_engine_chat::muse::{self, EncodeOptions};
use eidola_engine_cpu::muse::MuseCpuExecutor;
use eidola_engine_model::muse::MuseModel;
use eidola_server_engine::config::{DrafterWeights, WeightsStorage, env};
use eidola_server_engine::items::Answer;
use eidola_server_engine::model::{DrafterPack, LoadedModel, Served};
use eidola_server_engine::pipeline::{self, Decoder};
use eidola_server_engine::{items, muse_cpu_config};
use serde_json::Value;

fn weights(model: &LoadedModel) -> Arc<MuseModel> {
    match model.served() {
        Served::Muse { model } => model.clone(),
        _ => panic!("the Muse dev model"),
    }
}

fn asked(extra: &[(&str, Value)]) -> Value {
    let mut body = serde_json::json!({
        "model": MUSE.id,
        "input": [{"type": "message", "role": "user", "content": LONG_TEXT}],
        "temperature": 0.0,
        "max_output_tokens": 12,
    });
    for (name, value) in extra {
        body[name] = value.clone();
    }
    body
}

/// The prompt tokens of `body`, rendered by the encoder here and not by the node.
fn prompt_tokens(body: &Value, options: &EncodeOptions) -> Vec<u32> {
    let input: Vec<Item> = serde_json::from_value(body["input"].clone()).unwrap();
    let tools = body.get("tools").map(|tools| {
        let shown = tools.as_array().unwrap().iter().map(|tool| {
            let mut function = tool.clone();
            function.as_object_mut().unwrap().remove("type");
            serde_json::json!({"type": "function", "function": function})
        });
        json::parse(&shown.collect::<Value>().to_string()).unwrap()
    });
    let prompt = muse::encode(&input, tools.as_ref(), options).unwrap();
    let model = MUSE.loaded();
    model
        .muse_tokenizer()
        .encode_prompt(&prompt.prompt)
        .unwrap()
}

const CACHE: CacheConfig = CacheConfig {
    enabled: true,
    idle_ttl_secs: 900,
    max_age_secs: 7200,
};

fn sizing(draft_tokens: u32) -> Sizing {
    Sizing {
        kv_block_size: 16,
        max_model_len: 1024,
        max_seqs: 4,
        max_batched_tokens: 256,
        max_prefill_chunk: 256,
        draft_tokens,
        max_requests: 4,
    }
}

/// Greedy generation through the engine core and the Muse CPU executor, without
/// speculation.
fn direct_greedy(prompt: Vec<u32>, max_tokens: u32) -> (Vec<u32>, FinishReason) {
    let model = MUSE.loaded();
    let weights = weights(&model);
    let vocab = model.sampleable_vocab_size();
    let config = weights.config();
    let config = muse_cpu_config(config, None, &sizing(0), &CACHE, None, 256, 0, vocab).unwrap();
    let exec = MuseCpuExecutor::new(weights, None, config);
    engine_greedy(exec, model.codec().eos_token_ids(), prompt, max_tokens)
}

/// The items in `events`, each what it started as and its text.
fn given(events: &[Event]) -> Vec<(StartedItem, String)> {
    let mut items = Vec::new();
    for event in events {
        match event {
            Event::ItemStarted { item, .. } => items.push((item.clone(), String::new())),
            Event::ItemDelta { delta, .. } => items.last_mut().unwrap().1 += delta,
            _ => {}
        }
    }
    items
}

/// The usage that ends `events`.
fn usage_of(events: &[Event]) -> Usage {
    match events.last() {
        Some(Event::Done { usage, .. }) => *usage,
        other => panic!("{other:?}"),
    }
}

/// What the node's own reading makes of `tokens` as the answer to `body`.
fn read(body: &Value, tokens: &[u32], finish: FinishReason) -> Vec<Event> {
    let model = MUSE.loaded();
    let (request, _) = items::parse_request(body.to_string().as_bytes(), MUSE.id).unwrap();
    let salts = eidola_engine::secret::SaltDeriver::new();
    let prepared = pipeline::prepare(&model, &salts, WINDOW as u32, 1, request).unwrap();
    let mut decoder = Decoder::new(model, prepared.output, Vec::new(), "c".into());
    let (mut answer, mut events) = (Answer::default(), Vec::new());
    answer
        .read(&mut decoder, tokens, Some(finish), &mut events)
        .unwrap();
    answer.finish(&mut events);
    events
}

api_suite!(&MUSE);

// ---------------------------------------------------------------------------------------
// The served model.
// ---------------------------------------------------------------------------------------

/// The node serves the architecture its verified `config.json` names, through Muse's
/// encoder; every tokenizer id is sampleable, and the sampling defaults and
/// end-of-sequence ids are `generation_config.json`'s.
#[test]
fn the_dev_model_is_muse() {
    let model = MUSE.loaded();
    assert_eq!(model.architecture(), Architecture::MuseGlimmer15Dense30B);
    assert_eq!(model.codec().format(), PromptFormat::MuseGlimmer15);
    assert_eq!(model.codec().vocab_size(), 202_048);
    assert_eq!(model.sampleable_vocab_size(), 202_048);
    let eos = model.codec().eos_token_ids();
    assert!(eos.contains(&200_001) && eos.contains(&200_008), "{eos:?}");
    assert!(!eos.contains(&200_007), "the end of a message goes on");
}

/// The answer is the engine core's greedy generation over the same prompt tokens, without
/// speculation, while the node drafts from the model's drafter.
#[tokio::test(flavor = "multi_thread")]
async fn an_answer_is_what_the_engine_computes() {
    let body = asked(&[]);
    let prompt = prompt_tokens(&body, &EncodeOptions::default());
    let (tokens, finish) = direct_greedy(prompt.clone(), 12);
    let expected = given(&read(&body, &tokens, finish));
    assert!(!expected.is_empty());

    let node = MUSE.start(&[]).await;
    let events = node.answer(&body).await;
    assert_eq!(given(&events), expected);
    let usage = usage_of(&events);
    assert_eq!(usage.input_tokens as usize, prompt.len());
    assert_eq!(usage.output_tokens as usize, tokens.len());
    assert!(node.stats().drafted > 0, "the node drafts");
}

/// A request's effort and tools are in its prompt as the encoder writes them, and its
/// tools are not where it may call none.
#[tokio::test(flavor = "multi_thread")]
async fn a_requests_settings_are_in_its_prompt() {
    let node = MUSE.start(&[]).await;
    let tools = serde_json::json!([{"type": "function", "name": "lookup", "description": "Looks it up.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]);
    let low = EncodeOptions {
        reasoning_effort: muse::ReasoningEffort::level("low").unwrap(),
        ..EncodeOptions::default()
    };
    let plain = asked(&[("max_output_tokens", 1.into())]);
    let with = |extra: &[(&str, Value)]| {
        let mut body = plain.clone();
        for (name, value) in extra {
            body[name] = value.clone();
        }
        body
    };
    let offered = with(&[("tools", tools.clone())]);
    let none = with(&[("tools", tools), ("tool_choice", "none".into())]);
    let lower = with(&[("reasoning_effort", "low".into())]);
    let high = EncodeOptions::default();
    for (body, expected) in [
        (&plain, prompt_tokens(&plain, &high)),
        (&offered, prompt_tokens(&offered, &high)),
        (&none, prompt_tokens(&plain, &high)),
        (&lower, prompt_tokens(&plain, &low)),
    ] {
        let usage = usage_of(&node.answer(body).await);
        assert_eq!(usage.input_tokens as usize, expected.len(), "{body}");
    }
    let lengths = [&plain, &offered].map(|body| prompt_tokens(body, &high).len());
    assert!(lengths[1] > lengths[0]);
}

// ---------------------------------------------------------------------------------------
// Refusals at boot.
// ---------------------------------------------------------------------------------------

/// More drafts than the drafter's block holds are refused, and any without a drafter.
#[test]
fn more_drafts_than_the_drafter_holds_are_refused() {
    let model = MUSE.loaded();
    let weights = weights(&model);
    let drafting = |drafts: u32| {
        let config = weights.config();
        muse_cpu_config(config, None, &sizing(drafts), &CACHE, None, 64, 0, 100)
    };
    assert!(drafting(0).is_ok());
    let e = drafting(1).unwrap_err().to_string();
    assert!(e.contains("drafts of the model's drafter"), "{e}");
    let e = start_refused(&MUSE, &[(env::DRAFT_TOKENS, "8")]);
    assert!(e.contains("drafts of the model's drafter"), "{e}");
}

/// The node's hash of a drafter's directory is the one `scripts/test-weights-hash.sh` holds
/// the standalone script to, over the same files.
#[test]
fn a_drafters_hash_is_the_scripts() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../eidola-engine-model/tests/fixtures/muse_tiny_d128/drafter");
    let mut weights = DrafterWeights {
        dir: dir.display().to_string(),
        sha256: "0750e4271c049122f98f8f89876acd16c47445b4ea31ef17e3cf84d83dfb49e2".into(),
    };
    let open = |weights: &DrafterWeights| DrafterPack::open(weights, WeightsStorage::DevWritable);
    assert_eq!(open(&weights).unwrap().weights_hash(), weights.sha256);
    weights.sha256 = "ab".repeat(32);
    assert!(open(&weights).is_err());
}

/// A directory missing a file its node reads is refused, naming the file.
#[test]
fn a_missing_file_is_refused() {
    for missing in ["tokenizer.json", "generation_config.json"] {
        let e = load_refused(copy_of(&MUSE, Some(missing)).path());
        assert!(e.contains(missing), "{missing}: {e}");
    }
}
