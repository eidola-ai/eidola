//! Shared harness: the real node, in process, on a loopback port, over the synthetic dev
//! model and the CPU executor.

#![allow(dead_code)]

pub mod api_suite;
pub mod fixture;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use eidola_common::items::events::Event;
use eidola_engine_chat::qwen4::Qwen4Tokenizer;
use eidola_engine_chat::{Tokenizer, mimo, qwen};
use eidola_server_engine::config::{Config, ExecutorKind, WeightsStorage, env};
use eidola_server_engine::model::{Codec, LoadedModel, TextPrompt};
use eidola_server_engine::worker::{EngineHandle, Stats};
use serde_json::{Value, json};

pub const MODEL_ID: &str = "mimo-test";
pub const TOKEN: &str = "test-gateway-token";

/// The test client. It speaks plain HTTP, but reqwest's features are unified across the
/// workspace, where other crates select TLS without a built-in crypto provider, so the
/// same provider they use is installed before a client is built.
pub fn http_client() -> reqwest::Client {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    reqwest::Client::new()
}

/// A synthetic model the tests serve, built, hashed and loaded once per test binary.
pub struct DevModel {
    /// The id a node over it serves.
    pub id: &'static str,
    /// Its directory's name, under the target directory.
    dir_name: &'static str,
    build: fn(&Path) -> std::io::Result<()>,
    dir: OnceLock<PathBuf>,
    hash: OnceLock<String>,
    loaded: OnceLock<Arc<LoadedModel>>,
}

pub static MIMO: DevModel = DevModel::new(MODEL_ID, "engine-dev-model", fixture::ensure_dev_model);
pub static DEEPSEEK: DevModel = DevModel::new(
    DEEPSEEK_MODEL_ID,
    "engine-dev-model-deepseek",
    fixture::ensure_deepseek_dev_model,
);
pub static QWEN: DevModel = DevModel::new(
    QWEN_MODEL_ID,
    "engine-dev-model-qwen",
    fixture::ensure_qwen_dev_model,
);
pub static QWEN4: DevModel = DevModel::new(
    QWEN4_MODEL_ID,
    "engine-dev-model-qwen4",
    fixture::ensure_qwen4_dev_model,
);
pub static QWEN35: DevModel = DevModel::new(
    QWEN35_MODEL_ID,
    "engine-dev-model-qwen35",
    fixture::ensure_qwen35_dev_model,
);

/// The chat parts of a model that a test knows its model has.
pub trait ChatParts {
    /// A text format's tokenizer.
    fn tokenizer(&self) -> &Tokenizer;
    /// MiMo-V2.6's chat template.
    fn template(&self) -> &mimo::ChatTemplate;
    /// A Qwen3.8 or Qwen3.5 model's chat template.
    fn qwen_template(&self) -> &qwen::ChatTemplate;
    fn qwen4_tokenizer(&self) -> &Arc<Qwen4Tokenizer>;
}

impl ChatParts for LoadedModel {
    fn tokenizer(&self) -> &Tokenizer {
        match self.codec() {
            Codec::Text { tokenizer, .. } => tokenizer,
            Codec::Qwen4(_) => panic!("Qwen4 has no text tokenizer"),
        }
    }

    fn template(&self) -> &mimo::ChatTemplate {
        match self.codec() {
            Codec::Text {
                prompt: TextPrompt::Mimo(template),
                ..
            } => template,
            _ => panic!("not a MiMo model"),
        }
    }

    fn qwen_template(&self) -> &qwen::ChatTemplate {
        match self.codec() {
            Codec::Text {
                prompt: TextPrompt::Qwen(template),
                ..
            } => template,
            _ => panic!("not a Qwen3.8 or Qwen3.5 model"),
        }
    }

    fn qwen4_tokenizer(&self) -> &Arc<Qwen4Tokenizer> {
        match self.codec() {
            Codec::Qwen4(tokenizer) => tokenizer,
            Codec::Text { .. } => panic!("not a Qwen4 model"),
        }
    }
}

pub const DEEPSEEK_MODEL_ID: &str = "deepseek-test";
pub const QWEN_MODEL_ID: &str = "qwen-test";
pub const QWEN4_MODEL_ID: &str = "qwen4-test";
pub const QWEN35_MODEL_ID: &str = "qwen35-test";

impl DevModel {
    const fn new(
        id: &'static str,
        dir_name: &'static str,
        build: fn(&Path) -> std::io::Result<()>,
    ) -> Self {
        Self {
            id,
            dir_name,
            build,
            dir: OnceLock::new(),
            hash: OnceLock::new(),
            loaded: OnceLock::new(),
        }
    }

    /// Its directory, cached under the target directory.
    pub fn dir(&self) -> &Path {
        self.dir.get_or_init(|| {
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(self.dir_name);
            (self.build)(&dir).expect("build the dev model");
            dir
        })
    }

    /// Its weights hash, computed independently of the crate.
    pub fn hash(&self) -> &str {
        self.hash
            .get_or_init(|| fixture::weights_hash_of(self.dir()))
    }

    /// The model, verified and loaded (MiMo's is ~300 MB as f32).
    pub fn loaded(&self) -> Arc<LoadedModel> {
        self.loaded
            .get_or_init(|| {
                Arc::new(
                    LoadedModel::load(
                        self.dir(),
                        self.hash(),
                        WeightsStorage::DevWritable,
                        ExecutorKind::Cpu,
                    )
                    .unwrap(),
                )
            })
            .clone()
    }

    /// A complete, valid environment for a node over it.
    pub fn env(&self) -> HashMap<&'static str, String> {
        HashMap::from([
            (env::MODEL_ID, self.id.to_string()),
            (env::WEIGHTS_DIR, self.dir().display().to_string()),
            (env::WEIGHTS_SHA256, self.hash().to_string()),
            (env::WEIGHTS_STORAGE, "dev-writable".into()),
            (env::GATEWAY_TOKEN, TOKEN.to_string()),
            (env::EXECUTOR, "cpu".into()),
            (env::BIND_ADDR, "127.0.0.1:0".into()),
            (env::KV_BLOCK_SIZE, "16".into()),
            (env::KV_BLOCKS, "256".into()),
            (env::MAX_MODEL_LEN, "1024".into()),
            (env::MAX_SEQS, "4".into()),
            (env::MAX_BATCHED_TOKENS, "256".into()),
            (env::MAX_PREFILL_CHUNK, "256".into()),
            (env::DRAFT_TOKENS, "2".into()),
            (env::MAX_REQUESTS, "8".into()),
            (env::PREFIX_CACHE, "true".into()),
            (env::CACHE_IDLE_TTL_SECS, "900".into()),
            (env::CACHE_MAX_AGE_SECS, "7200".into()),
            (env::KV_HOST_BYTES, "0".into()),
        ])
    }

    /// [`DevModel::env`] with `overrides`, parsed.
    pub fn config(&self, overrides: &[(&'static str, &str)]) -> Config {
        let mut map = self.env();
        for (k, v) in overrides {
            map.insert(k, v.to_string());
        }
        config_from(&map).unwrap()
    }

    /// Starts a node over the loaded model, with `overrides` applied to its environment.
    pub async fn start(&self, overrides: &[(&'static str, &str)]) -> TestNode {
        let node = eidola_server_engine::start(self.config(overrides), self.loaded()).unwrap();
        TestNode::serve(node).await
    }

    /// A greedy request for `messages`.
    pub fn body(&self, messages: Value, max_tokens: u32) -> Value {
        json!({
            "model": self.id,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": 0.0,
        })
    }

    /// A greedy request for one user message.
    pub fn user(&self, text: &str, max_tokens: u32) -> Value {
        self.body(json!([{"role": "user", "content": text}]), max_tokens)
    }
}

// The same by name, for the tests that serve one model throughout.

pub fn model_dir() -> &'static Path {
    MIMO.dir()
}

pub fn weights_hash() -> &'static str {
    MIMO.hash()
}

pub fn loaded() -> Arc<LoadedModel> {
    MIMO.loaded()
}

pub fn deepseek_model_dir() -> &'static Path {
    DEEPSEEK.dir()
}

pub fn deepseek_weights_hash() -> &'static str {
    DEEPSEEK.hash()
}

pub fn deepseek_loaded() -> Arc<LoadedModel> {
    DEEPSEEK.loaded()
}

pub fn qwen_model_dir() -> &'static Path {
    QWEN.dir()
}

pub fn qwen_weights_hash() -> &'static str {
    QWEN.hash()
}

pub fn qwen_loaded() -> Arc<LoadedModel> {
    QWEN.loaded()
}

pub fn qwen4_model_dir() -> &'static Path {
    QWEN4.dir()
}

pub fn qwen4_weights_hash() -> &'static str {
    QWEN4.hash()
}

pub fn qwen4_loaded() -> Arc<LoadedModel> {
    QWEN4.loaded()
}

pub fn qwen35_model_dir() -> &'static Path {
    QWEN35.dir()
}

pub fn qwen35_weights_hash() -> &'static str {
    QWEN35.hash()
}

pub fn qwen35_loaded() -> Arc<LoadedModel> {
    QWEN35.loaded()
}

pub fn env_map() -> HashMap<&'static str, String> {
    MIMO.env()
}

pub fn qwen_env_map() -> HashMap<&'static str, String> {
    QWEN.env()
}

/// A swap list naming no active area, for tests that boot a node the swap check applies
/// to and assert what happens after it.
pub fn no_swap_list() -> &'static std::path::Path {
    static PATH: OnceLock<std::path::PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("no-swap-{}", std::process::id()));
        std::fs::write(&p, "Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n").unwrap();
        p
    })
}

/// Boots `config` past the swap check ([`no_swap_list`]).
pub fn boot_without_swap(
    config: Config,
) -> Result<eidola_server_engine::Node, eidola_server_engine::BootError> {
    eidola_server_engine::boot_with_swap_list(config, no_swap_list())
}

pub fn config_from(map: &HashMap<&'static str, String>) -> Result<Config, String> {
    Config::from_lookup(|k| map.get(k).cloned()).map_err(|e| e.to_string())
}

/// A running node.
pub struct TestNode {
    pub base: String,
    /// The weights hash the node serves, sent in every request's header.
    pub weights: String,
    pub engine: EngineHandle,
    pub admission: Arc<eidola_server_engine::worker::Admission>,
    /// The node's preparation slots.
    pub preparing: Arc<tokio::sync::Semaphore>,
    /// The slots it checks answers in.
    pub checks: Arc<tokio::sync::Semaphore>,
    pub client: reqwest::Client,
    /// What the node's telemetry instruments observe when they are read.
    pub telemetry: eidola_server_engine::telemetry::Source,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for TestNode {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl TestNode {
    /// What the node's instruments observe now for `instrument`, in the series with
    /// every label in `labels` (besides `model`).
    pub fn observed(
        &self,
        instrument: &str,
        labels: &[(&str, &str)],
    ) -> Option<eidola_server_engine::telemetry::Value> {
        self.telemetry
            .observe()
            .into_iter()
            .find(|o| {
                o.instrument == instrument
                    && labels.iter().all(|&(k, v)| {
                        o.attributes
                            .iter()
                            .any(|kv| kv.key.as_str() == k && kv.value.to_string() == v)
                    })
            })
            .map(|o| o.value)
    }

    /// [`DevModel::start`] over the MiMo dev model.
    pub async fn start(overrides: &[(&'static str, &str)]) -> TestNode {
        MIMO.start(overrides).await
    }

    /// [`DevModel::start`] over the DeepSeek dev model.
    pub async fn start_deepseek(overrides: &[(&'static str, &str)]) -> TestNode {
        DEEPSEEK.start(overrides).await
    }

    pub async fn serve(node: eidola_server_engine::Node) -> TestNode {
        Self::serve_with_write_stall(node, eidola_server_engine::http::WRITE_STALL_DEADLINE).await
    }

    /// [`TestNode::serve`], failing connections whose writes stall for `write_stall`.
    pub async fn serve_with_write_stall(
        node: eidola_server_engine::Node,
        write_stall: Duration,
    ) -> TestNode {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = node.router;
        let weights = node.weights_hash;
        let listener = eidola_server_engine::http::Listener::new(listener, write_stall);
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        TestNode {
            base,
            weights,
            engine: node.engine,
            admission: node.admission,
            preparing: node.preparing,
            checks: node.checks,
            client: http_client(),
            telemetry: node.telemetry,
            server,
        }
    }

    pub fn stats(&self) -> Stats {
        self.engine.stats()
    }

    /// A chat request with valid gateway headers, asking for a stream with its usage as
    /// the gateway always does: `stream` and `stream_options` are added where `body`
    /// does not name them itself.
    pub fn chat(&self, body: &Value) -> reqwest::RequestBuilder {
        let mut body = body.clone();
        if let Some(fields) = body.as_object_mut() {
            fields.entry("stream").or_insert(true.into());
            fields
                .entry("stream_options")
                .or_insert(json!({"include_usage": true}));
        }
        self.client
            .post(format!("{}/v1/chat/completions", self.base))
            .bearer_auth(TOKEN)
            .header("x-eidola-weights-sha256", &self.weights)
            .json(&body)
    }

    /// An items request with valid gateway headers.
    pub fn respond(&self, body: &Value) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}/v1/responses", self.base))
            .bearer_auth(TOKEN)
            .header("x-eidola-weights-sha256", &self.weights)
            .json(body)
    }

    /// The events an items request is answered by, all but its `[DONE]`, which is
    /// checked to end them.
    pub async fn answer(&self, body: &Value) -> Vec<Event> {
        let r = self.respond(body).send().await.unwrap();
        let status = r.status().as_u16();
        let wire = r.bytes().await.unwrap();
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&wire));
        let mut events = events_of(&wire);
        assert_eq!(events.pop().as_deref(), Some("[DONE]"), "{events:?}");
        events
            .iter()
            .map(|e| serde_json::from_str(e).unwrap_or_else(|_| panic!("{e}")))
            .collect()
    }

    /// The status and the answer as one completion: a refusal's body as it is, and a
    /// streamed answer joined the way a client's accumulator joins it ([`completion`]).
    pub async fn chat_json(&self, body: &Value) -> (u16, Value) {
        let r = self.chat(body).send().await.unwrap();
        let status = r.status().as_u16();
        if status != 200 {
            return (status, r.json().await.unwrap());
        }
        let wire = r.bytes().await.unwrap();
        (status, completion(&events_of(&wire)))
    }

    /// Streams a request and returns every SSE `data:` payload, read out of its frames
    /// as the gateway reads them (`eidola_common::stream_shape::StreamReader`), with
    /// the trailing whitespace a frame may pad a JSON payload with removed. Every
    /// frame is checked to be the cadence's size.
    pub async fn chat_stream(&self, body: &Value) -> Vec<String> {
        use futures_util::StreamExt;
        let r = self.chat(body).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        assert_eq!(
            r.headers()["content-type"].to_str().unwrap(),
            "text/event-stream"
        );
        let mut wire = Vec::new();
        let mut body = r.bytes_stream();
        while let Some(bytes) = body.next().await {
            wire.extend_from_slice(&bytes.unwrap());
        }
        events_of(&wire)
    }

    /// Serves one short request to its end and returns the stats read after it. The
    /// engine thread handles commands in order and publishes its counters before it
    /// steps, so every request handled before this one, and this one's submission, is
    /// counted in what this returns: a refusal the engine made is in `rejected`, and a
    /// request that reached it is in `submitted`.
    pub async fn stats_after_one_more(&self) -> Stats {
        let (status, v) = self.chat_json(&request("hi", 1)).await;
        assert_eq!(status, 200, "{v}");
        self.stats()
    }

    /// Waits until `pred` holds for the stats (or panics after `timeout`).
    pub async fn wait_for(&self, timeout: Duration, pred: impl Fn(&Stats) -> bool) -> Stats {
        let start = Instant::now();
        loop {
            let s = self.stats();
            if pred(&s) {
                return s;
            }
            assert!(start.elapsed() < timeout, "timed out; stats {s:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

/// [`DevModel::user`] to the MiMo dev model.
pub fn request(text: &str, max_tokens: u32) -> Value {
    MIMO.user(text, max_tokens)
}

/// A stream's events read out of its frames as the gateway reads them
/// (`eidola_common::stream_shape::StreamReader`), with the trailing whitespace a frame
/// may pad a JSON payload with removed: each JSON payload, `error: <payload>`, or
/// `[DONE]`. The stream is checked to be whole frames of the cadence's size.
pub fn events_of(wire: &[u8]) -> Vec<String> {
    use eidola_common::stream_shape::{StreamEvent, StreamReader};
    let frame = eidola_common::engine_protocol::STREAM_CADENCE.frame_bytes();
    assert_eq!(wire.len() % frame, 0, "the stream is whole frames");
    let mut reader = StreamReader::new();
    reader.push(wire);
    let mut out = Vec::new();
    while let Some(event) = reader.next_event().unwrap() {
        out.push(match event {
            StreamEvent::Json(data) => data.trim_end().to_string(),
            StreamEvent::Error(data) => format!("error: {}", data.trim_end()),
            StreamEvent::Done => "[DONE]".to_string(),
        });
    }
    out
}

/// A finished stream as one `chat.completion`: its deltas joined (`content` null when
/// empty, `reasoning_content` only when there was some, each tool call without its
/// `index`), its finish choice's `finish_reason` and `continuable`, and the final usage.
/// A stream that ended in an error is that error's body.
pub fn completion(events: &[String]) -> Value {
    if let Some(error) = events.iter().find_map(|e| e.strip_prefix("error: ")) {
        return serde_json::from_str(error).unwrap();
    }
    assert_eq!(
        events.last().map(String::as_str),
        Some("[DONE]"),
        "{events:?}"
    );
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut choice = json!({"index": 0});
    for chunk in &chunks {
        for c in chunk["choices"].as_array().unwrap() {
            let delta = &c["delta"];
            content.push_str(delta["content"].as_str().unwrap_or(""));
            reasoning.push_str(delta["reasoning_content"].as_str().unwrap_or(""));
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let mut call = call.clone();
                call.as_object_mut().unwrap().remove("index");
                calls.push(call);
            }
            if !c["finish_reason"].is_null() {
                choice["finish_reason"] = c["finish_reason"].clone();
                if let Some(v) = c.get("continuable") {
                    choice["continuable"] = v.clone();
                }
            }
        }
    }
    let mut message = json!({"role": "assistant", "content": null});
    if !content.is_empty() {
        message["content"] = content.into();
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    choice["message"] = message;
    let last = chunks.last().unwrap();
    json!({
        "id": chunks[0]["id"],
        "object": "chat.completion",
        "created": chunks[0]["created"],
        "model": chunks[0]["model"],
        "choices": [choice],
        "usage": last["usage"],
    })
}
