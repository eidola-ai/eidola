//! Shared harness: the real node, in process, on a loopback port, over the synthetic dev
//! model and the CPU executor.

#![allow(dead_code)]

pub mod api_suite;
#[path = "../support/as_items.rs"]
pub mod as_items;
#[path = "../support/conversations.rs"]
pub mod conversations;
pub mod fixture;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use eidola_common::items::events::{Event, Status};
use eidola_engine_chat::json::{self as chat_json, Json};
use eidola_engine_chat::qwen4::Qwen4Tokenizer;
use eidola_engine_chat::{Tokenizer, mimo, qwen};
use eidola_server_engine::config::{Config, DrafterWeights, ExecutorKind, WeightsStorage, env};
use eidola_server_engine::items::{ValidRequest, parse_request};
use eidola_server_engine::model::{Codec, DrafterPack, LoadedModel, TextPrompt};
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
    /// Its drafter's directory within its own, where that is a model of its own.
    drafter: Option<&'static str>,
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
pub static MUSE: DevModel = DevModel::new(
    MUSE_MODEL_ID,
    "engine-dev-model-muse",
    fixture::ensure_muse_dev_model,
)
.drafted_by(fixture::MUSE_DRAFTER_DIR);

/// Muse's dev model as the CUDA kernels take it: NVFP4 weights, heads 128 wide.
pub static MUSE_D128: DevModel = DevModel::new(
    MUSE_MODEL_ID,
    "engine-dev-model-muse-d128",
    fixture::ensure_muse_d128_dev_model,
)
.drafted_by(fixture::MUSE_DRAFTER_DIR);

/// The chat parts of a model that a test knows its model has.
pub trait ChatParts {
    /// A text format's tokenizer.
    fn tokenizer(&self) -> &Tokenizer;
    /// MiMo-V2.6's chat template.
    fn template(&self) -> &mimo::ChatTemplate;
    /// A Qwen3.8 or Qwen3.5 model's chat template.
    fn qwen_template(&self) -> &qwen::ChatTemplate;
    fn qwen4_tokenizer(&self) -> &Arc<Qwen4Tokenizer>;
    fn muse_tokenizer(&self) -> &Arc<Tokenizer>;
}

impl ChatParts for LoadedModel {
    fn tokenizer(&self) -> &Tokenizer {
        match self.codec() {
            Codec::Text { tokenizer, .. } | Codec::Muse(tokenizer) => tokenizer,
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
            Codec::Text { .. } | Codec::Muse(_) => panic!("not a Qwen4 model"),
        }
    }

    fn muse_tokenizer(&self) -> &Arc<Tokenizer> {
        match self.codec() {
            Codec::Muse(tokenizer) => tokenizer,
            Codec::Text { .. } | Codec::Qwen4(_) => panic!("not a Muse model"),
        }
    }
}

pub const DEEPSEEK_MODEL_ID: &str = "deepseek-test";
pub const QWEN_MODEL_ID: &str = "qwen-test";
pub const QWEN4_MODEL_ID: &str = "qwen4-test";
pub const QWEN35_MODEL_ID: &str = "qwen35-test";
pub const MUSE_MODEL_ID: &str = "muse-test";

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
            drafter: None,
        }
    }

    /// The model with a drafter of its own, in the directory `within` its own.
    const fn drafted_by(mut self, within: &'static str) -> Self {
        self.drafter = Some(within);
        self
    }

    /// The weights of its drafter, where that is a model of its own.
    pub fn drafter(&self) -> Option<DrafterWeights> {
        self.drafter.map(|within| {
            let dir = self.dir().join(within);
            DrafterWeights {
                sha256: fixture::weights_hash_of(&dir),
                dir: dir.display().to_string(),
            }
        })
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
                let storage = WeightsStorage::DevWritable;
                let drafter = self
                    .drafter()
                    .map(|weights| DrafterPack::open(&weights, storage).unwrap());
                let model =
                    LoadedModel::load(self.dir(), self.hash(), storage, ExecutorKind::Cpu).unwrap();
                Arc::new(model.with_drafter(drafter))
            })
            .clone()
    }

    /// A complete, valid environment for a node over it.
    pub fn env(&self) -> HashMap<&'static str, String> {
        let drafter = self.drafter().into_iter().flat_map(|weights| {
            [
                (env::DRAFTER_DIR, weights.dir),
                (env::DRAFTER_SHA256, weights.sha256),
            ]
        });
        let node = HashMap::from([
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
        ]);
        node.into_iter().chain(drafter).collect()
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
            "max_output_tokens": max_tokens,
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

    /// A request with valid gateway headers, its body as it is.
    pub fn respond(&self, body: &Value) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}/v1/responses", self.base))
            .bearer_auth(TOKEN)
            .header("x-eidola-weights-sha256", &self.weights)
            .json(body)
    }

    /// A request for what `body` asks ([`asked`]), with valid gateway headers.
    pub fn ask(&self, body: &Value) -> reqwest::RequestBuilder {
        self.respond(&asked(body))
    }

    /// The events an items request is answered by, all but its `[DONE]`, which is
    /// checked to end them.
    pub async fn answer(&self, body: &Value) -> Vec<Event> {
        let r = self.respond(body).send().await.unwrap();
        let status = r.status().as_u16();
        let wire = r.bytes().await.unwrap();
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&wire));
        parsed_events(&events_of(&wire))
    }

    /// The status, and a refusal's body as it is or a whole answer ([`answer_of`]).
    pub async fn answered(&self, body: &Value) -> (u16, Value) {
        let r = self.ask(body).send().await.unwrap();
        let status = r.status().as_u16();
        if status != 200 {
            return (status, r.json().await.unwrap());
        }
        let wire = r.bytes().await.unwrap();
        (status, answer_of(&events_of(&wire)))
    }

    /// Streams a request and returns every SSE `data:` payload ([`events_of`]).
    pub async fn events(&self, body: &Value) -> Vec<String> {
        let r = self.ask(body).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        assert_eq!(
            r.headers()["content-type"].to_str().unwrap(),
            "text/event-stream"
        );
        events_of(&r.bytes().await.unwrap())
    }

    /// Serves one short request to its end and returns the stats read after it. The
    /// engine thread handles commands in order and publishes its counters before it
    /// steps, so every request handled before this one, and this one's submission, is
    /// counted in what this returns: a refusal the engine made is in `rejected`, and a
    /// request that reached it is in `submitted`.
    pub async fn stats_after_one_more(&self) -> Stats {
        let (status, v) = self.answered(&request("hi", 1)).await;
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

/// A finished stream's payloads as the events they are, all but its `[DONE]`, which is
/// checked to end them.
pub fn parsed_events(payloads: &[String]) -> Vec<Event> {
    let (done, events) = payloads.split_last().expect("a stream has events");
    assert_eq!(done, "[DONE]", "{payloads:?}");
    events
        .iter()
        .map(|e| serde_json::from_str(e).unwrap_or_else(|_| panic!("{e}")))
        .collect()
}

/// A finished stream as one answer:
///
/// * `id`, `model` and the final `usage`;
/// * `output`, its items with the text each was given;
/// * `reasoning_content` and `content`, the text of each kind joined;
/// * `finish`, how it ended, in the chat crate's words: `length`, `tool_calls` or `stop`;
/// * `continuable` and the `reason` it is incomplete, where it says.
///
/// A stream that ended in an error is that error's body.
pub fn answer_of(payloads: &[String]) -> Value {
    if let Some(error) = payloads.iter().find_map(|e| e.strip_prefix("error: ")) {
        return serde_json::from_str(error).unwrap();
    }
    let mut answer = json!({"reasoning_content": "", "content": ""});
    let mut output: Vec<Value> = Vec::new();
    let mut ended = false;
    for event in parsed_events(payloads) {
        assert!(!ended, "the answer's end is its last event");
        match event {
            Event::Created { id, model, .. } => {
                answer["id"] = id.into();
                answer["model"] = model.into();
            }
            Event::ItemStarted { index, item } => {
                assert_eq!(index as usize, output.len());
                let mut item = serde_json::to_value(item).unwrap();
                item["text"] = "".into();
                output.push(item);
            }
            Event::ItemDelta { index, delta, .. } => {
                let item = &mut output[index as usize];
                append(&mut item["text"], &delta);
                let joined = match item["type"].as_str().unwrap() {
                    "reasoning" => "reasoning_content",
                    "message" => "content",
                    _ => continue,
                };
                append(&mut answer[joined], &delta);
            }
            Event::Done {
                status,
                reason,
                usage,
                continuable,
                ..
            } => {
                let called = output.iter().any(|item| item["type"] == "function_call");
                answer["finish"] = match status {
                    Status::Incomplete => "length",
                    _ if called => "tool_calls",
                    _ => "stop",
                }
                .into();
                if let Some(reason) = reason {
                    answer["reason"] = serde_json::to_value(reason).unwrap();
                }
                if let Some(continuable) = continuable {
                    answer["continuable"] = continuable.into();
                }
                answer["usage"] = serde_json::to_value(usage).unwrap();
                ended = true;
            }
            _ => {}
        }
    }
    assert!(ended, "{payloads:?}");
    answer["output"] = output.into();
    answer
}

fn append(text: &mut Value, more: &str) {
    *text = (text.as_str().unwrap().to_string() + more).into();
}

/// The items request that asks what `body` asks. A test writes a conversation as the
/// chat templates take it (`messages`, `tools`, `continue_final_message`), which is also
/// what it renders the prompt to expect from; a body without `messages`, or with an
/// `input` beside them, is as it is.
pub fn asked(body: &Value) -> Value {
    if body.get("messages").is_none() || body.get("input").is_some() {
        return body.clone();
    }
    let mut conversation = chat_json::parse(&body.to_string()).unwrap();
    if let Json::Object(members) = &mut conversation {
        for (name, value) in members {
            match name.as_str() {
                "messages" => as_items::strings_for_arguments(value),
                "tools" => *value = shown_tools(&body["tools"]),
                _ => {}
            }
        }
    }
    let request = as_items::items_request(&chat_json::dumps_default(&conversation))
        .unwrap_or_else(|why| panic!("not an items request: {why}"));
    serde_json::from_str(&request).unwrap()
}

/// `tools` as the node shows them to a template: each one's `type`, then its `function`,
/// whose members stay in `tools`' own order.
pub fn shown_tools(tools: &Value) -> Json {
    let mut shown = chat_json::parse(&tools.to_string()).unwrap();
    if let Json::Array(tools) = &mut shown {
        for tool in tools {
            if let Json::Object(members) = tool {
                members.sort_by_key(|(name, _)| name == "function");
            }
        }
    }
    shown
}

/// [`shown_tools`], as JSON.
pub fn shown_tools_text(tools: &Value) -> String {
    chat_json::dumps_default(&shown_tools(tools))
}

/// What the node reads `body` as ([`asked`]).
pub fn read_request(body: &Value) -> ValidRequest {
    let body = asked(body);
    let model = body["model"].as_str().unwrap();
    parse_request(body.to_string().as_bytes(), model)
        .expect("a valid request")
        .0
}

/// What a client declares whose prompt begins with an answered one of `anchor`
/// tokens, `messages` messages of `bytes` of text added to it.
pub fn declared_prompt(
    anchor: u64,
    bytes: u64,
    messages: u64,
    window: u64,
) -> Option<eidola_common::engine_protocol::CachedPrefix> {
    use eidola_common::{PER_MESSAGE_TOKENS, PER_REQUEST_TOKENS};
    let added = (bytes * 2).div_ceil(3) + PER_MESSAGE_TOKENS * messages + PER_REQUEST_TOKENS;
    eidola_common::engine_protocol::declared_after(anchor, added, window)
}
