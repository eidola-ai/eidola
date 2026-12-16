//! A fake Eidola inference node, for a direct engine's turns.
//!
//! Faithful where the client depends on it, and built on the node's own
//! pieces rather than a reimplementation of them: every chat body is parsed
//! by the node's strict request parser (`eidola_server_engine::api::
//! parse_request`), refusals use the node's status and `error.type` pairs
//! (`eidola_common::engine_protocol::error_type`), the bearer token and the
//! weights header are checked as the node checks them, and the answer is the
//! node's stream shape (a role chunk, delta chunks carrying running usage, a
//! count-only chunk, a finish chunk with `continuable`, a usage chunk with no
//! choices, `[DONE]`) cut into frames by the shared framer
//! (`eidola_common::stream_shape::Framer` at the node's
//! `engine_protocol::STREAM_CADENCE`), and every other body padded to its
//! bucket. What it does not do is run a model: each answer is the next of a
//! script. `tests/engine_direct.rs` drives the real node.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use eidola_common::engine_protocol::{STREAM_CADENCE, WEIGHTS_HEADER, error_type};
use eidola_common::stream_shape::{Framer, StreamEvent, pad_body};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// The weights the fake node serves, unless a test says otherwise: weights
/// no shipped catalog holds, which [`engine_catalog`] makes servable.
pub const FAKE_WEIGHTS: &str = "e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1e1";

/// The tag [`fake_model_catalog`] names [`FAKE_WEIGHTS`] by.
pub const FAKE_TAG: &str = "fake-engine-model";

/// The token the fake node accepts.
pub const FAKE_TOKEN: &str = "fake-node-token-0123456789abcdef";

/// One answer the node gives a chat request.
#[derive(Clone, Debug)]
pub enum NodeReply {
    /// A whole answer, ended by `finish` (`stop` or `length`), with
    /// `continuable` on the finish chunk when given.
    Answer {
        reasoning: Option<String>,
        content: String,
        finish: &'static str,
        continuable: Option<bool>,
    },
    /// A tool call, then `tool_calls` as the finish.
    ToolCall { name: String, arguments: String },
    /// Some content, then the connection closes before any finish or
    /// `[DONE]`.
    CutShort,
    /// Some content and a finish chunk, then the body ends cleanly without
    /// `[DONE]`: a stream a lenient reader would take as whole.
    EndsAfterFinish,
    /// Some content, then `event: error` with this `error.type`.
    ErrorEvent(&'static str),
    /// Refused with this status and `error.type`, before any stream.
    Refuse(u16, &'static str),
    /// The role chunk, then padding frames on every tick for ever and no
    /// progress: a node whose engine stopped while its runtime lives.
    PadForever,
}

impl NodeReply {
    pub fn text(content: &str) -> Self {
        NodeReply::Answer {
            reasoning: None,
            content: content.to_string(),
            finish: "stop",
            continuable: None,
        }
    }
}

/// What the fake node serves, and how.
#[derive(Clone)]
pub struct NodeConfig {
    pub weights: String,
    /// The model id it is reached under: its weights, as a pinned node's.
    pub model_id: String,
    pub storage: &'static str,
    pub token: String,
    /// Answers given in turn; once used up, every request gets the last
    /// one (or a plain answer when the script is empty).
    pub script: Vec<NodeReply>,
}

impl Default for NodeConfig {
    fn default() -> Self {
        NodeConfig {
            weights: FAKE_WEIGHTS.to_string(),
            model_id: FAKE_WEIGHTS.to_string(),
            storage: "verified-readonly",
            token: FAKE_TOKEN.to_string(),
            script: Vec::new(),
        }
    }
}

/// A request the node received, as it arrived.
#[derive(Clone, Debug)]
pub struct Received {
    pub method: String,
    pub path: String,
    pub authorization: Option<String>,
    pub weights: Option<String>,
    /// The body's exact bytes, padding included.
    pub body: Vec<u8>,
}

impl Received {
    /// The body as JSON (the node reads trailing whitespace as nothing).
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body).expect("a JSON body")
    }
}

/// A running fake node.
pub struct FakeNode {
    pub base_url: String,
    received: Arc<Mutex<Vec<Received>>>,
    /// Bodies the node's parser refused, with its reason: a client bug.
    refused: Arc<Mutex<Vec<String>>>,
    /// Every connection accepted, whether or not a request followed.
    connections: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for FakeNode {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl FakeNode {
    /// Every request received, in order.
    pub fn received(&self) -> Vec<Received> {
        self.received.lock().unwrap().clone()
    }

    /// The chat requests received.
    pub fn chats(&self) -> Vec<Received> {
        self.received()
            .into_iter()
            .filter(|r| r.path == "/v1/chat/completions")
            .collect()
    }

    /// How many connections were made to the node: the witness that nothing
    /// reached it, a request or not.
    pub fn connections(&self) -> usize {
        self.connections.load(Ordering::SeqCst)
    }

    /// Why the node's parser refused bodies the client sent, if it did.
    pub fn refused_bodies(&self) -> Vec<String> {
        self.refused.lock().unwrap().clone()
    }
}

/// Start a fake node.
pub async fn start(config: NodeConfig) -> FakeNode {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let base_url = format!("http://{}", listener.local_addr().expect("addr"));
    let received = Arc::new(Mutex::new(Vec::new()));
    let refused = Arc::new(Mutex::new(Vec::new()));
    let next = Arc::new(Mutex::new(0usize));
    let connections = Arc::new(AtomicUsize::new(0));
    let task = {
        let received = received.clone();
        let refused = refused.clone();
        let connections = connections.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                connections.fetch_add(1, Ordering::SeqCst);
                let config = config.clone();
                let received = received.clone();
                let refused = refused.clone();
                let next = next.clone();
                tokio::spawn(async move {
                    let _ = serve(stream, config, received, refused, next).await;
                });
            }
        })
    };
    FakeNode {
        base_url,
        received,
        refused,
        connections,
        task,
    }
}

async fn serve(
    mut stream: TcpStream,
    config: NodeConfig,
    received: Arc<Mutex<Vec<Received>>>,
    refused: Arc<Mutex<Vec<String>>>,
    next: Arc<Mutex<usize>>,
) -> std::io::Result<()> {
    let Some(request) = read_request(&mut stream).await? else {
        return Ok(());
    };
    received.lock().unwrap().push(request.clone());
    let authorized = request.authorization.as_deref() == Some(&format!("Bearer {}", config.token));
    if request.path == "/v1/engine/info" {
        if !authorized {
            return refuse(&mut stream, 401, error_type::AUTHENTICATION_ERROR).await;
        }
        let info = serde_json::json!({
            "model": config.model_id,
            "weights_sha256": config.weights,
            "weights_storage": config.storage,
            "executor": "cpu",
        });
        return respond(
            &mut stream,
            200,
            "application/json",
            &pad_body(info.to_string().into_bytes()),
        )
        .await;
    }
    if request.path != "/v1/chat/completions" {
        return refuse(&mut stream, 404, "not_found").await;
    }
    if !authorized {
        return refuse(&mut stream, 401, error_type::AUTHENTICATION_ERROR).await;
    }
    match request.weights.as_deref() {
        None => return refuse(&mut stream, 428, error_type::WEIGHTS_HASH_REQUIRED).await,
        Some(w) if w != config.weights => {
            return refuse(&mut stream, 412, error_type::WEIGHTS_HASH_MISMATCH).await;
        }
        Some(_) => {}
    }
    if let Err(e) = eidola_server_engine::api::parse_request(&request.body, &config.model_id) {
        refused.lock().unwrap().push(e.to_string());
        return refuse(&mut stream, 400, e.error_type()).await;
    }
    let reply = {
        let mut at = next.lock().unwrap();
        let reply = config
            .script
            .get(*at)
            .or(config.script.last())
            .cloned()
            .unwrap_or_else(|| NodeReply::text("an answer from the engine"));
        *at += 1;
        reply
    };
    if let NodeReply::Refuse(status, kind) = reply {
        return refuse(&mut stream, status, kind).await;
    }
    if let NodeReply::PadForever = reply {
        return pad_forever(&mut stream, &config.weights).await;
    }
    stream_reply(&mut stream, &config.weights, reply).await
}

async fn read_request(stream: &mut TcpStream) -> std::io::Result<Option<Received>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    let head_end = loop {
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let method = first.next().unwrap_or_default().to_string();
    let path = first.next().unwrap_or_default().to_string();
    let mut length = 0usize;
    let mut authorization = None;
    let mut weights = None;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim().to_string();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.parse().unwrap_or(0),
            "authorization" => authorization = Some(value),
            n if n == WEIGHTS_HEADER => weights = Some(value),
            _ => {}
        }
    }
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < length {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    Ok(Some(Received {
        method,
        path,
        authorization,
        weights,
        body,
    }))
}

async fn respond(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.shutdown().await
}

async fn refuse(stream: &mut TcpStream, status: u16, kind: &str) -> std::io::Result<()> {
    let body = serde_json::json!({
        "error": { "message": "refused", "type": kind, "code": null }
    });
    respond(
        stream,
        status,
        "application/json",
        &pad_body(body.to_string().into_bytes()),
    )
    .await
}

fn chunk(
    weights: &str,
    choices: serde_json::Value,
    usage: Option<serde_json::Value>,
) -> StreamEvent {
    let mut chunk = serde_json::json!({
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": weights,
        "choices": choices,
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    StreamEvent::Json(chunk.to_string())
}

fn usage(completion: u64) -> serde_json::Value {
    serde_json::json!({
        "prompt_tokens": 12,
        "completion_tokens": completion,
        "total_tokens": 12 + completion,
    })
}

async fn stream_reply(
    stream: &mut TcpStream,
    weights: &str,
    reply: NodeReply,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                transfer-encoding: chunked\r\nconnection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let mut framer = Framer::new(STREAM_CADENCE);
    let delta = |d: serde_json::Value| serde_json::json!([{ "index": 0, "delta": d }]);
    framer.push(&chunk(
        weights,
        delta(serde_json::json!({ "role": "assistant" })),
        None,
    ));
    let mut end_after_content: Option<StreamEvent> = None;
    let mut close_early = false;
    let mut cut = false;
    let (finish, continuable) = match &reply {
        NodeReply::Answer {
            reasoning,
            content,
            finish,
            continuable,
        } => {
            if let Some(reasoning) = reasoning {
                framer.push(&chunk(
                    weights,
                    delta(serde_json::json!({ "reasoning_content": reasoning })),
                    Some(usage(1)),
                ));
            }
            let mut sent = 1;
            for piece in content.split_inclusive(' ') {
                sent += 1;
                framer.push(&chunk(
                    weights,
                    delta(serde_json::json!({ "content": piece })),
                    Some(usage(sent)),
                ));
            }
            (Some(*finish), *continuable)
        }
        NodeReply::ToolCall { name, arguments } => {
            framer.push(&chunk(
                weights,
                delta(serde_json::json!({ "tool_calls": [{
                    "index": 0,
                    "id": "call_fake",
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                }]})),
                Some(usage(3)),
            ));
            (Some("tool_calls"), None)
        }
        NodeReply::CutShort => {
            framer.push(&chunk(
                weights,
                delta(serde_json::json!({ "content": "a partial answer" })),
                Some(usage(2)),
            ));
            close_early = true;
            cut = true;
            (None, None)
        }
        NodeReply::EndsAfterFinish => {
            framer.push(&chunk(
                weights,
                delta(serde_json::json!({ "content": "an answer" })),
                Some(usage(2)),
            ));
            close_early = true;
            (Some("stop"), None)
        }
        NodeReply::ErrorEvent(kind) => {
            framer.push(&chunk(
                weights,
                delta(serde_json::json!({ "content": "a partial answer" })),
                Some(usage(2)),
            ));
            end_after_content = Some(StreamEvent::Error(
                serde_json::json!({ "error": { "message": "failed", "type": kind, "code": null } })
                    .to_string(),
            ));
            (None, None)
        }
        NodeReply::Refuse(..) | NodeReply::PadForever => {
            unreachable!("answered before any stream")
        }
    };
    if let Some(error) = end_after_content {
        framer.push(&error);
    } else {
        // A chunk that only counts tokens, as a node sends between deltas.
        framer.push(&chunk(
            weights,
            delta(serde_json::json!({})),
            Some(usage(9)),
        ));
        if let Some(finish) = finish {
            let mut choice =
                serde_json::json!({ "index": 0, "delta": {}, "finish_reason": finish });
            if let Some(c) = continuable {
                choice["continuable"] = c.into();
            }
            framer.push(&chunk(weights, serde_json::json!([choice]), Some(usage(9))));
        }
        if !close_early {
            framer.push(&chunk(weights, serde_json::json!([]), Some(usage(9))));
            framer.push(&StreamEvent::Done);
        }
    }
    loop {
        let frame = framer.frame();
        let done = framer.backlog() == 0;
        stream
            .write_all(format!("{:x}\r\n", frame.len()).as_bytes())
            .await?;
        stream.write_all(&frame).await?;
        stream.write_all(b"\r\n").await?;
        if done {
            break;
        }
    }
    if cut {
        // Not the chunked terminator: the stream is cut.
        return stream.shutdown().await;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.shutdown().await
}

/// The role chunk, then a padding frame every few milliseconds until the
/// connection goes.
async fn pad_forever(stream: &mut TcpStream, weights: &str) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                transfer-encoding: chunked\r\nconnection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let mut framer = Framer::new(STREAM_CADENCE);
    framer.push(&chunk(
        weights,
        serde_json::json!([{ "index": 0, "delta": { "role": "assistant" } }]),
        None,
    ));
    loop {
        let frame = framer.frame();
        stream
            .write_all(format!("{:x}\r\n", frame.len()).as_bytes())
            .await?;
        stream.write_all(&frame).await?;
        stream.write_all(b"\r\n").await?;
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// Liveness bounds short enough for a test to reach the whole-exchange one:
/// a generous head and idle bound (padding keeps the stream from going
/// silent) and a whole exchange of `request`.
pub fn short_liveness(
    request: std::time::Duration,
) -> eidola_app_core::direct_engine::EngineLiveness {
    eidola_app_core::direct_engine::EngineLiveness {
        headers: std::time::Duration::from_secs(20),
        idle: std::time::Duration::from_secs(20),
        request,
    }
}

/// An engine catalog serving [`FAKE_WEIGHTS`] (a standard model with a
/// window of `context_length`, tool calling, the given prompt cache), with
/// one pin bound to it and one bound to `other`'s weights if given: what
/// `AppCore::test_set_engine_catalog` takes.
pub fn engine_catalog(
    prompt_cache: Option<eidola_app_core::direct_engine::EnginePromptCache>,
    other: Option<&'static str>,
) -> eidola_app_core::direct_engine::EngineCatalog {
    use eidola_app_core::direct_engine::{EngineCatalog, EngineModel, EnginePin};
    let model = |sha256: &'static str| EngineModel {
        sha256,
        architecture: "Qwen35Dense2B",
        context_length: 32_768,
        max_output_tokens: Some(4_096),
        output_budget_class: "standard",
        tool_calling: true,
        reasoning: false,
        input_modalities: &["text"],
        output_modalities: &["text"],
        prompt_cache,
    };
    let pin = |measurement: u8, host_data: u8| tinfoil_verifier::AllowedMeasurement {
        platform: tinfoil_verifier::PlatformMeasurement::SevSnp(tinfoil_verifier::SevSnpPin {
            measurement: hex::encode([measurement; 48]),
            host_data: hex::encode([host_data; 32]),
            guest_policy: format!("{:#x}", tinfoil_shim_mock::MOCK_GUEST_POLICY),
        }),
        expected_gpus: None,
    };
    let mut catalog = EngineCatalog {
        models: vec![model(FAKE_WEIGHTS)],
        pins: vec![EnginePin {
            weights_sha256: FAKE_WEIGHTS.to_string(),
            pin: pin(0x5a, 0x6b),
        }],
    };
    if let Some(other) = other {
        catalog.models.push(model(other));
        catalog.pins.push(EnginePin {
            weights_sha256: other.to_string(),
            pin: pin(0x7c, 0x8d),
        });
    }
    catalog
}

/// The model catalog's row for [`FAKE_WEIGHTS`] (tagged [`FAKE_TAG`]), so a
/// selection can name it by tag, as `AppCore::test_set_model_catalog` takes.
pub fn fake_model_catalog() -> &'static [eidola_app_core::model_catalog::CatalogRow] {
    use eidola_app_core::model_catalog::{CatalogRow, Lifecycle};
    Box::leak(Box::new([
        CatalogRow {
            sha256: FAKE_WEIGHTS,
            tags: &[FAKE_TAG],
            name: "A fake engine model",
            repo: "fake/fake",
            revision: "0000000000000000000000000000000000000000",
            files: &[],
            lifecycle: Lifecycle::Current,
        },
        CatalogRow {
            sha256: OTHER_WEIGHTS,
            tags: &["another-model"],
            name: "Another model",
            repo: "fake/other",
            revision: "0000000000000000000000000000000000000000",
            files: &[],
            lifecycle: Lifecycle::Current,
        },
    ]))
}

/// Weights [`fake_model_catalog`] lists beside [`FAKE_WEIGHTS`], which the
/// fake node does not serve.
pub const OTHER_WEIGHTS: &str = "d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4";

/// The direct engine [`core_with_engine`] adds.
pub const ENGINE_ID: &str = "node";

/// [`FAKE_TAG`] at the engine [`core_with_engine`] adds.
pub fn engine_model() -> String {
    format!("{FAKE_TAG}@{ENGINE_ID}")
}

/// A fake node and a core with a direct engine reaching it: the plain-HTTP
/// test client (no attestation), the engine catalog `catalog` and the model
/// catalog's row for [`FAKE_WEIGHTS`], the engine added through the
/// registry's door at the node's URL, and its token set.
pub fn core_with_engine(
    config: NodeConfig,
    catalog: eidola_app_core::direct_engine::EngineCatalog,
) -> (FakeNode, eidola_app_core::AppCore, tempfile::TempDir) {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().expect("tempdir");
    let core = eidola_app_core::AppCore::with_test_http_client(
        dir.path().to_path_buf(),
        dir.path().join("data"),
        super::test_client(),
    )
    .expect("open core");
    core.test_set_model_catalog(fake_model_catalog());
    core.test_set_engine_catalog(catalog);
    let node = core.runtime().block_on(start(config));
    add_engine(&core, &node.base_url);
    core.runtime()
        .block_on(core.set_engine_token(ENGINE_ID, FAKE_TOKEN.to_string()))
        .expect("set the token");
    (node, core, dir)
}

/// Add the direct engine [`ENGINE_ID`] at `base_url`.
pub fn add_engine(core: &eidola_app_core::AppCore, base_url: &str) -> eidola_app_core::BackendInfo {
    core.runtime()
        .block_on(core.add_engine_backend(eidola_app_core::NewEngineBackend {
            id: ENGINE_ID.to_string(),
            display_name: String::new(),
            base_url: base_url.to_string(),
        }))
        .expect("a direct engine is added")
}
