//! A fake Eidola inference node, for a direct engine's turns.
//!
//! Faithful where the client depends on it, and built on the node's own
//! pieces rather than a reimplementation of them: every request is parsed
//! by the node's strict request parser (`eidola_server_engine::items::
//! parse_request`), refusals use the node's status and `error.type` pairs
//! (`eidola_common::engine_protocol::error_type`), the bearer token and the
//! weights header are checked as the node checks them, and the answer is the
//! node's events (`eidola_common::items::events`: deltas carrying the running
//! count, a count alone, `response.done`, `[DONE]`) cut into frames by the
//! shared framer
//! (`eidola_common::stream_shape::Framer` at the node's
//! `engine_protocol::STREAM_CADENCE`), and every other body padded to its
//! bucket. What it does not do is run a model: each answer is the next of a
//! script. `tests/engine_direct.rs` drives the real node.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use eidola_common::engine_protocol::{STREAM_CADENCE, WEIGHTS_HEADER, error_type};
use eidola_common::items::events::{Event, IncompleteReason, StartedItem, Status, Usage};
use eidola_common::items::{Item, Phase};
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

/// One answer the node gives a request.
#[derive(Clone, Debug)]
pub enum NodeReply {
    /// An answer that says `content`.
    Text(String),
    /// An answer that says `content` and stops at its limit, continuable.
    AtItsLimit(String),
    /// A tool call.
    ToolCall { name: String, arguments: String },
    /// Some content, then the connection closes before `response.done` or
    /// `[DONE]`.
    CutShort,
    /// Some content and `response.done`, then the body ends cleanly without
    /// `[DONE]`: a stream a lenient reader would take as whole.
    EndsAfterDone,
    /// Some content, then `event: error` with this `error.type`.
    ErrorEvent(&'static str),
    /// Refused with this status and `error.type`, before any stream.
    Refuse(u16, &'static str),
    /// `response.created`, then padding frames on every tick for ever and no
    /// progress: a node whose engine stopped while its runtime lives.
    PadForever,
}

impl NodeReply {
    pub fn text(content: &str) -> Self {
        NodeReply::Text(content.to_string())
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

    /// The requests for an answer received.
    pub fn asked(&self) -> Vec<Received> {
        self.received()
            .into_iter()
            .filter(|r| r.path == super::items::PATH)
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
    if request.path != super::items::PATH {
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
    let answer_of =
        match eidola_server_engine::items::parse_request(&request.body, &config.model_id) {
            Ok((_, answer_of)) => answer_of,
            Err(e) => {
                refused.lock().unwrap().push(e.to_string());
                return refuse(&mut stream, 400, e.error_type()).await;
            }
        };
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
    stream_reply(&mut stream, &config.weights, reply, answer_of.continued).await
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

/// What a node's prompt always is here.
const INPUT_TOKENS: u32 = 12;

const HEAD: &str = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                    transfer-encoding: chunked\r\nconnection: close\r\n\r\n";

fn push(framer: &mut Framer, event: &Event) {
    framer.push(&StreamEvent::Json(serde_json::to_string(event).unwrap()));
}

fn created(weights: &str) -> Event {
    Event::Created {
        id: "resp_fake".into(),
        model: format!("sha256:{weights}"),
        input_tokens: INPUT_TOKENS,
        cached_tokens: 0,
    }
}

async fn write_frame(stream: &mut TcpStream, framer: &mut Framer) -> std::io::Result<()> {
    let frame = framer.frame();
    stream
        .write_all(format!("{:x}\r\n", frame.len()).as_bytes())
        .await?;
    stream.write_all(&frame).await?;
    stream.write_all(b"\r\n").await
}

async fn stream_reply(
    stream: &mut TcpStream,
    weights: &str,
    reply: NodeReply,
    continued: Option<Item>,
) -> std::io::Result<()> {
    stream.write_all(HEAD.as_bytes()).await?;
    let mut framer = Framer::new(STREAM_CADENCE);
    push(&mut framer, &created(weights));
    let (item, text, phase) = match &reply {
        NodeReply::ToolCall { name, arguments } => (
            StartedItem::FunctionCall {
                call_id: "call_fake".into(),
                name: name.clone(),
                namespace: None,
            },
            arguments.as_str(),
            None,
        ),
        NodeReply::Text(text) | NodeReply::AtItsLimit(text) => (
            StartedItem::Message { phase: None },
            text.as_str(),
            Some(Phase::FinalAnswer),
        ),
        NodeReply::CutShort | NodeReply::ErrorEvent(_) => (
            StartedItem::Message { phase: None },
            "a partial answer",
            None,
        ),
        NodeReply::EndsAfterDone => (
            StartedItem::Message { phase: None },
            "an answer",
            Some(Phase::FinalAnswer),
        ),
        NodeReply::Refuse(..) | NodeReply::PadForever => {
            unreachable!("answered before any stream")
        }
    };
    assert!(
        continued.is_none() || matches!(continued, Some(Item::Message { .. })),
        "only a message is continued here"
    );
    push(&mut framer, &Event::ItemStarted { index: 0, item });
    for (sent, piece) in text.split_inclusive(' ').enumerate() {
        let delta = Event::ItemDelta {
            index: 0,
            delta: piece.into(),
            output_tokens: Some(sent as u32 + 1),
        };
        push(&mut framer, &delta);
    }
    if let NodeReply::ErrorEvent(kind) = reply {
        framer.push(&StreamEvent::Error(
            serde_json::json!({ "error": { "message": "failed", "type": kind, "code": null } })
                .to_string(),
        ));
    } else {
        // The count alone, as a node sends it between deltas.
        push(&mut framer, &Event::Usage { output_tokens: 9 });
        if !matches!(reply, NodeReply::CutShort) {
            let cut = matches!(reply, NodeReply::AtItsLimit(_));
            push(&mut framer, &Event::ItemDone { index: 0, phase });
            push(
                &mut framer,
                &Event::Done {
                    status: if cut {
                        Status::Incomplete
                    } else {
                        Status::Completed
                    },
                    reason: cut.then_some(IncompleteReason::MaxOutputTokens),
                    usage: Usage {
                        input_tokens: INPUT_TOKENS,
                        cached_tokens: 0,
                        output_tokens: 9,
                        reasoning_tokens: 0,
                    },
                    continuable: cut.then_some(true),
                    replay: None,
                },
            );
            if !matches!(reply, NodeReply::EndsAfterDone) {
                framer.push(&StreamEvent::Done);
            }
        }
    }
    loop {
        write_frame(stream, &mut framer).await?;
        if framer.backlog() == 0 {
            break;
        }
    }
    if matches!(reply, NodeReply::CutShort) {
        // Not the chunked terminator: the stream is cut.
        return stream.shutdown().await;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.shutdown().await
}

/// `response.created`, then a padding frame every few milliseconds until the
/// connection goes.
async fn pad_forever(stream: &mut TcpStream, weights: &str) -> std::io::Result<()> {
    stream.write_all(HEAD.as_bytes()).await?;
    let mut framer = Framer::new(STREAM_CADENCE);
    push(&mut framer, &created(weights));
    loop {
        write_frame(stream, &mut framer).await?;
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
