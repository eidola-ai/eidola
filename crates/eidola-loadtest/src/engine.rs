//! A mock inference node: the node's HTTP surface (`/healthz`,
//! `/v1/engine/info`, streamed `/v1/chat/completions`) with synthetic output
//! at a fixed token rate, behind an in-process attestation shim whose
//! measurement and deployment are the development gateway's
//! (`engine_router::local`). It lets the gateway's paid path run at load
//! without model weights or a GPU; what it costs the gateway is the real
//! cost, and what it costs a node is not modelled beyond admission.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::Router;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use eidola_common::engine_protocol::{STREAM_CADENCE, WEIGHTS_HEADER, error_type as kind};
use eidola_common::stream_shape::{Framer, StreamEvent, pad_body};
use tinfoil_shim_mock::{RunningShim, ShimConfig};
use tokio::sync::Semaphore;

/// The development gateway's pinned launch measurement and deployment
/// (`eidola_server_gateway::engine_router::local`).
const MEASUREMENT: [u8; 48] = [0x31; 48];
const HOST_DATA: [u8; 32] = [0x42; 32];
pub const DEPLOYMENT: &str = "4242424242424242424242424242424242424242424242424242424242424242";

/// The catalog row the development gateway serves; its weights hash is the
/// model's id on every side.
const CATALOG_PATH: &str = "models/qwen/qwen3.5-2b.toml";
const CATALOG_ROW: &[u8] = include_bytes!("../../../models/qwen/qwen3.5-2b.toml");

/// The weights hash of the one model the development gateway routes.
pub fn served_weights() -> String {
    served_row().sha256
}

fn served_row() -> eidola_common::model_catalog::Row {
    eidola_common::model_catalog::parse(CATALOG_PATH, CATALOG_ROW).expect("the catalog row parses")
}

/// How the mock node behaves.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    /// Output tokens a second per stream.
    pub tokens_per_second: u32,
    /// Prompt tokens prefilled a second per stream, before the first token.
    pub prefill_tokens_per_second: u32,
    /// Requests admitted at once; past this the node refuses `overloaded`
    /// before admission, as a node with every permit taken does.
    pub max_requests: usize,
}

struct EngineState {
    token: String,
    weights: String,
    context_length: u64,
    config: EngineConfig,
    permits: Arc<Semaphore>,
    refused: AtomicU64,
    served: AtomicU64,
}

/// A mock node behind its shim.
pub struct MockEngine {
    state: Arc<EngineState>,
    _shim: RunningShim,
    server: tokio::task::JoinHandle<()>,
    pub base_url: String,
    pub cert_dir: PathBuf,
}

impl MockEngine {
    /// Requests refused for capacity, and requests answered.
    pub fn counts(&self) -> (u64, u64) {
        (
            self.state.refused.load(Ordering::Relaxed),
            self.state.served.load(Ordering::Relaxed),
        )
    }
}

impl Drop for MockEngine {
    fn drop(&mut self) {
        self.server.abort();
    }
}

/// Start a node answering to `token`, its shim's roots kept in `cert_dir`
/// (the development gateway's `DEV_ENGINE_CERT_DIR`).
pub async fn start(
    token: &str,
    config: EngineConfig,
    cert_dir: &Path,
) -> Result<MockEngine, Box<dyn std::error::Error + Send + Sync>> {
    tinfoil_shim_mock::ensure_persistent_material(cert_dir)?;
    let state = Arc::new(EngineState {
        token: format!("Bearer {token}"),
        weights: served_weights(),
        context_length: served_row().context_length,
        config,
        permits: Arc::new(Semaphore::new(config.max_requests)),
        refused: AtomicU64::new(0),
        served: AtomicU64::new(0),
    });
    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/engine/info", get(info))
        .route("/v1/chat/completions", post(chat))
        .layer(axum::extract::DefaultBodyLimit::max(
            eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES,
        ))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let shim = tinfoil_shim_mock::start(ShimConfig {
        upstream_url: format!("http://{addr}"),
        listen_addr: "127.0.0.1:0".parse()?,
        measurement: MEASUREMENT.to_vec(),
        host_data: HOST_DATA,
        cert_dir: cert_dir.to_path_buf(),
        gpus: 0,
        extra_tls_names: Vec::new(),
        misbind: None,
    })
    .await?;
    Ok(MockEngine {
        base_url: format!("https://127.0.0.1:{}", shim.local_addr.port()),
        cert_dir: cert_dir.to_path_buf(),
        state,
        _shim: shim,
        server,
    })
}

fn padded(status: StatusCode, content_type: &'static str, body: Vec<u8>) -> Response {
    (
        status,
        [(axum::http::header::CONTENT_TYPE, content_type)],
        pad_body(body),
    )
        .into_response()
}

fn error(status: StatusCode, error_type: &str) -> Response {
    let body = serde_json::json!({
        "error": {"message": "refused", "type": error_type, "code": null}
    });
    padded(status, "application/json", body.to_string().into_bytes())
}

fn authorized(state: &EngineState, headers: &HeaderMap) -> bool {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == state.token)
}

async fn healthz() -> Response {
    padded(
        StatusCode::OK,
        "text/plain",
        b"ok; weights-storage=dev-writable".to_vec(),
    )
}

async fn info(State(state): State<Arc<EngineState>>, headers: HeaderMap) -> Response {
    if !authorized(&state, &headers) {
        return error(StatusCode::UNAUTHORIZED, kind::AUTHENTICATION_ERROR);
    }
    let body = serde_json::json!({
        "model": state.weights,
        "weights_sha256": state.weights,
        "weights_storage": "dev-writable",
        "build": {"crate": "eidola-loadtest", "git_sha": null},
        "executor": "mock",
        "device": null,
    });
    padded(
        StatusCode::OK,
        "application/json",
        body.to_string().into_bytes(),
    )
}

fn chunk(
    model: &str,
    delta: serde_json::Value,
    finish: Option<&str>,
    usage: serde_json::Value,
) -> StreamEvent {
    let choices = if delta.is_null() {
        serde_json::json!([])
    } else {
        serde_json::json!([{"index": 0, "delta": delta, "finish_reason": finish}])
    };
    StreamEvent::Json(
        serde_json::json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": choices,
            "usage": usage,
        })
        .to_string(),
    )
}

fn usage(prompt: u64, completion: u64) -> serde_json::Value {
    serde_json::json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0},
    })
}

async fn chat(
    State(state): State<Arc<EngineState>>,
    headers: HeaderMap,
    body: bytes::Bytes,
) -> Response {
    if !authorized(&state, &headers) {
        return error(StatusCode::UNAUTHORIZED, kind::AUTHENTICATION_ERROR);
    }
    let weights_ok = headers
        .get(WEIGHTS_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case(&state.weights));
    if !weights_ok {
        return error(StatusCode::PRECONDITION_FAILED, kind::WEIGHTS_HASH_MISMATCH);
    }
    let Ok(permit) = state.permits.clone().try_acquire_owned() else {
        state.refused.fetch_add(1, Ordering::Relaxed);
        return error(StatusCode::SERVICE_UNAVAILABLE, kind::OVERLOADED);
    };
    let Ok(request) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return error(StatusCode::BAD_REQUEST, kind::INVALID_REQUEST);
    };
    if request["stream"] != true || request["stream_options"]["include_usage"] != true {
        return error(StatusCode::BAD_REQUEST, kind::INVALID_REQUEST);
    }
    state.served.fetch_add(1, Ordering::Relaxed);
    // About four bytes of message text a token, at most the model's
    // context: enough for a running count the gateway prices and clamps to
    // the request's own bounds. A real node refuses a prompt past its
    // context; this one prefills a context's worth.
    let prompt = (body.len() as u64 / 4).clamp(1, state.context_length);
    let output = request["max_completion_tokens"]
        .as_u64()
        .unwrap_or(16)
        .max(1);
    let model = request["model"].as_str().unwrap_or_default().to_string();
    let config = state.config;

    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);
    tokio::spawn(async move {
        let _permit = permit;
        let first = tx
            .send(chunk(
                &model,
                serde_json::json!({"role": "assistant", "content": ""}),
                None,
                usage(prompt, 0),
            ))
            .await;
        if first.is_err() {
            return;
        }
        let prefill = Duration::from_secs_f64(
            prompt as f64 / f64::from(config.prefill_tokens_per_second.max(1)),
        );
        tokio::time::sleep(prefill).await;
        let step = Duration::from_secs_f64(1.0 / f64::from(config.tokens_per_second.max(1)));
        let mut tick = tokio::time::interval(step);
        for generated in 1..=output {
            tick.tick().await;
            let delta = serde_json::json!({"content": " lorem"});
            if tx
                .send(chunk(&model, delta, None, usage(prompt, generated)))
                .await
                .is_err()
            {
                return;
            }
        }
        let _ = tx
            .send(chunk(
                &model,
                serde_json::json!({}),
                Some("length"),
                usage(prompt, output),
            ))
            .await;
        let _ = tx
            .send(chunk(
                &model,
                serde_json::Value::Null,
                None,
                usage(prompt, output),
            ))
            .await;
        let _ = tx.send(StreamEvent::Done).await;
    });

    // Frames of the node's size on the node's tick, from the moment the
    // response opens until the frame carrying `[DONE]`.
    let interval = tokio::time::interval(STREAM_CADENCE.tick());
    let body = futures_util::stream::unfold(
        (rx, Framer::new(STREAM_CADENCE), interval, false),
        |(mut rx, mut framer, mut interval, mut closed)| async move {
            if framer.backlog() == 0 && (framer.done() || closed) {
                return None;
            }
            interval.tick().await;
            loop {
                match rx.try_recv() {
                    Ok(event) => framer.push(&event),
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                        closed = true;
                        break;
                    }
                }
            }
            Some((
                Ok::<_, std::convert::Infallible>(bytes::Bytes::from(framer.frame())),
                (rx, framer, interval, closed),
            ))
        },
    );
    (
        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
        axum::body::Body::from_stream(body),
    )
        .into_response()
}
