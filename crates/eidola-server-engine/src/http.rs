//! The HTTP surface: plain HTTP behind the enclave's TLS/attestation shim.
//!
//! | Route | Auth | Purpose |
//! |---|---|---|
//! | `POST /v1/responses` | gateway token + weights hash | a list of items, answered as a stream of them |
//! | `POST /v1/chat/completions` | gateway token + weights hash | the strict chat subset, answered as a stream |
//! | `GET /v1/engine/info` | gateway token | model id, weights hash, build, executor, device, instance id |
//! | `GET /health/live` | none | engine thread health |
//! | `GET /health/ready` | none | model loaded, engine healthy, not draining |
//! | `GET /healthz` | none | gateway probe with storage mode; `503 draining` while draining |
//!
//! Either request is refused, in this order and before anything is computed: a missing
//! or wrong gateway token; a missing or different `X-Eidola-Weights-Sha256` (checked
//! before the body is read); a draining node or a full admission bound (checked before
//! the body is read, `crate::drain`); a
//! body that is too large, malformed, outside the subset, or for another model. Only then
//! is the prompt rendered, tokenized and submitted. A request
//! that declares a cached prefix (`cached_prefix`) is refused with `409` after that, and
//! before anything of it is computed: `prompt_budget_exceeded` when its prompt has more
//! tokens than the declaration allows, `cached_prefix_missing` when the engine's prefix
//! cache does not hold the declared prefix under its key at admission. Its response is
//! not opened until the engine has admitted it, so both are plain HTTP errors; a request
//! that declares nothing opens its response as soon as the engine accepts it.
//!
//! **Every response is shaped** (`eidola_common::stream_shape`): a chat answer, always a
//! stream, is written as frames of one size at [`STREAM_CADENCE`] from the moment it
//! opens, and every other one, refusals included, is padded to a size bucket ([`shape_response`],
//! around every route). The host and the network between this node and the gateway see
//! how long a response ran and a padded one's bucket, not the size or timing of its
//! steps.
//!
//! **A finished answer to `/v1/responses` may be checked** (`crate::replay`) before its
//! `response.done` is written: after the engine is done with it, while its frames go on
//! being written, and for [`crate::replay::CHECK_LIMIT`] at most.
//!
//! **Memory is bounded at every stage.** A request takes an admission permit
//! (`AppState::admission`, `MAX_REQUESTS` of them) before its first body byte is read,
//! and keeps it until its last token; with none free it is refused at once
//! (`overloaded`), unread. It then waits for a preparation slot
//! (`AppState::preparing`, `eidola_common::engine_deployment::preparation_slots`), which
//! it holds while its body (at most [`MAX_BODY_BYTES`]) is read and parsed and its prompt
//! rendered and tokenized, and gives back once it is prepared: at most that many bodies,
//! parses and preparations exist at once, and every other admitted request holds only
//! what a prepared request keeps (`eidola_common::engine_deployment::live_request_bytes`).
//! A request waits for a preparation slot holding only its permit and its connection, so
//! the waiters are bounded by the admission bound; a body that has not arrived within
//! [`BODY_READ_DEADLINE`] of its slot is refused, so a stalled upload holds a slot for
//! that long at most.
//!
//! **A caller that goes away releases its permit within one engine step**: the connection's
//! end drops the response, whose guard cancels the request in the engine, and the permit
//! comes back once the engine has dropped it between steps (`worker`). One that keeps its
//! connection open but stops reading stops the engine within `worker::EVENT_BUFFER` steps,
//! and its connection fails once the node's writes to it have stalled for
//! [`WRITE_STALL_DEADLINE`] ([`Listener`]), with the same effect. A caller that leaves
//! while waiting for a preparation slot is noticed once its whole body has been read off
//! the connection (a short one with the head, a long one only once it has a slot): until
//! then it holds its permit and nothing more, and it never reaches the engine.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};

use axum::Router;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use eidola_common::engine_protocol::DeclaredPrefixRefusal;
use eidola_common::engine_protocol::STREAM_CADENCE;
use eidola_common::items::Item;
use eidola_common::items::events::{Event, IncompleteReason, Status, Usage};
use eidola_common::stream_shape::{Framer, StreamEvent, pad_body};
use eidola_engine::engine::{FinishReason, SubmitError};
use eidola_engine::secret::SaltDeriver;
use eidola_engine_chat::{ChatDelta, FinishReason as DecodedFinish};
use futures_util::stream::Stream;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::TryRecvError;
use tokio::time::{Interval, MissedTickBehavior};

use crate::api::{self, ValidRequest};
use crate::auth::CallerTokens;
use crate::config::WeightsStorage;
use crate::drain::Drain;
use crate::error::ApiError;
use crate::items::{self, Answer};
use crate::model::LoadedModel;
use crate::pipeline::{self, Decoder, Prepared};
use crate::replay::{Check, Checked};
use crate::worker::{Admission, EngineHandle, Output, Refused, RequestGuard};

/// The request header carrying the weights hash the gateway expects.
pub const WEIGHTS_HEADER: &str = eidola_common::engine_protocol::WEIGHTS_HEADER;

/// Largest accepted request body.
pub const MAX_BODY_BYTES: usize = eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES;

/// The device an executor runs on, as `/v1/engine/info` reports it: the hardware and
/// the kernel image, nothing about any request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReport {
    /// The driver's device name (`NVIDIA B300 SXM6 AC`).
    pub name: String,
    /// `major.minor`.
    pub compute_capability: String,
    /// The kernel image the device runs (`sm_103a`), when the build has one for it.
    pub image: Option<&'static str>,
    pub sm_count: u32,
    pub memory_bytes: u64,
}

/// Shared state of every handler.
pub struct AppState {
    pub model_id: String,
    pub executor: &'static str,
    /// The executor's device; `None` for the CPU executor.
    pub device: Option<DeviceReport>,
    pub max_model_len: u32,
    pub model: Arc<LoadedModel>,
    pub token: CallerTokens,
    pub salts: SaltDeriver,
    pub engine: EngineHandle,
    pub admission: Arc<Admission>,
    /// The preparation slots: requests whose body is being read or parsed, or whose
    /// prompt is being rendered and tokenized (module docs).
    pub preparing: Arc<tokio::sync::Semaphore>,
    /// The answers being checked (`crate::replay`).
    pub checks: Arc<tokio::sync::Semaphore>,
    /// The graceful shutdown's state, over `admission`.
    pub drain: Arc<Drain>,
    /// How long a body may take to arrive once its preparation slot is held.
    pub body_read_deadline: std::time::Duration,
    /// Requests refused `overloaded` (no admission permit free), since boot.
    pub overloaded: AtomicU64,
    /// Requests answered with `engine_unavailable` or an internal error before any
    /// stream opened, since boot.
    pub failed: AtomicU64,
    /// Streams that ended with an error event, since boot.
    pub streams_failed: AtomicU64,
}

impl AppState {
    fn refuse_overloaded(&self) -> ApiError {
        self.overloaded.fetch_add(1, Ordering::Relaxed);
        ApiError::Overloaded
    }
}

/// The most event bytes a streamed response holds waiting for frames before it stops
/// taking the engine's output.
///
/// A stream reads the engine's output for it once a tick, so this is what the request
/// holds when the engine runs faster than [`STREAM_CADENCE`] carries: five seconds of
/// frames, which bounds the latency it queues, and memory per stream rather than the
/// whole answer. Past it the request's event buffer fills, and the engine cuts it off as
/// it cuts off a reader that has stopped (`worker::EVENT_BUFFER`). One event larger than
/// this on its own (a long call's arguments, given out when it closes) is still taken,
/// and cut across frames; the host sizing counts it with the output it carries
/// (`eidola_common::architecture::Shape::output_bytes_per_token`, measured with the
/// chunks encoded and queued by `tests/live_memory.rs`).
pub const STREAM_BACKLOG_BYTES: usize = 1 << 20;

/// How long a request's body may take to arrive once it holds a preparation slot. The
/// gateway forwards a body it already holds whole, so a legitimate one arrives in well
/// under this; an upload that stalls past it is refused as a broken upload (400) and
/// gives its slot to the requests waiting for one.
pub const BODY_READ_DEADLINE: std::time::Duration = std::time::Duration::from_secs(60);

/// How long a connection may leave what the node has written to it unaccepted
/// ([`Listener`]). A stream writes a frame every tick, so a reader that stops reading
/// stalls the node's writes within a few socket buffers; past this the connection
/// fails, which drops its response and with it the request's guard and admission permit.
/// The gateway gives up on a node that sends nothing for as long
/// (`eidola_server_gateway::engine_router::STREAM_IDLE_LIMIT`).
pub const WRITE_STALL_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

/// The node's listener: TCP, with every connection's writes under a stall deadline
/// ([`WriteDeadline`]).
///
/// Without one a caller that keeps its connection open but stops reading would pin its
/// request's admission permit, and the output buffered for it, for as long as it liked:
/// the engine stops computing for a reader whose buffer is full (`worker::EVENT_BUFFER`),
/// but the response that holds the request's guard lives until the connection ends.
pub struct Listener {
    tcp: tokio::net::TcpListener,
    write_stall: std::time::Duration,
}

impl Listener {
    pub fn new(tcp: tokio::net::TcpListener, write_stall: std::time::Duration) -> Self {
        Listener { tcp, write_stall }
    }
}

impl axum::serve::Listener for Listener {
    type Io = WriteDeadline<tokio::net::TcpStream>;
    type Addr = std::net::SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        let (io, addr) = axum::serve::Listener::accept(&mut self.tcp).await;
        (WriteDeadline::new(io, self.write_stall), addr)
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.tcp.local_addr()
    }
}

/// A connection whose output must be accepted within `limit` once the peer stops taking
/// it: from the first write it refuses (`Pending`) until a flush completes (everything
/// handed to it accepted), at most `limit` may pass, or the write fails with `TimedOut`.
/// A slow reader passes as long as it empties the server's write buffer within each
/// `limit`.
pub struct WriteDeadline<S> {
    io: S,
    limit: std::time::Duration,
    stalled: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<S> WriteDeadline<S> {
    pub fn new(io: S, limit: std::time::Duration) -> Self {
        WriteDeadline {
            io,
            limit,
            stalled: None,
        }
    }

    fn written<T>(
        &mut self,
        cx: &mut Context<'_>,
        polled: Poll<std::io::Result<T>>,
    ) -> Poll<std::io::Result<T>> {
        if polled.is_ready() {
            return polled;
        }
        let limit = self.limit;
        let stalled = self
            .stalled
            .get_or_insert_with(|| Box::pin(tokio::time::sleep(limit)));
        match stalled.as_mut().poll(cx) {
            Poll::Ready(()) => Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "the peer stopped reading",
            ))),
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<S: tokio::io::AsyncRead + Unpin> tokio::io::AsyncRead for WriteDeadline<S> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_read(cx, buf)
    }
}

impl<S: tokio::io::AsyncWrite + Unpin> tokio::io::AsyncWrite for WriteDeadline<S> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_write(cx, buf);
        this.written(cx, polled)
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_write_vectored(cx, bufs);
        this.written(cx, polled)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_flush(cx);
        if matches!(polled, Poll::Ready(Ok(()))) {
            this.stalled = None;
        }
        this.written(cx, polled)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        let this = self.get_mut();
        let polled = Pin::new(&mut this.io).poll_shutdown(cx);
        this.written(cx, polled)
    }
}

/// The node's router, every response shaped ([`shape_response`]).
pub fn router(state: Arc<AppState>) -> Router {
    let authenticated = Router::new()
        .route("/v1/responses", post(responses))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/engine/info", get(engine_info))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_gateway,
        ));
    Router::new()
        .route("/health/live", get(health_live))
        .route("/health/ready", get(health_ready))
        .route("/healthz", get(healthz))
        .merge(authenticated)
        .with_state(state)
        .layer(middleware::from_fn(shape_response))
}

/// Every response but a stream (which its frames shape), padded with trailing spaces to
/// its size bucket (`eidola_common::stream_shape::body_bucket`), with a matching
/// `Content-Length`. Around every route and the fallback, so it covers what no handler
/// sees too: an authentication refusal, a 404, a 405. Trailing whitespace leaves a JSON
/// body's value unchanged; the gateway reads `/healthz` without it.
async fn shape_response(request: Request, next: Next) -> Response {
    let response = next.run(request).await;
    let status = response.status();
    let stream = response
        .headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
    if stream
        || status.is_informational()
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
    {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(bytes) => bytes.to_vec(),
        // Every body here is in memory; one that cannot be read is a defect, answered
        // the same padded way.
        Err(_) => {
            let failed = ApiError::Internal("the response could not be read");
            parts.status = failed.status();
            parts.headers.insert(
                header::CONTENT_TYPE,
                header::HeaderValue::from_static("application/json"),
            );
            failed.to_body().to_string().into_bytes()
        }
    };
    let padded = pad_body(bytes);
    parts
        .headers
        .insert(header::CONTENT_LENGTH, padded.len().into());
    Response::from_parts(parts, axum::body::Body::from(padded))
}

async fn require_gateway(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let auth = request
        .headers()
        .get(header::AUTHORIZATION)
        .map(|v| v.as_bytes());
    if !state.token.accepts(auth) {
        return ApiError::Unauthorized.into_response();
    }
    next.run(request).await
}

// The listener opens only after the verified model and executor have loaded.
// Every probe then tracks the engine watchdog, and all but liveness the drain. A busy
// node remains healthy.
async fn health_live(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    probe(&state, "ok", false)
}

async fn health_ready(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    probe(&state, "ok", true)
}

// The gateway checks this exact response against the deployment's storage mode.
async fn healthz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let ok = match state.model.storage() {
        WeightsStorage::VerifiedReadonly => "ok",
        WeightsStorage::DevWritable => "ok; weights-storage=dev-writable",
    };
    probe(&state, ok, true)
}

/// `ok`, or 503: `unavailable` for an engine that stopped, and, where `takes_work`
/// asks whether the node takes new requests, `draining` for a draining node
/// (`eidola_common::engine_protocol::HEALTH_DRAINING`).
fn probe(state: &AppState, ok: &'static str, takes_work: bool) -> Response {
    let (status, body) = if !state.engine.is_healthy() {
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable")
    } else if takes_work && state.drain.draining() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            eidola_common::engine_protocol::HEALTH_DRAINING,
        )
    } else {
        (StatusCode::OK, ok)
    };
    (status, [(header::CACHE_CONTROL, "no-store")], body).into_response()
}

/// The engine build's identity. `git_sha` is the `EIDOLA_GIT_SHA` value the build was
/// given (absent when the build was not given one); nothing is read from the build
/// environment implicitly, so the binary stays a function of its inputs.
pub fn build_info() -> Value {
    json!({
        "crate": env!("CARGO_PKG_NAME"),
        "git_sha": option_env!("EIDOLA_GIT_SHA"),
    })
}

async fn engine_info(State(state): State<Arc<AppState>>) -> Response {
    let answer = axum::Json(json!({
        "model": state.model_id,
        "weights_sha256": state.model.weights_hash(),
        "weights_storage": state.model.storage().as_str(),
        "build": build_info(),
        "executor": state.executor,
        "device": state.device.as_ref().map(|d| json!({
            "name": d.name,
            "compute_capability": d.compute_capability,
            "image": d.image,
            "sm_count": d.sm_count,
            "memory_bytes": d.memory_bytes,
        })),
        "instance_id": crate::telemetry::instance_id(),
        (eidola_common::engine_protocol::INFO_DRAINING): state.drain.draining(),
    }));
    answer.into_response()
}

fn check_weights_header(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let value = headers
        .get(WEIGHTS_HEADER)
        .ok_or(ApiError::WeightsHashRequired)?;
    let matches = value
        .to_str()
        .is_ok_and(|v| v.eq_ignore_ascii_case(state.model.weights_hash()));
    if matches {
        Ok(())
    } else {
        Err(ApiError::WeightsHashMismatch)
    }
}

async fn chat_completions(State(state): State<Arc<AppState>>, request: Request) -> Response {
    answered(state.clone(), chat(state, request)).await
}

async fn responses(State(state): State<Arc<AppState>>, request: Request) -> Response {
    answered(state.clone(), respond(state, request)).await
}

/// `answer`, a refusal counted where it is the node's own failure.
async fn answered(
    state: Arc<AppState>,
    answer: impl Future<Output = Result<Response, ApiError>>,
) -> Response {
    match answer.await {
        Ok(r) => r,
        Err(e) => {
            // Counted, never logged: a line per request would be a record of it.
            if matches!(e, ApiError::Unavailable | ApiError::Internal(_)) {
                state.failed.fetch_add(1, Ordering::Relaxed);
            }
            e.into_response()
        }
    }
}

async fn chat(state: Arc<AppState>, request: Request) -> Result<Response, ApiError> {
    let parse = |body: &[u8], model: &str| Ok((api::parse_request(body, model)?, ()));
    let Admitted { run, decoder, .. } =
        admit(state, request, "chatcmpl-", parse, |_, (), _| ()).await?;
    Ok(stream_response(ChatEvents {
        run,
        decoder,
        reported: 0,
    }))
}

async fn respond(state: Arc<AppState>, request: Request) -> Result<Response, ApiError> {
    let Admitted {
        run,
        decoder,
        declared,
        kept: (continued, checked),
    } = admit(
        state,
        request,
        "resp_",
        items::parse_request,
        |model, mut answer, prompt| {
            let continued = answer.continued.take();
            (continued, Checked::new(model, answer, prompt))
        },
    )
    .await?;
    Ok(stream_response(ItemEvents {
        run,
        decoder: Some(decoder),
        declared,
        continued,
        checked,
        answer: Answer::default(),
        reported: 0,
        ending: None,
    }))
}

/// A request in the engine, and what is kept of it to answer it by.
struct Admitted<K> {
    run: Run,
    decoder: Decoder,
    /// The tokens it declared cached.
    declared: u32,
    kept: K,
}

/// Takes `request` from its headers to the engine (module docs). `parse` reads its body,
/// and `keep` what its answer needs of it and of the ids it was rendered to; both run
/// off the async runtime.
async fn admit<A: Send + 'static, K: Send + 'static>(
    state: Arc<AppState>,
    request: Request,
    id_prefix: &str,
    parse: impl FnOnce(&[u8], &str) -> Result<(ValidRequest, A), ApiError> + Send + 'static,
    keep: impl FnOnce(&LoadedModel, A, &[u32]) -> K + Send + 'static,
) -> Result<Admitted<K>, ApiError> {
    check_weights_header(&state, request.headers())?;
    // Held from before the first body byte until the request's last token, so it bounds
    // the requests waiting for a preparation slot too. `Draining` and `Overloaded` only
    // where nothing has been read or computed: a gateway sends either to another node
    // (`eidola_common::engine_protocol::refused_before_admission`).
    let permit = state
        .admission
        .try_acquire()
        .map_err(|refused| match refused {
            Refused::Closed => state.drain.refuse(),
            Refused::Full => state.refuse_overloaded(),
        })?;
    // Held while the body is read and parsed and the prompt prepared, and no longer.
    let preparing = state
        .preparing
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| ApiError::Internal("the preparation slots are closed"))?;
    // Read through axum's own extractor, which tells a body past the limit (413) from one
    // that failed to arrive whole (a broken upload: 400).
    let mut request = request;
    axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES).apply(&mut request);
    // A body that has not arrived by the deadline is a broken upload too.
    let body = tokio::time::timeout(
        state.body_read_deadline,
        axum::body::Bytes::from_request(request, &()),
    )
    .await
    .map_err(|_| ApiError::invalid("the request body could not be read"))?
    .map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::PayloadTooLarge
        } else {
            ApiError::invalid("the request body could not be read")
        }
    })?;
    // Parsing a dense body takes long enough to stall the runtime's workers (and with
    // them every stream's tick), so it runs on the blocking pool. The permit and the
    // preparation slot go with the body and its parse and come back with the result: a
    // handler dropped meanwhile leaves the parse to finish inside both.
    let parse_state = state.clone();
    let ((req, answer), permit, preparing) = spawn_parse(permit, preparing, move || {
        let req = parse(&body, &parse_state.model_id);
        drop(body);
        req
    })
    .await
    .map_err(|_| ApiError::Internal("request parsing panicked"))??;

    let id = state.engine.next_id();
    let prep_state = state.clone();
    // The permit and the slot bound the work, so the work owns them: they move into the
    // blocking task (which runs to completion even if this handler is dropped by a
    // disconnect). The slot is released there once the request is prepared; the permit
    // comes back with the prepared request and goes on into the engine with the
    // submission, released only when the work it admitted has ended.
    let ((prepared, kept), permit) = spawn_preparation(permit, preparing, move || {
        let prepared = prepare(&prep_state, id, req)?;
        let kept = keep(&prep_state.model, answer, &prepared.request.prompt);
        Ok((prepared, kept))
    })
    .await
    .map_err(|_| ApiError::Internal("request preparation panicked"))??;
    let Prepared {
        request,
        prompt_tokens,
        output,
        stop,
        window_bound,
        declared,
    } = prepared;
    let declared_tokens = request.required_cached_tokens;

    // Past the drain's deadline nothing new reaches the engine: refused as before
    // admission, since nothing of it is computed.
    if state.drain.cutting() {
        return Err(state.drain.refuse());
    }
    let (guard, events) = state
        .engine
        .submit(request, permit)
        .map_err(|_| ApiError::Unavailable)?;
    let (guard, events) =
        await_admission(guard, events, prompt_tokens, declared, &state.drain).await?;

    let response = ResponseMeta {
        id: pipeline::random_id(id_prefix),
        created: unix_now(),
        model: state.model_id.clone(),
        prompt_tokens,
    };
    let call_prefix = pipeline::random_id("call_");
    let decoder =
        Decoder::new(state.model.clone(), output, stop, call_prefix).window_bound(window_bound);
    let run = Run {
        state,
        guard,
        events,
        response,
        cached_prompt_tokens: 0,
    };
    Ok(Admitted {
        run,
        decoder,
        declared: declared_tokens,
        kept,
    })
}

/// Waits for the engine to accept a submitted request and, when the request declares a
/// cached prefix, to admit it. Terminal refusals and engine failure mark `guard` finished
/// so dropping it sends no redundant cancel; dropping this future before the engine
/// answers leaves `guard` armed so the engine cancels the request. A declared request
/// the drain's deadline finds still waiting for admission, nothing of it computed, is
/// refused `draining` and cancelled.
async fn await_admission(
    mut guard: RequestGuard,
    mut events: mpsc::Receiver<Output>,
    prompt_tokens: u32,
    declared: bool,
    drain: &Drain,
) -> Result<(RequestGuard, mpsc::Receiver<Output>), ApiError> {
    match events.recv().await {
        Some(Output::Accepted) => {}
        Some(Output::Rejected(e)) => {
            guard.finished();
            return Err(submit_error(e, prompt_tokens));
        }
        Some(Output::Failed) | None => {
            guard.finished();
            return Err(ApiError::Unavailable);
        }
        Some(_) => return Err(ApiError::Unavailable),
    }
    // A declared cached prefix is refused at admission, which can be after the
    // submission was accepted: the response opens only once the engine has admitted the
    // request, so that refusal is a plain HTTP error too.
    if declared {
        let admitted = tokio::select! {
            biased;
            admitted = events.recv() => admitted,
            () = drain.cut() => return Err(drain.refuse()),
        };
        match admitted {
            Some(Output::Admitted) => {}
            Some(Output::Tokens {
                finish: Some(FinishReason::CachedPrefixMissing),
                ..
            }) => {
                guard.finished();
                return Err(ApiError::DeclaredPrefix(DeclaredPrefixRefusal::Missing));
            }
            Some(Output::Failed) | None => {
                guard.finished();
                return Err(ApiError::Unavailable);
            }
            Some(_) => return Err(ApiError::Internal("unexpected engine message")),
        }
    }
    Ok((guard, events))
}

/// The blocking parse owns its admission permit and its preparation slot, including when
/// its caller drops the join handle. Success returns both with the parsed value so they
/// move on to preparation; refusal or an abandoned result releases both once the parse
/// finishes.
fn spawn_parse<T: Send + 'static>(
    permit: crate::worker::Permit,
    preparing: tokio::sync::OwnedSemaphorePermit,
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> tokio::task::JoinHandle<
    Result<(T, crate::worker::Permit, tokio::sync::OwnedSemaphorePermit), ApiError>,
> {
    tokio::task::spawn_blocking(move || {
        let parsed = work();
        parsed.map(|parsed| (parsed, permit, preparing))
    })
}

/// The blocking work owns its admission permit and its preparation slot, including when
/// its caller drops the join handle. The slot is released as soon as the work finishes.
/// Success returns the permit with the prepared value; refusal or an abandoned result
/// releases it when the work finishes.
fn spawn_preparation<T: Send + 'static>(
    permit: crate::worker::Permit,
    preparing: tokio::sync::OwnedSemaphorePermit,
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> tokio::task::JoinHandle<Result<(T, crate::worker::Permit), ApiError>> {
    tokio::task::spawn_blocking(move || {
        let prepared = work();
        drop(preparing);
        prepared.map(|prepared| (prepared, permit))
    })
}

fn prepare(state: &AppState, id: u64, req: ValidRequest) -> Result<Prepared, ApiError> {
    pipeline::prepare(&state.model, &state.salts, state.max_model_len, id, req)
}

fn submit_error(e: SubmitError, prompt_tokens: u32) -> ApiError {
    match e {
        SubmitError::TooLong | SubmitError::ExceedsCapacity => ApiError::ContextLengthExceeded(
            format!("the prompt ({prompt_tokens} tokens) does not fit this node"),
        ),
        SubmitError::EmptyPrompt => ApiError::invalid("the prompt is empty"),
        SubmitError::ZeroMaxTokens => ApiError::invalid("the output limit must be at least 1"),
        // The requirement reaches the final prompt token, which is always recomputed: the
        // cache can never hold it.
        SubmitError::UnsatisfiablePrefix => {
            ApiError::DeclaredPrefix(DeclaredPrefixRefusal::Missing)
        }
        SubmitError::InvalidToken | SubmitError::DuplicateId | SubmitError::InvalidSpans => {
            ApiError::Internal("the engine refused the request")
        }
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// What every chunk of one response names.
pub struct ResponseMeta {
    pub id: String,
    pub created: u64,
    pub model: String,
    pub prompt_tokens: u32,
}

/// One admitted request in flight.
struct Run {
    /// Held for the life of the request, so the node it runs in outlives it; and
    /// where a stream that fails is counted.
    state: Arc<AppState>,
    guard: RequestGuard,
    events: mpsc::Receiver<Output>,
    response: ResponseMeta,
    cached_prompt_tokens: u32,
}

/// The decoder's `usage`, with `prompt_tokens_details.cached_tokens` and
/// `completion_tokens_details.reasoning_tokens` (`Decoder::reasoning_tokens`):
/// both informational only (nothing here prices; the gateway's charge never depends on
/// either).
fn usage(prompt_tokens: u32, decoder: &Decoder, cached: u32) -> Value {
    let completion_tokens = decoder.completion_tokens();
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": decoder.reasoning_tokens()},
    })
}

/// What reading the next engine event produced.
enum Polled {
    Step(pipeline::Step),
    Failed(ApiError),
}

impl Run {
    /// The tokens one engine event generated, and the engine's finish.
    fn take(
        &mut self,
        output: Option<Output>,
    ) -> Result<(Vec<u32>, Option<FinishReason>), ApiError> {
        match output {
            Some(Output::Tokens {
                tokens,
                cached_prompt_tokens,
                finish,
            }) => {
                if let Some(c) = cached_prompt_tokens {
                    self.cached_prompt_tokens = c;
                }
                if finish.is_some() {
                    self.guard.finished();
                }
                Ok((tokens, finish))
            }
            Some(Output::Failed) | None => {
                self.guard.finished();
                Err(ApiError::Unavailable)
            }
            Some(Output::Accepted) | Some(Output::Rejected(_)) | Some(Output::Admitted) => {
                Err(ApiError::Internal("unexpected engine message"))
            }
        }
    }

    /// What one engine event (or the channel's end, `None`) produced.
    fn on_output(&mut self, output: Option<Output>, decoder: &mut Decoder) -> Polled {
        let step = self
            .take(output)
            .and_then(|(tokens, finish)| decoder.push(&tokens, finish));
        match step {
            Ok(step) => {
                if step.stopped_by_sequence {
                    self.guard.cancel();
                }
                Polled::Step(step)
            }
            Err(e) => Polled::Failed(e),
        }
    }

    /// Ends the response with `error`.
    fn fail(&self, error: ApiError, framer: &mut Framer) {
        // Counted, never logged: a line per stream would be a record of it.
        self.state.streams_failed.fetch_add(1, Ordering::Relaxed);
        framer.push(&StreamEvent::Error(error.to_body().to_string()));
    }

    /// Ends the stream at the drain's deadline (`crate::drain`): the request is cancelled
    /// in the engine, and the stream ends as one that reached its output limit there, a
    /// `length` ending with the final usage of what it gave out, continuable where an
    /// ending at that token would be. Output the engine made that was not yet read is
    /// neither given out nor counted.
    fn cut(&mut self, decoder: &mut Decoder) -> Output {
        self.guard.cancel();
        self.state.drain.count_cut();
        decoder.cut_short();
        Output::Tokens {
            tokens: Vec::new(),
            cached_prompt_tokens: None,
            finish: Some(FinishReason::Length),
        }
    }
}

/// A finishing choice, carrying `continuable` on a `length` ending: whether the
/// reasoning and content it gave out can be sent back as a continued final message
/// that renders exactly the text the model generated (`OutputParser::resumes_exactly`).
/// A client offers continuation only where it is `true`.
fn finish_choice(mut choice: Value, continuable: Option<bool>) -> Value {
    if let Some(c) = continuable {
        choice["continuable"] = Value::Bool(c);
    }
    choice
}

/// The chunk that gives out `delta`, with the running `usage`.
pub fn delta_event(
    r: &ResponseMeta,
    delta: &eidola_engine_chat::ChatDelta,
    usage: Value,
) -> StreamEvent {
    chunk(
        r,
        json!([{"index": 0, "delta": delta.to_openai_delta(), "finish_reason": null}]),
        Some(usage),
    )
}

fn chunk(r: &ResponseMeta, choices: Value, usage: Option<Value>) -> StreamEvent {
    let mut c = json!({
        "id": r.id,
        "object": "chat.completion.chunk",
        "created": r.created,
        "model": r.model,
        "choices": choices,
    });
    if let Some(u) = usage {
        c["usage"] = u;
    }
    StreamEvent::Json(c.to_string())
}

/// What a streamed response's events come from.
trait Source: Unpin + Send + 'static {
    fn run(&mut self) -> &mut Run;

    /// Queues the events a response opens with, before the first token is computed.
    fn open(&mut self, framer: &mut Framer);

    /// Queues the events one engine event (or the channel's end) produced.
    fn on_output(&mut self, output: Option<Output>, framer: &mut Framer);

    /// Ends the response now, short of the engine's own end.
    fn cut(&mut self, framer: &mut Framer);

    /// Whether the engine's output is over and only the response's last events are to
    /// come; queues them on `framer` once they can be.
    fn ending(&mut self, _framer: &mut Framer) -> bool {
        false
    }
}

/// The answer to an admitted request, **written in frames** ([`Shaped`]): the events go
/// into a [`Framer`], and the body is one frame of [`STREAM_CADENCE`]'s size per tick,
/// from the moment the response opens (its first event is in the first) until the frame
/// that carries the last event. A failure partway ends it with an `event: error`.
/// Dropping the stream (the client went away) drops the request's guard, which cancels
/// it in the engine.
///
/// Every event that gives out text also carries the running count of completion tokens
/// decoded so far, held-back text included, and a step that moved the count while giving
/// out nothing (a tool call still being read, a held stop prefix or partial tag, a
/// skipped special token) sends the count alone: the gateway, which bills, keeps the last
/// count it received, so a request it cuts short (its client went away, or it reached
/// its deadline) is charged for what was generated rather than for nothing or for
/// everything. The gateway forwards none of these counts but the final one.
fn stream_response(mut events: impl Source) -> Response {
    let mut framer = Framer::new(STREAM_CADENCE);
    events.open(&mut framer);
    let mut interval = tokio::time::interval(STREAM_CADENCE.tick());
    // A late tick moves the schedule rather than writing two frames back to back.
    interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut response = axum::body::Body::from_stream(Shaped {
        events,
        framer,
        interval,
    })
    .into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-cache, no-transform"),
    );
    response
}

/// A chat request's events: a role chunk, one chunk per non-empty delta, a finish chunk,
/// the usage chunk (`choices: []`), then `[DONE]`. The role chunk, every delta chunk and a
/// chunk with an empty delta that is the count alone carry the running `usage`.
struct ChatEvents {
    run: Run,
    decoder: Decoder,
    /// The completion count the last chunk sent carried.
    reported: u32,
}

impl ChatEvents {
    /// The running `usage`.
    fn running_usage(&mut self) -> Value {
        self.reported = self.decoder.completion_tokens();
        usage(
            self.run.response.prompt_tokens,
            &self.decoder,
            self.run.cached_prompt_tokens,
        )
    }
}

impl Source for ChatEvents {
    fn run(&mut self) -> &mut Run {
        &mut self.run
    }

    fn open(&mut self, framer: &mut Framer) {
        let running = self.running_usage();
        framer.push(&chunk(
            &self.run.response,
            json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]),
            Some(running),
        ));
    }

    fn on_output(&mut self, output: Option<Output>, framer: &mut Framer) {
        match self.run.on_output(output, &mut self.decoder) {
            Polled::Step(step) => {
                if !step.delta.is_empty() {
                    let running = self.running_usage();
                    framer.push(&delta_event(&self.run.response, &step.delta, running));
                } else if step.finish.is_none() && self.decoder.completion_tokens() != self.reported
                {
                    // The count moved and nothing was given out: the count alone.
                    let running = self.running_usage();
                    framer.push(&chunk(
                        &self.run.response,
                        json!([{"index": 0, "delta": {}, "finish_reason": null}]),
                        Some(running),
                    ));
                }
                if let Some(reason) = step.finish {
                    framer.push(&chunk(
                        &self.run.response,
                        json!([finish_choice(
                            json!({"index": 0, "delta": {}, "finish_reason": reason.as_str()}),
                            step.continuable
                        )]),
                        None,
                    ));
                    let r = &self.run.response;
                    framer.push(&chunk(
                        r,
                        json!([]),
                        Some(usage(
                            r.prompt_tokens,
                            &self.decoder,
                            self.run.cached_prompt_tokens,
                        )),
                    ));
                    framer.push(&StreamEvent::Done);
                }
            }
            Polled::Failed(e) => self.run.fail(e, framer),
        }
    }

    fn cut(&mut self, framer: &mut Framer) {
        let ending = self.run.cut(&mut self.decoder);
        self.on_output(Some(ending), framer);
    }
}

/// An items request's events (`eidola_common::items::events`).
struct ItemEvents {
    run: Run,
    /// Until the answer ends.
    decoder: Option<Decoder>,
    declared: u32,
    /// The item the answer continues, until it opens.
    continued: Option<Item>,
    /// What the answer's check needs, if it is to be checked.
    checked: Option<Checked>,
    answer: Answer,
    /// The count the last event sent carried.
    reported: u32,
    ending: Option<Ending>,
}

/// How an answer ended, until its check says how it is to be sent back.
struct Ending {
    status: Status,
    reason: Option<IncompleteReason>,
    usage: Usage,
    continuable: Option<bool>,
    check: Option<Check>,
}

impl ItemEvents {
    /// Reads what one engine event generated, a token at a time: the events are then the
    /// same however the engine grouped its steps.
    fn read(
        &mut self,
        decoder: &mut Decoder,
        tokens: &[u32],
        finish: Option<FinishReason>,
        events: &mut Vec<Event>,
    ) -> Result<pipeline::Step, ApiError> {
        let (rest, last) = tokens.split_at(tokens.len().saturating_sub(1));
        for token in rest {
            let step = decoder.push(std::slice::from_ref(token), None)?;
            self.answer.push(step.delta, events);
            if step.finish.is_some() {
                return Ok(pipeline::Step {
                    delta: ChatDelta::default(),
                    ..step
                });
            }
        }
        let mut step = decoder.push(last, finish)?;
        self.answer.push(std::mem::take(&mut step.delta), events);
        Ok(step)
    }

    /// Ends the answer: its last item, and the check of what it gave out.
    fn finish(
        &mut self,
        decoder: &Decoder,
        step: &pipeline::Step,
        reason: DecodedFinish,
        events: &mut Vec<Event>,
    ) {
        self.answer.finish(events);
        let (status, reason) = match reason {
            DecodedFinish::Length if step.out_of_room => {
                (Status::Incomplete, Some(IncompleteReason::Context))
            }
            DecodedFinish::Length => (Status::Incomplete, Some(IncompleteReason::MaxOutputTokens)),
            DecodedFinish::Stop | DecodedFinish::ToolCalls => (Status::Completed, None),
        };
        let usage = Usage {
            input_tokens: self.run.response.prompt_tokens,
            cached_tokens: self.run.cached_prompt_tokens,
            output_tokens: decoder.completion_tokens(),
            reasoning_tokens: decoder.reasoning_tokens(),
        };
        // A matched stop sequence was generated and not given out; and where the format
        // continues an answer cut off, one that would not resume as it was being read
        // (half a tag, half a stop sequence) is not checked either.
        let continues = self.run.state.model.codec().format().continues_messages();
        let whole = !step.stopped_by_sequence
            && (status == Status::Completed || step.resumes || !continues);
        let items = std::mem::take(&mut self.answer).into_items();
        let draining = self.run.state.drain.draining();
        let check = self
            .checked
            .take()
            .filter(|_| whole && !draining)
            .map(|checked| {
                let state = self.run.state.clone();
                Check::start(state.checks.clone(), move |cancelled| {
                    checked.replay(&state.model, items, cancelled)
                })
            });
        self.ending = Some(Ending {
            status,
            reason,
            usage,
            continuable: step.continuable,
            check,
        });
    }
}

impl Source for ItemEvents {
    fn run(&mut self) -> &mut Run {
        &mut self.run
    }

    fn open(&mut self, framer: &mut Framer) {
        // What the prefix cache held beyond what the request declared is not known
        // before the first token; `response.done` says.
        let mut events = vec![Event::Created {
            id: self.run.response.id.clone(),
            model: self.run.response.model.clone(),
            input_tokens: self.run.response.prompt_tokens,
            cached_tokens: self.declared,
        }];
        if let Some(item) = self.continued.take() {
            self.answer = Answer::continuing(item, &mut events);
        }
        push_events(framer, &events);
    }

    fn on_output(&mut self, output: Option<Output>, framer: &mut Framer) {
        let mut events = Vec::new();
        let Some(mut decoder) = self.decoder.take() else {
            return;
        };
        let read = match self.run.take(output) {
            Ok((tokens, finish)) => {
                if let Some(checked) = &mut self.checked {
                    checked.sampled(&tokens);
                }
                self.read(&mut decoder, &tokens, finish, &mut events)
            }
            Err(e) => Err(e),
        };
        let step = match read {
            Ok(step) => step,
            Err(e) => return self.run.fail(e, framer),
        };
        if step.stopped_by_sequence {
            self.run.guard.cancel();
        }
        let generated = decoder.completion_tokens();
        let mut told = false;
        for event in &mut events {
            if let Event::ItemDelta { output_tokens, .. } = event {
                *output_tokens = Some(generated);
                told = true;
            }
        }
        if let Some(reason) = step.finish {
            self.finish(&decoder, &step, reason, &mut events);
        } else {
            self.decoder = Some(decoder);
        }
        if !told && generated != self.reported {
            // The count moved and no text came of it: the count alone. At the end too:
            // a `replay` can take a while to check and to write, and an answer whose
            // client leaves meanwhile is billed by the last count.
            events.push(Event::Usage {
                output_tokens: generated,
            });
            told = true;
        }
        if told {
            self.reported = generated;
        }
        push_events(framer, &events);
        self.ending(framer);
    }

    fn cut(&mut self, framer: &mut Framer) {
        if let Some(decoder) = &mut self.decoder {
            let ending = self.run.cut(decoder);
            self.on_output(Some(ending), framer);
        }
    }

    fn ending(&mut self, framer: &mut Framer) -> bool {
        let Some(ending) = &mut self.ending else {
            return false;
        };
        // A draining node has no time to wait, or to write a long `replay` in.
        let replay = match &mut ending.check {
            Some(check) if !self.run.state.drain.draining() => {
                match check.poll(tokio::time::Instant::now()) {
                    Some(found) => found,
                    None => return true,
                }
            }
            _ => None,
        };
        let done = Event::Done {
            status: ending.status,
            reason: ending.reason,
            usage: ending.usage,
            continuable: ending.continuable,
            replay,
        };
        self.ending = None;
        push_events(framer, &[done]);
        framer.push(&StreamEvent::Done);
        true
    }
}

fn push_events(framer: &mut Framer, events: &[Event]) {
    for event in events {
        let json = serde_json::to_string(event).expect("an event serializes");
        framer.push(&StreamEvent::Json(json));
    }
}

/// The body of a streamed response: one frame per tick.
///
/// Each tick takes whatever the engine has produced since the last (up to
/// [`STREAM_BACKLOG_BYTES`] waiting), then writes one frame, so a write's size and time
/// depend on nothing the engine did. Writes nothing between ticks, and nothing more once
/// the frame carrying `[DONE]` or the error is out. A reader that stops reading stops
/// the ticks, and so the reading of the engine's output: the engine cuts the request off
/// once its buffer is full, and the connection fails once its writes have stalled for
/// [`WRITE_STALL_DEADLINE`], which drops this stream. Past the drain's deadline the
/// next tick ends the stream ([`Source::cut`]), and sooner when it holds as much as it
/// can still deliver before serving stops (`Drain::stream_budget`).
struct Shaped<S> {
    events: S,
    framer: Framer,
    interval: Interval,
}

impl<S: Source> Stream for Shaped<S> {
    type Item = Result<Vec<u8>, Infallible>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.framer.done() && this.framer.backlog() == 0 {
            return Poll::Ready(None);
        }
        if this.interval.poll_tick(cx).is_pending() {
            return Poll::Pending;
        }
        // Draining, a stream takes no more than it can still deliver, its ending
        // included, before serving stops; once it holds that much it ends.
        let budget = this
            .events
            .run()
            .state
            .drain
            .stream_budget(tokio::time::Instant::now());
        let limit = budget.map_or(STREAM_BACKLOG_BYTES, |b| b.min(STREAM_BACKLOG_BYTES));
        // An answer whose output is over reads no more of it.
        let mut ending = this.events.ending(&mut this.framer);
        while !ending && !this.framer.done() && this.framer.backlog() < limit {
            let output = match this.events.run().events.try_recv() {
                Ok(output) => Some(output),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => None,
            };
            this.events.on_output(output, &mut this.framer);
            ending = this.events.ending(&mut this.framer);
        }
        let full = budget.is_some_and(|b| this.framer.backlog() >= b);
        if !ending && !this.framer.done() && (full || this.events.run().state.drain.cutting()) {
            this.events.cut(&mut this.framer);
        }
        Poll::Ready(Some(Ok(this.framer.frame())))
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;
    use crate::drain::DrainConfig;

    /// A drain that has not begun.
    fn undrained() -> Arc<Drain> {
        Drain::new(Admission::new(1), DrainConfig::DEFAULT)
    }

    #[tokio::test]
    async fn abandoned_parse_holds_permit_and_slot_until_the_work_finishes() {
        for refused in [false, true] {
            let admission = Admission::new(1);
            let slots = Arc::new(tokio::sync::Semaphore::new(1));
            let permit = admission.try_acquire().unwrap();
            let slot = slots.clone().acquire_owned().await.unwrap();
            let (started_tx, started) = tokio::sync::oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let handler = tokio::spawn(async move {
                spawn_parse(permit, slot, move || {
                    let _ = started_tx.send(());
                    let _ = wait.recv();
                    if refused {
                        Err(ApiError::invalid("malformed"))
                    } else {
                        Ok(())
                    }
                })
                .await
            });
            started.await.unwrap();
            handler.abort();
            assert!(handler.await.unwrap_err().is_cancelled());
            let held = (admission.in_flight(), slots.available_permits());
            let unavailable = admission.try_acquire().is_err();
            release.send(()).unwrap();
            assert_eq!(held, (1, 0));
            assert!(unavailable);
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while admission.in_flight() != 0 || slots.available_permits() != 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(admission.try_acquire().is_ok());
        }
    }

    /// A successful parse returns both its admission permit and its preparation slot so
    /// they move on to preparation; a refused parse releases both once it finishes.
    #[tokio::test]
    async fn parse_keeps_both_slots_on_success_and_releases_both_on_refusal() {
        let admission = Admission::new(1);
        let slots = Arc::new(tokio::sync::Semaphore::new(1));

        let permit = admission.try_acquire().unwrap();
        let slot = slots.clone().acquire_owned().await.unwrap();
        let err = spawn_parse(permit, slot, || Err::<u32, _>(ApiError::invalid("bad")))
            .await
            .unwrap()
            .unwrap_err();
        assert!(matches!(err, ApiError::InvalidRequest(_)));
        assert_eq!(admission.in_flight(), 0);
        assert_eq!(slots.available_permits(), 1);

        let permit = admission.try_acquire().unwrap();
        let slot = slots.clone().acquire_owned().await.unwrap();
        let (parsed, permit, slot) = spawn_parse(permit, slot, || Ok(7)).await.unwrap().unwrap();
        assert_eq!(parsed, 7);
        assert_eq!(admission.in_flight(), 1);
        assert_eq!(slots.available_permits(), 0);
        let (prepared, permit) = spawn_preparation(permit, slot, move || Ok(parsed + 1))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prepared, 8);
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(admission.in_flight(), 1);
        drop(permit);
        assert_eq!(admission.in_flight(), 0);
    }

    #[tokio::test]
    async fn abandoned_preparation_holds_its_permit_until_the_work_finishes() {
        for refused in [false, true] {
            let admission = Admission::new(1);
            let slots = Arc::new(tokio::sync::Semaphore::new(1));
            let permit = admission.try_acquire().unwrap();
            let slot = slots.clone().acquire_owned().await.unwrap();
            let (started_tx, started) = tokio::sync::oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let handler = tokio::spawn(async move {
                spawn_preparation(permit, slot, move || {
                    let _ = started_tx.send(());
                    let _ = wait.recv();
                    if refused {
                        Err(ApiError::invalid("context"))
                    } else {
                        Ok(())
                    }
                })
                .await
            });
            started.await.unwrap();
            handler.abort();
            assert!(handler.await.unwrap_err().is_cancelled());
            let held = (admission.in_flight(), slots.available_permits());
            let unavailable = admission.try_acquire().is_err();
            release.send(()).unwrap();
            assert_eq!(held, (1, 0));
            assert!(unavailable);
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while admission.in_flight() != 0 || slots.available_permits() != 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(admission.try_acquire().is_ok());
        }
    }

    /// A prepared request gives its preparation slot back and keeps its permit: the slot
    /// bounds preparation, not the request's life.
    #[tokio::test]
    async fn preparation_releases_its_slot_and_keeps_its_permit() {
        let admission = Admission::new(1);
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = admission.try_acquire().unwrap();
        let slot = slots.clone().acquire_owned().await.unwrap();
        let (prepared, permit) = spawn_preparation(permit, slot, || Ok(7))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prepared, 7);
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(admission.in_flight(), 1);
        drop(permit);
        assert_eq!(admission.in_flight(), 0);
    }

    /// Terminal submission rejection, declared-prefix refusal, and engine failure mark
    /// the guard finished so dropping it sends no redundant cancel command.
    #[tokio::test]
    async fn terminal_refusals_do_not_send_cancel() {
        for (declared, sequence, expected_status) in [
            (
                false,
                vec![Output::Rejected(SubmitError::TooLong)],
                StatusCode::BAD_REQUEST,
            ),
            (
                true,
                vec![Output::Rejected(SubmitError::UnsatisfiablePrefix)],
                StatusCode::CONFLICT,
            ),
            (
                true,
                vec![
                    Output::Accepted,
                    Output::Tokens {
                        tokens: Vec::new(),
                        cached_prompt_tokens: Some(0),
                        finish: Some(FinishReason::CachedPrefixMissing),
                    },
                ],
                StatusCode::CONFLICT,
            ),
            (false, vec![Output::Failed], StatusCode::SERVICE_UNAVAILABLE),
            (false, vec![], StatusCode::SERVICE_UNAVAILABLE),
            (
                true,
                vec![Output::Accepted, Output::Failed],
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                true,
                vec![Output::Accepted],
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            let admission = Admission::new(1);
            let permit = admission.try_acquire().unwrap();
            let (guard, cancelled) = RequestGuard::for_test(11, permit);
            let (tx, rx) = mpsc::channel(4);
            for out in sequence {
                tx.send(out).await.unwrap();
            }
            drop(tx);
            let err = await_admission(guard, rx, 16, declared, &undrained())
                .await
                .unwrap_err();
            assert_eq!(err.status(), expected_status);
            assert!(
                cancelled().is_empty(),
                "terminal outcome sent redundant cancel"
            );
            assert_eq!(admission.in_flight(), 0);
        }
    }

    /// Dropping the admission future before the engine answers (either awaiting
    /// acceptance or awaiting declared-prefix admission) keeps the guard armed and sends
    /// cancel; an accepted request also cancels when its returned guard is later dropped.
    #[tokio::test]
    async fn early_disconnect_during_admission_still_cancels() {
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);

        // Disconnect while awaiting Accepted/Rejected.
        {
            let admission = Admission::new(1);
            let permit = admission.try_acquire().unwrap();
            let (guard, cancelled) = RequestGuard::for_test(41, permit);
            let (_tx, rx) = mpsc::channel(4);
            let drain = undrained();
            let mut fut = Box::pin(await_admission(guard, rx, 16, false, &drain));
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            drop(fut);
            assert_eq!(cancelled(), vec![41]);
            assert_eq!(admission.in_flight(), 0);
        }

        // Disconnect after Accepted while awaiting declared-prefix Admitted.
        {
            let admission = Admission::new(1);
            let permit = admission.try_acquire().unwrap();
            let (guard, cancelled) = RequestGuard::for_test(42, permit);
            let (tx, rx) = mpsc::channel(4);
            tx.send(Output::Accepted).await.unwrap();
            let drain = undrained();
            let mut fut = Box::pin(await_admission(guard, rx, 16, true, &drain));
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            drop(fut);
            assert_eq!(cancelled(), vec![42]);
            assert_eq!(admission.in_flight(), 0);
        }

        // Admitted request keeps guard armed until dropped.
        for declared in [false, true] {
            let admission = Admission::new(1);
            let permit = admission.try_acquire().unwrap();
            let (guard, cancelled) = RequestGuard::for_test(43, permit);
            let (tx, rx) = mpsc::channel(4);
            tx.send(Output::Accepted).await.unwrap();
            if declared {
                tx.send(Output::Admitted).await.unwrap();
            }
            let (guard, _rx) = await_admission(guard, rx, 16, declared, &undrained())
                .await
                .unwrap();
            assert!(cancelled().is_empty());
            assert_eq!(admission.in_flight(), 1);
            drop(guard);
            assert_eq!(cancelled(), vec![43]);
            assert_eq!(admission.in_flight(), 0);
        }
    }
}
