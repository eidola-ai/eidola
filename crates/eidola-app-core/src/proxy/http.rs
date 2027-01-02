//! The proxy's HTTP surface: read a request, authenticate it, answer it.
//!
//! Deliberately **transport-agnostic** — it takes any async reader/writer, so
//! the process that owns the socket owns *binding* it while the answers stay
//! beside the [`AppCore`] methods they wrap. That is the same split the local
//! control protocol takes ([`crate::ipc`]), and it is what lets the whole
//! surface be exercised over an in-memory duplex with no socket, no port and
//! no privileges.
//!
//! ## What it exposes, and what it refuses to
//!
//! Four routes, and they are the whole surface:
//!
//! - `GET /v1/models` — what the exposed backends offer.
//! - `GET /v1/models/{id}` — one of them.
//! - `POST /v1/responses` — inference, streaming or not, in the Responses API
//!   ([`super::responses`]).
//! - `POST /v1/messages` — the same, in Anthropic's Messages API
//!   ([`super::messages`]).
//!
//! Everything else is a `404`, and that is a **capability** statement rather
//! than a gap, the same one [`crate::ipc`]'s verb surface makes: what has no
//! route cannot be reached. There is no conversation, space, participant,
//! template, wallet, account or record route here and there must never be one.
//! A downstream tool is a stranger to this profile — it authenticates with a
//! key the reader generated for it, not as the reader — so the line is drawn
//! at *stateless inference*, which is the whole of what the feature promised.
//!
//! ## Authentication
//!
//! `Authorization: Bearer <key>` or `x-api-key: <key>`, checked against the digests in `proxy_key`.
//! **A proxy with no live keys refuses everything** rather than running open:
//! "no keys yet" and "everyone welcome" must not be the same state, and the
//! first is what a freshly enabled proxy is.
//!
//! Those headers are consumed here and **never forwarded** — see
//! [`super::route::UpstreamHeaders`], which is the enumeration of what does go.

use std::convert::Infallible;
use std::sync::Arc;

use bytes::Bytes;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, StreamBody, combinators::BoxBody};
use hyper::body::{Frame, Incoming};
use hyper::header::{AUTHORIZATION, CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};

use super::api::Api;
use super::route::{ProxyRequest, ProxyStreamEvent};
use crate::AppCore;
use crate::error::AppError;
use crate::ipc::Shutdown;

/// The largest request body the proxy will read.
///
/// A conversation a tool replays can be genuinely large, so this is generous —
/// but it is a number rather than "whatever the peer sends", because the body
/// is buffered whole before it can be parsed and a local caller with a bug
/// should not be able to ask this process for unbounded memory.
const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;

/// How long a connection may stay silent before its request head arrives.
///
/// Covers the two moments a peer owes bytes and is sending none: after opening
/// a connection, and between requests on a kept-alive one. Fifteen seconds is
/// far past any real client's latency and far short of "for ever", which is
/// what an unset deadline means here.
const HEADER_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// The deadline in force, in milliseconds — [`HEADER_READ_TIMEOUT`] unless a
/// test has shortened it.
///
/// The property is "a silent socket is reaped", and proving it at fifteen
/// seconds would make the test a fifteen-second test. The seam moves the
/// number, never the mechanism: the same builder, the same timer, the same
/// arming site.
///
/// **And the seam is compiled only for tests — the override storage as much as
/// the setter.** `#[doc(hidden)]` hides a function from the docs and from
/// nothing else: a `pub fn` over a process-global atomic is a live API in every
/// release build, so a dependent (or anything reachable from one) could move
/// this proxy's admission deadline at runtime — set it enormous and a silent
/// socket is never reaped, which is precisely the bound that keeps
/// `MAX_CONNECTIONS` from being filled by peers who never held a key. The
/// house rule for a test-only seam is the non-default `test-support` feature,
/// where a release build provably contains no path rather than an undocumented
/// one, and this is that rule applied to the three deadline seams the proxy
/// added (`set_body_read_timeout_for_test` and the catalog deadline's
/// `route::set_model_list_timeout_for_test` are the others). Under the feature
/// the reader consults the override; without it, the constant is the only
/// value that exists.
#[cfg(feature = "test-support")]
static HEADER_READ_TIMEOUT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn header_read_timeout() -> std::time::Duration {
    #[cfg(feature = "test-support")]
    {
        let ms = HEADER_READ_TIMEOUT_MS.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            return std::time::Duration::from_millis(ms);
        }
    }
    HEADER_READ_TIMEOUT
}

/// Test-only: shorten the pre-request deadline. `0` restores the default.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn set_header_read_timeout_for_test(millis: u64) {
    HEADER_READ_TIMEOUT_MS.store(millis, std::sync::atomic::Ordering::Relaxed);
}

/// How long the **body** may take to arrive once the head has.
///
/// The head deadline's twin, and it is a separate number because it covers a
/// separate phase: hyper's deadline ends when the head is read, and
/// `Limited::collect()` bounds the byte count and not the clock — so a caller
/// that declares a body under the cap and then sends it one byte a minute holds
/// a connection slot indefinitely, having authenticated and started nothing. A
/// key holder can fill every slot that way, and so can a stuck client.
///
/// Deliberately **not** the completion's own budget: an inference legitimately
/// takes minutes, while a body a client already has in hand is a local write.
/// Thirty seconds is far past any honest upload of a conversation over loopback
/// or a LAN, and far short of "for ever".
const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// The override, under the same rule as [`HEADER_READ_TIMEOUT_MS`]: compiled
/// only for tests, so a release build has the constant and nothing else.
#[cfg(feature = "test-support")]
static BODY_READ_TIMEOUT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn body_read_timeout() -> std::time::Duration {
    #[cfg(feature = "test-support")]
    {
        let ms = BODY_READ_TIMEOUT_MS.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            return std::time::Duration::from_millis(ms);
        }
    }
    BODY_READ_TIMEOUT
}

/// Test-only: shorten the body deadline. `0` restores the default.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn set_body_read_timeout_for_test(millis: u64) {
    BODY_READ_TIMEOUT_MS.store(millis, std::sync::atomic::Ordering::Relaxed);
}

/// How many upstream events may sit waiting for the downstream socket.
///
/// **The queue has to be bounded, or the completion cap bounds nothing that
/// matters.** The pump reads the upstream as fast as it arrives; with an
/// unbounded channel a client that authenticates and then stops reading has
/// the whole answer accumulate in this process — per completion, times
/// [`super::work::MAX_ACTIVE_COMPLETIONS`] — and against an external backend
/// with no declared output ceiling there is nothing else to stop it.
///
/// Eight, on the control socket's argument for the same shape: the queue
/// exists to decouple the pump from the socket, not to warehouse an answer. A
/// handful of events in flight already keeps the pipeline full.
///
/// **What it bounds is the count, honestly.** One event is one upstream SSE
/// frame, whose size is the backend's decision; this is the same residual the
/// turn path carries, and no capacity here can change it.
const STREAM_QUEUE_EVENTS: usize = 8;

/// A response body, either complete or streaming.
type ProxyBody = BoxBody<Bytes, Infallible>;

/// Serve one connection until the peer goes away.
///
/// The latch is the socket owner's "the process is going away" signal, read at
/// the last moment before any work starts — because an abort lands only at an
/// await point, and the stretch from a request arriving to its dispatch passes
/// only awaits that are typically already ready. Exactly the seam
/// [`crate::ipc::Shutdown`] exists for, and the same latch type, because it is
/// the same problem: this surface can start **billed** work.
pub async fn serve_connection<I>(core: Arc<AppCore>, io: I, shutdown: Shutdown)
where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    serve_admitted(core, io, shutdown, Arc::default()).await;
}

/// [`serve_connection`] for a connection the listener admitted: it reports
/// which requests it has in hand to `tenancy`, and closes once asked to
/// leave and idle — at once if it has nothing in hand, otherwise after the
/// response it is writing (hyper's graceful shutdown, which on HTTP/1.1 turns
/// keep-alive off).
///
/// A request is in hand from the moment hyper passes it to the service until
/// its response body is dropped, which for a stream is when the stream ends.
/// The stretch while a request head is still arriving is not counted, so a
/// connection asked to leave in that stretch closes without answering it; the
/// client meets the same closed keep-alive connection it must already handle.
pub(crate) async fn serve_admitted<I>(
    core: Arc<AppCore>,
    io: I,
    shutdown: Shutdown,
    tenancy: Arc<super::listener::Tenancy>,
) where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let leave = Arc::clone(&tenancy);
    let service = service_fn(move |request: Request<Incoming>| {
        let core = Arc::clone(&core);
        let shutdown = shutdown.clone();
        let tenancy = Arc::clone(&tenancy);
        let in_hand = tenancy.begin();
        async move {
            // A request that met its connection already given to a newcomer
            // is answered as the newcomer would have been at capacity, and
            // the connection then closes.
            let response = if in_hand.began_after_leave() && !shutdown.is_latched() {
                let api = spoken(&request);
                discard_body(request).await;
                overloaded_response(api)
            } else {
                answer(core, request, shutdown, tenancy).await
            };
            Ok::<_, Infallible>(response.map(|body| {
                BoxBody::new(InHandBody {
                    body,
                    _in_hand: in_hand,
                })
            }))
        }
    });
    // HTTP/1.1 only. HTTP/2 without TLS needs prior knowledge, which no
    // OpenAI-compatible client sends, so supporting it would be surface with
    // no caller.
    let connection = hyper::server::conn::http1::Builder::new()
        // **A socket that says nothing must not hold a slot for ever.**
        // Admission happens before authentication — it has to, since the key
        // is in a header nobody has sent yet — so a peer that opens a
        // connection and writes nothing occupies one of the listener's slots
        // with no credential and no request. The door asks an idle connection
        // to leave when a newcomer needs its slot, but a socket nobody uses
        // is still one this process holds for whoever opened it.
        //
        // hyper *has* a 30-second default here and it is **inert without a
        // timer**: `Time::Empty` turns the default into `None` and logs
        // "timeout has default, but no timer set" (hyper 1.11's
        // `common::time::Time::check`), so the builder has to be given one.
        // The deadline is armed in `poll_read_head`, which runs for the first
        // request head *and* for every later one on a kept-alive connection —
        // so it reaps a silent opener and an idle holder alike.
        //
        // Deliberately its own, short deadline rather than a whole-request
        // one: a completion legitimately takes minutes, and a bound that had
        // to cover both would be no bound at all. This one covers only the
        // stretch where nothing is being asked for.
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(header_read_timeout())
        .serve_connection(hyper_util::rt::TokioIo::new(io), service);
    tokio::pin!(connection);
    tokio::select! {
        _ = connection.as_mut() => return,
        () = leave.asked_to_leave() => {}
    }
    connection.as_mut().graceful_shutdown();
    let _ = connection.await;
}

/// A response body that keeps its request counted as in hand until hyper
/// drops it. Size and end are passed through untouched, so a complete answer
/// keeps its `Content-Length`.
struct InHandBody {
    body: ProxyBody,
    _in_hand: super::listener::InHand,
}

impl hyper::body::Body for InHandBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        std::pin::Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// Answer a connection the listener could not take on: `503` with
/// `Retry-After` to whatever it asks, then close.
///
/// The request is read (its body discarded, under the same cap as a served
/// one) before the answer goes, because closing over unread bytes resets the
/// connection and a client then meets a read failure rather than the answer.
/// The discard has a short deadline of its own ([`REFUSAL_DISCARD`]): a slow
/// upload must not hold one of the few refusal slots for the whole body
/// deadline and leave the next newcomers dropped unanswered. For the same
/// reason the head has that deadline too, and the whole exchange
/// [`REFUSAL_LIFETIME`]. Nothing is authenticated or dispatched.
pub(crate) async fn refuse_connection<I>(io: I)
where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let service = service_fn(|request: Request<Incoming>| async move {
        let api = spoken(&request);
        discard_body(request).await;
        Ok::<_, Infallible>(overloaded_response(api))
    });
    let refusing = hyper::server::conn::http1::Builder::new()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(REFUSAL_DISCARD.min(header_read_timeout()))
        .keep_alive(false)
        .serve_connection(hyper_util::rt::TokioIo::new(io), service);
    let _ = crate::rt::timeout(REFUSAL_LIFETIME, refusing).await;
}

/// The longest a refused connection is kept, head, discard and answer
/// together.
const REFUSAL_LIFETIME: std::time::Duration = std::time::Duration::from_secs(5);

/// Read and discard a refused request's body, for at most
/// [`REFUSAL_DISCARD`], so its answer reaches a client still sending rather
/// than meeting a reset.
async fn discard_body(request: Request<Incoming>) {
    let mut body = Limited::new(request.into_body(), MAX_REQUEST_BYTES);
    let _ = crate::rt::timeout(REFUSAL_DISCARD.min(body_read_timeout()), async {
        while let Some(Ok(_)) = body.frame().await {}
    })
    .await;
}

/// How long a refused request's body is read and discarded before its `503`
/// goes regardless.
const REFUSAL_DISCARD: std::time::Duration = std::time::Duration::from_secs(2);

/// How long a caller turned away for capacity is asked to wait, in seconds.
const OVERLOAD_RETRY_AFTER_SECS: u64 = 5;

/// The proxy is at capacity: every connection has a request in hand, or
/// [`super::work::MAX_ACTIVE_COMPLETIONS`] completions are running. Nothing
/// was started, so a retry is a fresh request.
fn overloaded_response(api: Api) -> Response<ProxyBody> {
    let mut response = error_response(
        api,
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "This proxy is at capacity; try again shortly.",
        Some("proxy_overloaded"),
    );
    response.headers_mut().insert(
        RETRY_AFTER,
        hyper::header::HeaderValue::from(OVERLOAD_RETRY_AFTER_SECS),
    );
    response
}

/// Answer one request.
async fn answer(
    core: Arc<AppCore>,
    request: Request<Incoming>,
    shutdown: Shutdown,
    tenancy: Arc<super::listener::Tenancy>,
) -> Response<ProxyBody> {
    let api = spoken(&request);
    if shutdown.is_latched() {
        return shutting_down_response(api);
    }

    // **Either header may hold the key**: Claude Code sends both where it was
    // given both, and the other is then a key to Anthropic's own API.
    let mut admission = admit(None);
    for key in presented_keys(&request) {
        admission = admit(Some(core.authenticate_proxy_key(key).await));
        if !matches!(admission, Admission::InvalidKey) {
            break;
        }
    }
    let caller = match admission {
        Admission::Admit(caller) => caller,
        Admission::InvalidKey => return invalid_key_response(api),
        Admission::Failed(e) => return app_error_response(api, &e),
    };

    // **The latch is asked at the door and again on the last line before
    // anything spends — and those are the only two places it belongs.**
    //
    // A third point check was the tempting fix and the wrong one. This function
    // grew an `await` between the check and the dispatch twice (authentication,
    // then the body collection inside `inference_response`), and each time the
    // gap re-opened: a request that had passed the check resumed after teardown
    // began and went on to spend. Answering that with one more check at
    // whichever line happens to be last today only moves the next gap. So the
    // authoritative question is asked **inside `inference_response`,
    // immediately before each of its two dispatch points** (`proxy_respond`,
    // `proxy_respond_stream`), which is where the spending actually starts — every
    // future await added upstream of them is covered without anyone
    // remembering to add anything. What stays here is the *door*: a refusal
    // before this process authenticates or reads a body for a request it has
    // already decided not to serve.
    let path = request.uri().path().to_string();
    match (request.method(), path.as_str()) {
        (&Method::GET, "/v1/models") => {
            until_shutdown(&tenancy, &shutdown, models_response(&core, None)).await
        }
        (&Method::GET, path) if path.starts_with("/v1/models/") => {
            let id = percent_decode(&path["/v1/models/".len()..]);
            until_shutdown(&tenancy, &shutdown, models_response(&core, Some(id))).await
        }
        (&Method::POST, path) if Api::at(path) == Some(api) => {
            inference_response(core, api, request, caller, shutdown, tenancy).await
        }
        // Where most tools first look: told where to go instead.
        (_, "/v1/chat/completions") => error_response(
            api,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Eidola's local proxy does not serve chat completions: set the tool to use the \
             Responses API (/v1/responses) or the Messages API (/v1/messages).",
            None,
        ),
        _ => error_response(
            api,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "Eidola's local proxy serves model listing, the Responses API and the Messages API \
             only.",
            None,
        ),
    }
}

/// What the door said about one request's credential.
#[derive(Debug)]
pub(crate) enum Admission {
    /// A live key, and the tool it names.
    Admit(super::ProxyCaller),
    /// No key, a key nothing matches, or a revoked one.
    InvalidKey,
    /// The lookup could not be performed at all.
    Failed(AppError),
}

/// Read a key lookup, as a decision.
///
/// **A storage failure is not a bad key**, and the difference is what a client
/// does next. `Err` means the local database could not answer — an operational
/// failure worth retrying — while collapsing it into the same `401` tells a
/// client holding a perfectly good key that its key is wrong, and a
/// well-behaved one then stops using it. Only a lookup that *answered*, and
/// answered no, is an invalid key.
///
/// `None` is "the request presented no bearer token", which is the invalid-key
/// answer: an absent credential and a wrong one are the same thing to a caller
/// that is not owed the difference.
pub(crate) fn admit(lookup: Option<Result<Option<super::ProxyCaller>, AppError>>) -> Admission {
    match lookup {
        Some(Ok(Some(caller))) => Admission::Admit(caller),
        Some(Ok(None)) | None => Admission::InvalidKey,
        Some(Err(e)) => Admission::Failed(e),
    }
}

/// One answer for "no key", "wrong key" and "revoked key". Which of the three
/// it was is not something a caller holding the wrong one is owed, and the
/// reader can see every key's standing in Settings.
fn invalid_key_response(api: Api) -> Response<ProxyBody> {
    error_response(
        api,
        StatusCode::UNAUTHORIZED,
        "invalid_request_error",
        "Invalid API key. Generate one in Eidola under Settings ▸ Proxy.",
        Some("invalid_api_key"),
    )
}

/// The process is going away. Written from two places — before the request is
/// looked at, and again before it is dispatched — so the two cannot drift.
fn shutting_down_response(api: Api) -> Response<ProxyBody> {
    error_response(
        api,
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "Eidola is shutting down",
        None,
    )
}

/// Resolves once the full shutdown has asked this connection to leave. A
/// connection asked to leave for a newcomer's sake was idle when asked, so
/// outside a shutdown this never resolves.
async fn shutdown_asked(tenancy: &super::listener::Tenancy, shutdown: &Shutdown) {
    tenancy.asked_to_leave().await;
    if !shutdown.is_latched() {
        std::future::pending::<()>().await;
    }
}

/// `answer`, unless the full shutdown asks this connection to leave first:
/// for work that starts nothing billed, so the drain's time goes to the
/// completions that did.
async fn until_shutdown(
    tenancy: &super::listener::Tenancy,
    shutdown: &Shutdown,
    answer: impl std::future::Future<Output = Response<ProxyBody>>,
) -> Response<ProxyBody> {
    tokio::select! {
        response = answer => response,
        () = shutdown_asked(tenancy, shutdown) => shutting_down_response(Api::Responses),
    }
}

/// The API a request is answered in.
fn spoken<B>(request: &Request<B>) -> Api {
    Api::spoken_at(request.uri().path())
}

/// The keys a request presents: its bearer token, then its `x-api-key`, where
/// Anthropic's clients put one.
fn presented_keys<B>(request: &Request<B>) -> Vec<String> {
    let header = request.headers().get("x-api-key");
    let key = header
        .and_then(|value| value.to_str().ok())
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty());
    bearer_token(request).into_iter().chain(key).collect()
}

/// The bearer token a request presents, if it presents one in that form.
fn bearer_token<B>(request: &Request<B>) -> Option<String> {
    let value = request.headers().get(AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then(|| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// Minimal percent-decoding for a path segment — enough for a model id
/// carrying `@` or `/`, which is what this app's qualified ids and Hugging
/// Face-style names contain. Anything undecodable is left as it stands, which
/// simply fails to match a model and answers `404`.
fn percent_decode(segment: &str) -> String {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
            if let Some(byte) = hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
                out.push(byte);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| segment.to_string())
}

/// `GET /v1/models`, and its single-model sibling.
async fn models_response(core: &AppCore, one: Option<String>) -> Response<ProxyBody> {
    let models = match core.proxy_models().await {
        Ok(models) => models,
        Err(e) => return app_error_response(Api::Responses, &e),
    };
    match one {
        // A model its backend lists with nothing serving it now is one every
        // request for would be refused: not offered, for the same reason a
        // stopped engine's model is not.
        None => json_response(
            StatusCode::OK,
            json!({
                "object": "list",
                "data": models
                    .iter()
                    .filter(|m| m.listed_available())
                    .map(model_entry)
                    .collect::<Vec<Value>>(),
            }),
        ),
        // Asked for by name, it is told apart from one that does not exist:
        // the refusal a completion for it would get, which passes.
        Some(id) => match models.iter().find(|m| m.id == id) {
            Some(model) if model.listed_available() => {
                json_response(StatusCode::OK, model_entry(model))
            }
            Some(_) => app_error_response(Api::Responses, &AppError::ModelNotServing { model: id }),
            None => error_response(
                Api::Responses,
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                &format!("The model `{id}` does not exist or is not exposed by this proxy."),
                Some("model_not_found"),
            ),
        },
    }
}

/// One model, in the shape an OpenAI client reads.
///
/// `owned_by` names the Eidola backend the model is reached through, which is
/// the one piece of Eidola-specific information a tool genuinely needs: the
/// same model name can be served by an on-device engine for free and by the
/// hosted service for money, and the qualified id already says which — this
/// puts it somewhere a listing UI will actually show.
///
/// `context_length` and `max_output_tokens` are the names Eidola's gateway
/// lists its models with, and ones OpenAI-compatible clients read. Each is
/// left out where it is not known: a client told `0` takes it for a limit.
fn model_entry(model: &crate::ModelInfo) -> Value {
    let mut entry = json!({
        "id": model.id,
        "object": "model",
        "created": 0,
        "owned_by": backend_of(&model.id),
    });
    for (name, tokens) in [
        ("context_length", Some(model.context_length)),
        ("max_output_tokens", model.max_output_tokens),
    ] {
        if let Some(tokens) = tokens.filter(|tokens| *tokens > 0) {
            entry[name] = json!(tokens);
        }
    }
    entry
}

fn backend_of(id: &str) -> String {
    crate::backends::parse_model_ref(id).backend_id
}

/// An answer asked for in `api`.
async fn inference_response(
    core: Arc<AppCore>,
    api: Api,
    request: Request<Incoming>,
    caller: super::ProxyCaller,
    shutdown: Shutdown,
    tenancy: Arc<super::listener::Tenancy>,
) -> Response<ProxyBody> {
    // **A shutdown does not wait on an upload.** A body still arriving when
    // the full shutdown asks this connection to leave belongs to a request
    // that will be refused once it arrives, so it is refused now and the
    // drain's time goes to the completions already running.
    let shutting_down = shutdown_asked(&tenancy, &shutdown);
    let cache_name = api.cache_name(request.headers());
    // **Bounded in both dimensions, because they are different dimensions.**
    // `Limited` bounds the bytes; the deadline bounds the clock. Hyper's own
    // deadline ended with the head, so a caller that declares a body under the
    // cap and sends it arbitrarily slowly held a connection slot with nothing
    // started — every slot, given a key and a loop.
    let reading = crate::rt::timeout(
        body_read_timeout(),
        Limited::new(request.into_body(), MAX_REQUEST_BYTES).collect(),
    );
    let read = tokio::select! {
        read = reading => read,
        () = shutting_down => return shutting_down_response(api),
    };
    let collected = match read {
        Ok(Ok(collected)) => collected.to_bytes(),
        Ok(Err(error)) => {
            let (status, message) = unread_body_answer(error.as_ref());
            return error_response(api, status, "invalid_request_error", message, None);
        }
        Err(_) => {
            return error_response(
                api,
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                "The request body did not arrive in time.",
                None,
            );
        }
    };
    let body: Value = match serde_json::from_slice(&collected) {
        Ok(body) => body,
        Err(e) => {
            return error_response(
                api,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("The request body is not valid JSON: {e}"),
                None,
            );
        }
    };
    let mut parsed = match ProxyRequest::read(api, &body) {
        Ok(parsed) => parsed,
        Err(e) => return app_error_response(api, &e),
    };
    // Who asked: what scopes the request's prefix-cache lineage.
    parsed.caller = Some(caller);
    if cache_name.is_some() {
        parsed.prompt_cache_key = cache_name;
    }

    // **The last line before either kind of spending.** Everything above this
    // — reading a body a slow client is still uploading, parsing it, reading
    // the allowlist — is `await`ed work a teardown can begin during, and both
    // arms below reach a credential and can start an engine. Asked here, the
    // answer is as fresh as the decision it gates, which no check further up
    // can promise.
    //
    // **One check serves both arms because nothing awaits between it and
    // either dispatch**: the blocking arm calls `proxy_respond` on the next line,
    // and the streaming arm only builds a channel and spawns. An `await` added
    // between here and either of them re-opens the gap and needs its own
    // check — which is the whole reason this sits at the dispatch rather than
    // at the door.
    if shutdown.is_latched() {
        return shutting_down_response(api);
    }
    // **Admission is counted on the work, not the socket**, and the ticket
    // travels into the task that runs the turn on the core's runtime: a caller
    // that hangs up stops its delivery, never the turn, so only the turn can
    // return the slot — at its end, or when it is left only settling for a
    // caller that has gone (`super::work`). Taken here, with nothing
    // awaited before either dispatch, for the latch's reason.
    let ticket = match core.proxy_work.admit() {
        Ok(ticket) => ticket,
        Err(super::work::Refusal::AtCapacity) => return overloaded_response(api),
        Err(super::work::Refusal::Closed) => return shutting_down_response(api),
    };

    if !parsed.stream {
        return match core.proxy_respond(parsed, ticket).await {
            Ok(answer) => json_response(StatusCode::OK, answer.body),
            Err(e) => app_error_response(api, &e),
        };
    }

    // Streaming. The head cannot be written until the upstream has accepted,
    // or a failure would arrive as a `200` with an empty body — so the turn is
    // started and the first event decides. `ProxyStreamEvent::Open` is that
    // decision, sent once and only after the upstream's status is known.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(STREAM_QUEUE_EVENTS);
    let streaming = core.spawn_proxy_respond_stream(parsed, tx, ticket);
    match rx.recv().await {
        Some(ProxyStreamEvent::Open) => {
            // The join handle is dropped here on purpose: **the connection
            // ends the answers, never the work.** A turn already upstream is
            // paid for, so a caller that disappears loses its delivery and
            // nothing else — the same rule every other transport in this app
            // keeps.
            drop(streaming);
            let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                loop {
                    match rx.recv().await {
                        Some(ProxyStreamEvent::Chunk(bytes)) => {
                            return Some((
                                Ok::<_, Infallible>(Frame::data(Bytes::from(bytes))),
                                rx,
                            ));
                        }
                        // `Open` is sent exactly once, before any chunk, so
                        // this is unreachable in practice; ignoring it beats
                        // ending the body on a frame that means nothing here.
                        Some(ProxyStreamEvent::Open) => continue,
                        None => return None,
                    }
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header(CONTENT_TYPE, "text/event-stream")
                .header(CACHE_CONTROL, "no-store")
                .body(BoxBody::new(StreamBody::new(stream)))
                .expect("a response with a valid status and headers")
        }
        // The channel closed with no `Open`: the turn never reached the
        // upstream, so its error is the whole answer.
        _ => match streaming.await {
            Ok(Err(e)) => app_error_response(api, &e),
            Ok(Ok(())) => error_response(
                api,
                StatusCode::BAD_GATEWAY,
                "server_error",
                "The upstream closed before answering.",
                None,
            ),
            Err(_) => error_response(
                api,
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "The request could not be completed.",
                None,
            ),
        },
    }
}

/// Map a typed failure onto the error shape of the caller's `api`.
///
/// **Routing is on the variant, never on a message** — the same rule the GUI's
/// error copy follows. What a caller can do about a failure is a property of
/// its kind: a funding problem is the reader's to fix in Eidola, an unexposed
/// model is the tool's request to change, and an upstream's own status is
/// passed through so a client's retry logic sees what really happened.
fn app_error_response(api: Api, error: &AppError) -> Response<ProxyBody> {
    refusal(api, &error_answer(error))
}

fn refusal(api: Api, answer: &ErrorAnswer<'_>) -> Response<ProxyBody> {
    let (status, document) = api.error(answer);
    let mut response = json_response(status, document);
    if api.says_not_to_retry(status) {
        response.headers_mut().insert(
            "x-should-retry",
            hyper::header::HeaderValue::from_static("false"),
        );
    }
    response
}

/// What a caller is told of a failure: its status, the OpenAI error `type`
/// and `code`, and the message within the disclosure policy (the detail of a
/// failure about the caller's own request; a fixed sentence for one about
/// this machine, its detail logged here).
pub(crate) struct ErrorAnswer<'a> {
    pub(crate) status: StatusCode,
    pub(crate) kind: &'static str,
    pub(crate) code: Option<&'a str>,
    pub(crate) message: String,
    /// The request member the failure is about, where it is one.
    pub(crate) param: Option<String>,
}

impl ErrorAnswer<'static> {
    fn new(
        status: StatusCode,
        kind: &'static str,
        message: impl Into<String>,
        code: Option<&'static str>,
    ) -> Self {
        Self {
            status,
            kind,
            code,
            message: message.into(),
            param: None,
        }
    }
}

/// [`app_error_response`]'s classification. **Exhaustive over [`AppError`] on
/// purpose**: a new variant does not compile until it has decided what a tool
/// is told, so no typed refusal can fall through to a generic `500`.
pub(crate) fn error_answer(error: &AppError) -> ErrorAnswer<'_> {
    let (status, kind, code, disclosure) = match error {
        AppError::ModelUnavailable { .. } => (
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            Some("model_not_found"),
            Disclosure::Detail,
        ),
        // Listed, with nothing serving it now: worth asking again later,
        // and nothing was spent finding out.
        AppError::ModelNotServing { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("model_not_available"),
            Disclosure::Detail,
        ),
        AppError::Config { .. } | AppError::ProxyRefused { .. } => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            None,
            Disclosure::Detail,
        ),
        // **The request's own problem, named.** Refused before anything was
        // issued, spent or sent, so a caller that drops or changes the member
        // can send it again.
        AppError::UnsupportedRequest { refusal } => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some(refusal.kind.code()),
            Disclosure::Detail,
        ),
        // **The request, not the funding.** Its worst case is more than the
        // wallet and one fresh credential of the account's standard size can
        // pay, so the caller's way out is a smaller request (a shorter
        // prompt, a lower `max_output_tokens`). The figures stay home: both
        // the size and the hold are this profile's.
        AppError::HoldExceedsDenomination { .. } => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Some("request_too_large"),
            Disclosure::Fixed(
                "This request's worst-case cost is more than one request may hold here; \
                 a shorter prompt or a lower max_output_tokens may fit.",
            ),
        ),
        AppError::NotConfigured { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "invalid_request_error",
            None,
            Disclosure::Detail,
        ),
        // **Funding is the reader's business, not the tool's.** The class is
        // what a caller can act on — stop asking, or tell whoever runs this
        // machine — and `insufficient_quota` says that in the field a client
        // reads. The balance figures, the credential's state and the
        // provisioning queue's timing are this profile's private finances.
        //
        // `UncachedRetryUnfunded` answers as a plain shortfall too: its own
        // code would tell a caller that rules out pending work that the engine
        // refused a cached prefix.
        AppError::NoAccount
        | AppError::InsufficientBalance { .. }
        | AppError::Credential { .. }
        | AppError::IssuerKeyRefused { .. }
        | AppError::UncachedRetryUnfunded => (
            StatusCode::PAYMENT_REQUIRED,
            "insufficient_quota",
            Some("insufficient_quota"),
            Disclosure::Fixed("This proxy cannot fund the request."),
        ),
        // **Funding that may come, not funding that is gone**: credits tied
        // up in requests still settling, or a conversion not yet answered.
        // A caller told "cannot fund" stops asking a proxy that a later
        // attempt may get paid by, so the code says which; the sentence
        // promises nothing is on its way and carries no figure or timing.
        //
        // **Still a `402`, and with no `Retry-After`.** OpenAI clients retry a
        // `5xx` on their own within seconds, and a retry is an ordinary
        // request that may convert account credit: after a refused cached
        // prefix declaration, that would put a conversion a fixed delay
        // behind an engine eviction anyone able to empty the cache could
        // time. When to ask again stays the caller's decision.
        AppError::ProvisioningTimeout { .. } => (
            StatusCode::PAYMENT_REQUIRED,
            "insufficient_quota",
            Some("funding_pending"),
            Disclosure::Fixed(
                "This proxy could not fund the request this time; a later attempt may be \
                 funded.",
            ),
        ),
        // **A precondition the reader can lift, not a server failure.** The
        // server answers `428` while the current terms are unaccepted and
        // `check_status` types that; reaching the wildcard turned it into a
        // `500`, so a client's backoff read "the server is broken and may
        // recover" for a state that changes only when a person opens Eidola and
        // accepts. The status the server chose is the one that travels, and the
        // code names the act.
        AppError::TermsAcceptanceRequired { .. } => (
            StatusCode::PRECONDITION_REQUIRED,
            "invalid_request_error",
            Some("terms_acceptance_required"),
            Disclosure::Fixed("This proxy's account must accept the current terms."),
        ),
        // An upstream status is passed through where it is a status at all —
        // a client's backoff should see the 429 the server sent, not a 502
        // this app invented over it. Its message is the *upstream's* answer to
        // a request this caller made, so it travels with it, and so does its
        // code where the route let one through (`Route::answered_error`).
        AppError::Server { status, code, .. } => (
            StatusCode::from_u16(*status).unwrap_or(StatusCode::BAD_GATEWAY),
            upstream_error_kind(*status, code.as_deref()),
            code.as_deref(),
            Disclosure::Detail,
        ),
        // What this app decided about the exchange the caller asked for — a
        // body that was not JSON, a stream that was not one, a read that
        // failed. Written here, about this request, with the URL already
        // stripped out of any transport error (`request_error_text`).
        AppError::Network { .. } => (
            StatusCode::BAD_GATEWAY,
            "server_error",
            None,
            Disclosure::Detail,
        ),
        AppError::Attestation { .. } => (
            StatusCode::BAD_GATEWAY,
            "server_error",
            None,
            Disclosure::Fixed("This proxy could not verify its upstream."),
        ),
        AppError::LocalModel { .. }
        | AppError::LocalEngine { .. }
        | AppError::LocalModelNotDownloaded { .. }
        | AppError::LocalModelMissing { .. }
        | AppError::LocalModelChanged { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            None,
            Disclosure::Fixed("This proxy could not start the model."),
        ),
        // A direct engine's refusal, or this client's of the engine: what a
        // tool can act on is whether to back off or to have someone fix the
        // engine's configuration, so the status says that and the code names
        // the refusal. Nothing about the engine is disclosed: no token, no
        // address, no pin, no measurement, no weights hash.
        AppError::EngineRefused { refusal, .. } => engine_refusal_answer(refusal),
        // **A precondition a person lifts**, as unaccepted terms are: nothing
        // is sent to a disabled backend until it is enabled again.
        AppError::BackendDisabled { .. } => (
            StatusCode::PRECONDITION_REQUIRED,
            "invalid_request_error",
            Some("backend_disabled"),
            Disclosure::Fixed("This backend is disabled on this machine."),
        ),
        // The transport could not carry the request to the backend: a
        // failure of the way there, never the request's.
        AppError::Tor { .. } | AppError::Socks { .. } | AppError::TransportTargetRefused { .. } => {
            (
                StatusCode::BAD_GATEWAY,
                "server_error",
                Some("transport_failed"),
                Disclosure::Fixed("This proxy could not reach the backend over its transport."),
            )
        }
        // (`AppError::NoTransport` is the wasm32 build's, which has no
        // proxy.)
        AppError::TransportUnsupported { .. } => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("transport_unavailable"),
            Disclosure::Fixed("This proxy cannot carry requests to the backend."),
        ),
        // Failures of this machine, or of doors the proxy never takes (the
        // space, participant, account and registry verbs): a `500` with a
        // fixed sentence, the detail logged here.
        AppError::Database { .. }
        | AppError::DatabaseInUse { .. }
        | AppError::Internal { .. }
        | AppError::Update { .. }
        | AppError::ToolLoop { .. }
        | AppError::SpaceArchived { .. }
        | AppError::NotJoined { .. }
        | AppError::DrivenConversation { .. }
        | AppError::WrongPostKind { .. }
        | AppError::SpawnRefused { .. }
        | AppError::NotAParticipant { .. }
        | AppError::AccountNotSaved { .. }
        | AppError::BackendHeld { .. }
        | AppError::BackendRestorable { .. }
        | AppError::ModelNoticeStale { .. }
        | AppError::RegenerationInFlight { .. } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            None,
            Disclosure::Fixed("This proxy could not complete the request."),
        ),
    };
    let message = match disclosure {
        Disclosure::Detail => error.to_string(),
        Disclosure::Fixed(public) => {
            // The detail is not lost, it is kept where its audience is. A
            // route-level failure is already in the Record with its own text;
            // this covers the ones that happen before there is a route.
            eprintln!("proxy: answering `{public}` for: {error}");
            public.to_string()
        }
    };
    let param = match error {
        // A member of the request itself too long to name has no path.
        AppError::UnsupportedRequest { refusal } => {
            Some(refusal.param.clone()).filter(|param| !param.is_empty())
        }
        _ => None,
    };
    ErrorAnswer {
        status,
        kind,
        code,
        message,
        param,
    }
}

/// The OpenAI error `type` of an upstream's refusal: whether the caller should
/// change the request, slow down, or stop asking. Every other status is a
/// failure of the servers behind this proxy, their refusal of this machine's
/// own credentials included.
fn upstream_error_kind(status: u16, code: Option<&str>) -> &'static str {
    match (status, code) {
        (_, Some("insufficient_quota")) => "insufficient_quota",
        (_, Some("context_length_exceeded")) => "invalid_request_error",
        (429, _) => "rate_limit_error",
        (400 | 404 | 405 | 410 | 413 | 415 | 422, _) => "invalid_request_error",
        _ => "server_error",
    }
}

/// How a direct engine's refusal ([`crate::direct_engine::EngineRefusal`])
/// reaches a tool. Every variant is named: a refusal only a person can lift
/// (the engine's token, weights, model, or the pins it is trusted under) is
/// a `428` a client does not retry; a refusal that passes (the engine at
/// capacity, gone silent, or failing partway) is a `5xx` it may.
fn engine_refusal_answer(
    refusal: &crate::direct_engine::EngineRefusal,
) -> (StatusCode, &'static str, Option<&'static str>, Disclosure) {
    use crate::direct_engine::EngineRefusal as R;
    let precondition = |code, text| {
        (
            StatusCode::PRECONDITION_REQUIRED,
            "invalid_request_error",
            Some(code),
            Disclosure::Fixed(text),
        )
    };
    match refusal {
        R::NoToken => precondition(
            "engine_token_missing",
            "This proxy's engine has no token set on this machine.",
        ),
        R::Misconfigured { .. } => precondition(
            "engine_misconfigured",
            "This proxy's engine refused its token, weights or model.",
        ),
        R::UnknownWeights { .. } | R::UnpinnedModelName | R::UnverifiedWeights => precondition(
            "engine_weights_untrusted",
            "This proxy's engine serves weights this build does not serve.",
        ),
        R::UnboundPin { .. } => precondition(
            "engine_attestation_untrusted",
            "This proxy's engine did not prove the deployment its weights are pinned to.",
        ),
        R::InfoUnreadable => (
            StatusCode::BAD_GATEWAY,
            "server_error",
            Some("engine_unreadable"),
            Disclosure::Fixed("This proxy could not read what its engine serves."),
        ),
        R::Overloaded => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Some("engine_overloaded"),
            Disclosure::Fixed("This proxy's engine is at capacity; try again shortly."),
        ),
        R::Unresponsive => (
            StatusCode::GATEWAY_TIMEOUT,
            "server_error",
            Some("engine_unresponsive"),
            Disclosure::Fixed("This proxy's engine stopped answering."),
        ),
        R::Failed { .. } => (
            StatusCode::BAD_GATEWAY,
            "server_error",
            Some("engine_failed"),
            Disclosure::Fixed("This proxy's engine failed while answering."),
        ),
    }
}

/// What a downstream tool is told about a failure.
///
/// **The audience decides, and here it is the opposite audience from the
/// server's.** `eidola-server-gateway` hands its client every detail and redacts its
/// own logs, because there the detail *is* the client's own data and the log is
/// the surface a stranger might read. This proxy is the mirror image: the
/// detail is about **this machine** — a models directory on someone's disk, a
/// local database, an attestation, a wallet — and the audience is a stranger's
/// tool holding a key, possibly not even on this host. So a failure the caller
/// can act on keeps its words, and a failure about this profile's insides
/// answers a stable sentence while the text stays local.
///
/// The line is *what the message is about*, never how severe it is: `Network`
/// carries this app's verdict on the exchange the caller asked for and travels,
/// while `LocalModel` — whose text names an absolute path on the reader's
/// disk — does not. `NotConfigured` travels because its messages name backend
/// and model ids the caller can already see in `/v1/models`, which is the one
/// judgment call in the table.
enum Disclosure {
    /// The error is about the caller's own request; its text goes.
    Detail,
    /// The error is about this machine; the caller gets this sentence instead.
    Fixed(&'static str),
}

/// What a caller is told when its request body could not be collected.
/// `Limited` reports its cap as an error of its own type, and only that is a
/// body too large; every other error is the transfer failing (a malformed
/// chunk, a peer that went away mid-body), which says nothing about its size.
fn unread_body_answer(
    error: &(dyn std::error::Error + Send + Sync + 'static),
) -> (StatusCode, &'static str) {
    if error.downcast_ref::<LengthLimitError>().is_some() {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "The request body is larger than this proxy will read.",
        )
    } else {
        (
            StatusCode::BAD_REQUEST,
            "The request body could not be read.",
        )
    }
}

fn error_response(
    api: Api,
    status: StatusCode,
    kind: &'static str,
    message: &str,
    code: Option<&'static str>,
) -> Response<ProxyBody> {
    refusal(api, &ErrorAnswer::new(status, kind, message, code))
}

fn json_response(status: StatusCode, body: Value) -> Response<ProxyBody> {
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .body(BoxBody::new(
            Full::new(Bytes::from(body.to_string())).map_err(|never| match never {}),
        ))
        .expect("a response with a valid status and headers")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the cap is a body too large: a transfer that fails before the
    /// body is whole is a request that could not be read.
    #[test]
    fn only_the_cap_reads_as_a_body_too_large() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let over = runtime
            .block_on(Limited::new(Full::new(Bytes::from_static(b"0123456789")), 4).collect())
            .expect_err("past the cap");
        assert_eq!(
            unread_body_answer(over.as_ref()).0,
            StatusCode::PAYLOAD_TOO_LARGE
        );

        let cut = std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the peer went away");
        let frames = futures_util::stream::iter([Err::<Frame<Bytes>, _>(cut)]);
        let failed = runtime
            .block_on(Limited::new(StreamBody::new(frames), 4).collect())
            .expect_err("the transfer failed");
        assert_eq!(
            unread_body_answer(failed.as_ref()).0,
            StatusCode::BAD_REQUEST
        );
    }

    fn request_with_auth(value: Option<&str>) -> Request<()> {
        let mut builder = Request::builder().uri("/v1/models");
        if let Some(value) = value {
            builder = builder.header(AUTHORIZATION, value);
        }
        builder.body(()).expect("request")
    }

    #[test]
    fn a_bearer_token_is_read_and_nothing_else_is() {
        assert_eq!(
            bearer_token(&request_with_auth(Some("Bearer eid-abc"))),
            Some("eid-abc".to_string())
        );
        assert_eq!(
            bearer_token(&request_with_auth(Some("bearer eid-abc"))),
            Some("eid-abc".to_string()),
            "the scheme is case-insensitive, as HTTP says"
        );
        assert_eq!(bearer_token(&request_with_auth(Some("Basic abc"))), None);
        assert_eq!(bearer_token(&request_with_auth(Some("Bearer   "))), None);
        assert_eq!(bearer_token(&request_with_auth(None)), None);
    }

    #[test]
    fn a_key_is_read_from_either_header() {
        let request = |bearer: Option<&str>, key: Option<&str>| {
            let mut request = request_with_auth(bearer);
            if let Some(key) = key {
                let key = key.parse().expect("a header");
                request.headers_mut().insert("x-api-key", key);
            }
            presented_keys(&request)
        };
        assert_eq!(request(Some("Bearer a"), Some("b")), ["a", "b"]);
        assert_eq!(request(None, Some(" b ")), ["b"]);
        assert_eq!(request(Some("Basic a"), Some("")), Vec::<String>::new());
    }

    #[test]
    fn a_model_id_survives_the_path() {
        assert_eq!(percent_decode("gemma%40local"), "gemma@local");
        assert_eq!(percent_decode("org%2Fmodel"), "org/model");
        assert_eq!(percent_decode("plain"), "plain");
        assert_eq!(
            percent_decode("%zz"),
            "%zz",
            "an undecodable escape is left alone and simply matches nothing"
        );
    }

    #[test]
    fn a_models_entry_names_the_backend_it_is_reached_through() {
        let mut model = crate::ModelInfo {
            id: "gemma@local".into(),
            sha256: None,
            tags: Vec::new(),
            context_length: 0,
            max_output_tokens: None,
            output_budget_class: None,
            capabilities: Default::default(),
            prompt_tiers: Vec::new(),
            prompt_credits_per_token: 0.0,
            completion_credits_per_token: 0.0,
            request_credits: None,
            availability: crate::ModelAvailability::Available,
            architecture: None,
        };
        let entry = model_entry(&model);
        assert_eq!(entry["id"], "gemma@local");
        assert_eq!(entry["object"], "model");
        assert_eq!(entry["owned_by"], "local");
        // A limit that is not known is not there at all.
        for zero in [None, Some(0)] {
            model.max_output_tokens = zero;
            let entry = model_entry(&model);
            assert_eq!(entry.get("context_length"), None);
            assert_eq!(entry.get("max_output_tokens"), None);
        }
        model.context_length = 8_192;
        model.max_output_tokens = Some(1_024);
        let entry = model_entry(&model);
        assert_eq!(entry["context_length"], 8_192);
        assert_eq!(entry["max_output_tokens"], 1_024);
    }

    #[test]
    fn failures_route_on_the_variant() {
        let status = |e: AppError| app_error_response(Api::Responses, &e).status();
        assert_eq!(
            status(AppError::ModelUnavailable { model: "m".into() }),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            status(AppError::ModelNotServing { model: "m".into() }),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            status(AppError::Config {
                message: "bad".into()
            }),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            status(AppError::InsufficientBalance {
                available: 0,
                required: 1,
            }),
            StatusCode::PAYMENT_REQUIRED
        );
        // No balance lifts it, so it is not a funding refusal: the caller's
        // way out is a smaller request.
        let refused = app_error_response(
            Api::Responses,
            &AppError::HoldExceedsDenomination {
                hold: 1_400_000,
                denomination: 1_000_000,
            },
        );
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            status(AppError::Server {
                status: 429,
                message: "slow down".into(),
                code: None,
            }),
            StatusCode::TOO_MANY_REQUESTS,
            "a client's backoff sees what the server really said"
        );
        assert_eq!(
            status(AppError::Network {
                message: "gone".into()
            }),
            StatusCode::BAD_GATEWAY
        );
        // **A precondition is not a server failure.** Provisioning refused for
        // unaccepted terms reached the wildcard and answered `500`, which a
        // client reads as "retry later" for a state only a person can change.
        assert_eq!(
            status(AppError::TermsAcceptanceRequired {
                message: "accept the current terms".into()
            }),
            StatusCode::PRECONDITION_REQUIRED,
            "the status the server chose is the one that travels"
        );
    }

    /// REGRESSION: funding that is on its way answered exactly as funding
    /// that is gone, so a tool told "cannot fund" stopped asking a proxy that
    /// would pay a moment later. The code tells them apart; the status stays a
    /// `402` with no `Retry-After`, so no client retries on its own clock, and
    /// neither sentence carries a figure.
    #[test]
    fn funding_on_its_way_is_told_apart_from_funding_gone() {
        let gone = [
            AppError::NoAccount,
            AppError::InsufficientBalance {
                available: 12_345,
                required: 67_890,
            },
        ];
        for error in gone {
            let answer = error_answer(&error);
            assert_eq!(answer.status, StatusCode::PAYMENT_REQUIRED, "{error:?}");
            assert_eq!(answer.code, Some("insufficient_quota"), "{error:?}");
            assert!(!answer.message.contains("12345") && !answer.message.contains("67890"));
        }
        let pending = [AppError::ProvisioningTimeout {
            message: "timed out waiting for an in-flight credential refund to free \
                          67890 credits for this turn"
                .into(),
        }];
        for error in pending {
            let answer = error_answer(&error);
            assert_eq!(answer.status, StatusCode::PAYMENT_REQUIRED, "{error:?}");
            assert_eq!(answer.code, Some("funding_pending"), "{error:?}");
            assert!(!answer.message.contains("67890"), "{}", answer.message);
            assert!(
                app_error_response(Api::Responses, &error)
                    .headers()
                    .get(RETRY_AFTER)
                    .is_none()
            );
        }
    }

    #[test]
    fn an_overloaded_proxy_says_when_to_come_back() {
        let response = overloaded_response(Api::Responses);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("5")
        );
    }

    /// **Every direct-engine refusal is named**: one only a person can lift is
    /// a `428`, one that passes a retryable `5xx`, each with its own code, and
    /// none says anything of the engine.
    #[test]
    fn every_engine_refusal_is_answered_as_what_it_is() {
        use crate::direct_engine::EngineRefusal as R;
        let sha = "c".repeat(64);
        let cases = [
            (R::NoToken, 428, "engine_token_missing"),
            (
                R::Misconfigured {
                    status: 401,
                    error_type: "authentication_error".into(),
                },
                428,
                "engine_misconfigured",
            ),
            (
                R::UnknownWeights {
                    sha256: sha.clone(),
                },
                428,
                "engine_weights_untrusted",
            ),
            (R::UnpinnedModelName, 428, "engine_weights_untrusted"),
            (R::UnverifiedWeights, 428, "engine_weights_untrusted"),
            (
                R::UnboundPin {
                    sha256: sha.clone(),
                },
                428,
                "engine_attestation_untrusted",
            ),
            (R::InfoUnreadable, 502, "engine_unreadable"),
            (R::Overloaded, 503, "engine_overloaded"),
            (R::Unresponsive, 504, "engine_unresponsive"),
            (
                R::Failed {
                    error_type: "internal_error".into(),
                },
                502,
                "engine_failed",
            ),
        ];
        for (refusal, status, code) in cases {
            let refused = AppError::EngineRefused {
                backend: "my-node".into(),
                refusal: refusal.clone(),
            };
            let answer = error_answer(&refused);
            assert_eq!(answer.status.as_u16(), status, "{refusal:?}");
            assert_eq!(answer.code, Some(code), "{refusal:?}");
            assert!(
                !answer.message.contains(&sha),
                "{refusal:?}: {}",
                answer.message
            );
            assert!(!answer.message.contains("my-node"), "{refusal:?}");
        }
        let disabled = AppError::BackendDisabled {
            backend: "my-node".into(),
        };
        let disabled = error_answer(&disabled);
        assert_eq!(disabled.status, StatusCode::PRECONDITION_REQUIRED);
        assert_eq!(disabled.code, Some("backend_disabled"));
    }

    /// REGRESSION: **what the caller is told is decided by what the message is
    /// about.**
    ///
    /// Every `AppError`'s log-oriented text went to the tool verbatim, so a
    /// missing model file answered with the absolute path of the reader's
    /// models directory — to a key holder who may not even be on this host.
    /// The detail stays local; the caller gets a stable sentence for anything
    /// about this machine, and keeps every word about its own request.
    #[test]
    fn a_failure_about_this_machine_says_nothing_about_it() {
        let text = |e: AppError| -> String {
            let response = app_error_response(Api::Responses, &e);
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let collected = rt.block_on(async move {
                use http_body_util::BodyExt;
                response
                    .into_body()
                    .collect()
                    .await
                    .expect("body")
                    .to_bytes()
            });
            String::from_utf8_lossy(&collected).to_string()
        };

        let leaky = text(AppError::LocalModel {
            message: "no model file `gemma` in /Users/someone/Library/Application Support/eidola"
                .into(),
        });
        assert!(
            !leaky.contains("/Users/someone"),
            "a path on the reader's disk is not the tool's business: {leaky}"
        );
        assert!(
            leaky.contains("could not start the model"),
            "and the caller still learns what class of thing went wrong: {leaky}"
        );

        let internal = text(AppError::Database {
            message: "no such table: proxy_key".into(),
        });
        assert!(
            !internal.contains("proxy_key"),
            "this profile's insides stay inside: {internal}"
        );

        // What the caller asked for keeps its words.
        let mine = text(AppError::ModelUnavailable {
            model: "gemma@local".into(),
        });
        assert!(
            mine.contains("gemma@local"),
            "the caller named this model, so the refusal names it back: {mine}"
        );
        let gateway = text(AppError::Network {
            message: "`acme` answered 200 with a body that is not JSON".into(),
        });
        assert!(
            gateway.contains("not JSON"),
            "this app's verdict on the caller's own exchange travels: {gateway}"
        );
    }

    #[test]
    fn a_storage_failure_is_not_a_bad_key() {
        let caller = super::super::ProxyCaller {
            key_id: "k".into(),
            auto_prompt_cache: false,
            strict_fields: false,
            epoch: 0,
        };
        assert!(matches!(admit(Some(Ok(Some(caller)))), Admission::Admit(_)));
        assert!(matches!(admit(Some(Ok(None))), Admission::InvalidKey));
        assert!(
            matches!(admit(None), Admission::InvalidKey),
            "an absent credential and a wrong one are the same to a caller"
        );
        let failed = admit(Some(Err(AppError::Database {
            message: "the local database is unavailable".into(),
        })));
        assert!(
            matches!(failed, Admission::Failed(_)),
            "a lookup that could not be performed is not an answer about the key"
        );
        // And it reaches the caller as a retryable server failure rather than
        // as "replace your key".
        let Admission::Failed(e) = failed else {
            unreachable!()
        };
        assert_eq!(
            app_error_response(Api::Responses, &e).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn an_error_body_is_the_shape_an_openai_client_reads() {
        let response = error_response(
            Api::Responses,
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "nope",
            Some("model_not_found"),
        );
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
    }
}
