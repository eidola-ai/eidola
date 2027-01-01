//! Reading a request's body within the limits on its size, its time and the
//! memory all bodies share.

use std::time::Duration;

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::response::IntoResponse;
use serde::de::DeserializeOwned;

use crate::engine_trust::protocol::{Validated, ValidatedItems, ValidatedRequest};
use crate::error::ServerError;
use crate::request::PaidRequest;
use crate::types::ErrorResponse;

/// `Json<T>` wrapper that counts the rejection's class on failure
/// (`http.server.body.rejected`) and answers it with a fixed message for
/// that class.
///
/// Why we need this: `Json<T>` rejections fail the request before the
/// handler runs (the extractor runs first), so the handler's own counters
/// can't see them. With `#[serde(deny_unknown_fields)]` on
/// `ChatCompletionRequest`, an unrecognized field — for instance a
/// client sending an OpenAI-extension key the server hasn't added —
/// becomes a 422, and the client sees an opaque "(422): unknown error".
/// This wrapper makes those failures visible to operators, as a rate by
/// class: a refusal is a per-request condition, so it is counted, never
/// logged.
///
/// **Privacy:** the rejection message produced by axum + serde **can
/// echo client-authored body values** — `deny_unknown_fields` quotes the
/// unrecognized field name verbatim, and serde's data errors quote the
/// offending scalar (`invalid type: string "<the whole string>",
/// expected u32`). So neither the counter nor the client gets it: the
/// counter records the class, and the client gets a fixed message for the class
/// (`refusal`), with the rejection's own status. Sent to the client, the
/// detail would be its own data over its own attested connection, but the
/// response's length would carry the echoed value to anyone watching the
/// ciphertext, padding or not (a bucket is a function of length).
///
/// A body longer than [`crate::MAX_REQUEST_BODY_BYTES`] is refused (413), and
/// every body is read under a [`BodyPermit`] and a deadline (`checked_body`).
///
/// Before any of that, the body's JSON shape is held to the limits an
/// Eidola-hosted engine enforces (`eidola_common::engine_protocol::
/// check_request_json`: at most `MAX_REQUEST_JSON_VALUES` values, nested at
/// most `MAX_REQUEST_JSON_DEPTH` deep), with nothing parsed yet: a body the
/// node would refuse for its size in values is refused here first, with a
/// 400.
pub struct LoggedJson<T>(pub T);

impl<S, T> FromRequest<S> for LoggedJson<T>
where
    Json<T>: FromRequest<S, Rejection = JsonRejection>,
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, bytes, _permit) = checked_body::<T>(req).await?;
        parse_logged(parts, bytes, state).await.map(Self)
    }
}

/// How long a large request body may take to arrive: its permit is one of
/// few, and a sender that stalls must not keep it.
const LARGE_BODY_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// How long a request body within [`crate::UNGATED_REQUEST_BODY_BYTES`] may
/// take to arrive: a sender that stalls must not keep its share of the
/// budget.
const SMALL_BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// The memory set aside for request bodies read and parsed before any
/// credential is verified, and how long each may take to arrive.
pub(crate) struct BodyBudgets {
    /// Bodies past [`crate::UNGATED_REQUEST_BODY_BYTES`]: one permit each,
    /// at most [`crate::large_body_permits`].
    large: std::sync::Arc<tokio::sync::Semaphore>,
    large_timeout: Duration,
    /// Bodies within it: a permit per byte [`small_body_charge`] counts,
    /// [`crate::SMALL_BODY_MEMORY_BUDGET_BYTES`] in all.
    small: std::sync::Arc<tokio::sync::Semaphore>,
    small_timeout: Duration,
}

impl BodyBudgets {
    fn new(
        large_permits: usize,
        large_timeout: Duration,
        small_bytes: usize,
        small_timeout: Duration,
    ) -> Self {
        Self {
            large: std::sync::Arc::new(tokio::sync::Semaphore::new(large_permits)),
            large_timeout,
            small: std::sync::Arc::new(tokio::sync::Semaphore::new(small_bytes)),
            small_timeout,
        }
    }
}

/// The gateway's request body budgets.
static BODY_BUDGETS: std::sync::LazyLock<BodyBudgets> = std::sync::LazyLock::new(|| {
    BodyBudgets::new(
        crate::large_body_permits(),
        LARGE_BODY_READ_TIMEOUT,
        crate::SMALL_BODY_MEMORY_BUDGET_BYTES,
        SMALL_BODY_READ_TIMEOUT,
    )
});

/// What a body within [`crate::UNGATED_REQUEST_BODY_BYTES`] counts against
/// the small-body budget while it is read: the body and its text copied into
/// the parse (`eidola_common::engine_deployment::read_slot_bytes` without the
/// per-value term), at the length it declares, or at that limit when it
/// declares none. Its parse's nodes are counted once it has arrived
/// ([`small_body_parse_charge`]).
fn small_body_charge(declared: Option<u64>) -> u32 {
    let len = declared.unwrap_or(crate::UNGATED_REQUEST_BODY_BYTES as u64);
    let bytes = eidola_common::engine_deployment::read_slot_bytes(len, 0);
    u32::try_from(bytes).expect("a small body's charge fits a u32")
}

/// What the parse of a small body of `values` JSON values counts against the
/// small-body budget beside [`small_body_charge`]: the nodes of its trees
/// (`eidola_common::engine_deployment::PARSE_PER_VALUE_BYTES` a value), taken
/// after the values are counted and before anything is parsed.
fn small_body_parse_charge(values: usize) -> u32 {
    let bytes =
        (values as u64).saturating_mul(eidola_common::engine_deployment::PARSE_PER_VALUE_BYTES);
    u32::try_from(bytes).expect("a small body's parse charge fits a u32")
}

/// The hold a request body has on the memory set aside for unverified bodies
/// ([`BodyBudgets`]): taken before the body is read and kept while it and its
/// parse are held unverified (`None` only where a test builds a request by
/// hand).
pub struct BodyPermit(#[allow(dead_code)] pub(crate) Option<tokio::sync::OwnedSemaphorePermit>);

/// The body's bytes, within the size limit and held to the JSON shape limits
/// (see [`LoggedJson`]), read within the gateway's budgets ([`BODY_BUDGETS`]).
// The error is the refusal itself, built once and returned as the extractor's
// rejection.
#[allow(clippy::result_large_err)]
async fn checked_body<T>(
    req: Request,
) -> Result<(axum::http::request::Parts, axum::body::Bytes, BodyPermit), axum::response::Response> {
    checked_body_within::<T>(req, &BODY_BUDGETS).await
}

/// [`checked_body`] within `budgets`.
///
/// **Size.** A body that declares a length of at most
/// [`crate::UNGATED_REQUEST_BODY_BYTES`], or declares none, is read up to that
/// many bytes, under a share of the small-body budget ([`small_body_charge`]).
/// Once it has arrived and its values are counted, it takes its parse's
/// share too ([`small_body_parse_charge`]). One that declares more, up to
/// [`crate::MAX_REQUEST_BODY_BYTES`], takes one of the few large-body
/// permits, sized for the largest parse. Either is refused (503) when its
/// budget has no room, so the memory unverified bodies and their parses take is bounded;
/// one that declares more than that is refused (413) unread. A body is held in
/// one buffer as it arrives ([`read_whole`]), so it takes what it is counted
/// at however many TCP segments carry it.
///
/// **Time.** Every body is read under a deadline, and one that has not
/// arrived by then is refused (408). Its permit is released then, or when the
/// request is refused, completed, or dropped by a client that went away.
#[allow(clippy::result_large_err)]
async fn checked_body_within<T>(
    req: Request,
    budgets: &BodyBudgets,
) -> Result<(axum::http::request::Parts, axum::body::Bytes, BodyPermit), axum::response::Response> {
    use axum::http::StatusCode;
    let rejected =
        |class| crate::telemetry::metrics::body_rejected(std::any::type_name::<T>(), class);
    let too_large = || {
        rejected("too_large");
        refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the request body is too large",
        )
    };
    let unreadable = |status| {
        rejected(if status == StatusCode::REQUEST_TIMEOUT {
            "read_timeout"
        } else {
            "unreadable"
        });
        refusal(status, "the request body could not be read")
    };
    let (parts, body) = req.into_parts();
    let declared = parts
        .headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    // Load, not an incident: `Overloaded` is answered without a log line.
    let no_room = |message: &str| {
        rejected("no_permit");
        ServerError::Overloaded(message.to_string()).into_response()
    };
    let (bytes, mut permit, small) = match declared {
        Some(len) if len > crate::MAX_REQUEST_BODY_BYTES as u64 => return Err(too_large()),
        Some(len) if len > crate::UNGATED_REQUEST_BODY_BYTES as u64 => {
            let Ok(permit) = budgets.large.clone().try_acquire_owned() else {
                return Err(no_room("too many large requests are being read; try again"));
            };
            let read = read_whole(body, len as usize, len as usize);
            match tokio::time::timeout(budgets.large_timeout, read).await {
                Ok(Ok(bytes)) => (bytes, permit, false),
                Ok(Err(_)) => return Err(unreadable(StatusCode::BAD_REQUEST)),
                Err(_) => return Err(unreadable(StatusCode::REQUEST_TIMEOUT)),
            }
        }
        _ => {
            let Ok(permit) = budgets
                .small
                .clone()
                .try_acquire_many_owned(small_body_charge(declared))
            else {
                return Err(no_room("too many requests are being read; try again"));
            };
            let limit = crate::UNGATED_REQUEST_BODY_BYTES;
            let read = read_whole(body, declared.map_or(0, |len| len as usize), limit);
            match tokio::time::timeout(budgets.small_timeout, read).await {
                Ok(Ok(bytes)) => (bytes, permit, true),
                Ok(Err(BodyReadError::TooLarge)) => return Err(too_large()),
                Ok(Err(BodyReadError::Broken)) => return Err(unreadable(StatusCode::BAD_REQUEST)),
                Err(_) => return Err(unreadable(StatusCode::REQUEST_TIMEOUT)),
            }
        }
    };
    // A malformed body goes on to axum's parse, which refuses it as it always has
    // (and, since the scan counts values as it goes, holds no more of them before
    // the error than the cap).
    use eidola_common::engine_protocol::{
        JsonShapeError, MAX_REQUEST_JSON_VALUES, check_request_json,
    };
    let values = match check_request_json(&bytes) {
        Ok(shape) => shape.values,
        // A value takes at least a byte.
        Err(JsonShapeError::Malformed) => bytes.len().min(MAX_REQUEST_JSON_VALUES),
        Err(shape @ (JsonShapeError::TooManyValues | JsonShapeError::TooDeep)) => {
            rejected(if shape == JsonShapeError::TooDeep {
                "too_deep"
            } else {
                "too_many_values"
            });
            return Err(ServerError::BadRequest {
                message: shape.to_string(),
            }
            .into_response());
        }
    };
    // A small body's parse is counted once its values are: a large body's
    // permit already holds the most any body's parse takes.
    if small {
        let Ok(nodes) = budgets
            .small
            .clone()
            .try_acquire_many_owned(small_body_parse_charge(values))
        else {
            return Err(no_room("too many requests are being read; try again"));
        };
        permit.merge(nodes);
    }
    Ok((parts, bytes, BodyPermit(Some(permit))))
}

/// Why [`read_whole`] could not read a body.
enum BodyReadError {
    /// It went past its limit.
    TooLarge,
    /// It failed to arrive whole.
    Broken,
}

/// The body's bytes, copied as they arrive into one buffer: `expected` bytes
/// at first (what it declares), grown only as more arrives, to `limit` at
/// most.
///
/// A frame hyper hands over is a slice of the read buffer it was read into,
/// at least 8 KiB, and keeps all of that buffer alive while it is held. A
/// body kept as its frames would hold a buffer per TCP segment, so one sent
/// a few bytes at a time would take hundreds of times its length, past what
/// the body budgets count. Each frame is copied and dropped instead, which
/// hands its buffer back to the connection for the next read: the body takes
/// its own length (at most twice that while growing past `expected`).
async fn read_whole(
    body: axum::body::Body,
    expected: usize,
    limit: usize,
) -> Result<axum::body::Bytes, BodyReadError> {
    use futures_util::StreamExt;
    let mut buf = Vec::with_capacity(expected.min(limit));
    let mut frames = body.into_data_stream();
    while let Some(frame) = frames.next().await {
        let frame = frame.map_err(|_| BodyReadError::Broken)?;
        let len = buf.len() + frame.len();
        if len > limit {
            return Err(BodyReadError::TooLarge);
        }
        if len > buf.capacity() {
            let grown = len.max(buf.capacity() * 2).min(limit);
            buf.reserve_exact(grown - buf.len());
        }
        buf.extend_from_slice(&frame);
    }
    Ok(buf.into())
}

/// A request over a body [`checked_body`] has already read and held to the
/// size limits, for axum's own extractors to parse: the router's limit for
/// unread bodies does not apply to it.
fn read_body(parts: axum::http::request::Parts, bytes: axum::body::Bytes) -> Request {
    let mut req = Request::from_parts(parts, axum::body::Body::from(bytes));
    axum::extract::DefaultBodyLimit::disable().apply(&mut req);
    req
}

/// axum's `Json` over `bytes`: its value, or its refusal, counted by class.
#[allow(clippy::result_large_err)]
async fn parse_logged<T, S>(
    parts: axum::http::request::Parts,
    bytes: axum::body::Bytes,
    state: &S,
) -> Result<T, axum::response::Response>
where
    Json<T>: FromRequest<S, Rejection = JsonRejection>,
    S: Send + Sync,
{
    match Json::<T>::from_request(read_body(parts, bytes), state).await {
        Ok(Json(value)) => Ok(value),
        Err(rejection) => {
            // Class only — the rejection's message can quote body
            // values (see the type-level privacy note).
            let (class, message) = match &rejection {
                JsonRejection::JsonDataError(_) => (
                    "data",
                    "the request body does not match the expected schema",
                ),
                JsonRejection::JsonSyntaxError(_) => {
                    ("syntax", "the request body is not valid JSON")
                }
                JsonRejection::MissingJsonContentType(_) => (
                    "missing_content_type",
                    "expected a request with `Content-Type: application/json`",
                ),
                JsonRejection::BytesRejection(_) => ("bytes", "the request body could not be read"),
                _ => ("other", "invalid request body"),
            };
            crate::telemetry::metrics::body_rejected(std::any::type_name::<T>(), class);
            Err(refusal(rejection.status(), message))
        }
    }
}

/// A body refusal: `status`, and a fixed message that quotes nothing from the
/// request.
fn refusal(status: axum::http::StatusCode, message: &'static str) -> axum::response::Response {
    (
        status,
        Json(ErrorResponse::new(message, "invalid_request_error")),
    )
        .into_response()
}

/// A paid request: [`LoggedJson`]'s checks and refusals, keeping the body's
/// bytes with the strict parse. A request bound for an Eidola-hosted engine
/// is forwarded from its bytes (`engine_trust::protocol::Validated`), whose
/// only constructor parses exactly those bytes.
///
/// The content type and the JSON syntax are checked first by axum's own
/// extractor over a parse that keeps nothing; a body that fails any check is
/// refused by axum's parse of the strict type.
#[allow(clippy::result_large_err)]
async fn paid_request<R: PaidRequest, S: Send + Sync>(
    req: Request,
    state: &S,
) -> Result<(Validated<R>, BodyPermit), axum::response::Response> {
    let (parts, bytes, permit) = checked_body::<R>(req).await?;
    let shape_ok =
        Json::<serde::de::IgnoredAny>::from_request(read_body(parts.clone(), bytes.clone()), state)
            .await
            .is_ok();
    if shape_ok && let Ok(validated) = Validated::from_bytes(bytes.clone()) {
        return Ok((validated, permit));
    }
    parse_logged::<R, S>(parts, bytes.clone(), state).await?;
    // axum accepted a body the strict parse refused; both parse the same
    // bytes with the same type, so this is not reached.
    Validated::from_bytes(bytes)
        .map(|validated| (validated, permit))
        .map_err(|_| {
            ServerError::BadRequest {
                message: "invalid request body".to_string(),
            }
            .into_response()
        })
}

/// A chat completion request ([`paid_request`]).
pub struct ChatRequest(pub ValidatedRequest, pub BodyPermit);

impl<S: Send + Sync> FromRequest<S> for ChatRequest {
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (validated, permit) = paid_request(req, state).await?;
        Ok(Self(validated, permit))
    }
}

/// A request for an answer to a list of items ([`paid_request`]).
pub struct ItemsRequest(pub ValidatedItems, pub BodyPermit);

impl<S: Send + Sync> FromRequest<S> for ItemsRequest {
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (validated, permit) = paid_request(req, state).await?;
        Ok(Self(validated, permit))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::padding;
    use crate::types::ChatCompletionRequest;

    /// The extractor's result over `body`: the value, or the refusal's status and text.
    pub(crate) async fn extract(
        body: String,
    ) -> Result<serde_json::Value, (axum::http::StatusCode, String)> {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();
        match LoggedJson::<serde_json::Value>::from_request(req, &()).await {
            Ok(LoggedJson(v)) => Ok(v),
            Err(response) => {
                let status = response.status();
                let text = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                Err((status, String::from_utf8_lossy(&text).into_owned()))
            }
        }
    }

    /// The extractor's result as status and text, for comparing refusals.
    async fn refusal_of(response: axum::response::Response) -> (axum::http::StatusCode, String) {
        let status = response.status();
        let text = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&text).into_owned())
    }

    fn chat_request(body: &str, content_type: Option<&str>) -> Request {
        let mut builder = Request::builder().method("POST");
        if let Some(content_type) = content_type {
            builder = builder.header("content-type", content_type);
        }
        builder
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// The chat extractor keeps the exact body bytes with the strict parse,
    /// and refuses everything the plain extractor refuses, identically.
    #[tokio::test]
    async fn the_chat_extractor_keeps_the_bytes_and_refuses_as_before() {
        let valid = r#"{"model":"m", "messages":[{"role":"user","content":"hi"}]}"#;
        let ChatRequest(validated, _) =
            ChatRequest::from_request(chat_request(valid, Some("application/json")), &())
                .await
                .unwrap_or_else(|_| panic!("accepted"));
        assert_eq!(validated.raw(), valid.as_bytes());
        assert_eq!(validated.request().model, "m");

        let deep = format!("{}{}", "[".repeat(65), "]".repeat(65));
        let cases: Vec<(String, Option<&str>)> = vec![
            (
                r#"{"model":"m","messages":[],"extra":1}"#.into(),
                Some("application/json"),
            ),
            (
                r#"{"model":"m","messages":"#.into(),
                Some("application/json"),
            ),
            (
                r#"{"model":7,"messages":[]}"#.into(),
                Some("application/json"),
            ),
            (valid.into(), None),
            (valid.into(), Some("text/plain")),
            (deep, Some("application/json")),
        ];
        for (body, content_type) in cases {
            let chat = match ChatRequest::from_request(chat_request(&body, content_type), &()).await
            {
                Ok(_) => panic!("accepted {body:?}"),
                Err(response) => refusal_of(response).await,
            };
            let plain = match LoggedJson::<ChatCompletionRequest>::from_request(
                chat_request(&body, content_type),
                &(),
            )
            .await
            {
                Ok(_) => panic!("the plain extractor accepted {body:?}"),
                Err(response) => refusal_of(response).await,
            };
            assert_eq!(chat, plain, "{body:?} {content_type:?}");
        }
        // A suffixed JSON media type is JSON to both.
        assert!(
            ChatRequest::from_request(chat_request(valid, Some("application/vnd.x+json")), &())
                .await
                .is_ok()
        );
    }

    /// The size limits on the shaped router, at their boundaries: a body that
    /// declares its length is read up to `MAX_REQUEST_BODY_BYTES` (24 MiB,
    /// what a node reads less what forwarding can add) and refused one byte
    /// past it; one that declares none is read up to
    /// `UNGATED_REQUEST_BODY_BYTES`; a large body is read only under a
    /// permit, and refused while none is free. Every refusal says what it is
    /// and is padded like any other response.
    #[tokio::test]
    async fn request_bodies_are_held_to_the_size_limits() {
        use axum::http::StatusCode;
        use tower::ServiceExt;
        async fn body_only(LoggedJson(_): LoggedJson<serde_json::Value>) -> &'static str {
            "ok"
        }
        let (router, _) = crate::build_router()
            .route("/body", axum::routing::post(body_only))
            .with_state(crate::credentials::tests::unreachable_state(
                Default::default(),
            ))
            .split_for_parts();
        let app = padding::shape(router);
        let post = async |len: usize, declared: bool| {
            let mut request = Request::builder()
                .method("POST")
                .uri("/body")
                .header("content-type", "application/json");
            if declared {
                request = request.header("content-length", len);
            }
            let body = format!("\"{}\"", "x".repeat(len - 2));
            let response = app
                .clone()
                .oneshot(request.body(axum::body::Body::from(body)).unwrap())
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert!(bytes.len().is_power_of_two() && bytes.len() >= padding::MIN_BODY_BUCKET);
            (status, String::from_utf8_lossy(&bytes).into_owned())
        };

        const MAX: usize = 24 * 1024 * 1024;
        const UNGATED: usize = 2 * 1024 * 1024;
        assert_eq!(crate::MAX_REQUEST_BODY_BYTES, MAX);
        assert_eq!(crate::UNGATED_REQUEST_BODY_BYTES, UNGATED);
        const {
            assert!(
                MAX + eidola_common::engine_protocol::FORWARDED_BODY_GROWTH_BYTES
                    <= eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES
            )
        };

        assert_eq!(post(MAX, true).await.0, StatusCode::OK);
        let (status, text) = post(MAX + 1, true).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(text.contains("the request body is too large"), "{text}");

        // Without a declared length, the ungated limit is the limit.
        assert_eq!(post(UNGATED, false).await.0, StatusCode::OK);
        let (status, text) = post(UNGATED + 1, false).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(text.contains("the request body is too large"), "{text}");

        // With every permit taken, a large body is refused and a small one
        // is still read.
        let permits = crate::large_body_permits();
        assert_eq!(permits, 9);
        let held = BODY_BUDGETS
            .large
            .acquire_many(permits as u32)
            .await
            .unwrap();
        let (status, text) = post(UNGATED + 1, true).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("too many large requests"), "{text}");
        assert_eq!(post(UNGATED, true).await.0, StatusCode::OK);
        drop(held);
        assert_eq!(post(UNGATED + 1, true).await.0, StatusCode::OK);
        assert_eq!(BODY_BUDGETS.large.available_permits(), permits);
    }

    /// A request whose body sends `sent` and then nothing more, declaring
    /// `declared` as its length (or nothing, sent chunked).
    fn stalled_request(sent: &'static [u8], declared: Option<usize>) -> Request {
        use futures_util::StreamExt;
        let body =
            futures_util::stream::iter([Ok::<_, std::io::Error>(bytes::Bytes::from_static(sent))])
                .chain(futures_util::stream::pending());
        let mut builder = Request::builder()
            .method("POST")
            .header("content-type", "application/json");
        if let Some(len) = declared {
            builder = builder.header("content-length", len);
        }
        builder.body(axum::body::Body::from_stream(body)).unwrap()
    }

    /// Budgets for the tests: `small` bytes for small bodies, and short
    /// deadlines.
    fn test_budgets(small: usize, timeout: Duration) -> BodyBudgets {
        BodyBudgets::new(1, timeout, small, timeout)
    }

    async fn read_within(
        request: Request,
        budgets: &BodyBudgets,
    ) -> Result<BodyPermit, (axum::http::StatusCode, String)> {
        match checked_body_within::<serde_json::Value>(request, budgets).await {
            Ok((_, _, permit)) => Ok(permit),
            Err(response) => Err(refusal_of(response).await),
        }
    }

    /// **Every body is read under a deadline, and gives its budget back.**
    /// A body that stops arriving short of what it declares (well under the
    /// ungated limit, at it, or past it under a large-body permit) or that
    /// declares nothing is refused 408 at the deadline, and its share of the
    /// budget is free again.
    #[tokio::test]
    async fn an_incomplete_body_times_out_and_releases_its_budget() {
        use axum::http::StatusCode;
        let timeout = Duration::from_millis(200);
        let small = small_body_charge(None) as usize;
        let budgets = test_budgets(small, timeout);
        for declared in [
            Some(100),
            Some(crate::UNGATED_REQUEST_BODY_BYTES),
            Some(crate::UNGATED_REQUEST_BODY_BYTES + 1),
            None,
        ] {
            let read = read_within(stalled_request(b"{\"a\":", declared), &budgets);
            let Ok(refused) = tokio::time::timeout(timeout * 10, read).await else {
                panic!("{declared:?}: an incomplete body was waited on past its deadline");
            };
            let Err((status, text)) = refused else {
                panic!("{declared:?}: an incomplete body was read");
            };
            assert_eq!(status, StatusCode::REQUEST_TIMEOUT, "{declared:?}: {text}");
            assert_eq!(budgets.small.available_permits(), small, "{declared:?}");
            assert_eq!(budgets.large.available_permits(), 1, "{declared:?}");
        }
    }

    /// **Small bodies share one budget.** While bodies being read hold it
    /// all, the next is refused at once (503, with `Retry-After`), not
    /// queued; a reader dropped by a client that went away gives its share
    /// back, and a body that arrives whole is read.
    #[tokio::test]
    async fn small_bodies_cannot_exceed_their_budget() {
        use axum::http::StatusCode;
        let each = small_body_charge(Some(1_000)) as usize;
        let budgets = std::sync::Arc::new(test_budgets(2 * each, Duration::from_secs(60)));
        let stalled: Vec<_> = (0..2)
            .map(|_| {
                let budgets = budgets.clone();
                tokio::spawn(async move {
                    read_within(stalled_request(b"{", Some(1_000)), &budgets).await
                })
            })
            .collect();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while budgets.small.available_permits() > 0 {
            assert!(
                std::time::Instant::now() < until,
                "the stalled bodies took no budget"
            );
            tokio::task::yield_now().await;
        }

        let request = |body: &'static str| {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .header("content-length", body.len())
                .body(axum::body::Body::from(body))
                .unwrap()
        };
        let refused = checked_body_within::<serde_json::Value>(request("{}"), &budgets)
            .await
            .err()
            .expect("a body past the budget is refused");
        assert_eq!(
            refused
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .unwrap(),
            "1"
        );
        let (status, text) = refusal_of(refused).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("too many requests are being read"), "{text}");

        for reader in stalled {
            reader.abort();
            let _ = reader.await;
        }
        assert_eq!(budgets.small.available_permits(), 2 * each);
        let permit = read_within(request("{}"), &budgets).await.unwrap();
        assert_eq!(
            budgets.small.available_permits(),
            2 * each - small_body_charge(Some(2)) as usize - small_body_parse_charge(1) as usize,
            "a body read holds its share, and its parse's, while it is held"
        );
        drop(permit);
        assert_eq!(budgets.small.available_permits(), 2 * each);
    }

    /// **A small body's parse is counted by its values.** A body that fits
    /// the budget as bytes but not with its parse's nodes is refused (503)
    /// before anything is parsed, and gives back what it took; with room for
    /// both, it holds both until it is dropped.
    #[tokio::test]
    async fn a_small_bodys_parse_is_counted_by_its_values() {
        use axum::http::StatusCode;
        let values = 1_000;
        let body = format!("[{}0]", "0,".repeat(values - 1));
        let request = || {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .header("content-length", body.len())
                .body(axum::body::Body::from(body.clone()))
                .unwrap()
        };
        let read = small_body_charge(Some(body.len() as u64)) as usize;
        let counted = eidola_common::engine_protocol::check_request_json(body.as_bytes())
            .unwrap()
            .values;
        let parse = small_body_parse_charge(counted) as usize;
        assert!(parse > read, "the nodes outweigh the text here");

        let tight = test_budgets(read + parse - 1, Duration::from_secs(60));
        let (status, text) = read_within(request(), &tight).await.err().unwrap();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{text}");
        assert_eq!(tight.small.available_permits(), read + parse - 1);

        let room = test_budgets(read + parse, Duration::from_secs(60));
        let permit = read_within(request(), &room).await.unwrap();
        assert_eq!(room.small.available_permits(), 0);
        drop(permit);
        assert_eq!(room.small.available_permits(), read + parse);
    }

    /// Chat, recovery and issuance read their bodies through the same
    /// checks: each refuses a body past the JSON value limit with the same
    /// fixed refusal, which only that collection path gives.
    #[tokio::test]
    async fn every_body_route_reads_through_the_same_checks() {
        use tower::ServiceExt;
        let (router, _) = crate::build_router()
            .with_state(crate::credentials::tests::unreachable_state(
                Default::default(),
            ))
            .split_for_parts();
        let too_many = format!(
            "[{}0]",
            "0,".repeat(eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES)
        );
        for path in [
            "/v1/chat/completions",
            "/v1/credentials/refund",
            "/v1/credentials/issue",
        ] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(too_many.clone()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let (status, text) = refusal_of(response).await;
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{path}");
            assert!(text.contains("JSON values"), "{path}: {text}");
        }
    }

    /// A body past the engine's JSON value or depth limit is refused with a 400 before
    /// anything is parsed; one at the limits, and a malformed one, go on as before.
    #[tokio::test]
    async fn a_body_past_the_json_shape_limits_is_refused() {
        use eidola_common::engine_protocol::{MAX_REQUEST_JSON_DEPTH, MAX_REQUEST_JSON_VALUES};
        let bad = axum::http::StatusCode::BAD_REQUEST;
        let values = |n: usize| format!("[{}0]", "0,".repeat(n - 2));
        assert!(extract(values(MAX_REQUEST_JSON_VALUES)).await.is_ok());
        let (status, text) = extract(values(MAX_REQUEST_JSON_VALUES + 1))
            .await
            .unwrap_err();
        assert_eq!(status, bad);
        assert!(text.contains("JSON values"), "{text}");
        let nested = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));
        assert!(extract(nested(MAX_REQUEST_JSON_DEPTH)).await.is_ok());
        let (status, text) = extract(nested(MAX_REQUEST_JSON_DEPTH + 1))
            .await
            .unwrap_err();
        assert_eq!(status, bad);
        assert!(text.contains("deeper"), "{text}");
        // Malformed JSON is axum's refusal, unchanged.
        let (status, _) = extract("[1,".into()).await.unwrap_err();
        assert_eq!(status, bad);
        // A body past the value limit is refused for it whatever its strings
        // hold: one that is not UTF-8 never reaches a parser that allocates
        // per value.
        let mut hostile = values(MAX_REQUEST_JSON_VALUES + 1).into_bytes();
        let end = hostile.len() - 1;
        hostile.splice(end..end, *b",\"\xff\"");
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(hostile))
            .unwrap();
        let Err(response) = LoggedJson::<serde_json::Value>::from_request(req, &()).await else {
            panic!("accepted");
        };
        let (status, text) = refusal_of(response).await;
        assert_eq!(status, bad);
        assert!(text.contains("JSON values"), "{text}");
    }
}
