//! Reading a request's body within the limits on its size, its time and the
//! memory all bodies share.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::response::IntoResponse;
use eidola_common::items;
use serde::de::DeserializeOwned;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

use crate::engine_trust::protocol::ValidatedRequest;
use crate::error::ServerError;
use crate::types::ErrorResponse;

/// `Json<T>` wrapper that counts the rejection's class on failure
/// (`http.server.body.rejected`) and answers it with a fixed message for
/// that class.
///
/// Why we need this: `Json<T>` rejections fail the request before the
/// handler runs (the extractor runs first), so the handler's own counters
/// can't see them. With `#[serde(deny_unknown_fields)]` on
/// the request type, an unrecognized field (a member of another API's, say)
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

/// How long a large request body may fall behind [`LARGE_BODY_MIN_RATE`]: a
/// sender that stops is given up on this long after the time its bytes so far
/// have earned it.
const LARGE_BODY_GRACE: Duration = Duration::from_secs(120);

/// The slowest a large request body may arrive, in bytes a second, beyond
/// [`LARGE_BODY_GRACE`]: 8 KiB (64 kbit/s), meant to be below what a poor
/// mobile link or a slow Tor circuit carries. A body of 2 MiB has over 6
/// minutes, and the largest 53, while a sender must keep sending to hold its
/// share.
const LARGE_BODY_MIN_RATE: u64 = 8 * 1024;

/// How long a large body that has arrived waits for room for its parse before
/// it is refused. Sending it again is costly for its sender, so it is not
/// refused at once; what it waits for is held only by requests being parsed
/// and their credentials verified, which waits for no sender.
const LARGE_BODY_PARSE_WAIT: Duration = Duration::from_secs(30);

/// How long a request body within [`crate::UNGATED_REQUEST_BODY_BYTES`] may
/// take to arrive: a sender that stalls must not keep its share of the
/// budget.
const SMALL_BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// The memory set aside for request bodies read and parsed before any
/// credential is verified, a permit per byte, and how long each may take.
///
/// Small and large bodies have budgets of their own. Large ones may take many
/// minutes to arrive, and a few dozen of the largest fill any budget; the
/// small ones, which are most requests and every issuance and recovery, must
/// be read all the same.
pub(crate) struct BodyBudgets {
    /// Bodies past [`crate::UNGATED_REQUEST_BODY_BYTES`], at the length they
    /// declare: [`crate::LARGE_BODY_READ_BUDGET_BYTES`] in all.
    large: Arc<Semaphore>,
    /// Their parses ([`large_body_parse_charge`]):
    /// [`crate::LARGE_BODY_PARSE_BUDGET_BYTES`] in all.
    large_parse: Arc<Semaphore>,
    large_grace: Duration,
    /// Bytes a second.
    large_min_rate: u64,
    large_parse_wait: Duration,
    /// Bodies within that size, and their parses ([`small_body_charge`],
    /// [`small_body_parse_charge`]):
    /// [`crate::SMALL_BODY_MEMORY_BUDGET_BYTES`] in all.
    small: Arc<Semaphore>,
    small_timeout: Duration,
}

impl BodyBudgets {
    /// The gateway's: its budgets and its times.
    fn gateway() -> Self {
        Self {
            large: Arc::new(Semaphore::new(crate::LARGE_BODY_READ_BUDGET_BYTES)),
            large_parse: Arc::new(Semaphore::new(crate::LARGE_BODY_PARSE_BUDGET_BYTES)),
            large_grace: LARGE_BODY_GRACE,
            large_min_rate: LARGE_BODY_MIN_RATE,
            large_parse_wait: LARGE_BODY_PARSE_WAIT,
            small: Arc::new(Semaphore::new(crate::SMALL_BODY_MEMORY_BUDGET_BYTES)),
            small_timeout: SMALL_BODY_READ_TIMEOUT,
        }
    }
}

/// The request body budgets every route shares.
static BODY_BUDGETS: LazyLock<BodyBudgets> = LazyLock::new(BodyBudgets::gateway);

/// What the parse of a large body of `len` bytes and `values` JSON values
/// counts against the large bodies' parse budget: all that
/// `eidola_common::engine_deployment::read_slot_bytes` counts beside the body
/// itself, which is its text copied into the parse and its trees' nodes.
/// Measured, with the checks made before a spend is verified, by
/// `tests/parse_memory.rs`.
pub fn large_body_parse_charge(len: usize, values: usize) -> u32 {
    let whole = eidola_common::engine_deployment::read_slot_bytes(len as u64, values as u64);
    u32::try_from(whole - len as u64).expect("a body's parse charge fits a u32")
}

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
/// parse are held unverified (empty only where a test builds a request by
/// hand).
#[derive(Default)]
pub struct BodyPermit(#[allow(dead_code)] Vec<OwnedSemaphorePermit>);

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
/// One that declares more, up to [`crate::MAX_REQUEST_BODY_BYTES`], is read up
/// to what it declares, under that many bytes of the large-body budget. Either
/// is refused (503) unread when its budget has no room, and one that declares
/// more than that is refused (413) unread. A body is held in one buffer as it
/// arrives ([`read_whole`]), so it takes what it is counted at however many
/// TCP segments carry it.
///
/// **Parse.** Once a body has arrived and its values are counted, and before
/// anything is parsed, its parse is counted too. A small body's
/// ([`small_body_parse_charge`]) is refused at once when there is no room
/// (503). A large body's ([`large_body_parse_charge`]) has a budget of its
/// own, and waits its turn for room there, up to
/// [`BodyBudgets::large_parse_wait`], before it is refused (503). So the
/// memory unverified bodies and their parses take is bounded by the three
/// budgets, whatever is sent.
///
/// **Time.** Every body is read under a deadline, and one that has not
/// arrived by then is refused (408). A small body's is fixed. A large one's
/// moves as it arrives, so that a slow sender has the time its body needs and
/// one that stops does not: [`BodyBudgets::large_grace`], and what its bytes
/// so far take at [`BodyBudgets::large_min_rate`]. A body's permits are
/// released then, or when the request is refused, completed, or dropped by a
/// client that went away.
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
    let large = declared.is_some_and(|len| len > crate::UNGATED_REQUEST_BODY_BYTES as u64);
    // Load, not an incident: `Overloaded` is answered without a log line.
    let no_room = |class| {
        rejected(class);
        let message = if large {
            "too many large requests are being read; try again"
        } else {
            "too many requests are being read; try again"
        };
        ServerError::Overloaded(message.to_string()).into_response()
    };
    let (budget, charge) = match declared {
        Some(len) if len > crate::MAX_REQUEST_BODY_BYTES as u64 => return Err(too_large()),
        Some(len) if large => (&budgets.large, len as u32),
        _ => (&budgets.small, small_body_charge(declared)),
    };
    let Ok(permit) = budget.clone().try_acquire_many_owned(charge) else {
        return Err(no_room("no_permit"));
    };
    let mut permits = vec![permit];
    let start = Instant::now();
    let expected = declared.map_or(0, |len| len as usize);
    let read = if large {
        let deadline = |arrived: usize| {
            let earned = arrived as u64 * 1_000 / budgets.large_min_rate;
            start + budgets.large_grace + Duration::from_millis(earned)
        };
        read_whole(body, expected, expected, deadline).await
    } else {
        let limit = crate::UNGATED_REQUEST_BODY_BYTES;
        read_whole(body, expected, limit, |_| start + budgets.small_timeout).await
    };
    let bytes = match read {
        Ok(bytes) => bytes,
        Err(BodyReadError::TooLarge) if !large => return Err(too_large()),
        Err(BodyReadError::TooLarge | BodyReadError::Broken) => {
            return Err(unreadable(StatusCode::BAD_REQUEST));
        }
        Err(BodyReadError::Late) => return Err(unreadable(StatusCode::REQUEST_TIMEOUT)),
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
    let parse = if large {
        let charge = large_body_parse_charge(bytes.len(), values);
        let room = budgets.large_parse.clone().acquire_many_owned(charge);
        let waited = tokio::time::timeout(budgets.large_parse_wait, room).await;
        waited.ok().and_then(Result::ok)
    } else {
        let charge = small_body_parse_charge(values);
        budgets.small.clone().try_acquire_many_owned(charge).ok()
    };
    let Some(parse) = parse else {
        return Err(no_room("no_parse_room"));
    };
    permits.push(parse);
    Ok((parts, bytes, BodyPermit(permits)))
}

/// Why [`read_whole`] could not read a body.
enum BodyReadError {
    /// It went past its limit.
    TooLarge,
    /// It failed to arrive whole.
    Broken,
    /// Its deadline passed.
    Late,
}

/// The body's bytes, copied as they arrive into one buffer: `expected` bytes
/// at first (what it declares), grown only as more arrives, to `limit` at
/// most. `deadline` gives, for the bytes arrived so far, until when more are
/// waited for.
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
    deadline: impl Fn(usize) -> Instant,
) -> Result<axum::body::Bytes, BodyReadError> {
    use futures_util::StreamExt;
    let mut buf = Vec::with_capacity(expected.min(limit));
    let mut frames = body.into_data_stream();
    loop {
        let next = tokio::time::timeout_at(deadline(buf.len()), frames.next());
        let Some(frame) = next.await.map_err(|_| BodyReadError::Late)? else {
            break;
        };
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
/// is forwarded from its bytes ([`ValidatedRequest`]), whose only constructor
/// parses exactly those bytes.
///
/// The content type and the JSON syntax are checked first by axum's own
/// extractor over a parse that keeps nothing; a body that fails any check is
/// refused by axum's parse of the strict type.
pub struct PaidRequest(pub ValidatedRequest, pub BodyPermit);

impl<S: Send + Sync> FromRequest<S> for PaidRequest {
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, bytes, permit) = checked_body::<items::Request>(req).await?;
        let body = read_body(parts.clone(), bytes.clone());
        let shape_ok = Json::<serde::de::IgnoredAny>::from_request(body, state)
            .await
            .is_ok();
        if shape_ok && let Ok(validated) = ValidatedRequest::from_bytes(bytes.clone()) {
            return Ok(Self(validated, permit));
        }
        parse_logged::<items::Request, S>(parts, bytes.clone(), state).await?;
        // axum accepted a body the strict parse refused; both parse the same
        // bytes with the same type, so this is not reached.
        ValidatedRequest::from_bytes(bytes)
            .map(|validated| Self(validated, permit))
            .map_err(|_| {
                ServerError::BadRequest {
                    message: "invalid request body".to_string(),
                }
                .into_response()
            })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::padding;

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

    fn posted(body: &str, content_type: Option<&str>) -> Request {
        let mut builder = Request::builder().method("POST");
        if let Some(content_type) = content_type {
            builder = builder.header("content-type", content_type);
        }
        builder
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// The paid route's extractor keeps the exact body bytes with the strict parse,
    /// and refuses everything the plain extractor refuses, identically.
    #[tokio::test]
    async fn the_paid_extractor_keeps_the_bytes_and_refuses_as_the_plain_one() {
        let valid = r#"{"model":"m", "input":[{"type":"message","role":"user","content":"hi"}]}"#;
        let PaidRequest(validated, _) =
            PaidRequest::from_request(posted(valid, Some("application/json")), &())
                .await
                .unwrap_or_else(|_| panic!("accepted"));
        assert_eq!(validated.raw(), valid.as_bytes());
        assert_eq!(validated.request().model, "m");

        let deep = format!("{}{}", "[".repeat(65), "]".repeat(65));
        let cases: Vec<(String, Option<&str>)> = vec![
            (
                r#"{"model":"m","input":[],"extra":1}"#.into(),
                Some("application/json"),
            ),
            (r#"{"model":"m","input":"#.into(), Some("application/json")),
            (r#"{"model":7,"input":[]}"#.into(), Some("application/json")),
            (valid.into(), None),
            (valid.into(), Some("text/plain")),
            (deep, Some("application/json")),
        ];
        for (body, content_type) in cases {
            let paid = match PaidRequest::from_request(posted(&body, content_type), &()).await {
                Ok(_) => panic!("accepted {body:?}"),
                Err(response) => refusal_of(response).await,
            };
            let plain =
                match LoggedJson::<items::Request>::from_request(posted(&body, content_type), &())
                    .await
                {
                    Ok(_) => panic!("the plain extractor accepted {body:?}"),
                    Err(response) => refusal_of(response).await,
                };
            assert_eq!(paid, plain, "{body:?} {content_type:?}");
        }
        // A suffixed JSON media type is JSON to both.
        assert!(
            PaidRequest::from_request(posted(valid, Some("application/vnd.x+json")), &())
                .await
                .is_ok()
        );
    }

    /// The size limits on the shaped router, at their boundaries: a body that
    /// declares its length is read up to `MAX_REQUEST_BODY_BYTES` (24 MiB,
    /// what a node reads less what forwarding can add) and refused one byte
    /// past it; one that declares none is read up to
    /// `UNGATED_REQUEST_BODY_BYTES`; a large body is refused
    /// while the large bodies' budget has no room, and a small one is not. Every refusal says what it is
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

        // With no room for the smallest large body, one is refused and a
        // small one is still read.
        let budget = crate::LARGE_BODY_READ_BUDGET_BYTES;
        let held = BODY_BUDGETS
            .large
            .acquire_many((budget - UNGATED) as u32)
            .await
            .unwrap();
        let (status, text) = post(UNGATED + 1, true).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("too many large requests"), "{text}");
        assert_eq!(post(UNGATED, true).await.0, StatusCode::OK);
        drop(held);
        assert_eq!(post(UNGATED + 1, true).await.0, StatusCode::OK);
        assert_eq!(BODY_BUDGETS.large.available_permits(), budget);
        assert_eq!(
            BODY_BUDGETS.large_parse.available_permits(),
            crate::LARGE_BODY_PARSE_BUDGET_BYTES
        );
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

    /// The gateway's budgets, with `small` bytes for small bodies and a fixed
    /// deadline of `timeout` for every body.
    fn test_budgets(small: usize, timeout: Duration) -> BodyBudgets {
        BodyBudgets {
            large_grace: timeout,
            large_min_rate: u64::MAX,
            small: Arc::new(Semaphore::new(small)),
            small_timeout: timeout,
            ..BodyBudgets::gateway()
        }
    }

    const LARGE: usize = crate::UNGATED_REQUEST_BODY_BYTES + 1;

    /// The permits of `budgets` not held: small, large, and large parses.
    fn free(budgets: &BodyBudgets) -> [usize; 3] {
        [&budgets.small, &budgets.large, &budgets.large_parse].map(|b| b.available_permits())
    }

    /// A JSON string of `len` bytes, sent whole with its length declared.
    fn string_request(len: usize) -> Request {
        Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .header("content-length", len)
            .body(axum::body::Body::from(format!(
                "\"{}\"",
                "x".repeat(len - 2)
            )))
            .unwrap()
    }

    /// Readers of `count` bodies that each declare `declared` bytes and stop
    /// after the first, once all hold their share of the large budget.
    async fn stalled(
        budgets: &Arc<BodyBudgets>,
        count: usize,
        declared: usize,
    ) -> Vec<tokio::task::JoinHandle<()>> {
        let before = budgets.large.available_permits();
        let readers = (0..count)
            .map(|_| {
                let budgets = budgets.clone();
                tokio::spawn(async move {
                    let _ = read_within(stalled_request(b"{", Some(declared)), &budgets).await;
                })
            })
            .collect();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while budgets.large.available_permits() != before - count * declared {
            assert!(
                std::time::Instant::now() < until,
                "the stalled bodies do not hold what they declare"
            );
            tokio::task::yield_now().await;
        }
        readers
    }

    async fn gone(readers: Vec<tokio::task::JoinHandle<()>>) {
        for reader in readers {
            reader.abort();
            let _ = reader.await;
        }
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
    /// ungated limit, at it, or past it) or that
    /// declares nothing is refused 408 at the deadline, and its share of the
    /// budget is free again.
    #[tokio::test]
    async fn an_incomplete_body_times_out_and_releases_its_budget() {
        use axum::http::StatusCode;
        let timeout = Duration::from_millis(200);
        let small = small_body_charge(None) as usize;
        let budgets = test_budgets(small, timeout);
        let whole = free(&budgets);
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
            assert_eq!(free(&budgets), whole, "{declared:?}");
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

    /// **Slow large bodies hold what they declare, and no more.** Within the
    /// gateway's own budgets, 511 of the smallest large bodies or 42 of the
    /// largest are read at once; while they stall, one that fits is still
    /// read, one that does not is refused, and small bodies are read as ever.
    /// Readers whose clients go away give back all they held.
    #[tokio::test]
    async fn many_slow_large_bodies_are_read_at_once() {
        use axum::http::StatusCode;
        for (declared, most) in [(LARGE, 511), (crate::MAX_REQUEST_BODY_BYTES, 42)] {
            let budgets = Arc::new(BodyBudgets::gateway());
            let whole = free(&budgets);
            assert_eq!(whole[1] / declared, most);
            let mut readers = stalled(&budgets, most - 1, declared).await;
            let read = read_within(string_request(declared), &budgets).await;
            assert!(read.is_ok(), "a body the budget has room for is read");
            drop(read);

            readers.extend(stalled(&budgets, 1, declared).await);
            let refused = read_within(string_request(declared), &budgets).await;
            let (status, text) = refused.err().expect("a body past the budget is refused");
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{text}");
            let small = string_request(crate::UNGATED_REQUEST_BODY_BYTES);
            assert!(read_within(small, &budgets).await.is_ok());
            assert_eq!(
                free(&budgets)[0],
                whole[0],
                "no large body takes small room"
            );

            gone(readers).await;
            assert_eq!(free(&budgets), whole);
        }
    }

    /// **Small bodies cannot keep a large one out either.**
    #[tokio::test]
    async fn a_large_body_is_read_while_small_ones_fill_their_budget() {
        let budgets = test_budgets(0, Duration::from_secs(60));
        assert!(read_within(string_request(2), &budgets).await.is_err());
        assert!(read_within(string_request(LARGE), &budgets).await.is_ok());
    }

    /// **A large body counts its length and then its parse, by its values**,
    /// each against its own budget, for as long as it is held: together what
    /// `read_slot_bytes` counts. At the limits that is the most any body
    /// takes, and the parse budget holds it.
    #[tokio::test]
    async fn a_large_body_is_counted_by_its_length_and_its_values() {
        use eidola_common::engine_deployment::read_slot_bytes;
        use eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES;
        let budgets = BodyBudgets::gateway();
        let whole = free(&budgets);
        let numbers = MAX_REQUEST_JSON_VALUES - 2;
        for len in [LARGE, crate::MAX_REQUEST_BODY_BYTES] {
            let dense = format!("[{}", "0,".repeat(numbers));
            let text = format!("\"{}\"]", "x".repeat(len - dense.len() - 3));
            let request = Request::builder()
                .header("content-length", len)
                .body(axum::body::Body::from(dense + &text))
                .unwrap();
            let permit = read_within(request, &budgets).await.unwrap();
            let now = free(&budgets);
            assert_eq!(whole[0], now[0]);
            assert_eq!(whole[1] - now[1], len);
            assert_eq!(
                (whole[1] - now[1] + whole[2] - now[2]) as u64,
                read_slot_bytes(len as u64, MAX_REQUEST_JSON_VALUES as u64)
            );
            drop(permit);
            assert_eq!(free(&budgets), whole);
        }
        assert_eq!(
            crate::LARGE_BODY_READ_BUDGET_BYTES + crate::LARGE_BODY_PARSE_BUDGET_BYTES,
            2 << 30,
            "what large bodies take in all, in the VM's 8 GiB"
        );
    }

    /// **A length that lies buys nothing.** A body longer than it declares is
    /// refused at its declared length; one that ends short holds what it
    /// declared; and one past the JSON limits is refused before its parse is
    /// counted. Each refusal gives back all it held.
    #[tokio::test]
    async fn a_large_body_that_lies_about_its_length_stays_within_it() {
        use axum::http::StatusCode;
        let budgets = BodyBudgets::gateway();
        let whole = free(&budgets);
        let declaring = |declared: usize, body: String| {
            Request::builder()
                .header("content-length", declared)
                .body(axum::body::Body::from(body))
                .unwrap()
        };
        let long = declaring(LARGE, "x".repeat(LARGE + 1));
        let (status, text) = read_within(long, &budgets).await.err().unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert_eq!(free(&budgets), whole);

        let short = declaring(crate::MAX_REQUEST_BODY_BYTES, "{}".into());
        let permit = read_within(short, &budgets).await.unwrap();
        assert_eq!(whole[1] - free(&budgets)[1], crate::MAX_REQUEST_BODY_BYTES);
        drop(permit);

        let values = eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES;
        let dense = format!("[{}0]{}", "0,".repeat(values), " ".repeat(LARGE));
        let parsing = budgets.large_parse.acquire_many(whole[2] as u32).await;
        let (status, text) = read_within(declaring(dense.len(), dense), &budgets)
            .await
            .err()
            .unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        drop(parsing);
        assert_eq!(free(&budgets), whole);
    }

    /// **A large body that has arrived waits for room to be parsed.** While
    /// others' parses hold that budget, it waits, and others are still read
    /// beside it; it goes on once there is room. One that waits past its time is
    /// refused (503, with `Retry-After`), and one whose client goes away
    /// stops waiting; both give back all they held.
    #[tokio::test(start_paused = true)]
    async fn a_large_body_that_has_arrived_waits_for_its_parse() {
        use axum::http::StatusCode;
        let whole = free(&BodyBudgets::gateway());
        let parse = large_body_parse_charge(LARGE, 1) as usize;
        let held = (whole[2] - parse + 1) as u32;
        let waiting = |budgets: &Arc<BodyBudgets>| {
            let budgets = budgets.clone();
            tokio::spawn(async move { read_within(string_request(LARGE), &budgets).await })
        };
        // The body waits once the parse budget's last permits are set aside
        // for it.
        let waits = async |budgets: &BodyBudgets| {
            let until = std::time::Instant::now() + Duration::from_secs(10);
            while budgets.large_parse.available_permits() > 0 {
                assert!(std::time::Instant::now() < until, "nothing waits");
                tokio::task::yield_now().await;
            }
        };

        let budgets = Arc::new(BodyBudgets::gateway());
        let parsing = budgets.large_parse.acquire_many(held).await.unwrap();
        let reader = waiting(&budgets);
        waits(&budgets).await;
        let others = stalled(&budgets, 3, crate::MAX_REQUEST_BODY_BYTES).await;
        tokio::time::sleep(LARGE_BODY_PARSE_WAIT - Duration::from_secs(1)).await;
        assert!(!reader.is_finished(), "it waits rather than being refused");
        drop(parsing);
        let permit = reader
            .await
            .unwrap()
            .expect("it is read once there is room");
        assert_eq!(whole[2] - free(&budgets)[2], parse);
        drop(permit);
        gone(others).await;
        assert_eq!(free(&budgets), whole);

        let parsing = budgets.large_parse.acquire_many(held).await.unwrap();
        let reader = waiting(&budgets);
        waits(&budgets).await;
        reader.abort();
        let _ = reader.await;
        drop(parsing);
        assert_eq!(free(&budgets), whole);

        let parsing = budgets.large_parse.acquire_many(held).await.unwrap();
        let start = Instant::now();
        let read = checked_body_within::<serde_json::Value>(string_request(LARGE), &budgets);
        let refused = tokio::time::timeout(2 * LARGE_BODY_PARSE_WAIT, read)
            .await
            .expect("the wait is bounded")
            .err()
            .expect("there was no room");
        let late = start.elapsed() - LARGE_BODY_PARSE_WAIT;
        assert!(late < Duration::from_secs(1), "{late:?}");
        assert!(
            refused
                .headers()
                .contains_key(axum::http::header::RETRY_AFTER)
        );
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(parsing);
        assert_eq!(free(&budgets), whole);
    }

    /// **A large body has the time its size needs, while it keeps coming.**
    /// At the gateway's own times, one sent a little above the slowest rate is read
    /// whole, long past the time a sender may stop for; one sent below the
    /// rate, or that stops part way, is refused (408) once it is that far
    /// behind, and gives back what it held.
    #[tokio::test(start_paused = true)]
    async fn a_large_body_must_keep_arriving() {
        use axum::http::StatusCode;
        use futures_util::StreamExt;
        // A body of spaces and a value, `rate` bytes sent every second until
        // `stop` bytes are.
        let sent_at = |len: usize, rate: usize, stop: usize| {
            let frames = futures_util::stream::unfold(0, move |sent| async move {
                if sent == len {
                    return None;
                }
                if sent >= stop {
                    std::future::pending::<()>().await;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
                let n = rate.min(len - sent);
                let mut frame = vec![b' '; n];
                if sent + n == len {
                    frame[n - 1] = b'0';
                }
                Some((Ok::<_, std::io::Error>(frame), sent + n))
            });
            Request::builder()
                .header("content-length", len)
                .body(axum::body::Body::from_stream(frames.boxed()))
                .unwrap()
        };
        let budgets = BodyBudgets::gateway();
        let whole = free(&budgets);
        let rate = LARGE_BODY_MIN_RATE as usize;
        let grace = LARGE_BODY_GRACE.as_secs_f64();
        let timed = async |request| {
            let start = Instant::now();
            let read = read_within(request, &budgets).await;
            (read, start.elapsed().as_secs_f64())
        };

        for len in [LARGE, crate::MAX_REQUEST_BODY_BYTES] {
            let (read, took) = timed(sent_at(len, rate + 1, len)).await;
            assert!(read.is_ok(), "{len} bytes at the slowest rate, {took} s");
            assert!(took > 2.0 * grace, "{took}");
            drop(read);

            // Half the rate: behind by the grace after twice that time.
            let (read, took) = timed(sent_at(len, rate / 2, len)).await;
            assert_eq!(read.err().unwrap().0, StatusCode::REQUEST_TIMEOUT);
            assert!((took - 2.0 * grace).abs() <= 2.0, "{took}");

            // Nothing after the first second's.
            let (read, took) = timed(sent_at(len, rate, rate)).await;
            assert_eq!(read.err().unwrap().0, StatusCode::REQUEST_TIMEOUT);
            assert!((took - grace).abs() <= 2.0, "{took}");
            assert_eq!(free(&budgets), whole);
        }
    }

    /// Paid requests, recovery and issuance read their bodies through the same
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
            items::ROUTE,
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
