//! Request errors.
//!
//! An [`ApiError`] has two renderings. The response body (`to_body`) goes only to the
//! caller, over its own connection, and may describe what was wrong with the request.
//! `Display` is what reaches the logs, and it is the variant's fixed category alone: no
//! message here may interpolate anything derived from a request (a prompt, a token count,
//! a cache key, a serde message quoting a value). The same rule as the gateway's
//! `ServerError`, made structural: the only variants that carry text carry it for the
//! response, and `Display` never prints it.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use eidola_common::engine_protocol::DeclaredPrefixRefusal;

/// Why a request was refused or failed.
#[derive(Debug)]
pub enum ApiError {
    /// No or wrong gateway token (401).
    Unauthorized,
    /// No `X-Eidola-Weights-Sha256` header (428).
    WeightsHashRequired,
    /// The header names other weights than this node serves (412). Refused before the
    /// body is read.
    WeightsHashMismatch,
    /// A model other than the one this node serves (404).
    ModelNotFound,
    /// The body is malformed or outside the accepted subset (400).
    InvalidRequest(String),
    /// The prompt does not fit the model length or the node's KV memory (400).
    ContextLengthExceeded(String),
    /// The body exceeds the size limit (413).
    PayloadTooLarge,
    /// Every admission slot is taken (503); retry elsewhere or later.
    Overloaded,
    /// The node is shutting down and runs nothing more (503); refused before anything
    /// of the request was computed (`crate::drain`). Retry elsewhere.
    Draining,
    /// The engine has stopped (503).
    Unavailable,
    /// A failure on this side (500). The text is authored here and content-free.
    Internal(&'static str),
    /// The request's declared cached prefix does not hold (409): the prefix cache does
    /// not have it, or the prompt is longer than the declaration allows. Raised after the
    /// prompt was rendered and tokenized, before anything of it was computed.
    DeclaredPrefix(DeclaredPrefixRefusal),
}

/// The longest message an error carries, in bytes. A message can quote the request
/// (serde names an unknown field, a parser the text it refused), and a refusal is answered
/// after the request's admission permit and preparation slot are given back: the
/// message is cut here, so an answer never holds more than this of the request.
pub const MAX_MESSAGE_BYTES: usize = 1024;

/// `message`, cut to [`MAX_MESSAGE_BYTES`] at a character boundary, with `…` where it
/// was cut.
fn bounded(message: String) -> String {
    if message.len() <= MAX_MESSAGE_BYTES {
        return message;
    }
    bounded_display(&message)
}

/// `message`'s rendering, written no further than [`MAX_MESSAGE_BYTES`] (so a long one
/// is never rendered whole), cut at a character boundary with `…` where it was cut.
fn bounded_display(message: &dyn std::fmt::Display) -> String {
    struct Capped(String, bool);
    impl std::fmt::Write for Capped {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let room = MAX_MESSAGE_BYTES - self.0.len();
            if s.len() <= room {
                self.0.push_str(s);
                return Ok(());
            }
            let mut end = room;
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            self.0.push_str(&s[..end]);
            self.1 = true;
            Err(std::fmt::Error)
        }
    }
    let mut out = Capped(String::new(), false);
    let _ = std::fmt::write(&mut out, format_args!("{message}"));
    if out.1 {
        let mut end = out.0.len().min(MAX_MESSAGE_BYTES - '…'.len_utf8());
        while !out.0.is_char_boundary(end) {
            end -= 1;
        }
        out.0.truncate(end);
        out.0.push('…');
    }
    out.0
}

impl ApiError {
    /// An invalid request, its message cut to [`MAX_MESSAGE_BYTES`].
    pub fn invalid(message: impl Into<String>) -> Self {
        ApiError::InvalidRequest(bounded(message.into()))
    }

    /// A strict-deserialization failure. serde's message quotes offending values, which
    /// is fine for the caller (it sent them) and is why `Display` never prints it; cut to
    /// [`MAX_MESSAGE_BYTES`].
    pub fn from_serde(e: serde_json::Error) -> Self {
        struct Message(serde_json::Error);
        impl std::fmt::Display for Message {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "invalid request body: {}", self.0)
            }
        }
        ApiError::InvalidRequest(bounded_display(&Message(e)))
    }

    pub fn status(&self) -> StatusCode {
        match self {
            ApiError::Unauthorized => StatusCode::UNAUTHORIZED,
            ApiError::WeightsHashRequired => StatusCode::PRECONDITION_REQUIRED,
            ApiError::WeightsHashMismatch => StatusCode::PRECONDITION_FAILED,
            ApiError::ModelNotFound => StatusCode::NOT_FOUND,
            ApiError::InvalidRequest(_) | ApiError::ContextLengthExceeded(_) => {
                StatusCode::BAD_REQUEST
            }
            ApiError::PayloadTooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            ApiError::Overloaded | ApiError::Draining | ApiError::Unavailable => {
                StatusCode::SERVICE_UNAVAILABLE
            }
            ApiError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
            ApiError::DeclaredPrefix(_) => {
                StatusCode::from_u16(DeclaredPrefixRefusal::STATUS).expect("a valid status code")
            }
        }
    }

    /// The OpenAI `error.type`, spelled by `eidola_common::engine_protocol::error_type`.
    pub fn error_type(&self) -> &'static str {
        use eidola_common::engine_protocol::error_type as t;
        match self {
            ApiError::Unauthorized => t::AUTHENTICATION_ERROR,
            ApiError::WeightsHashRequired => t::WEIGHTS_HASH_REQUIRED,
            ApiError::WeightsHashMismatch => t::WEIGHTS_HASH_MISMATCH,
            ApiError::ModelNotFound => t::MODEL_NOT_FOUND,
            ApiError::InvalidRequest(_) => t::INVALID_REQUEST,
            ApiError::ContextLengthExceeded(_) => t::CONTEXT_LENGTH_EXCEEDED,
            ApiError::PayloadTooLarge => t::REQUEST_TOO_LARGE,
            ApiError::Overloaded => t::OVERLOADED,
            ApiError::Draining => t::DRAINING,
            ApiError::Unavailable => t::ENGINE_UNAVAILABLE,
            ApiError::Internal(_) => t::INTERNAL_ERROR,
            ApiError::DeclaredPrefix(r) => r.error_type(),
        }
    }

    fn message(&self) -> String {
        match self {
            ApiError::Unauthorized => "missing or invalid gateway token".into(),
            ApiError::WeightsHashRequired => {
                "X-Eidola-Weights-Sha256 is required on every chat request".into()
            }
            ApiError::WeightsHashMismatch => {
                "X-Eidola-Weights-Sha256 does not match the weights this node serves".into()
            }
            ApiError::ModelNotFound => "this node does not serve that model".into(),
            ApiError::InvalidRequest(m) | ApiError::ContextLengthExceeded(m) => bounded_display(m),
            ApiError::PayloadTooLarge => "request body too large".into(),
            ApiError::Overloaded => "the node is at capacity; retry later".into(),
            ApiError::Draining => "the node is shutting down; retry elsewhere".into(),
            ApiError::Unavailable => "the engine is not running".into(),
            ApiError::Internal(m) => bounded_display(m),
            ApiError::DeclaredPrefix(DeclaredPrefixRefusal::Missing) => {
                "the prefix cache does not hold the declared cached prefix under this cache_key"
                    .into()
            }
            ApiError::DeclaredPrefix(DeclaredPrefixRefusal::OverBudget) => {
                "the prompt has more tokens than cached_prefix allows".into()
            }
        }
    }

    /// The response body: `{"error": {"message", "type", "code"}}`.
    pub fn to_body(&self) -> serde_json::Value {
        serde_json::json!({
            "error": {
                "message": self.message(),
                "type": self.error_type(),
                "code": serde_json::Value::Null,
            }
        })
    }
}

/// The log-safe rendering: the category only.
impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::Internal(m) => write!(f, "internal_error: {m}"),
            other => f.write_str(other.error_type()),
        }
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        // Nothing is logged per request: the snapshot counts failures
        // (`AppState::failed`, `streams_failed`) and refusals by kind.
        (self.status(), axum::Json(self.to_body())).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A message that quotes the request is cut to `MAX_MESSAGE_BYTES`, at a character
    /// boundary; a short one is kept whole.
    #[test]
    fn messages_are_bounded() {
        assert_eq!(ApiError::invalid("short").message(), "short");
        let exact = "x".repeat(MAX_MESSAGE_BYTES);
        assert_eq!(ApiError::invalid(exact.clone()).message(), exact);
        for long in ["y".repeat(40 << 20), "é".repeat(MAX_MESSAGE_BYTES)] {
            let m = ApiError::invalid(long.clone()).message();
            assert!(
                m.len() <= MAX_MESSAGE_BYTES && m.ends_with('…'),
                "{}",
                m.len()
            );
            assert!(long.starts_with(m.trim_end_matches('…')));
        }
        for e in [
            ApiError::InvalidRequest("x".repeat(MAX_MESSAGE_BYTES + 1)),
            ApiError::ContextLengthExceeded("é".repeat(MAX_MESSAGE_BYTES)),
            ApiError::Internal(std::str::from_utf8(&[b'x'; MAX_MESSAGE_BYTES + 1]).unwrap()),
        ] {
            assert!(e.message().len() <= MAX_MESSAGE_BYTES);
        }
        assert_eq!(bounded_display(&exact), exact);
        let field = "z".repeat(1 << 20);
        let e = serde_json::from_str::<crate::api::ChatCompletionRequest>(&format!(
            r#"{{"{field}":1}}"#
        ))
        .unwrap_err();
        let m = ApiError::from_serde(e).message();
        assert!(
            m.len() <= MAX_MESSAGE_BYTES && m.starts_with("invalid request body: unknown field"),
            "{} bytes",
            m.len()
        );
    }

    /// A gateway sends a refused request to another node only when
    /// `refused_before_admission` says so, so exactly the refusals raised
    /// before anything is computed may say so: the token and weights checks
    /// (before the body is read), the model check (before preparation),
    /// `Overloaded` (no admission permit taken), and `Draining` (no permit taken,
    /// or none computed with: `crate::drain`). `Unavailable` can
    /// come after the engine ran the request, and must not.
    #[test]
    fn only_pre_admission_refusals_say_so() {
        use eidola_common::engine_protocol::{PreAdmission, refused_before_admission};
        let cases = [
            (ApiError::Unauthorized, Some(PreAdmission::Misconfigured)),
            (
                ApiError::WeightsHashRequired,
                Some(PreAdmission::Misconfigured),
            ),
            (
                ApiError::WeightsHashMismatch,
                Some(PreAdmission::Misconfigured),
            ),
            (ApiError::ModelNotFound, Some(PreAdmission::Misconfigured)),
            (ApiError::Overloaded, Some(PreAdmission::Overloaded)),
            (ApiError::Draining, Some(PreAdmission::Draining)),
            (ApiError::Unavailable, None),
            (ApiError::invalid("x"), None),
            (ApiError::ContextLengthExceeded("x".into()), None),
            (ApiError::PayloadTooLarge, None),
            (ApiError::Internal("x"), None),
            (
                ApiError::DeclaredPrefix(DeclaredPrefixRefusal::Missing),
                None,
            ),
            (
                ApiError::DeclaredPrefix(DeclaredPrefixRefusal::OverBudget),
                None,
            ),
        ];
        for (e, expected) in cases {
            assert_eq!(
                refused_before_admission(e.status().as_u16(), e.error_type()),
                expected,
                "{e}"
            );
        }
    }

    /// The two declared-prefix refusals read as exactly themselves on the wire, and as
    /// nothing else: every other refusal is no declared-prefix refusal.
    #[test]
    fn declared_prefix_refusals_say_so_and_nothing_else_does() {
        use eidola_common::engine_protocol::declared_prefix_refusal;
        for r in [
            DeclaredPrefixRefusal::Missing,
            DeclaredPrefixRefusal::OverBudget,
        ] {
            let e = ApiError::DeclaredPrefix(r);
            assert_eq!(e.status().as_u16(), 409);
            assert_eq!(
                declared_prefix_refusal(e.status().as_u16(), e.error_type()),
                Some(r)
            );
        }
        for e in [
            ApiError::Unauthorized,
            ApiError::WeightsHashRequired,
            ApiError::WeightsHashMismatch,
            ApiError::ModelNotFound,
            ApiError::invalid("x"),
            ApiError::ContextLengthExceeded("x".into()),
            ApiError::PayloadTooLarge,
            ApiError::Overloaded,
            ApiError::Draining,
            ApiError::Unavailable,
            ApiError::Internal("x"),
        ] {
            assert_eq!(
                declared_prefix_refusal(e.status().as_u16(), e.error_type()),
                None,
                "{e}"
            );
        }
    }

    #[test]
    fn display_never_carries_the_response_message() {
        let e =
            ApiError::from_serde(serde_json::from_str::<u32>("\"my secret prompt\"").unwrap_err());
        assert_eq!(e.to_string(), "invalid_request_error");
        assert!(e.to_body().to_string().contains("my secret prompt"));
        let e = ApiError::ContextLengthExceeded("prompt is 9001 tokens".into());
        assert_eq!(e.to_string(), "context_length_exceeded");
    }
}
