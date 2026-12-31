//! Errors, as the client and as the logs see them.

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// The JSON body of every refusal: OpenAI's error shape.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
}

impl ErrorResponse {
    pub fn new(message: impl Into<String>, error_type: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                code: None,
            },
        }
    }
}

/// Errors that can occur during request processing.
#[derive(Debug)]
pub enum ServerError {
    /// Client sent a bad request (400).
    BadRequest { message: String },
    /// Authentication failed (401).
    Unauthorized { message: String },
    /// Insufficient credit balance (402).
    PaymentRequired { message: String },
    /// Resource not found (404).
    NotFound { message: String },
    /// Conflict with existing state (409).
    Conflict { message: String },
    /// The account has not accepted the currently required terms of service
    /// or privacy policy versions (428): fetch `GET /v1/terms`, accept with
    /// `POST /v1/account/terms`.
    TermsAcceptanceRequired { message: String },
    /// Service unavailable (503).
    ServiceUnavailable(String),
    /// At capacity for this work, and refused before doing any (503, with
    /// [`RETRY_AFTER_SECS`] in `Retry-After`). Load, not an incident: not
    /// logged.
    Overloaded(String),
    /// A network error talking to the payment provider (502).
    Network(String),
    /// The payment provider's answer could not be read (502).
    Parse(String),
    /// Internal server error (500).
    Internal(String),
}

impl From<eidola_billing::BillingError> for ServerError {
    fn from(error: eidola_billing::BillingError) -> Self {
        use eidola_billing::BillingError;
        match error {
            BillingError::Invalid(message) => Self::BadRequest { message },
            BillingError::Conflict(message) => Self::Conflict { message },
            BillingError::NotFound(message) => Self::NotFound { message },
            BillingError::RequiresReview(_) => Self::Conflict {
                message: "billing requires support review".into(),
            },
            BillingError::Database(message) => Self::Internal(message),
            BillingError::Network(message) => Self::Network(message),
            BillingError::Parse(message) => Self::Parse(message),
            BillingError::ServiceUnavailable(message) => Self::ServiceUnavailable(message),
            error @ (BillingError::Busy
            | BillingError::SchemaBehind
            | BillingError::ProtocolUnconfigured
            | BillingError::ProtocolIncompatible) => Self::ServiceUnavailable(error.to_string()),
            // The message is the provider's HTTP status and nothing else.
            BillingError::ProviderRejected(message) => Self::ServiceUnavailable(format!(
                "payment provider could not complete the operation ({message})"
            )),
        }
    }
}

impl ServerError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::BadRequest { .. } => StatusCode::BAD_REQUEST,
            Self::Unauthorized { .. } => StatusCode::UNAUTHORIZED,
            Self::PaymentRequired { .. } => StatusCode::PAYMENT_REQUIRED,
            Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::TermsAcceptanceRequired { .. } => StatusCode::PRECONDITION_REQUIRED,
            Self::ServiceUnavailable(_) | Self::Overloaded(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Network(_) | Self::Parse(_) => StatusCode::BAD_GATEWAY,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn to_error_response(&self) -> ErrorResponse {
        match self {
            Self::BadRequest { message } => ErrorResponse::new(message, "invalid_request_error"),
            Self::Unauthorized { message } => ErrorResponse::new(message, "authentication_error"),
            Self::PaymentRequired { message } => {
                ErrorResponse::new(message, "insufficient_balance")
            }
            Self::NotFound { message } => ErrorResponse::new(message, "not_found"),
            Self::Conflict { message } => ErrorResponse::new(message, "conflict"),
            Self::TermsAcceptanceRequired { message } => {
                ErrorResponse::new(message, "terms_acceptance_required")
            }
            Self::ServiceUnavailable(message) => ErrorResponse::new(message, "service_unavailable"),
            Self::Overloaded(message) => ErrorResponse::new(message, "overloaded"),
            Self::Network(message) | Self::Parse(message) => {
                ErrorResponse::new(message, "upstream_error")
            }
            Self::Internal(message) => ErrorResponse::new(message, "internal_error"),
        }
    }
}

/// The log rendering. Every message is authored by this crate from constants
/// or describes a shape failure, never a request's values; keep it that way.
impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadRequest { message } => write!(f, "bad request: {message}"),
            Self::Unauthorized { message } => write!(f, "unauthorized: {message}"),
            Self::PaymentRequired { .. } => write!(f, "payment required"),
            Self::NotFound { message } => write!(f, "not found: {message}"),
            Self::Conflict { message } => write!(f, "conflict: {message}"),
            Self::TermsAcceptanceRequired { message } => {
                write!(f, "terms acceptance required: {message}")
            }
            Self::ServiceUnavailable(message) => write!(f, "service unavailable: {message}"),
            Self::Overloaded(message) => write!(f, "overloaded: {message}"),
            Self::Network(message) => write!(f, "network error: {message}"),
            Self::Parse(message) => write!(f, "parse error: {message}"),
            Self::Internal(message) => write!(f, "internal error: {message}"),
        }
    }
}

impl std::error::Error for ServerError {}

/// How long an [`ServerError::Overloaded`] refusal asks its client to wait
/// before trying again, in seconds: fixed, so it says nothing about the load.
pub const RETRY_AFTER_SECS: u32 = 1;

/// A 5xx is logged, as the incident it should be; a refusal, including one
/// for load ([`ServerError::Overloaded`]), is not. A log line per refusal
/// would be a timestamped record of each account's requests, and
/// `http.server.request.duration` already counts responses by route and
/// status.
impl axum::response::IntoResponse for ServerError {
    fn into_response(self) -> axum::response::Response {
        let status = self.status_code();
        if let Self::Overloaded(_) = self {
            return (
                status,
                [(axum::http::header::RETRY_AFTER, RETRY_AFTER_SECS)],
                axum::Json(self.to_error_response()),
            )
                .into_response();
        }
        if status.is_server_error() {
            tracing::error!(status = status.as_u16(), "{self}");
        }
        (status, axum::Json(self.to_error_response())).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wire shape clients parse: `{"error": {"message", "type", "code"}}`.
    #[test]
    fn a_refusal_has_the_openai_error_shape() {
        let body = serde_json::to_value(
            ServerError::PaymentRequired {
                message: "insufficient balance".into(),
            }
            .to_error_response(),
        )
        .unwrap();
        assert_eq!(
            body,
            serde_json::json!({"error": {
                "message": "insufficient balance",
                "type": "insufficient_balance",
                "code": null
            }})
        );
    }
}
