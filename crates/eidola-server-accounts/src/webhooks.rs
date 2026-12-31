//! The Stripe webhook receiver: authenticate each delivery's exact bytes,
//! accept thin events only, and durably enqueue the event's identity for the
//! worker. It stores no payload and calls no provider API.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use eidola_billing::BillingError;
use eidola_billing::runtime::DatabaseHealth;
use eidola_billing::store::Store;
use eidola_billing::webhook::{EventError, SignatureError, parse_event, verify_signature};
use serde_json::json;

use crate::telemetry::metrics::{self, WebhookOutcome};

/// Largest webhook body read, in bytes.
pub const MAX_WEBHOOK_BYTES: usize = 2 * 1024 * 1024;

/// Consecutive deliveries failing one way, with none verified between, that
/// read as misconfiguration rather than noise.
const FAILING_STREAK: u32 = 5;

/// A run of one delivery failure with no verified delivery between, warned
/// once when it reaches [`FAILING_STREAK`] and re-armed by a verified one.
struct FailingStreak {
    failures: AtomicU32,
    warned: AtomicBool,
}

impl FailingStreak {
    const fn new() -> Self {
        Self {
            failures: AtomicU32::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// Count a failure; returns true when this one completes the streak and
    /// the condition has not been warned since the last verified delivery.
    fn fail(&self) -> bool {
        self.failures.fetch_add(1, Ordering::Relaxed) + 1 >= FAILING_STREAK
            && !self.warned.swap(true, Ordering::Relaxed)
    }

    fn reset(&self) {
        self.failures.store(0, Ordering::Relaxed);
        self.warned.store(false, Ordering::Relaxed);
    }
}

/// What the webhook route holds: the signing secret, and the state of the
/// conditions it warns about.
pub struct Receiver {
    store: Store,
    secret: String,
    database: Arc<DatabaseHealth>,
    bad_signatures: FailingStreak,
    stale_timestamps: FailingStreak,
}

impl Receiver {
    /// A receiver verifying deliveries against `secret`, which must not be
    /// empty. It has no provider API client.
    pub fn new(
        store: Store,
        secret: String,
        database: Arc<DatabaseHealth>,
    ) -> Result<Self, BillingError> {
        if secret.is_empty() {
            return Err(BillingError::Invalid(
                "STRIPE_WEBHOOK_SECRET is required".into(),
            ));
        }
        Ok(Self {
            store,
            secret,
            database,
            bad_signatures: FailingStreak::new(),
            stale_timestamps: FailingStreak::new(),
        })
    }
}

/// `POST /v1/webhooks/stripe`: authenticate a thin event and enqueue its
/// identity. Answered `503` when this deployment has no webhook secret.
pub async fn stripe_webhook(
    State(app): State<crate::AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let Some(state) = app.webhooks.as_ref() else {
        metrics::webhook_delivery("unknown", WebhookOutcome::Unconfigured);
        return receiver_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "webhook receiver is not configured",
        );
    };
    let body = match body {
        Ok(body) => body,
        Err(rejection) => {
            let outcome = if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
                WebhookOutcome::TooLarge
            } else {
                WebhookOutcome::Unreadable
            };
            metrics::webhook_delivery("unknown", outcome);
            return rejection.into_response();
        }
    };
    let Some(signature) = headers
        .get("stripe-signature")
        .and_then(|value| value.to_str().ok())
    else {
        metrics::webhook_delivery("unknown", WebhookOutcome::MissingSignature);
        return receiver_error(StatusCode::BAD_REQUEST, "missing stripe-signature header");
    };
    if let Err(reason) = verify_signature(signature, &body, &state.secret) {
        let outcome = match reason {
            SignatureError::Stale => WebhookOutcome::StaleTimestamp,
            SignatureError::Mismatch => WebhookOutcome::BadSignature,
            SignatureError::Malformed => WebhookOutcome::MalformedSignature,
        };
        metrics::webhook_delivery("unknown", outcome);
        if reason == SignatureError::Mismatch && state.bad_signatures.fail() {
            tracing::warn!(
                "the last {FAILING_STREAK} signed webhook deliveries all failed signature \
                 verification: STRIPE_WEBHOOK_SECRET may not be this endpoint's signing secret"
            );
        }
        if reason == SignatureError::Stale && state.stale_timestamps.fail() {
            tracing::warn!(
                "the last {FAILING_STREAK} webhook deliveries were all signed more than five \
                 minutes from this host's clock: check its time synchronization"
            );
        }
        return receiver_error(StatusCode::BAD_REQUEST, "invalid webhook signature");
    }
    state.bad_signatures.reset();
    state.stale_timestamps.reset();
    let event = match parse_event(&body) {
        Ok(Some(event)) => event,
        Ok(None) => {
            metrics::webhook_delivery("unsupported", WebhookOutcome::UnsupportedAck);
            return StatusCode::OK.into_response();
        }
        Err(reason) => {
            let outcome = match reason {
                EventError::Snapshot => WebhookOutcome::SnapshotRefused,
                EventError::Malformed(_) => WebhookOutcome::Malformed,
            };
            metrics::webhook_delivery("unknown", outcome);
            return receiver_error(StatusCode::BAD_REQUEST, &reason.to_string());
        }
    };
    let event_type = eidola_billing::metrics::job_type_label(&event.kind);
    let result = state
        .store
        .enqueue_event(&event.id, &event.kind, &event.object_id)
        .await;
    state
        .database
        .observe("server", result.as_ref().map(|_| ()));
    match result {
        Ok(stored) => {
            metrics::webhook_delivery(
                event_type,
                if stored {
                    WebhookOutcome::Stored
                } else {
                    WebhookOutcome::Duplicate
                },
            );
            StatusCode::OK.into_response()
        }
        Err(error) => {
            let outcome = match error {
                BillingError::ProtocolUnconfigured | BillingError::ProtocolIncompatible => {
                    WebhookOutcome::ProtocolRefused
                }
                BillingError::Conflict(_) => WebhookOutcome::Conflict,
                _ => WebhookOutcome::DbFailed,
            };
            metrics::webhook_delivery(event_type, outcome);
            receiver_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "could not persist billing event",
            )
        }
    }
}

fn receiver_error(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failing streak warns once when it reaches its length, and again only
    /// after a verified delivery has reset it.
    #[test]
    fn a_failing_streak_warns_once_until_reset() {
        let streak = FailingStreak::new();
        for _ in 1..FAILING_STREAK {
            assert!(!streak.fail());
        }
        assert!(streak.fail());
        assert!(!streak.fail());
        streak.reset();
        for _ in 1..FAILING_STREAK {
            assert!(!streak.fail());
        }
        assert!(streak.fail());
    }
}
