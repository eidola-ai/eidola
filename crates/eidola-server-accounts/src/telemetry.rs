//! OpenTelemetry for the account service: metrics and logs over OTLP, enabled
//! when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and not empty, read under the
//! process's prefix like every other variable (`eidola_telemetry::OtlpConfig`
//! lists the rest).
//!
//! No traces are exported: a span per request would carry each account's
//! request timing for no signal the counters below do not already give.
//!
//! Labels come from fixed sets only (`eidola_billing::metrics` holds the
//! shared billing instruments and their rules): never an account, customer,
//! event or issuance identifier, and never an amount. Logs are for operator
//! misconfiguration and incidents, once per condition or change of state,
//! never a line per request or delivery.

use eidola_common::env::Env;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The service name telemetry carries unless `OTEL_SERVICE_NAME` says
/// otherwise.
pub const SERVICE_NAME: &str = "eidola-server-accounts";

/// Holds the OTel providers so they can be flushed and shut down.
pub struct OtelGuard {
    meter_provider: opentelemetry_sdk::metrics::SdkMeterProvider,
    logger_provider: opentelemetry_sdk::logs::SdkLoggerProvider,
}

impl OtelGuard {
    /// Flush and shut down both providers.
    pub fn shutdown(self) {
        if let Err(e) = self.meter_provider.shutdown() {
            eprintln!("otel: meter provider shutdown error: {e}");
        }
        if let Err(e) = self.logger_provider.shutdown() {
            eprintln!("otel: logger provider shutdown error: {e}");
        }
    }
}

/// Install the log subscriber (stderr, plus the OTLP log bridge when
/// enabled) and, when enabled, the global meter provider. Returns the guard
/// when OTLP export is enabled.
pub fn init(env: &Env) -> Option<OtelGuard> {
    let otel =
        eidola_telemetry::OtlpConfig::read(|name| env.var(name), SERVICE_NAME).map(|config| {
            let timeouts = config.timeouts();
            let [metrics_client, logs_client] = eidola_telemetry::otlp_http_clients(
                eidola_billing::tls_config(),
                [timeouts.metrics, timeouts.logs],
            );
            // Replicas share a service name; the instance keeps
            // their cumulative series apart. It names this process only.
            let resource = config.resource([opentelemetry::KeyValue::new(
                "service.instance.id",
                uuid::Uuid::new_v4().to_string(),
            )]);
            let meter_provider = config.meter_provider(resource.clone(), metrics_client);
            opentelemetry::global::set_meter_provider(meter_provider.clone());
            let logger_provider = config.logger_provider(resource, logs_client);
            OtelGuard {
                meter_provider,
                logger_provider,
            }
        });

    let log_layer = otel.as_ref().map(|guard| {
        opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge::new(
            &guard.logger_provider,
        )
    });
    tracing_subscriber::registry()
        .with(log_filter(&env.var("RUST_LOG").unwrap_or_default()))
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(log_layer)
        .init();

    otel
}

/// The prefixed `RUST_LOG`, defaulting to `error`, with billing's own crates
/// at `info` and `hyper` at `warn`.
fn log_filter(rust_log: &str) -> EnvFilter {
    eidola_telemetry::log_filter(
        rust_log,
        &[
            "eidola_billing=info",
            "eidola_server_accounts=info",
            "hyper=warn",
        ],
    )
}

/// The server's own instruments. The billing workflow's live in
/// `eidola_billing::metrics`, beside the workflow they count.
pub mod metrics {
    use std::sync::LazyLock;
    use std::time::Duration;

    use opentelemetry::KeyValue;
    use opentelemetry::metrics::{Counter, Histogram};

    fn meter() -> opentelemetry::metrics::Meter {
        opentelemetry::global::meter("eidola-server-accounts")
    }

    /// Second-scale buckets: a request is a few database round trips, or one
    /// Stripe call.
    const LATENCY_BUCKETS: &[f64] = &[
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    ];

    /// Every `outcome` a webhook delivery is counted under.
    pub const WEBHOOK_OUTCOMES: &[&str] = &[
        "stored",
        "duplicate",
        "unsupported_ack",
        "missing_signature",
        "malformed_signature",
        "bad_signature",
        "stale_timestamp",
        "snapshot_refused",
        "malformed",
        "too_large",
        "unreadable",
        "conflict",
        "protocol_refused",
        "db_failed",
        "unconfigured",
    ];

    /// Stripe webhook deliveries, by `event_type` (a supported Stripe event
    /// type, `unsupported` for an authenticated thin event of another type,
    /// or `unknown` for a delivery refused before its type was read) and
    /// `outcome` ([`WEBHOOK_OUTCOMES`]).
    static WEBHOOK_DELIVERIES: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("billing.webhook.deliveries")
            .with_description("Stripe webhook deliveries, by event type and outcome")
            .build()
    });

    pub fn webhook_delivery(event_type: &'static str, outcome: &'static str) {
        debug_assert!(WEBHOOK_OUTCOMES.contains(&outcome), "{outcome}");
        WEBHOOK_DELIVERIES.add(
            1,
            &[
                KeyValue::new("event_type", event_type),
                KeyValue::new("outcome", outcome),
            ],
        );
    }

    /// HTTP request duration, by method, route (the matched route template,
    /// fixed in code, or `unmatched`) and status, named as the gateway names
    /// its own.
    static HTTP_REQUEST_DURATION: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("http.server.request.duration")
            .with_description("Duration of HTTP server requests")
            .with_unit("s")
            .with_boundaries(LATENCY_BUCKETS.to_vec())
            .build()
    });

    pub fn http_request(method: &'static str, route: String, status: u16, elapsed: Duration) {
        HTTP_REQUEST_DURATION.record(
            elapsed.as_secs_f64(),
            &[
                KeyValue::new("http.request.method", method),
                KeyValue::new("http.route", route),
                KeyValue::new("http.response.status_code", i64::from(status)),
            ],
        );
    }

    /// Every `outcome` an issuance request is counted under.
    pub const ISSUANCE_OUTCOMES: &[&str] = &[
        "issued",
        "replayed",
        "mismatch",
        "insufficient",
        "terms_required",
        "key_retired",
        "key_pending",
        "closed",
        "unconfigured",
        "invalid",
        "failed",
    ];

    /// Issuance authorization requests, by `outcome` ([`ISSUANCE_OUTCOMES`]):
    /// `issued`, `replayed` (a stored issuance authorized again),
    /// `mismatch` (an idempotency key reused for another request),
    /// `insufficient`, `terms_required`, `key_retired`, `key_pending`,
    /// `closed`, `unconfigured` (no authorization key), `overloaded` (refused
    /// for load before its proof was checked), `invalid` (a malformed
    /// request) or `failed` (anything else).
    static CREDENTIAL_ISSUANCE: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.issuance")
            .with_description("Issuance authorization requests, by outcome")
            .build()
    });

    pub fn credential_issuance(outcome: &'static str) {
        debug_assert!(ISSUANCE_OUTCOMES.contains(&outcome), "{outcome}");
        CREDENTIAL_ISSUANCE.add(1, &[KeyValue::new("outcome", outcome)]);
    }

    /// The credits of every issuance debited, with no attribute: a retry
    /// authorized again from what was stored debits nothing and is not
    /// counted. Compared against the gateway's `credentials.issued_credits`
    /// to catch credit signed but never debited, and credit debited but
    /// never signed.
    static CREDENTIAL_DEBITED_CREDITS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.debited_credits")
            .with_description("Credits of every issuance debited")
            .with_unit("{credit}")
            .build()
    });

    pub fn credential_debited(credits: i64) {
        CREDENTIAL_DEBITED_CREDITS.add(credits.unsigned_abs(), &[]);
    }

    /// Terms-feed polls, by `document` (the fixed list in `terms`) and
    /// `outcome`: `recorded` (a new version), `unchanged`, `conflict` (a
    /// published version's bytes changed without a new version),
    /// `record_failed` (the database write failed) or `fetch_failed`.
    pub static TERMS_FEED_POLLS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("terms.feed.polls")
            .with_description("Terms-feed polls per document, by outcome")
            .build()
    });
}
