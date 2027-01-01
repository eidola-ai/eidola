//! OpenTelemetry for the account service: metrics, logs and client-directed
//! traces over OTLP, enabled when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and not
//! empty, read under the process's prefix like every other variable
//! (`eidola_telemetry::OtlpConfig` lists the rest).
//!
//! Labels come from fixed sets only (`eidola_billing::metrics` holds the
//! shared billing instruments and their rules): never an account, customer,
//! event or issuance identifier, and never an amount. Logs are for operator
//! misconfiguration and incidents, once per condition or change of state,
//! never a line per request or delivery.
//!
//! # Traces are exported only on request
//!
//! Every request opens an `http.request` span (`eidola_telemetry::http`),
//! with a `db.*` span beneath it for each query and pool checkout (`db`, and
//! the billing store's methods this service calls) and a `stripe.request` span for each
//! Stripe call. A trace leaves the process only when the request asked for
//! it with a sampled `traceparent` (`eidola_telemetry::trace`), as on the
//! gateway. Ordinary traffic exports no spans: a trace per request would
//! carry each account's request timing for no signal the counters below do
//! not already give.
//!
//! `eidola_telemetry::trace` states how to add a span, here and in
//! `eidola-billing`: never with `#[instrument]`, which would put account
//! secrets, account ids and issuance digests into a requested trace.

use eidola_common::env::Env;
use eidola_telemetry::server::{LogStream, OtelGuard, Server, Traces};

const SERVER: Server = Server {
    name: "eidola-server-accounts",
    log_directives: &[
        "eidola_billing=info",
        "eidola_postgres=info",
        "eidola_server_accounts=info",
        "hyper=warn",
    ],
    log_to: LogStream::Stderr,
    traces: Traces::ClientDirected(|builder| builder),
};

/// Start telemetry ([`Server::start`]).
pub fn init(env: &Env) -> Option<OtelGuard> {
    SERVER.start(|name| env.var(name), eidola_tls::client_config())
}

/// The server's own instruments. The billing workflow's live in
/// `eidola_billing::metrics`, beside the workflow they count.
pub mod metrics {
    use std::sync::LazyLock;

    use opentelemetry::KeyValue;
    use opentelemetry::metrics::Counter;

    fn meter() -> opentelemetry::metrics::Meter {
        opentelemetry::global::meter("eidola-server-accounts")
    }

    /// Second-scale buckets for the HTTP request duration: a request is a few
    /// database round trips, or one Stripe call.
    pub const REQUEST_BUCKETS: &[f64] = &[
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    ];

    /// A label's fixed set of values.
    macro_rules! labels {
        ($(#[$doc:meta])* $name:ident { $($(#[$variant_doc:meta])* $variant:ident = $label:literal,)+ }) => {
            $(#[$doc])*
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub enum $name { $($(#[$variant_doc])* $variant,)+ }

            impl $name {
                fn label(self) -> &'static str {
                    match self { $(Self::$variant => $label,)+ }
                }
            }
        };
    }

    labels! {
        /// The `outcome` a webhook delivery is counted under.
        WebhookOutcome {
            Stored = "stored",
            Duplicate = "duplicate",
            UnsupportedAck = "unsupported_ack",
            MissingSignature = "missing_signature",
            MalformedSignature = "malformed_signature",
            BadSignature = "bad_signature",
            StaleTimestamp = "stale_timestamp",
            SnapshotRefused = "snapshot_refused",
            Malformed = "malformed",
            TooLarge = "too_large",
            Unreadable = "unreadable",
            Conflict = "conflict",
            ProtocolRefused = "protocol_refused",
            DbFailed = "db_failed",
            Unconfigured = "unconfigured",
        }
    }

    labels! {
        /// The `outcome` an issuance request is counted under.
        IssuanceOutcome {
            Issued = "issued",
            /// A stored issuance authorized again.
            Replayed = "replayed",
            /// An idempotency key reused for another request.
            Mismatch = "mismatch",
            Insufficient = "insufficient",
            TermsRequired = "terms_required",
            KeyRetired = "key_retired",
            KeyPending = "key_pending",
            Closed = "closed",
            /// No authorization key.
            Unconfigured = "unconfigured",
            /// Refused for load before its proof was checked.
            Overloaded = "overloaded",
            /// A malformed request.
            Invalid = "invalid",
            /// Anything else.
            Failed = "failed",
        }
    }

    /// Stripe webhook deliveries, by `event_type` (a supported Stripe event
    /// type, `unsupported` for an authenticated thin event of another type,
    /// or `unknown` for a delivery refused before its type was read) and
    /// `outcome` ([`WebhookOutcome`]).
    static WEBHOOK_DELIVERIES: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("billing.webhook.deliveries")
            .with_description("Stripe webhook deliveries, by event type and outcome")
            .build()
    });

    pub fn webhook_delivery(event_type: &'static str, outcome: WebhookOutcome) {
        WEBHOOK_DELIVERIES.add(
            1,
            &[
                KeyValue::new("event_type", event_type),
                KeyValue::new("outcome", outcome.label()),
            ],
        );
    }

    /// Issuance authorization requests, by `outcome` ([`IssuanceOutcome`]).
    static CREDENTIAL_ISSUANCE: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.issuance")
            .with_description("Issuance authorization requests, by outcome")
            .build()
    });

    pub fn credential_issuance(outcome: IssuanceOutcome) {
        CREDENTIAL_ISSUANCE.add(1, &[KeyValue::new("outcome", outcome.label())]);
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
    /// `record_failed` (the database write failed) or `fetch_failed` (the
    /// source could not be fetched, or its front matter is not valid).
    pub static TERMS_FEED_POLLS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("terms.feed.polls")
            .with_description("Terms-feed polls per document, by outcome")
            .build()
    });
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use eidola_telemetry::server::{log_layer, trace_layer};
    use eidola_telemetry::trace::ClientDirectedSampler;
    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_sdk::logs::InMemoryLogExporter;
    use opentelemetry_sdk::trace::InMemorySpanExporter;
    use tower::ServiceExt;
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;

    const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";

    /// A tracing stack built like production's (the same filter over
    /// `rust_log`, trace layer and log bridge), exporting through `spans` and
    /// `logs`.
    fn stack(
        rust_log: &str,
        spans: &InMemorySpanExporter,
        logs: &InMemoryLogExporter,
    ) -> impl tracing::Subscriber + Send + Sync + use<> {
        let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_sampler(ClientDirectedSampler)
            .with_simple_exporter(spans.clone())
            .build();
        let logger_provider = opentelemetry_sdk::logs::SdkLoggerProvider::builder()
            .with_simple_exporter(logs.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(SERVER.log_filter(rust_log))
            .with(trace_layer(tracer_provider.tracer(SERVER.name)))
            .with(log_layer(&logger_provider));
        // Never dropped. `tracing` can drop the last reference to a subscriber
        // while it holds its registry's lock, if another test builds or drops
        // one meanwhile; a provider dropped there logs, which waits for that
        // same lock.
        std::mem::forget((tracer_provider, logger_provider));
        subscriber
    }

    /// The router as served, over a pool that cannot connect: `/health/live`
    /// touches no database, and every query fails.
    fn app() -> axum::Router {
        let pool = deadpool_postgres::Config {
            // Nothing listens on port 1, so a query fails at once.
            host: Some("127.0.0.1".into()),
            port: Some(1),
            dbname: Some("unused".into()),
            ..Default::default()
        }
        .create_pool(
            Some(deadpool_postgres::Runtime::Tokio1),
            tokio_postgres::NoTls,
        )
        .unwrap();
        crate::app(crate::AppState::new(pool, None, None, None).unwrap())
    }

    /// Ask for `/health/live` with one `traceparent` line per flags value.
    async fn live(flags: &[&str]) {
        let mut request = Request::get("/health/live");
        for flags in flags {
            request = request.header(
                "traceparent",
                format!("00-{TRACE_ID}-00f067aa0ba902b7-{flags}"),
            );
        }
        let response = app()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert!(response.status().is_success());
    }

    /// A request carrying a sampled `traceparent` exports its request span
    /// under the caller's trace id; one carrying none, an unsampled one, a
    /// malformed one or more than one exports nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn only_a_requested_trace_is_exported() {
        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let subscriber = stack("", &spans, &logs);
        let _default = tracing::subscriber::set_default(subscriber);

        live(&[]).await;
        live(&["00"]).await;
        live(&["zz"]).await;
        live(&["01", "00"]).await;
        assert!(
            spans.get_finished_spans().unwrap().is_empty(),
            "an unrequested trace was exported"
        );

        live(&["01"]).await;
        let exported = spans.get_finished_spans().unwrap();
        assert_eq!(exported.len(), 1, "{exported:?}");
        let span = &exported[0];
        assert_eq!(span.name, "http.request");
        assert_eq!(span.span_context.trace_id().to_string(), TRACE_ID);
        assert!(span.span_context.is_sampled());
        let attribute = |key: &str| {
            span.attributes
                .iter()
                .find(|kv| kv.key.as_str() == key)
                .map(|kv| kv.value.to_string())
        };
        assert_eq!(attribute("http.route").as_deref(), Some("/health/live"));
        assert_eq!(
            attribute("http.response.status_code").as_deref(),
            Some("200")
        );
        assert_eq!(span.status, opentelemetry::trace::Status::Unset);
    }

    /// A requested trace carries the request's queries beneath its request
    /// span, a failed one marked failed, and no argument as an attribute.
    #[tokio::test(flavor = "current_thread")]
    async fn a_requested_trace_carries_its_queries() {
        use base64::Engine as _;

        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let subscriber = stack("", &spans, &logs);
        let _default = tracing::subscriber::set_default(subscriber);

        let account = uuid::Uuid::new_v4();
        let credentials =
            base64::engine::general_purpose::STANDARD.encode(format!("{account}:not-a-secret"));
        let response = app()
            .oneshot(
                Request::get("/v1/account")
                    .header("authorization", format!("Basic {credentials}"))
                    .header("traceparent", format!("00-{TRACE_ID}-00f067aa0ba902b7-01"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(response.status().is_server_error());

        let exported = spans.get_finished_spans().unwrap();
        let span = |name: &str| {
            exported
                .iter()
                .find(|span| span.name == name)
                .unwrap_or_else(|| panic!("no `{name}` span in {exported:?}"))
        };
        let request = span("http.request");
        let query = span("db.get_account_by_id");
        assert_eq!(query.span_context.trace_id().to_string(), TRACE_ID);
        assert_eq!(query.parent_span_id, request.span_context.span_id());
        assert!(matches!(
            query.status,
            opentelemetry::trace::Status::Error { .. }
        ));
        for span in &exported {
            for attribute in &span.attributes {
                assert!(
                    !attribute.value.to_string().contains(&account.to_string()),
                    "`{}` carries the account id in `{}`",
                    span.name,
                    attribute.key
                );
            }
        }
    }
}
