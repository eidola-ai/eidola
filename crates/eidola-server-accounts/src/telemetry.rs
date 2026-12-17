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
//! Every request opens an `http.request` span ([`crate::app`]'s middleware),
//! with a `db.*` span beneath it for each query and pool checkout (`db`, and
//! the billing store's methods this service calls) and a `stripe.request` span for each
//! Stripe call. A trace leaves the process only when the request asked for
//! it with a sampled `traceparent` (`eidola_telemetry::trace`), as on the
//! gateway. Ordinary traffic exports no spans: a trace per request would
//! carry each account's request timing for no signal the counters below do
//! not already give.
//!
//! Spans here and in `eidola-billing` are built with `tracing::info_span!`,
//! which carries only the fields written in it, each from a fixed set.
//! **Never `#[instrument]`:** it captures every function argument as a span
//! field by default, which here would put account secrets, account ids and
//! issuance digests into the attributes of a requested trace. [`in_span`]
//! runs a fallible call in its span and reports failure there without
//! logging it. A test holds both crates to this.

pub use eidola_billing::metrics::in_span;
use eidola_common::env::Env;
use eidola_telemetry::trace::ClientDirectedSampler;
use opentelemetry::trace::TracerProvider as _;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The service name telemetry carries unless `OTEL_SERVICE_NAME` says
/// otherwise.
pub const SERVICE_NAME: &str = "eidola-server-accounts";

/// Holds the OTel providers so they can be flushed and shut down.
pub struct OtelGuard {
    tracer_provider: opentelemetry_sdk::trace::SdkTracerProvider,
    meter_provider: opentelemetry_sdk::metrics::SdkMeterProvider,
    logger_provider: opentelemetry_sdk::logs::SdkLoggerProvider,
}

impl OtelGuard {
    /// Flush and shut down every provider.
    pub fn shutdown(self) {
        if let Err(e) = self.tracer_provider.shutdown() {
            eprintln!("otel: trace provider shutdown error: {e}");
        }
        if let Err(e) = self.meter_provider.shutdown() {
            eprintln!("otel: meter provider shutdown error: {e}");
        }
        if let Err(e) = self.logger_provider.shutdown() {
            eprintln!("otel: logger provider shutdown error: {e}");
        }
    }
}

/// Install the subscriber (stderr, plus the OTLP trace layer and log bridge
/// when enabled) and, when enabled, the global meter provider. Returns the
/// guard when OTLP export is enabled.
pub fn init(env: &Env) -> Option<OtelGuard> {
    let otel =
        eidola_telemetry::OtlpConfig::read(|name| env.var(name), SERVICE_NAME).map(|config| {
            let timeouts = config.timeouts();
            let [traces_client, metrics_client, logs_client] = eidola_telemetry::otlp_http_clients(
                eidola_billing::tls_config(),
                [timeouts.traces, timeouts.metrics, timeouts.logs],
            );
            // Replicas share a service name; the instance keeps
            // their cumulative series apart. It names this process only.
            let resource = config.resource([opentelemetry::KeyValue::new(
                "service.instance.id",
                uuid::Uuid::new_v4().to_string(),
            )]);
            // The batch exporter drops unsampled spans before batching, and
            // `ClientDirectedSampler` samples only a trace a request asked
            // for, so the export path stays empty for ordinary traffic.
            let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
                .with_resource(resource.clone())
                .with_sampler(ClientDirectedSampler)
                .with_span_limits(opentelemetry_sdk::trace::SpanLimits::default())
                .with_span_processor(config.span_batch_processor(traces_client))
                .build();
            let meter_provider = config.meter_provider(resource.clone(), metrics_client);
            opentelemetry::global::set_meter_provider(meter_provider.clone());
            let logger_provider = config.logger_provider(resource, logs_client);
            OtelGuard {
                tracer_provider,
                meter_provider,
                logger_provider,
            }
        });

    let (trace_layer, log_layer) = match &otel {
        Some(guard) => (
            Some(otel_trace_layer(guard.tracer_provider.tracer(SERVICE_NAME))),
            Some(otel_log_layer(&guard.logger_provider)),
        ),
        None => (None, None),
    };
    tracing_subscriber::registry()
        .with(log_filter(&env.var("RUST_LOG").unwrap_or_default()))
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(trace_layer)
        .with(log_layer)
        .init();

    otel
}

/// The OTel trace layer exactly as production runs it.
///
/// Context activation (the `tracing-opentelemetry` default) would attach each
/// entered span's OpenTelemetry context to the ambient task-local, and the SDK
/// logger stamps that context's trace and span ids onto every log record it
/// exports, sampled or not: each request's log lines would share a trace id.
/// Nothing here consumes the ambient context (no propagator, no OTel-API
/// spans), so activation stays off, as on the gateway. Events stay out of the
/// layer too (`eidola_telemetry::trace::spans_only`), so a requested trace
/// carries no log line. The tests build their stack through this function.
fn otel_trace_layer<S>(tracer: opentelemetry_sdk::trace::SdkTracer) -> impl Layer<S>
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    tracing_opentelemetry::layer()
        .with_tracer(tracer)
        .with_context_activation(false)
        .with_filter(eidola_telemetry::trace::spans_only())
}

/// The OTLP log bridge exactly as production runs it: dependencies' events
/// only at `warn` and above (`eidola_telemetry::otlp_log_targets`), so a raised
/// `RUST_LOG` never exports `tokio-postgres`'s bound parameters.
fn otel_log_layer<S>(
    provider: &opentelemetry_sdk::logs::SdkLoggerProvider,
) -> impl Layer<S> + use<S>
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge::new(provider)
        .with_filter(eidola_telemetry::otlp_log_targets())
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

    /// Inbound `traceparent` headers, by `outcome`: `sampled` (honored, the
    /// request's trace is exported), `not_sampled` or `malformed` (both
    /// treated as untraced). A sustained rate means something sends
    /// `traceparent` on requests it does not mean to trace.
    static TRACEPARENT_RECEIVED: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("traceparent.received")
            .with_description("Inbound traceparent headers by outcome")
            .build()
    });

    pub fn traceparent_received(outcome: &'static str) {
        TRACEPARENT_RECEIVED.add(1, &[KeyValue::new("outcome", outcome)]);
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

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use opentelemetry::trace::{
        SpanContext, SpanId, TraceContextExt, TraceFlags, TraceId, TraceState,
    };
    use opentelemetry_sdk::logs::InMemoryLogExporter;
    use opentelemetry_sdk::trace::InMemorySpanExporter;
    use tower::ServiceExt;
    use tracing_opentelemetry::OpenTelemetrySpanExt;
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;

    const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";

    /// Providers that must outlive the subscriber: dropping one shuts it
    /// down.
    type Providers = (
        opentelemetry_sdk::trace::SdkTracerProvider,
        opentelemetry_sdk::logs::SdkLoggerProvider,
    );

    /// A tracing stack built like production's (the same filter over
    /// `rust_log`, trace layer and log bridge), exporting through `spans` and
    /// `logs`.
    fn stack(
        rust_log: &str,
        spans: &InMemorySpanExporter,
        logs: &InMemoryLogExporter,
    ) -> (impl tracing::Subscriber + Send + Sync, Providers) {
        let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_sampler(ClientDirectedSampler)
            .with_simple_exporter(spans.clone())
            .build();
        let logger_provider = opentelemetry_sdk::logs::SdkLoggerProvider::builder()
            .with_simple_exporter(logs.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(log_filter(rust_log))
            .with(otel_trace_layer(tracer_provider.tracer(SERVICE_NAME)))
            .with(otel_log_layer(&logger_provider));
        (subscriber, (tracer_provider, logger_provider))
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
        let (subscriber, _providers) = stack("", &spans, &logs);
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

    /// A requested request that fails with a 5xx marks its span failed, so a
    /// search for errored traces finds it, and logs nothing to do so.
    #[tokio::test(flavor = "current_thread")]
    async fn a_requested_server_error_marks_its_span_failed() {
        use base64::Engine as _;

        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let (subscriber, _providers) = stack("", &spans, &logs);
        let _default = tracing::subscriber::set_default(subscriber);

        let credentials = base64::engine::general_purpose::STANDARD
            .encode(format!("{}:not-a-secret", uuid::Uuid::new_v4()));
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
        let request = exported
            .iter()
            .find(|span| span.name == "http.request")
            .unwrap_or_else(|| panic!("no request span in {exported:?}"));
        assert!(matches!(
            request.status,
            opentelemetry::trace::Status::Error { .. }
        ));
        for span in &exported {
            assert!(span.events.is_empty(), "`{}`: {:?}", span.name, span.events);
        }
    }

    /// However far `RUST_LOG` is raised, a dependency's events below `warn`
    /// reach stderr only: `tokio-postgres` logs bound parameters at `debug`.
    #[test]
    fn a_raised_rust_log_exports_no_dependency_debug_output() {
        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let (subscriber, _providers) = stack("trace", &spans, &logs);

        tracing::subscriber::with_default(subscriber, || {
            tracing::debug!(target: "tokio_postgres::query", "executing statement with parameters");
            tracing::warn!(target: "tokio_postgres::connection", "a dependency's warning");
            tracing::info!("this crate's own line");
        });

        let logs = logs.get_emitted_logs().expect("reading emitted logs");
        let targets: Vec<_> = logs
            .iter()
            .map(|log| log.record.target().map(|t| t.to_string()))
            .collect();
        assert_eq!(logs.len(), 2, "{targets:?}");
        assert!(
            !targets
                .iter()
                .any(|t| t.as_deref() == Some("tokio_postgres::query")),
            "{targets:?}"
        );
    }

    /// A requested trace carries the request's queries beneath its request
    /// span, a failed one marked failed, and no argument as an attribute.
    #[tokio::test(flavor = "current_thread")]
    async fn a_requested_trace_carries_its_queries() {
        use base64::Engine as _;

        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let (subscriber, _providers) = stack("", &spans, &logs);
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

    /// Uses of the `instrument` attribute in `source`, under any spelling: the
    /// word anywhere outside a comment, except as the method that puts a
    /// future in a span, so an import or a bare attribute counts too.
    fn instrument_attributes(source: &str) -> Vec<&str> {
        let word = |c: char| c.is_alphanumeric() || c == '_';
        source
            .lines()
            .filter(|line| {
                let code = line.split("//").next().unwrap_or_default();
                code.match_indices("instrument").any(|(at, found)| {
                    let (before, after) = (&code[..at], &code[at + found.len()..]);
                    !before.ends_with(word) && !before.ends_with('.') && !after.starts_with(word)
                })
            })
            .collect()
    }

    /// No span in this crate or in `eidola-billing`, whose store and Stripe
    /// spans run inside this service's requests, captures arguments: both
    /// build spans with `info_span!` and never with the attribute.
    #[test]
    fn no_span_captures_arguments() {
        fn sources(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    sources(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    out.push((path.display().to_string(), text));
                }
            }
        }

        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        sources(&manifest.join("src"), &mut files);
        sources(&manifest.join("../eidola-billing/src"), &mut files);
        for span in ["db.get_account_by_id", "db.lock_checkout", "stripe.request"] {
            assert!(
                files.iter().any(|(_, text)| text.contains(span)),
                "the scan reads no source with a `{span}` span"
            );
        }
        for (path, text) in &files {
            // The tests below spell the attribute out; stop before them.
            let text = match path.ends_with("eidola-server-accounts/src/telemetry.rs") {
                true => text.split("\nmod tests {").next().unwrap(),
                false => text,
            };
            let found = instrument_attributes(text);
            assert!(found.is_empty(), "{path}: {found:?}; use `in_span`");
        }
    }

    #[test]
    fn every_spelling_of_the_instrument_attribute_is_found() {
        for attribute in [
            "#[tracing::instrument]",
            "#[tracing::instrument(skip_all)]",
            "#[instrument]",
            "#[instrument(skip(pool))]",
            "    instrument,",
            "use tracing::instrument;",
            "use tracing::{info_span, instrument as traced};",
            "#[cfg_attr(feature = \"otel\", tracing::instrument)]",
        ] {
            assert_eq!(instrument_attributes(attribute), [attribute]);
        }
        for other in [
            "call.instrument(span.clone()).await",
            "    .instrument(span)",
            "use tracing::Instrument as _;",
            "/// Never `#[instrument]`.",
            "const COUNTER_instruments: usize = 1;",
        ] {
            assert!(instrument_attributes(other).is_empty(), "{other}");
        }
    }

    /// A failed call fails its own span and no other: when the filter turns
    /// that span off, the request around it is not failed in its place.
    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_call_never_fails_the_request_span() {
        use opentelemetry::trace::Status;
        use tracing::Instrument as _;

        for (rust_log, expected) in [
            (
                "query=info",
                vec![("db.query", true), ("http.request", false)],
            ),
            ("query=warn", vec![("http.request", false)]),
        ] {
            let spans = InMemorySpanExporter::default();
            let logs = InMemoryLogExporter::default();
            let (subscriber, _providers) = stack(rust_log, &spans, &logs);
            let _default = tracing::subscriber::set_default(subscriber);

            let request =
                tracing::info_span!("http.request", otel.status_code = tracing::field::Empty);
            let parent = eidola_telemetry::trace::Traceparent::read([format!(
                "00-{TRACE_ID}-00f067aa0ba902b7-01"
            )
            .as_bytes()])
            .and_then(|read| read.sampled_parent())
            .unwrap();
            let _ =
                request.set_parent(opentelemetry::Context::new().with_remote_span_context(parent));
            // Built inside the request, as a query's span is.
            let query = async {
                let span = tracing::info_span!(
                    target: "query",
                    "db.query",
                    otel.status_code = tracing::field::Empty
                );
                in_span(span, async { Err::<(), _>(()) }).await
            };
            let result = query.instrument(request).await;
            assert!(result.is_err());

            let exported = spans.get_finished_spans().unwrap();
            let exported: Vec<_> = exported
                .iter()
                .map(|span| (&*span.name, matches!(span.status, Status::Error { .. })))
                .collect();
            assert_eq!(exported, expected, "RUST_LOG={rust_log}");
        }
    }

    /// Exported log records carry no trace context, for ordinary requests and
    /// requested traces alike: context activation stays off. Nor does a
    /// requested trace carry the log line as a span event.
    #[test]
    fn exported_logs_carry_no_trace_context() {
        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let (subscriber, _providers) = stack("", &spans, &logs);

        tracing::subscriber::with_default(subscriber, || {
            {
                let span = tracing::info_span!("http.request");
                let _entered = span.enter();
                tracing::error!("log inside an ordinary request span");
            }
            {
                let span = tracing::info_span!("http.request");
                let parent = SpanContext::new(
                    TraceId::from_bytes([7; 16]),
                    SpanId::from_bytes([7; 8]),
                    TraceFlags::SAMPLED,
                    true,
                    TraceState::default(),
                );
                let _ =
                    span.set_parent(opentelemetry::Context::new().with_remote_span_context(parent));
                let _entered = span.enter();
                tracing::error!("log inside a requested trace");
            }
        });

        let exported = spans.get_finished_spans().unwrap();
        assert_eq!(exported.len(), 1, "{exported:?}");
        assert!(exported[0].events.is_empty(), "{:?}", exported[0].events);

        let logs = logs.get_emitted_logs().expect("reading emitted logs");
        assert_eq!(logs.len(), 2, "both log events must reach the exporter");
        for log in &logs {
            assert!(
                log.record.trace_context().is_none(),
                "an exported log record carries a trace context"
            );
        }
    }
}
