//! OpenTelemetry initialization for traces, metrics, and logs.
//!
//! Enabled when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and not empty. Ships
//! telemetry directly to Grafana Cloud (or any OTLP-compatible endpoint) via
//! HTTP/protobuf.
//!
//! These variables, read under the environment's prefix
//! (`eidola_common::env`) like every other, configure it:
//! - `OTEL_EXPORTER_OTLP_ENDPOINT` — OTLP endpoint (e.g., `https://otlp-gateway-*.grafana.net/otlp`)
//! - `OTEL_EXPORTER_OTLP_HEADERS` — auth headers (e.g., `Authorization=Basic <base64>`)
//! - `OTEL_SERVICE_NAME` — overrides the default `eidola-server-gateway`
//! - `OTEL_EXPORTER_OTLP_TIMEOUT` and `OTEL_EXPORTER_OTLP_<SIGNAL>_TIMEOUT` —
//!   export timeouts, in milliseconds
//! - `RUST_LOG` — the log filter
//!
//! Everything else the SDK would read from the environment by itself is set
//! explicitly ([`eidola_telemetry::OtlpConfig`]).
//!
//! # Spans are recorded everywhere and exported only on request
//!
//! Tracing runs across the whole server — the HTTP request, each database
//! round trip, each upstream call. Every recorded span reaches
//! [`AggregatingSpanProcessor`], which turns it into histogram observations
//! and drops it. An OTLP batch exporter is also registered, but it drops
//! unsampled spans, and `eidola_telemetry::trace::ClientDirectedSampler`
//! leaves a trace unsampled unless the request asked to be traced with a
//! `traceparent`. Ordinary traffic therefore exports no spans at all.
//!
//! `eidola_telemetry::trace` states how to add a span: never with
//! `#[instrument]`, which would put nullifiers, spend proofs and account ids
//! into span attributes. Aggregation would make that survivable but not
//! acceptable. A failed span aggregates as `outcome=error` on
//! `operation.duration`.

use std::time::Duration;

use eidola_common::env::Env;
use eidola_telemetry::server::{LogStream, OtelGuard, Server, Traces};
use opentelemetry::KeyValue;
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::SpanProcessor;

/// Span processor that converts finished spans into metrics and discards them.
///
/// It exports nothing: `on_end` records to instruments and drops the
/// `SpanData` on return.
#[derive(Debug, Default)]
pub struct AggregatingSpanProcessor;

impl SpanProcessor for AggregatingSpanProcessor {
    fn on_start(&self, _span: &mut opentelemetry_sdk::trace::Span, _cx: &opentelemetry::Context) {}

    fn on_end(&self, span: opentelemetry_sdk::trace::SpanData) {
        let Some(operation) = metrics::span_operation(&span.name) else {
            // The root HTTP span is recorded by `eidola_telemetry::http`, with
            // richer attributes than a span name can carry. Aggregating it
            // here as well would double-count the same latency.
            return;
        };

        let duration = span
            .end_time
            .duration_since(span.start_time)
            .unwrap_or_default();

        metrics::SPAN_DURATION.record(
            duration.as_secs_f64(),
            &[
                KeyValue::new("operation", operation),
                KeyValue::new("outcome", span_outcome(&span.status)),
            ],
        );
    }

    fn force_flush(&self) -> OTelSdkResult {
        Ok(())
    }

    fn shutdown_with_timeout(&self, _timeout: Duration) -> OTelSdkResult {
        Ok(())
    }
}

/// The `outcome` label a finished span aggregates under: `error` when its
/// status is an error, `ok` otherwise.
fn span_outcome(status: &opentelemetry::trace::Status) -> &'static str {
    match status {
        opentelemetry::trace::Status::Error { .. } => "error",
        _ => "ok",
    }
}

/// The gateway's telemetry. Every recorded span reaches
/// [`AggregatingSpanProcessor`], and the ones of a requested trace are also
/// exported.
const SERVER: Server = Server {
    name: "eidola-server-gateway",
    log_directives: &[
        "eidola_server_gateway=info",
        "eidola_postgres=info",
        "hyper=warn",
    ],
    log_to: LogStream::Stdout,
    traces: Traces::ClientDirected(|builder| builder.with_span_processor(AggregatingSpanProcessor)),
};

/// Start telemetry ([`Server::start`]).
pub fn init(env: &Env) -> Option<OtelGuard> {
    SERVER.start(|name| env.var(name), eidola_tls::client_config())
}

// ---------------------------------------------------------------------------
// Metric instruments
// ---------------------------------------------------------------------------

/// Centralized metric instruments. Using `opentelemetry::global::meter()` ensures
/// these are no-ops when OTel is not configured.
///
/// # Metrics are the inference path's only observability
///
/// Two rules hold for anything added here:
///
/// 1. **No caller-derived label values.** Every attribute must come from a
///    fixed, server-controlled set. `model` qualifies only because
///    `Catalog::resolve` resolves the requested reference to a catalog
///    row's weights hash before it is used. An unbounded label creates a per-request time series,
///    which is a per-request record wearing a metric's clothes.
/// 2. **Prefer a ratio to a duration.** A stream's wall time is length × rate,
///    so it carries the response's size. Dividing by the token count cancels
///    the size term and leaves the performance term — which is the part worth
///    alerting on anyway. `CHAT_OUTPUT_RATE` exists for that reason.
///
/// Every histogram sets its bucket boundaries explicitly, because the SDK
/// default ladder is millisecond-scaled and every duration instrument here
/// records seconds. See `SDK_DEFAULT_BUCKETS`.
pub mod metrics {
    use opentelemetry::KeyValue;
    use opentelemetry::metrics::{Counter, Gauge, Histogram};
    use std::sync::LazyLock;

    fn meter() -> opentelemetry::metrics::Meter {
        opentelemetry::global::meter("eidola-server-gateway")
    }

    // The SDK's default explicit-bucket boundaries, reproduced for reference
    // (`opentelemetry_sdk::metrics::pipeline`). Any histogram built without
    // `.with_boundaries()` gets these:
    //
    //   0, 5, 10, 25, 50, 75, 100, 250, 500, 750, 1000, 2500, 5000, 7500, 10000
    //
    // The ladder is scaled for **milliseconds** while every duration
    // instrument here records **seconds**, so on the defaults a 4-second
    // request and a 5-millisecond one share the first bucket and the whole
    // realistic range collapses into it. Any duration histogram added here
    // must set its own boundaries.

    /// Second-scale buckets for request and inference latencies, spanning
    /// "fast local hop" to "something is badly wrong".
    pub const LATENCY_BUCKETS: &[f64] = &[
        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
    ];

    /// Buckets for output token rate, in tokens/second, spanning a stalled
    /// stream through a fast small model.
    const RATE_BUCKETS: &[f64] = &[1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0];

    /// Buckets for the largest gap between consecutive content chunks, in
    /// seconds. Tight at the low end because that is where a stall shows up.
    const GAP_BUCKETS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0, 60.0];

    /// Every span name the aggregator will emit a metric series for.
    ///
    /// This list *is* the label domain of `SPAN_DURATION`, which is why it
    /// exists. A span name becomes a metric attribute, so deriving the label
    /// from the name directly would let any future span — or any span whose
    /// name interpolates a value — create an unbounded set of time series.
    /// Resolving through a fixed list makes that impossible by construction
    /// rather than by review. Every span this crate opens is either here or
    /// in [`UNTRACKED_SPANS`], which a test checks against the source.
    pub(super) const TRACKED_SPANS: &[&str] = &[
        "db.get_issuer_key",
        "db.get_refund_token",
        "db.get_valid_issuer_keys",
        "db.prune_nullifier_batch",
        "db.record_nullifiers",
        "db.replace_refund_token",
        "engine.chat_stream",
    ];

    /// Spans the aggregator deliberately ignores, each with the reason.
    pub(super) const UNTRACKED_SPANS: &[(&str, &str)] = &[(
        "http.request",
        "the root request span: middleware records its latency itself, with \
         method, route and status attached, and aggregating it here too would \
         double-count it",
    )];

    /// Resolve a span name to its metric label, or `None` for a span the
    /// aggregator should ignore.
    ///
    /// Unknown names collapse to `other` rather than being dropped: a new span
    /// should be visible as *something* so it prompts a `TRACKED_SPANS` entry,
    /// but it must never mint a series of its own.
    pub(super) fn span_operation(name: &str) -> Option<&'static str> {
        if UNTRACKED_SPANS
            .iter()
            .any(|(untracked, _)| *untracked == name)
        {
            return None;
        }
        Some(
            TRACKED_SPANS
                .iter()
                .copied()
                .find(|tracked| *tracked == name)
                .unwrap_or("other"),
        )
    }

    /// Duration of an internal operation, by `operation` and `outcome`.
    ///
    /// Fed by `AggregatingSpanProcessor` from every recorded span. This is the
    /// aggregate substitute for reading a trace: it answers "where does this
    /// workload spend its time" without retaining any individual request.
    pub static SPAN_DURATION: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("operation.duration")
            .with_description("Duration of an internal operation, aggregated from spans")
            .with_unit("s")
            .with_boundaries(LATENCY_BUCKETS.to_vec())
            .build()
    });

    /// Total tokens processed in chat completions (by model and type):
    /// `prompt` and `completion` as the engine reported them, and
    /// `declared_cached_prompt`, the prompt tokens a request declared cached
    /// and was charged at the cached rate. What an engine reports about its
    /// cache is never counted.
    ///
    /// Deliberately success-only: a disconnected or errored stream reports
    /// no usage (there is nothing trustworthy to count), so this totals
    /// tokens from completed exchanges. It therefore undercounts billed
    /// traffic by exactly the abnormally-terminated streams — a
    /// tokens-vs-credits reconciliation must expect that drift.
    pub static CHAT_TOKENS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("chat.completion.tokens")
            .with_description("Chat completion tokens processed")
            .build()
    });

    /// Total chat completion requests reaching the handler (by model,
    /// stream, status, reason). `status` is `ok` (2xx response opened),
    /// `error` (a refund-bearing error response built after the credential
    /// was spent), or `rejected` (pre-flight refusal: a request not asking
    /// for a stream, an invalid or duplicate credential). `reason` is `none`
    /// for `ok`, and otherwise the refusal's fixed class
    /// (`ServerError::label`): `bad_request`, `payment_required`,
    /// `unavailable` (no engine took it), an engine's error type resolved
    /// against the known list (`timeout` for the request's deadline), and
    /// so on. The `model` label is always the catalog resolution of the
    /// requested id, with `other` for anything unrecognized — never the
    /// caller's string.
    pub static CHAT_REQUESTS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("chat.completion.requests")
            .with_description("Chat completion requests")
            .build()
    });

    /// Time to first content chunk on a streaming completion, by model.
    ///
    /// The single best indicator of prefill and queueing trouble: it rises
    /// when the upstream is admission-queueing or when prompts get large,
    /// and it is independent of how long the response turns out to be.
    pub static CHAT_TTFT: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("chat.completion.ttft")
            .with_description("Time from upstream dispatch to first content chunk")
            .with_unit("s")
            .with_boundaries(LATENCY_BUCKETS.to_vec())
            .build()
    });

    /// Wall time of a streaming completion from dispatch to final chunk, by
    /// model.
    pub static CHAT_STREAM_DURATION: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("chat.completion.stream.duration")
            .with_description("Wall time of a streaming chat completion")
            .with_unit("s")
            .with_boundaries(LATENCY_BUCKETS.to_vec())
            .build()
    });

    /// Sustained output rate of a streaming completion, in tokens per second,
    /// by model.
    ///
    /// The primary performance signal, and the one to alert on. Because it
    /// divides out the response length, a shift here means throughput
    /// genuinely changed rather than that responses happened to get longer —
    /// which also means it carries less about any individual request than the
    /// duration it is derived from.
    pub static CHAT_OUTPUT_RATE: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("chat.completion.output.rate")
            .with_description("Completion tokens per second of stream wall time")
            .with_unit("{token}/s")
            .with_boundaries(RATE_BUCKETS.to_vec())
            .build()
    });

    /// Largest gap between consecutive content chunks in a stream, by model.
    ///
    /// Catches what an average cannot: a stream that delivers its tokens in
    /// two bursts around a ten-second stall has an unremarkable rate and an
    /// unremarkable duration, and is badly broken.
    pub static CHAT_INTER_TOKEN_GAP_MAX: LazyLock<Histogram<f64>> = LazyLock::new(|| {
        meter()
            .f64_histogram("chat.completion.inter_token.gap.max")
            .with_description("Largest gap between consecutive streamed content chunks")
            .with_unit("s")
            .with_boundaries(GAP_BUCKETS.to_vec())
            .build()
    });

    /// How streams ended, by model and `reason`: `done` (clean completion),
    /// `client_disconnect` (the client hung up mid-stream),
    /// `upstream_error` (the upstream failed after the stream opened), or
    /// `channel_closed` (the upstream channel ended without a Done event).
    ///
    /// This is the classes-of-bugs instrument. A rising `channel_closed` rate
    /// is a gateway or engine defect; a rising `client_disconnect` rate is a
    /// client or network story.
    pub static CHAT_STREAM_OUTCOME: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("chat.completion.stream.outcome")
            .with_description("Stream terminations by reason")
            .build()
    });

    /// Attempts to hand a chat request to an engine, by `model` and
    /// `outcome`: `response` (the engine answered with a stream),
    /// `no_headers` (no response headers in time), `opened_while_waiting`
    /// (a request that declares a cached prefix gave up on an engine whose
    /// breaker opened while it waited for admission), `no_response` (no
    /// attested connection, or one that closed under the request),
    /// `misconfigured` (the engine refused the gateway's token, weights or
    /// model; its breaker opens), `overloaded` (at capacity; the next engine
    /// is tried), `draining` (shutting down; withdrawn from placement, and
    /// the next engine is tried), `not_served` (the engine has no such route;
    /// the next is tried), `refused` (any other answer, returned to
    /// the client), and
    /// `none_available` (no engine was left to try, counted once per
    /// request).
    pub static ENGINE_DISPATCH_ATTEMPTS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("engine.dispatch.attempts")
            .with_description("Attempts to dispatch a chat request to an engine, by outcome")
            .build()
    });

    /// Engine streams that failed after they opened, by `model` and
    /// `reason`: `silent` (nothing for the idle limit), `read` (the
    /// connection broke), `not_utf8`, `unknown_event`, `unparsed_chunk` (a
    /// chunk this gateway cannot read), `out_of_order` (an event where a
    /// node writes none, a count that went down, or an end without the
    /// answer's), `oversized_event` (an event past
    /// `engine_router::MAX_STREAM_EVENT_BYTES`), `error_event` (the node's
    /// own error frame), or `incomplete` (the body ended without `[DONE]`).
    /// Each is also counted against the engine's health.
    pub static ENGINE_STREAM_FAILURES: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("engine.stream.failures")
            .with_description("Engine streams that failed after opening, by reason")
            .build()
    });

    /// Credential issuance requests, by `outcome`: `issued`, `unauthorized`
    /// (an authorization not made under an accepted key for the request
    /// presented), `key_retired` (the named key no longer accepts
    /// spends, or is not held), `key_pending` (the named key's issue window
    /// has not opened), `unconfigured` (no authorization keys), `overloaded`
    /// (refused for load before it was signed), `invalid` (a malformed
    /// request), or `failed` (anything else).
    pub static CREDENTIAL_ISSUANCE: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.issuance")
            .with_description("Credential issuance requests, by outcome")
            .build()
    });

    /// The credits of every credential signed, with no attribute: compared
    /// against the account service's `credentials.debited_credits`, a total
    /// well above what was debited is credit minted outside the ledger (a
    /// leaked authorization key). A signature asked for again counts again,
    /// so the two differ by retries even when nothing is wrong.
    pub static CREDENTIAL_ISSUED_CREDITS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.issued_credits")
            .with_description("Credits of every credential signed")
            .with_unit("{credit}")
            .build()
    });

    /// Refunds settled for spent inputs, by `outcome`: `issued` (the refund
    /// owed), `zero_fallback` (that refund could not be signed, and one
    /// returning nothing was issued instead), or `failed` (not even that).
    /// Any `zero_fallback` or `failed` is an incident.
    pub static CREDENTIAL_REFUNDS: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.refunds")
            .with_description("Refunds settled for spent inputs, by outcome")
            .build()
    });

    /// Refunds that were issued but could not be stored for recovery. The
    /// refund still reaches the client in its response; one whose response
    /// is lost cannot be recovered.
    pub static REFUND_STORE_FAILURES: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.refund_store.failures")
            .with_description("Issued refunds that could not be stored for recovery")
            .build()
    });

    /// Refund recoveries whose stored token did not open under the
    /// presented refund key, answered as if nothing were stored.
    pub static REFUND_RECOVERY_UNOPENED: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("credentials.refund_recovery.unopened")
            .with_description("Refund recoveries whose stored token did not open")
            .build()
    });

    /// Request bodies refused before a handler ran, by `payload` (the
    /// expected body type's name, fixed in code) and `class`: `too_large`,
    /// `unreadable`, `read_timeout`, `no_permit` (no large-body permit
    /// free), `too_deep`, `too_many_values`, `data`, `syntax`,
    /// `missing_content_type`, `bytes` or `other`.
    pub static BODY_REJECTED: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("http.server.body.rejected")
            .with_description("Request bodies refused before the handler ran, by class")
            .build()
    });

    /// Count a refused request body. `payload` is a type name: its last
    /// path segment is the label.
    pub fn body_rejected(payload: &'static str, class: &'static str) {
        let payload = payload.rsplit("::").next().unwrap_or(payload);
        BODY_REJECTED.add(
            1,
            &[
                KeyValue::new("payload", payload),
                KeyValue::new("class", class),
            ],
        );
    }

    /// Register the observable gauges read from the engine router at each
    /// export: `engine.upstreams{model, state=routable|unroutable}`, every
    /// pinned model reported, with zeros when it has no upstream; and
    /// `engine.placement.rows{reason=usable|disabled|unpinned_model|
    /// unpinned_deployment|invalid_url|duplicate|client_error}`, the last placement
    /// refresh's rows.
    pub fn register_engine_router(router: crate::engine_router::EngineRouter) {
        let placement = router.clone();
        meter()
            .u64_observable_gauge("engine.placement.rows")
            .with_description("Engine placement rows at the last refresh, by reason")
            .with_callback(move |gauge| {
                for (reason, rows) in placement.placement_rows() {
                    gauge.observe(rows, &[KeyValue::new("reason", reason)]);
                }
            })
            .build();
        meter()
            .u64_observable_gauge("engine.upstreams")
            .with_description("Engine upstreams known to this gateway, by model and state")
            .with_callback(move |gauge| {
                for (model, routable, unroutable) in router.upstream_states() {
                    gauge.observe(
                        routable,
                        &[
                            KeyValue::new("model", model.clone()),
                            KeyValue::new("state", "routable"),
                        ],
                    );
                    gauge.observe(
                        unroutable,
                        &[
                            KeyValue::new("model", model),
                            KeyValue::new("state", "unroutable"),
                        ],
                    );
                }
            })
            .build();
    }

    /// Signed clock drift between the server and the database, in
    /// seconds. Positive values mean the database is ahead of the
    /// server; negative values mean the server is ahead of the
    /// database. Updated after every successful `check_clock_skew`
    /// call (boot + each key rotation iteration). Alert on
    /// `abs(db.clock.skew.seconds) > 5` for sustained periods to catch
    /// NTP/chrony failures before they reach the 10s hard threshold.
    pub static DB_CLOCK_SKEW_SECONDS: LazyLock<Gauge<f64>> = LazyLock::new(|| {
        meter()
            .f64_gauge("db.clock.skew.seconds")
            .with_description(
                "Signed clock drift between server and database (positive = db ahead)",
            )
            .with_unit("s")
            .build()
    });

    /// Count of failed `check_clock_skew` invocations, labeled by
    /// `reason`: `pool` (could not check out a connection), `query`
    /// (the SELECT failed), or `exceeded` (drift exceeded the
    /// threshold). Any non-zero rate is operator-actionable.
    pub static DB_CLOCK_SKEW_CHECK_FAILURES: LazyLock<Counter<u64>> = LazyLock::new(|| {
        meter()
            .u64_counter("db.clock.skew.check.failures")
            .with_description("Failed database clock skew checks, by reason")
            .build()
    });
}

/// A tracing stack built like production's (the same filter, trace layer and
/// log bridge), recording what reaches the vendor: each finished span's name
/// and the `outcome` the aggregator would give it, and every log record.
#[cfg(test)]
pub(crate) mod capture {
    use std::sync::{Arc, Mutex};

    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_sdk::error::OTelSdkResult;
    use opentelemetry_sdk::logs::InMemoryLogExporter;
    use opentelemetry_sdk::trace::SpanProcessor;
    use tracing_subscriber::layer::SubscriberExt;

    /// A finished span: its name and aggregated `outcome`.
    pub(crate) type Finished = (String, &'static str);

    #[derive(Debug, Default, Clone)]
    struct Spans(Arc<Mutex<(Vec<Finished>, String)>>);

    impl SpanProcessor for Spans {
        fn on_start(
            &self,
            _span: &mut opentelemetry_sdk::trace::Span,
            _cx: &opentelemetry::Context,
        ) {
        }

        fn on_end(&self, span: opentelemetry_sdk::trace::SpanData) {
            let mut finished = self.0.lock().unwrap();
            finished.1.push_str(&format!("{span:?}\n"));
            finished
                .0
                .push((span.name.to_string(), super::span_outcome(&span.status)));
        }

        fn force_flush(&self) -> OTelSdkResult {
            Ok(())
        }

        fn shutdown_with_timeout(&self, _timeout: std::time::Duration) -> OTelSdkResult {
            Ok(())
        }
    }

    /// What `run` sent toward the vendor.
    pub(crate) struct Captured {
        /// Each finished span.
        pub spans: Vec<Finished>,
        /// How many log records were emitted past the filter.
        pub logs: usize,
        /// Every span and log record whole, as text.
        pub written: String,
    }

    /// Run `run` under the stack, on this thread.
    pub(crate) fn capture(run: impl FnOnce()) -> Captured {
        capture_filtered("", run)
    }

    /// [`capture`] with `RUST_LOG` set to `rust_log`.
    pub(crate) fn capture_filtered(rust_log: &str, run: impl FnOnce()) -> Captured {
        // While one dispatcher is all there is, `tracing` asks the thread that
        // first reaches a callsite whether anyone wants it, and keeps the
        // answer: another test's thread, which has none, would turn the
        // callsite off here too. With two it asks every dispatcher.
        static SECOND: std::sync::OnceLock<tracing::Dispatch> = std::sync::OnceLock::new();
        SECOND.get_or_init(|| tracing::Dispatch::new(tracing_subscriber::registry()));
        let spans = Spans::default();
        let logs = InMemoryLogExporter::default();
        let logger_provider = opentelemetry_sdk::logs::SdkLoggerProvider::builder()
            .with_simple_exporter(logs.clone())
            .build();
        let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_sampler(eidola_telemetry::trace::ClientDirectedSampler)
            .with_span_processor(spans.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(super::SERVER.log_filter(rust_log))
            .with(eidola_telemetry::server::trace_layer(
                tracer_provider.tracer(super::SERVER.name),
            ))
            .with(eidola_telemetry::server::log_layer(&logger_provider));
        // Never dropped. `tracing` can drop the last reference to a subscriber
        // while it holds its registry's lock, if another test builds or drops
        // one meanwhile; a provider dropped there logs, which waits for that
        // same lock.
        std::mem::forget((tracer_provider, logger_provider));
        tracing::subscriber::with_default(subscriber, run);
        let logs = logs.get_emitted_logs().expect("reading emitted logs");
        let (spans, mut written) = spans.0.lock().unwrap().clone();
        written.push_str(&format!("{logs:?}"));
        Captured {
            spans,
            logs: logs.len(),
            written,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A failed query aggregates as `outcome=error` without a log event, and
    /// fails no span but its own: when the filter turns that span off, the
    /// request around it is not failed in its place.
    #[test]
    fn a_failed_query_is_its_own_error_outcome_and_no_log_line() {
        use tracing::Instrument as _;

        let request = || ("http.request".to_string(), "ok");
        let query = || ("db.get_issuer_key".to_string(), "error");
        for (rust_log, expected) in [
            ("", vec![query(), request()]),
            ("eidola_server_gateway::db=warn", vec![request()]),
        ] {
            let captured = capture::capture_filtered(rust_log, || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(async {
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
                        let span = tracing::info_span!(
                            "http.request",
                            otel.status_code = tracing::field::Empty
                        );
                        let result =
                            crate::db::get_issuer_key_by_hash(&pool, &[0; 32], Duration::ZERO)
                                .instrument(span)
                                .await;
                        assert!(result.is_err());
                    });
            });
            assert_eq!(captured.spans, expected, "RUST_LOG={rust_log}");
            assert_eq!(captured.logs, 0, "a failed query wrote a log record");
        }
    }

    /// Every span this crate opens is tracked by the aggregator or
    /// deliberately left out of it, with a reason. `eidola_telemetry::trace`'s
    /// tests hold the crate to opening spans only with the macros read here.
    #[test]
    fn every_span_in_the_crate_is_tracked_or_excluded() {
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
        fn first_literal(text: &str) -> Option<&str> {
            let rest = text.trim_start().strip_prefix('"')?;
            rest.split_once('"').map(|(name, _)| name)
        }

        let mut files = Vec::new();
        sources(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        let untracked: Vec<&str> = metrics::UNTRACKED_SPANS.iter().map(|(n, _)| *n).collect();
        // Spelled in pieces, so this test's own source does not hold it.
        let macro_needle = ["_span", "!("].concat();
        let mut names = Vec::new();
        for (_, text) in &files {
            for (at, mac) in text.match_indices(&macro_needle) {
                if let Some(name) = first_literal(&text[at + mac.len()..]) {
                    names.push(name.to_string());
                }
            }
        }
        assert!(
            names.iter().any(|n| n == "engine.chat_stream"),
            "the scan found the crate's spans"
        );
        for name in &names {
            assert!(
                metrics::TRACKED_SPANS.contains(&name.as_str())
                    || untracked.contains(&name.as_str()),
                "span `{name}` is neither tracked nor excluded"
            );
        }
        for tracked in metrics::TRACKED_SPANS {
            assert!(
                names.iter().any(|n| n == tracked),
                "`{tracked}` is tracked but no span has that name"
            );
        }
    }

    /// An unknown span name must land on a shared bucket, never mint a label
    /// of its own — that is what bounds the cardinality of `SPAN_DURATION`.
    #[test]
    fn unknown_span_names_collapse_to_one_bucket() {
        assert_eq!(
            metrics::span_operation("db.record_nullifiers"),
            Some("db.record_nullifiers")
        );
        assert_eq!(metrics::span_operation("something.new"), Some("other"));
        assert_eq!(metrics::span_operation("id-42-suffixed"), Some("other"));
    }

    /// The root HTTP span is recorded by middleware with method/route/status
    /// attached; aggregating it here as well would double-count it.
    #[test]
    fn root_request_span_is_left_to_middleware() {
        assert_eq!(metrics::span_operation("http.request"), None);
    }
}
