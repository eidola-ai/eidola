//! The request middleware Eidola's HTTP servers share: a span for every
//! request, and the HTTP metrics.
//!
//! The span is exported only when the request carries a `traceparent` asking
//! to be sampled ([`crate::trace`]). Every label is fixed in code: a caller
//! can send any method and any path, and neither may mint a series.

use std::sync::LazyLock;
use std::time::Instant;

use axum::extract::{MatchedPath, Request, State};
use axum::http::{HeaderMap, Method};
use axum::middleware::Next;
use axum::response::Response;
use opentelemetry::KeyValue;
use opentelemetry::metrics::{Counter, Histogram, Meter};
use opentelemetry::trace::{SpanContext, TraceContextExt};
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

use crate::trace::Traceparent;

fn meter() -> Meter {
    opentelemetry::global::meter("eidola-telemetry")
}

/// Inbound `traceparent` headers, by `outcome`: `sampled` (honored, the
/// request's trace is exported), `not_sampled` (the header's sampled flag
/// was clear, so the request is treated as untraced), or `malformed`.
///
/// Watch the total. A sustained non-zero rate means something is sending
/// `traceparent` on requests it does not intend to trace — most likely
/// generic client-side OpenTelemetry auto-instrumentation, which injects
/// the header on every outbound call.
static TRACEPARENT_RECEIVED: LazyLock<Counter<u64>> = LazyLock::new(|| {
    meter()
        .u64_counter("traceparent.received")
        .with_description("Inbound traceparent headers by outcome")
        .build()
});

/// A server's HTTP request instruments, by method, route (the matched route
/// template, or `unmatched`) and status.
#[derive(Clone)]
pub struct RequestMetrics {
    duration: Histogram<f64>,
    count: Counter<u64>,
}

impl RequestMetrics {
    /// Instruments of the global meter provider as it stands, with the
    /// duration's bucket boundaries in seconds.
    pub fn new(buckets: &[f64]) -> Self {
        Self {
            duration: meter()
                .f64_histogram("http.server.request.duration")
                .with_description("Duration of HTTP server requests")
                .with_unit("s")
                .with_boundaries(buckets.to_vec())
                .build(),
            count: meter()
                .u64_counter("http.server.request.count")
                .with_description("Total HTTP server requests")
                .build(),
        }
    }
}

/// Axum middleware (`from_fn_with_state`) that opens a request span and
/// records the request's metrics.
pub async fn observe(
    State(metrics): State<RequestMetrics>,
    matched_path: Option<MatchedPath>,
    request: Request,
    next: Next,
) -> Response {
    // Only the methods routed name themselves.
    let method = match *request.method() {
        Method::GET => "GET",
        Method::POST => "POST",
        _ => "other",
    };
    // `MatchedPath` is absent exactly when no route matched, and the raw URI
    // is the caller's: everything unrouted shares one bucket.
    let route = matched_path
        .as_ref()
        .map_or("unmatched", MatchedPath::as_str)
        .to_string();

    let span = tracing::info_span!(
        "http.request",
        otel.kind = "server",
        http.request.method = method,
        http.route = %route,
        http.response.status_code = tracing::field::Empty,
        otel.status_code = tracing::field::Empty,
    );

    // Must happen before the handler runs: the first child span started under
    // this one causes it to be built, fixing its sampled flag.
    if let Some(parent) = requested_trace_parent(request.headers()) {
        // Fails only when no OpenTelemetry layer is installed — the ordinary
        // state when `OTEL_EXPORTER_OTLP_ENDPOINT` is unset. Nothing is
        // exported in that case anyway, so there is nothing to report.
        let _ = span.set_parent(opentelemetry::Context::new().with_remote_span_context(parent));
    }

    async move {
        let started = Instant::now();
        let response = next.run(request).await;
        let elapsed = started.elapsed();
        let status = response.status().as_u16();

        let span = tracing::Span::current();
        span.record("http.response.status_code", status);
        // A server error fails the span (OpenTelemetry's HTTP conventions),
        // without the ERROR event that would otherwise be the way to say so.
        if response.status().is_server_error() {
            span.record("otel.status_code", "error");
        }

        let labels = [
            KeyValue::new("http.request.method", method),
            KeyValue::new("http.route", route),
            KeyValue::new("http.response.status_code", i64::from(status)),
        ];
        metrics.duration.record(elapsed.as_secs_f64(), &labels);
        metrics.count.add(1, &labels);
        response
    }
    .instrument(span)
    .await
}

/// The sampled remote parent a request asked to be traced under, or `None`
/// ([`Traceparent`] decides), counting every `traceparent` received.
///
/// On the anonymous surface a caller reusing one trace id across requests
/// links them itself, which is why the app's proxy mints a fresh one per
/// attempt.
fn requested_trace_parent(headers: &HeaderMap) -> Option<SpanContext> {
    let lines = headers.get_all("traceparent");
    let read = Traceparent::read(lines.iter().map(|line| line.as_bytes()))?;
    TRACEPARENT_RECEIVED.add(1, &[KeyValue::new("outcome", read.outcome())]);
    read.sampled_parent()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(flags: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            "traceparent",
            format!("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-{flags}")
                .parse()
                .unwrap(),
        );
        headers
    }

    #[test]
    fn a_sampled_traceparent_yields_a_parent() {
        let parent = requested_trace_parent(&headers("01")).expect("sampled");
        assert!(parent.is_sampled());
    }

    #[test]
    fn an_unsampled_traceparent_yields_no_parent() {
        assert!(requested_trace_parent(&headers("00")).is_none());
    }

    /// Every field line is read, not only the first.
    #[test]
    fn a_repeated_traceparent_yields_no_parent() {
        let mut repeated = headers("01");
        repeated.append("traceparent", headers("00")["traceparent"].clone());
        assert!(requested_trace_parent(&repeated).is_none());
    }

    #[test]
    fn no_headers_yields_no_parent() {
        assert!(requested_trace_parent(&HeaderMap::new()).is_none());
    }

    /// A requested trace exports its request span, under the caller's trace
    /// id and failed for a server error alone; any other request exports
    /// nothing, and none writes a log record.
    #[tokio::test(flavor = "current_thread")]
    async fn only_a_requested_trace_is_exported() {
        use axum::http::StatusCode;
        use axum::routing::get;
        use opentelemetry::trace::Status;
        use opentelemetry_sdk::logs::InMemoryLogExporter;
        use opentelemetry_sdk::trace::InMemorySpanExporter;
        use tower::ServiceExt;

        use crate::server::tests::{TRACE_ID, stack};

        let (spans, logs) = (
            InMemorySpanExporter::default(),
            InMemoryLogExporter::default(),
        );
        let (subscriber, _providers) = stack("", &spans, &logs);
        let _default = tracing::subscriber::set_default(subscriber);
        let app = axum::Router::new()
            .route("/fail", get(|| async { StatusCode::SERVICE_UNAVAILABLE }))
            .route("/refuse", get(|| async { StatusCode::BAD_REQUEST }))
            .layer(axum::middleware::from_fn_with_state(
                RequestMetrics::new(&[1.0]),
                observe,
            ));
        let ask = async |path: &str, flags: &[&str]| {
            let mut request = Request::get(path);
            for flags in flags {
                request = request.header(
                    "traceparent",
                    format!("00-{TRACE_ID}-00f067aa0ba902b7-{flags}"),
                );
            }
            let request = request.body(axum::body::Body::empty()).unwrap();
            app.clone().oneshot(request).await.unwrap();
        };

        for flags in [&[][..], &["00"], &["zz"], &["01", "00"]] {
            ask("/fail", flags).await;
        }
        assert!(
            spans.get_finished_spans().unwrap().is_empty(),
            "an unrequested trace was exported"
        );

        for path in ["/fail", "/refuse", "/unrouted"] {
            ask(path, &["01"]).await;
        }
        let exported = spans.get_finished_spans().unwrap();
        let seen: Vec<_> = exported
            .iter()
            .map(|span| {
                assert_eq!(span.name, "http.request");
                assert_eq!(span.span_context.trace_id().to_string(), TRACE_ID);
                let attribute = |key: &str| {
                    let found = span.attributes.iter().find(|kv| kv.key.as_str() == key);
                    found.map(|kv| kv.value.to_string()).unwrap_or_default()
                };
                (
                    attribute("http.route"),
                    attribute("http.response.status_code"),
                    matches!(span.status, Status::Error { .. }),
                )
            })
            .collect();
        assert_eq!(
            seen,
            [
                ("/fail".into(), "503".into(), true),
                ("/refuse".into(), "400".into(), false),
                ("unmatched".into(), "404".into(), false),
            ]
        );
        assert!(logs.get_emitted_logs().unwrap().is_empty());
    }
}
