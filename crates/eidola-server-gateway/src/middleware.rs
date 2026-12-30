//! HTTP request observability middleware.
//!
//! Opens a tracing span for every request and records HTTP metrics.
//!
//! Spans are aggregated into metrics in process and not exported, unless the
//! request carries a `traceparent` asking to be sampled (see
//! [`crate::telemetry`]).

use std::time::Instant;

use axum::extract::{MatchedPath, Request};
use axum::http::{HeaderMap, Method};
use axum::middleware::Next;
use axum::response::Response;
use eidola_telemetry::trace::Traceparent;
use opentelemetry::KeyValue;
use opentelemetry::trace::{SpanContext, TraceContextExt};
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

use crate::telemetry::metrics;

/// Axum middleware that opens a request span and records HTTP metrics.
pub async fn observe(matched_path: Option<MatchedPath>, request: Request, next: Next) -> Response {
    // A caller can send any token as its method, so only the ones routed here
    // name themselves: the label must not let a scanner mint series.
    let method = match *request.method() {
        Method::GET => "GET",
        Method::POST => "POST",
        _ => "other",
    };
    // `MatchedPath` is absent exactly when no route matched — and then the
    // raw URI is caller-authored: labeling with it would let any scanner
    // mint unbounded per-path series (and put attacker-chosen bytes into
    // the metric stream). Everything unrouted shares one bucket.
    let path = matched_path
        .as_ref()
        .map(|p| p.as_str().to_string())
        .unwrap_or_else(|| "unmatched".to_string());

    let span = tracing::info_span!(
        "http.request",
        otel.kind = "server",
        http.request.method = %method,
        http.route = %path,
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
        let start = Instant::now();
        let response = next.run(request).await;
        let latency = start.elapsed();
        let status = response.status().as_u16();

        let span = tracing::Span::current();
        span.record("http.response.status_code", status);
        // A server error fails the span (OpenTelemetry's HTTP conventions),
        // without the ERROR event that would otherwise be the way to say so.
        if response.status().is_server_error() {
            span.record("otel.status_code", "error");
        }

        // `http.route` is the matched path template or the fixed
        // `unmatched` bucket, never the raw URI, so it cannot carry
        // request-derived values into a label.
        let attrs = [
            KeyValue::new("http.request.method", method),
            KeyValue::new("http.route", path),
            KeyValue::new("http.response.status_code", status as i64),
        ];
        metrics::HTTP_REQUEST_DURATION.record(latency.as_secs_f64(), &attrs);
        metrics::HTTP_REQUEST_COUNT.add(1, &attrs);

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
    metrics::TRACEPARENT_RECEIVED.add(1, &[KeyValue::new("outcome", read.outcome())]);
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

    /// A request answered with a server error ends its span failed; any
    /// other status leaves it unset, and neither writes a log record.
    #[test]
    fn a_server_error_fails_the_request_span() {
        use axum::http::StatusCode;
        use tower::ServiceExt;

        let captured = crate::telemetry::capture::capture(|| {
            let app = axum::Router::new()
                .route(
                    "/fail",
                    axum::routing::get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
                )
                .route(
                    "/refuse",
                    axum::routing::get(|| async { StatusCode::BAD_REQUEST }),
                )
                .layer(axum::middleware::from_fn(observe));
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(async {
                    for path in ["/fail", "/refuse"] {
                        let request = axum::http::Request::get(path)
                            .body(axum::body::Body::empty())
                            .unwrap();
                        app.clone().oneshot(request).await.unwrap();
                    }
                });
        });
        assert_eq!(
            captured.spans,
            vec![
                ("http.request".to_string(), "error"),
                ("http.request".to_string(), "ok"),
            ]
        );
        assert_eq!(captured.logs, 0);
    }

    #[test]
    fn no_headers_yields_no_parent() {
        assert!(requested_trace_parent(&HeaderMap::new()).is_none());
    }
}
