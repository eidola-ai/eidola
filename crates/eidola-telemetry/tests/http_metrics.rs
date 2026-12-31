//! The labels of the HTTP metrics. In its own process: the
//! instruments bind to the meter provider in place at their first use.

use eidola_telemetry::http::{RequestMetrics, observe};
use opentelemetry::KeyValue;
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};
use opentelemetry_sdk::metrics::{InMemoryMetricExporter, SdkMeterProvider};
use tower::ServiceExt;

/// The method label comes from a fixed set, whatever token a caller sends.
#[test]
fn an_unrouted_method_is_not_a_label_of_its_own() {
    let exporter = InMemoryMetricExporter::default();
    let provider = SdkMeterProvider::builder()
        .with_periodic_exporter(exporter.clone())
        .build();
    opentelemetry::global::set_meter_provider(provider.clone());
    let app = axum::Router::new()
        .route("/x", axum::routing::any(|| async {}))
        .layer(axum::middleware::from_fn_with_state(
            RequestMetrics::new(&[1.0]),
            observe,
        ));
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            for method in ["GET", "POST", "SCAN1", "SCAN2"] {
                let request = axum::http::Request::builder()
                    .method(method)
                    .uri("/x")
                    .body(axum::body::Body::empty())
                    .unwrap();
                app.clone().oneshot(request).await.unwrap();
            }
        });
    provider.force_flush().unwrap();

    let mut methods = std::collections::BTreeSet::new();
    for metric in exporter
        .get_finished_metrics()
        .unwrap()
        .iter()
        .flat_map(|resource| resource.scope_metrics())
        .flat_map(|scope| scope.metrics())
        .filter(|metric| metric.name().starts_with("http.server."))
    {
        let mut collect = |attributes: Vec<&KeyValue>| {
            if attributes
                .iter()
                .any(|a| a.key.as_str() == "http.route" && a.value.as_str() == "/x")
            {
                methods.extend(
                    attributes
                        .iter()
                        .filter(|a| a.key.as_str() == "http.request.method")
                        .map(|a| a.value.to_string()),
                );
            }
        };
        match metric.data() {
            AggregatedMetrics::U64(MetricData::Sum(sum)) => sum
                .data_points()
                .for_each(|point| collect(point.attributes().collect())),
            AggregatedMetrics::F64(MetricData::Histogram(histogram)) => histogram
                .data_points()
                .for_each(|point| collect(point.attributes().collect())),
            _ => {}
        }
    }
    assert_eq!(methods, ["GET", "POST", "other"].map(String::from).into());
}
