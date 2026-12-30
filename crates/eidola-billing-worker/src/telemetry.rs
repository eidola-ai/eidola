//! OpenTelemetry for the worker: metrics and logs over OTLP,
//! enabled when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and not empty, read
//! under the process's prefix like every other variable
//! (`eidola_telemetry::OtlpConfig` lists the rest). Support commands start
//! none of this and export nothing.
//!
//! No traces are exported. Nothing asks for one — Stripe sends no trace
//! context, and its dashboard already holds the authoritative request log —
//! and a span per job would carry account work's timing for no signal the
//! counters in `eidola_billing::metrics` do not already give.
//!
//! Labels come from fixed sets only (`eidola_billing::metrics` holds the
//! billing instruments and their rules); logs are for operator
//! misconfiguration and incidents, once per condition or change of state,
//! never a line per job.

use eidola_common::env::Env;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::Layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The service name telemetry carries unless `OTEL_SERVICE_NAME` says
/// otherwise.
pub const SERVICE_NAME: &str = "eidola-billing-worker";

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

    // Dependencies' events reach the bridge only at `warn` and above, so a
    // raised `RUST_LOG` never exports `tokio-postgres`'s bound parameters.
    let log_layer = otel.as_ref().map(|guard| {
        opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge::new(
            &guard.logger_provider,
        )
        .with_filter(eidola_telemetry::otlp_log_targets())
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
            "eidola_billing_worker=info",
            "eidola_postgres=info",
            "hyper=warn",
        ],
    )
}
