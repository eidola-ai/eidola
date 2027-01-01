//! Starting an HTTP server's or worker's telemetry: the log subscriber and,
//! when an OTLP endpoint is configured, the providers behind it. Each server
//! states what is its own in a [`Server`]; the rest is the same for all.
//!
//! The resource carries a random `service.instance.id`. Processes run side by
//! side under one service name, during a cutover at least, and the instance
//! keeps their cumulative series apart. It names the process only.

use opentelemetry::KeyValue;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::logs::SdkLoggerProvider;
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::trace::{SdkTracer, SdkTracerProvider, SpanLimits, TracerProviderBuilder};
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use crate::trace::ClientDirectedSampler;
use crate::{OtlpConfig, log_filter, otlp_http_clients, otlp_log_targets};

/// What one server's telemetry has of its own.
pub struct Server {
    /// The service name telemetry carries unless `OTEL_SERVICE_NAME` says
    /// otherwise: the binary's fixed container name.
    pub name: &'static str,
    /// Added over `RUST_LOG` ([`Server::log_filter`]).
    pub log_directives: &'static [&'static str],
    /// Where log lines are written.
    pub log_to: LogStream,
    pub traces: Traces,
}

/// The stream log lines are written to, whatever is exported.
#[derive(Clone, Copy, Debug)]
pub enum LogStream {
    Stdout,
    Stderr,
}

/// Which traces a server exports.
pub enum Traces {
    /// None: spans are neither recorded nor exported.
    None,
    /// Those a request asked for ([`crate::trace`]). Every span is recorded,
    /// and goes first to any processor the function adds.
    ClientDirected(fn(TracerProviderBuilder) -> TracerProviderBuilder),
}

/// The providers, held so they can be flushed and shut down. Dropping this
/// exports nothing: the subscriber and the global meter hold them too.
pub struct OtelGuard {
    tracer_provider: Option<SdkTracerProvider>,
    meter_provider: SdkMeterProvider,
    logger_provider: SdkLoggerProvider,
}

impl OtelGuard {
    /// Flush and shut down every provider.
    pub fn shutdown(self) {
        if let Some(Err(e)) = self.tracer_provider.map(|provider| provider.shutdown()) {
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

impl Server {
    /// Install the log subscriber and, when `lookup` names an OTLP endpoint
    /// ([`OtlpConfig::read`]), the providers and the global meter provider.
    /// Returns the guard when OTLP export is enabled. The exporters connect
    /// with `tls`.
    pub fn start(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
        tls: rustls::ClientConfig,
    ) -> Option<OtelGuard> {
        let otel = OtlpConfig::read(&lookup, self.name).map(|config| self.providers(config, tls));
        let trace_layer = otel
            .as_ref()
            .and_then(|guard| guard.tracer_provider.as_ref())
            .map(|provider| trace_layer(provider.tracer(self.name)));
        let log_layer = otel.as_ref().map(|guard| log_layer(&guard.logger_provider));
        let writer = match self.log_to {
            LogStream::Stdout => BoxMakeWriter::new(std::io::stdout),
            LogStream::Stderr => BoxMakeWriter::new(std::io::stderr),
        };
        tracing_subscriber::registry()
            .with(self.log_filter(&lookup("RUST_LOG").unwrap_or_default()))
            .with(tracing_subscriber::fmt::layer().with_writer(writer))
            .with(trace_layer)
            .with(log_layer)
            .init();
        otel
    }

    /// The event and span filter ([`log_filter`]). This crate is held at
    /// `info` with the server's own: a request's span is this crate's
    /// (`crate::http`), and without it no requested trace is exported.
    pub fn log_filter(&self, rust_log: &str) -> EnvFilter {
        log_filter(rust_log, self.log_directives)
            .add_directive("eidola_telemetry=info".parse().expect("a valid directive"))
    }

    fn providers(&self, config: OtlpConfig, tls: rustls::ClientConfig) -> OtelGuard {
        let timeouts = config.timeouts();
        let [traces_client, metrics_client, logs_client] =
            otlp_http_clients(tls, [timeouts.traces, timeouts.metrics, timeouts.logs]);
        let instance = uuid::Uuid::new_v4().to_string();
        let resource = config.resource([KeyValue::new("service.instance.id", instance)]);

        // The batch exporter drops unsampled spans before batching, and
        // `ClientDirectedSampler` samples only a trace a request asked for,
        // so the export path stays empty for ordinary traffic.
        let tracer_provider = match self.traces {
            Traces::None => None,
            Traces::ClientDirected(processors) => Some(
                processors(
                    SdkTracerProvider::builder()
                        .with_resource(resource.clone())
                        .with_sampler(ClientDirectedSampler)
                        .with_span_limits(SpanLimits::default()),
                )
                .with_span_processor(config.span_batch_processor(traces_client))
                .build(),
            ),
        };
        let meter_provider = config.meter_provider(resource.clone(), metrics_client);
        opentelemetry::global::set_meter_provider(meter_provider.clone());
        OtelGuard {
            tracer_provider,
            meter_provider,
            logger_provider: config.logger_provider(resource, logs_client),
        }
    }
}

/// The OTel trace layer exactly as production runs it.
///
/// Context activation (the `tracing-opentelemetry` default) makes entering
/// a tracing span attach its OpenTelemetry context to the ambient
/// task-local — and the SDK logger stamps that context's trace and span
/// IDs onto every log record it exports, sampled or not. That would give
/// each request's log lines a shared trace id: exactly the "span context
/// by which to group them back into a request" that privacy-guarantees.md
/// §3.3 rules out. Nothing in these servers consumes the ambient context
/// (no propagator, no OTel-API spans), so activation buys nothing and
/// stays off. Events stay out of the layer too ([`crate::trace::spans_only`]),
/// so a client-directed trace carries no log line as a span event. Tests
/// build their stacks through this same function, so the configuration under
/// test is the configuration deployed.
pub fn trace_layer<S>(tracer: SdkTracer) -> impl Layer<S>
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
{
    tracing_opentelemetry::layer()
        .with_tracer(tracer)
        .with_context_activation(false)
        .with_filter(crate::trace::spans_only())
}

/// The OTLP log bridge exactly as production runs it: dependencies' events
/// only at `warn` and above ([`otlp_log_targets`]), so a raised `RUST_LOG`
/// never exports `tokio-postgres`'s bound parameters.
pub fn log_layer<S>(provider: &SdkLoggerProvider) -> impl Layer<S> + use<S>
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
{
    opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge::new(provider)
        .with_filter(otlp_log_targets())
}

#[cfg(test)]
pub(crate) mod tests {
    use opentelemetry::trace::{
        SpanContext, SpanId, TraceContextExt, TraceFlags, TraceId, TraceState,
    };
    use opentelemetry_sdk::logs::InMemoryLogExporter;
    use opentelemetry_sdk::trace::InMemorySpanExporter;
    use tracing_opentelemetry::OpenTelemetrySpanExt;

    use super::*;
    use crate::trace::in_span;

    const SERVER: Server = Server {
        name: "eidola-test",
        log_directives: &["hyper=warn"],
        log_to: LogStream::Stderr,
        traces: Traces::ClientDirected(|builder| builder),
    };

    pub(crate) const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";

    /// A tracing stack built like production's (the same filter over
    /// `rust_log`, trace layer and log bridge), exporting through `spans` and
    /// `logs`.
    pub(crate) fn stack(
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

    /// However far `RUST_LOG` is raised, a dependency's events below `warn`
    /// reach stderr only: `tokio-postgres` logs bound parameters at `debug`.
    #[test]
    fn a_raised_rust_log_exports_no_dependency_debug_output() {
        let spans = InMemorySpanExporter::default();
        let logs = InMemoryLogExporter::default();
        let subscriber = stack("trace", &spans, &logs);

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
            let subscriber = stack(rust_log, &spans, &logs);
            let _default = tracing::subscriber::set_default(subscriber);

            let request =
                tracing::info_span!("http.request", otel.status_code = tracing::field::Empty);
            let parent =
                crate::trace::Traceparent::read([
                    format!("00-{TRACE_ID}-00f067aa0ba902b7-01").as_bytes()
                ])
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
        let subscriber = stack("", &spans, &logs);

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
