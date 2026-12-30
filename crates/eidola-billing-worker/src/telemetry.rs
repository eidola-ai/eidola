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
use eidola_telemetry::server::{LogStream, OtelGuard, Server, Traces};

const SERVER: Server = Server {
    name: "eidola-billing-worker",
    log_directives: &[
        "eidola_billing=info",
        "eidola_billing_worker=info",
        "eidola_postgres=info",
        "hyper=warn",
    ],
    log_to: LogStream::Stderr,
    traces: Traces::None,
};

/// Start telemetry ([`Server::start`]).
pub fn init(env: &Env) -> Option<OtelGuard> {
    SERVER.start(|name| env.var(name), eidola_billing::tls_config())
}
