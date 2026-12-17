//! Client-directed trace export, shared by every server that exports spans.
//!
//! Spans are recorded in process for every request, and a trace is exported
//! only when the request asked for it with a well-formed W3C `traceparent`
//! whose sampled flag is set. [`Traceparent::read`] makes that decision from
//! the header, the server's middleware installs the parent it returns on the
//! request's root span, and [`ClientDirectedSampler`] carries the decision to
//! every span beneath it. Nothing else marks a trace for export.
//!
//! # Adding a span
//!
//! Build it with `tracing::info_span!`, which carries only the fields written
//! in it, and run a fallible call in it with [`in_span`]. **Never
//! `#[instrument]`:** it captures every function argument as a span field by
//! default, which on these servers would put account ids, secrets, nullifiers
//! and spend proofs into a requested trace. Its `err` option reports failure
//! by logging every failed call. A test here holds the gateway, the account
//! service and `eidola-billing` to this.

use opentelemetry::KeyValue;
use opentelemetry::trace::{
    Link, SpanContext, SpanId, SpanKind, TraceContextExt, TraceFlags, TraceId, TraceState,
};
use opentelemetry_sdk::trace::{SamplingDecision, SamplingResult, ShouldSample};
use tracing::Instrument as _;

/// The per-layer filter for an OpenTelemetry trace layer: spans pass, events
/// do not.
///
/// `tracing-opentelemetry` copies every event inside a span onto that span as
/// a span event, fields and all, with or without context activation. In a
/// requested trace that would export the request's log lines under its trace
/// id, along with any dependency's debug output `RUST_LOG` enables, such as
/// `tokio-postgres`'s bound parameters. A span reports failure through its
/// `otel.status_code` field instead.
pub fn spans_only() -> tracing_subscriber::filter::FilterFn<fn(&tracing::Metadata<'_>) -> bool> {
    tracing_subscriber::filter::FilterFn::new(|metadata| metadata.is_span())
}

/// Runs `call` in `span`, and marks `span` failed when `call` returns an error.
///
/// The span is built by the caller and must declare `otel.status_code` as
/// [`tracing::field::Empty`]: `tracing` records only declared fields. The
/// status is recorded on that span's own handle, never on
/// [`tracing::Span::current`], which is the enclosing span whenever the
/// subscriber's filter turns this one off: a failed query would then fail
/// the request it ran in. Nothing is logged: a line for every failed call
/// would be a per-request record whenever the failure is one.
pub async fn in_span<T, E>(
    span: tracing::Span,
    call: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    debug_assert!(span.is_disabled() || span.has_field("otel.status_code"));
    let result = call.instrument(span.clone()).await;
    if result.is_err() {
        span.record("otel.status_code", "error");
    }
    result
}

/// Sampler that records every span in process and exports only those whose
/// trace was explicitly requested.
///
/// - `RecordOnly` for a trace with no sampled parent. The span is built and
///   run through the processors, so an in-process aggregator sees it, but its
///   sampled flag stays clear and the exporting processor drops it. This is
///   *not* `Drop`, which produces a non-recording span: `on_end` would never
///   fire, and any aggregate built from spans would read zero.
/// - `RecordAndSample` when the parent context is already sampled. Middleware
///   installs a sampled remote parent for a request carrying a `traceparent`
///   that asks to be sampled; every child span then inherits it, so such a
///   request exports its whole tree rather than a disconnected fragment.
///
/// The sampler never promotes a trace on its own — it propagates the decision
/// middleware made, which keeps that decision in one place.
#[derive(Debug, Clone)]
pub struct ClientDirectedSampler;

impl ShouldSample for ClientDirectedSampler {
    fn should_sample(
        &self,
        parent_context: Option<&opentelemetry::Context>,
        _trace_id: TraceId,
        _name: &str,
        _span_kind: &SpanKind,
        _attributes: &[KeyValue],
        _links: &[Link],
    ) -> SamplingResult {
        let parent_sampled = parent_context
            .map(|cx| cx.span().span_context().is_sampled())
            .unwrap_or(false);

        SamplingResult {
            decision: if parent_sampled {
                SamplingDecision::RecordAndSample
            } else {
                SamplingDecision::RecordOnly
            },
            attributes: Vec::new(),
            trace_state: Default::default(),
        }
    }
}

/// What an inbound `traceparent` header asks for.
///
/// The sampled flag is honored rather than assumed. Per W3C Trace Context it
/// reports whether the caller recorded the request, and generic client-side
/// OpenTelemetry instrumentation injects `traceparent` on every outbound call
/// with the flag reflecting its own sampler. Honoring it means such a client
/// only causes an export when it too is recording.
///
/// The trace id is the caller's. A caller reusing one across requests asserts
/// that those requests are related, so anything generating this header must
/// mint a fresh random id per attempt, including on retries, where resending
/// the original headers is the obvious implementation and the wrong one.
#[derive(Debug, Clone, PartialEq)]
pub enum Traceparent {
    /// A well-formed header with its sampled flag set: the request's trace is
    /// exported under this remote parent.
    Sampled(SpanContext),
    /// A well-formed header with its sampled flag clear: the request is
    /// treated as untraced.
    NotSampled,
    /// Anything else, including a value that is not visible ASCII and a header
    /// sent more than once.
    Malformed,
}

impl Traceparent {
    /// Read a request's `traceparent` from the raw values of every field line
    /// it arrived in, or `None` if there were none.
    ///
    /// More than one line is malformed, whatever the lines hold. HTTP lets an
    /// intermediary combine them into one comma-separated value, which is not
    /// a `traceparent`, so reading only the first would make the decision
    /// depend on the path the request took.
    pub fn read<'a>(values: impl IntoIterator<Item = &'a [u8]>) -> Option<Self> {
        let mut values = values.into_iter();
        let value = values.next()?;
        Some(match values.next() {
            None => Self::read_one(value),
            Some(_) => Self::Malformed,
        })
    }

    fn read_one(value: &[u8]) -> Self {
        let Some(parent) = std::str::from_utf8(value).ok().and_then(parse) else {
            return Self::Malformed;
        };
        if parent.is_sampled() {
            Self::Sampled(parent)
        } else {
            Self::NotSampled
        }
    }

    /// The parent to install on the request's root span, for a request that
    /// asked to be traced.
    pub fn sampled_parent(self) -> Option<SpanContext> {
        match self {
            Self::Sampled(parent) => Some(parent),
            Self::NotSampled | Self::Malformed => None,
        }
    }

    /// The `outcome` label a server counts this header under:
    /// `sampled`, `not_sampled` or `malformed`.
    pub fn outcome(&self) -> &'static str {
        match self {
            Self::Sampled(_) => "sampled",
            Self::NotSampled => "not_sampled",
            Self::Malformed => "malformed",
        }
    }
}

/// Parse a W3C `traceparent` into a remote span context.
///
/// Format: `<version>-<32 hex trace id>-<16 hex span id>-<2 hex flags>`. Only
/// version `00` is accepted, and the sampled bit of the flags is carried
/// through as-is.
///
/// Parsed by hand rather than by installing a `TextMapPropagator`: a global
/// propagator would also extract and propagate context on the server's own
/// outbound calls, which would put the trace id on requests to upstreams,
/// Stripe, and Postgres.
fn parse(value: &str) -> Option<SpanContext> {
    let mut parts = value.split('-');
    let (version, trace_id, span_id, flags) =
        (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || version != "00" {
        return None;
    }

    // Exact W3C field shapes, checked before parsing: `from_hex` /
    // `from_str_radix` alone accept variable-length (and uppercase, and
    // `+`-prefixed) values, so without this a header like `00-1-1-01`
    // would opt its request into export against this function's
    // well-formed-only contract.
    let exact_lower_hex = |s: &str, len: usize| {
        s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    };
    if !exact_lower_hex(trace_id, 32) || !exact_lower_hex(span_id, 16) || !exact_lower_hex(flags, 2)
    {
        return None;
    }

    let trace_id = TraceId::from_hex(trace_id).ok()?;
    let span_id = SpanId::from_hex(span_id).ok()?;
    if trace_id == TraceId::INVALID || span_id == SpanId::INVALID {
        return None;
    }

    let flags = u8::from_str_radix(flags, 16).ok()?;

    Some(SpanContext::new(
        trace_id,
        span_id,
        TraceFlags::new(flags) & TraceFlags::SAMPLED,
        true,
        TraceState::default(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(flags: &str) -> Vec<u8> {
        format!("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-{flags}").into_bytes()
    }

    /// A request carrying `value` in a single `traceparent` line.
    fn read(value: &[u8]) -> Traceparent {
        Traceparent::read([value]).expect("one line")
    }

    #[test]
    fn no_lines_are_no_traceparent() {
        assert_eq!(Traceparent::read([]), None);
    }

    /// A repeated header reads as its lines combined into one would: malformed,
    /// even when every line is well formed and asks to be sampled.
    #[test]
    fn a_repeated_traceparent_is_malformed() {
        let (sampled, unsampled) = (header("01"), header("00"));
        for lines in [
            [&sampled, &unsampled],
            [&unsampled, &sampled],
            [&sampled, &sampled],
        ] {
            let read = Traceparent::read(lines.map(Vec::as_slice));
            assert_eq!(read, Some(Traceparent::Malformed), "{lines:?}");
            assert_eq!(
                Traceparent::read([lines.map(Vec::as_slice).join(&b", "[..]).as_slice()]),
                read
            );
        }
    }

    #[test]
    fn a_sampled_traceparent_yields_a_remote_sampled_parent() {
        let read = read(&header("01"));
        assert_eq!(read.outcome(), "sampled");
        let parent = read.sampled_parent().expect("sampled");
        assert!(parent.is_sampled());
        assert!(parent.is_remote());
    }

    /// Only the sampled bit is carried; other flag bits neither sample nor
    /// survive.
    #[test]
    fn only_the_sampled_flag_is_carried() {
        let parent = read(&header("03")).sampled_parent().expect("sampled");
        assert_eq!(parent.trace_flags(), TraceFlags::SAMPLED);
        assert_eq!(read(&header("02")), Traceparent::NotSampled);
    }

    /// A clear sampled bit is carried through, so the request is not exported.
    #[test]
    fn an_unsampled_traceparent_yields_no_parent() {
        let read = read(&header("00"));
        assert_eq!(read, Traceparent::NotSampled);
        assert_eq!(read.outcome(), "not_sampled");
        assert!(read.sampled_parent().is_none());
    }

    #[test]
    fn rejects_malformed_traceparents() {
        for bad in [
            "",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-nothex-00f067aa0ba902b7-01",
            // Wrong field lengths: `u128::from_str_radix` would happily
            // parse these, so the shape check is what rejects them.
            "00-1-1-01",
            "00-4bf92f3577b34da6a3ce929d0e0e47361-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-1",
            // `from_str_radix` accepts a leading `+`; W3C hex has none.
            "00-+bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            // W3C requires lowercase hex.
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-0F",
        ] {
            let read = read(bad.as_bytes());
            assert_eq!(read, Traceparent::Malformed, "should have rejected {bad:?}");
            assert_eq!(read.outcome(), "malformed");
        }
    }

    /// A value that is not UTF-8 is as malformed as a failed parse, so
    /// byte-corrupted client instrumentation still shows in the count.
    #[test]
    fn a_non_utf8_value_is_malformed() {
        let mut value = header("01");
        value[3] = 0xff;
        assert_eq!(read(&value), Traceparent::Malformed);
    }

    /// With no parent — the shape of every ordinary request — the decision
    /// must be `RecordOnly`. That is load-bearing and easy to break by
    /// reaching for the more obvious `AlwaysOff`, which yields `Drop`: spans
    /// become non-recording, `on_end` never fires, and every aggregate built
    /// from spans silently reads zero.
    #[test]
    fn an_unparented_span_records_without_sampling() {
        let result = ClientDirectedSampler.should_sample(
            None,
            TraceId::from_bytes([1; 16]),
            "http.request",
            &SpanKind::Server,
            &[],
            &[],
        );
        assert_eq!(result.decision, SamplingDecision::RecordOnly);
    }

    #[test]
    fn a_sampled_parent_is_followed() {
        let parent = read(&header("01")).sampled_parent().expect("sampled");
        let cx = opentelemetry::Context::new().with_remote_span_context(parent.clone());
        let result = ClientDirectedSampler.should_sample(
            Some(&cx),
            parent.trace_id(),
            "http.request",
            &SpanKind::Server,
            &[],
            &[],
        );
        assert_eq!(result.decision, SamplingDecision::RecordAndSample);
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

    /// No span on the gateway or the account service captures arguments,
    /// `eidola-billing`'s included, whose store and Stripe spans run inside
    /// the account service's requests: all three build spans with
    /// `info_span!` and never with the attribute.
    #[test]
    fn no_server_span_captures_arguments() {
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

        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for (name, span) in [
            ("eidola-server-gateway", "db.record_nullifiers"),
            ("eidola-server-accounts", "db.get_account_by_id"),
            ("eidola-billing", "stripe.request"),
        ] {
            let mut files = Vec::new();
            sources(&crates.join(name).join("src"), &mut files);
            assert!(
                files.iter().any(|(_, text)| text.contains(span)),
                "the scan reads no `{name}` source with a `{span}` span"
            );
            for (path, text) in &files {
                let found = instrument_attributes(text);
                assert!(found.is_empty(), "{path}: {found:?}; use `in_span`");
            }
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
}
