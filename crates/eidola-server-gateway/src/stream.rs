//! The chat answer's stream: relayed to the client while the request may run,
//! and ended with its refunds.

use std::time::{Duration, Instant};

use opentelemetry::KeyValue;
use tokio::sync::mpsc;

use crate::AppState;
use crate::auth::{AuthContext, AuthMethod};
use crate::backend::{BackendStreamEvent, ResolvedModel};
use crate::charge::{RequestPrice, early_cost, settled_cost};
use crate::credentials;
use crate::engine_trust::protocol::ValidatedRequest;
use crate::error::ServerError;
use crate::handlers::{Opened, open_upstream};
use crate::padding::{self, Cadence, StreamEvent};
use crate::response::{
    EidolaStreamMetadata, RefundInfo, build_privacy_metadata, build_verification_metadata,
};
use crate::settlement::{PaidInputs, settle_inputs};
use crate::types::{ChatCompletionChunk, Usage};

/// The longest this gateway lets a paid request run: a request still running
/// then is ended, and settled as a request that ended early. A resource bound
/// on the gateway's own work (an engine slot, a connection, a task), not part
/// of the payment contract: whether a provisional refund is final is decided
/// by whether a request is still being served (`credentials::LiveSpends`),
/// not by the clock. Thirty minutes is far past any completion a catalogued
/// model's declared ceiling allows at the engine's speed, so only a stalled
/// request or a client that will not read reaches it.
pub(crate) const MAX_REQUEST_DURATION: Duration = Duration::from_secs(30 * 60);

/// How long past its deadline (or, for a stream cut off there, past the cut)
/// a stream offers its terminal metadata to a client that is not reading: the
/// refund is already stored, so this bounds only how long the task waits to
/// hand it over in band, on every ending.
const DEADLINE_DELIVERY_GRACE: Duration = Duration::from_secs(5);

/// How long a stream's client may take nothing at all before the stream is
/// ended as if it had gone.
///
/// The client-facing stream writes a frame every tick (50 ms) while its
/// client reads, so this is a client, and every buffer between it and this
/// server, that has accepted nothing for that long. A client that stops
/// reading but keeps its connection open would otherwise hold its engine's
/// admission slot to the request's deadline, at the price of what was
/// generated before the backpressure reached the engine: a few cheap requests
/// could hold every slot. A minute is long past a reader's hiccups (TCP
/// retransmissions, a brief loss of signal); the cost of a shorter one is a
/// paused reader's answer cut off, settled on what was generated like any
/// early ending.
pub(crate) const CLIENT_STALL_LIMIT: Duration = Duration::from_secs(60);

/// The answer to a request ended at its deadline
/// ([`MAX_REQUEST_DURATION`] after its nullifier was recorded).
pub(crate) fn request_deadline_error() -> ServerError {
    ServerError::Backend {
        status: 504,
        error_type: "timeout".to_string(),
        message: "the request reached its deadline and was ended".to_string(),
    }
}

/// The answer to a request ended because the gateway is shutting down.
pub(crate) fn request_shutdown_error() -> ServerError {
    ServerError::ServiceUnavailable(
        "the gateway is shutting down and ended the request".to_string(),
    )
}

/// When a paid request is ended if it has not ended by itself: at its
/// deadline, or sooner, when the gateway shutting down ends every request it
/// still serves (`credentials::LiveSpends::drain`). Either way it is settled
/// as the request it was at that moment: ended early on what was generated,
/// or, before its engine answered, as [`open_upstream`] settles a request its
/// deadline ends.
#[derive(Clone)]
pub(crate) struct RequestLimit {
    deadline: tokio::time::Instant,
    live: std::sync::Arc<credentials::LiveSpends>,
}

impl RequestLimit {
    /// The limit of a request served by `state`, `duration` from now.
    pub(crate) fn from_now(state: &AppState, duration: Duration) -> Self {
        Self {
            deadline: tokio::time::Instant::now() + duration,
            live: state.live_spends.clone(),
        }
    }

    /// Why the request is to end, if it is already.
    pub(crate) fn passed(&self) -> Option<EarlyEnding> {
        if tokio::time::Instant::now() >= self.deadline {
            Some(EarlyEnding::Deadline)
        } else if self.live.is_ending() {
            Some(EarlyEnding::Shutdown)
        } else {
            None
        }
    }

    /// Resolves when the request is to end, saying why.
    pub(crate) async fn reached(&self) -> EarlyEnding {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(self.deadline) => EarlyEnding::Deadline,
            () = self.live.ending() => EarlyEnding::Shutdown,
        }
    }
}

/// Per-stream timing accumulator behind the streaming instruments.
///
/// Lives for exactly one stream and reports once, when the stream terminates.
/// Everything it holds is a duration or a count: it never sees content, and no
/// value it produces is attributed to an individual request — each one lands
/// in a histogram bucket or a counter keyed only by model.
struct StreamTiming {
    model_id: String,
    dispatched_at: Instant,
    first_chunk_at: Option<Instant>,
    last_chunk_at: Option<Instant>,
    chunks: u64,
    /// Output chunks stamped strictly after `first_chunk_at`. Chunk stamps
    /// have socket-read resolution — every SSE event parsed out of one
    /// read shares one stamp — so this, not `chunks`, is what says how
    /// much of the stream the observed timing window actually covers (see
    /// `observations`).
    chunks_after_first: u64,
    max_gap: Duration,
}

impl StreamTiming {
    fn new(model_id: String, dispatched_at: Instant) -> Self {
        Self {
            model_id,
            dispatched_at,
            first_chunk_at: None,
            last_chunk_at: None,
            chunks: 0,
            chunks_after_first: 0,
            max_gap: Duration::ZERO,
        }
    }

    fn model_attr(&self) -> [KeyValue; 1] {
        [KeyValue::new("model", self.model_id.clone())]
    }

    /// Note an output-bearing chunk, at the instant the upstream reader
    /// took it off the socket (see [`BackendStreamEvent`] — handler-side
    /// arrival would additionally fold this process's channel buffering
    /// into every gap; the socket stamp removes that, though a client
    /// slow enough to exhaust the bounded buffers still throttles the
    /// socket itself). Records time-to-first-token on the first one and
    /// tracks the largest inter-chunk gap after that.
    fn on_chunk(&mut self, at: Instant) {
        match self.last_chunk_at {
            None => {
                self.first_chunk_at = Some(at);
                crate::telemetry::metrics::CHAT_TTFT.record(
                    at.duration_since(self.dispatched_at).as_secs_f64(),
                    &self.model_attr(),
                );
            }
            Some(previous) => {
                self.max_gap = self.max_gap.max(at.duration_since(previous));
                if self.first_chunk_at.is_some_and(|first| at > first) {
                    self.chunks_after_first += 1;
                }
            }
        }
        self.last_chunk_at = Some(at);
        self.chunks += 1;
    }

    /// The max-gap and output-rate observations this stream yields, or
    /// `None` where no meaningful observation exists. Pure, so the
    /// arithmetic is unit-testable apart from the instruments.
    ///
    /// Both need real inter-chunk timing to exist: when every output chunk
    /// shared one socket-read stamp (a coalesced read — common for short
    /// responses), no timing was observed at all, and recording anyway
    /// would fabricate a perfectly smooth zero gap and an unbounded rate.
    ///
    /// The rate's window opens at the first stamp, so it covers generating
    /// only the chunks stamped after it — `chunks_after_first` of
    /// `chunks`. The numerator is scaled to that share of the total
    /// tokens; computing the share from stamped-after counts rather than
    /// chunk ordinals is what keeps a coalesced burst honest (499 chunks
    /// in one read followed by 1 more is 1/500 of the tokens across the
    /// window, not 499/500). Assumes tokens spread roughly evenly across
    /// chunks — exact in the common one-token-per-chunk case.
    fn observations(&self, completion_tokens: Option<u64>) -> (Option<f64>, Option<f64>) {
        if self.chunks < 2 || self.chunks_after_first == 0 {
            return (None, None);
        }
        let (Some(first), Some(last)) = (self.first_chunk_at, self.last_chunk_at) else {
            return (None, None);
        };

        let gap = Some(self.max_gap.as_secs_f64());

        let generation = last.duration_since(first).as_secs_f64();
        let rate = match completion_tokens {
            Some(tokens) if tokens > 0 && generation > 0.0 => {
                let tokens_in_window =
                    tokens as f64 * self.chunks_after_first as f64 / self.chunks as f64;
                Some(tokens_in_window / generation)
            }
            _ => None,
        };

        (gap, rate)
    }

    /// Report the stream's outcome. Called exactly once, on every terminal
    /// path, at the moment the terminal condition is observed — before
    /// refund settlement and metadata delivery, which are our own
    /// post-stream work: the duration histogram is documented as
    /// dispatch-to-final-chunk, and recording it later would let a slow
    /// database read as an upstream generation regression. `ended_at` is
    /// the upstream-side stamp of that terminal event where one exists
    /// (the Done event carries one); error paths pass their observation
    /// time.
    ///
    /// The output rate is measured across the *generation* window (first chunk
    /// to last), not the whole stream: time-to-first-token is already its own
    /// histogram, and leaving prefill in the denominator would make the rate
    /// move for two unrelated reasons at once.
    fn finish(self, reason: &'static str, completion_tokens: Option<u64>, ended_at: Instant) {
        let attrs = self.model_attr();

        crate::telemetry::metrics::CHAT_STREAM_OUTCOME.add(
            1,
            &[
                KeyValue::new("model", self.model_id.clone()),
                KeyValue::new("reason", reason),
            ],
        );
        crate::telemetry::metrics::CHAT_STREAM_DURATION.record(
            ended_at.duration_since(self.dispatched_at).as_secs_f64(),
            &attrs,
        );

        let (gap, rate) = self.observations(completion_tokens);
        if let Some(gap) = gap {
            crate::telemetry::metrics::CHAT_INTER_TOKEN_GAP_MAX.record(gap, &attrs);
        }
        if let Some(rate) = rate {
            crate::telemetry::metrics::CHAT_OUTPUT_RATE.record(rate, &attrs);
        }
    }
}

/// Whether a streamed chunk carries generated output — content, reasoning,
/// or tool-call fragments. The role preamble, the bare finish-reason chunk,
/// and the usage-only final chunk (which we force via `include_usage`) carry
/// none, and must not feed [`StreamTiming`]: they would start the
/// time-to-first-token clock before the first generated token and stretch
/// the generation window the output rate and max-gap instruments measure.
fn carries_output(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.iter().any(|choice| {
        let delta = &choice.delta;
        delta.content.as_deref().is_some_and(|s| !s.is_empty())
            || delta
                .reasoning_content
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || delta.reasoning.as_deref().is_some_and(|s| !s.is_empty())
            || delta.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
    })
}

/// Whether a streamed chunk is the engine's running count and nothing else:
/// `usage`, on choices that say nothing (no role, output, finish reason or
/// `continuable`). The node sends one for a step that generated tokens and
/// gave out no text (a tool call still being read, held-back text); it is
/// kept for billing and never offered to the client. The final usage chunk
/// has no choices and is not one of these.
fn carries_only_a_count(chunk: &ChatCompletionChunk) -> bool {
    chunk.usage.is_some()
        && !chunk.choices.is_empty()
        && chunk.choices.iter().all(|choice| {
            let delta = &choice.delta;
            choice.finish_reason.is_none()
                && choice.continuable.is_none()
                && delta.role.is_none()
                && delta.content.is_none()
                && delta.reasoning_content.is_none()
                && delta.reasoning.is_none()
                && delta.tool_calls.is_none()
        })
}

/// Handle a streaming chat completion request.
pub(crate) async fn handle_streaming_request(
    state: AppState,
    validated: &ValidatedRequest,
    inputs: PaidInputs,
    resolved: &ResolvedModel,
    price: RequestPrice,
    limit: RequestLimit,
) -> Result<axum::response::Response, ServerError> {
    let model = &resolved.model;
    let charge_credits = inputs.hold();
    let auth_context = AuthContext {
        method: AuthMethod::AnonymousCredential,
    };

    // Stream timing is measured from upstream dispatch, not from request
    // arrival: everything before this point is our own verification work,
    // which the HTTP-level histogram already covers.
    let dispatched_at = Instant::now();
    let upstream_rx = match open_upstream(&state, validated, &inputs, &limit).await {
        Opened::Stream(rx) => rx,
        Opened::Answered(answer) => return Ok(answer),
    };

    // Events for the client, framed by `padding` into fixed-size writes on a
    // fixed tick, the waiting bytes bounded (see `padding::EventSender::send`).
    let (tx, padded) = padding::channel(Cadence::CLIENT_FACING);

    // Move values into the spawned task. The task refunds every input
    // itself, each under the key that input names.
    let spent = inputs;
    let model_id = model.sha256.clone();
    let echo = resolved.echo.clone();
    let provider = crate::engine_router::PROVIDER;

    tokio::spawn(async move {
        // Every terminal metadata write is abandoned by then.
        let delivery_until = limit.deadline + DEADLINE_DELIVERY_GRACE;
        let mut timing = StreamTiming::new(model_id.clone(), dispatched_at);
        let (ending, final_usage) =
            forward_stream(upstream_rx, &tx, &limit, &echo, &mut timing).await;
        match ending {
            StreamEnding::Done(meta, at) => {
                let is_tee = meta.tee_type.is_some();
                timing.finish(
                    "done",
                    final_usage.as_ref().map(|u| u.completion_tokens as u64),
                    at,
                );

                // Record token usage metrics (safe: only model + counts).
                if let Some(usage) = &final_usage {
                    let model_attr = KeyValue::new("model", model_id.clone());
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        usage.prompt_tokens as u64,
                        &[model_attr.clone(), KeyValue::new("type", "prompt")],
                    );
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        usage.completion_tokens as u64,
                        &[model_attr, KeyValue::new("type", "completion")],
                    );
                }
                // The prompt tokens a settled request was charged at the
                // cached rate: its declaration, never the engine's report of
                // its cache.
                if let Some(cached) = price.declared_cached_tokens() {
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        cached,
                        &[
                            KeyValue::new("model", model_id.clone()),
                            KeyValue::new("type", "declared_cached_prompt"),
                        ],
                    );
                }

                let privacy = build_privacy_metadata(&auth_context, is_tee, &meta.provider);
                let verification = build_verification_metadata(None);

                // Compute the refund from usage, with the charge clamped
                // to the pricing contract.
                let cost = settled_cost(final_usage.as_ref(), &price, charge_credits);
                let refunds = settle_inputs(&state, &spent, cost).await;
                // Settled: the spends leave the live set before the refunds
                // are handed over, which may take as long as the client.
                drop(spent);

                send_metadata_event(
                    &tx,
                    refunds,
                    privacy,
                    verification,
                    meta.chat_id.unwrap_or_default(),
                    true,
                    delivery_until,
                )
                .await;
            }
            StreamEnding::Early(reason) => {
                // Settled on what the engine generated up to its last chunk
                // (`early_cost`), consumed from the inputs in input order
                // like any charge; the engine was released before this.
                timing.finish(reason.label(), None, Instant::now());
                let cost = early_cost(final_usage.as_ref(), &price, charge_credits);
                let refunds = settle_inputs(&state, &spent, cost).await;
                drop(spent);
                if reason != EarlyEnding::ClientGone {
                    // A client cut off at the deadline, by the shutdown or
                    // for not reading is offered its refund in band for the
                    // grace alone.
                    let until = if matches!(
                        reason,
                        EarlyEnding::Deadline | EarlyEnding::Shutdown | EarlyEnding::ClientStalled
                    ) {
                        tokio::time::Instant::now() + DEADLINE_DELIVERY_GRACE
                    } else {
                        delivery_until
                    };
                    let privacy = build_privacy_metadata(&auth_context, true, provider);
                    let verification = build_verification_metadata(None);
                    // No `[DONE]`: the answer did not finish, and the
                    // client must not take what arrived for a whole one.
                    send_metadata_event(
                        &tx,
                        refunds,
                        privacy,
                        verification,
                        String::new(),
                        false,
                        until,
                    )
                    .await;
                }
            }
        }
    });

    Ok(padding::padded_sse_response(padded))
}

/// Send the stream's metadata event, carrying its refunds, then `[DONE]` when
/// `finished` (the engine said it was done). A stream that ended early gets
/// the metadata and no `[DONE]`, so a client reads it as the interrupted
/// answer it is and still finds its refund in band.
///
/// Abandoned at `until`, whatever ending it closes, and as soon as the client
/// has stopped reading ([`CLIENT_STALL_LIMIT`]): a client that holds its
/// connection open without reading holds the task no longer than it could
/// while the engine was still answering, and the refund is stored before
/// this runs.
#[allow(clippy::too_many_arguments)]
async fn send_metadata_event(
    tx: &padding::EventSender,
    refunds: Vec<RefundInfo>,
    privacy: crate::response::PrivacyMetadata,
    verification: crate::response::VerificationMetadata,
    chat_id: String,
    finished: bool,
    until: tokio::time::Instant,
) {
    let stream_meta = EidolaStreamMetadata::new(chat_id, privacy, verification, refunds);
    let json_str = serde_json::to_string(&stream_meta).unwrap();
    let delivered = async {
        let _ = tx.send(StreamEvent::Json(json_str)).await;
        if finished {
            let _ = tx.send(StreamEvent::Done).await;
        }
    };
    tokio::select! {
        () = delivered => {}
        () = tokio::time::sleep_until(until) => {}
        () = tx.stalled(CLIENT_STALL_LIMIT) => {}
    }
}

/// Why a request ended before the engine said it was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EarlyEnding {
    /// The client went away (its stream was dropped).
    ClientGone,
    /// The client stopped reading ([`CLIENT_STALL_LIMIT`]).
    ClientStalled,
    /// The request reached its deadline ([`MAX_REQUEST_DURATION`]).
    Deadline,
    /// The gateway, shutting down, ended it ([`RequestLimit`]).
    Shutdown,
    /// The engine failed partway.
    UpstreamError,
    /// The engine's channel closed without a `Done`.
    ChannelClosed,
}

impl EarlyEnding {
    /// The fixed label the stream-outcome counter uses.
    fn label(self) -> &'static str {
        match self {
            EarlyEnding::ClientGone => "client_disconnect",
            EarlyEnding::ClientStalled => "client_stalled",
            EarlyEnding::Deadline => "deadline",
            EarlyEnding::Shutdown => "shutdown",
            EarlyEnding::UpstreamError => "upstream_error",
            EarlyEnding::ChannelClosed => "channel_closed",
        }
    }
}

/// How a forwarded stream ended.
enum StreamEnding {
    /// The engine finished.
    Done(crate::backend::BackendMeta, Instant),
    /// It ended early; the engine has been released.
    Early(EarlyEnding),
}

/// Forward the engine's stream to the client until it ends, and say how it
/// ended, with the last usage the engine reported (its running count, or its
/// final one).
///
/// The client going away, the client no longer reading
/// ([`CLIENT_STALL_LIMIT`]) and the deadline are watched while the engine is
/// still working (a long prefill sends nothing) and while a chunk waits for
/// room in the client's stream, and on any of them, or on any
/// early ending, the upstream receiver is dropped before this returns, which
/// ends the engine's work at once (the relay closes its connection, and the
/// node cancels the request in its scheduler). The engine's running count
/// rides on every delta chunk, and alone on a chunk with an empty delta for a
/// step that gave out no text ([`carries_only_a_count`], kept and not
/// forwarded); it is kept before the client is offered the chunk, so what was
/// generated is counted whether or not it was delivered; only the final usage
/// chunk (no choices) reaches the client, as the stream always carried it. Every chunk names the model as `echo`, the client's
/// reference resolved. Chunks that wait together for the client's frames are
/// merged (`padding::EventSender::send_chunk`).
async fn forward_stream(
    mut upstream_rx: mpsc::Receiver<Result<BackendStreamEvent, ServerError>>,
    tx: &padding::EventSender,
    limit: &RequestLimit,
    echo: &str,
    timing: &mut StreamTiming,
) -> (StreamEnding, Option<Usage>) {
    let mut final_usage: Option<Usage> = None;
    loop {
        let next = tokio::select! {
            biased;
            () = tx.closed() => Err(EarlyEnding::ClientGone),
            ended = limit.reached() => Err(ended),
            () = tx.stalled(CLIENT_STALL_LIMIT) => Err(EarlyEnding::ClientStalled),
            event = upstream_rx.recv() => Ok(event),
        };
        let event = match next {
            Ok(Some(event)) => event,
            Ok(None) => return (StreamEnding::Early(EarlyEnding::ChannelClosed), final_usage),
            Err(early) => {
                read_queued_counts(&mut upstream_rx, &mut final_usage);
                return (StreamEnding::Early(early), final_usage);
            }
        };
        match event {
            Ok(BackendStreamEvent::Chunk(mut chunk, at)) => {
                echo.clone_into(&mut chunk.model);
                if carries_output(&chunk) {
                    timing.on_chunk(at);
                }
                if chunk.usage.is_some() {
                    final_usage.clone_from(&chunk.usage);
                    if carries_only_a_count(&chunk) {
                        continue;
                    }
                    if !chunk.choices.is_empty() {
                        chunk.usage = None;
                    }
                }
                let sent = tokio::select! {
                    biased;
                    sent = tx.send_chunk(chunk) => sent.map_err(|_| EarlyEnding::ClientGone),
                    // A client reading too slowly to take the stream holds
                    // the request past its deadline no more than an engine
                    // does, and one that has stopped reading holds it no
                    // longer than the stall limit.
                    ended = limit.reached() => Err(ended),
                    () = tx.stalled(CLIENT_STALL_LIMIT) => Err(EarlyEnding::ClientStalled),
                };
                if let Err(early) = sent {
                    read_queued_counts(&mut upstream_rx, &mut final_usage);
                    return (StreamEnding::Early(early), final_usage);
                }
            }
            Ok(BackendStreamEvent::Done(meta, at)) => {
                // Prefer usage from the chunks, then from meta.
                if final_usage.is_none() {
                    final_usage.clone_from(&meta.usage);
                }
                return (StreamEnding::Done(meta, at), final_usage);
            }
            // The relay counted the failure by its reason
            // (`engine.stream.failures`).
            Err(_) => return (StreamEnding::Early(EarlyEnding::UpstreamError), final_usage),
        }
    }
}

/// For a stream its client or its deadline ended: keep the latest running
/// count among the chunks the relay had already handed over, queued toward
/// [`forward_stream`] and not yet taken. Each carries a count the engine
/// reported to the gateway, so the early charge covers them like the ones
/// taken. The receiver is closed first, which ends the relay at once (its
/// `closed()` resolves, as on a drop) and queues nothing more while this
/// reads; the one chunk a relay may hold in a send that the close refuses is
/// not counted, like the steps after it.
fn read_queued_counts(
    upstream_rx: &mut mpsc::Receiver<Result<BackendStreamEvent, ServerError>>,
    final_usage: &mut Option<Usage>,
) {
    upstream_rx.close();
    while let Ok(event) = upstream_rx.try_recv() {
        if let Ok(BackendStreamEvent::Chunk(chunk, _)) = event
            && chunk.usage.is_some()
        {
            final_usage.clone_from(&chunk.usage);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    impl RequestLimit {
        /// A limit at `deadline` alone, on a live set of its own.
        pub(crate) fn at(deadline: tokio::time::Instant) -> Self {
            Self {
                deadline,
                live: Default::default(),
            }
        }
    }

    /// Parse a chunk from the exact JSON shape the upstream sends.
    fn chunk(json: serde_json::Value) -> ChatCompletionChunk {
        serde_json::from_value(json).expect("valid chunk")
    }

    #[test]
    fn carries_output_ignores_non_token_chunks() {
        // Role preamble with an empty content string.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        }))));
        // Bare finish-reason chunk.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }))));
        // Forced usage-only final chunk (empty choices).
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }))));
    }

    #[test]
    fn carries_output_accepts_content_reasoning_and_tool_calls() {
        for delta in [
            serde_json::json!({"content": "Hi"}),
            serde_json::json!({"reasoning_content": "hmm"}),
            serde_json::json!({"reasoning": "hmm"}),
            serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
        ] {
            assert!(
                carries_output(&chunk(serde_json::json!({
                    "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                }))),
                "delta should count as output: {delta}"
            );
        }
    }

    /// Drive `StreamTiming` with synthetic socket-read stamps and check the
    /// pure `observations` math — the instruments themselves record to the
    /// global (no-op in tests) meter and aren't asserted here.
    #[test]
    fn stream_observations_scale_to_the_observed_window() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);

        // Per-token streaming, one stamp per chunk: window spans 2 of 3
        // chunks → rate = 3 tokens * 2/3 over 20 ms = 100 tok/s; max gap
        // is the larger interval.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(108));
        timing.on_chunk(at(120));
        let (gap, rate) = timing.observations(Some(3));
        assert_eq!(gap, Some(0.012));
        assert_eq!(rate, Some(100.0));

        // A coalesced burst: 4 chunks share one read, 1 more arrives 30 ms
        // later. The window covers generating 1 of 5 chunks, so the rate is
        // 500 * 1/5 / 0.030 — not 500 * 4/5 / 0.030.
        let mut timing = StreamTiming::new("m".into(), t0);
        for _ in 0..4 {
            timing.on_chunk(at(100));
        }
        timing.on_chunk(at(130));
        let (gap, rate) = timing.observations(Some(500));
        assert_eq!(gap, Some(0.030));
        assert!((rate.unwrap() - 500.0 / 5.0 / 0.030).abs() < 1e-9);
    }

    /// Streams that yield no usable inter-chunk timing must yield no
    /// observation at all — recording would fabricate a perfectly smooth
    /// zero gap and an unbounded rate.
    #[test]
    fn stream_observations_skip_unobservable_windows() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);

        // Everything in one coalesced read: one shared stamp.
        let mut timing = StreamTiming::new("m".into(), t0);
        for _ in 0..3 {
            timing.on_chunk(at(100));
        }
        assert_eq!(timing.observations(Some(50)), (None, None));

        // A single chunk.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        assert_eq!(timing.observations(Some(50)), (None, None));

        // No chunks at all.
        let timing = StreamTiming::new("m".into(), t0);
        assert_eq!(timing.observations(Some(50)), (None, None));

        // Real timing but zero (or absent) reported tokens: the gap stands,
        // the rate does not — 0 tok/s would read as a stall.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(110));
        assert_eq!(timing.observations(Some(0)), (Some(0.010), None));
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(110));
        assert_eq!(timing.observations(None), (Some(0.010), None));
    }

    /// The forwarding loop, driven directly: a channel standing in for the
    /// engine's relay, and a padded stream standing in for the client.
    mod forwarding {
        use super::*;
        use crate::backend::BackendMeta;

        const CADENCE: Cadence = Cadence {
            frames: eidola_common::stream_shape::Cadence::new(256, Duration::from_millis(5)),
            max_backlog_bytes: 1 << 20,
        };

        fn delta(text: &str, running: Option<(u32, u32)>) -> BackendStreamEvent {
            let mut chunk = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}],
            });
            if let Some((p, c)) = running {
                chunk["usage"] = serde_json::json!({
                    "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
                });
            }
            BackendStreamEvent::Chunk(serde_json::from_value(chunk).unwrap(), Instant::now())
        }

        fn timing() -> StreamTiming {
            StreamTiming::new("m".to_string(), Instant::now())
        }

        /// **The client leaving releases the engine at once and keeps the
        /// count**: the loop returns on the disconnect, even with the engine
        /// sending nothing, having dropped its receiver (which is what makes
        /// the relay close the engine's connection), and with the engine's
        /// last running count, which the early charge is computed from.
        #[tokio::test]
        async fn a_client_that_leaves_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            up_tx.send(Ok(delta("b", Some((30, 9))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let forward = forward_stream(up_rx, &tx, &limit, "m", &mut timing);
            tokio::pin!(forward);
            // Both chunks are taken, then the engine goes quiet (a prefill, a
            // slow step) and the client leaves.
            let early = tokio::select! {
                ended = &mut forward => Some(ended),
                () = tokio::time::sleep(Duration::from_millis(100)) => None,
            };
            assert!(early.is_none(), "nothing ended yet");
            drop(padded);
            let (ending, usage) = tokio::time::timeout(Duration::from_secs(5), forward)
                .await
                .expect("the disconnect is noticed without waiting for the engine");
            assert!(matches!(
                ending,
                StreamEnding::Early(EarlyEnding::ClientGone)
            ));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(9));
            assert!(up_tx.is_closed(), "the engine's receiver was dropped");
        }

        /// **A client that stops reading releases the engine within the
        /// stall limit and keeps the count**: nothing takes the stream's
        /// frames, so the loop ends as `ClientStalled` once the limit has
        /// passed, not at the deadline, with the engine's receiver dropped and
        /// its last running count kept for the early charge.
        #[tokio::test(start_paused = true)]
        async fn a_client_that_stops_reading_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            // Held, never read.
            let (tx, _padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            up_tx.send(Ok(delta("b", Some((30, 7))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + MAX_REQUEST_DURATION;
            let started = tokio::time::Instant::now();
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(matches!(
                ending,
                StreamEnding::Early(EarlyEnding::ClientStalled)
            ));
            let waited = started.elapsed();
            assert!(
                waited >= CLIENT_STALL_LIMIT
                    && waited < CLIENT_STALL_LIMIT + Duration::from_secs(1),
                "{waited:?}"
            );
            assert_eq!(usage.map(|u| u.completion_tokens), Some(7));
            assert!(up_tx.is_closed(), "the engine's receiver was dropped");
        }

        /// **A slow reader is not a stalled one, nor a quiet engine**: a
        /// client taking the stream's frames at their rate keeps the stream
        /// going while the engine sends nothing for longer than the stall
        /// limit (a long prefill: the frames are padding), and then while
        /// the engine outruns it, each send waiting for room; the stream ends
        /// as the engine's answer does.
        #[tokio::test(start_paused = true)]
        async fn a_slow_reader_is_not_taken_for_a_stalled_one() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            let reader = tokio::spawn(padded.map(|f| f.unwrap().len()).fold(0, async |n, l| n + l));
            // Eight times what the stream holds waiting, so the sends wait
            // on the reader for most of the run.
            let text = "x".repeat(4096);
            let chunks = 8 * CADENCE.max_backlog_bytes / text.len();
            let engine = tokio::spawn(async move {
                tokio::time::sleep(2 * CLIENT_STALL_LIMIT).await;
                for i in 0..chunks {
                    let c = u32::try_from(i).unwrap();
                    up_tx.send(Ok(delta(&text, Some((30, c))))).await.unwrap();
                }
                let meta = BackendMeta {
                    provider: "eidola".to_string(),
                    chat_id: Some("c".to_string()),
                    backend_model: "m".to_string(),
                    tee_type: None,
                    usage: None,
                };
                let _ = up_tx
                    .send(Ok(BackendStreamEvent::Done(meta, Instant::now())))
                    .await;
            });
            let deadline = tokio::time::Instant::now() + MAX_REQUEST_DURATION;
            let started = tokio::time::Instant::now();
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, _) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(
                matches!(ending, StreamEnding::Done(..)),
                "not cut as stalled"
            );
            assert!(
                started.elapsed() > 4 * CLIENT_STALL_LIMIT,
                "the reader set the pace: {:?}",
                started.elapsed()
            );
            engine.await.unwrap();
            drop(tx);
            assert!(reader.await.unwrap() > 8 * CADENCE.max_backlog_bytes);
        }

        /// **An early ending reads the counts already handed over**: chunks
        /// the relay has queued toward the loop when the client leaves or
        /// the deadline passes carry later counts than the last one taken,
        /// and the early charge is computed from the latest of them, the
        /// engine's receiver closed all the same. On paused time, so the
        /// 100 ms the first chunk is given and the 300 ms deadline keep their
        /// order however the test's thread is scheduled.
        #[tokio::test(start_paused = true)]
        async fn an_early_ending_reads_the_counts_already_queued() {
            for client_leaves in [true, false] {
                let (up_tx, up_rx) = mpsc::channel(8);
                let (tx, padded) = padding::channel(CADENCE);
                up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
                let deadline = tokio::time::Instant::now() + Duration::from_millis(300);
                let mut timing = timing();
                let limit = RequestLimit::at(deadline);
                let forward = forward_stream(up_rx, &tx, &limit, "m", &mut timing);
                tokio::pin!(forward);
                // The first chunk is taken and forwarded.
                let early = tokio::select! {
                    ended = &mut forward => Some(ended),
                    () = tokio::time::sleep(Duration::from_millis(100)) => None,
                };
                assert!(early.is_none(), "nothing ended yet");
                // Three more reach the queue as the stream ends early, before
                // the loop runs again.
                for count in [5, 7, 9] {
                    up_tx.send(Ok(delta("b", Some((30, count))))).await.unwrap();
                }
                let _padded = if client_leaves {
                    drop(padded);
                    None
                } else {
                    tokio::time::sleep_until(deadline).await;
                    Some(padded)
                };
                let (ending, usage) = tokio::time::timeout(Duration::from_secs(5), forward)
                    .await
                    .expect("the early ending is noticed");
                let expected = if client_leaves {
                    EarlyEnding::ClientGone
                } else {
                    EarlyEnding::Deadline
                };
                assert!(
                    matches!(ending, StreamEnding::Early(e) if e == expected),
                    "{expected:?}"
                );
                assert_eq!(
                    usage.map(|u| u.completion_tokens),
                    Some(9),
                    "{expected:?}: the latest count that reached the gateway"
                );
                assert!(
                    up_tx.is_closed(),
                    "{expected:?}: the engine's receiver closed"
                );
            }
        }

        /// The deadline ends the loop the same way, engine quiet or not.
        #[tokio::test]
        async fn the_deadline_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, _padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 4))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = tokio::time::timeout(
                Duration::from_secs(5),
                forward_stream(up_rx, &tx, &limit, "m", &mut timing),
            )
            .await
            .expect("the deadline ends it");
            assert!(matches!(ending, StreamEnding::Early(EarlyEnding::Deadline)));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(4));
            assert!(up_tx.is_closed());
        }

        /// **An early ending carries its refund and no `[DONE]`**, so a
        /// client reads it as the interrupted answer it is; a finished one
        /// ends with `[DONE]` as always.
        #[tokio::test]
        async fn an_early_ending_sends_its_refund_and_no_done() {
            use futures_util::StreamExt;
            for finished in [false, true] {
                let (tx, padded) = padding::channel(CADENCE);
                let auth = AuthContext {
                    method: AuthMethod::AnonymousCredential,
                };
                let refund = RefundInfo {
                    refund: "r".to_string(),
                    issuer_key_id: "k".to_string(),
                };
                send_metadata_event(
                    &tx,
                    vec![refund],
                    build_privacy_metadata(&auth, true, "p"),
                    build_verification_metadata(None),
                    String::new(),
                    finished,
                    tokio::time::Instant::now() + Duration::from_secs(5),
                )
                .await;
                drop(tx);
                let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.contains("\"refunds\""), "{text}");
                assert_eq!(text.contains("[DONE]"), finished, "{text}");
            }
        }

        /// **The terminal metadata write is abandoned once its client has
        /// stopped reading**, not at the request's deadline: with the stream
        /// full and nothing taking its frames, the write gives up within the
        /// stall limit though its own bound is the deadline thirty minutes on,
        /// so a client that stops reading after the engine has finished holds
        /// the task no longer than one that stops while it is answering.
        #[tokio::test(start_paused = true)]
        async fn a_metadata_write_to_a_client_that_stopped_reading_is_abandoned() {
            // Held, never read.
            let (tx, _padded) = padding::channel(CADENCE);
            // The stream full: the metadata event must wait for room.
            tx.send(StreamEvent::Json("x".repeat(CADENCE.max_backlog_bytes)))
                .await
                .unwrap();
            let auth = AuthContext {
                method: AuthMethod::AnonymousCredential,
            };
            let refund = RefundInfo {
                refund: "r".to_string(),
                issuer_key_id: "k".to_string(),
            };
            let started = tokio::time::Instant::now();
            send_metadata_event(
                &tx,
                vec![refund],
                build_privacy_metadata(&auth, true, "p"),
                build_verification_metadata(None),
                String::new(),
                true,
                started + MAX_REQUEST_DURATION + DEADLINE_DELIVERY_GRACE,
            )
            .await;
            let waited = started.elapsed();
            assert!(
                waited >= CLIENT_STALL_LIMIT
                    && waited < CLIENT_STALL_LIMIT + Duration::from_secs(1),
                "{waited:?}"
            );
        }

        /// A chunk carrying the running count alone (a step that generated
        /// tokens and gave out no text) is kept for billing and never reaches
        /// the client: a stream cut after it is charged by its count, and the
        /// client's bytes are those of the stream without it.
        #[tokio::test]
        async fn a_count_alone_is_kept_and_never_forwarded() {
            use futures_util::StreamExt;
            let count_alone = |p: u32, c: u32| {
                let chunk = serde_json::json!({
                    "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
                    "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
                });
                BackendStreamEvent::Chunk(serde_json::from_value(chunk).unwrap(), Instant::now())
            };
            let run = async |with_counts: bool| {
                let (up_tx, up_rx) = mpsc::channel(8);
                let (tx, padded) = padding::channel(CADENCE);
                up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
                if with_counts {
                    up_tx.send(Ok(count_alone(30, 40))).await.unwrap();
                    up_tx.send(Ok(count_alone(30, 80))).await.unwrap();
                }
                // The engine's connection breaks while a tool call is read.
                drop(up_tx);
                let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
                let mut timing = timing();
                let limit = RequestLimit::at(deadline);
                let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
                assert!(matches!(
                    ending,
                    StreamEnding::Early(EarlyEnding::ChannelClosed)
                ));
                drop(tx);
                let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
                // The events, without the padding between them (the number
                // of padding frames follows the clock).
                let events: Vec<String> = String::from_utf8(bytes)
                    .unwrap()
                    .lines()
                    .filter(|line| line.starts_with("data:"))
                    .map(|line| line.trim_end().to_string())
                    .collect();
                (usage.map(|u| u.completion_tokens), events)
            };
            let (count, events) = run(true).await;
            assert_eq!(count, Some(80), "the cut is charged by the last count");
            let (plain_count, plain_events) = run(false).await;
            assert_eq!(plain_count, Some(3));
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(events, plain_events, "the client's events are unchanged");
        }

        /// A completed stream forwards no running count to the client: only
        /// the final usage chunk (no choices) carries usage, as it always did.
        #[tokio::test]
        async fn the_running_count_never_reaches_the_client() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            let final_usage = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
            });
            up_tx
                .send(Ok(BackendStreamEvent::Chunk(
                    serde_json::from_value(final_usage).unwrap(),
                    Instant::now(),
                )))
                .await
                .unwrap();
            let meta = BackendMeta {
                provider: "eidola".to_string(),
                chat_id: Some("c".to_string()),
                backend_model: "m".to_string(),
                tee_type: None,
                usage: None,
            };
            up_tx
                .send(Ok(BackendStreamEvent::Done(meta, Instant::now())))
                .await
                .unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(matches!(ending, StreamEnding::Done(..)));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(5));
            drop(tx);
            let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
            let text = String::from_utf8(bytes).unwrap();
            assert_eq!(text.matches("\"usage\"").count(), 1, "{text}");
            assert!(text.contains("\"completion_tokens\":5"));
            assert!(!text.contains("\"completion_tokens\":3"));
        }

        /// The final usage chunk reaches the client with the engine's
        /// reasoning breakdown, as the engine reported it.
        #[tokio::test]
        async fn the_final_usage_carries_the_reasoning_breakdown() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            let final_usage = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35,
                    "completion_tokens_details": {"reasoning_tokens": 4}},
            });
            up_tx
                .send(Ok(BackendStreamEvent::Chunk(
                    serde_json::from_value(final_usage).unwrap(),
                    Instant::now(),
                )))
                .await
                .unwrap();
            drop(up_tx);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (_, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert_eq!(
                usage.and_then(|u| u.completion_tokens_details),
                Some(crate::types::CompletionTokensDetails {
                    reasoning_tokens: 4
                })
            );
            drop(tx);
            let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
            let text = String::from_utf8(bytes).unwrap();
            assert!(
                text.contains(r#""completion_tokens_details":{"reasoning_tokens":4}"#),
                "{text}"
            );
        }
    }
}
