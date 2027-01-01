//! One whole answer, for a caller that reads one, from any backend.
//!
//! The chores ([`crate::utility`]) and the proxy's non-streamed route each read
//! one JSON completion. Every backend but
//! Eidola's answers that as asked. The Eidola gateway serves chat only as a
//! stream — a stream is what hands the client what it paid for whatever ends
//! it — so for that backend the request asks for one and the answer is
//! assembled here from its chunks into the body a blocking backend writes:
//! the completion, plus the terminal metadata event's `privacy`,
//! `verification` and `refunds` members. The readers downstream parse and
//! settle that body exactly as they read a blocking one, so the in-band
//! refunds settle the spend through the same code either way.
//!
//! [`WholeAnswer::for_backend`] is the one choice, keyed on the backend kind:
//! it says whether the request streams ([`WholeAnswer::streams`]) and how the
//! answer is read ([`WholeAnswer::read_by`]).
//!
//! The stream is read by [`read_events`], the reader a turn's streaming round
//! reads with, under the envelope's ceiling (padding uncounted), and what is
//! taken out of it is held to the caller's ceiling on the answer
//! ([`AnswerHold`], which the streaming round keeps too). A stream that ends
//! without saying it finished — the gateway cut it short — is no whole
//! answer: it is an [`AnswerFailure`] carrying the refunds the stream
//! delivered, which is what a turn does with the same ending. The
//! exchange itself is recorded by the transport ([`crate::transport::record`]).

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::AppError;
use crate::peer_read::{self, BoundedBody};

/// How a backend gives a blocking caller one whole answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WholeAnswer {
    /// The backend answers a blocking request with the completion itself.
    Body,
    /// The backend answers chat only as a stream, which is assembled here.
    Assembled,
    /// An Eidola inference node reached directly: a stream, as the gateway's
    /// is, read **strictly** ([`Strictness::Node`]), silence bounded by its
    /// route's idle bound.
    Node(std::time::Duration),
    /// [`Self::Assembled`], with silence bounded ([`Strictness::Padded`]):
    /// the gateway writes a frame on every tick from the moment it answers,
    /// so a reader that must not wait on a stopped gateway for ever can hold
    /// it to an idle bound. Only the proxy reads one.
    #[cfg_attr(not(feature = "desktop"), allow(dead_code))]
    Padded(std::time::Duration),
}

/// How a stream's events are read ([`read_events`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Strictness {
    /// What every backend but a direct engine streams: an event that is not
    /// UTF-8 or not JSON is skipped, and a stream that said it finished (by
    /// `[DONE]` or a finish reason) is whole.
    Lenient,
    /// An inference node's framed stream (`eidola_common::stream_shape`),
    /// read as the gateway reads it: every block through the shared
    /// [`StreamReader`](eidola_common::stream_shape::StreamReader), and
    /// anything it cannot read, an `event: error`, a chunk that is not JSON,
    /// silence past the route's idle bound (`EngineLiveness::idle`), or an end
    /// before `[DONE]` is a failed stream, never a whole one.
    Node(std::time::Duration),
    /// [`Self::Lenient`], and silence past the bound is a failed read: a
    /// padded stream that has stopped.
    Padded(std::time::Duration),
}

/// A whole answer: its body as a blocking backend writes it.
pub(crate) struct Answer {
    /// The completion (or, for a non-2xx, the error document), read under the
    /// caller's ceiling.
    pub(crate) body: BoundedBody,
    /// The answer itself, where the request asked for items. Only the proxy
    /// passes it on as items.
    #[cfg_attr(not(feature = "desktop"), expect(dead_code))]
    pub(crate) items: Option<Box<crate::items_answer::ItemsAnswer>>,
}

/// An answer that did not arrive whole: a read that failed, a stream cut
/// short, or a stream that was not one. The exchange happened, so the
/// refunds it carried settle the spend.
pub(crate) struct AnswerFailure {
    pub(crate) error: AppError,
    /// The `refunds` the answer delivered before it ended, if any.
    pub(crate) refund: Option<Value>,
}

impl WholeAnswer {
    /// The request's `stream` member.
    pub(crate) fn streams(self) -> bool {
        self != WholeAnswer::Body
    }

    /// How its stream is read.
    pub(crate) fn strictness(self) -> Strictness {
        match self {
            WholeAnswer::Node(idle) => Strictness::Node(idle),
            WholeAnswer::Padded(idle) => Strictness::Padded(idle),
            WholeAnswer::Body | WholeAnswer::Assembled => Strictness::Lenient,
        }
    }

    /// Read `response` into one answer of at most `ceiling` bytes: a body's
    /// own length, or what is assembled out of a stream (its content,
    /// reasoning and tool calls), whose envelope has a ceiling of its own
    /// ([`peer_read::MAX_ASSEMBLED_STREAM_BYTES`]).
    ///
    /// A non-2xx is an error document on either transport and is read whole,
    /// as a blocking body: its refunds, when it carries them, are in it.
    #[cfg(test)]
    pub(crate) async fn read(
        self,
        response: crate::transport::Response,
        ceiling: usize,
        backend_id: &str,
    ) -> Result<Answer, Box<AnswerFailure>> {
        self.read_by(response, ceiling, backend_id, None).await
    }

    /// [`Self::read`] for an answer `items` reads, where the request asked for
    /// items: its body says what it said as a chat completion would.
    pub(crate) async fn read_by(
        self,
        response: crate::transport::Response,
        ceiling: usize,
        backend_id: &str,
        mut items: Option<crate::items_answer::Reader>,
    ) -> Result<Answer, Box<AnswerFailure>> {
        let status = response.status();
        // A padded backend writes a whole body at once, so its silence is
        // bounded as its stream's is.
        let silence = match self {
            WholeAnswer::Padded(idle) => Some(idle),
            _ => None,
        };
        if self == WholeAnswer::Body || !status.is_success() {
            return read_body(response, ceiling, silence).await;
        }
        if !crate::is_event_stream(response.headers()) {
            // Asked for a stream, answered something else: refused, after its
            // refunds are read, since the credential is spent either way.
            let answer = read_body(response, ceiling, silence).await?;
            let refund = (!answer.body.over_ceiling)
                .then(|| serde_json::from_slice::<Value>(&answer.body.bytes).ok())
                .flatten()
                .and_then(|body| crate::inline_refund(&body).cloned());
            let error = if answer.body.over_ceiling {
                peer_read::answer_past_ceiling(backend_id)
            } else {
                not_an_event_stream(backend_id, status.as_u16())
            };
            return Err(Box::new(AnswerFailure { error, refund }));
        }
        let mut assembler = Assembler::under(ceiling);
        let envelope = peer_read::MAX_ASSEMBLED_STREAM_BYTES.max(ceiling);
        let read =
            read_events(
                response,
                backend_id,
                envelope,
                self.strictness(),
                |event| match &mut items {
                    Some(items) => {
                        items.read(event);
                    }
                    None => assembler.push(event),
                },
            )
            .await;
        // An answer that could not be read failed there, whatever its stream
        // came to after.
        let unread = items.as_mut().and_then(crate::items_answer::Reader::failed);
        if let Some(error) = unread.or(read.read_error) {
            return Err(Box::new(AnswerFailure {
                error,
                refund: read.refund,
            }));
        }
        // Read to its end all the same: the stream's refunds are at its end.
        if assembler.hold.past_ceiling()
            || items
                .as_ref()
                .is_some_and(crate::items_answer::Reader::past_ceiling)
        {
            return Err(Box::new(AnswerFailure {
                error: peer_read::answer_past_ceiling(backend_id),
                refund: read.refund,
            }));
        }
        if let Some(items) = items {
            let answer = if read.finished {
                items.finish()
            } else {
                Err(stream_ended_unfinished())
            };
            return match answer {
                Ok(answer) => Ok(Answer {
                    body: BoundedBody {
                        bytes: items_body(&answer, read.refund).to_string().into_bytes(),
                        over_ceiling: false,
                    },
                    items: Some(Box::new(answer)),
                }),
                Err(error) => Err(Box::new(AnswerFailure {
                    error,
                    refund: read.refund,
                })),
            };
        }
        if !read.finished && !assembler.finished() {
            return Err(Box::new(AnswerFailure {
                error: stream_ended_unfinished(),
                refund: read.refund,
            }));
        }
        // Tool calls the stream named in a way that cannot be read are no
        // answer: refused here, with why, as the streaming turn refuses them.
        if let Some(error) = assembler.tool_call_failure() {
            return Err(Box::new(AnswerFailure {
                error,
                refund: read.refund,
            }));
        }
        let body = assembler.finish(read.refund);
        Ok(Answer {
            body: BoundedBody {
                bytes: body.to_string().into_bytes(),
                over_ceiling: false,
            },
            items: None,
        })
    }
}

/// What an answer of items said, as the chat completion a blocking caller
/// reads, carrying `refunds`.
fn items_body(answer: &crate::items_answer::ItemsAnswer, refunds: Option<Value>) -> Value {
    let reason = if answer.ending.truncated {
        "length"
    } else {
        "stop"
    };
    let mut body = serde_json::json!({
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": crate::turn_items::message_text(&answer.items),
                "reasoning_content": crate::turn_items::reasoning_text(&answer.items),
            },
            "finish_reason": reason,
        }],
    });
    if let Some(refunds) = refunds {
        body[eidola_common::spend_credentials::REFUNDS_MEMBER] = refunds;
    }
    body
}

/// The failure a padded stream that stopped sending becomes.
pub(crate) fn stream_went_silent(backend_id: &str) -> AppError {
    AppError::Network {
        message: format!("`{backend_id}` stopped sending its stream"),
    }
}

/// A body read whole, bounded as it arrives.
async fn read_body(
    response: crate::transport::Response,
    ceiling: usize,
    silence: Option<std::time::Duration>,
) -> Result<Answer, Box<AnswerFailure>> {
    match peer_read::read_bounded_within(response, ceiling, silence).await {
        Ok(body) => Ok(Answer { body, items: None }),
        Err(failure) => Err(Box::new(AnswerFailure {
            error: failure.error,
            refund: peer_read::refund_in(&failure.partial),
        })),
    }
}

/// The refusal of a `2xx` to a streaming request that is not server-sent
/// events.
pub(crate) fn not_an_event_stream(backend_id: &str, status: u16) -> AppError {
    AppError::Network {
        message: format!(
            "`{backend_id}` answered {status} to a streaming request with a body that is not \
             server-sent events"
        ),
    }
}

/// The failure of a stream that ended without saying it was over: no
/// `[DONE]`, and no `finish_reason` on any chunk.
pub(crate) fn stream_ended_unfinished() -> AppError {
    AppError::Network {
        message: "the model's response stream ended without finishing".to_string(),
    }
}

/// What reading a stream came to.
pub(crate) struct EventsRead {
    /// What stopped the read before the upstream's own end, if anything did.
    pub(crate) read_error: Option<AppError>,
    /// Whether `[DONE]` arrived.
    pub(crate) finished: bool,
    /// The last `refunds` the stream carried: the gateway's terminal metadata
    /// event, or an unterminated final event holding one.
    pub(crate) refund: Option<Value>,
}

/// How long a stream that has said `[DONE]` is given to end its body before
/// its connection is dropped unread ([`read_events`]).
const END_OF_STREAM_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// Read a server-sent event stream to its end, handing each event's JSON
/// data to `on_event` (`[DONE]` is [`EventsRead::finished`]).
///
/// **Two bounds, because a peer chooses every byte here.** What one event
/// may accumulate before it is refused ([`peer_read::MAX_SSE_EVENT_BYTES`], the frame
/// buffer's ceiling: a backend that never ends an event would otherwise grow
/// it until the process dies), and what the whole stream may deliver
/// (`ceiling`, on its envelope: every event that is not padding counts in
/// full, so this is the stream's bound and not the answer's — a caller holds
/// what it takes out of the events to its own ceiling, [`AnswerHold`]).
///
/// Bytes accumulate in a frame buffer split at every event boundary the
/// format allows ([`crate::find_event_boundary`]), each byte searched a
/// bounded number of times however the stream is chunked
/// ([`crate::EventScan`]); each event's data is
/// assembled once from all of its `data:` fields ([`crate::sse_event_data`])
/// and parsed once. An event that is not UTF-8 or not JSON is skipped.
pub(crate) async fn read_events(
    response: crate::transport::Response,
    backend_id: &str,
    ceiling: usize,
    strictness: Strictness,
    mut on_event: impl FnMut(&Value),
) -> EventsRead {
    use futures_util::StreamExt;

    let mut byte_stream = response.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut scan = crate::EventScan::default();
    // What the stream is made of so far: every event that is not padding
    // ([`crate::is_padding_event`]), counted in full.
    let mut payload = 0usize;
    let mut read_error: Option<AppError> = None;
    let mut finished = false;
    let mut refund: Option<Value> = None;
    let idle = match strictness {
        Strictness::Node(idle) | Strictness::Padded(idle) => Some(idle),
        Strictness::Lenient => None,
    };
    let strict = matches!(strictness, Strictness::Node(_));
    // Silence ends a read without cutting what had arrived: an event whose
    // JSON is whole, short only of its blank line, is still read for its
    // refund below.
    let mut went_silent = false;

    loop {
        // A node writes a frame on every tick whatever its engine is doing,
        // so a strict read that hears nothing for its idle bound is a node or
        // a path that stopped.
        let chunk = if let Some(idle) = idle {
            match crate::rt::timeout(idle, byte_stream.next()).await {
                Ok(chunk) => chunk,
                Err(_) => {
                    read_error = Some(if strict {
                        crate::direct_engine::refused(
                            backend_id,
                            crate::direct_engine::EngineRefusal::Unresponsive,
                        )
                    } else {
                        stream_went_silent(backend_id)
                    });
                    went_silent = true;
                    break;
                }
            }
        } else {
            byte_stream.next().await
        };
        let Some(chunk) = chunk else { break };
        let bytes = match chunk {
            Ok(bytes) => bytes,
            Err(e) => {
                read_error = Some(match strict {
                    // A node's request ran out its whole-exchange bound.
                    true if e.is_timeout() => crate::direct_engine::refused(
                        backend_id,
                        crate::direct_engine::EngineRefusal::Unresponsive,
                    ),
                    _ => AppError::Network {
                        message: format!("stream read failed: {e}"),
                    },
                });
                break;
            }
        };
        buf.extend_from_slice(&bytes);

        let mut oversized = false;
        let mut stopped = false;
        while let Some((pos, boundary_len)) = scan.next_boundary(&buf) {
            // The frame ceiling is asked of a complete event **before** it is
            // drained (`peer_read::event_past_ceiling`).
            if peer_read::event_past_ceiling(Some(pos), 0) {
                oversized = true;
                break;
            }
            let event_bytes = buf.drain(..pos).collect::<Vec<u8>>();
            // The boundary itself — 2, 3 or 4 bytes, whichever pair of line
            // terminators matched — goes to the Record with its event.
            let boundary = buf.drain(..boundary_len).collect::<Vec<u8>>();
            if !crate::is_padding_event(&event_bytes) {
                payload += event_bytes.len() + boundary.len();
            }
            // A node's block is read by the shared reader, which knows only
            // what a node writes: anything else ends the stream as a failure.
            if strict {
                match node_event(&event_bytes, &boundary, backend_id) {
                    Ok(None) => continue,
                    Ok(Some(NodeEvent::Done)) => {
                        finished = true;
                        continue;
                    }
                    Ok(Some(NodeEvent::Json(json))) => {
                        if payload > ceiling {
                            read_error = Some(past_stream_ceiling(ceiling));
                            stopped = true;
                            break;
                        }
                        on_event(&json);
                        continue;
                    }
                    Err(e) => {
                        read_error = Some(e);
                        stopped = true;
                        break;
                    }
                }
            }
            // **The ceiling bounds what the stream is made of, not padding**,
            // so it is asked of each event once it is classified, never of a
            // transport chunk: the Eidola server streams fixed-size frames on
            // a fixed tick, filled with comment events for as long as the
            // answer runs. The event that crosses the ceiling is not used.
            if payload > ceiling {
                read_error = Some(past_stream_ceiling(ceiling));
                stopped = true;
                break;
            }
            let Ok(event) = std::str::from_utf8(&event_bytes) else {
                continue;
            };
            let Some(payload) = crate::sse_event_data(event) else {
                continue;
            };
            let payload = payload.trim_start();
            if payload == "[DONE]" {
                finished = true;
                continue;
            }
            let Ok(json) = serde_json::from_str::<Value>(payload) else {
                continue; // comments and heartbeats
            };
            // Read before anything else of the event: the metadata event
            // carries no `choices` at all.
            if let Some(found) = crate::inline_refund(&json) {
                refund = Some(found.clone());
            }
            on_event(&json);
        }

        // **What is left over is an event still being accumulated**, and a
        // backend that never terminates one grows it without end: the other
        // half of the frame ceiling, beside the complete event refused above.
        if stopped {
            break;
        }
        if oversized || peer_read::event_past_ceiling(None, buf.len()) {
            read_error = Some(peer_read::oversized_event(backend_id));
            buf.clear();
            break;
        }
        if finished {
            break;
        }
    }
    // **A finished stream is read to the end of its body**, so its
    // connection goes back to its client's pool rather than being closed with
    // bytes unread: after `[DONE]` only the end of the body is due (the last
    // frame's padding, the chunked terminator). Bounded twice, because a peer
    // could keep sending — no more than one event's worth, and for no longer
    // than [`END_OF_STREAM_WAIT`]; past either the connection is dropped, as
    // every finished stream's was before.
    if finished && read_error.is_none() {
        let _ = crate::rt::timeout(END_OF_STREAM_WAIT, async {
            let mut tail = 0usize;
            while let Some(Ok(bytes)) = byte_stream.next().await {
                tail += bytes.len();
                buf.extend_from_slice(&bytes);
                if tail > peer_read::MAX_SSE_EVENT_BYTES {
                    break;
                }
            }
        })
        .await;
    }
    // A node's stream is whole only once it said `[DONE]`: a finish reason
    // on a chunk is the engine's, and the stream may still fail after it.
    if strict && read_error.is_none() && !finished {
        read_error = Some(stream_ended_unfinished());
    }

    // An unterminated final event is not an event the format delivers, so
    // nothing in it becomes part of the answer; a refund in it is still the
    // credential's successor, and wallet material settles wherever the server
    // put it.
    if (read_error.is_none() || went_silent)
        && !finished
        && let Ok(tail) = std::str::from_utf8(&buf)
        && let Some(payload) = crate::sse_event_data(tail)
        && let Ok(json) = serde_json::from_str::<Value>(payload.trim_start())
        && let Some(found) = crate::inline_refund(&json)
    {
        refund = Some(found.clone());
    }

    EventsRead {
        read_error,
        finished,
        refund,
    }
}

/// The refusal of a stream that delivered more than `ceiling` bytes.
fn past_stream_ceiling(ceiling: usize) -> AppError {
    AppError::Network {
        message: format!(
            "the model's response stream passed the {ceiling}-byte ceiling this app reads for one \
             answer's stream"
        ),
    }
}

/// One event of a node's stream.
pub(crate) enum NodeEvent {
    Json(Value),
    Done,
}

/// One block of a node's stream (`event`, then the blank line ending it),
/// read by the shared [`StreamReader`](eidola_common::stream_shape::StreamReader):
/// `None` for padding, the event otherwise, and an error for everything a
/// node does not write — a block not ended by `\n\n`, one that is not UTF-8,
/// an unknown event type, a data event that is not JSON — and for its
/// `event: error`, which is the engine's failure.
pub(crate) fn node_event(
    event: &[u8],
    boundary: &[u8],
    backend_id: &str,
) -> Result<Option<NodeEvent>, AppError> {
    use eidola_common::stream_shape::{StreamEvent, StreamReader};
    let unreadable = |what: &str| AppError::Network {
        message: format!("the engine's stream {what}"),
    };
    if boundary != b"\n\n" {
        // Blank lines after `[DONE]` are the last frame's padding.
        if event.iter().all(|b| *b == b'\n' || *b == b'\r') {
            return Ok(None);
        }
        return Err(unreadable("ended an event other than a node does"));
    }
    let mut reader = StreamReader::new();
    reader.push(event);
    reader.push(boundary);
    match reader.next_event() {
        Ok(None) => Ok(None),
        Ok(Some(StreamEvent::Done)) => Ok(Some(NodeEvent::Done)),
        Ok(Some(StreamEvent::Json(data))) => serde_json::from_str(&data)
            .map(|json| Some(NodeEvent::Json(json)))
            .map_err(|_| unreadable("carried a chunk that is not JSON")),
        Ok(Some(StreamEvent::Error(data))) => Err(crate::direct_engine::refused(
            backend_id,
            crate::direct_engine::EngineRefusal::Failed {
                error_type: crate::direct_engine::stream_error_type(&data),
            },
        )),
        Err(eidola_common::stream_shape::Unreadable::NotUtf8) => Err(unreadable("was not UTF-8")),
        Err(eidola_common::stream_shape::Unreadable::UnknownEvent) => {
            Err(unreadable("carried an event type a node does not send"))
        }
    }
}

/// The `object` of the gateway's terminal metadata event.
pub(crate) const METADATA_OBJECT: &str = "eidola.chat.completion.metadata";

/// One choice as its deltas arrive.
#[derive(Default)]
struct ChoiceParts {
    content: String,
    reasoning_content: Option<String>,
    reasoning: Option<String>,
    /// The tool calls, assembled by the streaming turn's rule
    /// ([`crate::ToolCallAssembler`]).
    tool_calls: crate::ToolCallAssembler,
    /// A `tool_calls` delta that is present, not null and not an array: kept
    /// as it came, so the blocking reader refuses it as it refuses such a
    /// body.
    unusable_tool_calls: Option<Value>,
    finish_reason: Option<Value>,
    continuable: Option<bool>,
}

/// A completion being assembled from a stream's chunks.
///
/// Each choice's deltas joined in order (`content`, `reasoning_content`,
/// `reasoning`, and each tool call by its `index`), its finish reason and
/// `continuable` from the chunk that carries them, the last `usage` the
/// stream reported, and the answer named (`id`, `created`, `model`) by its
/// first chunk. The result is the completion a blocking answer is: `content`
/// null when nothing was given out, the reasoning fields only when something
/// was, `tool_calls` only when a call was made, each call without the
/// stream's `index` framing key. Held to the record of the gateway's blocking
/// answers by `tests::the_assembled_answer_is_the_blocking_answer`.
#[derive(Default)]
struct Assembler {
    id: Option<Value>,
    created: Option<Value>,
    model: Option<Value>,
    choices: BTreeMap<u64, ChoiceParts>,
    usage: Option<Value>,
    privacy: Option<Value>,
    verification: Option<Value>,
    /// What the deltas taken in add up to, against the answer's ceiling.
    hold: AnswerHold,
}

/// What an answer read out of a stream has taken in, against its ceiling.
///
/// **The ceiling is on the answer, not on the stream it arrives in**: every
/// delta comes in an event many times its size (the completion's id, model
/// and framing around a few bytes of text), so the stream is bounded by its
/// own ceiling ([`peer_read::MAX_ASSEMBLED_STREAM_BYTES`], asked by
/// [`read_events`]) and this counts each delta as it came. Once the deltas
/// pass the ceiling nothing more is taken in, and what was is not an answer;
/// the stream is still read to its end, where its refunds are. The blocking
/// read's [`Assembler`] and the streaming turn round both hold to it.
pub(crate) struct AnswerHold {
    ceiling: usize,
    held: usize,
    past_ceiling: bool,
}

impl AnswerHold {
    /// A hold of at most `ceiling` bytes of deltas.
    pub(crate) fn under(ceiling: usize) -> Self {
        AnswerHold {
            ceiling,
            held: 0,
            past_ceiling: false,
        }
    }

    /// Count one delta; false once the deltas pass the ceiling, and from then
    /// on.
    pub(crate) fn take(&mut self, delta: &impl serde::Serialize) -> bool {
        if self.past_ceiling {
            return false;
        }
        let text = serde_json::to_string(delta).expect("a delta serializes");
        self.held = self.held.saturating_add(text.len());
        self.past_ceiling = self.held > self.ceiling;
        !self.past_ceiling
    }

    /// Whether a delta passed the ceiling.
    pub(crate) fn past_ceiling(&self) -> bool {
        self.past_ceiling
    }
}

impl Default for AnswerHold {
    /// A hold without a limit.
    fn default() -> Self {
        AnswerHold::under(usize::MAX)
    }
}

impl Assembler {
    /// An assembler that takes in at most `ceiling` bytes of deltas.
    fn under(ceiling: usize) -> Self {
        Assembler {
            hold: AnswerHold::under(ceiling),
            ..Assembler::default()
        }
    }

    fn push(&mut self, event: &Value) {
        if event.get("object").and_then(Value::as_str) == Some(METADATA_OBJECT) {
            self.privacy = event.get("privacy").cloned();
            self.verification = event.get("verification").cloned();
            return;
        }
        if self.hold.past_ceiling() {
            return;
        }
        if self.id.is_none() {
            self.id = Some(event.get("id").cloned().unwrap_or_else(|| "".into()));
            self.created = event.get("created").cloned();
            self.model = event.get("model").cloned();
        }
        if let Some(usage) = event.get("usage").filter(|u| !u.is_null()) {
            self.usage = Some(usage.clone());
        }
        let Some(choices) = event.get("choices").and_then(Value::as_array) else {
            return;
        };
        for choice in choices {
            let index = choice.get("index").and_then(Value::as_u64).unwrap_or(0);
            if let Some(delta) = choice.get("delta").filter(|d| !d.is_null())
                && !self.hold.take(delta)
            {
                return;
            }
            let parts = self.choices.entry(index).or_default();
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    parts.content.push_str(text);
                }
                if let Some(text) = delta.get("reasoning_content").and_then(Value::as_str) {
                    parts
                        .reasoning_content
                        .get_or_insert_default()
                        .push_str(text);
                }
                if let Some(text) = delta.get("reasoning").and_then(Value::as_str) {
                    parts.reasoning.get_or_insert_default().push_str(text);
                }
                match delta.get("tool_calls") {
                    None | Some(Value::Null) => {}
                    Some(Value::Array(calls)) => {
                        parts.tool_calls.push(calls);
                    }
                    Some(other) => {
                        parts
                            .unusable_tool_calls
                            .get_or_insert_with(|| other.clone());
                    }
                }
            }
            if let Some(reason) = choice.get("finish_reason").filter(|r| !r.is_null()) {
                parts.finish_reason = Some(reason.clone());
            }
            if let Some(continuable) = choice.get("continuable").and_then(Value::as_bool) {
                parts.continuable = Some(continuable);
            }
        }
    }

    /// The first choice's tool-call assembly failure, if any
    /// ([`crate::ToolCallAssembler`]).
    fn tool_call_failure(&self) -> Option<AppError> {
        self.choices.values().find_map(|c| c.tool_calls.failure())
    }

    /// Whether any choice named a finish reason: a stream that said it was
    /// done in that place, if not with `[DONE]`.
    fn finished(&self) -> bool {
        self.choices.values().any(|c| c.finish_reason.is_some())
    }

    /// The completion, as a blocking body, carrying `refunds`.
    fn finish(self, refunds: Option<Value>) -> Value {
        let choices: Vec<Value> = self
            .choices
            .into_iter()
            .map(|(index, parts)| {
                let mut message = serde_json::Map::new();
                message.insert("role".into(), "assistant".into());
                message.insert(
                    "content".into(),
                    if parts.content.is_empty() {
                        Value::Null
                    } else {
                        Value::String(parts.content)
                    },
                );
                if let Some(text) = parts.reasoning_content.filter(|s| !s.is_empty()) {
                    message.insert("reasoning_content".into(), Value::String(text));
                }
                if let Some(text) = parts.reasoning.filter(|s| !s.is_empty()) {
                    message.insert("reasoning".into(), Value::String(text));
                }
                if let Some(unusable) = parts.unusable_tool_calls {
                    message.insert("tool_calls".into(), unusable);
                } else if !parts.tool_calls.is_empty() {
                    message.insert(
                        "tool_calls".into(),
                        Value::Array(parts.tool_calls.objects()),
                    );
                }
                let mut choice = serde_json::Map::new();
                choice.insert("index".into(), index.into());
                choice.insert("message".into(), Value::Object(message));
                choice.insert(
                    "finish_reason".into(),
                    parts.finish_reason.unwrap_or(Value::Null),
                );
                if let Some(continuable) = parts.continuable {
                    choice.insert("continuable".into(), continuable.into());
                }
                Value::Object(choice)
            })
            .collect();
        let mut body = serde_json::Map::new();
        body.insert("id".into(), self.id.unwrap_or_else(|| "".into()));
        body.insert("object".into(), "chat.completion".into());
        body.insert("created".into(), self.created.unwrap_or_else(|| 0.into()));
        body.insert("model".into(), self.model.unwrap_or_else(|| "".into()));
        body.insert("choices".into(), Value::Array(choices));
        if let Some(usage) = self.usage {
            body.insert("usage".into(), usage);
        }
        if let Some(privacy) = self.privacy {
            body.insert("privacy".into(), privacy);
        }
        if let Some(verification) = self.verification {
            body.insert("verification".into(), verification);
        }
        if let Some(refunds) = refunds {
            body.insert(
                eidola_common::spend_credentials::REFUNDS_MEMBER.into(),
                refunds,
            );
        }
        Value::Object(body)
    }
}

#[cfg(test)]
mod tests;
