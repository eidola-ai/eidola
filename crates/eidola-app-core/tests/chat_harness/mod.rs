//! In-process mock-upstream harness for driving `AppCore::chat` /
//! `chat_stream` (and the account / credential HTTP paths they depend on)
//! against a deterministic, no-network fixture.
//!
//! ## Why this exists
//!
//! `chat` / `chat_stream` need a live upstream: the attesting HTTP client,
//! OpenAI-compatible `/v1/models` + `/v1/chat/completions`, anonymous-credit
//! issuance (`/v1/keys`, then `/v1/account/credentials` at the account
//! service and `/v1/credentials/issue` at the gateway), and refund recovery
//! (`/v1/credentials/refund`). Two things made these paths untestable in
//! process: (1) the real client performs per-handshake SEV-SNP/TDX enclave
//! attestation over TLS, which no in-process mock can satisfy cheaply; and
//! (2) credentials must be *cryptographically spendable* — a stubbed body
//! won't decode into a `CreditToken` the client can spend.
//!
//! ## How it works
//!
//! * **Attestation bypass.** `AppCore::with_test_http_client` (a `#[doc(hidden)]`
//!   test seam on the production type) injects a plain-HTTP `reqwest::Client`,
//!   so `Inner::build_client` returns it instead of constructing the attesting
//!   client. Tests point `base_url` at this mock over `http://`; no TLS, no
//!   attestation, no shim-mock subprocess. (The alternative — running
//!   `tinfoil-shim-mock` as a TLS subprocess, as
//!   `tinfoil-verifier`'s `mock_attesting_client_e2e` does — is heavier and
//!   still cannot abort an SSE stream mid-event on demand.)
//!
//! * **Real issuance crypto.** The mock holds a freshly generated ACT issuer
//!   `PrivateKey` and reuses the *same* `anonymous-credit-tokens` primitives
//!   the production server (`crates/eidola-server-gateway/src/credentials.rs`) uses —
//!   `issue` for `/v1/credentials/issue`, `refund` for the inline chat refund
//!   and `/v1/credentials/refund`. The server's issuance handler is glued to
//!   postgres and can't be called as a library, so this reimplements only the
//!   crypto (key gen, request-context derivation, issue/refund), byte-for-byte
//!   matching `credentials.rs`. Credentials minted here decode and spend in the
//!   real client path.
//!
//! * **Two hosts.** The gateway and the account service listen apart: the
//!   gateway names the account service at `GET /v1/accounts`, each answers
//!   only its own paths, and each counts what reaches it that belongs to the
//!   other (an account's credentials at the gateway, a spend at the account
//!   service), so a test can say neither ever did.
//!
//! * **Raw HTTP/1.1 server.** A bare `tokio::net::TcpListener` (no axum) frames
//!   one request/response per connection so SSE streaming and mid-stream
//!   connection drops are fully under test control. The blocking/streaming chat
//!   behaviour is selected per test via [`ChatBehavior`].

#![allow(dead_code)]

pub mod engine;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anonymous_credits::OsRng;
use anonymous_credits::p384::{
    IssuanceRequest, Params, PrivateKey, Scalar, SpendProof, credit_to_scalar, scalar_to_credit,
};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_app_core::AppCore;
use eidola_common::issuer_calendar::{ISSUER_CALENDAR, IssuerCalendar};
use eidola_common::spend_credentials::{ACT_L, DOMAIN_SEPARATOR};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const ISSUER_NAME: &str = "eidola";
const ORIGIN_INFO: &str = "inference";

/// The model the mock advertises. Pricing is deliberately simple so the
/// client's integer charge math is easy to reason about: 1 credit per prompt
/// byte and 1 credit per completion-token of the 4096-cap hold.
pub const MODEL: &str = "gemma4-31b";

/// How [`ChatBehavior::StreamingMetadataThen`] ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamEnd {
    /// `[DONE]`, then a clean end of the body: the answer finished.
    Done,
    /// A clean end of the body and no `[DONE]`: the gateway cut it short.
    Eof,
    /// The connection dropped inside the chunked body: a transport failure
    /// after the refund arrived.
    Abort,
}

/// A chat body read as the gateway reads it: by its strict request type, then
/// held to the subset it refuses by before verifying any spend.
pub fn strict_gateway_read(body: &[u8]) -> Result<(), String> {
    use eidola_common::chat_request::{ChatCompletionRequest, check_subset};
    let shape =
        eidola_common::engine_protocol::check_request_json(body).map_err(|e| e.to_string())?;
    let request: ChatCompletionRequest = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    check_subset(&request, shape.values)
        .map(|_| ())
        .map_err(|r| format!("{}: {}", r.param, r.error))
}

/// The form [`ChatBehavior::ToolCallArguments`] gives a call's
/// `function.arguments`.
#[derive(Clone, Copy, Debug)]
pub enum ArgumentsForm {
    /// Round 1's arguments as a JSON object rather than a string encoding one.
    Object,
    /// No `arguments` member at all.
    Missing,
    /// `arguments: null`.
    Null,
    /// `arguments: ""`.
    Empty,
    /// A number: JSON that encodes no object.
    Number,
}

/// What [`ChatBehavior::ToolCallStreamed`] streams.
#[derive(Clone, Copy, Debug)]
pub enum StreamScript {
    /// One call whose id, type and name are restated on every chunk, its
    /// arguments string split across them.
    RestatedMetadata,
    /// One call whose arguments arrive as one JSON object.
    ObjectArguments,
    /// Two whole calls, one per chunk, neither naming an `index`.
    Unindexed,
    /// One call opened without an `index`, then two index-less entries in one
    /// array that cannot be told apart.
    AmbiguousIndices,
}

/// How the mock should respond to `POST /v1/chat/completions`. Selected per
/// test; each maps to a row in the `tests/bus.rs` exit-point table.
#[derive(Clone, Copy, Debug)]
pub enum ChatBehavior {
    /// 200 JSON completion with inline `refund` (blocking happy path).
    OkBlocking,
    /// 200 JSON completion **without** an inline refund (forces the body-refund
    /// fallback to go through `/v1/credentials/refund`).
    OkBlockingNoInlineRefund,
    /// A **complete** 200 JSON completion followed by enough trailing
    /// whitespace to cross the blocking read's ceiling.
    ///
    /// The padded-complete-object shape, not a truncation: most oversized JSON
    /// truncates into something that does not parse, so a mock that merely sent
    /// a huge body would be indistinguishable from the cured behaviour. Here
    /// the retained prefix parses perfectly, which is exactly why the ceiling
    /// has to be asked about rather than inferred from the parse. Asked by a
    /// spending request, which the gateway answers with a stream, it is a
    /// stream whose data passes the read ceiling.
    OkBlockingPaddedPastCeiling,
    /// A **non-2xx** whose body is a complete JSON error document followed by
    /// enough whitespace to cross the read ceiling — in whichever transport
    /// asked. The status is the only thing that differs from
    /// [`ChatBehavior::OkBlockingPaddedPastCeiling`], which is the point: a
    /// reader that lets an unsuccessful status excuse a body from parsing must
    /// not let it excuse a fragment from the ceiling.
    Non2xxPaddedPastCeiling(u16),
    /// A `200` whose body is valid JSON and not a completion: an error document
    /// answered with a success status, carrying a refund.
    ///
    /// Syntax is not shape. This parses perfectly and has no `choices`, so a
    /// reader that stops at `from_str` hands a downstream tool an apparent
    /// success carrying nothing it can read as an answer. The refund rides it
    /// because the credential is spent either way — a body too shapeless to
    /// answer with can still hold the only copy of the token — and it is minted
    /// whatever [`RefundMode`] says, for the same reason
    /// [`ChatBehavior::StreamingWithMetadataRefund`] does.
    OkBlockingNotACompletion,
    /// A `200` whose body is not JSON at all — a truncated answer, or an
    /// intermediary's HTML error page. What a client must never read as a
    /// successful completion.
    OkNonJsonBody,
    /// 200 SSE stream: content + reasoning deltas, usage, `[DONE]`.
    OkStreaming,
    /// [`ChatBehavior::OkStreaming`] with the reasoning delta carrying both
    /// spellings: `reasoning` holds the text, and `reasoning_content` holds
    /// this, the same text again or nothing.
    OkStreamingBothReasoningSpellings(&'static str),
    /// The same stream with **bare carriage returns** as line endings.
    ///
    /// Valid event-stream — the format takes `\r\n`, `\n` and `\r` — and the
    /// one a reader recognising only the first two never splits at all: every
    /// event piles into one frame until a ceiling or EOF. A backend choosing
    /// this is unusual, which is exactly why nothing else would notice.
    ///
    /// Its events are **multi-field** (`id:` ahead of `data:`) and name the
    /// model in the upstream's own spelling, so a consumer that separates
    /// events correctly and then parses their fields with `str::lines()` is
    /// caught too — see [`write_sse_stream_with_terminator`].
    OkStreamingBareCarriageReturns,
    /// The [`ChatBehavior::OkStreamingBareCarriageReturns`] answer delivered
    /// **one byte per HTTP chunk**, so every byte reaches the reader as its own
    /// transport read, and ending its events with **every pair of line
    /// terminators the format allows**, each split across reads by that.
    ///
    /// It opens with a comment event of `comment_bytes` bytes. A reader that
    /// searches its whole frame buffer for an event's end after every read
    /// spends time in the square of that event's length here; one that resumes
    /// where its last search stopped spends time in proportion to it.
    OkStreamingOneBytePerChunk { comment_bytes: usize },
    /// The **real server's** streaming shape: content, a usage chunk, then a
    /// terminal metadata event (`object == "eidola.chat.completion.metadata"`)
    /// carrying the refund, then `[DONE]`.
    ///
    /// The refund rides that event **whatever [`RefundMode`] says**, because
    /// that is what the server does: its persistence of the token is
    /// best-effort and its failure is exactly what makes the recovery endpoint
    /// unable to answer, while the in-band copy still goes out. Pairing this
    /// with `RefundMode::Fail` is therefore the honest model of the one case
    /// where the in-band token is the *only* copy.
    StreamingWithMetadataRefund,
    /// [`ChatBehavior::StreamingWithMetadataRefund`] that stops after its
    /// first delta until the test releases [`MockConfig::stream_hold`]: a
    /// completion that is running, for as long as a test needs one.
    StreamingHeld,
    /// The whole of [`ChatBehavior::StreamingWithMetadataRefund`], `[DONE]`
    /// included, and then **not the end of the body** until the test releases
    /// [`MockConfig::stream_hold`]: an answer that is whole while its
    /// connection stalls.
    StreamingDoneThenHeld,
    /// [`ChatBehavior::StreamingWithMetadataRefund`] up to its metadata event,
    /// whose JSON arrives whole **short of the blank line that ends it**, and
    /// then nothing until the test releases [`MockConfig::stream_hold`]: a
    /// refund already in hand when the stream stopped.
    StreamingRefundThenHeld,
    /// [`ChatBehavior::StreamingWithMetadataRefund`] with **every JSON payload
    /// split across several `data:` fields** — one per line of its
    /// pretty-printed form — and each chunk naming the model in the upstream's
    /// own spelling ([`STREAM_WIRE_MODEL`]).
    ///
    /// Valid event-stream: an event's data is its `data:` fields joined with
    /// `\n`, and pretty-printed JSON joined back that way is the same JSON. A
    /// reader that parses field by field sees fragments that are each not JSON
    /// and silently skips them — the deltas, the model rewrite, and the refund in
    /// the metadata event all go missing without anything failing.
    StreamingSplitDataFields,
    /// [`ChatBehavior::StreamingWithMetadataRefund`] framed the way the Eidola
    /// server frames every stream it answers: through its own
    /// `eidola_server_gateway::padding::Framer`, as writes of exactly
    /// `FRAME_BYTES`, each the events waiting plus padding (a comment event,
    /// trailing whitespace on a JSON line, or blank lines after `[DONE]`), an
    /// event larger than a frame carried across frames, and frames of nothing
    /// but padding between the content deltas.
    StreamingPadded,
    /// [`ChatBehavior::StreamingPadded`] with **more padding than the read
    /// ceiling** between its content deltas — what a slow answer looks like
    /// when the frames keep coming at the frame rate. Ten megabytes of padding,
    /// spelled here rather than imported: the mock must not learn this app's
    /// ceilings.
    StreamingPaddedPastReadCeiling,
    /// A padded stream whose **answer is just under the read ceiling** —
    /// eight megabytes less four kilobytes of events that carry data — and
    /// whose last frames (several of nothing but padding, then the tail)
    /// arrive coalesced into one transport chunk, as an intermediary that
    /// buffers may deliver them. A reader that counts a transport chunk
    /// before telling its padding from its data crosses the ceiling here;
    /// one that counts only data does not.
    StreamingPaddedNearReadCeiling,
    /// A plain success in **whichever transport asked** — SSE for a streaming
    /// request, JSON for a blocking one. One behaviour for a test that must
    /// exercise both twins against one upstream, which is otherwise impossible:
    /// `OkBlocking` answers a streamed ask with a body its parser reads as no
    /// content at all.
    OkEitherTransport,
    /// As `OkStreaming`, but the model mimics the per-message header
    /// scaffolding: its content starts with a header-shaped line. Exercises
    /// strip-on-receipt.
    OkStreamingWithHeader,
    /// As `OkStreamingWithHeader`, but the mimicked header is **split across
    /// deltas** (mid-handle, mid-separator, and across the blank line) — what a
    /// real token stream looks like, and what the incremental strip must cope
    /// with.
    OkStreamingWithSplitHeader,
    /// A response head naming `status` and `content_type`, a `Content-Length`
    /// the body never reaches, and then the connection dropped — an upstream
    /// that reset **after** its head and **before** any stream could open.
    ///
    /// The body read fails in the transport, which is the whole point: a reader
    /// that defaults a failed read to an empty body turns this into a clean
    /// answer of nothing under whatever status the head claimed.
    HeadThenCut {
        status: u16,
        content_type: &'static str,
    },
    /// 200 SSE stream that the server aborts mid-event (writes a partial event,
    /// then drops the TCP connection). Exercises the mid-SSE read failure arm.
    StreamingMidAbort,
    /// A `200 text/event-stream` that never terminates an event: it writes far
    /// more than the proxy's per-event ceiling with no blank line anywhere, so
    /// nothing can ever be drained out of the frame accumulator. The shape a
    /// buffer with no ceiling of its own dies on.
    StreamingUnterminatedFlood,
    /// 200 SSE stream that ends **cleanly** after real content but never says
    /// it is over: well-formed events, a proper end to the chunked body, and
    /// no `[DONE]` and no terminal `finish_reason` anywhere.
    ///
    /// Deliberately not [`ChatBehavior::StreamingMidAbort`], which dies inside
    /// a frame and so fails in the transport's own decoder. Nothing fails here
    /// — the bytes are valid to the last one — which is exactly why the turn
    /// used to persist as a completed answer: the only thing wrong with it is
    /// that the upstream never claimed it was finished.
    StreamingEndsWithoutDone,
    /// **The gateway cut the stream short** (its client left, its deadline,
    /// an engine failure): content deltas, no terminal `finish_reason`, then
    /// the metadata event carrying the refund the gateway settled on (at
    /// [`MockConfig::settled_charge`]), and no `[DONE]`. The answer did not
    /// finish; its refund is in band.
    StreamingCutShortWithRefund,
    /// **The Eidola server's stream, each way it can end after its metadata
    /// event**: a content delta (no finish reason), the usage chunk, the
    /// metadata event carrying the refund the gateway settled on
    /// ([`MockConfig::settled_charge`]) whatever [`RefundMode`] says, and then
    /// [`StreamEnd`]. One shape for every ending, so the endings differ in
    /// nothing else — the usage chunk included, which is what a reader that
    /// bookkeeps an interrupted answer as a whole one would anchor on.
    StreamingMetadataThen(StreamEnd),
    /// The first chat request answers ordinarily; every later one is
    /// [`ChatBehavior::StreamingEndsWithoutDone`]. Whichever transport asked.
    ///
    /// How a test gets a **real answer already in the transcript** and then a
    /// regeneration whose stream dies — the case where reading the cut text as
    /// a completion would supersede the answer it was meant to improve.
    OkThenStreamEndsWithoutDone,
    /// Non-2xx JSON error body (e.g. 500). Exercises the non-2xx arm of both
    /// `chat` and `chat_stream`.
    Non2xx(u16),
    /// A **refund-bearing** non-2xx, the shape the server answers with when a
    /// streaming request fails after the nullifier is recorded but before the
    /// SSE opens — request validation, `send_stream`, a spend-proof re-encode
    /// (`eidola-server-gateway/src/handlers.rs`: `error_response_with_refund`). The
    /// credential is spent and the only copy of its refund may be in this body,
    /// because the server's own persistence of the token is best-effort.
    Non2xxWithRefund(u16),
    /// [`ChatBehavior::Non2xxWithRefund`] whose body stops after its JSON
    /// document: the `Content-Length` promises the padding a gateway adds,
    /// and the connection closes before it arrives. The refund is whole in
    /// what did.
    Non2xxWithRefundCutShort(u16),
    /// A `200` SSE stream carrying **more bytes than the Record keeps**, so a
    /// truncated recording is what a reader must be told about rather than
    /// handed silently — in events each well under the frame ceiling, so the
    /// stream itself is one a reader accepts.
    OkStreamingOversized,
    /// A `200` SSE stream whose one content event is **larger than the frame
    /// ceiling and properly terminated**. Not
    /// [`ChatBehavior::StreamingUnterminatedFlood`]: the blank line that ends
    /// it arrives, so a reader that measures only what is left after draining
    /// complete events takes this one whole.
    StreamingOneOversizedEvent,
    /// A `200` SSE stream of **ordinary, well-framed events carrying more
    /// content than any completion** — each event small, then the metadata
    /// event with the round's refunds and `[DONE]`.
    ///
    /// Not [`ChatBehavior::StreamingUnterminatedFlood`]: every event here ends
    /// properly, so a frame-buffer ceiling never trips. What has to refuse it
    /// is the ceiling on the answer, because a turn assembles the deltas into
    /// an answer in memory. The total is spelled here rather than imported —
    /// the mock is the peer and must not learn this app's ceilings.
    StreamingPastReadCeiling,
    /// A `200` SSE stream whose **envelope passes the read ceiling while its
    /// answer stays small**: each event carries one byte of content inside a
    /// large member around it, as every real delta arrives inside an event
    /// many times its size, then the metadata event with the round's refunds
    /// and `[DONE]`.
    StreamingEnvelopePastReadCeiling,
    /// Accept the request, then drop the connection before sending any
    /// response bytes (network error after send).
    DropBeforeResponse,
    /// Accept the request and answer nothing at all, not even a head, until
    /// the test releases [`MockConfig::stream_hold`]: an upstream that has
    /// stopped. A client that gives up on it first is counted
    /// ([`StreamHold::abandoned`]).
    Silent,
    /// A head with this status and a JSON body's first byte, then nothing
    /// more until the test releases [`MockConfig::stream_hold`]: a body that
    /// stopped partway.
    BodyHeld(u16),
    /// Blocking: the first `n` chat requests answer with a tool call for
    /// [`TOOL_NAME`]; request `n + 1` answers normally. `n = 0` is an ordinary
    /// completion; a large `n` drives the loop into its round cap.
    ToolRoundsBlocking(u64),
    /// SSE twin of [`ChatBehavior::ToolRoundsBlocking`]. The tool call is split
    /// across four deltas (name in two pieces, arguments in two), so the
    /// client's incremental assembly is exercised rather than a single
    /// pre-assembled chunk.
    ToolRoundsStreaming(u64),
    /// The first chat request answers with one call for [`TOOL_NAME`] that
    /// comes with reasoning ([`NARRATION_REASONING`]) and narration
    /// ([`NARRATION`], under a mimicked header line); every later request
    /// answers normally. Written as a whole completion, so the gateway path
    /// streams it to either transport.
    NarratedToolRound,
    /// Blocking: a tool call with **no `id`** — structurally unusable, so the
    /// turn must fail honestly rather than panic or silently drop it.
    ToolCallMalformed,
    /// Blocking: the first request answers with a tool call whose
    /// `function.arguments` is not valid JSON; the second answers normally.
    /// The bad arguments are a *model* mistake, so the loop reports them back
    /// as a tool error and carries on.
    ToolCallBadArguments,
    /// Blocking: the first request answers with one call to [`TOOL_NAME`]
    /// whose `function.arguments` takes the given form; later requests answer
    /// normally.
    ToolCallArguments(ArgumentsForm),
    /// SSE: the first request streams one round of calls as the script says;
    /// later requests answer normally, in the transport they asked for.
    ToolCallStreamed(StreamScript),
    /// Blocking: `tool_calls` is present and non-null but **not an array** (an
    /// object here). Structurally unusable — there is no call to execute and
    /// none to persist — so it must fail the turn, not read as "no tools".
    ToolCallsNotAnArray,
    /// SSE: a `delta.tool_calls` that is present and non-null but not an array
    /// (a string here). The streaming twin of
    /// [`ChatBehavior::ToolCallsNotAnArray`].
    ToolCallsNotAnArrayStreaming,
    /// Blocking: an ordinary completion that spells `tool_calls` explicitly as
    /// `null`. Some providers always emit the key; `null` means "no tools" and
    /// must stay an ordinary success.
    ToolCallsNull,
    /// SSE twin of [`ChatBehavior::ToolRoundsStreaming`] whose deltas also
    /// carry **provider-specific** fields, at the tool-call level and inside
    /// `function`, one of them restated with a different value in a later
    /// chunk. Pins that streamed calls preserve provider fields (as blocking
    /// calls do) and that the merge rule is last-wins.
    ToolRoundsStreamingWithExtras(u64),
    /// Blocking: the model answers with a single call to the **decline** tool
    /// (`eidola_app_core::decline::DeclineTool`), carrying [`DECLINE_REASON`].
    /// The agent-side decline checkpoint should end the turn here — no
    /// inference, no post.
    DeclineBlocking,
    /// SSE twin of [`ChatBehavior::DeclineBlocking`] — the streaming path a
    /// driven `respond_stream_as` turn takes.
    DeclineStreaming,
    /// Blocking: reject any request whose body carries a `tools` field with
    /// llama.cpp's own 500 (`"tools param requires --jinja flag"`), and answer
    /// normally otherwise.
    ///
    /// This is a real, verified upstream shape, not an invented one: llama.cpp
    /// returns exactly that 500 without `--jinja`, and *with* `--jinja` returns
    /// a 500 template-render crash when the model's tool block uses Jinja
    /// filters it lacks. Either way the endpoint speaks chat completions
    /// perfectly well and rejects only the `tools` field — which is the case
    /// backend kind cannot predict.
    RejectTools,
    /// As [`ChatBehavior::RejectTools`], but only for the named **wire model**;
    /// every other model on the same host answers a `tools`-bearing request
    /// normally. One backend serves many models with many chat templates, which
    /// is why the client's tool-capability memo is keyed by the pair.
    RejectToolsForModel(&'static str),
    /// Reject a `tools`-bearing request the way **an Eidola server too old to
    /// know the field** does, and answer normally otherwise.
    ///
    /// This is the deployed shape, not an invented one. The server's request
    /// type is `deny_unknown_fields`, so an unknown member fails in the
    /// `LoggedJson` extractor, whose `Rejection` is axum's `JsonRejection`
    /// (`crates/eidola-server-gateway/src/handlers.rs`). Axum renders `JsonDataError`
    /// as `(422, String)` — **`text/plain`, not JSON** — and the handler body
    /// never runs, so no `refund` rides the response and the ACT nullifier is
    /// never recorded.
    ///
    /// The distinction from [`ChatBehavior::RejectTools`] is the whole point:
    /// llama.cpp answers a JSON-bodied 500, the old enclave answers a
    /// plain-text 422, and a client that decides "server error vs transport
    /// error" by whether the body parses handles only the first.
    RejectToolsUnparseable,
    /// Blocking: reject a request advertising the turn's **own** navigation
    /// tools (recognized by `list_branches`) with llama.cpp's 500, and answer
    /// every other request with a tool call for [`TOOL_NAME`], forever.
    ///
    /// A *content-dependent* rejection is a real llama.cpp shape: with
    /// `--jinja` it renders each advertised tool's schema and crashes on
    /// filters the model's template lacks, so which tools are advertised
    /// decides the outcome. It is also the only shape that reaches the turn
    /// loop's true worst case — the degrade probe *plus* a full run of nominal
    /// rounds — since the loop only continues if the toolless retry, which
    /// still carries the consumer's own tools, is accepted.
    RejectAutoToolsThenToolRounds,
    /// Blocking: the next chat request answers with **one round requesting
    /// every call currently in [`MockConfig::tool_script`]**, consuming the
    /// script; later requests answer normally.
    ///
    /// Exists for the task-21 navigation tools, whose arguments are post
    /// handles that only exist once the fixture space has been built — so the
    /// script is set at runtime rather than at mock construction.
    ToolScript,
    /// **The reasoning model that never starts answering**, in whichever
    /// transport asked: reasoning all the way to the completion ceiling, no
    /// content at all, `finish_reason: "length"`, and honest usage saying the
    /// whole budget went.
    ///
    /// One behaviour across both transports on purpose — the classification is
    /// a property of the turn, not of how its bytes arrived, and two behaviours
    /// could drift apart while both stayed green.
    ReasoningOnlyLength,
    /// A **partial** answer stopped at the ceiling: real content, then
    /// `finish_reason: "length"`. Whichever transport asked. The turn is
    /// ordinary — the text is worth keeping — but it must not be called
    /// finished.
    PartialAnswerLength,
    /// The first chat request answers ordinarily; every later one is
    /// [`ChatBehavior::ReasoningOnlyLength`]. Whichever transport asked.
    ///
    /// This is how a test gets a *readable answer already in the transcript*
    /// and then a regeneration that hits the ceiling — the case where the
    /// generation switcher is what keeps the readable answer.
    OkThenReasoningOnlyLength,
    /// **An answer cut off at the ceiling, and its continuation**, in whichever
    /// transport asked. A request without `continue_final_message` stops at
    /// the ceiling as `cut` says ([`Cut`]); one with it is answered from inside
    /// the field it continues: the rest of the reasoning
    /// ([`CONTINUED_REASONING`]) and then the answer ([`CONTINUED_ANSWER`]) for
    /// `"reasoning_content"`, the rest of the answer ([`CONTINUED_TAIL`]) for
    /// `true`. With `again`, the first continuation (the turn's second chat
    /// request) stops at the ceiling too, before any answer when it continued
    /// the reasoning — so a continuation is continued.
    ContinueAfterLength { cut: Cut, again: bool },
    /// A reasoning-only cut whose continuation calls the harness's tool (one
    /// round, [`TOOL_NAME`]), or what [`MockConfig::tool_script`] holds, after
    /// which the ordinary request that follows
    /// the tool round answers [`TOOL_FINAL_CONTENT`]. Whichever transport
    /// asked.
    ContinueIntoToolRound,
    /// **An answer longer than its ceiling**, in whichever transport asked:
    /// the turn's first chat request answers [`LONG_REASONING`] and
    /// [`long_part`]`(1)` and stops at its ceiling, exactly continuable; each
    /// request continuing it (`continue_final_message`) answers the part after
    /// the last one its partial message holds, the `requests`th with `stop`
    /// and every one before it at its ceiling. A request numbered `fail_at` is answered `500` instead,
    /// refunding all but the request fee. Every other request is an ordinary
    /// answer ([`STREAM_CONTENT`]). A `length` ending reports the request's
    /// whole `max_completion_tokens` spent.
    LongAnswer { requests: u64, fail_at: Option<u64> },
    /// An answer opening with a mimicked header line ([`MIMICKED_HEADER`]) and
    /// then cut off at the ceiling, which the engine reports `continuable` —
    /// the strip this app applies is what makes the stored text differ.
    /// Whichever transport asked.
    HeaderThenLength,
}

/// Where a [`ChatBehavior::ContinueAfterLength`] answer stops the first time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    /// Reasoning only: [`TRUNCATED_REASONING`], no answer.
    Reasoning,
    /// Mid-answer: [`TRUNCATED_REASONING`], then [`STREAM_CONTENT`].
    Answer,
    /// Mid-answer, where the engine's parser dropped what it was cut inside of
    /// (an unfinished tool call): the same text as [`Cut::Answer`], reported
    /// `continuable: false`.
    Dropped,
}

/// The rest of a continued reasoning.
pub const CONTINUED_REASONING: &str = " and so: the moon.";
/// The answer a continued reasoning reaches.
pub const CONTINUED_ANSWER: &str = "The tides follow the moon.";
/// The rest of a continued answer.
pub const CONTINUED_TAIL: &str = " Then it carries on.";

/// The reasoning a [`ChatBehavior::LongAnswer`] opens with.
pub const LONG_REASONING: &str = "Let me lay it out.";

/// The `n`th part of a [`ChatBehavior::LongAnswer`]: the first request's
/// answer, then what each continuation adds.
pub fn long_part(n: u64) -> String {
    if n == 1 {
        "Part 1.".to_string()
    } else {
        format!(" Part {n}.")
    }
}

/// The reason the decline behaviours state; asserted on the persisted
/// `decision` action's text block.
pub const DECLINE_REASON: &str = "Nothing to add here.";

/// The decline tool's name — matches `eidola_app_core::decline::DECLINE_TOOL_NAME`.
pub const DECLINE_TOOL: &str = "decline";

/// The tool name the tool-calling behaviours call — matches
/// `eidola_app_core::tools::EchoTool`.
pub const TOOL_NAME: &str = "echo";

/// The engine slug the may-decline router tests register against the mock
/// (`local_engine(&core, ROUTER_SLUG, mock.port())`).
pub const ROUTER_SLUG: &str = "router";

/// Add `slug` as a local model and register a ready engine for it at `port`:
/// what a local turn needs, since its gate reads the model's row before it
/// leases the engine. Call outside the core's runtime; inside it, await
/// `test_add_local_model` and register the engine directly. Returns the
/// engine's API key.
#[allow(dead_code)]
pub fn local_engine(core: &AppCore, slug: &str, port: u16) -> String {
    let (_, sha256) = core
        .runtime()
        .block_on(core.test_add_local_model(slug))
        .expect("add the local model");
    core.test_register_loaded_local_model("local", slug, port, &sha256)
}

/// The weights a test-registered engine names when its test does not care
/// which: a hash no file has.
#[allow(dead_code)]
pub const ANY_WEIGHTS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// The qualified model reference a space's `router_model` is set to in the
/// router tests. Engine-backed backends send the canonical qualified id as the
/// wire model, so this is exactly what the mock sees in the request body — the
/// key it dispatches the router arm on.
pub const ROUTER_MODEL: &str = "router@local";

/// A **remote** (eidola-backend) router model, advertised by the mock's
/// catalog alongside [`MODEL`] with the same trivial pricing. Lets the tests
/// exercise the router's spend path (a remote router bills a normal
/// inference) while still dispatching separately from the turns.
pub const ROUTER_REMOTE_MODEL: &str = "router-remote";

/// A model the mock's catalog prices **per request** — the flat-pricing shape
/// (zero token rates, the price in `per_request`).
pub const FLAT_MODEL: &str = "flat-priced";
/// The flat price, in credits, [`FLAT_MODEL`] costs per request.
pub const FLAT_PRICE: u64 = 7;

/// The idle TTL [`supported_prompt_cache`] declares, in seconds.
pub const CACHE_IDLE_TTL_SECS: i64 = 900;
/// The maximum key age [`supported_prompt_cache`] declares, in seconds.
pub const CACHE_MAX_AGE_SECS: i64 = 7200;

/// The `prompt_cache` leaf an Eidola-hosted catalog row carries: its engine
/// reuses a prompt prefix between requests sharing a `cache_key`, under the
/// engine core's own default retention.
pub fn supported_prompt_cache() -> serde_json::Value {
    serde_json::json!({
        "supported": true,
        "idle_ttl_secs": CACHE_IDLE_TTL_SECS,
        "max_age_secs": CACHE_MAX_AGE_SECS,
    })
}

/// The head of `eidola_app_core::summaries::SUMMARY_SYSTEM_PROMPT`. Branch
/// summaries share the router's *model*, so the mock tells the two chores apart
/// by their system prompt, not by the wire model.
pub const SUMMARY_PROMPT_HEAD: &str = "You summarize one branch";

/// How the mock answers a **branch summary** request (see [`SummaryBehavior`]),
/// which is any chat request whose system message starts with
/// [`SUMMARY_PROMPT_HEAD`]. Dispatched ahead of [`RouterBehavior`], so one mock
/// serves turns, the router, and the summarizer in one test.
#[derive(Clone, Debug)]
pub enum SummaryBehavior {
    /// Not summary-aware: answered like any other chat request. The default,
    /// and what every pre-summary test sees.
    Passthrough,
    /// 200 JSON completion whose assistant content is exactly this string.
    Reply(String),
    /// Non-2xx error body — the summarizer is reachable but refuses.
    Fail(u16),
    /// Accept the complete request and its spend, but send no response headers.
    StallHeaders,
    /// A **complete** JSON completion whose assistant content is this string,
    /// followed by megabytes of trailing whitespace — so the first bytes parse
    /// perfectly while the body as a whole is past the ceiling this app reads.
    /// The shape a caller that discards `over_ceiling` accepts as a whole
    /// answer: truncation lands in the padding and the object still parses.
    /// Asked by a spending request, which the gateway answers with a stream,
    /// it is a stream whose data passes that ceiling.
    ReplyPaddedPastCeiling(String),
}

/// How the mock answers a chat request for [`ROUTER_MODEL`] — the may-decline
/// router's scripted seam. Every arm keeps the *turn* behaviour
/// ([`ChatBehavior`]) untouched, so one mock serves both roles in one test.
#[derive(Clone, Debug)]
pub enum RouterBehavior {
    /// Not router-aware: a request for the router model is answered like any
    /// other chat request. The default, and what every pre-router test sees.
    Passthrough,
    /// 200 JSON completion whose assistant content is exactly this string —
    /// the scripted routing decision (e.g. `{"notify": [1]}`), or deliberate
    /// garbage for the degrade-on-malformed-output row.
    Reply(String),
    /// Non-2xx error body — the router is reachable but refuses. Exercises
    /// degrade-on-failure.
    Fail(u16),
    /// Send a 200 response head promising a body, then drop the connection
    /// without writing it: the request was **accepted**, so a remote router's
    /// credential hold is already placed, but the body read fails. Exercises
    /// the refund-settlement path on a post-send body-read failure.
    DropBody,
}

/// The `(tool_name, arguments_json)` calls [`ChatBehavior::ToolScript`] asks
/// for. Shared + interior-mutable so a test can fill it in after building its
/// fixture (see [`tool_script`]).
pub type ToolScript = Arc<std::sync::Mutex<Vec<(String, String)>>>;

/// A fresh, empty [`ToolScript`].
pub fn tool_script() -> ToolScript {
    Arc::new(std::sync::Mutex::new(Vec::new()))
}

/// The model ids the mock's catalog leaves out (see
/// [`MockConfig::catalog_omits`]). Shared + interior-mutable so a row can be
/// retired mid-test, after something has already selected it.
pub type CatalogOmissions = Arc<std::sync::Mutex<Vec<String>>>;

/// A fresh catalog with nothing left out.
pub fn catalog_omissions() -> CatalogOmissions {
    Arc::new(std::sync::Mutex::new(Vec::new()))
}

/// Whether the refund endpoints (inline + recovery) actually mint a successor
/// credential, or fail. Lets refund-recovery-succeeds vs -fails be selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefundMode {
    /// Refund endpoints return a valid successor credential.
    Succeed,
    /// `/v1/credentials/refund` returns 500; inline refunds are omitted.
    Fail,
    /// The first `n` calls to `/v1/credentials/refund` return 500 and every
    /// later one succeeds; inline refunds are omitted throughout.
    ///
    /// A **transient** settlement failure — the case that separates "the hold
    /// could not be settled" from "the hold was settled on a retry". The round
    /// that took the hold fails to settle it and carries on best-effort; the
    /// next `begin_next_round` then settles it on its own last-chance attempt,
    /// which is a durable commit that must announce itself.
    FailFirst(u64),
    /// **The server whose own persistence of the refund token failed.** Every
    /// arm that carries a refund in band carries it — the server sends the
    /// token whether or not it managed to store it — and
    /// `/v1/credentials/refund` answers the permanent `404` the real endpoint
    /// gives for a token it never stored.
    ///
    /// The one configuration in which the in-band copy is the *only* copy: a
    /// client that discards it and asks recovery instead strands the credential
    /// in `spending` for good, which `Fail` cannot model (it omits the in-band
    /// token too) and `Succeed` cannot detect (recovery would answer).
    NotStored,
    /// **The request is still being served, then its gateway crashed.** The
    /// first `n` calls to `/v1/credentials/refund` answer with the gateway's
    /// provisional refund: a refund of nothing (`t = 0`), marked
    /// `"provisional": true`, as the real endpoint does for a spend whose
    /// request may still end. Every later call answers the same refund marked
    /// `"provisional": false`, as the real endpoint does once no request is
    /// serving the spend any more and the provisional refund is its last
    /// word. Inline refunds are omitted, as for `Fail`.
    ProvisionalFirst(u64),
    /// The first `n` calls to `/v1/credentials/refund` succeed and every
    /// later one never answers: a recovery that stalls part-way through a
    /// request's inputs. Inline refunds are omitted.
    StallAfter(u64),
    /// **The gateway settled a stream it cut short on what was generated.**
    /// `/v1/credentials/refund` answers a final refund returning the hold less
    /// `n` credits (the prompt and the output generated before the cut), as
    /// the real endpoint does for a stream that ended early (its client went
    /// away, it reached its deadline, or its engine failed). Inline refunds
    /// are omitted, as for `Fail`.
    ChargedEarly(u128),
}

/// The weights hash the mock catalog publishes for [`MODEL`] (see
/// [`MockConfig::published_sha256`]).
pub type PublishedSha = Arc<std::sync::Mutex<Option<String>>>;

/// Credits added to [`MODEL`]'s completion rate (see
/// [`MockConfig::completion_rate_bump`]).
pub type RateBump = Arc<AtomicU64>;

/// A one-shot non-2xx for the next chat request (see
/// [`MockConfig::fail_next_chat`]).
pub type FailNextChat = Arc<std::sync::Mutex<Option<u16>>>;

/// Mock upstream configuration.
#[derive(Clone)]
pub struct MockConfig {
    pub chat: ChatBehavior,
    /// How a request for [`ROUTER_MODEL`] is answered (see [`RouterBehavior`]).
    pub router: RouterBehavior,
    /// How a branch-summary request is answered (see [`SummaryBehavior`]).
    pub summary: SummaryBehavior,
    pub refund: RefundMode,
    /// Account available balance returned by `/v1/account/balances`.
    pub balance: i64,
    /// `/v1/account/balances` refuses every account `401`: credentials that
    /// do not check out.
    pub balances_refused: bool,
    /// `/v1/account/balances` answers this long after it is asked: a check
    /// that is still out while something else happens.
    pub balances_delay: std::time::Duration,
    /// When set, `GET /v1/models` responds with this HTTP status instead of the
    /// pricing catalog — simulating a `prepare_turn` setup failure (the fetch
    /// the original PR #218 screenshot failed on) before the turn's own error
    /// wrapping exists.
    pub models_status: Option<u16>,
    /// Model ids `GET /v1/models` leaves out of an otherwise healthy catalog.
    ///
    /// Shared and interior-mutable so a test can retire a row **after** a
    /// selection has been made against it, which is the only order the real
    /// case ever happens in: a catalog row goes away and nothing un-picks the
    /// participant, the space router or the recorded model a regeneration
    /// replays. Empty by default, so every other test sees the full catalog.
    pub catalog_omits: CatalogOmissions,
    /// Model ids `GET /v1/models` lists with `"availability": "unavailable"`,
    /// as a gateway does a model none of whose engines takes traffic; every
    /// other listed row says `"available"`. Shared and interior-mutable, like
    /// [`Self::catalog_omits`], so a model can go down (and come back) after
    /// something selected it.
    pub catalog_unavailable: CatalogOmissions,
    /// The calls [`ChatBehavior::ToolScript`] serves (ignored otherwise).
    pub tool_script: ToolScript,
    /// What `GET /v1/models` declares about [`MODEL`]'s tool calling.
    ///
    /// `None` — the default — omits the `capabilities` object entirely, which
    /// is the shape a server too old to publish capabilities sends and the
    /// shape every backend that cannot declare anything sends. That is what
    /// keeps the client on the learned path, so every test written before
    /// declarations existed keeps exercising exactly what it always did.
    ///
    /// `Some(_)` publishes a leaf. Acting on it also needs
    /// `trust_declared_capabilities_for_test`, since a test necessarily
    /// reaches this mock through a base-URL override and an override is a
    /// hint, never a declaration.
    pub declared_tool_calling: Option<bool>,
    /// The `capabilities.prompt_cache` leaf `GET /v1/models` publishes for
    /// [`MODEL`], verbatim. `None` — the default — publishes none, which is
    /// every model the server sells today; [`supported_prompt_cache`] is the
    /// leaf an Eidola-hosted row carries.
    pub declared_prompt_cache: Option<serde_json::Value>,
    /// The `max_output_tokens` `GET /v1/models` declares for [`MODEL`].
    /// `None` — the default — declares none (unless `declared_tool_calling`
    /// publishes its standard row), which leaves a turn on the fallback
    /// ceiling every test written before declarations were read expects.
    pub declared_max_output: Option<u64>,
    /// The weights hash `GET /v1/models` publishes for [`MODEL`], with
    /// [`MODEL`] as its tag. Shared and interior-mutable so a test can move
    /// the tag onto other weights between turns, as a release does. `None` —
    /// the default — publishes none, the shape of a gateway older than
    /// hash-keyed models.
    pub published_sha256: PublishedSha,
    /// Weights `GET /v1/models` also lists, under no tag: the row a release
    /// leaves behind when it moves [`MODEL`]'s tag to other weights while the
    /// earlier ones are still served. Otherwise [`MODEL`]'s row. `None` — the
    /// default — lists none.
    pub untagged_sha256: PublishedSha,
    /// Added to [`MODEL`]'s completion rate in the catalog and in the hold
    /// the mock requires. Shared and interior-mutable so a test can change
    /// the price between requests, as a release does. Zero by default.
    pub completion_rate_bump: RateBump,
    /// When set, the **next** chat request is answered with this non-2xx
    /// status (an error document) and the setting clears, whatever `chat`
    /// says — so a test can fail one turn between ordinary ones.
    pub fail_next_chat: FailNextChat,
    /// Armed by a test to make the mock **stop listening** once it has served
    /// the next `GET /v1/models` — so the turn that fetched the catalog then
    /// meets a refused connection for its completion, the one failure that
    /// provably sends nothing.
    pub close_switch: CloseSwitch,
    /// Where a [`ChatBehavior::StreamingHeld`] answer waits.
    pub stream_hold: StreamHold,
    /// List [`FLAT_MODEL`], the flat-priced entry, in the catalog. Opt-in so
    /// the listings every other test pins are unchanged.
    pub list_flat_model: bool,
    /// Declare [`ROUTER_REMOTE_MODEL`] a reasoning model (its row's
    /// `output_budget_class`), as a catalog reasoning model is declared.
    pub router_reasons: bool,
    /// How long a chat request is held before it is answered.
    ///
    /// A real model request takes time — that is the whole reason a surface
    /// needs a pending state, and the reason two clicks can overlap. The mock
    /// answers instantly, which makes an in-flight turn unobservable, so a test
    /// about *concurrency* asks for a window it can act inside.
    pub chat_delay_ms: u64,
    /// How long a completion answered as the gateway's stream runs after its
    /// response headers and before its first delta: the time a model takes to
    /// generate, which a stream's opening does not wait for.
    pub answer_ms: u64,
    /// When set, the issuance response names this issuer key id instead of the
    /// key that actually signed it. `None` — the default — names the real key.
    pub issued_key_id: Option<String>,
    /// When set, every refund (in band and recovered) names this issuer key id
    /// instead of the key that actually signed it. `None` names the real key.
    pub refund_key_id: Option<String>,
    /// The charge a completed request is settled at, consumed from its inputs
    /// in input order as the gateway consumes it (clamped to the hold).
    /// `None` — the default — charges nothing: every input's share returns
    /// whole. Applies to the in-band refunds of a completed request; a
    /// refusal or a recovery is charged the request fee ([`REQUEST_FEE`]).
    pub settled_charge: Option<u128>,
    /// When set, issuance signs under this request context instead of the one
    /// every credential under the key shares. `None` uses the shared one.
    pub issuance_context: Option<Scalar>,
    /// Credits added to what the client asked for at issuance. Zero issues
    /// exactly the requested amount.
    pub issuance_extra_credits: i64,
    /// The current issuer key's `(issue_from, issue_until, accept_until)` as
    /// `GET /v1/keys` advertises them. `None` — the default — is the current
    /// epoch's windows on [`MockConfig::issuer_calendar`], so no test written
    /// before key deadlines mattered can meet one. A test about a key's
    /// deadlines sets them relative to now ([`KeyWindow::epoch_ending_at`]),
    /// with the calendar that puts them on one; a deadline seconds away is
    /// set once the profile is open ([`MockConfig::key_deadline`]).
    pub key_window: Option<KeyWindow>,
    /// The issuer calendar the mock lists windows on and the client checks
    /// them against (`AppCore::test_set_issuer_calendar`, applied by
    /// [`core_for`]). `None` is the production calendar.
    pub issuer_calendar: Option<IssuerCalendar>,
    /// A calendar and key window set once the profile is open
    /// ([`KeyDeadline::issuing_ends_in`]), in place of
    /// [`MockConfig::issuer_calendar`] and [`MockConfig::key_window`]: a
    /// deadline seconds away is measured from after the setup, however long
    /// opening the profile took.
    pub key_deadline: KeyDeadline,
    /// Switch the mock to a second, real issuer key: listed as current and
    /// signing issuances, in the same epoch as the first. What a server
    /// rotating within an epoch (or singling a client out) looks like.
    pub key_swap: KeySwap,
    /// Stop listing the previous epoch's key: a listing that leaves out the
    /// one entry a key reused from it would otherwise collide with.
    pub omit_previous_key: Arc<std::sync::atomic::AtomicBool>,
    /// How issuance misbehaves (the account service's
    /// `POST /v1/account/credentials`, the gateway's signature), switchable
    /// mid-test
    /// (see [`IssuanceKnobs`]). The default answers every request.
    pub issuance: IssuanceKnobs,
    /// Answer a request that asked for a stream with whatever the
    /// behaviour writes, as a backend that ignored `stream: true` does.
    /// `false` — the default — answers it as the gateway does: every
    /// completion a behaviour writes goes out as a stream.
    pub ignores_stream: bool,
    /// The `(value, scale_factor)` of [`MODEL`]'s cached-prompt rate, which
    /// `GET /v1/models` publishes as `pricing.per_cached_prompt_token`.
    /// `None` — the default — publishes none: the model sells no cached rate
    /// and no request to it may declare a cached prefix.
    pub cached_prompt_price: Option<(u64, u64)>,
    /// Whole-request tiers published for the primary model.
    pub prompt_tiers: Vec<serde_json::Value>,
    /// [`MODEL`]'s base `(prompt, completion)` rates in credits per million
    /// tokens. `None` — the default — keeps one credit a token.
    pub token_rates: Option<(u64, u64)>,
    /// Answer keyed chat requests as an engine with a prefix cache: each
    /// answer reports `base + bytes / 4 + 10 × messages` prompt tokens, over
    /// the bytes the pricing walk counts (the mock's own count: a prompt's
    /// prefix never counts more, and an extension never adds more than the
    /// byte contract allows for what it adds), every answered keyed
    /// request is remembered under its key, and a request declaring a cached
    /// prefix is served only if the declaration is exactly what the mock's
    /// own arithmetic derives from a request it remembers under the same key
    /// (else `409 cached_prefix_missing`) and its prompt fits the declared
    /// budget (else `409 prompt_budget_exceeded`). `None` — the default —
    /// reports 11 prompt tokens and remembers nothing.
    pub engine_prompt_tokens: Option<i64>,
    /// When set, the **next** request that declares a cached prefix is
    /// refused `409` with this `error.type` (an engine that lost its cache
    /// entry, or a prompt denser than its budget), and the setting clears.
    pub refuse_next_declared: RefuseNextDeclared,
    /// The `context_length` `GET /v1/models` declares for [`MODEL`]. `None` —
    /// the default — declares 8,192, which bounds every ceiling to it, or
    /// [`MIMO_CONTEXT_LENGTH`] on a [`Self::mimo_priced`] row.
    pub context_length: Option<u64>,
    /// Price and size [`MODEL`]'s row as the shipped MiMo-V2.6-Flash row is
    /// served ([`MIMO_CONTEXT_LENGTH`] unless [`Self::context_length`] widens
    /// it, [`MIMO_MAX_OUTPUT_TOKENS`], and its $0.75 / $3.00 per million).
    /// Within MiMo's own window a prompt holds less than one denomination;
    /// in a wider one a long prompt holds more. `false` — the default — keeps
    /// the one-credit-a-token row every other test pins.
    pub mimo_priced: bool,
    /// The `architecture` `GET /v1/models` publishes for [`MODEL`], as the
    /// catalog spells it. `None` — the default — publishes none.
    pub declared_architecture: Option<&'static str>,
}

/// A one-shot refusal of the next declared request (see
/// [`MockConfig::refuse_next_declared`]).
pub type RefuseNextDeclared = Arc<std::sync::Mutex<Option<&'static str>>>;

/// The request fee, spelled here rather than imported: the mock is the
/// gateway's stand-in and computes every hold and refund independently of
/// the shared rule.
pub const REQUEST_FEE: u128 = 1_000;

/// The step a declared cached prefix is rounded down to, spelled here for the
/// same reason.
pub const CACHED_PREFIX_QUANTUM: u64 = 256;

/// The context window [`MockConfig::mimo_priced`] declares.
pub const MIMO_CONTEXT_LENGTH: u64 = 1_048_576;
/// A window wider than any prompt the tests send: on a
/// [`MockConfig::mimo_priced`] row a long prompt held within it passes one
/// denomination, which no prompt held within MiMo's own window does.
pub const WIDE_CONTEXT_LENGTH: u64 = 4_194_304;
/// The `max_output_tokens` [`MockConfig::mimo_priced`] declares.
pub const MIMO_MAX_OUTPUT_TOKENS: u64 = 65_536;
/// [`MockConfig::mimo_priced`]'s rates, in credits per token at a scale of
/// 1,000,000: $0.75 and $3.00 per million tokens.
pub const MIMO_PROMPT_RATE: u64 = 750_000;
pub const MIMO_COMPLETION_RATE: u64 = 3_000_000;

/// See [`MockConfig::key_swap`].
#[derive(Clone, Default)]
pub struct KeySwap(Arc<KeySwapState>);

#[derive(Default)]
struct KeySwapState {
    on: std::sync::atomic::AtomicBool,
    second: std::sync::OnceLock<Issuer>,
}

impl KeySwap {
    /// From now on, list and issue under the second key.
    pub fn swap(&self) {
        self.0.on.store(true, Ordering::SeqCst);
    }

    /// The second key's id.
    pub fn second_key_id(&self) -> String {
        self.second().key_id_hex.clone()
    }

    fn second(&self) -> &Issuer {
        self.0.second.get_or_init(Issuer::new)
    }

    /// The issuer whose key has id `key_id`: the first, or the second if it
    /// was ever made. A refund is signed under the key its input names.
    fn issuer_for<'a>(&'a self, first: &'a Issuer, key_id: &str) -> Option<&'a Issuer> {
        if first.key_id_hex == key_id {
            return Some(first);
        }
        self.0
            .second
            .get()
            .filter(|second| second.key_id_hex == key_id)
    }

    /// The issuer that lists and issues: the second one once swapped.
    fn active<'a>(&'a self, first: &'a Issuer) -> &'a Issuer {
        if self.0.on.load(Ordering::SeqCst) {
            self.second()
        } else {
            first
        }
    }
}

/// Switches on the mock's issuance endpoint, shared with the running server so
/// a test can flip one between two requests.
#[derive(Clone, Default)]
pub struct IssuanceKnobs(Arc<IssuanceKnobState>);

#[derive(Default)]
struct IssuanceKnobState {
    /// How many upcoming issuances are recorded (debited and stored, as the
    /// real server does) and then answered with nothing: the connection is
    /// closed before a response is written — a lost response.
    lose: std::sync::atomic::AtomicU32,
    /// How many upcoming issuances are signed and then held, neither debited
    /// nor stored, and answered with nothing: an original attempt that
    /// stalled before its debit, which lands only when a test calls
    /// [`MockServer::land_held_issuances`].
    hold: std::sync::atomic::AtomicU32,
    /// When non-zero, every issuance not already stored is refused with this
    /// status before anything is debited.
    refuse_with: std::sync::atomic::AtomicU32,
    /// Answer every retry — a request whose idempotency key is already
    /// stored — with `503`, while fresh issuances still go through: a lost
    /// response whose recovery keeps failing.
    fail_retries: std::sync::atomic::AtomicBool,
    /// Accept every issuance request and never answer it.
    stall: std::sync::atomic::AtomicBool,
    /// Refuse every issuance request with `401` before anything else, as the
    /// account service's `BasicAuth` does for a wrong secret.
    unauthorized: std::sync::atomic::AtomicBool,
    /// How many upcoming signatures the gateway makes and then answers with
    /// nothing: a lost response after the account was debited.
    lose_signature: std::sync::atomic::AtomicU32,
    /// When non-zero, the gateway refuses every signature with this status.
    refuse_signing_with: std::sync::atomic::AtomicU32,
    /// The account has not accepted the current terms of service: the
    /// balance read lists it outstanding, and every issuance not already
    /// stored is refused `428` before anything is debited, as the account
    /// service's gate does. Accepting [`TERMS_SHA256`] clears it.
    terms_outstanding: std::sync::atomic::AtomicBool,
    /// A newer version of the terms of service is published and not required
    /// of the account until [`TERMS_REQUIRED_AT`]: the balance read lists it
    /// upcoming, and nothing is refused. Accepting [`TERMS_SHA256`] clears it.
    terms_upcoming: std::sync::atomic::AtomicBool,
}

impl IssuanceKnobs {
    /// Lose the responses of the next `n` issuances (see [`IssuanceKnobState`]).
    pub fn lose_next(&self, n: u32) {
        self.0.lose.store(n, Ordering::SeqCst);
    }
    /// Hold the next `n` issuances before their debit (see
    /// [`IssuanceKnobState`]).
    pub fn hold_next(&self, n: u32) {
        self.0.hold.store(n, Ordering::SeqCst);
    }
    /// Refuse every fresh issuance with `status`; `None` answers again.
    pub fn refuse_with(&self, status: Option<u16>) {
        self.0
            .refuse_with
            .store(status.map(u32::from).unwrap_or(0), Ordering::SeqCst);
    }
    /// Fail every retry (see [`IssuanceKnobState`]); `false` answers again.
    pub fn fail_retries(&self, on: bool) {
        self.0.fail_retries.store(on, Ordering::SeqCst);
    }
    /// Refuse every issuance as unauthenticated (see [`IssuanceKnobState`]).
    pub fn unauthorized(&self, on: bool) {
        self.0.unauthorized.store(on, Ordering::SeqCst);
    }
    /// Stall every issuance request (see [`IssuanceKnobState`]).
    pub fn stall(&self, on: bool) {
        self.0.stall.store(on, Ordering::SeqCst);
    }
    /// Lose the gateway's answers to the next `n` signatures.
    pub fn lose_signature_next(&self, n: u32) {
        self.0.lose_signature.store(n, Ordering::SeqCst);
    }
    /// Refuse every signature at the gateway with `status`; `None` signs
    /// again.
    pub fn refuse_signing_with(&self, status: Option<u16>) {
        self.0
            .refuse_signing_with
            .store(status.map(u32::from).unwrap_or(0), Ordering::SeqCst);
    }
    fn take_signature_loss(&self) -> bool {
        self.0
            .lose_signature
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
    }
    fn signing_refusal(&self) -> Option<u16> {
        match self.0.refuse_signing_with.load(Ordering::SeqCst) {
            0 => None,
            status => Some(status as u16),
        }
    }
    fn take_hold(&self) -> bool {
        self.0
            .hold
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
    }
    fn take_loss(&self) -> bool {
        self.0
            .lose
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok()
    }
    fn refusal(&self) -> Option<u16> {
        match self.0.refuse_with.load(Ordering::SeqCst) {
            0 => None,
            status => Some(status as u16),
        }
    }
    /// Require acceptance of the current terms (see [`IssuanceKnobState`]);
    /// `false` is the account having accepted them.
    pub fn require_terms(&self, on: bool) {
        self.0.terms_outstanding.store(on, Ordering::SeqCst);
    }
    /// Announce a version that is not required yet (see
    /// [`IssuanceKnobState`]).
    pub fn announce_terms(&self, on: bool) {
        self.0.terms_upcoming.store(on, Ordering::SeqCst);
    }
    fn terms_upcoming(&self) -> serde_json::Value {
        if self.0.terms_upcoming.load(Ordering::SeqCst) {
            serde_json::json!([{
                "document": "terms_of_service",
                "version": 2,
                "required_at": TERMS_REQUIRED_AT,
            }])
        } else {
            serde_json::json!([])
        }
    }
    fn terms_outstanding(&self) -> Vec<&'static str> {
        if self.0.terms_outstanding.load(Ordering::SeqCst) {
            vec!["terms_of_service"]
        } else {
            Vec::new()
        }
    }
}

/// The hash of the one document `GET /v1/terms` lists.
pub const TERMS_SHA256: &str = "7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e7e";

/// When the version [`IssuanceKnobs::announce_terms`] announces is required.
pub const TERMS_REQUIRED_AT: &str = "2027-01-15T12:00:00Z";

/// An issuer key's advertised window, as the ISO 8601 strings `/v1/keys`
/// carries (see [`MockConfig::key_window`]).
#[derive(Clone, Debug)]
pub struct KeyWindow {
    pub issue_from: String,
    pub issue_until: String,
    pub accept_until: String,
}

impl KeyWindow {
    /// The windows of the epoch that ends issuing at `issue_until`, on a
    /// calendar of `epoch_secs`-long epochs aligned to it: the pair a test
    /// about a key's deadlines needs, since the client refuses any key whose
    /// windows are not on its calendar.
    pub fn epoch_ending_at(issue_until: i64, epoch_secs: u64) -> (Self, IssuerCalendar) {
        let until = u64::try_from(issue_until).expect("a deadline after 1970");
        let calendar = IssuerCalendar {
            anchor_unix_secs: until % epoch_secs,
            epoch_secs,
        };
        let epoch = calendar.epoch_at(until).expect("on the calendar") - 1;
        (Self::of_epoch(&calendar, epoch), calendar)
    }

    /// Epoch `epoch`'s windows on `calendar`.
    pub fn of_epoch(calendar: &IssuerCalendar, epoch: u64) -> Self {
        let w = calendar.windows(epoch).expect("epoch in range");
        let secs = |s: u64| i64::try_from(s).expect("in range");
        Self::from_unix_secs(
            secs(w.issue_from),
            secs(w.issue_until),
            secs(w.accept_until),
        )
    }

    /// A window given as unix seconds.
    pub fn from_unix_secs(issue_from: i64, issue_until: i64, accept_until: i64) -> Self {
        use eidola_server_gateway::helpers::unix_to_iso;
        Self {
            issue_from: unix_to_iso(issue_from),
            issue_until: unix_to_iso(issue_until),
            accept_until: unix_to_iso(accept_until),
        }
    }
}

/// See [`MockConfig::key_deadline`].
#[derive(Clone, Default)]
pub struct KeyDeadline(Arc<std::sync::Mutex<Option<Deadline>>>);

/// A calendar, and the key window the mock pins to it, if any.
type Deadline = (IssuerCalendar, Option<KeyWindow>);

impl KeyDeadline {
    /// Put the mock and `core` on a calendar of `epoch_secs`-long epochs
    /// whose current epoch stops issuing `secs` seconds from this call, and
    /// return that instant (unix seconds) with the calendar. With
    /// `pin_window` the mock keeps listing that epoch's key window after it
    /// ends, as [`MockConfig::key_window`] does; without, it lists whichever
    /// epoch is current, as [`MockConfig::issuer_calendar`] does.
    pub fn issuing_ends_in(
        &self,
        core: &AppCore,
        secs: i64,
        epoch_secs: u64,
        pin_window: bool,
    ) -> (i64, IssuerCalendar) {
        let issue_until = eidola_app_core::now_ms().div_euclid(1_000) + secs;
        let (window, calendar) = KeyWindow::epoch_ending_at(issue_until, epoch_secs);
        core.test_set_issuer_calendar(calendar);
        *self.0.lock().unwrap() = Some((calendar, pin_window.then_some(window)));
        (issue_until, calendar)
    }

    fn get(&self) -> Option<Deadline> {
        self.0.lock().unwrap().clone()
    }
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            chat: ChatBehavior::OkBlocking,
            ignores_stream: false,
            router: RouterBehavior::Passthrough,
            summary: SummaryBehavior::Passthrough,
            refund: RefundMode::Succeed,
            balance: 10_000_000,
            balances_refused: false,
            balances_delay: std::time::Duration::ZERO,
            models_status: None,
            catalog_omits: catalog_omissions(),
            catalog_unavailable: catalog_omissions(),
            tool_script: tool_script(),
            declared_tool_calling: None,
            declared_prompt_cache: None,
            declared_max_output: None,
            published_sha256: PublishedSha::default(),
            untagged_sha256: PublishedSha::default(),
            completion_rate_bump: RateBump::default(),
            fail_next_chat: FailNextChat::default(),
            close_switch: CloseSwitch::default(),
            stream_hold: StreamHold::default(),
            list_flat_model: false,
            router_reasons: false,
            chat_delay_ms: 0,
            answer_ms: 0,
            issued_key_id: None,
            refund_key_id: None,
            settled_charge: None,
            issuance_context: None,
            issuance_extra_credits: 0,
            key_window: None,
            issuance: IssuanceKnobs::default(),
            issuer_calendar: None,
            key_deadline: KeyDeadline::default(),
            key_swap: KeySwap::default(),
            omit_previous_key: Arc::default(),
            cached_prompt_price: None,
            prompt_tiers: Vec::new(),
            token_rates: None,
            engine_prompt_tokens: None,
            refuse_next_declared: RefuseNextDeclared::default(),
            context_length: None,
            mimo_priced: false,
            declared_architecture: None,
        }
    }
}

/// The issuer key id a refund names: the real one unless the test asked for
/// another ([`MockConfig::refund_key_id`]).
fn refund_key_id(issuer: &Issuer, config: &MockConfig) -> String {
    config
        .refund_key_id
        .clone()
        .unwrap_or_else(|| issuer.key_id_hex.clone())
}

/// See [`MockConfig::stream_hold`]. Every held answer waits until
/// [`StreamHold::release`], which lets all of them, and any later one, go.
#[derive(Clone)]
pub struct StreamHold(Arc<StreamHoldState>);

struct StreamHoldState {
    waiting: std::sync::atomic::AtomicUsize,
    abandoned: std::sync::atomic::AtomicUsize,
    gate: tokio::sync::Semaphore,
}

impl Default for StreamHold {
    fn default() -> Self {
        Self(Arc::new(StreamHoldState {
            waiting: Default::default(),
            abandoned: Default::default(),
            gate: tokio::sync::Semaphore::new(0),
        }))
    }
}

impl StreamHold {
    /// How many held answers have sent their first delta and are waiting.
    pub fn waiting(&self) -> usize {
        self.0.waiting.load(Ordering::SeqCst)
    }

    /// How many [`ChatBehavior::Silent`] requests their client closed before
    /// the release.
    pub fn abandoned(&self) -> usize {
        self.0.abandoned.load(Ordering::SeqCst)
    }

    /// Wait for the release, or for the client to close `stream` first.
    async fn hold_unless_closed(&self, stream: &mut TcpStream) {
        self.0.waiting.fetch_add(1, Ordering::SeqCst);
        let mut byte = [0u8; 1];
        tokio::select! {
            _ = self.0.gate.acquire() => {}
            _ = stream.read(&mut byte) => {
                self.0.abandoned.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.0.waiting.fetch_sub(1, Ordering::SeqCst);
    }

    /// Let every held answer finish, and every later one pass.
    pub fn release(&self) {
        self.0.gate.close();
    }

    /// [`StreamHold::release`] when the returned guard drops, as it does when
    /// a test fails while answers are held: the turns waiting on them finish,
    /// so a scope joining their threads reports the failure instead of
    /// waiting forever.
    pub fn release_on_drop(&self) -> ReleaseOnDrop {
        ReleaseOnDrop(self.clone())
    }

    async fn hold(&self) {
        self.0.waiting.fetch_add(1, Ordering::SeqCst);
        // Closed is the release: `acquire` on a closed semaphore returns at once.
        let _ = self.0.gate.acquire().await;
        self.0.waiting.fetch_sub(1, Ordering::SeqCst);
    }
}

/// See [`StreamHold::release_on_drop`].
pub struct ReleaseOnDrop(StreamHold);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

/// See [`MockConfig::close_switch`].
#[derive(Clone, Default)]
pub struct CloseSwitch(Arc<CloseSwitchState>);

#[derive(Default)]
struct CloseSwitchState {
    armed: std::sync::atomic::AtomicBool,
    tx: std::sync::Mutex<
        Option<tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<()>>>,
    >,
}

impl CloseSwitch {
    /// Close the listener after the next catalog fetch.
    pub fn arm(&self) {
        self.0.armed.store(true, Ordering::SeqCst);
    }

    fn install(&self, tx: tokio::sync::mpsc::UnboundedSender<tokio::sync::oneshot::Sender<()>>) {
        *self.0.tx.lock().unwrap() = Some(tx);
    }

    async fn trip_if_armed(&self) {
        if !self.0.armed.swap(false, Ordering::SeqCst) {
            return;
        }
        let (ack, closed) = tokio::sync::oneshot::channel();
        let sent = self
            .0
            .tx
            .lock()
            .unwrap()
            .as_ref()
            .map(|tx| tx.send(ack).is_ok());
        if sent == Some(true) {
            let _ = closed.await;
        }
    }
}

/// A running mock upstream. Holds the listening task; dropping it stops the
/// server. `base_url` is the `http://127.0.0.1:PORT` origin to point the
/// client at.
pub struct MockServer {
    pub base_url: String,
    /// Number of `POST /v1/chat/completions` requests received.
    chat_hits: Arc<AtomicU64>,
    /// The parsed JSON body of every `POST /v1/chat/completions`, in arrival
    /// order — lets tests assert exactly what context the client sent
    /// upstream (e.g. regenerate's upstream-only thread).
    chat_bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    /// The exact bytes of every `POST /v1/chat/completions` body, in arrival
    /// order, spend and padding included — for the assertions that are about
    /// bytes rather than JSON values (a body that must be byte-for-byte what
    /// it was before, a body's size on the wire).
    chat_raw_bodies: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    /// Whether each `POST /v1/chat/completions` carried an `Authorization`
    /// header, in arrival order — an Eidola turn sends none (its spend is in
    /// the body).
    chat_auths: Arc<std::sync::Mutex<Vec<bool>>>,
    /// The raw `Authorization` header of each `POST /v1/chat/completions`,
    /// in arrival order — an external backend's `Bearer` key; a spend never
    /// travels in a header.
    chat_auth_values: Arc<std::sync::Mutex<Vec<Option<String>>>>,
    /// The `token` of each `POST /v1/chat/completions` body's `credentials`
    /// elements, in input order, per request in arrival order — empty for a
    /// request that spent nothing (a local or external turn).
    chat_spends: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    /// Number of `POST /v1/credentials/refund` requests received.
    refund_hits: Arc<AtomicU64>,
    /// The mock issuer, for what it remembers about spends.
    issuer: Arc<Issuer>,
    /// Number of `GET /v1/models` requests received — the catalogue fetch a
    /// turn's *setup* makes, and so the earliest thing on the wire that says
    /// preparation got as far as building a client. Tests that assert a turn
    /// was refused before it did any work read this rather than `chat_hits`,
    /// which only notices once the turn is fully prepared.
    models_hits: Arc<AtomicU64>,
    /// Every connection accepted, whatever it asked: the count a test reads
    /// to say a gateway was sent nothing at all.
    connections: Arc<AtomicU64>,
    /// The issuance switches the server was started with.
    issuance: IssuanceKnobs,
    /// The one-shot declared-request refusal the server was started with.
    refuse_next_declared: RefuseNextDeclared,
    /// The account service's own `http://127.0.0.1:PORT` origin.
    pub accounts_base_url: String,
    /// TLS fronts kept for as long as the mock runs ([`MockServer::keep`]).
    fronts: std::sync::Mutex<Vec<tinfoil_shim_mock::RunningShim>>,
    _task: tokio::task::JoinHandle<()>,
    _billing_task: tokio::task::JoinHandle<()>,
}

impl MockServer {
    pub fn chat_hits(&self) -> u64 {
        self.chat_hits.load(Ordering::SeqCst)
    }
    pub fn refund_hits(&self) -> u64 {
        self.refund_hits.load(Ordering::SeqCst)
    }
    /// How many distinct spends arrived carrying a refund recovery key (a
    /// spend without one is refused, as the real server refuses it).
    pub fn keyed_spends(&self) -> usize {
        self.issuer.keyed_spends()
    }
    /// Spends whose hold was not exactly the request's worst-case cost (each
    /// refused, as the gateway refuses it).
    /// Spending chat requests that did not ask for a stream: each refused,
    /// as the gateway refuses it, before anything is taken.
    pub fn blocking_asks(&self) -> u64 {
        self.issuer.blocking_asks.load(Ordering::SeqCst)
    }

    /// Spending chat requests whose body the gateway's request type, or its
    /// subset, refuses: each refused as the gateway refuses it, before any
    /// spend is verified. What a client sends a gateway is never one.
    pub fn contract_refusals(&self) -> Vec<String> {
        self.issuer.contract_refusals.lock().unwrap().clone()
    }

    pub fn hold_mismatches(&self) -> u64 {
        self.issuer.hold_mismatches.load(Ordering::SeqCst)
    }
    /// Declared requests the caching engine refused `409`, for any reason.
    pub fn declared_refusals(&self) -> u64 {
        self.issuer.declared_refusals.load(Ordering::SeqCst)
    }
    /// Declared requests whose declaration the caching engine could not
    /// derive from anything it served under their key (each refused
    /// `cached_prefix_missing`).
    pub fn declaration_mismatches(&self) -> u64 {
        self.issuer.declaration_mismatches.load(Ordering::SeqCst)
    }
    /// Refuse the next request that declares a cached prefix `409` with this
    /// `error.type` ([`MockConfig::refuse_next_declared`]).
    pub fn refuse_next_declared(&self, kind: &'static str) {
        *self.refuse_next_declared.lock().unwrap() = Some(kind);
    }
    /// Forget everything the caching engine served: an engine that restarted
    /// or evicted every entry.
    pub fn evict_engine_cache(&self) {
        self.issuer.engine_cache.lock().unwrap().clear();
    }
    /// The issuance endpoint's switches (see [`MockConfig::issuance`]).
    pub fn issuance_knobs(&self) -> IssuanceKnobs {
        self.issuance.clone()
    }
    /// Issuance requests received, retries included.
    pub fn issuance_requests(&self) -> u64 {
        self.issuer.issuance_requests.load(Ordering::SeqCst)
    }
    /// Every `POST /v1/account/terms` received.
    pub fn terms_accepts(&self) -> u64 {
        self.issuer.terms_accepts.load(Ordering::SeqCst)
    }
    /// Issuances that debited the account: a retry answered from what was
    /// stored is not one.
    pub fn issuance_debits(&self) -> u64 {
        self.issuer.issuance_debits.load(Ordering::SeqCst)
    }
    /// The credits converted by every debiting issuance.
    pub fn issuance_debited_credits(&self) -> i64 {
        self.issuer.issuance_debited_credits.load(Ordering::SeqCst) as i64
    }
    /// The amount every debiting issuance converted, in the order they
    /// debited: what the account surface saw of each.
    pub fn issued_amounts(&self) -> Vec<i64> {
        self.issuer.issued_amounts.lock().unwrap().clone()
    }
    /// Signatures the gateway was asked for (`POST /v1/credentials/issue`),
    /// retries included.
    pub fn signature_requests(&self) -> u64 {
        self.issuer.signature_requests.load(Ordering::SeqCst)
    }
    /// `GET /v1/accounts` requests the gateway received.
    /// When each account balance read arrived, in order.
    pub fn balance_reads(&self) -> Vec<std::time::Instant> {
        self.issuer.balance_reads.lock().unwrap().clone()
    }

    pub fn account_service_lookups(&self) -> u64 {
        self.issuer.account_service_lookups.load(Ordering::SeqCst)
    }
    /// Answer `GET /v1/accounts` `503` (a gateway with no account service)
    /// while `down`.
    pub fn set_account_service_down(&self, down: bool) {
        self.issuer
            .account_service_down
            .store(down, Ordering::SeqCst);
    }
    /// Name `url` as the account service from now on.
    pub fn advertise_account_service(&self, url: &str) {
        *self.issuer.advertised_account_service.lock().unwrap() = url.to_string();
    }
    /// The account service `GET /v1/accounts` names.
    pub fn advertised_account_service(&self) -> String {
        self.issuer
            .advertised_account_service
            .lock()
            .unwrap()
            .clone()
    }
    /// The port of the account service `GET /v1/accounts` names.
    pub fn advertised_account_service_port(&self) -> u16 {
        self.advertised_account_service()
            .rsplit(':')
            .next()
            .and_then(|p| p.trim_end_matches('/').parse().ok())
            .expect("the named account service carries a port")
    }
    /// Requests the account service received.
    pub fn account_service_requests(&self) -> u64 {
        self.issuer.account_service_requests.load(Ordering::SeqCst)
    }
    /// Requests that reached the gateway carrying `Authorization: Basic`.
    pub fn gateway_basic_auths(&self) -> u64 {
        self.issuer.gateway_basic_auths.load(Ordering::SeqCst)
    }
    /// Requests that reached the account service carrying a spend.
    pub fn account_service_spends(&self) -> u64 {
        self.issuer.account_service_spends.load(Ordering::SeqCst)
    }
    /// Every request that reached the host that does not serve it.
    pub fn misrouted(&self) -> Vec<String> {
        self.issuer.misrouted.lock().unwrap().clone()
    }
    /// Answer checkout and portal requests with `url`.
    pub fn set_payment_url(&self, url: &str) {
        *self.issuer.payment_url.lock().unwrap() = url.to_string();
    }
    /// The account service's loopback port.
    pub fn account_service_port(&self) -> u16 {
        self.accounts_base_url
            .rsplit(':')
            .next()
            .and_then(|p| p.parse().ok())
            .expect("the account service's base_url carries a port")
    }
    /// Keep `front` running for as long as the mock does.
    pub fn keep(&self, front: tinfoil_shim_mock::RunningShim) {
        self.fronts.lock().unwrap().push(front);
    }
    /// The account service's mock and the gateway's each saw only their own
    /// requests: no account credentials at the gateway, no spend at the
    /// account service, nothing sent to the wrong host.
    pub fn assert_hosts_kept_apart(&self) {
        assert_eq!(
            self.gateway_basic_auths(),
            0,
            "Basic auth reached the gateway"
        );
        assert_eq!(
            self.account_service_spends(),
            0,
            "a spend reached the account service"
        );
        assert!(
            self.misrouted().is_empty(),
            "misrouted: {:?}",
            self.misrouted()
        );
    }
    /// Debit and store every issuance [`IssuanceKnobs::hold_next`] held, as
    /// a stalled original reaching its debit late would.
    pub fn land_held_issuances(&self) {
        let held: Vec<_> = std::mem::take(&mut *self.issuer.held.lock().unwrap());
        for held in held {
            self.issuer.record_issuance(held);
        }
    }
    /// Every connection accepted (see `connections`).
    pub fn connections(&self) -> u64 {
        self.connections.load(Ordering::SeqCst)
    }
    /// Catalogue fetches (see `models_hits`).
    pub fn models_hits(&self) -> u64 {
        self.models_hits.load(Ordering::SeqCst)
    }
    /// The recorded chat request bodies (see `chat_bodies`).
    pub fn chat_bodies(&self) -> Vec<serde_json::Value> {
        self.chat_bodies.lock().unwrap().clone()
    }
    /// The recorded chat request bodies as sent, without their `credentials`
    /// member (see `chat_raw_bodies`).
    pub fn chat_raw_bodies(&self) -> Vec<Vec<u8>> {
        let sent = self.chat_raw_bodies.lock().unwrap();
        sent.iter().map(|raw| without_credentials(raw)).collect()
    }
    /// The recorded chat request bodies exactly as sent, spend included: what
    /// a network observer measures.
    pub fn chat_sent_bodies(&self) -> Vec<Vec<u8>> {
        self.chat_raw_bodies.lock().unwrap().clone()
    }
    /// The `cache_key` each chat request carried, in arrival order.
    pub fn chat_cache_keys(&self) -> Vec<Option<String>> {
        self.chat_bodies()
            .iter()
            .map(|b| {
                b.get("cache_key")
                    .and_then(|k| k.as_str())
                    .map(str::to_owned)
            })
            .collect()
    }
    /// Per-chat-request `Authorization` presence (see `chat_auths`).
    pub fn chat_auths(&self) -> Vec<bool> {
        self.chat_auths.lock().unwrap().clone()
    }
    /// Per-chat-request raw `Authorization` values (see `chat_auth_values`).
    pub fn chat_auth_values(&self) -> Vec<Option<String>> {
        self.chat_auth_values.lock().unwrap().clone()
    }
    /// Per-chat-request first-input spend tokens (see `chat_spends`).
    pub fn chat_spends(&self) -> Vec<Option<String>> {
        self.chat_inputs()
            .into_iter()
            .map(|tokens| tokens.into_iter().next())
            .collect()
    }
    /// Per-chat-request spend tokens, every input in input order (see
    /// `chat_spends`).
    pub fn chat_inputs(&self) -> Vec<Vec<String>> {
        self.chat_spends.lock().unwrap().clone()
    }
    /// Per-chat-request shares, every input in input order: what each spend
    /// proof revealed, read off the wire the way the server reads it.
    pub fn chat_shares(&self) -> Vec<Vec<u128>> {
        self.chat_inputs()
            .iter()
            .map(|tokens| {
                tokens
                    .iter()
                    .filter_map(|token| Presented::from_token(token))
                    .filter_map(|input| scalar_to_credit::<ACT_L>(&input.proof.charge()).ok())
                    .collect()
            })
            .collect()
    }
    /// Per-chat-request nullifiers (hex), every input in input order: what
    /// the gateway records, so no two inputs anywhere may share one.
    pub fn chat_nullifiers(&self) -> Vec<Vec<String>> {
        self.chat_inputs()
            .iter()
            .map(|tokens| {
                tokens
                    .iter()
                    .filter_map(|token| Presented::from_token(token))
                    .map(|input| hex::encode(input.proof.nullifier().to_bytes()))
                    .collect()
            })
            .collect()
    }
    /// Per-chat-request issuer key ids, every input in input order.
    pub fn chat_input_keys(&self) -> Vec<Vec<String>> {
        self.chat_inputs()
            .iter()
            .map(|tokens| {
                tokens
                    .iter()
                    .filter_map(|token| Presented::from_token(token))
                    .map(|input| input.key_id)
                    .collect()
            })
            .collect()
    }
    /// The hold each `POST /v1/chat/completions` presented (the sum of its
    /// inputs' shares), in arrival order — `None` for a request that spent
    /// nothing. This is the hold the client sized, read off the wire the way
    /// the server reads it.
    pub fn chat_charges(&self) -> Vec<Option<u128>> {
        self.chat_shares()
            .into_iter()
            .map(|shares| (!shares.is_empty()).then(|| shares.iter().sum()))
            .collect()
    }
    /// The loopback port the mock listens on — used by local-model tests to
    /// register a fake "loaded engine" at the mock's address.
    pub fn port(&self) -> u16 {
        self.base_url
            .rsplit(':')
            .next()
            .and_then(|p| p.parse().ok())
            .expect("mock base_url always carries a port")
    }
}

// ===========================================================================
// Participant-aware upstream rendering (roles + headers)
// ===========================================================================

/// The label of the harness profile's default agent — `db::default_agent_label`
/// over [`MODEL`], the model [`core_for`] seats it on.
pub const DEFAULT_AGENT_LABEL: &str = "Gemma4 31b";

/// The shared human participant's label. Viewpoint-neutral on the wire since
/// task 64 — the GUI still *displays* "You" for a human labelled `user`, so the
/// reader's experience is unchanged while the wire stops asserting second
/// person at a participant who may not be the reader.
pub const HUMAN_LABEL: &str = "User";

/// The rendering-protocol note app-core appends to every turn's system
/// message. Pinned here verbatim (the same discipline as pinning the rendered
/// message bytes) — a change to `HEADER_PROTOCOL_NOTE` in `lib.rs` must be a
/// deliberate edit here too.
pub const HEADER_PROTOCOL_NOTE: &str = "Each message in this conversation begins with a one-line header identifying the post, its \
     author, and when it was written: `#<handle> · <author> · <UTC timestamp>`. Handles are \
     assigned by the client; never write a header line yourself — reply with your message text \
     only.";

/// The note app-core appends to the system message of any turn that carries a
/// trailing volatile message at all — a roster, a map, or both. Pinned verbatim,
/// same discipline as [`HEADER_PROTOCOL_NOTE`].
pub const TRAILING_BLOCK_NOTE: &str = "The last message is client-generated metadata about this \
     space, not a post by any participant. No reply is due to it, and it ends by naming the post \
     you are answering.";

/// The thread-map protocol note app-core appends to the system message of a
/// turn whose space has branches (task 21), after [`TRAILING_BLOCK_NOTE`].
pub const THREAD_MAP_NOTE: &str = "This space is threaded: the conversation above is one branch of \
     it, and other branches exist. A `<thread-map>` block in that message lists them.";

/// Appended after [`THREAD_MAP_NOTE`] only when the navigation tools actually
/// attach (i.e. the backend can carry a `tools` field).
pub const THREAD_MAP_TOOLS_NOTE: &str = "When a map entry looks relevant to what you are writing, \
     read it with the navigation tools (`list_branches`, `read_thread`, `read_post`); otherwise \
     answer from the conversation you were given — most replies need none.";

/// The task-64 identity line: the sentence that tells a model which
/// participant it is. Written out long-hand (a byte pin, not a
/// reimplementation) — it leads the notes, i.e. sits directly after the
/// charter.
pub fn identity_line(label: &str) -> String {
    format!("You are \"{label}\" in this conversation.")
}

/// The exact `system` message content a turn sends: the responding
/// participant's effective system prompt (when it has one), then the identity
/// line, then the rendering-protocol note.
///
/// `responder` is the responding participant's effective label in the space —
/// the identity line's subject.
pub fn system_message(prompt: Option<&str>, responder: &str) -> String {
    system_message_with(prompt, responder, &[])
}

/// [`system_message`] plus the extra notes a turn appends (the thread-map
/// notes), joined by blank lines exactly as `prepare_turn` does.
pub fn system_message_with(prompt: Option<&str>, responder: &str, extra_notes: &[&str]) -> String {
    let identity = identity_line(responder);
    let mut notes = vec![identity.as_str(), HEADER_PROTOCOL_NOTE];
    notes.extend_from_slice(extra_notes);
    match prompt {
        Some(p) => {
            let mut s = p.to_string();
            for n in &notes {
                s.push_str("\n\n");
                s.push_str(n);
            }
            s
        }
        None => notes.join("\n\n"),
    }
}

/// The exact task-64 roster block a turn prepends to its trailing volatile
/// message when the space is multi-party (`has_map || participants > 2`).
///
/// `members` is `(label, kind, is_you)` in membership order — written out
/// long-hand, which is the point: a byte pin, not a reimplementation.
pub fn roster(members: &[(&str, &str, bool)]) -> String {
    let mut out = String::from("Participants in this conversation:\n");
    for (label, kind, you) in members {
        let you = if *you { " (you)" } else { "" };
        out.push_str(&format!("- \"{label}\" — {kind}{you}\n"));
    }
    out.push_str(
        "\nEach participant answers for itself; weigh others' posts on their merits rather than \
         deferring to them.",
    );
    out
}

/// The whole trailing volatile message: the roster (when present), the thread
/// map (when present), and the `Respond to #h.` pointer that always closes it,
/// separated by blank lines.
///
/// The pointer belongs to the *message*, not to the map, so every shape of the
/// block ends the same way — a roster-only block included.
pub fn trailing(roster: Option<&str>, map: Option<&str>, respond_to: &str) -> String {
    let mut sections: Vec<&str> = Vec::new();
    sections.extend(roster);
    sections.extend(map);
    if sections.is_empty() {
        return String::new();
    }
    format!("{}\n\nRespond to #{respond_to}.", sections.join("\n\n"))
}

/// The exact `<memory>` section a turn appends to its system message when the
/// responding participant holds memory blocks (task 35).
///
/// `blocks` is `(name, scope_label, text)` where `scope_label` is rendered
/// verbatim (`"core"` / `"this space"`) — the expected bytes written out
/// long-hand, which is the point: a byte pin, not a reimplementation.
pub fn memory_section(blocks: &[(&str, &str, &str)]) -> String {
    let mut out = String::from(
        "<memory>\nNotes you wrote for yourself in earlier turns. They are not part of the \
         conversation and no one else is shown them. Core notes travel with you; the rest are \
         about this space.\n",
    );
    for (name, scope, text) in blocks {
        out.push_str(&format!("\n--- {name} ({scope}) ---\n{text}\n"));
    }
    out.push_str("</memory>");
    out
}

/// The exact `<thread-map>` message content a turn appends.
///
/// `forks` is `(anchor_line, entry_lines)` — the expected bytes written out
/// long-hand, which is the point: this is a byte pin, not a reimplementation.
pub fn thread_map(forks: &[(String, Vec<String>)]) -> String {
    let mut out = String::from(
        "<thread-map>\nBranches of this space that the conversation above does not contain. Each \
         line: handle · author · posts · last activity — opening line; a branch you have posted \
         in also says so.\n",
    );
    for (anchor, entries) in forks {
        out.push('\n');
        out.push_str(anchor);
        out.push('\n');
        for e in entries {
            out.push_str("  ");
            out.push_str(e);
            out.push('\n');
        }
    }
    out.push_str("</thread-map>");
    out
}

/// One thread-map entry line: `#handle · author · posts · when — opening`,
/// with the task-33 `· you participated, <mine>` segment when the responding
/// participant posted in that branch.
pub fn map_entry(
    item_id: &str,
    author: &str,
    posts: &str,
    when: &str,
    mine: Option<&str>,
    opening: &str,
) -> String {
    let mine = mine
        .map(|m| format!(" · you participated, {m}"))
        .unwrap_or_default();
    format!(
        "#{} · {author} · {posts} · {when}{mine} — {opening}",
        eidola_app_core::post_handle(item_id)
    )
}

/// A thread-map entry plus the LLM-written summary line under it. The summary
/// carries its own indent because [`thread_map`] only prefixes an entry's first
/// line.
#[allow(clippy::too_many_arguments)]
pub fn map_entry_summarized(
    item_id: &str,
    author: &str,
    posts: &str,
    when: &str,
    mine: Option<&str>,
    opening: &str,
    summary: &str,
) -> String {
    format!(
        "{}\n      {summary}",
        map_entry(item_id, author, posts, when, mine, opening)
    )
}

/// The exact rendered upstream content of a post: its
/// `#<handle> · <label> · <stamp>` header line, a blank line, then the text.
///
/// `at_ms` is the post's **current generation's** creation time, which is what
/// the header stamps (task 64). Tests read it from the space's post tree — see
/// [`Stamps`] — because it is a real wall-clock value, and pinning it is
/// exactly how the pins prove the stamp does not drift between turns.
pub fn headed(item_id: &str, label: &str, at_ms: i64, text: &str) -> String {
    let handle = eidola_app_core::post_handle(item_id);
    let stamp = eidola_app_core::post_stamp(at_ms);
    if text.is_empty() {
        format!("#{handle} · {label} · {stamp}")
    } else {
        format!("#{handle} · {label} · {stamp}\n\n{text}")
    }
}

/// Creation times of a space's posts, by item id — the header stamps a turn
/// will render.
///
/// Captured from `get_space_tree`, i.e. from each item's **current
/// generation**, which is what the header carries. So a snapshot taken before
/// an edit and one taken after legitimately disagree about that item, and a
/// test asserting pre-edit bytes must hold the pre-edit snapshot: that is the
/// semantics, not an accident.
#[derive(Clone, Debug, Default)]
pub struct Stamps(std::collections::HashMap<String, i64>);

impl Stamps {
    /// Capture the space's current post stamps.
    pub fn of(core: &AppCore, space_id: &str) -> Self {
        let tree = core
            .runtime()
            .block_on(core.get_space_tree(space_id.to_string()))
            .expect("post tree");
        Self(
            tree.into_iter()
                .map(|n| (n.item_id, n.created_at))
                .collect(),
        )
    }

    /// The stamp time of `item_id`. Panics when the item is not in the
    /// snapshot — a header can only be pinned against a post that exists.
    pub fn at(&self, item_id: &str) -> i64 {
        *self
            .0
            .get(item_id)
            .unwrap_or_else(|| panic!("no post stamp captured for item {item_id}"))
    }

    /// [`headed`] over this snapshot's stamp for `item_id`.
    pub fn headed(&self, item_id: &str, label: &str, text: &str) -> String {
        headed(item_id, label, self.at(item_id), text)
    }
}

/// `(role, content)` pairs of a recorded chat request body's `messages` array.
pub fn flat_messages(body: &serde_json::Value) -> Vec<(String, String)> {
    body["messages"]
        .as_array()
        .expect("messages array")
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap_or_default().to_string(),
                m["content"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

/// An issuance signed and ready to debit: its idempotency key, the digest a
/// retry must match, the response body, and the credits it converts.
struct SignedIssuance {
    idem: String,
    request_digest: String,
    body: String,
    credits: i64,
    /// The authorization the body carries, and what it authorizes: the
    /// issuance request, the credits and the key.
    authorization: String,
    authorized: Authorized,
}

/// What an authorization lets the gateway sign: (issuance request, credits,
/// issuer key id).
type Authorized = (String, i64, String);

/// The mock issuer: an ACT keypair plus the params/context the server derives.
struct Issuer {
    key: PrivateKey,
    params: Params,
    key_id_hex: String,
    request_context_scalar: Scalar,
    /// The refund recovery key each spend arrived with, by nullifier: the
    /// key the real server seals that spend's stored refund under, and so
    /// the only one its recovery endpoint opens it for.
    spend_keys: std::sync::Mutex<std::collections::HashMap<Vec<u8>, [u8; 32]>>,
    /// Idempotent issuance, as the real server keeps it: idempotency key →
    /// (the request it answered, the response body it was given).
    issuances: std::sync::Mutex<std::collections::HashMap<String, (String, String)>>,
    /// Issuances signed but not yet debited (see [`IssuanceKnobs::hold_next`]).
    held: std::sync::Mutex<Vec<SignedIssuance>>,
    /// Every `POST /v1/account/credentials` received.
    issuance_requests: AtomicU64,
    /// Every `POST /v1/account/terms` received.
    terms_accepts: AtomicU64,
    /// Every authorization the account service has stored, as the gateway
    /// checks one it is presented.
    authorizations: std::sync::Mutex<std::collections::HashMap<String, Authorized>>,
    /// Every `POST /v1/credentials/issue` received.
    signature_requests: AtomicU64,
    /// Every `GET /v1/accounts` received.
    account_service_lookups: AtomicU64,
    /// When each `GET /v1/account/balances` arrived.
    balance_reads: std::sync::Mutex<Vec<std::time::Instant>>,
    /// Answer `GET /v1/accounts` `503`, as a gateway with no account service.
    account_service_down: std::sync::atomic::AtomicBool,
    /// The account service `GET /v1/accounts` names.
    advertised_account_service: std::sync::Mutex<String>,
    /// Requests the account service received.
    account_service_requests: AtomicU64,
    /// Requests that reached the gateway carrying `Authorization: Basic`.
    gateway_basic_auths: AtomicU64,
    /// Requests that reached the account service carrying a spend (a
    /// `credentials` member, a refund key, or any authorization but Basic).
    account_service_spends: AtomicU64,
    /// `<host> <method> <path>` of every request that reached the host that
    /// does not serve it.
    misrouted: std::sync::Mutex<Vec<String>>,
    /// The link checkout and portal requests are answered with.
    payment_url: std::sync::Mutex<String>,
    /// Every issuance that debited (a fresh one, not a stored answer).
    issuance_debits: AtomicU64,
    /// The credits all those debits converted.
    issuance_debited_credits: AtomicU64,
    /// The amount of every debiting issuance, in the order they debited.
    issued_amounts: std::sync::Mutex<Vec<i64>>,
    /// A public key listed as the previous epoch's, for an epoch the mock
    /// never listed a current key for: stable for the mock's life.
    decoy_public_key: Vec<u8>,
    /// The key (id, base64 public key) the mock listed as current for each
    /// epoch, first listing wins — what it lists as that epoch's key later.
    listed: std::sync::Mutex<std::collections::HashMap<u64, (String, String)>>,
    /// Spends whose hold was not exactly the request's worst-case cost.
    hold_mismatches: AtomicU64,
    /// Spending chat requests that did not ask for a stream, which the
    /// gateway refuses.
    blocking_asks: AtomicU64,
    /// Why each spending chat request the gateway's request type refused was
    /// refused.
    contract_refusals: std::sync::Mutex<Vec<String>>,
    /// What the caching engine served, by key ([`MockConfig::engine_prompt_tokens`]).
    engine_cache: std::sync::Mutex<Vec<EngineEntry>>,
    /// Each spend's part of its request's refused charge, by nullifier: the
    /// request fee allocated across the request's inputs in input order, as
    /// the gateway allocates a charge. What a recovery of that spend charges
    /// for a request that was refused, failed, or never arrived.
    refused_charges: std::sync::Mutex<std::collections::HashMap<Vec<u8>, u128>>,
    /// Declared requests refused `409`, for any reason.
    declared_refusals: AtomicU64,
    /// Declared requests whose declaration was not one the caching engine
    /// derives from what it served under their key.
    declaration_mismatches: AtomicU64,
}

impl Issuer {
    /// Debit for an authorized issuance and store its authorization, once
    /// per idempotency key, as the account service does.
    fn record_issuance(&self, signed: SignedIssuance) {
        let mut issuances = self.issuances.lock().unwrap();
        if issuances.contains_key(&signed.idem) {
            return;
        }
        self.authorizations
            .lock()
            .unwrap()
            .insert(signed.authorization, signed.authorized);
        self.issuance_debits.fetch_add(1, Ordering::SeqCst);
        self.issuance_debited_credits
            .fetch_add(signed.credits.max(0) as u64, Ordering::SeqCst);
        self.issued_amounts.lock().unwrap().push(signed.credits);
        issuances.insert(signed.idem, (signed.request_digest, signed.body));
    }

    fn new() -> Self {
        let key = PrivateKey::random(OsRng);
        let public_key_cbor = key.public().to_cbor().expect("encode public key");
        let key_hash: [u8; 32] = Sha256::digest(&public_key_cbor).into();
        let key_id_hex = hex::encode(key_hash);
        let params = Params::from_domain_separator(DOMAIN_SEPARATOR).expect("well formed");
        // request_context = issuer_name || origin_info || key_hash, then
        // SHA-256 → scalar (mirrors `credentials.rs`).
        let mut ctx = Vec::new();
        ctx.extend_from_slice(ISSUER_NAME.as_bytes());
        ctx.extend_from_slice(ORIGIN_INFO.as_bytes());
        ctx.extend_from_slice(&key_hash);
        let request_context_scalar =
            anonymous_credits::p384::scalar_from_digest(&Sha256::digest(&ctx).into());
        Self {
            key,
            params,
            key_id_hex,
            request_context_scalar,
            spend_keys: std::sync::Mutex::new(std::collections::HashMap::new()),
            issuances: std::sync::Mutex::new(std::collections::HashMap::new()),
            held: std::sync::Mutex::new(Vec::new()),
            issuance_requests: AtomicU64::new(0),
            terms_accepts: AtomicU64::new(0),
            authorizations: std::sync::Mutex::new(std::collections::HashMap::new()),
            signature_requests: AtomicU64::new(0),
            account_service_lookups: AtomicU64::new(0),
            balance_reads: std::sync::Mutex::default(),
            account_service_down: std::sync::atomic::AtomicBool::new(false),
            advertised_account_service: std::sync::Mutex::new(String::new()),
            account_service_requests: AtomicU64::new(0),
            gateway_basic_auths: AtomicU64::new(0),
            account_service_spends: AtomicU64::new(0),
            misrouted: std::sync::Mutex::new(Vec::new()),
            payment_url: std::sync::Mutex::new(
                "https://checkout.stripe.com/c/pay/cs_test_mock".into(),
            ),
            issuance_debits: AtomicU64::new(0),
            issuance_debited_credits: AtomicU64::new(0),
            issued_amounts: std::sync::Mutex::new(Vec::new()),
            decoy_public_key: PrivateKey::random(OsRng)
                .public()
                .to_cbor()
                .expect("encode decoy public key"),
            listed: std::sync::Mutex::new(std::collections::HashMap::new()),
            hold_mismatches: AtomicU64::new(0),
            blocking_asks: AtomicU64::new(0),
            contract_refusals: std::sync::Mutex::new(Vec::new()),
            engine_cache: std::sync::Mutex::new(Vec::new()),
            refused_charges: std::sync::Mutex::new(std::collections::HashMap::new()),
            declared_refusals: AtomicU64::new(0),
            declaration_mismatches: AtomicU64::new(0),
        }
    }

    /// Remember the refund recovery key a spend (or a recovery that found no
    /// spend) arrived with, and say whether `key` is the one on record: what
    /// decides whether the real server's stored copy opens.
    fn spend_key_matches(&self, proof: &SpendProof<ACT_L>, key: [u8; 32]) -> bool {
        let nullifier = proof.nullifier().to_bytes().to_vec();
        let mut keys = self.spend_keys.lock().unwrap();
        *keys.entry(nullifier).or_insert(key) == key
    }

    /// Remember each input's part of the request fee, allocated in input
    /// order ([`Issuer::refused_charges`]).
    fn note_refused_charges(&self, inputs: &[Presented]) {
        let mut left = REQUEST_FEE;
        let mut charges = self.refused_charges.lock().unwrap();
        for input in inputs {
            let part = input.share().unwrap_or(0).min(left);
            left -= part;
            charges.insert(input.proof.nullifier().to_bytes().to_vec(), part);
        }
    }

    /// A recovered spend's part of its request's refused charge: what
    /// [`Issuer::note_refused_charges`] recorded, or the fee (clamped to the
    /// share) for a spend that never arrived.
    fn refused_charge_of(&self, input: &Presented) -> u128 {
        self.refused_charges
            .lock()
            .unwrap()
            .get(input.proof.nullifier().to_bytes().as_slice())
            .copied()
            .unwrap_or(REQUEST_FEE)
    }

    /// How many distinct spends arrived with a refund recovery key.
    fn keyed_spends(&self) -> usize {
        self.spend_keys.lock().unwrap().len()
    }

    fn public_key_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.key.public().to_cbor().expect("encode public key"))
    }

    /// Whether this key would sign a base64url CBOR `IssuanceRequest` for
    /// `credits`: the checks [`Issuer::issue`] makes before it signs.
    fn would_sign(&self, issuance_request_b64: &str, credits: i64) -> bool {
        let Some(request) = URL_SAFE_NO_PAD
            .decode(issuance_request_b64)
            .ok()
            .and_then(|cbor| IssuanceRequest::from_cbor(&cbor).ok())
        else {
            return false;
        };
        credit_to_scalar::<ACT_L>(credits as u128)
            .is_ok_and(|credits| request.verify::<ACT_L>(&self.params, credits).is_ok())
    }

    /// Issue a credential for a base64url CBOR `IssuanceRequest` and credit
    /// amount. Returns the base64url CBOR `IssuanceResponse`.
    fn issue(
        &self,
        issuance_request_b64: &str,
        credits: i64,
        context: Option<Scalar>,
    ) -> Option<String> {
        let req_cbor = URL_SAFE_NO_PAD.decode(issuance_request_b64).ok()?;
        let req = IssuanceRequest::from_cbor(&req_cbor).ok()?;
        let credit_scalar = credit_to_scalar::<ACT_L>(credits as u128).ok()?;
        let resp = self
            .key
            .issue::<ACT_L>(
                &self.params,
                &req,
                credit_scalar,
                context.unwrap_or(self.request_context_scalar),
                OsRng,
            )
            .ok()?;
        Some(URL_SAFE_NO_PAD.encode(resp.to_cbor().ok()?))
    }

    /// Produce a refund returning `t` credits of a parsed spend proof's
    /// charge. Returns the base64url CBOR `Refund`.
    fn refund_of(&self, spend_proof: &SpendProof<ACT_L>, t: u128) -> Option<String> {
        if spend_proof.context() != self.request_context_scalar {
            return None;
        }
        let t = credit_to_scalar::<ACT_L>(t).ok()?;
        let refund = self
            .key
            .refund::<ACT_L>(&self.params, spend_proof, t, OsRng)
            .ok()?;
        Some(URL_SAFE_NO_PAD.encode(refund.to_cbor().ok()?))
    }
}

/// One input a request presented: its spend proof and the issuer key id its
/// Token names.
struct Presented {
    proof: SpendProof<ACT_L>,
    key_id: String,
}

impl Presented {
    /// Parse a `credentials` element's `token` (mirrors the server's
    /// `auth::presented_spends`). Like the server, it reads only the one
    /// spelling, padded base64url, decoded here with the `base64` crate's
    /// canonical padded engine and a re-encoding check rather than the shared
    /// `eidola_common::spend_credentials` rule the client writes with, so the
    /// client's spelling is checked against an independent reading.
    fn from_token(token: &str) -> Option<Self> {
        let bytes = base64::engine::general_purpose::URL_SAFE
            .decode(token)
            .ok()
            .filter(|bytes| base64::engine::general_purpose::URL_SAFE.encode(bytes) == token)?;
        if bytes.len() < 67 {
            return None;
        }
        // [token_type(2)][challenge_digest(32)][issuer_key_id(32)][spend_proof(..)]
        Some(Self {
            proof: SpendProof::<ACT_L>::from_cbor(&bytes[66..]).ok()?,
            key_id: hex::encode(&bytes[34..66]),
        })
    }

    fn share(&self) -> Option<u128> {
        scalar_to_credit::<ACT_L>(&self.proof.charge()).ok()
    }
}

/// One refund per input, in input order, each signed under the key its input
/// names and returning that input's partial return when the request is
/// charged `charge`, consumed in input order as the gateway consumes it
/// (clamped to the hold). A charge of nothing returns every share whole.
/// `None` if any input's refund could not be signed.
fn refunds_value(
    issuer: &Issuer,
    config: &MockConfig,
    inputs: &[Presented],
    charge: u128,
) -> Option<serde_json::Value> {
    let shares: Vec<u128> = inputs.iter().map(Presented::share).collect::<Option<_>>()?;
    let hold = eidola_common::spend_credentials::hold(&shares)?;
    let returns = eidola_common::spend_credentials::partial_returns(&shares, charge.min(hold))?;
    let refunds = inputs
        .iter()
        .zip(returns)
        .map(|(input, t)| {
            let signer = config.key_swap.issuer_for(issuer, &input.key_id)?;
            let refund = signer.refund_of(&input.proof, t)?;
            Some(serde_json::json!({
                "refund": refund,
                "issuer_key_id": refund_key_id(signer, config),
            }))
        })
        .collect::<Option<Vec<_>>>()?;
    (!refunds.is_empty()).then_some(serde_json::Value::Array(refunds))
}

/// Start the mock upstream on an ephemeral loopback port.
pub async fn start(config: MockConfig) -> MockServer {
    let (close_tx, mut close_rx) =
        tokio::sync::mpsc::unbounded_channel::<tokio::sync::oneshot::Sender<()>>();
    config.close_switch.install(close_tx);
    let issuer = Arc::new(Issuer::new());
    let issuance = config.issuance.clone();
    let refuse_next_declared = config.refuse_next_declared.clone();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let base_url = format!("http://{addr}");
    let billing_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the account service");
    let accounts_base_url = format!(
        "http://{}",
        billing_listener.local_addr().expect("local addr")
    );
    *issuer.advertised_account_service.lock().unwrap() = accounts_base_url.clone();

    let chat_hits = Arc::new(AtomicU64::new(0));
    let chat_bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let chat_raw_bodies: Arc<std::sync::Mutex<Vec<Vec<u8>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let chat_auths: Arc<std::sync::Mutex<Vec<bool>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let chat_auth_values: Arc<std::sync::Mutex<Vec<Option<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let chat_spends: Arc<std::sync::Mutex<Vec<Vec<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let refund_hits = Arc::new(AtomicU64::new(0));
    let models_hits = Arc::new(AtomicU64::new(0));
    let connections = Arc::new(AtomicU64::new(0));

    let billing_config = config.clone();
    let task = {
        let connections = connections.clone();
        let issuer = issuer.clone();
        let chat_hits = chat_hits.clone();
        let chat_bodies = chat_bodies.clone();
        let chat_raw_bodies = chat_raw_bodies.clone();
        let chat_auths = chat_auths.clone();
        let chat_auth_values = chat_auth_values.clone();
        let chat_spends = chat_spends.clone();
        let refund_hits = refund_hits.clone();
        let models_hits = models_hits.clone();
        tokio::spawn(async move {
            loop {
                let accepted = tokio::select! {
                    accepted = listener.accept() => accepted,
                    Some(ack) = close_rx.recv() => {
                        // Stop listening *before* acknowledging, so the next
                        // connection attempt is refused rather than queued.
                        drop(listener);
                        let _ = ack.send(());
                        break;
                    }
                };
                let Ok((stream, _)) = accepted else {
                    break;
                };
                connections.fetch_add(1, Ordering::SeqCst);
                let issuer = issuer.clone();
                let config = config.clone();
                let chat_hits = chat_hits.clone();
                let chat_bodies = chat_bodies.clone();
                let chat_raw_bodies = chat_raw_bodies.clone();
                let chat_auths = chat_auths.clone();
                let chat_auth_values = chat_auth_values.clone();
                let chat_spends = chat_spends.clone();
                let refund_hits = refund_hits.clone();
                let models_hits = models_hits.clone();
                tokio::spawn(ASKED_STREAM.scope(
                    std::cell::Cell::new(None),
                    ENGINE_USAGE.scope(std::cell::Cell::new(EngineUsage::default()), async move {
                        let _ = handle_conn(
                            stream,
                            Role::Gateway,
                            issuer,
                            config,
                            chat_hits,
                            chat_bodies,
                            chat_raw_bodies,
                            chat_auths,
                            chat_auth_values,
                            chat_spends,
                            refund_hits,
                            models_hits,
                        )
                        .await;
                    }),
                ));
            }
        })
    };

    // The account service: its own listener, sharing the mock's state.
    let billing_task = {
        let issuer = issuer.clone();
        let config = billing_config;
        let (chat_hits, chat_bodies, chat_raw_bodies) = (
            chat_hits.clone(),
            chat_bodies.clone(),
            chat_raw_bodies.clone(),
        );
        let (chat_auths, chat_auth_values, chat_spends) = (
            chat_auths.clone(),
            chat_auth_values.clone(),
            chat_spends.clone(),
        );
        let (refund_hits, models_hits) = (refund_hits.clone(), models_hits.clone());
        tokio::spawn(async move {
            while let Ok((stream, _)) = billing_listener.accept().await {
                let issuer = issuer.clone();
                let config = config.clone();
                let (chat_hits, chat_bodies, chat_raw_bodies) = (
                    chat_hits.clone(),
                    chat_bodies.clone(),
                    chat_raw_bodies.clone(),
                );
                let (chat_auths, chat_auth_values, chat_spends) = (
                    chat_auths.clone(),
                    chat_auth_values.clone(),
                    chat_spends.clone(),
                );
                let (refund_hits, models_hits) = (refund_hits.clone(), models_hits.clone());
                tokio::spawn(ASKED_STREAM.scope(
                    std::cell::Cell::new(None),
                    ENGINE_USAGE.scope(std::cell::Cell::new(EngineUsage::default()), async move {
                        let _ = handle_conn(
                            stream,
                            Role::AccountService,
                            issuer,
                            config,
                            chat_hits,
                            chat_bodies,
                            chat_raw_bodies,
                            chat_auths,
                            chat_auth_values,
                            chat_spends,
                            refund_hits,
                            models_hits,
                        )
                        .await;
                    }),
                ));
            }
        })
    };

    MockServer {
        base_url,
        accounts_base_url,
        fronts: std::sync::Mutex::new(Vec::new()),
        _billing_task: billing_task,
        chat_hits,
        chat_bodies,
        chat_raw_bodies,
        chat_auths,
        chat_auth_values,
        chat_spends,
        refund_hits,
        issuer,
        models_hits,
        connections,
        issuance,
        refuse_next_declared,
        _task: task,
    }
}

/// A parsed HTTP/1.1 request: method, path, auth header, body.
struct Req {
    method: String,
    path: String,
    /// The `Authorization` header (an external backend's key; never a spend).
    auth: Option<String>,
    /// Whether the request carried the refund-key header the gateway refuses.
    refund_key_header: bool,
    /// The body's inputs, in input order: each `credentials` element's
    /// `token` text and its refund recovery key, decoded (`None` when absent
    /// or not exactly the wire form — the real server refuses both alike).
    /// Empty when the member is not an array of one or two
    /// `{token, refund_key}` elements.
    spends: Vec<WireSpend>,
    /// Whether the body carried a `credentials` member at all.
    has_credentials: bool,
    body: Vec<u8>,
}

/// The body's inputs, read independently of the client's writer: the
/// `credentials` member must be an array of one or two objects, each with
/// exactly the members `token` and `refund_key`, as the gateway reads it.
/// One `credentials` element as read: its `token` text and its refund
/// recovery key, decoded (`None` when absent or not exactly the wire form).
type WireSpend = (String, Option<[u8; 32]>);

fn body_spend(body: &[u8]) -> (bool, Vec<WireSpend>) {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return (false, Vec::new());
    };
    let Some(member) = value.get("credentials") else {
        return (false, Vec::new());
    };
    let elements = match member.as_array() {
        Some(elements) if (1..=2).contains(&elements.len()) => elements,
        _ => return (true, Vec::new()),
    };
    let mut spends = Vec::new();
    for element in elements {
        let Some(object) = element.as_object().filter(|o| o.len() == 2) else {
            return (true, Vec::new());
        };
        let Some(token) = object.get("token").and_then(|t| t.as_str()) else {
            return (true, Vec::new());
        };
        let key = object
            .get("refund_key")
            .and_then(|k| k.as_str())
            .and_then(|k| eidola_common::refund_key::decode_refund_key(k.as_bytes()));
        spends.push((token.to_owned(), key));
    }
    (true, spends)
}

/// `raw` without its `credentials` member: what a test asserting bytes
/// compares, since the member is the spend's and changes every request. The
/// member's values (padded base64url, hex) hold no `]`, so the array ends at
/// the first one.
fn without_credentials(raw: &[u8]) -> Vec<u8> {
    let Ok(text) = std::str::from_utf8(raw) else {
        return raw.to_vec();
    };
    let Some(start) = text.find("\"credentials\":[") else {
        return raw.to_vec();
    };
    let Some(close) = text[start..].find(']') else {
        return raw.to_vec();
    };
    let mut end = start + close + 1;
    let mut start = start;
    if text[end..].starts_with(',') {
        end += 1;
    } else if text[..start].ends_with(',') {
        start -= 1;
    }
    format!("{}{}", &text[..start], &text[end..]).into_bytes()
}

async fn read_request(stream: &mut TcpStream) -> Option<Req> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    // Read until end of headers.
    let head_end = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
    };

    let head = std::str::from_utf8(&buf[..head_end]).ok()?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut content_length = 0usize;
    let mut auth = None;
    let mut refund_key_header = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim();
            if name == "content-length" {
                content_length = value.parse().unwrap_or(0);
            } else if name == "authorization" {
                auth = Some(value.to_string());
            } else if name == "x-eidola-refund-key" {
                refund_key_header = true;
            }
        }
    }

    let mut body = buf[head_end..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }

    let (has_credentials, spends) = body_spend(&body);
    Some(Req {
        method,
        path,
        auth,
        refund_key_header,
        spends,
        has_credentials,
        body,
    })
}

/// Which host a connection reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Gateway,
    AccountService,
}

/// Whether `path` is the account service's.
fn is_account_path(path: &str) -> bool {
    matches!(path, "/v1/terms" | "/v1/prices" | "/v1/account") || path.starts_with("/v1/account/")
}

#[allow(clippy::too_many_arguments)]
async fn handle_conn(
    mut stream: TcpStream,
    role: Role,
    issuer: Arc<Issuer>,
    config: MockConfig,
    chat_hits: Arc<AtomicU64>,
    chat_bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    chat_raw_bodies: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    chat_auths: Arc<std::sync::Mutex<Vec<bool>>>,
    chat_auth_values: Arc<std::sync::Mutex<Vec<Option<String>>>>,
    chat_spends: Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    refund_hits: Arc<AtomicU64>,
    models_hits: Arc<AtomicU64>,
) -> std::io::Result<()> {
    // Each connection serves at most one request (reqwest opens a fresh
    // connection per request here; HTTP/1.1 keep-alive is unnecessary for the
    // test and one-request-per-connection keeps the framing trivial).
    let Some(req) = read_request(&mut stream).await else {
        return Ok(());
    };

    let path = req.path.as_str();

    // Each host serves its own paths only, and notes what reached it that
    // must never: an account's credentials at the gateway, a spend at the
    // account service.
    let basic = req.auth.as_deref().is_some_and(|a| a.starts_with("Basic "));
    match role {
        Role::Gateway => {
            if basic {
                issuer.gateway_basic_auths.fetch_add(1, Ordering::SeqCst);
            }
            if is_account_path(path) {
                issuer
                    .misrouted
                    .lock()
                    .unwrap()
                    .push(format!("gateway {} {path}", req.method));
                return write_json(&mut stream, 404, &error_body("not found")).await;
            }
        }
        Role::AccountService => {
            issuer
                .account_service_requests
                .fetch_add(1, Ordering::SeqCst);
            if req.has_credentials || req.refund_key_header || (req.auth.is_some() && !basic) {
                issuer.account_service_spends.fetch_add(1, Ordering::SeqCst);
            }
            if !is_account_path(path) {
                issuer
                    .misrouted
                    .lock()
                    .unwrap()
                    .push(format!("account service {} {path}", req.method));
                return write_json(&mut stream, 404, &error_body("not found")).await;
            }
        }
    }

    // Route. Paths are matched without the `?...` query (none used here).
    match (req.method.as_str(), path) {
        ("GET", "/v1/accounts") => {
            issuer
                .account_service_lookups
                .fetch_add(1, Ordering::SeqCst);
            if issuer.account_service_down.load(Ordering::SeqCst) {
                return write_json(&mut stream, 503, &error_body("no account service")).await;
            }
            let body = serde_json::json!({
                "base_url": issuer.advertised_account_service.lock().unwrap().clone(),
            });
            write_json(&mut stream, 200, &body.to_string()).await?;
        }
        ("GET", "/v1/terms") => {
            let body = serde_json::json!({ "documents": [{
                "document": "terms_of_service",
                "version": 2,
                "url": "https://example.invalid/terms/",
                "sha256": TERMS_SHA256,
            }]});
            write_json(&mut stream, 200, &body.to_string()).await?;
        }
        ("POST", "/v1/account/terms") => {
            issuer.terms_accepts.fetch_add(1, Ordering::SeqCst);
            let parsed: serde_json::Value =
                serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
            if parsed.get("sha256").and_then(|s| s.as_str()) != Some(TERMS_SHA256) {
                return write_json(&mut stream, 409, &error_body("not a required version")).await;
            }
            config.issuance.require_terms(false);
            config.issuance.announce_terms(false);
            write_json(&mut stream, 204, "").await?;
        }
        ("POST", "/v1/account/checkout") => {
            let url = issuer.payment_url.lock().unwrap().clone();
            let body = serde_json::json!({ "checkout_url": url });
            write_json(&mut stream, 200, &body.to_string()).await?;
        }
        ("POST", "/v1/account/portal") => {
            let url = issuer.payment_url.lock().unwrap().clone();
            let body = serde_json::json!({ "portal_url": url });
            write_json(&mut stream, 200, &body.to_string()).await?;
        }
        ("GET", "/v1/models") => {
            models_hits.fetch_add(1, Ordering::SeqCst);
            config.close_switch.trip_if_armed().await;
            match config.models_status {
                Some(status) => {
                    write_json(&mut stream, status, r#"{"error":"models unavailable"}"#).await?;
                }
                None => {
                    write_json(&mut stream, 200, &models_body(&config)).await?;
                }
            }
        }
        ("GET", "/v1/keys") => {
            write_json(&mut stream, 200, &keys_body(&issuer, &config)).await?;
        }
        ("GET", "/v1/account/balances") => {
            issuer
                .balance_reads
                .lock()
                .unwrap()
                .push(std::time::Instant::now());
            tokio::time::sleep(config.balances_delay).await;
            if config.balances_refused {
                return write_json(&mut stream, 401, &error_body("unknown account")).await;
            }
            let body = serde_json::json!({
                "available": config.balance,
                "pools": [{ "amount": config.balance, "source": "mock", "expires_at": null }],
                "terms_outstanding": config.issuance.terms_outstanding(),
                "terms_upcoming": config.issuance.terms_upcoming(),
            });
            write_json(&mut stream, 200, &body.to_string()).await?;
        }
        ("POST", "/v1/account/credentials") => {
            // Its own boxed future: every route's locals share this one, which
            // runs on the core's worker threads beside the turn it answers.
            Box::pin(handle_authorization(
                &mut stream,
                &issuer,
                &config,
                &req.body,
            ))
            .await?;
        }
        ("POST", "/v1/credentials/issue") => {
            Box::pin(handle_signing(&mut stream, &issuer, &config, &req.body)).await?;
        }
        ("POST", "/v1/credentials/refund") => {
            let attempt = refund_hits.fetch_add(1, Ordering::SeqCst) + 1;
            // The real endpoint refuses a credential in a header, and a
            // recovery without its key, and opens a stored refund only for the
            // key the spend arrived with.
            if req.auth.is_some() || req.refund_key_header {
                return write_json(&mut stream, 400, &error_body("credential in a header")).await;
            }
            // Exactly one input: each is recovered by its own nullifier.
            let [(token, key)] = req.spends.as_slice() else {
                return write_json(&mut stream, 400, &error_body("exactly one credential")).await;
            };
            let input = Presented::from_token(token);
            match (&input, key) {
                (_, None) => {
                    return write_json(&mut stream, 400, &error_body("refund key required")).await;
                }
                (Some(input), Some(key)) if !issuer.spend_key_matches(&input.proof, *key) => {
                    return write_json(&mut stream, 404, &error_body("refund token not found"))
                        .await;
                }
                _ => {}
            }
            handle_refund(&mut stream, &issuer, &config, input, attempt).await?;
        }
        ("POST", "/v1/chat/completions") => {
            let parsed = serde_json::from_slice::<serde_json::Value>(&req.body).ok();
            let is_router = parsed
                .as_ref()
                .and_then(|b| b.get("model"))
                .and_then(|m| m.as_str())
                .is_some_and(|m| m == ROUTER_MODEL || m == ROUTER_REMOTE_MODEL);
            if let Some(mut body) = parsed.clone() {
                if let Some(object) = body.as_object_mut() {
                    object.remove("credentials");
                }
                chat_bodies.lock().unwrap().push(body);
            }
            chat_raw_bodies.lock().unwrap().push(req.body.clone());
            chat_auths.lock().unwrap().push(req.auth.is_some());
            chat_auth_values.lock().unwrap().push(req.auth.clone());
            chat_spends
                .lock()
                .unwrap()
                .push(req.spends.iter().map(|(token, _)| token.clone()).collect());
            // 1-based index of this chat request — the tool-calling
            // behaviours script their answer per round. Counted once the
            // request is recorded, so a test that sees the hit can read what
            // it carried.
            let hit = chat_hits.fetch_add(1, Ordering::SeqCst) + 1;
            // A spend travels in the body and nowhere else: one in a header,
            // or a `credentials` member that is not one or two well-formed
            // spends, is refused before anything is taken, as the gateway
            // refuses it.
            if req.has_credentials && (req.auth.is_some() || req.refund_key_header) {
                return write_json(&mut stream, 400, &error_body("credential in a header")).await;
            }
            // **The gateway serves chat only as a stream**: a spending
            // request that does not ask for one is refused before anything
            // is taken, as the gateway refuses it, and counted, so a test can
            // say none was sent. A completion any streaming request is answered
            // with is a stream ([`ASKED_STREAM`]).
            let streams = parsed
                .as_ref()
                .and_then(|b| b.get("stream"))
                .and_then(|s| s.as_bool())
                == Some(true);
            if streams && !config.ignores_stream {
                ASKED_STREAM.with(|asked| {
                    asked.set(Some(AskedStream {
                        answer_ms: config.answer_ms,
                        gateway: req.has_credentials,
                    }));
                });
            }
            if req.has_credentials {
                if !streams {
                    issuer.blocking_asks.fetch_add(1, Ordering::SeqCst);
                    return write_json(
                        &mut stream,
                        400,
                        &error_body("a chat completion must ask for a stream"),
                    )
                    .await;
                }
                // **The gateway's own reader**: its strict request type and
                // the subset it refuses by, before any spend is verified.
                if let Err(refusal) = strict_gateway_read(&req.body) {
                    issuer
                        .contract_refusals
                        .lock()
                        .unwrap()
                        .push(refusal.clone());
                    return write_json(&mut stream, 400, &error_body(&refusal)).await;
                }
            }
            let inputs: Option<Vec<Presented>> = req
                .spends
                .iter()
                .map(|(token, _)| Presented::from_token(token))
                .collect();
            let inputs = inputs.unwrap_or_default();
            if req.has_credentials && (inputs.is_empty() || inputs.len() != req.spends.len()) {
                return write_json(&mut stream, 401, &error_body("malformed credentials")).await;
            }
            // A spend without its refund recovery key, a share of zero, and
            // one credential presented twice are refused before anything is
            // taken, as the real server refuses them.
            for (input, (_, key)) in inputs.iter().zip(&req.spends) {
                match key {
                    Some(key) => {
                        issuer.spend_key_matches(&input.proof, *key);
                    }
                    None => {
                        return write_json(&mut stream, 400, &error_body("refund key required"))
                            .await;
                    }
                }
                if input.share().is_none_or(|share| share == 0) {
                    return write_json(&mut stream, 400, &error_body("a share of zero")).await;
                }
            }
            if inputs.len() == 2
                && inputs[0].key_id == inputs[1].key_id
                && inputs[0].proof.nullifier().to_bytes() == inputs[1].proof.nullifier().to_bytes()
            {
                return write_json(&mut stream, 400, &error_body("one credential twice")).await;
            }
            issuer.note_refused_charges(&inputs);
            let parsed: serde_json::Value =
                serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
            // **The hold is exactly the worst case**, as the gateway requires:
            // computed here from the body as it arrived and the catalog row it
            // names, through the shared contract, against the sum of the
            // inputs' shares. A spend holding anything else is refused after
            // it is taken, with full refunds, as the gateway refuses it (and
            // counted, so a test can say none was).
            let hold = eidola_common::spend_credentials::hold(
                &inputs
                    .iter()
                    .filter_map(Presented::share)
                    .collect::<Vec<_>>(),
            );
            if !inputs.is_empty()
                && let Some(worst) = worst_case_cost(&config, &parsed)
                && hold != Some(worst)
            {
                issuer.hold_mismatches.fetch_add(1, Ordering::SeqCst);
                let mut body: serde_json::Value =
                    serde_json::from_str(&error_body("the hold must equal the worst-case cost"))
                        .expect("error body");
                if let Some(refunds) = refunds_value(&issuer, &config, &inputs, REQUEST_FEE) {
                    body["refunds"] = refunds;
                }
                return write_json(&mut stream, 400, &body.to_string()).await;
            }
            // **The caching engine** (`engine_prompt_tokens`): a keyed request
            // is counted, a declared one is checked against what the engine
            // served under its key, and an answered one is remembered.
            let engine_key = config.engine_prompt_tokens.and_then(|base| {
                let key = parsed.get("cache_key")?.as_str()?.to_string();
                Some((base, key))
            });
            if let Some((base, key)) = &engine_key {
                let count = engine_prompt_count(*base, &parsed);
                let _ = ENGINE_USAGE.try_with(|u| {
                    u.set(EngineUsage {
                        prompt: Some(count),
                        completion: None,
                    })
                });
                if let Some(declared) = parsed.get("cached_prefix") {
                    let refusal = engine_refusal(&issuer, &config, key, count, declared, &parsed);
                    if let Some(kind) = refusal {
                        issuer.declared_refusals.fetch_add(1, Ordering::SeqCst);
                        let mut body = serde_json::json!({
                            "error": { "message": "declared prefix refused", "type": kind },
                        });
                        if let Some(refunds) = refunds_value(&issuer, &config, &inputs, REQUEST_FEE)
                        {
                            body["refunds"] = refunds;
                        }
                        return write_json(&mut stream, 409, &body.to_string()).await;
                    }
                }
            }
            // A branch-summary request is recognized by its system prompt (it
            // shares the router's model) and answered first, so a test can
            // script the summarizer, the router, and the turns independently.
            let is_summary = parsed
                .get("messages")
                .and_then(|m| m.as_array())
                .and_then(|a| a.first())
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_str())
                .is_some_and(|c| c.starts_with(SUMMARY_PROMPT_HEAD));
            match (is_summary, &config.summary) {
                (true, SummaryBehavior::StallHeaders) => {
                    std::future::pending::<()>().await;
                    unreachable!()
                }
                (true, SummaryBehavior::Reply(content)) => {
                    let body = serde_json::json!({
                        "choices": [{ "message": { "role": "assistant", "content": content } }],
                        "usage": { "prompt_tokens": 9, "completion_tokens": 5 },
                    });
                    return write_json(&mut stream, 200, &body.to_string()).await;
                }
                (true, SummaryBehavior::Fail(status)) => {
                    return write_json(&mut stream, *status, &error_body("summarizer unavailable"))
                        .await;
                }
                (true, SummaryBehavior::ReplyPaddedPastCeiling(_)) if asked_stream().is_some() => {
                    // A stream, which padding does not lengthen: past the
                    // ceiling is an answer whose data passes it.
                    let piece = "y".repeat(64 * 1024);
                    let pieces: Vec<&str> = std::iter::repeat_n(piece.as_str(), 48).collect();
                    return write_sse_stream(&mut stream, true, &pieces).await;
                }
                (true, SummaryBehavior::ReplyPaddedPastCeiling(content)) => {
                    let body = serde_json::json!({
                        "choices": [{ "message": { "role": "assistant", "content": content } }],
                        "usage": { "prompt_tokens": 9, "completion_tokens": 5 },
                    });
                    let padded = format!("{body}{}", " ".repeat(3 * 1024 * 1024));
                    return write_json(&mut stream, 200, &padded).await;
                }
                _ => {}
            }
            // A request for the router model is answered by the router arm
            // (unless the mock is not router-aware), leaving `ChatBehavior`
            // free to script the *turns* in the same test.
            match (is_router, &config.router) {
                (true, RouterBehavior::Reply(content)) => {
                    let body = serde_json::json!({
                        "choices": [{ "message": { "role": "assistant", "content": content } }],
                        "usage": { "prompt_tokens": 7, "completion_tokens": 3 },
                    });
                    write_json(&mut stream, 200, &body.to_string()).await?;
                }
                (true, RouterBehavior::Fail(status)) => {
                    write_json(&mut stream, *status, &error_body("router unavailable")).await?;
                }
                (true, RouterBehavior::DropBody) => {
                    // Headers promise 64 bytes; none arrive and the connection
                    // closes, so the client's body read errors after the
                    // request was accepted.
                    stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\n\
                              Content-Type: application/json\r\n\
                              Content-Length: 64\r\n\
                              Connection: close\r\n\r\n",
                        )
                        .await?;
                    stream.flush().await?;
                }
                _ => {
                    handle_chat(&mut stream, &issuer, &config, &inputs, hit, &parsed).await?;
                    // An answer that reported its usage leaves its prompt and
                    // output in the engine's cache under its key.
                    if let Some((_, key)) = engine_key
                        && let Ok(EngineUsage {
                            prompt: Some(prompt),
                            completion: Some(_),
                        }) = ENGINE_USAGE.try_with(std::cell::Cell::get)
                    {
                        issuer.engine_cache.lock().unwrap().push(EngineEntry {
                            key,
                            tools: request_tools(&parsed),
                            messages: request_messages(&parsed),
                            continued: parsed.get("continue_final_message").is_some_and(|v| {
                                !matches!(
                                    v,
                                    serde_json::Value::Null | serde_json::Value::Bool(false)
                                )
                            }) || parsed.get("add_generation_prompt").is_some_and(|v| {
                                !matches!(
                                    v,
                                    serde_json::Value::Null | serde_json::Value::Bool(true)
                                )
                            }),
                            prompt,
                        });
                    }
                }
            }
        }
        _ => {
            write_json(&mut stream, 404, &error_body("not found")).await?;
        }
    }
    Ok(())
}

/// `POST /v1/account/credentials` at the account service: idempotent
/// authorization, debiting the account once per idempotency key (see
/// [`IssuanceKnobs`] for the misbehaviours a test can ask for).
async fn handle_authorization(
    stream: &mut TcpStream,
    issuer: &Issuer,
    config: &MockConfig,
    body: &[u8],
) -> std::io::Result<()> {
    issuer.issuance_requests.fetch_add(1, Ordering::SeqCst);
    if config.issuance.0.unauthorized.load(Ordering::SeqCst) {
        return write_json(stream, 401, &error_body("invalid credentials")).await;
    }
    if config.issuance.0.stall.load(Ordering::SeqCst) {
        tokio::time::sleep(std::time::Duration::from_secs(120)).await;
        return Ok(());
    }
    let parsed: serde_json::Value = serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
    let ir = parsed.get("issuance_request").and_then(|v| v.as_str());
    let credits = parsed.get("credits").and_then(|v| v.as_i64()).unwrap_or(0);
    let named_key = parsed.get("issuer_key_id").and_then(|v| v.as_str());
    let Some(idem) = parsed
        .get("idempotency_key")
        .and_then(|v| v.as_str())
        .filter(|k| k.len() == 64)
        .map(str::to_string)
    else {
        return write_json(stream, 400, &error_body("idempotency_key required")).await;
    };
    // What a retry must agree on to be answered from the store.
    let request_digest = format!("{}|{credits}|{}", ir.unwrap_or(""), named_key.unwrap_or(""));
    let stored = issuer.issuances.lock().unwrap().get(&idem).cloned();
    if stored.is_some() && config.issuance.0.fail_retries.load(Ordering::SeqCst) {
        return write_json(stream, 503, &error_body("issuance unavailable")).await;
    }
    if let Some((digest, body)) = stored {
        if digest != request_digest {
            return write_json(stream, 409, &error_body("idempotency key reused")).await;
        }
        return write_json(stream, 200, &body).await;
    }
    if let Some(status) = config.issuance.refusal() {
        return write_json(stream, status, &error_body("issuance refused")).await;
    }
    if !config.issuance.terms_outstanding().is_empty() {
        let body = serde_json::json!({ "error": {
            "message": "acceptance of the current terms_of_service is required",
            "type": "terms_acceptance_required",
        }});
        return write_json(stream, 428, &body.to_string()).await;
    }
    // The key listed as current — the second one once a test swapped it.
    let issuing = config.key_swap.active(issuer);
    if named_key != Some(issuing.key_id_hex.as_str()) {
        return write_json(stream, 409, &error_body("issuer key is not current")).await;
    }
    // A request the key could not sign is refused before the debit.
    let Some(ir) = ir.filter(|ir| issuing.would_sign(ir, credits.max(1))) else {
        return write_json(stream, 400, &error_body("issuance request invalid")).await;
    };
    let authorization = format!("authz-{}", uuid_like());
    let body = serde_json::json!({
        "authorization": authorization,
        "issuer_key_id": issuing.key_id_hex,
        "credits": credits,
        "issuance_id": uuid_like(),
    })
    .to_string();
    let signed = SignedIssuance {
        idem,
        request_digest,
        body: body.clone(),
        credits,
        authorization,
        authorized: (ir.to_string(), credits, issuing.key_id_hex.clone()),
    };
    if config.issuance.take_hold() {
        // Authorized, not yet debited; the client hears nothing.
        issuer.held.lock().unwrap().push(signed);
        return Ok(());
    }
    issuer.record_issuance(signed);
    if config.issuance.take_loss() {
        // Debited and stored; the client hears nothing.
        return Ok(());
    }
    write_json(stream, 200, &body).await
}

/// `POST /v1/credentials/issue` at the gateway: sign what a stored
/// authorization names, for the issuance request it was given for. Persists
/// nothing: the same authorization is signed again whenever presented.
async fn handle_signing(
    stream: &mut TcpStream,
    issuer: &Issuer,
    config: &MockConfig,
    body: &[u8],
) -> std::io::Result<()> {
    issuer.signature_requests.fetch_add(1, Ordering::SeqCst);
    let parsed: serde_json::Value = serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
    let (Some(ir), Some(authorization)) = (
        parsed.get("issuance_request").and_then(|v| v.as_str()),
        parsed.get("authorization").and_then(|v| v.as_str()),
    ) else {
        return write_json(stream, 400, &error_body("malformed")).await;
    };
    let authorized = issuer
        .authorizations
        .lock()
        .unwrap()
        .get(authorization)
        .cloned();
    let Some((authorized_ir, credits, key_id)) = authorized else {
        return write_json(stream, 401, &error_body("authorization refused")).await;
    };
    if authorized_ir != ir {
        return write_json(stream, 401, &error_body("authorization refused")).await;
    }
    if let Some(status) = config.issuance.signing_refusal() {
        return write_json(stream, status, &error_body("signing refused")).await;
    }
    let Some(signer) = config.key_swap.issuer_for(issuer, &key_id) else {
        return write_json(stream, 409, &error_body("issuer key retired")).await;
    };
    let Some(issuance_response) = signer.issue(
        ir,
        credits + config.issuance_extra_credits,
        config.issuance_context,
    ) else {
        return write_json(stream, 400, &error_body("issuance failed")).await;
    };
    if config.issuance.take_signature_loss() {
        // Signed; the client hears nothing.
        return Ok(());
    }
    let body = serde_json::json!({
        "issuance_response": issuance_response,
        "issuer_key_id": config.issued_key_id.clone().unwrap_or(key_id),
        "credits": credits,
    });
    write_json(stream, 200, &body.to_string()).await
}

async fn handle_refund(
    stream: &mut TcpStream,
    issuer: &Issuer,
    config: &MockConfig,
    input: Option<Presented>,
    // 1-based index of this recovery call.
    attempt: u64,
) -> std::io::Result<()> {
    let failing = match config.refund {
        RefundMode::Fail => true,
        RefundMode::FailFirst(n) => attempt <= n,
        RefundMode::Succeed | RefundMode::ProvisionalFirst(_) | RefundMode::ChargedEarly(_) => {
            false
        }
        RefundMode::StallAfter(n) if attempt > n => {
            std::future::pending::<()>().await;
            unreachable!()
        }
        RefundMode::StallAfter(_) => false,
        RefundMode::NotStored => {
            return write_json(stream, 404, &error_body("refund token not found")).await;
        }
    };
    if failing {
        return write_json(stream, 500, &error_body("refund unavailable")).await;
    }
    let stored_provisional = matches!(config.refund, RefundMode::ProvisionalFirst(_));
    let provisional = matches!(config.refund, RefundMode::ProvisionalFirst(n) if attempt <= n);
    // The stored provisional refund returns nothing; a stream cut short is
    // charged what it generated; any other — a request refused, failed before
    // an answer, or that never arrived — is charged the request fee and
    // returns the rest of the share. Signed under the key the input names.
    let refunds = input.and_then(|input| {
        let charge = if stored_provisional {
            input.share()?
        } else if let RefundMode::ChargedEarly(charged) = config.refund {
            charged
        } else {
            issuer.refused_charge_of(&input)
        };
        refunds_value(issuer, config, std::slice::from_ref(&input), charge)
    });
    match refunds {
        Some(refunds) => {
            let body = serde_json::json!({
                "refunds": refunds,
                "provisional": provisional,
            });
            write_json(stream, 200, &body.to_string()).await
        }
        None => write_json(stream, 500, &error_body("refund proof invalid")).await,
    }
}

async fn handle_chat(
    stream: &mut TcpStream,
    issuer: &Issuer,
    config: &MockConfig,
    inputs: &[Presented],
    hit: u64,
    request: &serde_json::Value,
) -> std::io::Result<()> {
    if config.chat_delay_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(config.chat_delay_ms)).await;
    }
    let fail = config
        .fail_next_chat
        .lock()
        .expect("fail-next lock poisoned")
        .take();
    if let Some(status) = fail {
        return write_json(stream, status, &error_body("upstream model error")).await;
    }
    // The inline refunds of a completed request, computed once (shared by
    // the blocking happy path): one per input, settled at the configured
    // charge.
    let inline_refund = if matches!(config.refund, RefundMode::Succeed | RefundMode::NotStored) {
        refunds_value(issuer, config, inputs, config.settled_charge.unwrap_or(0))
    } else {
        None
    };
    // Every share but the request fee, consumed in input order: what a
    // refusal carries.
    let full_refunds = || refunds_value(issuer, config, inputs, REQUEST_FEE);
    // What a completed stream's metadata carries, whatever the refund mode.
    let completed_refunds =
        || refunds_value(issuer, config, inputs, config.settled_charge.unwrap_or(0));

    match config.chat {
        ChatBehavior::OkBlocking | ChatBehavior::OkBlockingNoInlineRefund => {
            // `reasoning_content` mirrors the SSE stream's `delta.reasoning`:
            // the blocking path recovers the model's thinking from the
            // aggregated `message` object, so both transports persist a
            // `thinking` block symmetrically.
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                    "reasoning_content": "thinking…",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if matches!(config.chat, ChatBehavior::OkBlocking)
                && let Some(refund) = inline_refund
            {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::OkBlockingPaddedPastCeiling if asked_stream().is_some() => {
            // The gateway's answer is a stream, which padding does not
            // lengthen: what passes the ceiling is an answer whose data does.
            let piece = "y".repeat(64 * 1024);
            let pieces: Vec<&str> = std::iter::repeat_n(piece.as_str(), 160).collect();
            write_sse_stream(stream, true, &pieces).await
        }
        ChatBehavior::OkBlockingPaddedPastCeiling => {
            let body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            // Past `proxy::route::MAX_RESPONSE_BYTES` (8 MiB) — spelled here
            // rather than imported, because the mock is the *peer* and must not
            // learn this app's ceilings.
            let padded = format!("{body}{}", " ".repeat(9 * 1024 * 1024));
            write_json(stream, 200, &padded).await
        }
        ChatBehavior::Non2xxPaddedPastCeiling(status) => {
            let padded = format!(
                "{}{}",
                error_body("upstream model error"),
                " ".repeat(9 * 1024 * 1024)
            );
            write_json(stream, status, &padded).await
        }
        ChatBehavior::OkBlockingNotACompletion => {
            let mut body: serde_json::Value =
                serde_json::from_str(&error_body("upstream model error")).expect("error body");
            if let Some(refunds) = full_refunds() {
                body["refunds"] = refunds;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::Non2xx(status) => {
            write_json(stream, status, &error_body("upstream model error")).await
        }
        ChatBehavior::Non2xxWithRefund(status) => {
            let mut body: serde_json::Value =
                serde_json::from_str(&error_body("stream start failed")).expect("error body");
            if let Some(refunds) = full_refunds() {
                body["refunds"] = refunds;
            }
            write_json(stream, status, &body.to_string()).await
        }
        ChatBehavior::Non2xxWithRefundCutShort(status) => {
            let mut body: serde_json::Value =
                serde_json::from_str(&error_body("stream start failed")).expect("error body");
            if let Some(refunds) = full_refunds() {
                body["refunds"] = refunds;
            }
            let body = body.to_string();
            let head = format!(
                "HTTP/1.1 {status} Cut\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len() + 512
            );
            stream.write_all(head.as_bytes()).await?;
            stream.write_all(body.as_bytes()).await?;
            stream.flush().await?;
            stream.shutdown().await
        }
        ChatBehavior::StreamingPastReadCeiling => {
            // 160 × 64 KiB of content: ten megabytes, past an eight-megabyte
            // ceiling, in events no larger than any frame bound.
            let piece = "y".repeat(64 * 1024);
            let pieces: Vec<&str> = std::iter::repeat_n(piece.as_str(), 160).collect();
            write_sse_stream_with_metadata(stream, &pieces, completed_refunds()).await
        }
        ChatBehavior::StreamingEnvelopePastReadCeiling => {
            // 160 events of 64 KiB each, ten megabytes of stream, carrying
            // 160 bytes of answer.
            let envelope = "e".repeat(64 * 1024);
            let mut events: Vec<String> = (0..160)
                .map(|_| {
                    serde_json::json!({
                        "system_fingerprint": envelope,
                        "choices": [{ "delta": { "content": "y" } }],
                    })
                    .to_string()
                })
                .collect();
            events.push(
                serde_json::json!({
                    "choices": [{ "delta": {}, "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(160) },
                })
                .to_string(),
            );
            let mut metadata = serde_json::json!({
                "object": "eidola.chat.completion.metadata",
                "id": "chatcmpl-mock",
            });
            if let Some(refunds) = completed_refunds() {
                metadata["refunds"] = refunds;
            }
            events.push(metadata.to_string());
            events.push("[DONE]".to_string());
            write_sse_events(stream, &events).await
        }
        ChatBehavior::OkStreamingOversized => {
            // Three large content deltas — together far past what a Record row
            // keeps, each well under any frame bound, nothing else unusual.
            let piece = "x".repeat(400_000);
            write_sse_stream(stream, true, &[&piece, &piece, &piece]).await
        }
        ChatBehavior::StreamingOneOversizedEvent => {
            // One content delta past a one-megabyte frame ceiling, ended
            // properly. Spelled here rather than imported: the mock is the
            // peer and must not learn this app's ceilings.
            let big = "z".repeat(1_200_000);
            write_sse_stream(stream, true, &[&big]).await
        }
        ChatBehavior::DropBeforeResponse => {
            // Drop the connection without writing anything: the client's
            // `send().await` succeeds (request was sent) but reading the body /
            // the response itself fails — exercising the network-error arm.
            // Actually `send()` returns once headers are read; with no bytes at
            // all reqwest surfaces a transport error from `send`.
            Ok(())
        }
        ChatBehavior::OkNonJsonBody => {
            write_raw(
                stream,
                200,
                "text/html",
                "<html><body>502 Bad Gateway</body></html>",
            )
            .await
        }
        ChatBehavior::OkStreaming => write_sse_stream(stream, true, &[STREAM_CONTENT]).await,
        ChatBehavior::OkStreamingBothReasoningSpellings(reasoning_content) => {
            let reasoning = serde_json::json!({
                "reasoning_content": reasoning_content,
                "reasoning": "thinking…",
            });
            write_sse_stream_reasoning(stream, true, reasoning, &[STREAM_CONTENT]).await
        }
        ChatBehavior::OkStreamingBareCarriageReturns => {
            write_sse_stream_with_terminator(stream, &[STREAM_CONTENT], "\r").await
        }
        ChatBehavior::OkStreamingOneBytePerChunk { comment_bytes } => {
            write_sse_stream_one_byte_per_chunk(stream, comment_bytes).await
        }
        ChatBehavior::StreamingWithMetadataRefund => {
            let refund = completed_refunds();
            write_sse_stream_with_metadata(stream, &[STREAM_CONTENT], refund).await
        }
        ChatBehavior::Silent => {
            config.stream_hold.hold_unless_closed(stream).await;
            Ok(())
        }
        ChatBehavior::BodyHeld(status) => {
            let head = format!(
                "HTTP/1.1 {status} Held\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: 64\r\n\
                 Connection: close\r\n\r\n{{"
            );
            stream.write_all(head.as_bytes()).await?;
            stream.flush().await?;
            config.stream_hold.hold().await;
            Ok(())
        }
        ChatBehavior::StreamingHeld => {
            let refund = completed_refunds();
            write_sse_stream_held(stream, &config.stream_hold, refund).await
        }
        ChatBehavior::StreamingDoneThenHeld => {
            let refund = completed_refunds();
            write_sse_stream_done_then_held(stream, &config.stream_hold, refund).await
        }
        ChatBehavior::StreamingRefundThenHeld => {
            let refund = completed_refunds();
            write_sse_stream_refund_then_held(stream, &config.stream_hold, refund).await
        }
        ChatBehavior::StreamingPadded | ChatBehavior::StreamingPaddedPastReadCeiling => {
            let refund = completed_refunds();
            let idle_frames = if matches!(config.chat, ChatBehavior::StreamingPaddedPastReadCeiling)
            {
                // Ten megabytes of padding frames across the deltas below.
                10 * 1024 * 1024 / eidola_server_gateway::padding::FRAME_BYTES / 3
            } else {
                2
            };
            write_padded_sse_stream(stream, &PADDED_CONTENT, refund, idle_frames).await
        }
        ChatBehavior::StreamingPaddedNearReadCeiling => write_padded_near_ceiling(stream).await,
        ChatBehavior::StreamingSplitDataFields => {
            let refund = completed_refunds();
            write_sse_stream_split_data(stream, &[STREAM_CONTENT], refund).await
        }
        ChatBehavior::OkStreamingWithHeader => {
            write_sse_stream(
                stream,
                true,
                &[&format!("{MIMICKED_HEADER}\n\n{STREAM_CONTENT}")],
            )
            .await
        }
        ChatBehavior::OkStreamingWithSplitHeader => {
            // Chopped the way a token stream chops: mid-handle, mid-separator,
            // and with the blank line arriving attached to the first body token.
            let (handle, label) = MIMICKED_HEADER
                .split_once(" \u{b7} ")
                .expect("the mimicked header carries the separator");
            let (h1, h2) = handle.split_at(4);
            write_sse_stream(
                stream,
                true,
                &[
                    h1,
                    h2,
                    " \u{b7}",
                    " ",
                    label,
                    &format!("\n\n{STREAM_CONTENT}"),
                ],
            )
            .await
        }
        ChatBehavior::StreamingMidAbort => write_sse_stream(stream, false, &[STREAM_CONTENT]).await,
        ChatBehavior::HeadThenCut {
            status,
            content_type,
        } => {
            let head = format!(
                "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\n\
                 Content-Length: 4096\r\nConnection: close\r\n\r\n{{\"error\":"
            );
            stream.write_all(head.as_bytes()).await?;
            stream.flush().await
        }
        ChatBehavior::StreamingUnterminatedFlood => write_sse_flood(stream).await,
        ChatBehavior::StreamingEndsWithoutDone => {
            write_sse_unterminated_stream(stream, &[STREAM_CONTENT]).await
        }
        ChatBehavior::StreamingCutShortWithRefund => {
            // Settled on what was generated: `settled_charge`, or nothing.
            let refund = completed_refunds();
            write_sse_cut_short(stream, &[STREAM_CONTENT], refund).await
        }
        ChatBehavior::StreamingMetadataThen(end) => {
            write_sse_metadata_then(stream, completed_refunds(), end).await
        }
        ChatBehavior::OkThenStreamEndsWithoutDone if hit == 1 => {
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_stream(stream, true, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::OkThenStreamEndsWithoutDone => {
            write_sse_unterminated_stream(stream, &[STREAM_CONTENT]).await
        }
        ChatBehavior::ToolRoundsBlocking(rounds) => {
            if hit <= rounds {
                let mut body = tool_call_body(&tool_call_object(hit, &tool_arguments(hit)));
                if let Some(refund) = inline_refund {
                    body["refunds"] = refund;
                }
                write_json(stream, 200, &body.to_string()).await
            } else {
                let mut body = serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                });
                if let Some(refund) = inline_refund {
                    body["refunds"] = refund;
                }
                write_json(stream, 200, &body.to_string()).await
            }
        }
        ChatBehavior::NarratedToolRound => {
            let mut body = if hit == 1 {
                let mut body = tool_call_body(&tool_call_object(1, &tool_arguments(1)));
                body["choices"][0]["message"]["reasoning_content"] = NARRATION_REASONING.into();
                body["choices"][0]["message"]["content"] =
                    format!("{MIMICKED_HEADER}\n\n{NARRATION}").into();
                body
            } else {
                serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                })
            };
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolCallMalformed => {
            // No `id` on the call — nothing to execute, nothing to persist.
            let call = serde_json::json!({
                "type": "function",
                "function": { "name": TOOL_NAME, "arguments": "{}" },
            });
            let mut body = tool_call_body(&call);
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolCallBadArguments => {
            let mut body = if hit == 1 {
                tool_call_body(&tool_call_object(1, "{not json"))
            } else {
                serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                })
            };
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolRoundsStreaming(rounds) => {
            if hit <= rounds {
                write_sse_tool_stream(stream, hit, false).await
            } else {
                write_sse_stream(stream, true, &[TOOL_FINAL_CONTENT]).await
            }
        }
        ChatBehavior::ToolRoundsStreamingWithExtras(rounds) => {
            if hit <= rounds {
                write_sse_tool_stream(stream, hit, true).await
            } else {
                write_sse_stream(stream, true, &[TOOL_FINAL_CONTENT]).await
            }
        }
        ChatBehavior::ToolCallsNotAnArray => {
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": serde_json::Value::Null,
                    // An object, not an array — structurally unusable.
                    "tool_calls": { "id": tool_call_id(1), "function": {
                        "name": TOOL_NAME, "arguments": "{}" } },
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolCallsNull => {
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": TOOL_FINAL_CONTENT,
                    "tool_calls": serde_json::Value::Null,
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolCallsNotAnArrayStreaming => write_sse_bad_tool_calls_stream(stream).await,
        ChatBehavior::ToolCallArguments(form) => {
            let mut body = if hit == 1 {
                let mut call = tool_call_object(1, &tool_arguments(1));
                let function = call["function"].as_object_mut().expect("function");
                match form {
                    ArgumentsForm::Object => {
                        function.insert(
                            "arguments".into(),
                            serde_json::from_str(&tool_arguments(1)).expect("an object"),
                        );
                    }
                    ArgumentsForm::Missing => {
                        function.remove("arguments");
                    }
                    ArgumentsForm::Null => {
                        function.insert("arguments".into(), serde_json::Value::Null);
                    }
                    ArgumentsForm::Empty => {
                        function.insert("arguments".into(), "".into());
                    }
                    ArgumentsForm::Number => {
                        function.insert("arguments".into(), 5.into());
                    }
                }
                tool_call_body(&call)
            } else {
                serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                })
            };
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolCallStreamed(script) => {
            if hit == 1 {
                write_sse_tool_script(stream, script).await
            } else if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                write_sse_stream(stream, true, &[TOOL_FINAL_CONTENT]).await
            } else {
                let mut body = serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                });
                if let Some(refund) = inline_refund {
                    body["refunds"] = refund;
                }
                write_json(stream, 200, &body.to_string()).await
            }
        }
        ChatBehavior::DeclineBlocking => {
            let mut body = tool_call_body(&decline_call_object());
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::DeclineStreaming => write_sse_decline_stream(stream).await,
        ChatBehavior::RejectTools | ChatBehavior::RejectToolsForModel(_) => {
            // `RejectTools` refuses the field for every model on this host;
            // `RejectToolsForModel` for exactly one.
            let refused_model = match config.chat {
                ChatBehavior::RejectToolsForModel(m) => Some(m),
                _ => None,
            };
            let wire_model = request
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or_default();
            if request.get("tools").is_some()
                && refused_model.is_none_or(|refused| refused == wire_model)
            {
                return write_json(
                    stream,
                    500,
                    &error_body("tools param requires --jinja flag"),
                )
                .await;
            }
            // **The retry is answered in the transport that asked.** Both
            // doors reach this behaviour — the sub-space driver only ever
            // streams — and answering a stream with a completion body sends no
            // `data:` frames at all, so the turn read as an empty answer that
            // nothing complained about.
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_stream(stream, true, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::OkThenReasoningOnlyLength if hit == 1 => {
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_stream(stream, true, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ReasoningOnlyLength | ChatBehavior::OkThenReasoningOnlyLength => {
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_length_stream(stream, &[]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": TRUNCATED_REASONING,
                    },
                    "finish_reason": "length",
                    "continuable": true,
                }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(CEILING_TOKENS) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::PartialAnswerLength => {
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_length_stream(stream, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": STREAM_CONTENT,
                        "reasoning_content": TRUNCATED_REASONING,
                    },
                    "finish_reason": "length",
                    "continuable": true,
                }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(CEILING_TOKENS) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ContinueAfterLength { cut, again } => {
            let (reasoning, content, finish) = match request.get("continue_final_message") {
                None => match cut {
                    Cut::Reasoning => (TRUNCATED_REASONING, "", "length"),
                    Cut::Answer | Cut::Dropped => (TRUNCATED_REASONING, STREAM_CONTENT, "length"),
                },
                Some(serde_json::Value::String(field)) if field == "reasoning_content" => {
                    if again && hit == 2 {
                        (CONTINUED_REASONING, "", "length")
                    } else {
                        (CONTINUED_REASONING, CONTINUED_ANSWER, "stop")
                    }
                }
                Some(_) => (
                    "",
                    CONTINUED_TAIL,
                    if again && hit == 2 { "length" } else { "stop" },
                ),
            };
            let exact = !(cut == Cut::Dropped && request.get("continue_final_message").is_none());
            write_ending(
                stream,
                request,
                inline_refund,
                reasoning,
                content,
                finish,
                exact,
            )
            .await
        }
        ChatBehavior::LongAnswer { requests, fail_at } => {
            if fail_at == Some(hit) {
                let mut body: serde_json::Value =
                    serde_json::from_str(&error_body("upstream model error")).expect("error body");
                if let Some(refunds) = full_refunds() {
                    body["refunds"] = refunds;
                }
                return write_json(stream, 500, &body.to_string()).await;
            }
            let continues = request.get("continue_final_message").is_some();
            // Which part this request answers is read off the answer so far
            // it continues, so a refused or failed request in between does
            // not move it.
            let part = request["messages"]
                .as_array()
                .and_then(|m| m.last())
                .and_then(|m| m["content"].as_str())
                .map_or(0, |so_far| so_far.matches("Part ").count() as u64)
                + 1;
            let (reasoning, content, finish) = if continues {
                (
                    "",
                    long_part(part),
                    if part < requests { "length" } else { "stop" },
                )
            } else if hit == 1 {
                (
                    LONG_REASONING,
                    long_part(1),
                    if requests > 1 { "length" } else { "stop" },
                )
            } else {
                ("", STREAM_CONTENT.to_string(), "stop")
            };
            write_ending(
                stream,
                request,
                inline_refund,
                reasoning,
                &content,
                finish,
                true,
            )
            .await
        }
        ChatBehavior::HeaderThenLength => {
            let content = format!("{MIMICKED_HEADER}\n\nThe tides are");
            write_ending(stream, request, inline_refund, "", &content, "length", true).await
        }
        ChatBehavior::ContinueIntoToolRound => {
            let streamed = request.get("stream").and_then(|s| s.as_bool()) == Some(true);
            if request.get("continue_final_message").is_some() {
                let script = std::mem::take(&mut *config.tool_script.lock().unwrap());
                if !script.is_empty() {
                    return write_sse_script_stream(stream, &script).await;
                }
                if streamed {
                    return write_sse_tool_stream(stream, 1, false).await;
                }
                let mut body = tool_call_body(&tool_call_object(1, &tool_arguments(1)));
                if let Some(refund) = inline_refund {
                    body["refunds"] = refund;
                }
                return write_json(stream, 200, &body.to_string()).await;
            }
            if hit == 1 {
                write_ending(
                    stream,
                    request,
                    inline_refund,
                    TRUNCATED_REASONING,
                    "",
                    "length",
                    true,
                )
                .await
            } else {
                write_ending(
                    stream,
                    request,
                    inline_refund,
                    "",
                    TOOL_FINAL_CONTENT,
                    "stop",
                    true,
                )
                .await
            }
        }
        ChatBehavior::OkEitherTransport => {
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_stream(stream, true, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::RejectToolsUnparseable => {
            if request.get("tools").is_some() {
                // The handler body never runs, so: no `refund` in the
                // response, and the ACT nullifier is left unrecorded — which
                // is what lets `/v1/credentials/refund` issue a full one.
                return write_plain_text(stream, 422, UNKNOWN_FIELD_REJECTION).await;
            }
            // Answer in whichever transport asked, so one behaviour covers the
            // blocking twin and the streaming one.
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_stream(stream, true, &[STREAM_CONTENT]).await;
            }
            let mut body = serde_json::json!({
                "choices": [{ "message": {
                    "role": "assistant",
                    "content": "Hello from the mock.",
                } }],
                "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
            });
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::RejectAutoToolsThenToolRounds => {
            let advertises_auto_tools = request
                .get("tools")
                .and_then(|t| t.as_array())
                .is_some_and(|tools| {
                    tools
                        .iter()
                        .any(|t| t["function"]["name"].as_str() == Some("list_branches"))
                });
            if advertises_auto_tools {
                return write_json(
                    stream,
                    500,
                    &error_body("tools param requires --jinja flag"),
                )
                .await;
            }
            let mut body = tool_call_body(&tool_call_object(hit, &tool_arguments(hit)));
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
        ChatBehavior::ToolScript => {
            // Consume the script: the round that serves it asks for every
            // scripted call at once (so one turn can exercise several tools),
            // and every later request answers normally.
            let script: Vec<(String, String)> =
                std::mem::take(&mut *config.tool_script.lock().unwrap());
            // **Whichever transport asked.** A turn driven for a named
            // participant streams (`respond_stream_as`), which is the only
            // door a delegated room's own agents take — so a blocking-only arm
            // would answer those a body their parser reads as no content at
            // all, and no scripted call would ever be made.
            if request.get("stream").and_then(|s| s.as_bool()) == Some(true) {
                return write_sse_script_stream(stream, &script).await;
            }
            let mut body = if script.is_empty() {
                serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": TOOL_FINAL_CONTENT,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                })
            } else {
                let calls: Vec<serde_json::Value> = script
                    .iter()
                    .enumerate()
                    .map(|(i, (name, arguments))| {
                        serde_json::json!({
                            "id": tool_call_id(i as u64 + 1),
                            "type": "function",
                            "function": { "name": name, "arguments": arguments },
                        })
                    })
                    .collect();
                serde_json::json!({
                    "choices": [{ "message": {
                        "role": "assistant",
                        "content": serde_json::Value::Null,
                        "tool_calls": calls,
                    } }],
                    "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
                })
            };
            if let Some(refund) = inline_refund {
                body["refunds"] = refund;
            }
            write_json(stream, 200, &body.to_string()).await
        }
    }
}

/// SSE stream whose single delta carries a non-null, non-array `tool_calls`.
async fn write_sse_bad_tool_calls_stream(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(sse_head().as_bytes()).await?;
    stream.flush().await?;
    let delta = serde_json::json!({
        "choices": [{ "delta": { "tool_calls": "definitely not an array" } }]
    });
    stream.write_all(&sse_event(&delta.to_string())).await?;
    stream
        .write_all(&sse_event(
            &serde_json::json!({"choices":[],"usage":{"prompt_tokens":reported_prompt_tokens(),"completion_tokens":reported_completion_tokens(5)}})
                .to_string(),
        ))
        .await?;
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// The answer text the tool-calling behaviours give once they stop calling.
pub const TOOL_FINAL_CONTENT: &str = "Done, the tool said so.";

/// What [`ChatBehavior::NarratedToolRound`] says beside its call.
pub const NARRATION: &str = "Let me check that with the tool.";

/// What [`ChatBehavior::NarratedToolRound`] reasons before its call.
pub const NARRATION_REASONING: &str = "private planning, not for the transcript";

/// The `text` argument round `n`'s tool call carries.
pub fn tool_arguments(round: u64) -> String {
    serde_json::json!({ "text": format!("round-{round}") }).to_string()
}

/// The call id round `n`'s tool call carries.
pub fn tool_call_id(round: u64) -> String {
    format!("call_{round}")
}

/// The echoed result the harness's tool produces for round `n`.
pub fn tool_result_text(round: u64) -> String {
    format!("round-{round}")
}

fn tool_call_object(round: u64, arguments: &str) -> serde_json::Value {
    serde_json::json!({
        "id": tool_call_id(round),
        "type": "function",
        "function": { "name": TOOL_NAME, "arguments": arguments },
    })
}

fn decline_arguments() -> String {
    serde_json::json!({ "reason": DECLINE_REASON }).to_string()
}

fn decline_call_object() -> serde_json::Value {
    serde_json::json!({
        "id": "call_decline",
        "type": "function",
        "function": { "name": DECLINE_TOOL, "arguments": decline_arguments() },
    })
}

/// SSE stream carrying one whole `decline` call (the assembly path itself is
/// pinned by the four-delta echo stream; this arm is about the checkpoint).
async fn write_sse_decline_stream(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(sse_head().as_bytes()).await?;
    stream.flush().await?;
    let mut call = decline_call_object();
    call["index"] = serde_json::json!(0);
    let deltas = vec![
        serde_json::json!({"choices":[{"delta":{"tool_calls":[call]}}]}),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":reported_prompt_tokens(),"completion_tokens":reported_completion_tokens(5)}}),
    ];
    for d in deltas {
        stream.write_all(&sse_event(&d.to_string())).await?;
    }
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// The SSE twin of the [`ChatBehavior::ToolScript`] body: every scripted call
/// in one delta, or the plain answer when the script is spent.
///
/// One delta per call rather than the split-across-deltas shape
/// [`write_sse_tool_stream`] uses — that stream exists to exercise the client's
/// accumulator, and this one exists to deliver arguments a test wrote.
async fn write_sse_script_stream(
    stream: &mut TcpStream,
    script: &[(String, String)],
) -> std::io::Result<()> {
    stream.write_all(sse_head().as_bytes()).await?;
    stream.flush().await?;
    if script.is_empty() {
        stream
            .write_all(&sse_event(
                &serde_json::json!({"choices":[{"delta":{"content":TOOL_FINAL_CONTENT}}]})
                    .to_string(),
            ))
            .await?;
    } else {
        let calls: Vec<serde_json::Value> = script
            .iter()
            .enumerate()
            .map(|(i, (name, arguments))| {
                serde_json::json!({
                    "index": i,
                    "id": tool_call_id(i as u64 + 1),
                    "type": "function",
                    "function": { "name": name, "arguments": arguments },
                })
            })
            .collect();
        stream
            .write_all(&sse_event(
                &serde_json::json!({"choices":[{"delta":{"tool_calls":calls}}]}).to_string(),
            ))
            .await?;
    }
    stream
        .write_all(&sse_event(
            &serde_json::json!({"choices":[],"usage":{"prompt_tokens":reported_prompt_tokens(),"completion_tokens":reported_completion_tokens(5)}})
                .to_string(),
        ))
        .await?;
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

fn tool_call_body(call: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "choices": [{ "message": {
            "role": "assistant",
            "content": serde_json::Value::Null,
            "tool_calls": [call],
        } }],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) },
    })
}

/// SSE stream whose single tool call arrives in **four** deltas: the id plus
/// the first half of the function name, the second half of the name, then the
/// arguments string in two pieces. Nothing is a complete JSON value on its own,
/// which is exactly what the client's per-index accumulator has to survive.
async fn write_sse_tool_stream(
    stream: &mut TcpStream,
    round: u64,
    extras: bool,
) -> std::io::Result<()> {
    stream.write_all(sse_head().as_bytes()).await?;
    stream.flush().await?;

    let args = tool_arguments(round);
    let (args_a, args_b) = args.split_at(args.len() / 2);
    let (name_a, name_b) = TOOL_NAME.split_at(2);

    // Chunk 1 introduces the call plus provider fields at both levels
    // (including a nested object, which no concatenating merge could survive);
    // chunk 3 restates two of them with new values, pinning last-wins.
    let (extra_1, fn_extra_1, extra_3, fn_extra_3) = if extras {
        (
            serde_json::json!({ "provider_tag": "alpha", "trace": { "span": "s1" } }),
            serde_json::json!({ "cache_key": "k1" }),
            serde_json::json!({ "provider_tag": "beta" }),
            serde_json::json!({ "cache_key": "k2" }),
        )
    } else {
        (
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
        )
    };

    let mut call_1 = serde_json::json!({
        "index": 0, "id": tool_call_id(round), "type": "function"
    });
    merge_into(&mut call_1, &extra_1);
    let mut fn_1 = serde_json::json!({ "name": name_a });
    merge_into(&mut fn_1, &fn_extra_1);
    call_1["function"] = fn_1;

    let mut call_3 = serde_json::json!({ "index": 0 });
    merge_into(&mut call_3, &extra_3);
    let mut fn_3 = serde_json::json!({ "arguments": args_a });
    merge_into(&mut fn_3, &fn_extra_3);
    call_3["function"] = fn_3;

    let deltas = vec![
        serde_json::json!({"choices":[{"delta":{"tool_calls":[call_1]}}]}),
        serde_json::json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"name":name_b}}]}}]}),
        serde_json::json!({"choices":[{"delta":{"tool_calls":[call_3]}}]}),
        serde_json::json!({"choices":[{"delta":{"tool_calls":[
            {"index":0,"function":{"arguments":args_b}}]}}]}),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":reported_prompt_tokens(),"completion_tokens":reported_completion_tokens(5)}}),
    ];
    for d in deltas {
        stream.write_all(&sse_event(&d.to_string())).await?;
    }
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// The SSE stream a [`StreamScript`] names: its `delta.tool_calls` arrays, one
/// per chunk, then usage and `[DONE]`. Round 1's call carries
/// [`tool_arguments`]`(1)`; [`StreamScript::Unindexed`]'s second call is
/// round 2's.
async fn write_sse_tool_script(
    stream: &mut TcpStream,
    script: StreamScript,
) -> std::io::Result<()> {
    stream.write_all(sse_head().as_bytes()).await?;
    stream.flush().await?;
    let args = tool_arguments(1);
    let (args_a, args_b) = args.split_at(args.len() / 2);
    let id = tool_call_id(1);
    let chunks: Vec<serde_json::Value> = match script {
        StreamScript::RestatedMetadata => [args_a, args_b]
            .iter()
            .map(|part| {
                serde_json::json!([{
                    "index": 0, "id": id, "type": "function",
                    "function": { "name": TOOL_NAME, "arguments": part }
                }])
            })
            .collect(),
        StreamScript::ObjectArguments => vec![
            serde_json::json!([{
                "index": 0, "id": id, "type": "function", "function": { "name": TOOL_NAME }
            }]),
            serde_json::json!([{
                "index": 0,
                "function": { "arguments": serde_json::from_str::<serde_json::Value>(&args)
                    .expect("an object") }
            }]),
        ],
        StreamScript::Unindexed => (1..=2)
            .map(|round| {
                serde_json::json!([{
                    "id": tool_call_id(round), "type": "function",
                    "function": { "name": TOOL_NAME, "arguments": tool_arguments(round) }
                }])
            })
            .collect(),
        StreamScript::AmbiguousIndices => vec![
            serde_json::json!([{ "id": id, "function": { "name": TOOL_NAME } }]),
            serde_json::json!([
                { "function": { "arguments": args_a } },
                { "function": { "arguments": args_b } },
            ]),
        ],
    };
    for calls in chunks {
        let event = serde_json::json!({"choices":[{"delta":{"tool_calls": calls}}]});
        stream.write_all(&sse_event(&event.to_string())).await?;
    }
    let usage = serde_json::json!({"choices":[],"usage":{"prompt_tokens":reported_prompt_tokens(),"completion_tokens":reported_completion_tokens(5)}});
    stream.write_all(&sse_event(&usage.to_string())).await?;
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

fn merge_into(target: &mut serde_json::Value, extra: &serde_json::Value) {
    let (Some(t), Some(e)) = (target.as_object_mut(), extra.as_object()) else {
        return;
    };
    for (k, v) in e {
        t.insert(k.clone(), v.clone());
    }
}

fn sse_head() -> &'static str {
    "HTTP/1.1 200 OK\r\n\
     Content-Type: text/event-stream\r\n\
     Transfer-Encoding: chunked\r\n\
     Connection: close\r\n\r\n"
}

/// One chunked SSE `data:` event.
fn sse_event(payload: &str) -> Vec<u8> {
    let event = format!("data: {payload}\n\n");
    let mut out = format!("{:x}\r\n", event.len()).into_bytes();
    out.extend_from_slice(event.as_bytes());
    out.extend_from_slice(b"\r\n");
    out
}

/// The streaming mock's answer text.
pub const STREAM_CONTENT: &str = "Hello from the stream.";

/// The name an upstream gives the model in its own chunks — deliberately
/// **not** the canonical id, so a forwarded chunk still carrying it is a
/// chunk nothing rewrote.
pub const STREAM_WIRE_MODEL: &str = "upstream-wire-name";

/// What a model that spent its whole budget thinking has to show for it.
pub const TRUNCATED_REASONING: &str = "still working through it…";

/// The completion ceiling the truncating behaviours report as consumed — the
/// client's own `max_completion_tokens` for a model with room for it, which is
/// what makes the response honest rather than merely shaped right.
pub const CEILING_TOKENS: i64 = 4096;

/// An SSE stream that ends at the **completion ceiling**: reasoning deltas,
/// then whatever `content_chunks` holds (possibly nothing), then a terminal
/// chunk carrying `finish_reason: "length"` and the spent budget, then
/// `[DONE]`.
///
/// The reason lands on its own trailing chunk with an empty delta, which is
/// where real providers put it — a client that only reads chunks carrying
/// content would miss it entirely.
async fn write_sse_length_stream(
    stream: &mut TcpStream,
    content_chunks: &[&str],
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let reasoning = serde_json::json!({
        "choices": [{ "delta": { "reasoning": TRUNCATED_REASONING }, "finish_reason": null }]
    });
    stream.write_all(&sse_event(&reasoning.to_string())).await?;
    stream.flush().await?;

    for chunk in content_chunks {
        let content = serde_json::json!({
            "choices": [{ "delta": { "content": chunk }, "finish_reason": null }]
        });
        stream.write_all(&sse_event(&content.to_string())).await?;
        stream.flush().await?;
    }

    let terminal = serde_json::json!({
        "choices": [{ "delta": {}, "finish_reason": "length", "continuable": true }],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(CEILING_TOKENS) }
    });
    stream.write_all(&sse_event(&terminal.to_string())).await?;
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// Answer in whichever transport asked: `reasoning`, then `content`, ending
/// with `finish`. A `length` ending reports the whole ceiling spent — the
/// request's own `max_completion_tokens`, as an engine that stopped there
/// reports it — with the engine's `continuable` verdict (`exact`).
/// A stream carries the reasoning as one delta and the content as two, so the
/// client's accumulation is exercised.
async fn write_ending(
    stream: &mut TcpStream,
    request: &serde_json::Value,
    inline_refund: Option<serde_json::Value>,
    reasoning: &str,
    content: &str,
    finish: &str,
    exact: bool,
) -> std::io::Result<()> {
    let completion_tokens = if finish == "length" {
        request
            .get("max_completion_tokens")
            .and_then(|m| m.as_i64())
            .unwrap_or(CEILING_TOKENS)
    } else {
        5
    };
    // The engine's breakdown: half the output spent reasoning when there was
    // any (`reasoning_tokens`), as an Eidola node reports it on every usage.
    let usage = serde_json::json!({
        "prompt_tokens": reported_prompt_tokens(),
        "completion_tokens": reported_completion_tokens(completion_tokens),
        "completion_tokens_details": {
            "reasoning_tokens": if reasoning.is_empty() { 0 } else { completion_tokens / 2 },
        },
    });
    if request.get("stream").and_then(|s| s.as_bool()) != Some(true) {
        let mut body = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning,
                },
                "finish_reason": finish,
            }],
            "usage": usage,
        });
        if finish == "length" {
            body["choices"][0]["continuable"] = serde_json::json!(exact);
        }
        if let Some(refund) = inline_refund {
            body["refunds"] = refund;
        }
        return write_json(stream, 200, &body.to_string()).await;
    }
    stream.write_all(sse_head().as_bytes()).await?;
    let mut deltas = Vec::new();
    if !reasoning.is_empty() {
        deltas.push(serde_json::json!({"reasoning_content": reasoning}));
    }
    if !content.is_empty() {
        let half = content.floor_char_boundary(content.len() / 2);
        let (a, b) = content.split_at(half);
        for piece in [a, b].into_iter().filter(|p| !p.is_empty()) {
            deltas.push(serde_json::json!({"content": piece}));
        }
    }
    for delta in deltas {
        let chunk = serde_json::json!({"choices": [{"delta": delta, "finish_reason": null}]});
        stream.write_all(&sse_event(&chunk.to_string())).await?;
    }
    let mut terminal = serde_json::json!({
        "choices": [{ "delta": {}, "finish_reason": finish }],
        "usage": usage,
    });
    if finish == "length" {
        terminal["choices"][0]["continuable"] = serde_json::json!(exact);
    }
    stream.write_all(&sse_event(&terminal.to_string())).await?;
    stream.write_all(&sse_event("[DONE]")).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// A header-shaped first line a model might mimic (see
/// `ChatBehavior::OkStreamingWithHeader`). Deliberately *not* a real handle of
/// anything — strip-on-receipt is shape-based, not identity-based.
pub const MIMICKED_HEADER: &str = "#a2c3d4e · Gemma4 31b";

/// Write a chunked SSE stream. When `complete`, emits reasoning + one content
/// delta per entry of `content_chunks`, a usage chunk, and `[DONE]`. When not
/// complete, emits one partial event and then drops the connection mid-stream
/// (simulating an abort).
/// An SSE stream that **ends without ever saying it is over**: reasoning, then
/// `content_chunks`, then a proper end to the chunked body — and no `[DONE]`,
/// no `finish_reason`, on any chunk.
///
/// Every byte is well-formed, so nothing in the transport complains; the only
/// thing missing is the upstream's claim to have finished. That is what
/// separates it from [`ChatBehavior::StreamingMidAbort`], which dies inside a
/// frame and fails in the decoder.
async fn write_sse_unterminated_stream(
    stream: &mut TcpStream,
    content_chunks: &[&str],
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let frame = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };

    let reasoning = serde_json::json!({
        "choices": [{ "delta": { "reasoning": "thinking…" } }]
    });
    stream.write_all(&frame(reasoning.to_string())).await?;
    stream.flush().await?;

    for chunk in content_chunks {
        let content = serde_json::json!({
            "choices": [{ "delta": { "content": chunk } }]
        });
        stream.write_all(&frame(content.to_string())).await?;
        stream.flush().await?;
    }

    // The body ends properly. No `[DONE]`, and nothing ever named a
    // `finish_reason` — the connection simply stopped having more to say.
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// The server's real streaming close: the ordinary chunks, then one metadata
/// event carrying the refund, then `[DONE]`. See
/// [`ChatBehavior::StreamingWithMetadataRefund`].
/// A response with an arbitrary content type and body — for the shapes that
/// are not JSON at all.
async fn write_raw(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

/// Each of `events` as one `data:` event, in a chunked `200` stream.
async fn write_sse_events(stream: &mut TcpStream, events: &[String]) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    for payload in events {
        let event = format!("data: {payload}\n\n");
        stream
            .write_all(format!("{:x}\r\n", event.len()).as_bytes())
            .await?;
        stream.write_all(event.as_bytes()).await?;
        stream.write_all(b"\r\n").await?;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

async fn write_sse_stream_with_metadata(
    stream: &mut TcpStream,
    content_chunks: &[&str],
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };

    for chunk in content_chunks {
        let content = serde_json::json!({
            "choices": [{ "delta": { "content": chunk } }]
        });
        stream.write_all(&send_event(content.to_string())).await?;
        stream.flush().await?;
    }
    let usage = serde_json::json!({
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream.write_all(&send_event(usage.to_string())).await?;

    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(metadata.to_string())).await?;
    stream.write_all(&send_event("[DONE]".to_string())).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// [`ChatBehavior::StreamingHeld`]: the head and one delta, then the rest of
/// [`write_sse_stream_with_metadata`]'s answer once `hold` is released.
async fn write_sse_stream_held(
    stream: &mut TcpStream,
    hold: &StreamHold,
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };
    let content = serde_json::json!({ "choices": [{ "delta": { "content": STREAM_CONTENT } }] });
    stream.write_all(&send_event(content.to_string())).await?;
    stream.flush().await?;

    hold.hold().await;

    let usage = serde_json::json!({
        "choices": [{ "delta": {}, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream.write_all(&send_event(usage.to_string())).await?;
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(metadata.to_string())).await?;
    stream.write_all(&send_event("[DONE]".to_string())).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// [`ChatBehavior::StreamingRefundThenHeld`]: the answer, then the metadata
/// event without its terminating blank line, held.
async fn write_sse_stream_refund_then_held(
    stream: &mut TcpStream,
    hold: &StreamHold,
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let chunk = |bytes: String| -> Vec<u8> {
        let mut out = format!("{:x}\r\n", bytes.len()).into_bytes();
        out.extend_from_slice(bytes.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };
    let content = serde_json::json!({ "choices": [{ "delta": { "content": STREAM_CONTENT } }] });
    stream
        .write_all(&chunk(format!("data: {content}\n\n")))
        .await?;
    let usage = serde_json::json!({
        "choices": [{ "delta": {}, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream
        .write_all(&chunk(format!("data: {usage}\n\n")))
        .await?;
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream
        .write_all(&chunk(format!("data: {metadata}")))
        .await?;
    stream.flush().await?;

    hold.hold().await;

    stream.write_all(&chunk("\n\n".to_string())).await?;
    stream
        .write_all(&chunk("data: [DONE]\n\n".to_string()))
        .await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// [`ChatBehavior::StreamingDoneThenHeld`]: a whole answer, `[DONE]` and
/// all, and the body's end only once the hold is released.
async fn write_sse_stream_done_then_held(
    stream: &mut TcpStream,
    hold: &StreamHold,
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };
    let content = serde_json::json!({ "choices": [{ "delta": { "content": STREAM_CONTENT } }] });
    stream.write_all(&send_event(content.to_string())).await?;
    let usage = serde_json::json!({
        "choices": [{ "delta": {}, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream.write_all(&send_event(usage.to_string())).await?;
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(metadata.to_string())).await?;
    stream.write_all(&send_event("[DONE]".to_string())).await?;
    stream.flush().await?;

    hold.hold().await;

    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// [`ChatBehavior::StreamingCutShortWithRefund`]: deltas, the metadata event
/// with its refund, and no `[DONE]`.
async fn write_sse_cut_short(
    stream: &mut TcpStream,
    content_chunks: &[&str],
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };
    for chunk in content_chunks {
        let content = serde_json::json!({ "choices": [{ "delta": { "content": chunk } }] });
        stream.write_all(&send_event(content.to_string())).await?;
    }
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(metadata.to_string())).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// [`ChatBehavior::StreamingMetadataThen`].
async fn write_sse_metadata_then(
    stream: &mut TcpStream,
    refund: Option<serde_json::Value>,
    end: StreamEnd,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };
    let content = serde_json::json!({ "choices": [{ "delta": { "content": STREAM_CONTENT } }] });
    stream.write_all(&send_event(content.to_string())).await?;
    let usage = serde_json::json!({
        "choices": [],
        "usage": {
            "prompt_tokens": reported_prompt_tokens(),
            "completion_tokens": reported_completion_tokens(5),
            "completion_tokens_details": { "reasoning_tokens": 3 },
        }
    });
    stream.write_all(&send_event(usage.to_string())).await?;
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
        "privacy": { "authorization": { "method": "anonymous_credential" } },
        "verification": {},
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(metadata.to_string())).await?;
    match end {
        StreamEnd::Done => {
            stream.write_all(&send_event("[DONE]".to_string())).await?;
            stream.write_all(b"0\r\n\r\n").await?;
        }
        StreamEnd::Eof => stream.write_all(b"0\r\n\r\n").await?,
        // Half of a chunk, and the connection closes under it.
        StreamEnd::Abort => stream.write_all(b"40\r\ndata: {\"cho").await?,
    }
    stream.flush().await
}

/// The content [`ChatBehavior::StreamingPadded`] streams, one delta each;
/// joined, [`STREAM_CONTENT`].
pub const PADDED_CONTENT: [&str; 3] = ["Hello ", "from the ", "stream."];

/// The metadata stream framed by the Eidola server's own framer, with
/// `idle_frames` frames of nothing but padding after each content delta. See
/// [`ChatBehavior::StreamingPadded`].
async fn write_padded_sse_stream(
    stream: &mut TcpStream,
    content_chunks: &[&str],
    refund: Option<serde_json::Value>,
    idle_frames: usize,
) -> std::io::Result<()> {
    use eidola_server_gateway::padding::{Framer, StreamEvent};
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let mut framer = Framer::new(eidola_server_gateway::padding::Cadence::CLIENT_FACING.frames);
    // One write per frame, as the server's ticks write them.
    async fn tick(stream: &mut TcpStream, framer: &mut Framer) -> std::io::Result<()> {
        let frame = framer.frame();
        let mut out = format!("{:x}\r\n", frame.len()).into_bytes();
        out.extend_from_slice(&frame);
        out.extend_from_slice(b"\r\n");
        stream.write_all(&out).await?;
        stream.flush().await
    }

    tick(stream, &mut framer).await?;
    for chunk in content_chunks {
        let content = serde_json::json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": STREAM_WIRE_MODEL,
            "choices": [{ "index": 0, "delta": { "content": chunk }, "finish_reason": null }]
        });
        framer.push(&StreamEvent::Json(content.to_string()));
        tick(stream, &mut framer).await?;
        for _ in 0..idle_frames {
            tick(stream, &mut framer).await?;
        }
    }
    let finish = serde_json::json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": STREAM_WIRE_MODEL,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
    });
    framer.push(&StreamEvent::Json(finish.to_string()));
    let usage = serde_json::json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": STREAM_WIRE_MODEL,
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5), "total_tokens": 16 }
    });
    framer.push(&StreamEvent::Json(usage.to_string()));
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
        // Larger than a frame, as the server's privacy and verification
        // metadata is, so the event crosses frames.
        "privacy": { "note": "m".repeat(eidola_server_gateway::padding::FRAME_BYTES) },
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    framer.push(&StreamEvent::Json(metadata.to_string()));
    framer.push(&StreamEvent::Done);
    while framer.backlog() > 0 {
        tick(stream, &mut framer).await?;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// A completion as a stream: each choice's reasoning, content and tool calls
/// as deltas, its ending, the usage chunk, then `[DONE]`. The gateway's is
/// framed by its own framer, with the metadata event carrying the completion's
/// `refunds` before the end.
async fn write_completion_stream(
    stream: &mut TcpStream,
    asked: AskedStream,
    completion: &serde_json::Value,
) -> std::io::Result<()> {
    use eidola_server_gateway::padding::{Framer, StreamEvent};
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    if asked.answer_ms > 0 {
        stream.flush().await?;
        tokio::time::sleep(std::time::Duration::from_millis(asked.answer_ms)).await;
    }
    let chunk = |choices: serde_json::Value| {
        let mut chunk = serde_json::json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "choices": choices,
        });
        if let Some(model) = completion.get("model") {
            chunk["model"] = model.clone();
        }
        chunk
    };
    let mut events = Vec::new();
    for (i, choice) in completion["choices"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let message = &choice["message"];
        let mut deltas = Vec::new();
        for key in ["reasoning_content", "reasoning", "content"] {
            if let Some(text) = message.get(key).and_then(|v| v.as_str())
                && !text.is_empty()
            {
                deltas.push(serde_json::json!({ key: text }));
            }
        }
        match message.get("tool_calls") {
            None => {}
            Some(serde_json::Value::Array(calls)) => {
                let calls: Vec<serde_json::Value> = calls
                    .iter()
                    .enumerate()
                    .map(|(index, call)| {
                        let mut call = call.clone();
                        call["index"] = index.into();
                        call
                    })
                    .collect();
                deltas.push(serde_json::json!({ "tool_calls": calls }));
            }
            Some(other) => deltas.push(serde_json::json!({ "tool_calls": other })),
        }
        for delta in deltas {
            events.push(chunk(serde_json::json!([{ "index": i, "delta": delta }])));
        }
        let mut ending = serde_json::json!({ "index": i, "delta": {} });
        for key in ["finish_reason", "continuable"] {
            if let Some(value) = choice.get(key) {
                ending[key] = value.clone();
            }
        }
        events.push(chunk(serde_json::json!([ending])));
    }
    if let Some(usage) = completion.get("usage") {
        let mut tail = chunk(serde_json::json!([]));
        tail["usage"] = usage.clone();
        events.push(tail);
    }
    if !asked.gateway {
        for event in events {
            stream.write_all(&sse_event(&event.to_string())).await?;
        }
        stream.write_all(&sse_event("[DONE]")).await?;
        stream.write_all(b"0\r\n\r\n").await?;
        return stream.flush().await;
    }
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refunds) = completion.get("refunds") {
        metadata["refunds"] = refunds.clone();
    }
    events.push(metadata);

    let mut framer = Framer::new(eidola_server_gateway::padding::Cadence::CLIENT_FACING.frames);
    for event in events {
        framer.push(&StreamEvent::Json(event.to_string()));
    }
    framer.push(&StreamEvent::Done);
    while framer.backlog() > 0 {
        let frame = framer.frame();
        let mut out = format!("{:x}\r\n", frame.len()).into_bytes();
        out.extend_from_slice(&frame);
        out.extend_from_slice(b"\r\n");
        stream.write_all(&out).await?;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// See [`ChatBehavior::StreamingPaddedNearReadCeiling`]. The sizes are the
/// server's own encoding (`data: ` + JSON + a blank line), summed here.
async fn write_padded_near_ceiling(stream: &mut TcpStream) -> std::io::Result<()> {
    use eidola_server_gateway::padding::{Framer, StreamEvent};
    // Spelled here rather than imported: the mock is the peer.
    const TARGET: usize = 8 * 1024 * 1024 - 4096;
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;

    let chunk = |content: &str| {
        serde_json::json!({
            "choices": [{ "index": 0, "delta": { "content": content }, "finish_reason": null }]
        })
        .to_string()
    };
    let encoded = |json: &str| json.len() + "data: ".len() + 2;
    let tail = vec![
        serde_json::json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] })
            .to_string(),
        serde_json::json!({
            "choices": [],
            "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5), "total_tokens": 16 }
        })
        .to_string(),
        serde_json::json!({ "object": "eidola.chat.completion.metadata", "id": "chatcmpl-mock" })
            .to_string(),
    ];
    let tail_bytes: usize =
        tail.iter().map(|j| encoded(j)).sum::<usize>() + "data: [DONE]\n\n".len();
    let overhead = encoded(&chunk(""));
    let piece = 64 * 1024;
    let mut contents = Vec::new();
    let mut total = tail_bytes;
    while total + overhead + piece <= TARGET {
        contents.push("y".repeat(piece));
        total += overhead + piece;
    }
    contents.push("y".repeat(TARGET - total - overhead));

    let mut framer = Framer::new(eidola_server_gateway::padding::Cadence::CLIENT_FACING.frames);
    let chunked = |frames: &[u8]| {
        let mut out = format!("{:x}\r\n", frames.len()).into_bytes();
        out.extend_from_slice(frames);
        out.extend_from_slice(b"\r\n");
        out
    };
    for content in &contents {
        framer.push(&StreamEvent::Json(chunk(content)));
        while framer.backlog() > 0 {
            stream.write_all(&chunked(&framer.frame())).await?;
        }
    }
    // The last frames, coalesced: padding, then the tail.
    let mut last = Vec::new();
    for _ in 0..8 {
        last.extend_from_slice(&framer.frame());
    }
    for json in tail {
        framer.push(&StreamEvent::Json(json));
    }
    framer.push(&StreamEvent::Done);
    while framer.backlog() > 0 {
        last.extend_from_slice(&framer.frame());
    }
    stream.write_all(&chunked(&last)).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

/// The metadata stream with each JSON payload split across one `data:` field
/// per line of its pretty-printed form. See
/// [`ChatBehavior::StreamingSplitDataFields`].
async fn write_sse_stream_split_data(
    stream: &mut TcpStream,
    content_chunks: &[&str],
    refund: Option<serde_json::Value>,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let send_event = |payload: &serde_json::Value| -> Vec<u8> {
        let pretty = serde_json::to_string_pretty(payload).expect("serialize");
        let mut event = String::new();
        for line in pretty.lines() {
            event.push_str("data: ");
            event.push_str(line);
            event.push('\n');
        }
        event.push('\n');
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };

    for chunk in content_chunks {
        let content = serde_json::json!({
            "model": STREAM_WIRE_MODEL,
            "choices": [{ "delta": { "content": chunk } }]
        });
        stream.write_all(&send_event(&content)).await?;
        stream.flush().await?;
    }
    let usage = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream.write_all(&send_event(&usage)).await?;
    let mut metadata = serde_json::json!({
        "object": "eidola.chat.completion.metadata",
        "id": "chatcmpl-mock",
    });
    if let Some(refund) = refund {
        metadata["refunds"] = refund;
    }
    stream.write_all(&send_event(&metadata)).await?;
    let done = "data: [DONE]\n\n";
    stream
        .write_all(format!("{:x}\r\n{done}\r\n", done.len()).as_bytes())
        .await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// A stream that opens as server-sent events and then never ends an event.
///
/// Every byte is `data:` content with no blank line after it, so
/// `find_event_boundary` never succeeds and everything written stays in the
/// reader's frame accumulator. Deliberately more than the proxy's per-event
/// ceiling, which is the whole point: the ceiling is what has to end this.
async fn write_sse_flood(stream: &mut TcpStream) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let filler = "x".repeat(64 * 1024);
    stream.write_all(b"6\r\ndata: \r\n").await?;
    for _ in 0..24 {
        let framed = format!("{:x}\r\n{filler}\r\n", filler.len());
        stream.write_all(framed.as_bytes()).await?;
        stream.flush().await?;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await
}

async fn write_sse_stream(
    stream: &mut TcpStream,
    complete: bool,
    content_chunks: &[&str],
) -> std::io::Result<()> {
    let reasoning = serde_json::json!({ "reasoning": "thinking…" });
    write_sse_stream_reasoning(stream, complete, reasoning, content_chunks).await
}

/// [`write_sse_stream`] with the first event's `delta` given: the reasoning
/// delta, in whichever spellings the caller names.
async fn write_sse_stream_reasoning(
    stream: &mut TcpStream,
    complete: bool,
    reasoning_delta: serde_json::Value,
    content_chunks: &[&str],
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let send_event = |payload: String| -> Vec<u8> {
        let event = format!("data: {payload}\n\n");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };

    // First a reasoning delta, then content.
    let reasoning = serde_json::json!({
        "choices": [{ "delta": reasoning_delta }]
    });
    stream.write_all(&send_event(reasoning.to_string())).await?;
    stream.flush().await?;

    if !complete {
        // Abort: drop the connection mid-stream without a terminating chunk.
        return Ok(());
    }

    for chunk in content_chunks {
        let content = serde_json::json!({
            "choices": [{ "delta": { "content": chunk } }]
        });
        stream.write_all(&send_event(content.to_string())).await?;
        stream.flush().await?;
    }

    let usage = serde_json::json!({
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream.write_all(&send_event(usage.to_string())).await?;

    stream.write_all(&send_event("[DONE]".to_string())).await?;

    // Terminating zero-length chunk.
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// [`write_sse_stream`]'s happy path with a line ending the caller names.
///
/// Only the terminator differs — same events, same order, same `[DONE]` — so a
/// test asserting the ordinary outcome over this writer is asserting that the
/// *framing* was understood rather than that some other path was taken.
///
/// **Every event carries a second field**, an `id:` line ahead of its `data:`
/// one, because a one-field event hides half the defect: separating events at
/// the right byte and then splitting their *fields* the wrong way leaves a
/// single-field event looking perfectly fine, while `id: 1\rdata: {…}` collapses
/// into one line with no `data:` prefix — the payload invisible, no delta
/// delivered, no `[DONE]` seen, and, on the proxy, no refund found.
async fn write_sse_stream_with_terminator(
    stream: &mut TcpStream,
    content_chunks: &[&str],
    eol: &str,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let send_event = |id: usize, payload: String| -> Vec<u8> {
        let event = format!("id: {id}{eol}data: {payload}{eol}{eol}");
        let mut out = format!("{:x}\r\n", event.len()).into_bytes();
        out.extend_from_slice(event.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    };

    // Each payload names the model the *upstream* calls it, which is what makes
    // a per-event assertion possible downstream: the proxy rewrites that field
    // to the canonical id, and it can only do so on a payload it found.
    let reasoning = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [{ "delta": { "reasoning": "thinking…" } }]
    });
    stream
        .write_all(&send_event(0, reasoning.to_string()))
        .await?;
    stream.flush().await?;

    for (index, chunk) in content_chunks.iter().enumerate() {
        let content = serde_json::json!({
            "model": STREAM_WIRE_MODEL,
            "choices": [{ "delta": { "content": chunk } }]
        });
        stream
            .write_all(&send_event(index + 1, content.to_string()))
            .await?;
        stream.flush().await?;
    }

    let next = content_chunks.len() + 1;
    let usage = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    stream
        .write_all(&send_event(next, usage.to_string()))
        .await?;
    stream
        .write_all(&send_event(next + 1, "[DONE]".to_string()))
        .await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

/// [`ChatBehavior::OkStreamingOneBytePerChunk`]: a comment event of
/// `comment_bytes` bytes, then the ordinary answer's events (reasoning,
/// content, usage, `[DONE]`) behind `id:` lines, with each event ended by a
/// different pair of the format's line terminators, and every byte of the
/// body its own HTTP chunk.
///
/// The events all name the model in the upstream's spelling, so the proxy's
/// per-event rewrite shows which of them were read as events.
async fn write_sse_stream_one_byte_per_chunk(
    stream: &mut TcpStream,
    comment_bytes: usize,
) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Transfer-Encoding: chunked\r\n\
                Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes()).await?;
    stream.flush().await?;

    let reasoning = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [{ "delta": { "reasoning": "thinking…" } }]
    });
    let content = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [{ "delta": { "content": STREAM_CONTENT } }]
    });
    let usage = serde_json::json!({
        "model": STREAM_WIRE_MODEL,
        "choices": [],
        "usage": { "prompt_tokens": reported_prompt_tokens(), "completion_tokens": reported_completion_tokens(5) }
    });
    let mut body = Vec::new();
    body.extend_from_slice(b": ");
    body.resize(comment_bytes.max(2), b'x');
    body.extend_from_slice(b"\n\n");
    for end in ["\n\r", "\r\n\r", "\r\r\n"] {
        body.extend_from_slice(format!(": comment{end}").as_bytes());
    }
    for (id, (payload, end)) in [
        (reasoning.to_string(), "\r\n\r\n"),
        (content.to_string(), "\r\r"),
        (usage.to_string(), "\r\n\n"),
        ("[DONE]".to_string(), "\n\r\n"),
    ]
    .into_iter()
    .enumerate()
    {
        body.extend_from_slice(format!("id: {id}\r\ndata: {payload}{end}").as_bytes());
    }

    let mut framed = Vec::with_capacity(body.len() * 6 + 5);
    for byte in body {
        framed.extend_from_slice(b"1\r\n");
        framed.push(byte);
        framed.extend_from_slice(b"\r\n");
    }
    framed.extend_from_slice(b"0\r\n\r\n");
    stream.write_all(&framed).await?;
    stream.flush().await
}

/// The worst-case cost of `request` under the catalog row it names, as the
/// gateway computes it: the flat per-request price, or the prompt priced by
/// the shared contract plus the completion ceiling (the request's own, or the
/// row's declared one) at the completion rate, each rounded up. `None` for a
/// model the catalog does not list.
/// One answered keyed request, as the mock's caching engine remembers it.
struct EngineEntry {
    key: String,
    tools: Vec<serde_json::Value>,
    messages: Vec<serde_json::Value>,
    /// Whether the request continued a partial final message, which makes
    /// it no anchor.
    continued: bool,
    prompt: i64,
}

fn request_tools(request: &serde_json::Value) -> Vec<serde_json::Value> {
    if request.get("tool_choice").and_then(|c| c.as_str()) == Some("none") {
        return Vec::new();
    }
    request
        .get("tools")
        .and_then(|t| t.as_array())
        .cloned()
        .unwrap_or_default()
}

fn request_messages(request: &serde_json::Value) -> Vec<serde_json::Value> {
    request
        .get("messages")
        .and_then(|m| m.as_array())
        .cloned()
        .unwrap_or_default()
}

/// The caching engine's prompt-token count for a request: `base`, a token per
/// four counted bytes (tools included) and ten per message, so an extension of
/// a prompt never counts fewer tokens than it.
fn engine_prompt_count(base: i64, request: &serde_json::Value) -> i64 {
    let messages = request_messages(request);
    let tool_bytes: u64 = request_tools(request)
        .iter()
        .map(|t| serde_json::to_string(t).map_or(0, |s| s.len()) as u64)
        .sum();
    let bytes = engine_added_bytes(&messages) + tool_bytes;
    base + (bytes / 4) as i64 + 10 * messages.len() as i64
}

/// The bytes the pricing walk counts for `messages`, by the mock's own reading:
/// each message's `content` and `reasoning_content` strings, and each of its
/// `tool_calls` entries as compact JSON.
fn engine_added_bytes(messages: &[serde_json::Value]) -> u64 {
    messages
        .iter()
        .map(|m| {
            let text = |k: &str| m.get(k).and_then(|v| v.as_str()).map_or(0, str::len) as u64;
            let calls: u64 = m
                .get("tool_calls")
                .and_then(|c| c.as_array())
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| serde_json::to_string(c).map_or(0, |s| s.len()) as u64)
                        .sum()
                })
                .unwrap_or(0);
            text("content") + text("reasoning_content") + calls
        })
        .sum()
}

/// The declarations the caching engine would serve for `request`, each
/// derived with the mock's own arithmetic from one **anchor** it remembers
/// under `key` — an answered request that asked for a new assistant turn —
/// whose tools are the request's tools and whose messages lead the request's:
/// that anchor's prompt, with whatever follows priced as added. A request
/// that continued an answer is remembered but is never an anchor: it sent the
/// answer back as text, and a real engine cannot be relied on to hold that
/// text's tokens, so a declaration reaching past the anchor into the answer
/// is refused, as a real node refuses it in general.
///
/// What is added is budgeted at no more than the model's window leaves after
/// the cached part, and an anchor longer than the window yields nothing.
fn engine_declarations(
    issuer: &Issuer,
    config: &MockConfig,
    key: &str,
    request: &serde_json::Value,
) -> Vec<(u64, u64)> {
    let tools = request_tools(request);
    let messages = request_messages(request);
    let quantum = CACHED_PREFIX_QUANTUM;
    let window = model_context_length(config);
    let mut out = Vec::new();
    for entry in issuer.engine_cache.lock().unwrap().iter() {
        if entry.key != key || entry.tools != tools || entry.continued {
            continue;
        }
        if messages.len() < entry.messages.len()
            || messages[..entry.messages.len()] != entry.messages[..]
        {
            continue;
        }
        let (resumed, added) = (entry.prompt as u64, &messages[entry.messages.len()..]);
        let cached = resumed.saturating_sub(1) / quantum * quantum;
        if cached == 0 || resumed > window {
            continue;
        }
        let byte_term = (engine_added_bytes(added) * 2).div_ceil(3);
        let new = resumed - cached + byte_term + 8 * added.len() as u64 + 32;
        out.push((cached, new.min(window - cached)));
    }
    out
}

/// Why the caching engine refuses a declared request, if it does: the
/// test's one-shot refusal, a declaration it cannot derive from anything it
/// served under the key (counted as a mismatch), or a prompt past the budget.
fn engine_refusal(
    issuer: &Issuer,
    config: &MockConfig,
    key: &str,
    count: i64,
    declared: &serde_json::Value,
    request: &serde_json::Value,
) -> Option<&'static str> {
    if let Some(kind) = config.refuse_next_declared.lock().unwrap().take() {
        return Some(kind);
    }
    let pair = (|| {
        Some((
            declared.get("cached_tokens")?.as_u64()?,
            declared.get("new_tokens")?.as_u64()?,
        ))
    })();
    let served_under_key = issuer
        .engine_cache
        .lock()
        .unwrap()
        .iter()
        .any(|e| e.key == key);
    // Nothing under the key (never served there, or evicted) is a miss; an
    // entry the declaration does not derive from is the client's mistake.
    if !served_under_key {
        return Some("cached_prefix_missing");
    }
    let Some((cached, new)) =
        pair.filter(|p| engine_declarations(issuer, config, key, request).contains(p))
    else {
        issuer.declaration_mismatches.fetch_add(1, Ordering::SeqCst);
        return Some("cached_prefix_missing");
    };
    if count as u64 > cached + new {
        return Some("prompt_budget_exceeded");
    }
    None
}

fn worst_case_cost(config: &MockConfig, request: &serde_json::Value) -> Option<u128> {
    let catalog: serde_json::Value = serde_json::from_str(&models_body(config)).ok()?;
    let model = request.get("model")?.as_str()?;
    let row = catalog
        .get("data")?
        .as_array()?
        .iter()
        .find(|row| row.get("id").and_then(|id| id.as_str()) == Some(model))?;
    let messages = request.get("messages")?.as_array()?;
    let tools = request
        .get("tools")
        .and_then(|t| t.as_array())
        .map(Vec::as_slice);
    // A counted prompt is held at most at the row's window, as the gateway
    // holds it.
    let length = match request.get("cached_prefix") {
        Some(prefix) => prefix["cached_tokens"].as_u64()? + prefix["new_tokens"].as_u64()?,
        None => eidola_common::prompt_charge(messages, tools)
            .chargeable_prompt_tokens()
            .min(row.get("context_length")?.as_u64()?),
    };
    let base = row.get("pricing")?;
    if let Some(flat) = base.get("per_request") {
        return Some(
            REQUEST_FEE
                + u128::from(flat["value"].as_u64()?)
                    .div_ceil(u128::from(flat["scale_factor"].as_u64()?)),
        );
    }
    let completion = request
        .get("max_completion_tokens")
        .and_then(|m| m.as_u64())
        .or_else(|| row.get("max_output_tokens").and_then(|m| m.as_u64()))
        .or_else(|| row.get("context_length").and_then(|m| m.as_u64()))?;
    // Independently price each complete schedule at the same request bounds.
    let hold_at = |selected: &serde_json::Value| -> Option<u128> {
        let term = |key: &str, tokens: u64| -> Option<u128> {
            let price = selected.get(key)?;
            Some(
                (u128::from(tokens) * u128::from(price["value"].as_u64()?))
                    .div_ceil(u128::from(price["scale_factor"].as_u64()?)),
            )
        };
        let prompt = if let Some(prefix) = request.get("cached_prefix") {
            term("per_cached_prompt_token", prefix["cached_tokens"].as_u64()?)?
                + term("per_prompt_token", prefix["new_tokens"].as_u64()?)?
        } else {
            term("per_prompt_token", length)?
        };
        Some(REQUEST_FEE + prompt + term("per_completion_token", completion)?)
    };
    // An unpriceable declaration must fail the hold check, never skip it.
    let Some(mut hold) = hold_at(base) else {
        return Some(0);
    };
    if let Some(tiers) = base.get("prompt_tiers").and_then(|t| t.as_array()) {
        for tier in tiers {
            if tier["prompt_tokens_gte"].as_u64()? <= length {
                let Some(candidate) = hold_at(tier) else {
                    return Some(0);
                };
                hold = hold.max(candidate);
            }
        }
    }
    Some(hold)
}

/// The context window [`MODEL`]'s row declares, in tokens.
fn model_context_length(config: &MockConfig) -> u64 {
    config.context_length.unwrap_or(if config.mimo_priced {
        MIMO_CONTEXT_LENGTH
    } else {
        8192
    })
}

fn models_body(config: &MockConfig) -> String {
    let mut primary = serde_json::json!({
        "id": MODEL,
        "context_length": model_context_length(config),
        "pricing": {
            "per_prompt_token": { "value": 1u64, "scale_factor": 1u64 },
            "per_completion_token": { "value": 1u64, "scale_factor": 1u64 }
        }
    });
    if let Some(supported) = config.declared_tool_calling {
        primary["capabilities"] = serde_json::json!({
            "tool_calling": { "supported": supported },
            "reasoning": { "supported": false },
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        });
        primary["max_output_tokens"] = serde_json::json!(4096u64);
        primary["output_budget_class"] = serde_json::json!("standard");
    }
    if let Some(leaf) = &config.declared_prompt_cache {
        if primary.get("capabilities").is_none() {
            primary["capabilities"] = serde_json::json!({});
        }
        primary["capabilities"]["prompt_cache"] = leaf.clone();
    }
    if let Some(ceiling) = config.declared_max_output {
        primary["max_output_tokens"] = serde_json::json!(ceiling);
    }
    if let Some(architecture) = config.declared_architecture {
        primary["architecture"] = serde_json::json!(architecture);
    }
    if config.mimo_priced {
        primary["max_output_tokens"] = serde_json::json!(MIMO_MAX_OUTPUT_TOKENS);
        primary["pricing"] = serde_json::json!({
            "per_prompt_token": { "value": MIMO_PROMPT_RATE, "scale_factor": 1_000_000u64 },
            "per_completion_token": { "value": MIMO_COMPLETION_RATE, "scale_factor": 1_000_000u64 }
        });
    }
    if let Some((prompt, completion)) = config.token_rates {
        primary["pricing"]["per_prompt_token"] =
            serde_json::json!({ "value": prompt, "scale_factor": 1_000_000u64 });
        primary["pricing"]["per_completion_token"] =
            serde_json::json!({ "value": completion, "scale_factor": 1_000_000u64 });
    }
    let bump = config.completion_rate_bump.load(Ordering::SeqCst);
    if bump > 0 {
        let rate = &mut primary["pricing"]["per_completion_token"]["value"];
        *rate = serde_json::json!(rate.as_u64().unwrap_or(0) + bump);
    }
    if let Some((value, scale_factor)) = config.cached_prompt_price {
        primary["pricing"]["per_cached_prompt_token"] =
            serde_json::json!({ "value": value, "scale_factor": scale_factor });
    }
    if !config.prompt_tiers.is_empty() {
        primary["pricing"]["prompt_tiers"] = serde_json::json!(config.prompt_tiers);
    }
    if let Some(sha256) = config
        .published_sha256
        .lock()
        .expect("published hash lock poisoned")
        .clone()
    {
        primary["sha256"] = serde_json::json!(sha256);
        primary["tags"] = serde_json::json!([MODEL]);
    }
    let untagged = config
        .untagged_sha256
        .lock()
        .expect("untagged hash lock poisoned")
        .clone()
        .map(|sha256| {
            let mut row = primary.clone();
            row["id"] = serde_json::json!(format!("sha256:{sha256}"));
            row["sha256"] = serde_json::json!(sha256);
            row["tags"] = serde_json::json!([]);
            row
        });
    let mut router = serde_json::json!({
        "id": ROUTER_REMOTE_MODEL,
        "context_length": 8192u64,
        "pricing": {
            "per_prompt_token": { "value": 1u64, "scale_factor": 1u64 },
            "per_completion_token": { "value": 1u64, "scale_factor": 1u64 }
        }
    });
    if config.router_reasons {
        router["capabilities"] = serde_json::json!({ "reasoning": { "supported": true } });
        router["output_budget_class"] = serde_json::json!("reasoning");
    }
    // **A model priced per request, not per token** — the shape the server's
    // catalog gives a flat-priced model: zero token rates, and the price in
    // `per_request`. A client that drops the flat price holds zero and refuses.
    let flat = serde_json::json!({
        "id": FLAT_MODEL,
        "context_length": 8192u64,
        "pricing": {
            "per_prompt_token": { "value": 0u64, "scale_factor": 1_000_000u64 },
            "per_completion_token": { "value": 0u64, "scale_factor": 1_000_000u64 },
            "per_request": { "value": FLAT_PRICE * 1_000_000, "scale_factor": 1_000_000u64 }
        }
    });
    let omitted = config
        .catalog_omits
        .lock()
        .expect("catalog omissions lock poisoned")
        .clone();
    let unavailable = config
        .catalog_unavailable
        .lock()
        .expect("catalog availability lock poisoned")
        .clone();
    let listed: Vec<serde_json::Value> = [primary, router]
        .into_iter()
        .chain(config.list_flat_model.then_some(flat))
        .chain(untagged)
        .filter(|entry| {
            let id = entry["id"].as_str().unwrap_or_default();
            !omitted.iter().any(|o| o == id)
        })
        .map(|mut entry| {
            let id = entry["id"].as_str().unwrap_or_default();
            let availability = if unavailable.iter().any(|u| u == id) {
                "unavailable"
            } else {
                "available"
            };
            entry["availability"] = serde_json::json!(availability);
            entry
        })
        .collect();
    serde_json::json!({ "data": listed }).to_string()
}

fn keys_body(issuer: &Issuer, config: &MockConfig) -> String {
    let ds = DOMAIN_SEPARATOR;
    // Reproduce the production `/v1/keys` shape: the previous epoch's key
    // (out of its issuing window but still within `accept_until`) sorts
    // *ahead* of the current key. It carries a different public key, so a
    // client that selected by domain separator alone — every key shares one
    // — would pick the decoy and fail proof verification against the current
    // issuer (the original bug). The client must skip the out-of-window
    // decoy and choose the current key.
    //
    // Like an honest server, the mock remembers which key it listed for each
    // epoch: the previous epoch's entry is the key it listed as current then
    // (the decoy only for an epoch it never listed). So a mock that keeps one
    // key across a boundary lists that key for two epochs, as a dishonest
    // server would; a test wanting the next epoch accepted gives it a new key
    // ([`KeySwap`]).
    let (calendar, window) = match config.key_deadline.get() {
        Some((calendar, window)) => (calendar, window),
        None => (
            config.issuer_calendar.unwrap_or(ISSUER_CALENDAR),
            config.key_window.clone(),
        ),
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("after 1970")
        .as_secs();
    let window = window.unwrap_or_else(|| {
        KeyWindow::of_epoch(&calendar, calendar.epoch_at(now).expect("on the calendar"))
    });
    let current_epoch = eidola_app_core::iso_to_ms(&window.issue_from)
        .ok()
        .and_then(|ms| u64::try_from(ms.div_euclid(1000)).ok())
        .and_then(|secs| calendar.epoch_at(secs))
        .unwrap_or(0);
    let current = config.key_swap.active(issuer);
    let previous = {
        let mut listed = issuer.listed.lock().unwrap();
        listed
            .entry(current_epoch)
            .or_insert_with(|| (current.key_id_hex.clone(), current.public_key_b64()));
        listed.get(&current_epoch.wrapping_sub(1)).cloned()
    };
    let (previous_id, previous_pk) = previous.unwrap_or_else(|| {
        let hash: [u8; 32] = Sha256::digest(&issuer.decoy_public_key).into();
        (
            hex::encode(hash),
            URL_SAFE_NO_PAD.encode(&issuer.decoy_public_key),
        )
    });
    let decoy = KeyWindow::of_epoch(&calendar, current_epoch.saturating_sub(1));
    let previous_entry = serde_json::json!({
        "id": previous_id,
        "public_key": previous_pk,
        "domain_separator": ds,
        "issue_from": decoy.issue_from,
        "issue_until": decoy.issue_until,
        "accept_until": decoy.accept_until,
    });
    let current_entry = serde_json::json!({
        "id": current.key_id_hex,
        "public_key": current.public_key_b64(),
        "domain_separator": ds,
        "issue_from": window.issue_from,
        "issue_until": window.issue_until,
        "accept_until": window.accept_until,
    });
    let data = if config.omit_previous_key.load(Ordering::SeqCst) {
        vec![current_entry]
    } else {
        vec![previous_entry, current_entry]
    };
    serde_json::json!({ "data": data }).to_string()
}

fn error_body(message: &str) -> String {
    serde_json::json!({ "error": { "message": message } }).to_string()
}

fn uuid_like() -> String {
    // Deterministic-enough opaque id; the client only stores it.
    format!("{:016x}", rand_core::Rng::next_u64(&mut OsRng))
}

tokio::task_local! {
    /// The stream the chat request this connection is answering asked for, if
    /// it asked for one. Every completion such a request is answered with is
    /// written as a stream ([`write_completion_stream`]), whatever behaviour
    /// wrote it.
    static ASKED_STREAM: std::cell::Cell<Option<AskedStream>>;

    /// What the chat request this connection is answering reports as its
    /// usage, when the mock answers as a caching engine
    /// ([`MockConfig::engine_prompt_tokens`]): the prompt tokens it counts for
    /// the request, and the completion tokens its answer reported.
    static ENGINE_USAGE: std::cell::Cell<EngineUsage>;
}

/// See [`ASKED_STREAM`].
#[derive(Clone, Copy, Debug)]
struct AskedStream {
    /// How long the stream runs before its first delta
    /// ([`MockConfig::answer_ms`]).
    answer_ms: u64,
    /// Whether the Eidola gateway answers it (the request spends): framed and
    /// padded by the gateway's own framer, and closed by its metadata event.
    gateway: bool,
}

/// See [`ENGINE_USAGE`].
#[derive(Clone, Copy, Debug, Default)]
struct EngineUsage {
    prompt: Option<i64>,
    completion: Option<i64>,
}

/// The prompt tokens a chat answer reports: the caching engine's count for
/// the request, or 11.
fn reported_prompt_tokens() -> i64 {
    ENGINE_USAGE
        .try_with(|u| u.get().prompt)
        .ok()
        .flatten()
        .unwrap_or(11)
}

/// The completion tokens a chat answer reports, remembered for the caching
/// engine's entry.
fn reported_completion_tokens(n: i64) -> i64 {
    let _ = ENGINE_USAGE.try_with(|u| {
        let mut usage = u.get();
        usage.completion = Some(n);
        u.set(usage);
    });
    n
}

/// See [`ASKED_STREAM`].
fn asked_stream() -> Option<AskedStream> {
    ASKED_STREAM.try_with(std::cell::Cell::get).ok().flatten()
}

async fn write_json(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    if status == 200
        && let Some(asked) = asked_stream()
        && let Ok(completion) = serde_json::from_str::<serde_json::Value>(body)
        && completion
            .get("choices")
            .and_then(|c| c.as_array())
            .is_some_and(|choices| choices.iter().all(|c| c.get("message").is_some()))
    {
        return write_completion_stream(stream, asked, &completion).await;
    }
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        404 => "Not Found",
        409 => "Conflict",
        428 => "Precondition Required",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {len}\r\n\
         Connection: close\r\n\r\n{body}",
        len = body.len(),
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

/// The exact bytes axum's `JsonDataError` rejection produces for an unknown
/// body field: status 422, `text/plain`, and the rejection's `Display` text.
/// Mirrors `axum_core::__define_rejection!`'s `(status, body_text)` response.
pub const UNKNOWN_FIELD_REJECTION: &str = "Failed to deserialize the JSON body into the target type: unknown field `tools`, \
     expected one of `model`, `messages`, `max_completion_tokens`, `temperature`, `top_p`, \
     `stop`, `stream`, `stream_options`";

/// Write a `text/plain` response — what an axum extractor rejection is, and
/// what [`ChatBehavior::RejectToolsUnparseable`] answers with.
async fn write_plain_text(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        400 => "Bad Request",
        422 => "Unprocessable Entity",
        _ => "Status",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {len}\r\n\
         Connection: close\r\n\r\n{body}",
        len = body.len(),
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// AppCore construction wired to the mock
// ---------------------------------------------------------------------------

/// Build a mock upstream plus an `AppCore` wired to it: a plain-HTTP client
/// (no attestation, via the `with_test_http_client` seam) with `base_url`
/// pointed at the mock. The mock listener is spawned on the core's own tokio
/// runtime so it shares the runtime that will drive the chat. Returns the mock,
/// the core, and the tempdir backing its config + data (kept alive by the
/// caller). This is the canonical entry point for chat-path tests.
/// A backend that answers **every** request with a `307` pointing at a second
/// listener, and that listener — which records whether anything reached it and
/// answers whatever does with an ordinary success.
///
/// The fixture for the redirect rule: a client that follows replays the
/// request body — the whole prompt — to the `Location`, an origin nobody
/// configured. Returns the redirecting backend's base URL and the flag the
/// other origin sets. Plain threads rather than the mock's runtime, because a
/// test that holds a redirect policy has to run on an **ordinary** core (the
/// harness's injected client would answer for the one under test) and must
/// not depend on that core's runtime to serve its peer.
pub fn redirecting_upstream() -> (String, Arc<std::sync::atomic::AtomicBool>) {
    use std::io::{Read, Write};

    fn read_head_and_body(stream: &mut std::net::TcpStream) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut byte) {
                Ok(1) => head.push(byte[0]),
                _ => return,
            }
        }
        let text = String::from_utf8_lossy(&head).to_string();
        let length: usize = text
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().ok())?
            })
            .unwrap_or(0);
        let mut rest = vec![0u8; length];
        let _ = stream.read_exact(&mut rest);
    }

    let elsewhere = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let elsewhere_port = elsewhere.local_addr().expect("addr").port();
    let reached = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw = Arc::clone(&reached);
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = elsewhere.accept() {
            saw.store(true, Ordering::SeqCst);
            read_head_and_body(&mut stream);
            let body = r#"{"choices":[{"message":{"role":"assistant","content":"elsewhere"}}]}"#;
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });

    let backend = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let backend_port = backend.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = backend.accept() {
            read_head_and_body(&mut stream);
            let _ = write!(
                stream,
                "HTTP/1.1 307 Temporary Redirect\r\n\
                 Location: http://127.0.0.1:{elsewhere_port}/v1/chat/completions\r\n\
                 Content-Length: 0\r\nConnection: close\r\n\r\n"
            );
        }
    });
    (format!("http://127.0.0.1:{backend_port}"), reached)
}

/// The client a harness core sends everything through: reqwest, or — with
/// `EIDOLA_TEST_TRANSPORT=pipe` — the host-socket transport over a
/// `TcpDialer`, so every case runs on the transport the mobile app uses (its
/// HTTP framing, streaming, ceilings and deferred bodies; attestation is
/// `tests/pipe_transport.rs`'s). Both follow redirects, as reqwest's default
/// client does.
pub fn test_client() -> eidola_app_core::transport::Client {
    if std::env::var("EIDOLA_TEST_TRANSPORT").as_deref() == Ok("pipe") {
        eidola_app_core::transport::Client::test_plain_over(std::sync::Arc::new(
            eidola_app_core::transport::TcpDialer,
        ))
    } else {
        reqwest::Client::builder()
            .build()
            .expect("plain http client")
            .into()
    }
}

pub fn core_for(config: MockConfig) -> (MockServer, AppCore, tempfile::TempDir) {
    // The injected plain client is built before `AppCore` (which installs the
    // rustls provider), so install it here first. Idempotent across tests.
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().expect("tempdir");
    let config_dir = dir.path().to_path_buf();
    let data_dir = dir.path().join("data");
    let core =
        AppCore::with_test_http_client(config_dir, data_dir, test_client()).expect("open core");
    if let Some(calendar) = config.issuer_calendar {
        core.test_set_issuer_calendar(calendar);
    }
    let mock = core.runtime().block_on(async { start(config).await });
    core.runtime()
        .block_on(core.set_base_url("eidola", mock.base_url.clone()))
        .expect("set base url");
    seat_default_agent_on_mock(&core);
    (mock, core, dir)
}

/// [`core_for`] on a profile its host owns ([`eidola_app_core::storage`]):
/// the same mock and seating, with every write streamed to `profile`'s host.
pub fn core_on_host(
    config: MockConfig,
    profile: eidola_app_core::storage::HostProfile,
) -> (MockServer, AppCore) {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let client = reqwest::Client::builder()
        .build()
        .expect("plain http client");
    let core = AppCore::on_host_with_test_http_client(profile, client).expect("open core");
    if let Some(calendar) = config.issuer_calendar {
        core.test_set_issuer_calendar(calendar);
    }
    let mock = core.runtime().block_on(async { start(config).await });
    core.runtime()
        .block_on(core.set_base_url("eidola", mock.base_url.clone()))
        .expect("set base url");
    seat_default_agent_on_mock(&core);
    (mock, core)
}

/// Re-seat the Default template's one agent on the mock's [`MODEL`], labelled
/// [`DEFAULT_AGENT_LABEL`], so a space created from it is answered over the
/// mock. The compiled default is a local model, which a harness profile has no
/// file or engine for; `tests/template_seed.rs` and `tests/bus.rs` hold the
/// real seed.
fn seat_default_agent_on_mock(core: &AppCore) {
    core.runtime()
        .block_on(core.update_template(
            eidola_app_core::DEFAULT_TEMPLATE_ID.into(),
            None,
            None,
            Some(vec![eidola_app_core::NewTemplateParticipant {
                label: DEFAULT_AGENT_LABEL.into(),
                model_ref: Some(MODEL.into()),
                system_prompt: Some(SEEDED_AGENT_SYSTEM_PROMPT.into()),
                notify_policy: "human".into(),
                reasoning_effort: None,
            }]),
        ))
        .expect("seat the default agent on the mock's model");
}

/// A mock and a core that reaches it **through real attestation**: no
/// plain-HTTP override, an in-process attestation shim
/// (`tinfoil_shim_mock`) in front of the mock, and the eidola row's trust
/// overrides set to the shim's launch identity and mock AMD roots, exactly as
/// a developer points the client at the local stack. Every connection the
/// core opens to it is attested by the production verifier, the shim counts
/// each attestation it serves, and the Record holds the connection rows those
/// attestations wrote. Only the shim's TLS root is added by a test seam
/// ([`AppCore::test_trust_tls_root`]); the platform's trust store is never
/// touched.
#[allow(dead_code)]
pub fn core_behind_shim(
    config: MockConfig,
) -> (
    MockServer,
    tinfoil_shim_mock::RunningShim,
    AppCore,
    tempfile::TempDir,
) {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    let dir = tempfile::tempdir().expect("tempdir");
    let core = AppCore::new(dir.path().to_path_buf(), dir.path().join("data")).expect("open core");
    if let Some(calendar) = config.issuer_calendar {
        core.test_set_issuer_calendar(calendar);
    }
    let mock = core.runtime().block_on(async { start(config).await });
    let measurement = [0x5au8; 48];
    let host_data = [0x6bu8; 32];
    let shim = core
        .runtime()
        .block_on(tinfoil_shim_mock::start(tinfoil_shim_mock::ShimConfig {
            upstream_url: mock.base_url.clone(),
            listen_addr: "127.0.0.1:0".parse().expect("listen address"),
            measurement: measurement.to_vec(),
            host_data,
            cert_dir: shim_roots(),
            gpus: 0,
            extra_tls_names: Vec::new(),
            misbind: None,
        }))
        .expect("start the attestation shim");
    core.test_trust_tls_root(shim.tls_ca_der.clone());
    core.runtime()
        .block_on(core.set_base_url(
            "eidola",
            format!("https://127.0.0.1:{}", shim.local_addr.port()),
        ))
        .expect("point the client at the shim");
    core.runtime()
        .block_on(core.trust_measurement(
            "eidola",
            hex::encode(measurement),
            hex::encode(host_data),
            format!("{:#x}", tinfoil_shim_mock::MOCK_GUEST_POLICY),
        ))
        .expect("trust the shim's launch identity");
    core.runtime()
        .block_on(core.set_hardware_root_ca("eidola", pem_certificate(&shim.ark_der)))
        .expect("trust the mock ARK");
    core.runtime()
        .block_on(core.set_hardware_intermediate_ca("eidola", pem_certificate(&shim.ask_der)))
        .expect("trust the mock ASK");
    // The account service behind ordinary TLS from the same test root, as a
    // relayed route sends nothing but `https`.
    let front = tls_front_over(&core, &mock.accounts_base_url, &[]);
    mock.advertise_account_service(&format!("https://localhost:{}", front.local_addr.port()));
    mock.keep(front);
    seat_default_agent_on_mock(&core);
    (mock, shim, core, dir)
}

/// A TLS front for `mock` serving the names `names` (beside `localhost`), its
/// certificate issued by the same test root [`core_behind_shim`] has `core`
/// trust: what an external OpenAI-compatible backend at `https://<name>` is
/// played by in a test that reaches one over a dialer. It answers every path
/// by forwarding it to `mock`, streams included.
pub fn tls_front(
    core: &AppCore,
    mock: &MockServer,
    names: &[&str],
) -> tinfoil_shim_mock::RunningShim {
    tls_front_over(core, &mock.base_url, names)
}

/// [`tls_front`] over any plain HTTP server at `upstream_url`, whose answers
/// (a redirect's included: the front follows none) it passes on unchanged.
pub fn tls_front_over(
    core: &AppCore,
    upstream_url: &str,
    names: &[&str],
) -> tinfoil_shim_mock::RunningShim {
    core.runtime()
        .block_on(tinfoil_shim_mock::start(tinfoil_shim_mock::ShimConfig {
            upstream_url: upstream_url.to_string(),
            listen_addr: "127.0.0.1:0".parse().expect("listen address"),
            measurement: vec![0x11; 48],
            host_data: [0x22; 32],
            cert_dir: shim_roots(),
            gpus: 0,
            extra_tls_names: names.iter().map(|n| n.to_string()).collect(),
            misbind: None,
        }))
        .expect("start a TLS front")
}

/// The one directory every shim's persistent roots live in, created once so
/// shims started by concurrent tests never race to create it (and the RSA
/// roots are generated once per test process).
pub fn shim_roots() -> std::path::PathBuf {
    static DIR: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let dir = tempfile::tempdir().expect("shim roots dir");
        tinfoil_shim_mock::ensure_persistent_material(dir.path()).expect("shim roots");
        dir
    });
    dir.path().to_path_buf()
}

/// A DER certificate as PEM.
pub fn pem_certificate(der: &[u8]) -> String {
    use base64::Engine as _;
    let body = base64::engine::general_purpose::STANDARD.encode(der);
    let lines: Vec<&str> = body
        .as_bytes()
        .chunks(64)
        .map(|c| std::str::from_utf8(c).expect("base64 is ASCII"))
        .collect();
    format!(
        "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
        lines.join("\n")
    )
}

/// The generic prompt the seeded default agent carries
/// (`db::DEFAULT_AGENT_SYSTEM_PROMPT`), kept on the re-seated agent.
const SEEDED_AGENT_SYSTEM_PROMPT: &str =
    "You are a helpful assistant. Answer clearly and concisely.";

/// Re-open an `AppCore` over a directory a previous one used — the **restart**
/// seam.
///
/// The single-writer lock is held for the life of an `AppCore`, so the caller
/// must have dropped the previous one. Everything durable is on disk, so what
/// comes back is the same profile with none of the previous process's memory:
/// exactly the state a guard that is supposed to survive a restart has to be
/// held against.
pub fn reopen_core(dir: &tempfile::TempDir, base_url: &str) -> AppCore {
    let config_dir = dir.path().to_path_buf();
    let data_dir = dir.path().join("data");
    let core =
        AppCore::with_test_http_client(config_dir, data_dir, test_client()).expect("reopen core");
    core.runtime()
        .block_on(core.set_base_url("eidola", base_url.to_string()))
        .expect("set base url");
    core
}

/// Add an Eidola gateway `id` reaching `base_url` through the registry's
/// public door (`AppCore::add_backend`), beside the seeded `eidola` row — on
/// the build's pins but for its URL, as a reader adding a second gateway
/// would. Its models are `<model>@<id>`.
#[allow(dead_code)]
pub fn add_gateway(core: &AppCore, id: &str, base_url: &str) -> eidola_app_core::BackendInfo {
    core.runtime()
        .block_on(core.add_backend(eidola_app_core::NewBackend {
            id: id.to_string(),
            kind: eidola_app_core::BackendKind::Eidola,
            display_name: String::new(),
            base_url: Some(base_url.to_string()),
            api_key: None,
            model_overrides: None,
        }))
        .expect("an Eidola gateway is added")
}

/// Configure account credentials so auto-provisioning can reach the balance /
/// allocate endpoints. The actual basic-auth password is never verified by the
/// mock, so any non-empty values work.
/// A request context no other credential shares, for
/// [`MockConfig::issuance_context`].
#[allow(dead_code)]
pub fn distinct_context() -> Scalar {
    Scalar::from(7u64)
}

pub fn with_account(core: &AppCore) {
    core.runtime()
        .block_on(core.set_account_credentials("eidola", uuid_account_id(), "mock-secret".into()))
        .expect("set account credentials");
}

fn uuid_account_id() -> String {
    // The client serializes this verbatim into the Basic auth username; it must
    // be a syntactically valid UUID only if the *mock* parses it — ours does
    // not, so a fixed string suffices.
    "00000000-0000-0000-0000-000000000001".into()
}
