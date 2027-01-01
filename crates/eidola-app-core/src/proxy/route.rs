//! The proxy's **space-free turn**: resolve, open, pay, call, record, settle.
//!
//! ## Why this is a sibling of the chore runner rather than a rider on it
//!
//! [`crate::utility`] is the existing precedent for a raw completion with no
//! space behind it: it routes through the backend registry, takes the
//! zero-spend path on an engine-backed reference, and provisions and settles
//! an ACT on a remote one. Everything about *paying* is the same shape here.
//!
//! What differs is what a person's tool is owed. The transport records every
//! request either makes ([`crate::transport::record`]); a proxied completion
//! adds the rest of the Record's contract — **one row per completion**, a
//! refusal before anything was sent included ([`Inner::record_proxy_refusal`]),
//! and this app's verdict on an exchange it did not accept — because a
//! person's tool asked for it, and the Record is where that person goes to see
//! what left this machine.
//!
//! So the split is: **opening is shared** ([`crate::Inner::open_route`]), and
//! **resolution is this module's own** ([`Inner::resolve_proxy_target`]),
//! because the row has to be read together with the permission to use it. That
//! row is what the opener acts on: an id that has come to name another backend
//! since is not looked up again ([`Target`]).
//!
//! ## Two allowlists, one rule
//!
//! The proxy **constructs** the upstream request; it never forwards one. That
//! is stated twice, because a downstream tool controls two things:
//!
//! - **Headers** — [`UpstreamHeaders`]. An enumerated set, so a header a
//!   future tool invents is dropped rather than passed.
//! - **Body fields** — [`ProxyRequest`]. Also an enumerated set, and not
//!   merely for symmetry: the Eidola server refuses any member its request
//!   type does not name, at every depth. What the proxy cannot honor is left
//!   out, or refused when the caller's key says to, and what would change the
//!   answer if it were honored is refused under any key
//!   ([`super::responses`]).
//!
//! What goes upstream is built by [`ProxyRequest::body`], of the same items and
//! by the same constructions as the app's own turns.

use crate::test_seams::Window;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use uuid::Uuid;

use super::LocalExposure;
use super::answer::{AnswerReader, WholeAnswer as Answered};
use super::contract::RequestRefusal;
pub use super::request::ProxyRequest;
use super::responses::Writer;
use crate::changes::Change;
use crate::error::AppError;
use crate::keyed::{CACHE_KEY_PLACEHOLDER, KeyedBody};
use crate::peer_read::MAX_RESPONSE_BYTES;
use crate::prefix_cache::{CacheScope, KeyIdentity, ResumePoint};
use crate::proxy_cache::{Anchor, Generated, ProxyCacheStore, ProxyLineage};
use crate::route::{Catalog, Opening, Requester, Route, Target, Upstream};
use crate::turn_items::Wire;
use crate::whole_answer::{NodeEvent, WholeAnswer};
use crate::{
    ChargePricing, EidolaResolved, EventScan, Inner, ModelInfo, backends, client_pool, db,
    is_event_stream, local_models, now_ms,
};
use eidola_common::engine_protocol::{CACHED_PREFIX_MEMBER, CachedPrefix};
use eidola_common::pricing::Prompt;

/// How long one backend has to answer `/v1/models` before it is treated as
/// unavailable for this listing.
///
/// A catalog read is a small request a healthy backend answers in
/// milliseconds; a local engine's is loopback. Ten seconds is generous enough
/// that a slow-but-working backend still contributes and short enough that a
/// wedged one costs a listing rather than the endpoint. It is deliberately
/// unrelated to a completion's own budget: a completion may legitimately take
/// minutes, and a bound covering both would be no bound at all.
const MODEL_LIST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// The per-backend catalog deadline in force, in milliseconds —
/// [`MODEL_LIST_TIMEOUT`] unless a test has shortened it. The seam moves the
/// number, never the mechanism, and it is compiled only for tests: see
/// `http::set_header_read_timeout_for_test` for why a
/// `#[doc(hidden)] pub fn` over a process-global atomic is not a test-only
/// seam at all.
#[cfg(feature = "test-support")]
static MODEL_LIST_TIMEOUT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn model_list_timeout() -> std::time::Duration {
    #[cfg(feature = "test-support")]
    {
        let ms = MODEL_LIST_TIMEOUT_MS.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            return std::time::Duration::from_millis(ms);
        }
    }
    MODEL_LIST_TIMEOUT
}

/// [`KEPT_CATALOG_FOR`], in the cache clock's milliseconds.
fn kept_catalog_ms() -> i64 {
    i64::try_from(KEPT_CATALOG_FOR.as_millis()).unwrap_or(i64::MAX)
}

/// Test-only: shorten the per-backend catalog deadline. `0` restores it.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn set_model_list_timeout_for_test(millis: u64) {
    MODEL_LIST_TIMEOUT_MS.store(millis, std::sync::atomic::Ordering::Relaxed);
}

/// How long a keyed route keeps the gateway catalog its lineage's client
/// fetched ([`client_pool::TurnClient::kept_catalog`]), so the lineage's next
/// requests are priced and pinned without asking again.
///
/// A few of the gateway's engine probe intervals: availability it publishes
/// is live, and a price or a tag moves only with a release. A request priced
/// or pinned by a catalog the gateway has moved past is refused and pays the
/// request fee, once per lineage: any refusal drops the kept catalog, and a
/// kept catalog that would refuse the model locally is fetched again first.
pub const KEPT_CATALOG_FOR: std::time::Duration = std::time::Duration::from_secs(30);

/// How long a streamed answer waits for its caller to make room for the next
/// event before taking the caller as gone ([`deliver`]). The gateway gives this
/// app the same allowance before it ends a stream nobody reads
/// (`eidola-server-gateway`'s `CLIENT_STALL_LIMIT`), so a turn stalled this
/// long behind its caller has already lost the rest of a billed answer.
const CALLER_STALL_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// The longest the Eidola gateway's stream may say nothing at all before the
/// read gives up on it, whether or not anyone is still waiting for the answer.
///
/// The gateway writes a frame on every tick from the moment it answers
/// (`eidola-server-gateway`'s `padding::TICK`, fifty milliseconds), whatever
/// its engine is doing, so silence is a gateway or a path that has stopped,
/// never a slow model. The bound a direct engine's padded stream is held to
/// ([`crate::direct_engine::STREAM_IDLE_LIMIT`]), for the same reason. A read
/// it ends is a read that failed: the hold settles from whatever refunds
/// arrived, and through recovery for their absence, as for any cut stream.
const GATEWAY_STREAM_IDLE: std::time::Duration = crate::direct_engine::STREAM_IDLE_LIMIT;

/// The deadline on a request to the Eidola gateway, connection to last byte.
///
/// Past the gateway's own deadline on a paid request (thirty minutes, as
/// [`crate::direct_engine::REQUEST_LIMIT`]) and the seconds it then takes to
/// hand over the refunds of a request it ended, so a gateway that is serving
/// always ends its own request first, refunds in band. What this bounds is a
/// gateway that has stopped before its head: the head of a request that
/// declares a cached prefix legitimately waits for the engine's admission as
/// long as the gateway's deadline allows, so no shorter bound fits it. A turn
/// whose caller has gone waits it out outside the proxy's cap
/// ([`super::work::MAX_SETTLING_COMPLETIONS`]).
const GATEWAY_REQUEST_LIMIT: std::time::Duration =
    crate::direct_engine::REQUEST_LIMIT.saturating_add(std::time::Duration::from_secs(60));

/// [`GATEWAY_STREAM_IDLE`] unless a test has shortened it, in milliseconds,
/// as [`MODEL_LIST_TIMEOUT_MS`] is.
#[cfg(feature = "test-support")]
static GATEWAY_STREAM_IDLE_TIMEOUT_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn gateway_stream_idle() -> std::time::Duration {
    #[cfg(feature = "test-support")]
    {
        let ms = GATEWAY_STREAM_IDLE_TIMEOUT_MS.load(std::sync::atomic::Ordering::Relaxed);
        if ms > 0 {
            return std::time::Duration::from_millis(ms);
        }
    }
    GATEWAY_STREAM_IDLE
}

/// Test-only: shorten the gateway stream's idle bound. `0` restores it.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub fn set_gateway_stream_idle_for_test(millis: u64) {
    GATEWAY_STREAM_IDLE_TIMEOUT_MS.store(millis, std::sync::atomic::Ordering::Relaxed);
}

/// How many route openings may run on after their callers went (see
/// `proxy_preflight`), each holding the request it was opening for: as many
/// as there are completion slots, so what a caller can leave behind is
/// bounded as what it can hold is.
static LEFT_OPENINGS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(super::work::MAX_ACTIVE_COMPLETIONS);

/// `work`, unless the caller goes first while nothing is owed, which is
/// `None`.
///
/// `caller` is the channel the caller is answered on, watched only for its
/// close. **What a caller's departure ends is the work nothing is owed for**:
/// an upstream that has stopped answering, a body being read for nobody.
/// With `owed`, the turn's ticket, the work is owed regardless (a hold still
/// to settle, whose refunds arrive at the end) and is awaited to its end; the
/// caller's departure meanwhile only moves the ticket out of the cap
/// ([`settling_without_caller`]). Biased so work already done is always taken
/// over noticing the departure.
async fn unless_caller_leaves<T, F: std::future::Future>(
    caller: &tokio::sync::mpsc::Sender<T>,
    owed: Option<&mut super::work::Ticket>,
    work: F,
) -> Option<F::Output> {
    if let Some(ticket) = owed {
        return Some(settling_without_caller(caller.closed(), ticket, work).await);
    }
    tokio::select! {
        biased;
        done = work => Some(done),
        () = caller.closed() => None,
    }
}

/// `work` awaited to its end, for a turn that owes a settlement whoever
/// waits for its answer; once `left` (the caller has gone) the turn's
/// `ticket` moves out of the proxy's cap into the count of turns settling for
/// departed callers ([`super::work::Ticket::caller_left`]), waiting for room
/// there if it is full. **The wait itself is untouched**: it ends when the
/// work does, on the same bounds, and the settlement after it is the same —
/// only which count the turn is held in changes.
async fn settling_without_caller<F: std::future::Future>(
    left: impl std::future::Future<Output = ()>,
    ticket: &mut super::work::Ticket,
    work: F,
) -> F::Output {
    let mut work = std::pin::pin!(work);
    if !ticket.is_settling() {
        tokio::select! {
            biased;
            done = &mut work => return done,
            () = left => {}
        }
        tokio::select! {
            biased;
            done = &mut work => return done,
            () = ticket.settle_when_room() => {}
        }
    }
    work.await
}

/// The failure a turn whose caller went away before its answer ends with:
/// what its Record row says, since nobody is left to be told. The row keeps
/// what had arrived by then ([`crate::transport::record`]); this says the
/// read stopped there, so it is never taken for the whole answer.
fn caller_left() -> AppError {
    AppError::Network {
        message: "the caller went away before the answer was read, and the read stopped there"
            .to_string(),
    }
}

/// One blocking upstream answer, read under [`MAX_RESPONSE_BYTES`].
type CappedBody = crate::peer_read::BoundedBody;

/// Read a blocking answer, bounded **as the bytes arrive**.
///
/// The reader is [`crate::peer_read::read_bounded`] — the crate's one rule for
/// reading from a peer — and what differs here is only the **ending**: an
/// oversized API answer is refused, while a proxied completion keeps what it
/// read, records it as the truncation it is, and answers the caller a gateway
/// failure, because the Record is evidence and a body that stopped at this
/// app's ceiling is a fact about the exchange. The ceiling is
/// [`MAX_RESPONSE_BYTES`] rather than the retention cap: what the Record keeps
/// and what this app may hold to answer one caller are different numbers, and
/// only the second bounds the process.
///
/// With `silence`, a body that says nothing for that long fails
/// ([`crate::peer_read::read_bounded_within`]).
async fn read_capped_body(
    response: crate::transport::Response,
    silence: Option<std::time::Duration>,
) -> Result<CappedBody, crate::peer_read::ReadFailure> {
    crate::peer_read::read_bounded_within(response, MAX_RESPONSE_BYTES, silence).await
}

/// How a proxied stream ended, as the Record has to state it: the transport
/// records the upstream exchange, and the delivery to the caller is this
/// app's to state beside it, as the row's verdict.
///
/// **The cap was the first face of "a partial must never claim to be whole";
/// this is the second.** A stream has three endings and two of them leave the
/// row saying something untrue if nothing names them: an upstream read *ended
/// on purpose* looks byte-for-byte like an upstream that finished, and a
/// delivery that stopped short looks like one that did not. Neither is visible
/// in `received` versus `kept`, which is why the cap's own marker cannot cover
/// it.
///
/// The note deliberately states **facts, not a ratio**. What reaches the caller
/// is *forwarded* bytes — an event carrying a refund is rebuilt on the way out
/// — so "M of N bytes delivered" would mix two counts that are not the same
/// unit. What is true and useful is which of the three endings happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamDelivery {
    /// The upstream closed on its own and everything it sent went downstream.
    Complete,
    /// The caller went away; the upstream was read to its end anyway, because
    /// a hold had to settle from the refund in its tail. What is recorded is
    /// the whole upstream answer — and is **not** what was delivered.
    CallerGoneReadOn,
    /// The caller went away and the upstream read ended with it. What is
    /// recorded stops where this app stopped reading, which is not where the
    /// upstream had stopped talking.
    CallerGoneReadEnded,
}

/// Which ending a stream had, from the two facts the loop records.
///
/// A pure decision so the Record's claim can be pinned without staging a
/// caller that vanishes mid-stream — an interleaving the in-memory transport
/// cannot schedule deterministically.
fn stream_delivery(downstream_gone: bool, read_ended_early: bool) -> StreamDelivery {
    match (downstream_gone, read_ended_early) {
        (false, _) => StreamDelivery::Complete,
        (true, false) => StreamDelivery::CallerGoneReadOn,
        (true, true) => StreamDelivery::CallerGoneReadEnded,
    }
}

/// A proxied stream's verdict: its failure, and how its delivery ended when
/// that was short of complete.
fn verdict_of(read_error: Option<&AppError>, delivery: StreamDelivery) -> Option<String> {
    match (read_error, delivery.note()) {
        (None, None) => None,
        (Some(error), None) => Some(error.to_string()),
        (None, Some(note)) => Some(note.to_string()),
        (Some(error), Some(note)) => Some(format!("{error}; {note}")),
    }
}

impl StreamDelivery {
    fn note(self) -> Option<&'static str> {
        match self {
            StreamDelivery::Complete => None,
            StreamDelivery::CallerGoneReadOn => Some(
                "the caller disconnected or stopped reading before the end: the upstream \
                 response was read in full and is not what was delivered",
            ),
            // No cause is claimed for the read's end: a departure ends it on
            // a route with nothing to settle, and a transport failure or an
            // oversized event can end it while a drain was running — each
            // with the same consequence, which is all this note states.
            StreamDelivery::CallerGoneReadEnded => Some(
                "the caller disconnected or stopped reading, and the upstream read did not \
                 run to its end: the response stops where this app stopped reading, not where \
                 the upstream stopped sending",
            ),
        }
    }
}

/// The complete set of headers the proxy puts on an upstream request.
///
/// **This is an allowlist, and that is the point.** Denylisting the two
/// headers we know to be dangerous today would pass the third one a tool
/// invents tomorrow; enumerating what the flow requires means anything else is
/// dropped without anyone having to think of it first.
///
/// The members, and why each is here:
///
/// - **`Content-Type: application/json`** — the request has a JSON body.
/// - **`Accept`** — `text/event-stream` on a streaming request (the same header
///   the app's own streaming turns send), `application/json` otherwise. Stated
///   on both because reqwest inserts an `Accept: */*` of its own where the
///   request carries none: an unstated header is not an absent one.
/// - **`x-eidola-weights-sha256`** — a direct engine's only: the weights it
///   must serve, which it refuses the request without.
/// - **`Authorization`** — an external backend's own key, or a direct
///   engine's token. **Never the
///   downstream's**, and never an Eidola spend, which travels in the body's
///   `credentials` member ([`build_upstream_request`]). A downstream `Authorization`
///   authenticates the tool *to the proxy* and is consumed there; the two
///   credentials share a header name and nothing else.
///
/// What is deliberately absent: everything else. **`traceparent`** above all:
/// the Eidola server records a request that carries a sampled one on its own,
/// instead of only counting it, and a tool's OpenTelemetry instrumentation
/// puts one on every call, so forwarding it would take the tool's requests out
/// of the aggregate-only guarantee with nobody having decided to, and link
/// them by its trace ids. `User-Agent`, `X-Request-Id`,
/// `Cookie`, `tracestate`, a vendor's own `x-*` — a header the proxy did not
/// decide to send does not go.
///
/// **Including the ones nobody wrote here.** An enumeration is only true if
/// nothing underneath it adds a header of its own, so a proxied route's client
/// is built for [`crate::transport::Purpose::Proxy`], which sets no
/// `User-Agent`. What is left on the wire besides this list is HTTP's own
/// framing (`Host`, `Content-Length`): the protocol, not a fact about this app.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamHeaders {
    /// `Some` iff the route carries an external backend's key, or a direct
    /// engine's token.
    pub authorization: Option<String>,
    /// A direct engine's route: the weights hash it must serve
    /// (`eidola_common::engine_protocol::WEIGHTS_HEADER`).
    pub weights: Option<String>,
    pub streaming: bool,
}

/// The header set put on a request's wire.
///
/// **Its secret stays secret past materialization.** One value here is a
/// secret ([`is_secret_header`]): an external backend's key. One predicate
/// decides what the Record redacts, what `Debug` prints, and which header
/// values the request marks sensitive (so the built request's own `Debug`
/// hides it too), and the secret value is zeroed when the set is dropped.
#[derive(Clone, PartialEq, Eq)]
pub struct SentHeaders(Vec<(&'static str, String)>);

/// Whether a header this app sends upstream carries a secret: the
/// credential (`Authorization`: an external backend's API key).
fn is_secret_header(name: &str) -> bool {
    name.eq_ignore_ascii_case("Authorization")
}

impl std::fmt::Debug for SentHeaders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut list = f.debug_list();
        for (name, value) in &self.0 {
            if is_secret_header(name) {
                list.entry(&(name, "<redacted>"));
            } else {
                list.entry(&(name, value));
            }
        }
        list.finish()
    }
}

impl Drop for SentHeaders {
    fn drop(&mut self) {
        for (name, value) in &mut self.0 {
            if is_secret_header(name) {
                zeroize::Zeroize::zeroize(value);
            }
        }
    }
}

impl SentHeaders {
    /// The pairs, in the order they are set.
    pub fn pairs(&self) -> &[(&'static str, String)] {
        &self.0
    }
}

impl UpstreamHeaders {
    /// The headers, in the order they are set.
    pub fn materialize(&self) -> SentHeaders {
        let mut pairs = vec![("Content-Type", "application/json".to_string())];
        // **Always named, because otherwise something else names it.** reqwest
        // inserts `Accept: */*` when the request carries none, so leaving the
        // blocking transport's unstated did not mean "no `Accept`" — it meant
        // one this app did not decide, outside the enumeration the Record shows.
        // Saying what each transport actually wants is both truer and shorter.
        pairs.push((
            "Accept",
            if self.streaming {
                "text/event-stream".to_string()
            } else {
                "application/json".to_string()
            },
        ));
        if let Some(auth) = &self.authorization {
            pairs.push(("Authorization", auth.clone()));
        }
        if let Some(weights) = &self.weights {
            pairs.push((
                eidola_common::engine_protocol::WEIGHTS_HEADER,
                weights.clone(),
            ));
        }
        SentHeaders(pairs)
    }
}

/// An opened route as a proxied request takes it.
struct ProxyRoute {
    /// Where it goes.
    to: Route,
    /// The client its next request goes out on: its lineage's pooled one
    /// while the lineage's key holds ([`client_pool`]), or one of its own.
    client: Arc<client_pool::TurnClient>,
    /// The request's prefix-cache lineage and key scope, when it is sent
    /// under a key.
    cache: Option<RouteCache>,
}

/// A keyed request's prefix-cache scope and everything its claim needs
/// ([`proxy_keyed_body`]).
struct RouteCache {
    lineage: ProxyLineage,
    scope: CacheScope,
    /// The weights the key is bound to ([`crate::prefix_cache::key_model`]).
    key_model: String,
    /// The store's epoch when the request was prepared.
    epoch: u64,
    /// The model's window, which bounds a declaration (`0` where unknown).
    context_length: u64,
    store: Arc<ProxyCacheStore>,
    pool: Arc<client_pool::ClientPool>,
    clock: crate::CacheClock,
    /// Which of the lineage's keys the request's claim handed out, once the
    /// transport has asked for its body.
    claimed: Arc<Mutex<Option<KeyIdentity>>>,
}

/// A completion that has passed its preflight: a route, the body it will send,
/// and the hold it took if the route bills.
struct ProxyPreflight {
    /// The request, as what is sent says it.
    request: ProxyRequest,
    route: ProxyRoute,
    body: Value,
    db_conn: turso::Connection,
    spend: Option<crate::SpendPrep>,
    auth_value: Option<String>,
    /// How a non-streamed completion gets its whole answer from this route's
    /// backend.
    whole: WholeAnswer,
    /// The cached prefix `body` declares, if it declares one.
    declared: Option<CachedPrefix>,
}

impl ProxyRoute {
    /// Drop the catalog kept on this route's lineage client after the
    /// upstream answered anything but a success: a price, a tag or an
    /// availability the gateway has moved past is refused, paying the request
    /// fee, and is never replayed; the lineage's next request reads the
    /// catalog again.
    fn forget_kept_catalog(&self, status: http::StatusCode) {
        if !status.is_success() {
            self.client.forget_catalog();
        }
    }

    /// How long this route's open stream may say nothing at all: a direct
    /// engine's idle bound, the gateway's ([`GATEWAY_STREAM_IDLE`]), and
    /// `None` for a backend whose stream carries no padding, which may be
    /// silent while it works and is waited on while its caller waits.
    fn silence_bound(&self) -> Option<std::time::Duration> {
        match &self.to.upstream {
            Upstream::Engine { node, .. } => Some(node.liveness.idle),
            Upstream::Gateway { .. } => Some(gateway_stream_idle()),
            Upstream::Local { .. } | Upstream::OpenAi { .. } => None,
        }
    }

    /// How long a whole body this route reads (an error document, or an
    /// answer that is not the stream asked for) may say nothing: the
    /// gateway's idle bound, since it writes such a body at once and a billed
    /// turn reads it whether or not its caller waits; `None` elsewhere, where
    /// the caller's departure ends the read and an engine's whole exchange is
    /// bounded already.
    fn body_silence_bound(&self) -> Option<std::time::Duration> {
        match &self.to.upstream {
            Upstream::Gateway { .. } => Some(gateway_stream_idle()),
            _ => None,
        }
    }

    /// How a blocking answer is read: [`WholeAnswer::Padded`] for the
    /// gateway's assembled stream, so a stopped gateway ends the read.
    fn whole(&self) -> WholeAnswer {
        match self.to.upstream.whole_answer() {
            WholeAnswer::Assembled => WholeAnswer::Padded(gateway_stream_idle()),
            other => other,
        }
    }
}

/// What one non-streaming proxied request produced.
pub struct ProxyResponse {
    /// The answer as the caller's API says it.
    pub body: Value,
}

/// One event on its way to a downstream tool.
pub enum ProxyStreamEvent {
    /// The upstream accepted the request. Sent exactly once, before any
    /// chunk, so the surface above can commit to a `200` and a body only when
    /// there is really going to be one.
    Open,
    /// One SSE event's bytes, terminator included — ready to write.
    Chunk(Vec<u8>),
}

impl Inner {
    /// The models the proxy offers, as OpenAI-shaped ids.
    ///
    /// Only exposed backends contribute, and an engine-backed backend
    /// contributes what the exposure setting says: every downloaded model, or
    /// only those with an engine already running. A model its backend lists
    /// as unavailable is included, with that availability, for the listing
    /// to leave out and a lookup by name to tell apart from an unknown one.
    pub(crate) async fn proxy_models(&self) -> Result<Vec<ModelInfo>, AppError> {
        let settings = self.proxy_settings().await?;
        // **The registry is authoritative for engine membership; the scan only
        // decorates.** The status menu learned this rule against a teardown;
        // here it is a listing, and the disagreement it prevents is worse,
        // because the *route* already obeys it: `open_proxy_route` leases from
        // this same registry and never consults the filesystem, so an engine
        // whose `.gguf` was renamed or deleted — or whose directory stopped
        // being readable — goes on serving requests perfectly well while a scan
        // -derived listing hides it. That is the one thing this surface must
        // not do: `/v1/models` is a capability statement, and a model the proxy
        // will serve has to be in it.
        //
        // **And it lists exactly what the lease would take** — ready, not merely
        // present (`reserve_engine` inserts the entry before the subprocess is
        // up), and not retired since the row below was authorized
        // (`LocalRuntime::leasable_engines`, the lease's own predicate).
        // The registry rows first — local reads, and what decides how each
        // backend is treated below.
        //
        // **Each one is the exposed row, read with its permission, and it is the
        // row that gets scanned.** The settings snapshot names ids; reading a
        // row by id and then scanning by id again let a remove-and-re-add
        // between the two send the catalog request to the replacement's URL
        // with the replacement's key — a destination the reader never exposed —
        // and hand its answer to the caller. `db::exposed_backend` is the
        // resolve chapter's read, and `backend_models_for_row` scans exactly
        // what it returned.
        let mut plans = Vec::new();
        let conn = self.db_conn().await?;
        for backend_id in &settings.backends {
            // Read **before** the row, as the resolve chapter reads it: the
            // epoch must be no newer than the configuration it vouches for.
            let epoch = self.local.engine_epoch();
            let Some(row) = db::exposed_backend(&conn, backend_id).await? else {
                continue;
            };
            let engine_backed = backends::BackendKind::parse(&row.kind)
                .map(|kind| kind.is_engine_backed())
                .unwrap_or(false);
            let loaded_only = settings.local_exposure == LocalExposure::Loaded;
            plans.push((row, engine_backed, loaded_only, epoch));
        }
        // The gap between the authorizing read and the scan it permits.
        self.pause(Window::ProxyAuthorized).await;

        // **Every catalog is asked at once, and each one is asked with a
        // deadline.** One dead backend must not blank the whole listing — the
        // rule the GUI's per-backend catalog slots take — but `.ok()` only
        // isolates a future that *resolves*, and an external catalog's client sets no
        // request timeout: a backend that accepts the connection and then says
        // nothing left this `await` outstanding for ever, so `/v1/models` never
        // answered at all and every healthy backend's models went with it.
        // Awaiting them sequentially also made the endpoint's latency the
        // *sum* of every backend's, which is the same defect measured in
        // seconds rather than in forever.
        //
        // [`MODEL_LIST_TIMEOUT`] is the per-backend bound; a timeout reads as
        // an unavailable backend, which is exactly what it is.
        let default = match self.db_conn().await {
            Ok(conn) => crate::backends::transport_default(&conn).await.ok(),
            Err(_) => None,
        }
        .unwrap_or_default();
        let scans = futures_util::future::join_all(plans.iter().map(|(row, _, _, _)| async {
            // A backend reached over Tor or a SOCKS proxy is given the longer
            // time such a connection may take to open, on top of the bound.
            let allowance = match crate::backends::resolved_transport(row, &default) {
                Ok(transport) => crate::transport::Route::of(&transport, false).timeout_extension(),
                Err(_) => std::time::Duration::ZERO,
            };
            tokio::time::timeout(
                model_list_timeout() + allowance,
                self.backend_models_for_row(row),
            )
            .await
            .ok()
            .and_then(|r| r.ok())
        }))
        .await;

        let mut out = Vec::new();
        for ((row, engine_backed, loaded_only, epoch), scanned) in plans.iter().zip(scans) {
            let (backend_id, engine_backed, loaded_only) = (&row.id, *engine_backed, *loaded_only);
            if engine_backed && loaded_only {
                // The running engines the lease would take **and** whose model
                // the change gate would pass: the lease reads the model's row
                // before it hands over an engine (`gate_local_model_for_turn`), so
                // an engine whose model was forgotten, went missing or changed
                // is refused there and is not offered here. The selectable
                // models are that row-side half; a read that failed vouches
                // for nothing.
                let Some(selectable) = scanned.as_ref() else {
                    continue;
                };
                for (slug, context_tokens) in self.local.leasable_engines(*epoch) {
                    let id = local_models::engine_model_id(backend_id, &slug);
                    if let Some(model) = selectable.iter().find(|m| m.id == id) {
                        let mut model = model.clone();
                        model.context_length = u64::from(context_tokens);
                        out.push(model);
                    }
                }
                continue;
            }
            let Some(models) = scanned else {
                continue;
            };
            out.extend(models);
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out.dedup_by(|a, b| a.id == b.id);
        Ok(out)
    }

    /// Resolve a downstream model reference against the proxy's own
    /// permissions.
    ///
    /// **Exposure is checked before anything is opened.** A model on a backend
    /// the reader did not expose is refused by name, ahead of any engine start
    /// and ahead of any credential — the same shape (and the same reason) as
    /// the stale-selection refusal on the turn path: the only thing worse than
    /// this failure would be quietly answering from somewhere the reader did
    /// not agree to.
    ///
    /// **And it is checked against the row the request will be sent to, in the
    /// same read.** A settings snapshot names ids, and an id is not an
    /// incarnation: `remove_backend` + `insert_backend` puts a different base
    /// URL and a different key behind the same name, and the removal is what
    /// drops the exposure. Authorizing from the snapshot and then resolving the
    /// live row is therefore two questions about two different things, with a
    /// request's own network and engine latency in between — so the permission
    /// and the row come back from one statement ([`db::exposed_backend`]) and
    /// this reads neither `settings.backends` nor anything else taken earlier.
    /// It is the decide-at-the-write rule read from the other side: the read
    /// that authorizes is the read that resolves.
    ///
    /// A backend that is not exposed, one that was removed, and one that was
    /// disabled all answer the same refusal, deliberately. They are one fact to
    /// the caller — this proxy will not serve that model — and a key holder is
    /// owed no way to tell a backend that exists from one that does not.
    async fn resolve_proxy_target(
        &self,
        model_ref: &str,
    ) -> Result<(Target, local_models::EngineEpoch), AppError> {
        // The gap this stages is the one the doc above is about: a settings
        // snapshot is already in hand, and the read below is what decides.
        self.pause(Window::ProxyResolve).await;
        let mref = backends::parse_model_ref(model_ref);
        // Read **before** the row, the ordering `EngineEpoch` requires: the
        // epoch has to be no newer than the configuration it vouches for, or a
        // retirement between the two would be vouched for by the value read
        // after it. It travels with the row it was read beside.
        let epoch = self.local.engine_epoch();
        let conn = self.db_conn().await?;
        let Some(backend) = db::exposed_backend(&conn, &mref.backend_id).await? else {
            return Err(AppError::ModelUnavailable {
                model: model_ref.to_string(),
            });
        };
        Ok((Target::new(backend, mref)?, epoch))
    }

    /// Open the route of a request its target authorized.
    ///
    /// **A request that may be sent under a prefix-cache key goes out on its
    /// lineage's client** ([`client_pool`]), as a turn's does: one whose
    /// caller named a cache key, or whose proxy key keys requests that name
    /// none ([`ProxyLineage::of`]), to a gateway or a direct engine alike. So
    /// a lineage's requests share one isolation group, its connections and
    /// (over Tor or a SOCKS pool) one circuit or proxy, while they share a
    /// key, and no others ride it. The catalog fetch rides it too.
    ///
    /// An unkeyed request keeps nothing: it opens an isolation group of its
    /// own, and fetches the catalog over it. A catalog shared between such
    /// requests would make a connection that skipped the fetch a sign that
    /// the same client asked moments before.
    async fn open_proxy_route(
        &self,
        target: &Target,
        epoch: local_models::EngineEpoch,
        request: &ProxyRequest,
    ) -> Result<ProxyRoute, AppError> {
        // The gap this stages: the authorized row is in hand, and its id can
        // be disabled, or come to name another backend, before anything acts
        // on it.
        self.pause(Window::ProxyAuthorized).await;
        let conn = self.db_conn().await?;
        let keyed = request
            .caller
            .as_ref()
            .filter(|_| target.kind == backends::BackendKind::Eidola)
            .and_then(|caller| {
                let tools: Vec<Value> = request
                    .shown_tools()
                    .iter()
                    .map(|tool| tool.as_value().clone())
                    .collect();
                ProxyLineage::of(
                    &caller.key_id,
                    caller.auto_prompt_cache,
                    &target.backend.id,
                    &target.canonical,
                    request.prompt_cache_key.as_deref(),
                    &tools,
                    crate::turn_items::values(&request.input[..request.input.len().min(1)]).first(),
                )
                .map(|lineage| (lineage, caller.epoch))
            });
        let pooled = keyed
            .as_ref()
            .map(|(lineage, _)| client_pool::Lineage::Proxy(lineage.clone()));
        let opening = Opening {
            by: Requester::Proxy(epoch),
            lineage: pooled.as_ref(),
        };
        let (to, mut client) = Box::pin(self.open_route(&conn, target, opening)).await?;
        let cache = keyed.and_then(|(lineage, epoch)| {
            Some(RouteCache {
                lineage,
                scope: to.cache_scope()?,
                key_model: to.key_model(),
                // The epoch the caller was authenticated at, not now: a
                // withdrawal while the body uploaded or the catalog was read
                // has already forgotten this lineage, and must not see it
                // claimed again (`ProxyCaller::epoch`).
                epoch,
                context_length: to.context_length(),
                store: Arc::clone(&self.proxy_cache),
                pool: Arc::clone(&self.client_pool),
                clock: self.cache_clock.clone(),
                claimed: Arc::new(Mutex::new(None)),
            })
        });
        // Whether the request is keyed is known only from the catalog: one
        // that turns out to carry no key never rides a client bound to one.
        if cache.is_none()
            && client.carrying().is_some()
            && let Some(listed) = to.upstream.listed()
        {
            client = self.fresh_turn_client(&listed.eidola).await?;
        }
        Ok(ProxyRoute { to, client, cache })
    }

    /// Lease `target`'s engine for a proxied request, **only while the
    /// authorization it was resolved under stands**
    /// (`LocalRuntime::lease_authorized_engine`), starting it when the reader
    /// permits a tool to.
    pub(crate) async fn lease_for_proxy(
        &self,
        target: &Target,
        epoch: local_models::EngineEpoch,
    ) -> Result<local_models::LeasedEngine, AppError> {
        // The change gate, as a turn passes it: a model whose file went
        // missing or changed refuses before anything is sent, although an
        // engine is serving it. (A load passes the gate itself.)
        if let Some(leased) = self.local.lease_authorized_engine(&target.model, epoch) {
            self.gate_local_model_for_turn(&target.model).await?;
            return Ok(leased);
        }
        // **Whether a tool may start an engine is read here, at the branch
        // that acts on it**, and not in the listing or from a snapshot taken
        // when the request arrived: a reader who took the permission back
        // since must not have a subprocess started on their machine. The
        // local exposure setting is one half of it, and the backend's own
        // exposure the other, whose withdrawal moves no epoch.
        let exposed = self.proxy_local_exposure().await? != LocalExposure::Loaded && {
            let conn = self.db_conn().await?;
            db::exposed_backend(&conn, &target.backend.id)
                .await?
                .is_some()
        };
        if !exposed {
            return Err(AppError::ModelUnavailable {
                model: target.canonical.clone(),
            });
        }
        self.load_authorized_engine(&target.model, epoch).await?;
        self.local
            .lease_authorized_engine(&target.model, epoch)
            .ok_or_else(|| crate::route::engine_unloaded(target))
    }

    /// The catalog a proxied request is priced and pinned by, **waited for
    /// only as long as every other catalog read here** ([`model_list_timeout`]):
    /// an endpoint that accepted the connection and then said nothing would
    /// otherwise hold the completion, and the proxy connection behind it, for
    /// ever.
    ///
    /// For a request of a lineage (`keep`), a gateway's catalog is fetched
    /// once for the lineage's client and kept on it ([`KEPT_CATALOG_FOR`]), so
    /// it goes out only over the isolation group the lineage's requests
    /// already share. A kept one that would refuse this model is not trusted
    /// to: the model may have come back, so it is fetched again, and a refusal
    /// (and its announcement) only ever comes from that fresh read
    /// ([`Inner::catalog_entry_for_new_work`]).
    pub(crate) async fn catalog_for_proxy(
        &self,
        eidola: &EidolaResolved,
        client: &client_pool::TurnClient,
        target: &Target,
        keep: bool,
    ) -> Result<Catalog, AppError> {
        let keep = keep && eidola.role == backends::EidolaRole::Gateway;
        if keep
            && let Some(models) = client.kept_catalog(self.cache_clock.now_ms(), kept_catalog_ms())
            && crate::catalog_notice::entry_for_new_work(
                &models.data,
                &target.model,
                &target.canonical,
            )
            .is_ok()
        {
            return Ok(Catalog {
                models,
                engine: None,
            });
        }
        let catalog = tokio::time::timeout(
            model_list_timeout() + eidola.connection_allowance(),
            self.read_catalog(eidola, client.client()),
        )
        .await
        .map_err(|_| AppError::Network {
            message: format!(
                "`{}` did not answer its model catalog in time",
                eidola.backend_id
            ),
        })??;
        if keep {
            client.keep_catalog(Arc::clone(&catalog.models), self.cache_clock.now_ms());
        }
        Ok(catalog)
    }

    /// Make sure a keyed route's client may carry its next request, and give
    /// the route a fresh one when it may not ([`client_pool::ClientPool::
    /// may_carry`]): a pooled client whose key was replaced, has gone idle
    /// past its limit or is due to rotate, or one retired by a trust change.
    /// A no-op for a route to a plain backend.
    async fn ready_keyed_client(
        &self,
        route: &mut ProxyRoute,
        db_conn: &turso::Connection,
    ) -> Result<(), AppError> {
        let Some(listed) = route.to.upstream.listed() else {
            return Ok(());
        };
        let current = &route.client;
        #[cfg(feature = "test-support")]
        if self
            .test
            .proxy_client_fault
            .swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            return Err(AppError::Network {
                message: "the test seam refused this send a client".into(),
            });
        }
        let carries = match &route.cache {
            Some(cache) => {
                self.client_pool
                    .may_carry(
                        current,
                        db_conn,
                        &client_pool::Lineage::Proxy(cache.lineage.clone()),
                        Some(&cache.scope),
                        &cache.key_model,
                        self.cache_clock.now_ms(),
                    )
                    .await
            }
            None => current.carrying().is_none(),
        };
        if carries {
            return Ok(());
        }
        self.client_pool.evict(current);
        route.client = self.fresh_turn_client(&listed.eidola).await?;
        Ok(())
    }

    /// The completion ceiling this request asks for.
    ///
    /// The downstream's value when it named one, clamped to what the backend
    /// declares the model will produce — a typo asking for four billion tokens
    /// otherwise computes a hold nothing in the wallet can cover, and fails as
    /// a funding error rather than as the arithmetic mistake it is. An
    /// undeclared ceiling is never read as a zero, so nothing is clamped where
    /// nothing was declared. A request that named none asks for what the app's
    /// own turns ask for ([`crate::completion_ceiling`]) — one rule, so a
    /// proxied request and an in-app one ask the same model for the same budget.
    fn proxy_completion_budget(request: &ProxyRequest, declared_max_output: Option<u64>) -> u32 {
        let Some(asked) = request.max_output_tokens else {
            return crate::completion_ceiling(declared_max_output, 0);
        };
        match declared_max_output {
            Some(declared) => asked.min(u32::try_from(declared).unwrap_or(u32::MAX)),
            None => asked,
        }
    }

    /// State this app's verdict on a proxied exchange the transport recorded
    /// (`record_id`) where the upstream's status does not describe it: a
    /// failure, a refusal, or a delivery that stopped short. Best effort, like
    /// every write to the Record: a request that already happened is not
    /// undone by failing to write it down, and raising here would turn a
    /// bookkeeping failure into a lost answer the caller already paid for.
    async fn note_proxy_exchange(&self, record_id: Option<&str>, verdict: Option<String>) {
        let (Some(id), Some(verdict)) = (record_id, verdict) else {
            return;
        };
        let Ok(conn) = self.db_conn().await else {
            return;
        };
        if db::note_request_error(&conn, id, &verdict).await.is_ok() {
            self.bus.emit(Change::Record);
        }
    }

    /// Everything a completion does **before anything is sent** — and the one
    /// door its refusals leave through.
    ///
    /// A request row per completion is the Record's own contract, and these
    /// exits send no completion for the transport to record: each is a `?`
    /// between authentication and the send, so each is recorded here, as a
    /// refusal. They are every exit there is before a send:
    ///
    /// | Exit | What refuses |
    /// | --- | --- |
    /// | `resolve_proxy_target` | the backend is not exposed, was removed or disabled; the profile's read failed; a target that cannot be built |
    /// | `open_proxy_route` | an engine the exposure setting does not permit starting, auto-start off, a load that failed, an engine unloaded while starting; a catalog that did not answer, did not attest, or does not list the model |
    /// | `hold_to_route` | a setting, a continuation or a prompt the route does not take, or more than its reader does (`UnsupportedRequest`) |
    /// | `db_conn` | the profile's database cannot be opened |
    /// | the zero-charge refusal | catalog pricing that computes no charge |
    /// | `acquire_spend` | no account, no credential to spend, the wallet read or write failed |
    ///
    /// **Structural rather than remembered:** [`Self::preflighted`] is the only
    /// caller, and it records whatever this returns as an error — so an exit
    /// added here later is recorded without anyone adding a line for it, and
    /// none of the rows above is written per site. Past this point the request
    /// has a route and a hold, and the transport's own arms record it.
    async fn proxy_preflight<T>(
        &self,
        request: &ProxyRequest,
        caller: &tokio::sync::mpsc::Sender<T>,
    ) -> Result<ProxyPreflight, AppError> {
        // **Opening the route owes nothing**, and can wait minutes (a local
        // engine loading on demand), so a caller who goes meanwhile ends the
        // turn and returns its slot. The opening runs on a task of its own,
        // left to finish when its caller goes: a load part way through
        // evicting another engine must still wait for it to exit before it
        // starts. Left openings are bounded apart from the slots
        // ([`LEFT_OPENINGS`]); past that bound the turn waits its opening out
        // and keeps its slot until it ends.
        let refused = |refusal| AppError::UnsupportedRequest { refusal };
        // What the caller's key refuses is refused before a route is opened,
        // which may start an engine.
        if let Some(left_out) = request.left_out.as_ref().filter(|_| request.is_strict()) {
            return Err(refused(left_out.clone()));
        }
        let Some(inner) = self.self_ref.upgrade() else {
            return Err(AppError::Network {
                message: "the core is shutting down".into(),
            });
        };
        let asked = request.clone();
        let mut opening = crate::rt::spawn(async move {
            let (target, epoch) = inner.resolve_proxy_target(&asked.model).await?;
            // Before a local engine is started for sampling it would not take.
            if target.kind == backends::BackendKind::Local {
                let sampling = |name: &str| asked.sampling.get(name);
                super::contract::local_sampling(
                    sampling("seed"),
                    sampling("top_k"),
                    sampling("min_p"),
                )
                .map_err(|refusal| AppError::UnsupportedRequest { refusal })?;
            }
            let route = inner.open_proxy_route(&target, epoch, &asked).await?;
            Ok::<_, AppError>(route)
        });
        let opened = unless_caller_leaves(caller, None, &mut opening).await;
        let route = match opened {
            Some(Ok(opened)) => opened?,
            Some(Err(join)) => {
                return Err(AppError::Network {
                    message: format!("opening the route failed: {join}"),
                });
            }
            None => {
                match LEFT_OPENINGS.try_acquire() {
                    Ok(left) => {
                        crate::rt::spawn(async move {
                            let _ = opening.await;
                            drop(left);
                        });
                    }
                    // No room to leave it: the turn waits it out, slot and
                    // all, rather than cut a load short.
                    Err(_) => {
                        let _ = opening.await;
                    }
                }
                return Err(AppError::Network {
                    message: "the caller went away while the route was opening".to_string(),
                });
            }
        };
        // The client may have been waited for; the clock is read once it is here.
        let mut request = request.clone();
        // Before an answer is looked for among those kept, which are known by
        // the conversation as it was sent.
        soften_for(&mut request, &route.to);
        if let Some(cache) = &route.cache {
            let at = cache.clock.now_ms();
            let (lineage, model) = (&cache.lineage, &cache.key_model);
            cache
                .store
                .restore(lineage, model, &cache.scope, at, &mut request.input);
        }
        let max_output_tokens = Self::proxy_completion_budget(&request, route.to.max_output());
        // A non-streamed completion from a backend that answers only as a
        // stream asks it for one, assembled into the answer (`whole_answer`).
        let whole = route.to.upstream.whole_answer();
        let stream = request.stream || whole.streams();
        let mut body =
            hold_to_route(&request, &route.to, max_output_tokens, stream).map_err(refused)?;
        // A keyed request carries the placeholder until its key is claimed
        // as the body is written ([`proxy_keyed_body`]); the body the Record
        // keeps never holds a key.
        if route.cache.is_some()
            && let Some(object) = body.as_object_mut()
        {
            object.insert(
                "cache_key".to_string(),
                Value::String(CACHE_KEY_PLACEHOLDER.to_string()),
            );
        }

        let db_conn = self.db_conn().await?;
        let mut spend = None;
        let mut declared = None;
        // A node's token is named here too: the allowlist replaces whatever its
        // route set.
        let auth_value = match route.to.upstream.node() {
            Some(node) => Some(node.bearer()),
            None => route.to.upstream.plain_authorization(),
        };
        if let Some(pricing) = route.to.upstream.pricing() {
            declared = self.proxy_declaration(&route, pricing, &request, &body);
            spend = Some(
                self.fund_proxy_request(
                    &route.to.backend_id,
                    &db_conn,
                    &mut body,
                    pricing,
                    request.counted_prompt(route.to.wire, pricing),
                    declared,
                    crate::Funding::MayConvert,
                )
                .await?,
            );
        }
        Ok(ProxyPreflight {
            request,
            route,
            body,
            db_conn,
            spend,
            auth_value,
            whole,
            declared,
        })
    }

    /// The cached prefix a keyed request may declare, or `None`.
    ///
    /// **The app's rule for its own turns** (`TurnPrep::declarable_prefix`):
    /// the request carries its lineage's key, the model sells a cached rate,
    /// the lineage's key holds now, and the request's prompt begins with
    /// exactly one of its lineage's anchors' prompts
    /// ([`ProxyCacheStore::declaration`]) — never assumed, always compared. It
    /// reaches past that anchor's answer where the request repeats it as the
    /// engine gave it, token lengths included, and the format keeps it
    /// ([`crate::prefix_cache::items_declaration`]).
    /// Its budget for what the request adds stops at the model's window, and
    /// it must lower the hold; otherwise the request declares nothing. The key
    /// is judged again at the claim, after the connection is open; one that
    /// rotated in between carries a declaration its engine refuses, and the
    /// request is sent again undeclared.
    fn proxy_declaration(
        &self,
        route: &ProxyRoute,
        pricing: ChargePricing,
        request: &ProxyRequest,
        body: &Value,
    ) -> Option<CachedPrefix> {
        let cache = route.cache.as_ref()?;
        if !pricing.sells_cached_prompt() {
            return None;
        }
        let wire = route.to.wire;
        let prompt = PromptOf::new(wire, request, body);
        // Judged at the send margin of the client that will carry it, as the
        // pool judges the key before the send (the turn's rule).
        let margin = route.client.send_margin_ms();
        let prefix = cache.store.declaration(
            &cache.lineage,
            &cache.key_model,
            &cache.scope,
            cache.clock.now_ms().saturating_add(margin),
            |point| match wire {
                Wire::Chat => crate::prefix_cache::declaration(
                    point,
                    prompt.settings,
                    prompt.tools,
                    prompt.sent,
                    cache.context_length,
                ),
                Wire::Items => crate::prefix_cache::items_declaration(
                    point,
                    prompt.settings,
                    prompt.tools,
                    &request.input,
                    cache.context_length,
                    |follows| {
                        crate::prefix_cache::keeps_answer(
                            route.to.prompt_format(),
                            request.effort(),
                            request.begun().map(super::request::continued_field),
                            !prompt.tools.is_empty(),
                            follows,
                        )
                    },
                ),
            },
        )?;
        let ceiling = ceiling_of(wire, body);
        let declared = pricing.hold(declared_prompt(prefix), ceiling);
        let counted = pricing.hold(request.counted_prompt(wire, pricing), ceiling);
        (declared != 0 && declared < counted).then_some(prefix)
    }

    /// Price `body` — by `declared` when it declares a cached prefix, which
    /// goes into the body, and as `counted` otherwise — and take its hold under
    /// `funding`. The one place a proxied request's hold is sized, so every
    /// request is priced by the rule its body states.
    #[allow(clippy::too_many_arguments)]
    async fn fund_proxy_request(
        &self,
        backend: &str,
        db_conn: &turso::Connection,
        body: &mut Value,
        pricing: ChargePricing,
        counted: Prompt,
        declared: Option<CachedPrefix>,
        funding: crate::Funding,
    ) -> Result<crate::SpendPrep, AppError> {
        if let Some(object) = body.as_object_mut() {
            object.remove(CACHED_PREFIX_MEMBER);
        }
        if let Some(prefix) = declared {
            prefix.insert_into(body);
        }
        let prompt = declared.map_or(counted, declared_prompt);
        // The two APIs name it apart; a body holds one.
        let ceiling = ceiling_of(Wire::of_body(body), body);
        let charge = pricing.hold(prompt, ceiling);
        if charge == 0 {
            return Err(AppError::Credential {
                message: "computed charge is zero — model pricing may be missing".into(),
            });
        }
        // Boxed: the provisioning queue's own future is large, and this one
        // sits inside each transport's.
        Box::pin(self.acquire_spend(backend, db_conn, charge, now_ms(), funding)).await
    }

    /// [`Self::proxy_preflight`], with every refusal written into the Record
    /// on its way out.
    async fn preflighted<T>(
        &self,
        request: &ProxyRequest,
        caller: &tokio::sync::mpsc::Sender<T>,
    ) -> Result<ProxyPreflight, AppError> {
        let arrived_at = now_ms();
        // Boxed: the preflight's state (an engine load, a catalog fetch, a
        // credential acquisition) is a large future, and nested inline in each
        // transport's it took a debug build's worker thread past its stack.
        let result = Box::pin(self.proxy_preflight(request, caller)).await;
        if let Err(error) = &result {
            self.record_proxy_refusal(
                request,
                format!("{error} — refused before anything was sent"),
                arrived_at,
            )
            .await;
        }
        result
    }

    /// The Record row for a completion refused before anything was sent:
    /// at its preflight, or when its upstream request could not be built.
    /// Every request that *was* sent is recorded by the transport.
    ///
    /// **Unattached in every column that would claim something happened.** No
    /// `connection_id` — no transport carried this request (a catalog fetch
    /// may have opened one, but this prompt did not go down it); no
    /// `backend_id` — the refusal may be that there is no such backend, or
    /// none this proxy may name, and the column is a reference to a row; no
    /// request headers, response or credential, because none were sent, read
    /// or spent. What it does keep is what the tool asked for: the request as
    /// items, naming the model as the caller named it — the wire name was never
    /// resolved — at the size the caller asked for, and the refusal in the
    /// caller's own words with the fact the reader most needs beside it.
    async fn record_proxy_refusal(&self, request: &ProxyRequest, error: String, arrived_at: i64) {
        let Ok(conn) = self.db_conn().await else {
            return;
        };
        let asked = request.body(
            Wire::Items,
            &request.model,
            request
                .max_output_tokens
                .unwrap_or(crate::FALLBACK_MAX_COMPLETION_TOKENS),
            true,
        );
        let refused_at = now_ms();
        let entry = db::Request {
            id: Uuid::now_v7().to_string(),
            method: "POST".to_string(),
            path: Wire::Items.path().to_string(),
            request_body: Some(crate::recorded::recorded_request(
                asked.to_string().as_bytes(),
            )),
            request_at: arrived_at,
            response_at: Some(refused_at),
            duration_ms: Some(refused_at - arrived_at),
            error: Some(error),
            created_at: refused_at,
            ..db::Request::default()
        };
        if db::insert_request(&conn, &entry).await.is_ok() {
            self.bus.emit(Change::Record);
        }
    }

    /// One non-streaming proxied completion.
    pub(crate) async fn proxy_respond(
        &self,
        request: ProxyRequest,
        caller: tokio::sync::mpsc::Sender<()>,
        ticket: super::work::Ticket,
    ) -> Result<ProxyResponse, AppError> {
        let mut exchange = Exchange::open(self, &request, &caller, ticket).await?;
        // **At most two attempts**: a request whose declared cached prefix the
        // engine refused is sent once more undeclared
        // ([`Exchange::resent_undeclared`]).
        loop {
            let response = Box::pin(exchange.send()).await?;
            let status = response.status();
            // **An answer that did not arrive whole is the failure it is**: a
            // read that failed, or an assembled stream cut short. The exchange
            // happened, so the hold settles on the refunds it delivered (recovery
            // for their absence), the Record keeps what arrived with the failure
            // as its error, and the caller is answered the failure, as for every
            // upstream failure on this route.
            let crate::whole_answer::Answer {
                body: answer,
                items,
            } = exchange.read_answer(response).await?;
            let text = answer.text();
            // **A body the ceiling stopped is refused whatever it parses as**: a
            // whole object followed by enough whitespace to cross the ceiling
            // parses, and the Record row beside it says the read stopped at this
            // app's ceiling.
            let parsed: Option<Value> = (!answer.over_ceiling)
                .then(|| serde_json::from_str::<Value>(&text).ok())
                .flatten();
            // **A refused declaration is no answer**: the round settles on the
            // refunds its error carried (the request fee charged), is recorded as
            // the exchange it was, and is sent once more undeclared.
            if exchange.resent_undeclared(status, parsed.as_ref()).await? {
                continue;
            }
            // **A success is the answer it holds, or the gateway failure that it
            // holds none.** A truncated body, an intermediary's page and an
            // upstream's error document answered with a `200` would otherwise
            // read as "the model said nothing". The floor is [`is_completion`]:
            // what this app's own turn path requires of a blocking answer.
            //
            // **A refusal this app made belongs in the row it made it about**, so
            // it is the row's error; a non-2xx needs none, since its status
            // already says what happened, unless the ceiling stopped it.
            let backend = &exchange.route.to.backend_id;
            let read = if answer.over_ceiling {
                Some(Err(crate::peer_read::answer_past_ceiling(backend)))
            } else if !status.is_success() {
                None
            } else if let Some(items) = items {
                Some(Ok(Answered::of_items(*items)))
            } else {
                Some(match parsed.as_ref() {
                    None => Err(malformed_json_answer(backend, status.as_u16())),
                    Some(body) if !is_completion(body) => {
                        Err(shapeless_answer(backend, status.as_u16()))
                    }
                    Some(body) => Answered::of_completion(body, exchange.request.begun()),
                })
            };
            let verdict = match &read {
                Some(Err(refusal)) => Some(refusal.to_string()),
                _ => None,
            };
            exchange
                .close(parsed.as_ref().and_then(crate::inline_refund), verdict)
                .await;
            let Some(read) = read else {
                return Err(refused_upstream(&exchange.route.to, status.as_u16(), &text));
            };
            let answer = read?;
            note_answer(&exchange.route, &exchange.request, &exchange.body, &answer);
            let canonical = &exchange.route.to.canonical;
            return Ok(ProxyResponse {
                body: Writer::new(&exchange.request.reply, canonical).whole(&answer),
            });
        }
    }

    /// One streaming proxied completion. Events reach `sender`; the returned
    /// `Result` is the terminal outcome.
    pub(crate) async fn proxy_respond_stream(
        &self,
        request: ProxyRequest,
        sender: tokio::sync::mpsc::Sender<ProxyStreamEvent>,
        ticket: super::work::Ticket,
    ) -> Result<(), AppError> {
        let mut exchange = Exchange::open(self, &request, &sender, ticket).await?;
        // At most two attempts, as the blocking transport's.
        loop {
            let response = Box::pin(exchange.send()).await?;
            let status = response.status();
            if !status.is_success() {
                let answer = exchange.read_body(response).await?;
                let text = answer.text();
                // **A stream that never opened can still carry its refund.** The
                // server spends the credential before it dispatches, so every
                // failure after the nullifier is recorded — request validation,
                // `send_stream`, a spend-proof re-encode — answers with a
                // refund-bearing JSON error body rather than an SSE stream
                // (`eidola-server-gateway/src/handlers.rs`: `error_response_with_refund`).
                // Persisting that token for recovery is best-effort there, so the
                // in-band value is again the only one that can answer for the arm
                // where persistence failed. Third door, same rule: the refund the
                // server *hands* us settles; recovery is what absence falls back
                // to. This is the arm the blocking transport already covered by
                // reading `refund` off the parsed body before it looks at the
                // status.
                // A body the ceiling stopped is never parsed (the `whole_text`
                // rule) and is refused whatever its status.
                let parsed = (!answer.over_ceiling)
                    .then(|| serde_json::from_str::<Value>(&text).ok())
                    .flatten();
                let inline = parsed
                    .as_ref()
                    .and_then(|body| crate::inline_refund(body).cloned());
                // A refused declaration, answered before any stream opened: the
                // blocking transport's arm, so a streaming caller sees nothing of
                // it.
                if exchange.resent_undeclared(status, parsed.as_ref()).await? {
                    continue;
                }
                let refusal = answer
                    .over_ceiling
                    .then(|| crate::peer_read::answer_past_ceiling(&exchange.route.to.backend_id));
                exchange
                    .close(inline.as_ref(), refusal.as_ref().map(ToString::to_string))
                    .await;
                return Err(refusal.unwrap_or_else(|| {
                    refused_upstream(&exchange.route.to, status.as_u16(), &text)
                }));
            }

            // **A `200` is not an answer until it is the *shape* that was asked
            // for.** Opening downstream commits this response to
            // `200 text/event-stream`, and the head cannot be taken back — so a
            // backend that ignored `stream: true` and answered a normal JSON
            // completion, or an intermediary that answered an HTML page, would
            // have its body forwarded as an unterminated SSE fragment under a
            // status saying everything went well. That is the blocking transport's
            // malformed-2xx rule (a `2xx` that is not JSON is a gateway failure)
            // read on the other transport, where the wrong shape is *not* JSON.
            //
            // Strict when the header is present, permissive when it is absent: the
            // two cases this exists for both name a content type (`application/json`
            // and `text/html`), while a compliant SSE server always sets one, so
            // refusing an unlabelled body would only break a server that is already
            // unusual without catching anything the named cases do not.
            //
            // **And this is a fourth arm of the refund class**: a backend that
            // ignored `stream: true` may well have answered with a whole
            // completion, refund and all — the credential is spent either way, so
            // the body is read for its token before this fails.
            if !is_event_stream(response.headers()) {
                let answer = exchange.read_body(response).await?;
                let text = answer.text();
                let inline = (!answer.over_ceiling)
                    .then(|| serde_json::from_str::<Value>(&text).ok())
                    .flatten()
                    .and_then(|body| crate::inline_refund(&body).cloned());
                // The refusal is this app's, so the row carries it: the upstream
                // said `200` and nothing was forwarded, which a row holding only
                // that status would present as an answered request. The ceiling,
                // where it stopped the read, is the refusal that names it.
                let refusal = if answer.over_ceiling {
                    crate::peer_read::answer_past_ceiling(&exchange.route.to.backend_id)
                } else {
                    malformed_stream_answer(&exchange.route.to.backend_id, status.as_u16())
                };
                exchange
                    .close(inline.as_ref(), Some(refusal.to_string()))
                    .await;
                return Err(refusal);
            }

            // Only now is there going to be a `200` downstream. **A caller that
            // has already gone is noticed here rather than at the first chunk**:
            // an upstream that answers and closes with nothing in it would
            // otherwise leave the ending classified as a complete delivery to a
            // caller who was not there.
            let mut writer = Writer::new(&request.reply, &exchange.route.to.canonical);
            let mut out = Delivery::open(&sender).await;
            let opening = writer.open();
            out.send(opening, &mut writer).await;

            let mut byte_stream = response.bytes_stream();
            let mut buf: Vec<u8> = Vec::new();
            let mut scan = EventScan::default();
            let mut read_error: Option<AppError> = None;
            // The refund the upstream closed the stream with, if it sent one.
            let mut inline_refund: Option<Value> = None;
            let wire = exchange.route.to.wire;
            let strict = exchange.route.to.upstream.node().is_some();
            let mut reader = Some(AnswerReader::new(
                wire,
                exchange.request.begun(),
                &exchange.route.to.wire_model,
            ));
            // What the answer came to, once the stream said it was over, or why
            // it is none. Nothing after it is the answer's: a route that bills
            // is read on for its refunds alone.
            let mut ending: Option<Result<Answered, AppError>> = None;
            // **Only a whole answer is bookkept as one**: a stream that said it
            // finished is an answer whatever the caller saw of it (the engine
            // computed and holds the prompt either way), and one that did not
            // leaves its lineage where it was.
            let (kept, asked, sent) = (&exchange.route, &exchange.request, &exchange.body);
            let keep = |answer: &Answered| note_answer(kept, asked, sent, answer);
            let mut done = false;
            // **The caller has gone, and what that ends depends on what is owed.**
            // A spending route's refund arrives at the *end* of the stream, so the
            // upstream is drained to reach it — delivery is what a vanished caller
            // loses, never this app's accounting. With nothing to settle there is
            // nothing at the end worth reading, so the read stops with the caller.
            // Whether the loop above stopped because the caller had gone rather
            // than because the upstream had. The Record says which.
            let mut read_ended_early = false;
            let settling = exchange.spend.is_some();
            // An event this route's reader could not read (a direct engine's
            // `event: error`, or a block a node does not write): the stream
            // failed there, and nothing after it is forwarded.
            let mut unreadable_event = false;
            loop {
                // **The caller is watched while nothing arrives**, or a silent
                // upstream would hold this read — and the connection and engine
                // lease behind it — long after there was anyone to deliver to.
                // See [`next_chunk`] for why a spending route waits anyway. A
                // node writes a frame on every tick, so one silent past its idle
                // bound has stopped.
                // The gateway pads on the same clock, so its silence is
                // bounded too ([`GATEWAY_STREAM_IDLE`]), caller or none.
                let owed = settling.then_some(&mut exchange.ticket);
                let next = next_chunk(&mut byte_stream, &sender, owed, out.gone);
                let next = match exchange.route.silence_bound() {
                    Some(idle) => match crate::rt::timeout(idle, next).await {
                        Ok(next) => next,
                        // The answer ended at `[DONE]`; only the end of its
                        // body is late, and the caller has its whole answer.
                        Err(_) if done => break,
                        Err(_) => {
                            read_error = Some(match exchange.route.to.upstream.node() {
                                Some(_) => crate::direct_engine::refused(
                                    &exchange.route.to.backend_id,
                                    crate::direct_engine::EngineRefusal::Unresponsive,
                                ),
                                None => crate::whole_answer::stream_went_silent(
                                    &exchange.route.to.backend_id,
                                ),
                            });
                            break;
                        }
                    },
                    None => next.await,
                };
                let chunk = match next {
                    NextChunk::Chunk(chunk) => chunk,
                    NextChunk::UpstreamEnded => break,
                    NextChunk::CallerGone => {
                        out.gone = true;
                        read_ended_early = true;
                        break;
                    }
                };
                let bytes = match chunk {
                    Ok(bytes) => bytes,
                    // The answer ended at `[DONE]`; what failed was the read of
                    // what follows it (the last frame's padding), and the
                    // caller has its whole answer.
                    Err(_) if done => break,
                    Err(e) => {
                        read_error = Some(
                            if exchange.route.to.upstream.node().is_some() && e.is_timeout() {
                                // A node's request ran out its whole-exchange
                                // bound.
                                crate::direct_engine::refused(
                                    &exchange.route.to.backend_id,
                                    crate::direct_engine::EngineRefusal::Unresponsive,
                                )
                            } else {
                                AppError::Network {
                                    message: format!("stream read failed: {e}"),
                                }
                            },
                        );
                        break;
                    }
                };
                buf.extend_from_slice(&bytes);
                let mut oversized = false;
                while let Some((pos, boundary_len)) = scan.next_boundary(&buf) {
                    // The frame ceiling is asked of a complete event **before** it
                    // is drained and forwarded (`peer_read::event_past_ceiling`).
                    if crate::peer_read::event_past_ceiling(Some(pos), 0) {
                        oversized = true;
                        break;
                    }
                    let event: Vec<u8> = buf.drain(..pos).collect();
                    let terminator: Vec<u8> = buf.drain(..boundary_len).collect();
                    // **Read for this app first**: the refund is taken from every
                    // event, whatever became of the answer.
                    let event = match read_event(&event, &terminator, strict, &exchange.route.to) {
                        Ok(event) => event,
                        Err(e) => {
                            read_error = Some(e);
                            unreadable_event = true;
                            break;
                        }
                    };
                    let json = match event {
                        // Padding says nothing but that the upstream is at work,
                        // which a caller waiting on a long prompt may need to
                        // hear.
                        None => {
                            out.keep_alive(&mut writer).await;
                            continue;
                        }
                        Some(NodeEvent::Done) => {
                            done = true;
                            // **The answer's end is sent here**, not when the
                            // body ends: what follows it is padding.
                            if let Some(reader) = reader.take() {
                                ending = Some(out.end(reader, true, &mut writer, keep).await);
                            }
                            continue;
                        }
                        Some(NodeEvent::Json(json)) => json,
                    };
                    if let Some(refund) = crate::inline_refund(&json) {
                        inline_refund = Some(refund.clone());
                    }
                    let Some(answer) = &mut reader else { continue };
                    // Still read when there is nobody to send it to, because
                    // the refund is in here somewhere.
                    let failed = if json.get("error").is_some_and(|error| !error.is_null()) {
                        // An error in place of the rest of an answer.
                        Some(exchange.route.to.answered_error(502, &json.to_string()))
                    } else {
                        let mut events = Vec::new();
                        let read = answer.read(&json, |event, items| {
                            events.extend(writer.write(event, items));
                        });
                        out.send(events, &mut writer).await;
                        out.keep_alive(&mut writer).await;
                        read.err()
                    };
                    if let Some(error) = failed {
                        reader = None;
                        ending = Some(Err(error));
                    }
                }
                // **What is left over is an event still being accumulated**, and
                // it is the one buffer on this path with no ceiling of its own: the
                // retention cap bounds the Record and the queue bounds delivery,
                // while a backend that never terminates an event grows this until
                // the process dies. That residual half is measured after the drain;
                // the complete half — an oversized event whose boundary arrived in
                // the same read, which the drain would otherwise have taken whole —
                // is refused before it (`oversized`). The residual overshoot is a
                // single transport chunk, the transport's own bound rather than ours.
                if unreadable_event {
                    break;
                }
                if oversized || crate::peer_read::event_past_ceiling(None, buf.len()) {
                    read_error = Some(crate::peer_read::oversized_event(
                        &exchange.route.to.backend_id,
                    ));
                    buf.clear();
                    break;
                }
                if out.gone && !settling {
                    read_ended_early = true;
                    break;
                }
                // Nothing more is the answer's, and nothing is owed.
                if !settling && matches!(ending, Some(Err(_))) {
                    break;
                }
            }
            // Whatever is left is a partial event, which no reader of the format
            // is given: its refund is still the credential's successor, so it is
            // taken.
            if !unreadable_event
                && let Some(NodeEvent::Json(json)) = lenient_event(&buf)
                && let Some(refund) = crate::inline_refund(&json)
            {
                inline_refund = Some(refund.clone());
            }
            // The read reached the upstream's own end only if nothing stopped it
            // — neither the caller's departure nor a failure.
            let read_to_end = !read_ended_early && read_error.is_none();
            // A backend may end its answer with no `[DONE]`, where it gave a
            // finish reason; one that says neither was cut short
            // ([`AnswerReader::end`]).
            if read_to_end && let Some(reader) = reader.take() {
                ending = Some(out.end(reader, false, &mut writer, keep).await);
            }
            // An answer that failed says why, whatever then stopped its stream.
            // One given whole stays whole: its end has been sent, and nothing
            // after it is the answer's.
            let ending = ending.or(read_error.map(Err));
            // **A stream that failed after the head went out ends with the
            // failure said**, classified as the same failure before the head
            // would be (`error_answer`), so a tool never takes an answer cut
            // short — by the upstream, a transport failure, a bound or an event
            // that could not be read — for a whole one.
            if let Some(Err(error)) = &ending {
                let failed = writer.fail(&crate::proxy::http::error_answer(error));
                out.send(failed, &mut writer).await;
            }
            // **The in-band token first, recovery only for its absence.** The
            // server closes an Eidola stream with a metadata event carrying the
            // refund, and sends it even when its own persistence of that token
            // failed — the one case where recovery can never answer.
            exchange.settle(inline_refund.as_ref()).await;
            let failure = ending.and_then(Result::err);
            exchange
                .note(verdict_of(
                    failure.as_ref(),
                    stream_delivery(out.gone, !read_to_end),
                ))
                .await;
            return match failure {
                Some(error) => Err(error),
                None => Ok(()),
            };
        }
    }
}

/// The failure a caller is told a non-2xx answer is.
///
/// An Eidola server's refusal of the payment or of what this client declared
/// about its cache is answered by status alone: its text can quote the hold,
/// or say a cached prefix was missing. The Record keeps the whole answer.
fn refused_upstream(to: &crate::route::Route, status: u16, text: &str) -> AppError {
    let mut refused = to.answered_error(status, text);
    if to.upstream.listed().is_some()
        && let AppError::Server {
            status: 401 | 402 | 403 | 409,
            message,
            ..
        } = &mut refused
    {
        *message = "the model's server refused this request".to_string();
    }
    refused
}

/// One proxied completion under way, on either transport: its route and body,
/// the hold it took, and the Record row of the attempt last sent.
///
/// **Every way an attempt can end before its answer is read is here**, so the
/// transports settle and record alike: [`Self::send`], [`Self::read_answer`],
/// [`Self::read_body`] and [`Self::resent_undeclared`] have each settled and
/// recorded whatever they return as an error. What a transport concludes from
/// an answer it read, it ends itself, with [`Self::close`].
struct Exchange<'a, T> {
    inner: &'a Inner,
    /// The request, as what is sent says it.
    request: ProxyRequest,
    /// The channel the caller is answered on, watched for its close.
    caller: &'a tokio::sync::mpsc::Sender<T>,
    ticket: super::work::Ticket,
    route: ProxyRoute,
    body: Value,
    db_conn: turso::Connection,
    /// The hold, `None` on a route that does not bill.
    spend: Option<crate::SpendPrep>,
    auth_value: Option<String>,
    /// How a non-streamed completion gets its whole answer from this route's
    /// backend.
    whole: WholeAnswer,
    /// The cached prefix `body` declares, if it declares one.
    declared: Option<CachedPrefix>,
    /// The transport's Record row for the attempt last sent.
    record_id: Option<String>,
}

impl<'a, T> Exchange<'a, T> {
    /// Pass the request's preflight ([`Inner::preflighted`]).
    async fn open(
        inner: &'a Inner,
        request: &ProxyRequest,
        caller: &'a tokio::sync::mpsc::Sender<T>,
        ticket: super::work::Ticket,
    ) -> Result<Self, AppError> {
        let ProxyPreflight {
            request,
            route,
            body,
            db_conn,
            spend,
            auth_value,
            whole,
            declared,
        } = inner.preflighted(request, caller).await?;
        Ok(Self {
            inner,
            request,
            caller,
            ticket,
            route,
            body,
            db_conn,
            spend,
            auth_value,
            whole,
            declared,
            record_id: None,
        })
    }

    /// Send the request, once, to the head of its answer.
    async fn send(&mut self) -> Result<crate::transport::Response, AppError> {
        let headers = UpstreamHeaders {
            authorization: self.auth_value.clone(),
            weights: self.route.to.upstream.node().map(|e| e.sha256.clone()),
            streaming: self.request.stream || self.whole.streams(),
        }
        .materialize();

        let request_at = now_ms();
        // **A failure here is past the hold, so it settles like every other
        // one** — released, since nothing was sent. The build can refuse — an
        // external backend's key is user-typed and may not be a header value —
        // and a `?` would have returned with a credential left `spending` and
        // nothing in the Record to say why. So can giving a keyed route a
        // fresh client when its pooled one may not carry the request.
        let built = match self
            .inner
            .ready_keyed_client(&mut self.route, &self.db_conn)
            .await
        {
            Ok(()) => {
                build_upstream_request(&self.route, &self.body, self.spend.as_ref(), &headers)
            }
            Err(error) => Err(error),
        };
        let outbound = match built {
            Ok(outbound) => outbound,
            Err(error) => {
                self.release().await;
                self.inner
                    .record_proxy_refusal(
                        &self.request,
                        unsent_error(&self.route, &error),
                        request_at,
                    )
                    .await;
                return Err(error);
            }
        };
        if let Some(cache) = &self.route.cache {
            cache.clock.at_send();
        }

        // **Nothing owed, nothing waited on for nobody**: with no hold to
        // settle, a caller who goes before the head drops the request.
        // With one, the head is waited for on the request's own bound
        // (a gateway that stops before it, [`GATEWAY_REQUEST_LIMIT`]),
        // outside the cap once the caller has gone.
        self.record_id = outbound.record_id();
        let owed = self.spend.is_some().then_some(&mut self.ticket);
        let sent = unless_caller_leaves(self.caller, owed, proxy_send(&self.route, outbound)).await;
        let response = match sent {
            Some(Ok(response)) => response,
            Some(Err((never_left, error))) => {
                if never_left {
                    self.release().await;
                } else {
                    self.settle(None).await;
                }
                return Err(error);
            }
            None => {
                // The transport's row says the request was abandoned; this
                // says why.
                let error = caller_left();
                self.close(None, Some(error.to_string())).await;
                return Err(error);
            }
        };
        self.record_id = response.record_id();
        self.route.forget_kept_catalog(response.status());
        Ok(response)
    }

    /// Read a non-streamed completion's whole answer, however this route's
    /// backend gives one.
    async fn read_answer(
        &mut self,
        response: crate::transport::Response,
    ) -> Result<crate::whole_answer::Answer, AppError> {
        let to = &self.route.to;
        let items = (to.wire == Wire::Items).then(|| {
            crate::items_answer::Reader::verbatim(
                self.request
                    .begun()
                    .map(std::slice::from_ref)
                    .unwrap_or_default(),
                &to.wire_model,
                MAX_RESPONSE_BYTES,
            )
        });
        let reading =
            self.route
                .whole()
                .read_by(response, MAX_RESPONSE_BYTES, &to.backend_id, items);
        let owed = self.spend.is_some().then_some(&mut self.ticket);
        let (error, refund) = match unless_caller_leaves(self.caller, owed, reading).await {
            Some(Ok(answer)) => return Ok(answer),
            Some(Err(failure)) => (failure.error, failure.refund),
            None => (caller_left(), None),
        };
        self.close(refund.as_ref(), Some(error.to_string())).await;
        Err(error)
    }

    /// Read a body that is not the stream asked for: an error's, or some other
    /// answer's.
    ///
    /// **A body that could not be read is a read failure, not an empty
    /// answer.** The caller is told of the transport failure that happened,
    /// not the upstream's status, and the Record row carries it.
    async fn read_body(
        &mut self,
        response: crate::transport::Response,
    ) -> Result<CappedBody, AppError> {
        let reading = read_capped_body(response, self.route.body_silence_bound());
        let owed = self.spend.is_some().then_some(&mut self.ticket);
        let (error, refund) = match unless_caller_leaves(self.caller, owed, reading).await {
            Some(Ok(body)) => return Ok(body),
            Some(Err(failure)) => {
                let refund = crate::peer_read::refund_in(&failure.partial);
                (failure.error, refund)
            }
            None => (caller_left(), None),
        };
        self.close(refund.as_ref(), Some(error.to_string())).await;
        Err(error)
    }

    /// Whether the answer refused the cached prefix the request declared, and
    /// the request is ready to be sent again: the refused attempt settled on
    /// the refunds its error carried and recorded, the declaration taken out of
    /// the body, and a fresh hold taken, priced by the byte contract. The
    /// lineage's anchors are forgotten with it: none of them is known to be
    /// held any more.
    ///
    /// **That hold never converts account credit** ([`crate::Funding::
    /// HeldOnly`]): it is paid from what the wallet holds, or what a
    /// settlement in flight returns, or the request fails with
    /// [`AppError::UncachedRetryUnfunded`]. Whoever can empty an engine's
    /// cache can cause this resend, and must not choose when this client
    /// converts.
    async fn resent_undeclared(
        &mut self,
        status: http::StatusCode,
        answer: Option<&Value>,
    ) -> Result<bool, AppError> {
        if self.declared.is_none() {
            return Ok(false);
        }
        let Some(refused) = declared_prefix_refusal(status.as_u16(), answer) else {
            return Ok(false);
        };
        self.close(answer.and_then(crate::inline_refund), Some(refused))
            .await;
        if let Some(cache) = &self.route.cache {
            cache.store.forget_anchors(&cache.lineage);
        }
        if self.spend.as_ref().is_some_and(|s| !s.all_settled()) {
            return Err(AppError::Credential {
                message: "the refused request's credential could not be settled — its hold is \
                          recoverable with `eidola wallet credentials recover`"
                    .into(),
            });
        }
        let pricing = self
            .route
            .to
            .upstream
            .pricing()
            .ok_or_else(|| AppError::Internal {
                message: "a declared request on a route that does not bill".into(),
            })?;
        let hold = self
            .inner
            .fund_proxy_request(
                &self.route.to.backend_id,
                &self.db_conn,
                &mut self.body,
                pricing,
                self.request.counted_prompt(self.route.to.wire, pricing),
                None,
                crate::Funding::HeldOnly,
            )
            .await?;
        self.spend = Some(hold);
        self.declared = None;
        Ok(true)
    }

    /// Give back the hold of a request nothing of which reached any
    /// connection: its spend proof was never revealed, so it is released at
    /// no cost, and only a release that fails to commit is recovered.
    async fn release(&mut self) {
        let spend = self.spend.take();
        self.spend = Box::pin(self.inner.release_unsent_spend(&self.db_conn, spend)).await;
        self.settle(None).await;
    }

    /// Settle the hold: from the refunds the answer carried, or by recovery
    /// for their absence. A no-op on a route that does not bill.
    async fn settle(&mut self, inline: Option<&Value>) {
        self.inner
            .settle_call(
                &self.db_conn,
                &mut self.spend,
                self.route.client.client(),
                &self.route.to.base_url,
                inline,
                "proxied",
            )
            .await;
    }

    /// State this app's verdict on the attempt in its Record row
    /// ([`Inner::note_proxy_exchange`]).
    async fn note(&self, verdict: Option<String>) {
        self.inner
            .note_proxy_exchange(self.record_id.as_deref(), verdict)
            .await;
    }

    /// End the attempt: settle, then record what this app made of it.
    async fn close(&mut self, inline: Option<&Value>, verdict: Option<String>) {
        self.settle(inline).await;
        self.note(verdict).await;
    }
}

/// The Record's sentence for a declared cached prefix the engine refused,
/// read from a non-2xx answer's status and its error document's `error.type`
/// (`engine_protocol::declared_prefix_refusal`); `None` for every other
/// answer.
fn declared_prefix_refusal(status: u16, body: Option<&Value>) -> Option<String> {
    let kind = body?.get("error")?.get("type")?.as_str()?;
    eidola_common::engine_protocol::declared_prefix_refusal(status, kind)?;
    Some(format!(
        "the engine refused the declared cached prefix ({kind}); sent again without declaring \
         one"
    ))
}

/// Say a later system message as the user's, where `to`'s model renders none
/// there and the caller's key lets a request be changed.
fn soften_for(request: &mut ProxyRequest, to: &Route) {
    let ours = to.upstream.listed().is_some() || matches!(to.upstream, Upstream::Local { .. });
    if ours && !request.is_strict() {
        request.soften_later_system(to.prompt_format());
    }
}

/// What a request asks its route, held to what the route takes before anything
/// is spent: the body to send it. A refusal names the member as the caller
/// wrote it.
fn hold_to_route(
    request: &ProxyRequest,
    to: &Route,
    max_output_tokens: u32,
    stream: bool,
) -> Result<Value, RequestRefusal> {
    let refuse =
        |param: &str, message: &str| Err(RequestRefusal::unsupported(param, message.to_string()));
    let eidola = to.upstream.listed().is_some();
    // **A setting goes only where it applies.** `reasoning_effort` is an
    // external backend's own member, for its reader to judge; an Eidola model
    // whose format is not known, and a local engine's template, say nothing of
    // what they render.
    let takes_effort = match &to.upstream {
        Upstream::OpenAi { .. } => true,
        _ => to.prompt_format().is_some(),
    };
    if request.reasoning_effort.is_some() && !takes_effort {
        return refuse(
            &request.reply.param("reasoning_effort"),
            "this model's route does not take a reasoning effort: leave it out",
        );
    }
    if request.begun().is_some() && !eidola {
        return refuse(
            &request
                .reply
                .param(&format!("input[{}].status", request.input.len() - 1)),
            "this backend is asked with chat completions, which cannot go on with an item: \
             leave it out",
        );
    }
    let body = request.body(to.wire, &to.wire_model, max_output_tokens, stream);
    if let Some(limit) = to.upstream.padding().limit() {
        let spends = to.upstream.pricing().is_some();
        let values = super::contract::check_size(&body, limit, spends)?;
        // The rules are the items', by whichever API they are asked.
        let items = match to.wire {
            Wire::Items => None,
            Wire::Chat => {
                Some(request.body(Wire::Items, &to.wire_model, max_output_tokens, stream))
            }
        };
        super::contract::check_items(items.as_ref().unwrap_or(&body), values, to.prompt_format())
            .map_err(|refusal| RequestRefusal {
            param: request.reply.param(&refusal.param),
            ..refusal
        })?;
    }
    Ok(body)
}

/// What a sent body's prompt is rendered from, as a prefix-cache anchor
/// compares it. Under `tool_choice: "none"` a node strips the tools first, so
/// none are compared; prices count what is sent ([`ProxyRequest::
/// counted_prompt`]).
struct PromptOf<'a> {
    settings: crate::prefix_cache::PromptSettings<'a>,
    tools: &'a [Value],
    /// The body's `input`, or its `messages`.
    sent: &'a [Value],
}

impl<'a> PromptOf<'a> {
    fn new(wire: Wire, request: &ProxyRequest, body: &'a Value) -> Self {
        let list = |name: &str| {
            body.get(name)
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
        };
        Self {
            settings: crate::prefix_cache::PromptSettings::of(body),
            tools: if request.shown_tools().is_empty() {
                &[]
            } else {
                list("tools")
            },
            sent: list(match wire {
                Wire::Chat => "messages",
                Wire::Items => "input",
            }),
        }
    }
}

/// A sent body's completion ceiling.
fn ceiling_of(wire: Wire, body: &Value) -> u32 {
    let ceiling = &body[match wire {
        Wire::Chat => "max_completion_tokens",
        Wire::Items => "max_output_tokens",
    }];
    ceiling
        .as_u64()
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))
}

fn declared_prompt(prefix: CachedPrefix) -> Prompt {
    Prompt::Declared {
        cached_tokens: u64::from(prefix.cached_tokens),
        new_tokens: u64::from(prefix.new_tokens),
    }
}

/// One whole event of a route's stream: a direct engine's read strictly, as the
/// gateway reads a node ([`crate::whole_answer::node_event`]), and any other
/// backend's leniently. `None` for one that says nothing.
fn read_event(
    event: &[u8],
    terminator: &[u8],
    strict: bool,
    to: &Route,
) -> Result<Option<NodeEvent>, AppError> {
    if strict {
        crate::whole_answer::node_event(event, terminator, &to.backend_id)
    } else {
        Ok(lenient_event(event))
    }
}

/// Keep the answered `request`, sent as `body`, as an anchor of its lineage
/// ([`ProxyCacheStore::note_answered`]), **against the key that carried it**,
/// with its answer where the engine said the answer's items render to what it
/// generated. A no-op for a request that carried no key, one that continued an
/// item, whose prompt does not end where a new answer's does, and one whose
/// engine reported no prompt tokens.
fn note_answer(route: &ProxyRoute, request: &ProxyRequest, body: &Value, answer: &Answered) {
    let Some(cache) = &route.cache else {
        return;
    };
    let Some(identity) = *cache.claimed.lock().expect("claimed key lock poisoned") else {
        return;
    };
    let Some(usage) = answer.usage.filter(|usage| usage.input_tokens > 0) else {
        return;
    };
    if request.begun().is_some() {
        return;
    }
    let wire = route.to.wire;
    let prompt = PromptOf::new(wire, request, body);
    let given = &answer.answer;
    let replayed = given.ending.replays && !given.items.is_empty();
    let point = ResumePoint {
        prompt_digest: crate::prefix_cache::prompt_digest(
            wire,
            prompt.settings,
            prompt.tools,
            prompt.sent,
        ),
        message_count: prompt.sent.len() as i64,
        prompt_tokens: i64::from(usage.input_tokens),
        answer: replayed.then(|| crate::prefix_cache::ResumeAnswer {
            digest: crate::prefix_cache::answer_digest(&given.items),
            items: given.items.len() as i64,
            tokens: i64::from(usage.output_tokens),
        }),
    };
    let generated = Generated::of(&request.input, &given.items);
    cache
        .store
        .note_answered(&cache.lineage, identity, Anchor { point, generated });
}

/// An event of any stream but a node's: `[DONE]`, its JSON data, or `None`
/// for one that carries neither (padding, a comment, data that is not JSON).
fn lenient_event(event: &[u8]) -> Option<NodeEvent> {
    let data = crate::sse_event_data(std::str::from_utf8(event).ok()?)?;
    let data = data.trim_start();
    if data == "[DONE]" {
        return Some(NodeEvent::Done);
    }
    serde_json::from_str(data).ok().map(NodeEvent::Json)
}

/// Send `outbound` on `route`'s client. A direct engine's request is bounded
/// by this client while it waits for the head, and its answer is not read
/// unless the connection that carried it attested a pin bound to the weights
/// the engine serves ([`crate::direct_engine::EngineRoute::check_response`]).
/// A failure says whether the request certainly never left.
async fn proxy_send(
    route: &ProxyRoute,
    outbound: crate::transport::Request,
) -> Result<crate::transport::Response, (bool, AppError)> {
    let sent = route.client.client().execute(outbound);
    let Some(engine) = route.to.upstream.node() else {
        return sent
            .await
            .map_err(|e| (e.never_left(), AppError::from_request(e)));
    };
    engine
        .exchange(sent)
        .await
        .map_err(|e| (e.never_left(), e.into_app_error(&route.to.backend_id)))
}

/// Build the upstream request so its header set is **exactly** the allowlist.
///
/// "These headers and nothing else" was untrue in three ways at once, and only
/// one of them was written anywhere: `RequestBuilder::header` **appends**, so
/// `json()`'s `Content-Type` and the allowlist's became two of them on the
/// wire; reqwest adds an `Accept: */*` of its own, which on a streaming request
/// sat beside `Accept: text/event-stream` and left the upstream to choose;
/// and the client's builder added a `User-Agent`. The claim is not something to
/// re-audit each time a dependency moves, so the request is **built and then
/// its headers replaced**: whatever a client or a body helper put there is
/// cleared, and the enumeration becomes a fact. What hyper adds afterwards is
/// framing (`Host`, `Content-Length`) — the protocol, not a claim about this
/// app — and the body is serialized here rather than by `json()` for the same
/// reason: a helper that sets a header is a second author of the set.
///
/// An Eidola spend goes into the body here, in its `credentials` member
/// ([`crate::body_with_spend`]), onto a copy: `body` is what the Record keeps,
/// and it never holds a credential. On the way to Eidola's gateway the copy
/// is padded to its size bucket ([`crate::wire_body`]). A keyed request's
/// body claims its key as the transport writes it ([`proxy_keyed_body`]),
/// and so is sent with the `Content-Length` it was sized for: framing, as
/// hyper's own is, and not part of the set the Record shows.
fn build_upstream_request(
    route: &ProxyRoute,
    body: &Value,
    spend: Option<&crate::SpendPrep>,
    headers: &SentHeaders,
) -> Result<crate::transport::Request, AppError> {
    let sent = crate::body_with_spend(body, spend);
    let builder = route
        .client
        .client()
        .post(format!("{}{}", route.to.base_url, route.to.wire.path()))
        .record_backend(&route.to.backend_id)
        .record_credential(spend.map(|spend| spend.first_nonce().to_string()));
    // A direct engine's request is prepared by its route alone, its
    // whole-exchange bound included. The headers it sets are replaced below
    // by the allowlist, which carries the same two (`UpstreamHeaders`).
    // The gateway's is bounded as a whole ([`GATEWAY_REQUEST_LIMIT`]); a
    // plain backend's is waited on as long as its caller waits, and dropped
    // with it when nothing is owed.
    let builder = match &route.to.upstream {
        Upstream::Engine { node, .. } => node.prepare(builder),
        Upstream::Gateway { .. } => builder.timeout(GATEWAY_REQUEST_LIMIT),
        Upstream::Local { .. } | Upstream::OpenAi { .. } => builder,
    };
    let padding = route.to.upstream.padding();
    let (builder, keyed_length) = match &route.cache {
        Some(cache) => {
            let (body, len) = proxy_keyed_body(cache, &route.client, &sent, padding);
            (builder.body(body), Some(len))
        }
        None => (builder.body(crate::wire_body(&sent, padding)), None),
    };
    let mut request = builder.build().map_err(|e| AppError::Network {
        message: format!(
            "building the upstream request: {}",
            crate::error::request_error_text(e)
        ),
    })?;
    let out = request.headers_mut();
    out.clear();
    for (name, value) in headers.pairs() {
        let name = http::header::HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            AppError::Config {
                message: format!("`{name}` is not a usable header name"),
            }
        })?;
        let mut value =
            http::header::HeaderValue::from_str(value).map_err(|_| AppError::Config {
                message: format!("`{name}` carries a value that cannot travel in a header"),
            })?;
        value.set_sensitive(is_secret_header(name.as_str()));
        out.insert(name, value);
    }
    if let Some(len) = keyed_length {
        out.insert(http::header::CONTENT_LENGTH, http::HeaderValue::from(len));
    }
    Ok(request)
}

/// A keyed proxied request's body ([`crate::keyed`]), its key claimed from the
/// proxy's store ([`ProxyCacheStore::claim`]).
fn proxy_keyed_body(
    cache: &RouteCache,
    client: &Arc<client_pool::TurnClient>,
    sent: &Value,
    padding: crate::Padding,
) -> (crate::transport::Body, usize) {
    let lineage = cache.lineage.clone();
    let key_model = cache.key_model.clone();
    let scope = cache.scope.clone();
    let epoch = cache.epoch;
    let store = Arc::clone(&cache.store);
    let pool = Arc::clone(&cache.pool);
    let clock = cache.clock.clone();
    let claimed = Arc::clone(&cache.claimed);
    *claimed.lock().expect("claimed key lock poisoned") = None;
    let client = Arc::clone(client);
    KeyedBody::new(sent, padding).claimed_by(async move {
        let carrying = client.carrying();
        let outcome = store.claim(
            &lineage,
            &key_model,
            &scope,
            epoch,
            carrying,
            clock.now_ms(),
        );
        pool.key_to_send(&client, carrying, outcome, &claimed, |key| {
            client_pool::Binding {
                lineage: client_pool::Lineage::Proxy(lineage),
                key,
                key_model,
                scope,
            }
        })
    })
}

/// The answer's stream on its way to the caller.
///
/// **The one door out of the forwarding loop**, so no send can be made whose
/// result nobody reads: the ending a stream is recorded as is decided from
/// [`Self::gone`] (see [`stream_delivery`]), and a discarded failure would seal
/// a delivery that did not happen as `Complete`.
///
/// **Each send is awaited, on a bounded queue**, which is what makes a client
/// that stops reading stop being served rather than be buffered at. A caller
/// that goes away drops the receiver, which fails the send at once.
///
/// **A caller that stops reading is a caller that has gone**, once a send has
/// waited [`CALLER_STALL_LIMIT`] for room: a tool that holds its connection
/// open and reads nothing would otherwise hold the turn in this send, and a
/// billed turn short of the refunds at its end. Past the limit nothing more is
/// forwarded; a billed turn reads on to its refunds and settles, and one with
/// nothing to settle ends its read, as for any departure. The `spare` place
/// in the queue then carries the failure behind what was already queued, so a
/// caller that reads again finds its stream failed, never a clean end short of
/// its answer.
struct Delivery<'a> {
    sender: &'a tokio::sync::mpsc::Sender<ProxyStreamEvent>,
    /// Whether the caller went away, or was taken as gone.
    gone: bool,
    /// The place held back for telling a stalled caller its stream was cut.
    spare: Option<tokio::sync::mpsc::OwnedPermit<ProxyStreamEvent>>,
    stall_limit: std::time::Duration,
    /// When the caller was last sent anything.
    last_sent: std::time::Instant,
}

/// How long a caller is left with nothing while the upstream is at work before
/// it is sent a comment: well inside the silence HTTP clients bound a body by.
const KEEP_ALIVE: std::time::Duration = std::time::Duration::from_secs(10);

impl<'a> Delivery<'a> {
    /// Commit to a `200`. **A caller that has already gone is noticed here
    /// rather than at the first event**: an upstream that answers and closes
    /// with nothing in it would otherwise leave the ending classified as a
    /// complete delivery to a caller who was not there.
    async fn open(sender: &'a tokio::sync::mpsc::Sender<ProxyStreamEvent>) -> Self {
        let gone = sender.send(ProxyStreamEvent::Open).await.is_err();
        Self {
            sender,
            gone,
            // **Only from a queue with room for the answer besides**: a
            // one-place queue, held back, would leave no room for any event.
            spare: (sender.max_capacity() >= 2)
                .then(|| sender.clone().try_reserve_owned().ok())
                .flatten(),
            stall_limit: CALLER_STALL_LIMIT,
            last_sent: std::time::Instant::now(),
        }
    }

    async fn send(&mut self, events: Vec<u8>, writer: &mut Writer) {
        if self.gone || events.is_empty() {
            return;
        }
        let sending = self.sender.send(ProxyStreamEvent::Chunk(events));
        match crate::rt::timeout(self.stall_limit, sending).await {
            Ok(Ok(())) => self.last_sent = std::time::Instant::now(),
            Ok(Err(_)) => self.gone = true,
            Err(_) => {
                self.gone = true;
                if let Some(spare) = self.spare.take() {
                    let cut = AppError::Network {
                        message: "the stream was cut: the caller stopped reading it".to_string(),
                    };
                    spare.send(ProxyStreamEvent::Chunk(
                        writer.fail(&crate::proxy::http::error_answer(&cut)),
                    ));
                }
            }
        }
    }

    async fn keep_alive(&mut self, writer: &mut Writer) {
        if self.last_sent.elapsed() >= KEEP_ALIVE {
            self.send(b": keep-alive\n\n".to_vec(), writer).await;
        }
    }

    /// Send the end of the answer `reader` read, where the stream gave a whole
    /// one; `said_so` is whether it ended with `[DONE]`. `keep` is given the
    /// answer first: a tool sends its next request as soon as it has this one's
    /// end, and that one may declare what this one left.
    async fn end(
        &mut self,
        mut reader: AnswerReader,
        said_so: bool,
        writer: &mut Writer,
        keep: impl FnOnce(&Answered),
    ) -> Result<Answered, AppError> {
        let mut last = Vec::new();
        reader.end(said_so, |event, items| {
            last.extend(writer.write(event, items));
        })?;
        let answer = reader.finish()?;
        keep(&answer);
        last.extend(writer.finish(&answer));
        self.send(last, writer).await;
        // Nothing after a whole answer is followed by word that it was cut.
        self.spare = None;
        Ok(answer)
    }
}

/// What ended one turn of the forwarding loop's wait.
enum NextChunk<T> {
    /// The upstream produced something — a chunk, or the failure of one.
    Chunk(T),
    /// The upstream closed.
    UpstreamEnded,
    /// The caller went away while nothing was arriving.
    CallerGone,
}

/// Wait for the next chunk — **watching the caller while nothing arrives.**
///
/// A vanished caller is otherwise noticed only at a send, which never comes if
/// the upstream has gone quiet: a backend that answers its head and then says
/// nothing, or stalls between chunks, left this `await` outstanding for as long
/// as it cared to, holding the upstream connection and any engine lease behind
/// it while nobody was left to receive a byte. So with **nothing to settle**
/// the wait watches the receiver too, and the caller's departure ends the read
/// the same way a send failure would.
///
/// With a hold to settle (`owed`, the turn's ticket) it does not: a spending
/// route's refund arrives at the *end* of the stream, so the drain is
/// deliberate and delivery is what a vanished caller loses, never this app's
/// accounting. Its caller's departure — the receiver closed, or
/// `downstream_gone` already, a caller cut off for not reading — moves the
/// turn out of the cap instead ([`settling_without_caller`]). `biased` so a
/// chunk already in hand is always preferred to noticing the departure.
async fn next_chunk<S, T>(
    stream: &mut S,
    sender: &tokio::sync::mpsc::Sender<ProxyStreamEvent>,
    owed: Option<&mut super::work::Ticket>,
    downstream_gone: bool,
) -> NextChunk<T>
where
    S: futures_util::Stream<Item = T> + Unpin,
{
    use futures_util::StreamExt;

    let arrived = match owed {
        Some(ticket) => {
            let left = async {
                if !downstream_gone {
                    sender.closed().await;
                }
            };
            settling_without_caller(left, ticket, stream.next()).await
        }
        None => tokio::select! {
            biased;
            chunk = stream.next() => chunk,
            () = sender.closed() => return NextChunk::CallerGone,
        },
    };
    match arrived {
        Some(chunk) => NextChunk::Chunk(chunk),
        None => NextChunk::UpstreamEnded,
    }
}

/// The gateway failure a `2xx` whose body is not JSON becomes.
///
/// **Built once and used twice**, because the caller's answer and the Record's
/// `error` column have to be the same sentence: a row carrying only `200` shows
/// a refusal this app made as the success it was not, and a row whose wording
/// drifts from what the tool was told is worse than either.
fn malformed_json_answer(backend_id: &str, status: u16) -> AppError {
    AppError::Network {
        message: format!("`{backend_id}` answered {status} with a body that is not JSON"),
    }
}

/// The Record's sentence for a request whose upstream request could not be
/// built: nothing was sent, so it says where the request would have gone.
/// What reaches the *caller* is the error alone: the backend's URL is the
/// reader's configuration, not the tool's business.
fn unsent_error(route: &ProxyRoute, error: &AppError) -> String {
    format!(
        "{error} — nothing was sent; the request would have gone to {}",
        route.to.base_url
    )
}

/// Whether a parsed `2xx` body is a completion at all.
///
/// **The bar is this app's own, not a stricter one invented here.** The turn
/// path reads a blocking answer by walking `choices` as an array and taking the
/// first element's `message` (`lib.rs`), so a body with no `choices` array
/// carries nothing that path would call an answer — while everything above that
/// floor (an empty `choices`, a `message` with no `content`, unknown fields) is
/// something it reads without complaint, and the proxy must too. Matching the
/// floor exactly is what keeps this from refusing completions the app's own
/// chat accepts.
///
/// `Value::get` answers `None` for anything that is not an object, so `null`, a
/// bare array and a string are refused by the same line.
fn is_completion(body: &Value) -> bool {
    body.get("choices").is_some_and(Value::is_array)
}

/// A `2xx` whose body is JSON but not a completion — `{}`, `null`, or an
/// upstream's error document answered with a success status.
fn shapeless_answer(backend_id: &str, status: u16) -> AppError {
    AppError::Network {
        message: format!(
            "`{backend_id}` answered {status} with JSON that is not a chat completion"
        ),
    }
}

/// The streaming twin: a `2xx` that is not server-sent events.
fn malformed_stream_answer(backend_id: &str, status: u16) -> AppError {
    AppError::Network {
        message: format!(
            "`{backend_id}` answered {status} to a streaming request with a body that is not \
             server-sent events"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(auth: Option<&str>, streaming: bool) -> UpstreamHeaders {
        UpstreamHeaders {
            authorization: auth.map(str::to_string),
            weights: None,
            streaming,
        }
    }

    #[test]
    fn the_upstream_header_set_is_exactly_the_allowlist() {
        let names = |h: &UpstreamHeaders| -> Vec<&'static str> {
            h.materialize()
                .pairs()
                .iter()
                .map(|(name, _)| *name)
                .collect()
        };
        assert_eq!(
            names(&headers(None, false)),
            vec!["Content-Type", "Accept"],
            "a local route carries the body's own type and what it will take back"
        );
        assert_eq!(
            names(&headers(Some("Bearer x"), true)),
            vec!["Content-Type", "Accept", "Authorization"],
            "and nothing else is reachable — the set is enumerated, not filtered"
        );
    }

    #[test]
    fn the_record_shows_the_headers_as_sent() {
        let sent = headers(Some("Bearer super-secret"), true).materialize();
        let request = build_upstream_request(
            &test_route("http://127.0.0.1:9"),
            &serde_json::json!({}),
            None,
            &sent,
        )
        .unwrap();
        let recorded = crate::transport::record::headers_for_record(request.headers());
        assert!(
            recorded.contains(r#"["authorization","Bearer super-secret"]"#),
            "{recorded}"
        );
        assert!(recorded.contains("text/event-stream"), "{recorded}");
    }

    /// A route to `base_url` holding a client that does no TLS work.
    fn test_route(base_url: &str) -> ProxyRoute {
        // Building a client needs the provider `AppCore::new` installs in
        // production. Idempotent.
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let client = reqwest::Client::builder()
            .build()
            .expect("a client with no TLS work to do");
        ProxyRoute {
            to: Route {
                backend_id: "acme".into(),
                canonical: "m@acme".into(),
                base_url: base_url.to_string(),
                wire_model: "m".into(),
                sha256: None,
                wire: crate::turn_items::Wire::Chat,
                upstream: Upstream::OpenAi { api_key: None },
            },
            client: client_pool::TurnClient::plain(0, client.into()),
            cache: None,
        }
    }

    #[test]
    fn an_external_key_is_sensitive() {
        let sent = headers(Some("Bearer sk-secret"), false).materialize();
        assert!(!format!("{sent:?}").contains("sk-secret"));
        let route = test_route("http://127.0.0.1:9");
        let request = build_upstream_request(&route, &serde_json::json!({}), None, &sent).unwrap();
        assert!(!format!("{request:?}").contains("sk-secret"));
        assert!(
            request
                .headers()
                .get("authorization")
                .unwrap()
                .is_sensitive()
        );
        assert!(
            !request
                .headers()
                .get("content-type")
                .unwrap()
                .is_sensitive()
        );
    }

    /// The floor is the turn path's, and a floor has two edges: what it lets
    /// through matters as much as what it stops. Everything the app's own chat
    /// reads without complaint is accepted here, or the proxy would be holding
    /// a policy the rest of the app does not.
    #[test]
    fn a_completion_is_an_object_with_choices_and_nothing_stricter() {
        assert!(is_completion(&serde_json::json!({"choices": []})), "empty");
        assert!(
            is_completion(&serde_json::json!({"choices": [{"message": {}}], "extra": 1})),
            "a choice with no content, and fields this app does not know"
        );
        assert!(!is_completion(&serde_json::json!({})));
        assert!(!is_completion(&serde_json::json!(null)));
        assert!(
            !is_completion(&serde_json::json!({"error": {"message": "no"}})),
            "an error document answered with a success status"
        );
        assert!(
            !is_completion(&serde_json::json!({"choices": {"message": {}}})),
            "`choices` that is not an array"
        );
        assert!(
            !is_completion(&serde_json::json!([{"choices": []}])),
            "array"
        );
    }

    /// A one-shot loopback HTTP server answering with `body`. The reads this
    /// module bounds happen on a `crate::transport::Response`, so the only honest way to
    /// hold the bound is against a real one.
    async fn serving_once(body: Vec<u8>) -> std::net::SocketAddr {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;

            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            // Read the request first: answering over unread bytes and closing
            // resets the connection, which the client meets as a read failure.
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") {
                match socket.read(&mut byte).await {
                    Ok(1) => request.push(byte[0]),
                    _ => break,
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n",
                body.len()
            );
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(&body).await;
            let _ = socket.shutdown().await;
        });
        addr
    }

    /// **The ceiling bounds what the read holds, not only what is written
    /// down.** The retention cap keeps a `request` row honest while the process
    /// still buffers the whole answer — which is the half a caller naming its
    /// own ceiling against a backend that declares none can spend. So the read
    /// stops as the bytes arrive, and the Record says that is why it stopped.
    #[tokio::test]
    async fn a_blocking_answer_is_bounded_as_it_arrives() {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let client =
            crate::transport::Client::from(reqwest::Client::builder().build().expect("client"));

        let addr = serving_once(vec![b'x'; MAX_RESPONSE_BYTES + 4096]).await;
        let response = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("send");
        let answer = read_capped_body(response, None).await.expect("read");
        assert!(
            answer.bytes.len() <= MAX_RESPONSE_BYTES,
            "the read is bounded while it runs, not after: {} bytes",
            answer.bytes.len()
        );
        assert!(answer.over_ceiling, "and it knows why it stopped");

        // An ordinary answer is read whole and claims nothing.
        let addr = serving_once(br#"{"ok":true}"#.to_vec()).await;
        let response = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("send");
        let answer = read_capped_body(response, None).await.expect("read");
        assert_eq!(answer.text(), r#"{"ok":true}"#);
        assert!(!answer.over_ceiling);
    }

    fn writer() -> Writer {
        Writer::new(&Default::default(), "m@acme")
    }

    /// **Every send downstream updates the ending the Record will state.**
    /// The delivery state is what `stream_delivery` reads, so a send whose
    /// result is discarded seals a delivery that did not happen as a complete
    /// one.
    #[tokio::test]
    async fn a_send_to_a_caller_that_has_gone_is_not_a_delivery() {
        let (sender, receiver) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(4);
        let mut out = Delivery::open(&sender).await;
        out.send(b"data: hi\n\n".to_vec(), &mut writer()).await;
        assert!(!out.gone, "a caller that is there receives it");

        drop(receiver);
        out.send(b"data: more\n\n".to_vec(), &mut writer()).await;
        assert!(out.gone, "a send that could not land is not a delivery");
        assert_eq!(
            stream_delivery(out.gone, false),
            StreamDelivery::CallerGoneReadOn,
            "and the Record says so rather than calling it complete"
        );
    }

    /// A one-place queue keeps its place for the answer: holding it back
    /// would make every send wait out the stall limit for a caller that is
    /// reading.
    #[tokio::test]
    async fn a_one_place_queue_holds_nothing_back() {
        let (one, mut read) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(1);
        let out = Delivery::open(&one).await;
        assert!(out.spare.is_none());
        read.recv().await.expect("the opening");
        assert_eq!(one.capacity(), 1, "the place is the answer's");
        let (two, _read) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(2);
        assert!(Delivery::open(&two).await.spare.is_some());
    }

    /// **A caller that stops reading is taken as gone** once a send has
    /// waited out the stall limit, so the turn moves on to its settlement
    /// rather than waiting on a tool that holds its connection open; and a
    /// caller that reads again finds the stream failed after what it was
    /// sent, not a clean end short of its answer.
    #[tokio::test]
    async fn a_caller_that_stops_reading_is_not_waited_on() {
        let (sender, mut unread) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(3);
        let mut out = Delivery::open(&sender).await;
        out.stall_limit = std::time::Duration::from_millis(50);
        out.send(b"data: one\n\n".to_vec(), &mut writer()).await;
        assert!(!out.gone, "there was room for the first");

        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            out.send(b"data: two\n\n".to_vec(), &mut writer()),
        )
        .await
        .expect("the send gives up at the stall limit");
        assert!(out.gone, "a caller reading nothing is not delivered to");

        drop(out);
        drop(sender);
        let mut read = Vec::new();
        while let Some(event) = unread.recv().await {
            if let ProxyStreamEvent::Chunk(bytes) = event {
                read.push(String::from_utf8(bytes).expect("utf-8"));
            }
        }
        assert_eq!(read.len(), 2, "{read:?}");
        assert_eq!(read[0], "data: one\n\n");
        assert!(
            read[1].starts_with("event: response.failed\n") && read[1].contains("stopped reading"),
            "the stream ends failed: {read:?}"
        );
    }

    /// A caller that has its whole answer is never told it was cut, though it
    /// reads nothing of the keep-alives that follow.
    #[tokio::test]
    async fn a_whole_answer_is_not_followed_by_a_failure() {
        let (sender, mut unread) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(3);
        let mut out = Delivery::open(&sender).await;
        out.stall_limit = std::time::Duration::from_millis(50);
        let mut reader = AnswerReader::new(crate::turn_items::Wire::Chat, None, "m");
        let chunk =
            serde_json::json!({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]});
        reader.read(&chunk, |_, _| {}).expect("a chunk");
        out.end(reader, true, &mut writer(), |_| {})
            .await
            .expect("a whole answer");
        for _ in 0..2 {
            out.send(b": keep-alive\n\n".to_vec(), &mut writer()).await;
        }
        assert!(out.gone);

        drop(out);
        drop(sender);
        let mut read = String::new();
        while let Some(event) = unread.recv().await {
            if let ProxyStreamEvent::Chunk(bytes) = event {
                read += std::str::from_utf8(&bytes).expect("utf-8");
            }
        }
        assert!(read.contains("event: response.completed\n"), "{read}");
        assert!(!read.contains("response.failed"), "{read}");
    }

    /// A caller waiting on a long prompt hears that the upstream is at work.
    #[tokio::test]
    async fn a_quiet_answer_is_kept_alive() {
        let (sender, mut read) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(4);
        let mut out = Delivery::open(&sender).await;
        read.recv().await.expect("the opening");
        out.keep_alive(&mut writer()).await;
        assert!(read.try_recv().is_err(), "nothing is owed yet");
        out.last_sent = std::time::Instant::now()
            .checked_sub(KEEP_ALIVE)
            .expect("the machine has been up that long");
        out.keep_alive(&mut writer()).await;
        let ProxyStreamEvent::Chunk(bytes) = read.try_recv().expect("a comment") else {
            panic!("not a chunk");
        };
        assert_eq!(bytes, b": keep-alive\n\n");
        out.keep_alive(&mut writer()).await;
        assert!(read.try_recv().is_err(), "once");
    }

    /// **A caller that goes while the upstream is silent still ends the read.**
    /// The departure is otherwise noticed only at a send, and a backend that
    /// answers its head and then says nothing never produces one — so the read
    /// held the upstream connection, and any engine lease behind it, for as
    /// long as that backend cared to stay quiet, with nobody left to deliver a
    /// byte to.
    #[tokio::test]
    async fn a_caller_that_goes_while_the_upstream_is_silent_ends_the_read() {
        use std::time::Duration;

        let (sender, receiver) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(1);
        drop(receiver);
        let mut silent = futures_util::stream::pending::<Vec<u8>>();

        // The wait is bounded here because the defect's own shape is a wait
        // that never ends: without the cure this fails rather than hangs, and
        // a hang says nothing.
        let ended = tokio::time::timeout(
            Duration::from_secs(5),
            next_chunk(&mut silent, &sender, None, false),
        )
        .await
        .expect("the read ends with the caller rather than waiting out a silent upstream");
        assert!(matches!(ended, NextChunk::CallerGone));

        // A route with a hold to settle waits anyway: its refund is at the end
        // of the stream, and delivery is what a vanished caller loses. Its
        // ticket leaves the cap meanwhile.
        let work = super::super::work::Work::default();
        let mut ticket = work.admit().expect("admitted");
        let settling = tokio::time::timeout(
            Duration::from_millis(50),
            next_chunk(&mut silent, &sender, Some(&mut ticket), false),
        )
        .await;
        assert!(
            settling.is_err(),
            "a spending route reads on to the refund in the tail"
        );
        assert!(ticket.is_settling(), "and holds no slot while it does");
        assert_eq!((work.serving(), work.settling()), (0, 1));

        // And the upstream's own two endings are unchanged, caller or no.
        let mut done = futures_util::stream::empty::<Vec<u8>>();
        assert!(matches!(
            next_chunk(&mut done, &sender, None, false).await,
            NextChunk::UpstreamEnded
        ));
        let mut one = futures_util::stream::iter(vec![vec![1u8]]);
        assert!(
            matches!(
                next_chunk(&mut one, &sender, None, false).await,
                NextChunk::Chunk(_)
            ),
            "a chunk in hand is preferred to noticing the departure"
        );
    }

    /// **A caller cut off for not reading has gone, as far as the cap is
    /// concerned.** Its receiver is still open, so only `downstream_gone`
    /// says it: a billed turn's next wait moves its ticket out of the cap,
    /// and reads on. A caller still reading leaves the ticket where it is.
    #[tokio::test]
    async fn a_billed_turn_cut_off_from_a_stalled_caller_leaves_the_cap() {
        use std::time::Duration;
        let (sender, _unread) = tokio::sync::mpsc::channel::<ProxyStreamEvent>(1);
        let work = super::super::work::Work::default();
        let mut ticket = work.admit().expect("admitted");
        let mut silent = futures_util::stream::pending::<Vec<u8>>();

        let reading = tokio::time::timeout(
            Duration::from_millis(50),
            next_chunk(&mut silent, &sender, Some(&mut ticket), false),
        )
        .await;
        assert!(reading.is_err(), "nothing arrived");
        assert!(!ticket.is_settling(), "a caller still there keeps the slot");

        let cut_off = tokio::time::timeout(
            Duration::from_millis(50),
            next_chunk(&mut silent, &sender, Some(&mut ticket), true),
        )
        .await;
        assert!(cut_off.is_err(), "the read goes on for the refund");
        assert!(ticket.is_settling(), "but outside the cap");
        assert_eq!((work.serving(), work.settling()), (0, 1));
    }

    /// **The cap was the first face of "a partial must never claim to be
    /// whole"; the ending is the second.** Neither of the two ways a stream
    /// stops short is visible in `received` versus `kept`: an upstream read
    /// ended on purpose looks byte-for-byte like an upstream that finished, and
    /// a delivery that stopped short looks like one that did not. Recorded with
    /// no marker, a deliberate partial reads as a complete answer — and on the
    /// zero-spend exit that is exactly what happened, since the read ends the
    /// moment the caller does and `received == kept`.
    #[test]
    fn a_stream_that_stopped_short_says_which_way_it_stopped() {
        assert_eq!(stream_delivery(false, false), StreamDelivery::Complete);
        assert_eq!(
            stream_delivery(true, false),
            StreamDelivery::CallerGoneReadOn,
            "the caller went, the read went on to the refund in the tail"
        );
        assert_eq!(
            stream_delivery(true, true),
            StreamDelivery::CallerGoneReadEnded,
            "nothing to settle, so the read ended with the caller"
        );

        // A complete delivery adds nothing; either partial names itself, and
        // beside a failure it is stated after the failure.
        assert_eq!(verdict_of(None, StreamDelivery::Complete), None);
        let verdict = |ending| verdict_of(None, ending).expect("a verdict");
        assert!(
            verdict(StreamDelivery::CallerGoneReadEnded).contains("stops where this app stopped"),
            "a read this app ended is not the upstream's ending"
        );
        assert!(
            verdict(StreamDelivery::CallerGoneReadOn).contains("is not what was delivered"),
            "a whole upstream answer nobody received says so"
        );
        let failed = AppError::Network {
            message: "reset".into(),
        };
        let both =
            verdict_of(Some(&failed), StreamDelivery::CallerGoneReadEnded).expect("a verdict");
        assert!(
            both.starts_with(&failed.to_string()) && both.contains("stops where this app stopped"),
            "{both}"
        );
    }

    #[test]
    fn a_response_that_is_not_server_sent_events_is_not_taken_for_one() {
        use http::header::{CONTENT_TYPE, HeaderMap, HeaderValue};

        let with = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(CONTENT_TYPE, HeaderValue::from_str(value).expect("header"));
            is_event_stream(&headers)
        };
        assert!(with("text/event-stream"));
        assert!(
            with("text/event-stream; charset=utf-8"),
            "parameters are the sender's business"
        );
        assert!(
            with("Text/Event-Stream"),
            "the media type is case-insensitive"
        );
        // The two shapes this exists for.
        assert!(
            !with("application/json"),
            "a backend that ignored `stream: true`"
        );
        assert!(!with("text/html"), "an intermediary's error page");
        // Permissive where the rule cannot help: an unlabelled body is left
        // alone rather than refused, since a compliant SSE server always sets
        // the header and the cases above both name one.
        assert!(is_event_stream(&HeaderMap::new()));
    }

    #[test]
    fn the_completion_budget_honours_the_ask_and_the_declaration() {
        let asking = |n: Option<u32>| ProxyRequest {
            model: "m".into(),
            max_output_tokens: n,
            ..Default::default()
        };
        assert_eq!(
            Inner::proxy_completion_budget(&asking(None), None),
            crate::FALLBACK_MAX_COMPLETION_TOKENS,
            "a request that named none gets the app's own fallback"
        );
        assert_eq!(
            Inner::proxy_completion_budget(&asking(None), Some(32_768)),
            32_768,
            "and where the model declares a ceiling, the app's own turn's ceiling"
        );
        assert_eq!(
            Inner::proxy_completion_budget(&asking(Some(100)), Some(500)),
            100
        );
        assert_eq!(
            Inner::proxy_completion_budget(&asking(Some(u32::MAX)), Some(500)),
            500,
            "a typo cannot ask for a hold nothing could cover"
        );
        assert_eq!(
            Inner::proxy_completion_budget(&asking(Some(9_999)), None),
            9_999,
            "an undeclared ceiling is not a zero"
        );
    }

    /// A request as a caller's `/v1/responses` body says it.
    fn asked(body: Value) -> ProxyRequest {
        ProxyRequest::from_json(&body).expect("read")
    }

    /// An answer whose engine counted 512 prompt tokens.
    fn answered() -> Answered {
        let body = serde_json::json!({
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 512, "completion_tokens": 1},
        });
        Answered::of_completion(&body, None).expect("an answer")
    }

    #[test]
    fn prices_count_the_tools_sent_and_anchors_those_shown() {
        let tool = serde_json::json!({"type": "function", "name": "calc"});
        for (choice, shown) in [(Value::Null, 1), ("auto".into(), 1), ("none".into(), 0)] {
            let request = asked(serde_json::json!({
                "model": "m", "input": "hi", "tools": [tool], "tool_choice": choice,
            }));
            for (wire, name) in [(Wire::Chat, "messages"), (Wire::Items, "input")] {
                let body = request.body(wire, "m", 64, true);
                assert_eq!(body["tools"].as_array().unwrap().len(), 1, "{choice}");
                let prompt = PromptOf::new(wire, &request, &body);
                assert_eq!(prompt.tools.len(), shown, "{choice}");
                assert_eq!(prompt.sent, body[name].as_array().unwrap().as_slice());
                assert_eq!(ceiling_of(wire, &body), 64);
            }
        }
    }

    #[test]
    fn anchor_recording_and_declaration_match_on_the_tools_shown_even_in_one_lineage() {
        let tool = |name: &str| serde_json::json!({"type": "function", "name": name});
        let one = serde_json::json!([{"role": "user", "content": "one"}]);
        let two = serde_json::json!([
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "two"},
        ]);

        let store = Arc::new(ProxyCacheStore::default());
        let lineage =
            ProxyLineage::of("k", false, "b", "m", Some("s"), &[], one.get(0)).expect("lineage");
        let scope = CacheScope {
            policy: crate::prefix_cache::PromptCachePolicy {
                idle_ttl_ms: 60_000,
                max_age_ms: 600_000,
            },
            trust_domain: "d".into(),
            backend_id: "b".into(),
        };
        let identity = match store
            .claim(&lineage, "m", &scope, 0, None, 1_000)
            .expect("claim")
        {
            crate::prefix_cache::ClaimOutcome::Claimed(_, id) => id,
            _ => panic!("expected claim"),
        };

        let clock = crate::CacheClock::default();
        let mut route = test_route("http://127.0.0.1:9");
        route.cache = Some(RouteCache {
            lineage: lineage.clone(),
            scope: scope.clone(),
            key_model: "m".into(),
            epoch: 0,
            context_length: 8192,
            store: Arc::clone(&store),
            pool: crate::client_pool::ClientPool::new(
                crate::BroadcastSource::new(),
                clock.clone(),
                std::sync::Weak::new(),
                Arc::clone(&store),
            ),
            clock,
            claimed: Arc::new(Mutex::new(Some(identity))),
        });
        let send =
            |route: &ProxyRoute, request: &ProxyRequest| request.body(route.to.wire, "m", 64, true);

        let first = asked(serde_json::json!({
            "model": "m", "input": one, "tools": [tool("alpha")], "tool_choice": "none",
        }));
        // A continuation's prompt does not end where a new answer's does.
        let continued = asked(serde_json::json!({
            "model": "m", "input": [{"role": "user", "content": "one"},
                {"role": "assistant", "content": "o", "status": "incomplete"}],
        }));
        note_answer(&route, &continued, &send(&route, &continued), &answered());
        let declares = |body: Value| {
            let request = asked(body);
            let body = send(&route, &request);
            let prompt = PromptOf::new(Wire::Chat, &request, &body);
            store
                .declaration(&lineage, "m", &scope, 1_000, |point| {
                    crate::prefix_cache::declaration(
                        point,
                        prompt.settings,
                        prompt.tools,
                        prompt.sent,
                        8192,
                    )
                })
                .is_some()
        };
        assert!(!declares(serde_json::json!({"model": "m", "input": two})));

        note_answer(&route, &first, &send(&route, &first), &answered());
        assert!(
            !declares(serde_json::json!({
                "model": "m", "input": two, "tools": [tool("alpha")], "tool_choice": "auto",
            })),
            "auto must not match an anchor recorded under tool_choice: none"
        );
        assert!(declares(serde_json::json!({
            "model": "m", "input": two, "tools": [tool("beta")], "tool_choice": "none",
        })));
        assert!(declares(serde_json::json!({"model": "m", "input": two})));
    }

    /// What each kind of route takes is checked before anything is spent, and
    /// said in the caller's own terms.
    #[test]
    fn a_request_is_held_to_what_its_route_takes() {
        let route = test_route("http://127.0.0.1:9").to;
        let hold = |route: &Route, body: Value, strict: bool| {
            let mut request = asked(body);
            request.caller = Some(super::super::ProxyCaller {
                strict_fields: strict,
                ..caller()
            });
            {
                soften_for(&mut request, route);
                hold_to_route(&request, route, 64, true)
            }
            .map_err(|refusal| refusal.param)
        };
        let effort = serde_json::json!({
            "model": "m", "input": "hi", "reasoning": {"effort": "low"},
        });
        let begun = serde_json::json!({"model": "m", "instructions": "s", "input": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "status": "incomplete"},
        ]});
        let later = serde_json::json!({"model": "m", "input": [
            {"role": "user", "content": "q"}, {"role": "developer", "content": "d"},
        ]});
        // An external backend judges what it is sent, and is sent no item to
        // go on with.
        let sent = hold(&route, effort.clone(), true).expect("sent");
        assert_eq!(sent["reasoning_effort"], "low");
        assert_eq!(
            hold(&route, begun.clone(), false).unwrap_err(),
            "input[1].status"
        );
        let sent = hold(&route, later, false).expect("sent");
        assert_eq!(sent["messages"][1]["role"], "system");
    }

    fn caller() -> super::super::ProxyCaller {
        super::super::ProxyCaller {
            key_id: "k".into(),
            auto_prompt_cache: false,
            strict_fields: false,
            epoch: 0,
        }
    }
}
