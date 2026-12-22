//! The node's graceful shutdown: placement withdrawn first, then the requests it took
//! drained, then what outlasts the deadline ended with its usage.
//!
//! On the signal the node closes its admission ([`crate::worker::Admission::close`]): a
//! new chat request is refused `503 draining` before anything of it is read
//! (`eidola_common::engine_protocol::PreAdmission::Draining`), which a gateway sends to
//! another node and takes as word to place nothing more here; `/healthz` and
//! `/health/ready` answer `503 draining`, so every gateway's probes withdraw the node
//! within `PROBE_INTERVAL + PROBE_TIMEOUT` whether or not it sent a request. The node
//! keeps serving through [`DrainConfig::withdrawal`] even when nothing is in flight, so
//! a gateway that has not yet noticed meets that refusal rather than a closed port.
//!
//! The requests it already took run on until they end or [`DrainConfig::deadline`]
//! passes. Then the drain is cut ([`Drain::cutting`]): an open stream ends at its next
//! tick as a `length` ending, with its final usage and `[DONE]`, so the gateway settles
//! it on what was generated, exactly as an answer that reached its output limit; a
//! request whose response has not opened (one still being prepared, or one declaring a
//! cached prefix and waiting for its engine admission) is refused `503 draining`,
//! nothing of it computed, and goes to another node. The streams get
//! [`DrainConfig::flush`] to write their ends, and then serving stops (`crate::serve`).
//!
//! Throughout the drain a stream holds no more output queued than it can still
//! deliver, its ending included, before serving stops ([`Drain::stream_budget`]); one
//! that reaches that much ends then, as at the deadline, so a cut stream's ending is
//! never stuck behind frames there is no time left to write.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use eidola_common::engine_protocol::STREAM_CADENCE;

use crate::error::ApiError;
use crate::worker::Admission;

/// The drain's timing, from the signal.
///
/// With `crate::TEARDOWN_LIMIT` and `crate::ENGINE_SETTLE_LIMIT` after it,
/// `deadline + flush` bounds the time from the signal to the exit, which must fit inside
/// the time the platform gives the container before killing it: a killed node leaves
/// device KV unzeroed and its cut streams without their final usage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrainConfig {
    /// The least time the node keeps answering after the signal, refusing new requests
    /// `draining`, however soon nothing is in flight.
    pub withdrawal: Duration,
    /// When the requests still in flight are ended ([`Drain::cutting`]).
    pub deadline: Duration,
    /// How long the open connections get, once serving stops, to finish their responses
    /// (the cut streams' last frames among them) before they are dropped.
    pub flush: Duration,
}

impl DrainConfig {
    /// The deployed timing: inside the ten seconds Docker gives a container between
    /// `SIGTERM` and `SIGKILL` (the default `stop_timeout`, which the engine deployments
    /// do not change), with the teardown and the engine's settling after it. A longer
    /// drain needs a longer `stop_timeout` in every engine deployment first.
    ///
    /// The withdrawal is the whole window rather than `PROBE_INTERVAL + PROBE_TIMEOUT`,
    /// which does not fit: a gateway that has not probed the node by then learns of the
    /// drain from its refusal, or from the closed port, and either way sends the request
    /// elsewhere.
    ///
    /// The deadline and flush together carry a stream's whole backlog
    /// (`crate::http::STREAM_BACKLOG_BYTES`) at the stream cadence, so a stream that
    /// already holds its ending when the signal comes still delivers it.
    pub const DEFAULT: DrainConfig = DrainConfig {
        withdrawal: Duration::from_secs(4),
        deadline: Duration::from_secs(4),
        flush: Duration::from_millis(1500),
    };
}

/// Ticks of slack a draining stream leaves before serving stops, for the reader's and
/// the scheduler's hiccups.
pub const END_MARGIN_TICKS: u128 = 10;

/// Bytes a draining stream keeps free for its ending: the text the decoder still held
/// back, the finish and usage chunks, and `[DONE]`.
pub const ENDING_RESERVE_BYTES: usize = 16 << 10;

/// The bytes a stream can still have written, at the stream cadence, between `now` and
/// `ends`, less [`END_MARGIN_TICKS`] and [`ENDING_RESERVE_BYTES`].
pub fn deliverable(now: tokio::time::Instant, ends: tokio::time::Instant) -> usize {
    let ticks = ends.saturating_duration_since(now).as_nanos() / STREAM_CADENCE.tick().as_nanos();
    let bytes = ticks.saturating_sub(END_MARGIN_TICKS) * STREAM_CADENCE.frame_bytes() as u128;
    usize::try_from(bytes)
        .unwrap_or(usize::MAX)
        .saturating_sub(ENDING_RESERVE_BYTES)
}

const _: () = {
    let d = DrainConfig::DEFAULT;
    let ticks = (d.deadline.as_nanos() + d.flush.as_nanos()) / STREAM_CADENCE.tick().as_nanos();
    assert!(
        (ticks - END_MARGIN_TICKS) * STREAM_CADENCE.frame_bytes() as u128
            >= (crate::http::STREAM_BACKLOG_BYTES + ENDING_RESERVE_BYTES) as u128
    );
};

/// The node's drain state, shared by the routes and the serving loop.
#[derive(Debug)]
pub struct Drain {
    admission: Arc<Admission>,
    config: DrainConfig,
    cut: AtomicBool,
    cut_now: tokio::sync::Notify,
    /// When serving stops at the latest, once the drain has begun.
    ends: OnceLock<tokio::time::Instant>,
    /// Chat requests refused `draining`, since boot.
    refused: AtomicU64,
    /// Streams ended at the deadline, since boot.
    streams_cut: AtomicU64,
}

impl Drain {
    /// The drain over `admission`, the node's admission bound.
    pub fn new(admission: Arc<Admission>, config: DrainConfig) -> Arc<Self> {
        Arc::new(Drain {
            admission,
            config,
            cut: AtomicBool::new(false),
            cut_now: tokio::sync::Notify::new(),
            ends: OnceLock::new(),
            refused: AtomicU64::new(0),
            streams_cut: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> DrainConfig {
        self.config
    }

    /// Whether the drain has begun: no new request is taken.
    pub fn draining(&self) -> bool {
        self.admission.is_closed()
    }

    /// Whether the deadline has passed: what is still in flight is to end now.
    pub fn cutting(&self) -> bool {
        self.cut.load(Ordering::Acquire)
    }

    /// Resolves once the drain is cut.
    pub async fn cut(&self) {
        loop {
            let cut = self.cut_now.notified();
            let mut cut = std::pin::pin!(cut);
            cut.as_mut().enable();
            if self.cutting() {
                return;
            }
            cut.await;
        }
    }

    /// While draining, the most a stream may hold queued at `now` and still deliver it,
    /// with its ending, before serving stops ([`deliverable`]); `None` otherwise.
    pub fn stream_budget(&self, now: tokio::time::Instant) -> Option<usize> {
        self.ends.get().map(|&ends| deliverable(now, ends))
    }

    /// The refusal of a request the draining node will not run, counted.
    pub fn refuse(&self) -> ApiError {
        self.refused.fetch_add(1, Ordering::Relaxed);
        ApiError::Draining
    }

    /// Counts a stream ended at the deadline.
    pub fn count_cut(&self) {
        self.streams_cut.fetch_add(1, Ordering::Relaxed);
    }

    /// Requests refused `draining`, since boot.
    pub fn refused(&self) -> u64 {
        self.refused.load(Ordering::Relaxed)
    }

    /// Streams ended at the deadline, since boot.
    pub fn streams_cut(&self) -> u64 {
        self.streams_cut.load(Ordering::Relaxed)
    }

    /// Requests holding an admission permit now.
    pub fn in_flight(&self) -> u32 {
        self.admission.in_flight()
    }

    /// Drains: closes admission, then waits through the withdrawal until nothing is in
    /// flight, cutting what is left at the deadline. Returns once serving may stop.
    pub async fn run(&self) {
        let start = tokio::time::Instant::now();
        let _ = self
            .ends
            .set(start + self.config.deadline + self.config.flush);
        let in_flight = self.admission.close();
        tracing::info!(in_flight, "draining: taking no new requests");
        let deadline = start + self.config.deadline;
        let settled = tokio::time::timeout_at(deadline, async {
            tokio::time::sleep_until(start + self.config.withdrawal).await;
            self.admission.emptied().await;
        })
        .await;
        let in_flight = self.admission.in_flight();
        if settled.is_err() && in_flight > 0 {
            self.cut.store(true, Ordering::Release);
            self.cut_now.notify_waiters();
            tracing::info!(
                in_flight,
                "the drain deadline passed; ending what is in flight"
            );
        }
    }
}
