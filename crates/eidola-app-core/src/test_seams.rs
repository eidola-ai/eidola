//! Where a test reaches inside a running core: the points it can hold one at,
//! and the faults and timings it can set.
//!
//! Everything but [`Window`] exists only under the `test-support` feature. In a
//! release build [`Inner::pause`] is empty.

#[cfg(feature = "test-support")]
use std::sync::Mutex;
#[cfg(feature = "test-support")]
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64};
#[cfg(feature = "test-support")]
use std::time::Duration;

#[cfg(feature = "test-support")]
use tokio::sync::{mpsc, oneshot};

use crate::Inner;
use crate::turn_items::Wire;

/// A gap between two steps that something else can land in, and that a test
/// cannot reach by racing: it holds the core there, commits what the gap is
/// about, and lets go.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Window {
    /// Between a room registering itself against its parent and asking whether
    /// that parent has answered.
    Anchor,
    /// Inside a walk, once, after its first driven turn.
    Cascade,
    /// Between a walk reading the room's last post and deciding anything from
    /// it.
    Entry,
    /// After a mechanical report's model request returned, before its
    /// generation is committed.
    ReportPersist,
    /// After a regeneration resolved its target, before it claims the item.
    RegenerationClaim,
    /// Between a turn reading its backend's row and opening its route from it.
    TurnRoute,
    /// Between a proxied request's settings snapshot and the read that
    /// authorizes it.
    ProxyResolve,
    /// Between the read that authorized a proxy action and the action, a
    /// route's opening or a catalog scan.
    ProxyAuthorized,
    /// Before and after a summary request is admitted.
    SummaryRequest,
    /// After a summary's response headers, before its body is read and its
    /// spend settled.
    SummaryResponse,
    /// As a caller joins another's engine load, and again once the engine is
    /// ready and before the caller leases it.
    #[cfg(feature = "desktop")]
    EngineJoin,
}

/// The windows a test has open. Each pass through one sends a resume handle
/// down its channel and waits for it; dropping the receiver closes it.
#[cfg(feature = "test-support")]
#[derive(Default)]
pub(crate) struct Windows(
    Mutex<std::collections::HashMap<Window, mpsc::UnboundedSender<oneshot::Sender<()>>>>,
);

#[cfg(feature = "test-support")]
impl Windows {
    pub(crate) fn open(&self, window: Window) -> mpsc::UnboundedReceiver<oneshot::Sender<()>> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.0
            .lock()
            .expect("test windows lock poisoned")
            .insert(window, tx);
        rx
    }

    pub(crate) async fn pause(&self, window: Window) {
        let gate = self
            .0
            .lock()
            .expect("test windows lock poisoned")
            .get(&window)
            .cloned();
        if let Some(tx) = gate {
            let (resume, resumed) = oneshot::channel();
            if tx.send(resume).is_ok() {
                let _ = resumed.await;
            }
        }
    }
}

/// A core's test-only state.
#[cfg(feature = "test-support")]
pub(crate) struct TestSeams {
    pub(crate) windows: Windows,
    /// A refresh to stop between its two reads, for a test that stands a
    /// write in that gap (`AppCore::test_pause_next_registry_refresh`).
    pub(crate) registry_pause: Mutex<Option<crate::accounts::RefreshPause>>,
    /// Test-only pause between a backend configuration write and the cleanup
    /// that belongs to it (see `backends::Inner::retire_engines_for`), so a
    /// test can drive a second configuration write into that window.
    pub(crate) backend_config_pause: Mutex<Option<Duration>>,
    /// The next keyed proxied send cannot be given a client,
    /// as when its pooled one may not carry it and a fresh one cannot be
    /// built. Taken by `ready_keyed_client`, so the failure lands after the
    /// hold and before anything is sent.
    pub(crate) proxy_client_fault: AtomicBool,
    /// How many more of a turn's sends go out before one
    /// fails as a request that never left; negative when disarmed. Taken by
    /// `TurnPrep::send`, after the request is built and its client chosen.
    pub(crate) unsent_send_fault: AtomicI64,
    /// How many upcoming plans should fail, the way a transient store error
    /// would — the seam behind a planner failure becoming a reported ending
    /// (see [`Inner::plan_walk`]). Set only by
    /// `AppCore::test_fail_next_plans`.
    pub(crate) plan_faults: AtomicU32,
    /// How many upcoming live-room enumerations should fail, the way a
    /// transient store error would — the seam behind the sweep's retry (see
    /// `Inner::rearm_live_subspaces`). Set only by
    /// `AppCore::test_fail_next_subspace_enumerations`.
    pub(crate) enumeration_faults: AtomicU32,
    /// The pauses failed live-room enumerations have waited, in order. Read
    /// only by `AppCore::test_subspace_enumeration_pauses`.
    pub(crate) enumeration_pauses: Mutex<Vec<Duration>>,
    /// How many upcoming anchor lookups should fail after the wait has been
    /// registered — the seam behind a spent meter that has nothing to
    /// deliver (see `Inner::drive_subspace`). Set only by
    /// `AppCore::test_fail_next_anchor_lookups`.
    pub(crate) anchor_lookup_faults: AtomicU32,
    pub(crate) summary_headers_timeout_ms: AtomicU64,
    /// The deadline on a settlement's refund recovery, in
    /// milliseconds, when a test has shortened it (`SPEND_RECOVERY_REQUEST_TIMEOUT`
    /// otherwise). Per core, so a shortened deadline never meets another
    /// test's settlement.
    pub(crate) spend_recovery_timeout_ms: AtomicU64,
    /// How many clients [`Inner::build_client`] has built: the seam a test
    /// observes a fresh client per operation through.
    pub(crate) client_builds: AtomicU64,
    /// Make the key cleanup inside an eidola configuration write fail, so a
    /// test can hold the write and its cleanup to one transaction.
    pub(crate) fail_cache_key_cleanup: AtomicBool,
    /// Make every account write fail, so a test can stand an account the
    /// server created that the database could not keep.
    pub(crate) fail_account_writes: AtomicBool,
    /// Makes the eidola backend's declarations count as
    /// authoritative even though the harness reaches it through a base-URL
    /// override.
    ///
    /// The compiled-in pin is an `https://` origin with a fixed enclave
    /// measurement, which no in-process mock can be reached at — so without
    /// this the declared-capability half of `ToolPolicy` would be
    /// unreachable from any test, and only the override half could be
    /// exercised.
    pub(crate) trust_declared_capabilities: AtomicBool,
    /// Ask Eidola's routes for items whatever this build's engines must serve
    /// (`AppCore::test_ask_for_items`).
    pub(crate) items_wire: AtomicBool,
    /// Where a provider's list is fetched from instead
    /// of the provider (`AppCore::test_set_socks_list_url`).
    pub(crate) socks_list_url: Mutex<Option<String>>,
    /// The calendar issuer key windows are checked against. A release build
    /// has no field here and reads `ISSUER_CALENDAR`, the one the gateway
    /// uses; under `test-support` a test may stand a boundary seconds from
    /// now (`AppCore::test_set_issuer_calendar`).
    pub(crate) issuer_calendar: Mutex<eidola_common::issuer_calendar::IssuerCalendar>,
}

#[cfg(feature = "test-support")]
impl Default for TestSeams {
    fn default() -> Self {
        Self {
            windows: Windows::default(),
            registry_pause: Default::default(),
            backend_config_pause: Default::default(),
            proxy_client_fault: Default::default(),
            unsent_send_fault: AtomicI64::new(-1),
            plan_faults: Default::default(),
            enumeration_faults: Default::default(),
            enumeration_pauses: Default::default(),
            anchor_lookup_faults: Default::default(),
            summary_headers_timeout_ms: AtomicU64::new(crate::duration_ms(
                crate::utility::SUMMARY_HEADERS_LIMIT,
            ) as u64),
            spend_recovery_timeout_ms: Default::default(),
            client_builds: Default::default(),
            fail_cache_key_cleanup: Default::default(),
            fail_account_writes: Default::default(),
            trust_declared_capabilities: Default::default(),
            items_wire: Default::default(),
            socks_list_url: Default::default(),
            issuer_calendar: Mutex::new(eidola_common::issuer_calendar::ISSUER_CALENDAR),
        }
    }
}

impl Inner {
    /// Wait here while a test holds `window` open.
    #[cfg(feature = "test-support")]
    pub(crate) async fn pause(&self, window: Window) {
        self.test.windows.pause(window).await;
    }

    #[cfg(not(feature = "test-support"))]
    pub(crate) async fn pause(&self, _window: Window) {}

    /// The API this core asks Eidola's routes through ([`Wire::of_eidola`]).
    pub(crate) fn wire(&self) -> Wire {
        #[cfg(feature = "test-support")]
        if self
            .test
            .items_wire
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Wire::Items;
        }
        Wire::of_eidola()
    }
}

#[cfg(feature = "test-support")]
impl crate::AppCore {
    /// Test-only seam: ask Eidola's routes for items from now on, as a build
    /// whose engines all serve them does.
    #[doc(hidden)]
    pub fn test_ask_for_items(&self) {
        self.inner
            .test
            .items_wire
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Test-only seam: hold whatever next reaches `window`, until the resume
    /// handle it sends down the returned channel is used.
    #[doc(hidden)]
    pub fn test_open_window(&self, window: Window) -> mpsc::UnboundedReceiver<oneshot::Sender<()>> {
        match window {
            #[cfg(feature = "desktop")]
            Window::EngineJoin => self.inner.local.join_window.open(window),
            _ => self.inner.test.windows.open(window),
        }
    }
}
