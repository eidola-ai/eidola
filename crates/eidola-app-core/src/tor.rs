//! Tor as the transport of every backend, and of the updater, whose
//! transport resolves to [`crate::BackendTransport::Tor`]
//! ([`crate::TransportSetting::resolve`]).
//!
//! **Nothing here runs unless something resolves to Tor.** The Tor client
//! (`eidola_tor::Tor`, an Arti client) is constructed at most once per core,
//! and only when a request that resolves to Tor first asks for a dialer, or a
//! caller warms it ([`crate::AppCore::tor_bootstrap`]) while something
//! resolves to Tor. A profile that never turns Tor on runs no Arti code: no
//! directory fetch, no background task, no state directory. Its state and
//! directory cache live under the profile's data directory (`tor/state`,
//! `tor/cache`), private to the user, as Arti's permission checks require.
//!
//! **One dialer per client, and a client per isolation group.** Every client
//! the core builds for the Eidola backend over Tor is given a dialer of its
//! own ([`TorSlot::dialer`]), and each dialer is its own Arti isolation group:
//! its streams may share circuits with each other and never with another
//! dialer's. A lineage's pooled client therefore shares circuits only among
//! the requests its prefix-cache key already links, and every other operation —
//! an account call, an issuance, a recovery, a chore, an unkeyed turn, a
//! proxied request, an update check — rides a circuit of its own. An external
//! backend over Tor keeps one dialer for all of its requests, which its API
//! key links anyway.
//!
//! **No fallback.** The clients of anything resolving to Tor are built over
//! these dialers and nothing else (`crate::transport::Via::Tor`); a dial Tor cannot
//! complete fails the request with [`crate::AppError::Tor`], whose
//! [`TorFailure`] says why.
//!
//! **Dormancy.** A client unused for [`TOR_IDLE_BEFORE_DORMANT`] is put in
//! Arti's soft dormancy (its background work suspended), and woken by the
//! next dial; one that nothing resolves to any longer is put there at once.
//!
//! The types a consumer reads ([`TorState`], [`TorFailure`],
//! [`TorBlockReason`]) are in every build; the client itself is native only.

use serde::{Deserialize, Serialize};

/// How long a request waits for Tor to bootstrap before it fails.
///
/// A cold bootstrap was measured at 3 to 9 seconds, and one from a warm
/// directory cache well under one. Thirty seconds is several times the slowest
/// cold start measured, for a slow link; a network on which Tor cannot start
/// in that time is one where something is blocking it, and the request then
/// fails with the reason the status reports ([`TorFailure::Blocked`]). The
/// bootstrap carries on after the request gives up, so the next one finds it
/// further along.
pub const TOR_BOOTSTRAP_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Bounds opening a connection over Tor: the bootstrap wait, the stream, and
/// the TLS handshake over it.
///
/// A stream opened in 0.3 to 4.4 seconds as measured (circuit included), and
/// TLS over it in well under two. On top of [`TOR_BOOTSTRAP_WAIT`], thirty
/// seconds is several times that, enough for Arti to replace a circuit that
/// fails once; the direct route's ten seconds would cut off a cold start.
pub const TOR_CONNECT_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(TOR_BOOTSTRAP_WAIT.as_secs() + 30);

/// Bounds the inline attestation over a Tor connection: the request for the
/// attestation document (about 80 KB) and its check.
///
/// Measured at 1.4 to 1.7 seconds with the TLS handshake. The direct route's
/// ten seconds would cut off a document still arriving through a slow relay;
/// thirty allows a circuit of a few kilobytes a second.
pub const TOR_ATTESTATION_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// How long the Tor client may go unused before it is put in soft dormancy.
///
/// Ten minutes outlasts the gaps between the requests of a conversation in
/// progress and the life of an idle kept connection (90 s), so active use
/// never pays a wake-up, while an app left open stops Tor's background
/// directory and circuit work soon after its last request. Waking is
/// immediate: the next dial does it.
pub const TOR_IDLE_BEFORE_DORMANT: std::time::Duration = std::time::Duration::from_secs(10 * 60);

/// What the Tor client is doing, for a surface to show.
///
/// **Data, not prose**: the presentation layer chooses the words by variant
/// (and [`TorBlockReason`]); `message` fields are Arti's English, for logs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TorState {
    /// Nothing resolves to Tor.
    Off,
    /// Something resolves to Tor, and nothing has used it yet.
    NotStarted,
    /// Connecting to the Tor network and fetching its directory.
    Bootstrapping {
        /// Rough progress, 0 to 100.
        percent: u8,
    },
    /// Ready to open connections.
    Ready,
    /// Not making progress, for the reason given; Tor keeps trying.
    Blocked {
        reason: TorBlockReason,
        /// Rough progress, 0 to 100.
        percent: u8,
        message: String,
    },
    /// The last attempt to start failed; the next use tries again.
    Failed { message: String },
    /// The Tor network no longer supports this version of Eidola: Tor stays
    /// unusable until Eidola is updated.
    UpdateRequired,
}

impl TorState {
    /// What a surface would show differently: the variant, a blockage's
    /// reason, and progress in steps of ten points. A change in anything else
    /// (a percent within a step, Arti's wording) is announced with the next
    /// change that matters.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn shown(&self) -> (u8, Option<TorBlockReason>, u8) {
        match self {
            TorState::Off => (0, None, 0),
            TorState::NotStarted => (1, None, 0),
            TorState::Bootstrapping { percent } => (2, None, percent / 10),
            TorState::Ready => (3, None, 0),
            TorState::Blocked {
                reason, percent, ..
            } => (4, Some(*reason), percent / 10),
            TorState::Failed { .. } => (5, None, 0),
            TorState::UpdateRequired => (6, None, 0),
        }
    }
}

/// Why Tor is not making progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TorBlockReason {
    /// No connection to the internet seems to work.
    Offline,
    /// Connections to Tor seem to be filtered.
    Filtered,
    /// Tor cannot be reached for some other reason.
    CantReachTor,
    /// The system clock seems to be wrong.
    ClockSkewed,
    /// The Tor directory cannot be fetched.
    CantBootstrap,
    /// Another Tor client using this profile holds the directory cache.
    CacheInUse,
    /// Anything else Tor reports.
    Other,
}

/// Why a request that resolves to Tor could not be carried by Tor. Nothing of
/// the request was sent.
///
/// **Data, not prose**, like [`TorState`]: the variant says what is wrong, and
/// `message` is the English detail for a log.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TorFailure {
    /// The Tor network no longer supports this version of Eidola; only an
    /// update helps.
    UpdateRequired,
    /// Tor could not start (its last bootstrap attempt failed).
    NotBootstrapped { message: String },
    /// Tor was still starting when the request's wait for it ran out.
    Bootstrapping { percent: u8 },
    /// Tor was blocked, for this reason, when the request's wait for it ran
    /// out.
    Blocked {
        reason: TorBlockReason,
        message: String,
    },
    /// Building a circuit, or the exit's connection, took too long.
    TimedOut,
    /// The exit refused the connection, or the destination refused the exit.
    Refused,
    /// The exit could not find the host.
    HostNotFound,
    /// The destination is one Tor will not connect to.
    InvalidTarget,
    /// Any other failure on the Tor network.
    Network { message: String },
    /// The Tor client could not be set up on this device (its directories
    /// are not private to this user, or Arti refused its configuration).
    Setup { message: String },
}

impl std::fmt::Display for TorFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TorFailure::UpdateRequired => f.write_str(
                "the Tor network no longer supports this version of Eidola; update it to use Tor",
            ),
            TorFailure::NotBootstrapped { message } => write!(f, "Tor could not start: {message}"),
            TorFailure::Bootstrapping { percent } => {
                write!(f, "Tor is still starting ({percent}%)")
            }
            TorFailure::Blocked { reason, message } => {
                write!(f, "Tor is blocked ({reason:?}): {message}")
            }
            TorFailure::TimedOut => f.write_str("the connection over Tor timed out"),
            TorFailure::Refused => f.write_str("the connection over Tor was refused"),
            TorFailure::HostNotFound => f.write_str("the Tor exit could not find the host"),
            TorFailure::InvalidTarget => f.write_str("Tor will not connect to that address"),
            TorFailure::Network { message } => {
                write!(f, "the connection over Tor failed: {message}")
            }
            TorFailure::Setup { message } => write!(f, "Tor could not be set up: {message}"),
        }
    }
}

/// A [`TorFailure`] as the source of a dial's `io::Error`: how a Tor dialer's
/// reason crosses `tinfoil_verifier::pipe` (whose `Error::Dial` keeps the
/// `io::Error`) to `crate::transport`, which reads it back
/// ([`TorDialFailure::of`]).
#[derive(Debug)]
pub(crate) struct TorDialFailure(pub(crate) TorFailure);

impl std::fmt::Display for TorDialFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for TorDialFailure {}

impl TorDialFailure {
    /// The failure a dial's error carries, if it came from a Tor dialer.
    pub(crate) fn of(e: &std::io::Error) -> Option<TorFailure> {
        e.get_ref()
            .and_then(|inner| inner.downcast_ref::<TorDialFailure>())
            .map(|failure| failure.0.clone())
    }

    /// The `io::Error` a Tor dialer reports `failure` as.
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) fn into_io(failure: TorFailure, kind: std::io::ErrorKind) -> std::io::Error {
        std::io::Error::new(kind, TorDialFailure(failure))
    }
}

/// **Test-only seam.** The dial error a Tor dialer reports for `failure`, for
/// a [`TestTorNetwork`]'s dialer to fail with.
#[doc(hidden)]
#[cfg(feature = "test-support")]
pub fn test_tor_dial_error(failure: TorFailure) -> std::io::Error {
    TorDialFailure::into_io(failure, std::io::ErrorKind::Other)
}

/// **Test-only seam.** Stands in for the Tor network: what a core with a Tor
/// backend builds its dialers from instead of an Arti client, so a test
/// observes every isolation group the core asks for and every dial each one
/// makes, without touching the Tor network
/// ([`crate::AppCore::test_use_tor_network`]).
#[doc(hidden)]
#[cfg(feature = "test-support")]
pub trait TestTorNetwork: Send + Sync {
    /// A new isolation group, as `eidola_tor::Tor::dialer` makes one.
    fn dialer(&self) -> std::sync::Arc<dyn crate::transport::Dialer>;
    /// The client was put in soft dormancy (`true`) or woken.
    fn set_dormant(&self, _dormant: bool) {}
}

#[cfg(not(target_family = "wasm"))]
pub(crate) use native::TorSlot;

#[cfg(not(target_family = "wasm"))]
mod native {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, Weak};
    use std::time::Duration;

    use tinfoil_verifier::pipe::{BoxFuture, Dialer, PipeStream};

    use super::{
        TOR_BOOTSTRAP_WAIT, TOR_IDLE_BEFORE_DORMANT, TorBlockReason, TorDialFailure, TorFailure,
        TorState,
    };
    use crate::changes::{BroadcastSource, Change, ChangeOrigin};
    use crate::error::AppError;

    /// How often the client's idleness is looked at.
    const DORMANCY_CHECK: Duration = Duration::from_secs(60);

    /// The core's Tor client, constructed on first need.
    pub(crate) struct TorSlot {
        state_dir: PathBuf,
        cache_dir: PathBuf,
        bus: BroadcastSource,
        running: Mutex<Option<Arc<Running>>>,
        /// How many Tor clients this core has constructed: never more than
        /// one, and none while nothing resolves to Tor.
        constructions: AtomicU64,
        #[cfg(feature = "test-support")]
        test_network: Mutex<Option<Arc<dyn super::TestTorNetwork>>>,
        #[cfg(feature = "test-support")]
        idle_before_dormant: Mutex<Option<Duration>>,
    }

    enum Handle {
        Arti(eidola_tor::Tor),
        #[cfg(feature = "test-support")]
        Test(Arc<dyn super::TestTorNetwork>),
    }

    /// A constructed client and what this core tracks about it.
    struct Running {
        handle: Handle,
        state: Mutex<TorState>,
        last_use: Mutex<std::time::Instant>,
        dormant: AtomicBool,
        idle_before_dormant: Duration,
    }

    impl TorSlot {
        pub(crate) fn new(data_dir: &std::path::Path, bus: BroadcastSource) -> Self {
            let root = data_dir.join("tor");
            Self {
                state_dir: root.join("state"),
                cache_dir: root.join("cache"),
                bus,
                running: Mutex::new(None),
                constructions: AtomicU64::new(0),
                #[cfg(feature = "test-support")]
                test_network: Mutex::new(None),
                #[cfg(feature = "test-support")]
                idle_before_dormant: Mutex::new(None),
            }
        }

        /// A dialer of a new isolation group, constructing the client if this
        /// is its first use. Only something that resolves to Tor asks.
        pub(crate) fn dialer(&self) -> Result<Arc<dyn Dialer>, AppError> {
            let running = self.ensure()?;
            let inner: Box<dyn Dialer> = match &running.handle {
                Handle::Arti(tor) => {
                    Box::new(tor.dialer().with_bootstrap_timeout(TOR_BOOTSTRAP_WAIT))
                }
                #[cfg(feature = "test-support")]
                Handle::Test(network) => Box::new(SharedDialer(network.dialer())),
            };
            Ok(Arc::new(TrackedDialer { inner, running }))
        }

        /// What the client is doing: [`TorState::NotStarted`] before it
        /// exists.
        pub(crate) fn state(&self) -> TorState {
            match &*lock(&self.running) {
                Some(running) => lock(&running.state).clone(),
                None => TorState::NotStarted,
            }
        }

        /// Construct the client if it is not yet, and wait (at most
        /// [`TOR_BOOTSTRAP_WAIT`]) for it to bootstrap.
        pub(crate) async fn bootstrap(&self) -> Result<(), AppError> {
            let running = self.ensure()?;
            running.touch();
            match &running.handle {
                Handle::Arti(tor) => {
                    match tokio::time::timeout(TOR_BOOTSTRAP_WAIT, tor.bootstrap()).await {
                        Ok(Ok(())) => Ok(()),
                        Ok(Err(e)) => Err(AppError::Tor {
                            failure: failure_of(&e, &running),
                        }),
                        Err(_) => Err(AppError::Tor {
                            failure: waiting_failure(&running),
                        }),
                    }
                }
                #[cfg(feature = "test-support")]
                Handle::Test(_) => Ok(()),
            }
        }

        /// Nothing resolves to Tor any longer: put the client, if there
        /// is one, to sleep now rather than at its idle limit.
        pub(crate) fn sleep(&self) {
            if let Some(running) = lock(&self.running).clone() {
                running.set_dormant(true);
            }
        }

        fn ensure(&self) -> Result<Arc<Running>, AppError> {
            let mut slot = lock(&self.running);
            if let Some(running) = &*slot {
                return Ok(running.clone());
            }
            self.constructions.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "test-support")]
            let idle_before_dormant =
                lock(&self.idle_before_dormant).unwrap_or(TOR_IDLE_BEFORE_DORMANT);
            #[cfg(not(feature = "test-support"))]
            let idle_before_dormant = TOR_IDLE_BEFORE_DORMANT;
            let (handle, state) = self.handle()?;
            let running = Arc::new(Running {
                handle,
                state: Mutex::new(state),
                last_use: Mutex::new(std::time::Instant::now()),
                dormant: AtomicBool::new(false),
                idle_before_dormant,
            });
            tokio::spawn(crate::changes::with_origin(
                ChangeOrigin::Unattended,
                follow(Arc::downgrade(&running), self.bus.clone()),
            ));
            *slot = Some(running.clone());
            Ok(running)
        }

        /// What the client is: Arti, or under `test-support` the test's
        /// stand-in for the network when one is set.
        fn handle(&self) -> Result<(Handle, TorState), AppError> {
            #[cfg(feature = "test-support")]
            if let Some(network) = lock(&self.test_network).clone() {
                return Ok((Handle::Test(network), TorState::Ready));
            }
            Ok((Handle::Arti(self.construct()?), TorState::NotStarted))
        }

        /// The Arti client, its directories private to this user.
        fn construct(&self) -> Result<eidola_tor::Tor, AppError> {
            let setup = |message: String| AppError::Tor {
                failure: TorFailure::Setup { message },
            };
            if let Some(root) = self.state_dir.parent() {
                std::fs::create_dir_all(root)
                    .map_err(|e| setup(format!("creating {}: {e}", root.display())))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    std::fs::set_permissions(root, std::fs::Permissions::from_mode(0o700))
                        .map_err(|e| setup(format!("securing {}: {e}", root.display())))?;
                }
            }
            eidola_tor::Tor::new(&self.state_dir, &self.cache_dir).map_err(|e| setup(e.to_string()))
        }

        /// **Test-only seam.** See [`crate::AppCore::test_use_tor_network`].
        #[cfg(feature = "test-support")]
        pub(crate) fn test_use_network(&self, network: Arc<dyn super::TestTorNetwork>) {
            *lock(&self.test_network) = Some(network);
        }

        /// **Test-only seam.** See [`crate::AppCore::test_set_tor_idle_before_dormant`].
        #[cfg(feature = "test-support")]
        pub(crate) fn test_set_idle_before_dormant(&self, idle: Duration) {
            *lock(&self.idle_before_dormant) = Some(idle);
        }

        /// How many Tor clients this core has constructed.
        #[cfg(feature = "test-support")]
        pub(crate) fn constructions(&self) -> u64 {
            self.constructions.load(Ordering::Relaxed)
        }
    }

    impl Running {
        /// Note a use, waking the client if it was put to sleep.
        fn touch(&self) {
            *lock(&self.last_use) = std::time::Instant::now();
            if self.dormant.load(Ordering::Relaxed) {
                self.set_dormant(false);
            }
        }

        fn set_dormant(&self, dormant: bool) {
            self.dormant.store(dormant, Ordering::Relaxed);
            match &self.handle {
                Handle::Arti(tor) => tor.set_dormant(dormant),
                #[cfg(feature = "test-support")]
                Handle::Test(network) => network.set_dormant(dormant),
            }
        }
    }

    /// Follow the client's status, announcing each change a surface would
    /// show ([`Change::Tor`]), and put the client to sleep once it has been
    /// idle for its limit. Ends with the client.
    async fn follow(running: Weak<Running>, bus: BroadcastSource) {
        let mut status = match running.upgrade().map(|r| match &r.handle {
            Handle::Arti(tor) => Some(tor.status()),
            #[cfg(feature = "test-support")]
            Handle::Test(_) => None,
        }) {
            Some(status) => status,
            None => return,
        };
        loop {
            let changed = async {
                match &mut status {
                    Some(status) => status.changed().await.is_ok(),
                    None => std::future::pending().await,
                }
            };
            let check = {
                let Some(r) = running.upgrade() else { return };
                DORMANCY_CHECK.min(r.idle_before_dormant)
            };
            tokio::select! {
                alive = changed => {
                    if !alive {
                        return;
                    }
                    let Some(r) = running.upgrade() else { return };
                    let next = state_of(&status.as_ref().expect("a status").borrow());
                    let shown = {
                        let mut state = lock(&r.state);
                        let before = state.shown();
                        *state = next.clone();
                        before != next.shown()
                    };
                    if shown {
                        bus.emit(Change::Tor);
                    }
                }
                _ = tokio::time::sleep(check) => {
                    let Some(r) = running.upgrade() else { return };
                    let idle = lock(&r.last_use).elapsed();
                    if idle >= r.idle_before_dormant && !r.dormant.load(Ordering::Relaxed) {
                        r.set_dormant(true);
                    }
                }
            }
        }
    }

    /// Arti's status as this crate reports it.
    fn state_of(status: &eidola_tor::TorStatus) -> TorState {
        use eidola_tor::TorStatus as S;
        match status {
            S::NotStarted => TorState::NotStarted,
            S::Bootstrapping { percent } => TorState::Bootstrapping { percent: *percent },
            S::Ready => TorState::Ready,
            S::Blocked {
                reason,
                percent,
                message,
            } => TorState::Blocked {
                reason: reason_of(*reason),
                percent: *percent,
                message: message.clone(),
            },
            S::Failed { message } => TorState::Failed {
                message: message.clone(),
            },
            S::UpdateRequired => TorState::UpdateRequired,
            other => TorState::Failed {
                message: format!("{other:?}"),
            },
        }
    }

    fn reason_of(reason: eidola_tor::BlockReason) -> TorBlockReason {
        use eidola_tor::BlockReason as R;
        match reason {
            R::Offline => TorBlockReason::Offline,
            R::Filtered => TorBlockReason::Filtered,
            R::CantReachTor => TorBlockReason::CantReachTor,
            R::ClockSkewed => TorBlockReason::ClockSkewed,
            R::CantBootstrap => TorBlockReason::CantBootstrap,
            R::CacheInUse => TorBlockReason::CacheInUse,
            _ => TorBlockReason::Other,
        }
    }

    /// A dial's or a bootstrap's failure, as this crate reports it.
    fn failure_of(e: &eidola_tor::DialError, running: &Running) -> TorFailure {
        use eidola_tor::DialError as D;
        match e {
            D::UpdateRequired => TorFailure::UpdateRequired,
            D::NotBootstrapped(e) => TorFailure::NotBootstrapped {
                message: e.to_string(),
            },
            D::BootstrapTimedOut(_) => waiting_failure(running),
            D::TimedOut(_) => TorFailure::TimedOut,
            D::Refused(_) => TorFailure::Refused,
            D::HostNotFound(_) => TorFailure::HostNotFound,
            D::InvalidTarget(_) => TorFailure::InvalidTarget,
            other => TorFailure::Network {
                message: other.to_string(),
            },
        }
    }

    /// Why a wait for the bootstrap ran out: what the status says now.
    fn waiting_failure(running: &Running) -> TorFailure {
        match lock(&running.state).clone() {
            TorState::Blocked {
                reason, message, ..
            } => TorFailure::Blocked { reason, message },
            TorState::Bootstrapping { percent } => TorFailure::Bootstrapping { percent },
            TorState::Failed { message } => TorFailure::NotBootstrapped { message },
            TorState::UpdateRequired => TorFailure::UpdateRequired,
            _ => TorFailure::Bootstrapping { percent: 0 },
        }
    }

    /// A dialer that notes each use of the client (waking it from dormancy)
    /// and reports a Tor dialer's failure as a [`TorFailure`].
    struct TrackedDialer {
        inner: Box<dyn Dialer>,
        running: Arc<Running>,
    }

    impl Dialer for TrackedDialer {
        fn dial<'a>(
            &'a self,
            host: &'a str,
            port: u16,
        ) -> BoxFuture<'a, std::io::Result<PipeStream>> {
            Box::pin(async move {
                self.running.touch();
                self.inner.dial(host, port).await.map_err(|e| {
                    if TorDialFailure::of(&e).is_some() {
                        return e;
                    }
                    match e
                        .get_ref()
                        .and_then(|inner| inner.downcast_ref::<eidola_tor::DialError>())
                    {
                        Some(dial) => {
                            TorDialFailure::into_io(failure_of(dial, &self.running), e.kind())
                        }
                        None => e,
                    }
                })
            })
        }
    }

    /// A test network's dialer, behind the box every client holds.
    #[cfg(feature = "test-support")]
    struct SharedDialer(Arc<dyn Dialer>);

    #[cfg(feature = "test-support")]
    impl Dialer for SharedDialer {
        fn dial<'a>(
            &'a self,
            host: &'a str,
            port: u16,
        ) -> BoxFuture<'a, std::io::Result<PipeStream>> {
            self.0.dial(host, port)
        }
    }

    /// Lock `m`, recovering the data from a poisoned lock: every value
    /// behind these locks is valid whatever a panicking holder was doing.
    fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A status change is announced only when a surface would show it**:
    /// the state, a blockage's reason, and progress by ten points; a percent
    /// within a step, or Arti's wording, is not a change.
    #[test]
    fn a_status_change_is_announced_only_when_a_surface_would_show_it() {
        let shown = |s: TorState| s.shown();
        assert_eq!(
            shown(TorState::Bootstrapping { percent: 41 }),
            shown(TorState::Bootstrapping { percent: 49 })
        );
        assert_ne!(
            shown(TorState::Bootstrapping { percent: 49 }),
            shown(TorState::Bootstrapping { percent: 50 })
        );
        let blocked = |reason, message: &str| TorState::Blocked {
            reason,
            percent: 10,
            message: message.into(),
        };
        assert_eq!(
            shown(blocked(TorBlockReason::Offline, "a")),
            shown(blocked(TorBlockReason::Offline, "b"))
        );
        assert_ne!(
            shown(blocked(TorBlockReason::Offline, "a")),
            shown(blocked(TorBlockReason::Filtered, "a"))
        );
        let all = [
            TorState::Off,
            TorState::NotStarted,
            TorState::Bootstrapping { percent: 0 },
            TorState::Ready,
            blocked(TorBlockReason::Other, ""),
            TorState::Failed {
                message: String::new(),
            },
            TorState::UpdateRequired,
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a.shown(), b.shown(), "{a:?} and {b:?}");
            }
        }
    }

    /// A Tor dialer's reason survives the `io::Error` a dial reports, and
    /// nothing else is read as one.
    #[test]
    fn a_dial_failure_carries_its_reason() {
        let e = TorDialFailure::into_io(TorFailure::HostNotFound, std::io::ErrorKind::NotFound);
        assert_eq!(TorDialFailure::of(&e), Some(TorFailure::HostNotFound));
        let plain = std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "refused");
        assert_eq!(TorDialFailure::of(&plain), None);
    }
}
