//! The Tor handle: one Arti client, its status, and its dormancy.

use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use arti_client::config::TorClientConfigBuilder;
use arti_client::status::{BlockageKind, BootstrapStatus};
use arti_client::{
    BootstrapBehavior, DormantMode, ErrorKind, HasKind, IsolationToken, StreamPrefs, TorClient,
    UnsupportedSoftwareAction,
};
use futures_util::StreamExt as _;
use tokio::sync::watch;
use tor_rtcompat::PreferredRuntime;

use crate::dialer::{DialError, TorDialer};
use crate::provider;
use crate::store::{StoreContention, TursoStoreOpener};

/// A Tor client for Eidola's requests.
///
/// Cheap to clone; every clone is the same client. Creating one touches no
/// network: it bootstraps on first use ([`Tor::bootstrap`], or the first
/// dial of a [`TorDialer`]), from the directory cache when that is warm.
///
/// The client is built with Arti's `DisableClient` action, so a Tor network
/// that declares this build unsupported puts it in a terminal state
/// ([`TorStatus::UpdateRequired`], every dial failing with
/// [`DialError::UpdateRequired`]) instead of exiting the process.
#[derive(Clone)]
pub struct Tor {
    shared: Arc<Shared>,
}

/// State shared by the handle, its dialers and its status task.
pub(crate) struct Shared {
    pub(crate) client: Arc<TorClient<PreferredRuntime>>,
    contention: Arc<StoreContention>,
    local: Mutex<Local>,
    status: watch::Sender<TorStatus>,
    status_task: Mutex<Option<tokio::task::AbortHandle>>,
}

/// What this crate knows that Arti's bootstrap status does not say.
#[derive(Debug, Default)]
struct Local {
    /// Something has asked the client to bootstrap.
    started: bool,
    /// The last bootstrap attempt failed, with this message.
    failed: Option<String>,
    /// A bootstrap attempt failed because this build is unsupported.
    update_required: bool,
}

/// What the client is doing, for the app to show.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TorStatus {
    /// Nothing has used Tor yet, and it has made no connection.
    NotStarted,
    /// Connecting to the Tor network and fetching its directory.
    Bootstrapping {
        /// Rough progress, 0 to 100.
        percent: u8,
    },
    /// Ready to open connections.
    Ready,
    /// Not making progress, for the reason given. Arti keeps trying, and
    /// the status moves on when it gets further.
    Blocked {
        reason: BlockReason,
        /// Rough progress, 0 to 100.
        percent: u8,
        /// Arti's description of the problem, in English.
        message: String,
    },
    /// The last bootstrap attempt failed; the next use tries again.
    Failed {
        /// The failure, in English.
        message: String,
    },
    /// The Tor network no longer supports this version of the software. Tor
    /// stays unusable until Eidola is updated.
    UpdateRequired,
}

/// Why bootstrapping is stuck.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockReason {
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
    /// Another Tor client (another Eidola process using the same profile)
    /// holds the directory cache; this one starts when it lets go.
    CacheInUse,
    /// Anything Arti reports that is not one of the above.
    Other,
}

/// Why a [`Tor`] could not be created.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum TorError {
    /// [`Tor::new`] was called outside a tokio runtime.
    #[error("Tor needs a tokio runtime: {0}")]
    NoRuntime(#[source] std::io::Error),
    /// The process already has a rustls provider other than
    /// `eidola_tls::provider()`.
    #[error("a TLS crypto provider other than Eidola's is installed in this process")]
    IncompatibleCryptoProvider,
    /// The state or cache directory, or one above it, can be modified by
    /// someone other than this user.
    #[error("Tor's directories are not private: {0}")]
    Permissions(#[source] arti_client::Error),
    /// The configuration Arti was given is invalid.
    #[error("invalid Tor configuration: {0}")]
    Config(#[source] arti_client::config::ConfigBuildError),
    /// Arti could not create the client (its state or directory cache, for
    /// instance).
    #[error("could not set up Tor: {0}")]
    Setup(#[source] arti_client::Error),
}

impl Tor {
    /// Create the client, keeping its state (guards and circuit-timeout
    /// estimates) in `state_dir` and its directory cache in `cache_dir`.
    ///
    /// Both directories are created if missing, private to this user, and
    /// checked as Arti checks them: neither they nor any directory above
    /// them may be writable by another user ([`TorError::Permissions`]).
    /// They should be two different directories inside the profile.
    ///
    /// Must be called within a tokio runtime, which the client runs on.
    /// Installs `eidola_tls::provider()` as the process-default rustls provider if
    /// there is none ([`TorError::IncompatibleCryptoProvider`] if there is
    /// another). Touches no network.
    pub fn new(state_dir: &Path, cache_dir: &Path) -> Result<Self, TorError> {
        provider::ensure()?;
        let runtime = PreferredRuntime::current().map_err(TorError::NoRuntime)?;
        let config = TorClientConfigBuilder::from_directories(state_dir, cache_dir)
            .build()
            .map_err(TorError::Config)?;
        let contention = StoreContention::new();
        let client = TorClient::with_runtime(runtime)
            .config(config)
            .bootstrap_behavior(BootstrapBehavior::OnDemand)
            .on_unsupported_software(UnsupportedSoftwareAction::DisableClient)
            .dirmgr_store_opener(Arc::new(TursoStoreOpener::new(contention.clone())))
            .create_unbootstrapped()
            .map_err(|e| match e.kind() {
                ErrorKind::FsPermissions => TorError::Permissions(e),
                _ => TorError::Setup(e),
            })?;

        let shared = Arc::new(Shared {
            client,
            contention,
            local: Mutex::new(Local::default()),
            status: watch::Sender::new(TorStatus::NotStarted),
            status_task: Mutex::new(None),
        });
        let task = tokio::spawn(follow_status(
            Arc::downgrade(&shared),
            shared.client.bootstrap_events(),
            shared.contention.subscribe(),
        ));
        *lock(&shared.status_task) = Some(task.abort_handle());
        shared.recompute();
        Ok(Self { shared })
    }

    /// The client's status, updated as it changes.
    pub fn status(&self) -> watch::Receiver<TorStatus> {
        self.shared.status.subscribe()
    }

    /// Bootstrap the client, if it has not already, and wait until it has a
    /// usable directory.
    ///
    /// From a warm cache that is before any connection to the network
    /// exists: the status stays [`TorStatus::Bootstrapping`] until the first
    /// one does, and reads [`TorStatus::Ready`] from then on.
    ///
    /// Idempotent and unbounded: it waits as long as Arti keeps trying (the
    /// status says why it is stuck). Dialing calls this itself, bounded by
    /// the dialer's bootstrap timeout, so calling it is only needed to warm
    /// the client ahead of use. Dropping the future stops the wait, not the
    /// bootstrap.
    pub async fn bootstrap(&self) -> Result<(), DialError> {
        self.shared.bootstrap().await
    }

    /// A new dialer, in a new isolation group: its streams share circuits
    /// with each other and never with another dialer's.
    pub fn dialer(&self) -> TorDialer {
        let mut prefs = StreamPrefs::new();
        prefs.set_isolation(IsolationToken::new());
        TorDialer::new(self.shared.clone(), prefs)
    }

    /// Put the client in Arti's soft dormancy (`true`), suspending its
    /// background work while the app is idle, or wake it (`false`).
    ///
    /// Using the client wakes it by itself: a dial out of dormancy proceeds
    /// as usual. A client disabled as unsupported stays asleep whatever this
    /// says.
    pub fn set_dormant(&self, dormant: bool) {
        self.shared.client.set_dormant(if dormant {
            DormantMode::Soft
        } else {
            DormantMode::Normal
        });
    }
}

impl Shared {
    pub(crate) async fn bootstrap(&self) -> Result<(), DialError> {
        {
            let mut local = lock(&self.local);
            local.started = true;
            local.failed = None;
        }
        self.recompute();
        let result = self.client.bootstrap().await;
        {
            let mut local = lock(&self.local);
            match &result {
                Ok(()) => local.failed = None,
                Err(e) => {
                    local.failed = Some(e.to_string());
                    local.update_required |= e.kind() == ErrorKind::SoftwareDeprecated;
                }
            }
        }
        self.recompute();
        result.map_err(DialError::from_bootstrap)
    }

    /// Recompute the status from Arti's and this crate's state.
    fn recompute(&self) {
        let status = {
            let local = lock(&self.local);
            status_of(
                &local,
                &self.client.bootstrap_status(),
                self.contention.locked_out(),
            )
        };
        self.status.send_if_modified(|current| {
            let changed = *current != status;
            *current = status;
            changed
        });
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Some(task) = lock(&self.status_task).take() {
            task.abort();
        }
    }
}

/// Recompute the status whenever Arti's status or the cache contention
/// changes, for as long as the client exists.
async fn follow_status(
    shared: Weak<Shared>,
    mut events: arti_client::status::BootstrapEvents,
    mut contention: watch::Receiver<()>,
) {
    loop {
        tokio::select! {
            event = events.next() => if event.is_none() { return },
            changed = contention.changed() => if changed.is_err() { return },
        }
        match shared.upgrade() {
            Some(shared) => shared.recompute(),
            None => return,
        }
    }
}

/// The status, from what this crate knows, Arti's bootstrap status, and
/// whether the directory cache is held by another client.
fn status_of(local: &Local, arti: &BootstrapStatus, cache_locked_out: bool) -> TorStatus {
    let blockage = arti.blocked();
    let unsupported = blockage
        .as_ref()
        .is_some_and(|b| matches!(b.kind(), BlockageKind::UnsupportedSoftware));
    if local.update_required || unsupported {
        return TorStatus::UpdateRequired;
    }
    if !local.started {
        return TorStatus::NotStarted;
    }
    if arti.ready_for_traffic() {
        return TorStatus::Ready;
    }
    if let Some(message) = &local.failed {
        return TorStatus::Failed {
            message: message.clone(),
        };
    }
    let percent = percent(arti.as_frac());
    if cache_locked_out {
        return TorStatus::Blocked {
            reason: BlockReason::CacheInUse,
            percent,
            message: "another Tor client holds the directory cache".to_owned(),
        };
    }
    match blockage {
        // "Waiting to be told to bootstrap" is Arti's state for a client
        // nothing has started, which `started` already rules out.
        Some(b) if matches!(b.kind(), BlockageKind::Disabled) => {
            TorStatus::Bootstrapping { percent }
        }
        Some(b) => TorStatus::Blocked {
            reason: block_reason(&b.kind()),
            percent,
            message: b.message().to_string(),
        },
        None => TorStatus::Bootstrapping { percent },
    }
}

fn block_reason(kind: &BlockageKind) -> BlockReason {
    match kind {
        BlockageKind::Offline => BlockReason::Offline,
        BlockageKind::Filtering => BlockReason::Filtered,
        BlockageKind::CantReachTor => BlockReason::CantReachTor,
        BlockageKind::ClockSkewed => BlockReason::ClockSkewed,
        BlockageKind::CantBootstrap => BlockReason::CantBootstrap,
        _ => BlockReason::Other,
    }
}

/// A fraction from 0 to 1 as a whole percentage.
fn percent(frac: f32) -> u8 {
    // Clamped to 0..=100 first, so the cast cannot truncate.
    (frac.clamp(0.0, 1.0) * 100.0).round() as u8
}

/// Lock `m`, recovering the data from a poisoned lock: every value behind
/// these locks is valid whatever a panicking holder was doing.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(started: bool) -> Local {
        Local {
            started,
            ..Local::default()
        }
    }

    #[test]
    fn status_before_use_is_not_started() {
        let arti = BootstrapStatus::default();
        assert_eq!(
            status_of(&local(false), &arti, false),
            TorStatus::NotStarted
        );
        // Contention alone does not start anything.
        assert_eq!(status_of(&local(false), &arti, true), TorStatus::NotStarted);
    }

    #[test]
    fn status_once_started() {
        let arti = BootstrapStatus::default();
        assert_eq!(
            status_of(&local(true), &arti, false),
            TorStatus::Bootstrapping { percent: 0 }
        );
        assert!(matches!(
            status_of(&local(true), &arti, true),
            TorStatus::Blocked {
                reason: BlockReason::CacheInUse,
                ..
            }
        ));
        let failed = Local {
            started: true,
            failed: Some("nope".into()),
            update_required: false,
        };
        assert_eq!(
            status_of(&failed, &arti, true),
            TorStatus::Failed {
                message: "nope".into()
            }
        );
        let unsupported = Local {
            update_required: true,
            ..failed
        };
        assert_eq!(
            status_of(&unsupported, &arti, false),
            TorStatus::UpdateRequired
        );
    }

    #[test]
    fn percentages() {
        assert_eq!(percent(-1.0), 0);
        assert_eq!(percent(0.004), 0);
        assert_eq!(percent(0.5), 50);
        assert_eq!(percent(0.999), 100);
        assert_eq!(percent(7.0), 100);
        assert_eq!(percent(f32::NAN), 0);
    }

    #[test]
    fn block_reasons() {
        assert_eq!(block_reason(&BlockageKind::Offline), BlockReason::Offline);
        assert_eq!(
            block_reason(&BlockageKind::Filtering),
            BlockReason::Filtered
        );
        assert_eq!(
            block_reason(&BlockageKind::CantReachTor),
            BlockReason::CantReachTor
        );
        assert_eq!(
            block_reason(&BlockageKind::ClockSkewed),
            BlockReason::ClockSkewed
        );
        assert_eq!(
            block_reason(&BlockageKind::CantBootstrap),
            BlockReason::CantBootstrap
        );
        assert_eq!(block_reason(&BlockageKind::Disabled), BlockReason::Other);
    }

    /// A client is created, with its store, without touching the network,
    /// and reports that it has not started.
    #[tokio::test]
    async fn creates_offline() {
        let dir = tempfile::tempdir().unwrap();
        let tor = Tor::new(&dir.path().join("state"), &dir.path().join("cache")).unwrap();
        assert_eq!(*tor.status().borrow(), TorStatus::NotStarted);
        assert!(dir.path().join("cache").join("dir-store.lock").exists());
        assert!(dir.path().join("cache").join("dir-store.db").exists());
        tor.set_dormant(true);
        tor.set_dormant(false);
        assert_eq!(*tor.status().borrow(), TorStatus::NotStarted);
    }

    /// A second client on the same directories is created too, its store
    /// read-only behind the first's lock.
    #[tokio::test]
    async fn second_client_on_the_same_cache() {
        let dir = tempfile::tempdir().unwrap();
        let (state, cache) = (dir.path().join("state"), dir.path().join("cache"));
        let first = Tor::new(&state, &cache).unwrap();
        let second = Tor::new(&state, &cache).unwrap();
        assert!(!first.shared.contention.locked_out());
        assert!(second.shared.contention.locked_out());
    }

    /// Arti's permission check is kept: a cache directory others can write
    /// to is refused, with a typed error.
    #[cfg(unix)]
    #[tokio::test]
    async fn refuses_a_world_writable_directory() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let open = dir.path().join("open");
        std::fs::create_dir(&open).unwrap();
        std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o777)).unwrap();
        let result = Tor::new(&dir.path().join("state"), &open.join("cache"));
        assert!(
            matches!(result, Err(TorError::Permissions(_))),
            "{:?}",
            result.err()
        );
    }

    #[test]
    fn needs_a_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let result = Tor::new(&dir.path().join("state"), &dir.path().join("cache"));
        assert!(matches!(result, Err(TorError::NoRuntime(_))));
    }
}
