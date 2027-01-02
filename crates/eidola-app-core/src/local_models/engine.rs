//! The local engines: the runtime registry, downloads into the managed
//! store, the memory budget and eviction planner, and the `llama-server`
//! subprocesses and their supervision; and, in `added`, the models a reader
//! added and the gate a load passes before it reads one. Desktop-only (the
//! `desktop` feature); the module above holds what every build shares.

mod added;
pub(crate) use added::*;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Inner;
use crate::backends::{EIDOLA_BACKEND_ID, LOCAL_BACKEND_ID};
use crate::changes::{BroadcastSource, Change};
use crate::config::Config;
use crate::error::AppError;

use super::context::{CHECKPOINTS, EngineRoom};
use super::*;

/// How long a spawned engine gets to reach `/health` = 200 before the load
/// is declared failed. Large models on a cold page cache legitimately take
/// minutes to mmap and compile pipelines.
const ENGINE_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Poll interval against `/health` while the engine is loading.
const ENGINE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

/// How long a load waits for the engines it evicted to exit before starting
/// its own anyway. A stopped engine is killed outright, so this bounds only a
/// process that will not die; see [`await_exits`].
const EVICTION_EXIT_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// Minimum interval between download-progress bus emissions.
const PROGRESS_EMIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(400);

/// How long a download may go without receiving anything before it is
/// declared stalled. A read timeout, not a total one: multi-gigabyte models
/// legitimately take hours on a slow link, but a connection that delivers
/// nothing for this long is dead. The shared HTTP client sets no timeout of
/// its own — it also carries loopback engine traffic, where a long silence
/// while a model processes a prompt is normal — so the bound lives here,
/// where it means only "this transfer".
const DOWNLOAD_STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

// ============================================================================
// Runtime state
// ============================================================================

/// Live download bookkeeping. Shared with the transfer task via `Arc` so
/// the snapshot reads progress without any channel plumbing.
struct DownloadEntry {
    display_name: String,
    source_url: String,
    received: AtomicU64,
    /// 0 = unknown (no Content-Length yet).
    total: AtomicU64,
    /// Set once when the user cancels — a watch channel rather than a flag
    /// because the transfer must be *woken*, not polled. A flag can only be
    /// noticed between chunks, so a server that stalls mid-response (or never
    /// answers at all) left a cancelled download blocked in its read forever:
    /// the partial file stayed, the map entry stayed, and every retry was
    /// refused as already downloading.
    cancel: tokio::sync::watch::Sender<bool>,
}

/// A hash in progress: an add's (whose slug has no row yet, so the snapshot
/// synthesizes one from this) or a check's. Shared with the hashing thread
/// via `Arc`, as a download's progress is.
struct HashEntry {
    display_name: String,
    hashed: AtomicU64,
    total: u64,
}

/// Identity of one engine **instance** — a single `llama-server` child and
/// the supervisor task that owns it.
///
/// The engines map is keyed by slug, which is the *name* of
/// a load, not the identity of a process: unload the model and load it again
/// and the same key names a different child. A supervisor is therefore not
/// allowed to reason about "the entry under my key" — its own entry may
/// already have been removed by an unload and replaced by a newer load's,
/// and mutating that one by name is how a stale actor marks a
/// still-warming replacement ready, or deletes it outright on its way to
/// reporting a failure that belongs to a process nobody is waiting for.
///
/// So every mutation a supervisor (or a reservation guard) makes names the
/// instance it owns, and the runtime applies it only if that instance still
/// holds the key. The counter is process-global and monotonic, so a value
/// is never reused and a stale actor cannot forge a live one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EngineInstance(u64);

impl EngineInstance {
    /// Allocate the next instance identity.
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// The engines' **epoch**: bumped every time they are retired, which is when
/// the `local` backend is disabled.
///
/// [`EngineInstance`] gives an entry an identity a stale actor cannot forge;
/// this is the same idea for a load that has no entry yet. A load is allowed
/// by the backend row it read, and then *awaits* — model-file lookup, engine
/// resolution, port pick — before it reserves, so a disable landing in that
/// window sweeps a map the load has not written to yet, and the load would
/// then start an engine for a backend that is off. Sweeping an empty map is
/// not the same as keeping it empty.
///
/// So a load carries the epoch it read **before** its row, and
/// [`LocalRuntime::reserve_engine`] refuses if it has moved: the authority
/// read at the *write* point, under the same lock the sweep takes, exactly as
/// the quit-time shutdown latch is. A sweep takes every entry as it bumps the
/// epoch, so an entry that is present was reserved under the current one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EngineEpoch(u64);

/// A running (or warming-up) engine subprocess. The supervisor task owns
/// the child process; this entry is the control handle.
struct EngineEntry {
    /// Which engine instance this entry *is* — see [`EngineInstance`]. Only
    /// the owner of this identity may mark it ready or retire it.
    instance: EngineInstance,
    port: u16,
    context_tokens: u32,
    ready: bool,
    /// Consumed by `unload` (map removal hands us ownership); the
    /// supervisor kills the child on receipt or on drop.
    shutdown: tokio::sync::oneshot::Sender<()>,
    /// Resolves once this engine's supervisor has finished — its child
    /// killed and reaped, or never started. The supervisor holds the other
    /// half and lets it go when it returns; a load that evicts this engine
    /// waits on it before starting its own ([`await_exits`]).
    exited: tokio::sync::oneshot::Receiver<()>,
    /// The estimate of all the memory it may hold ([`EngineRoom::footprint`])
    /// — the eviction planner's currency.
    footprint: u64,
    /// Pinned engines are protected from *automatic* (LRU) unloading;
    /// manual unload still applies. Runtime state — set from Settings →
    /// Backends on a loaded engine, gone with it.
    pinned: bool,
    /// When a turn last leased this engine (ms since epoch; load time
    /// initially) — the LRU clock.
    last_used_ms: i64,
    /// Turns currently running against this engine. `Arc` so an
    /// [`EngineLease`]'s decrement survives the entry being removed.
    in_flight: Arc<AtomicU64>,
    /// The accepted SHA-256 of the file this engine was loaded from, read by
    /// the change gate under the slug's gate lock and held across the
    /// reservation. Every move of the accepted hash retires the engine, so
    /// a lease hands a turn the hash of the bytes it is served from.
    sha256: String,
    /// The API key this engine's process was (or is about to be) started
    /// with, minted with the reservation; a restart is a new reservation and
    /// so a new key.
    secret: EngineSecret,
}

impl EngineEntry {
    /// Lease this ready engine: bump the LRU clock and the in-flight count.
    /// The caller holds the engines lock.
    fn lease(&mut self) -> LeasedEngine {
        self.last_used_ms = crate::now_ms();
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        LeasedEngine {
            url: format!("http://127.0.0.1:{}", self.port),
            context_tokens: self.context_tokens,
            sha256: self.sha256.clone(),
            secret: self.secret.clone(),
            lease: EngineLease {
                in_flight: self.in_flight.clone(),
            },
        }
    }
}

/// An in-flight-turn hold on an engine: taken when a turn routes to it,
/// released (`Drop`) when the turn ends — success or failure. While any
/// lease is live the engine is never auto-unloaded.
pub(crate) struct EngineLease {
    in_flight: Arc<AtomicU64>,
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Rolls back a warming-engine reservation (made by
/// [`LocalRuntime::reserve_engine`]) if the load never reaches its
/// supervisor — an error return or the loading future being dropped
/// between reserve and spawn. Without it a stranded warming entry would
/// wedge every later load of the model into joining a load no task owns.
struct ReservationGuard {
    local: Arc<LocalRuntime>,
    bus: BroadcastSource,
    /// The reservation to roll back — **by instance**, so a rollback that
    /// runs after an unload-then-reload cycle cannot take the replacement
    /// down with it.
    reservation: Option<(String, EngineInstance)>,
}

impl ReservationGuard {
    /// The supervisor now owns the entry; the guard stands down.
    fn defuse(mut self) {
        self.reservation = None;
    }
}

impl Drop for ReservationGuard {
    fn drop(&mut self) {
        if let Some((slug, instance)) = self.reservation.take()
            && self.local.retire_instance(&slug, instance)
        {
            self.bus.emit(Change::LocalModels);
        }
    }
}

/// What a successful [`LocalRuntime::reserve_engine`] hands its load besides
/// the instance identity.
struct Reserved {
    /// The engines evicted to make room, each with the entry it held, already
    /// out of the registry — see [`LocalRuntime::reserve_engine`]. The load
    /// signals each one.
    evicted: Vec<(String, EngineEntry)>,
    /// The port the engine is registered on, which the load must start it on:
    /// the one it asked for, unless another engine already holds that.
    port: u16,
    /// The half of the entry's `exited` signal its supervisor holds for as
    /// long as it runs.
    exited: tokio::sync::oneshot::Sender<()>,
    /// The key the engine must be started with: the one its entry holds.
    secret: EngineSecret,
}

impl std::fmt::Debug for Reserved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reserved")
            .field(
                "evicted",
                &self
                    .evicted
                    .iter()
                    .map(|(slug, _)| slug)
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// A standing failure for one slug — everything the surface
/// showing it needs to offer a way out.
///
/// `source_url` is what makes a retry possible for the case where the failure
/// is *all that is left*: a download that failed left no file, so the row a
/// snapshot synthesizes for it has nothing to load and nothing to delete, and
/// the only honest verb is "try that download again" — which needs the URL the
/// row itself cannot otherwise remember. It is `None` for an engine-load
/// failure, whose `.gguf` is on disk and whose retry is an ordinary Load.
pub(crate) struct EngineFailure {
    pub(crate) failure: LocalModelFailure,
    pub(crate) source_url: Option<String>,
}

impl EngineFailure {
    /// A failure with no way back to a download — every load-side failure.
    fn load(failure: LocalModelFailure) -> Self {
        Self {
            failure,
            source_url: None,
        }
    }
}

/// All runtime (non-durable) local-inference state, held by `Inner` behind
/// an `Arc` so transfer/supervisor tasks can outlive individual calls.
/// Plain `std::sync::Mutex` — never held across an `.await`.
#[derive(Default)]
pub(crate) struct LocalRuntime {
    /// Downloads in flight, keyed by slug. **A slug is claimed by a row, a
    /// download or an add** — never two — so a download and an add check
    /// each other's map under this lock, taken before [`Self::hashing`].
    downloads: StdMutex<HashMap<String, Arc<DownloadEntry>>>,
    /// Hashes in flight, keyed by slug: an add's (its claim on the slug) or
    /// a check's.
    hashing: StdMutex<HashMap<String, Arc<HashEntry>>>,
    /// Files an add is adding, by the canonical path of the first part
    /// (`Adding`): one add of a file at a time, whatever it was found as.
    adding: StdMutex<std::collections::HashSet<PathBuf>>,
    /// One check of a model's file at a time, per slug: the gate, verify,
    /// accept, forget and delete each hold it across their read and write of
    /// the model's row, so none of them writes over another's finding.
    gate_locks: StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// The engines, by slug. The `local` backend is the only one with any.
    engines: StdMutex<HashMap<String, EngineEntry>>,
    /// Last failure per slug — download or load — until retried.
    failures: StdMutex<HashMap<String, EngineFailure>>,
    /// Test override for the machine memory budget ([`memory_budget`]).
    budget_override: StdMutex<Option<u64>>,
    /// Test-only size of the machine's memory ([`Self::machine_memory`]).
    #[cfg(feature = "test-support")]
    machine_override: StdMutex<Option<u64>>,
    /// The current [`EngineEpoch`]. **Only ever touched while the `engines`
    /// lock is held** — that ordering is what makes "bump on retirement" and
    /// "validate on reservation" atomic with respect to each other; it is an
    /// atomic for the reason [`Self::shutting_down`] is.
    epoch: AtomicU64,
    /// Test-only home directory detection reads every root from, with no
    /// environment, so a test's detection sees its fixtures and nothing of
    /// the machine it runs on.
    #[cfg(feature = "test-support")]
    detection_home: StdMutex<Option<PathBuf>>,
    /// Test-only pause at each of a load's hand-off points
    /// ([`Self::pause_at_load_checkpoint`]).
    #[cfg(feature = "test-support")]
    load_pause: StdMutex<Option<std::time::Duration>>,
    /// Test-only rendezvous at both ends of a wait for another caller's load
    /// ([`Window::EngineJoin`](crate::test_seams::Window::EngineJoin)).
    #[cfg(feature = "test-support")]
    pub(crate) join_window: crate::test_seams::Windows,
    /// Test-only count of `llama-server` processes actually started.
    ///
    /// The witness a test needs for "nothing was executed": a child that is
    /// killed microseconds after `fork` leaves no trace of its own — no
    /// output, no file it had time to touch — so *whether a process was
    /// started* cannot be observed from outside the parent. It is counted
    /// where it happens instead.
    #[cfg(feature = "test-support")]
    engine_spawns: AtomicU64,
    /// Test override for the engine readiness budget
    /// ([`ENGINE_READY_TIMEOUT`]), so a test can watch the deadline fire
    /// without waiting out the real one.
    ready_timeout_override: StdMutex<Option<std::time::Duration>>,
    /// One-way shutdown latch. Set by [`Inner::shutdown_all_engines`] and
    /// checked by [`Self::reserve_engine`] — **both under the `engines`
    /// lock**, which is what makes it race-free; the atomic is only here
    /// because the lock guards a bare `HashMap` rather than a state struct.
    ///
    /// Without it, a load already past its `await`s (backend lookup, port
    /// pick, `fs::metadata`) but not yet at its reservation would resume
    /// *after* the drain observed an empty registry, reserve, and spawn a
    /// subprocess that the imminent `exit()` orphans. Never cleared: the
    /// process is quitting.
    shutting_down: std::sync::atomic::AtomicBool,
}

impl LocalRuntime {
    /// The loopback base URL + context window of `slug`'s engine, once it is
    /// ready.
    pub(crate) fn ready_engine(&self, slug: &str) -> Option<(String, u32)> {
        let engines = self.engines.lock().expect("engines lock");
        engines.get(slug).and_then(|e| {
            e.ready
                .then(|| (format!("http://127.0.0.1:{}", e.port), e.context_tokens))
        })
    }

    /// Lease a ready engine for one turn: bumps the LRU clock and the
    /// in-flight count (released when the returned [`EngineLease`] drops).
    /// `None` while absent or still warming up.
    pub(crate) fn lease_engine(&self, slug: &str) -> Option<LeasedEngine> {
        let mut engines = self.engines.lock().expect("engines lock");
        let entry = engines.get_mut(slug)?;
        if !entry.ready {
            return None;
        }
        Some(entry.lease())
    }

    /// Lease a ready engine **only while the caller's authorization stands**:
    /// `epoch` is the one it read beside the backend row that allowed it, and
    /// a disable since then has moved it, although the backend may have been
    /// enabled and the same slug loaded again in between. `None` for absent,
    /// warming, or retired since; the caller's start path then refuses the
    /// last of those itself ([`Self::engine_joinable`]).
    pub(crate) fn lease_authorized_engine(
        &self,
        slug: &str,
        epoch: EngineEpoch,
    ) -> Option<LeasedEngine> {
        let mut engines = self.engines.lock().expect("engines lock");
        if self.epoch_locked() != epoch {
            return None;
        }
        engines
            .get_mut(slug)
            .filter(|entry| entry.ready)
            .map(EngineEntry::lease)
    }

    /// The engines [`Self::lease_authorized_engine`] would lease under
    /// `epoch` — **the listing's question asked with the lease's own
    /// predicate**, under the same lock, so nothing can be advertised that the
    /// lease is certain to refuse. `(slug, context_tokens)` per engine, sorted
    /// by slug.
    pub(crate) fn leasable_engines(&self, epoch: EngineEpoch) -> Vec<(String, u32)> {
        let engines = self.engines.lock().expect("engines lock");
        if self.epoch_locked() != epoch {
            return Vec::new();
        }
        let mut out: Vec<(String, u32)> = engines
            .iter()
            .filter(|(_, entry)| entry.ready)
            .map(|(slug, entry)| (slug.clone(), entry.context_tokens))
            .collect();
        out.sort();
        out
    }

    /// Whether a load acting for `epoch` may **join** an existing entry for
    /// `slug`: `Ok(true)` to join, `Ok(false)` when there is nothing to join,
    /// `Err` when the engines have been retired since `epoch` was read.
    fn engine_joinable(&self, slug: &str, epoch: EngineEpoch) -> Result<bool, LoadRefusal> {
        let engines = self.engines.lock().expect("engines lock");
        self.check_epoch_locked(epoch)?;
        Ok(engines.contains_key(slug))
    }

    /// The current epoch. Caller must hold the `engines` lock.
    fn epoch_locked(&self) -> EngineEpoch {
        EngineEpoch(self.epoch.load(Ordering::SeqCst))
    }

    /// Refuse an `epoch` a retirement has moved past. Caller must hold the
    /// `engines` lock.
    fn check_epoch_locked(&self, epoch: EngineEpoch) -> Result<(), LoadRefusal> {
        if self.epoch_locked() != epoch {
            return Err(LoadRefusal::BackendChanged {
                backend: LOCAL_BACKEND_ID.to_string(),
            });
        }
        Ok(())
    }

    /// The epoch to read before the backend row that allows a load, to hand to
    /// [`Self::reserve_engine`]. See [`EngineEpoch`].
    pub(crate) fn engine_epoch(&self) -> EngineEpoch {
        let _engines = self.engines.lock().expect("engines lock");
        self.epoch_locked()
    }

    /// The lock a check of `slug`'s file holds ([`Self::gate_locks`]).
    fn gate_lock(&self, slug: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.gate_locks
            .lock()
            .expect("gate locks")
            .entry(slug.to_string())
            .or_default()
            .clone()
    }

    /// Whether an entry (ready or warming) exists for `slug`.
    fn engine_present(&self, slug: &str) -> bool {
        self.engines
            .lock()
            .expect("engines lock")
            .contains_key(slug)
    }

    /// Atomically plan evictions for a new engine and insert its warming
    /// entry — one critical section over the engines map, so two concurrent
    /// loads of different models can never both conclude that the same free
    /// memory covers them (each sees the other's reservation in its own
    /// plan). Returns `Ok(None)` when an entry for `slug` already exists
    /// (join that load) and `Ok(Some((instance, reserved)))` when the
    /// reservation is in place — the instance identity being what the
    /// spawned supervisor must present for every later mutation of the
    /// entry. `Err` refuses without reserving or unloading anything.
    ///
    /// **The victims leave the registry in the same critical section.** The
    /// plan chose them because nothing was leasing them at that instant, and
    /// that is true only while this lock is held: left registered for the
    /// caller to unload afterwards, a turn could lease one in between and
    /// have its engine killed under it, and another load's plan would count
    /// memory this one has already spent as still held. So each comes back
    /// detached ([`Reserved::evicted`]), and the caller has only to signal it.
    fn reserve_engine(
        &self,
        slug: &str,
        port: u16,
        room: EngineRoom,
        shutdown: tokio::sync::oneshot::Sender<()>,
        epoch: EngineEpoch,
        sha256: &str,
    ) -> Result<Option<(EngineInstance, Reserved)>, LoadRefusal> {
        let mut engines = self.engines.lock().expect("engines lock");
        // The shutdown authority is checked *here*, inside the reservation's
        // critical section and under the same lock the drain takes — not by
        // the caller before its `await`s, which is exactly the window that
        // would let a mid-flight load spawn a subprocess after the drain.
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(LoadRefusal::Quitting);
        }
        // Same shape, different authority: the backend row that allowed this
        // load may have been disabled since. Refused here, inside the critical
        // section the retirement's own sweep takes.
        self.check_epoch_locked(epoch)?;
        if engines.contains_key(slug) {
            return Ok(None);
        }
        // **A port is an engine's from its reservation until its entry goes.**
        // A load picks one by binding port 0 and letting it go, and its own
        // child binds it only seconds later; another load picking meanwhile can
        // be handed the same port, and then one engine's `/health` answers
        // for the other's — marking ready, and routing turns to, a server
        // holding different weights. Every registered engine's port is here,
        // so a port one holds is picked again until none does.
        let mut port = port;
        let mut picks = 0;
        while engines.values().any(|e| e.port == port) {
            picks += 1;
            if picks > MAX_PORT_PICKS {
                return Err(LoadRefusal::NoPort { detail: None });
            }
            port = pick_free_port()?;
        }
        let snapshot: Vec<EngineUsage> = engines
            .iter()
            .map(|(slug, e)| EngineUsage {
                slug: slug.clone(),
                footprint: e.footprint,
                last_used_ms: e.last_used_ms,
                pinned: e.pinned,
                in_flight: e.in_flight.load(Ordering::SeqCst),
                warming: !e.ready,
            })
            .collect();
        let victims = plan_evictions(room.footprint, self.memory_budget(), &snapshot)?;
        let evicted = victims
            .into_iter()
            .filter_map(|victim| engines.remove_entry(&victim))
            .collect();
        let instance = EngineInstance::next();
        let (exited_tx, exited) = tokio::sync::oneshot::channel();
        let secret = EngineSecret::generate();
        engines.insert(
            slug.to_string(),
            EngineEntry {
                instance,
                port,
                context_tokens: room.tokens,
                ready: false,
                shutdown,
                exited,
                footprint: room.footprint,
                pinned: false,
                last_used_ms: crate::now_ms(),
                in_flight: Arc::new(AtomicU64::new(0)),
                sha256: sha256.to_string(),
                secret: secret.clone(),
            },
        );
        Ok(Some((
            instance,
            Reserved {
                evicted,
                port,
                exited: exited_tx,
                secret,
            },
        )))
    }

    /// **The gate every instance-scoped effect passes through**: run `f` while
    /// and only while `instance` still holds `slug`, under the `engines` lock.
    ///
    /// A supervisor outlives its own registration. Its entry can be taken by
    /// an unload, an eviction, the quit drain, or its backend being
    /// disabled — and the key can be occupied again by a newer
    /// load — all while this task sits between two `await`s. So a supervisor
    /// may never name its effect by key alone, and *every* arm has to ask the
    /// same question: is this still mine?
    ///
    /// Asking it in one place is the difference between an invariant and a
    /// habit. Each arm that asked separately was one that could forget, and
    /// one did: the failure-filing arm treated an *absent* key as licence to
    /// record, so a deliberate unload could leave "exited unexpectedly" on a
    /// row that is merely available. The closure receives the instance's own
    /// [`OccupiedEntry`](std::collections::hash_map::OccupiedEntry) — the only
    /// handle it gets — so it can promote or remove *that* entry and reach no
    /// other, and an arm that skips the gate has nothing to act on at all.
    /// `None` means the instance is gone; every caller's answer to that is to
    /// do nothing.
    fn if_still_registered<T>(
        &self,
        slug: &str,
        instance: EngineInstance,
        f: impl FnOnce(std::collections::hash_map::OccupiedEntry<'_, String, EngineEntry>) -> T,
    ) -> Option<T> {
        use std::collections::hash_map::Entry;
        let mut engines = self.engines.lock().expect("engines lock");
        match engines.entry(slug.to_string()) {
            Entry::Occupied(entry) if entry.get().instance == instance => Some(f(entry)),
            _ => None,
        }
    }

    /// Mark a warming entry ready. Returns whether it did; `false` means this
    /// instance was unloaded (and possibly replaced) while it warmed up, and
    /// its caller owes its child a kill rather than a promotion.
    fn mark_engine_ready(&self, slug: &str, instance: EngineInstance) -> bool {
        self.if_still_registered(slug, instance, |mut entry| entry.get_mut().ready = true)
            .is_some()
    }

    /// Drop an entry. Returns whether it did. Used by every path that ends one
    /// engine's life on the engine's own account (a rolled-back reservation, a
    /// supervisor's failure); the user-driven verbs remove by key, because
    /// "unload whatever is loaded under this id" is exactly what they mean.
    fn retire_instance(&self, slug: &str, instance: EngineInstance) -> bool {
        self.if_still_registered(slug, instance, |entry| {
            entry.remove();
        })
        .is_some()
    }

    /// Retire one instance and file its failure — **both inside the gate**, so
    /// a report can only ever be filed by the instance whose row it decorates.
    ///
    /// A standing failure exists to explain a model's state to whoever is
    /// looking at it. An instance that no longer holds its key has no such
    /// state to explain: something deliberate ended it, and the row now shows
    /// what that something left behind. Filing anyway is how a plain unload
    /// grows a spurious "exited unexpectedly", and how a newer load under the
    /// same key inherits a dead process's complaint.
    ///
    /// Nothing is swallowed by the silence. The caller waiting on this load
    /// gets the message over its own channel (`ready_tx`), and a second caller
    /// that joined the load reads "the engine load was cancelled" from
    /// [`Inner::await_engine_ready`] — which is what actually happened.
    fn fail_instance(&self, slug: &str, instance: EngineInstance, failure: LocalModelFailure) {
        self.if_still_registered(slug, instance, |entry| {
            entry.remove();
            self.failures
                .lock()
                .expect("failures lock")
                .insert(slug.to_string(), EngineFailure::load(failure));
        });
    }

    /// Take the entry loaded under `slug`, whatever instance it is — the
    /// user-driven unload. The caller owns the returned shutdown sender.
    fn take_engine(&self, slug: &str) -> Option<EngineEntry> {
        self.engines.lock().expect("engines lock").remove(slug)
    }

    /// Take every entry and move the [`EngineEpoch`], for the backend being
    /// disabled. The caller owns the returned shutdown senders.
    ///
    /// The reports those engines filed go with them: an engine that could not
    /// start is nothing to show for a backend that is off. A **download**
    /// report is not an engine's: it belongs to the file and carries the URL a
    /// retry needs (see [`EngineFailure`]), so it survives — retiring engines
    /// is not a reason to forget that a download failed.
    ///
    /// Returns the entries alongside the number of reports forgotten, because
    /// the caller's question is "did anything change?" and neither half answers
    /// it alone.
    fn take_all_engines(&self) -> (Vec<EngineEntry>, usize) {
        let mut engines = self.engines.lock().expect("engines lock");
        // Bumped under the `engines` lock, so a reservation either happened
        // before this sweep (and is in `engines`, and is taken below) or
        // validates its epoch after it (and is refused). There is no third
        // interleaving — which is the whole point, since a load can be
        // mid-flight with nothing in the map to sweep.
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let mut failures = self.failures.lock().expect("failures lock");
        let standing = failures.len();
        failures.retain(|_, failure| failure.source_url.is_some());
        let reports = standing - failures.len();
        (engines.drain().map(|(_, entry)| entry).collect(), reports)
    }

    /// Run `f` — the one place in this crate that starts a process — only
    /// while the load that asked for it still holds its registration.
    ///
    /// **The registration is the licence to run a subprocess**, and this is
    /// the single check that enforces it. A load reserves, then hands its
    /// supervisor to `tokio::spawn`, and that task's first poll can land an
    /// arbitrary time later — after a quit drained the registry, after an
    /// unload or an eviction took the entry, after the backend was disabled. Every one of those removes the entry under the
    /// `engines` lock, so asking *under the same lock* whether this instance
    /// still holds its key answers all of them at once, and answers any future
    /// path that ends an engine's life without anyone remembering to add a
    /// check here.
    ///
    /// It is [`Self::if_still_registered`] with a message attached — the same
    /// gate every other instance-scoped effect passes through.
    ///
    /// It subsumes the quit latch it replaced: the drain empties the map and
    /// sets the latch in one critical section, and [`Self::reserve_engine`]
    /// refuses to reserve afterwards — so an entry that is still present at
    /// this moment is proof that no drain has run since it was made. The latch
    /// is read below only to *word* the refusal, never as the authority.
    ///
    /// Holding the `engines` lock across the spawn is safe and deliberate:
    /// `Command::spawn` is synchronous (no `await` under the guard) and
    /// touches nothing in this map. Killing a child a moment after starting it
    /// is not the same as never starting it — a model is mmapped and
    /// gigabytes are touched on the way up.
    fn spawn_if_still_registered<T>(
        &self,
        slug: &str,
        instance: EngineInstance,
        f: impl FnOnce() -> T,
    ) -> Result<T, &'static str> {
        self.if_still_registered(slug, instance, |_entry| {
            #[cfg(feature = "test-support")]
            self.engine_spawns.fetch_add(1, Ordering::SeqCst);
            f()
        })
        .ok_or(if self.shutting_down.load(Ordering::SeqCst) {
            "Eidola is shutting down"
        } else {
            "the load was cancelled before the engine started"
        })
    }

    /// Test seam: how many `llama-server` processes have been started.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn engine_spawn_count(&self) -> u64 {
        self.engine_spawns.load(Ordering::SeqCst)
    }

    /// The total memory the engine pool may occupy: a fixed fraction of
    /// physical RAM (leaving headroom for the app and the OS), or the test
    /// override. The estimate errs permissive — a genuinely-too-big load
    /// still fails at the engine and surfaces honestly.
    fn memory_budget(&self) -> u64 {
        if let Some(b) = *self.budget_override.lock().expect("budget lock") {
            return b;
        }
        self.machine_memory()
            .map(|total| total / MEMORY_BUDGET_DEN * MEMORY_BUDGET_NUM)
            // Unknown RAM (exotic platform): a permissive fallback — the
            // planner never evicts needlessly and real failures surface.
            .unwrap_or(u64::MAX / 2)
    }

    /// Physical RAM, if the platform tells us, or the test override.
    fn machine_memory(&self) -> Option<u64> {
        #[cfg(feature = "test-support")]
        if let Some(bytes) = *self.machine_override.lock().expect("machine memory lock") {
            return Some(bytes);
        }
        total_memory_bytes()
    }

    /// Test seam: plan as on a machine with `bytes` of memory.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_machine_memory_for_test(&self, bytes: u64) {
        *self.machine_override.lock().expect("machine memory lock") = Some(bytes);
    }

    /// Test seam: pin the memory budget so eviction tests are
    /// deterministic on any machine.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_memory_budget_for_test(&self, budget: u64) {
        *self.budget_override.lock().expect("budget lock") = Some(budget);
    }

    /// How long a load may take to reach `/health` = 200
    /// ([`ENGINE_READY_TIMEOUT`]), or the test override. One reading serves
    /// the spawning supervisor and every caller joining its load, so the two
    /// cannot disagree about when the budget is spent.
    fn ready_timeout(&self) -> std::time::Duration {
        (*self
            .ready_timeout_override
            .lock()
            .expect("ready timeout lock"))
        .unwrap_or(ENGINE_READY_TIMEOUT)
    }

    /// Pause at a load's hand-off points, when a test has asked for one.
    ///
    /// A load hands over twice, and a retirement (or an unload, or the quit
    /// drain) can land in either gap: between reading the backend's
    /// configuration and reserving ([`EngineEpoch`]), and between reserving
    /// and its supervisor starting the child
    /// ([`Self::spawn_if_still_registered`]). Both windows are real and
    /// microseconds wide; this widens them so a test can hit one on purpose
    /// rather than by luck. Compiled only into test builds — production has
    /// no such call.
    #[cfg(feature = "test-support")]
    pub(crate) async fn pause_at_load_checkpoint(&self) {
        let pause = *self.load_pause.lock().expect("load pause lock");
        if let Some(pause) = pause {
            tokio::time::sleep(pause).await;
        }
    }

    /// Test seam: see [`Self::pause_at_load_checkpoint`].
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_load_pause_for_test(&self, pause: std::time::Duration) {
        *self.load_pause.lock().expect("load pause lock") = Some(pause);
    }

    /// Test seam: see [`Self::detection_home`].
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_detection_home_for_test(&self, home: PathBuf) {
        *self.detection_home.lock().expect("detection home lock") = Some(home);
    }

    /// Test seam: shorten the engine readiness budget so a test can observe
    /// the deadline without waiting out the real five minutes.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_ready_timeout_for_test(&self, timeout: std::time::Duration) {
        *self
            .ready_timeout_override
            .lock()
            .expect("ready timeout lock") = Some(timeout);
    }

    /// Test seam: register a fake "ready" engine at an arbitrary port, loaded
    /// from weights of `sha256`, so integration tests can route local turns
    /// at a mock upstream without spawning a real llama-server. Returns the
    /// API key requests to it carry.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn register_for_test(&self, slug: &str, port: u16, sha256: &str) -> String {
        self.insert_engine_for_test(slug, port, TEST_FOOTPRINT, false, 0, true, sha256)
    }

    /// Test seam: give a registered engine a window of `tokens`.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn set_context_for_test(&self, slug: &str, tokens: u32) {
        let mut engines = self.engines.lock().expect("engines lock");
        engines.get_mut(slug).expect("registered").context_tokens = tokens;
    }

    /// Test seam: like [`register_for_test`] but with explicit footprint,
    /// pin state, and LRU timestamp — the eviction tests' fixture.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn register_engine_for_test(
        &self,
        slug: &str,
        port: u16,
        footprint: u64,
        pinned: bool,
        last_used_ms: i64,
    ) {
        self.insert_engine_for_test(
            slug,
            port,
            footprint,
            pinned,
            last_used_ms,
            true,
            UNNAMED_TEST_WEIGHTS,
        );
    }

    /// Test seam: an engine that is **still warming** — present in the
    /// registry, not yet leasable. What a load in flight looks like to another
    /// caller.
    #[doc(hidden)]
    #[cfg(feature = "test-support")]
    pub(crate) fn register_warming_for_test(&self, slug: &str, port: u16) {
        self.insert_engine_for_test(
            slug,
            port,
            TEST_FOOTPRINT,
            false,
            0,
            false,
            UNNAMED_TEST_WEIGHTS,
        );
    }

    #[cfg(feature = "test-support")]
    #[allow(clippy::too_many_arguments)]
    fn insert_engine_for_test(
        &self,
        slug: &str,
        port: u16,
        footprint: u64,
        pinned: bool,
        last_used_ms: i64,
        ready: bool,
        sha256: &str,
    ) -> String {
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let secret = EngineSecret::generate();
        let key = secret.expose().to_string();
        // No supervisor runs for a test registration, so nothing holds its
        // exit signal: it reads as already exited.
        let (_, exited) = tokio::sync::oneshot::channel();
        let mut engines = self.engines.lock().expect("engines lock");
        engines.insert(
            slug.to_string(),
            EngineEntry {
                instance: EngineInstance::next(),
                port,
                context_tokens: SMALLEST_CONTEXT,
                ready,
                shutdown: tx,
                exited,
                footprint,
                pinned,
                last_used_ms,
                in_flight: Arc::new(AtomicU64::new(0)),
                sha256: sha256.to_string(),
                secret,
            },
        );
        key
    }
}

/// The hash a test-registered engine names when its test does not say which
/// weights it serves: one no file hashes to.
#[cfg(any(test, feature = "test-support"))]
const UNNAMED_TEST_WEIGHTS: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

// ============================================================================
// Memory budget + the eviction planner
// ============================================================================

/// Fraction of physical RAM the engine pool may occupy (numerator /
/// denominator): 4/5. The remainder is headroom for the app, the OS, and
/// what the estimate of an engine's memory misses ([`EngineRoom::plan`]).
const MEMORY_BUDGET_NUM: u64 = 4;
const MEMORY_BUDGET_DEN: u64 = 5;

/// What an engine a test registers counts for where the test does not say.
#[cfg(feature = "test-support")]
const TEST_FOOTPRINT: u64 = 1 << 30;

/// Physical RAM, if the platform tells us.
fn total_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut size: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = c"hw.memsize";
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                &mut size as *mut u64 as *mut libc::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(size)
    }
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 = meminfo
            .lines()
            .find(|l| l.starts_with("MemTotal:"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some(kb * 1024)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// One loaded engine as the eviction planner sees it.
#[derive(Clone, Debug)]
struct EngineUsage {
    slug: String,
    footprint: u64,
    last_used_ms: i64,
    pinned: bool,
    in_flight: u64,
    /// Still warming up (another load's reservation) — its memory is
    /// committed but there is no engine to gracefully unload yet.
    warming: bool,
}

/// Decide which engines to unload so a new engine of `required` footprint
/// fits inside `budget`. Pure, so the policy is unit-testable:
///
/// - Nothing to do when it already fits.
/// - Otherwise evict least-recently-used first, but **only** engines that
///   are neither pinned nor serving an in-flight turn.
/// - If even evicting every candidate can't make room, `Err` explains
///   what's holding the memory — the caller surfaces it without unloading
///   anything (a pointless eviction would punish the user twice).
fn plan_evictions(
    required: u64,
    budget: u64,
    engines: &[EngineUsage],
) -> Result<Vec<String>, LoadRefusal> {
    if required > budget {
        return Err(LoadRefusal::TooLarge {
            needed: required,
            budget,
        });
    }
    let in_use: u64 = engines.iter().map(|e| e.footprint).sum();
    let mut free = budget.saturating_sub(in_use);
    if free >= required {
        return Ok(Vec::new());
    }

    let mut candidates: Vec<&EngineUsage> = engines
        .iter()
        .filter(|e| !e.pinned && e.in_flight == 0 && !e.warming)
        .collect();
    candidates.sort_by_key(|e| e.last_used_ms);

    let mut evict = Vec::new();
    for e in candidates {
        if free >= required {
            break;
        }
        free = free.saturating_add(e.footprint);
        evict.push(e.slug.clone());
    }
    if free >= required {
        Ok(evict)
    } else {
        let held: u64 = engines
            .iter()
            .filter(|e| e.pinned || e.in_flight > 0 || e.warming)
            .map(|e| e.footprint)
            .sum();
        Err(LoadRefusal::NoRoom {
            needed: required,
            held,
        })
    }
}

// ============================================================================
// Pure helpers
// ============================================================================

/// Directory holding downloaded model files.
pub(crate) fn models_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("models")
}

/// **The store's one containment rule**: whether `resolved`, a path with
/// every link along it followed, lies inside the store, resolved the same
/// way. A lexical prefix says nothing, because a directory in the store can
/// be a link to anywhere. Every decision that a path is the store's (a
/// managed add, a delete) asks this, of a path resolved for its purpose
/// ([`resolved_entry`] for an entry to remove, the whole path for bytes).
pub(crate) fn within_store(store: &Path, resolved: &Path) -> bool {
    std::fs::canonicalize(store)
        .is_ok_and(|store| resolved != store.as_path() && resolved.starts_with(&store))
}

/// Where `path`'s directory entry really is: its directory with every link
/// followed, its own name kept. A link that *is* the entry stays an entry of
/// the directory holding it, and removing it removes the link; an entry in
/// a directory reached through a link is wherever that link leads.
pub(crate) fn resolved_entry(path: &Path) -> std::io::Result<PathBuf> {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("`{}` names no file", path.display()),
        ));
    };
    Ok(std::fs::canonicalize(dir)?.join(name))
}

/// The slug a local-model verb names: `<slug>@local`, or a bare slug (the
/// natural spelling for `eidola model download/load/…`).
pub(crate) fn local_slug(id: &str) -> Result<String, AppError> {
    let mref = crate::backends::parse_model_ref(id);
    // Bare parses as `eidola`, the chat sugar.
    if mref.backend_id != LOCAL_BACKEND_ID && mref.backend_id != EIDOLA_BACKEND_ID {
        return Err(load_refused(
            Some(id),
            LoadRefusal::WrongBackend {
                backend: mref.backend_id,
            },
        ));
    }
    Ok(mref.model)
}

/// A human display name derived from a file stem when nothing better
/// supplies one.
fn prettify_stem(stem: &str) -> String {
    stem.replace(['-', '_'], " ")
}

/// Candidate locations for the **bundled** `local` engine, exe-relative, in
/// probe order. Pure over the executable path so it's unit-testable.
///
/// **One rule on every platform: a `llama-server` sibling of the running
/// executable.** That covers the CLI's Nix output, `target/debug` dev
/// builds, *and* the macOS `.app` — whose sidecar ships at
/// `…/Contents/MacOS/llama-server`, next to the main binary. app-core
/// therefore knows nothing about `.app` internals; the bundle layout is
/// owned by `flake.nix` and `scripts/package-gui-app.sh`.
fn bundled_engine_candidates(exe: &Path) -> Vec<PathBuf> {
    exe.parent()
        .map(|dir| vec![dir.join("llama-server")])
        .unwrap_or_default()
}

/// Resolve the **`local`** (bundled) engine, in order: the config override
/// (`llama_server_path`, the dev escape hatch + test seam), the
/// `EIDOLA_LLAMA_SERVER` env var (set by the Linux GUI wrapper to the
/// copied `$out/bin/llama-server`), then the
/// exe-relative bundled sidecar. There is **no `$PATH` scan** — the managed
/// engine is shipped with the app, never borrowed from the system. Pure over
/// its injected inputs so the ordering is unit-testable.
fn resolve_local_engine_path(
    override_path: Option<&str>,
    env_path: Option<&str>,
    current_exe: Option<&Path>,
    exists: &dyn Fn(&Path) -> bool,
) -> Option<PathBuf> {
    // The override is a pin: set-but-missing resolves to `None` rather than
    // silently falling through (honest for an explicit escape hatch).
    if let Some(p) = override_path {
        let p = PathBuf::from(p);
        return exists(&p).then_some(p);
    }
    if let Some(p) = env_path {
        let p = PathBuf::from(p);
        if exists(&p) {
            return Some(p);
        }
    }
    if let Some(exe) = current_exe {
        for candidate in bundled_engine_candidates(exe) {
            if exists(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// The `local` (bundled) engine binary, resolved against the live process.
///
/// The executable is resolved through any links first. A command reached
/// through a link on `PATH` — `/usr/local/bin/eidola` pointing into
/// `Eidola.app` — is still the bundle's executable, and its sibling is the
/// bundle's sidecar; macOS reports the path the process was started by,
/// link and all, so without this the sibling looked for would be the link's.
/// Linux's `/proc/self/exe` is already resolved, so there it changes nothing.
pub(crate) fn resolve_local_engine(cfg: &Config) -> Option<PathBuf> {
    let env = std::env::var("EIDOLA_LLAMA_SERVER").ok();
    let exe = std::env::current_exe()
        .ok()
        .map(|exe| std::fs::canonicalize(&exe).unwrap_or(exe));
    resolve_local_engine_path(
        cfg.llama_server_path_override.as_deref(),
        env.as_deref(),
        exe.as_deref(),
        &usable_engine_binary,
    )
}

/// Whether `path` is an engine binary this machine can actually execute.
/// The macOS universal app deliberately ships the arm64-only sidecar (see
/// the workspace `AGENTS.md`), so on an Intel Mac the file *exists* inside
/// the `.app` but can only fail with an exec-format error — treating it as
/// present would advertise an engine instead of the honest missing-engine
/// state. Anything unreadable or unrecognized passes through: the check
/// only rejects the known-dishonest case, and a real spawn failure still
/// surfaces its own error.
fn usable_engine_binary(path: &Path) -> bool {
    path.is_file() && runs_on_this_machine(path)
}

/// The Mach-O half of [`usable_engine_binary`]: an unreadable header passes.
#[cfg(target_os = "macos")]
fn runs_on_this_machine(path: &Path) -> bool {
    use std::io::Read;
    let mut header = Vec::new();
    let readable = std::fs::File::open(path)
        .map(|f| f.take(MACHO_HEADER_READ_LEN).read_to_end(&mut header))
        .is_ok();
    !readable
        || macho_machine_compatible(
            macho_cpu_types(&header).as_deref(),
            machine_supports_arm64(),
        )
}

/// Every other platform ships its sidecar for the machine it runs on.
#[cfg(not(target_os = "macos"))]
fn runs_on_this_machine(_path: &Path) -> bool {
    true
}

/// Enough bytes for a fat header with a generous arch count (8-byte header
/// + 32 `fat_arch_64` entries at 32 bytes each).
#[cfg(target_os = "macos")]
const MACHO_HEADER_READ_LEN: u64 = 8 + 32 * 32;

#[cfg(any(test, target_os = "macos"))]
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// Whether the current machine can execute arm64 code (`hw.optional.arm64`
/// — present and 1 on Apple Silicon, including under Rosetta; absent on
/// Intel Macs).
#[cfg(target_os = "macos")]
fn machine_supports_arm64() -> bool {
    let mut val: i32 = 0;
    let mut len = std::mem::size_of::<i32>();
    let name = c"hw.optional.arm64";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut val as *mut i32 as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    rc == 0 && val == 1
}

/// Pure policy over a parsed Mach-O header: reject only a file whose every
/// slice is arm64 on a machine that can't execute arm64. Unknown formats
/// (`None`/empty) pass — the spawn surfaces real errors.
#[cfg(any(test, target_os = "macos"))]
fn macho_machine_compatible(cpu_types: Option<&[u32]>, machine_arm64: bool) -> bool {
    match cpu_types {
        Some(types) if !types.is_empty() => {
            machine_arm64 || !types.iter().all(|&t| t == CPU_TYPE_ARM64)
        }
        _ => true,
    }
}

/// The CPU types declared by a Mach-O header (thin or fat). `None` when the
/// bytes aren't recognizably Mach-O.
#[cfg(any(test, target_os = "macos"))]
fn macho_cpu_types(bytes: &[u8]) -> Option<Vec<u32>> {
    let word = |off: usize, be: bool| -> Option<u32> {
        let b: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(if be {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    };
    const MH_MAGIC: u32 = 0xfeed_face;
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const FAT_MAGIC: u32 = 0xcafe_babe;
    const FAT_MAGIC_64: u32 = 0xcafe_babf;
    let be = word(0, true)?;
    match be {
        FAT_MAGIC | FAT_MAGIC_64 => {
            // Fat headers are big-endian; entries are 20 (`fat_arch`) or 32
            // (`fat_arch_64`) bytes. A Java class file shares FAT_MAGIC, so
            // bound the count to something a real binary would have.
            let entry_size = if be == FAT_MAGIC_64 { 32 } else { 20 };
            let count = word(4, true)? as usize;
            if count == 0 || count > 32 {
                return None;
            }
            (0..count).map(|i| word(8 + i * entry_size, true)).collect()
        }
        MH_MAGIC | MH_MAGIC_64 => Some(vec![word(4, true)?]),
        _ => {
            let le = word(0, false)?;
            if le == MH_MAGIC || le == MH_MAGIC_64 {
                Some(vec![word(4, false)?])
            } else {
                None
            }
        }
    }
}

/// How many times a reservation picks again for a port no other engine holds
/// ([`LocalRuntime::reserve_engine`]).
const MAX_PORT_PICKS: u32 = 8;

/// Pick a free loopback port by binding port 0 and reading the assignment
/// back. The port is free when this returns and not held: two engines of this
/// process are kept apart by the reservation ([`LocalRuntime::reserve_engine`]),
/// and another process binding it first fails the engine's start honestly.
fn pick_free_port() -> Result<u16, LoadRefusal> {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|listener| listener.local_addr())
        .map(|address| address.port())
        .map_err(|e| LoadRefusal::NoPort {
            detail: Some(e.to_string()),
        })
}

// ============================================================================
// Inner methods — the operations `AppCore` wraps.
// ============================================================================

impl Inner {
    /// Claim the file a download into `dir` will become, by the canonical
    /// path an add of it would claim.
    fn claim_download_file(&self, dir: &Path, locator: &str) -> Result<added::Adding, AppError> {
        let io = |e: std::io::Error| AppError::LocalModel {
            message: format!("failed to create models directory: {e}"),
        };
        std::fs::create_dir_all(dir).map_err(io)?;
        let file = std::fs::canonicalize(dir).map_err(io)?.join(locator);
        added::Adding::claim(&self.local, file).ok_or_else(|| AppError::LocalModel {
            message: format!("`{locator}` is being added to the models directory"),
        })
    }

    /// Start downloading a model from `url` in the background. Returns the
    /// `<slug>@local` id immediately; progress and completion arrive as
    /// [`Change::LocalModels`] emissions, and the finished download adds its
    /// own row, with the hash computed as it streamed.
    pub(crate) async fn download_local_model(&self, url: &str) -> Result<String, AppError> {
        let target = resolve_model_download(url)?;
        let ModelDownloadTarget {
            canonical_url,
            file_name,
            slug,
            ..
        } = target.clone();
        let id = engine_model_id(LOCAL_BACKEND_ID, &slug);
        // Where the finished model is in the store: a split model's parts
        // have a folder of their own.
        let locator = if target.parts > 1 {
            format!("{slug}/{file_name}")
        } else {
            file_name.clone()
        };
        let dir = models_dir(&self.data_dir);

        let conn = self.db_conn().await?;
        if rows::get_local_model(&conn, &slug).await?.is_some() {
            return Err(AppError::LocalModel {
                message: format!("`{id}` is already added"),
            });
        }
        // Every part: some of a split set is no model to add, and the download
        // has a folder of its own to go in.
        let there = |index| std::fs::symlink_metadata(dir.join(target.part(index).1)).is_ok();
        if (1..=target.parts).all(there) {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{file_name}` is already in the models directory — add it rather than \
                     download it again"
                ),
            });
        }
        if target.parts > 1 && std::fs::symlink_metadata(dir.join(&slug)).is_ok() {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{slug}` is already in the models directory — add the model in it, or move \
                     it away, rather than download it again"
                ),
            });
        }

        let entry = Arc::new(DownloadEntry {
            display_name: prettify_stem(&slug),
            // Provenance, not a request: the row the finished download adds
            // records this, and a signed link's credentials must not be what
            // is left in the database.
            source_url: canonical_url,
            received: AtomicU64::new(0),
            total: AtomicU64::new(0),
            cancel: tokio::sync::watch::Sender::new(false),
        });
        {
            let mut downloads = self.local.downloads.lock().expect("downloads lock");
            if downloads.contains_key(&slug)
                || self
                    .local
                    .hashing
                    .lock()
                    .expect("hashing lock")
                    .contains_key(&slug)
            {
                return Err(AppError::LocalModel {
                    message: format!("`{file_name}` is already downloading or being added"),
                });
            }
            downloads.insert(slug.clone(), entry.clone());
        }
        // The file this download will be, claimed as an add claims it, until
        // its row is written: an add of a file of that name in the store,
        // meanwhile, is refused rather than becoming a second row.
        let claim = match self.claim_download_file(&dir, &locator) {
            Ok(claim) => claim,
            Err(e) => {
                self.local
                    .downloads
                    .lock()
                    .expect("downloads lock")
                    .remove(&slug);
                return Err(e);
            }
        };
        self.local
            .failures
            .lock()
            .expect("failures lock")
            .remove(&slug);
        self.bus.emit(Change::LocalModels);

        let client = self.plain_client(crate::transport::Purpose::Fetch)?;
        let bus = self.bus.clone();
        let local = self.local.clone();
        let slug_task = slug.clone();
        // The normalized URL round-trips through `normalize_model_url` (a
        // direct `.gguf` URL, query and all, is its own normal form), so
        // recording it is enough for a retry to re-enter this method
        // unchanged — including the authorization a signed link carries,
        // without which the retry could only fail. This lives in the
        // in-memory failure map and never reaches the disk.
        let retry_url = target.url.clone();
        // Core-owned transfer task: survives any window; cancellation is the
        // wakeable signal on the entry.
        tokio::spawn(async move {
            let result = match run_download(&client, &target, &dir, &entry, &bus).await {
                // The row is written while the download still holds the slug,
                // so there is no moment at which the slug is neither a row
                // nor claimed.
                Ok(sha256) => add_downloaded_row(&conn, &dir, &locator, &slug_task, &entry, sha256)
                    .await
                    .map_err(|e| EngineFailure {
                        failure: LocalModelFailure::DownloadNotAdded {
                            detail: e.to_string(),
                        },
                        source_url: None,
                    }),
                Err(Ended::Cancelled) => Ok(()),
                Err(Ended::Failed(failure)) => Err(EngineFailure {
                    failure,
                    source_url: Some(retry_url),
                }),
            };
            drop(claim);
            // Retiring this transfer and filing its report happen in **one**
            // critical section, for the reason every other report in this
            // module names an instance: the slot is what a second download of
            // the same slug waits on. Removing first and filing after would
            // leave a gap in which a retry starts (its own start clears this
            // key's failures) and then inherits this transfer's error on its
            // fresh row. Holding the downloads lock across the insert orders
            // the two absolutely — a retry either sees the slot occupied and
            // is refused, or starts after the report is already filed and
            // clears it on the way in.
            let mut downloads = local.downloads.lock().expect("downloads lock");
            downloads.remove(&slug_task);
            if let Err(failure) = result {
                local
                    .failures
                    .lock()
                    .expect("failures lock")
                    .insert(slug_task, failure);
            }
            drop(downloads);
            bus.emit(Change::LocalModels);
        });

        Ok(id)
    }

    /// Cancel an in-flight download. The transfer task removes the partial
    /// file and emits when it notices (within one chunk).
    pub(crate) async fn cancel_local_model_download(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let downloads = self.local.downloads.lock().expect("downloads lock");
        match downloads.get(&slug) {
            Some(entry) => {
                entry.cancel.send_replace(true);
                Ok(())
            }
            None => Err(AppError::LocalModel {
                message: format!("no download in progress for `{slug}`"),
            }),
        }
    }

    /// Delete a model this app keeps — a download, or a file found in
    /// `<data_dir>/models` — removing its file and its row. Refuses while the
    /// model is loaded or loading (unload first, explicitly), and for a model
    /// whose file is another tool's or the reader's own: that is Forget, which
    /// leaves the file be. With no row, clears a standing failure (a download
    /// that failed leaves nothing else).
    pub(crate) async fn delete_local_model(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let lock = self.local.gate_lock(&slug);
        let _checking = lock.lock().await;
        {
            let engines = self.local.engines.lock().expect("engines lock");
            if engines.contains_key(&slug) {
                return Err(AppError::LocalModel {
                    message: format!("`{slug}` is loaded — unload it before deleting"),
                });
            }
        }
        {
            let downloads = self.local.downloads.lock().expect("downloads lock");
            if downloads.contains_key(&slug) {
                return Err(AppError::LocalModel {
                    message: format!("`{slug}` is downloading — cancel the download instead"),
                });
            }
        }
        let conn = self.db_conn().await?;
        let row = rows::get_local_model(&conn, &slug).await?;
        if let Some(row) = &row {
            if row.spec.source.origin() != LocalModelOrigin::Managed {
                return Err(AppError::LocalModel {
                    message: format!(
                        "`{slug}` is a file Eidola does not keep — forget it instead, which \
                         leaves the file where it is"
                    ),
                });
            }
            let store = models_dir(&self.data_dir);
            // Every part the row names, there or not: a split set with a
            // part gone still has its others removed.
            let parts = detect::expected_parts(&row.spec)
                .map_err(|message| AppError::LocalModel { message })?;
            // Nothing outside the store is removed: each part's entry is
            // resolved and must be the store's, and one that is not refuses
            // the whole delete before anything goes. What is removed is the
            // resolved entry, so no link along the way is followed after the
            // check.
            let mut entries = Vec::new();
            for part in &parts {
                match resolved_entry(part) {
                    Ok(entry) if within_store(&store, &entry) => entries.push(entry),
                    Ok(_) => {
                        return Err(AppError::LocalModel {
                            message: format!(
                                "`{}` is no longer inside the models directory — forget \
                                 `{slug}` instead, which leaves the file where it is",
                                part.display()
                            ),
                        });
                    }
                    // Its directory is gone, and the part with it.
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(AppError::LocalModel {
                            message: format!("failed to delete `{slug}`: {e}"),
                        });
                    }
                }
            }
            let folder = entries
                .first()
                .and_then(|entry| entry.parent())
                .filter(|folder| within_store(&store, folder))
                .map(Path::to_path_buf);
            for entry in entries {
                match tokio::fs::remove_file(&entry).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(AppError::LocalModel {
                            message: format!("failed to delete `{slug}`: {e}"),
                        });
                    }
                }
            }
            // A split model's own folder, which its parts leave empty. One that
            // holds anything else stays.
            if row.spec.source == LocalModelSource::Download
                && let Some(folder) = folder
            {
                let _ = tokio::fs::remove_dir(folder).await;
            }
            rows::delete_local_model_row(&conn, &slug).await?;
        }
        // Also clears a lingering failure row when no file existed.
        self.local
            .failures
            .lock()
            .expect("failures lock")
            .remove(&slug);
        self.bus.emit(Change::LocalModels);
        if row.is_some() {
            // A local participant's notices read the row it answers from.
            self.bus.emit(Change::Participants);
        }
        Ok(())
    }

    /// Forget the standing failure recorded for `id` (`<slug>@<backend>` or a
    /// bare slug for the managed store).
    ///
    /// A failure is a **report**, not state: it names an attempt that already
    /// ended, and where that attempt left nothing on disk the report is the
    /// whole row a snapshot synthesizes. So acknowledging it is its own verb —
    /// [`Self::delete_local_model`] happens to clear one on its way past, but
    /// that is a file operation, and asking a reader to press Delete to
    /// dismiss an error is asking them to believe something is being deleted.
    ///
    /// Idempotent, and touches nothing else: no file, no engine, no database.
    /// Emits only when something was actually forgotten, so two windows
    /// dismissing the same report raise one invalidation.
    pub(crate) fn dismiss_local_model_failure(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let removed = self
            .local
            .failures
            .lock()
            .expect("failures lock")
            .remove(&slug)
            .is_some();
        if removed {
            self.bus.emit(Change::LocalModels);
        }
        Ok(())
    }

    /// Load a model: spawn `llama-server` on a free loopback port and wait
    /// until its `/health` endpoint reports ready (or the load fails).
    /// Accepts `<slug>@local` or a bare slug.
    ///
    /// **Idempotent**: a ready engine returns immediately; one still
    /// warming up is awaited rather than double-spawned (so a request that
    /// races another request's auto-load simply joins it). Before spawning,
    /// the eviction planner ([`plan_evictions`]) makes room inside the
    /// memory budget by unloading least-recently-used engines that are
    /// neither pinned nor serving an in-flight turn; if even that can't
    /// free enough, the load is refused with an error naming what holds
    /// the memory (and nothing is unloaded).
    ///
    /// Emits [`Change::LocalModels`] at spawn, on ready, and on failure; a
    /// supervisor task owns the child and also emits if the engine later
    /// exits unexpectedly.
    pub(crate) async fn load_local_model(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        // The epoch is read **before** the backend row, and handed to the
        // reservation to validate — see [`EngineEpoch`].
        let epoch = self.local.engine_epoch();
        // Disabling the backend retires its engines, and a rule that only the
        // chat path enforced would let the explicit verb (`eidola model load`,
        // the Load button) start another `llama-server` the moment after the
        // disable stopped one — a disabled backend still holding gigabytes,
        // which is precisely what disabling it asked for. Managing *files*
        // (download, delete) stays open: those are not processes, and a
        // disabled backend's models are still the user's.
        let db_conn = self.db_conn().await?;
        self.require_backend(&db_conn, LOCAL_BACKEND_ID).await?;
        self.load_authorized_engine(&slug, epoch).await
    }

    /// The load itself, for a caller whose authorization `epoch` was read
    /// beside: the backend's enabled row here, the proxy's exposed one there.
    ///
    /// It reads no backend row of its own. Whether the authorization still
    /// stands is asked inside [`LocalRuntime::reserve_engine`]'s critical
    /// section, the only place the answer cannot go stale before it is used.
    pub(crate) async fn load_authorized_engine(
        &self,
        slug: &str,
        epoch: EngineEpoch,
    ) -> Result<(), AppError> {
        let cfg = self.load_config();
        // **The change gate is where a load reads its configuration**: the
        // model's row, its locator followed to the file it names now, and
        // that file's hash when its stat moved. A changed or missing file
        // refuses here, before an engine is joined or reserved. The gate's
        // lock is held until the reservation is in place, so the engine is
        // registered under the hash this check passed: a change recorded or
        // accepted after it finds the reservation and retires it.
        let (gated, checking) = self.gate_local_model_held(slug).await?;

        // Already present: ready → done; warming → join the in-flight load,
        // while this caller's authorization stands (`engine_joinable`).
        if self
            .local
            .engine_joinable(slug, epoch)
            .map_err(|refusal| load_refused(None, refusal))?
        {
            drop(checking);
            if self.local.ready_engine(slug).is_some() {
                return Ok(());
            }
            return self.await_engine_ready(slug).await;
        }

        let model_path = gated.parts[0].clone();
        let engine =
            resolve_local_engine(&cfg).ok_or_else(|| load_refused(None, LoadRefusal::NoEngine))?;

        let port = pick_free_port().map_err(|refusal| load_refused(None, refusal))?;
        // The alias equals the selectable model id, so a chat body's
        // `model` field matches what the engine expects verbatim.
        let model_id = engine_model_id(LOCAL_BACKEND_ID, slug);

        let header = model_path.clone();
        let info = tokio::task::spawn_blocking(move || gguf::read_file(&header))
            .await
            .map_err(|e| AppError::Internal {
                message: format!("reading the model's header did not finish: {e}"),
            })?;
        let room = EngineRoom::plan(
            info.as_ref(),
            gated.row.accepted.stat.size_bytes,
            self.local.machine_memory(),
        );

        // Test seam only: widen the window between the configuration read
        // above and the reservation below, so the race the epoch closes can be
        // driven deliberately. Compiled out of production builds.
        #[cfg(feature = "test-support")]
        self.local.pause_at_load_checkpoint().await;

        // Make room: plan LRU evictions and insert this load's warming
        // entry in one critical section ([`LocalRuntime::reserve_engine`]),
        // so concurrent loads of different models can't double-book the
        // budget. A refusal reserves and unloads nothing.
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let reserved = self
            .local
            .reserve_engine(
                slug,
                port,
                room,
                shutdown_tx,
                epoch,
                &gated.row.accepted.sha256,
            )
            .map_err(|refusal| load_refused(Some(&model_id), refusal))?;
        drop(checking);
        let Some((instance, reserved)) = reserved else {
            // Raced another load between the presence check and here — join
            // that load instead of double-spawning.
            return self.await_engine_ready(slug).await;
        };
        let Reserved {
            evicted,
            port,
            exited,
            secret,
        } = reserved;
        // Until the supervisor takes ownership at spawn, an error return
        // (or this future being dropped) must roll the reservation back —
        // this reservation, named by instance, never whatever holds the key
        // by then.
        let reservation = ReservationGuard {
            local: self.local.clone(),
            bus: self.bus.clone(),
            reservation: Some((slug.to_string(), instance)),
        };
        self.local
            .failures
            .lock()
            .expect("failures lock")
            .remove(slug);
        self.bus.emit(Change::LocalModels);

        // The victims are already out of the registry (the reservation took
        // them), so nothing can lease one now; what is left is to stop them.
        let mut exits = Vec::with_capacity(evicted.len());
        for (_, victim) in evicted {
            // The supervisor may already be gone (its child crashed); either
            // way the entry is out of the map, which is the visible state.
            let _ = victim.shutdown.send(());
            exits.push(victim.exited);
            self.bus.emit(Change::LocalModels);
        }
        // **And they are gone before this engine starts.** The plan made room
        // by subtracting their footprints; a signalled engine still holds its
        // memory until its process is reaped, and two multi-gigabyte models
        // resident together is the overcommit the budget exists to prevent —
        // on a unified-memory Mac, the one that gets processes killed.
        let outstanding = await_exits(exits, EVICTION_EXIT_WAIT).await;
        if outstanding > 0 {
            eprintln!(
                "warning: {outstanding} evicted engine(s) had not exited after {}s; starting                  `{model_id}` anyway",
                EVICTION_EXIT_WAIT.as_secs()
            );
        }

        let key_file = EngineKeyFile::write(&self.data_dir, &secret).map_err(|e| {
            let detail = e.to_string();
            load_refused(None, LoadRefusal::KeyNotWritten { detail })
        })?;
        let mut command = tokio::process::Command::new(&engine);
        command
            .arg("-m")
            .arg(&model_path)
            .args(["--host", "127.0.0.1"])
            .args(["--port", &port.to_string()])
            .arg("--api-key-file")
            .arg(key_file.path())
            // Keys from the environment would be accepted beside this one.
            .env_remove("LLAMA_API_KEY")
            .env_remove("LLAMA_ARG_API_KEY_FILE")
            // The environment could also have it write conversations or logs to disk.
            .env_remove("LLAMA_ARG_CACHE_DISK")
            .env_remove("LLAMA_ARG_KV_OFFLOAD_DIR")
            .env_remove("LLAMA_ARG_SLOT_SAVE_PATH")
            .env_remove("LLAMA_ARG_LOG_FILE")
            .args(["--alias", &model_id])
            .args(["-c", &room.tokens.to_string()])
            .args(["--parallel", &room.slots.to_string()])
            .arg("--kv-unified")
            .args(["--ctx-checkpoints", &CHECKPOINTS.to_string()])
            .args(["--cache-ram", &(room.saved_bytes >> 20).to_string()])
            .args(["-ngl", "999"])
            .arg("--jinja")
            .arg("--no-webui")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);

        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(), LocalModelFailure>>();
        let bus = self.bus.clone();
        let local = self.local.clone();
        // Refuses redirects: the key check sends the engine's key.
        let http = self.plain_client(crate::transport::Purpose::Completion)?;
        let slug = slug.to_string();
        reservation.defuse();
        // Supervisor task: owns the child for its whole life. Cancellation
        // authority is the shutdown channel (map removal → send) — and if
        // the whole runtime is torn down, `kill_on_drop` reaps the child.
        tokio::spawn(async move {
            supervise_engine(
                command,
                port,
                key_file,
                secret,
                http,
                shutdown_rx,
                exited,
                ready_tx,
                bus,
                local,
                slug,
                instance,
            )
            .await;
        });

        match ready_rx.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(failure)) => Err(AppError::LocalEngine { failure }),
            Err(_) => Err(AppError::LocalEngine {
                failure: load_stopped("engine supervisor exited before the model became ready"),
            }),
        }
    }

    /// Wait for another caller's in-flight load of `slug` to settle: ready →
    /// `Ok`, entry gone (load failed / unloaded) → the recorded failure, or
    /// a timeout mirroring the loader's own budget.
    async fn await_engine_ready(&self, slug: &str) -> Result<(), AppError> {
        #[cfg(feature = "test-support")]
        self.local
            .join_window
            .pause(crate::test_seams::Window::EngineJoin)
            .await;
        let budget = self.local.ready_timeout();
        let deadline = std::time::Instant::now() + budget;
        loop {
            if self.local.ready_engine(slug).is_some() {
                #[cfg(feature = "test-support")]
                self.local
                    .join_window
                    .pause(crate::test_seams::Window::EngineJoin)
                    .await;
                return Ok(());
            }
            if !self.local.engine_present(slug) {
                let failure = self
                    .local
                    .failures
                    .lock()
                    .expect("failures lock")
                    .get(slug)
                    .map(|f| f.failure.clone())
                    .unwrap_or_else(|| load_stopped("the engine load was cancelled"));
                return Err(AppError::LocalEngine { failure });
            }
            if std::time::Instant::now() >= deadline {
                return Err(AppError::LocalEngine {
                    failure: LocalModelFailure::EngineStillLoading {
                        seconds: budget.as_secs(),
                    },
                });
            }
            tokio::time::sleep(ENGINE_POLL_INTERVAL).await;
        }
    }

    /// Pin or unpin a loaded engine. Pinned engines are protected from
    /// automatic (LRU) unloading; manual unload still applies. Runtime
    /// state — it lives and dies with the loaded engine.
    pub(crate) async fn set_local_model_pinned(
        &self,
        id: &str,
        pinned: bool,
    ) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        {
            let mut engines = self.local.engines.lock().expect("engines lock");
            let entry = engines.get_mut(&slug).ok_or_else(|| AppError::LocalModel {
                message: format!(
                    "`{}` is not loaded — only loaded models can be pinned",
                    engine_model_id(LOCAL_BACKEND_ID, &slug)
                ),
            })?;
            entry.pinned = pinned;
        }
        self.bus.emit(Change::LocalModels);
        Ok(())
    }

    /// Unload a model: signal its supervisor, which kills the subprocess.
    pub(crate) async fn unload_local_model(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        match self.local.take_engine(&slug) {
            Some(e) => {
                // Supervisor may already be gone (crash path); either way the
                // map entry is removed, which is the user-visible state.
                let _ = e.shutdown.send(());
                self.bus.emit(Change::LocalModels);
                Ok(())
            }
            None => Err(AppError::LocalModel {
                message: format!(
                    "`{}` is not loaded",
                    engine_model_id(LOCAL_BACKEND_ID, &slug)
                ),
            }),
        }
    }

    /// Signal *every* live engine supervisor to kill its subprocess, and
    /// return how many were signalled. Idempotent: the map is drained, so a
    /// second call returns 0.
    ///
    /// This reads the **engine registry** and nothing else — no filesystem,
    /// no database, no `Result`. That is the whole point of its existing
    /// separately from a loop over [`Self::local_models_state`]: that
    /// snapshot is built from the database's rows and a `stat` of every
    /// model's file, consulting this map only to *decorate* a row it already
    /// has. A running engine whose row was forgotten mid-session is therefore
    /// absent from that snapshot while its subprocess is very much alive —
    /// and a slow disk would spend a shutdown budget on I/O before killing
    /// anything. Neither is acceptable on a quit path.
    ///
    /// Draining alone would not be enough: a load already past its `await`s
    /// but not yet at [`LocalRuntime::reserve_engine`] would resume after
    /// the drain and spawn a subprocess into a process that is about to
    /// `exit()`. So this also sets the one-way shutdown latch — **inside
    /// the same lock the reservation takes**, so there is no instant in
    /// which the registry is empty and loads are still permitted.
    ///
    /// Like [`Self::unload_local_model`], this *signals*; the supervisor
    /// task owns the child and does the `start_kill`. Callers on a quit
    /// path must leave the runtime a moment to run them.
    ///
    /// **It deliberately does not emit `Change::LocalModels`.** Every other
    /// engine transition does, because something is watching; here nothing
    /// is — the process is exiting and no consumer can render the change.
    /// Emitting was actively harmful: the GUI's app-lifetime bus bridge is a
    /// foreground task that gpui keeps driving through its bounded shutdown
    /// block, *after* `App::shutdown` has set `quitting`, so the dispatch
    /// would reach `LocalModelsStore::refresh` → `cx.spawn` → gpui's
    /// "Can't spawn on main thread after on_app_quit" panic. The one caller
    /// is the quit hook (`AppCore::shutdown_engines`); there is no other,
    /// and a new one would want this same silence.
    pub(crate) fn shutdown_all_engines(&self) -> usize {
        let entries: Vec<EngineEntry> = {
            let mut engines = self.local.engines.lock().expect("engines lock");
            self.local.shutting_down.store(true, Ordering::SeqCst);
            engines.drain().map(|(_, entry)| entry).collect()
        };
        let count = entries.len();
        for entry in entries {
            // Supervisor may already be gone (crash path); the map removal
            // is the user-visible state either way.
            let _ = entry.shutdown.send(());
        }
        count
    }

    /// Stop every engine and forget what they had to say, returning what that
    /// came to ([`Retirement`]).
    ///
    /// Called when the `local` backend is disabled. Like
    /// [`Self::unload_local_model`] this *signals*; the supervisor task owns
    /// the child and does the kill. It does not emit — the caller knows what
    /// else changed at the same moment.
    pub(crate) fn retire_local_engines(&self) -> Retirement {
        let (entries, reports) = self.local.take_all_engines();
        let engines = entries.len();
        for entry in entries {
            // The supervisor may already be gone (crash path); the map
            // removal is the user-visible state either way.
            let _ = entry.shutdown.send(());
        }
        Retirement { engines, reports }
    }

    /// Every engine the registry is holding, right now.
    ///
    /// The read-only sibling of [`Self::shutdown_all_engines`], and it exists
    /// for the same reason: `local_models_state` answers "what engines are
    /// running?" from the added models' rows, consulting this map only to
    /// decorate a row it already has, so an engine whose row went away
    /// mid-session is absent from that snapshot while its subprocess is very
    /// much alive and holding gigabytes. A readout of running engines must
    /// start here.
    ///
    /// Synchronous, infallible, and touches no filesystem or database: it is
    /// one mutex acquisition over an in-memory map, which is what makes it
    /// safe to call from a UI callback.
    pub(crate) fn running_engines(&self) -> Vec<RunningEngine> {
        let engines = self.local.engines.lock().expect("engines lock");
        let mut out: Vec<RunningEngine> = engines
            .iter()
            .map(|(slug, entry)| RunningEngine {
                id: engine_model_id(LOCAL_BACKEND_ID, slug),
                backend_id: LOCAL_BACKEND_ID.to_string(),
                slug: slug.clone(),
                port: entry.port,
                context_tokens: entry.context_tokens,
                ready: entry.ready,
                pinned: entry.pinned,
            })
            .collect();
        // A `HashMap` iterates in an arbitrary order that changes between
        // runs; a readout that reshuffles itself between openings would read
        // as churn. Sort by the join key, which is stable and unique.
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
}

// ============================================================================
// Download transfer
// ============================================================================

async fn remove_partial(path: &Path) {
    let _ = tokio::fs::remove_file(path).await;
}

/// Why a transfer ended without its model.
enum Ended {
    /// The reader cancelled it, which is not an error.
    Cancelled,
    Failed(LocalModelFailure),
}

impl From<LocalModelFailure> for Ended {
    fn from(failure: LocalModelFailure) -> Self {
        Self::Failed(failure)
    }
}

fn not_saved(step: SaveStep, e: std::io::Error) -> LocalModelFailure {
    LocalModelFailure::DownloadNotSaved {
        step,
        detail: e.to_string(),
    }
}

/// Fetch `target` into `dir`, hashing as it arrives, and put it in place once
/// it is whole. Nothing it wrote is left where it fails or is cancelled.
/// Returns the SHA-256 of the model's bytes: every part's, in order.
async fn run_download(
    client: &crate::transport::Client,
    target: &ModelDownloadTarget,
    dir: &Path,
    entry: &DownloadEntry,
    bus: &BroadcastSource,
) -> Result<String, Ended> {
    use sha2::Digest;

    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| not_saved(SaveStep::CreateFolder, e))?;
    let mut transfer = Transfer {
        client,
        entry,
        bus,
        cancelled: entry.cancel.subscribe(),
        hasher: sha2::Sha256::new(),
        last_emit: std::time::Instant::now(),
    };
    if target.parts > 1 {
        transfer.split_model(target, dir).await?;
    } else {
        transfer
            .single_file(&target.url, &target.file_name, dir)
            .await?;
    }
    Ok(detect::hex(&transfer.hasher.finalize()))
}

/// One download under way, and the hash of what it has received.
struct Transfer<'a> {
    client: &'a crate::transport::Client,
    entry: &'a DownloadEntry,
    bus: &'a BroadcastSource,
    cancelled: tokio::sync::watch::Receiver<bool>,
    hasher: sha2::Sha256,
    last_emit: std::time::Instant,
}

impl Transfer<'_> {
    /// Wait on the network. Cancellation and the stall timeout race **every**
    /// such wait, from the request itself through each chunk: a press of
    /// Cancel has to reach a transfer that is blocked on a server that stopped
    /// talking, which is exactly when a user reaches for it.
    async fn wait<T>(&mut self, network: impl Future<Output = T>) -> Result<T, Ended> {
        tokio::select! {
            biased;
            _ = self.cancelled.wait_for(|c| *c) => Err(Ended::Cancelled),
            _ = tokio::time::sleep(DOWNLOAD_STALL_TIMEOUT) => {
                Err(Ended::Failed(LocalModelFailure::DownloadStalled {
                    seconds: DOWNLOAD_STALL_TIMEOUT.as_secs(),
                }))
            }
            done = network => Ok(done),
        }
    }

    async fn send(
        &mut self,
        request: crate::transport::RequestBuilder,
    ) -> Result<crate::transport::Response, Ended> {
        self.wait(request.send()).await?.map_err(|e| {
            Ended::Failed(LocalModelFailure::DownloadFailed {
                // Never `{e}`: a request-phase `crate::transport::Error` prints the URL it
                // was fetching, and this one carries the caller's authorization —
                // see [`crate::error::request_error_text`].
                detail: crate::error::request_error_text(e).to_string(),
            })
        })
    }

    /// Stream `url` to `<file_name>.part`, then rename into place.
    async fn single_file(&mut self, url: &str, file_name: &str, dir: &Path) -> Result<(), Ended> {
        let part_path = dir.join(format!("{file_name}.part"));
        let final_path = dir.join(file_name);
        let response = self.send(self.client.get(url)).await?;
        if !response.status().is_success() {
            return Err(Ended::Failed(LocalModelFailure::DownloadRefused {
                status: response.status().as_u16(),
            }));
        }
        if let Some(len) = response.content_length() {
            self.entry.total.store(len, Ordering::Relaxed);
        }
        self.receive(response, &part_path).await?;
        // A file of this name that appeared in the store meanwhile is not this
        // download's to replace.
        if tokio::fs::symlink_metadata(&final_path).await.is_ok() {
            remove_partial(&part_path).await;
            return Err(Ended::Failed(LocalModelFailure::DownloadNameTaken {
                file_name: file_name.to_string(),
            }));
        }
        tokio::fs::rename(&part_path, &final_path)
            .await
            .map_err(|e| not_saved(SaveStep::Finalize, e))?;
        Ok(())
    }

    /// Stream every part into a hidden folder detection does not read, then
    /// give the folder the model's name: one rename, so the store holds the
    /// whole set or none of it.
    async fn split_model(&mut self, target: &ModelDownloadTarget, dir: &Path) -> Result<(), Ended> {
        let partial = dir.join(partial_folder_name(&target.slug));
        remove_partial_folder(&partial)
            .await
            .map_err(|e| not_saved(SaveStep::CreateFolder, e))?;
        let needed = self.measure(target).await?;
        let free = dir.to_path_buf();
        let free = tokio::task::spawn_blocking(move || fs4::available_space(free)).await;
        // A filesystem that will not say how much is free is not a full one.
        if let Ok(Ok(available)) = free
            && needed > available
        {
            return Err(Ended::Failed(LocalModelFailure::DownloadTooLarge {
                needed,
                available,
            }));
        }

        tokio::fs::create_dir(&partial)
            .await
            .map_err(|e| not_saved(SaveStep::CreateFolder, e))?;
        let placed = async {
            self.receive_parts(target, &partial).await?;
            let folder = dir.join(&target.slug);
            // A folder of this name that appeared in the store meanwhile is
            // not this download's to replace.
            if tokio::fs::symlink_metadata(&folder).await.is_ok() {
                return Err(Ended::Failed(LocalModelFailure::DownloadNameTaken {
                    file_name: target.slug.clone(),
                }));
            }
            tokio::fs::rename(&partial, &folder)
                .await
                .map_err(|e| Ended::Failed(not_saved(SaveStep::Finalize, e)))
        }
        .await;
        if placed.is_err() {
            let _ = remove_partial_folder(&partial).await;
        }
        placed
    }

    /// Ask the server for each part's size, so the whole model's is known, and
    /// a part that is not there is reported, before any of it is fetched.
    /// Returns the bytes the parts are known to need; the total shown is set
    /// only when every size is known.
    async fn measure(&mut self, target: &ModelDownloadTarget) -> Result<u64, Ended> {
        let mut known = 0u64;
        let mut all = true;
        for index in 1..=target.parts {
            let (url, file_name) = target.part(index);
            // One byte by `GET`, not `HEAD`: a file host often answers by
            // redirecting to a link signed for `GET` alone. A server that
            // ignores the range names the whole length, and its body is
            // dropped unread.
            let request = self
                .client
                .get(&url)
                .header(http::header::RANGE, "bytes=0-0");
            let response = self.send(request).await?;
            match part_size(response, &file_name)? {
                Some(size) => known = known.saturating_add(size),
                None => all = false,
            }
        }
        if all {
            self.entry.total.store(known, Ordering::Relaxed);
            self.bus.emit(Change::LocalModels);
        }
        Ok(known)
    }

    /// Fetch every part into `folder`, in order, each checked as it completes:
    /// its header must say it is the part its name says.
    async fn receive_parts(
        &mut self,
        target: &ModelDownloadTarget,
        folder: &Path,
    ) -> Result<(), Ended> {
        for index in 1..=target.parts {
            let (url, file_name) = target.part(index);
            let response = self.send(self.client.get(&url)).await?;
            if !response.status().is_success() {
                return Err(Ended::Failed(LocalModelFailure::DownloadPartRefused {
                    file_name,
                    status: response.status().as_u16(),
                }));
            }
            let path = folder.join(&file_name);
            self.receive(response, &path).await?;
            let says = tokio::task::spawn_blocking(move || gguf::read_split(&path)).await;
            if says.ok().flatten() != Some((index.into(), target.parts.into())) {
                return Err(Ended::Failed(LocalModelFailure::DownloadPartWrong {
                    file_name,
                }));
            }
        }
        if *self.cancelled.borrow() {
            return Err(Ended::Cancelled);
        }
        Ok(())
    }

    /// Stream a response's body to a new file at `path`, hashing it as it
    /// arrives. Any failure removes the file.
    async fn receive(
        &mut self,
        response: crate::transport::Response,
        path: &Path,
    ) -> Result<(), Ended> {
        // Written as a new file, never through whatever an entry of that name
        // is: a leftover partial file is removed (a link, not where it leads),
        // and the create refuses anything that appears in between.
        match tokio::fs::remove_file(path).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(Ended::Failed(not_saved(SaveStep::CreateFile, e))),
        }
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .await
            .map_err(|e| not_saved(SaveStep::CreateFile, e))?;
        let received = self.stream(response, &mut file).await;
        drop(file);
        if received.is_err() {
            remove_partial(path).await;
        }
        received
    }

    async fn stream(
        &mut self,
        response: crate::transport::Response,
        file: &mut tokio::fs::File,
    ) -> Result<(), Ended> {
        use futures_util::StreamExt;
        use sha2::Digest;
        use tokio::io::AsyncWriteExt;

        let mut body = response.bytes_stream();
        // The stall timer is fresh for each chunk: the bound is on silence,
        // not on the transfer's length.
        while let Some(chunk) = self.wait(body.next()).await? {
            let bytes = chunk.map_err(|e| LocalModelFailure::DownloadInterrupted {
                detail: crate::error::request_error_text(e).to_string(),
            })?;
            self.hasher.update(&bytes);
            file.write_all(&bytes)
                .await
                .map_err(|e| not_saved(SaveStep::Write, e))?;
            self.entry
                .received
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            if self.last_emit.elapsed() >= PROGRESS_EMIT_INTERVAL {
                self.last_emit = std::time::Instant::now();
                self.bus.emit(Change::LocalModels);
            }
        }
        file.sync_all()
            .await
            .map_err(|e| not_saved(SaveStep::Flush, e))?;
        Ok(())
    }
}

/// The size of a whole part, from the answer to a request for its first byte;
/// `None` where the server does not say.
fn part_size(
    response: crate::transport::Response,
    file_name: &str,
) -> Result<Option<u64>, LocalModelFailure> {
    let status = response.status();
    if !status.is_success() {
        return Err(LocalModelFailure::DownloadPartRefused {
            file_name: file_name.to_string(),
            status: status.as_u16(),
        });
    }
    if status != http::StatusCode::PARTIAL_CONTENT {
        return Ok(response.content_length());
    }
    // `bytes 0-0/12345`, or `*` for a length the server does not know.
    Ok(response
        .headers()
        .get(http::header::CONTENT_RANGE)
        .and_then(|range| range.to_str().ok())
        .and_then(|range| range.rsplit_once('/'))
        .and_then(|(_, size)| size.trim().parse().ok()))
}

/// Where a split model's parts are kept until all of them are there. Hidden,
/// so detection does not read it.
fn partial_folder_name(slug: &str) -> String {
    format!(".{slug}.part")
}

async fn remove_partial_folder(folder: &Path) -> std::io::Result<()> {
    match tokio::fs::remove_dir_all(folder).await {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Remove what split downloads left unfinished in the models directory when
/// the app last stopped. Called before this process can start one, while it
/// alone holds the profile, so every such folder is a leftover. A folder that
/// cannot be removed is left for the next start.
pub(crate) async fn sweep_partial_downloads(dir: &Path) {
    let Ok(mut entries) = tokio::fs::read_dir(dir).await else {
        return;
    };
    while let Ok(Some(entry)) = entries.next_entry().await {
        let name = entry.file_name();
        let partial = name
            .to_str()
            .and_then(|name| name.strip_prefix('.')?.strip_suffix(".part"))
            .is_some_and(|slug| !slug.is_empty());
        if partial && entry.file_type().await.is_ok_and(|kind| kind.is_dir()) {
            let _ = remove_partial_folder(&entry.path()).await;
        }
    }
}

// ============================================================================
// Engine supervision
// ============================================================================

/// Wait until every evicted engine has exited — each `exit` resolving as its
/// supervisor returns — or `budget` has passed, and return how many had not.
async fn await_exits(
    exits: Vec<tokio::sync::oneshot::Receiver<()>>,
    budget: std::time::Duration,
) -> usize {
    let deadline = tokio::time::Instant::now() + budget;
    let mut outstanding = 0;
    for exit in exits {
        if tokio::time::timeout_at(deadline, exit).await.is_err() {
            outstanding += 1;
        }
    }
    outstanding
}

/// Own a `llama-server` child for its whole life: spawn, poll `/health`
/// until ready and check the engine holds `secret` ([`check_engine_key`]),
/// then wait for shutdown or unexpected exit. `key_file` is removed once the
/// load has ended, whichever way. Every state
/// transition updates the engines map and emits [`Change::LocalModels`].
fn load_stopped(message: &str) -> LocalModelFailure {
    LocalModelFailure::EngineLoadStopped {
        message: message.into(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn supervise_engine(
    mut command: tokio::process::Command,
    port: u16,
    key_file: EngineKeyFile,
    secret: EngineSecret,
    http: crate::transport::Client,
    mut shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    exited: tokio::sync::oneshot::Sender<()>,
    ready_tx: tokio::sync::oneshot::Sender<Result<(), LocalModelFailure>>,
    bus: BroadcastSource,
    local: Arc<LocalRuntime>,
    slug: String,
    instance: EngineInstance,
) {
    // Held for this whole function and let go as it returns, on every path:
    // that is what tells a load evicting this engine it is gone.
    let _exited = exited;
    // Every map mutation below names `instance`, never the bare key: this
    // task can resume after its own entry was unloaded and a newer load
    // registered its engine under the same `(backend, slug)`, and a stale
    // supervisor must not mark that replacement ready or delete it while
    // reporting its own child's death. See [`EngineInstance`].
    let fail = |failure: &LocalModelFailure| {
        local.fail_instance(&slug, instance, failure.clone());
    };

    // **Every** emission in this supervisor goes through here, and it is
    // silent once the quit-time shutdown latch is set.
    //
    // Silencing only [`Inner::shutdown_all_engines`] left this second emitter
    // wide open: the drain merely *signals*, and the supervisor's own
    // shutdown arms emit right after killing the child — into the same window
    // that panics. The GUI's bus bridge is an app-lifetime foreground task
    // gpui keeps driving through its bounded shutdown block *after*
    // `App::shutdown` sets `quitting`, so any dispatch there reaches
    // `LocalModelsStore::refresh` → `cx.spawn` → "Can't spawn on main thread
    // after on_app_quit".
    //
    // Gating on the latch rather than on the shutdown *arm* is deliberate:
    // during a quit no path should emit, including a child that happens to
    // exit on its own at that moment. An ordinary unload is not a quit — the
    // latch is unset — so it still emits, which is what the Local settings
    // pane redraws from.
    let emit = || {
        if !local.shutting_down.load(Ordering::SeqCst) {
            bus.emit(Change::LocalModels);
        }
    };

    // Test seam only: widen the window between the reservation and this
    // spawn, the second place a load hands over. Compiled out of production
    // builds.
    #[cfg(feature = "test-support")]
    local.pause_at_load_checkpoint().await;

    // Anything at all may have landed between our reservation and this task's
    // first poll — a quit, an unload, an eviction, the backend
    // disabled — and each of them took our entry out of the
    // registry. The registration is what licenses a subprocess, so it is
    // re-read here, under the lock every one of those paths takes, at the one
    // place a process is actually started. Nothing is mutated on refusal: the
    // entry is already gone, and whatever holds the key now is not ours.
    let spawned = match local.spawn_if_still_registered(&slug, instance, || command.spawn()) {
        Ok(spawned) => spawned,
        Err(message) => {
            let _ = ready_tx.send(Err(load_stopped(message)));
            return;
        }
    };
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            let failure = LocalModelFailure::EngineNotStarted {
                detail: e.to_string(),
            };
            fail(&failure);
            emit();
            let _ = ready_tx.send(Err(failure));
            return;
        }
    };

    // Drain stderr into a bounded tail so a failed load carries the
    // engine's actual complaint instead of a generic timeout.
    let stderr_tail: Arc<StdMutex<std::collections::VecDeque<String>>> =
        Arc::new(StdMutex::new(std::collections::VecDeque::new()));
    if let Some(stderr) = child.stderr.take() {
        let tail = stderr_tail.clone();
        tokio::spawn(async move {
            use tokio::io::AsyncBufReadExt;
            let mut lines = tokio::io::BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut tail = tail.lock().expect("stderr tail lock");
                if tail.len() >= 30 {
                    tail.pop_front();
                }
                tail.push_back(line);
            }
        });
    }
    let tail_text = || {
        let tail = stderr_tail.lock().expect("stderr tail lock");
        let lines: Vec<String> = tail.iter().cloned().collect();
        let start = lines.len().saturating_sub(6);
        lines[start..].join("\n")
    };

    let health_url = format!("http://127.0.0.1:{port}/health");
    let ready_timeout = local.ready_timeout();
    let deadline = tokio::time::Instant::now() + ready_timeout;

    // Phase 1: wait for readiness. The child's exit is observed via
    // `try_wait` between polls so no `&mut child` borrow spans the select.
    enum LoadEnd {
        Ready,
        Shutdown,
        Exited(Option<i32>),
        TimedOut,
        Unguarded(LocalModelFailure),
    }
    let end = loop {
        let slept = tokio::select! {
            _ = &mut shutdown_rx => false,
            _ = tokio::time::sleep(ENGINE_POLL_INTERVAL) => true,
        };
        if !slept {
            break LoadEnd::Shutdown;
        }
        if let Ok(Some(status)) = child.try_wait() {
            break LoadEnd::Exited(status.code());
        }
        if tokio::time::Instant::now() >= deadline {
            break LoadEnd::TimedOut;
        }
        // The probe must race the shutdown signal, not precede it.
        //
        // Awaiting the request outside the `select!` meant the oneshot was
        // simply not polled for its duration — and a *warming* engine is
        // exactly the case where `/health` can hang rather than refuse: the
        // socket is accepted while a multi-gigabyte model loads, and this
        // client has no request timeout. A quit landing in that window sent
        // its signal into a receiver nobody was watching, the drain's brief
        // grace expired, `exit()` followed, and the child outlived the
        // process — the orphan the whole teardown exists to prevent.
        //
        // It must race the readiness deadline for the same reason. A hang
        // *inside* one probe is indistinguishable from a hang between them,
        // and the loop's own deadline check is above this await: an endpoint
        // that accepts the request and never answers would otherwise leave
        // this select waiting on shutdown alone, the documented load budget
        // never enforced, and every caller joining the warming engine stuck
        // for as long as the socket stays open.
        let probe = async {
            match http
                .get(&health_url)
                .off_record(READINESS_POLL)
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => check_engine_key(&http, port, &secret).await,
                _ => Ok(false),
            }
        };
        let ready = tokio::select! {
            _ = &mut shutdown_rx => break LoadEnd::Shutdown,
            _ = tokio::time::sleep_until(deadline) => break LoadEnd::TimedOut,
            ready = probe => ready,
        };
        match ready {
            Ok(true) => break LoadEnd::Ready,
            Ok(false) => {}
            Err(failure) => break LoadEnd::Unguarded(failure),
        }
    };
    // The engine read its key while starting, before it answered anything.
    drop(key_file);

    match end {
        LoadEnd::Ready => {}
        LoadEnd::Shutdown => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            // Map entry was already removed by `unload`.
            emit();
            let _ = ready_tx.send(Err(load_stopped("load cancelled")));
            return;
        }
        LoadEnd::Exited(code) => {
            let failure = LocalModelFailure::EngineExitedLoading {
                status: code,
                output: tail_text(),
            };
            fail(&failure);
            emit();
            let _ = ready_tx.send(Err(failure));
            return;
        }
        LoadEnd::TimedOut => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            let failure = LocalModelFailure::EngineTimedOut {
                seconds: ready_timeout.as_secs(),
                output: tail_text(),
            };
            fail(&failure);
            emit();
            let _ = ready_tx.send(Err(failure));
            return;
        }
        LoadEnd::Unguarded(failure) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            fail(&failure);
            emit();
            let _ = ready_tx.send(Err(failure));
            return;
        }
    }

    // Ready — flip *our* map entry. It may have been removed by a concurrent
    // unload (and the key may already carry a newer load's engine), in which
    // case there is nothing of ours to promote and we shut down instead of
    // serving a ghost — or, worse, advertising someone else's warming child
    // as ready. The decision happens under the lock; the kill after it drops.
    let still_wanted = local.mark_engine_ready(&slug, instance);
    if !still_wanted {
        let _ = child.start_kill();
        let _ = child.wait().await;
        let _ = ready_tx.send(Err(load_stopped("unloaded during startup")));
        return;
    }
    emit();
    let _ = ready_tx.send(Ok(()));

    // Phase 2: serve until shutdown or unexpected exit. The `child.wait()`
    // borrow ends with the select expression, freeing `child` for the kill.
    let exited = tokio::select! {
        _ = &mut shutdown_rx => None,
        exit = child.wait() => Some(exit),
    };
    match exited {
        None => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            emit();
        }
        Some(exit) => {
            let code = exit.ok().and_then(|s| s.code());
            let failure = LocalModelFailure::EngineExited {
                status: code,
                output: tail_text(),
            };
            fail(&failure);
            emit();
        }
    }
}

/// The file an engine reads its API key from (`--api-key-file`), so the key
/// is in neither its arguments nor its environment: created exclusively and
/// owner-only in the profile's data directory (itself owner-only), and
/// removed when dropped. The engine reads it only while it starts.
struct EngineKeyFile {
    path: PathBuf,
}

impl EngineKeyFile {
    fn write(dir: &Path, secret: &EngineSecret) -> std::io::Result<Self> {
        use rand_core::Rng as _;
        use std::io::Write as _;
        let name = format!("engine-{:016x}.key", anonymous_credits::OsRng.next_u64());
        let path = dir.join(name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&path)?;
        let written = Self { path };
        file.write_all(secret.expose().as_bytes())?;
        file.write_all(b"\n")?;
        Ok(written)
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EngineKeyFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Why a spawned engine's readiness probes are not in the Record: they go to
/// a loopback port, several times a second while a model loads.
const READINESS_POLL: &str = "a local engine's readiness poll, on loopback";

/// Whether the engine answering on `port` holds `secret` as its key, asked
/// of `/props`, one of the endpoints the key guards (`/health` is open by
/// design): `Ok(true)` when a request without the key is
/// refused and one with it answers, `Ok(false)` to ask again, and `Err` when
/// the engine serves a request without the key or refuses its own, which no
/// retry changes. An engine that serves anyone who reaches its port is never
/// marked ready.
async fn check_engine_key(
    client: &crate::transport::Client,
    port: u16,
    secret: &EngineSecret,
) -> Result<bool, LocalModelFailure> {
    let url = format!("http://127.0.0.1:{port}/props");
    let Ok(anonymous) = client.get(&url).off_record(READINESS_POLL).send().await else {
        return Ok(false);
    };
    let status = anonymous.status();
    if status != http::StatusCode::UNAUTHORIZED {
        return Err(LocalModelFailure::EngineUnguarded {
            status: status.to_string(),
        });
    }
    let keyed = crate::with_authorization(
        client.get(&url).off_record(READINESS_POLL),
        Some(&secret.bearer()),
    )
    .send()
    .await;
    let Ok(keyed) = keyed else {
        return Ok(false);
    };
    let status = keyed.status();
    if !status.is_success() {
        return Err(LocalModelFailure::EngineRefusedKey {
            status: status.to_string(),
        });
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- The eviction planner -------------------------------------------

    const GIB: u64 = 1 << 30;

    fn room(footprint: u64) -> EngineRoom {
        EngineRoom {
            tokens: SMALLEST_CONTEXT,
            slots: 4,
            footprint,
            saved_bytes: 0,
        }
    }

    fn usage(
        name: &str,
        footprint: u64,
        last_used: i64,
        pinned: bool,
        in_flight: u64,
    ) -> EngineUsage {
        EngineUsage {
            slug: name.to_string(),
            footprint,
            last_used_ms: last_used,
            pinned,
            in_flight,
            warming: false,
        }
    }

    #[test]
    fn plan_no_eviction_when_it_fits() {
        let loaded = vec![usage("a", 4 * GIB, 1, false, 0)];
        assert_eq!(
            plan_evictions(3 * GIB, 16 * GIB, &loaded).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn plan_evicts_lru_first_and_only_as_needed() {
        // Budget 16, loaded 4+5+4=13, need 6 → free 3; evicting the LRU
        // (b, oldest) frees 5 more → 8 ≥ 6. One eviction, the oldest.
        let loaded = vec![
            usage("a", 4 * GIB, 300, false, 0),
            usage("b", 5 * GIB, 100, false, 0),
            usage("c", 4 * GIB, 200, false, 0),
        ];
        let plan = plan_evictions(6 * GIB, 16 * GIB, &loaded).unwrap();
        assert_eq!(plan, vec!["b".to_string()]);

        // Needing more takes the next-oldest too (b then c), never a.
        let plan = plan_evictions(10 * GIB, 16 * GIB, &loaded).unwrap();
        assert_eq!(plan, vec!["b".to_string(), "c".to_string(),]);
    }

    #[test]
    fn plan_never_touches_pinned_or_in_flight_engines() {
        let loaded = vec![
            usage("pinned-old", 6 * GIB, 1, true, 0),
            usage("busy-old", 6 * GIB, 2, false, 3),
            usage("idle", 3 * GIB, 900, false, 0),
        ];
        // Fits after evicting only the idle one — the older pinned/busy
        // engines are skipped despite being better LRU candidates.
        let plan = plan_evictions(4 * GIB, 16 * GIB, &loaded).unwrap();
        assert_eq!(plan, vec!["idle".to_string()]);

        // Can't fit even after the idle eviction: refuse, naming the hold.
        let err = plan_evictions(8 * GIB, 16 * GIB, &loaded).unwrap_err();
        assert!(err.to_string().contains("pinned or in-use"), "got {err}");
    }

    #[test]
    fn plan_refuses_models_larger_than_the_budget() {
        let err = plan_evictions(20 * GIB, 16 * GIB, &[]).unwrap_err();
        assert!(err.to_string().contains("memory budget"), "got {err}");
    }

    #[test]
    fn plan_never_evicts_a_warming_engine() {
        // A warming entry is another load's reservation: its memory is
        // committed but there is no engine to gracefully unload yet.
        let mut warming = usage("warming", 6 * GIB, 1, false, 0);
        warming.warming = true;
        let err = plan_evictions(6 * GIB, 10 * GIB, &[warming]).unwrap_err();
        assert!(err.to_string().contains("held"), "got {err}");
    }

    #[test]
    fn reserve_engine_is_atomic_across_models() {
        // Two loads that would each fit alone must not both fit: the first
        // reservation is visible to (and protected from) the second plan,
        // because planning and reserving share one critical section.
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);

        let key_a = "a".to_string();
        let (tx_a, _rx_a) = tokio::sync::oneshot::channel();
        let (_instance, victims) = runtime
            .reserve_engine(
                &key_a,
                4001,
                room(6 * GIB),
                tx_a,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("the first load fits with no evictions");
        assert!(victims.evicted.is_empty());

        let key_b = "b".to_string();
        let (tx_b, _rx_b) = tokio::sync::oneshot::channel();
        let err = runtime
            .reserve_engine(
                &key_b,
                4002,
                room(6 * GIB),
                tx_b,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap_err();
        assert!(err.to_string().contains("held"), "got {err}");
        assert!(
            !runtime.engine_present(&key_b),
            "a refused reservation must leave nothing behind"
        );

        // Re-reserving an existing key joins rather than double-books.
        let (tx_a2, _rx_a2) = tokio::sync::oneshot::channel();
        assert!(
            runtime
                .reserve_engine(
                    &key_a,
                    4003,
                    room(6 * GIB),
                    tx_a2,
                    runtime.engine_epoch(),
                    UNNAMED_TEST_WEIGHTS
                )
                .unwrap()
                .is_none()
        );
    }

    /// **An eviction takes its victim out of the registry in the reservation
    /// that planned it.** The plan chose the victim because nothing was
    /// leasing it at that instant; registered a moment longer, a turn could
    /// lease it and have its engine killed under it mid-request, and a second
    /// load's plan would count its memory as still held.
    #[test]
    fn an_evicted_engine_cannot_be_leased_once_the_reservation_is_made() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        runtime.insert_engine_for_test("old", 4100, 6 * GIB, false, 1, true, UNNAMED_TEST_WEIGHTS);
        assert!(runtime.lease_engine("old").is_some());
        // The lease above ended; the engine is idle again, so it can be
        // evicted.

        let key = "new".to_string();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let (_instance, reserved) = runtime
            .reserve_engine(
                &key,
                4101,
                room(6 * GIB),
                tx,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("fits once the old engine goes");
        let evicted: Vec<&String> = reserved.evicted.iter().map(|(key, _)| key).collect();
        assert_eq!(evicted, [&"old".to_string()]);
        assert!(
            runtime.lease_engine("old").is_none(),
            "a victim is out of the registry the moment it is chosen"
        );
        assert!(!runtime.engine_present("old"));
    }

    /// **A load starts its engine only once the engines it evicted are
    /// gone.** Signalled is not stopped: a victim holds its memory until its
    /// process is reaped, so the wait is on the supervisor finishing — and is
    /// bounded, for a process that will not die.
    #[tokio::test]
    async fn a_load_waits_for_the_engines_it_evicted_to_exit() {
        let (supervisor, exit) = tokio::sync::oneshot::channel::<()>();
        let waiting = tokio::spawn(await_exits(vec![exit], std::time::Duration::from_secs(30)));
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!waiting.is_finished(), "a running victim is waited for");
        drop(supervisor);
        assert_eq!(
            waiting.await.expect("joins"),
            0,
            "and released once it has exited"
        );

        let (_stuck, exit) = tokio::sync::oneshot::channel::<()>();
        assert_eq!(
            await_exits(vec![exit], std::time::Duration::from_millis(20)).await,
            1,
            "one that never exits is waited for only as long as the budget"
        );
    }

    /// **Two engines never share a port.** A load's port is picked before
    /// its reservation and bound by its child only once that child is up, so
    /// a second load can be handed the same one; the reservation, which sees
    /// every registered engine's port, picks again.
    #[test]
    fn a_port_another_engine_holds_is_picked_again() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        runtime.insert_engine_for_test("first", 4300, GIB, false, 1, false, UNNAMED_TEST_WEIGHTS);
        let key = "second".to_string();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let (_instance, reserved) = runtime
            .reserve_engine(
                &key,
                4300,
                room(GIB),
                tx,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("reserved");
        assert_ne!(reserved.port, 4300, "the held port is not handed out twice");
        let registered = runtime.engines.lock().expect("engines lock")[&key].port;
        assert_eq!(
            registered, reserved.port,
            "the entry names the port the load starts on"
        );
    }

    #[test]
    fn the_shutdown_latch_refuses_a_reservation_that_arrives_after_the_drain() {
        // A load that was already awaiting (backend lookup, port pick,
        // `fs::metadata`) when the quit landed resumes *after* the drain saw
        // an empty registry. Without the latch it would reserve and spawn a
        // subprocess into a process about to `exit()`. The latch is checked
        // inside the reservation's own critical section, under the same lock
        // the drain takes, so there is no window between the two.
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        runtime.shutting_down.store(true, Ordering::SeqCst);

        let key = "late".to_string();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let err = runtime
            .reserve_engine(
                &key,
                4004,
                room(GIB),
                tx,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap_err();
        assert!(err.to_string().contains("shutting down"), "got {err}");
        assert!(
            !runtime.engine_present(&key),
            "a refused reservation leaves nothing to spawn against"
        );
    }

    /// **A registration is the licence to run a subprocess**, and it is
    /// checked once, where the process is actually started.
    ///
    /// The reservation and the spawn are separated by a `tokio::spawn` and an
    /// unbounded scheduling delay, and everything that can end an engine's
    /// life in that gap — the quit drain, an unload, an eviction, the backend
    /// disabled — does so by taking the entry out of
    /// this map under this lock. So one question asked here answers all of
    /// them, including whichever path is added next.
    #[test]
    fn only_a_live_registration_may_start_a_process() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        let key = "tiny".to_string();

        let reserve = |port| {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let (instance, _) = runtime
                .reserve_engine(
                    &key,
                    port,
                    room(GIB),
                    tx,
                    runtime.engine_epoch(),
                    UNNAMED_TEST_WEIGHTS,
                )
                .unwrap()
                .expect("reserved");
            (instance, rx)
        };

        // The ordinary case: the load still holds its entry.
        let (instance, _rx) = reserve(7001);
        assert_eq!(
            runtime.spawn_if_still_registered(&key, instance, || "spawned"),
            Ok("spawned"),
            "an ordinary load starts its engine"
        );

        // Retired between reserving and spawning — the backend was disabled
        // while this supervisor was queued.
        runtime.take_all_engines();
        assert_eq!(
            runtime.spawn_if_still_registered(&key, instance, || "spawned"),
            Err("the load was cancelled before the engine started"),
            "a retired configuration may not start a process"
        );

        // Unloaded and immediately reloaded: the key is occupied again, but
        // not by us. The replacement's child is its own to start.
        let (replacement, _rx2) = reserve(7002);
        assert_eq!(
            runtime.spawn_if_still_registered(&key, instance, || "spawned"),
            Err("the load was cancelled before the engine started"),
            "a stale supervisor may not start a child against a live entry"
        );
        assert_eq!(
            runtime.spawn_if_still_registered(&key, replacement, || "spawned"),
            Ok("spawned")
        );

        // And the quit drain needs no separate check: it empties the map (and
        // `reserve_engine` refuses to refill it), so a present entry is itself
        // proof that no drain has run since the reservation was made.
        let entries: Vec<EngineEntry> = {
            let mut engines = runtime.engines.lock().expect("engines lock");
            runtime.shutting_down.store(true, Ordering::SeqCst);
            engines.drain().map(|(_, e)| e).collect()
        };
        assert_eq!(entries.len(), 1);
        assert_eq!(
            runtime.spawn_if_still_registered(&key, replacement, || "spawned"),
            Err("Eidola is shutting down"),
            "once the drain has run, nothing may start a child"
        );
    }

    /// An engine entry belongs to one **instance**, and a supervisor whose
    /// instance is gone may not touch what took its place.
    ///
    /// Unload-then-reload puts a second engine under the same
    /// `(backend, slug)` while the first supervisor is still alive: its
    /// health probe may already have succeeded, or its child may have exited,
    /// at the same moment the shutdown signal arrived — and `select!` is free
    /// to take either arm. A mutation addressed by key alone would then mark a
    /// replacement that is still loading as ready (routing turns at a port
    /// nothing serves yet) or, on the failure paths, delete the replacement
    /// outright, leaving its subprocess running with no entry through which
    /// anyone could ever unload it.
    #[test]
    fn a_stale_supervisor_cannot_touch_the_engine_that_replaced_it() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        let key = "tiny".to_string();

        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        let (first, _) = runtime
            .reserve_engine(
                &key,
                5001,
                room(GIB),
                tx1,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("reserved");
        // The user unloads (by key — that verb means "whatever is loaded
        // here") and immediately loads again: a second instance, same key.
        assert!(runtime.take_engine(&key).is_some());
        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        let (second, _) = runtime
            .reserve_engine(
                &key,
                5002,
                room(GIB),
                tx2,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("reserved again");
        assert_ne!(first, second, "instances are never reused");

        // The first supervisor's health probe finally answers.
        assert!(
            !runtime.mark_engine_ready(&key, first),
            "a stale instance may not promote anything"
        );
        assert!(
            runtime.ready_engine(&key).is_none(),
            "the replacement is still warming and must not be advertised"
        );

        // ...and then its child's death is reported.
        runtime.fail_instance(
            &key,
            first,
            LocalModelFailure::EngineExited {
                status: Some(1),
                output: String::new(),
            },
        );
        assert!(
            runtime.engine_present(&key),
            "a stale instance may not delete the engine that replaced it"
        );
        assert!(
            !runtime
                .failures
                .lock()
                .expect("failures lock")
                .contains_key(&key),
            "nor file its complaint against the engine that replaced it"
        );
        assert!(
            runtime
                .failures
                .lock()
                .expect("failures lock")
                .get(&key)
                .is_none(),
            "nor pin its own failure on the live engine's row"
        );

        // The live instance still owns its entry, and its own mutations land.
        assert!(runtime.mark_engine_ready(&key, second));
        assert_eq!(
            runtime.ready_engine(&key),
            Some(("http://127.0.0.1:5002".to_string(), SMALLEST_CONTEXT))
        );
        runtime.fail_instance(
            &key,
            second,
            LocalModelFailure::EngineExited {
                status: Some(1),
                output: String::new(),
            },
        );
        assert!(!runtime.engine_present(&key));
        assert!(
            runtime
                .failures
                .lock()
                .expect("failures lock")
                .contains_key(&key),
            "the owning instance's failure is the one that gets reported"
        );
    }

    /// Retiring a backend's engines also invalidates the reservations of
    /// loads that read its configuration but have not registered yet.
    ///
    /// The sweep alone can only take what is already in the map; a load that
    /// is mid-flight has written nothing to it, so without the epoch it walks
    /// in afterwards and registers an engine spawned from the configuration
    /// that was just retired.
    #[test]
    fn a_retirement_invalidates_a_reservation_made_under_the_old_configuration() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        let key = "tiny".to_string();

        // A load reads its configuration...
        let epoch = runtime.engine_epoch();
        // ...the backend is disabled while it is still resolving files and
        // ports...
        assert!(runtime.take_all_engines().0.is_empty());
        // ...and its reservation is refused when it finally arrives.
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let err = runtime
            .reserve_engine(&key, 6001, room(GIB), tx, epoch, UNNAMED_TEST_WEIGHTS)
            .unwrap_err();
        assert!(err.to_string().contains("changed while"), "got {err}");
        assert!(
            !runtime.engine_present(&key),
            "a refused reservation leaves nothing to spawn against"
        );

        // A load that reads its configuration *after* the retirement is
        // ordinary work and proceeds.
        let (tx, _rx) = tokio::sync::oneshot::channel();
        assert!(
            runtime
                .reserve_engine(
                    &key,
                    6002,
                    room(GIB),
                    tx,
                    runtime.engine_epoch(),
                    UNNAMED_TEST_WEIGHTS
                )
                .unwrap()
                .is_some()
        );
    }

    /// A retired instance files nothing — not even when the key it held is
    /// empty.
    ///
    /// This is the arm the ownership rule was missing. An unload (or an
    /// eviction, or a backend retirement) takes the entry and signals the
    /// supervisor, but the supervisor's `select!` may see its child's exit
    /// first and report it. Filing then puts "exited unexpectedly" on a model
    /// the user has just deliberately unloaded, whose row now says nothing
    /// worse than *available* — and leaves that error keyed under
    /// `(backend, slug)` for the next thing to occupy it.
    ///
    /// The silence costs nothing: the caller waiting on the load is told over
    /// its own channel, and a caller that joined it reads "the engine load was
    /// cancelled", which is what happened.
    #[test]
    fn a_retired_instance_files_no_failure() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        let key = "tiny".to_string();

        let (tx, _rx) = tokio::sync::oneshot::channel();
        let (instance, _) = runtime
            .reserve_engine(
                &key,
                9001,
                room(GIB),
                tx,
                runtime.engine_epoch(),
                UNNAMED_TEST_WEIGHTS,
            )
            .unwrap()
            .expect("reserved");
        // The user unloads: the entry goes, and nothing takes its place.
        assert!(runtime.take_engine(&key).is_some());

        runtime.fail_instance(
            &key,
            instance,
            LocalModelFailure::EngineExited {
                status: Some(1),
                output: String::new(),
            },
        );
        assert!(
            !runtime
                .failures
                .lock()
                .expect("failures lock")
                .contains_key(&key),
            "an instance that no longer holds its key has no row to explain"
        );
        assert!(!runtime.engine_present(&key), "and nothing was resurrected");
    }

    /// Retiring a backend retires what its engines had to say — and nothing
    /// else. A download's report belongs to the file, not to the engine, and
    /// carries the URL a retry needs.
    #[test]
    fn retiring_a_backend_forgets_its_engine_reports_but_not_its_downloads() {
        let runtime = LocalRuntime::default();
        let engine_failed = "engine".to_string();
        let download_failed = "download".to_string();
        {
            let mut failures = runtime.failures.lock().expect("failures lock");
            failures.insert(
                engine_failed.clone(),
                EngineFailure::load(LocalModelFailure::EngineExited {
                    status: Some(1),
                    output: String::new(),
                }),
            );
            failures.insert(
                download_failed.clone(),
                EngineFailure {
                    failure: LocalModelFailure::DownloadRefused { status: 500 },
                    source_url: Some("https://example.com/x.gguf".into()),
                },
            );
        }

        let (entries, reports) = runtime.take_all_engines();
        assert!(entries.is_empty(), "no engine was running");
        assert_eq!(
            reports, 1,
            "the retirement reports what it forgot — the only thing that \
             happened here, and what tells its caller to invalidate"
        );

        let failures = runtime.failures.lock().expect("failures lock");
        assert!(
            !failures.contains_key(&engine_failed),
            "the engine's report goes"
        );
        assert!(
            failures.contains_key(&download_failed),
            "a failed download keeps its report — and the URL a retry needs"
        );
    }

    /// Every engine goes when the backend is disabled, and what they were
    /// leased under with them, a warming one included. See
    /// `Inner::retire_local_engines`.
    #[test]
    fn a_retirement_takes_every_engine_and_its_authorization() {
        let runtime = LocalRuntime::default();
        runtime.register_for_test("tiny", 5101, UNNAMED_TEST_WEIGHTS);
        runtime.register_warming_for_test("other", 5102);
        let epoch = runtime.engine_epoch();
        assert!(runtime.lease_authorized_engine("tiny", epoch).is_some());

        let (taken, _reports) = runtime.take_all_engines();
        assert_eq!(taken.len(), 2);
        assert!(!runtime.engine_present("tiny"));
        assert!(!runtime.engine_present("other"));
        assert!(runtime.take_all_engines().0.is_empty(), "idempotent");

        // Loaded again since: an engine is there, but not for whoever was
        // authorized before the disable.
        runtime.register_for_test("tiny", 5103, UNNAMED_TEST_WEIGHTS);
        assert!(runtime.lease_authorized_engine("tiny", epoch).is_none());
        assert!(runtime.leasable_engines(epoch).is_empty());
        assert!(runtime.engine_joinable("tiny", epoch).is_err());
        let now = runtime.engine_epoch();
        assert_eq!(runtime.leasable_engines(now).len(), 1);
        assert!(runtime.lease_authorized_engine("tiny", now).is_some());
    }

    // -- Mach-O architecture gate --------------------------------------

    #[test]
    fn macho_cpu_types_reads_thin_and_fat_headers() {
        const CPU_TYPE_X86_64: u32 = 0x0100_0007;
        // Thin arm64 (little-endian on disk, as produced on macOS).
        let mut thin = 0xfeed_facf_u32.to_le_bytes().to_vec();
        thin.extend(CPU_TYPE_ARM64.to_le_bytes());
        assert_eq!(macho_cpu_types(&thin), Some(vec![CPU_TYPE_ARM64]));

        // Fat with both slices (big-endian header, 20-byte entries).
        let mut fat = 0xcafe_babe_u32.to_be_bytes().to_vec();
        fat.extend(2_u32.to_be_bytes());
        for cpu in [CPU_TYPE_X86_64, CPU_TYPE_ARM64] {
            fat.extend(cpu.to_be_bytes());
            fat.extend([0u8; 16]); // cpusubtype, offset, size, align
        }
        assert_eq!(
            macho_cpu_types(&fat),
            Some(vec![CPU_TYPE_X86_64, CPU_TYPE_ARM64])
        );

        // Not Mach-O: an ELF header, or a Java class file (which shares
        // FAT_MAGIC but has an implausible entry count).
        assert_eq!(macho_cpu_types(b"\x7fELF\x02\x01\x01\x00"), None);
        let mut class = 0xcafe_babe_u32.to_be_bytes().to_vec();
        class.extend(65_u32.to_be_bytes()); // minor+major version words
        assert_eq!(macho_cpu_types(&class), None);
        assert_eq!(macho_cpu_types(b""), None);
    }

    #[test]
    fn macho_compatibility_rejects_only_arm64_only_on_intel() {
        const CPU_TYPE_X86_64: u32 = 0x0100_0007;
        // The shipped sidecar case: arm64-only binary on an Intel Mac.
        assert!(!macho_machine_compatible(Some(&[CPU_TYPE_ARM64]), false));
        // Same binary on Apple Silicon is fine.
        assert!(macho_machine_compatible(Some(&[CPU_TYPE_ARM64]), true));
        // A universal or x86_64 binary passes everywhere.
        assert!(macho_machine_compatible(
            Some(&[CPU_TYPE_X86_64, CPU_TYPE_ARM64]),
            false
        ));
        assert!(macho_machine_compatible(Some(&[CPU_TYPE_X86_64]), false));
        // Unknown formats pass — the spawn surfaces real errors.
        assert!(macho_machine_compatible(None, false));
        assert!(macho_machine_compatible(Some(&[]), false));
    }

    // -- Engine resolution --------------------------------------------

    #[test]
    fn local_engine_override_is_a_pin() {
        // Override present + exists → used; present + missing → None (no
        // fall-through to env/exe; the escape hatch is honest).
        let exe = PathBuf::from("/app/Contents/MacOS/Eidola");
        assert_eq!(
            resolve_local_engine_path(
                Some("/opt/llama-server"),
                Some("/env/llama-server"),
                Some(&exe),
                &|p| p == Path::new("/opt/llama-server")
            ),
            Some(PathBuf::from("/opt/llama-server"))
        );
        assert_eq!(
            resolve_local_engine_path(
                Some("/nope"),
                Some("/env/llama-server"),
                Some(&exe),
                &|_| { false }
            ),
            None
        );
    }

    #[test]
    fn local_engine_env_then_exe_relative() {
        let exe = PathBuf::from("/app/Contents/MacOS/Eidola");
        // Env used when it exists.
        assert_eq!(
            resolve_local_engine_path(None, Some("/env/llama-server"), Some(&exe), &|p| p
                == Path::new("/env/llama-server")),
            Some(PathBuf::from("/env/llama-server"))
        );
        // Env missing → the macOS .app sidecar, a sibling of the main binary
        // inside Contents/MacOS.
        let sidecar = PathBuf::from("/app/Contents/MacOS/llama-server");
        assert_eq!(
            resolve_local_engine_path(None, Some("/env/missing"), Some(&exe), &|p| p == sidecar),
            Some(sidecar)
        );
        // CLI/dev layout: a sibling next to the exe — the same rule.
        let cli_exe = PathBuf::from("/nix/store/x/bin/eidola");
        let sibling = PathBuf::from("/nix/store/x/bin/llama-server");
        assert_eq!(
            resolve_local_engine_path(None, None, Some(&cli_exe), &|p| p == sibling),
            Some(sibling)
        );
    }

    #[test]
    fn the_bundled_engine_rule_is_a_sibling_and_nothing_else() {
        // The bundle's sidecar lives in Contents/MacOS, where Apple expects a
        // bundle's executables — which is also what makes the resolver one
        // rule on every platform. The Contents/Resources/bin location must be
        // absent, not merely deprioritized — a stale candidate would keep a
        // half-migrated bundle silently working and let the two layouts drift.
        let exe = PathBuf::from("/app/Contents/MacOS/Eidola");
        assert_eq!(
            bundled_engine_candidates(&exe),
            vec![PathBuf::from("/app/Contents/MacOS/llama-server")],
            "the bundle case is covered by the sibling rule alone"
        );
        assert!(
            !bundled_engine_candidates(&exe)
                .iter()
                .any(|c| c.starts_with("/app/Contents/Resources")),
            "no candidate may live under Contents/Resources"
        );
        // And a `.app`-shaped path gets no more candidates than any other.
        assert_eq!(
            bundled_engine_candidates(&exe).len(),
            bundled_engine_candidates(Path::new("/nix/store/x/bin/eidola")).len(),
            "macOS must not carry an extra bundle-layout candidate"
        );
    }

    #[test]
    fn local_engine_never_scans_path() {
        // A llama-server on $PATH must NOT satisfy the bundled `local`
        // engine — only override/env/exe-relative do. With nothing set and
        // no exe-relative match, resolution is None even though the probe
        // would happily report a $PATH binary present.
        let exe = PathBuf::from("/app/Contents/MacOS/Eidola");
        assert_eq!(
            resolve_local_engine_path(None, None, Some(&exe), &|p| p
                == Path::new("/usr/local/bin/llama-server")),
            None
        );
    }

    #[test]
    fn a_local_model_verb_names_a_slug_at_the_local_backend() {
        assert_eq!(engine_model_id("local", "tiny"), "tiny@local");
        assert_eq!(local_slug("tiny@local").unwrap(), "tiny");
        assert_eq!(local_slug("llama3:latest@local").unwrap(), "llama3:latest");
        // A bare slug is the shorthand for the management verbs
        // (`eidola model load tiny`).
        assert_eq!(local_slug("tiny").unwrap(), "tiny");
        assert!(matches!(
            local_slug("tiny@acme"),
            Err(AppError::LocalEngine {
                failure: LocalModelFailure::EngineLoadRefused {
                    refusal: LoadRefusal::WrongBackend { backend },
                    ..
                }
            }) if backend == "acme"
        ));
    }

    // -- The engine's key -------------------------------------------------

    /// **Every start of an engine has a key of its own, and a lease hands a
    /// turn the key of the engine it leased.** The key is minted with the
    /// reservation, so an engine stopped and started again is started with a
    /// new one; the old one opens nothing that is still running.
    #[test]
    fn each_reservation_mints_the_key_its_lease_carries() {
        let runtime = LocalRuntime::default();
        runtime.set_memory_budget_for_test(10 * GIB);
        let key = "a".to_string();
        let mut minted = Vec::new();
        for port in [4101, 4102] {
            let (tx, _rx) = tokio::sync::oneshot::channel();
            let (instance, reserved) = runtime
                .reserve_engine(
                    &key,
                    port,
                    room(GIB),
                    tx,
                    runtime.engine_epoch(),
                    UNNAMED_TEST_WEIGHTS,
                )
                .unwrap()
                .expect("reserved");
            assert!(runtime.mark_engine_ready(&key, instance));
            let leased = runtime.lease_engine("a").expect("ready");
            assert_eq!(leased.secret.expose(), reserved.secret.expose());
            assert_eq!(leased.secret.expose().len(), 64);
            assert_eq!(
                leased.secret.bearer(),
                format!("Bearer {}", reserved.secret.expose())
            );
            minted.push(reserved.secret.expose().to_string());
            drop(leased);
            assert!(runtime.take_engine(&key).is_some());
        }
        assert_ne!(minted[0], minted[1], "a restart rotates the key");
        assert!(
            !format!("{:?}", EngineSecret::generate()).contains(&minted[0][..8]),
            "Debug never prints a key"
        );
    }

    /// The key file holds the key on one line, is its owner's alone, and is
    /// gone once dropped.
    #[test]
    fn the_key_file_is_owner_only_and_removed_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let secret = EngineSecret::generate();
        let file = EngineKeyFile::write(dir.path(), &secret).unwrap();
        let path = file.path().to_path_buf();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!("{}\n", secret.expose())
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(file);
        assert!(!path.exists());
    }

    /// A loopback stand-in for an engine's `/props`: answers `401` to a
    /// request without `Authorization: Bearer <accepts>` when it guards, and
    /// `200` otherwise.
    async fn props_server(guards: bool, accepts: String) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let accepts = accepts.clone();
                tokio::spawn(async move {
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match socket.read(&mut byte).await {
                            Ok(1) => head.push(byte[0]),
                            _ => return,
                        }
                    }
                    let head = String::from_utf8_lossy(&head).to_ascii_lowercase();
                    let keyed = head.contains(&format!("authorization: bearer {accepts}\r\n"));
                    let status = if guards && !keyed {
                        "401 Unauthorized"
                    } else {
                        "200 OK"
                    };
                    let _ = socket
                        .write_all(
                            format!(
                                "HTTP/1.1 {status}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                            )
                            .as_bytes(),
                        )
                        .await;
                });
            }
        });
        port
    }

    /// **An engine that serves a request without its key is never ready**,
    /// nor one that refuses its own key; one that refuses the first and
    /// serves the second is.
    #[tokio::test]
    async fn the_key_check_passes_only_an_engine_that_holds_its_key() {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let client = crate::transport::plain_client(
            &crate::transport::Transport::default(),
            crate::transport::Purpose::Completion,
        )
        .unwrap();
        let secret = EngineSecret::generate();

        let guarded = props_server(true, secret.expose().to_string()).await;
        assert_eq!(check_engine_key(&client, guarded, &secret).await, Ok(true));

        let open = props_server(false, secret.expose().to_string()).await;
        let err = check_engine_key(&client, open, &secret).await.unwrap_err();
        assert!(err.to_string().contains("without its API key"), "{err}");

        let other = props_server(true, EngineSecret::generate().expose().to_string()).await;
        let err = check_engine_key(&client, other, &secret).await.unwrap_err();
        assert!(err.to_string().contains("refused the API key"), "{err}");
    }
}
