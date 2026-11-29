# eidola-tor — Agent Development Guide

Tor as a transport for Eidola's client→gateway requests. TLS and per-handshake enclave attestation stay in Eidola's own code (`tinfoil_verifier::pipe`), over whatever byte stream a `Dialer` opens; this crate supplies the Tor `Dialer`, built on an Arti client whose directory cache is kept in Turso. App-core uses it for every backend (and the updater) whose transport resolves to `tor`, constructing one `Tor` per core at the first request that needs it, a dialer per client of the Eidola backend and one per external backend (`crates/eidola-app-core/AGENTS.md` → Tor transport). Native only (macOS and Linux): on wasm32 it compiles to an empty crate. License: MIT OR Apache-2.0 (the repository default). Workspace context: root `AGENTS.md`.

## API

```rust
impl Tor {                                                     // Clone; every clone is one client
    pub fn new(state_dir: &Path, cache_dir: &Path) -> Result<Tor, TorError>;
    pub fn status(&self) -> tokio::sync::watch::Receiver<TorStatus>;
    pub async fn bootstrap(&self) -> Result<(), DialError>;
    pub fn dialer(&self) -> TorDialer;                         // a new isolation group
    pub fn set_dormant(&self, dormant: bool);
}
impl TorDialer {                                               // impl tinfoil_verifier::pipe::Dialer
    pub fn with_bootstrap_timeout(self, timeout: Duration) -> Self;   // default DEFAULT_BOOTSTRAP_TIMEOUT, 120 s
    pub async fn connect(&self, host: &str, port: u16) -> Result<arti_client::DataStream, DialError>;
}
pub enum TorStatus { NotStarted, Bootstrapping { percent }, Ready, Blocked { reason, percent, message }, Failed { message }, UpdateRequired }
pub enum BlockReason { Offline, Filtered, CantReachTor, ClockSkewed, CantBootstrap, CacheInUse, Other }
pub enum TorError { NoRuntime, IncompatibleCryptoProvider, Permissions, Config, Setup }
pub enum DialError { UpdateRequired, NotBootstrapped, BootstrapTimedOut, TimedOut, Refused, HostNotFound, InvalidTarget, Network }
```

- **`Tor::new`** must run inside a tokio runtime (Arti spawns on it) and touches no network. It installs `rustls-rustcrypto` as the process-default rustls provider when there is none, and refuses (`IncompatibleCryptoProvider`) when the installed one offers different cipher suites, key-exchange groups or signature schemes: providers have no identity, so that fingerprint is the check, and Arti's rustls runtime would otherwise run on whatever is installed. The client is built with `BootstrapBehavior::OnDemand`, `UnsupportedSoftwareAction::DisableClient` and the Turso store opener.
- **Directories.** The caller supplies both, as two directories inside the profile. Arti creates them owner-only and keeps its permission checks: neither they nor any directory above them may be writable by another user, or construction fails with `TorError::Permissions`. The checks are never turned off in code; Arti's own `ARTI_FS_DISABLE_PERMISSION_CHECKS` environment variable is honoured, as Arti documents it. The state directory holds Arti's guards and circuit-timeout estimates (`tor-persist`, with its own lock); the cache directory holds the directory store (below).
- **Lazy bootstrap.** Nothing connects until `bootstrap()` or a dial. `bootstrap()` returns once the directory is usable, which from a warm cache is before any connection exists: the status reads `Bootstrapping` until the first circuit, then `Ready`. It is unbounded; a dial bounds it with the dialer's bootstrap timeout, and dropping the wait does not stop the bootstrap.
- **Status** is recomputed whenever Arti's bootstrap events or the store's contention change, by a task that ends with the client. Precedence: `UpdateRequired` (Arti's `UnsupportedSoftware` blockage, or a bootstrap that failed with `SoftwareDeprecated`), `NotStarted`, `Ready` (Arti's `ready_for_traffic`), `Failed` (the last bootstrap's error, cleared by the next attempt), `Blocked { CacheInUse }`, Arti's other blockages, `Bootstrapping`. Messages are Arti's English; the presentation layer localizes by variant.
- **Dormancy.** `set_dormant(true)` is Arti's soft dormancy (background tasks suspended); any use wakes the client by itself. A client disabled as unsupported stays asleep.
- **Unsupported software.** Arti's fork puts the client in a terminal state instead of exiting the process: every dial fails with `DialError::UpdateRequired` and the status is `UpdateRequired` until the client is dropped. Only an update helps.

## The dialer

- **One `TorDialer` is one isolation group.** Each carries its own `IsolationToken` (`Tor::dialer` makes a new one), so its streams may share circuits with each other and never with another dialer's. `TorDialer` is deliberately not `Clone`: share one by reference or `Arc` when streams should be linkable, make another when they must not be.
- **Names resolve at the exit.** `dial(host, port)` hands `(host, port)` to Arti, which sends the name in the BEGIN cell; nothing resolves locally. A bracketed IPv6 literal is unbracketed first, and an IP literal goes to the exit as it is (Arti refuses local and private addresses).
- **No fallback.** A dial Tor cannot complete fails; nothing retries directly or over another transport.
- **Errors.** A dial's `io::Error` has an `io::ErrorKind` from `DialError::io_kind` (`Unsupported`, `NotConnected`, `TimedOut`, `ConnectionRefused`, `NotFound`, `InvalidInput`, `Other`) and the `DialError` as its source (`err.get_ref().and_then(|e| e.downcast_ref::<DialError>())`), classified from Arti's `ErrorKind` (`dialer::class_of`). `tinfoil_verifier::pipe` keeps a dial's `io::Error` as the source of its `Error::Dial`, so the `DialError` reaches the caller through TLS and attestation; app-core reads it there and reports it as `AppError::Tor`.
- **Flushing.** The stream is Arti's `DataStream`, which holds written bytes until it is flushed or a cell fills. TLS flushes after each record it writes, so a caller above TLS does nothing special.

## The directory store

`store.rs` implements the fork's `tor_dirmgr::storage::Store` (feature `custom-dir-store`) with the semantics of Arti's `SqliteStore`; `TursoStoreOpener` is installed with `TorClientBuilder::dirmgr_store_opener`. Its files, in the cache directory: `dir-store.lock` and `dir-store.db` (with Turso's companion files).

- **Same Turso as app-core** (the same git dependency and features), so the lockfile carries one.
- **Synchronous bridge** (`block.rs`). Arti calls the store synchronously, under a `std::sync::Mutex`, from async code on a tokio worker; Turso's API is async. `block::run` polls the Turso future on the calling thread, parking between polls with a thread-unparking waker and a 20 ms bounded park as a backstop. That is sound because a file-backed Turso future drives itself when polled: each poll steps the statement and runs its pending I/O (`run_io`), the platform I/O on macOS and Linux does `pread`/`pwrite` inline, and Turso's busy handler wakes before it asks to sleep. Nothing waits on a reactor, a timer or another task, so the worker cannot deadlock, and no runtime is entered, so nothing panics about nesting (tokio's `block_on` would, and `futures::executor::block_on` refuses to nest). The cost is Arti's own with SQLite: the calling worker blocks for the disk operation. A dedicated store thread was not used: the trait is synchronous, so the caller would block waiting for that thread's reply just the same, with a hop added. Measured: 10,000 microdescriptors stored in about 0.1 s and read back in about 0.03 s (debug build, dependencies at opt-level 2). If Turso's file I/O ever becomes completion-driven from another thread, the waker still works; if it ever needs a reactor, this bridge must change.
- **Large documents stay in the database.** Arti writes consensuses as blob files beside SQLite so it can `mmap` them, and then has to tolerate blobs that vanish or are orphaned. A microdesc consensus is a few megabytes, read once per start and written about hourly; a row with overflow pages holds it, every write is one transaction, and there is no second set of files to reconcile. The cost is a copy into memory on load, which Arti's parse makes anyway.
- **Schema.** One table per kind (`consensuses`, `authcerts`, `microdescs`, `protocol_status`) plus `store_meta`. Times are nanoseconds since the epoch, so a round trip is exact (Arti's suite compares `SystemTime`s for equality); a time before 1970 or after 2262 is refused. A database at any other schema version is dropped and recreated, never migrated: it is a cache.
- **Expiry** mirrors `SqliteStore::expire_all`: microdescriptors by last-listed time, authority certificates by expiry, consensuses by valid-until, each against Arti's `ExpirationConfig`; protocol recommendations are never expired (Arti reads them before anything else). `ExpirationConfig` can only be built inside Arti, so `expire_at` takes the plain `Expiry` the trait method converts it to.
- **Locking.** The read-write store holds an exclusive `flock` on `dir-store.lock` (std's `File::try_lock`) for its lifetime, taken before the database opens and released after it closes; Turso also takes its own exclusive lock on the database file. `flock` belongs to an open file description, so a second store conflicts whether it is in another process or this one, and a crash releases it.
- **What can contend.** Within one profile only the process holding app-core's profile lock should create a `Tor`: the GUI when it runs, otherwise the one `eidola` command that opened the profile itself. Contention is then limited to a hand-off (a process that has let go of the profile but not yet dropped its client), a second `Tor` built in one process on the same directories, or two profiles pointed at one cache. Whichever it is, the lock keeps one writer.
- **Read-only.** A store that finds the lock taken is read-only. Turso keeps its WAL index in process memory and the Rust binding has no read-only open, so another process's database cannot be read safely while its owner writes: a read-only store holds no connection, reads as empty, and refuses writes (Arti makes none while `is_readonly()`). Arti then retries `upgrade_to_readwrite` every 5 s and starts from the cache once the owner lets go; meanwhile the status is `Blocked { CacheInUse }`. `open_store(_, readonly = true)`, which only Arti's offline mode asks for and no `TorClient` uses, is refused rather than answered with a store that could never read.
- **Self-healing.** Arti treats every store error during bootstrap as fatal, and everything here can be downloaded again, so a database that cannot be opened (not a database, corrupt) is deleted, with its companion files, and created empty, under the lock.
- **Permissions.** The opener checks and creates the cache directory with `DirMgrConfig::cache_trust`, Arti's checker, and checks the lockfile and database file when present, as `SqliteStore` does.

## Dependencies

- `arti-client`, `tor-rtcompat` (for `PreferredRuntime`, which arti-client does not re-export) and `fs-mistrust` (for its error type) come from Eidola's fork, `github.com/eidola-ai/arti` branch `eidola`, pinned by `rev`: `arti-v2.8.0` plus `UnsupportedSoftwareAction::DisableClient` and the pluggable directory store. Changing the rev changes all three together.
- `arti-client` features: `tokio`, `rustls`, `custom-dir-store`, nothing else. Not `sqlite` (the store is Turso), not `compression` (zstd and xz are C; Tor's directory protocol still uses deflate, through `flate2`'s pure-Rust backend), not `native-tls`, and no onion-service, vanguards, PoW, `experimental` or `full` feature. Arti's `rustls` feature is non-additive: anything enabling `native-tls` changes the runtime. `deny.toml` bans `native-tls`, `openssl-sys`, `libsqlite3-sys` and `rusqlite`, and already bans `ring`.
- Arti adds no C to the graph. The C in `cargo tree -e normal,build -p eidola-tor` (`cc`, `bindgen`/`clang-sys`, `simsimd`, `aegis`'s build script) is Turso's, the same as app-core's.

## Tests

`cargo test -p eidola-tor` runs everything offline:

- `block.rs`: a future woken from another thread completes; Turso runs through the bridge inside a current-thread runtime.
- `store.rs`: the coverage of the fork's shared `storage::test_suite` (private to `tor-dirmgr`, so ported): `consensus`, `authcerts`, `microdescs`, `protocol_statuses`; plus the latest consensus by valid-until and flavor, `expiry`, `persists_across_reopen`, `second_store_is_read_only_until_the_first_closes` (empty reads, refused writes, contention reported, upgrade seeing the first's data), `other_schema_versions_are_discarded`, `a_corrupt_database_is_replaced`, `network_sized_documents` (a multi-megabyte consensus, 10,000 microdescriptors, timings printed).
- `provider.rs`: the fingerprint tells providers apart; `ensure` installs and then accepts.
- `tor.rs`: the status table, percentages, blockage mapping; a client created offline (store files present, `NotStarted`, dormancy toggled); a second client on the same directories is locked out; a world-writable directory is refused with `TorError::Permissions`; outside a runtime, `TorError::NoRuntime`.
- `dialer.rs`: the Arti error-kind classification table; the `io::Error` kinds and the downcastable source.

`tests/live.rs` uses the live network, `#[ignore]` and gated on `EIDOLA_TOR_LIVE=1`:

```sh
EIDOLA_TOR_LIVE=1 cargo test -p eidola-tor --test live -- --ignored --nocapture
```

From empty directories it bootstraps through the Turso store, dials `check.torproject.org:443` through a `TorDialer`, runs `TlsPipe` over it with the system's roots, and requires `"IsTor":true`; one dialer carries a second stream, and a second dialer exits from another address than the first (up to three tries, since isolated circuits can meet at one exit by chance and a shared circuit would meet every time). One dialer's two streams are not required to share an exit: Arti puts a stream on any open circuit its isolation allows, an unused preemptive circuit included, so one isolation group can span several circuits. Isolation bounds what may share a circuit, not how many circuits a group uses. Then a new runtime and client on the same directories (a restart) bootstrap from the cache and dial again. It prints the bootstrap and first-stream times; measured on a Mac on a home connection: cold bootstrap 3.0–3.6 s, warm 0.14 s, first stream (dial, TLS and the response) 1.9–4.4 s cold and 2.0 s warm.
