//! Arti's directory cache, kept in a Turso database.
//!
//! [`TursoStore`] implements Arti's `Store` trait (from the fork's
//! `custom-dir-store` feature) with the semantics of Arti's own SQLite store,
//! and [`TursoStoreOpener`] is what the Tor handle installs on its
//! `TorClientBuilder`. Everything lives in the cache directory Arti is
//! configured with:
//!
//! - `dir-store.lock`: an exclusive advisory lock (`flock`), held by the one
//!   store that may write. It is taken before the database is opened and
//!   released after it is closed, so the database file has one writer at a
//!   time across processes, and across stores in one process (each open of
//!   the lockfile is its own file description, so `flock` conflicts there
//!   too).
//! - `dir-store.db` and Turso's companion files: the database.
//!
//! **Large documents stay in the database.** Arti's SQLite store writes
//! consensuses as blob files beside its database, so that it can `mmap` them,
//! and then has to tolerate blobs that vanish or are orphaned when the two
//! disagree. A microdesc consensus is a few megabytes, read once per start and
//! written about once an hour; a row with overflow pages holds that, keeps
//! every write in one transaction, and leaves no second set of files to
//! reconcile. The cost is a copy into memory on load, which Arti makes anyway
//! when it parses the document.
//!
//! **Read-only.** A store that finds the lock taken is read-only. Turso keeps
//! its WAL index in process memory, so another process's database cannot be
//! read safely while its owner writes; a read-only store therefore holds no
//! connection, reads as empty, and refuses writes (Arti makes none while
//! [`Store::is_readonly`] is true). Arti's response to a read-only store is to
//! retry [`Store::upgrade_to_readwrite`] every few seconds, so the second
//! client starts its own work, from this cache, as soon as the first lets
//! go. [`StoreContention`] reports that state to the Tor handle's status.
//!
//! **A cache, so it heals.** A database that cannot be opened (corrupt, or of
//! another schema version) is deleted and created empty, because Arti treats
//! every store error during bootstrap as fatal and everything here can be
//! downloaded again.

// The error type is Arti's, fixed by the `Store` trait, and its helpers here
// return the same one.
#![allow(clippy::result_large_err)]

use std::collections::HashMap;
use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use arti_client::ErrorKind;
use arti_client::config::dir::DirMgrConfig;
use arti_client::config::dir::storage::{
    AuthCertKeyIds, AuthCertMeta, ConsensusFlavor, ConsensusMeta, Error, ExpirationConfig,
    InputString, Lifetime, MdDigest, ProtoStatuses, Result, Store, StoreOpener,
};
use tokio::sync::watch;
use turso::{Connection, Database, Value};

use crate::block;

/// The lockfile's name in the cache directory.
const LOCK_FILE: &str = "dir-store.lock";
/// The database's name in the cache directory.
const DB_FILE: &str = "dir-store.db";
/// The schema this code reads and writes. A database at any other version
/// is discarded and recreated.
const SCHEMA_VERSION: i64 = 1;

/// The whole schema. Times are nanoseconds since the Unix epoch; digests are
/// raw bytes.
const SCHEMA: &str = "
CREATE TABLE store_meta (
    name TEXT PRIMARY KEY NOT NULL,
    version INTEGER NOT NULL
);
CREATE TABLE consensuses (
    sha3_of_whole BLOB PRIMARY KEY NOT NULL,
    sha3_of_signed BLOB NOT NULL,
    flavor TEXT NOT NULL,
    pending INTEGER NOT NULL,
    valid_after INTEGER NOT NULL,
    fresh_until INTEGER NOT NULL,
    valid_until INTEGER NOT NULL,
    contents TEXT NOT NULL
);
CREATE INDEX consensuses_by_flavor ON consensuses (flavor, valid_until);
CREATE INDEX consensuses_by_signed ON consensuses (sha3_of_signed);
CREATE TABLE authcerts (
    id_digest BLOB NOT NULL,
    sk_digest BLOB NOT NULL,
    published INTEGER NOT NULL,
    expires INTEGER NOT NULL,
    contents TEXT NOT NULL,
    PRIMARY KEY (id_digest, sk_digest)
);
CREATE TABLE microdescs (
    sha256_digest BLOB PRIMARY KEY NOT NULL,
    last_listed INTEGER NOT NULL,
    contents TEXT NOT NULL
);
CREATE TABLE protocol_status (
    zero INTEGER PRIMARY KEY NOT NULL,
    valid_after INTEGER NOT NULL,
    statuses TEXT NOT NULL
);
";

/// The tables [`SCHEMA`] creates, dropped when a database is reset.
const TABLES: &[&str] = &[
    "store_meta",
    "consensuses",
    "authcerts",
    "microdescs",
    "protocol_status",
];

/// Whether a directory store is waiting for another to release the cache.
///
/// Shared between the opener, every store it opens, and the Tor handle's
/// status, which shows a client that cannot start because another holds the
/// cache.
#[derive(Debug)]
pub(crate) struct StoreContention {
    locked_out: AtomicBool,
    changed: watch::Sender<()>,
}

impl StoreContention {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            locked_out: AtomicBool::new(false),
            changed: watch::Sender::new(()),
        })
    }

    /// True while the store is read-only because another holds the lock.
    pub(crate) fn locked_out(&self) -> bool {
        self.locked_out.load(Ordering::SeqCst)
    }

    /// Notified whenever [`Self::locked_out`] changes.
    pub(crate) fn subscribe(&self) -> watch::Receiver<()> {
        self.changed.subscribe()
    }

    fn set(&self, locked_out: bool) {
        if self.locked_out.swap(locked_out, Ordering::SeqCst) != locked_out {
            self.changed.send_replace(());
        }
    }
}

/// Opens a [`TursoStore`] in the directory manager's cache directory.
pub(crate) struct TursoStoreOpener {
    contention: Arc<StoreContention>,
}

impl TursoStoreOpener {
    pub(crate) fn new(contention: Arc<StoreContention>) -> Self {
        Self { contention }
    }
}

impl StoreOpener for TursoStoreOpener {
    fn open_store(&self, config: &DirMgrConfig, readonly: bool) -> Result<Box<dyn Store>> {
        if readonly {
            // Arti asks for this only in its offline mode, which no
            // `TorClient` uses: a read-only store here cannot read (see the
            // module documentation), so it could never serve that mode.
            return Err(store_error(StoreError::ReadOnlyUnsupported));
        }
        // Check (and create, owner-only) the cache directory, as Arti's own
        // store does, with the permission policy Arti was configured with.
        config
            .cache_trust
            .verifier()
            .permit_readable()
            .make_secure_dir(&config.cache_dir)?;
        for name in [LOCK_FILE, DB_FILE] {
            match config
                .cache_trust
                .verifier()
                .permit_readable()
                .require_file()
                .check(config.cache_dir.join(name))
            {
                Ok(()) | Err(fs_mistrust::Error::NotFound(_)) => {}
                Err(e) => return Err(e.into()),
            }
        }
        let store = TursoStore::open(&config.cache_dir, Some(self.contention.clone()))?;
        Ok(Box::new(store))
    }
}

/// A directory store in a Turso database. See the module documentation.
pub(crate) struct TursoStore {
    dir: PathBuf,
    state: State,
    contention: Option<Arc<StoreContention>>,
}

/// Whether the store holds the cache.
enum State {
    /// Another store holds the lock: nothing is open.
    ReadOnly,
    /// This store holds the lock and the database.
    ReadWrite(Open),
}

/// The open database. Fields drop in order: the connection and database
/// close before the lock is released.
struct Open {
    conn: Connection,
    _db: Database,
    _lock: File,
}

impl TursoStore {
    /// Open the store in `dir`, which must exist: read-write if the lock is
    /// free, read-only if another store holds it.
    pub(crate) fn open(dir: &Path, contention: Option<Arc<StoreContention>>) -> Result<Self> {
        let mut store = Self {
            dir: dir.to_path_buf(),
            state: State::ReadOnly,
            contention,
        };
        store.upgrade_to_readwrite()?;
        Ok(store)
    }

    fn conn(&self) -> Option<&Connection> {
        match &self.state {
            State::ReadOnly => None,
            State::ReadWrite(open) => Some(&open.conn),
        }
    }

    fn writable(&self) -> Result<&Connection> {
        self.conn().ok_or_else(|| store_error(StoreError::ReadOnly))
    }

    /// Take the lock if it is free, and open the database under it.
    fn try_open(dir: &Path) -> Result<Option<Open>> {
        let lock_path = dir.join(LOCK_FILE);
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| store_error(StoreError::Io(e)))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Error(e)) => return Err(store_error(StoreError::Io(e))),
        }
        let db_path = dir.join(DB_FILE);
        let (db, conn) = match open_database(&db_path) {
            Ok(opened) => opened,
            Err(e) => {
                // Holding the lock, so nothing else has these files open.
                tracing::warn!(
                    error = %e,
                    "discarding the Tor directory cache, which could not be opened"
                );
                remove_database_files(&db_path);
                open_database(&db_path).map_err(store_error)?
            }
        };
        Ok(Some(Open {
            conn,
            _db: db,
            _lock: lock,
        }))
    }

    /// Delete everything that is past its expiry, as of `now`.
    fn expire_at(&mut self, now: SystemTime, expiry: &Expiry) -> Result<()> {
        let conn = self.writable()?;
        let microdescs = nanos(cutoff(now, expiry.microdescs))?;
        let authcerts = nanos(cutoff(now, expiry.authcerts))?;
        let consensuses = nanos(cutoff(now, expiry.consensuses))?;
        run_tx(conn, async |conn| {
            conn.execute(
                "DELETE FROM microdescs WHERE last_listed < ?1",
                [microdescs],
            )
            .await?;
            conn.execute("DELETE FROM authcerts WHERE expires < ?1", [authcerts])
                .await?;
            conn.execute(
                "DELETE FROM consensuses WHERE valid_until < ?1",
                [consensuses],
            )
            .await?;
            Ok(())
        })
    }

    /// The latest-expiring consensus of `flavor` (with `pending`, if given).
    fn latest(&self, flavor: ConsensusFlavor, pending: Option<bool>) -> Result<Option<String>> {
        let Some(conn) = self.conn() else {
            return Ok(None);
        };
        let flavor = flavor.name();
        block::run(async {
            let mut rows = match pending {
                None => {
                    conn.query(
                        "SELECT contents FROM consensuses WHERE flavor = ?1 \
                         ORDER BY valid_until DESC LIMIT 1",
                        [flavor],
                    )
                    .await?
                }
                Some(p) => {
                    conn.query(
                        "SELECT contents FROM consensuses WHERE flavor = ?1 AND pending = ?2 \
                         ORDER BY valid_until DESC LIMIT 1",
                        vec![Value::from(flavor), Value::from(p)],
                    )
                    .await?
                }
            };
            match rows.next().await? {
                Some(row) => Ok(Some(text(&row.get_value(0)?)?)),
                None => Ok(None),
            }
        })
        .map_err(store_error)
    }
}

/// Open (creating if needed) the database at `path` and bring its schema to
/// [`SCHEMA_VERSION`], discarding the contents of any other version.
fn open_database(path: &Path) -> std::result::Result<(Database, Connection), StoreError> {
    let path = path.to_str().ok_or(StoreError::Corrupt("non-UTF-8 path"))?;
    block::run(async {
        let db = turso::Builder::new_local(path).build().await?;
        let conn = db.connect()?;
        let mut rows = conn
            .query(
                "SELECT count(*) FROM sqlite_schema WHERE type = 'table' AND name = 'store_meta'",
                (),
            )
            .await?;
        let has_meta = match rows.next().await? {
            Some(row) => integer(&row.get_value(0)?)? > 0,
            None => false,
        };
        drop(rows);
        let version = if has_meta {
            let mut rows = conn
                .query(
                    "SELECT version FROM store_meta WHERE name = 'dir-store'",
                    (),
                )
                .await?;
            match rows.next().await? {
                Some(row) => Some(integer(&row.get_value(0)?)?),
                None => None,
            }
        } else {
            None
        };
        if version != Some(SCHEMA_VERSION) {
            let mut reset = String::new();
            for table in TABLES {
                reset.push_str(&format!("DROP TABLE IF EXISTS {table};\n"));
            }
            reset.push_str(SCHEMA);
            reset.push_str(&format!(
                "INSERT INTO store_meta (name, version) VALUES ('dir-store', {SCHEMA_VERSION});"
            ));
            conn.execute("BEGIN", ()).await?;
            match conn.execute_batch(&reset).await {
                Ok(()) => {
                    conn.execute("COMMIT", ()).await?;
                }
                Err(e) => {
                    let _ = conn.execute("ROLLBACK", ()).await;
                    return Err(e.into());
                }
            }
        }
        Ok((db, conn))
    })
}

/// Remove the database at `path` and Turso's companion files beside it.
fn remove_database_files(path: &Path) {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    for suffix in ["", "-wal", "-shm", "-log", "-tshm", "-wal-tshm"] {
        let file = path.with_file_name(format!("{name}{suffix}"));
        match std::fs::remove_file(&file) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(error = %e, file = %file.display(), "could not remove a cache file")
            }
        }
    }
}

/// Run `body` in a transaction on `conn`, rolling back if it fails.
fn run_tx<F>(conn: &Connection, body: F) -> Result<()>
where
    F: AsyncFnOnce(&Connection) -> std::result::Result<(), StoreError>,
{
    block::run(async {
        conn.execute("BEGIN", ()).await?;
        match body(conn).await {
            Ok(()) => {
                conn.execute("COMMIT", ()).await?;
                Ok(())
            }
            Err(e) => {
                let _ = conn.execute("ROLLBACK", ()).await;
                Err(e)
            }
        }
    })
    .map_err(store_error)
}

impl Store for TursoStore {
    fn is_readonly(&self) -> bool {
        matches!(self.state, State::ReadOnly)
    }

    fn upgrade_to_readwrite(&mut self) -> Result<bool> {
        if let State::ReadWrite(_) = self.state {
            return Ok(true);
        }
        let opened = Self::try_open(&self.dir)?;
        let upgraded = opened.is_some();
        if let Some(open) = opened {
            self.state = State::ReadWrite(open);
        }
        if let Some(contention) = &self.contention {
            contention.set(!upgraded);
        }
        Ok(upgraded)
    }

    fn expire_all(&mut self, expiration: &ExpirationConfig) -> Result<()> {
        self.expire_at(SystemTime::now(), &Expiry::from(expiration))
    }

    fn latest_consensus(
        &self,
        flavor: ConsensusFlavor,
        pending: Option<bool>,
    ) -> Result<Option<InputString>> {
        Ok(self.latest(flavor, pending)?.map(InputString::from))
    }

    fn latest_consensus_meta(&self, flavor: ConsensusFlavor) -> Result<Option<ConsensusMeta>> {
        let Some(conn) = self.conn() else {
            return Ok(None);
        };
        block::run(async {
            let mut rows = conn
                .query(
                    "SELECT valid_after, fresh_until, valid_until, sha3_of_signed, sha3_of_whole \
                     FROM consensuses WHERE pending = 0 AND flavor = ?1 \
                     ORDER BY valid_until DESC LIMIT 1",
                    [flavor.name()],
                )
                .await?;
            match rows.next().await? {
                Some(row) => Ok(Some(consensus_meta(&row, 0)?)),
                None => Ok(None),
            }
        })
        .map_err(store_error)
    }

    fn consensus_by_sha3_digest_of_signed_part(
        &self,
        d: &[u8; 32],
    ) -> Result<Option<(InputString, ConsensusMeta)>> {
        let Some(conn) = self.conn() else {
            return Ok(None);
        };
        block::run(async {
            let mut rows = conn
                .query(
                    "SELECT valid_after, fresh_until, valid_until, sha3_of_signed, sha3_of_whole, \
                     contents FROM consensuses WHERE sha3_of_signed = ?1 LIMIT 1",
                    [d.to_vec()],
                )
                .await?;
            match rows.next().await? {
                Some(row) => {
                    let meta = consensus_meta(&row, 0)?;
                    let contents = text(&row.get_value(5)?)?;
                    Ok(Some((InputString::from(contents), meta)))
                }
                None => Ok(None),
            }
        })
        .map_err(store_error)
    }

    fn store_consensus(
        &mut self,
        cmeta: &ConsensusMeta,
        flavor: ConsensusFlavor,
        pending: bool,
        contents: &str,
    ) -> Result<()> {
        let conn = self.writable()?;
        let lifetime = cmeta.lifetime();
        let values = vec![
            Value::from(cmeta.sha3_256_of_whole().to_vec()),
            Value::from(cmeta.sha3_256_of_signed().to_vec()),
            Value::from(flavor.name()),
            Value::from(pending),
            Value::from(nanos(lifetime.valid_after())?),
            Value::from(nanos(lifetime.fresh_until())?),
            Value::from(nanos(lifetime.valid_until())?),
            Value::from(contents),
        ];
        block::run(async {
            conn.execute(
                "INSERT OR REPLACE INTO consensuses \
                 (sha3_of_whole, sha3_of_signed, flavor, pending, \
                  valid_after, fresh_until, valid_until, contents) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                values,
            )
            .await
        })
        .map(|_| ())
        .map_err(|e| store_error(e.into()))
    }

    fn mark_consensus_usable(&mut self, cmeta: &ConsensusMeta) -> Result<()> {
        let conn = self.writable()?;
        let whole = cmeta.sha3_256_of_whole().to_vec();
        block::run(conn.execute(
            "UPDATE consensuses SET pending = 0 WHERE sha3_of_whole = ?1",
            [whole],
        ))
        .map(|_| ())
        .map_err(|e| store_error(e.into()))
    }

    fn delete_consensus(&mut self, cmeta: &ConsensusMeta) -> Result<()> {
        let conn = self.writable()?;
        let whole = cmeta.sha3_256_of_whole().to_vec();
        block::run(conn.execute("DELETE FROM consensuses WHERE sha3_of_whole = ?1", [whole]))
            .map(|_| ())
            .map_err(|e| store_error(e.into()))
    }

    fn authcerts(&self, certs: &[AuthCertKeyIds]) -> Result<HashMap<AuthCertKeyIds, String>> {
        let Some(conn) = self.conn() else {
            return Ok(HashMap::new());
        };
        block::run(async {
            let mut found = HashMap::new();
            let mut stmt = conn
                .prepare("SELECT contents FROM authcerts WHERE id_digest = ?1 AND sk_digest = ?2")
                .await?;
            for ids in certs {
                let mut rows = stmt
                    .query([
                        ids.id_fingerprint.as_bytes().to_vec(),
                        ids.sk_fingerprint.as_bytes().to_vec(),
                    ])
                    .await?;
                if let Some(row) = rows.next().await? {
                    found.insert(*ids, text(&row.get_value(0)?)?);
                }
            }
            Ok(found)
        })
        .map_err(store_error)
    }

    fn store_authcerts(&mut self, certs: &[(AuthCertMeta, &str)]) -> Result<()> {
        let conn = self.writable()?;
        let mut rows = Vec::with_capacity(certs.len());
        for (meta, contents) in certs {
            let ids = meta.key_ids();
            rows.push(vec![
                Value::from(ids.id_fingerprint.as_bytes().to_vec()),
                Value::from(ids.sk_fingerprint.as_bytes().to_vec()),
                Value::from(nanos(meta.published())?),
                Value::from(nanos(meta.expires())?),
                Value::from(*contents),
            ]);
        }
        run_tx(conn, async |conn| {
            let mut stmt = conn
                .prepare(
                    "INSERT OR REPLACE INTO authcerts \
                     (id_digest, sk_digest, published, expires, contents) \
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .await?;
            for row in rows {
                stmt.execute(row).await?;
            }
            Ok(())
        })
    }

    fn microdescs(&self, digests: &[MdDigest]) -> Result<HashMap<MdDigest, String>> {
        let Some(conn) = self.conn() else {
            return Ok(HashMap::new());
        };
        block::run(async {
            let mut found = HashMap::new();
            let mut stmt = conn
                .prepare("SELECT contents FROM microdescs WHERE sha256_digest = ?1")
                .await?;
            for digest in digests {
                let mut rows = stmt.query([digest.to_vec()]).await?;
                if let Some(row) = rows.next().await? {
                    found.insert(*digest, text(&row.get_value(0)?)?);
                }
            }
            Ok(found)
        })
        .map_err(store_error)
    }

    fn store_microdescs(&mut self, digests: &[(&str, &MdDigest)], when: SystemTime) -> Result<()> {
        let conn = self.writable()?;
        let when = nanos(when)?;
        run_tx(conn, async |conn| {
            let mut stmt = conn
                .prepare(
                    "INSERT OR REPLACE INTO microdescs (sha256_digest, last_listed, contents) \
                     VALUES (?1, ?2, ?3)",
                )
                .await?;
            for (contents, digest) in digests {
                stmt.execute(vec![
                    Value::from(digest.to_vec()),
                    Value::from(when),
                    Value::from(*contents),
                ])
                .await?;
            }
            Ok(())
        })
    }

    fn update_microdescs_listed(&mut self, digests: &[MdDigest], when: SystemTime) -> Result<()> {
        let conn = self.writable()?;
        let when = nanos(when)?;
        run_tx(conn, async |conn| {
            let mut stmt = conn
                .prepare(
                    "UPDATE microdescs SET last_listed = max(last_listed, ?1) \
                     WHERE sha256_digest = ?2",
                )
                .await?;
            for digest in digests {
                stmt.execute(vec![Value::from(when), Value::from(digest.to_vec())])
                    .await?;
            }
            Ok(())
        })
    }

    fn update_protocol_recommendations(
        &mut self,
        valid_after: SystemTime,
        protocols: &ProtoStatuses,
    ) -> Result<()> {
        let conn = self.writable()?;
        let json = serde_json::to_string(protocols)
            .map_err(|e| store_error(StoreError::Json(Arc::new(e))))?;
        let values = vec![Value::from(nanos(valid_after)?), Value::from(json)];
        block::run(conn.execute(
            "INSERT OR REPLACE INTO protocol_status (zero, valid_after, statuses) \
             VALUES (0, ?1, ?2)",
            values,
        ))
        .map(|_| ())
        .map_err(|e| store_error(e.into()))
    }

    fn cached_protocol_recommendations(&self) -> Result<Option<(SystemTime, ProtoStatuses)>> {
        let Some(conn) = self.conn() else {
            return Ok(None);
        };
        block::run(async {
            let mut rows = conn
                .query(
                    "SELECT valid_after, statuses FROM protocol_status WHERE zero = 0",
                    (),
                )
                .await?;
            let Some(row) = rows.next().await? else {
                return Ok(None);
            };
            let when = system_time(integer(&row.get_value(0)?)?);
            let json = text(&row.get_value(1)?)?;
            let statuses =
                serde_json::from_str(&json).map_err(|e| StoreError::Json(Arc::new(e)))?;
            Ok(Some((when, statuses)))
        })
        .map_err(store_error)
    }
}

/// How long each kind of document is kept past its expiry: Arti's
/// [`ExpirationConfig`], which only Arti can construct, as plain values.
#[derive(Debug, Clone, Copy)]
struct Expiry {
    /// Since a microdescriptor was last listed.
    microdescs: Duration,
    /// Since an authority certificate expired.
    authcerts: Duration,
    /// Since a consensus stopped being valid.
    consensuses: Duration,
}

impl From<&ExpirationConfig> for Expiry {
    fn from(config: &ExpirationConfig) -> Self {
        Self {
            microdescs: config.microdescs(),
            authcerts: config.authcerts(),
            consensuses: config.consensuses(),
        }
    }
}

/// `now - age`, or the epoch if that underflows.
fn cutoff(now: SystemTime, age: Duration) -> SystemTime {
    now.checked_sub(age).unwrap_or(SystemTime::UNIX_EPOCH)
}

/// A time as nanoseconds since the Unix epoch. Times before the epoch, or
/// after 2262, are refused rather than stored wrongly.
fn nanos(t: SystemTime) -> Result<i64> {
    t.duration_since(SystemTime::UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_nanos()).ok())
        .ok_or_else(|| store_error(StoreError::TimeOutOfRange))
}

/// The inverse of [`nanos`]. Negative values cannot have been written by it.
fn system_time(n: i64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_nanos(n.max(0).unsigned_abs())
}

fn integer(v: &Value) -> std::result::Result<i64, StoreError> {
    v.as_integer()
        .copied()
        .ok_or(StoreError::Corrupt("expected an integer"))
}

fn text(v: &Value) -> std::result::Result<String, StoreError> {
    v.as_text()
        .cloned()
        .ok_or(StoreError::Corrupt("expected text"))
}

fn digest(v: &Value) -> std::result::Result<[u8; 32], StoreError> {
    v.as_blob()
        .and_then(|b| <[u8; 32]>::try_from(b.as_slice()).ok())
        .ok_or(StoreError::Corrupt("expected a 32-byte digest"))
}

/// A consensus's metadata from the five columns starting at `first`:
/// valid-after, fresh-until, valid-until, signed digest, whole digest.
fn consensus_meta(
    row: &turso::Row,
    first: usize,
) -> std::result::Result<ConsensusMeta, StoreError> {
    let va = system_time(integer(&row.get_value(first)?)?);
    let fu = system_time(integer(&row.get_value(first + 1)?)?);
    let vu = system_time(integer(&row.get_value(first + 2)?)?);
    let signed = digest(&row.get_value(first + 3)?)?;
    let whole = digest(&row.get_value(first + 4)?)?;
    let lifetime =
        Lifetime::new(va, fu, vu).map_err(|_| StoreError::Corrupt("inconsistent lifetime"))?;
    Ok(ConsensusMeta::new(lifetime, signed, whole))
}

/// What went wrong in the store, carried to Arti as `Error::ExternalStore`.
#[derive(Debug, thiserror::Error)]
pub(crate) enum StoreError {
    #[error("Turso: {0}")]
    Turso(#[from] turso::Error),
    #[error("directory cache I/O: {0}")]
    Io(#[source] std::io::Error),
    #[error("directory cache is corrupt: {0}")]
    Corrupt(&'static str),
    #[error("protocol recommendations: {0}")]
    Json(#[source] Arc<serde_json::Error>),
    #[error("a time outside what the directory cache can record")]
    TimeOutOfRange,
    #[error("another Tor client holds the directory cache")]
    ReadOnly,
    #[error("this directory store cannot be opened read-only")]
    ReadOnlyUnsupported,
}

impl StoreError {
    fn kind(&self) -> ErrorKind {
        match self {
            StoreError::Corrupt(_) | StoreError::Json(_) => ErrorKind::CacheCorrupted,
            StoreError::Turso(turso::Error::Corrupt(_) | turso::Error::NotAdb(_)) => {
                ErrorKind::CacheCorrupted
            }
            StoreError::ReadOnly => ErrorKind::LocalResourceAlreadyInUse,
            StoreError::ReadOnlyUnsupported => ErrorKind::BadApiUsage,
            StoreError::Turso(_) | StoreError::Io(_) | StoreError::TimeOutOfRange => {
                ErrorKind::CacheAccessFailed
            }
        }
    }
}

fn store_error(e: StoreError) -> Error {
    Error::ExternalStore {
        kind: e.kind(),
        cause: Arc::new(e),
    }
}

#[cfg(test)]
mod tests {
    //! The coverage of the fork's shared `Store` suite (`storage::test_suite`,
    //! private to `tor-dirmgr`, so ported here), plus what a persistent,
    //! locked store adds: reopening, contention and upgrade, expiry, schema
    //! reset and corruption recovery.

    use super::*;

    const HOUR: Duration = Duration::from_secs(3600);
    const DAY: Duration = Duration::from_secs(24 * 3600);

    /// Arti's `EXPIRATION_DEFAULTS` (which only Arti can name).
    const ARTI_DEFAULTS: Expiry = Expiry {
        microdescs: Duration::from_secs(7 * 24 * 3600),
        authcerts: Duration::ZERO,
        consensuses: Duration::from_secs(2 * 24 * 3600),
    };

    fn fresh() -> (tempfile::TempDir, TursoStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = TursoStore::open(dir.path(), None).unwrap();
        assert!(!store.is_readonly());
        (dir, store)
    }

    fn meta(valid_after: SystemTime, signed: u8, whole: u8) -> ConsensusMeta {
        ConsensusMeta::new(
            Lifetime::new(valid_after, valid_after + HOUR, valid_after + 2 * HOUR).unwrap(),
            [signed; 32],
            [whole; 32],
        )
    }

    fn latest_valid_after(store: &TursoStore) -> Option<SystemTime> {
        store
            .latest_consensus_meta(ConsensusFlavor::Microdesc)
            .unwrap()
            .map(|m| m.lifetime().valid_after())
    }

    fn consensus_text(store: &TursoStore, pending: Option<bool>) -> Option<String> {
        store
            .latest_consensus(ConsensusFlavor::Microdesc, pending)
            .unwrap()
            .map(|s| s.as_str().unwrap().to_owned())
    }

    /// The shared suite's `consensus`: store, find, mark usable and delete.
    #[test]
    fn consensus() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        assert_eq!(latest_valid_after(&store), None);

        let cmeta = meta(now, 0xAB, 0xBC);
        store
            .store_consensus(
                &cmeta,
                ConsensusFlavor::Microdesc,
                true,
                "Pretend consensus",
            )
            .unwrap();
        assert_eq!(latest_valid_after(&store), None);
        assert_eq!(
            consensus_text(&store, None).as_deref(),
            Some("Pretend consensus")
        );
        assert_eq!(consensus_text(&store, Some(false)), None);
        assert_eq!(
            store
                .latest_consensus(ConsensusFlavor::Plain, None)
                .unwrap()
                .map(|_| ()),
            None
        );

        store.mark_consensus_usable(&cmeta).unwrap();
        assert_eq!(latest_valid_after(&store), Some(now));
        assert_eq!(
            consensus_text(&store, Some(false)).as_deref(),
            Some("Pretend consensus")
        );

        let (text, found) = store
            .consensus_by_sha3_digest_of_signed_part(&[0xAB; 32])
            .unwrap()
            .unwrap();
        assert_eq!(text.as_str().unwrap(), "Pretend consensus");
        assert_eq!(found.sha3_256_of_whole(), &[0xBC; 32]);
        assert_eq!(found.lifetime().valid_until(), now + 2 * HOUR);
        assert!(
            store
                .consensus_by_sha3_digest_of_signed_part(&[0x99; 32])
                .unwrap()
                .is_none()
        );

        store.delete_consensus(&cmeta).unwrap();
        assert!(
            store
                .consensus_by_sha3_digest_of_signed_part(&[0xAB; 32])
                .unwrap()
                .is_none()
        );
    }

    /// The latest consensus is the one valid until the latest time, of the
    /// flavor asked for.
    #[test]
    fn latest_consensus_is_the_latest_expiring() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        for (i, va) in [now, now + HOUR, now - HOUR].into_iter().enumerate() {
            let i = u8::try_from(i).unwrap();
            store
                .store_consensus(
                    &meta(va, i, i),
                    ConsensusFlavor::Microdesc,
                    false,
                    &format!("consensus {i}"),
                )
                .unwrap();
        }
        store
            .store_consensus(&meta(now + DAY, 9, 9), ConsensusFlavor::Plain, false, "ns")
            .unwrap();
        assert_eq!(consensus_text(&store, None).as_deref(), Some("consensus 1"));
        assert_eq!(latest_valid_after(&store), Some(now + HOUR));
    }

    /// The shared suite's `authcerts`.
    #[test]
    fn authcerts() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        let keyids = AuthCertKeyIds {
            id_fingerprint: [3; 20].into(),
            sk_fingerprint: [4; 20].into(),
        };
        let keyids2 = AuthCertKeyIds {
            id_fingerprint: [4; 20].into(),
            sk_fingerprint: [3; 20].into(),
        };
        let m1 = AuthCertMeta::new(keyids, now, now + DAY);
        store.store_authcerts(&[(m1, "Pretend cert")]).unwrap();
        let certs = store.authcerts(&[keyids, keyids2]).unwrap();
        assert_eq!(certs.len(), 1);
        assert_eq!(certs.get(&keyids).unwrap(), "Pretend cert");
    }

    /// The shared suite's `microdescs`: store, find, refresh and expire.
    #[test]
    fn microdescs() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        let (d1, d2, d3, d4) = ([5_u8; 32], [7; 32], [42; 32], [99; 32]);
        let long_ago = now - 100 * DAY;
        store
            .store_microdescs(
                &[
                    ("Fake micro 1", &d1),
                    ("Fake micro 2", &d2),
                    ("Fake micro 3", &d3),
                ],
                long_ago,
            )
            .unwrap();
        store.update_microdescs_listed(&[d2], now).unwrap();
        // `last_listed` only moves forward.
        store.update_microdescs_listed(&[d2], long_ago).unwrap();

        let mds = store.microdescs(&[d2, d3, d4]).unwrap();
        assert_eq!(mds.len(), 2);
        assert_eq!(mds.get(&d1), None);
        assert_eq!(mds.get(&d2).unwrap(), "Fake micro 2");
        assert_eq!(mds.get(&d3).unwrap(), "Fake micro 3");

        store.expire_at(now, &ARTI_DEFAULTS).unwrap();
        let mds = store.microdescs(&[d1, d2, d3, d4]).unwrap();
        assert_eq!(mds.len(), 1);
        assert_eq!(mds.get(&d2).unwrap(), "Fake micro 2");
    }

    /// The shared suite's `protocol_statuses`, to the nanosecond.
    #[test]
    fn protocol_statuses() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        let protocols: ProtoStatuses = serde_json::from_str(
            r#"{"client":{"required":"Link=5 LinkAuth=3","recommended":"Link=1-5 LinkAuth=2-5"},
                "relay":{"required":"Wombat=20-22 Knish=25-27","recommended":"Wombat=20-30 Knish=20-30"}}"#,
        )
        .unwrap();
        assert!(store.cached_protocol_recommendations().unwrap().is_none());

        store
            .update_protocol_recommendations(now, &protocols)
            .unwrap();
        let (when, got) = store.cached_protocol_recommendations().unwrap().unwrap();
        assert_eq!(when, now);
        assert_eq!(got, protocols);

        let protocols2: ProtoStatuses = serde_json::from_str(
            r#"{"client":{"required":"Link=5 ","recommended":"Link=1-5"},
                "relay":{"required":"Wombat=20","recommended":"Cons=6"}}"#,
        )
        .unwrap();
        store
            .update_protocol_recommendations(now + HOUR, &protocols2)
            .unwrap();
        let (when, got) = store.cached_protocol_recommendations().unwrap().unwrap();
        assert_eq!(when, now + HOUR);
        assert_eq!(got, protocols2);
    }

    /// Expiry drops each kind past its cutoff and keeps the rest; protocol
    /// recommendations are never expired (Arti reads them before anything
    /// else, even from an expired consensus).
    #[test]
    fn expiry() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();

        // Valid until 2h after valid-after: one is long past its 2-day grace,
        // one is within it.
        store
            .store_consensus(
                &meta(now - 10 * DAY, 1, 1),
                ConsensusFlavor::Microdesc,
                false,
                "old",
            )
            .unwrap();
        store
            .store_consensus(
                &meta(now - DAY, 2, 2),
                ConsensusFlavor::Microdesc,
                false,
                "recent",
            )
            .unwrap();
        let expired = AuthCertKeyIds {
            id_fingerprint: [1; 20].into(),
            sk_fingerprint: [1; 20].into(),
        };
        let current = AuthCertKeyIds {
            id_fingerprint: [2; 20].into(),
            sk_fingerprint: [2; 20].into(),
        };
        store
            .store_authcerts(&[
                (
                    AuthCertMeta::new(expired, now - 30 * DAY, now - HOUR),
                    "expired",
                ),
                (AuthCertMeta::new(current, now - DAY, now + DAY), "current"),
            ])
            .unwrap();
        let protocols = ProtoStatuses::default();
        store
            .update_protocol_recommendations(now - 30 * DAY, &protocols)
            .unwrap();

        store.expire_at(now, &ARTI_DEFAULTS).unwrap();

        assert!(
            store
                .consensus_by_sha3_digest_of_signed_part(&[1; 32])
                .unwrap()
                .is_none()
        );
        assert!(
            store
                .consensus_by_sha3_digest_of_signed_part(&[2; 32])
                .unwrap()
                .is_some()
        );
        let certs = store.authcerts(&[expired, current]).unwrap();
        assert_eq!(certs.len(), 1);
        assert!(certs.contains_key(&current));
        assert!(store.cached_protocol_recommendations().unwrap().is_some());
    }

    /// Everything survives closing the store and opening it again.
    #[test]
    fn persists_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        let md = [8_u8; 32];
        {
            let mut store = TursoStore::open(dir.path(), None).unwrap();
            store
                .store_consensus(&meta(now, 1, 2), ConsensusFlavor::Microdesc, false, "kept")
                .unwrap();
            store.store_microdescs(&[("md", &md)], now).unwrap();
            store
                .update_protocol_recommendations(now, &ProtoStatuses::default())
                .unwrap();
        }
        let store = TursoStore::open(dir.path(), None).unwrap();
        assert!(!store.is_readonly());
        assert_eq!(consensus_text(&store, Some(false)).as_deref(), Some("kept"));
        assert_eq!(latest_valid_after(&store), Some(now));
        assert_eq!(store.microdescs(&[md]).unwrap().len(), 1);
        assert_eq!(
            store.cached_protocol_recommendations().unwrap().unwrap().0,
            now
        );
    }

    /// A second store on the same directory is read-only while the first is
    /// open: it reads as empty, refuses writes, reports contention, and
    /// upgrades (seeing the first's data) once the first is gone.
    #[test]
    fn second_store_is_read_only_until_the_first_closes() {
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        let mut first = TursoStore::open(dir.path(), None).unwrap();
        first
            .store_consensus(
                &meta(now, 1, 2),
                ConsensusFlavor::Microdesc,
                false,
                "first's",
            )
            .unwrap();

        let contention = StoreContention::new();
        let mut changes = contention.subscribe();
        let mut second = TursoStore::open(dir.path(), Some(contention.clone())).unwrap();
        assert!(second.is_readonly());
        assert!(contention.locked_out());
        assert!(changes.has_changed().unwrap());
        changes.mark_unchanged();
        assert_eq!(consensus_text(&second, None), None);
        assert!(second.microdescs(&[[1; 32]]).unwrap().is_empty());
        let refused = second
            .store_consensus(&meta(now, 3, 4), ConsensusFlavor::Microdesc, false, "no")
            .unwrap_err();
        assert!(matches!(
            refused,
            Error::ExternalStore {
                kind: ErrorKind::LocalResourceAlreadyInUse,
                ..
            }
        ));
        assert!(!second.upgrade_to_readwrite().unwrap());
        assert!(!changes.has_changed().unwrap());

        drop(first);
        assert!(second.upgrade_to_readwrite().unwrap());
        assert!(!second.is_readonly());
        assert!(!contention.locked_out());
        assert!(changes.has_changed().unwrap());
        assert_eq!(consensus_text(&second, None).as_deref(), Some("first's"));
        // Idempotent once held.
        assert!(second.upgrade_to_readwrite().unwrap());
    }

    /// A database of another schema version is discarded, not read.
    #[test]
    fn other_schema_versions_are_discarded() {
        let dir = tempfile::tempdir().unwrap();
        {
            let mut store = TursoStore::open(dir.path(), None).unwrap();
            store
                .store_consensus(
                    &meta(SystemTime::now(), 1, 2),
                    ConsensusFlavor::Microdesc,
                    false,
                    "old schema",
                )
                .unwrap();
            let conn = store.writable().unwrap();
            block::run(conn.execute("UPDATE store_meta SET version = 99", ())).unwrap();
        }
        let store = TursoStore::open(dir.path(), None).unwrap();
        assert_eq!(consensus_text(&store, None), None);
    }

    /// A file that is not a database is replaced by an empty store.
    #[test]
    fn a_corrupt_database_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(DB_FILE), vec![0x5a; 8192]).unwrap();
        let mut store = TursoStore::open(dir.path(), None).unwrap();
        assert_eq!(consensus_text(&store, None), None);
        store
            .store_consensus(
                &meta(SystemTime::now(), 1, 2),
                ConsensusFlavor::Microdesc,
                false,
                "fresh",
            )
            .unwrap();
        assert_eq!(consensus_text(&store, None).as_deref(), Some("fresh"));
    }

    /// A consensus-sized document and a full network's microdescriptors, at
    /// the sizes the live network has (a few megabytes; ~10k relays).
    #[test]
    fn network_sized_documents() {
        let (_dir, mut store) = fresh();
        let now = SystemTime::now();
        let consensus: String = "r relay line of a plausible consensus body\n".repeat(80_000);
        store
            .store_consensus(
                &meta(now, 1, 2),
                ConsensusFlavor::Microdesc,
                false,
                &consensus,
            )
            .unwrap();
        assert_eq!(consensus_text(&store, None).unwrap().len(), consensus.len());

        let digests: Vec<MdDigest> = (0..10_000_u32)
            .map(|i| {
                let mut d = [0_u8; 32];
                d[..4].copy_from_slice(&i.to_be_bytes());
                d
            })
            .collect();
        let body = "onion-key\nntor-onion-key AAAA\nfamily $AAAA\n".repeat(8);
        let entries: Vec<(&str, &MdDigest)> = digests.iter().map(|d| (body.as_str(), d)).collect();
        let started = std::time::Instant::now();
        store.store_microdescs(&entries, now).unwrap();
        let stored = started.elapsed();
        let started = std::time::Instant::now();
        let found = store.microdescs(&digests).unwrap();
        let read = started.elapsed();
        assert_eq!(found.len(), digests.len());
        eprintln!("10k microdescs: stored in {stored:?}, read in {read:?}");
    }
}
