use std::convert::Infallible;
use std::path::{Path, PathBuf};

use eidola_common::items::Item;
use eidola_common::prompt_rules::ReasoningEffort;
use turso::{Builder, Connection, Database, Value};

use crate::error::AppError;
use crate::stored::{
    ActionStatus, ActionType, FINISHED_STATUSES_SQL, POST_TYPES_SQL, ParticipantKind,
    ParticipantSource,
};
use crate::subspace_driver::DelegationEnd;
use crate::subspaces::{
    MAX_LIVE_SUBSPACES_PER_OWNER, MAX_SPAWN_DEPTH, MAX_SUBAGENTS_PER_SPAWN, SpawnRefusal,
};

const SCHEMA: &str = include_str!("../schema/schema.sql");

/// Name of the sidecar advisory lockfile held next to `eidola.db` for the
/// lifetime of an `AppCore`. See [`DbLock`].
pub const LOCK_FILE_NAME: &str = "eidola.db.lock";

/// The schema version v0.1.0 released, which `schema/migrations/0000_v0.1.0.sql`
/// holds exactly: the oldest database this build migrates. One older is from a
/// pre-release build and is refused.
const ANCHOR_VERSION: i64 = 32;

/// The numbered migrations in `schema/migrations`, in order: the one at index
/// `i` takes a database from version `ANCHOR_VERSION + i` to the next
/// ([`migrate`]). `migrations_match_schema` checks that the anchor with all of
/// them applied is a fresh `schema.sql`. `schema/README.md` says how to add one.
const MIGRATIONS: &[&str] = &[
    include_str!("../schema/migrations/0001_record_every_request.sql"),
    include_str!("../schema/migrations/0002_proxy_key_strict_fields.sql"),
    include_str!("../schema/migrations/0003_participant_reasoning_effort.sql"),
    include_str!("../schema/migrations/0004_drafts.sql"),
    include_str!("../schema/migrations/0005_open_windows.sql"),
    include_str!("../schema/migrations/0006_post_edits.sql"),
    include_str!("../schema/migrations/0007_participant_seed.sql"),
    include_str!("../schema/migrations/0008_delegation_end.sql"),
    include_str!("../schema/migrations/0009_items.sql"),
    include_str!("../schema/migrations/0010_issuer_key_epoch_separator.sql"),
];

/// Current schema version: the anchor's with every migration applied, which a
/// new database made from `schema.sql` is stamped with.
const LATEST_VERSION: i64 = ANCHOR_VERSION + MIGRATIONS.len() as i64;

/// Well-known id of the shared human "User" participant — the single
/// participant row joined into every space (agent participants are per-space
/// instances; the human is the one shared identity). Seeded idempotently at
/// every DB open; stable so `INSERT OR IGNORE` re-seeds are no-ops and human
/// actions across all spaces reference one row.
pub const HUMAN_PARTICIPANT_ID: &str = "00000000-0000-7000-8000-000000000001";

/// Well-known id of the harness itself as a participant — a **global**,
/// `kind = 'system'` row that authors the actions Eidola writes on its own
/// behalf rather than on anyone's: today the branch summaries of
/// [`crate::summaries`]. It is deliberately never *referenced* into a space,
/// so it is not a member anywhere: it never appears in a participant list,
/// never gets planned a turn, never authors a post. Attributing these to the
/// human "User" or to an agent participant would be a lie in the Record.
pub const SYSTEM_PARTICIPANT_ID: &str = "00000000-0000-7000-8000-000000000002";

/// Well-known id of the seeded "Default" template's single agent participant
/// (seed-only; user-created template participants get fresh UUIDv7s). Written
/// once, when the template row is created — the id is a stable handle for
/// tests, **not** an idempotency key: re-seeding by id is exactly the bug
/// [`ensure_default_participants`] documents.
const DEFAULT_TEMPLATE_AGENT_ID: &str = "00000000-0000-7000-8000-000000000011";

/// The generic system prompt the seeded default agent participant carries.
const DEFAULT_AGENT_SYSTEM_PROMPT: &str =
    "You are a helpful assistant. Answer clearly and concisely.";

/// A readable default label derived from a model reference: an Eidola
/// model's name in the compiled catalog (`Qwen3.5-2B`), else the model
/// title-cased by hyphen tokens (`my-model@ext` → `My Model`). Only a
/// *default* — the user edits it — so it never needs to be canonical.
pub fn default_agent_label(model_ref: &str) -> String {
    let mref = crate::backends::parse_model_ref(model_ref);
    if mref.backend_id == crate::backends::EIDOLA_BACKEND_ID
        && let Some((row, _)) =
            crate::model_catalog::resolve(crate::model_catalog::CATALOG, &mref.model)
    {
        return row.name.to_string();
    }
    // Drop any `@backend` suffix, then title-case hyphen/underscore tokens.
    let model = model_ref
        .rsplit_once('@')
        .map(|(m, _)| m)
        .unwrap_or(model_ref);
    let words: Vec<String> = model
        .split(['-', '_'])
        .filter(|s| !s.is_empty())
        .map(|tok| {
            let mut chars = tok.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect();
    if words.is_empty() {
        model.to_string()
    } else {
        words.join(" ")
    }
}

/// An exclusive advisory lock on `<data_dir>/eidola.db.lock`, held for the
/// lifetime of the owning `AppCore`.
///
/// **Why.** Turso is single-writer. Two processes opening the same
/// `eidola.db` (an open GUI app plus a `eidola …` CLI invocation is the
/// everyday case) contend for the file with no honest signal — writes fail or
/// misbehave silently. The lock makes that state loud: the second opener is
/// refused at construction with [`AppError::DatabaseInUse`] naming the holder.
///
/// **Why `flock` and not a pidfile-existence check.** An advisory lock is held
/// by the *open file description*, so the kernel drops it when the process
/// exits — however it exits. A crash therefore cannot wedge a stale lock and
/// lock out every future run; the file's mere existence means nothing. Do not
/// replace this with "does the file exist / is that pid alive" logic — that
/// property is the whole reason for the mechanism.
///
/// The lockfile's *contents* are the holder's pid and what kind of holder it is
/// ([`LockHolder`]), written after the lock is taken, so a contender can name
/// the process and know whether waiting is worth it — a one-shot `eidola`
/// command lets go when its command ends, the app does not. Both are advisory
/// (never authoritative): a contender that reads a truncated/absent record
/// still refuses, it just says less, and [`lock_holder`] answers `None`.
///
/// Note `flock` conflicts across separate `open()`s in the *same* process too
/// (each `open` is its own file description), so a second `AppCore` on one data
/// dir inside one process is refused exactly like a second process — which is
/// what the tests rely on.
pub struct DbLock {
    /// Holding the `File` open holds the lock; dropping it closes the
    /// descriptor and releases. The lockfile itself is left on disk (an
    /// unlocked file is meaningless, and unlinking it would race a contender
    /// that already opened it).
    #[cfg(not(target_family = "wasm"))]
    _file: std::fs::File,
    path: PathBuf,
}

/// Who holds a profile's lock, as the holder declared it in the lockfile.
///
/// The distinction is the one a contender needs: a [`LockHolder::Command`]
/// lets go when its command ends, so waiting for it is waiting for something
/// that will happen; a [`LockHolder::App`] holds the profile for its whole
/// life, and is asked over its control socket instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockHolder {
    /// A long-lived Eidola: the app, windowed or as the background service.
    App,
    /// A one-shot `eidola` command that opened the profile itself.
    Command,
}

impl LockHolder {
    #[cfg(not(target_family = "wasm"))]
    fn as_str(self) -> &'static str {
        match self {
            LockHolder::App => "app",
            LockHolder::Command => "command",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        match word {
            "app" => Some(LockHolder::App),
            "command" => Some(LockHolder::Command),
            _ => None,
        }
    }
}

impl DbLock {
    /// Take the exclusive lock for `data_dir`, creating the directory and the
    /// lockfile if needed, and record `holder` in it. Fails with
    /// [`AppError::DatabaseInUse`] if another process (or another `AppCore`
    /// in this one) already holds it.
    #[cfg(not(target_family = "wasm"))]
    pub fn acquire(data_dir: &Path, holder: LockHolder) -> Result<Self, AppError> {
        use fs4::{FileExt, TryLockError};

        owner_only_data_dir(data_dir)?;
        let path = data_dir.join(LOCK_FILE_NAME);
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, OWNER_ONLY_FILE);
        let file = options.open(&path).map_err(|e| AppError::Database {
            message: format!("failed to open database lockfile {}: {e}", path.display()),
        })?;

        match FileExt::try_lock(&file) {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                let (pid, held_by) = read_lock_record(&path);
                let who = match (held_by, pid) {
                    (Some(LockHolder::Command), Some(pid)) => {
                        format!("an `eidola` command (pid {pid})")
                    }
                    (Some(LockHolder::Command), None) => "an `eidola` command".to_string(),
                    (_, Some(pid)) => format!("another Eidola process (pid {pid})"),
                    (_, None) => "another Eidola process".to_string(),
                };
                let remedy = match held_by {
                    Some(LockHolder::Command) => {
                        "Wait for it to finish, or stop it, and try again."
                    }
                    _ => "Quit it and try again.",
                };
                return Err(AppError::DatabaseInUse {
                    pid,
                    message: format!(
                        "{who} has this database open ({}). {remedy}",
                        data_dir.join("eidola.db").display()
                    ),
                });
            }
            Err(TryLockError::Error(e)) => {
                return Err(AppError::Database {
                    message: format!("failed to lock database ({}): {e}", path.display()),
                });
            }
        }

        // We hold the lock — record who, for the next contender's message and
        // its decision whether to wait. Best-effort: a lockfile we can't write
        // is still a lock we hold, and the contender's refusal is correct with
        // or without the record.
        let _ = write_lock_record(&file, holder);

        Ok(Self { _file: file, path })
    }

    /// wasm32 has no `flock`, and a browser page is one process: the lock is
    /// held in this process alone, so a second `AppCore` on one data dir is
    /// refused here exactly as natively. Nothing is written to disk.
    #[cfg(target_family = "wasm")]
    pub fn acquire(data_dir: &Path, _holder: LockHolder) -> Result<Self, AppError> {
        let path = data_dir.join(LOCK_FILE_NAME);
        let mut held = HELD_LOCKS.lock().unwrap_or_else(|p| p.into_inner());
        if held.contains(&path) {
            return Err(AppError::DatabaseInUse {
                pid: None,
                message: format!(
                    "this database is already open ({}).",
                    data_dir.join("eidola.db").display()
                ),
            });
        }
        held.push(path.clone());
        Ok(Self { path })
    }

    /// Path of the lockfile this guard holds (diagnostics/tests).
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// The lockfiles this process holds, on wasm32 (see the wasm32
/// [`DbLock::acquire`]).
#[cfg(target_family = "wasm")]
static HELD_LOCKS: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

#[cfg(target_family = "wasm")]
impl Drop for DbLock {
    fn drop(&mut self) {
        let mut held = HELD_LOCKS.lock().unwrap_or_else(|p| p.into_inner());
        held.retain(|path| *path != self.path);
    }
}

impl std::fmt::Debug for DbLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DbLock").field("path", &self.path).finish()
    }
}

/// Stamp our pid and holder kind into the (already locked) lockfile, as one
/// line: `<pid> <app|command>`.
#[cfg(not(target_family = "wasm"))]
fn write_lock_record(file: &std::fs::File, holder: LockHolder) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut file = file;
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    write!(file, "{} {}", std::process::id(), holder.as_str())?;
    file.flush()
}

/// Read the holder's pid and kind from a lockfile. Either is `None` when the
/// file does not say — the holder may have been mid-write, which is honest to
/// report as "unknown" rather than guessed at.
fn read_lock_record(path: &Path) -> (Option<u32>, Option<LockHolder>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (None, None);
    };
    let mut words = text.split_whitespace();
    let pid = words.next().and_then(|w| w.parse().ok());
    let holder = words.next().and_then(LockHolder::parse);
    (pid, holder)
}

/// What kind of process the lockfile in `data_dir` says holds the profile.
///
/// Read without taking the lock, so it describes whoever **last** held it: a
/// caller asks only after being refused with [`AppError::DatabaseInUse`], and
/// even then the answer can be stale by the time it arrives. That is enough
/// for the one decision it serves — whether to wait or to refuse — because
/// the caller looks again before acting either way.
pub fn lock_holder(data_dir: &Path) -> Option<LockHolder> {
    read_lock_record(&data_dir.join(LOCK_FILE_NAME)).1
}

/// The mode of a profile's data directory: its owner's alone.
#[cfg(unix)]
const OWNER_ONLY_DIR: u32 = 0o700;

/// The mode of the database, its log and the lockfile: their owner's alone.
#[cfg(unix)]
const OWNER_ONLY_FILE: u32 = 0o600;

/// Create `data_dir` if it is missing and make it its owner's alone,
/// tightening one an earlier build or another tool left wider. **The data
/// directory is the profile's protection on disk**: the database in it holds
/// the account secret and the wallet, and a file created inside it later —
/// a log or journal the database engine makes with the process's umask, a
/// model, the update state — is unreachable to anyone else through it. A
/// profile directory shared with other users is not a supported
/// configuration, so a wider one is tightened rather than refused: refusing
/// would leave the reader no way into their own profile but a `chmod`.
/// Nothing on a platform without Unix modes.
pub(crate) fn owner_only_data_dir(data_dir: &Path) -> Result<(), AppError> {
    std::fs::create_dir_all(data_dir).map_err(|e| AppError::Database {
        message: format!("failed to create data directory: {e}"),
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = std::fs::metadata(data_dir).map_err(|e| AppError::Database {
            message: format!("failed to read the data directory: {e}"),
        })?;
        if meta.permissions().mode() & 0o777 != OWNER_ONLY_DIR {
            std::fs::set_permissions(data_dir, std::fs::Permissions::from_mode(OWNER_ONLY_DIR))
                .map_err(|e| AppError::Database {
                    message: format!("failed to make the data directory private: {e}"),
                })?;
        }
    }
    Ok(())
}

/// Make the database and every file beside it named for it (its log, shared
/// memory, journal, the lockfile) its owner's alone, creating the database
/// file owner-only when it does not exist yet, so the engine opens a file
/// whose mode is already set. A file the engine creates afterwards takes the
/// process's umask, and the owner-only directory is what protects it until
/// the next open tightens it too.
fn owner_only_database_files(data_dir: &Path) -> Result<(), AppError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let failed = |e: std::io::Error| AppError::Database {
            message: format!("failed to make the database private: {e}"),
        };
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(OWNER_ONLY_FILE)
            .open(data_dir.join("eidola.db"))
            .map_err(failed)?;
        for entry in std::fs::read_dir(data_dir).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            let named_for_it = entry.file_name().to_string_lossy().starts_with("eidola.db");
            let meta = entry.metadata().map_err(failed)?;
            if named_for_it && meta.is_file() && meta.permissions().mode() & 0o077 != 0 {
                std::fs::set_permissions(
                    entry.path(),
                    std::fs::Permissions::from_mode(OWNER_ONLY_FILE),
                )
                .map_err(failed)?;
            }
        }
    }
    #[cfg(not(unix))]
    let _ = data_dir;
    Ok(())
}

/// How long the copy made before a migration is kept ([`back_up`]).
const BACKUP_KEPT: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 60 * 60);

/// The end of a backup's name, `eidola.db.v<version>.backup`. Beginning as the
/// database's own name does, it is made its owner's alone with the rest.
const BACKUP_SUFFIX: &str = ".backup";

/// A backup still being written.
const BACKUP_PARTIAL: &str = "eidola.db.backup.partial";

/// The backups in `data_dir`.
fn backups(data_dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(data_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("eidola.db.v") && name.ends_with(BACKUP_SUFFIX) {
            found.push(entry.path());
        }
    }
    Ok(found)
}

/// Overwrite and delete every prefix-cache key, in one transaction: a row left
/// holding the overwritten key would be sent as one.
async fn forget_every_cache_key(conn: &Connection) -> Result<(), AppError> {
    write_tx(conn, async {
        scrub_cache_keys_where(conn, "1", ()).await?;
        conn.execute("DELETE FROM prefix_cache_key", ())
            .await
            .map_err(AppError::db)?;
        Ok(())
    })
    .await
}

/// Copy the database, at schema `version`, to
/// `data_dir/eidola.db.v<version>.backup` before a migration: one
/// self-contained file that the build which wrote it opens as `eidola.db`.
/// It replaces any earlier backup once it is whole. A copy that cannot be
/// made fails the open with nothing upgraded, since the database holds the
/// wallet. Every prefix-cache key is forgotten first: a key is overwritten
/// when it is retired ([`scrub_cache_keys_where`]), which would not reach the
/// copy.
async fn back_up(conn: &Connection, data_dir: &Path, version: i64) -> Result<(), AppError> {
    let failed = |e: String| AppError::Database {
        message: format!(
            "Eidola could not back up your profile before upgrading it, so it did not \
             upgrade it: {e}. Nothing was lost. Check that the disk has free space, then \
             open Eidola again."
        ),
    };
    let io = |e: std::io::Error| failed(e.to_string());
    let partial = data_dir.join(BACKUP_PARTIAL);
    let discard = || {
        for name in [BACKUP_PARTIAL.to_string(), format!("{BACKUP_PARTIAL}-wal")] {
            match std::fs::remove_file(data_dir.join(name)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
        Ok(())
    };
    discard().map_err(io)?;
    forget_every_cache_key(conn)
        .await
        .map_err(|e| failed(e.to_string()))?;
    truncate_log_after_forgetting_keys(conn).await;
    let target = partial.to_string_lossy().replace('\'', "''");
    if let Err(e) = conn.execute(&format!("VACUUM INTO '{target}'"), ()).await {
        let _ = discard();
        return Err(failed(e.to_string()));
    }
    owner_only_database_files(data_dir)?;
    let earlier = backups(data_dir).map_err(io)?;
    let backup = data_dir.join(format!("eidola.db.v{version}{BACKUP_SUFFIX}"));
    std::fs::File::open(&partial)
        .and_then(|file| file.sync_all())
        .and_then(|()| std::fs::rename(&partial, &backup))
        .map_err(io)?;
    discard().map_err(io)?;
    for old in earlier.into_iter().filter(|old| *old != backup) {
        std::fs::remove_file(old).map_err(io)?;
    }
    #[cfg(unix)]
    std::fs::File::open(data_dir)
        .and_then(|dir| dir.sync_all())
        .map_err(io)?;
    Ok(())
}

/// Delete each backup older than [`BACKUP_KEPT`]. Called once the database has
/// opened. One that cannot be read or deleted is left for the next open.
fn delete_old_backups(data_dir: &Path, now: std::time::SystemTime) {
    for backup in backups(data_dir).unwrap_or_default() {
        let age = std::fs::metadata(&backup)
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|made| now.duration_since(made).ok());
        if age.is_some_and(|age| age > BACKUP_KEPT) {
            let _ = std::fs::remove_file(&backup);
        }
    }
}

/// Opens (or creates) the local database at `data_dir/eidola.db` and runs any
/// pending migrations, after copying the database aside ([`back_up`]). The
/// data directory and the database's files are made their owner's alone first
/// ([`owner_only_data_dir`]), and the files once more after the first write
/// has made the log.
pub async fn open(data_dir: &Path) -> Result<Database, AppError> {
    let path = data_dir.join("eidola.db");
    owner_only_data_dir(data_dir)?;
    owner_only_database_files(data_dir)?;

    let db = Builder::new_local(path.to_string_lossy().as_ref())
        .build()
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to open database: {e}"),
        })?;

    let conn = connect(&db).await?;
    if let Some(version) = version_to_migrate(&conn).await? {
        back_up(&conn, data_dir, version).await?;
    }
    initialize(&conn).await?;
    owner_only_database_files(data_dir)?;
    delete_old_backups(data_dir, std::time::SystemTime::now());

    Ok(db)
}

/// [`open`] for a profile held in memory and streamed to its host
/// ([`crate::storage`]): the same database, schema check and seeds, with
/// every read and write served from `image`. A migration makes no backup (the
/// image holds every file of the profile in memory); one made on trial is
/// held back instead ([`crate::storage::ProfileImage::hold_migration`]).
pub async fn open_on_image(image: &crate::storage::ProfileImage) -> Result<Database, AppError> {
    let db = Builder::new_local(IMAGE_DB_NAME)
        .with_io_impl(image.turso_io())
        .build()
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to open database: {e}"),
        })?;

    let conn = connect(&db).await?;
    if version_to_migrate(&conn).await?.is_some() {
        image.migration_begins();
    }
    initialize(&conn).await?;

    Ok(db)
}

/// The database's name inside a profile image; its log is `<name>-wal`.
pub const IMAGE_DB_NAME: &str = "eidola.db";

/// Open a **write** transaction — `BEGIN IMMEDIATE`, reserving the writer
/// before the first read.
///
/// Every transaction in this module reads before it writes: it checks a scope,
/// a membership, a `left_at`, and decides what to write from what it found.
/// That is the whole point of deciding at the write — and a *deferred* `BEGIN`
/// (what plain `BEGIN` means, here as in SQLite) does not reserve anything, so
/// two connections could both read the old state and the second one's write
/// would be refused rather than serialized. Measured on turso at our pin, with
/// two live connections on one `Database` (`AppCore::db_conn` mints a fresh one
/// per call, so this is an in-process race, not just a cross-process one):
///
/// ```text
/// BEGIN            A reads scope=space
///                  B begins, writes scope=global, commits   (A is not blocked)
///                  A writes -> Err(BusySnapshot("database snapshot is stale"))
/// BEGIN IMMEDIATE  A reserves the writer, reads, writes
///                  B waits on its own BEGIN IMMEDIATE (328ms, the hold)
///                  …then acquires and reads scope=global — the join branch
/// ```
///
/// `busy_timeout` does not rescue the deferred case: a stale snapshot cannot be
/// waited out, only retried, and the whole decision would have to be re-taken.
/// Reserving up front converts the race into an ordinary wait — the loser reads
/// the winner's committed state and decides against *that*, which is what the
/// grant's promote-or-join branch (and #279's promote / retire / remove
/// guards) were always meant to do (Codex review, PR #280).
async fn begin_write(conn: &Connection) -> Result<(), AppError> {
    conn.execute("BEGIN IMMEDIATE", ())
        .await
        .map_err(AppError::db)?;
    Ok(())
}

/// Run `body` in a write transaction: committed if it succeeds, rolled back if
/// it or the commit fails. `body` works on `conn`, and starts only once the
/// writer is held.
///
/// `body` must not itself take a transaction on `conn`: they do not nest, and
/// the inner one fails.
pub(crate) async fn write_tx<T>(
    conn: &Connection,
    body: impl Future<Output = Result<T, AppError>>,
) -> Result<T, AppError> {
    match write_tx_unless_refused(conn, async { Ok(Ok::<T, Infallible>(body.await?)) }).await? {
        Ok(done) => Ok(done),
        Err(never) => match never {},
    }
}

/// [`write_tx`] for a body that can also **refuse**: an answer to give, not a
/// failure, and one that leaves nothing of the body's writes.
pub(crate) async fn write_tx_unless_refused<T, R>(
    conn: &Connection,
    body: impl Future<Output = Result<Result<T, R>, AppError>>,
) -> Result<Result<T, R>, AppError> {
    begin_write(conn).await?;
    let done = match body.await {
        Ok(Ok(done)) => conn
            .execute("COMMIT", ())
            .await
            .map(|_| Ok(done))
            .map_err(AppError::db),
        refused_or_failed => refused_or_failed,
    };
    if !matches!(done, Ok(Ok(_))) {
        // Best effort: the refusal or failure is what the caller is told.
        let _ = conn.execute("ROLLBACK", ()).await;
    }
    done
}

/// Open a connection with FK enforcement enabled. turso defaults
/// `foreign_keys` **OFF** (every `REFERENCES`/composite FK is then unenforced
/// documentation), and the scope-owned participant model relies on the tuple
/// FKs + CHECKs actually firing — so enable it on **every** connection, since
/// the pragma is per-connection. See `turso_enforcement_smoke` for the proof
/// that this build enforces single/composite FKs, MATCH-SIMPLE NULL-skip, and
/// CHECKs once it's on.
pub async fn connect(db: &Database) -> Result<Connection, AppError> {
    let conn = db.connect().map_err(AppError::db)?;
    conn.execute("PRAGMA foreign_keys = ON", ())
        .await
        .map_err(AppError::db)?;
    // turso is single-writer, and defaults to erroring immediately ("database
    // is locked") when a second connection tries to write concurrently.
    // Participants v1 drives concurrent turns — a multi-participant
    // fan-out runs several `respond_stream_as` at once, each writing its own
    // rows — so give every connection a bounded busy wait: a concurrent writer
    // blocks until the current write commits instead of failing. The
    // wallet-level `spend_gate` already serializes the *credential* step; this
    // covers the remaining per-turn row writes (posts, inference rows).
    conn.execute("PRAGMA busy_timeout = 5000", ())
        .await
        .map_err(AppError::db)?;
    Ok(conn)
}

/// Initialize the database. A fresh (`user_version == 0`) database gets
/// `schema.sql` applied directly and stamped at [`LATEST_VERSION`], in one
/// transaction: a process killed during a first open leaves an empty database,
/// never a half-made schema the next open refuses. One from [`ANCHOR_VERSION`]
/// on is brought up to it by [`migrate`]. Any other version is refused,
/// untouched: neither an older build's nor a later one's is a schema this
/// build can read. Then the idempotent defaults are seeded, on every open.
async fn initialize(conn: &Connection) -> Result<(), AppError> {
    let version = get_user_version(conn).await?;

    if version == 0 {
        apply_schema(conn, &[SCHEMA], LATEST_VERSION)
            .await
            .map_err(|e| AppError::Database {
                message: format!("schema init failed: {e}"),
            })?;
    } else if (ANCHOR_VERSION..LATEST_VERSION).contains(&version) {
        migrate(conn, version).await?;
    } else if version < ANCHOR_VERSION {
        return Err(AppError::Database {
            message: format!(
                "this profile was made by a version of Eidola from before v0.1.0 \
                 (schema v{version}), and this one cannot upgrade it. Nothing in it \
                 was changed. To start a new profile, move eidola.db and the files \
                 named after it out of the data directory \
                 (on macOS, ~/Library/Application Support/eidola)."
            ),
        });
    } else if version > LATEST_VERSION {
        return Err(AppError::Database {
            message: format!(
                "your local Eidola database is from a newer build of Eidola \
                 (schema v{version}; this build reads up to v{LATEST_VERSION}). \
                 Update Eidola to open it."
            ),
        });
    }

    // The idempotent defaults exist on every database — fresh, migrated and
    // already-current alike. They simply run on every open.
    ensure_default_backends(conn).await?;
    ensure_default_participants(conn).await?;

    Ok(())
}

/// The version of a database that [`initialize`] will migrate, or `None` when
/// it will not.
async fn version_to_migrate(conn: &Connection) -> Result<Option<i64>, AppError> {
    let version = get_user_version(conn).await?;
    Ok((ANCHOR_VERSION..LATEST_VERSION)
        .contains(&version)
        .then_some(version))
}

/// Bring a database at `version` up to [`LATEST_VERSION`].
async fn migrate(conn: &Connection, version: i64) -> Result<(), AppError> {
    run_migrations(
        conn,
        version,
        &MIGRATIONS[(version - ANCHOR_VERSION) as usize..],
    )
    .await
}

/// Apply `migrations`, the first of which takes the database on from
/// `version`, in one transaction with the version they reach. A database is
/// therefore only ever at a version some build was made at, and one that
/// fails leaves it as that build wrote it. Foreign keys are off while they
/// run, as SQLite's procedure for rebuilding a table asks (a rebuilt table is
/// dropped while others still reference it), and back on after.
async fn run_migrations(
    conn: &Connection,
    version: i64,
    migrations: &[&str],
) -> Result<(), AppError> {
    let reached = version + migrations.len() as i64;
    conn.execute("PRAGMA foreign_keys = OFF", ())
        .await
        .map_err(AppError::db)?;
    let migrated = apply_schema(conn, migrations, reached).await;
    conn.execute("PRAGMA foreign_keys = ON", ())
        .await
        .map_err(AppError::db)?;
    migrated.map_err(|e| AppError::Database {
        message: format!(
            "upgrading your profile from schema v{version} to v{reached} failed, and it was \
             left as it was: {e}"
        ),
    })
}

/// Run `batches` and stamp `version` in one transaction.
async fn apply_schema(
    conn: &Connection,
    batches: &[&str],
    version: i64,
) -> Result<(), turso::Error> {
    conn.execute("BEGIN IMMEDIATE", ()).await?;
    let applied = async {
        for sql in batches {
            conn.execute_batch(sql).await?;
        }
        conn.execute(&format!("PRAGMA user_version = {version}"), ())
            .await?;
        conn.execute("COMMIT", ()).await?;
        Ok(())
    }
    .await;
    if applied.is_err() {
        let _ = conn.execute("ROLLBACK", ()).await;
    }
    applied
}

/// Seed the shared human "User" participant and the "Default" space template
/// (with its single agent participant) if missing. Runs on every open.
///
/// **A seed makes a *fresh* database usable; it never re-asserts state over a
/// user's later edits.** The distinction a seed must draw is "this row has
/// never existed" vs. "the user removed it", and `INSERT OR IGNORE` on a
/// well-known id only draws it for rows nothing can hard-delete. That holds for
/// the globals and the template row itself — participants soft-remove, spaces
/// leave by reference, and the built-in template refuses removal, so the row
/// always survives and the re-seed is a genuine no-op.
///
/// It did **not** hold for the template's owned agent: `update_template`
/// replaces a template's owned participants wholesale (hard delete + re-insert
/// with fresh ids), so after *any* save to the Default template — a removal, an
/// addition, even a plain rename — nothing sat at the well-known id and the
/// next open injected the seeded agent back into the template, and from there
/// into every new space. So that row is seeded **only in the same
/// call that creates the template**: after the first open there is no path here
/// that can touch a template's participants at all, which makes the
/// re-injection unrepresentable rather than guarded.
///
/// (Backfilling an existing database is a migration's job ([`MIGRATIONS`]),
/// never a seed's.)
///
/// **Partial-seed safety.** `conn.execute` autocommits, so a process exit
/// between two seed writes leaves the earlier one committed. Every seed here is
/// independently keyed on its own well-known id and therefore self-heals on the
/// next open — *except* the template + agent pair, whose second row is keyed on
/// the first's creation. That group, and only that group, is written in one
/// transaction ([`ensure_default_template_tx`]).
async fn ensure_default_participants(conn: &Connection) -> Result<(), AppError> {
    let now = crate::now_ms();

    // The one shared human "User" — a GLOBAL participant, referenced into every
    // instantiated space (instantiate_template ensures the reference).
    conn.execute(
        "INSERT OR IGNORE INTO participant \
         (id, scope, kind, label, notify_policy, role, created_at) \
         VALUES (?1, 'global', 'human', 'User', 'explicit', 'owner', ?2)",
        (
            Value::Text(HUMAN_PARTICIPANT_ID.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;

    // Eidola itself, for the actions it writes on its own behalf (branch
    // summaries). Global, but referenced into no space — see the const.
    conn.execute(
        "INSERT OR IGNORE INTO participant \
         (id, scope, kind, label, notify_policy, role, created_at) \
         VALUES (?1, 'global', 'system', 'Eidola', 'explicit', 'observer', ?2)",
        (
            Value::Text(SYSTEM_PARTICIPANT_ID.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;

    // The "Default" template and its agent — created together or not at all.
    ensure_default_template_tx(conn, now).await
}

/// Create the "Default" template **and** its owned agent, atomically.
///
/// The two rows are one unit because the second is keyed on the first's
/// *creation*, and `conn.execute` autocommits: without a transaction, a process
/// exit (or a failing second write) between them would commit the template row
/// alone and consume the creation signal — every later open would then see zero
/// changes and skip the agent seed **permanently**, leaving new spaces with no
/// assistant.
///
/// It is a transaction rather than a repair heuristic on purpose. The
/// post-crash state ("template row, no owned agents, no user edits") is
/// **indistinguishable** from a user who deliberately emptied the template, so
/// any code that repaired it would resurrect exactly what
/// [`ensure_default_participants`] exists to stop. Rolling back makes the state
/// unrepresentable instead: there is nothing to detect, so nothing to
/// misinterpret, and the seed simply stays retryable on the next open.
async fn ensure_default_template_tx(conn: &Connection, now: i64) -> Result<(), AppError> {
    write_tx(conn, ensure_default_template_tx_body(conn, now)).await
}

async fn ensure_default_template_tx_body(conn: &Connection, now: i64) -> Result<(), AppError> {
    // The template row (must exist before its owned agent's owner FK resolves).
    // The rows-changed count is the creation signal: 0 means the template was
    // already here, and everything about it from that moment on is the user's.
    let template_created = conn
        .execute(
            "INSERT OR IGNORE INTO space_template \
             (id, title, cascade_limit, created_at) \
             VALUES (?1, 'Default', 4, ?2)",
            (
                Value::Text(crate::config::DEFAULT_TEMPLATE_ID.to_string()),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?
        > 0;
    if !template_created {
        return Ok(());
    }

    // …owning a single template-scoped agent participant (label from the
    // model's friendly name, model = the compiled DEFAULT_MODEL, a generic
    // prompt, notify 'human') — written once, with the template, and never
    // again. See `ensure_default_participants`.
    conn.execute(
        "INSERT INTO participant \
         (id, scope, owner_template_id, kind, label, model_ref, system_prompt, \
          notify_policy, role, created_at) \
         VALUES (?1, 'template', ?2, 'agent', ?3, ?4, ?5, 'human', 'member', ?6)",
        (
            Value::Text(DEFAULT_TEMPLATE_AGENT_ID.to_string()),
            Value::Text(crate::config::DEFAULT_TEMPLATE_ID.to_string()),
            Value::Text(default_agent_label(crate::config::DEFAULT_MODEL)),
            Value::Text(crate::config::DEFAULT_MODEL.to_string()),
            Value::Text(DEFAULT_AGENT_SYSTEM_PROMPT.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;

    Ok(())
}

/// Insert the `eidola` and `local` singleton backend rows if they are
/// missing. Runs on every open (idempotent), so both the fresh-install and
/// migration paths — and any database from before backends existed — end up
/// with them. Never overwrites: a user's enabled/display choices persist. The
/// seed-vs-user-edit hazard [`ensure_default_participants`] documents cannot
/// arise here — a singleton backend is enable/disable only, never removable, so
/// an absent row really is a fresh database.
async fn ensure_default_backends(conn: &Connection) -> Result<(), AppError> {
    let now = crate::now_ms();
    conn.execute(
        "INSERT OR IGNORE INTO backend \
         (id, kind, display_name, enabled, transport, role, created_at, updated_at) \
         VALUES ('eidola', 'eidola', 'Eidola', 1, 'default', 'gateway', ?1, ?1)",
        (Value::Integer(now),),
    )
    .await
    .map_err(AppError::db)?;
    conn.execute(
        "INSERT OR IGNORE INTO backend (id, kind, display_name, enabled, created_at, updated_at) \
         VALUES ('local', 'local', 'Local', 1, ?1, ?1)",
        (Value::Integer(now),),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

async fn get_user_version(conn: &Connection) -> Result<i64, AppError> {
    let mut stmt = conn
        .prepare("PRAGMA user_version")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let row = rows
        .next()
        .await
        .map_err(AppError::db)?
        .ok_or_else(|| AppError::Database {
            message: "no user_version row".into(),
        })?;
    row.get::<i64>(0).map_err(AppError::db)
}

#[cfg(any(test, feature = "test-support"))]
async fn set_user_version(conn: &Connection, version: i64) -> Result<(), AppError> {
    conn.execute(&format!("PRAGMA user_version = {version}"), ())
        .await
        .map_err(AppError::db)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Layer 0 — Wallet: Issuer key operations
// ---------------------------------------------------------------------------

/// The local lifecycle deadlines of one issuer key, both ms since epoch (see
/// the `issuer_key` table in `schema.sql`): `spend_until` is the last instant a
/// new spend may begin under the key, `accept_until` the server's own
/// acceptance deadline, until which an in-flight spend stays recoverable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IssuerKeyDeadlines {
    pub spend_until: i64,
    pub accept_until: i64,
}

#[allow(clippy::too_many_arguments)]
pub async fn upsert_issuer_key(
    conn: &Connection,
    backend_id: &str,
    id: &str,
    params_hash: &str,
    public_key_data: &[u8],
    params_data: &[u8],
    deadlines: IssuerKeyDeadlines,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT OR IGNORE INTO issuer_key \
             (backend_id, id, params_hash, public_key_data, params_data, spend_until, \
              accept_until, created_at) \
         VALUES (?8, ?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        (
            Value::Text(id.to_string()),
            Value::Text(params_hash.to_string()),
            Value::Blob(public_key_data.to_vec()),
            Value::Blob(params_data.to_vec()),
            Value::Integer(deadlines.spend_until),
            Value::Integer(deadlines.accept_until),
            Value::Integer(created_at),
            Value::Text(backend_id.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to upsert issuer key: {e}"),
    })?;
    Ok(())
}

/// What the per-epoch key record says about one listed key
/// ([`pin_issuer_key_epoch`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedIssuerKey {
    /// The key recorded for the epoch: the first one seen for it.
    pub key_id: String,
    /// Another epoch this same key is recorded for, if any. An honest server
    /// has a distinct key for every epoch.
    pub also_recorded_for: Option<u64>,
}

/// Record `issuer_key_id` as the key for `epoch` of `separator` at `scope` (the
/// base URL `backend_id` resolved to) unless one is already recorded, and say
/// what the record holds either way: the key recorded for the epoch (the first
/// key seen for an epoch is the one that stands; see the `issuer_key_epoch`
/// table), and any other epoch of the separator the same key is recorded for.
/// The separator's epochs before `oldest_kept` are pruned in the same
/// transaction; another separator numbers its epochs by its own calendar.
#[allow(clippy::too_many_arguments)]
pub async fn pin_issuer_key_epoch(
    conn: &Connection,
    backend_id: &str,
    scope: &str,
    separator: &str,
    epoch: u64,
    issuer_key_id: &str,
    oldest_kept: u64,
    now: i64,
) -> Result<PinnedIssuerKey, AppError> {
    let epoch = i64::try_from(epoch).map_err(|_| AppError::Credential {
        message: "issuer epoch out of range".into(),
    })?;
    let oldest = i64::try_from(oldest_kept).unwrap_or(i64::MAX);
    write_tx(
        conn,
        pin_issuer_key_epoch_body(
            conn,
            backend_id,
            scope,
            separator,
            epoch,
            issuer_key_id,
            oldest,
            now,
        ),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn pin_issuer_key_epoch_body(
    conn: &Connection,
    backend_id: &str,
    scope: &str,
    separator: &str,
    epoch: i64,
    issuer_key_id: &str,
    oldest: i64,
    now: i64,
) -> Result<PinnedIssuerKey, AppError> {
    let backend = || Value::Text(backend_id.to_string());
    conn.execute(
        "DELETE FROM issuer_key_epoch \
         WHERE backend_id = ?3 AND scope = ?1 AND epoch < ?2 AND domain_separator = ?4",
        (
            Value::Text(scope.to_string()),
            Value::Integer(oldest),
            backend(),
            Value::Text(separator.to_string()),
        ),
    )
    .await
    .map_err(AppError::db)?;
    conn.execute(
        "INSERT OR IGNORE INTO issuer_key_epoch \
             (backend_id, scope, epoch, issuer_key_id, first_seen, domain_separator) \
         VALUES (?5, ?1, ?2, ?3, ?4, ?6)",
        (
            Value::Text(scope.to_string()),
            Value::Integer(epoch),
            Value::Text(issuer_key_id.to_string()),
            Value::Integer(now),
            backend(),
            Value::Text(separator.to_string()),
        ),
    )
    .await
    .map_err(AppError::db)?;
    let mut rows = conn
        .query(
            "SELECT issuer_key_id FROM issuer_key_epoch \
             WHERE backend_id = ?3 AND scope = ?1 AND epoch = ?2 \
               AND domain_separator = ?4",
            (
                Value::Text(scope.to_string()),
                Value::Integer(epoch),
                backend(),
                Value::Text(separator.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    let key_id = match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<String>(0).map_err(AppError::db)?,
        None => {
            return Err(AppError::Database {
                message: "issuer key epoch record vanished".into(),
            });
        }
    };
    drop(rows);
    let mut rows = conn
        .query(
            "SELECT epoch FROM issuer_key_epoch \
             WHERE backend_id = ?4 AND scope = ?1 AND issuer_key_id = ?2 AND epoch != ?3 \
               AND domain_separator = ?5 \
             ORDER BY epoch LIMIT 1",
            (
                Value::Text(scope.to_string()),
                Value::Text(issuer_key_id.to_string()),
                Value::Integer(epoch),
                backend(),
                Value::Text(separator.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    let also_recorded_for = match rows.next().await.map_err(AppError::db)? {
        Some(row) => u64::try_from(row.get::<i64>(0).map_err(AppError::db)?).ok(),
        None => None,
    };
    Ok(PinnedIssuerKey {
        key_id,
        also_recorded_for,
    })
}

// ---------------------------------------------------------------------------
// Layer 0 — Wallet: Pre-credential operations
// ---------------------------------------------------------------------------

/// What an issuance's pre-credential row records, written before the request
/// is first sent (see the `pre_credential` table).
pub struct PreIssuanceRecord<'a> {
    pub id: &'a str,
    /// The Eidola backend the issuance is asked of.
    pub backend_id: &'a str,
    pub issuer_key_id: &'a str,
    /// The CBOR `PreIssuance` (the client's secret issuance state).
    pub data: &'a [u8],
    pub credits: i64,
    pub idempotency_key: &'a [u8; 32],
    /// The CBOR `IssuanceRequest` exactly as it is sent.
    pub issuance_request: &'a [u8],
    pub account_id: &'a str,
    pub created_at: i64,
}

pub async fn insert_pre_credential_issuance(
    conn: &Connection,
    record: &PreIssuanceRecord<'_>,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO pre_credential (id, backend_id, type, credential_nonce, issuer_key_id, \
         data, credits, spend_amount, idempotency_key, issuance_request, account_id, created_at) \
         VALUES (?1, ?9, 'issuance', NULL, ?2, ?3, ?4, NULL, ?5, ?6, ?7, ?8)",
        (
            Value::Text(record.id.to_string()),
            Value::Text(record.issuer_key_id.to_string()),
            Value::Blob(record.data.to_vec()),
            Value::Integer(record.credits),
            Value::Blob(record.idempotency_key.to_vec()),
            Value::Blob(record.issuance_request.to_vec()),
            Value::Text(record.account_id.to_string()),
            Value::Integer(record.created_at),
            Value::Text(record.backend_id.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert pre_credential: {e}"),
    })?;
    Ok(())
}

/// An issuance whose response never landed: its pre-credential row has no
/// credential, was not abandoned, and its key still lets a new spend begin.
pub struct PendingIssuance {
    pub id: String,
    pub issuer_key_id: String,
    pub data: Vec<u8>,
    pub credits: i64,
    pub idempotency_key: Vec<u8>,
    pub issuance_request: Vec<u8>,
    pub account_id: String,
    pub created_at: i64,
    pub public_key_data: Vec<u8>,
}

/// Every [`PendingIssuance`] of `backend_id`'s at `now`, oldest first.
pub async fn list_pending_issuances(
    conn: &Connection,
    backend_id: &str,
    now: i64,
) -> Result<Vec<PendingIssuance>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT pc.id, pc.issuer_key_id, pc.data, pc.credits, pc.idempotency_key, \
             pc.issuance_request, pc.account_id, pc.created_at, ik.public_key_data \
             FROM pre_credential pc \
             JOIN issuer_key ik ON ik.backend_id = pc.backend_id AND ik.id = pc.issuer_key_id \
             WHERE pc.backend_id = ?2 \
               AND pc.type = 'issuance' \
               AND pc.abandoned_at IS NULL \
               AND ik.spend_until > ?1 \
               AND NOT EXISTS (SELECT 1 FROM credential c WHERE c.pre_credential_id = pc.id) \
             ORDER BY pc.created_at",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Integer(now), Value::Text(backend_id.to_string())))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(PendingIssuance {
            id: row.get::<String>(0).map_err(AppError::db)?,
            issuer_key_id: row.get::<String>(1).map_err(AppError::db)?,
            data: row.get::<Vec<u8>>(2).map_err(AppError::db)?,
            credits: row.get::<i64>(3).map_err(AppError::db)?,
            idempotency_key: row.get::<Vec<u8>>(4).map_err(AppError::db)?,
            issuance_request: row.get::<Vec<u8>>(5).map_err(AppError::db)?,
            account_id: row.get::<String>(6).map_err(AppError::db)?,
            created_at: row.get::<i64>(7).map_err(AppError::db)?,
            public_key_data: row.get::<Vec<u8>>(8).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// Release the holds of a request that **never left**: delete each input's
/// spend row (`pre_credential`, type `refund`) that has no successor yet, so
/// its credential reads `active` again. Only for a request the transport
/// proved was never written to any connection — then no server saw its spend
/// proof or the nullifier it reveals, and the credential is as it was before
/// the spend began. All inputs in one transaction. Returns how many were
/// released.
pub async fn release_unsent_spend(conn: &Connection, ids: &[String]) -> Result<usize, AppError> {
    write_tx(conn, async {
        let mut n = 0;
        for id in ids {
            n += conn
                .execute(
                    "DELETE FROM pre_credential WHERE id = ?1 AND type = 'refund' \
                     AND NOT EXISTS (SELECT 1 FROM credential c \
                                     WHERE c.pre_credential_id = pre_credential.id)",
                    (Value::Text(id.clone()),),
                )
                .await
                .map_err(AppError::db)? as usize;
        }
        Ok::<usize, AppError>(n)
    })
    .await
}

/// Mark an issuance the server answered as debiting nothing, so recovery
/// stops asking for it. Idempotent.
pub async fn abandon_pre_credential_issuance(
    conn: &Connection,
    id: &str,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "UPDATE pre_credential SET abandoned_at = ?2 \
         WHERE id = ?1 AND type = 'issuance' AND abandoned_at IS NULL",
        (Value::Text(id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to abandon pre_credential: {e}"),
    })?;
    Ok(())
}

/// The issuer key this client recorded for `epoch` of `separator` at
/// `backend_id` under `scope` (the server's base URL), if it has seen one: what the server
/// listed first for that epoch.
pub async fn issuer_key_for_epoch(
    conn: &Connection,
    backend_id: &str,
    scope: &str,
    separator: &str,
    epoch: u64,
) -> Result<Option<String>, AppError> {
    let Ok(epoch) = i64::try_from(epoch) else {
        return Ok(None);
    };
    let mut stmt = conn
        .prepare(
            "SELECT issuer_key_id FROM issuer_key_epoch \
             WHERE backend_id = ?3 AND scope = ?1 AND epoch = ?2 \
               AND domain_separator = ?4",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(scope.to_string()),
            Value::Integer(epoch),
            Value::Text(backend_id.to_string()),
            Value::Text(separator.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
        None => Ok(None),
    }
}

/// How many issuances `account_id` has made at `backend_id` under
/// `issuer_key_id` and not abandoned: those that landed and those whose
/// response is still pending.
pub async fn issuances_under_key(
    conn: &Connection,
    backend_id: &str,
    account_id: &str,
    issuer_key_id: &str,
) -> Result<i64, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT COUNT(*) FROM pre_credential \
             WHERE type = 'issuance' AND abandoned_at IS NULL \
               AND backend_id = ?3 AND account_id = ?1 AND issuer_key_id = ?2",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(account_id.to_string()),
            Value::Text(issuer_key_id.to_string()),
            Value::Text(backend_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<i64>(0).map_err(AppError::db),
        None => Ok(0),
    }
}

/// Whether this profile has asked for an issuance from `account_id` at
/// `backend_id` that was not abandoned: one answered, or one still waiting
/// for its answer.
pub async fn has_issuance(
    conn: &Connection,
    backend_id: &str,
    account_id: &str,
) -> Result<bool, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT 1 FROM pre_credential \
             WHERE type = 'issuance' AND abandoned_at IS NULL \
               AND backend_id = ?2 AND account_id = ?1 LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(account_id.to_string()),
            Value::Text(backend_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

/// The credits `backend_id`'s wallet can still spend at `now` from
/// credentials whose key lets a spend begin until at least `horizon_until`:
/// every active
/// credential's balance, plus what an in-flight spend's successor is worth at
/// least (its balance less the charge held). A credential about to lapse is
/// left out, since it cannot carry the next few days' spending.
pub async fn spendable_credits_until(
    conn: &Connection,
    backend_id: &str,
    now: i64,
    horizon_until: i64,
) -> Result<i64, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT COALESCE(SUM(CASE \
                 WHEN pc.id IS NULL THEN c.credits \
                 WHEN c_next.nonce IS NULL THEN MAX(c.credits - pc.spend_amount, 0) \
                 ELSE 0 END), 0) \
             FROM credential c \
             JOIN issuer_key ik ON ik.backend_id = c.backend_id AND ik.id = c.issuer_key_id \
             LEFT JOIN pre_credential pc \
                 ON pc.credential_nonce = c.nonce AND pc.type = 'refund' \
             LEFT JOIN credential c_next ON c_next.pre_credential_id = pc.id \
             WHERE c.backend_id = ?3 AND ik.spend_until > ?2 AND ik.accept_until > ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Integer(now),
            Value::Integer(horizon_until),
            Value::Text(backend_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<i64>(0).map_err(AppError::db),
        None => Ok(0),
    }
}

/// When `backend_id`'s wallet last began a spend (the newest spend
/// pre-credential), if it ever has.
pub async fn last_spend_at(conn: &Connection, backend_id: &str) -> Result<Option<i64>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT MAX(created_at) FROM pre_credential WHERE type = 'refund' AND backend_id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<Option<i64>>(0).map_err(AppError::db),
        None => Ok(None),
    }
}

/// One input of a request about to be sent: the spend's pending-refund row.
pub struct SpendInputRecord<'a> {
    /// The pre-credential id (UUIDv7) its successor will name.
    pub id: &'a str,
    pub credential_nonce: &'a str,
    pub issuer_key_id: &'a str,
    /// The encoded `PreRefund`.
    pub data: &'a [u8],
    /// The input's share.
    pub spend_amount: i64,
    pub spend_proof_data: &'a [u8],
}

/// Mark every input of one request to `backend_id` `spending`, **together**:
/// one write transaction inserting the request's `spend_group` and each
/// input's pending-refund row under it, so a crash cannot leave one input
/// marked and another not, and the request's inputs are taken at one instant.
/// A credential already spending (`idx_one_spend_per_credential`) refuses the
/// whole write, and so does a credential of another backend: the group names
/// the backend, and every input's foreign keys carry it through the spent
/// credential and its issuer key.
pub async fn insert_spend_inputs(
    conn: &Connection,
    backend_id: &str,
    spend_group: &str,
    inputs: &[SpendInputRecord<'_>],
    created_at: i64,
) -> Result<(), AppError> {
    write_tx(conn, async {
        conn.execute(
            "INSERT INTO spend_group (id, backend_id, created_at) VALUES (?1, ?2, ?3)",
            (
                Value::Text(spend_group.to_string()),
                Value::Text(backend_id.to_string()),
                Value::Integer(created_at),
            ),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to insert spend group: {e}"),
        })?;
        for input in inputs {
            conn.execute(
                "INSERT INTO pre_credential (id, backend_id, type, credential_nonce, \
                     issuer_key_id, data, credits, spend_amount, spend_proof_data, spend_group, \
                     created_at) \
                 VALUES (?1, ?9, 'refund', ?2, ?3, ?4, NULL, ?5, ?6, ?7, ?8)",
                (
                    Value::Text(input.id.to_string()),
                    Value::Text(input.credential_nonce.to_string()),
                    Value::Text(input.issuer_key_id.to_string()),
                    Value::Blob(input.data.to_vec()),
                    Value::Integer(input.spend_amount),
                    Value::Blob(input.spend_proof_data.to_vec()),
                    Value::Text(spend_group.to_string()),
                    Value::Integer(created_at),
                    Value::Text(backend_id.to_string()),
                ),
            )
            .await
            .map_err(|e| AppError::Database {
                message: format!("failed to insert refund pre_credential: {e}"),
            })?;
        }
        Ok(())
    })
    .await
}

/// One spend of one credential, its own request's only input.
#[allow(clippy::too_many_arguments)]
pub async fn insert_pre_credential_refund(
    conn: &Connection,
    backend_id: &str,
    id: &str,
    credential_nonce: &str,
    issuer_key_id: &str,
    data: &[u8],
    spend_amount: i64,
    spend_proof_data: &[u8],
    created_at: i64,
) -> Result<(), AppError> {
    insert_spend_inputs(
        conn,
        backend_id,
        id,
        &[SpendInputRecord {
            id,
            credential_nonce,
            issuer_key_id,
            data,
            spend_amount,
            spend_proof_data,
        }],
        created_at,
    )
    .await
}

// ---------------------------------------------------------------------------
// Layer 0 — Wallet: Credential operations
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub async fn insert_credential(
    conn: &Connection,
    nonce: &str,
    pre_credential_id: &str,
    issuer_key_id: &str,
    data: &[u8],
    credits: i64,
    generation: i64,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        // The backend is the pre-credential's, read in the insert itself, so
        // a credential is always stored under the backend that issued it.
        "INSERT INTO credential \
             (nonce, backend_id, pre_credential_id, issuer_key_id, data, credits, generation, \
              created_at) \
         VALUES (?1, (SELECT backend_id FROM pre_credential WHERE id = ?2), ?2, ?3, ?4, ?5, ?6, \
                 ?7)",
        (
            Value::Text(nonce.to_string()),
            Value::Text(pre_credential_id.to_string()),
            Value::Text(issuer_key_id.to_string()),
            Value::Blob(data.to_vec()),
            Value::Integer(credits),
            Value::Integer(generation),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert credential: {e}"),
    })?;
    Ok(())
}

pub struct SpendableCredential {
    pub nonce: String,
    pub issuer_key_id: String,
    pub data: Vec<u8>,
    pub credits: i64,
    pub generation: i64,
    pub public_key_data: Vec<u8>,
}

/// Every credential of `backend_id`'s a spend may begin from now, with
/// anything in it, in the
/// order inputs are chosen from (`docs/anonymous-credits.md` → Spending several tokens in one request): its
/// key's `accept_until` ascending (the soonest-lapsing value first), then
/// balance ascending, then nonce (the nullifier's bytes, as hex, so text
/// order is byte order). Every element of the order is public or random, so
/// the order discloses nothing a request does not already show.
pub async fn spendable_credentials(
    conn: &Connection,
    backend_id: &str,
) -> Result<Vec<SpendableCredential>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT c.nonce, c.issuer_key_id, c.data, c.credits, c.generation, ik.public_key_data \
             FROM credential_lifecycle cl \
             JOIN credential c ON c.nonce = cl.nonce \
             JOIN issuer_key ik ON ik.backend_id = c.backend_id AND ik.id = c.issuer_key_id \
             WHERE c.backend_id = ?1 AND cl.state = 'active' AND c.credits > 0 \
             ORDER BY ik.accept_until ASC, c.credits ASC, c.nonce ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(SpendableCredential {
            nonce: row.get::<String>(0).map_err(AppError::db)?,
            issuer_key_id: row.get::<String>(1).map_err(AppError::db)?,
            data: row.get::<Vec<u8>>(2).map_err(AppError::db)?,
            credits: row.get::<i64>(3).map_err(AppError::db)?,
            generation: row.get::<i64>(4).map_err(AppError::db)?,
            public_key_data: row.get::<Vec<u8>>(5).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

pub struct CredentialRow {
    pub nonce: String,
    pub credits: i64,
    pub generation: i64,
    pub created_at: i64,
    pub state: String,
}

pub async fn list_active_credentials(
    conn: &Connection,
    backend_id: &str,
) -> Result<Vec<CredentialRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT nonce, credits, generation, created_at, state \
             FROM credential_lifecycle WHERE state = 'active' AND backend_id = ?1 \
             ORDER BY created_at",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(CredentialRow {
            nonce: row.get::<String>(0).map_err(AppError::db)?,
            credits: row.get::<i64>(1).map_err(AppError::db)?,
            generation: row.get::<i64>(2).map_err(AppError::db)?,
            created_at: row.get::<i64>(3).map_err(AppError::db)?,
            state: row.get::<String>(4).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

pub struct SpendingCredentialRow {
    pub nonce: String,
    pub credits: i64,
    pub generation: i64,
    pub created_at: i64,
    pub spend_amount: i64,
    pub pre_credential_id: String,
    pub pre_refund_data: Vec<u8>,
    pub spend_proof_data: Vec<u8>,
    pub issuer_key_id: String,
    pub public_key_data: Vec<u8>,
    /// The spent key's `spend_until` (ms): past it, nothing waits for a
    /// final refund.
    pub spend_until: i64,
}

/// Every credential of `backend_id`'s with a spend in flight.
pub async fn list_spending_credentials(
    conn: &Connection,
    backend_id: &str,
) -> Result<Vec<SpendingCredentialRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT c.nonce, c.credits, c.generation, c.created_at, \
                    pc.spend_amount, pc.id, pc.data, pc.spend_proof_data, \
                    pc.issuer_key_id, ik.public_key_data, ik.spend_until \
             FROM credential_lifecycle cl \
             JOIN credential c ON c.nonce = cl.nonce \
             JOIN pre_credential pc ON pc.credential_nonce = c.nonce AND pc.type = 'refund' \
             JOIN issuer_key ik ON ik.backend_id = pc.backend_id AND ik.id = pc.issuer_key_id \
             WHERE c.backend_id = ?1 AND cl.state = 'spending' \
             ORDER BY c.created_at",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(SpendingCredentialRow {
            nonce: row.get::<String>(0).map_err(AppError::db)?,
            credits: row.get::<i64>(1).map_err(AppError::db)?,
            generation: row.get::<i64>(2).map_err(AppError::db)?,
            created_at: row.get::<i64>(3).map_err(AppError::db)?,
            spend_amount: row.get::<i64>(4).map_err(AppError::db)?,
            pre_credential_id: row.get::<String>(5).map_err(AppError::db)?,
            pre_refund_data: row.get::<Vec<u8>>(6).map_err(AppError::db)?,
            spend_proof_data: row.get::<Vec<u8>>(7).map_err(AppError::db)?,
            issuer_key_id: row.get::<String>(8).map_err(AppError::db)?,
            public_key_data: row.get::<Vec<u8>>(9).map_err(AppError::db)?,
            spend_until: row.get::<i64>(10).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// Layer 1 — Transport: Provider operations
// ---------------------------------------------------------------------------

pub async fn ensure_provider(
    conn: &Connection,
    name: &str,
    kind: &str,
    created_at: i64,
) -> Result<String, AppError> {
    let mut stmt = conn
        .prepare("SELECT id FROM provider WHERE name = ?1 AND kind = ?2 LIMIT 1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(name.to_string()), Value::Text(kind.to_string())))
        .await
        .map_err(AppError::db)?;
    if let Some(row) = rows.next().await.map_err(AppError::db)? {
        return row.get::<String>(0).map_err(AppError::db);
    }
    drop(rows);
    drop(stmt);

    let id = uuid::Uuid::now_v7().to_string();
    conn.execute(
        "INSERT INTO provider (id, name, kind, created_at) VALUES (?1, ?2, ?3, ?4)",
        (
            Value::Text(id.clone()),
            Value::Text(name.to_string()),
            Value::Text(kind.to_string()),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert provider: {e}"),
    })?;
    Ok(id)
}

// ---------------------------------------------------------------------------
// Layer 1 — Backends: configured inference destinations
// ---------------------------------------------------------------------------

/// One row of the `backend` table. `model_overrides` stays the raw JSON
/// text here; `backends::BackendInfo` parses it for consumers.
#[derive(Clone, Debug)]
pub struct BackendRow {
    pub id: String,
    pub kind: String,
    pub display_name: String,
    pub enabled: bool,
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub model_overrides: Option<String>,
    /// `eidola` only: JSON array of enclave-measurement overrides; `None`
    /// = the single build measurement pinned in the trust root.
    pub trusted_measurements: Option<String>,
    /// `eidola` only: PEM ARK certificate override; `None` = vendor chain.
    pub hardware_root_ca: Option<String>,
    /// `eidola` only: PEM ASK certificate override; `None` = vendor chain.
    pub hardware_intermediate_ca: Option<String>,
    /// What its requests are carried over, as the column spells it
    /// (`crate::backends::TransportSetting`): `default`, `direct` or `tor`;
    /// always `direct` for a local engine.
    pub transport: String,
    /// An Eidola backend's role as the column spells it
    /// (`crate::backends::EidolaRole`): `gateway` or `engine`; `None` for
    /// every other kind.
    pub role: Option<String>,
    /// A direct engine's token, read **in the same statement as the row**
    /// (`BACKEND_COLUMNS`), so a request built from this row can only carry
    /// the token of the configuration it names. `None` for every other row,
    /// and for an engine with none set. Prints redacted.
    pub engine_token: Option<crate::backends::EngineToken>,
    pub created_at: i64,
    pub updated_at: i64,
    pub removed_at: Option<i64>,
}

fn backend_row_from(row: &turso::Row) -> Result<BackendRow, AppError> {
    Ok(BackendRow {
        id: row.get::<String>(0).map_err(AppError::db)?,
        kind: row.get::<String>(1).map_err(AppError::db)?,
        display_name: row.get::<String>(2).map_err(AppError::db)?,
        enabled: row.get::<i64>(3).map_err(AppError::db)? != 0,
        base_url: row.get::<Option<String>>(4).map_err(AppError::db)?,
        api_key: row.get::<Option<String>>(5).map_err(AppError::db)?,
        model_overrides: row.get::<Option<String>>(6).map_err(AppError::db)?,
        trusted_measurements: row.get::<Option<String>>(7).map_err(AppError::db)?,
        hardware_root_ca: row.get::<Option<String>>(8).map_err(AppError::db)?,
        hardware_intermediate_ca: row.get::<Option<String>>(9).map_err(AppError::db)?,
        created_at: row.get::<i64>(10).map_err(AppError::db)?,
        updated_at: row.get::<i64>(11).map_err(AppError::db)?,
        removed_at: row.get::<Option<i64>>(12).map_err(AppError::db)?,
        transport: row.get::<String>(13).map_err(AppError::db)?,
        role: row.get::<Option<String>>(14).map_err(AppError::db)?,
        engine_token: row
            .get::<Option<String>>(15)
            .map_err(AppError::db)?
            .map(crate::backends::EngineToken::stored),
    })
}

const BACKEND_COLUMNS: &str = "id, kind, display_name, enabled, base_url, api_key, \
     model_overrides, trusted_measurements, hardware_root_ca, hardware_intermediate_ca, \
     created_at, updated_at, removed_at, transport, role, \
     (SELECT token FROM backend_engine_token t WHERE t.backend_id = backend.id)";

/// List backends, soft-removed rows excluded. The built-ins first (the seeded
/// `eidola`, then `local`), then every added backend, Eidola gateways and
/// OpenAI-compatible ones alike, in creation order — the stable presentation
/// order both UIs use.
pub async fn list_backends(conn: &Connection) -> Result<Vec<BackendRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {BACKEND_COLUMNS} FROM backend WHERE removed_at IS NULL \
             ORDER BY CASE id WHEN 'eidola' THEN 0 WHEN 'local' THEN 1 ELSE 2 END, \
             created_at, id"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut backends = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        backends.push(backend_row_from(&row)?);
    }
    Ok(backends)
}

/// Fetch one backend by id — including soft-removed rows (callers decide
/// whether `removed_at` matters; the chat router treats removed as absent,
/// while `insert_backend` uses the row to revive).
pub async fn get_backend(conn: &Connection, id: &str) -> Result<Option<BackendRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {BACKEND_COLUMNS} FROM backend WHERE id = ?1"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(backend_row_from(&row)?)),
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Backend accounts (`backend_account`)
// ---------------------------------------------------------------------------

/// An Eidola backend's stored account: its credentials, when linked, and its
/// domain-separator override. The secret prints redacted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountRow {
    pub backend_id: String,
    pub credentials: Option<(String, crate::error::AccountSecret)>,
    pub domain_separator: Option<String>,
}

fn account_row(row: &turso::Row) -> Result<AccountRow, AppError> {
    let id = row.get::<Option<String>>(1).map_err(AppError::db)?;
    let secret = row.get::<Option<String>>(2).map_err(AppError::db)?;
    Ok(AccountRow {
        backend_id: row.get::<String>(0).map_err(AppError::db)?,
        credentials: match (id, secret) {
            (Some(id), Some(secret)) => Some((id, crate::error::AccountSecret::new(secret))),
            _ => None,
        },
        domain_separator: row.get::<Option<String>>(3).map_err(AppError::db)?,
    })
}

/// `backend_id`'s account row, if it has one.
pub async fn get_account(
    conn: &Connection,
    backend_id: &str,
) -> Result<Option<AccountRow>, AppError> {
    let mut rows = conn
        .query(
            "SELECT backend_id, account_id, account_secret, domain_separator \
             FROM backend_account WHERE backend_id = ?1",
            (Value::Text(backend_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(account_row(&row)?)),
        None => Ok(None),
    }
}

/// Every account row, by backend id.
pub async fn list_accounts(conn: &Connection) -> Result<Vec<AccountRow>, AppError> {
    let mut rows = conn
        .query(
            "SELECT backend_id, account_id, account_secret, domain_separator \
             FROM backend_account ORDER BY backend_id",
            (),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(account_row(&row)?);
    }
    Ok(out)
}

/// Link `account_id` / `secret` to `backend_id` **only where it holds no
/// account**: decided in the write itself, so an account linked by anyone
/// in between is never overwritten. Returns whether this call linked it. A
/// backend that is not an Eidola one cannot hold an account (the table's
/// foreign key refuses it).
pub async fn link_account(
    conn: &Connection,
    backend_id: &str,
    account_id: &str,
    secret: &str,
    now: i64,
) -> Result<bool, AppError> {
    write_tx(conn, async {
        conn.execute(
            "INSERT OR IGNORE INTO backend_account (backend_id, updated_at) VALUES (?1, ?2)",
            (Value::Text(backend_id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
        let changed = conn
            .execute(
                "UPDATE backend_account SET account_id = ?2, account_secret = ?3, updated_at = ?4 \
                 WHERE backend_id = ?1 AND account_id IS NULL",
                (
                    Value::Text(backend_id.to_string()),
                    Value::Text(account_id.to_string()),
                    Value::Text(secret.to_string()),
                    Value::Integer(now),
                ),
            )
            .await
            .map_err(AppError::db)?;
        Ok::<bool, AppError>(changed == 1)
    })
    .await
}

/// Unlink `backend_id`'s account. Returns whether one was linked.
pub async fn reset_account(
    conn: &Connection,
    backend_id: &str,
    now: i64,
) -> Result<bool, AppError> {
    let changed = conn
        .execute(
            "UPDATE backend_account SET account_id = NULL, account_secret = NULL, updated_at = ?2 \
             WHERE backend_id = ?1 AND account_id IS NOT NULL",
            (Value::Text(backend_id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(changed > 0)
}

/// Set (or, with `None`, clear back to the compiled-in one) the domain
/// separator `backend_id`'s issuer keys are checked under.
pub async fn set_domain_separator(
    conn: &Connection,
    backend_id: &str,
    separator: Option<&str>,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO backend_account (backend_id, domain_separator, updated_at) \
         VALUES (?1, ?2, ?3) \
         ON CONFLICT (backend_id) DO UPDATE SET \
             domain_separator = excluded.domain_separator, updated_at = excluded.updated_at",
        (
            Value::Text(backend_id.to_string()),
            separator.map_or(Value::Null, |s| Value::Text(s.to_string())),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// What `backend_id` holds that a removal must not lose without being told:
/// a linked account, and any wallet row it issued
/// ([`crate::backends::BackendHoldings`]). Every backend but an Eidola one
/// holds nothing, by the schema.
pub async fn backend_holdings(
    conn: &Connection,
    backend_id: &str,
) -> Result<crate::backends::BackendHoldings, AppError> {
    let mut rows = conn
        .query(
            "SELECT \
               EXISTS (SELECT 1 FROM backend_account \
                       WHERE backend_id = ?1 AND account_id IS NOT NULL), \
               (SELECT COALESCE(SUM(credits), 0) FROM credential_lifecycle \
                 WHERE backend_id = ?1 AND state = 'active'), \
               (SELECT COUNT(*) FROM credential_lifecycle \
                 WHERE backend_id = ?1 AND state = 'spending'), \
               (SELECT COUNT(*) FROM pre_credential pc \
                 WHERE pc.backend_id = ?1 AND pc.type = 'issuance' \
                   AND pc.abandoned_at IS NULL \
                   AND NOT EXISTS (SELECT 1 FROM credential c \
                                   WHERE c.pre_credential_id = pc.id)), \
               (SELECT COUNT(*) FROM pre_credential WHERE backend_id = ?1) \
                 + (SELECT COUNT(*) FROM credential WHERE backend_id = ?1)",
            (Value::Text(backend_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    let row = rows
        .next()
        .await
        .map_err(AppError::db)?
        .ok_or_else(|| AppError::Database {
            message: "no holdings row".into(),
        })?;
    Ok(crate::backends::BackendHoldings {
        account: row.get::<i64>(0).map_err(AppError::db)? != 0,
        active_credits: row.get::<i64>(1).map_err(AppError::db)?,
        spending: row.get::<i64>(2).map_err(AppError::db)?,
        pending_issuances: row.get::<i64>(3).map_err(AppError::db)?,
        wallet_rows: row.get::<i64>(4).map_err(AppError::db)?,
    })
}

/// Insert a new backend, or **revive** a soft-removed row with the same id
/// and kind (fully overwriting its configuration — forensic `request` rows
/// keep pointing at the same id, which is again a live backend of that
/// name). Fails if a live row already holds the id, and for a removed row of
/// another kind (a backend never changes kind: the schema's
/// `backend_kind_is_fixed`).
///
/// **A removed row that still holds an account or wallet rows is not handed
/// to a new configuration**: the account may be the only copy of its secret
/// and the credentials were issued by the gateway it named, so reviving the
/// row over them would make them the new configuration's without anyone
/// deciding so. That is [`AppError::BackendRestorable`]: the door back to
/// them is [`restore_backend`], which keeps the configuration they were made
/// under. A revival of a row that holds nothing starts afresh: an account row
/// left with only a domain-separator override goes with the old
/// configuration. Decided in one `BEGIN IMMEDIATE`.
pub async fn insert_backend(conn: &Connection, row: &BackendRow) -> Result<(), AppError> {
    write_tx(conn, insert_backend_body(conn, row)).await
}

async fn insert_backend_body(conn: &Connection, row: &BackendRow) -> Result<(), AppError> {
    if let Some(existing) = get_backend(conn, &row.id).await? {
        if existing.removed_at.is_none() {
            return Err(AppError::Config {
                message: format!("a backend named `{}` already exists", row.id),
            });
        }
        if existing.kind != row.kind {
            return Err(AppError::Config {
                message: format!(
                    "the backend named `{}` was a {} backend; an id never names another kind",
                    row.id, existing.kind
                ),
            });
        }
        if existing.role != row.role {
            return Err(AppError::Config {
                message: format!(
                    "the backend named `{}` was {}; an id never names another role",
                    row.id,
                    match existing.role.as_deref() {
                        Some("engine") => "a direct engine",
                        _ => "a gateway",
                    }
                ),
            });
        }
        let holdings = backend_holdings(conn, &row.id).await?;
        if holdings.holds_anything() {
            return Err(AppError::BackendRestorable {
                backend: row.id.clone(),
                holdings,
            });
        }
        conn.execute(
            "DELETE FROM backend_account WHERE backend_id = ?1 AND account_id IS NULL",
            (Value::Text(row.id.clone()),),
        )
        .await
        .map_err(AppError::db)?;
        // A token was issued for the configuration that is being replaced.
        conn.execute(
            "DELETE FROM backend_engine_token WHERE backend_id = ?1",
            (Value::Text(row.id.clone()),),
        )
        .await
        .map_err(AppError::db)?;
        conn.execute(
            "UPDATE backend SET kind = ?2, display_name = ?3, enabled = ?4, base_url = ?5, \
             api_key = ?6, model_overrides = ?7, trusted_measurements = ?8, \
             hardware_root_ca = ?9, hardware_intermediate_ca = ?10, updated_at = ?11, \
             transport = ?12, removed_at = NULL WHERE id = ?1",
            (
                Value::Text(row.id.clone()),
                Value::Text(row.kind.clone()),
                Value::Text(row.display_name.clone()),
                Value::Integer(row.enabled as i64),
                opt_text(&row.base_url),
                opt_text(&row.api_key),
                opt_text(&row.model_overrides),
                opt_text(&row.trusted_measurements),
                opt_text(&row.hardware_root_ca),
                opt_text(&row.hardware_intermediate_ca),
                Value::Integer(row.updated_at),
                Value::Text(row.transport.clone()),
            ),
        )
        .await
        .map_err(AppError::db)?;
        return Ok(());
    }
    conn.execute(
        "INSERT INTO backend (id, kind, display_name, enabled, base_url, api_key, \
         model_overrides, trusted_measurements, hardware_root_ca, hardware_intermediate_ca, \
         created_at, updated_at, transport, role) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        (
            Value::Text(row.id.clone()),
            Value::Text(row.kind.clone()),
            Value::Text(row.display_name.clone()),
            Value::Integer(row.enabled as i64),
            opt_text(&row.base_url),
            opt_text(&row.api_key),
            opt_text(&row.model_overrides),
            opt_text(&row.trusted_measurements),
            opt_text(&row.hardware_root_ca),
            opt_text(&row.hardware_intermediate_ca),
            Value::Integer(row.created_at),
            Value::Integer(row.updated_at),
            Value::Text(row.transport.clone()),
            opt_text(&row.role),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Direct engines' tokens (`backend_engine_token`)
// ---------------------------------------------------------------------------

/// Set (`Some`) or clear (`None`) `backend_id`'s engine token. A backend
/// that is not a direct engine is refused by the foreign key.
pub async fn set_engine_token(
    conn: &Connection,
    backend_id: &str,
    token: Option<&crate::backends::EngineToken>,
    now: i64,
) -> Result<(), AppError> {
    match token {
        Some(token) => conn
            .execute(
                "INSERT INTO backend_engine_token (backend_id, token, updated_at) \
                 VALUES (?1, ?2, ?3) \
                 ON CONFLICT (backend_id) DO UPDATE SET \
                     token = excluded.token, updated_at = excluded.updated_at",
                (
                    Value::Text(backend_id.to_string()),
                    Value::Text(token.expose().to_string()),
                    Value::Integer(now),
                ),
            )
            .await
            .map_err(AppError::db)?,
        None => conn
            .execute(
                "DELETE FROM backend_engine_token WHERE backend_id = ?1",
                (Value::Text(backend_id.to_string()),),
            )
            .await
            .map_err(AppError::db)?,
    };
    Ok(())
}

/// Flip a backend's enabled flag. Returns whether a live row was updated.
pub async fn set_backend_enabled(
    conn: &Connection,
    id: &str,
    enabled: bool,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE backend SET enabled = ?2, updated_at = ?3 \
             WHERE id = ?1 AND removed_at IS NULL",
            (
                Value::Text(id.to_string()),
                Value::Integer(enabled as i64),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

/// Update an external backend's configuration fields (each `Some` replaces;
/// the inner `Option` clears/sets nullable columns). Returns whether a live
/// row was updated.
#[allow(clippy::too_many_arguments)]
pub async fn update_backend_config(
    conn: &Connection,
    id: &str,
    display_name: Option<&str>,
    base_url: Option<Option<&str>>,
    api_key: Option<Option<&str>>,
    model_overrides: Option<Option<&str>>,
    trusted_measurements: Option<Option<&str>>,
    hardware_root_ca: Option<Option<&str>>,
    hardware_intermediate_ca: Option<Option<&str>>,
    transport: Option<&str>,
    now: i64,
) -> Result<bool, AppError> {
    // Build the SET list dynamically; every branch binds positionally.
    let mut sets: Vec<String> = vec!["updated_at = ?2".into()];
    let mut params: Vec<Value> = vec![Value::Text(id.to_string()), Value::Integer(now)];
    let bind = |expr: &str, v: Value, params: &mut Vec<Value>, sets: &mut Vec<String>| {
        params.push(v);
        sets.push(format!("{expr} = ?{}", params.len()));
    };
    if let Some(name) = display_name {
        bind(
            "display_name",
            Value::Text(name.to_string()),
            &mut params,
            &mut sets,
        );
    }
    if let Some(url) = base_url {
        bind(
            "base_url",
            match url {
                Some(u) => Value::Text(u.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(key) = api_key {
        bind(
            "api_key",
            match key {
                Some(k) => Value::Text(k.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(overrides) = model_overrides {
        bind(
            "model_overrides",
            match overrides {
                Some(o) => Value::Text(o.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(measurements) = trusted_measurements {
        bind(
            "trusted_measurements",
            match measurements {
                Some(m) => Value::Text(m.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(ca) = hardware_root_ca {
        bind(
            "hardware_root_ca",
            match ca {
                Some(c) => Value::Text(c.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(ca) = hardware_intermediate_ca {
        bind(
            "hardware_intermediate_ca",
            match ca {
                Some(c) => Value::Text(c.to_string()),
                None => Value::Null,
            },
            &mut params,
            &mut sets,
        );
    }
    if let Some(transport) = transport {
        bind(
            "transport",
            Value::Text(transport.to_string()),
            &mut params,
            &mut sets,
        );
    }
    let sql = format!(
        "UPDATE backend SET {} WHERE id = ?1 AND removed_at IS NULL",
        sets.join(", ")
    );
    let n = conn.execute(&sql, params).await.map_err(AppError::db)?;
    Ok(n > 0)
}

/// Soft-remove a backend (forensic rows keep their FK target) **and drop the
/// proxy exposure that named it**. Returns whether a live row was removed.
///
/// **The exposure dies with the incarnation it was granted to.** Removal is
/// soft — `request.backend_id` keeps a resolvable target forever — and
/// `insert_backend` *revives* a row of the same id, overwriting every
/// configuration column. The `proxy_backend` row survived both, so re-adding
/// `acme` with a different base URL and a different key came back **already
/// exposed**, and any holder of a proxy key could send prompts to a destination
/// the reader had never ticked. Nothing on the way says so either: the listing
/// joins `removed_at IS NULL`, so while the backend is gone the exposure is
/// invisible — a permission standing where nobody can see it, waiting to apply
/// to something else.
///
/// So the permission is not tied to a name; it is ended with the thing it was
/// about. One `BEGIN IMMEDIATE`, because a removal that dropped one of the two
/// is exactly the half-state this exists to prevent, and only where a live row
/// was really removed — a call naming an already-removed backend must not clear
/// an exposure some concurrent re-add just granted.
///
/// **What the backend holds is asked in the same transaction.** A backend with
/// a linked account or wallet rows ([`backend_holdings`]) is removed only when
/// `held` says the caller knows ([`crate::backends::Removal::KeepingHoldings`]);
/// otherwise nothing is written and the holdings are returned, so a credential
/// issued between the caller's look and this write is never removed unasked.
/// The account and wallet stay, for [`restore_backend`]. Every prefix-cache key
/// of the backend is forgotten in the same transaction (overwritten first): a
/// removed backend sends nothing, so none of its lineages can use one again.
pub async fn remove_backend(
    conn: &Connection,
    id: &str,
    held: crate::backends::Removal,
    now: i64,
) -> Result<RemovalOutcome, AppError> {
    let removal = write_tx_unless_refused(conn, async {
        Ok(match remove_backend_tx_body(conn, id, held, now).await? {
            removed @ RemovalOutcome::Removed { .. } => Ok(removed),
            refused => Err(refused),
        })
    })
    .await?;
    Ok(removal.unwrap_or_else(|refused| refused))
}

/// What [`remove_backend`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemovalOutcome {
    /// Removed, with what it held and how many prefix-cache keys went.
    Removed {
        holdings: crate::backends::BackendHoldings,
        forgotten_keys: u64,
    },
    /// No live backend has the id.
    NotLive,
    /// It holds these and the caller did not say it knew: nothing written.
    Held(crate::backends::BackendHoldings),
}

async fn remove_backend_tx_body(
    conn: &Connection,
    id: &str,
    held: crate::backends::Removal,
    now: i64,
) -> Result<RemovalOutcome, AppError> {
    if !get_backend(conn, id)
        .await?
        .is_some_and(|row| row.removed_at.is_none())
    {
        return Ok(RemovalOutcome::NotLive);
    }
    let holdings = backend_holdings(conn, id).await?;
    if holdings.holds_anything() && held != crate::backends::Removal::KeepingHoldings {
        return Ok(RemovalOutcome::Held(holdings));
    }
    conn.execute(
        "UPDATE backend SET removed_at = ?2, updated_at = ?2 \
         WHERE id = ?1 AND removed_at IS NULL",
        (Value::Text(id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    conn.execute(
        "DELETE FROM proxy_backend WHERE backend_id = ?1",
        (Value::Text(id.to_string()),),
    )
    .await
    .map_err(AppError::db)?;
    let forgotten_keys = forget_cache_keys_of(conn, id).await?;
    Ok(RemovalOutcome::Removed {
        holdings,
        forgotten_keys,
    })
}

/// Bring a soft-removed backend back **as it was removed**: its row's
/// configuration (endpoint, trust bundle, transport, key, models) was never
/// cleared, and its account and wallet rows name it, so all of them are its
/// own again. Not exposed to the proxy (the removal ended that). Returns
/// whether a removed row was restored.
pub async fn restore_backend(conn: &Connection, id: &str, now: i64) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE backend SET removed_at = NULL, updated_at = ?2 \
             WHERE id = ?1 AND removed_at IS NOT NULL",
            (Value::Text(id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

// ---------------------------------------------------------------------------
// Layer 1 — Transport: Attestation operations
// ---------------------------------------------------------------------------

pub async fn upsert_attestation(
    conn: &Connection,
    hash: &str,
    doc: &[u8],
    pcr_digest: Option<&str>,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT OR IGNORE INTO attestation (hash, doc, pcr_digest, created_at) \
         VALUES (?1, ?2, ?3, ?4)",
        (
            Value::Text(hash.to_string()),
            Value::Blob(doc.to_vec()),
            match pcr_digest {
                Some(d) => Value::Text(d.to_string()),
                None => Value::Null,
            },
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to upsert attestation: {e}"),
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Layer 1 — Transport: Connection operations
// ---------------------------------------------------------------------------

/// The `connection` row of an attested connection (`transport::record`).
pub(crate) async fn insert_connection(
    conn: &Connection,
    id: &str,
    base_url: &str,
    transport: &str,
    attestation_hash: Option<&str>,
    opened_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO connection (id, base_url, transport, attestation_hash, opened_at, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
        (
            Value::Text(id.to_string()),
            Value::Text(base_url.to_string()),
            Value::Text(transport.to_string()),
            opt_str(attestation_hash),
            Value::Integer(opened_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert connection: {e}"),
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Layer 1 — Transport: Request operations
// ---------------------------------------------------------------------------

/// A `request` row as it is first written: the request, before its exchange
/// ends ([`finish_request`]).
#[derive(Default)]
pub struct Request {
    pub id: String,
    pub connection_id: Option<String>,
    pub action_id: Option<String>,
    pub method: String,
    /// `scheme://host[:port]`; `None` for a request never sent anywhere.
    pub origin: Option<String>,
    pub path: String,
    /// The Record's name for the route it took.
    pub transport: Option<String>,
    pub request_headers: Option<String>,
    pub request_body: Option<Vec<u8>>,
    pub response_status: Option<i64>,
    pub response_headers: Option<String>,
    pub response_body: Option<Vec<u8>>,
    pub request_at: i64,
    pub response_at: Option<i64>,
    pub duration_ms: Option<i64>,
    pub error: Option<String>,
    pub credential_nonce: Option<String>,
    pub created_at: i64,
    /// The configured backend this request was routed through, if any.
    pub backend_id: Option<String>,
}

/// Attach request rows written before their action existed to `action_id`:
/// the earlier requests of an answer a turn continued automatically, written
/// as each was answered and attached when the answer is.
pub(crate) async fn attach_requests(
    conn: &Connection,
    request_ids: &[String],
    action_id: &str,
) -> Result<(), AppError> {
    for id in request_ids {
        conn.execute(
            "UPDATE request SET action_id = ?2 WHERE id = ?1 AND action_id IS NULL",
            (Value::Text(id.clone()), Value::Text(action_id.to_string())),
        )
        .await
        .map_err(AppError::db)?;
    }
    Ok(())
}

pub async fn insert_request(conn: &Connection, entry: &Request) -> Result<(), AppError> {
    // Beyond turso's tuple IntoParams impls, so a Vec.
    let params: Vec<Value> = vec![
        Value::Text(entry.id.clone()),
        opt_text(&entry.connection_id),
        opt_text(&entry.action_id),
        Value::Text(entry.method.clone()),
        opt_text(&entry.origin),
        Value::Text(entry.path.clone()),
        opt_text(&entry.transport),
        opt_text(&entry.request_headers),
        opt_blob(&entry.request_body),
        opt_int(entry.response_status),
        opt_text(&entry.response_headers),
        opt_blob(&entry.response_body),
        Value::Integer(entry.request_at),
        opt_int(entry.response_at),
        opt_int(entry.duration_ms),
        opt_text(&entry.error),
        opt_text(&entry.credential_nonce),
        Value::Integer(if entry.created_at == 0 {
            entry.request_at
        } else {
            entry.created_at
        }),
        opt_text(&entry.backend_id),
    ];
    conn.execute(
        "INSERT INTO request (id, connection_id, action_id, method, origin, path, transport, \
         request_headers, request_body, response_status, response_headers, response_body, \
         request_at, response_at, duration_ms, error, credential_nonce, created_at, backend_id) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, \
         ?18, ?19)",
        params,
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert request: {e}"),
    })?;
    Ok(())
}

/// How a recorded exchange ended ([`finish_request`]).
pub(crate) struct FinishedRequest {
    /// A deferred request body, produced after the row was first written.
    pub(crate) request_body: Option<Vec<u8>>,
    pub(crate) response_status: Option<i64>,
    pub(crate) response_headers: Option<String>,
    pub(crate) response_body: Option<Vec<u8>>,
    pub(crate) response_at: i64,
    pub(crate) duration_ms: i64,
    pub(crate) error: Option<String>,
    pub(crate) connection_id: Option<String>,
}

/// Write how a recorded exchange ended. A verdict a caller already stated
/// ([`note_request_error`]) stays: it is the more specific of the two.
pub(crate) async fn finish_request(
    conn: &Connection,
    id: &str,
    finished: &FinishedRequest,
) -> Result<(), AppError> {
    let params: Vec<Value> = vec![
        Value::Text(id.to_string()),
        opt_blob(&finished.request_body),
        opt_int(finished.response_status),
        opt_text(&finished.response_headers),
        opt_blob(&finished.response_body),
        Value::Integer(finished.response_at),
        Value::Integer(finished.duration_ms),
        opt_text(&finished.error),
        opt_text(&finished.connection_id),
    ];
    conn.execute(
        "UPDATE request SET request_body = COALESCE(?2, request_body), \
         response_status = ?3, response_headers = ?4, response_body = ?5, \
         response_at = ?6, duration_ms = ?7, error = COALESCE(error, ?8), \
         connection_id = COALESCE(?9, connection_id) WHERE id = ?1",
        params,
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to finish request: {e}"),
    })?;
    Ok(())
}

/// State this app's own verdict on a recorded exchange whose status does not
/// describe it: a body that was not the shape asked for, a read this app
/// stopped at its ceiling, an answer refused. It replaces the transport's
/// account of the ending, which it is more specific than.
pub(crate) async fn note_request_error(
    conn: &Connection,
    id: &str,
    error: &str,
) -> Result<(), AppError> {
    conn.execute(
        "UPDATE request SET error = ?2 WHERE id = ?1",
        (Value::Text(id.to_string()), Value::Text(error.to_string())),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

fn opt_blob(v: &Option<Vec<u8>>) -> Value {
    match v {
        Some(b) => Value::Blob(b.clone()),
        None => Value::Null,
    }
}

fn opt_int(v: Option<i64>) -> Value {
    match v {
        Some(i) => Value::Integer(i),
        None => Value::Null,
    }
}

fn opt_text(v: &Option<String>) -> Value {
    match v {
        Some(s) => Value::Text(s.clone()),
        None => Value::Null,
    }
}

fn opt_str(v: Option<&str>) -> Value {
    match v {
        Some(s) => Value::Text(s.to_string()),
        None => Value::Null,
    }
}

// ---------------------------------------------------------------------------
// Layer 1 — Transport: prefix-cache keys
// ---------------------------------------------------------------------------

use crate::prefix_cache::ClaimOutcome;

#[cfg(test)]
impl ClaimOutcome {
    fn claimed(self) -> Option<crate::prefix_cache::CacheKey> {
        match self {
            ClaimOutcome::Claimed(key, _) => Some(key),
            ClaimOutcome::Unsendable | ClaimOutcome::Moved => None,
        }
    }
}

/// Hand one request its lineage's prefix-cache key: the stored key when the
/// rotation rule keeps it ([`crate::prefix_cache::decide`]), a freshly minted
/// one otherwise.
///
/// **A lineage is `(space_id, participant_id)`**: one participant answering in
/// one space, on whatever branch and whether replying or regenerating. The key
/// row carries the model and the `trust_domain` it was minted under, so a
/// participant whose model changes, or a client pointed at another endpoint or
/// trust bundle, starts a new key. **The model is the weights**
/// ([`crate::prefix_cache::key_model`]): the hash the turn resolved to
/// (`weights`) where the catalog publishes one, so a followed tag that moves
/// rotates the key and no key reaches two engine deployments; the selection
/// (`selection`, canonical) only where it publishes none.
///
/// **Called at the instant the key becomes observable** — when the transport
/// first asks for the request body, after the connection, TLS and attestation
/// are done (`keyed_body` in `lib.rs`) — so `now` is the moment the rotation
/// rule must hold at, and the claim *is* the use: it stamps `last_used_at`. A
/// request whose connection never opened never claims.
///
/// **A lineage closed in the meantime gets nothing.** The claim asks, inside
/// its own transaction, whether the lineage can still send (the space open,
/// the participant live and a live member — [`lineage_sendable_sql`], the
/// predicate [`forget_unsendable_cache_keys`] deletes by). A turn prepared
/// before an archival, a retirement or a departure landed would otherwise
/// recreate the key that write just forgot; instead it is
/// [`ClaimOutcome::Unsendable`] and nothing is stored.
///
/// **So does a lineage whose model changed in the meantime.** The claim asks,
/// in the same transaction, whether the participant's effective model in the
/// space is still `selection`. The write that changes it forgets the key
/// (the `prefix_cache_key_forget_on_model*` triggers), and a turn still
/// running on the old model — a tool loop's next round — would otherwise mint
/// that model a fresh key after the change, for a return to it to find
/// standing.
///
/// **A request on a client that already carries one of the lineage's keys
/// (`carrying`) is handed that key or none.** The client's connections have
/// carried that key's requests, so a successor sent on them would link the
/// two keys through the connection. If the stored key is still `carrying` and
/// the rotation rule keeps it, it is reused as usual; otherwise the claim is
/// [`ClaimOutcome::Moved`] and writes nothing, and the lineage's next key is
/// minted by a request on a fresh client (`carrying` `None`).
///
/// Decided at the write, in one `BEGIN IMMEDIATE`: two turns of one lineage
/// racing each other (a regeneration beside a reply, a driven turn beside a
/// human's) both read the row the other wrote, so they share a key or one of
/// them mints the lineage's next key; no interleaving leaves them holding
/// different keys each believes current. An error only when the store fails
/// or a fresh key was due and the OS could not supply randomness. Emits
/// nothing: no surface reads a key.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn claim_prefix_cache_key(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    selection: &str,
    weights: Option<&str>,
    scope: &crate::prefix_cache::CacheScope,
    carrying: Option<crate::prefix_cache::KeyIdentity>,
    now: i64,
) -> Result<ClaimOutcome, AppError> {
    let (claimed, replaced) = write_tx(
        conn,
        claim_prefix_cache_key_body(
            conn,
            space_id,
            participant_id,
            selection,
            weights,
            scope,
            carrying,
            now,
        ),
    )
    .await?;
    if replaced {
        truncate_log_after_forgetting_keys(conn).await;
    }
    Ok(claimed)
}

#[allow(clippy::too_many_arguments)]
async fn claim_prefix_cache_key_body(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    selection: &str,
    weights: Option<&str>,
    scope: &crate::prefix_cache::CacheScope,
    carrying: Option<crate::prefix_cache::KeyIdentity>,
    now: i64,
) -> Result<(ClaimOutcome, bool), AppError> {
    use crate::prefix_cache::{CacheKey, Claim, StoredKeyAge, decide, key_model, mint};
    use eidola_common::engine_protocol::CACHE_KEY_BYTES;
    use zeroize::Zeroizing;

    let lineage = (
        Value::Text(space_id.to_string()),
        Value::Text(participant_id.to_string()),
    );
    let mut sendable = conn
        .query(
            &format!("SELECT {}", lineage_sendable_sql("?1", "?2")),
            lineage.clone(),
        )
        .await
        .map_err(AppError::db)?;
    let open = match sendable.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<i64>(0).map_err(AppError::db)? != 0,
        None => false,
    };
    drop(sendable);
    if !open {
        return Ok((ClaimOutcome::Unsendable, false));
    }
    // Nor is a lineage keyed for a backend removed since its turn was
    // prepared: the removal forgot that backend's keys, and a claim landing
    // after it must not recreate one.
    let mut live = conn
        .query(
            "SELECT EXISTS (SELECT 1 FROM backend \
                            WHERE id = ?1 AND kind = 'eidola' AND removed_at IS NULL)",
            (Value::Text(scope.backend_id.clone()),),
        )
        .await
        .map_err(AppError::db)?;
    let backend_live = match live.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<i64>(0).map_err(AppError::db)? != 0,
        None => false,
    };
    drop(live);
    if !backend_live {
        return Ok((ClaimOutcome::Unsendable, false));
    }
    let mut effective = conn
        .query(EFFECTIVE_MODEL_SQL, lineage.clone())
        .await
        .map_err(AppError::db)?;
    let answers_with = match effective.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<Option<String>>(0).map_err(AppError::db)?,
        None => None,
    };
    drop(effective);
    if answers_with
        .as_deref()
        .map(crate::canonical_model)
        .as_deref()
        != Some(selection)
    {
        return Ok((ClaimOutcome::Unsendable, false));
    }
    let model = key_model(selection, weights);
    let mut rows = conn
        .query(
            &format!(
                "SELECT model, trust_domain, created_at, last_used_at, generation, key_bytes \
                 FROM prefix_cache_key WHERE {LINEAGE_IS}"
            ),
            lineage.clone(),
        )
        .await
        .map_err(AppError::db)?;
    let mut stored: Option<(StoredKeyAge, i64, Zeroizing<Vec<u8>>)> = None;
    use crate::prefix_cache::KeyIdentity;
    if let Some(row) = rows.next().await.map_err(AppError::db)? {
        let age = StoredKeyAge {
            model: row.get::<String>(0).map_err(AppError::db)?,
            trust_domain: row.get::<String>(1).map_err(AppError::db)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            last_used_at: row.get::<i64>(3).map_err(AppError::db)?,
        };
        let generation = row.get::<i64>(4).map_err(AppError::db)?;
        let bytes = Zeroizing::new(row.get::<Vec<u8>>(5).map_err(AppError::db)?);
        stored = Some((age, generation, bytes));
    }
    drop(rows);

    if let Some(carrying) = carrying {
        let still_carried = stored.as_ref().is_some_and(|(age, generation, _)| {
            KeyIdentity {
                generation: *generation,
                created_at: age.created_at,
            } == carrying
                && decide(Some(age), &model, &scope.trust_domain, &scope.policy, now)
                    == Claim::Reuse
        });
        if !still_carried {
            return Ok((ClaimOutcome::Moved, false));
        }
    }

    if let Some((age, generation, bytes)) = &stored
        && decide(Some(age), &model, &scope.trust_domain, &scope.policy, now) == Claim::Reuse
        && let Ok(bytes) = <&[u8; CACHE_KEY_BYTES]>::try_from(&bytes[..])
    {
        conn.execute(
            &format!(
                "UPDATE prefix_cache_key SET last_used_at = ?4 \
                 WHERE {LINEAGE_IS} AND generation = ?3"
            ),
            (
                lineage.0,
                lineage.1,
                Value::Integer(*generation),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
        let identity = KeyIdentity {
            generation: *generation,
            created_at: age.created_at,
        };
        return Ok((
            ClaimOutcome::Claimed(CacheKey::from_bytes(bytes), identity),
            false,
        ));
    }

    let Some(fresh) = mint() else {
        return Err(AppError::Database {
            message: "the operating system supplied no randomness for a prefix-cache key".into(),
        });
    };
    // **The retiring key is overwritten in place before it is replaced.** The
    // upsert below rewrites the row's cell in place only when the new record
    // is exactly as long as the old one; a different model can change the
    // length, and turso then frees the old cell without clearing it, leaving
    // the old key in the page's free space. Zeroing first is a same-length
    // write, so it always lands on the old bytes, whatever follows.
    let generation = match &stored {
        Some((_, previous, _)) => {
            scrub_cache_keys_where(conn, LINEAGE_IS, (lineage.0.clone(), lineage.1.clone()))
                .await?;
            previous.saturating_add(1)
        }
        None => 1,
    };
    // The parameter is a copy turso owns from here; the local one is scrubbed
    // when `fresh` drops.
    conn.execute(
        "INSERT INTO prefix_cache_key \
             (space_id, participant_id, model, trust_domain, generation, key_bytes, \
              created_at, last_used_at, backend_id) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7, ?8) \
         ON CONFLICT (space_id, participant_id) DO UPDATE SET \
             backend_id = excluded.backend_id, \
             model = excluded.model, trust_domain = excluded.trust_domain, \
             generation = excluded.generation, key_bytes = excluded.key_bytes, \
             created_at = excluded.created_at, last_used_at = excluded.last_used_at, \
             resume_prompt_digest = NULL, resume_message_count = NULL, \
             resume_prompt_tokens = NULL, resume_answer_digest = NULL, \
             resume_answer_items = NULL, resume_answer_tokens = NULL",
        vec![
            lineage.0,
            lineage.1,
            Value::Text(model),
            Value::Text(scope.trust_domain.clone()),
            Value::Integer(generation),
            Value::Blob(fresh.to_vec()),
            Value::Integer(now),
            Value::Text(scope.backend_id.clone()),
        ],
    )
    .await
    .map_err(AppError::db)?;
    Ok((
        ClaimOutcome::Claimed(
            CacheKey::from_bytes(&fresh),
            KeyIdentity {
                generation,
                created_at: now,
            },
        ),
        stored.is_some(),
    ))
}

/// A lineage's key as a request about to be prepared sees it, **without the
/// key**: what the rotation rule judges it by, which key it is, and its
/// resume point ([`crate::prefix_cache::ResumePoint`]) if it has one. `None`
/// when the lineage holds no key.
pub(crate) async fn prefix_cache_resume(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
) -> Result<
    Option<(
        crate::prefix_cache::StoredKeyAge,
        crate::prefix_cache::KeyIdentity,
        Option<crate::prefix_cache::ResumePoint>,
    )>,
    AppError,
> {
    use crate::prefix_cache::{KeyIdentity, ResumeAnswer, ResumePoint, StoredKeyAge};
    let mut rows = conn
        .query(
            &format!(
                "SELECT model, trust_domain, created_at, last_used_at, generation, \
                        resume_prompt_digest, resume_message_count, resume_prompt_tokens, \
                        resume_answer_digest, resume_answer_items, resume_answer_tokens \
                 FROM prefix_cache_key WHERE {LINEAGE_IS}"
            ),
            (
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    let Some(row) = rows.next().await.map_err(AppError::db)? else {
        return Ok(None);
    };
    let age = StoredKeyAge {
        model: row.get::<String>(0).map_err(AppError::db)?,
        trust_domain: row.get::<String>(1).map_err(AppError::db)?,
        created_at: row.get::<i64>(2).map_err(AppError::db)?,
        last_used_at: row.get::<i64>(3).map_err(AppError::db)?,
    };
    let identity = KeyIdentity {
        generation: row.get::<i64>(4).map_err(AppError::db)?,
        created_at: age.created_at,
    };
    let digest = |bytes: Option<Vec<u8>>| bytes.and_then(|b| <[u8; 32]>::try_from(b).ok());
    let prompt_digest = digest(row.get::<Option<Vec<u8>>>(5).map_err(AppError::db)?);
    let message_count = row.get::<Option<i64>>(6).map_err(AppError::db)?;
    let prompt_tokens = row.get::<Option<i64>>(7).map_err(AppError::db)?;
    let answer = match (
        digest(row.get::<Option<Vec<u8>>>(8).map_err(AppError::db)?),
        row.get::<Option<i64>>(9).map_err(AppError::db)?,
        row.get::<Option<i64>>(10).map_err(AppError::db)?,
    ) {
        (Some(digest), Some(items), Some(tokens)) => Some(ResumeAnswer {
            digest,
            items,
            tokens,
        }),
        _ => None,
    };
    let point = match (prompt_digest, message_count, prompt_tokens) {
        (Some(prompt_digest), Some(message_count), Some(prompt_tokens)) => Some(ResumePoint {
            prompt_digest,
            message_count,
            prompt_tokens,
            answer,
        }),
        _ => None,
    };
    Ok(Some((age, identity, point)))
}

/// Set (or, with `None`, clear) the resume point of the lineage's key — **only
/// if that key is still `identity`**, the one the request it describes was
/// sent with. A key replaced in the meantime keeps its own (empty) resume
/// point. Emits nothing: no surface reads it.
pub(crate) async fn record_prefix_resume(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    identity: crate::prefix_cache::KeyIdentity,
    point: Option<&crate::prefix_cache::ResumePoint>,
) -> Result<(), AppError> {
    let blob = |b: Option<&[u8; 32]>| b.map_or(Value::Null, |b| Value::Blob(b.to_vec()));
    let int = |i: Option<i64>| i.map_or(Value::Null, Value::Integer);
    let answer = point.and_then(|p| p.answer.as_ref());
    conn.execute(
        &format!(
            "UPDATE prefix_cache_key SET resume_prompt_digest = ?5, resume_message_count = ?6, \
                 resume_prompt_tokens = ?7, resume_answer_digest = ?8, \
                 resume_answer_items = ?9, resume_answer_tokens = ?10 \
             WHERE {LINEAGE_IS} AND generation = ?3 AND created_at = ?4"
        ),
        vec![
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Integer(identity.generation),
            Value::Integer(identity.created_at),
            blob(point.map(|p| &p.prompt_digest)),
            int(point.map(|p| p.message_count)),
            int(point.map(|p| p.prompt_tokens)),
            blob(answer.map(|a| &a.digest)),
            int(answer.map(|a| a.items)),
            int(answer.map(|a| a.tokens)),
        ],
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Clear the resume point of the lineage's key, whichever key it holds: an
/// engine refused what the lineage believed it held. Emits nothing.
pub(crate) async fn forget_prefix_resume(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
) -> Result<(), AppError> {
    conn.execute(
        &format!(
            "UPDATE prefix_cache_key SET resume_prompt_digest = NULL, \
                 resume_message_count = NULL, resume_prompt_tokens = NULL, \
                 resume_answer_digest = NULL, resume_answer_items = NULL, \
                 resume_answer_tokens = NULL \
             WHERE {LINEAGE_IS}"
        ),
        (
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Every lineage holding a key, **without the key**: `(space, participant,
/// generation, created_at, last_used_at)`. For tests of the key's lifecycle,
/// which must observe the row and must not be handed the secret to do it.
#[cfg(feature = "test-support")]
pub(crate) async fn prefix_cache_lineages(
    conn: &Connection,
) -> Result<Vec<(String, String, i64, i64, i64)>, AppError> {
    let mut rows = conn
        .query(
            "SELECT space_id, participant_id, generation, created_at, last_used_at \
             FROM prefix_cache_key ORDER BY space_id, participant_id",
            (),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
            row.get::<i64>(2).map_err(AppError::db)?,
            row.get::<i64>(3).map_err(AppError::db)?,
            row.get::<i64>(4).map_err(AppError::db)?,
        ));
    }
    Ok(out)
}

/// Forget every key of `backend_id`'s minted under a trust domain other than
/// `current`, overwritten before it goes — part of the write that changes
/// that backend's endpoint, trust bundle or transport, so no key outlives the
/// domain it was minted for even until its lineage's next claim would have
/// rotated it. Another backend's keys are its own trust domain's and are left
/// alone.
///
/// **Runs inside the caller's transaction** (`backends::update_backend` opens
/// one around the configuration write and this), so the configuration and its
/// keys change together or not at all. Returns how many were forgotten; the
/// caller empties the log after committing when any were
/// ([`truncate_log_after_forgetting_keys`]).
pub(crate) async fn forget_cache_keys_outside(
    conn: &Connection,
    backend_id: &str,
    current: &str,
) -> Result<u64, AppError> {
    let params = || {
        (
            Value::Text(backend_id.to_string()),
            Value::Text(current.to_string()),
        )
    };
    scrub_cache_keys_where(conn, "backend_id = ?1 AND trust_domain <> ?2", params()).await?;
    conn.execute(
        "DELETE FROM prefix_cache_key WHERE backend_id = ?1 AND trust_domain <> ?2",
        params(),
    )
    .await
    .map_err(AppError::db)
}

/// Forget every key of `backend_id`'s, overwritten before it goes: the
/// backend is being removed. Runs inside the caller's transaction, like
/// [`forget_cache_keys_outside`].
pub(crate) async fn forget_cache_keys_of(
    conn: &Connection,
    backend_id: &str,
) -> Result<u64, AppError> {
    let params = || (Value::Text(backend_id.to_string()),);
    scrub_cache_keys_where(conn, "backend_id = ?1", params()).await?;
    conn.execute(
        "DELETE FROM prefix_cache_key WHERE backend_id = ?1",
        params(),
    )
    .await
    .map_err(AppError::db)
}

/// Forget every key whose backend can no longer send: one that is not a live
/// (not removed) Eidola backend. Runs inside the caller's transaction, like
/// [`forget_cache_keys_outside`].
pub(crate) async fn forget_cache_keys_of_gone_backends(conn: &Connection) -> Result<u64, AppError> {
    const GONE: &str = "backend_id NOT IN \
         (SELECT id FROM backend WHERE kind = 'eidola' AND removed_at IS NULL)";
    scrub_cache_keys_where(conn, GONE, ()).await?;
    conn.execute(&format!("DELETE FROM prefix_cache_key WHERE {GONE}"), ())
        .await
        .map_err(AppError::db)
}

/// One lineage's row, by `?1` (space) and `?2` (participant).
const LINEAGE_IS: &str = "space_id = ?1 AND participant_id = ?2";

/// The model selection participant `?2` answers with in space `?1`, as
/// stored: its live membership's override, else its own — the resolution
/// [`space_participants`] gives a turn.
const EFFECTIVE_MODEL_SQL: &str = "SELECT COALESCE( \
         (SELECT sp.override_model_ref FROM space_participant sp \
           WHERE sp.space_id = ?1 AND sp.participant_id = ?2 AND sp.left_at IS NULL), \
         (SELECT p.model_ref FROM participant p WHERE p.id = ?2))";

/// **Whether a lineage can still send**, as one SQL boolean over the space
/// `space` and the participant `participant` (column references or
/// parameters): the space is open, and the participant is live and a live
/// member of it — owned by the space, or referenced into it and not left.
///
/// The one definition both ends of a key's life read. The claim asks it of the
/// lineage it is about to key, so a turn prepared before a lineage closed
/// cannot recreate its key ([`claim_prefix_cache_key`]); the forget deletes by
/// its negation over every stored row, so every door that closes a space
/// (archival, retirement's notebook and rooms, a departing owner's
/// delegations — each writes `archived_at`), retires a participant or ends a
/// membership leaves no key behind ([`forget_unsendable_cache_keys`]).
/// `prepare_turn` refuses an archived space and resolves only live members, so
/// a lineage this answers `false` for has no turn left to send.
fn lineage_sendable_sql(space: &str, participant: &str) -> String {
    format!(
        "(EXISTS (SELECT 1 FROM space s WHERE s.id = {space} AND s.archived_at IS NULL) \
          AND EXISTS (SELECT 1 FROM participant p \
                      WHERE p.id = {participant} AND p.removed_at IS NULL \
                        AND (p.owner_space_id = {space} \
                             OR EXISTS (SELECT 1 FROM space_participant sp \
                                        WHERE sp.space_id = {space} \
                                          AND sp.participant_id = {participant} \
                                          AND sp.left_at IS NULL))))"
    )
}

/// The stored rows whose lineage can no longer send.
fn unsendable_lineage_sql() -> String {
    format!(
        "NOT {}",
        lineage_sendable_sql(
            "prefix_cache_key.space_id",
            "prefix_cache_key.participant_id"
        )
    )
}

/// Overwrite the stored key bytes of every row matching `predicate` with
/// zeros, in place.
///
/// Same-length, so turso rewrites each cell where it lies
/// (`BTreeCursor::overwrite_cell`'s in-place arm) rather than freeing it, and
/// whatever follows — a replacement of another length, a delete, which frees
/// cells **without clearing them** — can only leave zeros behind in the page.
async fn scrub_cache_keys_where(
    conn: &Connection,
    predicate: &str,
    params: impl turso::IntoParams,
) -> Result<(), AppError> {
    let sql = format!(
        "UPDATE prefix_cache_key SET key_bytes = zeroblob({}) WHERE {predicate}",
        eidola_common::engine_protocol::CACHE_KEY_BYTES
    );
    conn.execute(&sql, params).await.map_err(AppError::db)?;
    Ok(())
}

/// Fold the write-ahead log into the database file and empty it, after a key
/// was replaced or deleted — best-effort, outside any transaction.
///
/// **The overwrite in [`scrub_cache_keys_where`] reaches the page, not its
/// history.** turso keeps every committed version of a page as a frame in the
/// `-wal` file, and has no `secure_delete`, so until the log is checkpointed
/// and reset, frames from before the overwrite still hold the old key. A
/// `TRUNCATE` checkpoint copies the current pages (zeros where the key was)
/// into the database file and empties the log. It is attempted only on the
/// rare writes that retire a key. If a reader holds the log it cannot complete
/// now; the frames then go at the next checkpoint that empties the log, and the
/// warning says so without naming any key.
pub(crate) async fn truncate_log_after_forgetting_keys(conn: &Connection) {
    let outcome = async {
        let mut rows = conn
            .query("PRAGMA wal_checkpoint(TRUNCATE)", ())
            .await
            .map_err(AppError::db)?;
        let busy = match rows.next().await.map_err(AppError::db)? {
            Some(row) => row.get::<i64>(0).map_err(AppError::db)? != 0,
            None => false,
        };
        Ok::<bool, AppError>(busy)
    }
    .await;
    match outcome {
        Ok(false) => {}
        Ok(true) => eprintln!(
            "warning: the database log could not be emptied after a prefix-cache key was retired; \
             it will be at the next checkpoint"
        ),
        Err(e) => eprintln!(
            "warning: the database log could not be emptied after a prefix-cache key was retired: {e}"
        ),
    }
}

/// Delete the key of every lineage that can no longer send
/// ([`lineage_sendable_sql`]), each overwritten before it goes.
///
/// Stated as the invariant rather than per door, and run inside the
/// transaction of every write that can end a lineage — archival, retirement,
/// a removal from a space — so a door added later that ends a lineage through
/// one of those writes is covered without naming it here. Returns how many
/// keys were forgotten.
pub(crate) async fn forget_unsendable_cache_keys(conn: &Connection) -> Result<u64, AppError> {
    let unsendable = unsendable_lineage_sql();
    scrub_cache_keys_where(conn, &unsendable, ()).await?;
    conn.execute(
        &format!("DELETE FROM prefix_cache_key WHERE {unsendable}"),
        (),
    )
    .await
    .map_err(AppError::db)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Participant operations
// ---------------------------------------------------------------------------

/// Find-or-create a **global** participant deduped by (kind, label). Used for
/// the shared library identities (and by tests). Scope-owned per-space and
/// per-template participants are never created here — they are minted with an
/// explicit owner via [`insert_participant`].
pub async fn ensure_participant(
    conn: &Connection,
    kind: ParticipantKind,
    label: &str,
    provider_id: Option<&str>,
    created_at: i64,
) -> Result<String, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id FROM participant \
             WHERE scope = 'global' AND kind = ?1 AND label = ?2 LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(kind.as_str().into()),
            Value::Text(label.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    if let Some(row) = rows.next().await.map_err(AppError::db)? {
        return row.get::<String>(0).map_err(AppError::db);
    }
    drop(rows);
    drop(stmt);

    let id = uuid::Uuid::now_v7().to_string();
    insert_participant(
        conn,
        &ParticipantEntry {
            id: &id,
            owner: ParticipantOwner::Global,
            kind,
            role: "member",
            persona: &Persona {
                label: label.to_string(),
                model_ref: None,
                system_prompt: None,
                notify_policy: "explicit".to_string(),
                reasoning_effort: None,
            },
            provider_id,
            created_at,
        },
    )
    .await?;
    Ok(id)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Space operations
// ---------------------------------------------------------------------------

pub async fn insert_space(
    conn: &Connection,
    id: &str,
    title: Option<&str>,
    linkability: &str,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO space (id, parent_space_id, title, linkability, created_at) \
         VALUES (?1, NULL, ?2, ?3, ?4)",
        (
            Value::Text(id.to_string()),
            match title {
                Some(t) => Value::Text(t.to_string()),
                None => Value::Null,
            },
            Value::Text(linkability.to_string()),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert space: {e}"),
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: the pristineness stamp and the disposal of untouched
// spaces.
//
// A space's window opens the space, so an abandoned new window (and every
// launch that opens a blank one) leaves a durable empty conversation behind.
// These two doors reap them, under one rule: **reap only what is provably
// pristine; when unsure, keep.** A wrongly-kept orphan costs a Library row; a
// wrongly-reaped space costs someone's work, so every mechanism below is
// arranged so that the safe error is the one a mistake makes.
//
// Pristine is two legs, both asked inside the disposal's own transaction:
//   * no `action` row in the space — every post, inference, trace, decision,
//     memory revision and branch summary is its own witness, which is why the
//     action write path carries no stamp; and
//   * `space.touched_at IS NULL` — nothing has changed the space's
//     configuration footprint (its own row, its `space_participant` rows, the
//     `participant` rows it owns) since it was instantiated.
//
// The stamp is written by the db-layer write functions themselves, so the
// enumeration lives where the writes live rather than in a caller's memory;
// `pristine_spaces_stamp_ledger` (tests/reap_pristine.rs) scans this module for
// statements against those three tables and fails on one that is not accounted
// for. `instantiate_template` is the one door that *un*-stamps: it writes
// `touched_at` last, inside its own transaction, because a fresh instantiation
// is pristine by definition.
// ---------------------------------------------------------------------------

/// Mark a space as touched — the first write that changes its configuration
/// footprint wins, so the value names the moment it stopped being untouched
/// and every later write is a cheap no-op.
///
/// An unknown id strikes nothing, deliberately: a caller writing into a space
/// that does not exist has a bigger problem than the stamp, and the write it
/// is about will fail on its own terms.
pub async fn touch_space(conn: &Connection, space_id: &str, now: i64) -> Result<(), AppError> {
    conn.execute(
        "UPDATE space SET touched_at = ?2 WHERE id = ?1 AND touched_at IS NULL",
        (Value::Text(space_id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Mark the space a **space-owned** participant belongs to, deriving the space
/// inside the statement rather than from anything the caller captured — the
/// module's derive-authority-at-the-write idiom. A global or template-owned
/// participant owns no space, so the statement strikes nothing.
pub async fn touch_space_of_participant(
    conn: &Connection,
    participant_id: &str,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "UPDATE space SET touched_at = ?2 \
         WHERE touched_at IS NULL \
           AND id = (SELECT owner_space_id FROM participant WHERE id = ?1)",
        (Value::Text(participant_id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Every space that currently looks pristine — the sweep's candidate read.
/// One a window is about to reopen on is not abandoned, so it is left out.
///
/// Advisory only: each candidate is re-decided inside
/// [`discard_space_if_pristine`]'s own transaction, so a write landing between
/// this read and that transaction keeps its space.
pub async fn pristine_space_ids(conn: &Connection) -> Result<Vec<String>, AppError> {
    let sql = format!(
        "{PRISTINE_SPACE_IDS_SQL} \
         AND NOT EXISTS (SELECT 1 FROM open_window w WHERE w.space_id = s.id)"
    );
    let mut rows = conn.query(&sql, ()).await.map_err(AppError::db)?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        ids.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(ids)
}

/// The pristineness predicate, as one query over the whole table.
///
/// A **notebook is excluded unconditionally**: it exists only for the agent
/// that owns it, is the residence of that agent's `core` memory, and is
/// created by a promotion — a deliberate act, whose freshly-minted space would
/// otherwise be the most obviously pristine thing in the database. The stamp
/// covers it too (`insert_notebook_space` writes one), so this clause is the
/// second lock on the one mistake with the highest cost.
///
/// The `parent_space_id` clause is no longer hypothetical: an agent can spawn
/// a sub-space (see [`spawn_subspace_tx`]). It protects the **parent**, and a
/// parent is over-protected rather than under-protected — spawning requires
/// the owner to be mid-turn in the parent, so a space that owns a sub-space
/// has actions and was never reapable anyway. The **sub-space** is kept by the
/// first leg instead: its brief commits in the spawning transaction, so it is
/// born with a post and is never pristine for a single instant.
const PRISTINE_SPACE_IDS_SQL: &str = "\
SELECT s.id FROM space s \
WHERE s.touched_at IS NULL \
  AND s.notebook_owner_participant_id IS NULL \
  AND NOT EXISTS (SELECT 1 FROM action a WHERE a.space_id = s.id) \
  AND NOT EXISTS (SELECT 1 FROM memory_block m WHERE m.space_id = s.id) \
  AND NOT EXISTS (SELECT 1 FROM space c WHERE c.parent_space_id = s.id) \
  AND NOT EXISTS ( \
        SELECT 1 FROM participant p \
        WHERE p.owner_space_id = s.id \
          AND (EXISTS (SELECT 1 FROM action a2 WHERE a2.participant_id = p.id) \
            OR EXISTS (SELECT 1 FROM memory_block m2 WHERE m2.owner_participant_id = p.id)))";

/// The raw row counts of a space's whole footprint — `(space, membership,
/// owned participants)`. The test seam behind
/// `AppCore::test_space_footprint`; see it for why counting rows rather than
/// reading a roster is the only way to hold a delete to its scope.
#[doc(hidden)]
pub async fn space_footprint_counts(
    conn: &Connection,
    space_id: &str,
) -> Result<(i64, i64, i64), AppError> {
    let mut rows = conn
        .query(
            "SELECT \
               (SELECT COUNT(*) FROM space WHERE id = ?1), \
               (SELECT COUNT(*) FROM space_participant WHERE space_id = ?1), \
               (SELECT COUNT(*) FROM participant \
                 WHERE scope = 'space' AND owner_space_id = ?1)",
            (Value::Text(space_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    let row = rows
        .next()
        .await
        .map_err(AppError::db)?
        .ok_or_else(|| AppError::Database {
            message: "footprint count returned no row".into(),
        })?;
    Ok((
        row.get::<i64>(0).map_err(AppError::db)?,
        row.get::<i64>(1).map_err(AppError::db)?,
        row.get::<i64>(2).map_err(AppError::db)?,
    ))
}

/// Delete a space **if it is provably pristine**, and say whether it did.
///
/// This is the app's first real delete (archival is the only other removal, and
/// it is soft), so its scope is stated exactly. Inside one `BEGIN IMMEDIATE`
/// transaction it re-asks the whole predicate — never trusting the caller's
/// earlier read, which is what closes the window where a write lands between a
/// check and a delete — and then removes, in FK order:
///
/// 1. the space's `space_participant` rows (memberships *of this space*: the
///    referenced globals stay, they are the shared library);
/// 2. the `participant` rows the space **owns** (`scope = 'space'`), which by
///    the predicate have authored nothing and own no memory anywhere;
/// 3. the `space` row.
///
/// Its unsent drafts and its place among the windows to reopen go first:
/// neither is a use of the space (see the `draft` and `open_window` tables),
/// so neither holds it back here.
///
/// Nothing shared is reachable from there. The full inbound-edge graph of
/// `space(id)` is `space.parent_space_id`, `participant.owner_space_id`,
/// `space_participant.space_id`, `action.space_id`, `memory_block.space_id`,
/// `draft.space_id` and `space_capability.space_id` — `action`/`memory_block` are empty by the
/// predicate's first leg, `parent_space_id` is checked explicitly, and the
/// membership and owned-participant rows are what this deletes.
/// **`space_capability` is empty for anything reapable and is deliberately not
/// deleted**: the only writer of a capability row is the sub-space spawn, and
/// that transaction writes the sub-space's brief in the same breath — so a
/// space with capabilities always has an action and is refused by the first
/// leg. If that ever stopped being true the FK would abort this transaction
/// and the space would be kept, which is the direction this whole feature errs
/// in; deleting the rows to be safe would err the other way, taking a grant
/// with a space nobody proved was empty. **`prefix_cache_key`** (it names the
/// space and a participant) is empty for anything reapable too — only a turn
/// writes a key row, and a turn answers a post in its space — but unlike a
/// grant a key is nothing anyone is owed, so its rows are scrubbed and
/// deleted first rather than left to hold the space. The inbound edges of a
/// space-owned `participant` are `action`, `memory_block` (both checked) and
/// `prefix_cache_key` (empty, as above; `space_participant` /
/// `space_template_participant` are CHECK-pinned to globals and
/// `space.notebook_owner_participant_id` names only a global). FK
/// enforcement is on for every connection, so anything this reasoning missed
/// aborts the transaction and the space is kept — which is the direction the
/// whole feature errs in.
pub(crate) async fn discard_space_if_pristine(
    conn: &Connection,
    space_id: &str,
) -> Result<bool, AppError> {
    write_tx(conn, discard_space_if_pristine_body(conn, space_id)).await
}

async fn discard_space_if_pristine_body(
    conn: &Connection,
    space_id: &str,
) -> Result<bool, AppError> {
    let sql = format!("{PRISTINE_SPACE_IDS_SQL} AND s.id = ?1");
    let mut rows = conn
        .query(&sql, (Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    if rows.next().await.map_err(AppError::db)?.is_none() {
        return Ok(false);
    }

    // A pristine space has had no turn, so it has no key; the delete is the
    // statement of that, and it is scrubbed first like every other.
    scrub_cache_keys_where(conn, "space_id = ?1", (Value::Text(space_id.to_string()),)).await?;
    for stmt in [
        "DELETE FROM draft_reference WHERE draft_id IN (SELECT id FROM draft WHERE space_id = ?1)",
        "DELETE FROM draft_removal WHERE draft_id IN (SELECT id FROM draft WHERE space_id = ?1)",
        "DELETE FROM draft WHERE space_id = ?1",
        "DELETE FROM open_window WHERE space_id = ?1",
        "DELETE FROM prefix_cache_key WHERE space_id = ?1",
        "DELETE FROM model_update_ack WHERE space_id = ?1",
        "DELETE FROM space_participant WHERE space_id = ?1",
        "DELETE FROM participant WHERE scope = 'space' AND owner_space_id = ?1",
        "DELETE FROM space WHERE id = ?1",
    ] {
        conn.execute(stmt, (Value::Text(space_id.to_string()),))
            .await
            .map_err(AppError::db)?;
    }
    Ok(true)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: agent-spawned sub-spaces.
//
// A sub-space is an ordinary space with `parent_space_id` set and **no human
// member**: the room an agent opens to delegate work, holding the spawning
// (owning) agent and the sub-agents it delegates to. Everything that makes it
// one is written by `spawn_subspace_tx` in a single transaction — the space
// row, the memberships, the brief that opens it, and the capability snapshot —
// because a sub-space missing any of those is not a sub-space.
//
// Ownership needs no column: the owner is definitionally a member, so its
// `role = 'owner'` membership row carries it (the notebook lesson in reverse
// — a notebook needed a column because its consumers ask "whose" *without*
// membership). `parent_space_id`, documented navigational since the schema was
// written and until now always NULL, is the other half.
// ---------------------------------------------------------------------------

/// One sub-space, as its parent and its owner see it.
#[derive(Clone, Debug)]
pub struct SubspaceRow {
    pub id: String,
    pub parent_space_id: String,
    /// The `role = 'owner'` member — the agent that spawned it.
    pub owner_participant_id: String,
    /// The post in the parent the delegation was opened from, when the spawn
    /// named one. It is where the report attaches, so the answer lands on the
    /// branch the work was asked for on. `None` for a spawn that named none.
    pub parent_action_id: Option<String>,
    /// The item the turn that opened this room writes its answer under — which
    /// *turn* asked for the room, where the anchor above says only which post
    /// it was asked on. The report attaches beneath that turn's answer. `None`
    /// for a spawn with no turn behind it. See the column's own note in
    /// `schema.sql`.
    pub parent_answer_item_id: Option<String>,
    pub title: Option<String>,
    pub created_at: i64,
    pub archived_at: Option<i64>,
}

/// One capability a space holds (see the `space_capability` table).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceCapabilityRow {
    pub name: String,
    /// Capability-specific JSON; `{}` for a bare grant.
    pub config: String,
}

/// The `role = 'owner'` membership, as one SQL fragment shared by every read
/// that resolves a sub-space's owner — so "who owns this" cannot be answered
/// two ways.
///
/// **The uniqueness this reads is enforced at the writes, not assumed here.**
/// A sub-space's owner membership cannot be ended
/// ([`remove_space_participant_tx`] refuses it in the leave's own `WHERE`, the
/// notebook owner's rule applied to the other structural membership) and no
/// door may grant a *second* `role = 'owner'` into a sub-space
/// ([`subspace_owner_of`] is asked inside both granting transactions). So this
/// names one row by construction; the `left_at IS NULL` filter and the total
/// ordering are the belt to that brace — with the guards in place a departed
/// owner is unrepresentable, and if one ever appeared this would answer "no
/// owner" (a sub-space that stops being one, which every consumer already
/// handles) rather than resurrect a membership that ended, and two owners
/// would answer the *older* one rather than whichever the query planner
/// reached first.
const SUBSPACE_OWNER_SQL: &str = "\
(SELECT r.participant_id FROM space_participant r \
  WHERE r.space_id = s.id AND r.role = 'owner' AND r.left_at IS NULL \
  ORDER BY r.joined_at ASC, r.participant_id ASC LIMIT 1)";

/// The live owner of `space_id` **if it is a sub-space** — `None` for an
/// ordinary space, and `None` for a sub-space with no live owner membership
/// (unrepresentable while the guards hold; see [`SUBSPACE_OWNER_SQL`]).
///
/// This is the predicate both granting transactions ask before writing a
/// `role = 'owner'` membership. It is asked **inside** them because "does this
/// room already have an owner" is exactly the kind of fact a concurrent spawn
/// changes, and a caller that read it earlier would be deciding from a
/// snapshot rather than from the state its own write lands on.
pub async fn subspace_owner_of(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<String>, AppError> {
    let sql = format!(
        "SELECT {SUBSPACE_OWNER_SQL} FROM space s \
         WHERE s.id = ?1 AND s.parent_space_id IS NOT NULL"
    );
    let mut rows = conn
        .query(&sql, (Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(row.get::<Option<String>>(0).map_err(AppError::db)?),
    }
}

/// Refuse a `role = 'owner'` membership into a sub-space that already has an
/// owner — the guard both granting doors share.
///
/// A sub-space's owner is minted with the room and is the whole of what
/// `parent_space_id` + one membership row encode: who is answerable for the
/// delegation, whose live-room quota it counts against, and who the report
/// goes to. A second owner would make all three arbitrary. The remedy for a
/// delegation someone regrets is archiving it, exactly as it is for the quota.
async fn refuse_second_subspace_owner(
    conn: &Connection,
    space_id: &str,
    role: &str,
    joining: &str,
) -> Result<(), AppError> {
    if role != "owner" {
        return Ok(());
    }
    match subspace_owner_of(conn, space_id).await? {
        Some(owner) if owner != joining => Err(AppError::Config {
            message: "this conversation was opened by an agent that already owns it; another \
                      participant can join it, but not as its owner"
                .into(),
        }),
        _ => Ok(()),
    }
}

fn subspace_row(row: &turso::Row) -> Result<SubspaceRow, AppError> {
    Ok(SubspaceRow {
        id: row.get::<String>(0).map_err(AppError::db)?,
        parent_space_id: row.get::<String>(1).map_err(AppError::db)?,
        owner_participant_id: row.get::<String>(2).map_err(AppError::db)?,
        parent_action_id: row.get::<Option<String>>(3).map_err(AppError::db)?,
        parent_answer_item_id: row.get::<Option<String>>(4).map_err(AppError::db)?,
        title: row.get::<Option<String>>(5).map_err(AppError::db)?,
        created_at: row.get::<i64>(6).map_err(AppError::db)?,
        archived_at: row.get::<Option<i64>>(7).map_err(AppError::db)?,
    })
}

async fn subspace_rows(
    conn: &Connection,
    where_clause: &str,
    param: Option<&str>,
) -> Result<Vec<SubspaceRow>, AppError> {
    let sql = format!(
        "SELECT s.id, s.parent_space_id, {SUBSPACE_OWNER_SQL}, s.parent_action_id, \
                s.parent_answer_item_id, s.title, s.created_at, s.archived_at \
         FROM space s \
         WHERE s.parent_space_id IS NOT NULL AND {SUBSPACE_OWNER_SQL} IS NOT NULL \
           AND {where_clause} \
         ORDER BY s.created_at ASC"
    );
    let mut rows = match param {
        Some(p) => conn.query(&sql, (Value::Text(p.to_string()),)).await,
        None => conn.query(&sql, ()).await,
    }
    .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(subspace_row(&row)?);
    }
    Ok(out)
}

/// Every sub-space spawned from `parent_space_id`, oldest first (archived
/// included — a parent's history of delegations does not shorten).
pub async fn subspaces_of(
    conn: &Connection,
    parent_space_id: &str,
) -> Result<Vec<SubspaceRow>, AppError> {
    subspace_rows(conn, "s.parent_space_id = ?1", Some(parent_space_id)).await
}

/// Every **live** (non-archived) sub-space this participant owns — the set the
/// per-owner spawn guard counts, and the enumeration a turn driver needs to
/// find the rooms it is responsible for.
pub async fn live_subspaces_owned_by(
    conn: &Connection,
    owner_participant_id: &str,
) -> Result<Vec<SubspaceRow>, AppError> {
    subspace_rows(
        conn,
        &format!("s.archived_at IS NULL AND {SUBSPACE_OWNER_SQL} = ?1"),
        Some(owner_participant_id),
    )
    .await
}

/// Read one space **as a sub-space**: `None` when it has no parent or no owner
/// row, i.e. when it is an ordinary space. The read behind "who do I report to,
/// and where" for a sub-space id.
pub async fn subspace(conn: &Connection, space_id: &str) -> Result<Option<SubspaceRow>, AppError> {
    Ok(subspace_rows(conn, "s.id = ?1", Some(space_id))
        .await?
        .pop())
}

/// Every **live** sub-space, whoever owns it — what a turn driver enumerates
/// when it starts, to pick up the rooms a previous run left mid-delegation.
///
/// Ordered oldest first, so a restart resumes delegations in the order they
/// were opened rather than in whatever order the planner reached them.
pub async fn live_subspaces(conn: &Connection) -> Result<Vec<SubspaceRow>, AppError> {
    subspace_rows(conn, "s.archived_at IS NULL", None).await
}

/// Whether `space_id` is a sub-space that still takes work: it has a parent, it
/// has an owner, and it is not archived.
///
/// One row read on the space's primary key. It is the question asked of every
/// `Change::Space` a driver hears, so it is deliberately narrower than
/// [`subspace`] — no owner join, no columns to build a row out of.
pub async fn is_live_subspace(conn: &Connection, space_id: &str) -> Result<bool, AppError> {
    let mut rows = conn
        .query(
            "SELECT 1 FROM space \
             WHERE id = ?1 AND parent_space_id IS NOT NULL AND archived_at IS NULL",
            (Value::Text(space_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

/// How many turns have been taken in `space_id` — the count a per-delegation
/// turn budget is spent against.
///
/// **Derived, never stored.** A turn ends in exactly one durable act: the
/// `inference` it persists, or the `decision` the decline checkpoint writes
/// instead. Counting those rows is counting turns, and the answer survives a
/// restart because the rows do — an in-memory tally would reset the meter every
/// time the process came back, which is the one way a budget can be escaped.
/// A turn that failed wrote neither and is deliberately not counted: nothing
/// was produced and nothing was persisted to produce it from. No turn writes
/// a generation on failure; a profile may hold `status = 'error'` generations
/// from releases that did, and the terminal-status filter keeps them uncounted.
/// Superseded generations stay counted on purpose — each was a turn that ran.
pub async fn turns_taken_in_space(conn: &Connection, space_id: &str) -> Result<i64, AppError> {
    let mut rows = conn
        .query(
            &format!(
                "SELECT COUNT(*) FROM action \
             WHERE space_id = ?1 AND action_type IN ('inference', 'decision') \
               AND status IN ({FINISHED_STATUSES_SQL})"
            ),
            (Value::Text(space_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<i64>(0).map_err(AppError::db),
        None => Ok(0),
    }
}

/// What a continuation extends: the generation's author and model, whether it
/// stopped at its completion ceiling, and the items it wrote, in order.
#[derive(Debug, Clone)]
pub struct ContinuationSource {
    pub action_type: ActionType,
    pub participant_id: String,
    pub model: Option<String>,
    pub truncated: bool,
    /// Its text is exactly what the model generated (`action.resumable`).
    pub resumable: bool,
    pub items: Vec<Item>,
}

/// The [`ContinuationSource`] of `action_id`, or `None` for no such action.
pub async fn continuation_source(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<ContinuationSource>, AppError> {
    let mut rows = conn
        .query(
            "SELECT participant_id, model, truncated, action_type, resumable FROM action \
             WHERE id = ?1",
            [Value::Text(action_id.to_string())],
        )
        .await
        .map_err(AppError::db)?;
    let Some(row) = rows.next().await.map_err(AppError::db)? else {
        return Ok(None);
    };
    let mut source = ContinuationSource {
        action_type: ActionType::column(&row, 3)?,
        participant_id: row.get::<String>(0).map_err(AppError::db)?,
        model: row.get::<Option<String>>(1).map_err(AppError::db)?,
        truncated: row.get::<i64>(2).map_err(AppError::db)? != 0,
        resumable: row.get::<i64>(4).map_err(AppError::db)? != 0,
        items: Vec::new(),
    };
    drop(rows);
    source.items = action_items(conn, action_id).await?;
    Ok(Some(source))
}

/// One content block read as the item it holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ItemBlock {
    pub block_type: String,
    pub text_content: Option<String>,
    pub data: Option<String>,
    pub tool_name: Option<String>,
    pub tool_call_id: Option<String>,
    pub phase: Option<String>,
    pub tool_namespace: Option<String>,
    pub token_lengths: Option<String>,
}

/// What [`item_block`] reads, of `cb`.
const ITEM_BLOCK_COLUMNS: &str = "cb.block_type, cb.text_content, cb.data, cb.tool_name, \
                                  cb.tool_call_id, cb.phase, cb.tool_namespace, cb.token_lengths";

/// The [`ITEM_BLOCK_COLUMNS`] of `row`, from column `at`.
fn item_block(row: &turso::Row, at: usize) -> Result<ItemBlock, AppError> {
    let text = |i| row.get::<Option<String>>(at + i).map_err(AppError::db);
    Ok(ItemBlock {
        block_type: row.get::<String>(at).map_err(AppError::db)?,
        text_content: text(1)?,
        data: text(2)?,
        tool_name: text(3)?,
        tool_call_id: text(4)?,
        phase: text(5)?,
        tool_namespace: text(6)?,
        token_lengths: text(7)?,
    })
}

/// The items `action_id` wrote, in order ([`crate::turn_items::from_blocks`]).
pub async fn action_items(conn: &Connection, action_id: &str) -> Result<Vec<Item>, AppError> {
    let mut rows = conn
        .query(
            &format!(
                "SELECT {ITEM_BLOCK_COLUMNS} FROM content_block cb \
                 WHERE cb.action_id = ?1 ORDER BY cb.ordinal ASC"
            ),
            [Value::Text(action_id.to_string())],
        )
        .await
        .map_err(AppError::db)?;
    let mut blocks = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        blocks.push(item_block(&row, 0)?);
    }
    Ok(crate::turn_items::from_blocks(&blocks))
}

/// Write `items` as the blocks of `action_id`, in order.
pub async fn insert_item_blocks(
    conn: &Connection,
    action_id: &str,
    items: &[Item],
) -> Result<(), AppError> {
    let blocks = items.iter().filter_map(crate::turn_items::to_block);
    for (ordinal, block) in blocks.enumerate() {
        conn.execute(
            "INSERT INTO content_block (id, action_id, ordinal, block_type, text_content, data, \
                 tool_name, tool_call_id, phase, tool_namespace, token_lengths) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            vec![
                Value::Text(uuid::Uuid::now_v7().to_string()),
                Value::Text(action_id.to_string()),
                Value::Integer(ordinal as i64),
                Value::Text(block.block_type),
                opt_text(&block.text_content),
                opt_text(&block.data),
                opt_text(&block.tool_name),
                opt_text(&block.tool_call_id),
                opt_text(&block.phase),
                opt_text(&block.tool_namespace),
                opt_text(&block.token_lengths),
            ],
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to insert content_block: {e}"),
        })?;
    }
    Ok(())
}

/// The request body the Record keeps for the request that produced
/// `action_id` — the generation's own request row, the last one when there is
/// more than one. `None` when there is none. Its path is its backend's base
/// URL's path, if any, then the route it was asked at
/// ([`crate::turn_items::Wire::path`]), so it is matched by that suffix.
pub async fn generation_request_body(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<Vec<u8>>, AppError> {
    let mut rows = conn
        .query(
            "SELECT request_body FROM request \
             WHERE action_id = ?1 \
               AND (path LIKE '%/v1/chat/completions' OR path LIKE '%/v1/responses') \
               AND request_body IS NOT NULL \
             ORDER BY request_at DESC, id DESC LIMIT 1",
            [Value::Text(action_id.to_string())],
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<Vec<u8>>(0).map_err(AppError::db)?)),
    }
}

/// `(id, text)` of each of an action's quotable ([`QUOTABLE_BLOCK_TYPE`])
/// content blocks that says something, in order — what a driver quotes when it
/// attaches a post to a turn it is about to run. An answer has one for each
/// message it is of. Empty for an action with no text (a decline, a trace).
pub async fn quotable_blocks(
    conn: &Connection,
    action_id: &str,
) -> Result<Vec<(String, String)>, AppError> {
    let mut rows = conn
        .query(
            "SELECT id, text_content FROM content_block \
             WHERE action_id = ?1 AND block_type = ?2 AND text_content != '' \
             ORDER BY ordinal ASC",
            (
                Value::Text(action_id.to_string()),
                Value::Text(QUOTABLE_BLOCK_TYPE.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    let mut blocks = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        blocks.push((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
        ));
    }
    Ok(blocks)
}

/// Whether `participant_id` has already quoted `antecedent_action_id` in
/// `space_id` — the read that answers "has this delegation already been
/// reported?"
///
/// **This is what keeps a delegation's lifecycle derived** rather than stored.
/// A driver's terminal act is a turn in the parent quoting the delegated room's
/// last post; asking whether that edge exists asks whether the room's *current*
/// tail has been reported, which is true after a report, false again the moment
/// somebody posts into the room, and identical after a restart. A status column
/// would have to be written, kept in step with continuation, and believed.
///
/// **Only a generation the parent actually shows answers it.** Current,
/// because a superseded generation shows nobody anything — and in a terminal
/// status and a post type, the same predicate `get_space_tree_data` renders
/// by, because "current" alone is not "visible": a profile may hold a report
/// whose failed regeneration an earlier release wrote as a **current
/// `status = 'error'`** generation carrying the report's replicated edges,
/// which the transcript hides — counting that edge would settle the room on a report
/// the parent cannot show, durably and across restarts. A report regenerated
/// *successfully* carries its edges forward (`prepare_turn`'s replication, the
/// rule `edit_post` has always followed), so the tip still answers; the
/// visibility join is what makes the driver's belief and the reader's
/// footnote the same fact rather than two that can drift, and it errs toward
/// reporting again rather than toward silence.
///
/// **And the owner is the item's original author, not the tip's.** A
/// successful regeneration can mint a new agent (`TurnSelector::Model` when
/// no seated member matches the picked model), and the edges travel with the
/// item: asking the tip's `participant_id` would treat that re-wording as
/// somebody else's quote and the next walk would post a duplicate. The origin
/// generation (`supersedes_action_id IS NULL`) is who opened the item; a
/// fresh quote by anyone else is a different item and still does not settle.
pub async fn has_reference_from(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    antecedent_action_id: &str,
) -> Result<bool, AppError> {
    let sql = format!(
        "SELECT 1 FROM action_antecedent aa \
         JOIN action a ON a.id = aa.action_id \
         JOIN item_current ic ON ic.current_action_id = a.id \
         JOIN action origin ON origin.item_id = a.item_id AND origin.space_id = a.space_id \
           AND origin.supersedes_action_id IS NULL \
         WHERE aa.relation = 'reference' AND aa.antecedent_action_id = ?1 \
           AND a.space_id = ?2 AND origin.participant_id = ?3 \
           AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         LIMIT 1"
    );
    let mut rows = conn
        .query(
            &sql,
            (
                Value::Text(antecedent_action_id.to_string()),
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

/// The most recent **post** `participant_id` wrote in `space_id` **replying
/// directly to `antecedent_action_id`** — the owner's own answer to the post a
/// delegation was opened from, which is where that delegation's report belongs.
///
/// A direct reply rather than any descendant, because the relationship is
/// exact: a spawn happens inside a turn, and that turn persists its answer as a
/// reply to the very post it was answering.
///
/// **"The same post" is the item, not the generation.** A reply edge records
/// the generation that was current when it was written and is never remapped
/// (causality is action ids), while everything that *renders* or *attaches*
/// resolves an edge to its antecedent's item — so an anchor and an answer can
/// name one post through two different generations and still be about it. That
/// is not hypothetical here: a delegation resolves its anchor to the generation
/// the parent currently shows, while the answer of the very turn that opened it
/// keeps the raw antecedent the turn was prepared with, so an edit landing
/// between preparation and the tool put the two in different namespaces.
/// Matching on `aa.antecedent_action_id` missed the answer entirely, and the
/// report then attached to the anchor as that answer's sibling. Joining through
/// the item is the same identity rule the transcript already threads by, and it
/// is what keeps this one rule rather than a second record of which answer
/// belongs to which delegation. Newest — by **commit order**, the
/// one ordering a writer's clock cannot contradict (see [`action_watermark`])
/// — and **a generation the parent shows** (current, terminal status, post
/// type — the transcript's predicate, as settlement reads it): an answer
/// whose failed regeneration an earlier release wrote leaves a current
/// `status = 'error'` tip, and a superseded generation that matched here would
/// end the wait and put the report beneath an answer rendering resolves to
/// nothing — at the conversation root, not under the owner's visible word. With the item's tip
/// hidden nothing of that item matches, so the wait goes on waiting, which is
/// the honest reading: the visible answer is gone until a regeneration lands
/// or the grace alarm ends the wait against the anchor.
///
/// **And the owner is the item's original author, not the tip's** — the same
/// join [`has_reference_from`] uses, for the same reason. A successful
/// regeneration can mint a new agent (`TurnSelector::Model` when no seated
/// member matches the picked model) and the reply edge travels with the item,
/// so asking the tip's `participant_id` would miss the owner's own re-worded
/// answer and wait out the grace alarm, attaching the report to the anchor as
/// a sibling of a word the parent already shows.
///
/// **`after_row` is the line that says *which* answer.** An anchored spawn
/// happens inside the owning agent's turn, so the answer the report belongs
/// under is the one that turn is still to write — and any answer of that owner
/// to that anchor which is already committed is a *different* answer: the
/// generation a regeneration is in the middle of replacing, or a prior reply to
/// the same post. Accepting one of those ends the wait at once and reports
/// beneath an answer the delegation did not come from, while the answer it did
/// come from is still on the wire; if the regeneration in flight then fails,
/// its item's tip is a hidden `error` and the report is left hanging under a
/// generation the parent no longer shows. So a caller that knows a turn is
/// behind the delegation passes the commit-order line the room was opened at
/// ([`subspace_opened_at_row`]) and only answers committed after it are
/// candidates. `None` keeps the unrestricted rule, which is the honest one for
/// a caller with no turn behind it: the newest answer is then the best guess
/// available.
///
/// **It is a `rowid` and not a clock** for the reason [`action_watermark`]
/// gives: every writer samples `now_ms()` above its own transaction, so a
/// timestamp cannot order two writes that raced, while `rowid` is assigned at
/// insert under serialized writers and `action` is append-only — nothing here
/// ever deletes a row, so the sequence cannot be reused.
pub async fn last_reply_by_participant(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    antecedent_action_id: &str,
    after_row: Option<i64>,
) -> Result<Option<String>, AppError> {
    let sql = format!(
        "SELECT a.id FROM action a \
         JOIN action_antecedent aa \
           ON aa.action_id = a.id AND aa.relation = 'reply' \
         JOIN action ante ON ante.id = aa.antecedent_action_id \
         JOIN action anchored ON anchored.id = ?3 \
         JOIN item_current ic ON ic.current_action_id = a.id \
         JOIN action origin ON origin.item_id = a.item_id AND origin.space_id = a.space_id \
           AND origin.supersedes_action_id IS NULL \
         WHERE a.space_id = ?1 AND origin.participant_id = ?2 \
           AND ante.item_id = anchored.item_id AND ante.space_id = anchored.space_id \
           AND a.rowid > ?4 \
           AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY a.rowid DESC LIMIT 1"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Text(antecedent_action_id.to_string()),
            // No line means every row is after it. `rowid` starts at 1.
            Value::Integer(after_row.unwrap_or(0)),
        ])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// The commit-order line a delegated room was opened at: the `rowid` of its
/// **brief**, which [`spawn_subspace_tx`] writes in the same transaction as the
/// room itself and which is therefore the first action the room has.
///
/// **No new state records this** — the fact was already durable. Every action
/// committed before the spawn has a lower `rowid` and every action committed
/// after it a higher one (writers are serialized and `action` is append-only),
/// so the brief *is* the pre-spawn watermark, and it reads the same after a
/// restart as before one because it reads rows. `MIN` rather than a stored
/// brief id for the same reason: the room's own first action is the brief by
/// construction, so there is nothing to keep in step.
pub async fn subspace_opened_at_row(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<i64>, AppError> {
    let mut stmt = conn
        .prepare("SELECT MIN(rowid) FROM action WHERE space_id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => row.get::<Option<i64>>(0).map_err(AppError::db),
    }
}

/// The most recent — by **commit order** — **post** `participant_id` wrote in
/// `space_id`, or `None` when they have written none. The fallback a report
/// takes when its spawn named no anchor — see [`last_reply_by_participant`]
/// for the anchored path, including why only a generation the parent shows
/// may answer (the same `item_current` + visibility predicate) and why the
/// owner is the item's original author, not the tip's.
pub async fn last_post_by_participant(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
) -> Result<Option<String>, AppError> {
    let sql = format!(
        "SELECT a.id FROM action a \
         JOIN item_current ic ON ic.current_action_id = a.id \
         JOIN action origin ON origin.item_id = a.item_id AND origin.space_id = a.space_id \
           AND origin.supersedes_action_id IS NULL \
         WHERE a.space_id = ?1 AND origin.participant_id = ?2 \
           AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY a.rowid DESC LIMIT 1"
    );
    let mut rows = conn
        .query(
            &sql,
            (
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// How deep a space sits in the `parent_space_id` chain: 0 for a space nobody
/// spawned, 1 for a sub-space of one of those, and so on.
///
/// Cycle-guarded. The column is a self-referencing FK with no cycle
/// constraint, and this walk is a spawn-time guard — the one place a cycle
/// would turn into a hang rather than a wrong answer.
pub async fn space_depth(conn: &Connection, space_id: &str) -> Result<i64, AppError> {
    let mut depth = 0;
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut cursor = space_id.to_string();
    while seen.insert(cursor.clone()) {
        let mut rows = conn
            .query(
                "SELECT parent_space_id FROM space WHERE id = ?1",
                (Value::Text(cursor.clone()),),
            )
            .await
            .map_err(AppError::db)?;
        let Some(row) = rows.next().await.map_err(AppError::db)? else {
            break;
        };
        match row.get::<Option<String>>(0).map_err(AppError::db)? {
            Some(parent) => {
                depth += 1;
                cursor = parent;
            }
            None => break,
        }
    }
    Ok(depth)
}

/// The capabilities a space holds, by name.
pub async fn space_capabilities(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<SpaceCapabilityRow>, AppError> {
    let mut rows = conn
        .query(
            "SELECT name, config FROM space_capability WHERE space_id = ?1 ORDER BY name ASC",
            (Value::Text(space_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(SpaceCapabilityRow {
            name: row.get::<String>(0).map_err(AppError::db)?,
            config: row.get::<String>(1).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// Test-only seam: seed a capability on a space. See
/// `AppCore::test_grant_space_capability` for why the attenuation gate cannot
/// be tested in both directions without one.
///
/// **Compiled out of release builds, not merely hidden from the docs.** The
/// read seams beside it (`space_footprint_counts`, `space_is_archived`) are
/// `#[doc(hidden)]` alone because a read cannot forge state; this one *mints a
/// capability*, which is the one thing the whole attenuation model exists to
/// make impossible outside a spawn. `#[doc(hidden)]` gates documentation and
/// nothing else, so a release-built dependent could link it and hand itself a
/// grant no parent held.
#[doc(hidden)]
#[cfg(any(test, feature = "test-support"))]
pub(crate) async fn test_insert_space_capability(
    conn: &Connection,
    space_id: &str,
    name: &str,
    config: &str,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO space_capability (space_id, name, config) VALUES (?1, ?2, ?3)",
        (
            Value::Text(space_id.to_string()),
            Value::Text(name.to_string()),
            Value::Text(config.to_string()),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Whether a participant row carries a model of its own — the configuration a
/// **new** space sees, since nothing but the notify policy is overridden into
/// one. An agent without one is skipped by every planner
/// (`Inner::mechanical_plan`), so seating it schedules nothing.
fn has_model(p: &ParticipantRow) -> bool {
    p.persona
        .model_ref
        .as_deref()
        .is_some_and(|m| !m.trim().is_empty())
}

/// Everything a spawn needs, with every id already minted by the caller so the
/// outcome can be reported without re-reading what was just written.
///
/// Crate-private with [`spawn_subspace_tx`]: it is that write's argument, and
/// an argument type reachable from outside is the write reachable from outside.
pub(crate) struct SubspacePlan<'a> {
    pub space_id: &'a str,
    pub parent_space_id: &'a str,
    pub owner_participant_id: &'a str,
    pub title: Option<&'a str>,
    pub brief: &'a str,
    pub brief_action_id: &'a str,
    pub brief_item_id: &'a str,
    /// The post in the parent this delegation is being opened from — the turn's
    /// own target, which the caller knows and this door cannot derive. Written
    /// to `space.parent_action_id` and validated to be a post the parent
    /// **currently shows** (current generation, terminal status, post type).
    pub parent_action_id: Option<&'a str>,
    /// The item the spawning turn will write its answer under — which turn is
    /// asking, which the anchor alone cannot say. Written to
    /// `space.parent_answer_item_id`, unvalidated on purpose: at this moment
    /// the answer does not exist, so there is nothing to check it against, and
    /// the report's own lookup is what decides whether a visible post of it has
    /// landed. `None` for a caller with no turn behind it.
    pub answer_item_id: Option<&'a str>,
    /// Global agents to seat beside the owner, deduped and in requested order.
    pub participant_ids: &'a [String],
    /// Capability names requested; each must already be held by the parent,
    /// and each is **copied** from the parent's row rather than composed here.
    pub capabilities: &'a [String],
    pub now: i64,
}

/// Mint a sub-space, or say why not — one `BEGIN IMMEDIATE` transaction that
/// **decides every guard at the write**.
///
/// Each guard reads state a concurrent window can change (a membership, a
/// retirement, another spawn, an archival), so asking them before the writer is
/// reserved would let two spawns pass a limit only one of them may. The whole
/// question therefore lives inside the transaction, and a refusal rolls back to
/// exactly nothing.
///
/// The guards, in the order a caller would want them explained:
///
/// 1. the parent exists;
/// 2. the spawner is a **live global agent** and a live member of the parent.
///    Global because a space-owned participant cannot be referenced into
///    another space at all (the pinned scope echo makes that declarative) — so
///    the rule that lets an agent own a room elsewhere is the same rule that
///    lets it join one;
/// 3. the new space's depth would not exceed [`MAX_SPAWN_DEPTH`];
/// 4. the owner holds fewer than [`MAX_LIVE_SUBSPACES_PER_OWNER`] live
///    sub-spaces (archiving one frees a slot);
/// 5. every requested capability is one the **parent** already holds, its
///    config copied verbatim — the monotonicity check, which composes down a
///    chain for free because each sub-space's snapshot is the only thing its
///    own children can be granted from;
/// 6. every requested sub-agent is a live global agent (the
///    `add_global_participant` rule, asked here so the refusal is the spawn's).
///
/// Then, in one commit: the space row (parent, the anchor and the spawning
/// turn's answer item, the parent's `cascade_limit`
/// and `router_model`, **born stamped** — an agent minted this deliberately,
/// exactly as a promotion mints a notebook), the owner's `role = 'owner'`
/// membership, each sub-agent as a `member` with `override_notify_policy =
/// 'all'` (what makes a human-less room live: the seeded policies only fire on
/// human posts, and the override is per-membership, so the agents' own global
/// rows are untouched), the brief as the first post, and the capability rows.
///
/// **No human membership row.** This is a new creation door, not
/// `instantiate_template` — which joins the shared human unconditionally, and
/// whose template agents have nothing to do with a delegation.
///
/// **Crate-private, like every other raw write in this module.** The guards
/// above are the ones that can only be decided against live state; the ones
/// that decide against the *caller's own values* — a brief that is empty or
/// nothing but whitespace — sit in front of the transaction, in
/// `crate::Inner::spawn_subspace`, because a value cannot be raced and a
/// message belongs where a caller can read it rather than after a rollback.
/// That split is only sound while this door is unreachable from outside: a
/// dependent holding it could commit a room opened by a blank brief, which
/// would then plan and bill turns off a post that says nothing. Privatizing is
/// the same cure the membership writers took, and for the same reason —
/// repeating the check here would put one rule in two places to drift apart.
pub(crate) async fn spawn_subspace_tx(
    conn: &Connection,
    plan: &SubspacePlan<'_>,
) -> Result<Result<String, SpawnRefusal>, AppError> {
    write_tx_unless_refused(conn, spawn_subspace_tx_body(conn, plan)).await
}

async fn spawn_subspace_tx_body(
    conn: &Connection,
    plan: &SubspacePlan<'_>,
) -> Result<Result<String, SpawnRefusal>, AppError> {
    macro_rules! refuse {
        ($r:expr) => {
            return Ok(Err($r))
        };
    }

    // (1) the parent, and the two settings a sub-space inherits from it:
    // `cascade_limit` (attenuation-flavoured — a delegation never gets a
    // looser runaway guard than the room it was delegated from) and
    // `router_model` (a panel wants routing exactly as much as its parent
    // did).
    // **Exists, is still open, and what it passes down — one read.** The
    // parent being *archived* refuses a spawn for the same reason an archived
    // space takes no new turns: a room minted under a closed conversation is
    // work nobody asked to continue, and nothing about archival makes the
    // parent row or the owner's membership stop looking live. It is reachable
    // rather than theoretical — a turn already past `prepare_turn` runs to
    // completion by design, so an archival landing mid-turn leaves the owner's
    // spawn call still to come. Read here rather than inherited from that turn
    // for the same reason refinement re-reads it: two calls, and the archival
    // can land between them.
    let Some(parent) = get_space(conn, plan.parent_space_id).await? else {
        refuse!(SpawnRefusal::UnknownParent {
            space_id: plan.parent_space_id.to_string(),
        });
    };
    if parent.archived_at.is_some() {
        refuse!(SpawnRefusal::ParentArchived {
            space_id: plan.parent_space_id.to_string(),
        });
    }
    let parent_cascade_limit = parent.cascade_limit;
    let parent_router_model = parent.router_model;

    // (2) the spawner. **Its base config is what the sub-space will see** —
    // the spawn copies no overrides, so a model supplied by an override in the
    // parent does not travel — which is why the model is read from the row
    // rather than from the parent's effective view.
    let owner = match get_participant(conn, plan.owner_participant_id).await? {
        Some(p)
            if p.scope == "global"
                && p.kind == ParticipantKind::Agent
                && p.removed_at.is_none()
                && is_space_member(conn, plan.parent_space_id, plan.owner_participant_id)
                    .await? =>
        {
            p
        }
        _ => refuse!(SpawnRefusal::SpawnerNotEligible {
            participant_id: plan.owner_participant_id.to_string(),
        }),
    };
    if !has_model(&owner) {
        refuse!(SpawnRefusal::NoModelConfigured {
            participant_id: plan.owner_participant_id.to_string(),
            label: Some(owner.persona.label.clone()),
        });
    }

    // (2b) the anchor, when one was named: the post in the parent this
    // delegation is being opened from. Decided at the write like every other
    // guard — and it must be a generation the parent **shows**, not merely a
    // row that was once a post there. A superseded wording, or a failed
    // regeneration's hidden `error` tip, would let the room run and bill, then
    // wait for a reply nobody can write to that id; after grace the report
    // would attach to an item whose tip is not renderable and land at the
    // conversation root. The transcript's own predicate is the whole of
    // "somewhere here to report back to".
    if let Some(anchor) = plan.parent_action_id
        && !is_visible_post_in_space(conn, plan.parent_space_id, anchor).await?
    {
        refuse!(SpawnRefusal::AnchorNotInParent {
            action_id: anchor.to_string(),
        });
    }

    // (2c) somewhere for the report to land. **Refused here rather than
    // discovered there**, because the asymmetry is total: a refused spawn costs
    // nothing at all, while a delegation that runs its turns and then finds no
    // post to reply to has spent real money on work nobody will ever be told
    // about. An anchor is itself such a post (guard 2b proved it), so this only
    // ever bites a caller with no turn behind it opening a delegation from a
    // conversation where nothing has been said.
    if plan.parent_action_id.is_none()
        && last_action_in_space(conn, plan.parent_space_id)
            .await?
            .is_none()
    {
        refuse!(SpawnRefusal::NothingToReportTo);
    }

    // (3) depth.
    let depth = space_depth(conn, plan.parent_space_id).await? + 1;
    if depth > MAX_SPAWN_DEPTH {
        refuse!(SpawnRefusal::TooDeep {
            depth,
            limit: MAX_SPAWN_DEPTH,
        });
    }

    // (4) live sub-spaces per owner.
    let live = live_subspaces_owned_by(conn, plan.owner_participant_id).await?;
    if live.len() as i64 >= MAX_LIVE_SUBSPACES_PER_OWNER {
        refuse!(SpawnRefusal::TooManyLiveSubspaces {
            live: live.len() as i64,
            limit: MAX_LIVE_SUBSPACES_PER_OWNER,
        });
    }

    // (5) attenuation. The parent's snapshot is the whole of what may be
    // granted, so a chain attenuates without anyone walking it: what B may
    // give C is what B was given, which was a subset of what A held.
    let held = space_capabilities(conn, plan.parent_space_id).await?;
    let mut granted: Vec<SpaceCapabilityRow> = Vec::new();
    for name in plan.capabilities {
        match held.iter().find(|c| &c.name == name) {
            Some(c) => granted.push(c.clone()),
            None => refuse!(SpawnRefusal::CapabilityNotHeld {
                name: name.to_string(),
            }),
        }
    }

    // (6) how many sub-agents. Every seat is written with
    // `override_notify_policy = 'all'`, so each one answers every post in the
    // room and each of those answers notifies all the others: the work a
    // spawn schedules grows with the square of the roster and the cascade
    // guard is the only thing that ever stops it. A panel is the point, but a
    // panel is small.
    if plan.participant_ids.len() as i64 > MAX_SUBAGENTS_PER_SPAWN {
        refuse!(SpawnRefusal::TooManySubagents {
            requested: plan.participant_ids.len() as i64,
            limit: MAX_SUBAGENTS_PER_SPAWN,
        });
    }

    // (7) the sub-agents themselves — the same three rules as the owner, in
    // the same order and for the same reasons. **Eligible**: a space-owned or
    // retired participant cannot be referenced into another space at all.
    // **Still in the parent**: the seats a delegation names are resolved
    // against the roster its turn was prepared from, which is deliberate (the
    // name a model reads is the name that resolves) and is a *snapshot* — so
    // a departure landing between that snapshot and this write leaves a
    // candidate that still resolves to somebody who has left. Asked here, at
    // the write, because that is the only place it cannot be raced: seating a
    // departed member would put an agent in a room opened from a conversation
    // it is not in, and hand its backend a brief drawn from that conversation.
    // The owner's own membership is asked one guard up for the same reason,
    // and this is that rule applied to the other side of the roster.
    // **Modelled**: the sub-space sees each participant's base configuration,
    // and an agent with no model of its own is skipped by every planner, so
    // seating one would report a spawn that scheduled nothing.
    for id in plan.participant_ids {
        match get_participant(conn, id).await? {
            Some(p)
                if p.scope == "global"
                    && p.kind == ParticipantKind::Agent
                    && p.removed_at.is_none() =>
            {
                if !is_space_member(conn, plan.parent_space_id, id).await? {
                    refuse!(SpawnRefusal::ParticipantHasLeft {
                        participant_id: id.to_string(),
                        label: Some(p.persona.label.clone()),
                    });
                }
                if !has_model(&p) {
                    refuse!(SpawnRefusal::NoModelConfigured {
                        participant_id: id.to_string(),
                        label: Some(p.persona.label.clone()),
                    });
                }
            }
            // No name to give: the row may not be readable at all, and a row
            // that is may be a kind this never had a roster name for.
            _ => refuse!(SpawnRefusal::ParticipantNotEligible {
                participant_id: id.to_string(),
                label: None,
            }),
        }
    }

    // The title the room carries in the Library. An explicit one, or the
    // brief's opening line, has already been chosen by the caller; what is
    // left is a brief that yields no line at all (pure markdown scaffolding,
    // say). A row with neither a title nor a snippet — briefs are not what
    // `first_user_text` reads — would be unrecognizable, and refusing the
    // spawn would punish a model for its formatting, so the room takes the
    // name of the agent answerable for it.
    //
    // **The owner's label alone, not a sentence about it.** A title is
    // persisted, and a persisted string can never pass through the
    // presentation layer's translations — so anything this crate writes there
    // is read as-is in every language. A label is a *name*: it is already
    // whatever its owner called it, it is locale-neutral by nature, and it
    // says the one thing a reader scanning the Library needs (whose room this
    // is). A phrase like "Delegated by …" would have been English copy stored
    // in the database, which is exactly what the layering keeps out of here —
    // this crate ships no user-facing strings.
    let title = plan
        .title
        .map(str::to_string)
        .unwrap_or_else(|| owner.persona.label.clone());

    // ---- writes -----------------------------------------------------------
    //
    // `touched_at` is written **in the insert**, so this function never calls
    // `touch_space` and has no stamp ordering to get wrong. A sub-space is born
    // stamped for the reason a notebook is: an agent minted it on purpose, and
    // the brief below means it could never have been reaped anyway.
    conn.execute(
        "INSERT INTO space \
         (id, parent_space_id, parent_action_id, parent_answer_item_id, title, linkability, \
          cascade_limit, router_model, created_at, touched_at) \
         VALUES (?1, ?2, ?7, ?8, ?3, 'unlinked', ?4, ?5, ?6, ?6)",
        (
            Value::Text(plan.space_id.to_string()),
            Value::Text(plan.parent_space_id.to_string()),
            Value::Text(title.clone()),
            Value::Integer(parent_cascade_limit),
            opt_str(parent_router_model.as_deref()),
            Value::Integer(plan.now),
            opt_str(plan.parent_action_id),
            opt_str(plan.answer_item_id),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert sub-space: {e}"),
    })?;

    // **The owner's policy is written, not inherited.** Leaving the override
    // NULL means the room adopts whatever that agent's global row happens to
    // say, and a shared agent configured `notify_policy = 'all'` is ordinary —
    // it would then be scheduled by the first helper's answer, and its own
    // answer would wake every notify-all helper again, so a spawn's work grows
    // with the square of the roster until the cascade guard stops it. The
    // sub-agents are `all` on purpose (nothing else would ever wake them in a
    // room with no human); the owner must not be.
    //
    // `'human'` rather than `'explicit'`, and the difference only shows once
    // somebody joins: both are silent among agents, but `'human'` means the
    // agent answerable for the delegation answers *the human who came to look
    // at it*, which is what that agent is for, while `'explicit'` would leave
    // it deaf to them. It is also the seeded default, so the owner behaves like
    // an ordinary agent toward people and stays quiet among its helpers.
    // Neither choice is how the owner's own turns get driven — the
    // orchestration layer plans those deliberately through its own channel —
    // so this decides one thing only: who a post in this room wakes.
    insert_participant_ref(
        conn,
        RosterOwner::Space(plan.space_id),
        &ParticipantRefRow {
            participant_id: plan.owner_participant_id.to_string(),
            role: "owner".to_string(),
            joined_at: plan.now,
            override_label: None,
            override_model_ref: None,
            override_system_prompt: None,
            override_notify_policy: Some("human".to_string()),
        },
        false,
    )
    .await?;
    for id in plan.participant_ids {
        insert_participant_ref(
            conn,
            RosterOwner::Space(plan.space_id),
            &ParticipantRefRow {
                participant_id: id.to_string(),
                role: "member".to_string(),
                joined_at: plan.now,
                override_label: None,
                override_model_ref: None,
                override_system_prompt: None,
                // The one override a spawn writes, and the reason a human-less
                // room is not inert: the seeded `human` policy fires only on a
                // human-authored post, and there will never be one here.
                override_notify_policy: Some("all".to_string()),
            },
            false,
        )
        .await?;
    }

    insert_action(
        conn,
        &ActionEntry {
            id: plan.brief_action_id.to_string(),
            item_id: plan.brief_item_id.to_string(),
            ..ActionEntry::new(
                ActionType::Brief,
                plan.space_id.to_string(),
                plan.owner_participant_id.to_string(),
                plan.now,
            )
        },
    )
    .await?;
    insert_text_content_block(
        conn,
        &uuid::Uuid::now_v7().to_string(),
        plan.brief_action_id,
        0,
        "text",
        plan.brief,
    )
    .await?;

    for c in &granted {
        conn.execute(
            "INSERT INTO space_capability (space_id, name, config) VALUES (?1, ?2, ?3)",
            (
                Value::Text(plan.space_id.to_string()),
                Value::Text(c.name.clone()),
                Value::Text(c.config.clone()),
            ),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to insert space capability: {e}"),
        })?;
    }

    Ok(Ok(title))
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Participants (scope-owned) + space templates
//
// Every participant row has exactly one scope: 'global' (the shared library —
// today "User"), 'space' (owned by one space), or 'template' (owned by one
// template). The config columns live ONLY on `participant`. Reference tables
// (space_participant / space_template_participant) point at globals only (the
// pinned `participant_scope='global'` echo + composite FK make that
// declarative) and carry per-membership overrides. A space's/template's
// participant set = its owned rows ∪ its referenced globals; the effective
// config of a referenced global is COALESCE(override, global config).
// ---------------------------------------------------------------------------

/// How a participant takes part: what a template, a space or the library gives
/// an agent, and what a copy between them carries. Its **seed** is not here:
/// a copy deliberately does not take it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Persona {
    pub label: String,
    pub model_ref: Option<String>,
    pub system_prompt: Option<String>,
    pub notify_policy: String,
    /// The reasoning level its turns ask for; `None` = the model's default.
    pub reasoning_effort: Option<ReasoningEffort>,
}

/// A participant's own row — the config lives here (scope-owned).
#[derive(Clone, Debug)]
pub struct ParticipantRow {
    pub id: String,
    pub scope: String,
    pub owner_space_id: Option<String>,
    pub owner_template_id: Option<String>,
    pub kind: ParticipantKind,
    pub persona: Persona,
    pub role: String,
    pub removed_at: Option<i64>,
    /// The sampler seed the participant's own turns are sent with
    /// ([`read_seed`]).
    pub seed: Option<u32>,
}

/// The effective (override-resolved) view of one member of a space or template:
/// owned rows contribute their own config; referenced globals contribute
/// `COALESCE(override, global config)`. `source` is "owned" | "referenced";
/// `scope` is the underlying participant row's scope (needed for the composite
/// echo when recording actions or copying references).
#[derive(Clone, Debug)]
pub struct EffectiveParticipantRow {
    pub participant_id: String,
    pub scope: String,
    pub source: ParticipantSource,
    pub kind: ParticipantKind,
    /// Every field but the reasoning effort may be a membership's override.
    pub persona: Persona,
    pub role: String,
    /// The participant row's own seed: a sampling setting, with no
    /// per-membership override.
    pub seed: Option<u32>,
}

/// One reference row (a membership pointing at a global), with its overrides —
/// the unit the projections copy between spaces and templates.
#[derive(Clone, Debug)]
pub struct ParticipantRefRow {
    pub participant_id: String,
    pub role: String,
    pub joined_at: i64,
    pub override_label: Option<String>,
    pub override_model_ref: Option<String>,
    pub override_system_prompt: Option<String>,
    pub override_notify_policy: Option<String>,
}

impl ParticipantRefRow {
    fn from_row(row: &turso::Row) -> Result<Self, AppError> {
        Ok(Self {
            participant_id: row.get::<String>(0).map_err(AppError::db)?,
            role: row.get::<String>(1).map_err(AppError::db)?,
            joined_at: row.get::<i64>(2).map_err(AppError::db)?,
            override_label: row.get::<Option<String>>(3).map_err(AppError::db)?,
            override_model_ref: row.get::<Option<String>>(4).map_err(AppError::db)?,
            override_system_prompt: row.get::<Option<String>>(5).map_err(AppError::db)?,
            override_notify_policy: row.get::<Option<String>>(6).map_err(AppError::db)?,
        })
    }
}

/// A `reasoning_effort` column, read as its level (the schema's `CHECK`
/// admits nothing else).
fn effort_column(row: &turso::Row, index: usize) -> Result<Option<ReasoningEffort>, AppError> {
    match row.get::<Option<String>>(index).map_err(AppError::db)? {
        None => Ok(None),
        Some(text) => ReasoningEffort::parse(&text)
            .map(Some)
            .ok_or_else(|| AppError::Database {
                message: format!("unknown reasoning_effort `{text}`"),
            }),
    }
}

// --- participant table -----------------------------------------------------

/// The largest seed a participant carries: every backend kind takes it as a
/// seed (a local model's is 32 bits, and `u32::MAX` asks it for a random
/// one). The schema's CHECK holds the column to the same range.
pub const MAX_PARTICIPANT_SEED: u32 = u32::MAX - 1;

/// A participant's `seed` column at `index`: `None` for NULL.
fn read_seed(row: &turso::Row, index: usize) -> Result<Option<u32>, AppError> {
    row.get::<Option<i64>>(index)
        .map_err(AppError::db)?
        .map(|seed| {
            u32::try_from(seed).map_err(|_| AppError::Database {
                message: "a participant's seed is outside its range".into(),
            })
        })
        .transpose()
}

/// Who a participant row belongs to: its scope, and the space or template that
/// owns it.
#[derive(Clone, Copy, Debug)]
pub enum ParticipantOwner<'a> {
    /// The shared library.
    Global,
    Space(&'a str),
    Template(&'a str),
}

/// A participant row to insert.
pub struct ParticipantEntry<'a> {
    pub id: &'a str,
    pub owner: ParticipantOwner<'a>,
    pub kind: ParticipantKind,
    pub role: &'a str,
    pub persona: &'a Persona,
    /// Transport/forensic linkage, not configuration: a copied row has none.
    pub provider_id: Option<&'a str>,
    pub created_at: i64,
}

/// Insert a participant row.
///
/// A row a space owns **stamps its space** — a space's agent roster
/// is part of its configuration footprint, and both doors that grow it (the
/// roster's Add, and the model picker's mint of an agent for an unmatched
/// model) are changes to the space. Instantiation uses this primitive too and
/// takes its stamp back at the end of its own transaction, which is where the
/// birth-vs-change distinction belongs (see [`instantiate_template`]).
pub async fn insert_participant(
    conn: &Connection,
    entry: &ParticipantEntry<'_>,
) -> Result<(), AppError> {
    // **Before the insert, not after.** turso autocommits each statement, so a
    // stamp written afterwards leaves a window in which the new participant is
    // durable and its space still reads untouched — long enough for a disposal
    // to take the space and the row together, after which the stamp updates
    // nothing and the roster change is simply gone. Marking first can only
    // over-mark (a failed insert leaves a space nothing changed looking
    // touched), which costs a listing row.
    if let ParticipantOwner::Space(space_id) = entry.owner {
        touch_space(conn, space_id, entry.created_at).await?;
    }
    let (scope, owner_space_id, owner_template_id) = match entry.owner {
        ParticipantOwner::Global => ("global", None, None),
        ParticipantOwner::Space(id) => ("space", Some(id), None),
        ParticipantOwner::Template(id) => ("template", None, Some(id)),
    };
    let persona = entry.persona;
    conn.execute(
        "INSERT INTO participant \
         (id, scope, owner_space_id, owner_template_id, kind, label, model_ref, \
          system_prompt, notify_policy, role, provider_id, created_at, reasoning_effort) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        (
            Value::Text(entry.id.to_string()),
            Value::Text(scope.to_string()),
            opt_str(owner_space_id),
            opt_str(owner_template_id),
            Value::Text(entry.kind.as_str().into()),
            Value::Text(persona.label.clone()),
            opt_text(&persona.model_ref),
            opt_text(&persona.system_prompt),
            Value::Text(persona.notify_policy.clone()),
            Value::Text(entry.role.to_string()),
            opt_str(entry.provider_id),
            Value::Integer(entry.created_at),
            opt_str(persona.reasoning_effort.map(ReasoningEffort::as_str)),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert participant: {e}"),
    })?;
    Ok(())
}

const PARTICIPANT_COLUMNS: &str = "id, scope, owner_space_id, owner_template_id, kind, label, \
     model_ref, system_prompt, notify_policy, role, removed_at, reasoning_effort, seed";

/// The participant [`PARTICIPANT_COLUMNS`] select.
fn participant_row(row: &turso::Row) -> Result<ParticipantRow, AppError> {
    Ok(ParticipantRow {
        id: row.get::<String>(0).map_err(AppError::db)?,
        scope: row.get::<String>(1).map_err(AppError::db)?,
        owner_space_id: row.get::<Option<String>>(2).map_err(AppError::db)?,
        owner_template_id: row.get::<Option<String>>(3).map_err(AppError::db)?,
        kind: ParticipantKind::column(row, 4)?,
        persona: Persona {
            label: row.get::<String>(5).map_err(AppError::db)?,
            model_ref: row.get::<Option<String>>(6).map_err(AppError::db)?,
            system_prompt: row.get::<Option<String>>(7).map_err(AppError::db)?,
            notify_policy: row.get::<String>(8).map_err(AppError::db)?,
            reasoning_effort: effort_column(row, 11)?,
        },
        role: row.get::<String>(9).map_err(AppError::db)?,
        removed_at: row.get::<Option<i64>>(10).map_err(AppError::db)?,
        seed: read_seed(row, 12)?,
    })
}

/// Fetch one participant's own row by id.
pub async fn get_participant(
    conn: &Connection,
    id: &str,
) -> Result<Option<ParticipantRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {PARTICIPANT_COLUMNS} FROM participant WHERE id = ?1",
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(participant_row(&row)?)),
    }
}

/// Update a participant's own config columns (label, model_ref, system_prompt,
/// notify_policy, role, seed). Editing a global edits it everywhere; editing an owned
/// row edits that space/template only. Each `Some` replaces; the inner `Option`
/// clears/sets the two nullable columns.
///
/// **Liveness rides the `WHERE`, so retirement wins terminally** (Codex review,
/// PR #279). Save and Retire are independent operations in independent slots,
/// and a `bridge`d core call runs to completion even after its gpui task is
/// replaced — so a Save started in another window can commit *after* a
/// retirement. Updating by `id` alone let that stale write rename a retired
/// participant, and since the trail renders an author's byline by joining this
/// row, the record retirement promises to leave alone changed silently
/// underneath it. Asking `removed_at` here rather than in a caller's earlier
/// read is what makes the answer terminal: no interleaving can put a live read
/// in front of a write that lands after the retirement.
///
/// `false` therefore means "nothing to set, or nothing live to set it on"; the
/// caller distinguishes them (the read only *explains* a write that struck
/// nothing — it never decides one).
///
/// **The pristineness stamp is written first, and unconditionally.** turso
/// autocommits each statement, so stamping after a successful update leaves a
/// window in which the edit is durable and the space still reads as untouched
/// — precisely the state a reaper must never see. Stamping first can only
/// over-mark (a refused write leaves a space that nothing changed looking
/// touched), which costs a Library row; the other order costs the edit.
pub async fn update_participant_config(
    conn: &Connection,
    id: &str,
    write: &PersonaWrite,
    now: i64,
) -> Result<bool, AppError> {
    let mut sets: Vec<String> = Vec::new();
    let mut params: Vec<Value> = vec![Value::Text(id.to_string())];
    if let Some(l) = &write.label {
        params.push(Value::Text(l.clone()));
        sets.push(format!("label = ?{}", params.len()));
    }
    if let Some(m) = &write.model_ref {
        params.push(opt_str(m.as_deref()));
        sets.push(format!("model_ref = ?{}", params.len()));
    }
    if let Some(s) = &write.system_prompt {
        params.push(opt_str(s.as_deref()));
        sets.push(format!("system_prompt = ?{}", params.len()));
    }
    if let Some(n) = &write.notify_policy {
        params.push(Value::Text(n.clone()));
        sets.push(format!("notify_policy = ?{}", params.len()));
    }
    if let Some(e) = &write.reasoning_effort {
        params.push(opt_str(e.map(ReasoningEffort::as_str)));
        sets.push(format!("reasoning_effort = ?{}", params.len()));
    }
    if let Some(r) = &write.role {
        params.push(Value::Text(r.clone()));
        sets.push(format!("role = ?{}", params.len()));
    }
    if let Some(seed) = &write.seed {
        params.push(seed.map_or(Value::Null, |s| Value::Integer(i64::from(s))));
        sets.push(format!("seed = ?{}", params.len()));
    }
    if sets.is_empty() {
        return Ok(false);
    }
    // Liveness, plus whatever the caller believed it was editing.
    let mut premise = String::from(" AND removed_at IS NULL");
    match &write.premise {
        ScopePremise::Any => {}
        ScopePremise::Global => premise.push_str(" AND scope = 'global'"),
        ScopePremise::SpaceOwned { space_id } => {
            params.push(Value::Text(space_id.clone()));
            premise.push_str(&format!(
                " AND scope = 'space' AND owner_space_id = ?{}",
                params.len()
            ));
        }
    }
    if let Some(expected) = &write.model_premise {
        params.push(opt_str(expected.as_deref()));
        premise.push_str(&format!(" AND model_ref IS ?{}", params.len()));
    }
    let sql = format!(
        "UPDATE participant SET {} WHERE id = ?1{premise}",
        sets.join(", ")
    );
    touch_space_of_participant(conn, id, now).await?;
    let n = conn.execute(&sql, params).await.map_err(AppError::db)?;
    Ok(n > 0)
}

/// Whether a participant row exists and has not been retired/removed — the
/// liveness question a write asks **inside its own transaction** when it cannot
/// carry the predicate in its statement (see `memory::Inner::remember`).
pub async fn participant_is_live(conn: &Connection, id: &str) -> Result<bool, AppError> {
    Ok(get_participant(conn, id)
        .await?
        .is_some_and(|p| p.removed_at.is_none()))
}

/// Soft-remove a participant row (global: library soft-remove; owned:
/// left/deactivated). The row survives so `action.participant_id` references
/// stay resolvable.
///
/// **Private, like every other raw membership write in this module.** Retiring
/// a shared agent is not one statement: it has to archive the spaces that
/// existed only because of that agent — its notebook, and every sub-space it
/// owned — or it leaves rooms the Library still lists whose owner is absent
/// from their own roster. [`retire_participant_tx`] is that operation, and
/// this is one third of it. Exported, it would have been a way to perform the
/// first third alone.
async fn soft_remove_participant(conn: &Connection, id: &str, now: i64) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE participant SET removed_at = ?2 WHERE id = ?1 AND removed_at IS NULL",
            (Value::Text(id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

/// Owned participants of a space (`scope='space'`, not removed).
pub async fn list_space_owned_participants(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<ParticipantRow>, AppError> {
    owned_participants(conn, RosterOwner::Space(space_id)).await
}

/// Owned participants of a template (`scope='template'`, not removed).
pub async fn list_template_owned_participants(
    conn: &Connection,
    template_id: &str,
) -> Result<Vec<ParticipantRow>, AppError> {
    owned_participants(conn, RosterOwner::Template(template_id)).await
}

async fn owned_participants(
    conn: &Connection,
    owner: RosterOwner<'_>,
) -> Result<Vec<ParticipantRow>, AppError> {
    let owner_col = owner.owned_column();
    let sql = format!(
        "SELECT {PARTICIPANT_COLUMNS} \
         FROM participant WHERE {owner_col} = ?1 AND removed_at IS NULL \
         ORDER BY created_at, id"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(owner.id().to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(participant_row(&row)?);
    }
    Ok(out)
}

/// Hard-delete a template's owned participants (used to replace the set on
/// update). Safe: template-owned rows are never referenced (references point at
/// globals only, and actions can't reference template scope).
pub async fn delete_template_owned_participants(
    conn: &Connection,
    template_id: &str,
) -> Result<(), AppError> {
    conn.execute(
        "DELETE FROM participant WHERE scope = 'template' AND owner_template_id = ?1",
        (Value::Text(template_id.to_string()),),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

// --- promotion: space-owned agent → global identity --------------

/// A **validated** persona to write onto a participant's own config columns —
/// the resolved form of a `ParticipantUpdate` (label trimmed and checked,
/// notify policy checked, the two nullable columns already reduced to
/// set-or-clear). Produced once in `lib.rs` so an ordinary edit and a promotion
/// that carries one cannot drift on what an update *means*.
#[derive(Clone, Debug, Default)]
pub struct PersonaWrite {
    pub label: Option<String>,
    pub model_ref: Option<Option<String>>,
    pub system_prompt: Option<Option<String>>,
    pub notify_policy: Option<String>,
    pub reasoning_effort: Option<Option<ReasoningEffort>>,
    /// The participant's `role` column — only the seeding paths set it.
    pub role: Option<String>,
    /// The sampler seed its own turns are sent with; the inner `None` clears
    /// it.
    pub seed: Option<Option<u32>>,
    /// **What the caller believed it was editing.** Liveness is not the whole
    /// premise of a config write: an editor opened on a *space-owned* row was
    /// composed against a persona that promotion moves out from under it, and a
    /// write that carries only `removed_at IS NULL` will happily republish the
    /// old values to every space the agent has since joined. Carried into the
    /// statement, the premise makes that stale write strike nothing (Codex
    /// review, PR #279).
    pub premise: ScopePremise,
    /// **The model the caller believed the row holds**, when the write was
    /// derived from it (the newer-weights switch). `Some` makes a row whose
    /// model has since changed strike nothing; `None` asks nothing of it.
    pub model_premise: Option<Option<String>>,
}

/// The scope a config write was composed against.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ScopePremise {
    /// No premise — the write is about a row by id alone.
    #[default]
    Any,
    /// This space's own row (the inspector's owned-agent editor).
    SpaceOwned { space_id: String },
    /// A shared identity (the Agents pane; the inspector's "Everyone" mode).
    Global,
}

impl PersonaWrite {
    /// Whether it would write nothing at all (every column left alone).
    pub fn is_empty(&self) -> bool {
        self.label.is_none()
            && self.model_ref.is_none()
            && self.system_prompt.is_none()
            && self.notify_policy.is_none()
            && self.reasoning_effort.is_none()
            && self.seed.is_none()
    }

    /// Apply it, reporting whether any row changed. Every caller writes through
    /// here, so "a persona write" is one statement builder
    /// ([`update_participant_config`]) with one set of semantics.
    pub async fn apply(
        &self,
        conn: &Connection,
        participant_id: &str,
        now: i64,
    ) -> Result<bool, AppError> {
        update_participant_config(conn, participant_id, self, now).await
    }
}

/// A membership to write **inside** another transaction — the cross-space grant.
///
/// The blocked-follow → grant → retry loop's middle step is ordinary
/// membership, and for a space-owned agent it can only follow a promotion. Two
/// calls would be two transactions: the promotion could land and the grant be
/// refused, leaving an agent shared (irreversibly — promotion is one-way) for a
/// grant the reader asked for and did not get. So the grant travels *with* the
/// promotion, as an argument, exactly as the persona does.
#[derive(Clone, Debug)]
pub struct MembershipGrant<'a> {
    pub space_id: &'a str,
    pub role: &'a str,
}

/// What [`promote_participant_tx`] writes — one struct rather than nine
/// positional arguments.
pub struct Promotion<'a> {
    pub participant_id: &'a str,
    pub home_space_id: &'a str,
    pub role: &'a str,
    pub notebook_space_id: &'a str,
    pub notebook_title: &'a str,
    /// A membership in **another** space to grant in the same transaction
    /// ("Share this agent and add it to *A* as an observer"). The caller has
    /// already established that the space exists and is not the home space (a
    /// second insert on the same PK would fail the whole transaction).
    pub grant: Option<MembershipGrant<'a>>,
    /// A persona to adopt **in the promoting transaction**, if the caller is
    /// carrying one (the GUI's "Share this agent…" promotes what its editor is
    /// showing). Inside the same transaction *and behind the same guard*, so a
    /// promotion that loses a race takes the persona write back with it.
    pub persona: Option<&'a PersonaWrite>,
    pub now: i64,
}

/// Promote a space-owned agent to a **global** identity, in place and in one
/// transaction. Same row, same id — so authorship, provenance and memory
/// continuity are structural rather than stitched. Copy-projection was
/// rejected: it fragments past posts, memory blocks and reference edges across
/// two identities, which is the opposite of what promotion exists to create.
///
/// Four writes, all or nothing:
///
/// 1. `owner_space_id → NULL`, `scope → 'global'` on the participant row. The
///    pinned `participant_scope` echo on every past `action` and every
///    `memory_block` follows via `ON UPDATE CASCADE` — see the schema comments
///    there and `turso_enforcement_smoke` case (e).
/// 2. The optional [`Promotion::persona`], onto the row that statement just
///    proved was still ours to promote.
/// 3. A `space_participant` reference row for the **former owner space**, with
///    NULL overrides. Ownership no longer implies membership, and NULL
///    overrides mean the effective config (`COALESCE(override, config)`) is
///    byte-identical to what it was: the space's persona is preserved exactly.
/// 4. The agent's private **notebook space** (`space.notebook_owner_participant_id`),
///    referenced into by the agent itself, hidden from the Library listing.
///
/// The caller has already validated *what* may be promoted (kind, scope, the
/// shared "User", removal) and what the persona may say; this is the mechanics —
/// **plus the one check that cannot be done ahead of the transaction**, below.
pub(crate) async fn promote_participant_tx(
    conn: &Connection,
    promotion: &Promotion<'_>,
) -> Result<(), AppError> {
    write_tx(conn, promote_participant_tx_body(conn, promotion)).await
}

async fn promote_participant_tx_body(
    conn: &Connection,
    promotion: &Promotion<'_>,
) -> Result<(), AppError> {
    let participant_id = promotion.participant_id;
    // Sharing an agent changes the space that owned it — it loses an owned
    // participant and gains a reference to a shared one. Stamped explicitly
    // rather than left to the membership insert below, because the flip is
    // what the change *is*, and `touch_space_of_participant` cannot see it
    // afterwards (the statement nulls the owner it would have derived from).
    touch_space(conn, promotion.home_space_id, promotion.now).await?;
    // Both key columns move in one statement: the three-way scope/owner CHECK
    // must hold at statement end, and the cascade fires off the (id, scope)
    // parent key.
    //
    // **This statement is the transaction's own gate**, not a repeat of the
    // caller's. The caller read the row a moment ago; another window sharing or
    // removing the same agent in between is what the predicate catches, and
    // catching it *here* is what lets everything after it — the persona above
    // all — roll back as one. `removed_at` rides the same predicate for the
    // same reason.
    let n = conn
        .execute(
            "UPDATE participant SET scope = 'global', owner_space_id = NULL \
             WHERE id = ?1 AND scope = 'space' AND removed_at IS NULL",
            (Value::Text(participant_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
    if n == 0 {
        return Err(AppError::Database {
            message: format!(
                "participant {participant_id} was no longer a live space-owned row to promote"
            ),
        });
    }
    if let Some(persona) = promotion.persona {
        persona.apply(conn, participant_id, promotion.now).await?;
    }
    insert_space_participant(
        conn,
        promotion.home_space_id,
        participant_id,
        promotion.role,
        promotion.now,
    )
    .await?;
    insert_notebook_space(
        conn,
        promotion.notebook_space_id,
        participant_id,
        promotion.notebook_title,
        promotion.now,
    )
    .await?;
    insert_space_participant(
        conn,
        promotion.notebook_space_id,
        participant_id,
        "owner",
        promotion.now,
    )
    .await?;
    // The grant. Inside the transaction the scope flip has just proved
    // this row live and space-owned, so the membership cannot be joined onto a
    // retired agent and a refusal anywhere above takes the grant back with it.
    if let Some(grant) = &promotion.grant {
        insert_space_participant(
            conn,
            grant.space_id,
            participant_id,
            grant.role,
            promotion.now,
        )
        .await?;
    }
    Ok(())
}

/// Create an agent's private notebook space. A real space in every respect —
/// only `notebook_owner_participant_id` distinguishes it, which is what the Library
/// listing filters on and what the agent-management surface will look it up by.
pub async fn insert_notebook_space(
    conn: &Connection,
    id: &str,
    participant_id: &str,
    title: &str,
    created_at: i64,
) -> Result<(), AppError> {
    // Born stamped: a notebook exists because a human shared an agent, which
    // is as deliberate a gesture as naming a conversation. The disposal
    // predicate excludes notebooks outright as well — two locks on the one
    // mistake that would cost an agent the residence of its core memory.
    conn.execute(
        "INSERT INTO space (id, parent_space_id, title, linkability, \
                            notebook_owner_participant_id, created_at, touched_at) \
         VALUES (?1, NULL, ?2, 'unlinked', ?3, ?4, ?4)",
        (
            Value::Text(id.to_string()),
            Value::Text(title.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert notebook space: {e}"),
    })?;
    Ok(())
}

/// The notebook space of a global agent, if it has one.
pub async fn notebook_space_for(
    conn: &Connection,
    participant_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT id FROM space WHERE notebook_owner_participant_id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(participant_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// One row of the **global agent library** — a shared identity plus the door to
/// its notebook (see [`list_global_agents`]).
#[derive(Clone, Debug)]
pub struct GlobalAgentRow {
    pub id: String,
    pub label: String,
    pub model_ref: Option<String>,
    pub system_prompt: Option<String>,
    pub notify_policy: String,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The sampler seed its turns are sent with ([`read_seed`]).
    pub seed: Option<u32>,
    /// The agent's private notebook space, `None` for a global agent that has
    /// none. Only promotion creates one, and it does so in the same
    /// transaction as the scope flip — so a `None` here is a row from some
    /// future path that mints globals another way, never a half-promoted one.
    pub notebook_space_id: Option<String>,
}

/// The live **global agents** — the shared agent library.
///
/// `kind = 'agent'` is what keeps the two seeded non-agent globals out: the
/// shared human ("User") and Eidola-the-system are global rows too, and neither
/// is a colleague anyone manages. The notebook is **joined here rather than
/// looked up per row**, because the only consumer is a roster that offers the
/// notebook door on every line.
///
/// Ordered by the label the reader sees (id breaking ties), so the management
/// surface and any future listing agree on an order a person can predict.
pub async fn list_global_agents(conn: &Connection) -> Result<Vec<GlobalAgentRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT p.id, p.label, p.model_ref, p.system_prompt, p.notify_policy, s.id, \
                    p.reasoning_effort, p.seed \
             FROM participant p \
             LEFT JOIN space s ON s.notebook_owner_participant_id = p.id \
             WHERE p.scope = 'global' AND p.kind = 'agent' AND p.removed_at IS NULL \
             ORDER BY p.label, p.id",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(GlobalAgentRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            label: row.get::<String>(1).map_err(AppError::db)?,
            model_ref: row.get::<Option<String>>(2).map_err(AppError::db)?,
            system_prompt: row.get::<Option<String>>(3).map_err(AppError::db)?,
            notify_policy: row.get::<String>(4).map_err(AppError::db)?,
            notebook_space_id: row.get::<Option<String>>(5).map_err(AppError::db)?,
            reasoning_effort: effort_column(&row, 6)?,
            seed: read_seed(&row, 7)?,
        });
    }
    Ok(out)
}

/// What [`grant_space_membership_tx`] did — the decision it took *inside* the
/// transaction, reported so the caller can build its outcome and decide what to
/// announce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrantDecision {
    /// The row was space-owned: promoted, and the membership written in the
    /// same transaction. Carries what the promotion minted.
    Promoted {
        home_space_id: String,
        notebook_space_id: String,
    },
    /// The row was already a shared global: membership joined (or revived).
    Joined,
    /// It was already a live member of this space — nothing to do. A competing
    /// promotion that granted this very destination lands here.
    AlreadyAMember,
}

/// **Grant `participant_id` membership of `space_id`, promoting first if — and
/// only if — the row is still space-owned.** The cross-space grant, with the branch
/// moved inside the transaction.
///
/// The picker's snapshot cannot decide this. It records whether a candidate was
/// shared when the *list* landed, and another window sharing that agent before
/// the reader confirms makes the snapshot a lie: a caller branching on it asked
/// for a promotion of an already-global row, which is refused — for a
/// membership that could simply have been added, and (when the competing
/// promotion granted this very space) about a state that already held (Codex
/// review, PR #280). So the scope is read where the write happens, under the
/// same `BEGIN`, and each branch still carries its own premise into its own
/// statement: `promote_participant_tx_body`'s `WHERE scope = 'space'` and
/// `ensure_space_participant`'s `WHERE EXISTS (… removed_at IS NULL)`.
///
/// The caller's up-front refusals (unknown space, unknown/retired participant,
/// not an agent, the shared human, a template-scoped row) still belong to the
/// caller: they are typed errors a reader can act on, and finding them out in
/// here would be a rollback where a message belongs.
pub(crate) async fn grant_space_membership_tx(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    role: &str,
    notebook_space_id: &str,
    now: i64,
) -> Result<GrantOutcome, AppError> {
    write_tx(
        conn,
        grant_space_membership_tx_body(
            conn,
            space_id,
            participant_id,
            role,
            notebook_space_id,
            now,
        ),
    )
    .await
}

/// Join a global into a space and answer with the membership **as of the
/// commit** — the insert-or-revive plus the read that describes it, in one
/// transaction.
///
/// `add_global_participant` used to run the join and then read the roster
/// outside any transaction, which is the same window the grant had: a removal
/// or retirement landing in between made the read find nothing, and the call
/// reported a failure for a join that had committed (Codex review, PR #280).
/// `None` means the join struck nothing — the liveness premise expired — with
/// nothing written and nothing to announce.
pub(crate) async fn join_space_participant_tx(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    role: &str,
    now: i64,
) -> Result<Option<(bool, EffectiveParticipantRow)>, AppError> {
    write_tx(conn, async {
        // A sub-space has exactly one owner and it is minted with the room.
        refuse_second_subspace_owner(conn, space_id, role, participant_id).await?;
        let joined = ensure_space_participant(conn, space_id, participant_id, role, now).await?;
        let member = space_participants(conn, space_id)
            .await?
            .into_iter()
            .find(|m| m.participant_id == participant_id);
        Ok::<_, AppError>(member.map(|m| (joined, m)))
    })
    .await
}

/// What the grant did **and what it left behind** — the membership as of the
/// commit point.
///
/// The caller's answer is built here rather than from a roster read *after* the
/// transaction, because between that commit and that read another window can
/// remove the membership or retire the agent: the read then finds nothing and
/// the call returns an error about an operation that committed — and, for a
/// space-owned candidate, committed an **irreversible promotion** (Codex
/// review, PR #280). That is precisely the failure-message-beside-a-committed-
/// write state this transaction exists to prevent, reintroduced one line after
/// it. A result that describes the commit point cannot be overtaken by what
/// happens next.
#[derive(Clone, Debug)]
pub struct GrantOutcome {
    pub decision: GrantDecision,
    /// The membership as the transaction wrote it — effective label, role and
    /// overrides, read inside the same `BEGIN IMMEDIATE`.
    pub member: EffectiveParticipantRow,
}

async fn grant_space_membership_tx_body(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    role: &str,
    notebook_space_id: &str,
    now: i64,
) -> Result<GrantOutcome, AppError> {
    let row = get_participant(conn, participant_id)
        .await?
        .ok_or_else(|| AppError::NotConfigured {
            message: format!("participant not found: {participant_id}"),
        })?;
    if row.removed_at.is_some() {
        return Err(AppError::Config {
            message: format!(
                "{} has been retired and cannot rejoin a space",
                row.persona.label
            ),
        });
    }
    // A sub-space has exactly one owner and it is minted with the room. Asked
    // before the already-a-member shortcut so the refusal is about the role the
    // caller asked for rather than silently satisfied by a lesser membership.
    refuse_second_subspace_owner(conn, space_id, role, participant_id).await?;
    // Already a live member: satisfied. This is the whole point of deciding
    // here — the competing promotion may have granted this very space, and an
    // operation that reports failure about a state that already holds is
    // telling the reader something untrue.
    let already = space_participants(conn, space_id)
        .await?
        .into_iter()
        .find(|m| m.participant_id == participant_id);
    if let Some(member) = already {
        return Ok(GrantOutcome {
            decision: GrantDecision::AlreadyAMember,
            member,
        });
    }
    let decision = match row.scope.as_str() {
        "global" => {
            ensure_space_participant(conn, space_id, participant_id, role, now).await?;
            GrantDecision::Joined
        }
        "space" => {
            let home_space_id = row
                .owner_space_id
                .clone()
                .ok_or_else(|| AppError::Internal {
                    message: "space-owned participant has no owner space".into(),
                })?;
            // The promotion writes the home membership itself, so a grant
            // naming the home space is satisfied by it rather than written
            // twice (a second insert on the same key fails the transaction) —
            // `promote_participant`'s own rule, applied here.
            let grant = (space_id != home_space_id).then_some(MembershipGrant { space_id, role });
            let notebook_title = format!("{} — notebook", row.persona.label);
            promote_participant_tx_body(
                conn,
                &Promotion {
                    participant_id,
                    home_space_id: &home_space_id,
                    role: &row.role,
                    notebook_space_id,
                    notebook_title: &notebook_title,
                    grant,
                    persona: None,
                    now,
                },
            )
            .await?;
            GrantDecision::Promoted {
                home_space_id,
                notebook_space_id: notebook_space_id.to_string(),
            }
        }
        other => {
            return Err(AppError::Config {
                message: format!(
                    "{} belongs to a space template, not a space, so it cannot be given \
                     membership (scope: {other})",
                    row.persona.label
                ),
            });
        }
    };
    // Read **inside** the transaction: the membership this write just made, as
    // of the commit point. A row missing here is a genuine failure of the write
    // (and rolls back with it), never the race a post-commit read invents.
    let member = space_participants(conn, space_id)
        .await?
        .into_iter()
        .find(|m| m.participant_id == participant_id)
        .ok_or_else(|| AppError::Internal {
            message: format!("membership for {participant_id} vanished inside its own write"),
        })?;
    Ok(GrantOutcome { decision, member })
}

/// One candidate for the grant picker — an agent a reader could give membership
/// of a space (see [`list_grantable_agents`]).
#[derive(Clone, Debug)]
pub struct GrantableAgentRow {
    pub id: String,
    pub label: String,
    /// Already a shared identity, so the grant is plain membership. `false` is
    /// a space-owned agent, whose grant is promotion + membership in one
    /// transaction ([`promote_participant_tx`] carrying a [`MembershipGrant`]).
    pub shared: bool,
    /// The title of the space that owns it (`None` when shared, or when its
    /// home space is untitled) — what names the agent to a reader who knows it
    /// from somewhere else.
    pub home_space_title: Option<String>,
}

/// The agents that could be granted membership of `space_id`, as the viewer
/// may see them (the grant picker).
///
/// Three exclusions, each a rule rather than a nicety:
///
/// - **Already a member** — of either kind (a space's own agent, or a global
///   already referenced in). Offering a grant that would change nothing is the
///   fake affordance the honest-states rule exists to prevent.
/// - **Not an agent, or retired** — the shared human and Eidola-the-system are
///   globals nobody grants, and a retired agent cannot rejoin a space
///   (`add_global_participant` refuses one; the picker must not offer it).
/// - **Owned by a space the viewer does not take part in** — the listing is a
///   read like any other, so it obeys the same ACL: without this it would
///   announce the existence of agents (and, through `home_space_title`, of
///   conversations) in spaces the viewer has no part in, which is exactly the
///   leak rule 4 exists to close. A global has no home space to leak, so it is
///   listed unconditionally.
///
/// Ordered by label, the name the reader sees.
pub async fn list_grantable_agents(
    conn: &Connection,
    space_id: &str,
    viewer_participant_id: &str,
) -> Result<Vec<GrantableAgentRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT p.id, p.label, p.scope = 'global', s.title \
             FROM participant p \
             LEFT JOIN space s ON s.id = p.owner_space_id \
             WHERE p.kind = 'agent' AND p.removed_at IS NULL \
               AND p.scope IN ('global', 'space') \
               AND COALESCE(p.owner_space_id, '') <> ?1 \
               AND NOT EXISTS ( \
                   SELECT 1 FROM space_participant r \
                   WHERE r.participant_id = p.id AND r.space_id = ?1 \
                     AND r.left_at IS NULL \
               ) \
               AND ( \
                   p.scope = 'global' \
                   OR EXISTS ( \
                       SELECT 1 FROM participant v \
                       WHERE v.id = ?2 AND v.owner_space_id = p.owner_space_id \
                         AND v.removed_at IS NULL \
                   ) \
                   OR EXISTS ( \
                       SELECT 1 FROM space_participant vr \
                       JOIN participant v ON v.id = vr.participant_id \
                       WHERE vr.participant_id = ?2 \
                         AND vr.space_id = p.owner_space_id \
                         AND vr.left_at IS NULL AND v.removed_at IS NULL \
                   ) \
               ) \
             ORDER BY p.label, p.id",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(viewer_participant_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let shared = row.get::<i64>(2).map_err(AppError::db)? != 0;
        out.push(GrantableAgentRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            label: row.get::<String>(1).map_err(AppError::db)?,
            shared,
            home_space_title: row.get::<Option<String>>(3).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// What a retirement did: whether it retired anything, and how many spaces the
/// **Library lists** it archived on the way (the notebook is never one — the
/// listing excludes notebooks in both its branches — so this counts sub-spaces
/// and is what decides whether the caller announces a listing change).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retirement {
    pub retired: bool,
    /// How many spaces the Library lists were archived — what the `SpaceIndex`
    /// emission is decided from. Never counts the notebook.
    pub listed_spaces_archived: i64,
    /// **Every space this retirement closed**, notebook included, so the
    /// caller can do what every archival door does: announce each one and end
    /// any wait it was holding. A count cannot say *which*, and the rooms are
    /// exactly the things a delegation can be registered against.
    pub archived_spaces: Vec<String>,
}

/// Retire a global agent: the soft-remove **and** the archival of every space
/// that exists only because of it — its notebook, and any sub-space it still
/// owns — in one transaction ("archival tied to retirement").
///
/// **The notebook** belongs here because it exists only for the agent: a
/// retired agent whose notebook stayed open would leave a live space nobody
/// owns, and an archived notebook beside a live agent would take away the
/// residence its next `core` memory block needs.
///
/// **A sub-space it owns belongs here for the first of those reasons, sharpened
/// by what ownership carries.** Retirement soft-removes the participant and
/// deliberately leaves its membership rows standing, and every membership
/// *question* then answers "no" ([`is_space_member`], [`space_participants`]) —
/// so a live sub-space left behind is a room the Library still lists, whose
/// owner is named by [`subspace_owner_of`] and absent from its own roster,
/// whose planning can never reach that agent again, and which still counts
/// against a live-room quota nothing can now spend. No door could repair it
/// either: `refuse_second_subspace_owner` correctly refuses a replacement
/// owner, because ownership is not transferable. Archiving dissolves the
/// question instead of answering it — the room stops being live, so it holds
/// no quota, schedules nothing, and is no longer a Library row promising work
/// that cannot happen. The transcript survives in full: archival is a
/// visibility choice, not a deletion, and neither membership nor the human
/// read bypass filters on it, so everyone who could read the room yesterday
/// still can.
///
/// **Refusing the retirement was the alternative and was rejected.** It would
/// let one stuck delegation make a shared agent unretirable, which is the
/// opposite of what retirement is for, and it would contradict the notebook
/// arm standing beside it in this very function.
///
/// **The agent's own rooms are selected by ownership, and what hangs beneath
/// them goes with them.** The statement selects by *ownership*, not by descent,
/// so it reaches the agent's sub-spaces at every depth and nobody else's rooms
/// *by that clause* — and then [`archive_rooms_under_a_closed_one`] closes what
/// those rooms had delegated onward, whoever owns it. A nested room's owner is
/// not being retired, but its *purpose* is: it exists to serve the conversation
/// above it, and that conversation is closed, so its report is a turn an
/// archived parent refuses and its delegation would stay outstanding forever.
///
/// The participant row itself always survives (soft-remove), so every
/// `action.participant_id` in the trail stays resolvable; retirement is about
/// the *library*, never the history.
pub(crate) async fn retire_participant_tx(
    conn: &Connection,
    participant_id: &str,
    now: i64,
) -> Result<Retirement, AppError> {
    let (retirement, forgotten) = write_tx(conn, async {
        let done = retire_participant_tx_body(conn, participant_id, now).await?;
        let forgotten = forget_unsendable_cache_keys(conn).await?;
        Ok((done, forgotten))
    })
    .await?;
    if forgotten > 0 {
        truncate_log_after_forgetting_keys(conn).await;
    }
    Ok(retirement)
}

async fn retire_participant_tx_body(
    conn: &Connection,
    participant_id: &str,
    now: i64,
) -> Result<Retirement, AppError> {
    if !soft_remove_participant(conn, participant_id, now).await? {
        return Ok(Retirement {
            retired: false,
            listed_spaces_archived: 0,
            archived_spaces: Vec::new(),
        });
    }
    // **Read before written, on both arms**, because the caller needs the ids
    // and not only the count: every door that closes a room announces it and
    // ends any wait it was holding (see [`Retirement::archived_spaces`]), and a
    // rows-affected figure cannot say *which*. The predicate is the same in the
    // select and the update, so the two describe one set — nothing can land in
    // between, the whole body being one `BEGIN IMMEDIATE` transaction.
    const LIVE_NOTEBOOK_OF: &str = "notebook_owner_participant_id = ?1 AND archived_at IS NULL";
    // Owner-scoped, so depth is irrelevant and nobody else's room is reached.
    // The membership predicate is [`SUBSPACE_OWNER_SQL`]'s, minus its
    // tie-break: that fragment names *the* owner where this asks *is an owner*,
    // which is the same set while the write guards hold and the safer of the
    // two if one ever did not.
    const LIVE_ROOMS_OWNED_BY: &str = "archived_at IS NULL AND parent_space_id IS NOT NULL \
               AND EXISTS ( \
                   SELECT 1 FROM space_participant r \
                   WHERE r.space_id = space.id AND r.participant_id = ?1 \
                     AND r.role = 'owner' AND r.left_at IS NULL \
               )";
    let notebook = space_ids_where(conn, LIVE_NOTEBOOK_OF, participant_id).await?;
    let rooms = space_ids_where(conn, LIVE_ROOMS_OWNED_BY, participant_id).await?;
    conn.execute(
        &format!(
            "UPDATE space SET archived_at = ?2, touched_at = COALESCE(touched_at, ?2) \
         WHERE {LIVE_NOTEBOOK_OF}"
        ),
        (Value::Text(participant_id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to archive the retired agent's notebook: {e}"),
    })?;
    let archived = conn
        .execute(
            &format!(
                "UPDATE space SET archived_at = ?2, touched_at = COALESCE(touched_at, ?2) \
             WHERE {LIVE_ROOMS_OWNED_BY}"
            ),
            (Value::Text(participant_id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to archive the retired agent's sub-spaces: {e}"),
        })?;
    // And the delegations *those* rooms were themselves running, at any depth
    // and whoever owns them — see [`archive_rooms_under_a_closed_one`]. A room
    // exists to serve the conversation above it, so one that can never report
    // is not a room somebody else is still answerable for; it is work nobody
    // will ever be told the result of. Counted into the listing figure because
    // every sub-space is a Library row.
    let beneath = archive_rooms_under_a_closed_one(conn, now).await?;
    Ok(Retirement {
        retired: true,
        // The *listing* figure counts what the Library shows: every sub-space,
        // and never the notebook, which it has never listed.
        listed_spaces_archived: archived as i64 + beneath.len() as i64,
        // The *announcement* set is every space this closed, notebook
        // included — a room can be opened from one, so a wait can be
        // registered against one.
        archived_spaces: notebook.into_iter().chain(rooms).chain(beneath).collect(),
    })
}

/// The ids of the spaces matching `predicate`, whose single bind parameter is
/// `?1` — the read half of an archival that has to name what it closed.
async fn space_ids_where(
    conn: &Connection,
    predicate: &str,
    bind: &str,
) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare(&format!("SELECT id FROM space WHERE {predicate}"))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(bind.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(out)
}

/// Whether a participant is a member of one space — **owned row ∪ live
/// reference row, and in both cases a live participant**: the same membership
/// definition [`participant_spaces`] and [`space_participants`] read from their
/// two sides, asked of a single space. This is the cross-space ACL:
/// reference *creation* and reference *following* both gate on it.
///
/// **Membership means live membership.** Retirement soft-removes the
/// participant and deliberately leaves its `space_participant` rows standing —
/// the trail still records where the agent worked — so a question that asked
/// only about the row went on answering "member" for an agent the human had
/// just taken out of service. A turn binds its tools to the responding
/// participant when it starts, so a retirement landing between two rounds left
/// a live `read_post` holding a retired id, still opening the conversations it
/// had belonged to (Codex review, PR #279). What ends availability is therefore
/// the *question*, asked here at the boundary rather than by sweeping `left_at`
/// onto every membership row: one rule that covers any future
/// availability-ending state, that leaves the historical record undisturbed,
/// and that no racing grant can slip past (`add_global_participant` refuses a
/// retired participant, and a row created anyway would still not answer here).
/// `space_participants` already read membership this way; these two had drifted
/// from the definition their own docs claimed. Rendering paths are untouched on
/// purpose — "who wrote this post" must keep naming retired authors.
///
/// Deliberately **not** filtered on `space.archived_at`: archiving is a Library
/// visibility choice, not a departure. A member of an archived space is still a
/// member, and quoting or following into one is exactly as permitted as it was
/// the day before it was archived. (`participant_spaces` filters archived spaces
/// because it renders a *listing*.)
pub async fn is_space_member(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
) -> Result<bool, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT EXISTS ( \
                 SELECT 1 FROM participant p \
                 WHERE p.id = ?2 AND p.owner_space_id = ?1 AND p.removed_at IS NULL \
             ) OR EXISTS ( \
                 SELECT 1 FROM space_participant r \
                 JOIN participant p ON p.id = r.participant_id \
                 WHERE r.participant_id = ?2 AND r.space_id = ?1 \
                   AND r.left_at IS NULL AND p.removed_at IS NULL \
             )",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(false),
        Some(row) => Ok(row.get::<i64>(0).map_err(AppError::db)? != 0),
    }
}

/// Whether a viewer may **read** a space: a live member, or a human reading
/// anything that is not an agent's notebook.
///
/// This is the one place membership is widened, and every edge of the widening
/// is deliberate.
///
/// **Why it exists.** An agent-spawned sub-space has no human member by
/// construction, so under membership alone the rooms an agent opens on the
/// human's behalf — spending the human's account, on work the human asked for
/// — would be the one thing the human could not oversee. Oversight is the
/// justification, so the bypass is scoped to exactly what oversight needs:
///
/// * **Reads only.** Writing into a space still means joining it, so the
///   roster the models see stays truthful about who is in the room.
/// * **Human viewers only** (`kind = 'human'`, live). Every model-facing gate
///   goes on asking [`is_space_member`] — `read_post`'s per-call follow check,
///   the reference-authoring gate, `participant_spaces` — so nothing an agent
///   can reach is affected by this function's existence.
/// * **Never a notebook.** A notebook is an agent's own residence rather than
///   its work: the space the cross-space permission model names as *the* privacy this rule exists for,
///   and the one whose backlinks are already withheld from the human who opens
///   it from Settings. A sub-space is the opposite — delegated work, on the
///   reader's behalf, with nothing private about it. Keeping the notebook
///   clause is what lets both facts stand at once, and it is the whole of the
///   difference between them.
///
/// So: a human may read any conversation their agents are having *with each
/// other*, and no conversation an agent is having *with itself*.
///
/// A retired participant answers `false` here as everywhere else; the shared
/// human cannot be retired, so that clause is for future humans rather than
/// today's one.
pub async fn may_read_space(
    conn: &Connection,
    space_id: &str,
    viewer_participant_id: &str,
) -> Result<bool, AppError> {
    if is_space_member(conn, space_id, viewer_participant_id).await? {
        return Ok(true);
    }
    let mut rows = conn
        .query(
            "SELECT EXISTS ( \
                 SELECT 1 FROM participant \
                 WHERE id = ?2 AND kind = 'human' AND removed_at IS NULL \
             ) AND EXISTS ( \
                 SELECT 1 FROM space \
                 WHERE id = ?1 AND notebook_owner_participant_id IS NULL \
             )",
            (
                Value::Text(space_id.to_string()),
                Value::Text(viewer_participant_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(false),
        Some(row) => Ok(row.get::<i64>(0).map_err(AppError::db)? != 0),
    }
}

/// One post read through a `reference` edge (the membership-gated
/// follow): everything needed to render it in the wire format, for an action
/// that may live in another space — so it is a **concrete generation** read by
/// id, not a tree walk. `space_title` is `None` for an untitled space.
#[derive(Clone, Debug)]
pub struct ReferencedPostRow {
    pub space_id: String,
    pub space_title: Option<String>,
    pub item_id: String,
    /// Effective label of the author in *its own* space (the override applies
    /// where the post was written, which is where it is being read from).
    pub participant_label: String,
    pub action_type: ActionType,
    /// The action's `text` blocks, concatenated in ordinal order (`thinking`
    /// and tool blocks are never part of the readable transcript).
    pub text: String,
    /// This generation's creation time, epoch ms — the followed post's header
    /// stamp. A follow names a *concrete* generation and is never remapped, so
    /// this is that generation's own time.
    pub created_at: i64,
}

/// Read one action as a referenced post. `None` when the action doesn't exist
/// **or is not a post**.
///
/// The post-type filter is defense in depth, not the primary gate: a reference
/// may only be *created* against a post (`crate::Inner::validate_reference_spec`
/// refuses anything else), but a reference edge that predates that gate — or
/// arrives through some future writer below it — must not become a door into a
/// first-person tool trace, a decision, or another participant's memory block.
/// The follow reports "not a readable post" and stops.
///
/// The caller is responsible for the membership gate — this is the read that
/// runs *after* it passes.
pub async fn referenced_post(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<ReferencedPostRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT a.space_id, s.title, a.item_id, \
                    {POST_AUTHOR_LABEL_SQL}, a.action_type, a.created_at \
             FROM action a \
             JOIN space s ON s.id = a.space_id \
             JOIN participant p ON p.id = a.participant_id \
             LEFT JOIN space_participant sp \
                    ON sp.space_id = a.space_id AND sp.participant_id = a.participant_id \
             WHERE a.id = ?1 AND a.action_type IN ({POST_TYPES_SQL})",
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let Some(row) = rows.next().await.map_err(AppError::db)? else {
        return Ok(None);
    };
    let space_id = row.get::<String>(0).map_err(AppError::db)?;
    let space_title = row.get::<Option<String>>(1).map_err(AppError::db)?;
    let item_id = row.get::<String>(2).map_err(AppError::db)?;
    let participant_label = row.get::<String>(3).map_err(AppError::db)?;
    let action_type = ActionType::column(&row, 4)?;
    let created_at = row.get::<i64>(5).map_err(AppError::db)?;

    // The readable transcript is `text` blocks only — the same rule both
    // context queries apply, so a persisted `thinking` block stays a
    // render-side disclosure and never travels through a follow.
    let mut stmt = conn
        .prepare(
            "SELECT text_content FROM content_block \
             WHERE action_id = ?1 AND block_type = 'text' \
             ORDER BY ordinal ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut text = String::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        if let Some(t) = row.get::<Option<String>>(0).map_err(AppError::db)? {
            text.push_str(&t);
        }
    }

    Ok(Some(ReferencedPostRow {
        space_id,
        space_title,
        item_id,
        participant_label,
        action_type,
        text,
        created_at,
    }))
}

/// Every space a participant is a member of — **owned rows ∪ live references,
/// and in both cases a live participant** ([`is_space_member`] states why
/// retirement has to be visible here). The same membership definition
/// [`space_participants`] reads from the other side. This is the boundary for
/// everything cross-space: `list_my_spaces` reaches exactly these and
/// nothing else.
///
/// Rows carry the same activity signals as [`list_spaces`], and notebooks are
/// **included** — an agent's own notebook is one of its spaces.
pub async fn participant_spaces(
    conn: &Connection,
    participant_id: &str,
) -> Result<Vec<SpaceListRow>, AppError> {
    let sql = format!(
        "SELECT {SPACE_LIST_COLUMNS} \
         FROM space s \
         LEFT JOIN action a ON a.space_id = s.id \
              AND a.action_type IN ({POST_TYPES_SQL}) \
              AND a.status IN ({FINISHED_STATUSES_SQL}) \
              AND NOT EXISTS ( \
                  SELECT 1 FROM action sup WHERE sup.supersedes_action_id = a.id \
              ) \
         WHERE s.archived_at IS NULL \
           AND ( \
               EXISTS ( \
                   SELECT 1 FROM participant p \
                   WHERE p.id = ?1 AND p.owner_space_id = s.id AND p.removed_at IS NULL \
               ) \
               OR EXISTS ( \
                   SELECT 1 FROM space_participant r \
                   JOIN participant p ON p.id = r.participant_id \
                   WHERE r.participant_id = ?1 AND r.space_id = s.id \
                     AND r.left_at IS NULL AND p.removed_at IS NULL \
               ) \
           ) \
         GROUP BY s.id, s.title, s.created_at, s.archived_at \
         ORDER BY last_activity_at DESC"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(participant_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        // **Deliberately never a parent here.** This read is model-facing
        // (`list_my_spaces`), and membership is its whole boundary: naming
        // the conversation a delegated room was opened from would report a
        // space the asking agent may well not be in, from a listing that
        // exists to report only the ones it is.
        out.push(space_list_row(&row, None)?);
    }
    Ok(out)
}

// --- reference tables (references to globals + overrides) -------------------

/// Reference a global into a space (pinned `participant_scope='global'`, no
/// overrides). The common membership-add.
///
/// **Private** — see the note on [`ensure_space_participant`]: a `role`
/// arriving here is written verbatim, so an exported version was a way to mint
/// a second owner of a sub-space.
async fn insert_space_participant(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    role: &str,
    joined_at: i64,
) -> Result<(), AppError> {
    insert_participant_ref(
        conn,
        RosterOwner::Space(space_id),
        &ParticipantRefRow {
            participant_id: participant_id.to_string(),
            role: role.to_string(),
            joined_at,
            override_label: None,
            override_model_ref: None,
            override_system_prompt: None,
            override_notify_policy: None,
        },
        false,
    )
    .await
}

/// Ensure a global is referenced into a space — **insert or revive**, on the
/// space's primary key. Used to guarantee "User" joins every instantiated space
/// even if a copied template reference already added it, and to let an agent
/// that left be invited back.
///
/// Answers whether the membership *changed*: a fresh join or a revived one.
/// A membership that was already live is left exactly as it stands, which is
/// what "idempotent" has always meant here.
///
/// **Private, and that is the enforcement.** The rules a membership write has
/// to respect do not live in this statement — they live in the transactions
/// that wrap it ([`join_space_participant_tx`],
/// [`grant_space_membership_tx`]), which refuse a second `role = 'owner'` in a
/// sub-space, and in [`remove_space_participant_tx`], which refuses to end the
/// two structural memberships. Duplicating those checks here would put the
/// same rule in two places to drift apart; withholding the primitive from
/// outside the module makes the guarded doors the only way in, so the invalid
/// state is unrepresentable at the API boundary rather than guarded at each
/// entrance. Every caller is in this file.
async fn ensure_space_participant(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    role: &str,
    joined_at: i64,
) -> Result<bool, AppError> {
    // **Liveness rides the write.** The caller reads the participant first for
    // its typed refusals, but a read cannot answer for a write that lands after
    // it: a retirement committing in between left a durable membership joined
    // *after* retirement, plus an invalidation and an `Internal` error where a
    // refusal belonged (Codex review, PR #279). `INSERT … SELECT … WHERE EXISTS`
    // makes the premise part of the statement, so a lost race writes nothing —
    // and it guards the revive too, since a `SELECT` that yields no row can
    // conflict with nothing.
    //
    // **A departure is not an absence.** Leaving is soft (`left_at`), so the row
    // survives on the PK and an insert-only join struck nothing: the caller's
    // roster read then found no member and reported the *live* agent retired —
    // a sentence about the wrong thing, and permanent, since every retry took
    // the same path (Codex review, PR #280). The upsert revives that row and
    // applies the role being asked for, so the offer the picker makes (an agent
    // that left is grantable again) is the one the write honours.
    //
    // The `WHERE left_at IS NOT NULL` on the update is what keeps this a
    // *revive* rather than an overwrite: a live membership is never rewritten,
    // so the template instantiation's "User" (inserted a few lines earlier with
    // the template's own role and overrides) survives the `ensure` that follows
    // it, exactly as `OR IGNORE` made it.
    //
    // The membership stamps the space (see `insert_participant_ref`), before
    // the write and whether or not it changes anything: an over-mark keeps a
    // space, and this door is reached by the invite as well as by birth.
    touch_space(conn, space_id, joined_at).await?;
    let n = conn
        .execute(
            "INSERT INTO space_participant \
             (space_id, participant_id, participant_scope, role, joined_at, \
              override_label, override_model_ref, override_system_prompt, \
              override_notify_policy) \
             SELECT ?1, ?2, 'global', ?3, ?4, NULL, NULL, NULL, NULL \
             WHERE EXISTS ( \
                 SELECT 1 FROM participant WHERE id = ?2 AND removed_at IS NULL \
             ) \
             ON CONFLICT (space_id, participant_id) DO UPDATE SET \
                 participant_scope = 'global', \
                 role = excluded.role, \
                 joined_at = excluded.joined_at, \
                 left_at = NULL, \
                 override_label = NULL, \
                 override_model_ref = NULL, \
                 override_system_prompt = NULL, \
                 override_notify_policy = NULL \
             WHERE space_participant.left_at IS NOT NULL",
            (
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
                Value::Text(role.to_string()),
                Value::Integer(joined_at),
            ),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to insert space_participant: {e}"),
        })?;
    Ok(n > 0)
}

/// The space or template a set of participants belongs to.
#[derive(Clone, Copy)]
enum RosterOwner<'a> {
    Space(&'a str),
    Template(&'a str),
}

impl<'a> RosterOwner<'a> {
    fn id(self) -> &'a str {
        match self {
            Self::Space(id) | Self::Template(id) => id,
        }
    }

    /// The table its references to shared participants are in, and that table's
    /// owner column.
    fn references(self) -> (&'static str, &'static str) {
        match self {
            Self::Space(_) => ("space_participant", "space_id"),
            Self::Template(_) => ("space_template_participant", "template_id"),
        }
    }

    /// The column naming it on the participant rows it owns.
    fn owned_column(self) -> &'static str {
        match self {
            Self::Space(_) => "owner_space_id",
            Self::Template(_) => "owner_template_id",
        }
    }
}

/// Write `reference` into `owner`'s roster. `ignore` leaves a participant
/// already in it as it stands.
async fn insert_participant_ref(
    conn: &Connection,
    owner: RosterOwner<'_>,
    reference: &ParticipantRefRow,
    ignore: bool,
) -> Result<(), AppError> {
    // A space's membership is part of its configuration footprint, so a join
    // stamps it (a template's does not — templates are not reaped). Stamped
    // before the insert for the ordering reason `update_participant_config`
    // states; instantiation's own copies are un-stamped wholesale at the end of
    // its transaction, so birth is still pristine.
    if let RosterOwner::Space(space_id) = owner {
        touch_space(conn, space_id, reference.joined_at).await?;
    }
    let (table, owner_col) = owner.references();
    let verb = if ignore { "INSERT OR IGNORE" } else { "INSERT" };
    let sql = format!(
        "{verb} INTO {table} \
         ({owner_col}, participant_id, participant_scope, role, joined_at, \
          override_label, override_model_ref, override_system_prompt, override_notify_policy) \
         VALUES (?1, ?2, 'global', ?3, ?4, ?5, ?6, ?7, ?8)"
    );
    conn.execute(
        &sql,
        (
            Value::Text(owner.id().to_string()),
            Value::Text(reference.participant_id.clone()),
            Value::Text(reference.role.clone()),
            Value::Integer(reference.joined_at),
            opt_text(&reference.override_label),
            opt_text(&reference.override_model_ref),
            opt_text(&reference.override_system_prompt),
            opt_text(&reference.override_notify_policy),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert {table}: {e}"),
    })?;
    Ok(())
}

/// Update a space membership's overrides (each `Some` replaces; inner `Option`
/// clears/sets). Only meaningful for referenced globals ("override here").
///
/// Same rule as [`update_participant_config`], at the membership level: the
/// write lands only on a **live membership of a live participant** — the
/// definition [`is_space_member`] reads, now asked of a write. A stale
/// "override here" arriving after the member left (or after the agent was
/// retired) is refused rather than parked in columns nothing reads, which is
/// what keeps "your write was refused" from meaning "your write is waiting to
/// reappear".
///
/// `model_premise` is the model the caller believed the membership resolves to
/// (`COALESCE(override, base)`): `Some` makes a membership whose effective model
/// has since changed strike nothing, so a write derived from that model (the
/// newer-weights switch) cannot overwrite a newer choice.
pub async fn update_space_participant_override(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    write: &crate::ParticipantOverride,
    model_premise: Option<Option<&str>>,
    now: i64,
) -> Result<bool, AppError> {
    let mut sets: Vec<String> = Vec::new();
    let mut params: Vec<Value> = vec![
        Value::Text(space_id.to_string()),
        Value::Text(participant_id.to_string()),
    ];
    let mut policy_param: Option<usize> = None;
    for (col, val) in [
        ("override_label", &write.label),
        ("override_model_ref", &write.model_ref),
        ("override_system_prompt", &write.system_prompt),
        ("override_notify_policy", &write.notify_policy),
    ] {
        if let Some(inner) = val {
            params.push(opt_text(inner));
            sets.push(format!("{col} = ?{}", params.len()));
            if col == "override_notify_policy" {
                policy_param = Some(params.len());
            }
        }
    }
    if sets.is_empty() {
        return Ok(false);
    }
    // **A sub-space owner's notify policy may not become agent-triggering, and
    // may not go back to being inherited.** The room's helpers are `all` so
    // that anything they say wakes each other; the owner must never be, or its
    // answer wakes them all again and one spawn's work grows with the square of
    // its roster ([`spawn_subspace_tx`] states the whole argument).
    //
    // Refusing `all` alone would not close it: an inherited (NULL) override
    // resolves to the agent's **global** row, which another door can flip to
    // `all` afterwards — so the hole would reopen through a write that never
    // mentioned this space. Keeping the override *always present and never
    // `all`* makes the global policy irrelevant here by construction
    // (`COALESCE` takes the override every time), which is why this refuses the
    // clear as well as the value, and why no second guard is needed on the
    // config door. What a reader keeps is the choice that matters — `human` or
    // `explicit`; what they lose is "inherit", which is exactly the state that
    // was unsafe.
    //
    // In the statement's own `WHERE`, like the two structural memberships'
    // refusals: a spawn commits the room and this membership together, so a
    // guard that read first could be looking at a space that was ordinary a
    // moment ago.
    let owner_guard = match policy_param {
        Some(k) => format!(
            " AND NOT ( \
                 (?{k} IS NULL OR ?{k} = 'all') \
                 AND role = 'owner' \
                 AND EXISTS ( \
                     SELECT 1 FROM space s \
                     WHERE s.id = ?1 AND s.parent_space_id IS NOT NULL \
                 ) \
             )"
        ),
        None => String::new(),
    };
    let model_guard = match model_premise {
        Some(expected) => {
            params.push(opt_str(expected));
            format!(
                " AND COALESCE(override_model_ref, \
                     (SELECT p.model_ref FROM participant p WHERE p.id = ?2)) IS ?{}",
                params.len()
            )
        }
        None => String::new(),
    };
    let sql = format!(
        "UPDATE space_participant SET {} \
         WHERE space_id = ?1 AND participant_id = ?2 AND left_at IS NULL \
           AND EXISTS ( \
               SELECT 1 FROM participant p WHERE p.id = ?2 AND p.removed_at IS NULL \
           ){owner_guard}{model_guard}",
        sets.join(", ")
    );
    // An override is per-space configuration, so it stamps the space — before
    // the write, and whether or not the write lands (see
    // `update_participant_config` for why that order is the safe one).
    touch_space(conn, space_id, now).await?;
    let n = conn.execute(&sql, params).await.map_err(AppError::db)?;
    Ok(n > 0)
}

/// Reference a global into a template, carrying overrides. Used by the
/// space→template projection.
pub async fn insert_template_participant(
    conn: &Connection,
    template_id: &str,
    r: &ParticipantRefRow,
) -> Result<(), AppError> {
    insert_participant_ref(conn, RosterOwner::Template(template_id), r, false).await
}

/// What [`remove_space_participant_tx`] did — decided by the write, not by the
/// caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpaceRemoval {
    /// The participant was still this space's own, so its row was deactivated.
    SoftRemoved,
    /// It was a referenced global (shared, or shared *just now*), so it left the
    /// space and the row stands.
    Left,
    /// Nothing live to end — already removed, already left, or never a member.
    NothingToDo,
    /// The participant owns this space as its **notebook**, and that membership
    /// is structural: the notebook exists only for it, and is the residence of
    /// the `core` memory it writes. Refused rather than obeyed, because nothing
    /// can grant a notebook membership back.
    RefusedNotebookOwner,
    /// The participant **owns this sub-space**, and that membership is
    /// structural for the same kind of reason a notebook owner's is: it is the
    /// whole of what records who is answerable for the delegation, whose
    /// live-room quota it counts against, and who the report goes to. Nothing
    /// can grant a sub-space ownership back, so it is refused rather than
    /// obeyed; archiving the sub-space is the remedy.
    RefusedSubspaceOwner,
}

/// What a departure did: which of the two ways it ended, and **every
/// delegation it closed on the way out**.
///
/// The second half is the same rule archival and retirement already apply, said
/// of the third door that can end an agent's part in a conversation: a room an
/// agent opened *for* this conversation exists to serve it, and an agent that
/// is no longer in the conversation can no longer report to it — every report
/// it tried would act as a participant that has left and be refused, forever,
/// against a meter nobody reads and a live-room slot nobody gets back.
pub struct SpaceDeparture {
    pub outcome: SpaceRemoval,
    /// The rooms closed with the departure, so the caller can announce each one
    /// (which is what releases a delegation waiting on it as its parent).
    pub archived_spaces: Vec<String>,
}

/// Take a participant out of one space, **deciding at the write** whether that
/// means deactivating this space's own row or ending a membership.
///
/// The two are not interchangeable: a soft-remove retires the participant
/// everywhere (it is what the library's Retire does), while a leave ends one
/// membership. Choosing between them from a `get_participant` read taken a
/// moment earlier is a read-then-write window, and promotion is exactly what
/// walks through it: another window flips the row to `global` in between, and
/// the removal — still believing it holds a space-owned agent — sets
/// `removed_at` on a freshly *shared* agent, retiring it from the library the
/// instant it arrived and orphaning the notebook promotion had just created
/// (retirement archives it; this write knows nothing about it). Both callers
/// then report success (Codex review, PR #279).
///
/// So the ownership test rides **in the soft-remove's own `WHERE`**: it strikes
/// only a row that is still `scope = 'space'`, still owned by *this* space, and
/// still live. Zero rows means the premise no longer holds, and the fallback is
/// the honest one — end the membership, which after a promotion is precisely the
/// reference row promotion left behind. The mirror guard is on the other side
/// (`promote_participant_tx` requires `scope = 'space' AND removed_at IS NULL`),
/// so whichever transaction commits first, the loser refuses cleanly rather than
/// writing through a premise that has expired.
pub(crate) async fn remove_space_participant_tx(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    now: i64,
) -> Result<SpaceDeparture, AppError> {
    let (outcome, forgotten) = write_tx(conn, async {
        let done = remove_space_participant_tx_body(conn, space_id, participant_id, now).await?;
        let forgotten = forget_unsendable_cache_keys(conn).await?;
        Ok((done, forgotten))
    })
    .await?;
    if forgotten > 0 {
        truncate_log_after_forgetting_keys(conn).await;
    }
    Ok(outcome)
}

async fn remove_space_participant_tx_body(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    now: i64,
) -> Result<SpaceDeparture, AppError> {
    // Either branch changes the space's roster, and the transaction makes the
    // stamp atomic with whichever one lands; a `NothingToDo` over-marks, which
    // keeps a space rather than losing one.
    touch_space(conn, space_id, now).await?;
    let struck = conn
        .execute(
            "UPDATE participant SET removed_at = ?3 \
             WHERE id = ?1 AND removed_at IS NULL \
               AND scope = 'space' AND owner_space_id = ?2",
            (
                Value::Text(participant_id.to_string()),
                Value::Text(space_id.to_string()),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    if struck > 0 {
        return Ok(SpaceDeparture {
            outcome: SpaceRemoval::SoftRemoved,
            archived_spaces: close_delegations_run_for(conn, space_id, participant_id, now).await?,
        });
    }
    // The two **structural** memberships are guarded **in the leave's own
    // `WHERE`**, for the reason the soft-remove is guarded above: a promotion
    // mints a notebook and its membership in one transaction, and a spawn mints
    // a sub-space and its owner's in one transaction, so a removal that read the
    // space a moment earlier saw an ordinary conversation. The reads below only
    // *explain* a write that struck nothing — they never decide one.
    let left = conn
        .execute(
            "UPDATE space_participant SET left_at = ?3 \
             WHERE space_id = ?1 AND participant_id = ?2 AND left_at IS NULL \
               AND NOT EXISTS ( \
                   SELECT 1 FROM space s \
                   WHERE s.id = ?1 AND s.notebook_owner_participant_id = ?2 \
               ) \
               AND NOT ( \
                   role = 'owner' AND EXISTS ( \
                       SELECT 1 FROM space s \
                       WHERE s.id = ?1 AND s.parent_space_id IS NOT NULL \
                   ) \
               )",
            (
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    if left > 0 {
        return Ok(SpaceDeparture {
            outcome: SpaceRemoval::Left,
            archived_spaces: close_delegations_run_for(conn, space_id, participant_id, now).await?,
        });
    }
    let refused = |outcome| SpaceDeparture {
        outcome,
        archived_spaces: Vec::new(),
    };
    if notebook_owner_of(conn, space_id).await?.as_deref() == Some(participant_id) {
        return Ok(refused(SpaceRemoval::RefusedNotebookOwner));
    }
    if subspace_owner_of(conn, space_id).await?.as_deref() == Some(participant_id) {
        return Ok(refused(SpaceRemoval::RefusedSubspaceOwner));
    }
    Ok(refused(SpaceRemoval::NothingToDo))
}

/// Archive every live delegation `participant_id` was running **for
/// `space_id`** — the rooms it owns whose parent is the conversation it has
/// just left — and everything beneath them.
///
/// **Two rules about one membership, and they are not in tension.** An owner
/// cannot leave the *room* it owns (`SpaceRemoval::RefusedSubspaceOwner`,
/// guarded in the leave's own `WHERE`): that membership is the whole record of
/// who is answerable for the delegation, and nothing can grant it back. An
/// owner leaving the *parent* is an ordinary departure and is allowed — and it
/// takes the delegations it opened there with it, because their purpose was to
/// serve that conversation and their reports are turns it can no longer take:
/// every one would act as a participant that has left and be refused. The first
/// rule protects a room from losing its owner; the second stops a room outliving
/// the reason it existed. Together they say one thing — a delegation and the
/// conversation it was opened from stand or fall together.
///
/// Scoped by `parent_space_id`, so an agent's rooms under *other* conversations
/// are untouched: leaving one conversation says nothing about another.
async fn close_delegations_run_for(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    now: i64,
) -> Result<Vec<String>, AppError> {
    const OWNED_UNDER_THIS_PARENT: &str = "archived_at IS NULL AND parent_space_id = ?1          AND EXISTS (              SELECT 1 FROM space_participant r              WHERE r.space_id = space.id AND r.participant_id = ?2                AND r.role = 'owner' AND r.left_at IS NULL          )";
    let mut stmt = conn
        .prepare(&format!(
            "SELECT id FROM space WHERE {OWNED_UNDER_THIS_PARENT}"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    let mut archived = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        archived.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    if archived.is_empty() {
        return Ok(archived);
    }
    conn.execute(
        &format!(
            "UPDATE space SET archived_at = ?3, touched_at = COALESCE(touched_at, ?3) \
             WHERE {OWNED_UNDER_THIS_PARENT}"
        ),
        (
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to close the delegations of a departing owner: {e}"),
    })?;
    // And whatever those rooms had delegated onward, at any depth and whoever
    // owns it — the invariant every archival restores.
    archived.extend(archive_rooms_under_a_closed_one(conn, now).await?);
    Ok(archived)
}

/// The participant a space is the **notebook** of, if it is one — the reverse of
/// [`notebook_space_for`]. Read by the removal guard above, and surfaced to the
/// GUI (via `SpaceSettings`) so the roster can withhold a Remove that could only
/// be refused.
pub async fn notebook_owner_of(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT notebook_owner_participant_id FROM space WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(row.get::<Option<String>>(0).map_err(AppError::db)?),
    }
}

/// End a space membership (reference) — set `left_at`. For a referenced global;
/// owned participants are removed via [`soft_remove_participant`].
///
/// **Compiled only into test builds**, which is the strongest form the
/// no-production-caller rule takes in this module: `insert_space` is held to it
/// by an assertion (`the_raw_space_insert_has_no_production_caller`), and this
/// one is held to it by the compiler.
///
/// The real leave is the statement inside [`remove_space_participant_tx`],
/// which carries in its own `WHERE` the two refusals this one has never had: a
/// notebook's owner and a sub-space's owner cannot leave, because nothing can
/// grant either membership back. This is the same write *without* them — so it
/// survives only as an arrangement primitive for this module's own tests,
/// which need a departed membership to revive, and cannot become a second,
/// unguarded way to do a guarded thing.
#[cfg(test)]
async fn leave_space_participant(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    now: i64,
) -> Result<bool, AppError> {
    touch_space(conn, space_id, now).await?;
    let n = conn
        .execute(
            "UPDATE space_participant SET left_at = ?3 \
             WHERE space_id = ?1 AND participant_id = ?2 AND left_at IS NULL",
            (
                Value::Text(space_id.to_string()),
                Value::Text(participant_id.to_string()),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

/// The live reference rows (references to globals) of a space, for copying.
pub async fn list_space_participant_refs(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<ParticipantRefRow>, AppError> {
    list_participant_refs(conn, RosterOwner::Space(space_id)).await
}

/// The live reference rows of a template, for copying.
pub async fn list_template_participant_refs(
    conn: &Connection,
    template_id: &str,
) -> Result<Vec<ParticipantRefRow>, AppError> {
    list_participant_refs(conn, RosterOwner::Template(template_id)).await
}

async fn list_participant_refs(
    conn: &Connection,
    owner: RosterOwner<'_>,
) -> Result<Vec<ParticipantRefRow>, AppError> {
    let (table, owner_col) = owner.references();
    let sql = format!(
        "SELECT participant_id, role, joined_at, override_label, override_model_ref, \
                override_system_prompt, override_notify_policy \
         FROM {table} WHERE {owner_col} = ?1 AND left_at IS NULL \
         ORDER BY joined_at, participant_id"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(owner.id().to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(ParticipantRefRow::from_row(&row)?);
    }
    Ok(out)
}

// --- unified effective membership view -------------------------------------

/// The effective participants of a space: owned rows ∪ referenced globals, with
/// referenced config resolved via `COALESCE(override, global config)`. Human
/// members (the referenced "User") sort first, then others by id.
pub async fn space_participants(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<EffectiveParticipantRow>, AppError> {
    effective_participants(conn, RosterOwner::Space(space_id)).await
}

/// The effective participants of a template (same shape as [`space_participants`]).
pub async fn template_participants(
    conn: &Connection,
    template_id: &str,
) -> Result<Vec<EffectiveParticipantRow>, AppError> {
    effective_participants(conn, RosterOwner::Template(template_id)).await
}

async fn effective_participants(
    conn: &Connection,
    owner: RosterOwner<'_>,
) -> Result<Vec<EffectiveParticipantRow>, AppError> {
    let (ref_table, owner_col) = owner.references();
    let participant_owner_col = owner.owned_column();
    let owner_id = owner.id();
    // Two arms: owned rows (own config), then referenced globals
    // (COALESCE(override, config)). Wrapped so ORDER BY can reference the
    // unioned output columns cleanly. `?1`/`?2` are both the owner id.
    let sql = format!(
        "SELECT * FROM ( \
            SELECT p.id AS participant_id, p.scope AS scope, 'owned' AS source, \
                   p.kind AS kind, p.label AS label, p.model_ref AS model_ref, \
                   p.system_prompt AS system_prompt, p.notify_policy AS notify_policy, \
                   p.role AS role, p.reasoning_effort AS reasoning_effort, p.seed AS seed \
            FROM participant p \
            WHERE p.{participant_owner_col} = ?1 AND p.removed_at IS NULL \
            UNION ALL \
            SELECT p.id, p.scope, 'referenced', p.kind, \
                   COALESCE(r.override_label, p.label), \
                   COALESCE(r.override_model_ref, p.model_ref), \
                   COALESCE(r.override_system_prompt, p.system_prompt), \
                   COALESCE(r.override_notify_policy, p.notify_policy), \
                   r.role, p.reasoning_effort, p.seed \
            FROM {ref_table} r \
            JOIN participant p ON p.id = r.participant_id AND p.scope = r.participant_scope \
            WHERE r.{owner_col} = ?2 AND r.left_at IS NULL AND p.removed_at IS NULL \
        ) ORDER BY CASE kind WHEN 'human' THEN 0 ELSE 1 END, participant_id"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(owner_id.to_string()),
            Value::Text(owner_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(EffectiveParticipantRow {
            participant_id: row.get::<String>(0).map_err(AppError::db)?,
            scope: row.get::<String>(1).map_err(AppError::db)?,
            source: ParticipantSource::column(&row, 2)?,
            kind: ParticipantKind::column(&row, 3)?,
            persona: Persona {
                label: row.get::<String>(4).map_err(AppError::db)?,
                model_ref: row.get::<Option<String>>(5).map_err(AppError::db)?,
                system_prompt: row.get::<Option<String>>(6).map_err(AppError::db)?,
                notify_policy: row.get::<String>(7).map_err(AppError::db)?,
                reasoning_effort: effort_column(&row, 9)?,
            },
            role: row.get::<String>(8).map_err(AppError::db)?,
            seed: read_seed(&row, 10)?,
        });
    }
    Ok(out)
}

/// Resolve the space's agent participant whose **effective** model_ref matches,
/// returning `(participant_id, scope)` for the composite echo an action needs.
/// With it a turn asked for by model string (`TurnSelector::Model`) records a
/// real per-space (or referenced global) agent.
pub async fn space_agent_participant_by_model(
    conn: &Connection,
    space_id: &str,
    model_ref: &str,
) -> Result<Option<(String, String)>, AppError> {
    let members = space_participants(conn, space_id).await?;
    Ok(members.into_iter().find_map(|m| {
        if m.kind == ParticipantKind::Agent && m.persona.model_ref.as_deref() == Some(model_ref) {
            Some((m.participant_id, m.scope))
        } else {
            None
        }
    }))
}

/// A space's `cascade_limit` (the copied-from-template setting).
pub async fn space_cascade_limit(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<i64>, AppError> {
    let mut stmt = conn
        .prepare("SELECT cascade_limit FROM space WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<i64>(0).map_err(AppError::db)?)),
    }
}

/// Set a space's `cascade_limit`. Returns whether a row was updated (`false` =
/// no such space).
pub async fn set_space_cascade_limit(
    conn: &Connection,
    space_id: &str,
    cascade_limit: i64,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE space SET cascade_limit = ?2, \
             touched_at = COALESCE(touched_at, ?3) WHERE id = ?1",
            (
                Value::Text(space_id.to_string()),
                Value::Integer(cascade_limit),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

/// A space's `router_model` (the may-decline router setting, copied from the
/// template it was instantiated from). `Ok(None)` covers both "no such space"
/// and "the feature is off here" — the caller validates space existence
/// separately, and both answers mean *don't call a router*.
pub async fn space_router_model(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT router_model FROM space WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(space_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(row.get::<Option<String>>(0).map_err(AppError::db)?),
    }
}

/// Set (or clear, with `None`) a space's `router_model`. Returns whether a row
/// was updated.
pub async fn set_space_router_model(
    conn: &Connection,
    space_id: &str,
    router_model: Option<&str>,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE space SET router_model = ?2, \
             touched_at = COALESCE(touched_at, ?3) WHERE id = ?1",
            (
                Value::Text(space_id.to_string()),
                opt_str(router_model),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

// --- space templates -------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SpaceTemplateRow {
    pub id: String,
    pub title: String,
    pub cascade_limit: i64,
    /// The may-decline router model copied into a space at instantiation.
    /// `None` = the feature is off for spaces born from this template.
    pub router_model: Option<String>,
    pub created_at: i64,
    pub removed_at: Option<i64>,
}

fn space_template_row_from(row: &turso::Row) -> Result<SpaceTemplateRow, AppError> {
    Ok(SpaceTemplateRow {
        id: row.get::<String>(0).map_err(AppError::db)?,
        title: row.get::<String>(1).map_err(AppError::db)?,
        cascade_limit: row.get::<i64>(2).map_err(AppError::db)?,
        router_model: row.get::<Option<String>>(3).map_err(AppError::db)?,
        created_at: row.get::<i64>(4).map_err(AppError::db)?,
        removed_at: row.get::<Option<i64>>(5).map_err(AppError::db)?,
    })
}

/// List live (non-removed) templates; the seeded default's id sorts first.
pub async fn list_space_templates(conn: &Connection) -> Result<Vec<SpaceTemplateRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, title, cascade_limit, router_model, created_at, removed_at \
             FROM space_template WHERE removed_at IS NULL \
             ORDER BY created_at, id",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(space_template_row_from(&row)?);
    }
    Ok(out)
}

/// Fetch one template by id, including soft-removed rows.
pub async fn get_space_template(
    conn: &Connection,
    id: &str,
) -> Result<Option<SpaceTemplateRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, title, cascade_limit, router_model, created_at, removed_at \
             FROM space_template WHERE id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(space_template_row_from(&row)?)),
    }
}

pub async fn insert_space_template(
    conn: &Connection,
    id: &str,
    title: &str,
    cascade_limit: i64,
    router_model: Option<&str>,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO space_template (id, title, cascade_limit, router_model, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        (
            Value::Text(id.to_string()),
            Value::Text(title.to_string()),
            Value::Integer(cascade_limit),
            opt_str(router_model),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert space_template: {e}"),
    })?;
    Ok(())
}

/// Update a template's own settings (title / cascade_limit). Returns whether a
/// live row was updated.
pub async fn update_space_template(
    conn: &Connection,
    id: &str,
    title: Option<&str>,
    cascade_limit: Option<i64>,
) -> Result<bool, AppError> {
    let mut sets: Vec<String> = Vec::new();
    let mut params: Vec<Value> = vec![Value::Text(id.to_string())];
    if let Some(t) = title {
        params.push(Value::Text(t.to_string()));
        sets.push(format!("title = ?{}", params.len()));
    }
    if let Some(c) = cascade_limit {
        params.push(Value::Integer(c));
        sets.push(format!("cascade_limit = ?{}", params.len()));
    }
    if sets.is_empty() {
        return Ok(false);
    }
    let sql = format!(
        "UPDATE space_template SET {} WHERE id = ?1 AND removed_at IS NULL",
        sets.join(", ")
    );
    let n = conn.execute(&sql, params).await.map_err(AppError::db)?;
    Ok(n > 0)
}

/// Set (or clear, with `None`) a template's `router_model`. Deliberately its
/// own setter rather than another optional parameter on
/// [`update_space_template`]: `Option<&str>` there would be ambiguous between
/// "leave alone" and "clear", and the router setting has exactly two states.
/// Returns whether a live row was updated.
pub async fn set_template_router_model(
    conn: &Connection,
    id: &str,
    router_model: Option<&str>,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE space_template SET router_model = ?2 \
             WHERE id = ?1 AND removed_at IS NULL",
            (Value::Text(id.to_string()), opt_str(router_model)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

/// Create a template with its agents in one transaction, so none is ever
/// listed, or instantiated from, without the agents it was made with.
pub(crate) async fn create_template_tx(
    conn: &Connection,
    id: &str,
    title: &str,
    cascade_limit: i64,
    participants: &[Persona],
    now: i64,
) -> Result<(), AppError> {
    write_tx(
        conn,
        create_template_tx_body(conn, id, title, cascade_limit, participants, now),
    )
    .await
}

async fn create_template_tx_body(
    conn: &Connection,
    id: &str,
    title: &str,
    cascade_limit: i64,
    participants: &[Persona],
    now: i64,
) -> Result<(), AppError> {
    insert_space_template(conn, id, title, cascade_limit, None, now).await?;
    insert_template_agents(conn, id, participants, now).await
}

/// Write `participants` as agents the template owns.
async fn insert_template_agents(
    conn: &Connection,
    id: &str,
    participants: &[Persona],
    now: i64,
) -> Result<(), AppError> {
    for persona in participants {
        insert_participant(
            conn,
            &ParticipantEntry {
                id: &uuid::Uuid::now_v7().to_string(),
                owner: ParticipantOwner::Template(id),
                kind: ParticipantKind::Agent,
                role: "member",
                persona,
                provider_id: None,
                created_at: now,
            },
        )
        .await?;
    }
    Ok(())
}

/// Update a template's settings **and/or** replace its OWNED participant set,
/// **atomically** in one transaction. turso autocommits each statement, so a
/// plain "DELETE owned; then re-INSERT" (the previous shape) exposed a window:
/// a concurrent `instantiate_template` could observe the template with zero (or
/// partially rebuilt) agents, and an insert error mid-loop left the set
/// destroyed. Wrapping settings-update + delete + re-insert in `BEGIN … COMMIT`
/// closes both — the replacement is all-or-nothing and a reader on another
/// connection never sees the in-between. On any error the transaction is rolled
/// back (prior state intact) and the error propagates; the caller emits
/// `Change::Templates` only after this returns `Ok` (the changes.rs
/// emit-after-commit rule). `participants = None` leaves the participant set
/// untouched; `Some(&[])` clears it.
pub(crate) async fn update_template_tx(
    conn: &Connection,
    id: &str,
    title: Option<&str>,
    cascade_limit: Option<i64>,
    participants: Option<&[Persona]>,
    now: i64,
) -> Result<(), AppError> {
    write_tx(
        conn,
        update_template_tx_body(conn, id, title, cascade_limit, participants, now),
    )
    .await
}

async fn update_template_tx_body(
    conn: &Connection,
    id: &str,
    title: Option<&str>,
    cascade_limit: Option<i64>,
    participants: Option<&[Persona]>,
    now: i64,
) -> Result<(), AppError> {
    if title.is_some() || cascade_limit.is_some() {
        update_space_template(conn, id, title, cascade_limit).await?;
    }
    if let Some(participants) = participants {
        delete_template_owned_participants(conn, id).await?;
        insert_template_agents(conn, id, participants, now).await?;
    }
    Ok(())
}

/// Soft-remove a template. Returns whether a live row was removed.
pub async fn soft_remove_space_template(
    conn: &Connection,
    id: &str,
    now: i64,
) -> Result<bool, AppError> {
    let n = conn
        .execute(
            "UPDATE space_template SET removed_at = ?2 \
             WHERE id = ?1 AND removed_at IS NULL",
            (Value::Text(id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(n > 0)
}

// --- projections (INSERT … SELECT-style row copies) ------------------------

/// Instantiate a template into a **new space**: create the space (copying
/// `cascade_limit` and `router_model`); copy the template's OWNED participants into fresh
/// SPACE-owned rows; copy its reference rows (with overrides) into space
/// references; then ensure the shared human "User" is referenced (as owner).
/// Errors if the template is missing or removed.
///
/// **One transaction, because a space without its participants is not a
/// space.** These are several statements, and turso autocommits each one — so
/// a failure partway (a full disk, a constraint the copied rows violate) used
/// to leave a durable `space` row with some or none of its membership: a
/// conversation nobody could be told about, which every caller's error handling
/// reasonably reads as "nothing was written". `BEGIN IMMEDIATE` makes the
/// refusal zero-state and the success atomic, for every caller of this door —
/// the default-template path `create_space` and `post` take, and the explicit
/// one `create_space_from_template` takes. **The template's liveness is read
/// inside it too**, decided at the write like every other guard in this module,
/// so a template removed a moment ago cannot be instantiated by a check taken
/// before the writer was reserved.
pub(crate) async fn instantiate_template(
    conn: &Connection,
    template_id: &str,
    new_space_id: &str,
    title: Option<&str>,
    linkability: &str,
    now: i64,
) -> Result<(), AppError> {
    write_tx(
        conn,
        instantiate_template_body(conn, template_id, new_space_id, title, linkability, now),
    )
    .await
}

async fn instantiate_template_body(
    conn: &Connection,
    template_id: &str,
    new_space_id: &str,
    title: Option<&str>,
    linkability: &str,
    now: i64,
) -> Result<(), AppError> {
    let template = get_space_template(conn, template_id)
        .await?
        .ok_or_else(|| AppError::NotConfigured {
            message: format!("space template not found: {template_id}"),
        })?;
    if template.removed_at.is_some() {
        return Err(AppError::NotConfigured {
            message: format!("space template `{template_id}` was removed"),
        });
    }

    conn.execute(
        "INSERT INTO space \
         (id, parent_space_id, title, linkability, cascade_limit, router_model, created_at) \
         VALUES (?1, NULL, ?2, ?3, ?4, ?5, ?6)",
        (
            Value::Text(new_space_id.to_string()),
            opt_str(title),
            Value::Text(linkability.to_string()),
            Value::Integer(template.cascade_limit),
            opt_str(template.router_model.as_deref()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert space: {e}"),
    })?;

    // Template-owned participants → fresh space-owned rows.
    for p in list_template_owned_participants(conn, template_id).await? {
        insert_participant(
            conn,
            &ParticipantEntry {
                id: &uuid::Uuid::now_v7().to_string(),
                owner: ParticipantOwner::Space(new_space_id),
                kind: p.kind,
                role: &p.role,
                persona: &p.persona,
                provider_id: None,
                created_at: now,
            },
        )
        .await?;
    }

    // Template reference rows → space reference rows (overrides preserved).
    for r in list_template_participant_refs(conn, template_id).await? {
        insert_participant_ref(
            conn,
            RosterOwner::Space(new_space_id),
            &ParticipantRefRow {
                joined_at: now,
                ..r
            },
            // A template that already references "User" won't collide with the
            // ensure below.
            true,
        )
        .await?;
    }

    // The shared human "User" joins every instantiated space (idempotent).
    ensure_space_participant(conn, new_space_id, HUMAN_PARTICIPANT_ID, "owner", now).await?;

    // **Birth is not a change.** Every copy above went through a primitive that
    // stamps the space it writes into, which is what makes the enumeration live
    // where the writes live — so instantiation takes the stamp back here, last,
    // inside the same transaction, and a fresh space is pristine by definition.
    //
    // The one thing an instantiation carries that is *not* birth is a
    // caller-supplied `title`: a human saying what this conversation is for.
    // So a titled creation is born stamped, and an untitled one — the ⌘N door,
    // and "New Space from Template", both of which pass `None` — is not.
    conn.execute(
        "UPDATE space SET touched_at = ?2 WHERE id = ?1",
        (
            Value::Text(new_space_id.to_string()),
            match title {
                Some(_) => Value::Integer(now),
                None => Value::Null,
            },
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Project a space's current participants + settings into a **new template**:
/// copy `cascade_limit` and `router_model`; copy the space's OWNED participants
/// into TEMPLATE-owned rows; copy its reference rows (with overrides) into
/// template references. One transaction, as [`create_template_tx`] is.
pub(crate) async fn template_from_space_tx(
    conn: &Connection,
    space_id: &str,
    title: &str,
    new_template_id: &str,
    now: i64,
) -> Result<(), AppError> {
    write_tx(
        conn,
        template_from_space_tx_body(conn, space_id, title, new_template_id, now),
    )
    .await
}

async fn template_from_space_tx_body(
    conn: &Connection,
    space_id: &str,
    title: &str,
    new_template_id: &str,
    now: i64,
) -> Result<(), AppError> {
    let cascade_limit =
        space_cascade_limit(conn, space_id)
            .await?
            .ok_or_else(|| AppError::NotConfigured {
                message: format!("space not found: {space_id}"),
            })?;
    let router_model = space_router_model(conn, space_id).await?;
    insert_space_template(
        conn,
        new_template_id,
        title,
        cascade_limit,
        router_model.as_deref(),
        now,
    )
    .await?;

    // Space-owned participants → fresh template-owned rows.
    for p in list_space_owned_participants(conn, space_id).await? {
        insert_participant(
            conn,
            &ParticipantEntry {
                id: &uuid::Uuid::now_v7().to_string(),
                owner: ParticipantOwner::Template(new_template_id),
                kind: p.kind,
                role: &p.role,
                persona: &p.persona,
                provider_id: None,
                created_at: now,
            },
        )
        .await?;
    }

    // Space reference rows → template reference rows (overrides preserved).
    for r in list_space_participant_refs(conn, space_id).await? {
        insert_template_participant(conn, new_template_id, &r).await?;
    }
    Ok(())
}
// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Action operations
// ---------------------------------------------------------------------------

pub struct ActionEntry {
    pub id: String,
    pub space_id: String,
    /// The acting participant. There is deliberately **no** scope field: the
    /// pinned `(participant_id, participant_scope)` echo is derived from this
    /// id inside [`insert_action`]'s own statement, so a caller cannot supply
    /// a scope that has gone stale (see that function).
    pub participant_id: String,
    /// Stable identity shared by every generation of this item. For original
    /// (gen-0) work, mint a fresh UUIDv7; an edit/regeneration reuses the
    /// item_id of the action it supersedes.
    pub item_id: String,
    /// Prior generation this one replaces; `None` for gen 0. (The generation
    /// *number* is derived from this chain, not stored.)
    pub supersedes_action_id: Option<String>,
    pub action_type: ActionType,
    pub status: ActionStatus,
    pub intent: Option<String>,
    /// The model call that wrote this action, for one a model wrote.
    pub generation: Option<Generation>,
    pub created_at: i64,
}

impl ActionEntry {
    /// A complete action that begins a new item, with its own fresh ids and
    /// nothing generated.
    pub fn new(
        action_type: ActionType,
        space_id: String,
        participant_id: String,
        created_at: i64,
    ) -> Self {
        Self {
            id: uuid::Uuid::now_v7().to_string(),
            space_id,
            participant_id,
            item_id: uuid::Uuid::now_v7().to_string(),
            supersedes_action_id: None,
            action_type,
            status: ActionStatus::Complete,
            intent: None,
            generation: None,
            created_at,
        }
    }
}

/// What a model call left on the action it wrote.
#[derive(Clone, Debug, Default)]
pub struct Generation {
    pub model: String,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    /// `None` when the call bills nothing.
    pub credits_consumed: Option<i64>,
    pub ending: Ending,
}

/// How a generation stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ending {
    /// The model was done.
    #[default]
    Finished,
    /// The upstream stopped it at the completion ceiling. Only an `inference`
    /// may say so (the schema CHECKs that).
    Truncated {
        /// Its text is exactly what the model generated, so it can be
        /// continued.
        resumable: bool,
    },
}

/// Everything one saved post is made of — see [`post_tx`].
pub(crate) struct PostPlan<'a> {
    pub space_id: &'a str,
    pub participant_id: &'a str,
    pub action_id: &'a str,
    pub item_id: &'a str,
    pub text: &'a str,
    /// The title to derive onto the space, when this post is the one that earns
    /// the space a name. `None` leaves the title alone.
    pub auto_title: Option<&'a str>,
    /// The structural `reply` antecedent at ordinal 0: the explicit branch
    /// target, or the space's tail, or nothing for a space's first post.
    pub reply_to: Option<&'a str>,
    /// Quoted references at ordinals `1..=N` in supplied order — already
    /// validated by the caller, which is where a refusal belongs.
    pub references: &'a [crate::ReferenceSpec],
    /// Join the author into this space as part of writing the post.
    ///
    /// Set for a **delegated room**, where the shared human has no membership
    /// by construction: the first thing they say there joins them. The join
    /// rides the post's own transaction because the roster the models are shown
    /// has to be true of the transcript they read — a post by somebody the
    /// roster omits is a lie about the room, and any gap between the two
    /// writes is a window in which a turn can be planned over exactly that.
    pub join_author: bool,
    /// The saved draft this post was written from, deleted with the write that
    /// makes it a post.
    pub draft: Option<&'a str>,
    pub created_at: i64,
}

/// What [`post_tx`] committed, beyond the post itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostOutcome {
    /// The space took a derived title from this post.
    pub auto_titled: bool,
    /// The author's membership was written (a fresh join or a revived one) —
    /// what the caller announces on.
    pub joined: bool,
}

/// Write one post — **the action, its text, its reply edge, its quoted
/// references, any title it earns and, where the plan asks for it, the author's
/// own membership, in one `BEGIN IMMEDIATE` transaction.**
///
/// **A post is not its action row.** Written as separate autocommitted
/// statements, the row lands first and its text, its place in the thread and
/// its quotations follow — so for as long as those take, the post exists and
/// says nothing. Every reader keyed on the action is entitled to it in that
/// window, and one of them acts: the sub-space driver's refill takes posts by
/// commit order, so it can plan and *bill* a turn against a post with no words
/// in it, and by the time the writer's own change event arms the room again the
/// driven reply may already have settled it. Rendering has the same exposure
/// with a gentler ending (a blank row in an open window).
///
/// The transaction is what makes "a post" a single event, and it is the same
/// cure `instantiate_template` took for the same class of defect: a space
/// without its participants is not a space, and a post without its words is not
/// a post. Nothing here spends or calls out — the writes are local and
/// adjacent, which is what makes them transaction-able at all — and the caller
/// validates before it opens this, so a refusal still writes nothing and now
/// cannot half-write either.
pub(crate) async fn post_tx(
    conn: &Connection,
    plan: &PostPlan<'_>,
) -> Result<PostOutcome, AppError> {
    write_tx(conn, post_tx_body(conn, plan)).await
}

async fn post_tx_body(conn: &Connection, plan: &PostPlan<'_>) -> Result<PostOutcome, AppError> {
    // The membership lands **before** the words, so no ordering inside the
    // transaction can show a post whose author the roster does not carry.
    // Insert-or-revive on the space's primary key: a live membership is left
    // exactly as it stands, so this is a no-op for every ordinary space and
    // for the second thing a reader says in a delegated one.
    let joined = if plan.join_author {
        ensure_space_participant(
            conn,
            plan.space_id,
            plan.participant_id,
            crate::MembershipRole::Member.as_str(),
            plan.created_at,
        )
        .await?
    } else {
        false
    };
    insert_action(
        conn,
        &ActionEntry {
            id: plan.action_id.to_string(),
            item_id: plan.item_id.to_string(),
            ..ActionEntry::new(
                ActionType::UserInput,
                plan.space_id.to_string(),
                plan.participant_id.to_string(),
                plan.created_at,
            )
        },
    )
    .await?;
    insert_text_content_block(
        conn,
        &uuid::Uuid::now_v7().to_string(),
        plan.action_id,
        0,
        "text",
        plan.text,
    )
    .await?;
    let auto_titled = match plan.auto_title {
        Some(title) => update_space_title(conn, plan.space_id, title, plan.created_at).await?,
        None => false,
    };
    if let Some(ante) = plan.reply_to {
        insert_action_antecedent(conn, plan.action_id, ante, 0, "reply").await?;
    }
    for (i, spec) in plan.references.iter().enumerate() {
        insert_reference_antecedent(
            conn,
            plan.action_id,
            &spec.antecedent_action_id,
            (i + 1) as i64,
            spec.content_block_id.as_deref(),
            spec.range_start,
            spec.range_end,
            spec.annotation.as_deref(),
            None,
        )
        .await?;
    }
    if let Some(draft) = plan.draft {
        crate::drafts::delete(conn, draft).await?;
    }
    Ok(PostOutcome {
        auto_titled,
        joined,
    })
}

/// Everything an edit writes, validated by the caller before this is opened.
/// See [`edit_post_tx`].
pub(crate) struct EditPostPlan<'a> {
    pub space_id: &'a str,
    pub participant_id: &'a str,
    /// The new generation's id.
    pub action_id: &'a str,
    pub item_id: &'a str,
    /// The current tip this edit supersedes.
    pub supersedes_action_id: &'a str,
    pub text: &'a str,
    /// The tip's reply edge, replicated.
    pub reply_to: Option<&'a str>,
    /// The surviving reference edges, replicated **at their original
    /// ordinals** (stable across generations — see `ReferenceSpec`'s ordinal
    /// convention).
    pub references: &'a [ReferenceEdgeRow],
    pub created_at: i64,
}

/// Append an edit — the new `user_input` generation, its text, its reply edge
/// and its surviving references — **in one `BEGIN IMMEDIATE` transaction.**
///
/// The same cure, for the same defect, as [`post_tx`]: a post is not its
/// action row, and an edit is sharper still — its new row *supersedes* the
/// tip, so written as separate autocommitted statements the item's current
/// generation says nothing for as long as the tail of writes takes, and a
/// reader keyed on the action (the sub-space driver's refill takes posts by
/// commit order) is entitled to that state and can plan and bill against it.
/// Nothing here spends or calls out; the caller validates before it opens
/// this, so a refused edit still writes nothing and cannot half-write either.
///
/// The item's unsaved edits ([`crate::drafts`]) go with it. Returns whether
/// there were any.
pub(crate) async fn edit_post_tx(
    conn: &Connection,
    plan: &EditPostPlan<'_>,
) -> Result<bool, AppError> {
    write_tx(conn, edit_post_tx_body(conn, plan)).await
}

async fn edit_post_tx_body(conn: &Connection, plan: &EditPostPlan<'_>) -> Result<bool, AppError> {
    insert_action(
        conn,
        &ActionEntry {
            id: plan.action_id.to_string(),
            item_id: plan.item_id.to_string(),
            supersedes_action_id: Some(plan.supersedes_action_id.to_string()),
            ..ActionEntry::new(
                ActionType::UserInput,
                plan.space_id.to_string(),
                plan.participant_id.to_string(),
                plan.created_at,
            )
        },
    )
    .await?;
    insert_text_content_block(
        conn,
        &uuid::Uuid::now_v7().to_string(),
        plan.action_id,
        0,
        "text",
        plan.text,
    )
    .await?;
    if let Some(ante) = plan.reply_to {
        insert_action_antecedent(conn, plan.action_id, ante, 0, "reply").await?;
    }
    for r in plan.references {
        insert_reference_antecedent(
            conn,
            plan.action_id,
            &r.antecedent_action_id,
            r.ordinal,
            r.content_block_id.as_deref(),
            r.range_start,
            r.range_end,
            r.annotation.as_deref(),
            r.delegation_end,
        )
        .await?;
    }
    crate::drafts::delete_edits_of(conn, plan.space_id, plan.item_id).await
}

/// Record the weights hash the Eidola gateway answered `action_id` with
/// (`action.model_sha256`): the hash the turn's model reference resolved to.
/// Written in the same transaction as the action itself; `None` writes
/// nothing, so a backend without weights hashes leaves the column NULL.
pub async fn set_action_model_sha256(
    conn: &Connection,
    action_id: &str,
    sha256: Option<&str>,
) -> Result<(), AppError> {
    let Some(sha256) = sha256 else {
        return Ok(());
    };
    conn.execute(
        "UPDATE action SET model_sha256 = ?1 WHERE id = ?2",
        (
            Value::Text(sha256.to_string()),
            Value::Text(action_id.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to record the action's weights hash: {e}"),
    })?;
    Ok(())
}

/// Record that the user dismissed the "model updated" notice of
/// `participant_id` in `space_id` under selection `model` (canonical), for
/// the weights `sha256` the tag names now (`model_update_ack`).
pub async fn acknowledge_model_update(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    model: &str,
    sha256: &str,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO model_update_ack (space_id, participant_id, model, sha256, acknowledged_at) \
         VALUES (?1, ?2, ?3, ?4, ?5) \
         ON CONFLICT (space_id, participant_id, model) \
         DO UPDATE SET sha256 = excluded.sha256, acknowledged_at = excluded.acknowledged_at",
        (
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Text(model.to_string()),
            Value::Text(sha256.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// The weights hash the user last dismissed a "model updated" notice for,
/// for `participant_id` in `space_id` under selection `model` (canonical).
pub async fn acknowledged_model_update(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    model: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT sha256 FROM model_update_ack \
             WHERE space_id = ?1 AND participant_id = ?2 AND model = ?3",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Text(model.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<String>(0).map(Some).map_err(AppError::db),
        None => Ok(None),
    }
}

/// The weights hash `action_id` was answered with (`action.model_sha256`),
/// if one was recorded.
pub async fn action_model_sha256(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT model_sha256 FROM action WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<Option<String>>(0).map_err(AppError::db),
        None => Ok(None),
    }
}

/// `action.intent` of the model calls of a turn that continues a truncated
/// answer. Such a turn is asked of the weights that wrote the answer, not of
/// what its selection resolves to, so it says nothing about where a followed
/// tag points ([`last_model_sha256`]).
pub(crate) const INTENT_CONTINUE: &str = "continue";

/// The weights hash the last answer of `participant_id` in `space_id` under
/// model selection `model` (canonical) came from, if any did — a failed
/// generation (`status = 'error'`) is no answer, whatever it recorded: what a
/// followed tag last resolved to, which the "model updated" notice compares
/// with what it resolves to now. A continuation ([`INTENT_CONTINUE`]) is
/// skipped: it records the weights of the answer it continued, which may be
/// ones the tag has since left, and counting it would raise the notice again
/// for a move the participant's later answers already followed.
pub async fn last_model_sha256(
    conn: &Connection,
    space_id: &str,
    participant_id: &str,
    model: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT model_sha256 FROM action \
             WHERE space_id = ?1 AND participant_id = ?2 AND model = ?3 \
               AND model_sha256 IS NOT NULL AND status <> 'error' \
               AND intent IS NOT ?4 \
             ORDER BY created_at DESC, id DESC LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(participant_id.to_string()),
            Value::Text(model.to_string()),
            Value::Text(INTENT_CONTINUE.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => row.get::<Option<String>>(0).map_err(AppError::db),
        None => Ok(None),
    }
}

/// Insert one action.
///
/// **The pinned `participant_scope` echo is derived inside the statement**
/// (`SELECT scope FROM participant WHERE id = ?`), never supplied by the
/// caller. The echo is a *constraint device* that must equal the participant's
/// scope at the instant of the write, and that scope is mutable: a
/// promotion flips it mid-flight, so any scope a caller captured earlier — in
/// a `TurnPrep` built before an HTTP round trip, in a turn-scoped tool — is a
/// value that can go stale between capture and write. Reading it here, in the
/// same single statement as the insert, makes staleness **unrepresentable**
/// rather than merely unlikely: turso is single-writer, so a promotion cannot
/// interleave *within* the statement, and there is no read-then-write window
/// to lose a race in. A re-resolve before the call would only narrow that
/// window; a lock would have to be held across an HTTP await.
///
/// `participant_scope` is `NOT NULL`, so an unknown participant fails loudly
/// here instead of inserting a NULL echo (which MATCH SIMPLE would then skip).
pub async fn insert_action(conn: &Connection, entry: &ActionEntry) -> Result<(), AppError> {
    let generation = entry.generation.as_ref();
    let (truncated, resumable) = match generation.map(|g| g.ending) {
        None | Some(Ending::Finished) => (false, false),
        Some(Ending::Truncated { resumable }) => (true, resumable),
    };
    conn.execute(
        "INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, \
         supersedes_action_id, supersedes_item_id, action_type, status, \
         intent, model, input_tokens, output_tokens, credits_consumed, truncated, \
         resumable, created_at) \
         VALUES (?1, ?2, ?3, (SELECT scope FROM participant WHERE id = ?3), \
                 ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
        (
            Value::Text(entry.id.clone()),
            Value::Text(entry.space_id.clone()),
            Value::Text(entry.participant_id.clone()),
            Value::Text(entry.item_id.clone()),
            opt_text(&entry.supersedes_action_id),
            // Denormalized supersedes item — always the row's own item (a
            // generation chain never hops items; the schema CHECKs equality
            // and the compound FK proves the referenced pair exists).
            match entry.supersedes_action_id {
                Some(_) => Value::Text(entry.item_id.clone()),
                None => Value::Null,
            },
            Value::Text(entry.action_type.as_str().into()),
            Value::Text(entry.status.as_str().into()),
            opt_text(&entry.intent),
            opt_text(&generation.map(|g| g.model.clone())),
            opt_int(generation.and_then(|g| g.input_tokens)),
            opt_int(generation.and_then(|g| g.output_tokens)),
            opt_int(generation.and_then(|g| g.credits_consumed)),
            Value::Integer(i64::from(truncated)),
            Value::Integer(i64::from(resumable)),
            Value::Integer(entry.created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert action: {e}"),
    })?;
    Ok(())
}

/// See [`crate::AppCore::test_insert_error_generation`]. Returns the new
/// generation's id and its space.
#[cfg(feature = "test-support")]
pub(crate) async fn test_insert_error_generation(
    conn: &Connection,
    action_id: &str,
) -> Result<(String, String), AppError> {
    let (_, space_id) = action_item_and_space(conn, action_id)
        .await?
        .ok_or_else(|| AppError::Internal {
            message: format!("action not found: {action_id}"),
        })?;
    let id = uuid::Uuid::now_v7().to_string();
    write_tx(conn, async {
        conn.execute(
            "INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, \
         supersedes_action_id, supersedes_item_id, action_type, status, created_at) \
         SELECT ?1, a.space_id, a.participant_id, p.scope, a.item_id, a.id, a.item_id, \
                'inference', 'error', ?2 \
         FROM action a JOIN participant p ON p.id = a.participant_id WHERE a.id = ?3",
            (
                Value::Text(id.clone()),
                Value::Integer(crate::now_ms()),
                Value::Text(action_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
        conn.execute(
            "INSERT INTO action_antecedent (action_id, antecedent_action_id, ordinal, relation, \
         content_block_id, range_start, range_end, annotation) \
         SELECT ?1, antecedent_action_id, ordinal, relation, content_block_id, range_start, \
                range_end, annotation \
         FROM action_antecedent WHERE action_id = ?2",
            (Value::Text(id.clone()), Value::Text(action_id.to_string())),
        )
        .await
        .map_err(AppError::db)?;
        Ok(())
    })
    .await?;
    Ok((id, space_id))
}

pub async fn insert_action_antecedent(
    conn: &Connection,
    action_id: &str,
    antecedent_action_id: &str,
    ordinal: i64,
    relation: &str,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO action_antecedent \
         (action_id, antecedent_action_id, ordinal, relation) \
         VALUES (?1, ?2, ?3, ?4)",
        (
            Value::Text(action_id.to_string()),
            Value::Text(antecedent_action_id.to_string()),
            Value::Integer(ordinal),
            Value::Text(relation.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert action_antecedent: {e}"),
    })?;
    Ok(())
}

/// Insert a non-structural `reference` edge with its quote detail columns
/// (`content_block_id` + byte `range` into that block's `text_content`, plus
/// an optional annotation). The schema CHECK requires `range_start`/`range_end`
/// to be both present or both absent, with `0 <= start < end`.
#[allow(clippy::too_many_arguments)]
pub async fn insert_reference_antecedent(
    conn: &Connection,
    action_id: &str,
    antecedent_action_id: &str,
    ordinal: i64,
    content_block_id: Option<&str>,
    range_start: Option<i64>,
    range_end: Option<i64>,
    annotation: Option<&str>,
    delegation_end: Option<DelegationEnd>,
) -> Result<(), AppError> {
    fn opt_text(v: Option<&str>) -> Value {
        match v {
            Some(s) => Value::Text(s.to_string()),
            None => Value::Null,
        }
    }
    fn opt_int(v: Option<i64>) -> Value {
        match v {
            Some(n) => Value::Integer(n),
            None => Value::Null,
        }
    }
    conn.execute(
        "INSERT INTO action_antecedent \
         (action_id, antecedent_action_id, ordinal, relation, \
          content_block_id, range_start, range_end, annotation, delegation_end) \
         VALUES (?1, ?2, ?3, 'reference', ?4, ?5, ?6, ?7, ?8)",
        (
            Value::Text(action_id.to_string()),
            Value::Text(antecedent_action_id.to_string()),
            Value::Integer(ordinal),
            opt_text(content_block_id),
            opt_int(range_start),
            opt_int(range_end),
            opt_text(annotation),
            opt_text(delegation_end.map(|end| end.token()).as_deref()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert reference antecedent: {e}"),
    })?;
    Ok(())
}

/// One outgoing `reference` edge of an action, with the referenced content
/// block's text joined in (for snippet resolution). Ordered by `ordinal`.
#[derive(Debug, PartialEq, Eq)]
pub struct ReferenceEdgeRow {
    pub ordinal: i64,
    pub antecedent_action_id: String,
    pub content_block_id: Option<String>,
    pub range_start: Option<i64>,
    pub range_end: Option<i64>,
    pub annotation: Option<String>,
    pub delegation_end: Option<DelegationEnd>,
    /// `text_content` of the referenced content block, when the edge carries
    /// a `content_block_id` and that block has text.
    pub block_text: Option<String>,
    /// Action type of the antecedent, and block type of the quoted block (when
    /// there is one). Carried so a reader can apply the quotable rule —
    /// [`is_post_action_type`] + [`QUOTABLE_BLOCK_TYPE`] — *without* the query
    /// dropping rows: `edit_post` replicates whatever edges exist, and a
    /// replication that silently lost one would rewrite history.
    pub antecedent_action_type: ActionType,
    pub block_type: Option<String>,
    /// The quoted post's author, as its **own** space names it:
    /// `COALESCE(space_participant.override_label, participant.label)` joined
    /// on `ant.space_id`. A per-space override is that space's name for the
    /// participant, so the reading space's override would misattribute a
    /// cross-space passage.
    pub antecedent_author_label: String,
}

impl ReferenceEdgeRow {
    /// Whether this edge's quoted passage may be shown or sent — a post's
    /// `text` block and nothing else (see [`crate::Inner::validate_reference_spec`]
    /// for why an edge could be otherwise).
    pub fn is_quotable(&self) -> bool {
        self.antecedent_action_type.is_post()
            && self.block_type.as_deref() == Some(QUOTABLE_BLOCK_TYPE)
    }

    /// Whether the edge names a range at all. A range-less reference is a
    /// plain backlink — a pointer to a post, not a quote of one — which
    /// [`crate::ReferenceSpec`] permits deliberately ("both present or both
    /// absent"), so a reader must not describe it as a quote that failed.
    pub fn has_range(&self) -> bool {
        self.range_start.is_some() && self.range_end.is_some()
    }
}

/// How a post's author is **named**, as one SQL fragment every reader shares.
///
/// Two things about it are load-bearing and both are easy to get wrong
/// separately: the label is the one that post's **own space** gives the author
/// (a reading space's override is that space's name for somebody, and using it
/// on a cross-space passage misattributes it), and there is **no liveness
/// filter** — who wrote a post goes on being named after they retire, which is
/// exactly the record retirement promises to leave alone. Reads the author as
/// `p` and their membership of the post's space as `sp`.
pub(crate) const POST_AUTHOR_LABEL_SQL: &str = "COALESCE(sp.override_label, p.label)";

/// The joins [`POST_AUTHOR_LABEL_SQL`] reads from.
pub(crate) const POST_AUTHOR_JOIN_SQL: &str = "JOIN participant p ON p.id = ant.participant_id \
     LEFT JOIN space_participant sp \
       ON sp.space_id = ant.space_id AND sp.participant_id = ant.participant_id";

/// How a post's author is named, for a reader holding the post rather than an
/// edge to it — the same fragment [`reference_antecedents`] joins, asked
/// directly, so a passage cannot be attributed one way in a prompt and another
/// way in the record. `None` for an action that does not exist.
pub async fn post_author_label(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {POST_AUTHOR_LABEL_SQL} FROM action ant {POST_AUTHOR_JOIN_SQL} \
             WHERE ant.id = ?1"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// An edge's `delegation_end`. A value this build does not know reads as no
/// ending: the quote still shows, and no reader is told an ending that was
/// guessed at.
fn delegation_end_of(row: &turso::Row, column: usize) -> Result<Option<DelegationEnd>, AppError> {
    let stored = row.get::<Option<String>>(column).map_err(AppError::db)?;
    Ok(stored.as_deref().and_then(DelegationEnd::parse))
}

const REFERENCE_EDGE_COLUMNS: &str = "aa.ordinal, aa.antecedent_action_id, aa.content_block_id, \
     aa.range_start, aa.range_end, aa.annotation, cb.text_content, ant.action_type, cb.block_type";

/// The edge [`REFERENCE_EDGE_COLUMNS`], [`POST_AUTHOR_LABEL_SQL`] then
/// `aa.delegation_end` select.
fn reference_edge_row(row: &turso::Row) -> Result<ReferenceEdgeRow, AppError> {
    Ok(ReferenceEdgeRow {
        ordinal: row.get::<i64>(0).map_err(AppError::db)?,
        antecedent_action_id: row.get::<String>(1).map_err(AppError::db)?,
        content_block_id: row.get::<Option<String>>(2).map_err(AppError::db)?,
        range_start: row.get::<Option<i64>>(3).map_err(AppError::db)?,
        range_end: row.get::<Option<i64>>(4).map_err(AppError::db)?,
        annotation: row.get::<Option<String>>(5).map_err(AppError::db)?,
        block_text: row.get::<Option<String>>(6).map_err(AppError::db)?,
        antecedent_action_type: ActionType::column(row, 7)?,
        block_type: row.get::<Option<String>>(8).map_err(AppError::db)?,
        antecedent_author_label: row.get::<String>(9).map_err(AppError::db)?,
        delegation_end: delegation_end_of(row, 10)?,
    })
}

/// The `reference`-relation antecedents of an action, ordinal order. Used by
/// `edit_post` to replicate references onto a new generation and by the
/// upstream-context embed expansion — which also renders each passage's
/// byline, hence the author join (on the **antecedent's** space).
pub async fn reference_antecedents(
    conn: &Connection,
    action_id: &str,
) -> Result<Vec<ReferenceEdgeRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {REFERENCE_EDGE_COLUMNS}, {POST_AUTHOR_LABEL_SQL}, aa.delegation_end \
             FROM action_antecedent aa \
             JOIN action ant ON ant.id = aa.antecedent_action_id \
             {POST_AUTHOR_JOIN_SQL} \
             LEFT JOIN content_block cb ON cb.id = aa.content_block_id \
             WHERE aa.action_id = ?1 AND aa.relation = 'reference' \
             ORDER BY aa.ordinal ASC",
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(reference_edge_row(&row)?);
    }
    Ok(out)
}

/// Chunk size for batched `IN (?1, ?2, ...)` reads, comfortably below SQLite's
/// historical 999-parameter ceiling.
const SQL_IN_CHUNK_SIZE: usize = 256;

/// Positional bind-parameter list `?1, ?2, ..., ?N` for a batched `IN (...)`
/// clause. `count` must be non-zero.
fn sql_placeholders(count: usize) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(count * 5);
    for i in 1..=count {
        if i > 1 {
            out.push_str(", ");
        }
        let _ = write!(out, "?{i}");
    }
    out
}

/// Batched counterpart of [`reference_antecedents`]: all `reference` edges for
/// every action id in `action_ids`, grouped by referring `action_id`, each
/// group ordered by `ordinal ASC`. Actions with no reference edges are absent
/// from the returned map.
///
/// Deduplicates `action_ids` before chunking at `SQL_IN_CHUNK_SIZE`, so a long
/// conversation spine never exceeds SQLite's bind-parameter ceiling and never
/// returns duplicate edges.
pub async fn reference_antecedents_batch(
    conn: &Connection,
    action_ids: &[&str],
) -> Result<std::collections::HashMap<String, Vec<ReferenceEdgeRow>>, AppError> {
    let (out, _queries) =
        reference_antecedents_batch_chunked(conn, action_ids, SQL_IN_CHUNK_SIZE).await?;
    Ok(out)
}

async fn reference_antecedents_batch_chunked(
    conn: &Connection,
    action_ids: &[&str],
    chunk_size: usize,
) -> Result<
    (
        std::collections::HashMap<String, Vec<ReferenceEdgeRow>>,
        usize,
    ),
    AppError,
> {
    let mut seen: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(action_ids.len());
    let unique: Vec<&str> = action_ids
        .iter()
        .copied()
        .filter(|id| seen.insert(*id))
        .collect();
    if unique.is_empty() {
        return Ok((std::collections::HashMap::new(), 0));
    }

    let chunk_size = chunk_size.max(1);
    let mut out: std::collections::HashMap<String, Vec<ReferenceEdgeRow>> =
        std::collections::HashMap::new();
    let mut queries = 0usize;

    for chunk in unique.chunks(chunk_size) {
        let placeholders = sql_placeholders(chunk.len());
        let mut stmt = conn
            .prepare(&format!(
                "SELECT {REFERENCE_EDGE_COLUMNS}, {POST_AUTHOR_LABEL_SQL}, \
                        aa.delegation_end, aa.action_id \
                 FROM action_antecedent aa \
                 JOIN action ant ON ant.id = aa.antecedent_action_id \
                 {POST_AUTHOR_JOIN_SQL} \
                 LEFT JOIN content_block cb ON cb.id = aa.content_block_id \
                 WHERE aa.action_id IN ({placeholders}) AND aa.relation = 'reference' \
                 ORDER BY aa.action_id ASC, aa.ordinal ASC",
            ))
            .await
            .map_err(AppError::db)?;
        let params: Vec<Value> = chunk
            .iter()
            .map(|id| Value::Text((*id).to_string()))
            .collect();
        let mut rows = stmt.query(params).await.map_err(AppError::db)?;
        queries += 1;
        while let Some(row) = rows.next().await.map_err(AppError::db)? {
            let action_id = row.get::<String>(11).map_err(AppError::db)?;
            out.entry(action_id)
                .or_default()
                .push(reference_edge_row(&row)?);
        }
    }
    Ok((out, queries))
}

/// `(action_id, block_type, text_content)` of a content block, or `None` if the
/// block doesn't exist. Used to validate that a [`crate::ReferenceSpec`]'s block
/// belongs to its antecedent action, is quotable at all
/// ([`QUOTABLE_BLOCK_TYPE`]), and that its byte range is honest.
pub async fn content_block_owner_text(
    conn: &Connection,
    content_block_id: &str,
) -> Result<Option<(String, String, Option<String>)>, AppError> {
    let mut stmt = conn
        .prepare("SELECT action_id, block_type, text_content FROM content_block WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(content_block_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
            row.get::<Option<String>>(2).map_err(AppError::db)?,
        ))),
    }
}

/// `(id, text_content)` of an action's first content block, whatever its type.
/// Test-only support for `AppCore::test_insert_unvalidated_reference`; the
/// production reference path never needs to name a block it wasn't given.
#[doc(hidden)]
#[cfg(feature = "test-support")]
pub async fn first_content_block(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<(String, Option<String>)>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, text_content FROM content_block \
             WHERE action_id = ?1 ORDER BY ordinal ASC LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<Option<String>>(1).map_err(AppError::db)?,
        ))),
    }
}

/// `(space_id, action_type)` of an action, or `None` if it doesn't exist — what
/// the reference gate needs to decide *where* a quote points and *what kind of
/// thing* it points at, in one read.
pub async fn action_space_and_type(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<(String, ActionType)>, AppError> {
    let mut stmt = conn
        .prepare("SELECT space_id, action_type FROM action WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some((
            row.get::<String>(0).map_err(AppError::db)?,
            ActionType::column(&row, 1)?,
        ))),
    }
}

/// Whether `action_id` is a **post `space_id` currently shows** — current
/// generation, terminal status, post type, the transcript's predicate. The
/// spawn's anchor guard asks this so a delegation cannot be opened from a
/// generation the parent hides.
async fn is_visible_post_in_space(
    conn: &Connection,
    space_id: &str,
    action_id: &str,
) -> Result<bool, AppError> {
    let sql = format!(
        "SELECT 1 FROM action a \
         JOIN item_current ic ON ic.current_action_id = a.id \
         WHERE a.id = ?1 AND a.space_id = ?2 \
           AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         LIMIT 1"
    );
    let mut rows = conn
        .query(
            &sql,
            (
                Value::Text(action_id.to_string()),
                Value::Text(space_id.to_string()),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

/// The post `action_id`'s item currently shows, or `None` if that item has no
/// visible tip — superseded wording, a hidden `error` generation, a missing
/// row. The walk asks this of every frontier id before planning it, so an
/// The post an **item** currently shows in `space_id`, or `None` when it shows
/// none — the item-keyed twin of [`visible_tip_of_action`], through the same
/// transcript predicate (current generation, terminal status, post type).
///
/// It exists for the one question an action id cannot answer: *has the turn
/// that opened this delegated room written its answer yet?* A turn mints the
/// item its answer will be written under before it makes a single request
/// (`AttachPlan::item_id`), and that item is the only thing that identifies
/// one turn among several the same agent may be running against the same post
/// — the answer's own action id does not exist until the turn ends, and a
/// capped or budget-stopped turn never writes one at all.
///
/// **`after_row` is still required, and the two rules are not redundant.** An
/// item names the turn but not the *generation*: a regeneration's is the item
/// it is revising, whose visible post until the turn lands is the answer being
/// replaced. So the item rules out an answer from
/// **another** turn, and the watermark rules out an answer that predates the
/// room; each covers exactly what the other cannot. See
/// [`last_reply_by_participant`] for the watermark's own argument.
pub async fn visible_post_of_item(
    conn: &Connection,
    space_id: &str,
    item_id: &str,
    after_row: Option<i64>,
) -> Result<Option<String>, AppError> {
    let sql = format!(
        "SELECT tip.id FROM item_current ic \
         JOIN action tip ON tip.id = ic.current_action_id \
         WHERE ic.item_id = ?1 AND ic.space_id = ?2 \
           AND tip.rowid > ?3 \
           AND tip.status IN ({FINISHED_STATUSES_SQL}) \
           AND tip.action_type IN ({POST_TYPES_SQL}) \
         LIMIT 1"
    );
    let mut rows = conn
        .query(
            &sql,
            (
                Value::Text(item_id.to_string()),
                Value::Text(space_id.to_string()),
                Value::Integer(after_row.unwrap_or(0)),
            ),
        )
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// edit or regeneration that landed while a sibling branch was walking is
/// one wording, not two.
pub async fn visible_tip_of_action(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let sql = format!(
        "SELECT tip.id FROM action a \
         JOIN item_current ic ON ic.item_id = a.item_id AND ic.space_id = a.space_id \
         JOIN action tip ON tip.id = ic.current_action_id \
         WHERE a.id = ?1 \
           AND tip.status IN ({FINISHED_STATUSES_SQL}) \
           AND tip.action_type IN ({POST_TYPES_SQL}) \
         LIMIT 1"
    );
    let mut rows = conn
        .query(&sql, (Value::Text(action_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// One incoming `reference` edge: a post (elsewhere or in the same space)
/// referencing the queried action. Restricted to referrers that are their
/// item's **current generation** with terminal status — the set whose quotes
/// should highlight the source. The target is the *concrete generation*
/// queried (references never remap to tips).
pub struct IncomingReferenceRow {
    /// The referring post's action id (a current generation).
    pub action_id: String,
    /// The referring post's **item** — its identity across generations.
    ///
    /// The action id is the generation, and an edit mints a new one: editing a
    /// referring post without touching its quote replicates the edge onto a
    /// fresh action, so the backlink is the same backlink while
    /// [`Self::action_id`] is not the same string. Anything holding on to a
    /// row across a reload wants this.
    pub item_id: String,
    /// The referring post's space (references may cross spaces).
    pub space_id: String,
    pub ordinal: i64,
    pub content_block_id: Option<String>,
    pub range_start: Option<i64>,
    pub range_end: Option<i64>,
    pub annotation: Option<String>,
    pub created_at: i64,
    /// The **referring** post's author, as that post's own space names it
    /// (`COALESCE(space_participant.override_label, participant.label)` joined
    /// on `ar.space_id`). Carried for the same reason the outgoing direction
    /// carries [`AntecedentEdgeRow::antecedent_author_label`]: a referrer in
    /// another space cannot be named from anything the quoted space knows.
    pub author_label: String,
    /// The referring post's author's participant **kind**, from the same join.
    /// The label is not renderable on its own — see
    /// [`crate::IncomingReference::author_kind`].
    pub author_kind: ParticipantKind,
    /// The referring space's title, `NULL` for one never named.
    ///
    /// An author does not identify a post: the same participant can quote one
    /// passage from two conversations, and a surface listing backlinks would
    /// then offer two rows that read alike and open different windows. The
    /// title is what tells them apart, and it travels with the row that already
    /// names that space by id. A surface that shows it wants
    /// [`crate::AppCore::references_to_visible_to`], which reports only spaces
    /// the viewer may read.
    pub space_title: Option<String>,
}

/// All current-generation posts referencing `antecedent_action_id` (relation
/// `reference`), with their quoted ranges — the reverse index behind source
/// highlights and click-to-navigate. Pure read.
pub async fn references_to(
    conn: &Connection,
    antecedent_action_id: &str,
) -> Result<Vec<IncomingReferenceRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT aa.action_id, ar.space_id, aa.ordinal, aa.content_block_id, \
                    aa.range_start, aa.range_end, aa.annotation, ar.created_at, \
                    COALESCE(rsp.override_label, rp.label), rp.kind, rs.title, \
                    ar.item_id \
             FROM action_antecedent aa \
             JOIN action_resolved ar ON ar.action_id = aa.action_id \
             JOIN participant rp ON rp.id = ar.participant_id \
             JOIN space rs ON rs.id = ar.space_id \
             LEFT JOIN space_participant rsp \
               ON rsp.space_id = ar.space_id AND rsp.participant_id = ar.participant_id \
             WHERE aa.antecedent_action_id = ?1 \
               AND aa.relation = 'reference' \
               AND ar.action_type IN ({POST_TYPES_SQL}) \
               AND ar.is_current = 1 \
               AND ar.status IN ({FINISHED_STATUSES_SQL}) \
             ORDER BY ar.created_at ASC, aa.action_id ASC, aa.ordinal ASC"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(antecedent_action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(IncomingReferenceRow {
            action_id: row.get::<String>(0).map_err(AppError::db)?,
            space_id: row.get::<String>(1).map_err(AppError::db)?,
            ordinal: row.get::<i64>(2).map_err(AppError::db)?,
            content_block_id: row.get::<Option<String>>(3).map_err(AppError::db)?,
            range_start: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            range_end: row.get::<Option<i64>>(5).map_err(AppError::db)?,
            annotation: row.get::<Option<String>>(6).map_err(AppError::db)?,
            created_at: row.get::<i64>(7).map_err(AppError::db)?,
            author_label: row.get::<String>(8).map_err(AppError::db)?,
            author_kind: ParticipantKind::column(&row, 9)?,
            space_title: row.get::<Option<String>>(10).map_err(AppError::db)?,
            item_id: row.get::<String>(11).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// `action.intent` marking a `checkpoint` action as a branch summary (see
/// [`crate::summaries`]).
pub const BRANCH_SUMMARY_INTENT: &str = "branch_summary";

/// Ordinal of a branch summary's `reference` edge to the **branch root** —
/// which branch this summarizes. Any generation of the root resolves to the
/// same item, which is the identity the cache keys on.
pub const BRANCH_SUMMARY_ROOT_ORDINAL: i64 = 1;

/// Ordinal of a branch summary's `reference` edge to the **tip it read** — the
/// concrete generation the summary was current as of, i.e. the cache key.
/// (Ordinal 0 stays reserved for the structural `reply` edge, which a summary
/// does not have: it is not part of the thread.)
pub const BRANCH_SUMMARY_TIP_ORDINAL: i64 = 2;

/// One current-generation branch summary in a space.
#[derive(Clone, Debug)]
pub struct BranchSummaryRow {
    /// Item id of the branch's root post — the branch's stable identity.
    pub branch_item_id: String,
    /// The summary action (the item's current generation).
    pub action_id: String,
    /// The summary's item — superseded, not replaced, when it regenerates.
    pub item_id: String,
    /// The branch tip this summary read. Compare against the branch's current
    /// tip to decide whether it is stale.
    pub summarized_action_id: String,
    pub text: String,
}

/// Every branch summary in a space, at its current generation.
pub async fn current_branch_summaries(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<BranchSummaryRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT root.item_id, s.id, s.item_id, tip_e.antecedent_action_id, cb.text_content \
             FROM action s \
             JOIN action_antecedent root_e \
               ON root_e.action_id = s.id AND root_e.ordinal = {BRANCH_SUMMARY_ROOT_ORDINAL} \
             JOIN action root ON root.id = root_e.antecedent_action_id \
             JOIN action_antecedent tip_e \
               ON tip_e.action_id = s.id AND tip_e.ordinal = {BRANCH_SUMMARY_TIP_ORDINAL} \
             LEFT JOIN content_block cb ON cb.action_id = s.id AND cb.ordinal = 0 \
             WHERE s.space_id = ?1 AND s.action_type = 'checkpoint' AND s.intent = ?2 \
               AND NOT EXISTS (SELECT 1 FROM action x WHERE x.supersedes_action_id = s.id)"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(space_id.to_string()),
            Value::Text(BRANCH_SUMMARY_INTENT.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let text: Option<String> = row.get(4).map_err(AppError::db)?;
        let Some(text) = text else { continue };
        out.push(BranchSummaryRow {
            branch_item_id: row.get::<String>(0).map_err(AppError::db)?,
            action_id: row.get::<String>(1).map_err(AppError::db)?,
            item_id: row.get::<String>(2).map_err(AppError::db)?,
            summarized_action_id: row.get::<String>(3).map_err(AppError::db)?,
            text,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Agent memory (see [`crate::memory`])
// ---------------------------------------------------------------------------

/// A new memory block's identity row, as it is **written**. Its *contents*
/// live on the item's action generations; this is who owns it, what it is
/// called, and where it applies.
#[derive(Clone, Debug)]
pub struct NewMemoryBlock {
    pub item_id: String,
    pub root_action_id: String,
    /// The owning agent. No scope field, for the same reason [`ActionEntry`]
    /// has none — [`insert_memory_block`] derives the echo from this id.
    pub owner_participant_id: String,
    pub name: String,
    /// `core` or `space` — the scope *label*, which is addressing and has
    /// nothing to do with the owner's participant scope.
    pub scope: String,
    /// Residence: the space the block is about.
    pub space_id: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One block's identity row as it is **read back** (the write shape is
/// [`NewMemoryBlock`]).
#[derive(Clone, Debug)]
pub struct MemoryBlockRow {
    pub item_id: String,
    pub root_action_id: String,
    pub owner_participant_id: String,
    pub owner_scope: String,
    pub name: String,
    /// `core` (loads wherever the owner goes) or `space` (loads in
    /// `space_id` only). Addressing, never ownership.
    pub scope: String,
    /// Residence: the space the block is about, and where its actions live.
    pub space_id: String,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One block as a turn loads it: the identity plus the current generation's
/// text.
#[derive(Clone, Debug)]
pub struct MemoryEntryRow {
    pub item_id: String,
    pub name: String,
    pub scope: String,
    pub space_id: String,
    pub action_id: String,
    pub text: String,
    pub updated_at: i64,
}

/// One generation of a block, for inspection.
#[derive(Clone, Debug)]
pub struct MemoryRevisionRow {
    pub action_id: String,
    /// Who wrote *this* generation. The owner is on the block; this is the
    /// author, which is what tells a self-revision from a human correction.
    pub author_participant_id: String,
    pub created_at: i64,
    pub text: String,
}

/// Insert a block's identity row. Like [`insert_action`], the pinned
/// `owner_scope` echo is **derived inside the statement** — [`NewMemoryBlock`]
/// therefore has no scope field to get wrong, and a promotion landing between
/// a revision's action write and this one can no longer strand the action
/// without its block.
pub async fn insert_memory_block(conn: &Connection, row: &NewMemoryBlock) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO memory_block (item_id, root_action_id, owner_participant_id, owner_scope, \
         name, scope, space_id, created_at, updated_at) \
         VALUES (?1, ?2, ?3, (SELECT scope FROM participant WHERE id = ?3), \
                 ?4, ?5, ?6, ?7, ?8)",
        (
            Value::Text(row.item_id.clone()),
            Value::Text(row.root_action_id.clone()),
            Value::Text(row.owner_participant_id.clone()),
            Value::Text(row.name.clone()),
            Value::Text(row.scope.clone()),
            Value::Text(row.space_id.clone()),
            Value::Integer(row.created_at),
            Value::Integer(row.updated_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert memory block: {e}"),
    })?;
    Ok(())
}

/// Record a revision against an existing block: its scope may move (`core` ⇄
/// `space`) and its `updated_at` advances. The contents are the new
/// generation's, so nothing else here changes.
pub async fn touch_memory_block(
    conn: &Connection,
    item_id: &str,
    scope: &str,
    updated_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "UPDATE memory_block SET scope = ?2, updated_at = ?3 WHERE item_id = ?1",
        (
            Value::Text(item_id.to_string()),
            Value::Text(scope.to_string()),
            Value::Integer(updated_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to update memory block: {e}"),
    })?;
    Ok(())
}

fn memory_block_row(row: &turso::Row) -> Result<MemoryBlockRow, AppError> {
    Ok(MemoryBlockRow {
        item_id: row.get::<String>(0).map_err(AppError::db)?,
        root_action_id: row.get::<String>(1).map_err(AppError::db)?,
        owner_participant_id: row.get::<String>(2).map_err(AppError::db)?,
        owner_scope: row.get::<String>(3).map_err(AppError::db)?,
        name: row.get::<String>(4).map_err(AppError::db)?,
        scope: row.get::<String>(5).map_err(AppError::db)?,
        space_id: row.get::<String>(6).map_err(AppError::db)?,
        created_at: row.get::<i64>(7).map_err(AppError::db)?,
        updated_at: row.get::<i64>(8).map_err(AppError::db)?,
    })
}

const MEMORY_BLOCK_COLUMNS: &str = "item_id, root_action_id, owner_participant_id, owner_scope, \
                                    name, scope, space_id, created_at, updated_at";

/// The owner's block of that name, wherever it resides. Names are unique per
/// owner, so this is the upsert key `remember` addresses.
pub async fn memory_block_by_name(
    conn: &Connection,
    owner_participant_id: &str,
    name: &str,
) -> Result<Option<MemoryBlockRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {MEMORY_BLOCK_COLUMNS} FROM memory_block \
             WHERE owner_participant_id = ?1 AND name = ?2"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(owner_participant_id.to_string()),
            Value::Text(name.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(memory_block_row(&row)?)),
    }
}

/// Every block an owner has, newest-updated first — the inspection read (and
/// the block-count budget's denominator).
pub async fn memory_blocks_owned(
    conn: &Connection,
    owner_participant_id: &str,
) -> Result<Vec<MemoryBlockRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {MEMORY_BLOCK_COLUMNS} FROM memory_block \
             WHERE owner_participant_id = ?1 ORDER BY updated_at DESC, name ASC"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(owner_participant_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(memory_block_row(&row)?);
    }
    Ok(out)
}

/// **The loading rule**: the participant's `core` blocks plus the blocks about
/// `space_id`, each at its current generation, core first then by name.
///
/// The order is a function of the data (not of write order), so a turn's bytes
/// only move when the memory itself does.
pub async fn participant_memory(
    conn: &Connection,
    owner_participant_id: &str,
    space_id: &str,
) -> Result<Vec<MemoryEntryRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT m.item_id, m.name, m.scope, m.space_id, ic.current_action_id, \
                    cb.text_content, m.updated_at \
             FROM memory_block m \
             JOIN item_current ic \
               ON ic.space_id = m.space_id AND ic.item_id = m.item_id \
             LEFT JOIN content_block cb \
               ON cb.action_id = ic.current_action_id AND cb.ordinal = 0 \
             WHERE m.owner_participant_id = ?1 \
               AND (m.scope = 'core' OR m.space_id = ?2) \
             ORDER BY CASE m.scope WHEN 'core' THEN 0 ELSE 1 END, m.name ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((
            Value::Text(owner_participant_id.to_string()),
            Value::Text(space_id.to_string()),
        ))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let text: Option<String> = row.get(5).map_err(AppError::db)?;
        let Some(text) = text else { continue };
        out.push(MemoryEntryRow {
            item_id: row.get::<String>(0).map_err(AppError::db)?,
            name: row.get::<String>(1).map_err(AppError::db)?,
            scope: row.get::<String>(2).map_err(AppError::db)?,
            space_id: row.get::<String>(3).map_err(AppError::db)?,
            action_id: row.get::<String>(4).map_err(AppError::db)?,
            text,
            updated_at: row.get::<i64>(6).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// Every generation of a block, oldest first — the revision history the
/// inspector reads (and the authorship trail).
pub async fn memory_revisions(
    conn: &Connection,
    item_id: &str,
) -> Result<Vec<MemoryRevisionRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT a.id, a.participant_id, a.created_at, cb.text_content \
             FROM action a \
             LEFT JOIN content_block cb ON cb.action_id = a.id AND cb.ordinal = 0 \
             JOIN memory_block m ON m.item_id = a.item_id AND m.space_id = a.space_id \
             JOIN action_resolved ar ON ar.action_id = a.id \
             WHERE m.item_id = ?1 ORDER BY ar.generation ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(item_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(MemoryRevisionRow {
            action_id: row.get::<String>(0).map_err(AppError::db)?,
            author_participant_id: row.get::<String>(1).map_err(AppError::db)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            text: row
                .get::<Option<String>>(3)
                .map_err(AppError::db)?
                .unwrap_or_default(),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Content block operations
// ---------------------------------------------------------------------------

pub async fn insert_text_content_block(
    conn: &Connection,
    id: &str,
    action_id: &str,
    ordinal: i64,
    block_type: &str,
    text_content: &str,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO content_block (id, action_id, ordinal, block_type, text_content) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        (
            Value::Text(id.to_string()),
            Value::Text(action_id.to_string()),
            Value::Integer(ordinal),
            Value::Text(block_type.to_string()),
            Value::Text(text_content.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert content_block: {e}"),
    })?;
    Ok(())
}

/// Insert a `tool_use` content block — one tool call the model requested.
///
/// The schema requires both `tool_name` and `tool_call_id` on this block type
/// (and forbids `media_data`); the call's arguments text is stored verbatim in
/// `data` — the text the call ran and is replayed with, valid JSON or not.
pub async fn insert_tool_use_content_block(
    conn: &Connection,
    id: &str,
    action_id: &str,
    ordinal: i64,
    tool_name: &str,
    tool_call_id: &str,
    arguments: &str,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO content_block \
         (id, action_id, ordinal, block_type, tool_name, tool_call_id, data) \
         VALUES (?1, ?2, ?3, 'tool_use', ?4, ?5, ?6)",
        (
            Value::Text(id.to_string()),
            Value::Text(action_id.to_string()),
            Value::Integer(ordinal),
            Value::Text(tool_name.to_string()),
            Value::Text(tool_call_id.to_string()),
            Value::Text(arguments.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert tool_use content_block: {e}"),
    })?;
    Ok(())
}

/// Insert a `tool_result` content block — what the harness handed back for one
/// call. Keyed by `tool_call_id` (the schema requires it and forbids
/// `tool_name` here); `text_content` is exactly the text the model was shown,
/// including an honest error line when the tool failed.
pub async fn insert_tool_result_content_block(
    conn: &Connection,
    id: &str,
    action_id: &str,
    ordinal: i64,
    tool_call_id: &str,
    text_content: &str,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO content_block \
         (id, action_id, ordinal, block_type, tool_call_id, text_content) \
         VALUES (?1, ?2, ?3, 'tool_result', ?4, ?5)",
        (
            Value::Text(id.to_string()),
            Value::Text(action_id.to_string()),
            Value::Integer(ordinal),
            Value::Text(tool_call_id.to_string()),
            Value::Text(text_content.to_string()),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert tool_result content_block: {e}"),
    })?;
    Ok(())
}

/// A raw action row plus its content blocks and structural reply parent —
/// **including the trace types** (`tool_call` / `tool_result`) that the render
/// views deliberately collapse out.
///
/// Exposed for the chat-path tests behind `AppCore::test_space_actions`: the
/// tool loop's durable rows are invisible to `get_space_tree` by design, so
/// asserting on them needs a view that doesn't filter. It is a plain SELECT —
/// no production caller, and nothing here that a future Record surface
/// couldn't reuse.
#[derive(Debug, Clone)]
pub struct RawActionRow {
    pub id: String,
    pub action_type: ActionType,
    /// The acting participant, with the pinned composite echo of its scope.
    /// The echo is a constraint device, not a historical claim —
    /// in-place promotion rewrites it across an agent's whole trail via
    /// `ON UPDATE CASCADE` while `participant_id`, the identity, never moves.
    pub participant_id: String,
    pub participant_scope: String,
    pub status: ActionStatus,
    pub model: Option<String>,
    /// The weights hash the action's Eidola model reference resolved to.
    pub model_sha256: Option<String>,
    pub credits_consumed: Option<i64>,
    pub reply_to: Option<String>,
    pub blocks: Vec<RawBlockRow>,
}

/// One content block of a [`RawActionRow`].
#[derive(Debug, Clone, Default)]
pub struct RawBlockRow {
    pub block_type: String,
    pub text_content: Option<String>,
    pub tool_name: Option<String>,
    pub tool_call_id: Option<String>,
    pub data: Option<String>,
    pub phase: Option<String>,
    pub tool_namespace: Option<String>,
    pub token_lengths: Option<String>,
}

/// An action's content blocks, in order.
async fn raw_blocks(conn: &Connection, action_id: &str) -> Result<Vec<RawBlockRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT block_type, text_content, tool_name, tool_call_id, data, \
             phase, tool_namespace, token_lengths \
             FROM content_block WHERE action_id = ?1 ORDER BY ordinal ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(RawBlockRow {
            block_type: row.get::<String>(0).map_err(AppError::db)?,
            text_content: row.get::<Option<String>>(1).map_err(AppError::db)?,
            tool_name: row.get::<Option<String>>(2).map_err(AppError::db)?,
            tool_call_id: row.get::<Option<String>>(3).map_err(AppError::db)?,
            data: row.get::<Option<String>>(4).map_err(AppError::db)?,
            phase: row.get::<Option<String>>(5).map_err(AppError::db)?,
            tool_namespace: row.get::<Option<String>>(6).map_err(AppError::db)?,
            token_lengths: row.get::<Option<String>>(7).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// Every action in a space, oldest first, with its blocks and reply parent.
pub async fn raw_space_actions(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<RawActionRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT a.id, a.action_type, a.status, a.model, a.credits_consumed, \
                    (SELECT aa.antecedent_action_id FROM action_antecedent aa \
                      WHERE aa.action_id = a.id AND aa.relation = 'reply'), \
                    a.participant_id, a.participant_scope, a.model_sha256 \
             FROM action a WHERE a.space_id = ?1 ORDER BY a.created_at ASC, a.id ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out: Vec<RawActionRow> = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(RawActionRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            action_type: ActionType::column(&row, 1)?,
            status: ActionStatus::column(&row, 2)?,
            model: row.get::<Option<String>>(3).map_err(AppError::db)?,
            credits_consumed: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            reply_to: row.get::<Option<String>>(5).map_err(AppError::db)?,
            participant_id: row.get::<String>(6).map_err(AppError::db)?,
            participant_scope: row.get::<String>(7).map_err(AppError::db)?,
            model_sha256: row.get::<Option<String>>(8).map_err(AppError::db)?,
            blocks: Vec::new(),
        });
    }
    for action in out.iter_mut() {
        action.blocks = raw_blocks(conn, &action.id).await?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: System prompt operations
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub async fn upsert_system_prompt(conn: &Connection, text: &str) -> Result<String, AppError> {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(text.as_bytes());
    let hash: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    conn.execute(
        "INSERT OR IGNORE INTO system_prompt (hash, text) VALUES (?1, ?2)",
        (Value::Text(hash.clone()), Value::Text(text.to_string())),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to upsert system_prompt: {e}"),
    })?;
    Ok(hash)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Context assembly operations
// ---------------------------------------------------------------------------

pub async fn insert_context_assembly(
    conn: &Connection,
    id: &str,
    action_id: &str,
    system_prompt_hash: Option<&str>,
    total_tokens: Option<i64>,
    truncation_applied: bool,
    created_at: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO context_assembly (id, action_id, system_prompt_hash, total_tokens, truncation_applied, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        (
            Value::Text(id.to_string()),
            Value::Text(action_id.to_string()),
            match system_prompt_hash {
                Some(h) => Value::Text(h.to_string()),
                None => Value::Null,
            },
            match total_tokens {
                Some(t) => Value::Integer(t),
                None => Value::Null,
            },
            Value::Integer(if truncation_applied { 1 } else { 0 }),
            Value::Integer(created_at),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert context_assembly: {e}"),
    })?;
    Ok(())
}

pub async fn insert_context_assembly_action(
    conn: &Connection,
    context_assembly_id: &str,
    action_id: &str,
    position: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO context_assembly_action (context_assembly_id, action_id, position) \
         VALUES (?1, ?2, ?3)",
        (
            Value::Text(context_assembly_id.to_string()),
            Value::Text(action_id.to_string()),
            Value::Integer(position),
        ),
    )
    .await
    .map_err(|e| AppError::Database {
        message: format!("failed to insert context_assembly_action: {e}"),
    })?;
    Ok(())
}

/// The actions an inference's context assembly records, in `position` order —
/// the ordered composition of the prompt that produced it.
pub async fn context_assembly_actions(
    conn: &Connection,
    inference_action_id: &str,
) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT caa.action_id \
             FROM context_assembly ca \
             JOIN context_assembly_action caa ON caa.context_assembly_id = ca.id \
             WHERE ca.action_id = ?1 \
             ORDER BY caa.position ASC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(inference_action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(out)
}

/// Ordinal of a `decision`'s `reference` edge to the **root of its own turn's
/// trace chain** — which turn declined (see [`crate::decline`]).
///
/// A decision's ordinal 0 is its structural `reply` edge to the post it
/// declines, which is deliberately *not* the trace chain: a decision is about
/// the post, not about the rounds. That leaves the rounds and the decision of
/// one turn with no durable link between them, which matters as soon as a
/// participant declines the same post twice — so the link is written as a real
/// relation, the same way a branch summary carries its keys
/// ([`BRANCH_SUMMARY_ROOT_ORDINAL`]) rather than packing them into a string.
pub const DECLINE_TRACE_ORDINAL: i64 = 1;

/// One trace action of a space — a `tool_call`, `tool_result` or `decision`
/// row with everything the space UI's audit disclosure needs.
///
/// The render views collapse these types out by design; this is the parallel
/// read that puts them back, keyed off the posts already on screen.
#[derive(Debug, Clone)]
pub struct TraceActionRow {
    pub id: String,
    /// `tool_call` | `tool_result` | `decision`.
    pub action_type: ActionType,
    pub created_at: i64,
    pub participant_id: String,
    /// The acting participant's **effective** label in this space.
    pub participant_label: String,
    /// The structural `reply` antecedent: the previous round for a chained
    /// trace, the post the turn answered for a chain's first round and for
    /// every `decision`.
    pub reply_to: Option<String>,
    /// `reply_to`'s item resolved to its **current generation** — where the
    /// answered post now lives in the rendered tree.
    pub reply_to_current: Option<String>,
    /// The **earliest** inference whose context assembly recorded this action:
    /// the turn that produced it. A later turn of the same participant replays
    /// its own rounds and so records them again, which is why the
    /// earliest wins.
    ///
    /// `None` is the gap case the disclosure exists to make visible — a turn
    /// that produced no post at all (a decline, a round-cap exit, a failure)
    /// leaves its trace with no answer to attribute it to.
    pub produced_by: Option<String>,
    /// The raw exchange this round is recorded under — the Record deep link.
    pub request_id: Option<String>,
    /// A `decision`'s `reference` edge to the **root of its own turn's trace
    /// chain** ([`DECLINE_TRACE_ORDINAL`]) — the durable link that says which
    /// turn declined.
    ///
    /// A decision hangs off the *post* it declines, not off the chain,
    /// so nothing structural would otherwise tie it to the rounds it ran
    /// — and a participant may decline the same post more than once. `None`
    /// on every non-`decision` row (a round's own chain root is reachable by
    /// walking its `reply_to` edges).
    pub turn_root: Option<String>,
    pub blocks: Vec<RawBlockRow>,
}

/// Every trace action in a space, oldest first, with its content blocks.
///
/// One read backs the whole disclosure: attribution (`produced_by`), the gap
/// anchor (`reply_to` / `reply_to_current`), turn identity for a decision
/// (`turn_root`), the payload (`blocks`) and the Record link (`request_id`).
/// Ordering is the actions' own, so a turn's rounds come back in the order
/// they ran.
pub async fn space_trace_rows(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<TraceActionRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT a.id, a.action_type, a.created_at, a.participant_id, \
                    {POST_AUTHOR_LABEL_SQL}, \
                    (SELECT aa.antecedent_action_id FROM action_antecedent aa \
                      WHERE aa.action_id = a.id AND aa.relation = 'reply'), \
                    (SELECT ic.current_action_id \
                       FROM action pa \
                       JOIN item_current ic \
                         ON ic.item_id = pa.item_id AND ic.space_id = pa.space_id \
                      WHERE pa.id = (SELECT aa2.antecedent_action_id FROM action_antecedent aa2 \
                                      WHERE aa2.action_id = a.id AND aa2.relation = 'reply')), \
                    (SELECT ca.action_id FROM context_assembly ca \
                       JOIN context_assembly_action caa ON caa.context_assembly_id = ca.id \
                       JOIN action inf ON inf.id = ca.action_id \
                      WHERE caa.action_id = a.id AND inf.action_type = 'inference' \
                      ORDER BY inf.created_at ASC, inf.id ASC LIMIT 1), \
                    (SELECT r.id FROM request r WHERE r.action_id = a.id \
                      ORDER BY r.created_at ASC LIMIT 1), \
                    (SELECT aa3.antecedent_action_id FROM action_antecedent aa3 \
                      WHERE aa3.action_id = a.id AND aa3.relation = 'reference' \
                        AND aa3.ordinal = ?2) \
             FROM action a \
             JOIN participant p ON p.id = a.participant_id \
             LEFT JOIN space_participant sp \
               ON sp.space_id = a.space_id AND sp.participant_id = a.participant_id \
             WHERE a.space_id = ?1 \
               AND a.action_type IN ('tool_call', 'tool_result', 'decision') \
             ORDER BY a.created_at ASC, a.id ASC",
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([
            Value::Text(space_id.to_string()),
            Value::Integer(DECLINE_TRACE_ORDINAL),
        ])
        .await
        .map_err(AppError::db)?;
    let mut out: Vec<TraceActionRow> = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(TraceActionRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            action_type: ActionType::column(&row, 1)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            participant_id: row.get::<String>(3).map_err(AppError::db)?,
            participant_label: row
                .get::<Option<String>>(4)
                .map_err(AppError::db)?
                .unwrap_or_default(),
            reply_to: row.get::<Option<String>>(5).map_err(AppError::db)?,
            reply_to_current: row.get::<Option<String>>(6).map_err(AppError::db)?,
            produced_by: row.get::<Option<String>>(7).map_err(AppError::db)?,
            request_id: row.get::<Option<String>>(8).map_err(AppError::db)?,
            turn_root: row.get::<Option<String>>(9).map_err(AppError::db)?,
            blocks: Vec::new(),
        });
    }
    for action in out.iter_mut() {
        action.blocks = raw_blocks(conn, &action.id).await?;
    }
    Ok(out)
}

/// One replayable content block of a **trace** action recorded in some
/// inference's context assembly — the rows a later turn of the same
/// participant replays as its own first-person memory.
#[derive(Debug, PartialEq, Eq)]
pub struct TraceBlockRow {
    /// The `tool_call` / `tool_result` action the block belongs to.
    pub action_id: String,
    /// `tool_call` | `tool_result`.
    pub action_type: ActionType,
    /// `text` (a `tool_call`'s narration) | `tool_use` | `tool_result`. Its
    /// token lengths are left out where its round also reasoned
    /// ([`crate::turn_items::sent_back`]).
    pub block: ItemBlock,
}

/// [`ITEM_BLOCK_COLUMNS`] for a [`TraceBlockRow`], of an action `a`.
const TRACE_BLOCK_COLUMNS: &str = "cb.block_type, cb.text_content, cb.data, cb.tool_name, \
    cb.tool_call_id, cb.phase, cb.tool_namespace, \
    CASE WHEN cb.token_lengths IS NULL OR EXISTS ( \
        SELECT 1 FROM content_block r \
        WHERE r.action_id = a.id AND r.block_type = 'thinking' \
    ) THEN NULL ELSE cb.token_lengths END";

/// The tool rounds an inference's turn actually ran, in the order they were
/// fed upstream: the `tool_use` / `tool_result` blocks of the `tool_call` and
/// `tool_result` actions recorded in that inference's **context assembly**.
///
/// The assembly is what attributes a trace to its turn. The trace chain hangs
/// off the *post* the turn answered (never off the inference — a capped or
/// declined turn writes no inference), so nothing structural links a chain to
/// the answer it produced; the writing turn, however, recorded exactly its own
/// rounds as fed context. Reading it back is therefore branch-correct,
/// regeneration-correct and abandoned-chain-correct by construction: you see
/// the traces of the turns whose posts you can see.
///
/// Return the calls, results and public narration attached to tool calls.
/// Exclude private reasoning from the rows available for replay.
pub async fn assembly_trace_blocks(
    conn: &Connection,
    inference_action_id: &str,
) -> Result<Vec<TraceBlockRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT a.id, a.action_type, {TRACE_BLOCK_COLUMNS} \
             FROM context_assembly ca \
             JOIN context_assembly_action caa ON caa.context_assembly_id = ca.id \
             JOIN action a ON a.id = caa.action_id \
             JOIN content_block cb ON cb.action_id = a.id \
             WHERE ca.action_id = ?1 \
               AND a.action_type IN ('tool_call', 'tool_result') \
               AND (cb.block_type IN ('tool_use', 'tool_result') \
                    OR (a.action_type = 'tool_call' AND cb.block_type = 'text')) \
             ORDER BY caa.position ASC, cb.ordinal ASC"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(inference_action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(TraceBlockRow {
            action_id: row.get::<String>(0).map_err(AppError::db)?,
            action_type: ActionType::column(&row, 1)?,
            block: item_block(&row, 2)?,
        });
    }
    Ok(out)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct TraceLoadStats {
    phase1_queries: usize,
    phase2_queries: usize,
    unique_trace_actions_fetched: usize,
    block_rows_fetched: usize,
}

/// Fetch replayable content blocks once per
/// unique trace action id in `trace_action_ids`, chunked at
/// `SQL_IN_CHUNK_SIZE` and ordered by `cb.ordinal ASC` within each action.
async fn trace_blocks_for_actions_chunked(
    conn: &Connection,
    trace_action_ids: &[&str],
    chunk_size: usize,
) -> Result<
    (
        std::collections::HashMap<String, Vec<TraceBlockRow>>,
        usize,
        usize,
    ),
    AppError,
> {
    let mut seen: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(trace_action_ids.len());
    let unique: Vec<&str> = trace_action_ids
        .iter()
        .copied()
        .filter(|id| seen.insert(*id))
        .collect();
    if unique.is_empty() {
        return Ok((std::collections::HashMap::new(), 0, 0));
    }

    let chunk_size = chunk_size.max(1);
    let mut out: std::collections::HashMap<String, Vec<TraceBlockRow>> =
        std::collections::HashMap::with_capacity(unique.len());
    let mut queries = 0usize;
    let mut rows_fetched = 0usize;

    for chunk in unique.chunks(chunk_size) {
        let placeholders = sql_placeholders(chunk.len());
        let mut stmt = conn
            .prepare(&format!(
                "SELECT a.id, a.action_type, {TRACE_BLOCK_COLUMNS} \
                 FROM action a \
                 JOIN content_block cb ON cb.action_id = a.id \
                 WHERE a.id IN ({placeholders}) \
                   AND a.action_type IN ('tool_call', 'tool_result') \
                   AND (cb.block_type IN ('tool_use', 'tool_result') \
                        OR (a.action_type = 'tool_call' AND cb.block_type = 'text')) \
                 ORDER BY a.id ASC, cb.ordinal ASC",
            ))
            .await
            .map_err(AppError::db)?;
        let params: Vec<Value> = chunk
            .iter()
            .map(|id| Value::Text((*id).to_string()))
            .collect();
        let mut rows = stmt.query(params).await.map_err(AppError::db)?;
        queries += 1;
        while let Some(row) = rows.next().await.map_err(AppError::db)? {
            let action_id = row.get::<String>(0).map_err(AppError::db)?;
            rows_fetched += 1;
            out.entry(action_id.clone())
                .or_default()
                .push(TraceBlockRow {
                    action_id,
                    action_type: ActionType::column(&row, 1)?,
                    block: item_block(&row, 2)?,
                });
        }
    }
    Ok((out, queries, rows_fetched))
}

/// Two-phase batched counterpart of calling [`assembly_trace_blocks`] across a
/// responder's spine inferences in chronological (`inference_action_ids`) order:
///
/// 1. Reads only `(ca.action_id, caa.position, a.id)` for `tool_call` /
///    `tool_result` actions in each inference's context assembly (chunked, with
///    no `content_block` join) and assigns each trace action to the **earliest**
///    inference in `inference_action_ids` that names it, preserving
///    `caa.position ASC` within that inference.
/// 2. Fetches the replayable `content_block` payload **once**
///    per unique trace action id, avoiding the O(K^2) re-fetching of bulky
///    already-replayed tool results across long tool-using threads.
pub async fn assembly_trace_blocks_for_inferences(
    conn: &Connection,
    inference_action_ids: &[&str],
) -> Result<std::collections::HashMap<String, Vec<TraceBlockRow>>, AppError> {
    let (out, _stats) =
        assembly_trace_blocks_for_inferences_chunked(conn, inference_action_ids, SQL_IN_CHUNK_SIZE)
            .await?;
    Ok(out)
}

async fn assembly_trace_blocks_for_inferences_chunked(
    conn: &Connection,
    inference_action_ids: &[&str],
    chunk_size: usize,
) -> Result<
    (
        std::collections::HashMap<String, Vec<TraceBlockRow>>,
        TraceLoadStats,
    ),
    AppError,
> {
    let mut seen_infs: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(inference_action_ids.len());
    let ordered_infs: Vec<&str> = inference_action_ids
        .iter()
        .copied()
        .filter(|id| seen_infs.insert(*id))
        .collect();
    if ordered_infs.is_empty() {
        return Ok((std::collections::HashMap::new(), TraceLoadStats::default()));
    }

    let chunk_size = chunk_size.max(1);
    let mut seen_traces: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut owner_traces: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    let mut unique_trace_ids: Vec<String> = Vec::new();
    let mut phase1_queries = 0usize;

    // Phase 1: discover trace action ids per inference without touching
    // `content_block`, deduplicating in exact spine (`ordered_infs`) order.
    for chunk in ordered_infs.chunks(chunk_size) {
        let placeholders = sql_placeholders(chunk.len());
        let mut stmt = conn
            .prepare(&format!(
                "SELECT ca.action_id, caa.position, a.id \
                 FROM context_assembly ca \
                 JOIN context_assembly_action caa ON caa.context_assembly_id = ca.id \
                 JOIN action a ON a.id = caa.action_id \
                 WHERE ca.action_id IN ({placeholders}) \
                   AND a.action_type IN ('tool_call', 'tool_result')",
            ))
            .await
            .map_err(AppError::db)?;
        let params: Vec<Value> = chunk
            .iter()
            .map(|id| Value::Text((*id).to_string()))
            .collect();
        let mut rows = stmt.query(params).await.map_err(AppError::db)?;
        phase1_queries += 1;

        let mut chunk_rows: std::collections::HashMap<String, Vec<(i64, String)>> =
            std::collections::HashMap::new();
        while let Some(row) = rows.next().await.map_err(AppError::db)? {
            let trace_id = row.get::<String>(2).map_err(AppError::db)?;
            if seen_traces.contains(&trace_id) {
                continue;
            }
            let inf_id = row.get::<String>(0).map_err(AppError::db)?;
            let position = row.get::<i64>(1).map_err(AppError::db)?;
            chunk_rows
                .entry(inf_id)
                .or_default()
                .push((position, trace_id));
        }

        // Walk the chunk in exact spine order (never relying on lexicographic
        // `action_id` order) so the earliest inference on the spine claims each
        // trace action in its recorded `position` order.
        for &inf_id in chunk {
            if let Some(mut entries) = chunk_rows.remove(inf_id) {
                entries.sort_unstable_by_key(|(pos, _)| *pos);
                let mut owned = Vec::new();
                for (_pos, trace_id) in entries {
                    if seen_traces.insert(trace_id.clone()) {
                        unique_trace_ids.push(trace_id.clone());
                        owned.push(trace_id);
                    }
                }
                if !owned.is_empty() {
                    owner_traces.insert(inf_id.to_string(), owned);
                }
            }
        }
    }

    if unique_trace_ids.is_empty() {
        return Ok((
            std::collections::HashMap::new(),
            TraceLoadStats {
                phase1_queries,
                ..TraceLoadStats::default()
            },
        ));
    }

    // Phase 2: fetch each unique trace action's content blocks once.
    let unique_refs: Vec<&str> = unique_trace_ids.iter().map(String::as_str).collect();
    let (mut blocks_by_action, phase2_queries, block_rows_fetched) =
        trace_blocks_for_actions_chunked(conn, &unique_refs, chunk_size).await?;

    let mut out: std::collections::HashMap<String, Vec<TraceBlockRow>> =
        std::collections::HashMap::with_capacity(owner_traces.len());
    for (inf_id, trace_ids) in owner_traces {
        let mut blocks = Vec::new();
        for trace_id in trace_ids {
            if let Some(action_blocks) = blocks_by_action.remove(&trace_id) {
                blocks.extend(action_blocks);
            }
        }
        if !blocks.is_empty() {
            out.insert(inf_id, blocks);
        }
    }
    Ok((
        out,
        TraceLoadStats {
            phase1_queries,
            phase2_queries,
            unique_trace_actions_fetched: unique_trace_ids.len(),
            block_rows_fetched,
        },
    ))
}

/// Whether a space holds any tool-round trace at all. The one cheap read that
/// keeps a traceless space — the overwhelming majority — from paying a
/// per-spine-inference lookup on every turn.
pub async fn space_has_trace_actions(conn: &Connection, space_id: &str) -> Result<bool, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT 1 FROM action \
             WHERE space_id = ?1 AND action_type IN ('tool_call', 'tool_result') \
             LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    Ok(rows.next().await.map_err(AppError::db)?.is_some())
}

/// Author (`participant_id`) of every current-generation **post** in a space,
/// keyed by action id. The thread map's per-participant annotation needs it
/// and `PostNode` carries only the display label, so it rides alongside the
/// tree materials rather than widening a public DTO.
pub async fn post_authors(
    conn: &Connection,
    space_id: &str,
) -> Result<std::collections::HashMap<String, String>, AppError> {
    let sql = format!(
        "SELECT a.id, a.participant_id \
         FROM action a \
         JOIN item_current ic ON ic.current_action_id = a.id \
         WHERE a.space_id = ?1 AND a.action_type IN ({POST_TYPES_SQL})"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut out = std::collections::HashMap::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.insert(
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Layer 2 — Semantic: Space query operations
// ---------------------------------------------------------------------------

/// A space's own row, as the one statement that reads it answers.
///
/// **Existence, availability and the cascade budget arrive together on
/// purpose.** Every caller that asks "is this space there" is about to do
/// something in it, and whether it is *archived* decides that just as
/// completely as whether it exists — so the two are one read rather than a
/// check a later statement could be interleaved with (see
/// [`get_space`] and the two gates in `crate::Inner::prepare_turn` and
/// `crate::Inner::mechanical_plan`).
pub struct SpaceRow {
    pub id: String,
    pub title: Option<String>,
    pub created_at: i64,
    /// The space's runaway guard, read here so a planner needs one statement
    /// for its whole verdict. [`space_cascade_limit`] remains for the two
    /// callers that want the column alone.
    pub cascade_limit: i64,
    /// When the space was archived, if it has been. **Archived means it takes
    /// no new turns**: not a soft delete, not a departure — every membership
    /// and every read goes on working exactly as before.
    pub archived_at: Option<i64>,
    /// The may-decline router's model (`None` = the router is off), read here
    /// so refinement can decide "is this room still open, and does it route"
    /// in one statement rather than two. [`space_router_model`] remains for the
    /// callers that want the column alone.
    pub router_model: Option<String>,
}

/// One row of the space listing, with the cheap activity signals the UI
/// needs to render a meaningful entry. `last_activity_at` is the max
/// `action.created_at` over **current generations** in the space (falling back
/// to the space's own `created_at` for empty spaces); `message_count` counts
/// terminal (`complete`/`cancelled`) **current-generation** actions — editing
/// an item appends a generation but does not inflate the count.
pub struct SpaceListRow {
    pub id: String,
    pub title: Option<String>,
    pub created_at: i64,
    pub archived_at: Option<i64>,
    pub last_activity_at: i64,
    pub message_count: i64,
    /// The conversation this one was delegated from, when it was — `None` for
    /// an ordinary conversation.
    pub parent: Option<ParentSpace>,
}

/// The conversation a delegated room was opened from: enough to name it and to
/// open it, and nothing else.
///
/// **One value, not two nullable columns.** "Which conversation" and "what it
/// is called" travel together or not at all — a title with no id names
/// somewhere a reader cannot go, and an id with no title is a link with no
/// words — so the pair is the unit and its absence is the ordinary case. The
/// title stays optional inside it because a conversation genuinely need not
/// have one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParentSpace {
    pub space_id: String,
    pub title: Option<String>,
}

/// A listing's columns, of a space `s` grouped over its posts `a`.
const SPACE_LIST_COLUMNS: &str = "s.id, s.title, s.created_at, s.archived_at, \
     COALESCE(MAX(a.created_at), s.created_at) AS last_activity_at, \
     COUNT(a.id) AS message_count";

/// The listing row [`SPACE_LIST_COLUMNS`] select, under `parent`.
fn space_list_row(row: &turso::Row, parent: Option<ParentSpace>) -> Result<SpaceListRow, AppError> {
    Ok(SpaceListRow {
        id: row.get::<String>(0).map_err(AppError::db)?,
        title: row.get::<Option<String>>(1).map_err(AppError::db)?,
        created_at: row.get::<i64>(2).map_err(AppError::db)?,
        archived_at: row.get::<Option<i64>>(3).map_err(AppError::db)?,
        last_activity_at: row.get::<i64>(4).map_err(AppError::db)?,
        message_count: row.get::<i64>(5).map_err(AppError::db)?,
        parent,
    })
}

pub async fn list_spaces(
    conn: &Connection,
    include_archived: bool,
) -> Result<Vec<SpaceListRow>, AppError> {
    // Notebook spaces are excluded unconditionally: this is the Library
    // listing, and an agent's notebook is reached from that agent's
    // management surface, not from the list of the human's conversations.
    // `include_archived` is about archival, an orthogonal axis — so it does
    // not surface notebooks either.
    let filter = if include_archived {
        "WHERE s.notebook_owner_participant_id IS NULL "
    } else {
        "WHERE s.notebook_owner_participant_id IS NULL AND s.archived_at IS NULL "
    };
    // The parent join is a self-join on the navigational `parent_space_id`, and
    // it answers in the **same read** as the listing rather than in a per-row
    // lookup behind it: a listing is virtualized, so a second read per row
    // would put a query inside a scroll. A delegated room's parent always
    // exists (the FK says so) and is deliberately **not** filtered on archival
    // or on being a notebook — a room can be opened from either, and naming
    // where a row came from is not a door into it.
    let sql = format!(
        "SELECT {SPACE_LIST_COLUMNS}, s.parent_space_id, p.title \
         FROM space s \
         LEFT JOIN space p ON p.id = s.parent_space_id \
         LEFT JOIN action a ON a.space_id = s.id \
              AND a.action_type IN ({POST_TYPES_SQL}) \
              AND a.status IN ({FINISHED_STATUSES_SQL}) \
              AND NOT EXISTS ( \
                  SELECT 1 FROM action sup WHERE sup.supersedes_action_id = a.id \
              ) \
         {filter}\
         GROUP BY s.id, s.title, s.created_at, s.archived_at, s.parent_space_id, p.title \
         ORDER BY last_activity_at DESC"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        let parent = row
            .get::<Option<String>>(6)
            .map_err(AppError::db)?
            .map(|space_id| ParentSpace {
                space_id,
                title: row.get::<Option<String>>(7).ok().flatten(),
            });
        results.push(space_list_row(&row, parent)?);
    }
    Ok(results)
}

/// First text content block of the first user_input *item* in a space, at its
/// **current generation** — the raw source for the listing snippet shown for
/// untitled spaces. Ordered by `item_id` (UUIDv7, ~item-creation order) so an
/// edit to the first post updates the snippet rather than leaving the original.
pub async fn first_user_text(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT cb.text_content \
             FROM action a \
             JOIN content_block cb ON cb.action_id = a.id \
             WHERE a.space_id = ?1 AND a.action_type = 'user_input' \
               AND cb.block_type = 'text' \
               AND NOT EXISTS ( \
                   SELECT 1 FROM action sup WHERE sup.supersedes_action_id = a.id \
               ) \
             ORDER BY a.item_id ASC, cb.ordinal ASC \
             LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(row.get::<Option<String>>(0).map_err(AppError::db)?),
    }
}

/// Whether a space is archived. Answers `false` for a space that does not
/// exist — the question is "is this one hidden", not "does this one exist".
pub async fn space_is_archived(conn: &Connection, space_id: &str) -> Result<bool, AppError> {
    let mut stmt = conn
        .prepare("SELECT archived_at IS NOT NULL FROM space WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(false),
        Some(row) => Ok(row.get::<i64>(0).map_err(AppError::db)? != 0),
    }
}

pub async fn get_space(conn: &Connection, space_id: &str) -> Result<Option<SpaceRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, title, created_at, cascade_limit, archived_at, router_model \
             FROM space WHERE id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(SpaceRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            title: row.get::<Option<String>>(1).map_err(AppError::db)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            cascade_limit: row.get::<i64>(3).map_err(AppError::db)?,
            archived_at: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            router_model: row.get::<Option<String>>(5).map_err(AppError::db)?,
        })),
    }
}

pub struct SpaceActionRow {
    pub action_id: String,
    /// The action's **item** identity — stable across edits/regenerations.
    /// This is what the upstream message header's handle is derived from
    /// (`crate::post_handle`), so a post keeps its handle when edited.
    pub item_id: String,
    pub action_type: ActionType,
    pub participant_id: String,
    pub participant_kind: ParticipantKind,
    /// The author's **effective** label in this space: a referenced global's
    /// per-membership `override_label` when set, else the participant's own.
    /// Rendered into the upstream message header next to the handle.
    pub participant_label: String,
    pub status: ActionStatus,
    pub text_content: Option<String>,
    pub block_ordinal: Option<i64>,
    /// Creation time of **this generation** (the item's current tip), epoch ms.
    /// Rendered into the upstream message header's stamp field — see
    /// `crate::post_stamp` for why the tip's time rather than the item's.
    pub created_at: i64,
}

const SPACE_ACTION_COLUMNS: &str = "a.id, a.item_id, a.action_type, a.participant_id, p.kind, \
     a.status, cb.text_content, cb.ordinal, a.created_at";

/// The action [`SPACE_ACTION_COLUMNS`] then [`POST_AUTHOR_LABEL_SQL`] select.
fn space_action_row(row: &turso::Row) -> Result<SpaceActionRow, AppError> {
    Ok(SpaceActionRow {
        action_id: row.get::<String>(0).map_err(AppError::db)?,
        item_id: row.get::<String>(1).map_err(AppError::db)?,
        action_type: ActionType::column(row, 2)?,
        participant_id: row.get::<String>(3).map_err(AppError::db)?,
        participant_kind: ParticipantKind::column(row, 4)?,
        participant_label: row.get::<String>(9).map_err(AppError::db)?,
        status: ActionStatus::column(row, 5)?,
        text_content: row.get::<Option<String>>(6).map_err(AppError::db)?,
        block_ordinal: row.get::<Option<i64>>(7).map_err(AppError::db)?,
        created_at: row.get::<i64>(8).map_err(AppError::db)?,
    })
}

/// Returns every current-generation action in a space with its text content
/// blocks — the flat **whole-space** view backing `get_space_messages`. Turns
/// no longer send this upstream (`get_upstream_context` assembles the
/// branch-scoped thread instead). Filters to terminal statuses and to the
/// *current* generation of each item (via item_current), so superseded
/// generations never enter the context the model sees.
///
/// **Only `text` blocks are joined.** An inference's persisted `thinking`
/// block is the model's own reasoning; it is a render-side disclosure, never
/// part of a conversation's readable text (and never something a later turn
/// sends). The filter rides the `LEFT JOIN`'s `ON` clause so an action with no
/// text block still yields its row.
pub async fn get_space_actions_for_context(
    conn: &Connection,
    space_id: &str,
) -> Result<Vec<SpaceActionRow>, AppError> {
    // Ordered by the item's origin (first generation), not the tip's own
    // created_at — an edited early post must occupy its original position in
    // the model's context, not jump to the end (same rule as the render
    // order in `get_space_tree_data`).
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {SPACE_ACTION_COLUMNS}, {POST_AUTHOR_LABEL_SQL} \
             FROM action a \
             JOIN item_current ic \
               ON ic.current_action_id = a.id \
             JOIN participant p ON p.id = a.participant_id \
             LEFT JOIN space_participant sp \
               ON sp.space_id = a.space_id AND sp.participant_id = a.participant_id \
             JOIN action origin ON origin.supersedes_action_id IS NULL \
               AND origin.space_id = a.space_id AND origin.item_id = a.item_id \
             LEFT JOIN content_block cb \
               ON cb.action_id = a.id AND cb.block_type = 'text' \
             WHERE a.space_id = ?1 \
               AND a.status IN ({FINISHED_STATUSES_SQL}) \
             ORDER BY origin.created_at ASC, origin.id ASC, cb.ordinal ASC",
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(space_action_row(&row)?);
    }
    Ok(results)
}

/// The **upstream** context of an action: its reply ancestry, root-first, each
/// hop resolved to the antecedent **item's current tip** — an edited ancestor
/// contributes its most recent version. Everything downstream of the action
/// (replies to it, later turns) and every sibling branch is excluded. This is
/// the thread a turn sends upstream: a regeneration (`ResponseMode::Revise`)
/// walks from the generation being replaced *exclusive* (the model must not
/// see its own prior output); a fresh reply (`ResponseMode::Reply`) walks from
/// the post being answered *inclusive* — on a linear thread that is the whole
/// conversation, and on a branched space it is exactly the target's branch.
///
/// Like `get_space_actions_for_context`, only `text` blocks are joined: a
/// persisted `thinking` block is a render-side disclosure of one agent's own
/// reasoning and no later turn sends it.
pub async fn get_upstream_context(
    conn: &Connection,
    target_action_id: &str,
    include_target: bool,
) -> Result<Vec<SpaceActionRow>, AppError> {
    // Walk the reply chain upward (short, local — one query per hop). Each
    // tip carries its own reply edge (edits/regenerations replicate it).
    // Item-tip re-rooting can create logical cycles in *resolved* space even
    // though raw edges only point backward, so guard on revisit.
    let mut chain: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    seen.insert(target_action_id.to_string());
    let mut cursor = target_action_id.to_string();
    if include_target {
        // The target itself reads at its item's current tip too (a reply to a
        // since-edited post answers the latest text).
        let tip = item_tip_of_action(conn, target_action_id)
            .await?
            .unwrap_or_else(|| target_action_id.to_string());
        seen.insert(tip.clone());
        chain.push(tip.clone());
        cursor = tip;
    }
    while let Some(parent_tip) = reply_antecedent_tip(conn, &cursor).await? {
        if !seen.insert(parent_tip.clone()) {
            break;
        }
        chain.push(parent_tip.clone());
        cursor = parent_tip;
    }
    chain.reverse(); // root first — the order the model reads the thread

    let mut results = Vec::new();
    for id in &chain {
        let mut stmt = conn
            .prepare(&format!(
                "SELECT {SPACE_ACTION_COLUMNS}, {POST_AUTHOR_LABEL_SQL} \
                 FROM action a \
                 JOIN participant p ON p.id = a.participant_id \
                 LEFT JOIN space_participant sp \
                   ON sp.space_id = a.space_id AND sp.participant_id = a.participant_id \
                 LEFT JOIN content_block cb \
                   ON cb.action_id = a.id AND cb.block_type = 'text' \
                 WHERE a.id = ?1 \
                   AND a.status IN ({FINISHED_STATUSES_SQL}) \
                 ORDER BY cb.ordinal ASC",
            ))
            .await
            .map_err(AppError::db)?;
        let mut rows = stmt
            .query([Value::Text(id.clone())])
            .await
            .map_err(AppError::db)?;
        while let Some(row) = rows.next().await.map_err(AppError::db)? {
            results.push(space_action_row(&row)?);
        }
    }
    Ok(results)
}

/// The current tip of `action_id`'s own item. `None` if the action doesn't
/// exist.
async fn item_tip_of_action(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT ic.current_action_id \
             FROM action a \
             JOIN item_current ic \
               ON ic.space_id = a.space_id AND ic.item_id = a.item_id \
             WHERE a.id = ?1 \
             LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// The current tip of the item that `action_id`'s reply antecedent belongs to
/// — one upward hop of the item-identity thread walk. `None` for a root (no
/// reply edge) or malformed data (no tip resolvable).
async fn reply_antecedent_tip(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT ic.current_action_id \
             FROM action_antecedent aa \
             JOIN action ant ON ant.id = aa.antecedent_action_id \
             JOIN item_current ic \
               ON ic.space_id = ant.space_id AND ic.item_id = ant.item_id \
             WHERE aa.action_id = ?1 AND aa.relation = 'reply' \
             LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

// ---------------------------------------------------------------------------
// Space tree — the materials for the threaded-post render (get_space_tree).
//
// Unlike get_space_actions_for_context (which flattens to OpenAI messages for
// the model), this fetches each item's CURRENT generation (item tip) as a
// renderable post, with its participant identity, derived generation number,
// content blocks, and antecedent edges (structural `reply` parent + any
// `reference` links). The Rust side (lib::build_post_tree) assembles these
// into the flattened render-row list. Only post-bearing action types render;
// trace types (request/tool/retrieval/…) are collapsed out here.
// ---------------------------------------------------------------------------

/// The only block type a reference may quote, and the only one any context
/// query sends upstream. A `thinking` block is a render-side disclosure and a
/// `tool_use` / `tool_result` block is trace plumbing; neither is transcript.
pub const QUOTABLE_BLOCK_TYPE: &str = "text";

/// One renderable post — an item's current-generation action with its
/// participant identity and derived generation number. Content blocks and
/// antecedent edges come back separately (see [`SpaceTreeData`]).
pub struct PostActionRow {
    pub action_id: String,
    pub item_id: String,
    pub participant_kind: ParticipantKind,
    /// The author as **this** space names them
    /// (`COALESCE(space_participant.override_label, participant.label)`) — the
    /// same effective label every other author-rendering read returns, so a
    /// post carries one byline whether it is read through the tree, the
    /// transcript, the navigation tools or the trace rail. Deliberately not
    /// liveness-filtered: who wrote a post goes on being named after
    /// retirement.
    pub participant_label: String,
    pub action_type: ActionType,
    pub model: Option<String>,
    pub credits_consumed: Option<i64>,
    /// The upstream stopped this generation at its completion ceiling — the
    /// durable fact behind the render's "this answer reached its length limit"
    /// mark, which is why it is read here and not only carried on the live
    /// turn's result.
    pub truncated: bool,
    /// Derived 0-based generation number of this (tip) action. The item's total
    /// generation count is `generation + 1`.
    pub generation: i64,
    pub created_at: i64,
}

/// One content block of a post, in `ordinal` order within its action.
pub struct PostBlockRow {
    pub id: String,
    pub action_id: String,
    pub ordinal: i64,
    pub block_type: String,
    pub text_content: Option<String>,
    pub tool_name: Option<String>,
    pub tool_call_id: Option<String>,
    pub data: Option<String>,
}

/// One antecedent edge of a post (its `relation` distinguishes the structural
/// `reply` parent from non-structural `reference` links).
pub struct AntecedentEdgeRow {
    pub action_id: String,
    /// The concrete generation this edge points at — causality, immutable.
    pub antecedent_action_id: String,
    /// The current tip of that generation's *item* — the intended logical
    /// target once edits/regenerations have moved the tip. Reply threading
    /// follows this; `None` only for malformed data (no tip resolvable).
    pub antecedent_current_action_id: Option<String>,
    pub ordinal: i64,
    pub relation: String,
    pub content_block_id: Option<String>,
    pub range_start: Option<i64>,
    pub range_end: Option<i64>,
    pub annotation: Option<String>,
    pub delegation_end: Option<DelegationEnd>,
    /// `text_content` of the referenced content block (reference edges with a
    /// `content_block_id` only) — the raw material for snippet resolution.
    pub block_text: Option<String>,
    /// Action type of the antecedent, and block type of the quoted block —
    /// the quotable rule (a post's `text` block and nothing else), applied by
    /// `build_post_tree` when it resolves the snippet. The *edge* still
    /// renders (its existence is public); only the passage is withheld.
    pub antecedent_action_type: ActionType,
    pub block_type: Option<String>,
    /// The quoted post's author, as **its own** space names it
    /// (`COALESCE(space_participant.override_label, participant.label)` joined
    /// on `ant.space_id`). Carried because a reference is the cross-space
    /// mechanism: the reading space cannot name an author it has never met,
    /// and a sibling branch's quote is a model's *only* view of that passage.
    pub antecedent_author_label: String,
    /// The quoted post's author's participant **kind**, from the same join.
    /// The label is not renderable on its own — see
    /// [`crate::PostReference::antecedent_author_kind`].
    pub antecedent_author_kind: ParticipantKind,
}

/// The raw materials for one space's threaded-post render.
pub struct SpaceTreeData {
    pub actions: Vec<PostActionRow>,
    pub blocks: Vec<PostBlockRow>,
    pub edges: Vec<AntecedentEdgeRow>,
}

/// Fetch the current-generation post actions of a space along with their
/// content blocks and antecedent edges. Filters to terminal statuses, current
/// generations (item tips via `is_current`), and post-bearing action types.
pub async fn get_space_tree_data(
    conn: &Connection,
    space_id: &str,
) -> Result<SpaceTreeData, AppError> {
    // Tip post actions, ordered by their **item's origin** (first generation),
    // not the tip's own created_at — an edited post is a *newer action* of the
    // same item and must stay exactly where the item has always been, both
    // here (render order → sibling/root order in the tree) and in the
    // upstream-context view (`get_space_actions_for_context`).
    let action_sql = format!(
        "SELECT ar.action_id, ar.item_id, p.kind, \
                {POST_AUTHOR_LABEL_SQL}, ar.action_type, \
                ar.model, ar.credits_consumed, ar.truncated, ar.generation, \
                ar.created_at \
         FROM action_resolved ar \
         JOIN participant p ON p.id = ar.participant_id \
         LEFT JOIN space_participant sp \
           ON sp.space_id = ar.space_id AND sp.participant_id = ar.participant_id \
         JOIN action origin ON origin.supersedes_action_id IS NULL \
           AND origin.space_id = ar.space_id AND origin.item_id = ar.item_id \
         WHERE ar.space_id = ?1 \
           AND ar.is_current = 1 \
           AND ar.status IN ({FINISHED_STATUSES_SQL}) \
           AND ar.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY origin.created_at ASC, origin.id ASC"
    );
    let mut stmt = conn.prepare(&action_sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut actions = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        actions.push(PostActionRow {
            action_id: row.get::<String>(0).map_err(AppError::db)?,
            item_id: row.get::<String>(1).map_err(AppError::db)?,
            participant_kind: ParticipantKind::column(&row, 2)?,
            participant_label: row.get::<String>(3).map_err(AppError::db)?,
            action_type: ActionType::column(&row, 4)?,
            model: row.get::<Option<String>>(5).map_err(AppError::db)?,
            credits_consumed: row.get::<Option<i64>>(6).map_err(AppError::db)?,
            truncated: row.get::<i64>(7).map_err(AppError::db)? != 0,
            generation: row.get::<i64>(8).map_err(AppError::db)?,
            created_at: row.get::<i64>(9).map_err(AppError::db)?,
        });
    }

    // Content blocks of those tip actions, in (action, ordinal) order.
    let block_sql = format!(
        "SELECT cb.id, cb.action_id, cb.ordinal, cb.block_type, cb.text_content, \
                cb.tool_name, cb.tool_call_id, cb.data \
         FROM content_block cb \
         JOIN action_resolved ar ON ar.action_id = cb.action_id \
         WHERE ar.space_id = ?1 \
           AND ar.is_current = 1 \
           AND ar.status IN ({FINISHED_STATUSES_SQL}) \
           AND ar.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY cb.action_id ASC, cb.ordinal ASC"
    );
    let mut stmt = conn.prepare(&block_sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut blocks = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        blocks.push(PostBlockRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            action_id: row.get::<String>(1).map_err(AppError::db)?,
            ordinal: row.get::<i64>(2).map_err(AppError::db)?,
            block_type: row.get::<String>(3).map_err(AppError::db)?,
            text_content: row.get::<Option<String>>(4).map_err(AppError::db)?,
            tool_name: row.get::<Option<String>>(5).map_err(AppError::db)?,
            tool_call_id: row.get::<Option<String>>(6).map_err(AppError::db)?,
            data: row.get::<Option<String>>(7).map_err(AppError::db)?,
        });
    }

    // Antecedent edges of those tip actions (reply + reference). Each edge
    // also carries the **current tip of the antecedent's item**: the raw
    // antecedent action id records causality (which concrete generation was
    // replied to), but the *intended* logical flow follows item identity — a
    // reply to a since-edited post threads under the edit, not under a
    // dangling superseded generation (`build_post_tree` uses the resolved id
    // for reply threading; references keep the raw causal id).
    let edge_sql = format!(
        "SELECT aa.action_id, aa.antecedent_action_id, aa.ordinal, aa.relation, \
                aa.range_start, aa.range_end, aa.annotation, \
                ic.current_action_id, aa.content_block_id, qcb.text_content, \
                ant.action_type, qcb.block_type, \
                COALESCE(asp.override_label, ap.label), ap.kind, \
                aa.delegation_end \
         FROM action_antecedent aa \
         JOIN action_resolved ar ON ar.action_id = aa.action_id \
         JOIN action ant ON ant.id = aa.antecedent_action_id \
         JOIN participant ap ON ap.id = ant.participant_id \
         LEFT JOIN space_participant asp \
           ON asp.space_id = ant.space_id AND asp.participant_id = ant.participant_id \
         LEFT JOIN item_current ic \
           ON ic.space_id = ant.space_id AND ic.item_id = ant.item_id \
         LEFT JOIN content_block qcb ON qcb.id = aa.content_block_id \
         WHERE ar.space_id = ?1 \
           AND ar.is_current = 1 \
           AND ar.status IN ({FINISHED_STATUSES_SQL}) \
           AND ar.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY aa.action_id ASC, aa.ordinal ASC"
    );
    let mut stmt = conn.prepare(&edge_sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut edges = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        edges.push(AntecedentEdgeRow {
            action_id: row.get::<String>(0).map_err(AppError::db)?,
            antecedent_action_id: row.get::<String>(1).map_err(AppError::db)?,
            ordinal: row.get::<i64>(2).map_err(AppError::db)?,
            relation: row.get::<String>(3).map_err(AppError::db)?,
            range_start: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            range_end: row.get::<Option<i64>>(5).map_err(AppError::db)?,
            annotation: row.get::<Option<String>>(6).map_err(AppError::db)?,
            antecedent_current_action_id: row.get::<Option<String>>(7).map_err(AppError::db)?,
            content_block_id: row.get::<Option<String>>(8).map_err(AppError::db)?,
            block_text: row.get::<Option<String>>(9).map_err(AppError::db)?,
            antecedent_action_type: ActionType::column(&row, 10)?,
            block_type: row.get::<Option<String>>(11).map_err(AppError::db)?,
            antecedent_author_label: row.get::<String>(12).map_err(AppError::db)?,
            antecedent_author_kind: ParticipantKind::column(&row, 13)?,
            delegation_end: delegation_end_of(&row, 14)?,
        });
    }

    Ok(SpaceTreeData {
        actions,
        blocks,
        edges,
    })
}

/// The high-water mark of the `action` table: **no row above this existed when
/// this was read.**
///
/// The boundary a walk divides "already in front of me" from "arrived while I
/// was working" with, and it is `rowid` rather than a clock because a clock
/// cannot answer the question. Every writer here samples `now_ms()` *before*
/// its transaction — `Inner::post` takes it above several awaited validations —
/// so a row's `created_at` can predate a reader that its commit postdates.
/// Anything deciding "did this arrive after me" from that timestamp therefore
/// misses exactly the writes that raced it. `rowid` is assigned by the store at
/// insert, and writers here are serialized (`BEGIN IMMEDIATE`, one writer at a
/// time), so it *is* commit order: a row inserted after this read is above this
/// number, and a row at or below it was already visible.
///
/// Table-wide rather than per space, which is both cheaper (`MAX(rowid)` is a
/// seek to the last row, not a scan of a space's actions) and a stronger claim
/// — a later insert anywhere is above it.
pub async fn action_watermark(conn: &Connection) -> Result<i64, AppError> {
    let mut stmt = conn
        .prepare("SELECT COALESCE(MAX(rowid), 0) FROM action")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(0),
        Some(row) => row.get::<i64>(0).map_err(AppError::db),
    }
}

/// Every **post** in `space_id` written after `since_row` (see
/// [`action_watermark`]), oldest first.
///
/// What a turn driver asks at the end of a walk to find the posts that arrived
/// while it was walking: subtract the ones it served itself and what is left is
/// somebody else's, still unanswered. Ordered by `rowid`, which is the order
/// they were *committed* — the order a reader watching the room saw them
/// appear, and the only order that agrees with the boundary.
///
/// **Current generations only.** An arrival that is edited before this read
/// runs is one post, not two: without the join both generations land on the
/// walk's frontier, and the walk plans and bills a turn against wording its
/// author already replaced — then quotes the retraction into the report
/// beside the edit. The superseding row's own `rowid` is inside any boundary
/// its predecessor's is, so restricting to the tip drops nothing that is
/// still anyone's word. The claim is the refill's, exactly: a post the walk
/// already served and recorded as a **leaf**, then edited, keeps its
/// superseded id among the leaves while the edit arrives here — the report
/// quotes both wordings, which is the honest record of a room whose words
/// changed under the walk, and settlement holds because the current tail is
/// among the quoted ids.
pub async fn posts_in_space_since(
    conn: &Connection,
    space_id: &str,
    since_row: i64,
) -> Result<Vec<String>, AppError> {
    let sql = format!(
        "SELECT a.id FROM action a \
         JOIN item_current ic ON ic.current_action_id = a.id \
         WHERE a.space_id = ?1 AND a.rowid > ?2 \
           AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY a.rowid ASC"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string()), Value::Integer(since_row)])
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(out)
}

pub async fn last_action_in_space(
    conn: &Connection,
    space_id: &str,
) -> Result<Option<String>, AppError> {
    // The tail is the last **post**, not the last row. Trace actions
    // (`tool_call` / `tool_result`) are written into a space by a tool-calling
    // turn and can be the newest rows in it — a turn that ended at the round
    // cap leaves a `tool_result` as the literal last action. Replying to one
    // would give the next post a parent that no rendered view contains,
    // orphaning it into a second thread root. Restricting to post types keeps
    // "the space's tail" meaning what every reader means by it.
    //
    // **Last means last-committed** ([`action_watermark`]): every writer samples
    // `now_ms()` above its own transaction, so a post stamped early and
    // committed late is not the newest by `created_at` and *is* the room's last
    // word — and picking the other one tells the delegation driver its last
    // word has already been reported, which retires a room holding a post
    // nobody answered. `rowid` also totally orders two posts written in the
    // same millisecond, which `created_at` never did.
    //
    // **And last means the last word the transcript shows** (`item_current`,
    // like every read the delegation lifecycle stands on): a failed
    // regeneration an earlier release wrote is a current hidden tip, and without
    // the join the *superseded* generation — still the highest matching
    // `rowid` — would come back as the tail, so the driver would walk from,
    // reply beneath, and quote into its report a wording the room no longer
    // shows. With the join, that item contributes nothing and the tail falls
    // back to the newest visible post, which is what a reader would call the
    // room's last word.
    let sql = format!(
        "SELECT a.id FROM action a \
         JOIN item_current ic ON ic.current_action_id = a.id \
         WHERE a.space_id = ?1 AND a.status IN ({FINISHED_STATUSES_SQL}) \
           AND a.action_type IN ({POST_TYPES_SQL}) \
         ORDER BY a.rowid DESC LIMIT 1"
    );
    let mut stmt = conn.prepare(&sql).await.map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// Returns `(item_id, space_id)` for an action, or `None` if it doesn't exist.
/// Used by the generation paths (edit/regenerate) to locate the item an action
/// belongs to.
pub async fn action_item_and_space(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<(String, String)>, AppError> {
    let mut stmt = conn
        .prepare("SELECT item_id, space_id FROM action WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
        ))),
    }
}

/// Returns the current tip (the action no other action supersedes) of an item.
pub async fn current_tip_of_item(
    conn: &Connection,
    space_id: &str,
    item_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT current_action_id FROM item_current \
             WHERE space_id = ?1 AND item_id = ?2",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([
            Value::Text(space_id.to_string()),
            Value::Text(item_id.to_string()),
        ])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// Returns the `reply`-relation antecedent of an action (its structural thread
/// parent), if any. A new generation replicates this so it keeps the item's
/// place in the thread.
pub async fn reply_antecedent(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT antecedent_action_id FROM action_antecedent \
             WHERE action_id = ?1 AND relation = 'reply' LIMIT 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
    }
}

/// An action's `action_type`. Used by notification planning to refuse to
/// cascade off a non-post action (a `decision` / `tool_call` / `tool_result`
/// is not something anyone replies to).
pub async fn action_type(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<ActionType>, AppError> {
    let mut stmt = conn
        .prepare("SELECT action_type FROM action WHERE id = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(ActionType::column(&row, 0)?)),
    }
}

/// The acting participant of an action: `(participant_id, participant_scope,
/// kind)`. `None` if the action doesn't exist. Used by `plan_notifications`
/// to identify a post's author (to exclude it from the notify set and to
/// resolve the `human`-policy predicate).
pub async fn action_author(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<(String, String, ParticipantKind)>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT a.participant_id, a.participant_scope, p.kind \
             FROM action a JOIN participant p ON p.id = a.participant_id \
             WHERE a.id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some((
            row.get::<String>(0).map_err(AppError::db)?,
            row.get::<String>(1).map_err(AppError::db)?,
            ParticipantKind::column(&row, 2)?,
        ))),
    }
}

/// The participant kind of an action, or `None` if the
/// action doesn't exist.
async fn action_kind(
    conn: &Connection,
    action_id: &str,
) -> Result<Option<ParticipantKind>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT p.kind FROM action a \
             JOIN participant p ON p.id = a.participant_id WHERE a.id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(action_id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(ParticipantKind::column(&row, 0)?)),
    }
}

/// The **cascade depth** of a post: the number of consecutive agent-authored
/// posts in its reply ancestry, counting from the post itself back to (but not
/// including) the most recent human-authored post. A human-authored post has
/// depth 0.
///
/// This is the data-derived cascade guard — no schema state. Each hop resolves
/// to the antecedent item's **current tip** (matching `get_upstream_context`),
/// and the walk is **branch-scoped** (only the target's own reply ancestry, so
/// sibling branches carry independent depths). Authorship is stable across an
/// item's generations (a `user_input` item is always human; an `inference` or
/// `brief` item is always its agent), so an edit or regeneration never changes
/// the count. Note what that means in a sub-space, and is meant to: its brief
/// is agent-authored, so the room opens at depth 1 and the cascade it
/// inherited from its parent bounds the whole delegation from there.
/// Cycle-guarded like `get_upstream_context` (item-tip re-rooting can create
/// logical cycles even though raw edges only point backward).
pub async fn agent_cascade_depth(conn: &Connection, action_id: &str) -> Result<i64, AppError> {
    let mut depth: i64 = 0;
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Start at the post's own item tip (a reply to a since-edited post answers
    // the latest generation; authorship is unchanged either way).
    let mut cursor = item_tip_of_action(conn, action_id)
        .await?
        .unwrap_or_else(|| action_id.to_string());
    loop {
        if !seen.insert(cursor.clone()) {
            break;
        }
        match action_kind(conn, &cursor).await? {
            Some(ParticipantKind::Agent) => depth += 1,
            // A human (or non-agent) post — or a vanished action — ends the run.
            _ => break,
        }
        match reply_antecedent_tip(conn, &cursor).await? {
            Some(parent) => cursor = parent,
            None => break,
        }
    }
    Ok(depth)
}

/// Returns all action IDs in a space with terminal status, ordered by created_at.
pub async fn space_action_ids(conn: &Connection, space_id: &str) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT id FROM action \
             WHERE space_id = ?1 AND status IN ({FINISHED_STATUSES_SQL}) \
             ORDER BY created_at ASC"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(space_id.to_string())])
        .await
        .map_err(AppError::db)?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        ids.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(ids)
}

/// Archive a space **and every live delegation beneath it**, in one
/// transaction, answering with every space id that was archived (the named one
/// first).
///
/// **A delegation exists to serve the conversation it was opened from**, so
/// closing that conversation closes them: a sub-space under an archived room is
/// a room whose helpers go on being paid to answer a question nobody will ever
/// be told the answer to. Its report is a turn in the archived parent, which
/// that parent refuses at the same gate every other turn meets — so the
/// delegation stays outstanding forever, retrying against its meter, holding a
/// live-room slot of an owner who is not being retired, and waiting on an
/// anchor no post will ever answer. There is no un-archive door anywhere, so
/// none of that is a state anything recovers from.
///
/// **Recursive down `parent_space_id`, and inside the transaction.** The room
/// being closed may hold delegations of its own at any depth, and a nested one
/// may be owned by a *different* agent: that agent is not being retired, but
/// the purpose of its room is gone with the conversation above it, which is the
/// thing that decides this. Doing it in the archival's own transaction is what
/// makes "a live room under a closed one" unrepresentable rather than a state
/// somebody has to notice.
pub(crate) async fn archive_space_tx(
    conn: &Connection,
    space_id: &str,
    archived_at: i64,
) -> Result<Vec<String>, AppError> {
    let (archived, forgotten) = write_tx(conn, async {
        let done = archive_space_tx_body(conn, space_id, archived_at).await?;
        let forgotten = forget_unsendable_cache_keys(conn).await?;
        Ok((done, forgotten))
    })
    .await?;
    if forgotten > 0 {
        truncate_log_after_forgetting_keys(conn).await;
    }
    Ok(archived)
}

async fn archive_space_tx_body(
    conn: &Connection,
    space_id: &str,
    archived_at: i64,
) -> Result<Vec<String>, AppError> {
    let changed = conn
        .execute(
            "UPDATE space SET archived_at = ?2, \
             touched_at = COALESCE(touched_at, ?2) \
             WHERE id = ?1 AND archived_at IS NULL",
            (
                Value::Text(space_id.to_string()),
                Value::Integer(archived_at),
            ),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to archive space: {e}"),
        })?;
    if changed == 0 {
        // Nothing was closed here — an unknown space, or one already archived —
        // so there is nothing new beneath it to close either.
        return Ok(Vec::new());
    }
    let mut archived = vec![space_id.to_string()];
    archived.extend(archive_rooms_under_a_closed_one(conn, archived_at).await?);
    Ok(archived)
}

/// Archive every live sub-space whose parent is archived, repeatedly, until
/// none is left — the descent [`archive_space_tx`] and [`retire_participant_tx`]
/// both need, stated as the invariant it restores rather than as a walk.
///
/// **The invariant is "no live delegation under a closed room"**, and asking it
/// of the rows rather than carrying a list of roots is what makes one statement
/// serve both doors: an archival names one space, a retirement names an agent's
/// whole set, and neither has to tell this how deep to go. Each round archives
/// the children of everything closed so far, so a chain of any depth is closed
/// in as many rounds as it is deep; a round that archives nothing ends it, which
/// also makes the loop cycle-safe (the column is a self-referencing FK with no
/// cycle constraint, and a space already archived never matches again).
async fn archive_rooms_under_a_closed_one(
    conn: &Connection,
    archived_at: i64,
) -> Result<Vec<String>, AppError> {
    const LIVE_UNDER_A_CLOSED_ONE: &str = "archived_at IS NULL AND parent_space_id IN \
         (SELECT id FROM space WHERE archived_at IS NOT NULL)";
    let mut archived = Vec::new();
    loop {
        let mut stmt = conn
            .prepare(&format!(
                "SELECT id FROM space WHERE {LIVE_UNDER_A_CLOSED_ONE}"
            ))
            .await
            .map_err(AppError::db)?;
        let mut rows = stmt.query(()).await.map_err(AppError::db)?;
        let mut round = Vec::new();
        while let Some(row) = rows.next().await.map_err(AppError::db)? {
            round.push(row.get::<String>(0).map_err(AppError::db)?);
        }
        if round.is_empty() {
            return Ok(archived);
        }
        conn.execute(
            &format!(
                "UPDATE space SET archived_at = ?1, touched_at = COALESCE(touched_at, ?1) \
                 WHERE {LIVE_UNDER_A_CLOSED_ONE}"
            ),
            (Value::Integer(archived_at),),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to archive the delegations under a closed conversation: {e}"),
        })?;
        archived.extend(round);
    }
}

/// Set a space's title, answering **whether a row took it**.
///
/// The answer is the existence check: a caller that read the space a moment ago
/// and then wrote by id alone would report success for a title that landed
/// nowhere, because a space can stop existing between the two (an untouched one
/// is disposed of when its last window closes). Deciding at the write is the
/// module's rule, and here it costs one `bool`.
pub async fn update_space_title(
    conn: &Connection,
    space_id: &str,
    title: &str,
    now: i64,
) -> Result<bool, AppError> {
    let changed = conn
        .execute(
            "UPDATE space SET title = ?2, touched_at = COALESCE(touched_at, ?3) \
         WHERE id = ?1",
            (
                Value::Text(space_id.to_string()),
                Value::Text(title.to_string()),
                Value::Integer(now),
            ),
        )
        .await
        .map_err(|e| AppError::Database {
            message: format!("failed to update space title: {e}"),
        })?;
    Ok(changed > 0)
}

// ---------------------------------------------------------------------------
// The Record — read-only queries over the local trail (attestations,
// requests, spend trail). Pure SELECTs over existing tables/views; these
// exist so the GUI's Record window (and future CLI inspection commands) can
// page through the raw local history without loading whole tables.
// ---------------------------------------------------------------------------

/// One row of the attestation listing. `doc_bytes` is the stored document's
/// size; `connection_count` is how many recorded connections presented this
/// attestation.
pub struct AttestationListRow {
    pub hash: String,
    pub pcr_digest: Option<String>,
    pub created_at: i64,
    pub doc_bytes: i64,
    pub connection_count: i64,
}

pub async fn list_attestations(
    conn: &Connection,
    limit: i64,
    offset: i64,
) -> Result<Vec<AttestationListRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT a.hash, a.pcr_digest, a.created_at, length(a.doc), COUNT(c.id) \
             FROM attestation a \
             LEFT JOIN connection c ON c.attestation_hash = a.hash \
             GROUP BY a.hash, a.pcr_digest, a.created_at \
             ORDER BY a.created_at DESC, a.hash \
             LIMIT ?1 OFFSET ?2",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query([limit, offset]).await.map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(AttestationListRow {
            hash: row.get::<String>(0).map_err(AppError::db)?,
            pcr_digest: row.get::<Option<String>>(1).map_err(AppError::db)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            doc_bytes: row.get::<i64>(3).map_err(AppError::db)?,
            connection_count: row.get::<i64>(4).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

/// The full stored attestation document for the detail view.
pub struct AttestationDocRow {
    pub hash: String,
    pub pcr_digest: Option<String>,
    pub created_at: i64,
    pub doc: Vec<u8>,
}

pub async fn get_attestation(
    conn: &Connection,
    hash: &str,
) -> Result<Option<AttestationDocRow>, AppError> {
    let mut stmt = conn
        .prepare("SELECT hash, pcr_digest, created_at, doc FROM attestation WHERE hash = ?1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(hash.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(AttestationDocRow {
            hash: row.get::<String>(0).map_err(AppError::db)?,
            pcr_digest: row.get::<Option<String>>(1).map_err(AppError::db)?,
            created_at: row.get::<i64>(2).map_err(AppError::db)?,
            doc: row.get::<Vec<u8>>(3).map_err(AppError::db)?,
        })),
    }
}

/// One row of the request listing — the summary line, without the (possibly
/// large) header/body payloads. Joined against `connection` for the
/// attestation link.
pub struct RequestListRow {
    pub id: String,
    pub method: String,
    pub path: String,
    pub response_status: Option<i64>,
    pub duration_ms: Option<i64>,
    pub request_at: i64,
    pub error: Option<String>,
    pub attempt_number: i64,
    pub credential_nonce: Option<String>,
    pub transport: Option<String>,
    pub base_url: Option<String>,
    pub attestation_hash: Option<String>,
}

pub async fn list_requests(
    conn: &Connection,
    limit: i64,
    offset: i64,
) -> Result<Vec<RequestListRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT r.id, r.method, r.path, r.response_status, r.duration_ms, \
                    r.request_at, r.error, r.attempt_number, r.credential_nonce, \
                    r.transport, r.origin, c.attestation_hash \
             FROM request r \
             LEFT JOIN connection c ON c.id = r.connection_id \
             ORDER BY r.request_at DESC, r.id DESC \
             LIMIT ?1 OFFSET ?2",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query([limit, offset]).await.map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(RequestListRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            method: row.get::<String>(1).map_err(AppError::db)?,
            path: row.get::<String>(2).map_err(AppError::db)?,
            response_status: row.get::<Option<i64>>(3).map_err(AppError::db)?,
            duration_ms: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            request_at: row.get::<i64>(5).map_err(AppError::db)?,
            error: row.get::<Option<String>>(6).map_err(AppError::db)?,
            attempt_number: row.get::<i64>(7).map_err(AppError::db)?,
            credential_nonce: row.get::<Option<String>>(8).map_err(AppError::db)?,
            transport: row.get::<Option<String>>(9).map_err(AppError::db)?,
            base_url: row.get::<Option<String>>(10).map_err(AppError::db)?,
            attestation_hash: row.get::<Option<String>>(11).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

/// The full stored request/response pair, raw bodies included.
pub struct RequestDetailRow {
    pub id: String,
    pub method: String,
    pub path: String,
    pub request_headers: Option<String>,
    pub request_body: Option<Vec<u8>>,
    pub response_status: Option<i64>,
    pub response_headers: Option<String>,
    pub response_body: Option<Vec<u8>>,
    pub request_at: i64,
    pub response_at: Option<i64>,
    pub duration_ms: Option<i64>,
    pub error: Option<String>,
    pub retry_of_id: Option<String>,
    pub attempt_number: i64,
    pub credential_nonce: Option<String>,
    pub action_id: Option<String>,
    pub transport: Option<String>,
    pub base_url: Option<String>,
    pub attestation_hash: Option<String>,
    pub space_id: Option<String>,
    pub space_title: Option<String>,
    /// The configured backend this request was routed through, if recorded.
    pub backend_id: Option<String>,
    /// The backend's display name at read time (soft-removed rows keep it).
    pub backend_display_name: Option<String>,
}

pub async fn get_request(
    conn: &Connection,
    id: &str,
) -> Result<Option<RequestDetailRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT r.id, r.method, r.path, r.request_headers, r.request_body, \
                    r.response_status, r.response_headers, r.response_body, \
                    r.request_at, r.response_at, r.duration_ms, r.error, \
                    r.retry_of_id, r.attempt_number, r.credential_nonce, r.action_id, \
                    r.transport, r.origin, c.attestation_hash, \
                    a.space_id, s.title, r.backend_id, b.display_name \
             FROM request r \
             LEFT JOIN connection c ON c.id = r.connection_id \
             LEFT JOIN action a ON a.id = r.action_id \
             LEFT JOIN space s ON s.id = a.space_id \
             LEFT JOIN backend b ON b.id = r.backend_id \
             WHERE r.id = ?1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query([Value::Text(id.to_string())])
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        None => Ok(None),
        Some(row) => Ok(Some(RequestDetailRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            method: row.get::<String>(1).map_err(AppError::db)?,
            path: row.get::<String>(2).map_err(AppError::db)?,
            request_headers: row.get::<Option<String>>(3).map_err(AppError::db)?,
            request_body: row.get::<Option<Vec<u8>>>(4).map_err(AppError::db)?,
            response_status: row.get::<Option<i64>>(5).map_err(AppError::db)?,
            response_headers: row.get::<Option<String>>(6).map_err(AppError::db)?,
            response_body: row.get::<Option<Vec<u8>>>(7).map_err(AppError::db)?,
            request_at: row.get::<i64>(8).map_err(AppError::db)?,
            response_at: row.get::<Option<i64>>(9).map_err(AppError::db)?,
            duration_ms: row.get::<Option<i64>>(10).map_err(AppError::db)?,
            error: row.get::<Option<String>>(11).map_err(AppError::db)?,
            retry_of_id: row.get::<Option<String>>(12).map_err(AppError::db)?,
            attempt_number: row.get::<i64>(13).map_err(AppError::db)?,
            credential_nonce: row.get::<Option<String>>(14).map_err(AppError::db)?,
            action_id: row.get::<Option<String>>(15).map_err(AppError::db)?,
            transport: row.get::<Option<String>>(16).map_err(AppError::db)?,
            base_url: row.get::<Option<String>>(17).map_err(AppError::db)?,
            attestation_hash: row.get::<Option<String>>(18).map_err(AppError::db)?,
            space_id: row.get::<Option<String>>(19).map_err(AppError::db)?,
            space_title: row.get::<Option<String>>(20).map_err(AppError::db)?,
            backend_id: row.get::<Option<String>>(21).map_err(AppError::db)?,
            backend_display_name: row.get::<Option<String>>(22).map_err(AppError::db)?,
        })),
    }
}

/// One row of the `spend_trail` view: credential → request → action → space.
pub struct SpendTrailRow {
    pub credential_nonce: String,
    pub spend_amount: Option<i64>,
    pub credential_state: String,
    pub request_id: String,
    pub method: String,
    pub path: String,
    pub request_at: i64,
    pub duration_ms: Option<i64>,
    pub attempt_number: i64,
    pub action_id: Option<String>,
    pub action_type: Option<ActionType>,
    pub model: Option<String>,
    pub credits_consumed: Option<i64>,
    pub intent: Option<String>,
    pub space_id: Option<String>,
    pub space_title: Option<String>,
    pub linkability: Option<String>,
}

pub async fn list_spend_trail(
    conn: &Connection,
    limit: i64,
    offset: i64,
) -> Result<Vec<SpendTrailRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT credential_nonce, spend_amount, credential_state, request_id, \
                    method, path, request_at, duration_ms, attempt_number, \
                    action_id, action_type, model, credits_consumed, intent, \
                    space_id, space_title, linkability \
             FROM spend_trail \
             ORDER BY request_at DESC, request_id DESC \
             LIMIT ?1 OFFSET ?2",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query([limit, offset]).await.map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(SpendTrailRow {
            credential_nonce: row.get::<String>(0).map_err(AppError::db)?,
            spend_amount: row.get::<Option<i64>>(1).map_err(AppError::db)?,
            credential_state: row.get::<String>(2).map_err(AppError::db)?,
            request_id: row.get::<String>(3).map_err(AppError::db)?,
            method: row.get::<String>(4).map_err(AppError::db)?,
            path: row.get::<String>(5).map_err(AppError::db)?,
            request_at: row.get::<i64>(6).map_err(AppError::db)?,
            duration_ms: row.get::<Option<i64>>(7).map_err(AppError::db)?,
            attempt_number: row.get::<i64>(8).map_err(AppError::db)?,
            action_id: row.get::<Option<String>>(9).map_err(AppError::db)?,
            action_type: row
                .get::<Option<String>>(10)
                .map_err(AppError::db)?
                .map(|word| ActionType::parse(&word))
                .transpose()?,
            model: row.get::<Option<String>>(11).map_err(AppError::db)?,
            credits_consumed: row.get::<Option<i64>>(12).map_err(AppError::db)?,
            intent: row.get::<Option<String>>(13).map_err(AppError::db)?,
            space_id: row.get::<Option<String>>(14).map_err(AppError::db)?,
            space_title: row.get::<Option<String>>(15).map_err(AppError::db)?,
            linkability: row.get::<Option<String>>(16).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

/// One row per credential, with the lifecycle state computed by the
/// `credential_lifecycle` view (`active` / `spending` / `spent` / `expired`).
pub struct CredentialLifecycleRow {
    pub nonce: String,
    pub credits: i64,
    pub generation: i64,
    pub created_at: i64,
    pub state: String,
    pub spend_amount: Option<i64>,
}

pub async fn list_credential_lifecycle(
    conn: &Connection,
    backend_id: &str,
) -> Result<Vec<CredentialLifecycleRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT nonce, credits, generation, created_at, state, spend_amount \
             FROM credential_lifecycle WHERE backend_id = ?1 \
             ORDER BY created_at DESC, nonce",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut results = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        results.push(CredentialLifecycleRow {
            nonce: row.get::<String>(0).map_err(AppError::db)?,
            credits: row.get::<i64>(1).map_err(AppError::db)?,
            generation: row.get::<i64>(2).map_err(AppError::db)?,
            created_at: row.get::<i64>(3).map_err(AppError::db)?,
            state: row.get::<String>(4).map_err(AppError::db)?,
            spend_amount: row.get::<Option<i64>>(5).map_err(AppError::db)?,
        });
    }
    Ok(results)
}

/// `backend_id`'s wallet value by issuer key, soonest `spend_until` first,
/// keys holding nothing left out ([`crate::wallet_expiry`]).
///
/// One statement, so a settlement or an issuance landing beside the read
/// cannot be counted twice or not at all: a credential with no spend counts
/// its balance; one whose spend has no successor yet counts its balance less
/// the charge held; one already settled counts nothing (its successor is its
/// own row, under the same key); and an issuance neither answered nor
/// abandoned counts the credits it asked for.
pub async fn wallet_value_by_key(
    conn: &Connection,
    backend_id: &str,
) -> Result<Vec<crate::wallet_expiry::KeyValue>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT ik.id, ik.spend_until, \
                 COALESCE(SUM(CASE WHEN v.kind = 'unspent' THEN v.credits END), 0), \
                 COALESCE(SUM(CASE WHEN v.kind = 'settling' THEN v.credits END), 0), \
                 COALESCE(SUM(CASE WHEN v.kind = 'converting' THEN v.credits END), 0) \
             FROM ( \
                 SELECT c.issuer_key_id AS key_id, \
                     CASE WHEN pc.id IS NULL THEN 'unspent' ELSE 'settling' END AS kind, \
                     CASE WHEN pc.id IS NULL THEN c.credits \
                          ELSE MAX(c.credits - pc.spend_amount, 0) END AS credits \
                 FROM credential c \
                 LEFT JOIN pre_credential pc \
                     ON pc.credential_nonce = c.nonce AND pc.type = 'refund' \
                 WHERE c.backend_id = ?1 \
                   AND NOT EXISTS ( \
                       SELECT 1 FROM credential n WHERE n.pre_credential_id = pc.id) \
                 UNION ALL \
                 SELECT pc.issuer_key_id AS key_id, 'converting' AS kind, pc.credits AS credits \
                 FROM pre_credential pc \
                 WHERE pc.backend_id = ?1 AND pc.type = 'issuance' \
                   AND pc.abandoned_at IS NULL \
                   AND NOT EXISTS ( \
                       SELECT 1 FROM credential c WHERE c.pre_credential_id = pc.id) \
             ) v \
             JOIN issuer_key ik ON ik.backend_id = ?1 AND ik.id = v.key_id \
             GROUP BY ik.id, ik.spend_until \
             HAVING SUM(v.credits) > 0 \
             ORDER BY ik.spend_until, ik.id",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(backend_id.to_string()),))
        .await
        .map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(crate::wallet_expiry::KeyValue {
            issuer_key_id: row.get::<String>(0).map_err(AppError::db)?,
            spend_until: row.get::<i64>(1).map_err(AppError::db)?,
            unspent: row.get::<i64>(2).map_err(AppError::db)?,
            settling: row.get::<i64>(3).map_err(AppError::db)?,
            converting: row.get::<i64>(4).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Network settings
// ---------------------------------------------------------------------------

/// The profile's transport (`network_settings.transport`), as the column
/// spells it, or `None` when the singleton has never been written (which
/// reads as `direct`).
pub async fn get_network_transport(conn: &Connection) -> Result<Option<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT transport FROM network_settings WHERE id = 1")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(row.get::<String>(0).map_err(AppError::db)?)),
        None => Ok(None),
    }
}

/// Write the profile's transport.
pub async fn set_network_transport(
    conn: &Connection,
    transport: &str,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO network_settings (id, transport, updated_at) VALUES (1, ?1, ?2) \
         ON CONFLICT(id) DO UPDATE SET transport = ?1, updated_at = ?2",
        (Value::Text(transport.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// The SOCKS pool's preset, as stored: the provider, its countries (a JSON
/// array) and when its list was last fetched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SocksPresetRow {
    pub provider: Option<String>,
    pub countries: Option<String>,
    pub refreshed_at: Option<i64>,
}

/// The SOCKS pool's preset (all `None` when none was ever set).
pub async fn get_socks_preset(conn: &Connection) -> Result<SocksPresetRow, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT socks_preset, socks_preset_countries, socks_refreshed_at \
             FROM network_settings WHERE id = 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(SocksPresetRow {
            provider: row.get::<Option<String>>(0).map_err(AppError::db)?,
            countries: row.get::<Option<String>>(1).map_err(AppError::db)?,
            refreshed_at: row.get::<Option<i64>>(2).map_err(AppError::db)?,
        }),
        None => Ok(SocksPresetRow::default()),
    }
}

/// Write the SOCKS pool's preset.
pub async fn set_socks_preset(
    conn: &Connection,
    preset: &SocksPresetRow,
    now: i64,
) -> Result<(), AppError> {
    let text = |v: &Option<String>| v.clone().map(Value::Text).unwrap_or(Value::Null);
    conn.execute(
        "INSERT INTO network_settings \
           (id, socks_preset, socks_preset_countries, socks_refreshed_at, updated_at) \
         VALUES (1, ?1, ?2, ?3, ?4) \
         ON CONFLICT(id) DO UPDATE SET socks_preset = ?1, socks_preset_countries = ?2, \
           socks_refreshed_at = ?3, updated_at = ?4",
        (
            text(&preset.provider),
            text(&preset.countries),
            preset
                .refreshed_at
                .map(Value::Integer)
                .unwrap_or(Value::Null),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// One `socks_proxy` row.
#[derive(Clone, PartialEq, Eq)]
pub struct SocksProxyRow {
    pub host: String,
    pub port: i64,
    pub username: Option<String>,
    pub password: Option<String>,
    pub provider: Option<String>,
}

/// Every proxy of the SOCKS pool, by address.
pub async fn list_socks_proxies(conn: &Connection) -> Result<Vec<SocksProxyRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT host, port, username, password, provider FROM socks_proxy \
             ORDER BY host, port",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut out = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        out.push(SocksProxyRow {
            host: row.get::<String>(0).map_err(AppError::db)?,
            port: row.get::<i64>(1).map_err(AppError::db)?,
            username: row.get::<Option<String>>(2).map_err(AppError::db)?,
            password: row.get::<Option<String>>(3).map_err(AppError::db)?,
            provider: row.get::<Option<String>>(4).map_err(AppError::db)?,
        });
    }
    Ok(out)
}

/// Add a proxy, or replace the one at its address.
pub async fn put_socks_proxy(
    conn: &Connection,
    proxy: &SocksProxyRow,
    now: i64,
) -> Result<(), AppError> {
    let text = |v: &Option<String>| v.clone().map(Value::Text).unwrap_or(Value::Null);
    conn.execute(
        "INSERT INTO socks_proxy (host, port, username, password, provider, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
         ON CONFLICT(host, port) DO UPDATE SET username = ?3, password = ?4, provider = ?5",
        (
            Value::Text(proxy.host.clone()),
            Value::Integer(proxy.port),
            text(&proxy.username),
            text(&proxy.password),
            text(&proxy.provider),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Remove the proxy at `host:port`; whether there was one.
pub async fn remove_socks_proxy(
    conn: &Connection,
    host: &str,
    port: i64,
) -> Result<bool, AppError> {
    let removed = conn
        .execute(
            "DELETE FROM socks_proxy WHERE host = ?1 AND port = ?2",
            (Value::Text(host.to_string()), Value::Integer(port)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(removed > 0)
}

/// Remove every proxy that came from `provider`'s list.
pub async fn remove_provider_socks_proxies(
    conn: &Connection,
    provider: &str,
) -> Result<(), AppError> {
    conn.execute(
        "DELETE FROM socks_proxy WHERE provider = ?1",
        (Value::Text(provider.to_string()),),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The local inference proxy
// ---------------------------------------------------------------------------

/// The `proxy_settings` singleton, as stored. Read-only: writes go through
/// [`update_proxy_settings`], which moves columns rather than rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxySettingsRow {
    pub enabled: bool,
    pub bind_address: String,
    pub bind_port: i64,
    pub local_exposure: String,
}

/// One `proxy_key` row. The key itself is not here and never was — see the
/// table's comment in `schema.sql`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProxyKeyRow {
    pub id: String,
    pub label: String,
    pub prefix: String,
    pub created_at: i64,
    pub last_used_at: Option<i64>,
    pub revoked_at: Option<i64>,
    pub auto_prompt_cache: bool,
    /// Whether a request's member Eidola's request type does not name is
    /// refused (`true`) or dropped.
    pub strict_fields: bool,
}

/// Read the proxy settings, or `None` when the singleton has never been
/// written. A profile that has never opened the pane has no row, and that is
/// not an error: the caller resolves the compiled-in defaults instead, exactly
/// as `Config`'s `*_override` resolvers do.
pub async fn get_proxy_settings(conn: &Connection) -> Result<Option<ProxySettingsRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT enabled, bind_address, bind_port, local_exposure \
             FROM proxy_settings WHERE id = 1",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(ProxySettingsRow {
            enabled: row.get::<i64>(0).map_err(AppError::db)? != 0,
            bind_address: row.get::<String>(1).map_err(AppError::db)?,
            bind_port: row.get::<i64>(2).map_err(AppError::db)?,
            local_exposure: row.get::<String>(3).map_err(AppError::db)?,
        })),
        None => Ok(None),
    }
}

/// Move the columns a write actually names, and no others.
///
/// **Column-partial, in one statement, because two controls are two writes.**
/// A read-modify-write of the whole row lets two settings changes made before
/// the first settles both read the same snapshot, and whichever commits last
/// silently restores the other's old value — the reader watches a switch they
/// flipped flip back. `COALESCE` over a `NULL` parameter is what makes each
/// write touch only its own column, so the interleaving is not merely unlikely
/// but unrepresentable: two writes to two columns compose whatever order they
/// land in, and two writes to *one* column are last-writer-wins, which is the
/// honest meaning of pressing one control twice.
///
/// The literals in the insert arm are the compiled-in defaults a row that has
/// never been written resolves to; they must stay in step with
/// `proxy::DEFAULT_BIND_ADDRESS` / `DEFAULT_BIND_PORT` and
/// `LocalExposure::default`.
pub async fn update_proxy_settings(
    conn: &Connection,
    enabled: Option<bool>,
    bind_address: Option<&str>,
    bind_port: Option<i64>,
    local_exposure: Option<&str>,
    now: i64,
) -> Result<(), AppError> {
    let opt_int = |v: Option<i64>| v.map(Value::Integer).unwrap_or(Value::Null);
    let opt_str = |v: Option<&str>| v.map(|s| Value::Text(s.to_string())).unwrap_or(Value::Null);
    conn.execute(
        "INSERT INTO proxy_settings \
             (id, enabled, bind_address, bind_port, local_exposure, created_at, updated_at) \
         VALUES (1, COALESCE(?1, 0), COALESCE(?2, '127.0.0.1'), COALESCE(?3, 11437), \
                 COALESCE(?4, 'loaded'), ?5, ?5) \
         ON CONFLICT(id) DO UPDATE SET \
             enabled = COALESCE(?1, enabled), \
             bind_address = COALESCE(?2, bind_address), \
             bind_port = COALESCE(?3, bind_port), \
             local_exposure = COALESCE(?4, local_exposure), \
             updated_at = ?5",
        (
            opt_int(enabled.map(i64::from)),
            opt_str(bind_address),
            opt_int(bind_port),
            opt_str(local_exposure),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// The backend ids the proxy exposes, in registry order (the same order
/// `list_backends` presents, so the pane and the listing agree). Backends
/// soft-removed or disabled since they were exposed are **not** returned:
/// exposure is a permission, and a permission over something that is not
/// there offers nothing.
pub async fn list_proxy_backends(conn: &Connection) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT b.id FROM proxy_backend p \
             JOIN backend b ON b.id = p.backend_id \
             WHERE b.removed_at IS NULL AND b.enabled = 1 \
             ORDER BY CASE b.kind WHEN 'eidola' THEN 0 WHEN 'local' THEN 1 ELSE 2 END, \
             b.created_at, b.id",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        ids.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(ids)
}

/// The live backend of that id **if the proxy is allowed to reach it**, in one
/// statement.
///
/// **The permission and the row it is about are read together, or neither is
/// what the other was granted for.** Exposure is granted to an *incarnation*:
/// removal is soft, `insert_backend` revives a row of the same id overwriting
/// every configuration column, and `remove_backend` therefore drops the
/// exposure with the row (see there). So a caller that checks a settings
/// snapshot for the id and *then* reads the backend is checking one incarnation
/// and using another: a remove-and-re-add landing in between clears the
/// permission the snapshot still shows, and the request goes to whatever base
/// URL and key the new row carries — a destination nobody ticked. The
/// snapshot's age is not the defect; asking two questions is, and the gap is
/// wide because a request pauses between them for network and engine work.
///
/// One statement is one point in time, which is the same shape the write side
/// takes for the same reason ([`set_proxy_backend`]'s single transaction):
/// whichever of this read and a concurrent removal reaches the database first,
/// the other sees a committed state and decides against *that*. What comes back
/// is the row the request will actually be sent to, and its being here at all
/// is the authorization.
pub async fn exposed_backend(conn: &Connection, id: &str) -> Result<Option<BackendRow>, AppError> {
    let mut stmt = conn
        .prepare(&format!(
            "SELECT {BACKEND_COLUMNS} FROM backend WHERE id = ?1 \
             AND removed_at IS NULL AND enabled = 1 \
             AND id IN (SELECT backend_id FROM proxy_backend)"
        ))
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(id.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(backend_row_from(&row)?)),
        None => Ok(None),
    }
}

/// Every exposure row, live backend or not — what the settings pane's
/// checkboxes read, so a backend the user disabled still shows its exposure
/// choice rather than silently losing it.
pub async fn list_proxy_backend_rows(conn: &Connection) -> Result<Vec<String>, AppError> {
    let mut stmt = conn
        .prepare("SELECT backend_id FROM proxy_backend ORDER BY backend_id")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut ids = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        ids.push(row.get::<String>(0).map_err(AppError::db)?);
    }
    Ok(ids)
}

/// What an exposure write did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExposureWrite {
    /// The permission now says what the caller asked it to.
    Applied,
    /// There is no live backend of that id to grant a permission over, so
    /// nothing was written.
    NoLiveBackend,
}

/// Grant or withdraw the proxy's permission over one backend. Idempotent in
/// both directions.
///
/// **The write carries its own premise** (the decide-at-the-write rule). A
/// caller that checks the backend is live and *then* writes leaves a gap that
/// `remove_backend` fits inside: the check passes, the removal's transaction
/// soft-deletes the row and drops the exposure with it, and the insert then
/// lands anyway — the foreign key is satisfied, because removal is soft, so the
/// permission stands invisibly on a removed backend and re-adding that id
/// revives it already exposed. That is exactly the implicit exposure the
/// removal cure exists to prevent, reached through the other door.
///
/// So the liveness read and the insert are one `BEGIN IMMEDIATE` transaction,
/// which turso serializes against the removal's own: whichever reserves the
/// writer first, the loser sees the winner's committed state and decides
/// against *that*. Withdrawing needs no premise — ending a permission over
/// something that is not there is what the caller asked for either way.
pub async fn set_proxy_backend(
    conn: &Connection,
    backend_id: &str,
    exposed: bool,
    now: i64,
) -> Result<ExposureWrite, AppError> {
    if !exposed {
        conn.execute(
            "DELETE FROM proxy_backend WHERE backend_id = ?1",
            (Value::Text(backend_id.to_string()),),
        )
        .await
        .map_err(AppError::db)?;
        return Ok(ExposureWrite::Applied);
    }
    write_tx(conn, expose_proxy_backend_tx_body(conn, backend_id, now)).await
}

async fn expose_proxy_backend_tx_body(
    conn: &Connection,
    backend_id: &str,
    now: i64,
) -> Result<ExposureWrite, AppError> {
    let live = get_backend(conn, backend_id)
        .await?
        .is_some_and(|row| row.removed_at.is_none());
    if !live {
        return Ok(ExposureWrite::NoLiveBackend);
    }
    conn.execute(
        "INSERT INTO proxy_backend (backend_id, created_at) VALUES (?1, ?2) \
         ON CONFLICT(backend_id) DO NOTHING",
        (Value::Text(backend_id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    Ok(ExposureWrite::Applied)
}

/// Every key ever generated, newest first — live ones and revoked ones alike,
/// because a revoked row's label is what tells a reader which tool lost access.
pub async fn list_proxy_keys(conn: &Connection) -> Result<Vec<ProxyKeyRow>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, label, prefix, created_at, last_used_at, revoked_at, \
             auto_prompt_cache, strict_fields FROM proxy_key \
             ORDER BY created_at DESC, id DESC",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    let mut keys = Vec::new();
    while let Some(row) = rows.next().await.map_err(AppError::db)? {
        keys.push(ProxyKeyRow {
            id: row.get::<String>(0).map_err(AppError::db)?,
            label: row.get::<String>(1).map_err(AppError::db)?,
            prefix: row.get::<String>(2).map_err(AppError::db)?,
            created_at: row.get::<i64>(3).map_err(AppError::db)?,
            last_used_at: row.get::<Option<i64>>(4).map_err(AppError::db)?,
            revoked_at: row.get::<Option<i64>>(5).map_err(AppError::db)?,
            auto_prompt_cache: row.get::<i64>(6).map_err(AppError::db)? != 0,
            strict_fields: row.get::<i64>(7).map_err(AppError::db)? != 0,
        });
    }
    Ok(keys)
}

/// Record a newly generated key. `key_hash` is the one-way digest; the key is
/// the caller's to display once and then forget.
pub async fn insert_proxy_key(
    conn: &Connection,
    id: &str,
    label: &str,
    prefix: &str,
    key_hash: &str,
    now: i64,
) -> Result<(), AppError> {
    conn.execute(
        "INSERT INTO proxy_key (id, label, prefix, key_hash, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        (
            Value::Text(id.to_string()),
            Value::Text(label.to_string()),
            Value::Text(prefix.to_string()),
            Value::Text(key_hash.to_string()),
            Value::Integer(now),
        ),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

/// Revoke one key. Answers whether a live row was actually revoked, so the
/// caller reports what happened rather than assuming (the decide-at-the-write
/// rule).
pub async fn revoke_proxy_key(conn: &Connection, id: &str, now: i64) -> Result<bool, AppError> {
    let affected = conn
        .execute(
            "UPDATE proxy_key SET revoked_at = ?2 WHERE id = ?1 AND revoked_at IS NULL",
            (Value::Text(id.to_string()), Value::Integer(now)),
        )
        .await
        .map_err(AppError::db)?;
    Ok(affected > 0)
}

/// The live key with this hash — its id, when it was last used, whether it
/// keys requests that name no cache key, and whether it refuses a member
/// Eidola's request type does not name. The lookup is by digest, so
/// nothing here ever holds a presented secret beyond the caller's own frame.
///
/// The `last_used_at` rides along because the caller has to know whether the
/// stamp it is about to write *changes what any surface shows*: the pane draws
/// "used" or "never used" and nothing finer, so a key already used needs no
/// invalidation and one being used for the first time needs exactly one. Read
/// here rather than in a second query, because the row is already in hand.
pub async fn find_live_proxy_key(
    conn: &Connection,
    key_hash: &str,
) -> Result<Option<LiveProxyKey>, AppError> {
    let mut stmt = conn
        .prepare(
            "SELECT id, last_used_at, auto_prompt_cache, strict_fields FROM proxy_key \
             WHERE key_hash = ?1 AND revoked_at IS NULL",
        )
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt
        .query((Value::Text(key_hash.to_string()),))
        .await
        .map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(Some(LiveProxyKey {
            id: row.get::<String>(0).map_err(AppError::db)?,
            last_used_at: row.get::<Option<i64>>(1).map_err(AppError::db)?,
            auto_prompt_cache: row.get::<i64>(2).map_err(AppError::db)? != 0,
            strict_fields: row.get::<i64>(3).map_err(AppError::db)? != 0,
        })),
        None => Ok(None),
    }
}

/// What [`find_live_proxy_key`] reads of a live key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveProxyKey {
    pub id: String,
    pub last_used_at: Option<i64>,
    pub auto_prompt_cache: bool,
    pub strict_fields: bool,
}

/// Set whether a live key refuses a request's member Eidola's request type
/// does not name. Answers whether a live row was written (a revoked or
/// unknown key is not).
pub async fn set_proxy_key_strict_fields(
    conn: &Connection,
    id: &str,
    strict: bool,
) -> Result<bool, AppError> {
    let affected = conn
        .execute(
            "UPDATE proxy_key SET strict_fields = ?2 WHERE id = ?1 AND revoked_at IS NULL",
            (
                Value::Text(id.to_string()),
                Value::Integer(i64::from(strict)),
            ),
        )
        .await
        .map_err(AppError::db)?;
    Ok(affected > 0)
}

/// Set whether a live key's requests that name no cache key are keyed
/// anyway. Answers whether a live row was written (a revoked or unknown key
/// is not).
pub async fn set_proxy_key_auto_prompt_cache(
    conn: &Connection,
    id: &str,
    on: bool,
) -> Result<bool, AppError> {
    let affected = conn
        .execute(
            "UPDATE proxy_key SET auto_prompt_cache = ?2 WHERE id = ?1 AND revoked_at IS NULL",
            (Value::Text(id.to_string()), Value::Integer(i64::from(on))),
        )
        .await
        .map_err(AppError::db)?;
    Ok(affected > 0)
}

/// How many keys are live — what decides whether the proxy has anyone to let
/// in at all.
pub async fn live_proxy_key_count(conn: &Connection) -> Result<i64, AppError> {
    let mut stmt = conn
        .prepare("SELECT COUNT(*) FROM proxy_key WHERE revoked_at IS NULL")
        .await
        .map_err(AppError::db)?;
    let mut rows = stmt.query(()).await.map_err(AppError::db)?;
    match rows.next().await.map_err(AppError::db)? {
        Some(row) => Ok(row.get::<i64>(0).map_err(AppError::db)?),
        None => Ok(0),
    }
}

/// Stamp a key's last use. Best-effort telemetry for the pane — a failure here
/// must never cost a request that was already authenticated.
pub async fn touch_proxy_key(conn: &Connection, id: &str, now: i64) -> Result<(), AppError> {
    conn.execute(
        "UPDATE proxy_key SET last_used_at = ?2 WHERE id = ?1",
        (Value::Text(id.to_string()), Value::Integer(now)),
    )
    .await
    .map_err(AppError::db)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod fixture;

#[cfg(test)]
mod migration_tests;

#[cfg(test)]
mod tests {

    use super::*;

    /// An agent's persona with nothing but its name and its model.
    fn persona(label: &str, model_ref: Option<&str>) -> Persona {
        Persona {
            label: label.to_string(),
            model_ref: model_ref.map(str::to_string),
            system_prompt: None,
            notify_policy: "explicit".to_string(),
            reasoning_effort: None,
        }
    }

    /// REGRESSION: **the exposure write carries its own premise.**
    ///
    /// Asking whether the backend is live and *then* inserting leaves a gap a
    /// concurrent `remove_backend` fits inside: the check passes, the removal
    /// soft-deletes the row and drops the exposure it is deleting, and the
    /// insert lands anyway — the foreign key is satisfied, because removal is
    /// soft. The permission then stands on a removed backend where no listing
    /// shows it, and re-adding that id revives it already exposed, which is the
    /// implicit exposure the removal cure exists to prevent, reached through the
    /// other door. The race cannot be scheduled from a test; what can be held is
    /// the property that makes it harmless — a write that decides for itself.
    #[test]
    fn exposing_a_removed_backend_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let runtime = tokio::runtime::Runtime::new().expect("runtime");

        runtime.block_on(async move {
            let database = open(dir.path()).await.expect("open");
            let conn = connect(&database).await.expect("connect");
            let row = BackendRow {
                id: "acme".into(),
                kind: "openai".into(),
                display_name: "Acme".into(),
                enabled: true,
                base_url: Some("https://first.example".into()),
                api_key: None,
                model_overrides: None,
                trusted_measurements: None,
                hardware_root_ca: None,
                hardware_intermediate_ca: None,
                transport: "direct".into(),
                role: None,
                engine_token: None,
                created_at: 1,
                updated_at: 1,
                removed_at: None,
            };
            insert_backend(&conn, &row).await.expect("add");
            assert_eq!(
                set_proxy_backend(&conn, "acme", true, 2)
                    .await
                    .expect("expose"),
                ExposureWrite::Applied,
                "a live backend takes the permission"
            );

            // The state the race leaves behind: the backend is gone (softly),
            // and a write that had already passed its check arrives.
            assert!(matches!(
                remove_backend(&conn, "acme", crate::backends::Removal::HoldingNothing, 3)
                    .await
                    .expect("remove"),
                RemovalOutcome::Removed { .. }
            ));
            assert_eq!(
                set_proxy_backend(&conn, "acme", true, 4)
                    .await
                    .expect("expose"),
                ExposureWrite::NoLiveBackend,
                "and a removed one refuses at the write"
            );
            assert!(
                list_proxy_backend_rows(&conn)
                    .await
                    .expect("rows")
                    .is_empty(),
                "nothing stands where no listing would ever show it"
            );

            // Withdrawing needs no premise: it is what the caller asked for
            // whether or not the backend is there.
            assert_eq!(
                set_proxy_backend(&conn, "acme", false, 5)
                    .await
                    .expect("withdraw"),
                ExposureWrite::Applied
            );
        });
    }

    /// A reference edge quoting a post's text — what the two edge-level
    /// predicates are asked about. *Whether the quoted post can be named by
    /// handle* is not among them: that is the turn snapshot's answer alone
    /// (`ThreadSnapshot::node_for_action`), so no second definition of it can
    /// live here and drift.
    fn quoting_edge() -> ReferenceEdgeRow {
        ReferenceEdgeRow {
            ordinal: 1,
            antecedent_action_id: "a1".into(),
            content_block_id: Some("cb1".into()),
            range_start: Some(0),
            range_end: Some(4),
            annotation: None,
            delegation_end: None,
            block_text: Some("text".into()),
            antecedent_action_type: ActionType::UserInput,
            block_type: Some("text".into()),
            antecedent_author_label: "Ada".into(),
        }
    }

    /// The quotable rule and the range test are separate questions and the
    /// rendering needs both: a `thinking` block belongs to a post, so the post
    /// stays readable while that passage is withheld; a range-less edge is a
    /// backlink rather than a quote whose range broke.
    #[test]
    fn quotability_and_having_a_range_are_separate_questions() {
        let quoting = quoting_edge();
        assert!(quoting.is_quotable());
        assert!(quoting.has_range());

        let thinking = ReferenceEdgeRow {
            block_type: Some("thinking".into()),
            ..quoting_edge()
        };
        assert!(!thinking.is_quotable(), "only a post's text may be quoted");
        assert!(thinking.has_range());

        for action_type in [
            ActionType::ToolCall,
            ActionType::Decision,
            ActionType::Memory,
            ActionType::Checkpoint,
        ] {
            let non_post = ReferenceEdgeRow {
                antecedent_action_type: action_type,
                ..quoting_edge()
            };
            assert!(!non_post.is_quotable(), "{action_type}");
        }

        let backlink = ReferenceEdgeRow {
            content_block_id: None,
            range_start: None,
            range_end: None,
            block_text: None,
            block_type: None,
            ..quoting_edge()
        };
        assert!(!backlink.has_range());
        assert!(!backlink.is_quotable(), "no block, nothing to quote");
    }

    async fn open_memory_fresh() -> Database {
        let db = Builder::new_local(":memory:").build().await.unwrap();
        // Mirror production: initialize (and seed) under FK enforcement, so a
        // seed-order bug would surface here too.
        let conn = connect(&db).await.unwrap();
        initialize(&conn).await.unwrap();
        db
    }

    /// A test connection with FK enforcement on (the scope-owned schema's
    /// constraints only fire with `foreign_keys = ON`).
    async fn fk_conn(db: &Database) -> Connection {
        connect(db).await.unwrap()
    }

    fn cache_scope(domain: &str) -> crate::prefix_cache::CacheScope {
        crate::prefix_cache::CacheScope {
            policy: crate::prefix_cache::PromptCachePolicy {
                idle_ttl_ms: 900_000,
                max_age_ms: 7_200_000,
            },
            trust_domain: domain.to_string(),
            backend_id: "eidola".into(),
        }
    }

    /// Have `agent` answer with `model`, as a participant's own model change
    /// writes it.
    async fn set_agent_model(conn: &Connection, agent: &str, model: &str) {
        conn.execute(
            "UPDATE participant SET model_ref = ?2 WHERE id = ?1",
            (
                Value::Text(agent.to_string()),
                Value::Text(model.to_string()),
            ),
        )
        .await
        .unwrap();
    }

    async fn stored_key_bytes(conn: &Connection) -> Vec<Vec<u8>> {
        let mut rows = conn
            .query("SELECT key_bytes FROM prefix_cache_key", ())
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            out.push(row.get::<Vec<u8>>(0).unwrap());
        }
        out
    }

    /// **A key replaced by one of another record length leaves no copy in
    /// the database's files.** A different model can make the row longer or
    /// shorter, so turso moves the cell and frees the old one without
    /// clearing it — and a *shorter* record is the case that leaves the old
    /// bytes outside the new cell; the key is overwritten in place first, and the log that
    /// held the page's history is emptied once the replacement commits.
    #[tokio::test]
    async fn a_key_replaced_across_a_model_change_leaves_no_copy_in_the_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let database = open(dir.path()).await.expect("open");
        let conn = fk_conn(&database).await;
        initialize(&conn).await.unwrap();
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "s",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        let agent = list_space_owned_participants(&conn, "s").await.unwrap()[0]
            .id
            .clone();
        let scope = cache_scope("d");
        // Long enough that the shorter record placed after it does not reach
        // back over where the old key lay.
        let selection = "a-model-with-a-long-name/".repeat(8);
        set_agent_model(&conn, &agent, &selection).await;
        claim_prefix_cache_key(&conn, "s", &agent, &selection, None, &scope, None, 10_000)
            .await
            .unwrap()
            .claimed()
            .expect("a key");
        let old = stored_key_bytes(&conn).await.remove(0);
        // The same selection, now resolved to weights: another model to the
        // key, and a shorter record.
        let weights = "a".repeat(64);
        claim_prefix_cache_key(
            &conn,
            "s",
            &agent,
            &selection,
            Some(&weights),
            &scope,
            None,
            10_001,
        )
        .await
        .unwrap()
        .claimed()
        .expect("a new key for the new model");
        let new = stored_key_bytes(&conn).await.remove(0);
        assert_ne!(old, new);

        let on_disk = |key: &[u8]| {
            std::fs::read_dir(dir.path())
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.is_file())
                .any(|p| {
                    std::fs::read(p)
                        .unwrap()
                        .windows(key.len())
                        .any(|w| w == key)
                })
        };
        assert!(
            on_disk(&new),
            "the live key is stored (the scan's baseline)"
        );
        assert!(
            !on_disk(&old),
            "the replaced key is in neither the database nor its log"
        );
    }

    /// The reaper deletes a pristine space's key rows with it — there can be
    /// none in practice (a key needs a turn, a turn a post), but if there were,
    /// the space's foreign keys would otherwise keep it.
    #[tokio::test]
    async fn the_pristine_reaper_takes_a_spaces_keys_with_it() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "p",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        let agent = list_space_owned_participants(&conn, "p").await.unwrap()[0]
            .id
            .clone();
        set_agent_model(&conn, &agent, "m").await;
        claim_prefix_cache_key(&conn, "p", &agent, "m", None, &cache_scope("d"), None, 10)
            .await
            .unwrap()
            .claimed()
            .expect("a key");
        assert!(discard_space_if_pristine(&conn, "p").await.unwrap());
        assert!(stored_key_bytes(&conn).await.is_empty());
    }

    /// **A claim cannot recreate a key its lineage's closing just forgot.** A
    /// turn prepared before the space was archived reaches its claim after the
    /// archival committed — staged here as exactly that order — and gets
    /// nothing stored; so does a participant that is not a live member.
    #[tokio::test]
    async fn a_claim_after_its_lineage_closed_stores_nothing() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "c",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        let agent = list_space_owned_participants(&conn, "c").await.unwrap()[0]
            .id
            .clone();
        set_agent_model(&conn, &agent, "m").await;
        let scope = cache_scope("d");
        assert!(
            claim_prefix_cache_key(&conn, "c", &agent, "m", None, &scope, None, 10)
                .await
                .unwrap()
                .claimed()
                .is_some(),
            "an open lineage is keyed (the premise)"
        );

        // The archival lands between the turn's preparation and its claim.
        archive_space_tx(&conn, "c", 20).await.unwrap();
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "the archival forgot the key"
        );
        assert!(matches!(
            claim_prefix_cache_key(&conn, "c", &agent, "m", None, &scope, None, 30)
                .await
                .unwrap(),
            ClaimOutcome::Unsendable
        ));
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "and the late claim recreated none"
        );

        // A live participant that is not a member of the space.
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "o",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        assert!(matches!(
            claim_prefix_cache_key(&conn, "o", &agent, "m", None, &scope, None, 40)
                .await
                .unwrap(),
            ClaimOutcome::Unsendable
        ));
        assert!(stored_key_bytes(&conn).await.is_empty());
    }

    /// **A claim cannot recreate a key its backend's removal just forgot.** A
    /// turn prepared at a gateway reaches its claim after the gateway was
    /// removed: nothing is stored, and a restore finds no key standing.
    #[tokio::test]
    async fn a_claim_after_its_backend_was_removed_stores_nothing() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "c",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        let agent = list_space_owned_participants(&conn, "c").await.unwrap()[0]
            .id
            .clone();
        set_agent_model(&conn, &agent, "m").await;
        let scope = crate::prefix_cache::CacheScope {
            backend_id: "gateway-2".into(),
            ..cache_scope("d")
        };
        assert!(
            claim_prefix_cache_key(&conn, "c", &agent, "m", None, &scope, None, 10)
                .await
                .unwrap()
                .claimed()
                .is_some(),
            "a live gateway's lineage is keyed (the premise)"
        );
        assert!(matches!(
            remove_backend(
                &conn,
                "gateway-2",
                crate::backends::Removal::HoldingNothing,
                20
            )
            .await
            .unwrap(),
            RemovalOutcome::Removed {
                forgotten_keys: 1,
                ..
            }
        ));
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "the removal forgot it"
        );
        assert!(matches!(
            claim_prefix_cache_key(&conn, "c", &agent, "m", None, &scope, None, 30)
                .await
                .unwrap(),
            ClaimOutcome::Unsendable
        ));
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "the late claim recreated one"
        );
    }

    /// **A claim cannot recreate a key a model change just forgot.** A turn
    /// still running on model A reaches its next round's claim after the
    /// participant was switched to B: nothing is stored, so a return to A
    /// finds no key of A's standing. The same for a per-space override.
    #[tokio::test]
    async fn a_claim_after_its_participants_model_changed_stores_nothing() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "s",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        let agent = list_space_owned_participants(&conn, "s").await.unwrap()[0]
            .id
            .clone();
        set_agent_model(&conn, &agent, "a").await;
        let scope = cache_scope("d");
        let claim = |model: &'static str, now: i64| {
            let (conn, agent, scope) = (conn.clone(), agent.clone(), scope.clone());
            async move {
                claim_prefix_cache_key(&conn, "s", &agent, model, None, &scope, None, now)
                    .await
                    .unwrap()
            }
        };
        assert!(claim("a", 10).await.claimed().is_some(), "the premise");

        // The switch lands between two rounds of a turn on A.
        set_agent_model(&conn, &agent, "b").await;
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "the model change forgot the key"
        );
        assert!(matches!(claim("a", 20).await, ClaimOutcome::Unsendable));
        assert!(
            stored_key_bytes(&conn).await.is_empty(),
            "and the late claim recreated none"
        );
        // A spelling of the same selection is the same model.
        assert!(claim("b", 30).await.claimed().is_some());
        set_agent_model(&conn, &agent, "b@eidola").await;
        assert!(claim("b", 40).await.claimed().is_some());

        // A shared agent overridden in one space answers there with the
        // override, and only there.
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "o",
            None,
            "unlinked",
            1,
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE participant SET scope = 'global', owner_space_id = NULL WHERE id = ?1",
            [Value::Text(agent.clone())],
        )
        .await
        .unwrap();
        for space in ["s", "o"] {
            conn.execute(
                "INSERT INTO space_participant \
                     (space_id, participant_id, participant_scope, role, joined_at) \
                 VALUES (?1, ?2, 'global', 'member', 1)",
                (Value::Text(space.to_string()), Value::Text(agent.clone())),
            )
            .await
            .unwrap();
        }
        conn.execute(
            "UPDATE space_participant SET override_model_ref = 'c' \
             WHERE space_id = 'o' AND participant_id = ?1",
            [Value::Text(agent.clone())],
        )
        .await
        .unwrap();
        let claim_in = |space: &'static str, model: &'static str| {
            let (conn, agent, scope) = (conn.clone(), agent.clone(), scope.clone());
            async move {
                claim_prefix_cache_key(&conn, space, &agent, model, None, &scope, None, 50)
                    .await
                    .unwrap()
            }
        };
        assert!(matches!(claim_in("o", "b").await, ClaimOutcome::Unsendable));
        assert!(claim_in("o", "c").await.claimed().is_some());
        assert!(claim_in("s", "b").await.claimed().is_some());
        assert!(matches!(claim_in("s", "c").await, ClaimOutcome::Unsendable));
    }

    /// The configuration hook's primitive: keys of every other trust domain go,
    /// the current one's stay.
    #[tokio::test]
    async fn only_the_current_trust_domains_keys_survive_a_change() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        for space in ["a", "b"] {
            instantiate_template(
                &conn,
                crate::config::DEFAULT_TEMPLATE_ID,
                space,
                None,
                "unlinked",
                1,
            )
            .await
            .unwrap();
        }
        let agent_a = list_space_owned_participants(&conn, "a").await.unwrap()[0]
            .id
            .clone();
        let agent_b = list_space_owned_participants(&conn, "b").await.unwrap()[0]
            .id
            .clone();
        set_agent_model(&conn, &agent_a, "m").await;
        set_agent_model(&conn, &agent_b, "m").await;
        claim_prefix_cache_key(
            &conn,
            "a",
            &agent_a,
            "m",
            None,
            &cache_scope("old"),
            None,
            10,
        )
        .await
        .unwrap();
        claim_prefix_cache_key(
            &conn,
            "b",
            &agent_b,
            "m",
            None,
            &cache_scope("new"),
            None,
            10,
        )
        .await
        .unwrap();
        begin_write(&conn).await.unwrap();
        assert_eq!(
            forget_cache_keys_outside(&conn, "eidola", "new")
                .await
                .unwrap(),
            1
        );
        conn.execute("COMMIT", ()).await.unwrap();
        let left = prefix_cache_lineages(&conn).await.unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].0, "b");
    }

    async fn list_objects(conn: &Connection) -> Vec<(String, String)> {
        let mut stmt = conn
            .prepare(
                "SELECT type, name FROM sqlite_master \
                 WHERE type IN ('table', 'view', 'index') \
                 AND name NOT LIKE 'sqlite_%' \
                 ORDER BY type, name",
            )
            .await
            .unwrap();
        let mut rows = stmt.query(()).await.unwrap();
        let mut objects = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            objects.push((row.get::<String>(0).unwrap(), row.get::<String>(1).unwrap()));
        }
        objects
    }

    /// Enforcement smoke test — the whole scope-owned design leans on turso
    /// actually enforcing FKs and CHECKs (its default is `foreign_keys = OFF`,
    /// which turns every `REFERENCES` into unenforced documentation). Proves,
    /// under this exact turso build: (a) single-column FK violations error;
    /// (b) composite/tuple FK violations error; (c) MATCH-SIMPLE NULL-skip (a
    /// NULL child column skips the composite FK — must NOT error); (d) CHECK
    /// violations error; (e) `ON UPDATE CASCADE` on a composite FK really
    /// cascades — a parent `(id, scope)` update rewrites the child echo
    /// columns (in-place promotion rests on exactly this).
    /// Also confirms the pragma is load-bearing (default-off lets a dangling
    /// FK through).
    #[tokio::test]
    async fn turso_enforcement_smoke() {
        let db = Builder::new_local(":memory:").build().await.unwrap();

        // --- default (foreign_keys OFF): a dangling single FK is accepted ----
        let off = db.connect().unwrap();
        off.execute_batch(
            "CREATE TABLE p0 (id TEXT PRIMARY KEY);
             CREATE TABLE c0 (id TEXT PRIMARY KEY, p TEXT REFERENCES p0(id));",
        )
        .await
        .unwrap();
        let dangling = off
            .execute("INSERT INTO c0 (id, p) VALUES ('x', 'nope')", ())
            .await;
        assert!(
            dangling.is_ok(),
            "turso default is foreign_keys=OFF — a dangling FK should be \
             accepted without the pragma (proving the pragma is load-bearing); \
             got {dangling:?}"
        );

        // --- foreign_keys ON: enforcement is real -----------------------------
        let conn = db.connect().unwrap();
        conn.execute("PRAGMA foreign_keys = ON", ()).await.unwrap();
        conn.execute_batch(
            "CREATE TABLE parent (id TEXT PRIMARY KEY, scope TEXT NOT NULL);
             CREATE UNIQUE INDEX ux_parent_id_scope ON parent(id, scope);
             CREATE TABLE child_single (
                 id TEXT PRIMARY KEY,
                 parent_id TEXT NOT NULL REFERENCES parent(id));
             CREATE TABLE child_comp (
                 id TEXT PRIMARY KEY,
                 parent_id TEXT,
                 parent_scope TEXT,
                 FOREIGN KEY (parent_id, parent_scope) REFERENCES parent(id, scope));
             CREATE TABLE checked (
                 id TEXT PRIMARY KEY,
                 v TEXT NOT NULL CHECK (v IN ('a', 'b')));",
        )
        .await
        .unwrap();
        conn.execute("INSERT INTO parent (id, scope) VALUES ('p1', 'global')", ())
            .await
            .unwrap();

        // (a) single-column FK
        assert!(
            conn.execute(
                "INSERT INTO child_single (id, parent_id) VALUES ('c1', 'nope')",
                ()
            )
            .await
            .is_err(),
            "(a) single-column FK violation must error under foreign_keys=ON"
        );
        conn.execute(
            "INSERT INTO child_single (id, parent_id) VALUES ('c2', 'p1')",
            (),
        )
        .await
        .expect("(a) a satisfied single FK must be accepted");

        // (b) composite FK — the id exists but the scope doesn't match the
        // (id, scope) tuple, and a wholly-absent id; both must error.
        assert!(
            conn.execute(
                "INSERT INTO child_comp (id, parent_id, parent_scope) VALUES ('cc1', 'p1', 'space')",
                (),
            )
            .await
            .is_err(),
            "(b) composite FK violation (scope mismatch) must error"
        );
        assert!(
            conn.execute(
                "INSERT INTO child_comp (id, parent_id, parent_scope) VALUES ('cc2', 'nope', 'global')",
                (),
            )
            .await
            .is_err(),
            "(b) composite FK violation (missing id) must error"
        );
        conn.execute(
            "INSERT INTO child_comp (id, parent_id, parent_scope) VALUES ('cc3', 'p1', 'global')",
            (),
        )
        .await
        .expect("(b) a satisfied composite FK must be accepted");

        // (c) MATCH SIMPLE NULL-skip: either NULL half skips the composite FK.
        conn.execute(
            "INSERT INTO child_comp (id, parent_id, parent_scope) VALUES ('cc4', NULL, 'global')",
            (),
        )
        .await
        .expect("(c) NULL parent_id must skip the composite FK (MATCH SIMPLE)");
        conn.execute(
            "INSERT INTO child_comp (id, parent_id, parent_scope) VALUES ('cc5', 'nope', NULL)",
            (),
        )
        .await
        .expect("(c) NULL parent_scope must skip the composite FK (MATCH SIMPLE)");

        // (d) CHECK
        assert!(
            conn.execute("INSERT INTO checked (id, v) VALUES ('k1', 'z')", ())
                .await
                .is_err(),
            "(d) CHECK violation must error"
        );
        conn.execute("INSERT INTO checked (id, v) VALUES ('k2', 'a')", ())
            .await
            .expect("(d) a satisfied CHECK must be accepted");

        // (e) ON UPDATE CASCADE on a composite FK. Promotion shares an agent
        // in place — the same participant row flips scope 'space' → 'global' —
        // and the pinned echo on every past `action` (and `memory_block`) must
        // follow declaratively rather than by an app-layer rewrite. Prove the
        // cascade fires on the *scope* half of the tuple, which is the half
        // promotion mutates.
        conn.execute_batch(
            "CREATE TABLE child_cascade (
                 id TEXT PRIMARY KEY,
                 parent_id TEXT NOT NULL,
                 parent_scope TEXT NOT NULL,
                 FOREIGN KEY (parent_id, parent_scope) REFERENCES parent (id, scope)
                     ON UPDATE CASCADE);",
        )
        .await
        .unwrap();
        conn.execute("INSERT INTO parent (id, scope) VALUES ('p2', 'space')", ())
            .await
            .unwrap();
        conn.execute(
            "INSERT INTO child_cascade (id, parent_id, parent_scope) VALUES ('e1', 'p2', 'space')",
            (),
        )
        .await
        .unwrap();
        // A second child on a DIFFERENT parent, to prove the cascade is scoped
        // to the updated row rather than blanket-rewriting the column.
        conn.execute(
            "INSERT INTO child_cascade (id, parent_id, parent_scope) VALUES ('e2', 'p1', 'global')",
            (),
        )
        .await
        .unwrap();
        conn.execute("UPDATE parent SET scope = 'global' WHERE id = 'p2'", ())
            .await
            .expect("(e) the parent scope update itself must succeed");

        let mut stmt = conn
            .prepare("SELECT id, parent_scope FROM child_cascade ORDER BY id")
            .await
            .unwrap();
        let mut rows = stmt.query(()).await.unwrap();
        let mut seen: Vec<(String, String)> = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            seen.push((row.get::<String>(0).unwrap(), row.get::<String>(1).unwrap()));
        }
        assert_eq!(
            seen,
            vec![
                ("e1".to_string(), "global".to_string()),
                ("e2".to_string(), "global".to_string()),
            ],
            "(e) ON UPDATE CASCADE must rewrite the echo of the updated parent \
             ('e1' space → global) and leave every other child alone"
        );
    }

    /// The idiom `insert_action` / `insert_memory_block` rely on to make a
    /// stale scope echo unrepresentable: a scalar subquery inside `VALUES`,
    /// reading the parent's *current* scope in the same statement as the
    /// insert. Pins two properties of this turso build — the subquery is
    /// supported and yields the live value, and an unknown parent yields NULL
    /// into a `NOT NULL` column, i.e. a loud error rather than a NULL echo
    /// that MATCH SIMPLE would silently skip.
    #[tokio::test]
    async fn a_scope_echo_can_be_derived_inside_the_insert() {
        let db = Builder::new_local(":memory:").build().await.unwrap();
        let conn = db.connect().unwrap();
        conn.execute("PRAGMA foreign_keys = ON", ()).await.unwrap();
        conn.execute_batch(
            "CREATE TABLE p (id TEXT PRIMARY KEY, scope TEXT NOT NULL);
             CREATE UNIQUE INDEX ux ON p(id, scope);
             CREATE TABLE c (id TEXT PRIMARY KEY, pid TEXT NOT NULL, pscope TEXT NOT NULL,
                 FOREIGN KEY (pid, pscope) REFERENCES p(id, scope) ON UPDATE CASCADE);",
        )
        .await
        .unwrap();
        conn.execute("INSERT INTO p VALUES ('p1', 'space')", ())
            .await
            .unwrap();
        conn.execute(
            "INSERT INTO c (id, pid, pscope) VALUES (?1, ?2, (SELECT scope FROM p WHERE id = ?2))",
            (Value::Text("c1".into()), Value::Text("p1".into())),
        )
        .await
        .expect("subquery in VALUES must work");
        let mut stmt = conn
            .prepare("SELECT pscope FROM c WHERE id = 'c1'")
            .await
            .unwrap();
        let mut rows = stmt.query(()).await.unwrap();
        assert_eq!(
            rows.next()
                .await
                .unwrap()
                .unwrap()
                .get::<String>(0)
                .unwrap(),
            "space"
        );
        // A missing parent yields NULL -> NOT NULL violation, i.e. a loud error.
        let missing = conn.execute(
            "INSERT INTO c (id, pid, pscope) VALUES (?1, ?2, (SELECT scope FROM p WHERE id = ?2))",
            (Value::Text("c2".into()), Value::Text("nope".into())),
        ).await;
        assert!(
            missing.is_err(),
            "a missing participant must error, not insert NULL: {missing:?}"
        );
    }

    #[tokio::test]
    async fn fresh_install_creates_tables() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();

        assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);

        let objects = list_objects(&conn).await;
        let table_names: Vec<&str> = objects
            .iter()
            .filter(|(t, _)| t == "table")
            .map(|(_, n)| n.as_str())
            .collect();
        assert!(table_names.contains(&"issuer_key"));
        assert!(table_names.contains(&"pre_credential"));
        assert!(table_names.contains(&"credential"));
        assert!(table_names.contains(&"provider"));
        assert!(table_names.contains(&"attestation"));
        assert!(table_names.contains(&"connection"));
        assert!(table_names.contains(&"participant"));
        assert!(table_names.contains(&"space"));
        assert!(table_names.contains(&"action"));
        assert!(table_names.contains(&"content_block"));
        assert!(table_names.contains(&"request"));
    }

    #[tokio::test]
    async fn initialize_is_idempotent() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        initialize(&conn).await.unwrap();
        assert_eq!(get_user_version(&conn).await.unwrap(), LATEST_VERSION);
    }

    /// **A sub-space's anchor is a post in its parent, and the schema says so.**
    /// `parent_action_id` alone only proves the row exists; the compound FK
    /// `(parent_action_id, parent_space_id) → action(id, space_id)` is what
    /// makes "an action from somewhere else" unrepresentable.
    #[tokio::test]
    async fn a_subspace_anchor_must_belong_to_its_parent() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let author = ensure_participant(&conn, ParticipantKind::Agent, "Navigator", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "here", None, "unlinked", 1_000)
            .await
            .unwrap();
        insert_space(&conn, "elsewhere", None, "unlinked", 1_000)
            .await
            .unwrap();
        let here_post = add_user_action(&conn, "here", &author, "in the parent", 2_000).await;
        let else_post = add_user_action(&conn, "elsewhere", &author, "somewhere else", 2_000).await;

        conn.execute(
            "INSERT INTO space (id, parent_space_id, parent_action_id, linkability, created_at) \
             VALUES ('ok', 'here', ?1, 'unlinked', 3_000)",
            (Value::Text(here_post.clone()),),
        )
        .await
        .expect("an anchor in the named parent must be accepted");

        let mismatch = conn
            .execute(
                "INSERT INTO space (id, parent_space_id, parent_action_id, linkability, created_at) \
                 VALUES ('bad', 'here', ?1, 'unlinked', 3_000)",
                (Value::Text(else_post),),
            )
            .await;
        assert!(
            mismatch.is_err(),
            "an anchor that lives in another conversation must be refused: {mismatch:?}"
        );
    }

    async fn add_user_action(
        conn: &Connection,
        space_id: &str,
        participant_id: &str,
        text: &str,
        created_at: i64,
    ) -> String {
        let action_id = uuid::Uuid::now_v7().to_string();
        insert_action(
            conn,
            &ActionEntry {
                id: action_id.clone(),
                item_id: uuid::Uuid::now_v7().to_string(),
                ..ActionEntry::new(
                    ActionType::UserInput,
                    space_id.to_string(),
                    participant_id.to_string(),
                    created_at,
                )
            },
        )
        .await
        .unwrap();
        insert_text_content_block(
            conn,
            &uuid::Uuid::now_v7().to_string(),
            &action_id,
            0,
            "text",
            text,
        )
        .await
        .unwrap();
        action_id
    }

    /// **The room's last word is the last one committed**, which is the whole
    /// of what the delegation driver's lifecycle stands on: *is there work
    /// outstanding* is "has the owner quoted the room's last word back to the
    /// parent", so choosing the wrong post as the last word answers the
    /// question about somebody else's post.
    ///
    /// Staged as it actually happens: a reader's post into a watched room is
    /// stamped (`now_ms()`, above the writer's own transaction) before a
    /// driven reply that commits first, so it is *older* by `created_at` and
    /// *newer* by commit. Ordered by the clock, the tail is the driven reply —
    /// which the owner has already quoted — so the room reads as reported and
    /// retires holding a post nobody answered, and the rearmed pass reads the
    /// same wrong tail and exits again.
    #[tokio::test]
    async fn the_rooms_last_word_is_the_last_committed_not_the_last_stamped() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        let owner = ensure_participant(&conn, ParticipantKind::Agent, "Navigator", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "parent", None, "unlinked", 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();

        // The room's driven reply, and the owner's report in the parent
        // quoting it — the room is settled on that word.
        let driven = add_user_action(&conn, "room", &owner, "the helper's answer", 9_000).await;
        let report = add_user_action(&conn, "parent", &owner, "reporting back", 9_500).await;
        insert_reference_antecedent(&conn, &report, &driven, 1, None, None, None, None, None)
            .await
            .unwrap();
        assert!(
            has_reference_from(&conn, "parent", &owner, &driven)
                .await
                .unwrap(),
            "the driven reply is the word the parent has"
        );

        // The reader's post: stamped before that reply, committed after it.
        let watched = add_user_action(&conn, "room", &user, "but what about Friday?", 8_000).await;

        assert_eq!(
            last_action_in_space(&conn, "room")
                .await
                .unwrap()
                .as_deref(),
            Some(watched.as_str()),
            "the last word is the post that landed last, not the one stamped last"
        );
        assert!(
            !has_reference_from(&conn, "parent", &owner, &watched)
                .await
                .unwrap(),
            "and it has not been reported — so the rearmed pass has work to do \
             rather than reading a settled room and exiting"
        );
    }

    /// **A regenerated report is still the owner's quote.** Settlement asks
    /// whether the owner has quoted the room's last word, and a successful
    /// regeneration can change the tip's author (`TurnSelector::Model` mints
    /// when no seated member matches) while carrying the edges forward. Asking
    /// the tip's `participant_id` would treat that re-wording as somebody
    /// else's quote. The origin generation is who opened the item; a fresh
    /// quote by anyone else is a different item and still does not settle.
    #[tokio::test]
    async fn a_report_is_recognized_by_its_original_author() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let owner = ensure_participant(&conn, ParticipantKind::Agent, "Navigator", None, 1_000)
            .await
            .unwrap();
        let other = ensure_participant(&conn, ParticipantKind::Agent, "Scribe", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "parent", None, "unlinked", 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();

        let driven = add_user_action(&conn, "room", &owner, "the helper's answer", 9_000).await;
        let item = uuid::Uuid::now_v7().to_string();
        let origin = add_report(
            &conn,
            "parent",
            &owner,
            &item,
            None,
            &driven,
            "reporting back",
            9_500,
        )
        .await;
        assert!(
            has_reference_from(&conn, "parent", &owner, &driven)
                .await
                .unwrap(),
            "the owner's report settles the room"
        );

        // A regeneration by someone else — the current generation's author is
        // not the owner, but the item's origin still is, and the edges
        // travelled with it.
        let _tip = add_report(
            &conn,
            "parent",
            &other,
            &item,
            Some(&origin),
            &driven,
            "re-worded",
            10_000,
        )
        .await;
        assert!(
            has_reference_from(&conn, "parent", &owner, &driven)
                .await
                .unwrap(),
            "a regenerated report is still the owner's quote"
        );

        // A fresh quote by someone else is a different item, not a
        // regeneration of the owner's report.
        let elsewhere = add_user_action(&conn, "room", &owner, "another finding", 9_100).await;
        let stranger = add_user_action(&conn, "parent", &other, "quoting too", 10_500).await;
        insert_reference_antecedent(
            &conn, &stranger, &elsewhere, 1, None, None, None, None, None,
        )
        .await
        .unwrap();
        assert!(
            !has_reference_from(&conn, "parent", &owner, &elsewhere)
                .await
                .unwrap(),
            "somebody else's quote does not settle the room"
        );
    }

    /// **An answer regenerated under a new author is still the owner's
    /// answer.** `last_reply_by_participant` is where a report attaches, and
    /// asking the tip's `participant_id` would miss a successful regeneration
    /// that minted a new agent — the wait would run out to grace and the
    /// report would land on the anchor as a sibling of a word the parent
    /// already shows. The origin generation is who opened the item; the tip
    /// is what the parent shows.
    #[tokio::test]
    async fn an_answer_is_recognized_by_its_original_author() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let owner = ensure_participant(&conn, ParticipantKind::Agent, "Navigator", None, 1_000)
            .await
            .unwrap();
        let other = ensure_participant(&conn, ParticipantKind::Agent, "Scribe", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "parent", None, "unlinked", 1_000)
            .await
            .unwrap();
        let asked = add_user_action(&conn, "parent", &owner, "what about Friday?", 2_000).await;
        let item = uuid::Uuid::now_v7().to_string();
        let origin = add_reply(
            &conn,
            "parent",
            &owner,
            &item,
            None,
            &asked,
            "Friday looks clear",
            3_000,
        )
        .await;
        assert_eq!(
            last_reply_by_participant(&conn, "parent", &owner, &asked, None)
                .await
                .unwrap()
                .as_deref(),
            Some(origin.as_str()),
            "the owner's own answer"
        );

        let tip = add_reply(
            &conn,
            "parent",
            &other,
            &item,
            Some(&origin),
            &asked,
            "Friday looks clear, re-worded",
            4_000,
        )
        .await;
        assert_eq!(
            last_reply_by_participant(&conn, "parent", &owner, &asked, None)
                .await
                .unwrap()
                .as_deref(),
            Some(tip.as_str()),
            "a regenerated answer is still the owner's reply"
        );
        assert_eq!(
            last_post_by_participant(&conn, "parent", &owner)
                .await
                .unwrap()
                .as_deref(),
            Some(tip.as_str()),
            "and still their last word"
        );
        assert_eq!(
            visible_tip_of_action(&conn, &origin)
                .await
                .unwrap()
                .as_deref(),
            Some(tip.as_str()),
            "a queued origin remaps to the wording the parent shows"
        );
        assert_eq!(
            visible_tip_of_action(&conn, &tip).await.unwrap().as_deref(),
            Some(tip.as_str()),
            "and a current tip remaps to itself"
        );
    }

    #[allow(clippy::too_many_arguments)]
    async fn add_reply(
        conn: &Connection,
        space_id: &str,
        participant_id: &str,
        item_id: &str,
        supersedes: Option<&str>,
        antecedent: &str,
        text: &str,
        created_at: i64,
    ) -> String {
        let action_id = uuid::Uuid::now_v7().to_string();
        insert_action(
            conn,
            &ActionEntry {
                id: action_id.clone(),
                item_id: item_id.to_string(),
                supersedes_action_id: supersedes.map(str::to_string),
                ..ActionEntry::new(
                    ActionType::Inference,
                    space_id.to_string(),
                    participant_id.to_string(),
                    created_at,
                )
            },
        )
        .await
        .unwrap();
        insert_text_content_block(
            conn,
            &uuid::Uuid::now_v7().to_string(),
            &action_id,
            0,
            "text",
            text,
        )
        .await
        .unwrap();
        insert_action_antecedent(conn, &action_id, antecedent, 0, "reply")
            .await
            .unwrap();
        action_id
    }

    #[allow(clippy::too_many_arguments)]
    async fn add_report(
        conn: &Connection,
        space_id: &str,
        participant_id: &str,
        item_id: &str,
        supersedes: Option<&str>,
        quoted: &str,
        text: &str,
        created_at: i64,
    ) -> String {
        let action_id = uuid::Uuid::now_v7().to_string();
        insert_action(
            conn,
            &ActionEntry {
                id: action_id.clone(),
                item_id: item_id.to_string(),
                supersedes_action_id: supersedes.map(str::to_string),
                ..ActionEntry::new(
                    ActionType::Inference,
                    space_id.to_string(),
                    participant_id.to_string(),
                    created_at,
                )
            },
        )
        .await
        .unwrap();
        insert_text_content_block(
            conn,
            &uuid::Uuid::now_v7().to_string(),
            &action_id,
            0,
            "text",
            text,
        )
        .await
        .unwrap();
        insert_reference_antecedent(conn, &action_id, quoted, 1, None, None, None, None, None)
            .await
            .unwrap();
        action_id
    }

    /// **A post is written whole or not at all.** Its action row, its words,
    /// its place in the thread and its quotations were separate autocommitted
    /// statements, so for as long as the tail of them took, the post existed
    /// and said nothing — a state every reader keyed on the action could see
    /// and the sub-space driver's refill would *act* on, planning and billing a
    /// turn against an empty post. One transaction is what makes the post one
    /// event; the fragment is then not a state anything can observe, which is
    /// the only way to hold a reader to it.
    #[tokio::test]
    async fn a_post_is_written_whole_or_not_at_all() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();
        let first = add_user_action(&conn, "room", &user, "the ask", 2_000).await;

        // A post whose *last* write cannot land: the reference edge names an
        // action that does not exist, which the foreign key refuses. Everything
        // before it — the action, its text, the title, the reply edge — is
        // already written when that happens.
        let doomed = uuid::Uuid::now_v7().to_string();
        let err = post_tx(
            &conn,
            &PostPlan {
                space_id: "room",
                participant_id: &user,
                action_id: &doomed,
                item_id: &uuid::Uuid::now_v7().to_string(),
                text: "about that",
                auto_title: Some("A title it must not keep"),
                reply_to: Some(&first),
                references: &[crate::ReferenceSpec {
                    antecedent_action_id: "no-such-action".into(),
                    content_block_id: None,
                    range_start: None,
                    range_end: None,
                    annotation: None,
                }],
                join_author: false,
                draft: None,
                created_at: 3_000,
            },
        )
        .await
        .expect_err("a reference to an action that does not exist cannot be written");
        assert!(matches!(err, AppError::Database { .. }), "{err:?}");

        assert_eq!(
            space_action_ids(&conn, "room").await.unwrap(),
            vec![first.clone()],
            "the half-written post is gone entirely — no action for a reader to find"
        );
        assert!(
            first_content_block(&conn, &doomed).await.unwrap().is_none(),
            "and no orphaned text block"
        );
        assert!(
            get_space(&conn, "room")
                .await
                .unwrap()
                .unwrap()
                .title
                .is_none(),
            "and no title from a post that was never written"
        );

        // The same post, written whole: everything arrives together.
        let good = uuid::Uuid::now_v7().to_string();
        assert!(
            post_tx(
                &conn,
                &PostPlan {
                    space_id: "room",
                    participant_id: &user,
                    action_id: &good,
                    item_id: &uuid::Uuid::now_v7().to_string(),
                    text: "about that",
                    auto_title: Some("Named by its first post"),
                    reply_to: Some(&first),
                    references: &[],
                    join_author: false,
                    draft: None,
                    created_at: 4_000,
                },
            )
            .await
            .unwrap()
            .auto_titled,
            "the space took the title"
        );
        assert!(
            first_content_block(&conn, &good)
                .await
                .unwrap()
                .is_some_and(|(_, text)| text.as_deref() == Some("about that")),
            "the words are there the moment the action is"
        );
        assert_eq!(
            reply_antecedent(&conn, &good).await.unwrap().as_deref(),
            Some(first.as_str()),
            "and so is its place in the thread"
        );
    }

    /// **An edit lands whole or not at all — and an edit is the sharper case.**
    /// Its new row *supersedes* the tip the moment it lands, so written as
    /// separate autocommitted statements the item's **current** generation
    /// said nothing for as long as the tail of writes took — the same window
    /// [`a_post_is_written_whole_or_not_at_all`] closes, opened over a post
    /// that already had words.
    #[tokio::test]
    async fn an_edit_lands_whole_or_not_at_all() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();
        let first = add_user_action(&conn, "room", &user, "the ask", 2_000).await;
        let (item_id, _) = action_item_and_space(&conn, &first).await.unwrap().unwrap();

        // An edit whose *last* write cannot land: a replicated reference names
        // an action that does not exist, which the foreign key refuses. The
        // new generation and its text are already written when that happens.
        let doomed = uuid::Uuid::now_v7().to_string();
        let err = edit_post_tx(
            &conn,
            &EditPostPlan {
                space_id: "room",
                participant_id: &user,
                action_id: &doomed,
                item_id: &item_id,
                supersedes_action_id: &first,
                text: "about that",
                reply_to: None,
                references: &[ReferenceEdgeRow {
                    ordinal: 1,
                    antecedent_action_id: "no-such-action".into(),
                    content_block_id: None,
                    range_start: None,
                    range_end: None,
                    annotation: None,
                    delegation_end: None,
                    block_text: None,
                    antecedent_action_type: ActionType::UserInput,
                    antecedent_author_label: "User".into(),
                    block_type: None,
                }],
                created_at: 3_000,
            },
        )
        .await
        .expect_err("a reference to an action that does not exist cannot be written");
        assert!(matches!(err, AppError::Database { .. }), "{err:?}");

        assert_eq!(
            current_tip_of_item(&conn, "room", &item_id).await.unwrap(),
            Some(first.clone()),
            "the tip is untouched — no current generation with no words"
        );
        assert!(
            first_content_block(&conn, &doomed).await.unwrap().is_none(),
            "and no orphaned text block"
        );

        // The same edit, written whole: the tip moves in one event.
        let good = uuid::Uuid::now_v7().to_string();
        edit_post_tx(
            &conn,
            &EditPostPlan {
                space_id: "room",
                participant_id: &user,
                action_id: &good,
                item_id: &item_id,
                supersedes_action_id: &first,
                text: "about that",
                reply_to: None,
                references: &[ReferenceEdgeRow {
                    ordinal: 2,
                    antecedent_action_id: first.clone(),
                    content_block_id: None,
                    range_start: None,
                    range_end: None,
                    annotation: Some("a note".into()),
                    delegation_end: Some(DelegationEnd::Concluded { truncated: true }),
                    block_text: None,
                    antecedent_action_type: ActionType::UserInput,
                    antecedent_author_label: "User".into(),
                    block_type: None,
                }],
                created_at: 3_000,
            },
        )
        .await
        .expect("a valid edit lands");
        assert_eq!(
            current_tip_of_item(&conn, "room", &item_id).await.unwrap(),
            Some(good.clone()),
            "the edit is the current generation, words and all"
        );
        let carried = reference_antecedents(&conn, &good).await.unwrap();
        assert_eq!(carried.len(), 1);
        assert_eq!(carried[0].ordinal, 2);
        assert_eq!(carried[0].annotation.as_deref(), Some("a note"));
        assert_eq!(
            carried[0].delegation_end,
            Some(DelegationEnd::Concluded { truncated: true })
        );
    }

    /// **The refill serves an arrival's current words, once.** An arrival
    /// edited before the refill runs is one post, not two: returning both
    /// generations puts both on the walk's frontier, and the walk plans and
    /// bills a turn against wording its author already replaced — then quotes
    /// the retraction into the report beside the edit.
    #[tokio::test]
    async fn the_refill_serves_only_current_generations() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();
        let boundary = action_watermark(&conn).await.unwrap();

        // A post arrives after the boundary and is edited before the refill.
        let orig = add_user_action(&conn, "room", &user, "first wording", 2_000).await;
        let (item_id, _) = action_item_and_space(&conn, &orig).await.unwrap().unwrap();
        let edit = uuid::Uuid::now_v7().to_string();
        edit_post_tx(
            &conn,
            &EditPostPlan {
                space_id: "room",
                participant_id: &user,
                action_id: &edit,
                item_id: &item_id,
                supersedes_action_id: &orig,
                text: "second wording",
                reply_to: None,
                references: &[],
                created_at: 3_000,
            },
        )
        .await
        .unwrap();

        assert_eq!(
            posts_in_space_since(&conn, "room", boundary).await.unwrap(),
            vec![edit],
            "one arrival, its current words — not the retraction beside them"
        );
    }

    /// **The room's last word is the last word the transcript shows.** A
    /// failed regeneration leaves a current hidden tip; without the
    /// `item_current` join the *superseded* generation — still the highest
    /// matching `rowid` — would come back as the tail, and the driver would
    /// walk from, reply beneath, and quote a wording the room no longer
    /// shows. And the budget meter must not charge that failure: the
    /// terminal-status filter keeps "a failed turn is uncounted" true of the
    /// `error` generations a profile may hold.
    #[tokio::test]
    async fn a_hidden_tip_is_neither_the_tail_nor_a_spent_turn() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();
        let first = add_user_action(&conn, "room", &user, "the ask", 2_000).await;
        let second = add_user_action(&conn, "room", &user, "the answer", 3_000).await;
        assert_eq!(
            last_action_in_space(&conn, "room").await.unwrap(),
            Some(second.clone())
        );
        let turns_before = turns_taken_in_space(&conn, "room").await.unwrap();

        // A failed regeneration of the newest post: a current, hidden tip.
        let (item_id, _) = action_item_and_space(&conn, &second)
            .await
            .unwrap()
            .unwrap();
        insert_action(
            &conn,
            &ActionEntry {
                id: uuid::Uuid::now_v7().to_string(),
                item_id,
                supersedes_action_id: Some(second),
                status: ActionStatus::Error,
                ..ActionEntry::new(
                    ActionType::Inference,
                    "room".to_string(),
                    user.clone(),
                    4_000,
                )
            },
        )
        .await
        .unwrap();

        assert_eq!(
            last_action_in_space(&conn, "room").await.unwrap(),
            Some(first),
            "the tail falls back to the newest visible post, not the superseded wording"
        );
        assert_eq!(
            turns_taken_in_space(&conn, "room").await.unwrap(),
            turns_before,
            "and the failure spends nothing against the budget"
        );
    }

    /// **The walk boundary is commit order, and a clock cannot stand in for
    /// it.** Every writer in this crate samples `now_ms()` above its own
    /// transaction — `Inner::post` takes it before several awaited validations
    /// — so a post's `created_at` can predate a reader that its commit
    /// postdates. A refill that asked "written at or after my start time" then
    /// missed exactly the posts that raced it, and missing one is a loss: the
    /// walk drives on, its own newer answer becomes the room's last word, the
    /// report settles the room on that word, and the unserved post sits in a
    /// room that reads as reported.
    #[tokio::test]
    async fn the_refill_boundary_is_commit_order_not_the_writers_clock() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "room", None, "unlinked", 1_000)
            .await
            .unwrap();
        let early = add_user_action(&conn, "room", &user, "before the walk", 5_000).await;

        // The walk opens here.
        let since = action_watermark(&conn).await.unwrap();
        assert!(since > 0, "the mark names a row that exists");

        // A post whose author stamped it *before* the walk opened and whose
        // insert lands after — the interleaving `Inner::post` makes reachable
        // by sampling its clock above its awaits.
        let raced =
            add_user_action(&conn, "room", &user, "stamped early, landed late", 4_000).await;
        // And an ordinary one after it.
        let later = add_user_action(&conn, "room", &user, "plainly later", 9_000).await;

        let arrived = posts_in_space_since(&conn, "room", since).await.unwrap();
        assert_eq!(
            arrived,
            vec![raced.clone(), later.clone()],
            "both arrivals are served, in the order they were committed"
        );
        assert!(
            !arrived.contains(&early),
            "and what was already in front of the walk is not served twice"
        );

        // The mark moves with the writes, so a second walk opening now sees
        // nothing outstanding.
        let next = action_watermark(&conn).await.unwrap();
        assert!(next > since);
        assert!(
            posts_in_space_since(&conn, "room", next)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn list_spaces_reports_activity_and_excludes_archived() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();

        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();

        // Space A: titled, two actions (latest at t=3000).
        insert_space(&conn, "space-a", Some("Alpha"), "unlinked", 1_000)
            .await
            .unwrap();
        add_user_action(&conn, "space-a", &user, "first question", 2_000).await;
        add_user_action(&conn, "space-a", &user, "follow-up", 3_000).await;

        // Space B: untitled, one action, more recent activity.
        insert_space(&conn, "space-b", None, "unlinked", 1_500)
            .await
            .unwrap();
        add_user_action(&conn, "space-b", &user, "what is a monad?", 4_000).await;

        // Space C: empty (no actions yet).
        insert_space(&conn, "space-c", None, "unlinked", 5_000)
            .await
            .unwrap();

        // Space D: archived.
        insert_space(&conn, "space-d", Some("Old"), "unlinked", 500)
            .await
            .unwrap();
        assert_eq!(
            archive_space_tx(&conn, "space-d", 6_000).await.unwrap(),
            vec!["space-d".to_string()]
        );

        let rows = list_spaces(&conn, false).await.unwrap();
        let ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        // Ordered by last activity, most recent first; archived excluded.
        assert_eq!(ids, vec!["space-c", "space-b", "space-a"]);

        let a = rows.iter().find(|r| r.id == "space-a").unwrap();
        assert_eq!(a.title.as_deref(), Some("Alpha"));
        assert_eq!(a.last_activity_at, 3_000);
        assert_eq!(a.message_count, 2);
        assert!(a.archived_at.is_none());

        let b = rows.iter().find(|r| r.id == "space-b").unwrap();
        assert!(b.title.is_none());
        assert_eq!(b.last_activity_at, 4_000);
        assert_eq!(b.message_count, 1);

        // Empty space falls back to its own created_at.
        let c = rows.iter().find(|r| r.id == "space-c").unwrap();
        assert_eq!(c.last_activity_at, 5_000);
        assert_eq!(c.message_count, 0);

        // include_archived = true brings the archived space back.
        let all = list_spaces(&conn, true).await.unwrap();
        assert_eq!(all.len(), 4);
        let d = all.iter().find(|r| r.id == "space-d").unwrap();
        assert_eq!(d.archived_at, Some(6_000));

        // Snippet source: first user text in the space.
        assert_eq!(
            first_user_text(&conn, "space-a").await.unwrap().as_deref(),
            Some("first question")
        );
        assert_eq!(
            first_user_text(&conn, "space-b").await.unwrap().as_deref(),
            Some("what is a monad?")
        );
        assert_eq!(first_user_text(&conn, "space-c").await.unwrap(), None);
    }

    #[tokio::test]
    async fn get_space_tree_data_resolves_tips_filters_trace_and_returns_edges() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();

        let user = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        let agent = ensure_participant(&conn, ParticipantKind::Agent, "kimi", None, 1_000)
            .await
            .unwrap();

        insert_space(&conn, "space-t", None, "unlinked", 1_000)
            .await
            .unwrap();

        #[allow(clippy::too_many_arguments)]
        async fn mk(
            conn: &Connection,
            id: &str,
            participant: &str,
            item: &str,
            supersedes: Option<&str>,
            ty: &str,
            model: Option<&str>,
            credits: Option<i64>,
            at: i64,
        ) {
            insert_action(
                conn,
                &ActionEntry {
                    id: id.to_string(),
                    item_id: item.to_string(),
                    supersedes_action_id: supersedes.map(String::from),
                    generation: model.map(|m| Generation {
                        model: m.to_string(),
                        credits_consumed: credits,
                        ..Generation::default()
                    }),
                    ..ActionEntry::new(
                        ActionType::parse(ty).unwrap(),
                        "space-t".to_string(),
                        participant.to_string(),
                        at,
                    )
                },
            )
            .await
            .unwrap();
        }

        // u1 (gen0) -> i1 (reply) -> then edit u1 to u1b (gen1, supersedes u1).
        mk(&conn, "u1", &user, "iu1", None, "user_input", None, None, 1).await;
        insert_text_content_block(&conn, "cb-u1", "u1", 0, "text", "first")
            .await
            .unwrap();
        mk(
            &conn,
            "i1",
            &agent,
            "ii1",
            None,
            "inference",
            Some("kimi"),
            Some(700),
            2,
        )
        .await;
        insert_text_content_block(&conn, "cb-i1", "i1", 0, "text", "answer")
            .await
            .unwrap();
        insert_action_antecedent(&conn, "i1", "u1", 0, "reply")
            .await
            .unwrap();
        // Edit: u1b supersedes u1, replicating the (absent) reply edge.
        mk(
            &conn,
            "u1b",
            &user,
            "iu1",
            Some("u1"),
            "user_input",
            None,
            None,
            3,
        )
        .await;
        insert_text_content_block(&conn, "cb-u1b", "u1b", 0, "text", "edited")
            .await
            .unwrap();
        // A reference edge from the edited post.
        conn.execute(
            "INSERT INTO action_antecedent \
             (action_id, antecedent_action_id, ordinal, relation, range_start, range_end, annotation) \
             VALUES ('u1b', 'i1', 1, 'reference', 0, 6, 'quoting')",
            (),
        )
        .await
        .unwrap();
        // A trace action (request) that must NOT render as a post.
        mk(&conn, "req1", &user, "ireq", None, "request", None, None, 4).await;

        let data = get_space_tree_data(&conn, "space-t").await.unwrap();

        // Tips only: u1b (not the superseded u1) and i1. No trace action.
        // Ordered by **item origin** (iu1 born at t=1, ii1 at t=2), not the
        // tip's own created_at (u1b at t=3) — the edited post keeps its place.
        let ids: Vec<&str> = data.actions.iter().map(|a| a.action_id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["u1b", "i1"],
            "edited item must keep its origin position, not jump to the end"
        );

        let u1b = data.actions.iter().find(|a| a.action_id == "u1b").unwrap();
        assert_eq!(u1b.item_id, "iu1");
        assert_eq!(
            u1b.generation, 1,
            "tip of a once-edited item is generation 1"
        );
        assert_eq!(u1b.participant_kind, ParticipantKind::Human);

        let i1 = data.actions.iter().find(|a| a.action_id == "i1").unwrap();
        assert_eq!(i1.generation, 0);
        assert_eq!(i1.participant_kind, ParticipantKind::Agent);
        assert_eq!(i1.model.as_deref(), Some("kimi"));
        assert_eq!(i1.credits_consumed, Some(700));

        // Blocks come back only for the tip actions.
        let block_actions: Vec<&str> = data.blocks.iter().map(|b| b.action_id.as_str()).collect();
        assert!(block_actions.contains(&"u1b"));
        assert!(block_actions.contains(&"i1"));
        assert!(!block_actions.contains(&"u1"), "superseded gen excluded");

        // Edges: i1's reply -> u1 (raw, now non-tip), resolved through item
        // identity to u1b (iu1's current tip) — causality keeps the concrete
        // generation, threading follows the item. And u1b's reference -> i1.
        let reply: Vec<_> = data
            .edges
            .iter()
            .filter(|e| e.relation == "reply")
            .collect();
        assert_eq!(reply.len(), 1);
        assert_eq!(reply[0].action_id, "i1");
        assert_eq!(reply[0].antecedent_action_id, "u1");
        assert_eq!(
            reply[0].antecedent_current_action_id.as_deref(),
            Some("u1b"),
            "a reply to a superseded generation resolves to the item's tip"
        );
        let refs: Vec<_> = data
            .edges
            .iter()
            .filter(|e| e.relation == "reference")
            .collect();
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].action_id, "u1b");
        assert_eq!(refs[0].range_end, Some(6));
        assert_eq!(refs[0].annotation.as_deref(), Some("quoting"));
        assert_eq!(
            refs[0].antecedent_current_action_id.as_deref(),
            Some("i1"),
            "an un-superseded target resolves to itself"
        );
    }

    #[tokio::test]
    async fn revision_chains_are_space_scoped_and_ignore_wall_clock_order() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        for space in ["one", "two"] {
            insert_space(&conn, space, None, "unlinked", 0)
                .await
                .unwrap();
        }
        // The clock moves backwards; tied timestamps also sort opposite to the
        // chain. A different space deliberately reuses the logical item id.
        for (id, space, item, prior, time) in [
            ("root", "one", "shared-item", None, 2_000),
            ("middle", "one", "shared-item", Some("root"), 1_000),
            ("current", "one", "shared-item", Some("middle"), 1_000),
            ("other-space", "two", "shared-item", None, 500),
            ("earlier-post", "one", "other-item", None, 1_500),
        ] {
            conn.execute(
                "INSERT INTO action (id, space_id, participant_id, participant_scope, \
                 item_id, supersedes_action_id, supersedes_item_id, action_type, created_at) \
                 VALUES (?1, ?2, ?3, 'global', ?4, ?5, ?6, 'user_input', ?7)",
                (
                    id,
                    space,
                    HUMAN_PARTICIPANT_ID,
                    item,
                    prior,
                    prior.map(|_| item),
                    time,
                ),
            )
            .await
            .unwrap();
        }
        let tree = get_space_tree_data(&conn, "one").await.unwrap();
        assert_eq!(
            tree.actions
                .iter()
                .map(|a| (a.action_id.as_str(), a.generation))
                .collect::<Vec<_>>(),
            [("earlier-post", 0), ("current", 2)],
            "revision numbers follow edges; post order follows each actual root"
        );
        let context = get_space_actions_for_context(&conn, "one").await.unwrap();
        assert_eq!(
            context
                .iter()
                .map(|a| a.action_id.as_str())
                .collect::<Vec<_>>(),
            ["earlier-post", "current"]
        );
        let mut rows = conn.query(
            "SELECT action_id, generation FROM action_resolved WHERE item_id = 'shared-item' ORDER BY action_id", ()
        ).await.unwrap();
        let mut generations = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            generations.push((row.get::<String>(0).unwrap(), row.get::<i64>(1).unwrap()));
        }
        assert_eq!(
            generations,
            [
                ("current".into(), 2),
                ("middle".into(), 1),
                ("other-space".into(), 0),
                ("root".into(), 0)
            ]
        );
        assert!(conn.execute(
            "INSERT INTO action (id, space_id, participant_id, participant_scope, item_id, \
             supersedes_action_id, supersedes_item_id, action_type, created_at) \
             VALUES ('cross-space', 'two', ?1, 'global', 'shared-item', 'current', 'shared-item', 'user_input', 3000)",
            [HUMAN_PARTICIPANT_ID],
        ).await.is_err());
        assert_eq!(
            current_tip_of_item(&conn, "one", "shared-item")
                .await
                .unwrap()
                .as_deref(),
            Some("current")
        );
        assert_eq!(
            current_tip_of_item(&conn, "two", "shared-item")
                .await
                .unwrap()
                .as_deref(),
            Some("other-space")
        );
    }

    #[tokio::test]
    async fn memory_history_follows_its_chain_in_its_resident_space() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        conn.execute_batch(
            "INSERT INTO space(id,linkability,created_at) VALUES ('one','unlinked',0),('two','unlinked',0);
             INSERT INTO participant(id,scope,kind,label,created_at) VALUES ('agent','global','agent','Agent',0);
             INSERT INTO action(id,space_id,participant_id,participant_scope,item_id,action_type,created_at)
               VALUES ('root','one','agent','global','memory-item','memory',2000),
                      ('unrelated','two','agent','global','memory-item','memory',0);
             INSERT INTO action(id,space_id,participant_id,participant_scope,item_id,
                                supersedes_action_id,supersedes_item_id,action_type,created_at)
               VALUES ('revision','one','agent','global','memory-item','root','memory-item','memory',1000);"
        ).await.unwrap();
        let mut block = NewMemoryBlock {
            item_id: "memory-item".into(),
            root_action_id: "root".into(),
            owner_participant_id: "agent".into(),
            name: "notes".into(),
            scope: "core".into(),
            space_id: "two".into(),
            created_at: 2000,
            updated_at: 1000,
        };
        assert!(
            insert_memory_block(&conn, &block).await.is_err(),
            "a memory root must live in its residence"
        );
        block.space_id = "one".into();
        insert_memory_block(&conn, &block).await.unwrap();
        let history = memory_revisions(&conn, "memory-item").await.unwrap();
        assert_eq!(
            history
                .iter()
                .map(|r| r.action_id.as_str())
                .collect::<Vec<_>>(),
            ["root", "revision"]
        );
    }

    #[tokio::test]
    async fn notebooks_require_global_agent_owners_on_insert_and_update() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        conn.execute_batch(
            "INSERT INTO space(id,linkability,created_at) VALUES ('home','unlinked',0);
             INSERT INTO space_template(id,title,created_at) VALUES ('template','Template',0);
             INSERT INTO participant(id,scope,kind,label,created_at) VALUES ('agent','global','agent','Agent',0);
             INSERT INTO participant(id,scope,owner_space_id,kind,label,created_at)
               VALUES ('owned','space','home','agent','Owned',0);
             INSERT INTO participant(id,scope,owner_template_id,kind,label,created_at)
               VALUES ('templated','template','template','agent','Templated',0);"
        ).await.unwrap();
        for owner in [
            HUMAN_PARTICIPANT_ID,
            SYSTEM_PARTICIPANT_ID,
            "owned",
            "templated",
            "missing",
        ] {
            assert!(
                insert_notebook_space(&conn, "invalid", owner, "Notebook", 0)
                    .await
                    .is_err(),
                "{owner}"
            );
        }
        insert_notebook_space(&conn, "notebook", "agent", "Notebook", 0)
            .await
            .unwrap();
        assert!(
            insert_notebook_space(&conn, "duplicate", "agent", "Notebook", 0)
                .await
                .is_err()
        );
        assert!(
            conn.execute(
                "UPDATE space SET notebook_owner_participant_id = ?1 WHERE id = 'notebook'",
                [HUMAN_PARTICIPANT_ID]
            )
            .await
            .is_err()
        );
        assert!(
            conn.execute(
                "UPDATE participant SET kind = 'human' WHERE id = 'agent'",
                ()
            )
            .await
            .is_err()
        );
        assert!(conn.execute("UPDATE participant SET scope = 'space', owner_space_id = 'home' WHERE id = 'agent'", ()).await.is_err());
        assert_eq!(
            notebook_space_for(&conn, "agent").await.unwrap().as_deref(),
            Some("notebook")
        );
    }

    #[tokio::test]
    async fn issuance_checkpoint_requires_a_non_null_32_byte_idempotency_key() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        upsert_issuer_key(
            &conn,
            "eidola",
            "key",
            "params",
            b"public",
            b"params",
            IssuerKeyDeadlines {
                spend_until: 100,
                accept_until: 200,
            },
            0,
        )
        .await
        .unwrap();
        for key in [
            Value::Null,
            Value::Blob(vec![0; 31]),
            Value::Blob(vec![0; 33]),
        ] {
            assert!(conn.execute(
                "INSERT INTO pre_credential(id,backend_id,type,issuer_key_id,data,credits,idempotency_key,issuance_request,account_id,created_at) \
                 VALUES ('invalid','eidola','issuance','key',x'01',100,?1,x'02','account',0)", [key]
            ).await.is_err());
        }
        insert_pre_credential_issuance(
            &conn,
            &PreIssuanceRecord {
                id: "valid",
                backend_id: "eidola",
                issuer_key_id: "key",
                data: b"pre",
                credits: 100,
                idempotency_key: &[0; 32],
                issuance_request: b"request",
                account_id: "account",
                created_at: 0,
            },
        )
        .await
        .unwrap();
    }

    /// The one-root-per-item invariant is enforced by the database, not
    /// convention: a second gen-0 action for an existing item must be
    /// rejected (`idx_one_root_per_item`), so `item_current` can never yield
    /// two tips for one item.
    #[tokio::test]
    async fn duplicate_item_root_is_rejected() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();

        let p = ensure_participant(&conn, ParticipantKind::Human, "user", None, 1_000)
            .await
            .unwrap();
        insert_space(&conn, "space-r", None, "unlinked", 1_000)
            .await
            .unwrap();

        let entry = |id: &str, supersedes: Option<&str>| ActionEntry {
            id: id.to_string(),
            item_id: "item-1".to_string(),
            supersedes_action_id: supersedes.map(String::from),
            ..ActionEntry::new(
                ActionType::UserInput,
                "space-r".to_string(),
                p.clone(),
                1_000,
            )
        };

        insert_action(&conn, &entry("a1", None)).await.unwrap();
        // A proper generation (supersedes the root) is fine…
        insert_action(&conn, &entry("a2", Some("a1")))
            .await
            .unwrap();
        // …but a second root for the same item must be rejected.
        let dup = insert_action(&conn, &entry("a3", None)).await;
        assert!(
            dup.is_err(),
            "a second gen-0 for one item must violate idx_one_root_per_item"
        );
    }

    /// Seed a database with one connected story: two attestations, a
    /// connection, three requests (one carrying a credential + action into a
    /// space, one a retry, one errored), and a credential mid-spend. The
    /// fixture all the Record query tests share.
    async fn seed_record_fixture(conn: &Connection) {
        // Wallet: issuer key + issued credential + a pending refund (spending).
        upsert_issuer_key(
            conn,
            "eidola",
            "ik-1",
            "ph",
            b"pub",
            b"params",
            IssuerKeyDeadlines {
                spend_until: 99_999_999_999_999,
                accept_until: 99_999_999_999_999,
            },
            1_000,
        )
        .await
        .unwrap();
        insert_pre_credential_issuance(
            conn,
            &PreIssuanceRecord {
                id: "pc-1",
                backend_id: "eidola",
                issuer_key_id: "ik-1",
                data: b"pre",
                credits: 10_000,
                idempotency_key: &[0u8; 32],
                issuance_request: b"request",
                account_id: "account",
                created_at: 1_000,
            },
        )
        .await
        .unwrap();
        insert_credential(conn, "nonce-1", "pc-1", "ik-1", b"cred", 10_000, 0, 1_100)
            .await
            .unwrap();
        insert_pre_credential_refund(
            conn, "eidola", "pc-2", "nonce-1", "ik-1", b"pre2", 700, b"proof", 2_000,
        )
        .await
        .unwrap();

        // Transport: provider, attestations, connection.
        ensure_provider(conn, "eidola", "inference", 1_000)
            .await
            .unwrap();
        upsert_attestation(conn, "att-old", b"{\"v\":1}", None, 1_000)
            .await
            .unwrap();
        upsert_attestation(conn, "att-new", b"{\"v\":2}", Some("pcr-abc"), 2_000)
            .await
            .unwrap();
        insert_connection(
            conn,
            "conn-1",
            "https://e.example",
            "clearnet",
            Some("att-new"),
            2_100,
        )
        .await
        .unwrap();

        // Semantic: space + participant + a costed inference action.
        insert_space(conn, "space-1", Some("Tides"), "unlinked", 1_000)
            .await
            .unwrap();
        let agent = ensure_participant(conn, ParticipantKind::Agent, "eidola", None, 1_000)
            .await
            .unwrap();
        insert_action(
            conn,
            &ActionEntry {
                id: "act-1".into(),
                item_id: "item-1".into(),
                intent: Some("answer".into()),
                generation: Some(Generation {
                    model: "gemma4-31b".into(),
                    input_tokens: Some(120),
                    output_tokens: Some(480),
                    credits_consumed: Some(700),
                    ..Generation::default()
                }),
                ..ActionEntry::new(ActionType::Inference, "space-1".into(), agent, 2_200)
            },
        )
        .await
        .unwrap();

        // Requests: chat (credential-bearing, newest), a retry of it, and an
        // older errored one with no connection.
        insert_request(
            conn,
            &Request {
                id: "req-err".into(),
                connection_id: None,
                action_id: None,
                method: "GET".into(),
                path: "/v1/models".into(),
                request_headers: None,
                request_body: None,
                response_status: None,
                response_headers: None,
                response_body: None,
                request_at: 1_500,
                response_at: None,
                duration_ms: None,
                error: Some("connection refused".into()),
                credential_nonce: None,
                created_at: 1_500,
                backend_id: None,
                origin: None,
                transport: None,
            },
        )
        .await
        .unwrap();
        insert_request(
            conn,
            &Request {
                id: "req-chat".into(),
                connection_id: Some("conn-1".into()),
                action_id: Some("act-1".into()),
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                request_headers: Some("content-type: application/json".into()),
                request_body: Some(b"{\"model\":\"gemma4-31b\"}".to_vec()),
                response_status: Some(200),
                response_headers: Some("content-type: application/json".into()),
                response_body: Some(b"{\"ok\":true}".to_vec()),
                request_at: 2_200,
                response_at: Some(2_900),
                duration_ms: Some(700),
                error: None,
                credential_nonce: Some("nonce-1".into()),
                created_at: 2_200,
                backend_id: Some("eidola".into()),
                origin: Some("https://e.example".into()),
                transport: Some("clearnet".into()),
            },
        )
        .await
        .unwrap();
        conn.execute(
            "UPDATE request SET retry_of_id = 'req-err', attempt_number = 2 \
             WHERE id = 'req-chat'",
            (),
        )
        .await
        .unwrap();
    }

    /// A completion's row is found whatever path prefix its backend's base
    /// URL has: the Record keeps the path the request went to.
    #[tokio::test]
    async fn a_generations_request_is_found_under_a_path_prefix() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        seed_record_fixture(&conn).await;
        let body = b"{\"model\":\"gemma4-31b\"}".to_vec();
        for (path, found) in [
            ("/v1/chat/completions", true),
            ("/eidola/v1/chat/completions", true),
            ("/v1/models", false),
        ] {
            conn.execute(
                "UPDATE request SET path = ?1 WHERE id = 'req-chat'",
                [Value::Text(path.to_string())],
            )
            .await
            .unwrap();
            let kept = generation_request_body(&conn, "act-1").await.unwrap();
            assert_eq!(kept, found.then(|| body.clone()), "{path}");
        }
    }

    #[tokio::test]
    async fn record_attestation_queries() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        seed_record_fixture(&conn).await;

        let rows = list_attestations(&conn, 10, 0).await.unwrap();
        assert_eq!(rows.len(), 2);
        // Newest first.
        assert_eq!(rows[0].hash, "att-new");
        assert_eq!(rows[0].pcr_digest.as_deref(), Some("pcr-abc"));
        assert_eq!(rows[0].doc_bytes, 7);
        assert_eq!(rows[0].connection_count, 1);
        assert_eq!(rows[1].hash, "att-old");
        assert_eq!(rows[1].connection_count, 0);

        // Pagination.
        let page2 = list_attestations(&conn, 1, 1).await.unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].hash, "att-old");

        // Detail returns the raw stored document.
        let doc = get_attestation(&conn, "att-new").await.unwrap().unwrap();
        assert_eq!(doc.doc, b"{\"v\":2}");
        assert_eq!(doc.created_at, 2_000);
        assert!(get_attestation(&conn, "missing").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn record_request_queries() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        seed_record_fixture(&conn).await;

        let rows = list_requests(&conn, 10, 0).await.unwrap();
        assert_eq!(rows.len(), 2);
        // Newest first, with its destination and attested connection.
        assert_eq!(rows[0].id, "req-chat");
        assert_eq!(rows[0].method, "POST");
        assert_eq!(rows[0].response_status, Some(200));
        assert_eq!(rows[0].duration_ms, Some(700));
        assert_eq!(rows[0].attempt_number, 2);
        assert_eq!(rows[0].credential_nonce.as_deref(), Some("nonce-1"));
        assert_eq!(rows[0].transport.as_deref(), Some("clearnet"));
        assert_eq!(rows[0].attestation_hash.as_deref(), Some("att-new"));
        // A request that names no destination still lists.
        assert_eq!(rows[1].id, "req-err");
        assert_eq!(rows[1].error.as_deref(), Some("connection refused"));
        assert!(rows[1].transport.is_none());

        // Pagination.
        let page2 = list_requests(&conn, 1, 1).await.unwrap();
        assert_eq!(page2.len(), 1);
        assert_eq!(page2[0].id, "req-err");

        // Detail carries the raw bodies, headers, and retry linkage.
        let d = get_request(&conn, "req-chat").await.unwrap().unwrap();
        assert_eq!(
            d.request_body.as_deref(),
            Some(b"{\"model\":\"gemma4-31b\"}".as_slice())
        );
        assert_eq!(
            d.response_body.as_deref(),
            Some(b"{\"ok\":true}".as_slice())
        );
        assert_eq!(
            d.request_headers.as_deref(),
            Some("content-type: application/json")
        );
        assert_eq!(d.retry_of_id.as_deref(), Some("req-err"));
        assert_eq!(d.action_id.as_deref(), Some("act-1"));
        assert_eq!(d.base_url.as_deref(), Some("https://e.example"));
        assert!(get_request(&conn, "missing").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn record_spend_trail_and_lifecycle() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        seed_record_fixture(&conn).await;

        // The credential has a pending refund and no successor → spending.
        let trail = list_spend_trail(&conn, 10, 0).await.unwrap();
        assert_eq!(trail.len(), 1, "only the credential-bearing request joins");
        let t = &trail[0];
        assert_eq!(t.credential_nonce, "nonce-1");
        assert_eq!(t.credential_state, "spending");
        assert_eq!(t.spend_amount, Some(700));
        assert_eq!(t.request_id, "req-chat");
        assert_eq!(t.action_id.as_deref(), Some("act-1"));
        assert_eq!(t.model.as_deref(), Some("gemma4-31b"));
        assert_eq!(t.credits_consumed, Some(700));
        assert_eq!(t.space_id.as_deref(), Some("space-1"));
        assert_eq!(t.space_title.as_deref(), Some("Tides"));
        assert_eq!(t.linkability.as_deref(), Some("unlinked"));

        let lc = list_credential_lifecycle(&conn, "eidola").await.unwrap();
        assert_eq!(lc.len(), 1);
        assert_eq!(lc[0].state, "spending");
        assert_eq!(lc[0].spend_amount, Some(700));

        // Issuing the successor credential settles the spend → spent.
        insert_credential(&conn, "nonce-2", "pc-2", "ik-1", b"cred2", 9_300, 1, 3_000)
            .await
            .unwrap();
        let trail = list_spend_trail(&conn, 10, 0).await.unwrap();
        assert_eq!(trail[0].credential_state, "spent");
        let lc = list_credential_lifecycle(&conn, "eidola").await.unwrap();
        let states: Vec<(&str, &str)> = lc
            .iter()
            .map(|r| (r.nonce.as_str(), r.state.as_str()))
            .collect();
        assert_eq!(states, vec![("nonce-2", "active"), ("nonce-1", "spent")]);

        // An expired issuer key flips its credentials to expired.
        upsert_issuer_key(
            &conn,
            "eidola",
            "ik-exp",
            "ph",
            b"pub",
            b"params",
            IssuerKeyDeadlines {
                spend_until: 1,
                accept_until: 1,
            },
            1_000,
        )
        .await
        .unwrap();
        insert_pre_credential_issuance(
            &conn,
            &PreIssuanceRecord {
                id: "pc-exp",
                backend_id: "eidola",
                issuer_key_id: "ik-exp",
                data: b"pre",
                credits: 5,
                idempotency_key: &[0u8; 32],
                issuance_request: b"request",
                account_id: "account",
                created_at: 4_000,
            },
        )
        .await
        .unwrap();
        insert_credential(&conn, "nonce-exp", "pc-exp", "ik-exp", b"c", 5, 0, 4_000)
            .await
            .unwrap();
        let lc = list_credential_lifecycle(&conn, "eidola").await.unwrap();
        let exp = lc.iter().find(|r| r.nonce == "nonce-exp").unwrap();
        assert_eq!(exp.state, "expired");
    }

    /// The first key recorded for an epoch stands: a second one for the same
    /// epoch reads back the first, another epoch's key is recorded on its
    /// own, a key recorded for one epoch is reported when it turns up for
    /// another, another server's record and another separator's are separate,
    /// and epochs past the record's horizon are pruned.
    #[tokio::test]
    async fn the_first_key_seen_for_an_epoch_stands() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        let a = "https://a.example";
        let b = "https://b.example";
        let pin_under =
            |ds: &'static str, scope: &'static str, epoch: u64, id: &'static str, oldest: u64| {
                let conn = conn.clone();
                async move {
                    pin_issuer_key_epoch(&conn, "eidola", scope, ds, epoch, id, oldest, 1)
                        .await
                        .unwrap()
                }
            };
        let pin = |scope, epoch, id, oldest| pin_under("ds", scope, epoch, id, oldest);
        let first = |id: &str| PinnedIssuerKey {
            key_id: id.to_string(),
            also_recorded_for: None,
        };

        assert_eq!(pin(a, 10, "k10", 9).await, first("k10"));
        assert_eq!(
            pin(a, 10, "other", 9).await,
            first("k10"),
            "a second key for a seen epoch does not replace the first"
        );
        assert_eq!(pin(a, 11, "k11", 9).await, first("k11"));
        assert_eq!(
            pin(b, 10, "b10", 9).await,
            first("b10"),
            "each server's epochs are its own"
        );
        // The same key offered for another epoch is recorded there too, and
        // the record says where else it stands.
        assert_eq!(
            pin(a, 13, "k10", 9).await,
            PinnedIssuerKey {
                key_id: "k10".into(),
                also_recorded_for: Some(10),
            }
        );
        assert_eq!(
            pin(b, 11, "k10", 9).await,
            first("k10"),
            "another server's record is not consulted"
        );

        // Another separator's epoch of the same number has a key of its own.
        assert_eq!(pin_under("ds2", a, 10, "new10", 9).await, first("new10"));
        for (ds, key) in [("ds", "k10"), ("ds2", "new10")] {
            assert_eq!(
                issuer_key_for_epoch(&conn, "eidola", a, ds, 10)
                    .await
                    .unwrap()
                    .as_deref(),
                Some(key)
            );
        }

        // Moving on prunes epochs before the horizon for that server and
        // separator only.
        assert_eq!(
            pin(a, 12, "k12", 11).await,
            PinnedIssuerKey {
                key_id: "k12".into(),
                also_recorded_for: None,
            }
        );
        let mut rows = conn
            .query(
                "SELECT scope, epoch FROM issuer_key_epoch ORDER BY scope, epoch",
                (),
            )
            .await
            .unwrap();
        let mut seen = Vec::new();
        while let Some(row) = rows.next().await.unwrap() {
            seen.push((row.get::<String>(0).unwrap(), row.get::<i64>(1).unwrap()));
        }
        assert_eq!(
            seen,
            vec![
                (a.to_string(), 10),
                (a.to_string(), 11),
                (a.to_string(), 12),
                (a.to_string(), 13),
                (b.to_string(), 10),
                (b.to_string(), 11)
            ]
        );
    }

    /// **A request's inputs are taken together or not at all.** Two inputs
    /// are marked `spending` in one transaction under one spend group; an
    /// input whose credential is already spending refuses the whole write, so
    /// the other input is not left marked. The wallet's spend order is the
    /// key's `accept_until`, then balance, then nonce, and leaves out empty
    /// credentials.
    #[tokio::test]
    async fn a_requests_inputs_are_taken_together_or_not_at_all() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        let now = crate::now_ms();
        let hour = 3_600_000;
        for (id, accept_until) in [("ik-old", now + 2 * hour), ("ik-new", now + 4 * hour)] {
            let deadlines = IssuerKeyDeadlines {
                spend_until: accept_until - hour,
                accept_until,
            };
            upsert_issuer_key(
                &conn, "eidola", id, "ph", b"pub", b"params", deadlines, 1_000,
            )
            .await
            .unwrap();
        }
        // Each credential's nonce is random, as a real nullifier is; which of
        // the two equal old-key balances sorts first is decided by them.
        let nonce = || uuid::Uuid::new_v4().simple().to_string();
        let (new_small, old_large, old_small_1, old_small_2, old_empty) =
            (nonce(), nonce(), nonce(), nonce(), nonce());
        for (key, nonce, credits) in [
            ("ik-new", &new_small, 10),
            ("ik-old", &old_large, 900),
            ("ik-old", &old_small_1, 20),
            ("ik-old", &old_small_2, 20),
            ("ik-old", &old_empty, 0),
        ] {
            let pc = format!("pc-{nonce}");
            insert_pre_credential_issuance(
                &conn,
                &PreIssuanceRecord {
                    id: &pc,
                    backend_id: "eidola",
                    issuer_key_id: key,
                    data: b"pre",
                    credits,
                    idempotency_key: &[0u8; 32],
                    issuance_request: b"request",
                    account_id: "account",
                    created_at: 1_000,
                },
            )
            .await
            .unwrap();
            insert_credential(&conn, nonce, &pc, key, b"cred", credits, 0, 1_000)
                .await
                .unwrap();
        }
        let order: Vec<String> = spendable_credentials(&conn, "eidola")
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.nonce)
            .collect();
        let (first_small, second_small) = if old_small_1 < old_small_2 {
            (&old_small_1, &old_small_2)
        } else {
            (&old_small_2, &old_small_1)
        };
        assert_eq!(
            order,
            [first_small, second_small, &old_large, &new_small].map(String::clone),
            "soonest-lapsing key first, then smallest, then nonce; nothing empty"
        );

        fn input<'a>(id: &'a str, nonce: &'a str, key: &'a str) -> SpendInputRecord<'a> {
            SpendInputRecord {
                id,
                credential_nonce: nonce,
                issuer_key_id: key,
                data: b"pre-refund",
                spend_amount: 5,
                spend_proof_data: b"proof",
            }
        }
        // One input of a request is already spending: neither is taken.
        insert_pre_credential_refund(
            &conn, "eidola", "pc-busy", &old_large, "ik-old", b"r", 5, b"p", 2_000,
        )
        .await
        .unwrap();
        insert_spend_inputs(
            &conn,
            "eidola",
            "group-refused",
            &[
                input("pc-in-1", first_small, "ik-old"),
                input("pc-in-2", &old_large, "ik-old"),
            ],
            3_000,
        )
        .await
        .expect_err("a credential already spending refuses the request");
        let states = |lc: Vec<CredentialLifecycleRow>, nonce: &str| {
            lc.into_iter().find(|r| r.nonce == nonce).unwrap().state
        };
        assert_eq!(
            states(
                list_credential_lifecycle(&conn, "eidola").await.unwrap(),
                first_small
            ),
            "active",
            "the other input is not left marked"
        );

        // Two free inputs, under two keys, are taken together.
        insert_spend_inputs(
            &conn,
            "eidola",
            "group-taken",
            &[
                input("pc-in-3", first_small, "ik-old"),
                input("pc-in-4", &new_small, "ik-new"),
            ],
            3_000,
        )
        .await
        .unwrap();
        for nonce in [first_small, &new_small] {
            assert_eq!(
                states(
                    list_credential_lifecycle(&conn, "eidola").await.unwrap(),
                    nonce
                ),
                "spending"
            );
        }
    }

    /// A second Eidola backend's row, as the registry does not add one.
    fn second_gateway(id: &str) -> BackendRow {
        BackendRow {
            id: id.into(),
            kind: "eidola".into(),
            display_name: "Another gateway".into(),
            enabled: true,
            base_url: Some("https://gateway-2.example".into()),
            api_key: None,
            model_overrides: None,
            trusted_measurements: None,
            hardware_root_ca: None,
            hardware_intermediate_ca: None,
            transport: "default".into(),
            role: Some("gateway".into()),
            engine_token: None,
            created_at: 1,
            updated_at: 1,
            removed_at: None,
        }
    }

    /// One issued, active credential of `backend`'s, under a key of its own.
    async fn issued_at(conn: &Connection, backend: &str, credits: i64) -> String {
        let key = format!("ik-{backend}");
        upsert_issuer_key(
            conn,
            backend,
            &key,
            "ph",
            b"pub",
            b"params",
            IssuerKeyDeadlines {
                spend_until: i64::MAX / 2,
                accept_until: i64::MAX / 2,
            },
            1,
        )
        .await
        .unwrap();
        let pc = format!("pc-{backend}");
        insert_pre_credential_issuance(
            conn,
            &PreIssuanceRecord {
                id: &pc,
                backend_id: backend,
                issuer_key_id: &key,
                data: b"pre",
                credits,
                idempotency_key: &[7; 32],
                issuance_request: b"request",
                account_id: "account",
                created_at: 1,
            },
        )
        .await
        .unwrap();
        let nonce = format!("nonce-{backend}");
        insert_credential(conn, &nonce, &pc, &key, b"cred", credits, 0, 2)
            .await
            .unwrap();
        nonce
    }

    /// Two Eidola backends' wallets in one database never mix: each one's
    /// listings, spendable credentials and buffer see its own credentials
    /// alone, and a successor is stored under the backend of the spend it
    /// settles, read from that spend's own row.
    #[tokio::test]
    async fn two_backends_wallets_are_read_apart() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        let ours = issued_at(&conn, "eidola", 10_000).await;
        let theirs = issued_at(&conn, "gateway-2", 20_000).await;
        let nonces = |rows: Vec<SpendableCredential>| -> Vec<String> {
            rows.into_iter().map(|c| c.nonce).collect()
        };
        assert_eq!(
            nonces(spendable_credentials(&conn, "eidola").await.unwrap()),
            vec![ours.clone()]
        );
        assert_eq!(
            nonces(spendable_credentials(&conn, "gateway-2").await.unwrap()),
            vec![theirs.clone()]
        );
        assert_eq!(
            spendable_credits_until(&conn, "eidola", 10, 20)
                .await
                .unwrap(),
            10_000
        );
        assert_eq!(
            list_credential_lifecycle(&conn, "gateway-2")
                .await
                .unwrap()
                .len(),
            1
        );

        insert_pre_credential_refund(
            &conn,
            "gateway-2",
            "spend-2",
            &theirs,
            "ik-gateway-2",
            b"pre-refund",
            700,
            b"proof",
            3,
        )
        .await
        .unwrap();
        assert!(
            list_spending_credentials(&conn, "eidola")
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            list_spending_credentials(&conn, "gateway-2")
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(last_spend_at(&conn, "eidola").await.unwrap(), None);
        insert_credential(
            &conn,
            "successor-2",
            "spend-2",
            "ik-gateway-2",
            b"succ",
            19_300,
            1,
            4,
        )
        .await
        .unwrap();
        let mut rows = conn
            .query(
                "SELECT backend_id FROM credential WHERE nonce = 'successor-2'",
                (),
            )
            .await
            .unwrap();
        let row = rows.next().await.unwrap().unwrap();
        assert_eq!(row.get::<String>(0).unwrap(), "gateway-2");
    }

    /// The wallet's value by key counts each row once, in the state it is in:
    /// an unspent balance, a spend's change while it is in flight (balance
    /// less the hold), nothing for a settled spend (its successor counts,
    /// under the spent token's key however late it arrived), and an
    /// unanswered conversion apart from both. An abandoned conversion, a key
    /// left holding nothing and another gateway's wallet are not counted.
    #[tokio::test]
    async fn wallet_value_is_grouped_by_key_and_state() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        let key = |id: &'static str, spend_until: i64| {
            let conn = &conn;
            async move {
                upsert_issuer_key(
                    conn,
                    "eidola",
                    id,
                    "ph",
                    b"pub",
                    b"params",
                    IssuerKeyDeadlines {
                        spend_until,
                        accept_until: spend_until + 600_000,
                    },
                    1,
                )
                .await
                .unwrap();
            }
        };
        // The older key's deadline comes first; the newer key is created
        // first, so the order is the deadline's and not the insertion's.
        key("newer", 2_000_000_000_000).await;
        key("older", 1_000_000_000_000).await;
        key("drained", 500_000_000_000).await;
        let issuance = |id: &'static str, key: &'static str, credits: i64| {
            let conn = &conn;
            async move {
                insert_pre_credential_issuance(
                    conn,
                    &PreIssuanceRecord {
                        id,
                        backend_id: "eidola",
                        issuer_key_id: key,
                        data: b"pre",
                        credits,
                        idempotency_key: &[7; 32],
                        issuance_request: b"request",
                        account_id: "account",
                        created_at: 1,
                    },
                )
                .await
                .unwrap();
            }
        };
        let issued = |nonce: &'static str, key: &'static str, credits: i64| {
            let conn = &conn;
            async move {
                let pc = format!("pc-{nonce}");
                insert_pre_credential_issuance(
                    conn,
                    &PreIssuanceRecord {
                        id: &pc,
                        backend_id: "eidola",
                        issuer_key_id: key,
                        data: b"pre",
                        credits,
                        idempotency_key: &[7; 32],
                        issuance_request: b"request",
                        account_id: "account",
                        created_at: 1,
                    },
                )
                .await
                .unwrap();
                insert_credential(conn, nonce, &pc, key, b"cred", credits, 0, 2)
                    .await
                    .unwrap();
            }
        };
        let spend = |nonce: &'static str, key: &'static str, hold: i64| {
            let conn = &conn;
            async move {
                insert_pre_credential_refund(
                    conn,
                    "eidola",
                    &format!("spend-{nonce}"),
                    nonce,
                    key,
                    b"pre-refund",
                    hold,
                    b"proof",
                    3,
                )
                .await
                .unwrap();
            }
        };

        // Older key: one unspent, one in flight, one settled into a successor
        // that arrives after the newer key's credential.
        issued("older-unspent", "older", 300_000).await;
        issued("older-in-flight", "older", 250_000).await;
        spend("older-in-flight", "older", 100_000).await;
        issued("older-settled", "older", 1_000_000).await;
        // Newer key: one unspent and one conversion awaiting its answer.
        issued("newer-unspent", "newer", 1_000_000).await;
        issuance("newer-converting", "newer", 1_000_000).await;
        issuance("newer-abandoned", "newer", 1_000_000).await;
        abandon_pre_credential_issuance(&conn, "newer-abandoned", 5)
            .await
            .unwrap();
        spend("older-settled", "older", 700_000).await;
        insert_credential(
            &conn,
            "older-successor",
            "spend-older-settled",
            "older",
            b"succ",
            400_000,
            1,
            9,
        )
        .await
        .unwrap();
        // A key whose only credential settled to nothing holds nothing.
        issued("drained-spent", "drained", 5_000).await;
        spend("drained-spent", "drained", 5_000).await;
        insert_credential(
            &conn,
            "drained-successor",
            "spend-drained-spent",
            "drained",
            b"succ",
            0,
            1,
            9,
        )
        .await
        .unwrap();
        // Another gateway's credential is never this wallet's value.
        issued_at(&conn, "gateway-2", 20_000).await;

        let value = wallet_value_by_key(&conn, "eidola").await.unwrap();
        assert_eq!(
            value,
            vec![
                crate::wallet_expiry::KeyValue {
                    issuer_key_id: "older".into(),
                    spend_until: 1_000_000_000_000,
                    unspent: 300_000 + 400_000,
                    settling: 250_000 - 100_000,
                    converting: 0,
                },
                crate::wallet_expiry::KeyValue {
                    issuer_key_id: "newer".into(),
                    spend_until: 2_000_000_000_000,
                    unspent: 1_000_000,
                    settling: 0,
                    converting: 1_000_000,
                },
            ]
        );
        assert_eq!(
            wallet_value_by_key(&conn, "gateway-2").await.unwrap(),
            vec![crate::wallet_expiry::KeyValue {
                issuer_key_id: "ik-gateway-2".into(),
                spend_until: i64::MAX / 2,
                unspent: 20_000,
                settling: 0,
                converting: 0,
            }]
        );
    }

    /// **A spend across backends is unrepresentable.** Inputs of one request
    /// name one backend (their spend group's); a credential of another backend
    /// cannot be one of them, nor can its spend, a credential, a key use or a
    /// request row name the other backend's key or credential. Each refusal
    /// writes nothing.
    #[tokio::test]
    async fn the_schema_refuses_a_spend_that_crosses_backends() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        let ours = issued_at(&conn, "eidola", 10_000).await;
        let theirs = issued_at(&conn, "gateway-2", 20_000).await;

        // A request to gateway-2 presenting eidola's credential, and one
        // presenting a credential of each.
        fn input<'a>(id: &'a str, nonce: &'a str, key: &'a str) -> SpendInputRecord<'a> {
            SpendInputRecord {
                id,
                credential_nonce: nonce,
                issuer_key_id: key,
                data: b"pre-refund",
                spend_amount: 100,
                spend_proof_data: b"proof",
            }
        }
        let crossed = [input("x-1", &ours, "ik-eidola")];
        assert!(
            insert_spend_inputs(&conn, "gateway-2", "group-x", &crossed, 5)
                .await
                .is_err(),
            "another backend's credential became an input"
        );
        let mixed = [
            input("m-1", &theirs, "ik-gateway-2"),
            input("m-2", &ours, "ik-eidola"),
        ];
        assert!(
            insert_spend_inputs(&conn, "gateway-2", "group-m", &mixed, 5)
                .await
                .is_err(),
            "a request mixed two backends' credentials"
        );
        // The other's credential under this backend's own key.
        let borrowed = [input("b-1", &ours, "ik-gateway-2")];
        assert!(
            insert_spend_inputs(&conn, "gateway-2", "group-b", &borrowed, 5)
                .await
                .is_err(),
            "another backend's credential became an input under this one's key"
        );
        assert!(
            list_spending_credentials(&conn, "eidola")
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            list_spending_credentials(&conn, "gateway-2")
                .await
                .unwrap()
                .is_empty()
        );

        // A spend row naming its own backend but the other's key.
        conn.execute(
            "INSERT INTO spend_group (id, backend_id, created_at) VALUES ('g', 'gateway-2', 5)",
            (),
        )
        .await
        .unwrap();
        assert!(
            conn.execute(
                "INSERT INTO pre_credential (id, backend_id, type, credential_nonce, \
                     issuer_key_id, data, spend_amount, spend_proof_data, spend_group, created_at) \
                 VALUES ('k', 'gateway-2', 'refund', ?1, 'ik-eidola', x'01', 1, x'02', 'g', 5)",
                (Value::Text(theirs.clone()),),
            )
            .await
            .is_err(),
            "a spend named another backend's key"
        );
        // A spend wholly of one backend inside the other's request.
        assert!(
            conn.execute(
                "INSERT INTO pre_credential (id, backend_id, type, credential_nonce, \
                     issuer_key_id, data, spend_amount, spend_proof_data, spend_group, created_at) \
                 VALUES ('e', 'eidola', 'refund', ?1, 'ik-eidola', x'01', 1, x'02', 'g', 5)",
                (Value::Text(ours.clone()),),
            )
            .await
            .is_err(),
            "one backend's spend joined another backend's request"
        );
        // A credential under one backend minted from another's issuance (one
        // no credential has come of yet).
        insert_pre_credential_issuance(
            &conn,
            &PreIssuanceRecord {
                id: "pc-eidola-2",
                backend_id: "eidola",
                issuer_key_id: "ik-eidola",
                data: b"pre",
                credits: 1,
                idempotency_key: &[8; 32],
                issuance_request: b"request",
                account_id: "account",
                created_at: 5,
            },
        )
        .await
        .unwrap();
        assert!(
            conn.execute(
                "INSERT INTO credential (nonce, backend_id, pre_credential_id, issuer_key_id, \
                     data, credits, created_at) \
                 VALUES ('c', 'gateway-2', 'pc-eidola-2', 'ik-gateway-2', x'01', 1, 5)",
                (),
            )
            .await
            .is_err(),
            "a credential was stored under a backend that did not issue it"
        );
        // A request routed to one backend naming the other's credential.
        assert!(
            conn.execute(
                "INSERT INTO request (id, method, path, request_at, created_at, backend_id, \
                     credential_nonce) \
                 VALUES ('r', 'POST', '/v1/chat/completions', 5, 5, 'gateway-2', ?1)",
                (Value::Text(ours.clone()),),
            )
            .await
            .is_err(),
            "a request recorded another backend's credential"
        );
    }

    /// **An account belongs to one Eidola backend, beside its row.** No
    /// other kind can hold one; a linked account is never overwritten by a
    /// second link, only cleared by a reset; and a backend removed with its
    /// account linked is not revived under that id, so the old account is
    /// neither overwritten nor handed to a new configuration. Removing and
    /// reviving another backend leaves every account as it was.
    #[tokio::test]
    async fn accounts_stay_with_their_backend_through_removal_and_revival() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        assert!(link_account(&conn, "eidola", "a", "s1", 1).await.unwrap());
        assert!(
            !link_account(&conn, "eidola", "b", "s2", 2).await.unwrap(),
            "a linked account was overwritten"
        );
        assert!(
            link_account(&conn, "local", "a", "s", 1).await.is_err(),
            "a local backend held an account"
        );
        let secret = |conn: &Connection, id: &'static str| {
            let conn = conn.clone();
            async move {
                get_account(&conn, id)
                    .await
                    .unwrap()
                    .and_then(|a| a.credentials)
                    .map(|(_, s)| s.expose().to_string())
            }
        };
        assert_eq!(secret(&conn, "eidola").await.as_deref(), Some("s1"));

        // An external backend removed and revived: the account stands.
        let mut external = second_gateway("my-openai");
        external.kind = "openai".into();
        external.transport = "direct".into();
        external.role = None;
        insert_backend(&conn, &external).await.unwrap();
        assert!(matches!(
            remove_backend(
                &conn,
                "my-openai",
                crate::backends::Removal::HoldingNothing,
                3
            )
            .await
            .unwrap(),
            RemovalOutcome::Removed { .. }
        ));
        insert_backend(&conn, &external).await.unwrap();
        assert_eq!(secret(&conn, "eidola").await.as_deref(), Some("s1"));

        // A gateway removed with its account linked is not revived.
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        assert!(
            link_account(&conn, "gateway-2", "g", "gs", 4)
                .await
                .unwrap()
        );
        conn.execute(
            "UPDATE backend SET removed_at = 5 WHERE id = 'gateway-2'",
            (),
        )
        .await
        .unwrap();
        assert!(
            insert_backend(&conn, &second_gateway("gateway-2"))
                .await
                .is_err(),
            "a removed gateway was revived over its account"
        );
        assert_eq!(secret(&conn, "gateway-2").await.as_deref(), Some("gs"));
        // Nor can its kind change under the account.
        assert!(
            conn.execute(
                "UPDATE backend SET kind = 'openai', transport = 'direct' WHERE id = 'gateway-2'",
                ()
            )
            .await
            .is_err(),
            "an account's backend stopped being an Eidola one"
        );

        assert!(reset_account(&conn, "eidola", 6).await.unwrap());
        assert_eq!(secret(&conn, "eidola").await, None);
        assert!(link_account(&conn, "eidola", "b", "s2", 7).await.unwrap());
    }

    /// Prefix-cache keys are forgotten per backend: a write to one backend
    /// forgets its keys outside its domain and leaves the other's, and the
    /// keys of a backend that is no longer a live Eidola one go entirely.
    #[tokio::test]
    async fn cache_keys_are_forgotten_per_backend() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_backend(&conn, &second_gateway("gateway-2"))
            .await
            .unwrap();
        for (participant, backend) in [("p-1", "eidola"), ("p-2", "gateway-2")] {
            let participant =
                ensure_participant(&conn, ParticipantKind::Agent, participant, None, 1)
                    .await
                    .unwrap();
            let participant = participant.as_str();
            insert_space(&conn, &format!("s-{participant}"), None, "unlinked", 1)
                .await
                .unwrap();
            conn.execute(
                "INSERT INTO prefix_cache_key (space_id, participant_id, backend_id, model, \
                     trust_domain, generation, key_bytes, created_at, last_used_at) \
                 VALUES (?1, ?2, ?3, 'm', 'old', 1, zeroblob(32), 1, 1)",
                (
                    Value::Text(format!("s-{participant}")),
                    Value::Text(participant.into()),
                    Value::Text(backend.into()),
                ),
            )
            .await
            .unwrap();
        }
        let lineages = |conn: &Connection| {
            let conn = conn.clone();
            async move {
                let mut rows = conn
                    .query(
                        "SELECT backend_id FROM prefix_cache_key ORDER BY backend_id",
                        (),
                    )
                    .await
                    .unwrap();
                let mut out = Vec::new();
                while let Some(row) = rows.next().await.unwrap() {
                    out.push(row.get::<String>(0).unwrap());
                }
                out
            }
        };
        assert_eq!(
            forget_cache_keys_outside(&conn, "eidola", "new")
                .await
                .unwrap(),
            1
        );
        assert_eq!(lineages(&conn).await, vec!["gateway-2".to_string()]);
        assert_eq!(forget_cache_keys_of_gone_backends(&conn).await.unwrap(), 0);
        conn.execute(
            "UPDATE backend SET removed_at = 2 WHERE id = 'gateway-2'",
            (),
        )
        .await
        .unwrap();
        assert_eq!(forget_cache_keys_of_gone_backends(&conn).await.unwrap(), 1);
        assert!(lineages(&conn).await.is_empty());
    }

    /// A key's two deadlines split the lifecycle: past `spend_until` an unspent
    /// credential is `expired` (no new spend may start, so the provisioning
    /// queue cannot pick it), but one whose spend is already in flight stays
    /// `spending` — recoverable — until `accept_until`, when everything under
    /// the key is `expired`.
    #[tokio::test]
    async fn spend_and_accept_deadlines_split_the_lifecycle() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();
        let now = crate::now_ms();
        let hour = 3_600_000;

        async fn credential_under(conn: &Connection, key: &str, nonce: &str, credits: i64) {
            let pc = format!("pc-{nonce}");
            insert_pre_credential_issuance(
                conn,
                &PreIssuanceRecord {
                    id: &pc,
                    backend_id: "eidola",
                    issuer_key_id: key,
                    data: b"pre",
                    credits,
                    idempotency_key: &[0u8; 32],
                    issuance_request: b"request",
                    account_id: "account",
                    created_at: 1_000,
                },
            )
            .await
            .unwrap();
            insert_credential(conn, nonce, &pc, key, b"cred", credits, 0, 1_000)
                .await
                .unwrap();
        }
        async fn key(
            conn: &Connection,
            id: &str,
            spend_until: i64,
            accept_until: i64,
        ) -> Result<(), AppError> {
            let deadlines = IssuerKeyDeadlines {
                spend_until,
                accept_until,
            };
            upsert_issuer_key(
                conn, "eidola", id, "ph", b"pub", b"params", deadlines, 1_000,
            )
            .await
        }

        // Spend deadline still ahead: spendable.
        key(&conn, "ik-live", now + hour, now + 2 * hour)
            .await
            .unwrap();
        credential_under(&conn, "ik-live", "live", 50).await;
        // Spend deadline passed, acceptance deadline ahead.
        key(&conn, "ik-margin", now - 1_000, now + hour)
            .await
            .unwrap();
        credential_under(&conn, "ik-margin", "margin-idle", 10).await;
        credential_under(&conn, "ik-margin", "margin-flying", 10).await;
        insert_pre_credential_refund(
            &conn,
            "eidola",
            "pc-margin-refund",
            "margin-flying",
            "ik-margin",
            b"pre-refund",
            4,
            b"proof",
            2_000,
        )
        .await
        .unwrap();
        // Acceptance deadline passed: everything lapses, in flight or not.
        key(&conn, "ik-gone", now - 2_000, now - 1_000)
            .await
            .unwrap();
        credential_under(&conn, "ik-gone", "gone-flying", 10).await;
        insert_pre_credential_refund(
            &conn,
            "eidola",
            "pc-gone-refund",
            "gone-flying",
            "ik-gone",
            b"pre-refund",
            4,
            b"proof",
            2_000,
        )
        .await
        .unwrap();

        let lc = list_credential_lifecycle(&conn, "eidola").await.unwrap();
        let state = |nonce: &str| {
            lc.iter()
                .find(|r| r.nonce == nonce)
                .map(|r| r.state.clone())
                .unwrap()
        };
        assert_eq!(state("live"), "active");
        assert_eq!(state("margin-idle"), "expired");
        assert_eq!(state("margin-flying"), "spending");
        assert_eq!(state("gone-flying"), "expired");

        // The provisioning queue reads the same view: the smaller credential
        // past its spend deadline is never offered, the live one is.
        let offered: Vec<String> = spendable_credentials(&conn, "eidola")
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.nonce)
            .collect();
        assert_eq!(offered, vec!["live".to_string()]);
        // Recovery still sees the in-flight spend inside the acceptance window.
        let flying: Vec<String> = list_spending_credentials(&conn, "eidola")
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.nonce)
            .collect();
        assert_eq!(flying, vec!["margin-flying".to_string()]);
    }

    #[tokio::test]
    async fn seeds_human_and_default_template_idempotently() {
        let db = open_memory_fresh().await;
        let conn = db.connect().unwrap();

        // Run the seed again — it must be a no-op (no duplicate rows, no
        // error).
        ensure_default_participants(&conn).await.unwrap();

        // The shared human is a GLOBAL participant.
        let you = get_participant(&conn, HUMAN_PARTICIPANT_ID)
            .await
            .unwrap()
            .expect("the shared human is seeded");
        assert_eq!(you.scope, "global");
        assert_eq!(you.kind, ParticipantKind::Human);
        assert_eq!(you.persona.label, "User");
        assert!(you.owner_space_id.is_none() && you.owner_template_id.is_none());

        let templates = list_space_templates(&conn).await.unwrap();
        assert_eq!(templates.len(), 1, "exactly one seeded template");
        assert_eq!(templates[0].id, crate::config::DEFAULT_TEMPLATE_ID);
        assert_eq!(templates[0].title, "Default");
        assert_eq!(templates[0].cascade_limit, 4);

        // The Default template OWNS its one agent (scope='template').
        let owned = list_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
            .await
            .unwrap();
        assert_eq!(owned.len(), 1, "single owned agent, not duplicated");
        assert_eq!(owned[0].scope, "template");
        assert_eq!(
            owned[0].owner_template_id.as_deref(),
            Some(crate::config::DEFAULT_TEMPLATE_ID)
        );
        assert_eq!(owned[0].kind, ParticipantKind::Agent);
        assert_eq!(
            owned[0].persona.model_ref.as_deref(),
            Some(crate::config::DEFAULT_MODEL)
        );
        assert_eq!(owned[0].persona.notify_policy, "human");
    }

    /// The primitive behind a removed seeded agent staying removed:
    /// a re-seed must not re-populate a template whose agents the user has replaced. `update_template_tx` replaces the
    /// owned set by hard-deleting it, so "the seeded id is absent" is the
    /// *normal* state of an edited template — never a reason to write.
    #[tokio::test]
    async fn a_reseed_does_not_repopulate_an_edited_default_template() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        // The user edits the Default template: its agents are replaced by one
        // of their own (what `update_template_tx` does).
        update_template_tx(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            None,
            None,
            Some(&[Persona {
                notify_policy: "human".into(),
                ..persona("Mine", Some("gemma-4-e2b@local"))
            }]),
            2_000,
        )
        .await
        .unwrap();

        // Next open.
        ensure_default_participants(&conn).await.unwrap();

        let owned = list_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
            .await
            .unwrap();
        let labels: Vec<&str> = owned.iter().map(|p| p.persona.label.as_str()).collect();
        assert_eq!(
            labels,
            vec!["Mine"],
            "the seed must not re-inject the default agent over the user's edit"
        );
    }

    /// Creating the Default template and its agent is **atomic**. Without
    /// that, a failure between the two writes would commit the template row
    /// alone and *consume the creation signal* — every later open would report
    /// zero changes and skip the agent seed permanently, leaving new spaces
    /// with no assistant and no way back (the state is indistinguishable from a
    /// user who emptied the template on purpose, which
    /// `a_reseed_does_not_refill_an_emptied_default_template` requires us to
    /// respect). The failure is forced deterministically by squatting on the
    /// seeded agent's id, so the plain `INSERT` hits a PK conflict.
    #[tokio::test]
    async fn a_failed_first_seed_leaves_no_half_created_template() {
        // Schema only — `open_memory_migrated` does not seed.
        let db = super::migration_tests::open_memory_migrated().await;
        let conn = fk_conn(&db).await;

        insert_participant(
            &conn,
            &ParticipantEntry {
                id: DEFAULT_TEMPLATE_AGENT_ID,
                owner: ParticipantOwner::Global,
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Squatter", None),
                provider_id: None,
                created_at: 1_000,
            },
        )
        .await
        .unwrap();

        ensure_default_participants(&conn)
            .await
            .expect_err("the agent insert must fail on the id conflict");

        assert!(
            get_space_template(&conn, crate::config::DEFAULT_TEMPLATE_ID)
                .await
                .unwrap()
                .is_none(),
            "a half-created template must roll back, not persist without its agent"
        );

        // …and the seed stays retryable: with the conflict gone, the next open
        // creates both rows.
        conn.execute(
            "DELETE FROM participant WHERE id = ?1",
            (Value::Text(DEFAULT_TEMPLATE_AGENT_ID.to_string()),),
        )
        .await
        .unwrap();
        ensure_default_participants(&conn).await.unwrap();

        assert!(
            get_space_template(&conn, crate::config::DEFAULT_TEMPLATE_ID)
                .await
                .unwrap()
                .is_some()
        );
        let owned = list_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
            .await
            .unwrap();
        assert_eq!(owned.len(), 1, "the retry seeds the agent too");
    }

    /// …and the same for an outright emptied template: absence is a choice.
    #[tokio::test]
    async fn a_reseed_does_not_refill_an_emptied_default_template() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        delete_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
            .await
            .unwrap();
        ensure_default_participants(&conn).await.unwrap();

        assert!(
            list_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
                .await
                .unwrap()
                .is_empty(),
            "a template the user emptied stays empty"
        );
    }

    #[tokio::test]
    async fn notify_policy_check_rejects_bad_value() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        // A value outside ('explicit','human','all') must violate the CHECK.
        let bad = insert_participant(
            &conn,
            &ParticipantEntry {
                id: &uuid::Uuid::now_v7().to_string(),
                owner: ParticipantOwner::Global,
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &Persona {
                    label: "Bad".into(),
                    model_ref: Some("gemma4-31b".into()),
                    system_prompt: None,
                    notify_policy: "sometimes".into(),
                    reasoning_effort: None,
                },
                provider_id: None,
                created_at: 1_000,
            },
        )
        .await;
        assert!(bad.is_err(), "notify_policy CHECK must reject 'sometimes'");
    }

    /// The scope-owned model's central invariant, proven by the FK/CHECK
    /// machinery rather than convention: a reference row (space_participant)
    /// may point ONLY at a global. Referencing a SPACE-owned participant must
    /// fail — its (id, scope='space') tuple has no (id, 'global') match, and the
    /// pinned `participant_scope='global'` echo + composite FK reject it.
    #[tokio::test]
    async fn referencing_a_space_owned_participant_is_structurally_impossible() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space(&conn, "space-i", None, "unlinked", 1_000)
            .await
            .unwrap();
        // A space-OWNED agent (scope='space').
        let owned = uuid::Uuid::now_v7().to_string();
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: &owned,
                owner: ParticipantOwner::Space("space-i"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Owned", Some("m")),
                provider_id: None,
                created_at: 1_000,
            },
        )
        .await
        .unwrap();
        // Referencing it as a global membership must be rejected by the DB.
        let smuggle = conn
            .execute(
                "INSERT INTO space_participant \
                 (space_id, participant_id, participant_scope, role, joined_at) \
                 VALUES ('space-i', ?1, 'global', 'member', 1000)",
                (Value::Text(owned.clone()),),
            )
            .await;
        assert!(
            smuggle.is_err(),
            "a space_participant referencing a space-owned participant must \
             violate the composite FK (only globals are referenceable)"
        );
    }

    /// **A write conditioned on a model strikes nothing once the model has
    /// moved** — on an owned row (`PersonaWrite::model_premise`) and on a
    /// membership's effective model (`update_space_participant_override_if`).
    #[tokio::test]
    async fn a_model_premise_refuses_a_write_once_the_model_moved() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-p",
            None,
            "unlinked",
            1_000,
        )
        .await
        .unwrap();
        let members = space_participants(&conn, "space-p").await.unwrap();
        let agent = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Agent)
            .unwrap()
            .clone();
        let human = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Human)
            .unwrap()
            .clone();
        assert_eq!(agent.source, ParticipantSource::Owned);
        assert_eq!(human.source, ParticipantSource::Referenced);
        let model_of = |id: String| {
            let conn = conn.clone();
            async move {
                space_participants(&conn, "space-p")
                    .await
                    .unwrap()
                    .into_iter()
                    .find(|m| m.participant_id == id)
                    .unwrap()
                    .persona
                    .model_ref
            }
        };

        // Owned row: a stale premise strikes nothing, the current one lands.
        let write = |expected: Option<&str>| PersonaWrite {
            model_ref: Some(Some("newer".into())),
            model_premise: Some(expected.map(str::to_string)),
            ..Default::default()
        };
        assert!(
            !update_participant_config(&conn, &agent.participant_id, &write(Some("moved")), 2_000)
                .await
                .unwrap()
        );
        assert_eq!(
            model_of(agent.participant_id.clone()).await,
            agent.persona.model_ref
        );
        assert!(
            update_participant_config(
                &conn,
                &agent.participant_id,
                &write(agent.persona.model_ref.as_deref()),
                2_000
            )
            .await
            .unwrap()
        );
        assert_eq!(
            model_of(agent.participant_id.clone()).await.as_deref(),
            Some("newer")
        );

        // Membership: the premise is the effective model, override or base.
        let set = |expected: Option<&str>| {
            let conn = conn.clone();
            let expected = expected.map(str::to_string);
            async move {
                update_space_participant_override(
                    &conn,
                    "space-p",
                    HUMAN_PARTICIPANT_ID,
                    &crate::ParticipantOverride {
                        model_ref: Some(Some("pinned".into())),
                        ..Default::default()
                    },
                    Some(expected.as_deref()),
                    2_000,
                )
                .await
                .unwrap()
            }
        };
        assert!(!set(Some("moved")).await, "a stale base premise");
        assert!(
            set(human.persona.model_ref.as_deref()).await,
            "the base it inherits"
        );
        assert_eq!(
            model_of(HUMAN_PARTICIPANT_ID.to_string()).await.as_deref(),
            Some("pinned")
        );
        assert!(
            !set(human.persona.model_ref.as_deref()).await,
            "the override now decides the effective model"
        );
        assert!(set(Some("pinned")).await);
    }

    #[tokio::test]
    async fn instantiate_project_round_trip_preserves_owned_referenced_and_overrides() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        // Instantiate the seeded default template into a fresh space.
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-x",
            None,
            "unlinked",
            1_000,
        )
        .await
        .unwrap();

        assert_eq!(
            space_cascade_limit(&conn, "space-x").await.unwrap(),
            Some(4)
        );
        // The may-decline router is OFF by default: the seeded template carries
        // no router model, so neither does a space born from it.
        assert_eq!(
            get_space_template(&conn, crate::config::DEFAULT_TEMPLATE_ID)
                .await
                .unwrap()
                .unwrap()
                .router_model,
            None
        );
        assert_eq!(space_router_model(&conn, "space-x").await.unwrap(), None);

        // Effective members: You (referenced global, owner) + one owned agent.
        let members = space_participants(&conn, "space-x").await.unwrap();
        assert_eq!(members.len(), 2, "You + one owned agent");
        let you = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Human)
            .unwrap();
        assert_eq!(you.participant_id, HUMAN_PARTICIPANT_ID);
        assert_eq!(you.source, ParticipantSource::Referenced);
        assert_eq!(you.scope, "global");
        assert_eq!(you.role, "owner");
        let agent = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Agent)
            .unwrap();
        assert_eq!(agent.source, ParticipantSource::Owned);
        assert_eq!(agent.scope, "space");
        assert_eq!(
            agent.persona.model_ref.as_deref(),
            Some(crate::config::DEFAULT_MODEL)
        );
        assert_ne!(
            agent.participant_id, DEFAULT_TEMPLATE_AGENT_ID,
            "fresh copy"
        );

        // By-model resolution returns (id, scope) for the action echo.
        assert_eq!(
            space_agent_participant_by_model(&conn, "space-x", crate::config::DEFAULT_MODEL)
                .await
                .unwrap(),
            Some((agent.participant_id.clone(), "space".to_string()))
        );

        // Override the referenced global (You) for this space only, and edit the
        // owned agent's own config.
        assert!(
            update_space_participant_override(
                &conn,
                "space-x",
                HUMAN_PARTICIPANT_ID,
                &crate::ParticipantOverride {
                    label: Some(Some("Mike".into())),
                    ..Default::default()
                },
                None,
                2_000
            )
            .await
            .unwrap()
        );
        update_participant_config(
            &conn,
            &agent.participant_id,
            &PersonaWrite {
                label: Some("Justin".into()),
                model_ref: Some(Some("kimi-k2-6".into())),
                system_prompt: Some(Some("Be terse.".into())),
                notify_policy: Some("all".into()),
                ..Default::default()
            },
            2_000,
        )
        .await
        .unwrap();

        // COALESCE resolution: You now reads "Mike" (override), the agent its edit.
        let members = space_participants(&conn, "space-x").await.unwrap();
        let you = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Human)
            .unwrap();
        assert_eq!(you.persona.label, "Mike", "override wins via COALESCE");
        let agent = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Agent)
            .unwrap();
        assert_eq!(agent.persona.label, "Justin");
        assert_eq!(agent.persona.model_ref.as_deref(), Some("kimi-k2-6"));

        // Turn the may-decline router on for this space, so the projection
        // below carries it exactly like cascade_limit.
        assert!(
            set_space_router_model(&conn, "space-x", Some("router@local"), 2_000)
                .await
                .unwrap()
        );
        assert_eq!(
            space_router_model(&conn, "space-x")
                .await
                .unwrap()
                .as_deref(),
            Some("router@local")
        );

        // Project back into a template: owned agent → template-owned; the You
        // reference (with its override) → a template reference.
        template_from_space_tx(&conn, "space-x", "My Template", "tmpl-x", 2_000)
            .await
            .unwrap();
        let projected = get_space_template(&conn, "tmpl-x").await.unwrap().unwrap();
        assert_eq!(projected.cascade_limit, 4);
        assert_eq!(
            projected.router_model.as_deref(),
            Some("router@local"),
            "template_from_space copies router_model like cascade_limit"
        );

        let owned = list_template_owned_participants(&conn, "tmpl-x")
            .await
            .unwrap();
        assert_eq!(owned.len(), 1, "the edited agent, owned");
        assert_eq!(owned[0].persona.label, "Justin");
        assert_eq!(owned[0].persona.model_ref.as_deref(), Some("kimi-k2-6"));
        assert_eq!(owned[0].persona.system_prompt.as_deref(), Some("Be terse."));
        assert_eq!(owned[0].persona.notify_policy, "all");

        let refs = list_template_participant_refs(&conn, "tmpl-x")
            .await
            .unwrap();
        assert_eq!(refs.len(), 1, "the You reference carried across");
        assert_eq!(refs[0].participant_id, HUMAN_PARTICIPANT_ID);
        assert_eq!(
            refs[0].override_label.as_deref(),
            Some("Mike"),
            "override preserved"
        );

        // Instantiate the projected template → the round-tripped space resolves
        // You to "Mike" (override) and carries the owned edited agent.
        instantiate_template(&conn, "tmpl-x", "space-y", None, "unlinked", 3_000)
            .await
            .unwrap();
        assert_eq!(
            space_router_model(&conn, "space-y")
                .await
                .unwrap()
                .as_deref(),
            Some("router@local"),
            "instantiate_template copies router_model into the new space"
        );
        // …and clearing it back to NULL (the feature off) round-trips.
        assert!(
            set_template_router_model(&conn, "tmpl-x", None)
                .await
                .unwrap()
        );
        assert_eq!(
            get_space_template(&conn, "tmpl-x")
                .await
                .unwrap()
                .unwrap()
                .router_model,
            None
        );
        instantiate_template(&conn, "tmpl-x", "space-z", None, "unlinked", 4_000)
            .await
            .unwrap();
        assert_eq!(space_router_model(&conn, "space-z").await.unwrap(), None);
        let members = space_participants(&conn, "space-y").await.unwrap();
        let you = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Human)
            .unwrap();
        assert_eq!(you.persona.label, "Mike");
        let agent = members
            .iter()
            .find(|m| m.kind == ParticipantKind::Agent)
            .unwrap();
        assert_eq!(agent.source, ParticipantSource::Owned);
        assert_eq!(agent.persona.model_ref.as_deref(), Some("kimi-k2-6"));
    }

    /// Override-COALESCE edge cases: NULL inherits, '' overrides to empty.
    #[tokio::test]
    async fn override_coalesce_inherit_and_empty() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space(&conn, "space-o", None, "unlinked", 1_000)
            .await
            .unwrap();
        ensure_space_participant(&conn, "space-o", HUMAN_PARTICIPANT_ID, "owner", 1_000)
            .await
            .unwrap();

        // No override → inherits the global's label "User".
        let m = space_participants(&conn, "space-o").await.unwrap();
        assert_eq!(m[0].persona.label, "User");

        // '' override → effective empty (override to empty, not inherit).
        update_space_participant_override(
            &conn,
            "space-o",
            HUMAN_PARTICIPANT_ID,
            &crate::ParticipantOverride {
                label: Some(Some("".into())),
                ..Default::default()
            },
            None,
            2_000,
        )
        .await
        .unwrap();
        let m = space_participants(&conn, "space-o").await.unwrap();
        assert_eq!(
            m[0].persona.label, "",
            "empty-string override wins over inherit"
        );

        // NULL override → back to inherit.
        update_space_participant_override(
            &conn,
            "space-o",
            HUMAN_PARTICIPANT_ID,
            &crate::ParticipantOverride {
                label: Some(None),
                ..Default::default()
            },
            None,
            2_000,
        )
        .await
        .unwrap();
        let m = space_participants(&conn, "space-o").await.unwrap();
        assert_eq!(m[0].persona.label, "User", "NULL override inherits again");
    }

    #[tokio::test]
    async fn instantiate_removed_template_fails() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space_template(&conn, "t-gone", "Gone", 4, None, 1_000)
            .await
            .unwrap();
        assert!(
            soft_remove_space_template(&conn, "t-gone", 2_000)
                .await
                .unwrap()
        );
        let r = instantiate_template(&conn, "t-gone", "space-z", None, "unlinked", 3_000).await;
        assert!(r.is_err(), "instantiating a removed template must fail");
    }

    /// **A space's existence is decided by the write, not by a read before
    /// it** — staged as the interleaving that makes the difference visible.
    ///
    /// A disposal of an untouched space travels while the Library still lists
    /// its row, so a rename can be issued after the delete is on its way: the
    /// read says the space is there, the delete commits, and the write then
    /// strikes nothing. A door that took its answer from the read reports
    /// success for a title no row took — and the caller's optimistic edit
    /// stands over a database that never agreed to it, with nothing on screen
    /// to say so. `update_space_title` answers whether a row took it, which is
    /// what lets `rename_space` refuse.
    ///
    /// The roster's door is checked in the same breath, from the other
    /// direction: it has no rows-affected to read, and does not need one — the
    /// foreign key is what refuses it, and a refusal is all its caller needs.
    #[tokio::test]
    async fn a_write_into_a_space_that_has_just_gone_refuses_rather_than_reporting_success() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-race",
            None,
            "unlinked",
            1_000,
        )
        .await
        .unwrap();

        // The read a door would have decided from.
        assert!(
            get_space(&conn, "space-race").await.unwrap().is_some(),
            "the space is there when the door is asked (the premise)"
        );

        // …and the disposal lands between that read and the write.
        assert!(
            discard_space_if_pristine(&conn, "space-race")
                .await
                .unwrap(),
            "the untouched space is disposed of"
        );

        assert!(
            !update_space_title(&conn, "space-race", "Tides", 2_000)
                .await
                .unwrap(),
            "the title write strikes nothing, and says so"
        );

        let err = insert_participant(
            &conn,
            &ParticipantEntry {
                id: "p-race",
                owner: ParticipantOwner::Space("space-race"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Ada", None),
                provider_id: None,
                created_at: 2_000,
            },
        )
        .await
        .expect_err("a roster add into a space that is gone must fail its foreign key");
        assert!(matches!(err, AppError::Database { .. }), "{err:?}");
    }

    /// **A write marks its space before it writes, so even a write that never
    /// lands leaves the space kept.**
    ///
    /// This is the observable end of the ordering rule. `conn.execute`
    /// autocommits, so if `insert_participant` stamped *after* its insert there
    /// would be a moment when the new participant is durable and its space
    /// still reads pristine — a disposal interleaving there deletes the space
    /// and the row together, and the stamp that follows finds nothing to
    /// update. Marking first makes that window impossible, and the price is
    /// visible here: a refused insert marks a space nothing changed. Keeping a
    /// listing row is the error worth making.
    #[tokio::test]
    async fn a_failed_participant_insert_still_marks_its_space() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-mark",
            None,
            "unlinked",
            1_000,
        )
        .await
        .unwrap();
        assert!(
            pristine_space_ids(&conn)
                .await
                .unwrap()
                .contains(&"space-mark".to_string()),
            "a fresh instantiation is pristine (the premise)"
        );

        // The insert fails on the primary key — a stand-in for every way a
        // statement after the stamp can refuse (a full disk, a constraint a
        // future column adds).
        let taken = HUMAN_PARTICIPANT_ID;
        let err = insert_participant(
            &conn,
            &ParticipantEntry {
                id: taken,
                owner: ParticipantOwner::Space("space-mark"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Ada", None),
                provider_id: None,
                created_at: 2_000,
            },
        )
        .await
        .expect_err("inserting a participant at a taken id must fail");
        assert!(matches!(err, AppError::Database { .. }), "{err:?}");

        assert!(
            !pristine_space_ids(&conn)
                .await
                .unwrap()
                .contains(&"space-mark".to_string()),
            "the space is marked anyway — the stamp precedes the statement it \
             covers, so no interleaving can see a durable change beside an \
             untouched space"
        );
    }

    /// **A failed instantiation leaves no space at all.** These are several
    /// statements over one database, so before the transaction a failure
    /// partway left a durable `space` row carrying some or none of its
    /// membership — a conversation nobody could be told about, which every
    /// caller reasonably reads as "nothing was written" (the GUI's ⌘N drops its
    /// registry entry on exactly that reading).
    ///
    /// The fault is injected the only way a mid-instantiation failure can be
    /// staged deterministically: a template reference naming a participant that
    /// does not exist, written on a connection with FK enforcement off (turso's
    /// default), so the copy of it into `space_participant` — several
    /// statements *after* the space row and its owned agents — hits the
    /// composite FK. What a full disk or a future constraint would do to the
    /// same door, at a step we can name.
    #[tokio::test]
    async fn a_failed_instantiation_leaves_no_space_at_all() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        // The seeded default template already owns an agent, so the rollback
        // has copied rows of both kinds to take back.
        let owned_before =
            list_template_owned_participants(&conn, crate::config::DEFAULT_TEMPLATE_ID)
                .await
                .unwrap();
        assert!(
            !owned_before.is_empty(),
            "the default template owns an agent"
        );

        let raw = db.connect().unwrap(); // FKs off — the staging connection
        raw.execute(
            "INSERT INTO space_template_participant \
             (template_id, participant_id, participant_scope, role, joined_at) \
             VALUES (?1, 'no-such-participant', 'global', 'member', 1)",
            (Value::Text(crate::config::DEFAULT_TEMPLATE_ID.to_string()),),
        )
        .await
        .unwrap();

        let err = instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-partial",
            None,
            "unlinked",
            1_000,
        )
        .await
        .expect_err("copying a reference to a participant that does not exist must fail");
        assert!(matches!(err, AppError::Database { .. }), "{err:?}");

        // Zero state, all three ways it could have been left behind.
        assert!(
            get_space(&conn, "space-partial").await.unwrap().is_none(),
            "the space row is rolled back with everything else"
        );
        assert!(
            space_participants(&conn, "space-partial")
                .await
                .unwrap()
                .is_empty(),
            "and no membership survives it"
        );
        let mut rows = conn
            .query(
                "SELECT COUNT(*) FROM participant WHERE owner_space_id = ?1",
                (Value::Text("space-partial".to_string()),),
            )
            .await
            .unwrap();
        let owned_after: i64 = rows.next().await.unwrap().unwrap().get(0).unwrap();
        assert_eq!(owned_after, 0, "nor any agent copied for it");
    }

    /// PR #221 review comment 2: the template-update replacement is atomic. A
    /// failure mid-replacement must roll back — the owned participant set (and
    /// the settings) are left exactly as they were, so a concurrent reader
    /// never sees a destroyed/partial set and no `Change::Templates` fires
    /// (the caller emits only after this returns `Ok`).
    #[tokio::test]
    async fn update_template_tx_rolls_back_on_failure() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space_template(&conn, "t-atomic", "Orig", 4, None, 1_000)
            .await
            .unwrap();
        for (pid, label, model) in [("a1", "One", "m1"), ("a2", "Two", "m2")] {
            insert_participant(
                &conn,
                &ParticipantEntry {
                    id: pid,
                    owner: ParticipantOwner::Template("t-atomic"),
                    kind: ParticipantKind::Agent,
                    role: "member",
                    persona: &persona(label, Some(model)),
                    provider_id: None,
                    created_at: 1_000,
                },
            )
            .await
            .unwrap();
        }

        // Replacement whose SECOND participant has an invalid notify_policy —
        // its insert violates the CHECK mid-transaction, forcing a rollback.
        let bad = [
            persona("New1", Some("nm1")),
            Persona {
                notify_policy: "bogus".into(),
                ..persona("New2", Some("nm2"))
            },
        ];
        let r = update_template_tx(
            &conn,
            "t-atomic",
            Some("Renamed"),
            Some(9),
            Some(&bad),
            2_000,
        )
        .await;
        assert!(r.is_err(), "a mid-replacement CHECK violation must fail");

        // Atomicity: owned set unchanged (not destroyed, not partially rebuilt).
        let after = list_template_owned_participants(&conn, "t-atomic")
            .await
            .unwrap();
        let labels: Vec<&str> = after.iter().map(|p| p.persona.label.as_str()).collect();
        assert_eq!(labels, vec!["One", "Two"], "owned set survives rollback");
        // …and the settings rolled back too (one transaction).
        let tmpl = get_space_template(&conn, "t-atomic")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(tmpl.title, "Orig");
        assert_eq!(tmpl.cascade_limit, 4);
    }

    #[tokio::test]
    async fn a_write_transaction_keeps_only_what_succeeded() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        let template = |id: &'static str| insert_space_template(&conn, id, "T", 4, None, 1);

        write_tx(&conn, template("kept")).await.unwrap();
        let failed: Result<(), AppError> = write_tx(&conn, async {
            template("failed").await?;
            Err(AppError::Config {
                message: "no".into(),
            })
        })
        .await;
        assert!(matches!(failed, Err(AppError::Config { .. })));
        let refused = write_tx_unless_refused(&conn, async {
            template("refused").await?;
            Ok(Err::<(), _>("refused"))
        })
        .await
        .unwrap();
        assert_eq!(refused, Err("refused"));
        // They do not nest: the inner one fails, and takes the outer with it.
        write_tx(&conn, async {
            template("outer").await?;
            write_tx(&conn, template("inner")).await
        })
        .await
        .expect_err("a transaction inside a transaction");
        // The connection is out of every one of them, and writes again.
        write_tx(&conn, template("last")).await.unwrap();

        for (id, stands) in [
            ("kept", true),
            ("failed", false),
            ("refused", false),
            ("outer", false),
            ("inner", false),
            ("last", true),
        ] {
            let found = get_space_template(&conn, id).await.unwrap().is_some();
            assert_eq!(found, stands, "{id}");
        }
    }

    /// REGRESSION: a commit that failed left the connection inside its
    /// transaction, so every later write on it failed too. A deferred foreign
    /// key is checked by the commit itself.
    #[tokio::test]
    async fn a_commit_that_fails_is_rolled_back() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        for sql in [
            "CREATE TABLE owner (id INTEGER PRIMARY KEY)",
            "CREATE TABLE owned (owner_id INTEGER \
             REFERENCES owner(id) DEFERRABLE INITIALLY DEFERRED)",
        ] {
            conn.execute(sql, ()).await.unwrap();
        }
        let own = |id: i64| {
            let conn = conn.clone();
            async move {
                conn.execute("INSERT INTO owned VALUES (?1)", (id,))
                    .await
                    .map_err(AppError::db)
            }
        };
        write_tx(&conn, async {
            own(1).await.expect("the insert itself is allowed");
            Ok(())
        })
        .await
        .expect_err("the commit finds no such owner");

        write_tx(&conn, async {
            conn.execute("INSERT INTO owner VALUES (2)", ())
                .await
                .map_err(AppError::db)?;
            own(2).await
        })
        .await
        .expect("the connection writes again");
        let mut rows = conn.query("SELECT owner_id FROM owned", ()).await.unwrap();
        let row = rows.next().await.unwrap().expect("the second row");
        assert_eq!(row.get::<i64>(0).unwrap(), 2);
        assert!(rows.next().await.unwrap().is_none(), "the first is gone");
    }

    /// REGRESSION: a template whose creation failed partway stayed, listed and
    /// instantiable, with the agents written before the failure.
    #[tokio::test]
    async fn a_template_that_could_not_be_created_whole_is_not_created() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        // The second agent's notify_policy violates the CHECK.
        let bad = ["explicit", "bogus"].map(|policy| Persona {
            notify_policy: policy.into(),
            ..persona("Agent", Some("m"))
        });
        create_template_tx(&conn, "t-new", "New", 4, &bad, 1_000)
            .await
            .expect_err("the second agent cannot be written");
        assert!(get_space_template(&conn, "t-new").await.unwrap().is_none());
        assert!(
            list_template_owned_participants(&conn, "t-new")
                .await
                .unwrap()
                .is_empty()
        );

        // From a space: its owned agents are copied, then its references fail.
        instantiate_template(
            &conn,
            crate::config::DEFAULT_TEMPLATE_ID,
            "space-t",
            None,
            "unlinked",
            1_000,
        )
        .await
        .unwrap();
        conn.execute(
            "CREATE TRIGGER refuse_references BEFORE INSERT ON space_template_participant \
             BEGIN SELECT RAISE(ABORT, 'refused'); END",
            (),
        )
        .await
        .unwrap();
        template_from_space_tx(&conn, "space-t", "Copy", "t-copy", 2_000)
            .await
            .expect_err("the references cannot be written");
        assert!(get_space_template(&conn, "t-copy").await.unwrap().is_none());
        assert!(
            list_template_owned_participants(&conn, "t-copy")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn update_template_tx_commits_a_valid_replacement() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space_template(&conn, "t-ok", "Orig", 4, None, 1_000)
            .await
            .unwrap();
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: "a1",
                owner: ParticipantOwner::Template("t-ok"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Old", Some("m")),
                provider_id: None,
                created_at: 1_000,
            },
        )
        .await
        .unwrap();

        let new: Vec<Persona> = vec![Persona {
            notify_policy: "human".into(),
            ..persona("Fresh", Some("nm"))
        }];
        update_template_tx(&conn, "t-ok", Some("Renamed"), Some(7), Some(&new), 2_000)
            .await
            .unwrap();

        let after = list_template_owned_participants(&conn, "t-ok")
            .await
            .unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].persona.label, "Fresh");
        assert_eq!(after[0].persona.notify_policy, "human");
        let tmpl = get_space_template(&conn, "t-ok").await.unwrap().unwrap();
        assert_eq!(tmpl.title, "Renamed");
        assert_eq!(tmpl.cascade_limit, 7);
    }

    /// **The removal's decision belongs to its write** (Codex review, PR #279).
    ///
    /// `remove_space_participant` used to read the participant, see a
    /// space-owned row, and *then* soft-remove it. Between those two steps
    /// another window's promotion can commit — and the interleave is played out
    /// literally below, with the same two primitives the old code used. The
    /// stale soft-remove lands on the now-**global** row: the agent is retired
    /// from the library the instant it was shared, its brand-new notebook is
    /// left unarchived (only retirement archives it), and neither caller saw an
    /// error. Promotion is one-way, so there is no way back.
    ///
    /// The cure is not a fresher read but no read at all: the ownership test
    /// rides in the soft-remove's own `WHERE`, so after the same interleave the
    /// new door strikes nothing and ends the membership instead — leaving the
    /// shared agent alive with the reference row promotion created marked
    /// `left_at`.
    #[tokio::test]
    async fn a_removal_decided_before_a_promotion_cannot_retire_the_shared_agent() {
        async fn fixture(conn: &Connection, space: &str, agent: &str) {
            insert_space(conn, space, Some("Home"), "unlinked", 1)
                .await
                .unwrap();
            insert_participant(
                conn,
                &ParticipantEntry {
                    id: agent,
                    owner: ParticipantOwner::Space(space),
                    kind: ParticipantKind::Agent,
                    role: "member",
                    persona: &persona("Cartographer", None),
                    provider_id: None,
                    created_at: 1,
                },
            )
            .await
            .unwrap();
        }
        async fn promote(conn: &Connection, space: &str, agent: &str, notebook: &str) {
            promote_participant_tx(
                conn,
                &Promotion {
                    participant_id: agent,
                    home_space_id: space,
                    role: "member",
                    notebook_space_id: notebook,
                    notebook_title: "Cartographer — notebook",
                    persona: None,
                    grant: None,
                    now: 2,
                },
            )
            .await
            .unwrap();
        }

        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        // --- the old shape, played out ------------------------------------
        fixture(&conn, "s-old", "p-old").await;
        let read = get_participant(&conn, "p-old").await.unwrap().unwrap();
        assert_eq!(read.scope, "space", "the read that decided");
        promote(&conn, "s-old", "p-old", "nb-old").await;
        // ...and the write it decided on, arriving after the share landed.
        assert!(
            soft_remove_participant(&conn, "p-old", 3).await.unwrap(),
            "the unguarded soft-remove reports success"
        );
        let wrecked = get_participant(&conn, "p-old").await.unwrap().unwrap();
        assert_eq!(wrecked.scope, "global");
        assert!(
            wrecked.removed_at.is_some(),
            "the shared agent was retired by a removal aimed at a space-owned one"
        );
        assert!(
            !space_is_archived(&conn, "nb-old").await.unwrap(),
            "and its notebook was orphaned — nothing archived it"
        );

        // --- the same interleave, through the door that decides at the write
        fixture(&conn, "s-new", "p-new").await;
        let read = get_participant(&conn, "p-new").await.unwrap().unwrap();
        assert_eq!(read.scope, "space");
        promote(&conn, "s-new", "p-new", "nb-new").await;
        assert_eq!(
            remove_space_participant_tx(&conn, "s-new", "p-new", 3)
                .await
                .unwrap()
                .outcome,
            SpaceRemoval::Left,
            "the premise expired, so the removal ends the membership instead"
        );
        let survivor = get_participant(&conn, "p-new").await.unwrap().unwrap();
        assert_eq!(survivor.scope, "global");
        assert!(
            survivor.removed_at.is_none(),
            "the shared agent survives its home space's removal"
        );
        assert!(
            space_participants(&conn, "s-new")
                .await
                .unwrap()
                .iter()
                .all(|p| p.participant_id != "p-new"),
            "and it is no longer a member of the space it left"
        );

        // The ordinary case still soft-removes: a row this space really owns.
        fixture(&conn, "s-owned", "p-owned").await;
        assert_eq!(
            remove_space_participant_tx(&conn, "s-owned", "p-owned", 3)
                .await
                .unwrap()
                .outcome,
            SpaceRemoval::SoftRemoved
        );
        assert!(
            get_participant(&conn, "p-owned")
                .await
                .unwrap()
                .unwrap()
                .removed_at
                .is_some()
        );
        // And a second removal has nothing left to end.
        assert_eq!(
            remove_space_participant_tx(&conn, "s-owned", "p-owned", 4)
                .await
                .unwrap()
                .outcome,
            SpaceRemoval::NothingToDo
        );
    }

    /// **A join decides at its write** (Codex review, PR #279). The caller reads
    /// the participant first — for its typed refusals — but a read cannot answer
    /// for a write that lands after it: a retirement committing in between left
    /// a durable membership row joined *after* retirement. The old shape's two
    /// halves are played out around a retirement below, then the same interleave
    /// goes through the guarded insert.
    #[tokio::test]
    async fn a_join_decided_before_a_retirement_inserts_no_membership() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space(&conn, "s", Some("Home"), "unlinked", 1)
            .await
            .unwrap();
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: "g",
                owner: ParticipantOwner::Global,
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Ada", None),
                provider_id: None,
                created_at: 1,
            },
        )
        .await
        .unwrap();

        // The read that decided: live and global.
        let read = get_participant(&conn, "g").await.unwrap().unwrap();
        assert!(read.removed_at.is_none());
        // ...the retirement...
        assert!(soft_remove_participant(&conn, "g", 2).await.unwrap());
        // ...and the write it decided on, now guarded.
        assert!(
            !ensure_space_participant(&conn, "s", "g", "member", 3)
                .await
                .unwrap(),
            "the premise expired, so the insert strikes nothing"
        );
        assert!(
            space_participants(&conn, "s")
                .await
                .unwrap()
                .iter()
                .all(|m| m.participant_id != "g"),
            "and no membership row was left behind"
        );

        // The ordinary case still joins, and stays idempotent.
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: "h",
                owner: ParticipantOwner::Global,
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Bo", None),
                provider_id: None,
                created_at: 1,
            },
        )
        .await
        .unwrap();
        assert!(
            ensure_space_participant(&conn, "s", "h", "member", 3)
                .await
                .unwrap()
        );
        assert!(
            !ensure_space_participant(&conn, "s", "h", "member", 4)
                .await
                .unwrap(),
            "re-adding an existing member changes nothing"
        );
    }

    /// **A departure is not an absence.** Leaving is soft, so the row stays on
    /// the space's primary key; an insert-only join struck nothing and the
    /// membership could never be given back (Codex review, PR #280). The three
    /// things the upsert has to get right, in one place: the revive, the
    /// premise still riding it, and the live row it must not touch.
    #[tokio::test]
    async fn a_membership_that_left_is_revived_and_a_live_one_is_left_alone() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;
        insert_space(&conn, "s", Some("Home"), "unlinked", 1)
            .await
            .unwrap();
        for (id, label) in [("g", "Ada"), ("r", "Cy"), ("t", "User")] {
            insert_participant(
                &conn,
                &ParticipantEntry {
                    id,
                    owner: ParticipantOwner::Global,
                    kind: ParticipantKind::Agent,
                    role: "member",
                    persona: &persona(label, None),
                    provider_id: None,
                    created_at: 1,
                },
            )
            .await
            .unwrap();
        }

        // It joined, then left.
        assert!(
            ensure_space_participant(&conn, "s", "g", "member", 2)
                .await
                .unwrap()
        );
        assert!(leave_space_participant(&conn, "s", "g", 3).await.unwrap());
        assert!(
            space_participants(&conn, "s")
                .await
                .unwrap()
                .iter()
                .all(|m| m.participant_id != "g"),
            "a member that left is not a member"
        );

        // Inviting it back revives that row — one membership, the new role.
        assert!(
            ensure_space_participant(&conn, "s", "g", "observer", 4)
                .await
                .unwrap(),
            "the membership came back, so the write reports a change"
        );
        let roster = space_participants(&conn, "s").await.unwrap();
        let back: Vec<_> = roster.iter().filter(|m| m.participant_id == "g").collect();
        assert_eq!(back.len(), 1, "revived, not duplicated");
        assert_eq!(back[0].role, "observer", "the requested role rides it");

        // The premise rides the revive as it rides the insert: a retired
        // participant's departed row stays departed.
        assert!(
            ensure_space_participant(&conn, "s", "r", "member", 5)
                .await
                .unwrap()
        );
        assert!(leave_space_participant(&conn, "s", "r", 6).await.unwrap());
        assert!(soft_remove_participant(&conn, "r", 7).await.unwrap());
        assert!(
            !ensure_space_participant(&conn, "s", "r", "member", 8)
                .await
                .unwrap(),
            "a retired participant cannot be revived into a space either"
        );
        assert!(
            space_participants(&conn, "s")
                .await
                .unwrap()
                .iter()
                .all(|m| m.participant_id != "r")
        );

        // And a **live** membership is not rewritten — what the template
        // instantiation's copied human reference depends on (it is inserted
        // with the template's own role and overrides, and the `ensure` that
        // follows must leave both standing).
        insert_participant_ref(
            &conn,
            RosterOwner::Space("s"),
            &ParticipantRefRow {
                participant_id: "t".into(),
                role: "member".into(),
                joined_at: 9,
                override_label: Some("Scribe".into()),
                override_model_ref: None,
                override_system_prompt: None,
                override_notify_policy: None,
            },
            true,
        )
        .await
        .unwrap();
        assert!(
            !ensure_space_participant(&conn, "s", "t", "owner", 10)
                .await
                .unwrap(),
            "a live membership is already what it is"
        );
        let kept = space_participants(&conn, "s")
            .await
            .unwrap()
            .into_iter()
            .find(|m| m.participant_id == "t")
            .expect("still a member");
        assert_eq!(kept.role, "member", "its role was not overwritten");
        assert_eq!(
            kept.persona.label, "Scribe",
            "nor were the overrides it was inserted with"
        );
    }

    /// Batched reference reads match single-action `reference_antecedents`
    /// identically across multi-chunk spines, cross-space overrides, backlinks,
    /// unvalidated non-post references, and duplicate inputs, while bounding
    /// SQL query count to `ceil(unique_ids / chunk_size)`.
    #[tokio::test]
    async fn reference_antecedents_batch_matches_single_action_and_pages_chunks() {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        insert_space(&conn, "space-a", Some("Space A"), "unlinked", 1)
            .await
            .unwrap();
        insert_space(&conn, "space-b", Some("Space B"), "unlinked", 2)
            .await
            .unwrap();
        let human = HUMAN_PARTICIPANT_ID;
        insert_space_participant(&conn, "space-a", human, "owner", 1)
            .await
            .unwrap();
        insert_space_participant(&conn, "space-b", human, "owner", 2)
            .await
            .unwrap();
        update_space_participant_override(
            &conn,
            "space-b",
            human,
            &crate::ParticipantOverride {
                label: Some(Some("Space-B Alias".into())),
                ..Default::default()
            },
            None,
            2,
        )
        .await
        .unwrap();

        let mk_action =
            |id: &str, space: &str, participant: &str, item: &str, kind: &str, ts: i64| {
                ActionEntry {
                    id: id.into(),
                    item_id: item.into(),
                    ..ActionEntry::new(
                        ActionType::parse(kind).unwrap(),
                        space.into(),
                        participant.into(),
                        ts,
                    )
                }
            };

        // Source post in space-b (tests cross-space author override label).
        insert_action(
            &conn,
            &mk_action("src-b", "space-b", human, "item-src-b", "user_input", 10),
        )
        .await
        .unwrap();
        insert_text_content_block(
            &conn,
            "cb-src-b",
            "src-b",
            0,
            "text",
            "remote secret phrase",
        )
        .await
        .unwrap();

        // A non-post trace action in space-a (tests unvalidated reference withholding).
        insert_action(
            &conn,
            &mk_action(
                "trace-nonpost",
                "space-a",
                human,
                "item-trace",
                "tool_call",
                11,
            ),
        )
        .await
        .unwrap();
        insert_tool_use_content_block(&conn, "cb-trace", "trace-nonpost", 0, "echo", "c1", "{}")
            .await
            .unwrap();

        // 270 posts in space-a (> SQL_IN_CHUNK_SIZE = 256) to exercise real paging.
        let mut action_ids = Vec::with_capacity(270);
        for i in 0..270usize {
            let aid = format!("p-{i:04}");
            let iid = format!("i-{i:04}");
            let cbid = format!("cb-{i:04}");
            insert_action(
                &conn,
                &mk_action(&aid, "space-a", human, &iid, "user_input", 100 + i as i64),
            )
            .await
            .unwrap();
            insert_text_content_block(
                &conn,
                &cbid,
                &aid,
                0,
                "text",
                &format!("post body {i} with quoted span"),
            )
            .await
            .unwrap();
            action_ids.push(aid);
        }

        // Attach varied references at sparse positions spanning both chunks:
        // - multi-reference post (range quote + cross-space quote + backlink)
        // - post at chunk boundary (255, 256)
        // - unvalidated reference to a non-post action
        insert_reference_antecedent(
            &conn,
            &action_ids[5],
            &action_ids[0],
            1,
            Some("cb-0000"),
            Some(0),
            Some(11),
            Some("first note"),
            None,
        )
        .await
        .unwrap();
        insert_reference_antecedent(
            &conn,
            &action_ids[5],
            "src-b",
            2,
            Some("cb-src-b"),
            Some(7),
            Some(13),
            None,
            None,
        )
        .await
        .unwrap();
        insert_reference_antecedent(
            &conn,
            &action_ids[5],
            &action_ids[1],
            3,
            None,
            None,
            None,
            Some("plain backlink"),
            None,
        )
        .await
        .unwrap();
        insert_reference_antecedent(
            &conn,
            &action_ids[255],
            &action_ids[2],
            1,
            Some("cb-0002"),
            Some(0),
            Some(9),
            None,
            None,
        )
        .await
        .unwrap();
        insert_reference_antecedent(
            &conn,
            &action_ids[256],
            "trace-nonpost",
            1,
            Some("cb-trace"),
            Some(0),
            Some(2),
            None,
            None,
        )
        .await
        .unwrap();

        // Empty input issues zero queries.
        let (empty_map, empty_queries) =
            reference_antecedents_batch_chunked(&conn, &[], SQL_IN_CHUNK_SIZE)
                .await
                .unwrap();
        assert!(empty_map.is_empty());
        assert_eq!(empty_queries, 0);

        // Include duplicate ids across chunk boundaries to prove dedup prevents
        // duplicate edges and extra queries.
        let mut with_dups: Vec<&str> = action_ids.iter().map(String::as_str).collect();
        with_dups.push(action_ids[5].as_str());
        with_dups.push(action_ids[256].as_str());

        let (batched, queries) =
            reference_antecedents_batch_chunked(&conn, &with_dups, SQL_IN_CHUNK_SIZE)
                .await
                .unwrap();
        assert_eq!(
            queries, 2,
            "270 distinct actions must take 2 batched queries, not 270"
        );

        let (small_chunked, small_queries) =
            reference_antecedents_batch_chunked(&conn, &with_dups, 7)
                .await
                .unwrap();
        assert_eq!(small_queries, 270usize.div_ceil(7));
        assert_eq!(batched, small_chunked);

        // Exact equivalence against the per-action oracle for every action.
        for aid in &action_ids {
            let expected = reference_antecedents(&conn, aid).await.unwrap();
            let actual = batched.get(aid).map(Vec::as_slice).unwrap_or(&[]);
            assert_eq!(actual, expected.as_slice(), "mismatch for {aid}");
        }
        assert_eq!(
            batched.len(),
            3,
            "only actions with references populate the map"
        );
        assert_eq!(
            batched[&action_ids[5]][1].antecedent_author_label, "Space-B Alias",
            "cross-space author override preserved"
        );
        assert!(
            !batched[&action_ids[256]][0].is_quotable(),
            "non-post reference stays non-quotable"
        );
    }

    /// Two-phase batched first-person trace loading deduplicates trace action
    /// ids across spine inferences BEFORE fetching bulky `content_block` rows,
    /// preserves spine-order ownership (even when ids are non-lexicographic),
    /// handles legacy/malformed/multi-block rows, and matches the per-inference
    /// `assembly_trace_blocks` oracle byte-for-byte.
    #[tokio::test]
    async fn assembly_trace_blocks_for_inferences_dedups_before_fetching_blocks_and_matches_oracle()
    {
        let db = open_memory_fresh().await;
        let conn = fk_conn(&db).await;

        insert_space(&conn, "space-tr", Some("Trace Room"), "unlinked", 1)
            .await
            .unwrap();
        let human = HUMAN_PARTICIPANT_ID;
        insert_space_participant(&conn, "space-tr", human, "owner", 1)
            .await
            .unwrap();
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: "agent-a",
                owner: ParticipantOwner::Space("space-tr"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Ada", None),
                provider_id: None,
                created_at: 1,
            },
        )
        .await
        .unwrap();
        insert_participant(
            &conn,
            &ParticipantEntry {
                id: "agent-b",
                owner: ParticipantOwner::Space("space-tr"),
                kind: ParticipantKind::Agent,
                role: "member",
                persona: &persona("Bo", None),
                provider_id: None,
                created_at: 1,
            },
        )
        .await
        .unwrap();

        let mk_action =
            |id: &str, participant: &str, item: &str, kind: &str, ts: i64| ActionEntry {
                id: id.into(),
                item_id: item.into(),
                ..ActionEntry::new(
                    ActionType::parse(kind).unwrap(),
                    "space-tr".into(),
                    participant.into(),
                    ts,
                )
            };

        // Another participant's trace in the same space (must never be loaded
        // for agent-a's spine).
        insert_action(
            &conn,
            &mk_action("b-tc", "agent-b", "i-b-tc", "tool_call", 5),
        )
        .await
        .unwrap();
        insert_tool_use_content_block(&conn, "cb-b-tc", "b-tc", 0, "echo", "bc1", "{\"b\":1}")
            .await
            .unwrap();
        insert_action(
            &conn,
            &mk_action("b-inf", "agent-b", "i-b-inf", "inference", 6),
        )
        .await
        .unwrap();
        insert_context_assembly(&conn, "ca-b", "b-inf", None, None, false, 6)
            .await
            .unwrap();
        insert_context_assembly_action(&conn, "ca-b", "b-tc", 0)
            .await
            .unwrap();

        // A traceless inference of agent-a alone must issue 0 Phase-2 queries
        // even though `space_has_trace_actions` is true (because of agent-b).
        insert_action(
            &conn,
            &mk_action("a-legacy-no-ca", "agent-a", "i-a-legacy", "inference", 7),
        )
        .await
        .unwrap();
        assert!(space_has_trace_actions(&conn, "space-tr").await.unwrap());
        let (no_trace_map, no_trace_stats) = assembly_trace_blocks_for_inferences_chunked(
            &conn,
            &["a-legacy-no-ca"],
            SQL_IN_CHUNK_SIZE,
        )
        .await
        .unwrap();
        assert!(no_trace_map.is_empty());
        assert_eq!(no_trace_stats.phase1_queries, 1);
        assert_eq!(no_trace_stats.phase2_queries, 0);
        assert_eq!(no_trace_stats.block_rows_fetched, 0);

        // Build a 30-turn cumulative spine with deliberately non-lexicographic
        // inference ids ("z-inf-000" precedes "a-inf-001" ...), a legacy turn
        // with no context_assembly, a turn with no new tools, parallel tool_use
        // blocks, public narration and excluded thinking blocks, and a malformed block-less
        // tool_call.
        let mut spine: Vec<String> = vec!["a-legacy-no-ca".into()];
        let mut cumulative_fed: Vec<String> = Vec::new();
        let mut expected_unique_trace_actions = 0usize;
        let mut expected_unique_block_rows = 0usize;
        let bulky_payload = "x".repeat(4096);

        for turn in 0..30usize {
            let inf_id = if turn == 0 {
                "z-inf-000".to_string()
            } else {
                format!("a-inf-{turn:03}")
            };
            let post_id = format!("u-{turn:03}");
            insert_action(
                &conn,
                &mk_action(
                    &post_id,
                    human,
                    &format!("iu-{turn:03}"),
                    "user_input",
                    100 + (turn as i64) * 10,
                ),
            )
            .await
            .unwrap();
            cumulative_fed.push(post_id);

            if turn == 5 {
                // Turn with NO new tools — only replays earlier turns' traces.
            } else if turn == 6 {
                // Legacy/malformed tool_call with no tool_use block.
                let empty_tc = "tc-empty-006".to_string();
                insert_action(
                    &conn,
                    &mk_action(
                        &empty_tc,
                        "agent-a",
                        "itc-empty-006",
                        "tool_call",
                        100 + (turn as i64) * 10 + 1,
                    ),
                )
                .await
                .unwrap();
                cumulative_fed.push(empty_tc);
                expected_unique_trace_actions += 1;
            } else {
                let tc_id = format!("tc-{turn:03}");
                let tr_id = format!("tr-{turn:03}");
                insert_action(
                    &conn,
                    &mk_action(
                        &tc_id,
                        "agent-a",
                        &format!("itc-{turn:03}"),
                        "tool_call",
                        100 + (turn as i64) * 10 + 1,
                    ),
                )
                .await
                .unwrap();
                if turn == 0 {
                    // Only the thinking block is private.
                    insert_text_content_block(&conn, "cb-tc0-th", &tc_id, 0, "thinking", "hidden")
                        .await
                        .unwrap();
                    insert_tool_use_content_block(
                        &conn,
                        "cb-tc0-u1",
                        &tc_id,
                        1,
                        "echo",
                        "call-0a",
                        "{\"a\":1}",
                    )
                    .await
                    .unwrap();
                    insert_text_content_block(&conn, "cb-tc0-tx", &tc_id, 2, "text", "narration")
                        .await
                        .unwrap();
                    insert_tool_use_content_block(
                        &conn,
                        "cb-tc0-u2",
                        &tc_id,
                        3,
                        "echo",
                        "call-0b",
                        "{\"b\":2}",
                    )
                    .await
                    .unwrap();
                    expected_unique_block_rows += 3;
                } else {
                    insert_tool_use_content_block(
                        &conn,
                        &format!("cb-tc-{turn:03}"),
                        &tc_id,
                        0,
                        "echo",
                        &format!("call-{turn}"),
                        &format!("{{\"turn\":{turn}}}"),
                    )
                    .await
                    .unwrap();
                    expected_unique_block_rows += 1;
                }

                insert_action(
                    &conn,
                    &mk_action(
                        &tr_id,
                        "agent-a",
                        &format!("itr-{turn:03}"),
                        "tool_result",
                        100 + (turn as i64) * 10 + 2,
                    ),
                )
                .await
                .unwrap();
                insert_tool_result_content_block(
                    &conn,
                    &format!("cb-tr-{turn:03}"),
                    &tr_id,
                    0,
                    &format!("call-{turn}"),
                    &format!("res-{turn}:{bulky_payload}"),
                )
                .await
                .unwrap();
                expected_unique_trace_actions += 2;
                expected_unique_block_rows += 1;

                cumulative_fed.push(tc_id);
                cumulative_fed.push(tr_id);
            }

            insert_action(
                &conn,
                &mk_action(
                    &inf_id,
                    "agent-a",
                    &format!("iinf-{turn:03}"),
                    "inference",
                    100 + (turn as i64) * 10 + 3,
                ),
            )
            .await
            .unwrap();
            let ca_id = format!("ca-{turn:03}");
            insert_context_assembly(&conn, &ca_id, &inf_id, None, None, false, 100 + turn as i64)
                .await
                .unwrap();
            for (pos, aid) in cumulative_fed.iter().enumerate() {
                insert_context_assembly_action(&conn, &ca_id, aid, pos as i64)
                    .await
                    .unwrap();
            }
            cumulative_fed.push(inf_id.clone());
            spine.push(inf_id);
        }

        // Oracle: the legacy per-inference `assembly_trace_blocks` loop with
        // spine-order deduplication.
        let mut oracle_seen = std::collections::HashSet::new();
        let mut oracle_out: std::collections::HashMap<String, Vec<TraceBlockRow>> =
            std::collections::HashMap::new();
        let mut oracle_rows_fetched = 0usize;
        for inf_id in &spine {
            let blocks = assembly_trace_blocks(&conn, inf_id).await.unwrap();
            oracle_rows_fetched += blocks.len();
            let mut kept = Vec::new();
            let mut idx = 0;
            while idx < blocks.len() {
                let aid = blocks[idx].action_id.as_str();
                let end = blocks[idx..]
                    .iter()
                    .position(|b| b.action_id != aid)
                    .map(|p| idx + p)
                    .unwrap_or(blocks.len());
                if oracle_seen.insert(aid.to_string()) {
                    kept.extend(blocks[idx..end].iter().map(|b| TraceBlockRow {
                        action_id: b.action_id.clone(),
                        action_type: b.action_type,
                        block: b.block.clone(),
                    }));
                }
                idx = end;
            }
            if !kept.is_empty() {
                oracle_out.insert(inf_id.clone(), kept);
            }
        }

        let spine_refs: Vec<&str> = spine.iter().map(String::as_str).collect();
        let (actual, stats) =
            assembly_trace_blocks_for_inferences_chunked(&conn, &spine_refs, SQL_IN_CHUNK_SIZE)
                .await
                .unwrap();
        assert_eq!(
            actual, oracle_out,
            "batched two-phase trace load must match oracle"
        );
        assert!(
            actual.contains_key("z-inf-000"),
            "non-lexicographic earliest inference claims turn-0 traces"
        );
        assert!(
            !actual.contains_key("a-inf-005"),
            "turn with only replayed traces produces no duplicate blocks"
        );
        assert!(
            !actual.contains_key("a-inf-006"),
            "empty tool_call without tool_use blocks produces no rows"
        );
        assert!(
            actual.values().flatten().all(|b| b.action_id != "b-tc"),
            "other participant's trace never appears"
        );

        // Cost proof: 1 phase-1 query + 1 phase-2 query (vs 31 per-inference
        // queries), and each unique trace block fetched ONCE (vs O(K^2)).
        assert_eq!(stats.phase1_queries, 1);
        assert_eq!(stats.phase2_queries, 1);
        assert_eq!(
            stats.unique_trace_actions_fetched,
            expected_unique_trace_actions
        );
        assert_eq!(stats.block_rows_fetched, expected_unique_block_rows);
        assert!(
            actual
                .values()
                .flatten()
                .any(|b| b.block.block_type == "text"
                    && b.block.text_content.as_deref() == Some("narration"))
        );
        assert!(
            actual
                .values()
                .flatten()
                .all(|b| b.block.block_type != "thinking")
        );
        assert!(
            oracle_rows_fetched > stats.block_rows_fetched * 10,
            "oracle fetched {oracle_rows_fetched} repeated rows while deduped fetch read only {}",
            stats.block_rows_fetched
        );

        // Multi-chunk paging equivalence (chunk_size = 5 forces cross-chunk dedup).
        let (paged, paged_stats) =
            assembly_trace_blocks_for_inferences_chunked(&conn, &spine_refs, 5)
                .await
                .unwrap();
        assert_eq!(paged, oracle_out);
        assert_eq!(paged_stats.phase1_queries, spine.len().div_ceil(5));
        assert_eq!(
            paged_stats.phase2_queries,
            expected_unique_trace_actions.div_ceil(5)
        );
        assert_eq!(paged_stats.block_rows_fetched, expected_unique_block_rows);
    }

    /// **Deciding at the write means reserving the writer.**
    ///
    /// Several of app-core's transactions read before they write: they check a
    /// scope, a membership, a `left_at`, and choose what to write from what they
    /// found (the promotion guard, the promote-or-join grant, the
    /// notebook-owner removal guard). That shape is only worth anything if the read
    /// and the write are one act against one snapshot — and a *deferred* `BEGIN`
    /// (what plain `BEGIN` means here as in SQLite) reserves nothing.
    ///
    /// Measured on turso at our pin, two live connections on one `Database`
    /// (`AppCore::db_conn` mints a fresh connection per call, so this is an
    /// in-process race, not merely a cross-process one):
    ///
    /// * `BEGIN` — A reads, B writes and commits without blocking A, and A's
    ///   write comes back `BusySnapshot("database snapshot is stale, rollback
    ///   and retry the transaction")`. `busy_timeout` cannot rescue it: a stale
    ///   snapshot is not something you can wait out.
    /// * `BEGIN IMMEDIATE` — A reserves the writer; B waits on its own `BEGIN
    ///   IMMEDIATE` for exactly A's hold, then acquires and reads A's committed
    ///   state, deciding against *that*.
    ///
    /// So every transaction goes through `db::write_tx`. These tests pin the
    /// consequence at the layer the finding is about (Codex review, PR #280).
    ///
    /// **They live beside the writers rather than in `tests/`** because the
    /// transactions they drive are crate-private — an exported one is the write
    /// reachable without its guards (see
    /// `the_raw_db_writers_are_not_exported`), and an integration test is an
    /// external consumer like any other.
    mod tx_contention {
        use crate::db;

        /// **A result that describes the commit point cannot be overtaken.** The grant
        /// answers with the membership it wrote, read inside its own transaction — so a
        /// removal or retirement landing immediately afterwards changes what the roster
        /// says next, but not what the grant reported. Answering from a read *after*
        /// the commit put a failure message beside committed work, including (for a
        /// space-owned candidate) an irreversible promotion — the very state deciding
        /// at the write exists to prevent (Codex review, PR #280).
        #[test]
        fn a_grants_answer_describes_its_commit_not_the_roster_afterwards() {
            let dir = tempfile::tempdir().expect("tempdir");
            let runtime = tokio::runtime::Runtime::new().expect("runtime");

            runtime.block_on(async move {
                let database = db::open(dir.path()).await.expect("open");
                let conn = db::connect(&database).await.expect("connect");
                db::insert_space(&conn, "home", Some("Home"), "unlinked", 1)
                    .await
                    .expect("home");
                db::insert_space(&conn, "here", Some("Here"), "unlinked", 1)
                    .await
                    .expect("destination");
                db::insert_participant(&conn, &db::ParticipantEntry { id: "agent", owner: db::ParticipantOwner::Space("home"), kind: crate::ParticipantKind::Agent, role: "member", persona: &super::persona("Mara", None), provider_id: None, created_at: 1 })
                .await
                .expect("a space-owned agent");

                let outcome =
                    db::grant_space_membership_tx(&conn, "here", "agent", "observer", "notebook-id", 2)
                        .await
                        .expect("the grant");
                assert!(matches!(
                    outcome.decision,
                    db::GrantDecision::Promoted { .. }
                ));
                assert_eq!(outcome.member.role, "observer");
                assert_eq!(outcome.member.persona.label, "Mara");

                // Another window ends the membership the instant the grant commits —
                // the window a post-commit read would have raced.
                db::remove_space_participant_tx(&conn, "here", "agent", 3)
                    .await
                    .expect("the other window's removal");

                // The roster a caller would have re-read now says nothing about it…
                assert!(
                    db::space_participants(&conn, "here")
                        .await
                        .expect("roster")
                        .iter()
                        .all(|m| m.participant_id != "agent"),
                    "the hazard is real: a read taken now finds no member"
                );
                // …while the grant's own answer still describes what it committed, and
                // the promotion it made is still there to be seen.
                assert_eq!(outcome.member.role, "observer");
                let promoted = db::get_participant(&conn, "agent")
                    .await
                    .expect("read")
                    .expect("the row");
                assert_eq!(
                    promoted.scope, "global",
                    "the irreversible half committed — which is why its call must not have reported failure"
                );
            });
        }

        /// The concurrent-window case the grant's transaction exists for: a promotion
        /// holds the writer while a grant starts. The grant must **wait** and then take
        /// the join branch against the promoted row — never fail with a stale-snapshot
        /// error, and never write a second promotion.
        #[test]
        fn a_grant_that_meets_a_writer_waits_and_decides_against_what_it_finds() {
            let dir = tempfile::tempdir().expect("tempdir");
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .expect("runtime");

            runtime.block_on(async move {
                let database = db::open(dir.path()).await.expect("open");
                let setup = db::connect(&database).await.expect("connect");

                db::insert_space(&setup, "home", Some("Home"), "unlinked", 1)
                    .await
                    .expect("home space");
                db::insert_space(&setup, "here", Some("Here"), "unlinked", 1)
                    .await
                    .expect("destination space");
                db::insert_participant(&setup, &db::ParticipantEntry { id: "agent", owner: db::ParticipantOwner::Space("home"), kind: crate::ParticipantKind::Agent, role: "member", persona: &super::persona("Mara", None), provider_id: None, created_at: 1 })
                .await
                .expect("a space-owned agent");

                // A competing writer — another window's promotion — holds the writer
                // for a beat, exactly as a real transaction does between its first
                // statement and its commit.
                let holder = db::connect(&database).await.expect("connect");
                holder
                    .execute("BEGIN IMMEDIATE", ())
                    .await
                    .expect("the competing writer reserves");
                holder
                    .execute(
                        "UPDATE participant SET scope = 'global', owner_space_id = NULL WHERE id = 'agent'",
                        (),
                    )
                    .await
                    .expect("the promotion's own write");

                let granting = db::connect(&database).await.expect("connect");
                let grant = tokio::spawn(async move {
                    let started = std::time::Instant::now();
                    let decision = db::grant_space_membership_tx(
                        &granting,
                        "here",
                        "agent",
                        "observer",
                        "notebook-id",
                        2,
                    )
                    .await;
                    (decision, started.elapsed())
                });

                // Let the grant reach its `BEGIN IMMEDIATE` and block there, then let
                // the promotion land: long beside the wait asserted below, so a grant
                // task first run late on a loaded machine still waits that long.
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                holder
                    .execute("COMMIT", ())
                    .await
                    .expect("the promotion commits");

                let (decision, waited) = grant.await.expect("the grant task");
                let decision = decision.expect(
                    "the grant waited for the writer rather than failing on a stale snapshot — \
                     a deferred BEGIN answers BusySnapshot here",
                );
                assert_eq!(
                    decision.decision,
                    db::GrantDecision::Joined,
                    "it decided against the row it found: already global, so plain membership"
                );
                assert_eq!(
                    decision.member.role, "observer",
                    "and it answered with the membership as of its own commit"
                );
                assert!(
                    waited >= std::time::Duration::from_millis(150),
                    "it really did wait for the other writer (waited {waited:?})"
                );

                // One promotion, one membership — the join did not promote again, and
                // the notebook the promoting branch would have minted does not exist.
                let member = db::space_participants(&setup, "here")
                    .await
                    .expect("roster")
                    .into_iter()
                    .find(|m| m.participant_id == "agent")
                    .expect("a member of the destination");
                assert_eq!(member.role, "observer");
                assert!(
                    db::get_space(&setup, "notebook-id")
                        .await
                        .expect("read")
                        .is_none(),
                    "the join branch mints no notebook"
                );
            });
        }
    }
}
