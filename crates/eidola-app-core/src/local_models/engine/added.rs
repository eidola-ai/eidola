//! The models a reader added: the snapshot, detection, adding, the change
//! gate, accept, verify, forget, and the folders detection looks in.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{DownloadEntry, HashEntry, PROGRESS_EMIT_INTERVAL, models_dir, prettify_stem};
use crate::Inner;
use crate::backends::LOCAL_BACKEND_ID;
use crate::changes::Change;
use crate::error::AppError;
use crate::local_models::detect::{self, Candidate, Roots};
use crate::local_models::rows::{self, FileStat, LocalModelRow, Observation};
use crate::local_models::{
    DetectedLocalModel, LoadRefusal, LocalModelFailure, LocalModelInfo, LocalModelIntegrity,
    LocalModelOrigin, LocalModelSource, LocalModelSpec, LocalModelStatus, LocalModelsState,
    engine_key_for_id, engine_model_id, load_refused, resolve_local_engine,
};

/// What passed the change gate: the row, its file as it stands, and the
/// parts a load hands the engine.
pub(crate) struct Gated {
    pub(crate) row: LocalModelRow,
    pub(crate) parts: Vec<PathBuf>,
}

/// What a file check found, without hashing.
enum Found {
    /// The locator names nothing (or a split set with a part gone).
    Missing,
    Present(Vec<PathBuf>, FileStat),
}

/// Follow a spec to its file and stat it, off the async runtime.
async fn find(spec: &LocalModelSpec) -> Result<Found, AppError> {
    let spec = spec.clone();
    tokio::task::spawn_blocking(move || {
        let Some(parts) =
            detect::resolve(&spec).map_err(|message| AppError::LocalModel { message })?
        else {
            return Ok(Found::Missing);
        };
        match detect::stat(&parts) {
            Ok(stat) => Ok(Found::Present(parts, stat)),
            Err(_) => Ok(Found::Missing),
        }
    })
    .await
    .map_err(|e| AppError::Internal {
        message: format!("a file check did not finish: {e}"),
    })?
}

/// The refusal a changed model answers with.
fn changed(row: &LocalModelRow, seen: &Observation) -> AppError {
    AppError::LocalModelChanged {
        model: engine_model_id(LOCAL_BACKEND_ID, &row.slug),
        accepted_sha256: row.accepted.sha256.clone(),
        found_sha256: seen.sha256.clone(),
    }
}

fn missing(row: &LocalModelRow) -> AppError {
    AppError::LocalModelMissing {
        model: engine_model_id(LOCAL_BACKEND_ID, &row.slug),
        path: row.accepted.stat.path.clone(),
    }
}

/// Removes a hash's progress entry when the hash ends, however it ends, and
/// says so: the snapshot shows the entry as a hashing row, and an exit that
/// left no emission behind would leave that row standing on every surface.
struct Hashing<'a> {
    map: &'a std::sync::Mutex<HashMap<String, Arc<HashEntry>>>,
    slug: String,
    bus: &'a crate::changes::BroadcastSource,
}

impl Drop for Hashing<'_> {
    fn drop(&mut self) {
        self.map.lock().expect("hashing lock").remove(&self.slug);
        self.bus.emit(Change::LocalModels);
    }
}

/// A hold on the file a row is about to be written for, by the canonical
/// path of its first part: an add's, from before it reads the added rows
/// until its own row is written, and a download's, from its start until its
/// row is written. A second add or download of that file is refused,
/// whatever spec or slug it came by.
pub(super) struct Adding {
    local: Arc<super::LocalRuntime>,
    file: PathBuf,
}

impl Adding {
    pub(super) fn claim(local: &Arc<super::LocalRuntime>, file: PathBuf) -> Option<Self> {
        // The guard exists only for a claim this call made: one built for a
        // refused claim would drop another's.
        let claimed = local
            .adding
            .lock()
            .expect("adding lock")
            .insert(file.clone());
        claimed.then(|| Adding {
            local: local.clone(),
            file,
        })
    }
}

impl Drop for Adding {
    fn drop(&mut self) {
        self.local
            .adding
            .lock()
            .expect("adding lock")
            .remove(&self.file);
    }
}

/// The row a finished download adds: the store's file, its hash as it
/// streamed, and the name its header gives.
pub(super) async fn add_downloaded_row(
    conn: &turso::Connection,
    dir: &Path,
    file_name: &str,
    slug: &str,
    entry: &DownloadEntry,
    sha256: String,
) -> Result<(), AppError> {
    let path = dir.join(file_name);
    let parts = vec![path.clone()];
    let (stat, name) = tokio::task::spawn_blocking(move || {
        let stat = detect::stat(&parts);
        let name = std::fs::File::open(&parts[0])
            .ok()
            .and_then(|f| crate::local_models::gguf::read_info(std::io::BufReader::new(f)).ok())
            .and_then(|info| info.name)
            .filter(|n| !n.trim().is_empty());
        (stat, name)
    })
    .await
    .map_err(|e| AppError::Internal {
        message: format!("reading the downloaded file did not finish: {e}"),
    })?;
    let stat = stat.map_err(|e| AppError::LocalModel {
        message: format!("could not read the downloaded file: {e}"),
    })?;
    let now = crate::now_ms();
    rows::insert_local_model(
        conn,
        &LocalModelRow {
            slug: slug.to_string(),
            display_name: name.unwrap_or_else(|| entry.display_name.clone()),
            spec: LocalModelSpec {
                source: LocalModelSource::Download,
                root: Some(dir.display().to_string()),
                locator: file_name.to_string(),
            },
            accepted: Observation { stat, sha256 },
            seen: None,
            source_url: Some(entry.source_url.clone()),
            added_at: now,
            updated_at: now,
        },
    )
    .await
}

impl Inner {
    /// Snapshot the whole local-inference domain: the resolved engine binary,
    /// every added model with what a `stat` of its file says (never a hash:
    /// a snapshot is a read a surface takes on every redraw), and the
    /// downloads, adds and failures that have no row yet.
    pub(crate) async fn local_models_state(&self) -> Result<LocalModelsState, AppError> {
        let cfg = self.load_config();
        let engine_path = resolve_local_engine(&cfg).map(|p| p.display().to_string());
        let conn = self.db_conn().await?;
        let added = rows::list_local_models(&conn).await?;
        let folders = rows::list_local_model_folders(&conn).await?;

        let specs: Vec<LocalModelSpec> = added.iter().map(|r| r.spec.clone()).collect();
        let stats: Vec<Option<FileStat>> = tokio::task::spawn_blocking(move || {
            specs
                .iter()
                .map(|spec| {
                    let parts = detect::resolve(spec).ok().flatten()?;
                    detect::stat(&parts).ok()
                })
                .collect()
        })
        .await
        .map_err(|e| AppError::Internal {
            message: format!("checking the local models' files did not finish: {e}"),
        })?;

        let mut models = Vec::new();
        for (row, stat) in added.iter().zip(stats) {
            // A changed observation first, as the gate reads it.
            let integrity = match (&stat, &row.seen) {
                (None, _) => LocalModelIntegrity::Missing,
                (Some(stat), Some(seen)) if seen.stat == *stat => LocalModelIntegrity::Changed {
                    found_sha256: seen.sha256.clone(),
                },
                (Some(stat), _) if *stat == row.accepted.stat => LocalModelIntegrity::Intact,
                (Some(_), _) => LocalModelIntegrity::Unverified,
            };
            let key = (LOCAL_BACKEND_ID.to_string(), row.slug.clone());
            let status = self.engine_status(&key).unwrap_or_else(|| {
                self.hash_status(&row.slug)
                    .unwrap_or(LocalModelStatus::Available)
            });
            let path = Path::new(&row.accepted.stat.path);
            let failure = self.failure(&key);
            models.push(LocalModelInfo {
                id: engine_model_id(LOCAL_BACKEND_ID, &row.slug),
                slug: row.slug.clone(),
                display_name: row.display_name.clone(),
                file_name: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                size_bytes: Some(
                    stat.as_ref()
                        .map_or(row.accepted.stat.size_bytes, |s| s.size_bytes),
                ),
                source_url: row.source_url.clone(),
                status,
                last_error: failure.as_ref().map(ToString::to_string),
                failure,
                on_disk: integrity != LocalModelIntegrity::Missing,
                spec: Some(row.spec.clone()),
                origin: row.spec.source.origin(),
                path: Some(row.accepted.stat.path.clone()),
                sha256: Some(row.accepted.sha256.clone()),
                integrity: Some(integrity),
            });
        }
        let is_row = |slug: &str| added.iter().any(|r| r.slug == slug);

        // Downloads in flight: no file yet, so no row.
        {
            let downloads = self.local.downloads.lock().expect("downloads lock");
            for (slug, dl) in downloads.iter() {
                if is_row(slug) {
                    continue;
                }
                let total = dl.total.load(Ordering::Relaxed);
                models.push(LocalModelInfo {
                    status: LocalModelStatus::Downloading {
                        received: dl.received.load(Ordering::Relaxed),
                        total: (total > 0).then_some(total),
                    },
                    size_bytes: (total > 0).then_some(total),
                    source_url: Some(dl.source_url.clone()),
                    ..unadded(slug, &dl.display_name, LocalModelOrigin::Managed)
                });
            }
        }
        // Adds still hashing: the row is written when the hash is.
        {
            let hashing = self.local.hashing.lock().expect("hashing lock");
            for (slug, entry) in hashing.iter() {
                if is_row(slug) {
                    continue;
                }
                models.push(LocalModelInfo {
                    status: LocalModelStatus::Hashing {
                        hashed: entry.hashed.load(Ordering::Relaxed),
                        total: entry.total,
                    },
                    size_bytes: Some(entry.total),
                    ..unadded(slug, &entry.display_name, LocalModelOrigin::External)
                });
            }
        }
        // Failures with no row (a failed download leaves nothing else): the
        // error must stay visible.
        {
            let failures = self.local.failures.lock().expect("failures lock");
            for ((backend_id, slug), failure) in failures.iter() {
                if backend_id != LOCAL_BACKEND_ID
                    || is_row(slug)
                    || models.iter().any(|m| &m.slug == slug)
                {
                    continue;
                }
                models.push(LocalModelInfo {
                    // Where the failed download was fetching from, so the row
                    // can afford a retry: it is the only thing left of an
                    // attempt that put nothing on disk.
                    source_url: failure.source_url.clone(),
                    last_error: Some(failure.failure.to_string()),
                    failure: Some(failure.failure.clone()),
                    ..unadded(slug, &prettify_stem(slug), LocalModelOrigin::Managed)
                });
            }
        }

        models.sort_by(|a, b| {
            a.display_name
                .to_lowercase()
                .cmp(&b.display_name.to_lowercase())
                .then_with(|| a.slug.cmp(&b.slug))
        });
        Ok(LocalModelsState {
            engine_path,
            models,
            folders,
        })
    }

    fn engine_status(&self, key: &super::EngineKey) -> Option<LocalModelStatus> {
        let engines = self.local.engines.lock().expect("engines lock");
        engines.get(key).map(|e| {
            if e.ready {
                LocalModelStatus::Loaded {
                    port: e.port,
                    context_tokens: e.context_tokens,
                    pinned: e.pinned,
                }
            } else {
                LocalModelStatus::Loading
            }
        })
    }

    fn hash_status(&self, slug: &str) -> Option<LocalModelStatus> {
        let hashing = self.local.hashing.lock().expect("hashing lock");
        hashing.get(slug).map(|e| LocalModelStatus::Hashing {
            hashed: e.hashed.load(Ordering::Relaxed),
            total: e.total,
        })
    }

    fn failure(&self, key: &super::EngineKey) -> Option<LocalModelFailure> {
        self.local
            .failures
            .lock()
            .expect("failures lock")
            .get(key)
            .map(|f| f.failure.clone())
    }

    /// Every GGUF model on this machine that detection can see — Ollama's,
    /// LM Studio's, the Hugging Face cache's, llama.cpp's cache's, this
    /// profile's models directory's and the added folders' — each with the
    /// added model it already is, if any. On demand only, and read-only:
    /// nothing is added, hashed or written.
    pub(crate) async fn detect_local_models(&self) -> Result<Vec<DetectedLocalModel>, AppError> {
        let conn = self.db_conn().await?;
        let folders = rows::list_local_model_folders(&conn).await?;
        let added = rows::list_local_models(&conn).await?;
        let store = models_dir(&self.data_dir);
        let folders: Vec<PathBuf> = folders.iter().map(PathBuf::from).collect();
        #[cfg(feature = "test-support")]
        let home = self
            .local
            .detection_home
            .lock()
            .expect("detection home lock")
            .clone();
        #[cfg(not(feature = "test-support"))]
        let home: Option<PathBuf> = None;
        let roots = match home {
            Some(home) => Roots::resolve(store, folders, Some(&home), &|_| None, false),
            None => Roots::from_env(store, folders),
        };
        tokio::task::spawn_blocking(move || {
            let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            let added_files: Vec<(PathBuf, &LocalModelRow)> = added
                .iter()
                .map(|r| (canonical(Path::new(&r.accepted.stat.path)), r))
                .collect();
            detect::detect(&roots)
                .into_iter()
                .map(|c| {
                    let file = canonical(&c.parts[0]);
                    let added_as = added
                        .iter()
                        .find(|r| r.spec == c.spec)
                        .or_else(|| {
                            added_files
                                .iter()
                                .find(|(path, _)| *path == file)
                                .map(|(_, r)| *r)
                        })
                        .map(|r| engine_model_id(LOCAL_BACKEND_ID, &r.slug));
                    detected(&c, added_as)
                })
                .collect()
        })
        .await
        .map_err(|e| AppError::Internal {
            message: format!("detection did not finish: {e}"),
        })
    }

    /// Add a model: follow `spec` to its file, check it is a GGUF language
    /// model, hash every byte of it (off the async runtime, progress on
    /// [`Change::LocalModels`]), and write its row — which is what makes it
    /// selectable. Returns its `<slug>@local` id. Refused for a file already
    /// added (by what it was added as, or by being the same file).
    pub(crate) async fn add_local_model(&self, spec: LocalModelSpec) -> Result<String, AppError> {
        let store = models_dir(&self.data_dir);
        match spec.source {
            LocalModelSource::Download => {
                return Err(AppError::LocalModel {
                    message: "a download adds itself when it finishes".into(),
                });
            }
            // Delete removes a managed model's file, so a managed source must
            // name this profile's own store and nothing else.
            LocalModelSource::Store
                if spec.root.as_deref().map(Path::new) != Some(store.as_path()) =>
            {
                return Err(AppError::LocalModel {
                    message: "a model in the models directory is added from that directory".into(),
                });
            }
            _ => {}
        }
        let candidate = {
            let spec = spec.clone();
            tokio::task::spawn_blocking(move || candidate_for(&spec))
                .await
                .map_err(|e| AppError::Internal {
                    message: format!("reading the model file did not finish: {e}"),
                })?
                .map_err(|message| AppError::LocalModel { message })?
        };
        let before = detect::stat(&candidate.parts).map_err(|e| AppError::LocalModel {
            message: format!("could not read `{}`: {e}", candidate.parts[0].display()),
        })?;
        // A managed model is one whose file Delete may remove, so its bytes
        // must really be in the store: a part reached through a link that
        // leads out of it is not the store's file.
        if spec.source.origin() == LocalModelOrigin::Managed
            && let Some(part) = candidate.parts.iter().find(|part| {
                !std::fs::canonicalize(part).is_ok_and(|bytes| super::within_store(&store, &bytes))
            })
        {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{}` leads out of the models directory — add the file where it is",
                    part.display()
                ),
            });
        }

        let file = std::fs::canonicalize(&candidate.parts[0]).unwrap_or(candidate.parts[0].clone());
        // Claimed before the rows are read, and held until this add's row is
        // written: an add that reads the rows after another add of the file
        // has written its row finds it, and one that runs alongside it finds
        // the claim.
        let Some(_adding) = Adding::claim(&self.local, file.clone()) else {
            return Err(AppError::LocalModel {
                message: format!("`{}` is already being added", candidate.parts[0].display()),
            });
        };
        let conn = self.db_conn().await?;
        let added = rows::list_local_models(&conn).await?;
        if let Some(row) = added.iter().find(|r| {
            r.spec == spec || std::fs::canonicalize(&r.accepted.stat.path).is_ok_and(|p| p == file)
        }) {
            return Err(AppError::LocalModel {
                message: format!(
                    "this file is already added as `{}`",
                    engine_model_id(LOCAL_BACKEND_ID, &row.slug)
                ),
            });
        }

        // Claim a slug no row, download or add holds.
        let display_name = candidate.display_name();
        let entry = Arc::new(HashEntry {
            display_name: display_name.clone(),
            hashed: AtomicU64::new(0),
            total: before.size_bytes,
        });
        let slug = {
            let downloads = self.local.downloads.lock().expect("downloads lock");
            let mut hashing = self.local.hashing.lock().expect("hashing lock");
            let base = candidate.base_slug();
            let taken = |s: &str| {
                added.iter().any(|r| r.slug == s)
                    || downloads.contains_key(s)
                    || hashing.contains_key(s)
            };
            let slug = (1..)
                .map(|n| {
                    if n == 1 {
                        base.clone()
                    } else {
                        format!("{base}-{n}")
                    }
                })
                .find(|s| !taken(s))
                .expect("some suffix is free");
            hashing.insert(slug.clone(), entry.clone());
            slug
        };
        let _claim = Hashing {
            map: &self.local.hashing,
            slug: slug.clone(),
            bus: &self.bus,
        };
        self.bus.emit(Change::LocalModels);

        let sha256 = self
            .hash_file(entry.clone(), candidate.parts.clone())
            .await?;
        let after = detect::stat(&candidate.parts).map_err(|e| AppError::LocalModel {
            message: format!("could not read `{}`: {e}", candidate.parts[0].display()),
        })?;
        if after != before {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{}` changed while it was being read — add it again once it is finished",
                    candidate.parts[0].display()
                ),
            });
        }
        let now = crate::now_ms();
        let inserted = rows::insert_local_model(
            &conn,
            &LocalModelRow {
                slug: slug.clone(),
                display_name,
                spec,
                accepted: Observation {
                    stat: after,
                    sha256,
                },
                seen: None,
                source_url: None,
                added_at: now,
                updated_at: now,
            },
        )
        .await;
        drop(_claim);
        inserted?;
        Ok(engine_model_id(LOCAL_BACKEND_ID, &slug))
    }

    /// Hash `parts` off the async runtime, reporting progress through
    /// `entry` with throttled [`Change::LocalModels`] emissions.
    async fn hash_file(
        &self,
        entry: Arc<HashEntry>,
        parts: Vec<PathBuf>,
    ) -> Result<String, AppError> {
        let bus = self.bus.clone();
        let first = parts[0].display().to_string();
        tokio::task::spawn_blocking(move || {
            let mut last = std::time::Instant::now();
            detect::hash(&parts, &mut |done| {
                entry.hashed.store(done, Ordering::Relaxed);
                if last.elapsed() >= PROGRESS_EMIT_INTERVAL {
                    last = std::time::Instant::now();
                    bus.emit(Change::LocalModels);
                }
            })
        })
        .await
        .map_err(|e| AppError::Internal {
            message: format!("hashing did not finish: {e}"),
        })?
        .map_err(|e| {
            let detail = e.to_string();
            load_refused(
                None,
                LoadRefusal::Unreadable {
                    file: first,
                    detail,
                },
            )
        })
    }

    /// **The change gate**: what a load reads before it starts an engine,
    /// and what a turn reads before it leases one. The row is required (an
    /// unadded model is `LocalModelNotDownloaded`), its locator is followed
    /// to the file it names now (`LocalModelMissing` when nothing), and the
    /// file stat'd; one whose path, size or modification time moved is
    /// rehashed. Bytes of another hash mark the row changed — recorded, its
    /// engine stopped — and refuse with `LocalModelChanged` until the reader
    /// accepts them; the same file seen again refuses at once, without
    /// another hash.
    ///
    /// It detects a change, not a rewrite that keeps size and modification
    /// time; `verify_local_model` rehashes whatever the stat says.
    pub(crate) async fn gate_local_model(&self, slug: &str) -> Result<Gated, AppError> {
        let lock = self.local.gate_lock(slug);
        let _checking = lock.lock().await;
        self.check_locked(slug, false).await
    }

    /// The gate, its lock still held: a load keeps it until its engine is
    /// reserved, so no change can be recorded or accepted between the check
    /// and the engine registered under the hash it passed.
    pub(super) async fn gate_local_model_held(
        &self,
        slug: &str,
    ) -> Result<(Gated, tokio::sync::OwnedMutexGuard<()>), AppError> {
        let checking = self.local.gate_lock(slug).lock_owned().await;
        let gated = self.check_locked(slug, false).await?;
        Ok((gated, checking))
    }

    /// The change gate a local turn passes before it leases an engine. The
    /// hash it records is the leased engine's ([`super::LeasedEngine`]), not
    /// this check's: an accept can land between the two.
    pub(crate) async fn gate_local_model_for_turn(&self, slug: &str) -> Result<(), AppError> {
        self.gate_local_model(slug).await.map(|_| ())
    }

    /// The gate's body; the caller holds `slug`'s gate lock. `rehash` reads
    /// the bytes whatever the stat says (verify).
    async fn check_locked(&self, slug: &str, rehash: bool) -> Result<Gated, AppError> {
        let conn = self.db_conn().await?;
        let mut row = rows::get_local_model(&conn, slug).await?.ok_or_else(|| {
            AppError::LocalModelNotDownloaded {
                model: engine_model_id(LOCAL_BACKEND_ID, slug),
            }
        })?;
        let Found::Present(parts, stat) = find(&row.spec).await? else {
            return Err(missing(&row));
        };
        // A changed observation answers first: one a verify recorded can
        // share the accepted file's stat, and only a rehash tells them apart.
        if !rehash
            && let Some(seen) = &row.seen
            && seen.stat == stat
        {
            return Err(changed(&row, seen));
        }
        if !rehash && stat == row.accepted.stat {
            if row.seen.is_some() {
                // The file is the accepted one again.
                self.record(&conn, &row, &stat, None).await?;
                row.seen = None;
                self.bus.emit(Change::LocalModels);
            }
            return Ok(Gated { row, parts });
        }

        let entry = Arc::new(HashEntry {
            display_name: row.display_name.clone(),
            hashed: AtomicU64::new(0),
            total: stat.size_bytes,
        });
        self.local
            .hashing
            .lock()
            .expect("hashing lock")
            .insert(slug.to_string(), entry.clone());
        let hashing = Hashing {
            map: &self.local.hashing,
            slug: slug.to_string(),
            bus: &self.bus,
        };
        self.bus.emit(Change::LocalModels);
        let hashed = self.hash_file(entry, parts.clone()).await;
        drop(hashing);
        let sha256 = hashed?;

        if sha256 == row.accepted.sha256 {
            self.record(&conn, &row, &stat, None).await?;
            self.bus.emit(Change::LocalModels);
            row.accepted.stat = stat;
            row.seen = None;
            return Ok(Gated { row, parts });
        }
        let seen = Observation { stat, sha256 };
        let accepted = row.accepted.stat.clone();
        self.record(&conn, &row, &accepted, Some(&seen)).await?;
        // Nothing may go on serving a file the reader has not accepted.
        self.retire_local_engine(slug);
        self.bus.emit(Change::LocalModels);
        Err(changed(&row, &seen))
    }

    async fn record(
        &self,
        conn: &turso::Connection,
        read: &LocalModelRow,
        accepted: &FileStat,
        seen: Option<&Observation>,
    ) -> Result<(), AppError> {
        if rows::record_check(conn, &read.slug, read, accepted, seen, crate::now_ms()).await? {
            Ok(())
        } else {
            let model = engine_model_id(LOCAL_BACKEND_ID, &read.slug);
            Err(load_refused(None, LoadRefusal::ModelChanged { model }))
        }
    }

    /// Stop the engine serving `slug`, whatever instance it is: its file is
    /// no longer one the reader accepted, or its row is gone.
    fn retire_local_engine(&self, slug: &str) {
        let key = (LOCAL_BACKEND_ID.to_string(), slug.to_string());
        if let Some(entry) = self.local.take_engine(&key) {
            let _ = entry.shutdown.send(());
        }
    }

    /// Accept a changed model's new file: the hash its last check found
    /// becomes the accepted one, and the model is selectable again. Only the
    /// file that check found is accepted — one that moved again since is
    /// checked first, and its own hash is what the refusal then names.
    /// Emits [`Change::LocalModels`] and [`Change::Participants`] (a local
    /// participant's "updated" notice reads the accepted hash).
    pub(crate) async fn accept_local_model_change(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let lock = self.local.gate_lock(&slug);
        let _checking = lock.lock().await;
        let conn = self.db_conn().await?;
        let row = rows::get_local_model(&conn, &slug).await?.ok_or_else(|| {
            AppError::LocalModelNotDownloaded {
                model: engine_model_id(LOCAL_BACKEND_ID, &slug),
            }
        })?;
        let Some(seen) = row.seen.clone() else {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{}` has no change to accept",
                    engine_model_id(LOCAL_BACKEND_ID, &slug)
                ),
            });
        };
        let Found::Present(_, stat) = find(&row.spec).await? else {
            return Err(missing(&row));
        };
        if stat != seen.stat {
            // Not the file the reader was shown: check what it is now.
            return self.check_locked(&slug, false).await.map(|_| ());
        }
        if !rows::accept_seen(&conn, &slug, &seen, crate::now_ms()).await? {
            return Err(AppError::LocalModel {
                message: format!(
                    "`{}` changed while it was being accepted — try again",
                    engine_model_id(LOCAL_BACKEND_ID, &slug)
                ),
            });
        }
        // The accepted hash moved: nothing loaded under the old one serves on.
        self.retire_local_engine(&slug);
        self.bus.emit(Change::LocalModels);
        self.bus.emit(Change::Participants);
        Ok(())
    }

    /// Rehash a model's file whatever its stat says — the answer to a
    /// rewrite that kept its size and modification time, which no stat can
    /// see. The same hash keeps it as it was; another marks it changed, as
    /// the gate would.
    pub(crate) async fn verify_local_model(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let lock = self.local.gate_lock(&slug);
        let _checking = lock.lock().await;
        self.check_locked(&slug, true).await.map(|_| ())
    }

    /// Forget an added model: its row goes, and its file stays wherever it
    /// is (a download's too: Delete is the verb that removes a file).
    /// Refused while it is loaded. Emits [`Change::LocalModels`] and
    /// [`Change::Participants`].
    pub(crate) async fn forget_local_model(&self, id: &str) -> Result<(), AppError> {
        let slug = local_slug(id)?;
        let key = (LOCAL_BACKEND_ID.to_string(), slug.clone());
        let lock = self.local.gate_lock(&slug);
        let _checking = lock.lock().await;
        if self
            .local
            .engines
            .lock()
            .expect("engines lock")
            .contains_key(&key)
        {
            return Err(AppError::LocalModel {
                message: format!("`{slug}` is loaded — unload it before forgetting it"),
            });
        }
        let conn = self.db_conn().await?;
        if !rows::delete_local_model_row(&conn, &slug).await? {
            return Err(AppError::LocalModelNotDownloaded {
                model: engine_model_id(LOCAL_BACKEND_ID, &slug),
            });
        }
        self.local
            .failures
            .lock()
            .expect("failures lock")
            .remove(&key);
        self.bus.emit(Change::LocalModels);
        self.bus.emit(Change::Participants);
        Ok(())
    }

    /// Add a folder detection looks in. It must be an absolute path to a
    /// directory. Emits [`Change::LocalModels`] when it was new.
    pub(crate) async fn add_local_model_folder(&self, path: &str) -> Result<(), AppError> {
        let path = path.trim();
        let dir = Path::new(path);
        if !dir.is_absolute() || !dir.is_dir() {
            return Err(AppError::LocalModel {
                message: format!("`{path}` is not a folder (an absolute path to a directory)"),
            });
        }
        let conn = self.db_conn().await?;
        if rows::insert_local_model_folder(&conn, path, crate::now_ms()).await? {
            self.bus.emit(Change::LocalModels);
        }
        Ok(())
    }

    /// Stop looking in a folder. Models added from it stay added. Emits
    /// [`Change::LocalModels`] when it was there.
    pub(crate) async fn remove_local_model_folder(&self, path: &str) -> Result<(), AppError> {
        let conn = self.db_conn().await?;
        if rows::delete_local_model_folder(&conn, path.trim()).await? {
            self.bus.emit(Change::LocalModels);
            Ok(())
        } else {
            Err(AppError::LocalModel {
                message: format!("`{}` is not one of the folders", path.trim()),
            })
        }
    }
}

/// The slug a local-model verb names: `<slug>@local`, or a bare slug.
fn local_slug(id: &str) -> Result<String, AppError> {
    let (backend, slug) = engine_key_for_id(id);
    if backend != LOCAL_BACKEND_ID {
        return Err(AppError::LocalModel {
            message: format!("backend `{backend}` has no local models"),
        });
    }
    Ok(slug)
}

/// The model a spec names, checked the way detection checks one.
fn candidate_for(spec: &LocalModelSpec) -> Result<Candidate, String> {
    if spec.source == LocalModelSource::File {
        return detect::file(Path::new(&spec.locator));
    }
    let candidate = detect::file(&match detect::resolve(spec)? {
        Some(parts) => parts[0].clone(),
        None => {
            return Err(format!(
                "`{}` names no model file (or a part of its split set is missing)",
                spec.locator
            ));
        }
    })?;
    Ok(Candidate {
        spec: spec.clone(),
        ..candidate
    })
}

/// A detection result as the protocol carries it.
fn detected(c: &Candidate, added_as: Option<String>) -> DetectedLocalModel {
    DetectedLocalModel {
        spec: c.spec.clone(),
        path: c.parts[0].display().to_string(),
        parts: c.parts.len() as u32,
        size_bytes: detect::stat(&c.parts).map(|s| s.size_bytes).unwrap_or(0),
        display_name: c.display_name(),
        architecture: c.info.architecture.clone(),
        quantization: c.info.quantization.clone(),
        added_as,
    }
}

/// A snapshot row for a slug that has no row: a download, an add, a failure.
fn unadded(slug: &str, display_name: &str, origin: LocalModelOrigin) -> LocalModelInfo {
    LocalModelInfo {
        id: engine_model_id(LOCAL_BACKEND_ID, slug),
        slug: slug.to_string(),
        display_name: display_name.to_string(),
        file_name: format!("{slug}.gguf"),
        size_bytes: None,
        source_url: None,
        status: LocalModelStatus::Available,
        last_error: None,
        failure: None,
        on_disk: false,
        spec: None,
        origin,
        path: None,
        sha256: None,
        integrity: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::changes::ChangeSource;

    /// A hash's entry goes with an emission on every exit, an error's
    /// included: the guard's drop is the one place either happens.
    #[test]
    fn a_hash_ending_however_it_ends_is_announced() {
        let bus = crate::changes::BroadcastSource::new();
        let mut rx = bus.subscribe();
        let map = std::sync::Mutex::new(HashMap::new());
        map.lock().unwrap().insert(
            "m".to_string(),
            Arc::new(HashEntry {
                display_name: "m".into(),
                hashed: AtomicU64::new(0),
                total: 1,
            }),
        );
        let failing = || -> Result<(), ()> {
            let _hashing = Hashing {
                map: &map,
                slug: "m".into(),
                bus: &bus,
            };
            Err(())
        };
        assert!(failing().is_err());
        assert!(map.lock().unwrap().is_empty(), "the entry went");
        let event = rx.try_recv().expect("the end was announced");
        assert_eq!(event.change, Change::LocalModels);
    }
}
