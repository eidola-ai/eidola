//! Local models — what the reader added, where its files are, and the
//! llama.cpp engines that serve them on this machine.
//!
//! ## Design
//!
//! Local inference runs through **llama.cpp in server mode**: a managed
//! `llama-server` subprocess per loaded model, speaking the same
//! OpenAI-compatible HTTP the remote Eidola server speaks, bound to
//! `127.0.0.1` on an ephemeral port. The chat path treats a loaded local
//! model as just another upstream — `prepare_turn` swaps the attested
//! client + credential spend for a plain loopback client with no billing,
//! and every downstream mechanism (SSE parsing, context assembly, the
//! durable turn rows) is shared with the remote path.
//!
//! Process isolation is deliberate: an inference crash (OOM, driver bugs)
//! kills the child, never the app, and the subprocess boundary is the same
//! OpenAI-HTTP seam a self-hosted second-device server would plug into.
//!
//! ## What is a local model
//!
//! **A row of the `local_model` table** ([`rows`]): a model the reader
//! *added* — a download into `<data_dir>/models`, or a GGUF file another tool
//! keeps (Ollama, LM Studio, the Hugging Face cache, llama.cpp's cache, a
//! folder, one file). Only rows are selectable; a file detection finds
//! (`detect`, on demand) is offered for adding and nothing else. A row
//! records what was added (its source and locator), the file that resolved
//! to, and the **SHA-256 of its bytes**, which every local answer records as
//! the weights it came from (`action.model_sha256`).
//!
//! **A changed file blocks.** Before every load and every turn the locator
//! is followed again (an Ollama tag or a Hugging Face ref may name other
//! bytes now) and the file stat'd; a moved path, size or modification time
//! is rehashed, and bytes of another hash mark the row changed: nothing
//! loads or offers it until the reader accepts the new hash. A missing file
//! is its own state, not a change.
//!
//! ## State
//!
//! Durable truth is the database: the rows, and the folders detection also
//! looks in. In-flight downloads write `<file>.gguf.part` and rename on
//! completion, so a crash never leaves a truncated file masquerading as a
//! model, and hash while they stream; the finished download adds its own row.
//! A **split model** (`<name>-00001-of-00003.gguf`, …) downloads from a link
//! to any of its parts into a hidden folder beside the models, and the folder
//! takes the model's name in one rename once every part is in it and says it
//! is the part its name says: no moment, a crash included, leaves some of a
//! set where detection or a load would find it.
//!
//! Runtime state (downloads and hashes in progress, running engines) lives
//! in [`LocalRuntime`] on `Inner`. Every state transition emits
//! [`Change::LocalModels`] so subscribers re-snapshot via
//! `AppCore::local_models_state`; progress emits throttled. Model ids are
//! the uniform qualified form — `<slug>@local` — and the id doubles as the
//! spawned engine's `--alias`, so a chat body's `model` field matches the
//! selection string verbatim.
//!
//! ## Layout
//!
//! This module is what every build shares: the snapshot types, the rows,
//! download-URL resolution, and the plain HTTP clients engines and external
//! backends are reached through. Detection, hashing, the change gate and the
//! engines themselves — the runtime, downloads, subprocess supervision — are
//! `engine`, `context`, `detect` and `gguf`, behind the `desktop` feature. Without it,
//! `unavailable` stands in: no engine is ever registered, so the chat path's
//! lease finds nothing and its load is refused with [`AppError::LocalModel`].
//!
//! [`Change::LocalModels`]: crate::changes::Change::LocalModels

use serde::{Deserialize, Serialize};

use crate::error::AppError;

/// The context window an engine is given on any machine, in tokens, where its
/// model was trained for as many. `context` says when one is given more.
#[cfg(any(feature = "desktop", feature = "test-support"))]
pub(crate) const SMALLEST_CONTEXT: u32 = 8192;

pub(crate) mod rows;

#[cfg(feature = "desktop")]
mod context;
#[cfg(feature = "desktop")]
mod detect;
#[cfg(feature = "desktop")]
mod engine;
mod failure;
#[cfg(feature = "desktop")]
pub(crate) use engine::*;
pub use failure::{LoadRefusal, LocalModelFailure, SaveStep};

pub(crate) fn load_refused(model: Option<&str>, refusal: LoadRefusal) -> crate::error::AppError {
    crate::error::AppError::LocalEngine {
        failure: LocalModelFailure::EngineLoadRefused {
            model: model.map(str::to_string),
            refusal,
        },
    }
}
#[cfg(feature = "desktop")]
mod gguf;

#[cfg(not(feature = "desktop"))]
mod unavailable;
#[cfg(not(feature = "desktop"))]
pub(crate) use unavailable::{EngineLease, LocalRuntime};

/// A ready engine leased for one turn: where it answers, its context, the
/// weights hash of the file it was loaded from, and the hold that keeps it
/// loaded until the turn ends.
pub(crate) struct LeasedEngine {
    pub(crate) url: String,
    pub(crate) context_tokens: u32,
    /// The accepted SHA-256 the load's change gate passed. An engine is
    /// registered under it and retired whenever the accepted hash moves, so
    /// it is the hash of what this engine serves, whatever the row says by
    /// the time the turn records it.
    pub(crate) sha256: String,
    /// The secret the engine was started with; every request to it carries
    /// [`EngineSecret::bearer`].
    pub(crate) secret: EngineSecret,
    pub(crate) lease: EngineLease,
}

/// The API key one engine process is started with, fresh for each start:
/// `llama-server` refuses its inference endpoints to a request without it,
/// so another account on this machine that finds the loopback port cannot
/// use the model loaded there. Held in memory beside the engine's
/// registration and handed to the process in an owner-only file; never
/// written to the database, the Record, or a log.
#[derive(Clone)]
pub(crate) struct EngineSecret(std::sync::Arc<zeroize::Zeroizing<String>>);

impl EngineSecret {
    /// 32 bytes from the OS RNG, hex-encoded: a value `llama-server` reads
    /// back verbatim from one line of its key file.
    #[cfg(any(feature = "desktop", feature = "test-support"))]
    pub(crate) fn generate() -> Self {
        use rand_core::Rng as _;
        let mut bytes = zeroize::Zeroizing::new([0u8; 32]);
        anonymous_credits::OsRng.fill_bytes(&mut bytes[..]);
        let mut hex = String::with_capacity(64);
        for byte in bytes.iter() {
            hex.push(char::from_digit(u32::from(byte >> 4), 16).expect("nibble"));
            hex.push(char::from_digit(u32::from(byte & 0xf), 16).expect("nibble"));
        }
        Self(std::sync::Arc::new(zeroize::Zeroizing::new(hex)))
    }

    /// The bare key.
    pub(crate) fn expose(&self) -> &str {
        &self.0
    }

    /// The `Authorization` value a request to the engine carries.
    pub(crate) fn bearer(&self) -> String {
        format!("Bearer {}", self.expose())
    }
}

impl std::fmt::Debug for EngineSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EngineSecret(<redacted>)")
    }
}

// ============================================================================
// What was added
// ============================================================================

/// Where an added model's file came from.
/// **Serialized by the local control protocol** ([`crate::ipc`]) and stored
/// by [`Self::as_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LocalModelSource {
    /// Downloaded into `<data_dir>/models` by this app.
    #[serde(rename = "download")]
    Download,
    /// A file found in `<data_dir>/models` that this app did not download.
    #[serde(rename = "store")]
    Store,
    /// An Ollama model, by its name (`llama3:latest`).
    #[serde(rename = "ollama")]
    Ollama,
    /// A file in LM Studio's models directory.
    #[serde(rename = "lmstudio")]
    LmStudio,
    /// A file in the Hugging Face hub cache, by repository, ref and path.
    #[serde(rename = "huggingface")]
    HuggingFace,
    /// A file in llama.cpp's own download cache.
    #[serde(rename = "llamacpp_cache")]
    LlamaCppCache,
    /// A file in a folder the reader added.
    #[serde(rename = "folder")]
    Folder,
    /// One file the reader named by its path.
    #[serde(rename = "file")]
    File,
}

impl LocalModelSource {
    /// The column's spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            LocalModelSource::Download => "download",
            LocalModelSource::Store => "store",
            LocalModelSource::Ollama => "ollama",
            LocalModelSource::LmStudio => "lmstudio",
            LocalModelSource::HuggingFace => "huggingface",
            LocalModelSource::LlamaCppCache => "llamacpp_cache",
            LocalModelSource::Folder => "folder",
            LocalModelSource::File => "file",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "download" => LocalModelSource::Download,
            "store" => LocalModelSource::Store,
            "ollama" => LocalModelSource::Ollama,
            "lmstudio" => LocalModelSource::LmStudio,
            "huggingface" => LocalModelSource::HuggingFace,
            "llamacpp_cache" => LocalModelSource::LlamaCppCache,
            "folder" => LocalModelSource::Folder,
            "file" => LocalModelSource::File,
            _ => return None,
        })
    }

    /// Whose file it is: the two sources inside `<data_dir>/models` are this
    /// app's to delete; every other file is never written or removed here.
    pub fn origin(self) -> LocalModelOrigin {
        match self {
            LocalModelSource::Download | LocalModelSource::Store => LocalModelOrigin::Managed,
            _ => LocalModelOrigin::External,
        }
    }
}

/// Whose file an added model is.
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalModelOrigin {
    /// A file in `<data_dir>/models`: Delete removes it.
    Managed,
    /// A file elsewhere: Forget is the only way out, and leaves it be.
    External,
}

impl LocalModelOrigin {
    /// The column's spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            LocalModelOrigin::Managed => "managed",
            LocalModelOrigin::External => "external",
        }
    }
}

/// What a model was added *as*: its source, the directory its locator
/// resolves in (`None` for a single file), and the locator — an Ollama
/// name, a Hugging Face `<repo>@<ref>:<file>`, a path relative to the root,
/// or a single file's absolute path. Re-resolved before every check, so it
/// follows a tag or ref that moved.
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LocalModelSpec {
    pub source: LocalModelSource,
    pub root: Option<String>,
    pub locator: String,
}

/// Whether an added model's file is still the one whose hash was accepted.
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum LocalModelIntegrity {
    /// Present, at the accepted path, size and modification time.
    Intact,
    /// Present, but its path, size or modification time moved since its hash
    /// was read: the next load or verify rehashes it, and a hash that
    /// differs then marks it changed.
    Unverified,
    /// Its bytes are no longer the accepted hash's: nothing loads or offers
    /// it until the reader accepts `found_sha256`.
    Changed { found_sha256: String },
    /// Its locator names no file.
    Missing,
}

/// One GGUF model detection found.
/// **Serialized by the local control protocol** ([`crate::ipc`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedLocalModel {
    /// What adding it records ([`crate::AppCore::add_local_model`] takes
    /// this).
    pub spec: LocalModelSpec,
    /// The file (the first part of a split GGUF).
    pub path: String,
    /// How many files it is (a split GGUF has several).
    pub parts: u32,
    pub size_bytes: u64,
    /// The header's `general.name`, else a name from the file.
    pub display_name: String,
    /// The header's `general.architecture`.
    pub architecture: Option<String>,
    /// The header's `general.file_type`, as llama.cpp names it (`Q4_K_M`).
    pub quantization: Option<String>,
    /// The `<slug>@local` id of the added model this file already is.
    pub added_as: Option<String>,
}

// ============================================================================
// DTOs — snapshots returned to the CLI/GUI.
// ============================================================================

/// Lifecycle state of one local model, merged from the filesystem and the
/// runtime maps.
/// **Serialized by the local control protocol** ([`crate::ipc`]): a field
/// rename here is a wire change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LocalModelStatus {
    /// A download task is streaming this model to disk.
    Downloading { received: u64, total: Option<u64> },
    /// Its file is being hashed: an add, a verify, or a check of a file
    /// whose stat moved.
    Hashing { hashed: u64, total: u64 },
    /// On disk, no engine running.
    Available,
    /// An engine subprocess is spawned and warming up (polling `/health`).
    Loading,
    /// Serving on `127.0.0.1:<port>`. `pinned` engines are protected from
    /// automatic (LRU) unloading; manual unload still applies.
    Loaded {
        port: u16,
        context_tokens: u32,
        pinned: bool,
    },
}

/// One local model as shown in Settings → Backends ▸ Local: an added model,
/// or a transfer or a failure that has no row yet.
/// **Serialized by the local control protocol** ([`crate::ipc`]): a field
/// rename here is a wire change.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalModelInfo {
    /// The chat-routable selection id: `<slug>@local`.
    pub id: String,
    pub slug: String,
    pub display_name: String,
    pub file_name: String,
    /// The file's size (or bytes expected while downloading, if known).
    pub size_bytes: Option<u64>,
    pub source_url: Option<String>,
    pub status: LocalModelStatus,
    /// The most recent download/load failure for this slug, until a retry
    /// replaces it. Surfaced so failures are visible, never silent.
    ///
    /// The English a log or the CLI shows; [`Self::failure`] is the same thing
    /// for a surface that words it itself.
    pub last_error: Option<String>,
    /// [`Self::last_error`] as data, set whenever it is. `None` beside a
    /// `last_error` only from another version's control socket.
    #[serde(default)]
    pub failure: Option<LocalModelFailure>,
    /// True exactly for an added model whose file is present.
    ///
    /// A snapshot's rows are not all added models: one is *synthesized* for
    /// an in-flight download (which streams to `<file>.part` and only becomes
    /// a file, and a row, at the end), for an add still hashing, and for a
    /// standing failure with no row, and an added model's file can go
    /// missing. Any caller reasoning about *file presence* — rather than
    /// about what to show the user — must read this, not the row's existence
    /// or its status.
    pub on_disk: bool,
    /// What it was added as; `None` for a row that is not an added model.
    pub spec: Option<LocalModelSpec>,
    pub origin: LocalModelOrigin,
    /// The file the accepted hash is of.
    pub path: Option<String>,
    /// The accepted SHA-256 of its bytes: what an answer from it records.
    pub sha256: Option<String>,
    /// Whether the file is still that one; `None` for a row that is not an
    /// added model.
    pub integrity: Option<LocalModelIntegrity>,
}

impl LocalModelInfo {
    /// **Selectable = added, present, and not changed** — the one test every
    /// picker and `backend_models("local")` applies. An unverified file is
    /// offered: its load rehashes it first.
    pub fn selectable(&self) -> bool {
        self.on_disk
            && matches!(
                self.integrity,
                Some(LocalModelIntegrity::Intact | LocalModelIntegrity::Unverified)
            )
    }
}

/// Snapshot of the whole local-inference domain.
/// **Serialized by the local control protocol** ([`crate::ipc`]): a field
/// rename here is a wire change.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalModelsState {
    /// The resolved **bundled** `local` engine (config override,
    /// `EIDOLA_LLAMA_SERVER`, or the exe-relative sidecar). `None` ⇒ this
    /// build ships no engine — the UI shows an honest "engine not present"
    /// state and the `llama_server_path` override is the escape hatch.
    pub engine_path: Option<String>,
    /// The added models, and the downloads, adds and failures that have no
    /// row yet.
    pub models: Vec<LocalModelInfo>,
    /// The folders detection looks in beside the well-known places.
    pub folders: Vec<String>,
}

/// One live engine, straight from the in-process registry.
///
/// This is deliberately **not** a [`LocalModelInfo`]: it carries only what
/// the registry itself knows, and nothing that came from a directory scan.
/// There is no `display_name` here because the registry has none — the
/// pretty name lives on the model's row, and the whole point of this type is
/// to describe an engine whose row or file may be gone.
/// A caller that wants a nice name joins this to
/// [`LocalModelsState`] on `id` and falls back to `slug`.
/// **Serialized by the local control protocol** ([`crate::ipc`]): a field
/// rename here is a wire change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunningEngine {
    /// The chat-routable selection id, `<slug>@<backend-id>` — the join key
    /// against [`LocalModelInfo::id`].
    pub id: String,
    pub backend_id: String,
    /// The slug the engine was loaded for. The truest name we still have
    /// when its row or its file has gone.
    pub slug: String,
    /// The loopback port the engine serves on.
    pub port: u16,
    pub context_tokens: u32,
    /// False while the engine is still warming (the `Loading` state).
    pub ready: bool,
    pub pinned: bool,
}

// ============================================================================
// Shared helpers
// ============================================================================

/// What retiring the engines actually did.
///
/// Retirement has **two** effects — it stops the engines and it
/// forgets what those engines had to say — and a caller deciding whether
/// anything needs re-rendering has to hear about both. (It has a third: the
/// `EngineEpoch` moves, invalidating loads that are still
/// in flight. That one is deliberately not summarised here, because it
/// changes nothing anyone is rendering — a load far enough along to be
/// visible has an entry, and entries are counted.) A count of engines was
/// an honest summary while stopping them was the only effect; the moment
/// forgetting reports joined it, that count started answering a different
/// question than the one its caller was asking, and an engine that had
/// already failed (a standing report, nothing running) retired in silence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Retirement {
    /// Engine supervisors signalled to stop.
    pub(crate) engines: usize,
    /// Standing engine reports forgotten.
    pub(crate) reports: usize,
}

impl Retirement {
    /// Whether anything a local-models snapshot renders actually changed.
    /// `false` is a genuine no-op — nothing was running and nothing was being
    /// reported — and its caller must stay silent, because an invalidation
    /// nobody needs is its own defect.
    pub(crate) fn changed(self) -> bool {
        self.engines > 0 || self.reports > 0
    }
}

/// Write a small GGUF file for `slug` under `<data_dir>/test-models/` and
/// add it as a single file (`AppCore::test_add_local_model`); a slug already
/// added is answered with its row.
#[cfg(feature = "test-support")]
pub(crate) async fn add_test_model(
    conn: &turso::Connection,
    data_dir: &std::path::Path,
    slug: &str,
) -> Result<(std::path::PathBuf, String), AppError> {
    use sha2::Digest;
    if let Some(row) = rows::get_local_model(conn, slug).await? {
        return Ok((row.accepted.stat.path.into(), row.accepted.sha256));
    }
    let dir = data_dir.join("test-models");
    let file: String = slug
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let path = dir.join(format!("{file}.gguf"));
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend_from_slice(&[0u8; 16]);
    bytes.extend_from_slice(slug.as_bytes());
    let io = |e: std::io::Error| AppError::Internal {
        message: format!("writing a test model: {e}"),
    };
    std::fs::create_dir_all(&dir).map_err(io)?;
    std::fs::write(&path, &bytes).map_err(io)?;
    let meta = std::fs::metadata(&path).map_err(io)?;
    let mtime_ms = meta
        .modified()
        .map_err(io)?
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    let sha256: String = sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let now = crate::now_ms();
    rows::insert_local_model(
        conn,
        &rows::LocalModelRow {
            slug: slug.to_string(),
            display_name: slug.to_string(),
            spec: LocalModelSpec {
                source: LocalModelSource::File,
                root: None,
                locator: path.display().to_string(),
            },
            accepted: rows::Observation {
                stat: rows::FileStat {
                    path: path.display().to_string(),
                    size_bytes: meta.len(),
                    mtime_ms,
                },
                sha256: sha256.clone(),
            },
            seen: None,
            source_url: None,
            added_at: now,
            updated_at: now,
        },
    )
    .await?;
    Ok((path, sha256))
}

/// The selectable model id for an engine-backed backend's slug — the
/// uniform qualified form ([`crate::backends::qualified_model_id`]). The id
/// doubles as the engine's `--alias`, so the wire model in a chat body
/// equals the selection string.
pub(crate) fn engine_model_id(backend_id: &str, slug: &str) -> String {
    crate::backends::qualified_model_id(slug, backend_id)
}

/// What a model URL resolves to: where the bytes come from, the file they
/// land in, and the **slug that identifies the transfer**.
///
/// The slug is the identity [`AppCore::download_local_model`] deduplicates on,
/// so it is also the only honest key for a caller that wants to know whether a
/// transfer is already under way: equivalent spellings of one model (a Hugging
/// Face `/blob/` page versus its `/resolve/` object, a `?download=true`
/// suffix, any two URLs naming the same file) collapse onto it exactly as they
/// collapse in app-core's own map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelDownloadTarget {
    /// The URL the bytes are actually fetched from: the caller's own URL,
    /// query string included, with a Hugging Face `/blob/` page rewritten to
    /// its `/resolve/` object.
    ///
    /// **The query is not decoration.** A direct link to a model on S3 or a
    /// CDN commonly carries its authorization in the query
    /// (`?token=…`, `?X-Amz-Signature=…`), so a request made without it is a
    /// request that fails — while the *path* is all that identifies the file.
    /// Hence the split: inspection and identity below read the path, and only
    /// this field is handed to the HTTP client.
    pub url: String,
    /// The same URL with query and fragment removed — what is recorded beside
    /// the file and shown as its source. Provenance, never a request: a
    /// signed URL's token is a short-lived credential that has no business
    /// being written to disk, and it says nothing about where the model came
    /// from that the path does not.
    pub canonical_url: String,
    /// The file name they are written under.
    pub file_name: String,
    /// The `<slug>` of the resulting `<slug>@local` id — the transfer's identity.
    pub slug: String,
    /// How many files the model is. Above 1, the fields above are the first
    /// part's, whichever part the caller's link named.
    pub parts: u32,
}

#[cfg(feature = "desktop")]
impl ModelDownloadTarget {
    /// Where part `index` (from 1) is fetched from, and its file name.
    pub(crate) fn part(&self, index: u32) -> (String, String) {
        let Some((prefix, _, count, ext)) = split_part(&self.file_name) else {
            return (self.url.clone(), self.file_name.clone());
        };
        let name = part_name(prefix, index, count, ext);
        (with_file_name(&self.url, &self.file_name, &name), name)
    }
}

/// The most parts a split model may have. Each is a request of its own, and
/// the count is only what a pasted link claims.
const MAX_MODEL_PARTS: u32 = 512;

/// Resolve a pasted model URL to its [`ModelDownloadTarget`].
///
/// **The single derivation of a download's identity.** `download_local_model`
/// resolves through it, and so must anything outside app-core that keys work
/// on "this download" — a caller that keys on the raw URL instead lets one
/// transfer be requested twice under two spellings, which is the duplicate
/// app-core would then refuse.
///
/// A link to any part of a split model resolves to the whole model: the other
/// parts sit beside it, under the names its own name and count give. Its slug
/// is the one adding the same files from disk gives.
pub fn resolve_model_download(input: &str) -> Result<ModelDownloadTarget, AppError> {
    let (url, file_name) = normalize_model_url(input)?;
    let split = split_part(&file_name).map(|(prefix, _, count, ext)| {
        (prefix.to_string(), part_name(prefix, 1, count, ext), count)
    });
    let (url, file_name, slug, parts) = match split {
        None => {
            let slug = slug_for_file(&file_name);
            (url, file_name, slug, 1)
        }
        Some((slug, first, count)) => {
            if count > 1 {
                refuse_split(&url, &file_name, &slug, count)?;
            }
            (with_file_name(&url, &file_name, &first), first, slug, count)
        }
    };
    Ok(ModelDownloadTarget {
        canonical_url: strip_query(&url).to_string(),
        url,
        file_name,
        slug,
        parts,
    })
}

/// Why a link to one of several parts cannot be downloaded as the whole
/// model, where it cannot.
fn refuse_split(url: &str, file_name: &str, slug: &str, count: u32) -> Result<(), AppError> {
    let refuse = |message: String| Err(AppError::LocalModel { message });
    if count > MAX_MODEL_PARTS {
        return refuse(format!(
            "`{file_name}` says it is one of {count} parts; a model of more than \
             {MAX_MODEL_PARTS} is not downloaded"
        ));
    }
    // The slug names the folder the parts go in, which must be a folder of
    // the models directory, and one detection reads.
    if slug.starts_with('.') {
        return refuse(format!(
            "`{file_name}` does not name a model its parts could be kept under"
        ));
    }
    // A signature in a link's query covers the one file it was made for.
    let signed = url.split_once('?').is_some_and(|(_, query)| {
        query
            .split('&')
            .any(|pair| !matches!(pair.split('=').next(), Some("" | "download")))
    });
    if signed {
        return refuse(format!(
            "`{file_name}` is one of {count} parts, and this link's query (what follows the \
             `?`) may authorize this part alone — paste a link without one, or download every \
             part and add the model from its folder"
        ));
    }
    Ok(())
}

/// `url`, whose path ends in `old`, with that file name replaced.
fn with_file_name(url: &str, old: &str, new: &str) -> String {
    let path = strip_query(url);
    let folder = path.strip_suffix(old).unwrap_or(path);
    format!("{folder}{new}{}", &url[path.len()..])
}

/// A split GGUF part's name: `(prefix, index, count, extension)` for
/// `<prefix>-00001-of-00003.gguf`.
pub(crate) fn split_part(name: &str) -> Option<(&str, u32, u32, &str)> {
    let stem = gguf_stem(name)?;
    let ext = &name[stem.len()..];
    let (head, count) = stem.rsplit_once("-of-")?;
    let (prefix, index) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(count) || !digits(index) || prefix.is_empty() {
        return None;
    }
    let (index, count) = (index.parse().ok()?, count.parse().ok()?);
    (index >= 1 && index <= count).then_some((prefix, index, count, ext))
}

/// The name [`split_part`] reads back.
pub(crate) fn part_name(prefix: &str, index: u32, count: u32, ext: &str) -> String {
    format!("{prefix}-{index:05}-of-{count:05}{ext}")
}

/// A URL without its query or fragment — the part that names the file.
fn strip_query(url: &str) -> &str {
    let without_fragment = url.split('#').next().unwrap_or(url);
    without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment)
}

/// Normalize a pasted model URL into `(download_url, file_name)`.
///
/// Accepts direct `.gguf` URLs and Hugging Face `/blob/` page URLs (the
/// address bar of a file page), which are rewritten to `/resolve/` so they
/// download instead of rendering HTML. Anything without a `.gguf` final
/// path segment is rejected — better an honest error at paste time than a
/// half-downloaded HTML page named like a model.
///
/// **The query is stripped for inspection, not from the download.** What the
/// file is called, whether it is a `.gguf` at all, and which transfer it
/// identifies are all decided on the path alone, so every equivalent spelling
/// of one model still collapses onto one `file_name` (and one slug) —
/// the identity `download_local_model` and its callers key on. But the URL
/// returned here is the one that gets requested, and dropping its query would
/// strip the authorization a signed S3/CDN link carries, turning a link that
/// validates into a download that 403s. The fragment is dropped outright: it
/// is never sent to a server.
pub fn normalize_model_url(input: &str) -> Result<(String, String), AppError> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err(AppError::LocalModel {
            message: "enter a model URL".into(),
        });
    }
    if !(raw.starts_with("https://") || raw.starts_with("http://")) {
        return Err(AppError::LocalModel {
            message: "model URL must start with https://".into(),
        });
    }
    // Split off the query (e.g. `?download=true`, or a signed link's
    // credentials) and drop the fragment. Everything below inspects the path;
    // the query rides along to the request untouched.
    let without_fragment = raw.split('#').next().unwrap_or(raw);
    let (path_part, query) = match without_fragment.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (without_fragment, None),
    };

    // Hugging Face file-page URLs use `/blob/<rev>/...`; the raw object
    // lives at `/resolve/<rev>/...`.
    let path = if path_part.contains("huggingface.co/") {
        path_part.replacen("/blob/", "/resolve/", 1)
    } else {
        path_part.to_string()
    };

    let file_name = path.rsplit('/').next().unwrap_or_default().to_string();
    if !file_name.to_ascii_lowercase().ends_with(".gguf") {
        return Err(AppError::LocalModel {
            message: format!(
                "URL must point to a .gguf file (got `{}`)",
                if file_name.is_empty() {
                    "no file name"
                } else {
                    &file_name
                }
            ),
        });
    }
    if !file_name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err(AppError::LocalModel {
            message: format!("model file name contains unsupported characters: `{file_name}`"),
        });
    }
    let url = match query {
        Some(query) => format!("{path}?{query}"),
        None => path,
    };
    Ok((url, file_name))
}

/// The slug (and thus the `<slug>@local` id) for a model file name. The
/// extension strip is case-insensitive to match the directory scan, which
/// accepts any case variant of `.gguf`.
fn slug_for_file(file_name: &str) -> String {
    gguf_stem(file_name).unwrap_or(file_name).to_string()
}

/// A file name without its `.gguf` extension (any case), or `None` when it
/// has none. **The one place a name's extension is cut**, and cut only at a
/// character boundary: a name is any string a filesystem holds, and a byte
/// offset counted from its end can land inside a character.
pub(crate) fn gguf_stem(name: &str) -> Option<&str> {
    let cut = name.len().checked_sub(".gguf".len())?;
    let ext = name.get(cut..)?;
    ext.eq_ignore_ascii_case(".gguf").then(|| &name[..cut])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A download URL's file name, non-ASCII or very short, is refused or
    /// named, never cut inside a character.
    #[test]
    fn a_download_name_is_cut_only_at_a_character_boundary() {
        for url in [
            "https://example.com/模型.gguf",
            "https://example.com/é",
            "https://example.com/模",
        ] {
            assert!(resolve_model_download(url).is_err(), "{url}");
        }
        assert_eq!(
            resolve_model_download("https://example.com/a.gguf")
                .unwrap()
                .slug,
            "a"
        );
        assert_eq!(gguf_stem("模型.gguf"), Some("模型"));
        assert_eq!(gguf_stem("模型.bin"), None);
        assert_eq!(gguf_stem("é"), None);
        assert_eq!(gguf_stem("模型.GGUF"), Some("模型"));
    }

    #[test]
    fn normalize_accepts_direct_gguf_urls() {
        let (url, name) = normalize_model_url(
            "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/main/gemma-4-E2B_q4_0-it.gguf",
        )
        .unwrap();
        assert!(url.ends_with("gemma-4-E2B_q4_0-it.gguf"));
        assert_eq!(name, "gemma-4-E2B_q4_0-it.gguf");
    }

    #[test]
    fn normalize_rewrites_hf_blob_urls_and_keeps_the_query() {
        let (url, name) = normalize_model_url(
            "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/blob/main/gemma-4-12b-it-qat-q4_0.gguf?download=true#anchor",
        )
        .unwrap();
        assert_eq!(
            url,
            "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/main/gemma-4-12b-it-qat-q4_0.gguf?download=true",
            "the page URL is rewritten to the object; the query rides along"
        );
        assert_eq!(name, "gemma-4-12b-it-qat-q4_0.gguf");
    }

    /// A direct link's query is its **authorization**, not decoration: signed
    /// S3/CDN model links carry `?token=…`, and a request made without it is a
    /// request that 403s. So the query is stripped for *inspection* — the file
    /// name, the `.gguf` check, the transfer's identity — and kept on the URL
    /// that is actually fetched.
    #[test]
    fn a_signed_urls_authorization_survives_to_the_fetch() {
        let signed = "https://cdn.example.com/models/tiny.gguf?token=abc123&X-Amz-Expires=900";
        let target = resolve_model_download(signed).expect("resolves");
        assert_eq!(target.url, signed, "the fetch keeps every query parameter");
        assert_eq!(target.file_name, "tiny.gguf");
        assert_eq!(target.slug, "tiny");
        assert_eq!(
            target.canonical_url, "https://cdn.example.com/models/tiny.gguf",
            "provenance carries no credential"
        );
    }

    /// Every part's link, and each spelling of it, is the one model, under
    /// the slug adding it from disk gives.
    #[test]
    fn a_link_to_any_part_resolves_to_the_whole_model() {
        let base = "https://huggingface.co/a/b";
        let first = resolve_model_download(&format!(
            "{base}/resolve/main/Q4/big-Q4_K_M-00001-of-00003.gguf"
        ))
        .unwrap();
        assert_eq!(first.slug, "big-Q4_K_M");
        assert_eq!(first.file_name, "big-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(first.parts, 3);
        for other in [
            "resolve/main/Q4/big-Q4_K_M-00002-of-00003.gguf",
            "blob/main/Q4/big-Q4_K_M-00003-of-00003.gguf#x",
        ] {
            assert_eq!(
                resolve_model_download(&format!("{base}/{other}")).unwrap(),
                first
            );
        }
        let asked = resolve_model_download(&format!(
            "{base}/blob/main/Q4/big-Q4_K_M-00002-of-00003.gguf?download=true"
        ))
        .unwrap();
        assert_eq!(
            asked.url,
            format!("{}?download=true", first.url),
            "the query rides along"
        );
        assert_eq!(asked.canonical_url, first.canonical_url);
        #[cfg(feature = "desktop")]
        assert_eq!(
            asked.part(3),
            (
                format!("{base}/resolve/main/Q4/big-Q4_K_M-00003-of-00003.gguf?download=true"),
                "big-Q4_K_M-00003-of-00003.gguf".to_string()
            )
        );

        // One file, whatever its name suggests.
        for (name, slug) in [
            ("a-00001-of-00001.gguf", "a"),
            ("a-00004-of-00003.gguf", "a-00004-of-00003"),
            ("a-00000-of-00003.gguf", "a-00000-of-00003"),
            ("a-1-of-3.gguf", "a-1-of-3"),
        ] {
            let url = format!("https://example.com/{name}?token=x");
            let target = resolve_model_download(&url).unwrap();
            assert_eq!(
                (target.url, target.file_name.as_str(), target.slug.as_str()),
                (url, name, slug)
            );
            assert_eq!(target.parts, 1);
        }
    }

    /// A link whose other parts could not be fetched, counted or kept is
    /// refused when it is pasted.
    #[test]
    fn a_split_link_that_cannot_be_followed_is_refused() {
        let refused = |link: &str, why: &str| {
            let err = resolve_model_download(&format!("https://example.com/{link}"))
                .expect_err(link)
                .to_string();
            assert!(err.contains(why), "{link}: {err}");
        };
        for query in [
            "X-Amz-Signature=abc",
            "download=true&token=abc",
            "token=abc&download=true",
            "sig",
        ] {
            refused(
                &format!("big-00001-of-00002.gguf?{query}"),
                "this part alone",
            );
        }
        refused("big-00001-of-00513.gguf", "513 parts");
        refused("big-99999-of-99999.gguf", "99999 parts");
        assert!(resolve_model_download("https://example.com/big-00001-of-00512.gguf").is_ok());
        // The model's name is its folder's.
        refused("..-00001-of-00002.gguf", "does not name a model");
        refused(".-00001-of-00002.gguf", "does not name a model");
        refused(".big-00001-of-00002.gguf", "does not name a model");
        refused("..%2Fbig-00001-of-00002.gguf", "unsupported characters");
        refused("..\\big-00001-of-00002.gguf", "unsupported characters");
    }

    /// Equivalent spellings of one model resolve to one transfer identity.
    /// Callers key work on that slug — a key taken from the raw text would let
    /// the same transfer be requested twice, once per spelling.
    #[test]
    fn equivalent_spellings_resolve_to_one_slug() {
        let base = "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf";
        let file = "gemma-4-12b-it-qat-q4_0.gguf";
        let spellings = [
            format!("{base}/resolve/main/{file}"),
            format!("{base}/blob/main/{file}"),
            format!("{base}/blob/main/{file}?download=true"),
            format!("{base}/resolve/main/{file}#fragment"),
            format!("  {base}/resolve/main/{file}  "),
        ];
        let first = resolve_model_download(&spellings[0]).expect("resolves");
        assert_eq!(first.slug, "gemma-4-12b-it-qat-q4_0");
        for spelling in &spellings[1..] {
            let target = resolve_model_download(spelling).expect("resolves");
            assert_eq!(
                (&target.slug, &target.file_name, &target.canonical_url),
                (&first.slug, &first.file_name, &first.canonical_url),
                "`{spelling}` names the same transfer"
            );
        }
        // Identity is the path's alone, so two spellings that differ *only*
        // in their query — one signed link and its refreshed twin — are still
        // one transfer, and the second is refused rather than started again.
        let base = format!("{base}/resolve/main/{file}");
        let signed = resolve_model_download(&format!("{base}?token=one")).expect("resolves");
        let refreshed = resolve_model_download(&format!("{base}?token=two")).expect("resolves");
        assert_eq!(signed.slug, refreshed.slug);
        assert_ne!(signed.url, refreshed.url, "each fetches with its own token");
    }

    #[test]
    fn normalize_rejects_non_gguf_and_non_http() {
        assert!(normalize_model_url("https://example.com/model.bin").is_err());
        assert!(normalize_model_url("ftp://example.com/model.gguf").is_err());
        assert!(normalize_model_url("").is_err());
        assert!(normalize_model_url("https://example.com/").is_err());
    }

    #[test]
    fn the_default_model_is_the_hosted_default_in_every_build() {
        assert_eq!(
            crate::config::DEFAULT_MODEL,
            crate::config::HOSTED_DEFAULT_MODEL
        );
        // Labelled by its catalog name; anything else is title-cased by
        // token, backend dropped.
        assert_eq!(
            crate::db::default_agent_label(crate::config::DEFAULT_MODEL),
            "Qwen3.5-2B"
        );
        assert_eq!(crate::db::default_agent_label("qwen3-8b@ext"), "Qwen3 8b");
    }

    #[test]
    fn a_source_is_spelled_and_owned_as_its_column_says() {
        for source in [
            LocalModelSource::Download,
            LocalModelSource::Store,
            LocalModelSource::Ollama,
            LocalModelSource::LmStudio,
            LocalModelSource::HuggingFace,
            LocalModelSource::LlamaCppCache,
            LocalModelSource::Folder,
            LocalModelSource::File,
        ] {
            assert_eq!(LocalModelSource::parse(source.as_str()), Some(source));
            assert_eq!(
                serde_json::to_value(source).unwrap(),
                serde_json::json!(source.as_str())
            );
            let managed = matches!(source, LocalModelSource::Download | LocalModelSource::Store);
            assert_eq!(source.origin() == LocalModelOrigin::Managed, managed);
        }
    }

    #[test]
    fn slug_round_trips_through_id() {
        let slug = slug_for_file("gemma-4-E2B_q4_0-it.gguf");
        assert_eq!(slug, "gemma-4-E2B_q4_0-it");
        assert_eq!(engine_model_id("local", &slug), "gemma-4-E2B_q4_0-it@local");
    }

    #[test]
    fn slug_strips_any_case_variant_of_the_extension() {
        // The scan filter is case-insensitive, so the slug strip must be
        // too — otherwise a `model.GGUF` is advertised but can never be
        // loaded (its path would be reconstructed as `model.gguf`).
        assert_eq!(slug_for_file("model.GGUF"), "model");
        assert_eq!(slug_for_file("model.GgUf"), "model");
        assert_eq!(slug_for_file("model.gguf"), "model");
        assert_eq!(slug_for_file("model.bin"), "model.bin");
        assert_eq!(slug_for_file(".gguf"), "");
    }
}
