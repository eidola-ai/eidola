//! Finding GGUF models on this machine, and following an added model's
//! locator back to its file.
//!
//! Each source is a pure function over the directory it reads (a root), so
//! its tests run on fixture trees: Ollama's models directory (manifests →
//! the model layer → its content-addressed blob), the Hugging Face hub cache
//! (`models--<org>--<repo>/snapshots/<rev>/…`, a ref naming the revision),
//! and plain trees (LM Studio's models directory, llama.cpp's cache, this
//! profile's own `models/`, a folder the reader added). Which roots exist on
//! this machine is [`Roots::from_env`]'s question alone.
//!
//! Nothing here writes anything, and nothing runs it but a caller that asked:
//! detection is on demand, never at startup and never in the background.

use std::ffi::OsString;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use super::gguf::{self, GgufInfo};
use super::rows::FileStat;
use super::{LocalModelSource, LocalModelSpec};

/// How deep a plain tree is walked.
const MAX_DEPTH: usize = 6;
/// How many directory entries one root may cost.
const MAX_ENTRIES: usize = 50_000;
/// The bytes hashed between two progress reports.
const HASH_CHUNK: usize = 1 << 20;

/// Ollama's default registry and namespace, which its model names omit.
const OLLAMA_REGISTRY: &str = "registry.ollama.ai";
const OLLAMA_LIBRARY: &str = "library";
/// The media type of an Ollama manifest's model weights.
const OLLAMA_MODEL_LAYER: &str = "application/vnd.ollama.image.model";

/// Where detection looks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Roots {
    /// This profile's own `<data_dir>/models`.
    pub(crate) store: PathBuf,
    pub(crate) ollama: Option<PathBuf>,
    pub(crate) huggingface: Option<PathBuf>,
    /// LM Studio's models directory, and its legacy location.
    pub(crate) lmstudio: Vec<PathBuf>,
    pub(crate) llamacpp_cache: Option<PathBuf>,
    /// The folders the reader added.
    pub(crate) folders: Vec<PathBuf>,
}

impl Roots {
    /// The roots on this machine, from the environment and the home
    /// directory as each tool resolves its own.
    pub(crate) fn from_env(store: PathBuf, folders: Vec<PathBuf>) -> Self {
        Self::resolve(
            store,
            folders,
            dirs::home_dir().as_deref(),
            &|name| std::env::var_os(name).filter(|v| !v.is_empty()),
            cfg!(target_os = "macos"),
        )
    }

    /// [`Self::from_env`] over an injected home and environment.
    pub(crate) fn resolve(
        store: PathBuf,
        folders: Vec<PathBuf>,
        home: Option<&Path>,
        var: &dyn Fn(&str) -> Option<OsString>,
        macos: bool,
    ) -> Self {
        let in_home = |rel: &str| home.map(|h| h.join(rel));
        let cache = var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| in_home(".cache"));
        let ollama = var("OLLAMA_MODELS")
            .map(PathBuf::from)
            .or_else(|| in_home(".ollama/models"));
        let huggingface = var("HF_HUB_CACHE")
            .map(PathBuf::from)
            .or_else(|| var("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
            .or_else(|| cache.as_ref().map(|c| c.join("huggingface/hub")));
        let llamacpp_cache = var("LLAMA_CACHE").map(PathBuf::from).or_else(|| {
            if macos {
                in_home("Library/Caches/llama.cpp")
            } else {
                cache.as_ref().map(|c| c.join("llama.cpp"))
            }
        });
        let lmstudio = [".lmstudio/models", ".cache/lm-studio/models"]
            .into_iter()
            .filter_map(in_home)
            .collect();
        Roots {
            store,
            ollama,
            huggingface,
            lmstudio,
            llamacpp_cache,
            folders,
        }
    }
}

/// One model file found: what adding it would record, its parts, and what
/// its header says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub(crate) spec: LocalModelSpec,
    /// The file, or every part of a split GGUF in order.
    pub(crate) parts: Vec<PathBuf>,
    pub(crate) info: GgufInfo,
}

impl Candidate {
    /// The display name: the header's `general.name`, else the Ollama name,
    /// else the file's stem.
    pub(crate) fn display_name(&self) -> String {
        if let Some(name) = self.info.name.as_deref().map(str::trim)
            && !name.is_empty()
        {
            return name.to_string();
        }
        if self.spec.source == LocalModelSource::Ollama {
            return self.spec.locator.clone();
        }
        stem_name(&self.parts[0])
    }

    /// The slug this file would be added under, before any other row's is
    /// taken into account: the Ollama name, else the file's stem.
    pub(crate) fn base_slug(&self) -> String {
        match self.spec.source {
            LocalModelSource::Ollama => sanitize_slug(&self.spec.locator),
            _ => sanitize_slug(&model_stem(&self.parts[0])),
        }
    }
}

/// Every model the roots hold, each file once: a file two roots reach (a
/// folder that is the Hugging Face cache) is listed under the first source
/// that found it, in the order this profile's store, Ollama, Hugging Face,
/// LM Studio, llama.cpp's cache, then the reader's folders.
pub(crate) fn detect(roots: &Roots) -> Vec<Candidate> {
    let mut found = tree(&roots.store, LocalModelSource::Store);
    if let Some(root) = &roots.ollama {
        found.extend(ollama(root));
    }
    if let Some(root) = &roots.huggingface {
        found.extend(huggingface(root));
    }
    for root in &roots.lmstudio {
        found.extend(tree(root, LocalModelSource::LmStudio));
    }
    if let Some(root) = &roots.llamacpp_cache {
        found.extend(tree(root, LocalModelSource::LlamaCppCache));
    }
    for root in &roots.folders {
        found.extend(tree(root, LocalModelSource::Folder));
    }
    let mut seen = std::collections::HashSet::new();
    found.retain(|c| seen.insert(std::fs::canonicalize(&c.parts[0]).unwrap_or(c.parts[0].clone())));
    found
}

/// The models in an Ollama models directory: each manifest's model layer,
/// named as Ollama names it (`llama3:latest`, `ns/model:tag`,
/// `host/ns/model:tag`).
pub(crate) fn ollama(root: &Path) -> Vec<Candidate> {
    let mut out = Vec::new();
    let manifests = root.join("manifests");
    for host in read_dirs(&manifests) {
        for namespace in read_dirs(&host) {
            for model in read_dirs(&namespace) {
                for tag in read_files(&model) {
                    let name = ollama_name(
                        &file_name(&host),
                        &file_name(&namespace),
                        &file_name(&model),
                        &file_name(&tag),
                    );
                    let spec = LocalModelSpec {
                        source: LocalModelSource::Ollama,
                        root: Some(root.display().to_string()),
                        locator: name,
                    };
                    if let Ok(Some(parts)) = resolve(&spec)
                        && let Some(info) = model_header(&parts[0])
                    {
                        out.push(Candidate { spec, parts, info });
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.spec.locator.cmp(&b.spec.locator));
    out
}

fn ollama_name(host: &str, namespace: &str, model: &str, tag: &str) -> String {
    if host == OLLAMA_REGISTRY && namespace == OLLAMA_LIBRARY {
        format!("{model}:{tag}")
    } else if host == OLLAMA_REGISTRY {
        format!("{namespace}/{model}:{tag}")
    } else {
        format!("{host}/{namespace}/{model}:{tag}")
    }
}

/// The manifest an Ollama model name lives at, relative to the models root.
fn ollama_manifest(name: &str) -> Option<PathBuf> {
    let (path, tag) = name.rsplit_once(':').unwrap_or((name, "latest"));
    let segments: Vec<&str> = path.split('/').collect();
    let (host, namespace, model) = match segments.as_slice() {
        [model] => (OLLAMA_REGISTRY, OLLAMA_LIBRARY, *model),
        [namespace, model] => (OLLAMA_REGISTRY, *namespace, *model),
        [host, namespace, model] => (*host, *namespace, *model),
        _ => return None,
    };
    if [host, namespace, model, tag]
        .iter()
        .any(|s| s.is_empty() || *s == "." || *s == "..")
    {
        return None;
    }
    Some(
        Path::new("manifests")
            .join(host)
            .join(namespace)
            .join(model)
            .join(tag),
    )
}

/// The models in a Hugging Face hub cache: every `.gguf` in every snapshot,
/// located by the ref that names its revision (`main` preferred), or by the
/// revision itself when no ref does.
pub(crate) fn huggingface(root: &Path) -> Vec<Candidate> {
    let mut out = Vec::new();
    for repo_dir in read_dirs(root) {
        let dir_name = file_name(&repo_dir);
        let Some(repo) = dir_name.strip_prefix("models--") else {
            continue;
        };
        let repo_id = repo.replacen("--", "/", 1);
        let refs = hf_refs(&repo_dir.join("refs"));
        for snapshot in read_dirs(&repo_dir.join("snapshots")) {
            let rev = file_name(&snapshot);
            let reference = refs
                .iter()
                .filter(|(_, r)| *r == rev)
                .map(|(name, _)| name.clone())
                .min_by_key(|name| (name != "main", name.clone()))
                .unwrap_or_else(|| rev.clone());
            let mut budget = MAX_ENTRIES;
            for file in walk_files(&snapshot, &mut budget) {
                let Some(rel) = relative(&snapshot, &file) else {
                    continue;
                };
                if !is_gguf_name(&rel) || !is_first_part(&rel) {
                    continue;
                }
                let spec = LocalModelSpec {
                    source: LocalModelSource::HuggingFace,
                    root: Some(root.display().to_string()),
                    locator: format!("{repo_id}@{reference}:{rel}"),
                };
                if let Ok(Some(parts)) = resolve(&spec)
                    && let Some(info) = model_header(&parts[0])
                {
                    out.push(Candidate { spec, parts, info });
                }
            }
        }
    }
    out.sort_by(|a, b| a.spec.locator.cmp(&b.spec.locator));
    out
}

/// Every `(ref name, revision)` under a repository's `refs/`.
fn hf_refs(dir: &Path) -> Vec<(String, String)> {
    let mut budget = 1_000;
    walk_files(dir, &mut budget)
        .into_iter()
        .filter_map(|path| {
            let name = relative(dir, &path)?;
            let rev = std::fs::read_to_string(&path).ok()?.trim().to_string();
            Some((name, rev))
        })
        .collect()
}

/// The models in a plain tree: every `.gguf` under `root`, located by its
/// path relative to it.
pub(crate) fn tree(root: &Path, source: LocalModelSource) -> Vec<Candidate> {
    let mut out = Vec::new();
    let mut budget = MAX_ENTRIES;
    for file in walk_files(root, &mut budget) {
        let Some(rel) = relative(root, &file) else {
            continue;
        };
        if !is_gguf_name(&rel) || !is_first_part(&rel) {
            continue;
        }
        let spec = LocalModelSpec {
            source,
            root: Some(root.display().to_string()),
            locator: rel,
        };
        if let Ok(Some(parts)) = resolve(&spec)
            && let Some(info) = model_header(&parts[0])
        {
            out.push(Candidate { spec, parts, info });
        }
    }
    out.sort_by(|a, b| a.spec.locator.cmp(&b.spec.locator));
    out
}

/// A single file by path, as the reader names it.
pub(crate) fn file(path: &Path) -> Result<Candidate, String> {
    if !path.is_absolute() {
        return Err(format!("`{}` is not an absolute path", path.display()));
    }
    let spec = LocalModelSpec {
        source: LocalModelSource::File,
        root: None,
        locator: path.display().to_string(),
    };
    let parts = resolve(&spec)?.ok_or_else(|| {
        format!(
            "`{}` is not a model file (or a part of its split set is missing)",
            path.display()
        )
    })?;
    let info = model_header(&parts[0])
        .ok_or_else(|| format!("`{}` is not a GGUF language model", path.display()))?;
    Ok(Candidate { spec, parts, info })
}

/// What a spec names now: every part of the file, in order; `None` when the
/// locator names no file (or a split set with a part missing); `Err` for a
/// spec no source could have written.
pub(crate) fn resolve(spec: &LocalModelSpec) -> Result<Option<Vec<PathBuf>>, String> {
    Ok(locate(spec)?.as_deref().and_then(parts_of))
}

/// Every path a spec's file is made of, whether or not each is there now:
/// the parts a split set names, in order, when some are gone. Empty when
/// the locator names nothing to look for.
pub(crate) fn expected_parts(spec: &LocalModelSpec) -> Result<Vec<PathBuf>, String> {
    Ok(locate(spec)?
        .and_then(|first| expected_parts_of(&first))
        .unwrap_or_default())
}

/// The path a spec's locator names (a split set's first part); `None` when
/// the source's own records name no file now.
fn locate(spec: &LocalModelSpec) -> Result<Option<PathBuf>, String> {
    let root = || {
        spec.root
            .as_deref()
            .map(PathBuf::from)
            .ok_or_else(|| format!("a `{}` model needs a root", spec.source.as_str()))
    };
    let first = match spec.source {
        LocalModelSource::File => {
            if spec.root.is_some() {
                return Err("a single file has no root".into());
            }
            PathBuf::from(&spec.locator)
        }
        LocalModelSource::Ollama => {
            let root = root()?;
            let manifest = ollama_manifest(&spec.locator)
                .ok_or_else(|| format!("`{}` is not an Ollama model name", spec.locator))?;
            let Ok(text) = std::fs::read_to_string(root.join(manifest)) else {
                return Ok(None);
            };
            let Some(digest) = ollama_model_digest(&text) else {
                return Ok(None);
            };
            root.join("blobs").join(digest.replacen(':', "-", 1))
        }
        LocalModelSource::HuggingFace => {
            let root = root()?;
            let (repo, rest) = spec
                .locator
                .split_once('@')
                .ok_or_else(|| format!("`{}` is not a Hugging Face locator", spec.locator))?;
            let (reference, file) = rest
                .split_once(':')
                .ok_or_else(|| format!("`{}` is not a Hugging Face locator", spec.locator))?;
            if !safe_relative(file) || repo.is_empty() || !safe_relative(reference) {
                return Err(format!("`{}` is not a Hugging Face locator", spec.locator));
            }
            let repo_dir = root.join(format!("models--{}", repo.replace('/', "--")));
            let rev = match std::fs::read_to_string(repo_dir.join("refs").join(reference)) {
                Ok(rev) => rev.trim().to_string(),
                Err(_) if is_revision(reference) => reference.to_string(),
                Err(_) => return Ok(None),
            };
            if !is_revision(&rev) {
                return Ok(None);
            }
            repo_dir.join("snapshots").join(rev).join(file)
        }
        LocalModelSource::Download
        | LocalModelSource::Store
        | LocalModelSource::LmStudio
        | LocalModelSource::LlamaCppCache
        | LocalModelSource::Folder => {
            if !safe_relative(&spec.locator) {
                return Err(format!("`{}` is not a path inside its root", spec.locator));
            }
            root()?.join(&spec.locator)
        }
    };
    Ok(Some(first))
}

/// The digest of an Ollama manifest's model layer.
fn ollama_model_digest(manifest: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(manifest).ok()?;
    value
        .get("layers")?
        .as_array()?
        .iter()
        .find(|layer| layer.get("mediaType").and_then(|m| m.as_str()) == Some(OLLAMA_MODEL_LAYER))
        .and_then(|layer| layer.get("digest")?.as_str())
        .filter(|d| {
            d.strip_prefix("sha256:")
                .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        })
        .map(str::to_string)
}

/// The size and modification time of every part together, and where the
/// first is.
pub(crate) fn stat(parts: &[PathBuf]) -> io::Result<FileStat> {
    let mut size_bytes = 0u64;
    let mut mtime_ms = i64::MIN;
    for part in parts {
        let meta = std::fs::metadata(part)?;
        size_bytes = size_bytes.saturating_add(meta.len());
        let modified = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        mtime_ms = mtime_ms.max(modified);
    }
    Ok(FileStat {
        path: parts
            .first()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        size_bytes,
        mtime_ms,
    })
}

/// The SHA-256 of every part's bytes, in order, as lowercase hex. `progress`
/// is told the bytes read so far, every [`HASH_CHUNK`].
pub(crate) fn hash(parts: &[PathBuf], progress: &mut dyn FnMut(u64)) -> io::Result<String> {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK];
    let mut done = 0u64;
    for part in parts {
        let mut file = std::fs::File::open(part)?;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            done += n as u64;
            progress(done);
        }
    }
    Ok(hex(&hasher.finalize()))
}

/// Lowercase hex.
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A slug in the characters a `<slug>@local` name may hold, at most 128 of
/// them.
pub(crate) fn sanitize_slug(raw: &str) -> String {
    let mut slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '+' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    slug.truncate(120);
    let slug = slug.trim_matches(['-', '.', '/', ':']).to_string();
    if slug.is_empty() {
        "model".to_string()
    } else {
        slug
    }
}

/// The header of a language model's GGUF file, or `None` for a file that is
/// not one (no magic, or a multimodal projector).
fn model_header(path: &Path) -> Option<GgufInfo> {
    if file_name(path).to_ascii_lowercase().contains("mmproj") {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let info = gguf::read_info(io::BufReader::new(file)).ok()?;
    (!info.is_projector()).then_some(info)
}

/// The file, or every part of the split set it is the first of; `None` when
/// a part is not a file.
fn parts_of(first: &Path) -> Option<Vec<PathBuf>> {
    let parts = expected_parts_of(first)?;
    parts.iter().all(|p| p.is_file()).then_some(parts)
}

/// The paths of the file or of the split set it is the first of, there or
/// not; `None` for a split part that is not the first.
fn expected_parts_of(first: &Path) -> Option<Vec<PathBuf>> {
    let name = file_name(first);
    match split_part(&name) {
        Some((prefix, 1, count, ext)) => Some(
            (1..=count)
                .map(|k| first.with_file_name(format!("{prefix}-{k:05}-of-{count:05}{ext}")))
                .collect(),
        ),
        Some(_) => None,
        None => Some(vec![first.to_path_buf()]),
    }
}

/// A split GGUF part's name: `(prefix, index, count, extension)` for
/// `<prefix>-00001-of-00003.gguf`.
fn split_part(name: &str) -> Option<(&str, u32, u32, &str)> {
    let stem = super::gguf_stem(name)?;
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

fn is_gguf_name(name: &str) -> bool {
    super::gguf_stem(name).is_some()
}

fn is_first_part(rel: &str) -> bool {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    split_part(name).is_none_or(|(_, index, _, _)| index == 1)
}

/// A file's name without its extension or a split part's suffix.
fn model_stem(path: &Path) -> String {
    let name = file_name(path);
    if let Some((prefix, ..)) = split_part(&name) {
        return prefix.to_string();
    }
    super::gguf_stem(&name).map_or_else(|| name.clone(), str::to_string)
}

fn stem_name(path: &Path) -> String {
    model_stem(path).replace(['-', '_'], " ")
}

/// A relative path with no `..`, no root and no empty segment.
fn safe_relative(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && rel
            .split('/')
            .all(|s| !s.is_empty() && s != "." && s != "..")
}

fn is_revision(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `path` relative to `root`, with `/` separators; `None` outside it or for
/// a name that is not UTF-8.
fn relative(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let parts: Option<Vec<&str>> = rel.components().map(|c| c.as_os_str().to_str()).collect();
    Some(parts?.join("/"))
}

/// The directories in `dir`, sorted, hidden ones skipped.
fn read_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// The files in `dir` (a link to a file counts), sorted, hidden ones skipped.
fn read_files(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    out.sort();
    out
}

/// Every file under `root` to [`MAX_DEPTH`], within `budget` entries. Hidden
/// entries are skipped and links to directories are not followed, so a
/// cycle cannot hold the walk; a link to a file counts as a file.
fn walk_files(root: &Path, budget: &mut usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if *budget == 0 {
                return out;
            }
            *budget -= 1;
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() {
                if depth < MAX_DEPTH {
                    stack.push((path, depth + 1));
                }
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::super::gguf::{TestValue, header_for_test};
    use super::*;

    fn model_bytes(name: &'static str) -> Vec<u8> {
        let mut bytes = header_for_test(&[
            ("general.architecture", TestValue::Str("llama")),
            ("general.name", TestValue::Str(name)),
            ("general.file_type", TestValue::U32(15)),
        ]);
        bytes.extend_from_slice(b"weights");
        bytes
    }

    fn write(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn sha(bytes: &[u8]) -> String {
        use sha2::Digest;
        hex(&sha2::Sha256::digest(bytes))
    }

    /// An Ollama tree: a manifest per tag naming its layers by digest, the
    /// model layer a blob named by its hash, a projector layer beside it.
    fn ollama_fixture(root: &Path, name: &[&str; 4], weights: &[u8]) -> PathBuf {
        let digest = sha(weights);
        let blob = root.join("blobs").join(format!("sha256-{digest}"));
        write(&blob, weights);
        let manifest = serde_json::json!({
            "schemaVersion": 2,
            "layers": [
                { "mediaType": "application/vnd.ollama.image.projector",
                  "digest": format!("sha256:{}", "b".repeat(64)) },
                { "mediaType": "application/vnd.ollama.image.model",
                  "digest": format!("sha256:{digest}"), "size": weights.len() },
            ],
        });
        let path = root
            .join("manifests")
            .join(name[0])
            .join(name[1])
            .join(name[2])
            .join(name[3]);
        write(&path, manifest.to_string().as_bytes());
        blob
    }

    #[test]
    fn ollama_models_are_named_as_ollama_names_them_and_found_by_their_model_layer() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let blob = ollama_fixture(
            root,
            &["registry.ollama.ai", "library", "llama3", "latest"],
            &model_bytes("Llama 3"),
        );
        ollama_fixture(
            root,
            &["registry.ollama.ai", "someone", "tiny", "q4"],
            &model_bytes("Tiny"),
        );
        ollama_fixture(
            root,
            &["hf.co", "org", "repo", "Q4_K_M"],
            &model_bytes("Repo"),
        );
        // A manifest whose model layer is not a GGUF is not a model.
        ollama_fixture(
            root,
            &["registry.ollama.ai", "library", "broken", "latest"],
            b"not gguf",
        );
        let found = ollama(root);
        let names: Vec<&str> = found.iter().map(|c| c.spec.locator.as_str()).collect();
        assert_eq!(
            names,
            ["hf.co/org/repo:Q4_K_M", "llama3:latest", "someone/tiny:q4"]
        );
        let llama = &found[1];
        assert_eq!(llama.parts, vec![blob]);
        assert_eq!(llama.display_name(), "Llama 3");
        assert_eq!(llama.base_slug(), "llama3:latest");
        assert_eq!(llama.info.quantization.as_deref(), Some("Q4_K_M"));
        // Each name resolves back to the blob its manifest names now.
        for c in &found {
            assert_eq!(resolve(&c.spec).unwrap(), Some(c.parts.clone()));
        }
    }

    /// A tag that moves is followed: the same name resolves to the blob its
    /// manifest names now.
    #[test]
    fn an_ollama_tag_that_moved_resolves_to_its_new_blob() {
        let dir = tempfile::tempdir().unwrap();
        let name = ["registry.ollama.ai", "library", "llama3", "latest"];
        let first = ollama_fixture(dir.path(), &name, &model_bytes("one"));
        let spec = ollama(dir.path()).remove(0).spec;
        let second = ollama_fixture(dir.path(), &name, &model_bytes("two"));
        assert_ne!(first, second);
        assert_eq!(resolve(&spec).unwrap(), Some(vec![second]));
        std::fs::remove_dir_all(dir.path().join("manifests")).unwrap();
        assert_eq!(resolve(&spec).unwrap(), None, "a removed tag names nothing");
    }

    /// The hub cache: a snapshot's files are links into `blobs/`, the ref
    /// names the revision, and an older snapshot no ref names is located by
    /// its revision.
    #[cfg(unix)]
    /// A name is any string a filesystem holds: non-ASCII and very short ones
    /// pass through every entry point (a single file, a folder scan, an
    /// Ollama manifest, the Hugging Face cache) without any cut landing
    /// inside a character.
    #[test]
    fn non_ascii_and_short_names_pass_every_entry_point() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // A single file is taken by its header, whatever its name.
        for name in ["模型.bin", "é", "a", "模型.gguf", "ü-00001-of-00001.gguf"] {
            let path = root.join("single").join(name);
            write(&path, &model_bytes("x"));
            let found = file(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!found.base_slug().is_empty(), "{name}");
            assert!(!found.display_name().is_empty(), "{name}");
        }

        let folder = root.join("folder");
        for name in [
            "模型.gguf",
            "é.GGUF",
            "x.gguf",
            "ü-00001-of-00002.gguf",
            "ü-00002-of-00002.gguf",
            "模型.bin",
            "ab",
        ] {
            write(&folder.join(name), &model_bytes("x"));
        }
        let found = tree(&folder, LocalModelSource::Folder);
        let locators: Vec<&str> = found.iter().map(|c| c.spec.locator.as_str()).collect();
        assert_eq!(
            locators,
            ["x.gguf", "é.GGUF", "ü-00001-of-00002.gguf", "模型.gguf"]
        );
        assert_eq!(found[2].parts.len(), 2);
        assert_eq!(found[2].base_slug(), "model");

        let ollama_root = root.join("ollama");
        ollama_fixture(
            &ollama_root,
            &["registry.ollama.ai", "library", "模型", "最新"],
            &model_bytes("x"),
        );
        let found = ollama(&ollama_root);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].spec.locator, "模型:最新");
        assert!(resolve(&found[0].spec).unwrap().is_some());

        let hub = root.join("hub");
        let rev = "a".repeat(40);
        for name in ["模型.gguf", "a.gguf"] {
            write(
                &hub.join("models--org--模型/snapshots")
                    .join(&rev)
                    .join(name),
                &model_bytes("x"),
            );
        }
        write(&hub.join("models--org--模型/refs/main"), rev.as_bytes());
        let found = huggingface(&hub);
        let locators: Vec<&str> = found.iter().map(|c| c.spec.locator.as_str()).collect();
        assert_eq!(
            locators,
            ["org/模型@main:a.gguf", "org/模型@main:模型.gguf"]
        );
        for candidate in &found {
            assert!(resolve(&candidate.spec).unwrap().is_some());
        }
    }

    #[test]
    fn hugging_face_snapshots_are_located_by_ref_and_follow_it() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("models--org--Model-GGUF");
        let (old, new) = ("a".repeat(40), "c".repeat(40));
        for (rev, weights) in [(&old, model_bytes("old")), (&new, model_bytes("new"))] {
            let blob = repo.join("blobs").join(sha(&weights));
            write(&blob, &weights);
            let link = repo.join("snapshots").join(rev).join("model-Q4_K_M.gguf");
            std::fs::create_dir_all(link.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(&blob, &link).unwrap();
        }
        // A projector in the same snapshot is not offered.
        write(
            &repo
                .join("snapshots")
                .join(&new)
                .join("mmproj-model-f16.gguf"),
            &model_bytes("projector"),
        );
        write(&repo.join("refs/main"), new.as_bytes());
        let found = huggingface(dir.path());
        let locators: Vec<&str> = found.iter().map(|c| c.spec.locator.as_str()).collect();
        assert_eq!(
            locators,
            [
                format!("org/Model-GGUF@{old}:model-Q4_K_M.gguf"),
                "org/Model-GGUF@main:model-Q4_K_M.gguf".to_string(),
            ]
        );
        let main = found[1].spec.clone();
        // `main` moves back to the old revision: the locator follows it.
        write(&repo.join("refs/main"), old.as_bytes());
        assert_eq!(
            resolve(&main).unwrap(),
            Some(vec![
                repo.join("snapshots").join(&old).join("model-Q4_K_M.gguf")
            ])
        );
    }

    #[test]
    fn a_plain_tree_finds_gguf_files_and_split_sets_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(&root.join("pub/repo/a-Q4_K_M.gguf"), &model_bytes("A"));
        write(&root.join("pub/repo/notes.txt"), b"hello");
        write(&root.join("pub/fake.gguf"), b"not a model");
        write(&root.join(".hidden/b.gguf"), &model_bytes("hidden"));
        for k in 1..=2 {
            write(
                &root.join(format!("big/big-0000{k}-of-00002.gguf")),
                &model_bytes("Big"),
            );
        }
        // A split set with a part missing is not a model yet.
        write(
            &root.join("half/half-00001-of-00002.gguf"),
            &model_bytes("Half"),
        );
        let found = tree(root, LocalModelSource::LmStudio);
        let locators: Vec<&str> = found.iter().map(|c| c.spec.locator.as_str()).collect();
        assert_eq!(
            locators,
            ["big/big-00001-of-00002.gguf", "pub/repo/a-Q4_K_M.gguf"]
        );
        assert_eq!(found[0].parts.len(), 2);
        assert_eq!(found[0].base_slug(), "big");
        assert_eq!(found[1].base_slug(), "a-Q4_K_M");
        assert_eq!(found[1].display_name(), "A");
    }

    #[test]
    fn detection_lists_each_file_once_under_the_first_source_to_find_it() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let hub = dir.path().join("hub");
        write(&store.join("mine.gguf"), &model_bytes("Mine"));
        write(&store.join("partial.gguf.part"), &model_bytes("Partial"));
        let repo = hub.join("models--org--r");
        write(&repo.join("refs/main"), "e".repeat(40).as_bytes());
        write(
            &repo.join("snapshots").join("e".repeat(40)).join("r.gguf"),
            &model_bytes("R"),
        );
        let roots = Roots {
            store: store.clone(),
            huggingface: Some(hub.clone()),
            // The reader's folder happens to be the hub cache.
            folders: vec![hub.clone()],
            ..Roots::default()
        };
        let found = detect(&roots);
        let sources: Vec<(LocalModelSource, &str)> = found
            .iter()
            .map(|c| (c.spec.source, c.spec.locator.as_str()))
            .collect();
        assert_eq!(
            sources,
            [
                (LocalModelSource::Store, "mine.gguf"),
                (LocalModelSource::HuggingFace, "org/r@main:r.gguf"),
            ]
        );
    }

    #[test]
    fn a_single_file_must_be_an_absolute_gguf_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.gguf");
        write(&path, &model_bytes("X"));
        assert_eq!(
            file(&path).unwrap().spec.locator,
            path.display().to_string()
        );
        assert!(file(Path::new("relative.gguf")).is_err());
        write(&dir.path().join("y.gguf"), b"nope");
        assert!(file(&dir.path().join("y.gguf")).is_err());
        assert!(file(&dir.path().join("missing.gguf")).is_err());
    }

    #[test]
    fn a_locator_cannot_leave_its_root() {
        let spec = |source, locator: &str| LocalModelSpec {
            source,
            root: Some("/r".into()),
            locator: locator.into(),
        };
        assert!(resolve(&spec(LocalModelSource::Folder, "../etc/x.gguf")).is_err());
        assert!(resolve(&spec(LocalModelSource::Folder, "/abs.gguf")).is_err());
        assert!(resolve(&spec(LocalModelSource::Ollama, "a/b/c/d:t")).is_err());
        assert!(resolve(&spec(LocalModelSource::Ollama, "../x:t")).is_err());
        assert!(resolve(&spec(LocalModelSource::HuggingFace, "o/r@main:../x.gguf")).is_err());
        assert!(
            resolve(&LocalModelSpec {
                source: LocalModelSource::File,
                root: Some("/r".into()),
                locator: "/r/x.gguf".into(),
            })
            .is_err()
        );
    }

    #[test]
    fn the_roots_follow_each_tools_own_environment() {
        let home = Path::new("/home/u");
        let none = |_: &str| None;
        let roots = Roots::resolve(PathBuf::from("/s"), Vec::new(), Some(home), &none, false);
        assert_eq!(roots.ollama, Some(home.join(".ollama/models")));
        assert_eq!(roots.huggingface, Some(home.join(".cache/huggingface/hub")));
        assert_eq!(roots.llamacpp_cache, Some(home.join(".cache/llama.cpp")));
        assert_eq!(
            roots.lmstudio,
            [
                home.join(".lmstudio/models"),
                home.join(".cache/lm-studio/models")
            ]
        );
        let mac = Roots::resolve(PathBuf::from("/s"), Vec::new(), Some(home), &none, true);
        assert_eq!(
            mac.llamacpp_cache,
            Some(home.join("Library/Caches/llama.cpp"))
        );
        let env = |name: &str| match name {
            "OLLAMA_MODELS" => Some("/o".into()),
            "HF_HOME" => Some("/hf".into()),
            "LLAMA_CACHE" => Some("/l".into()),
            _ => None,
        };
        let roots = Roots::resolve(PathBuf::from("/s"), Vec::new(), Some(home), &env, true);
        assert_eq!(roots.ollama, Some(PathBuf::from("/o")));
        assert_eq!(roots.huggingface, Some(PathBuf::from("/hf/hub")));
        assert_eq!(roots.llamacpp_cache, Some(PathBuf::from("/l")));
        let hub = |name: &str| (name == "HF_HUB_CACHE").then(|| "/hub".into());
        assert_eq!(
            Roots::resolve(PathBuf::from("/s"), Vec::new(), Some(home), &hub, false).huggingface,
            Some(PathBuf::from("/hub"))
        );
    }

    #[test]
    fn hashing_covers_every_part_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a"), dir.path().join("b"));
        write(&a, b"first ");
        write(&b, b"second");
        let mut seen = 0;
        let digest = hash(&[a.clone(), b.clone()], &mut |n| seen = n).unwrap();
        assert_eq!(digest, sha(b"first second"));
        assert_eq!(seen, 12);
        assert_eq!(stat(&[a, b]).unwrap().size_bytes, 12);
    }

    #[test]
    fn slugs_keep_to_the_characters_a_reference_may_hold() {
        assert_eq!(sanitize_slug("llama3:latest"), "llama3:latest");
        assert_eq!(sanitize_slug("My Model (1)"), "My-Model--1");
        assert_eq!(sanitize_slug("@@"), "model");
        assert!(sanitize_slug(&"x".repeat(300)).len() <= 128);
    }
}
