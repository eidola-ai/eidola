//! The model catalog: one row per set of weights, keyed by the weights hash,
//! with tags as movable names for a hash.
//!
//! The rows are the hand-written files under `models/` at the workspace root
//! (`models/<family>/<label>.toml`), checked and rendered as Rust by
//! `build.rs` (`eidola_common::model_catalog`, the reader the client's build
//! runs too) and compiled in as [`MODEL_CATALOG`]. The build also
//! binds them to the engine pins (`releases/trust/engine-enclaves.json`) one
//! to one by hash, so a gateway that builds serves exactly the rows it pins.
//!
//! **The natural key of a model is its weights hash** (the SHA-256 the
//! engine computes over every file it reads from its weights directory;
//! `docs/model-identity.md`). A tag is a name that resolves to exactly one
//! hash in a given build, and moves only with a release. A client names a
//! model by [`ModelReference`]: `tag` (follow the tag), `tag@sha256:<hex>`
//! (a pin: the digest is authoritative and the tag a label, as in a container
//! image reference) or `sha256:<hex>` (the hash alone). The gateway resolves the reference to a hash at the edge, and
//! everything after it (routing, placement, billing, logs, telemetry) sees
//! only the hash.

use eidola_common::architecture::Architecture;
pub use eidola_common::model_reference::{DIGEST_PREFIX, MAX_TAG_LEN, ModelReference, is_tag};

use crate::types::{Modality, OutputBudgetClass};

include!(concat!(env!("OUT_DIR"), "/model_catalog.gen.rs"));

/// One catalog row: a set of weights, what they can do, and what we charge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatalogRow {
    /// The weights hash, lowercase hex: the row's key.
    pub sha256: &'static str,
    pub architecture: Architecture,
    /// The names that resolve to this hash. Each tag names exactly one row.
    pub tags: &'static [&'static str],
    /// The source repository, `<owner>/<name>`.
    pub repo: &'static str,
    /// The source repository's revision (40 hex digits).
    pub revision: &'static str,
    /// Every file the weights hash covers, sorted by path.
    pub files: &'static [WeightsFile],
    pub name: &'static str,
    pub description: &'static str,
    pub context_length: u64,
    /// Whether the model accepts a `tools` request field.
    pub tool_calling: bool,
    /// Whether the model supports reasoning before its answer (by default or
    /// opt-in).
    pub reasoning: bool,
    pub input_modalities: &'static [Modality],
    pub output_modalities: &'static [Modality],
    /// The largest completion we are prepared to ask this model for.
    ///
    /// **Declared by us, not transcribed.** It is a ceiling we commit to: a
    /// length the model has been seen to reach comfortably, kept well inside
    /// its context window so a long prompt still leaves room to answer.
    /// Budget ladders live *under* this number; none may cross it.
    pub max_output_tokens: Option<u64>,
    /// Which public output-budget ladder the model draws from. Declared
    /// rather than derived from `reasoning`, so a model can be moved between
    /// ladders without the catalog having to lie about what it does.
    pub output_budget_class: OutputBudgetClass,
    /// The price, in USD. The variant is the row's
    /// pricing shape, whatever the amounts (a zero price keeps its shape).
    pub price: RowPrice,
    pub lifecycle: Lifecycle,
}

/// A row's price, in USD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowPrice {
    /// `cached_input_per_m` prices a prompt token a request declares cached,
    /// where the row sells one; never above `input_per_m`.
    PerToken {
        input_per_m: f64,
        output_per_m: f64,
        cached_input_per_m: Option<f64>,
        prompt_tiers: &'static [PromptTier],
    },
    PerRequest {
        usd: f64,
    },
}

/// Whole-request prices at an inclusive real prompt length, in USD per million.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptTier {
    pub prompt_tokens_gte: u64,
    pub input_per_m: f64,
    pub cached_input_per_m: Option<f64>,
    pub output_per_m: f64,
}

/// One file the weights hash covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightsFile {
    /// The file's name in the weights directory (and in the source
    /// repository at its revision).
    pub path: &'static str,
    pub size: u64,
    /// Lowercase hex.
    pub sha256: &'static str,
}

/// Whether a row is served.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lifecycle {
    /// Served.
    Current,
    /// Served, with its retirement announced for `retire_after`
    /// (`YYYY-MM-DD`). A release retires it; the date is a notice, not a
    /// timer.
    Deprecated { retire_after: &'static str },
    /// Not served and not pinned. A reference to it is refused as retired.
    Retired { retire_after: Option<&'static str> },
}

impl Lifecycle {
    pub const fn is_retired(&self) -> bool {
        matches!(self, Lifecycle::Retired { .. })
    }
}

impl CatalogRow {
    /// The reference that names this row and nothing else: its first tag
    /// pinned to its hash, or the hash alone when it has no tag.
    pub fn pinned_reference(&self) -> String {
        match self.tags.first() {
            Some(tag) => format!("{tag}@sha256:{}", self.sha256),
            None => format!("sha256:{}", self.sha256),
        }
    }

    /// The id `/v1/models` lists the row under: its first tag (which
    /// follows), or `sha256:<hex>` when it has none. Never holds `@`, so a
    /// client that appends `@<backend>` to an id still parses it.
    pub fn list_id(&self) -> String {
        match self.tags.first() {
            Some(tag) => (*tag).to_string(),
            None => format!("sha256:{}", self.sha256),
        }
    }
}

/// Why a reference was refused. Every message is fixed text, never the
/// reference itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRefError {
    /// Not `tag`, `tag@sha256:<hex>` or `sha256:<hex>`.
    Malformed,
    /// No row has that tag or hash.
    Unknown,
    /// The row is retired.
    Retired,
}

impl ModelRefError {
    /// The HTTP status.
    pub fn status(self) -> u16 {
        match self {
            ModelRefError::Malformed => 400,
            ModelRefError::Unknown => 404,
            ModelRefError::Retired => 410,
        }
    }

    /// The OpenAI-style error type.
    pub fn error_type(self) -> &'static str {
        match self {
            ModelRefError::Malformed => "invalid_model_reference",
            ModelRefError::Unknown => "model_not_found",
            ModelRefError::Retired => "model_retired",
        }
    }

    /// The message: fixed text.
    pub fn message(self) -> &'static str {
        match self {
            ModelRefError::Malformed => {
                "model must be a tag, tag@sha256:<64 lowercase hex digits>, or \
                 sha256:<64 lowercase hex digits>"
            }
            ModelRefError::Unknown => "unknown model",
            ModelRefError::Retired => "this model is retired",
        }
    }
}

impl std::fmt::Display for ModelRefError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

/// Resolve `reference` against `rows`: the row it names and the reference
/// a response echoes, normalised (`tag@sha256:<hex>` for a tag or a pin,
/// `sha256:<hex>` for a hash named alone).
///
/// The rule: a bare tag resolves to the one row listing it now. **In a
/// reference carrying a digest, the digest is authoritative**: the row with
/// that hash, whatever the tag part says and whether that tag names the
/// hash now, named it once, or never did. A pin therefore keeps its weights
/// across a release that moves its tag, while those weights are served.
/// In every case a retired row is refused. Telling a user that a tag has
/// moved is the client's job, from its own compiled-in catalog.
pub fn resolve<'r>(
    rows: &'r [CatalogRow],
    reference: &str,
) -> Result<(&'r CatalogRow, String), ModelRefError> {
    let by_tag = |tag: &str| rows.iter().find(|r| r.tags.contains(&tag));
    let by_hash = |sha256: &str| rows.iter().find(|r| r.sha256 == sha256);
    let parsed = ModelReference::parse(reference).map_err(|_| ModelRefError::Malformed)?;
    let (row, echo) = match parsed {
        ModelReference::Follow { tag } => {
            let row = by_tag(tag).ok_or(ModelRefError::Unknown)?;
            (row, format!("{tag}@sha256:{}", row.sha256))
        }
        ModelReference::Pin { tag, sha256 } => {
            let row = by_hash(sha256).ok_or(ModelRefError::Unknown)?;
            (row, format!("{tag}@{DIGEST_PREFIX}{sha256}"))
        }
        ModelReference::Hash { sha256 } => {
            let row = by_hash(sha256).ok_or(ModelRefError::Unknown)?;
            (row, format!("{DIGEST_PREFIX}{sha256}"))
        }
    };
    if row.lifecycle.is_retired() {
        return Err(ModelRefError::Retired);
    }
    Ok((row, echo))
}

#[cfg(test)]
mod tests;
