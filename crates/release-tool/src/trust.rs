//! Read a checkout's `releases/trust/trust-constants.json`, for the
//! provenance helpers, which describe the keys a tree pins. Attesting never
//! reads it: `attest` uses the constants compiled into this build.
//!
//! The shared [`TrustConstants`] struct lives in `eidola-attestation` so
//! the verifier (in `eidola-app-core`'s updater) and this tool agree on
//! the on-disk shape byte-for-byte.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

pub use eidola_attestation::TrustConstants;

pub fn load(workspace_root: &Path) -> Result<TrustConstants> {
    let path = workspace_root.join("releases/trust/trust-constants.json");
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let parsed: TrustConstants =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    if parsed.schema_version != 3 {
        anyhow::bail!(
            "trust-constants.json schema_version `{}` not supported by this release-tool (expected `3`)",
            parsed.schema_version
        );
    }
    Ok(parsed)
}
