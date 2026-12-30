//! Fetch and check a release's published `artifact-manifest.json`.
//!
//! `attest` signs the sha256 of what this returns, and clients reject the
//! release unless the asset they fetch hashes to that value, so the bytes
//! signed are always these bytes, re-fetched and re-checked by every
//! subcommand that relies on them. `verify` and `attest` also require them
//! to be the manifest committed at the tag. That says nothing about whether
//! anyone rebuilt it: `attest` asks the attestant for the hash their own
//! build produced, and `publish` relies on the attestations.

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Download `tag`'s `artifact-manifest.json` and its Sigstore bundle,
/// verify CI's signature as the clients this tool speaks for verify it,
/// and, given `committed`, the manifest in a checkout of the tag, require
/// byte equality with it. Returns the published bytes.
///
/// Byte equality is the bar, not JSON equivalence: the signed hash is of
/// exact bytes. The JSON comparison only says which kind of divergence a
/// mismatch is.
pub fn fetch_verified_manifest(
    repo: &str,
    tag: &str,
    git_commit: &str,
    committed: Option<&Path>,
) -> Result<Vec<u8>> {
    println!("== Verifying {tag} artifact-manifest.json ==");
    let manifest_bytes = crate::github::fetch_asset(repo, tag, "artifact-manifest.json")?;
    let bundle_bytes = crate::github::fetch_asset(repo, tag, "artifact-manifest.json.sigstore")?;

    let trust = eidola_app_core::updater::trust::load()
        .map_err(|e| anyhow::anyhow!("loading sigstore trust root: {e}"))?;
    let verified = eidola_app_core::updater::ci_sigstore::verify_ci_signature(
        &manifest_bytes,
        &bundle_bytes,
        &trust,
        git_commit,
    )
    .map_err(|e| anyhow::anyhow!("verifying CI signature: {e}"))?;
    // Clients also require the identity to name this release's own tag,
    // so an authentic manifest of another release cannot stand in for it.
    if !verified.ci_identity.ends_with(&format!("@refs/tags/{tag}")) {
        bail!(
            "the CI signature is from `{}`, which is not bound to `{tag}`",
            verified.ci_identity
        );
    }
    println!("  ✓ CI signature verified");
    println!("      identity: {}", verified.ci_identity);
    println!("      issuer:   {}", verified.ci_issuer);
    println!("      commit:   {}", verified.source_repository_digest);
    println!("      signer:   {}", verified.runner_environment);
    println!(
        "      Rekor:    https://search.sigstore.dev/?logIndex={}",
        verified.rekor_log_index
    );

    let Some(committed) = committed else {
        return Ok(manifest_bytes);
    };
    let committed_bytes = std::fs::read(committed)
        .with_context(|| format!("reading the committed manifest {}", committed.display()))?;
    if committed_bytes != manifest_bytes {
        let same_json = serde_json::from_slice::<serde_json::Value>(&committed_bytes).ok()
            == serde_json::from_slice::<serde_json::Value>(&manifest_bytes).ok();
        let kind = if same_json {
            "they parse to identical JSON, so the difference is formatting only, which \
             still changes the sha256 that is signed and that clients check"
        } else {
            "they differ in content: the release does not carry the manifest committed at \
             its tag, or this checkout is not the tag's"
        };
        bail!(
            "the published artifact-manifest.json differs byte for byte from {}: {kind}",
            committed.display()
        );
    }
    println!("  ✓ Published manifest matches the tagged commit");
    Ok(manifest_bytes)
}
