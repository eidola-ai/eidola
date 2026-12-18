//! Fetch and check a release's published `artifact-manifest.json`.
//!
//! `attest` signs the sha256 of what this returns, and clients reject the
//! release unless the asset they fetch hashes to that value, so the bytes
//! signed are always these bytes, re-fetched and re-checked by every
//! subcommand that relies on them. `verify` and `attest` also require them
//! to be the manifest the operator reproduced; `publish` relies on the
//! attestants having done so, and checks only CI's signature.

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Download `tag`'s `artifact-manifest.json` and its Sigstore bundle,
/// verify CI's signature as the clients this tool speaks for verify it,
/// and, given `reproduced`, the manifest the attestant regenerated from the
/// tagged source, require byte equality with it. Returns the published
/// bytes.
///
/// Byte equality is the bar, not JSON equivalence: the signed hash is of
/// exact bytes. The JSON comparison only says which kind of divergence a
/// mismatch is.
pub fn fetch_verified_manifest(
    repo: &str,
    tag: &str,
    git_commit: &str,
    reproduced: Option<&Path>,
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

    let Some(reproduced) = reproduced else {
        return Ok(manifest_bytes);
    };
    let reproduced_bytes = std::fs::read(reproduced)
        .with_context(|| format!("reading the reproduced manifest {}", reproduced.display()))?;
    if reproduced_bytes != manifest_bytes {
        let same_json = serde_json::from_slice::<serde_json::Value>(&reproduced_bytes).ok()
            == serde_json::from_slice::<serde_json::Value>(&manifest_bytes).ok();
        let kind = if same_json {
            "they parse to identical JSON, so the difference is formatting only, which \
             still changes the sha256 that is signed and that clients check"
        } else {
            "they differ in content: either the manifest was not regenerated before the \
             tag was pushed, or the build does not reproduce on this hardware"
        };
        bail!(
            "the published artifact-manifest.json differs byte for byte from {}: {kind}",
            reproduced.display()
        );
    }
    println!("  ✓ Reproduced manifest matches byte for byte");
    Ok(manifest_bytes)
}
