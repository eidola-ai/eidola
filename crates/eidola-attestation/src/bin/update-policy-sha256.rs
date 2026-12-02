//! Print the update-policy digest of a workspace's trust root.
//!
//! `update-policy-sha256 [WORKSPACE_ROOT]` (default: the current
//! directory) reads `releases/trust/trust-constants.json`,
//! `releases/schema/attestation-templates.json` and
//! `releases/trust/sigstore-trusted-root.json` and prints
//! [`eidola_attestation::update_policy::digest`] over them: the value
//! `scripts/artifact-manifest.sh` records as the manifest's
//! `update_policy_sha256`.
//!
//! This must stay the same computation as `UPDATE_POLICY_SHA256` in
//! `crates/eidola-app-core/build.rs` (same files, the constants through
//! [`eidola_attestation::TrustConstants`], the templates and the Sigstore
//! root as raw bytes), so the manifest names the policy the release's
//! clients are built with.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = args.next().map(PathBuf::from).unwrap_or_else(|| ".".into());
    if args.next().is_some() {
        bail!("usage: update-policy-sha256 [WORKSPACE_ROOT]");
    }

    let read = |rel: &str| -> Result<Vec<u8>> {
        let path = root.join(rel);
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    };
    let constants: eidola_attestation::TrustConstants =
        serde_json::from_slice(&read("releases/trust/trust-constants.json")?)
            .context("parsing releases/trust/trust-constants.json")?;
    let templates = read("releases/schema/attestation-templates.json")?;
    let sigstore = read("releases/trust/sigstore-trusted-root.json")?;

    let digest =
        eidola_attestation::update_policy::digest(&(&constants).into(), &templates, &sigstore)?;
    println!("{digest}");
    Ok(())
}
