//! Recover only from authenticated documents on the release. A filename
//! alone never authorizes skipping an affirmation or a signing step.

use anyhow::{Context, Result, bail};
use eidola_app_core::updater::{human_attestation, trust};
use eidola_attestation::attestant_keys::RELEASE_STATEMENT_CONTEXT;

use super::Args;
use crate::github;

pub(super) fn attestation_names(id: &str) -> [String; 3] {
    [
        format!("attestation-{id}.json"),
        format!("attestation-{id}.bundle.json"),
        format!("attestation-{id}.ml-dsa-87.sig"),
    ]
}

pub(super) fn signature_names(id: &str) -> [String; 2] {
    [
        format!("release-{id}.bundle.json"),
        format!("release-{id}.ml-dsa-87.sig"),
    ]
}

/// Refuse to start over before asking for keys or writing to Rekor.
pub(super) fn require_fresh(assets: &[github::GhAsset], id: &str) -> Result<()> {
    let names = attestation_names(id);
    if signatures_present(assets, id)? || assets.iter().any(|a| names.contains(&a.name)) {
        bail!("There are already files for {id}. Use --resume --dry-run to check them.");
    }
    Ok(())
}

fn signatures_present(assets: &[github::GhAsset], id: &str) -> Result<bool> {
    let present = |name: &str| assets.iter().any(|asset| asset.name == name);
    if present("release.json") {
        bail!("release.json is already published. Refusing to change this release.");
    }
    let [bundle, signature] = signature_names(id);
    match (present(&bundle), present(&signature)) {
        (false, false) => Ok(false),
        (true, true) => Ok(true),
        _ => bail!(
            "incomplete release signature pair for {id}. Check the existing upload before retrying."
        ),
    }
}

pub(super) fn already_signed(
    args: &Args,
    assets: &[github::GhAsset],
    fingerprint: &str,
    statement: &[u8],
) -> Result<bool> {
    let id = &args.attestant_id;
    if !signatures_present(assets, id)? {
        println!("Only the release signatures are missing.");
        return Ok(false);
    }
    let trust = trust::load()?;
    let fetch = |name: &str| github::fetch_asset(&args.repo, &args.tag, name);
    let [bundle, signature] = signature_names(id);
    let attestants = eidola_app_core::trust_root::trusted_attestants();
    let (signer, _) = human_attestation::verify_signed_blob(
        statement,
        &fetch(&bundle)?,
        &fetch(&signature)?,
        RELEASE_STATEMENT_CONTEXT,
        &trust,
        &attestants,
    )
    .context("the existing release signature pair failed verification")?;
    if signer.ecdsa_p384_fingerprint() != fingerprint {
        bail!("the release and attestation signatures belong to different attestants");
    }
    println!("  ✓ Both release signatures already verify. Nothing to sign or upload.");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assets(names: &[&str]) -> Vec<github::GhAsset> {
        names
            .iter()
            .map(|name| github::GhAsset {
                name: name.to_string(),
                url: String::new(),
            })
            .collect()
    }

    #[test]
    fn never_restart_over_existing_files() {
        require_fresh(&assets(&["attestation-bob.json"]), "alice").unwrap();
        for name in attestation_names("alice")
            .into_iter()
            .chain(signature_names("alice"))
        {
            assert!(require_fresh(&assets(&[&name]), "alice").is_err());
        }
        assert!(require_fresh(&assets(&["release.json"]), "alice").is_err());
    }

    #[test]
    fn only_this_attestants_complete_pair_counts() {
        let [bundle, signature] = signature_names("alice");
        assert!(
            !signatures_present(
                &assets(&["release-bob.bundle.json", "release-bob.ml-dsa-87.sig"]),
                "alice"
            )
            .unwrap()
        );
        assert!(signatures_present(&assets(&[&bundle, &signature]), "alice").unwrap());
    }

    #[test]
    fn refuses_partial_uploads_and_published_releases() {
        for name in [
            "release-alice.bundle.json",
            "release-alice.ml-dsa-87.sig",
            "release.json",
        ] {
            assert!(signatures_present(&assets(&[name]), "alice").is_err());
        }
    }
}
