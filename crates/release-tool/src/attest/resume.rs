//! Recover only from authenticated documents on the release. A filename
//! alone never authorizes skipping an affirmation or a signing step.

use anyhow::{Context, Result, bail};
use eidola_app_core::updater::{human_attestation, trust};
use eidola_attestation::attestant_keys::RELEASE_STATEMENT_CONTEXT;

use super::Args;
use crate::{github, release::Release};

pub(super) enum State {
    Pending(String),
    Complete,
}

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

pub(super) fn check(
    args: &Args,
    release: &Release,
    index: &eidola_attestation::ReleaseIndex,
    statement: &[u8],
) -> Result<State> {
    let id = &args.attestant_id;
    let assets = github::list_assets(&args.repo, &args.tag)?;
    let complete = signatures_present(&assets, id)?;
    let tmp = tempfile::tempdir()?;
    let fetch = |name: &str| -> Result<Vec<u8>> {
        github::asset_url(&assets, name)
            .with_context(|| format!("cannot resume without {name}"))?;
        let dest = tmp.path().join(name);
        github::download_asset(&args.repo, &args.tag, name, &dest)?;
        Ok(std::fs::read(dest)?)
    };

    let trust = trust::load()?;
    let [json, bundle, signature] = attestation_names(id);
    let document = fetch(&json)?;
    let verified = human_attestation::verify_human_attestation(
        &document,
        &fetch(&bundle)?,
        &fetch(&signature)?,
        index,
        &trust,
    )
    .context("the existing attestation failed client verification")?;
    if verified.attestant_id != *id
        || verified.attestant_name != args.attestant_name
        || verified.jurisdiction != args.jurisdiction
    {
        bail!("the signed attestant identity differs from the requested one");
    }
    let signed: serde_json::Value = serde_json::from_slice(&document)?;
    if verified.artifact_manifest_sha256 != release.manifest_sha256
        || signed["privacy_guarantees_doc_sha256"] != release.fields.privacy_guarantees_sha256
    {
        bail!("the signed attestation does not match the verified manifest and privacy guarantees");
    }
    println!("\n== Resume ==");
    println!(
        "  ✓ Verified the existing attestation by {id} from {} ({} claims, Rekor {}).",
        verified.attested_at,
        verified.claims.len(),
        verified.rekor_log_index,
    );
    if !complete {
        println!("  Only the two release signatures are missing.");
        return Ok(State::Pending(verified.fingerprint_hex));
    }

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
    if signer.ecdsa_p384_fingerprint() != verified.fingerprint_hex {
        bail!("the release and attestation signatures belong to different attestants");
    }
    println!("  ✓ Both release signatures already verify. Nothing to sign or upload.");
    Ok(State::Complete)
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
