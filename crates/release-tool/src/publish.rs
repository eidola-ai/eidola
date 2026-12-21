//! `release-tool publish <tag>` — index an attested release in
//! `release.json` and mark it latest, which is what offers it to clients.
//!
//! Publishing adds no trust of its own. It reads only what is already on
//! the release — CI's signed manifest, every attestant's attestation and
//! release-statement signatures, and the macOS signing outputs — and checks
//! each as an installed client will, with the client's own code and this
//! build's pins (the ones the clients checking this release embed):
//!
//! - CI's signature over the manifest, bound to the tag. The manifest is
//!   not reproduced here; the attestations are the statements that it was.
//! - Every attestation and transition signature, through the updater's
//!   [publication checks](eidola_app_core::updater::verify_for_publication).
//!   Publishing an incomplete attestation never grants installation authority.
//! - The signed macOS app: the unsigned build the manifest measured, plus
//!   the published signature material, must reconstruct the published
//!   signed zip, and the reconstruction must carry the signature the
//!   desktop updater pins.
//!
//! Only then is `release.json` uploaded and the release marked latest. A
//! pre-release is never published; `--rehearse` runs every check but the
//! attestation threshold, and writes what would be published to a
//! directory instead.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use eidola_app_core::trust_root;
use eidola_app_core::updater::install::ExpectedSignature;
use eidola_app_core::updater::{Fetcher, ReleaseGate, ReleasePins};

use crate::apple_verify;
use crate::github::GhAsset;

pub struct Args {
    pub repo: String,
    pub tag: String,
    /// Run every check except the attestation threshold, publish nothing,
    /// and write the draft `release.json` and a summary here.
    pub rehearse_out: Option<PathBuf>,
}

/// The asset names of the macOS signing outputs for `version`.
pub struct AppleAssetNames {
    pub shipped: String,
    pub signature_bundle: String,
    pub unsigned: &'static str,
}

impl AppleAssetNames {
    pub fn for_version(version: &str) -> Self {
        Self {
            shipped: format!("Eidola-{version}-macos-universal.zip"),
            signature_bundle: format!("eidola-gui-{version}-macos-universal.sigbundle.zip"),
            unsigned: "eidola-gui-macos-universal-unsigned.zip",
        }
    }
}

pub fn run(args: Args) -> Result<()> {
    let rehearse = args.rehearse_out.is_some();
    let version = crate::release::tag_version(&args.tag)?;
    let pre_release = !version.pre.is_empty();
    if pre_release && !rehearse {
        bail!(
            "`{}` is a pre-release: it is never published to clients. Use --rehearse to run \
             every check against it.",
            args.tag
        );
    }
    if rehearse {
        println!("REHEARSAL: the attestation threshold is not applied, and nothing is uploaded.");
        println!();
    }

    let release = crate::release::identify(&args.repo, &args.tag, None)?;
    let release_version = version.to_string();
    let assets = crate::github::list_assets(&args.repo, &args.tag)?;

    let downloads = tempfile::tempdir().context("creating a download directory")?;
    let fetch = |name: &str| -> Result<PathBuf> {
        let dest = downloads.path().join(name);
        crate::github::download_asset(&args.repo, &args.tag, name, &dest)?;
        Ok(dest)
    };

    // ── the manifest, as the clients will fetch it ──────────────────────
    let manifest_path = fetch("artifact-manifest.json")?;
    if fs::read(&manifest_path)? != release.manifest_bytes {
        bail!("artifact-manifest.json changed on the release while it was being read");
    }
    fetch("artifact-manifest.json.sigstore")?;

    // ── the signed macOS app ────────────────────────────────────────────
    println!();
    println!("=== Checking the signed macOS app ===");
    let names = AppleAssetNames::for_version(&release_version);
    for name in [names.unsigned, &names.shipped, &names.signature_bundle] {
        crate::github::asset_url(&assets, name).with_context(|| {
            format!(
                "{} is published without its macOS signing outputs",
                args.tag
            )
        })?;
    }
    let apple_assets = apple_verify::AppleAssets {
        unsigned_artifact: fetch(names.unsigned)?,
        signature_bundle: fetch(&names.signature_bundle)?,
        shipped_artifact: fetch(&names.shipped)?,
    };
    let scratch = tempfile::tempdir().context("creating a scratch directory")?;
    let reconstruction = apple_verify::verify_reconstruction(&apple_assets, scratch.path())?;
    apple_verify::print_facts(&reconstruction);
    apple_verify::check_manifest_row(&reconstruction, &release.manifest_bytes)?;
    println!("  ✓ the unsigned build is the one artifact-manifest.json records");
    println!("  ✓ the published signature material reconstructs the published signed zip");
    apple_verify::check_policy(&reconstruction, &ExpectedSignature::embedded())?;
    println!("  ✓ the signature is the one the desktop updater pins");

    // ── the attestants' signatures ──────────────────────────────────────
    let signers = Signers::discover(&assets)?;
    for name in signers.asset_names() {
        fetch(&name)?;
    }
    println!();
    println!(
        "=== Found {} attestation(s) and {} release signature(s) ===",
        signers.attestations.len(),
        signers.release_signatures.len()
    );

    // ── release.json ────────────────────────────────────────────────────
    let notes = crate::github::release_notes(&args.repo, &args.tag, release.fields.is_bootstrap())?;
    let mut contents = eidola_attestation::trust_shapes::ReleaseContents::new(&notes)?;
    for id in &signers.attestations {
        let document = fs::read(downloads.path().join(format!("attestation-{id}.json")))?;
        contents.record(id, &document)?;
    }
    let transition = eidola_attestation::trust_shapes::ReleaseTransition {
        contents: Some(contents),
        artifact_manifest_sha256: release.manifest_sha256.clone(),
        required_policy_sha256: release.fields.required_policy_sha256().to_string(),
        installed_policy_sha256: release.fields.update_policy_sha256.clone(),
    };
    let url = |name: &str| crate::github::asset_url(&assets, name);
    let mut release_json = serde_json::json!({
        "schema_version": eidola_attestation::update_policy::RELEASE_SCHEMA,
        "version": release_version,
        "git_commit": release.git_commit,
        "git_tag": args.tag,
        "released_at": crate::attest::rfc3339_seconds_utc(time::OffsetDateTime::now_utc())?,
        "artifact_manifest": {
            "url": url("artifact-manifest.json")?,
            "sigstore_bundle_url": url("artifact-manifest.json.sigstore")?,
        },
        "human_attestations": signers.attestations.iter().map(|id| -> Result<_> {
            Ok(serde_json::json!({
                "attestant_id": id,
                "url": url(&format!("attestation-{id}.json"))?,
                "bundle_url": url(&format!("attestation-{id}.bundle.json"))?,
                "ml_dsa_87_signature_url": url(&format!("attestation-{id}.ml-dsa-87.sig"))?,
            }))
        }).collect::<Result<Vec<_>>>()?,
        "transition": transition,
        "release_notes": notes,
        "release_signatures": signers.release_signatures.iter().map(|id| -> Result<_> {
            Ok(serde_json::json!({
                "url": url(&format!("release-{id}.bundle.json"))?,
                "ml_dsa_87_signature_url": url(&format!("release-{id}.ml-dsa-87.sig"))?,
            }))
        }).collect::<Result<Vec<_>>>()?,
        "artifacts": artifact_index(&release.manifest_bytes, &assets)?,
        "apple_signature_bundle": {
            "url": url(&names.signature_bundle)?,
            "sha256": reconstruction.signature_bundle_sha256,
        },
        "apple_shipped_artifact": {
            "url": url(&names.shipped)?,
            "sha256": reconstruction.shipped_artifact_sha256,
        },
    });
    if let Some(previous) = &release.fields.previous_release {
        release_json["previous_release"] = serde_json::to_value(previous)?;
    }
    let release_json_bytes = serde_json::to_string_pretty(&release_json)? + "\n";

    // ── checked as the clients checking this release will check it ─────
    let index = gate(release_json_bytes.as_bytes(), &release, pre_release)?;
    let mut pins = ReleasePins::embedded();
    if rehearse {
        pins.min_human_attestations = 0;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting a runtime for the updater's verifier")?;
    let verified = runtime
        .block_on(eidola_app_core::updater::verify_for_publication(
            &Fetcher::fixtures(downloads.path()),
            &index,
            &pins,
        ))
        .map_err(|e| anyhow::anyhow!("{e}"))
        .context("release evidence failed authentication for publication")?;
    let complete = verified
        .attestations
        .iter()
        .filter(|a| a.unaffirmed.is_empty())
        .count();
    if complete < pins.min_human_attestations as usize {
        eprintln!("WARNING — {complete} complete attestations. Publishing will BLOCK self-update.");
    }
    for att in &verified.attestations {
        crate::attest::check_bootstrap_answer(release.fields.is_bootstrap(), att)?;
        for claim in &att.unaffirmed {
            eprintln!(
                "  WARNING — key {} did not affirm {}. {}",
                att.fingerprint_hex,
                claim.claim_id,
                crate::attest::omission_detail(claim.note.as_deref())
            );
        }
    }
    let attested: Vec<String> = verified
        .attestations
        .iter()
        .map(|a| format!("{} (sha256:{})", a.attestant_id, a.fingerprint_hex))
        .collect();
    println!(
        "  ✓ authenticated for publication: {} attestation(s), {} release signature(s); \
         clients require {} distinct attestant(s)",
        attested.len(),
        signers.release_signatures.len(),
        trust_root::MIN_HUMAN_ATTESTATIONS
    );
    for line in &attested {
        println!("      {line}");
    }

    if let Some(out) = &args.rehearse_out {
        fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
        fs::write(out.join("release.json"), &release_json_bytes)
            .with_context(|| format!("writing {}", out.join("release.json").display()))?;
        let summary = summary(
            &release,
            &reconstruction,
            &attested,
            signers.release_signatures.len(),
        );
        fs::write(out.join("summary.txt"), summary)
            .with_context(|| format!("writing {}", out.join("summary.txt").display()))?;
        println!();
        println!(
            "Rehearsal of {} complete: nothing was uploaded. The draft release.json and a \
             summary are in {}.",
            args.tag,
            out.display()
        );
        return Ok(());
    }

    // A pre-release never reaches here (refused above unless rehearsing),
    // and GitHub's own flag is consulted too before anything is marked.
    if pre_release || crate::github::is_prerelease(&args.repo, &args.tag)? {
        bail!("`{}` is a pre-release and is never marked latest", args.tag);
    }
    println!();
    println!(
        "=== Publishing release.json and marking {} latest ===",
        args.tag
    );
    let release_json_path = downloads.path().join("release.json");
    fs::write(&release_json_path, &release_json_bytes)?;
    crate::github::upload(&args.repo, &args.tag, &[&release_json_path])?;
    crate::github::mark_latest(&args.repo, &args.tag)?;
    println!();
    println!("Release {} published as latest.", args.tag);
    Ok(())
}

/// Hold the draft to what a client's gate holds it to: the installed
/// clients are those of the previous release. The first release of a chain
/// has none, and the gate refuses every pre-release, so a rehearsal of one
/// is held to the schema's shape alone.
fn gate(
    bytes: &[u8],
    release: &crate::release::Release,
    pre_release: bool,
) -> Result<eidola_attestation::ReleaseIndex> {
    match release
        .fields
        .previous_release
        .as_ref()
        .filter(|_| !pre_release)
    {
        Some(previous) => match eidola_app_core::updater::gate_release(bytes, &previous.version) {
            Ok(ReleaseGate::Newer(index)) => Ok(*index),
            Ok(ReleaseGate::NotNewer { version }) => bail!(
                "release.json names {version}, which is not newer than v{}",
                previous.version
            ),
            Err(e) => bail!("release.json does not pass the clients' gate: {}", e.reason),
        },
        None => {
            let index: eidola_attestation::ReleaseIndex =
                serde_json::from_slice(bytes).context("release.json does not parse")?;
            eidola_app_core::updater::check_schema_shape(&index)
                .map_err(|e| anyhow::anyhow!("release.json does not hold its shape: {e}"))?;
            Ok(index)
        }
    }
}

/// The attestants whose signatures are published on the release, read from
/// the asset names `release-tool attest` uploads. Each attestation and each
/// release signature must arrive with both of its signatures.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Signers {
    pub(crate) attestations: Vec<String>,
    pub(crate) release_signatures: Vec<String>,
}

impl Signers {
    pub(crate) fn discover(assets: &[GhAsset]) -> Result<Self> {
        let names: std::collections::BTreeSet<&str> =
            assets.iter().map(|a| a.name.as_str()).collect();
        // Attestant ids hold no `.`, so `attestation-<id>.bundle.json` is
        // never read as an id `<id>.bundle`.
        let ids = |prefix: &str, suffixes: &[&str]| -> Vec<String> {
            let mut ids = std::collections::BTreeSet::new();
            for name in &names {
                for suffix in suffixes {
                    if let Some(id) = name
                        .strip_prefix(prefix)
                        .and_then(|rest| rest.strip_suffix(suffix))
                        .filter(|id| crate::attest::validate_attestant_id(id).is_ok())
                    {
                        ids.insert(id.to_owned());
                    }
                }
            }
            ids.into_iter().collect()
        };
        let signers = Self {
            attestations: ids("attestation-", &[".json", ".bundle.json", ".ml-dsa-87.sig"]),
            release_signatures: ids("release-", &[".bundle.json", ".ml-dsa-87.sig"]),
        };
        for name in signers.asset_names() {
            if !names.contains(name.as_str()) {
                bail!("the release publishes part of a signature set but not `{name}`");
            }
        }
        Ok(signers)
    }

    fn asset_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for id in &self.attestations {
            names.push(format!("attestation-{id}.json"));
            names.push(format!("attestation-{id}.bundle.json"));
            names.push(format!("attestation-{id}.ml-dsa-87.sig"));
        }
        for id in &self.release_signatures {
            names.push(format!("release-{id}.bundle.json"));
            names.push(format!("release-{id}.ml-dsa-87.sig"));
        }
        names
    }
}

fn summary(
    release: &crate::release::Release,
    reconstruction: &apple_verify::AppleReconstruction,
    attested: &[String],
    release_signatures: usize,
) -> String {
    let facts = &reconstruction.facts;
    let mut out = String::new();
    let mut line = |key: &str, value: &str| out.push_str(&format!("{key}: {value}\n"));
    line("tag", &release.tag);
    line("git commit", &release.git_commit);
    line(
        "previous release",
        &release.fields.previous_release.as_ref().map_or_else(
            || "none".into(),
            |p| format!("v{} ({})", p.version, p.git_commit),
        ),
    );
    line("artifact manifest sha256", &release.manifest_sha256);
    line(
        "verified attestations",
        &if attested.is_empty() {
            "none".to_string()
        } else {
            attested.join(", ")
        },
    );
    line(
        "verified release signatures",
        &release_signatures.to_string(),
    );
    line(
        "attestants clients require",
        &trust_root::MIN_HUMAN_ATTESTATIONS.to_string(),
    );
    line("macOS bundle", &reconstruction.bundle_name);
    line("macOS signing identifier", &facts.identifier);
    line(
        "macOS Team ID",
        facts.team_id.as_deref().unwrap_or("none (ad-hoc)"),
    );
    line(
        "macOS designated requirement",
        facts.designated_requirement.as_deref().unwrap_or("none"),
    );
    line(
        "macOS unsigned sha256",
        &reconstruction.unsigned_artifact_sha256,
    );
    line(
        "macOS signature bundle sha256",
        &reconstruction.signature_bundle_sha256,
    );
    line(
        "macOS signed zip sha256",
        &reconstruction.shipped_artifact_sha256,
    );
    out
}

/// Match published assets to manifest rows; unavailable installables remain
/// unindexed. OCI images are fetched by digest, never through this index.
fn artifact_index(
    manifest: &[u8],
    assets: &[GhAsset],
) -> Result<BTreeMap<String, serde_json::Value>> {
    let manifest: serde_json::Value = serde_json::from_slice(manifest)?;
    let rows = manifest["artifacts"]
        .as_object()
        .context("manifest artifacts")?;
    let mut index = BTreeMap::new();
    for (key, row) in rows {
        let name = match row["type"].as_str() {
            Some("nix") => format!("{key}.tar.gz"),
            Some("bundle") => format!("{key}.tar"),
            Some("file") if key == apple_verify::MACOS_UNSIGNED_ZIP_KEY => {
                AppleAssetNames::for_version("").unsigned.to_owned()
            }
            Some("file") if key.contains("-deb-") => format!("{key}.deb"),
            Some("file") if key.starts_with("eidola-cli-linux-static-") => key.clone(),
            Some("oci") => continue,
            Some("file") if key == "eidola-mobile-android-apk" => continue,
            _ => bail!("artifact {key} has no release publication rule"),
        };
        index.insert(
            key.clone(),
            serde_json::json!({ "url": crate::github::asset_url(assets, &name)? }),
        );
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assets(names: &[&str]) -> Vec<GhAsset> {
        names
            .iter()
            .map(|name| GhAsset {
                name: (*name).into(),
                url: format!("https://example.invalid/{name}"),
            })
            .collect()
    }

    #[test]
    fn signers_are_read_from_complete_signature_sets() {
        let found = Signers::discover(&assets(&[
            "artifact-manifest.json",
            "release.json",
            "attestation-ada.json",
            "attestation-ada.bundle.json",
            "attestation-ada.ml-dsa-87.sig",
            "release-ada.bundle.json",
            "release-ada.ml-dsa-87.sig",
            "attestation-grace.json",
            "attestation-grace.bundle.json",
            "attestation-grace.ml-dsa-87.sig",
        ]))
        .unwrap();
        assert_eq!(found.attestations, ["ada", "grace"]);
        assert_eq!(found.release_signatures, ["ada"]);
        assert_eq!(
            Signers::discover(&assets(&["release.json"])).unwrap(),
            Signers::default()
        );
    }

    #[test]
    fn a_partial_signature_set_is_refused() {
        for missing in [
            "attestation-ada.json",
            "attestation-ada.bundle.json",
            "attestation-ada.ml-dsa-87.sig",
            "release-ada.bundle.json",
            "release-ada.ml-dsa-87.sig",
        ] {
            let all = [
                "attestation-ada.json",
                "attestation-ada.bundle.json",
                "attestation-ada.ml-dsa-87.sig",
                "release-ada.bundle.json",
                "release-ada.ml-dsa-87.sig",
            ];
            let present: Vec<&str> = all.into_iter().filter(|n| *n != missing).collect();
            let error = Signers::discover(&assets(&present)).unwrap_err();
            assert!(format!("{error}").contains(missing), "{missing}: {error}");
        }
    }

    #[test]
    fn the_apple_asset_names_carry_the_version() {
        let names = AppleAssetNames::for_version("1.2.3");
        assert_eq!(names.shipped, "Eidola-1.2.3-macos-universal.zip");
        assert_eq!(
            names.signature_bundle,
            "eidola-gui-1.2.3-macos-universal.sigbundle.zip"
        );
        assert_eq!(names.unsigned, "eidola-gui-macos-universal-unsigned.zip");
    }

    #[test]
    fn artifact_index_uses_published_names_and_requires_every_download() {
        let manifest = serde_json::to_vec(&serde_json::json!({"artifacts": {
            "app": {"type":"nix"}, "mobile": {"type":"bundle"},
            "eidola-cli-linux-static-amd64": {"type":"file"},
            "eidola-gui-linux-deb-amd64": {"type":"file"},
            "server": {"type":"oci"}, "eidola-gui-macos-universal-zip": {"type":"file"},
            "eidola-mobile-android-apk": {"type":"file"},
        }}))
        .unwrap();
        let assets: Vec<GhAsset> = [
            "app.tar.gz",
            "mobile.tar",
            "eidola-cli-linux-static-amd64",
            "eidola-gui-linux-deb-amd64.deb",
            "eidola-gui-macos-universal-unsigned.zip",
        ]
        .into_iter()
        .map(|name| GhAsset {
            name: name.into(),
            url: format!("https://example.invalid/{name}"),
        })
        .collect();
        let index = artifact_index(&manifest, &assets).unwrap();
        assert_eq!(index.len(), 5);
        assert_eq!(index["app"]["url"], "https://example.invalid/app.tar.gz");
        assert_eq!(
            index["eidola-gui-macos-universal-zip"]["url"],
            "https://example.invalid/eidola-gui-macos-universal-unsigned.zip"
        );
        assert!(!index.contains_key("eidola-mobile-android-apk"));
        assert!(artifact_index(&manifest, &assets[..3]).is_err());
        assert!(artifact_index(&manifest, &assets[..4]).is_err());
        assert!(artifact_index(br#"{"artifacts":{"new":{"type":"unknown"}}}"#, &assets).is_err());
    }
}
