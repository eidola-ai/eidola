//! `release-tool attest <tag>` — interactively render every claim, prompt
//! the engineer to type `yes` to affirm each, sign with their attestant
//! key via `cosign sign-blob` (the key can be a local PEM, a PKCS#11
//! URI for a YubiKey / SmartCard, or any cosign-supported KMS URI), and
//! upload the resulting Sigstore Bundle v0.3 + attestation JSON +
//! release.json index to the GitHub release.
//!
//! Before any signing or upload, the underlying key's algorithm is
//! cross-checked against the updater's allowlist (ECDSA-P256,
//! ECDSA-P384, or Ed25519) via
//! [`eidola_app_core::updater::human_attestation::classify_attestant_spki_algorithm`].
//! RSA / ECDSA-P521 / other algorithms are rejected up front — cosign
//! would happily sign with them, but every client would reject the
//! resulting attestation, leaving a `latest`-marked release no one
//! can install.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::apple_verify;
use crate::trust;

pub struct Args {
    pub workspace_root: PathBuf,
    pub repo: String,
    pub tag: String,
    /// Cosign `--key` value: a local PEM path, a PKCS#11 URI
    /// (`pkcs11:slot-id=...;object=...`), or any KMS URI cosign
    /// supports. Passed through to cosign verbatim.
    pub cosign_key: String,
    pub attestant_id: String,
    pub attestant_name: String,
    pub jurisdiction: String,
    /// Escape hatch: sign from this templates file instead of the ones
    /// committed at the previous release tag. Only for deliberate
    /// chain-breaking releases — attestations rendered from anything
    /// other than the previous release's templates will be rejected by
    /// every installed client.
    pub templates_override: Option<PathBuf>,
    /// The macOS signing outputs, when this release has them. All three or
    /// none: the claim is about a relationship between them, and two of
    /// three is not a weaker claim, it is no claim.
    pub apple: Option<AppleInputs>,
    /// Stop short of every act with an effect outside this machine:
    /// affirming, signing, uploading and marking the release latest. What
    /// would have been published is written under
    /// `target/attest-dry-run/<tag>/` instead.
    pub dry_run: bool,
}

/// Local paths to the three objects the Apple layer publishes. The signed
/// container and the detached material come off the signing job as
/// workflow artifacts (`gh run download`); the unsigned build is a pure
/// function of source, so it can equally come from `nix build`.
pub struct AppleInputs {
    pub unsigned_artifact: PathBuf,
    pub signature_bundle: PathBuf,
    pub shipped_artifact: PathBuf,
}

/// The claim whose text this tool must be able to check before it offers
/// it. Its arrival in the *binding* templates — the previous release's
/// copy — is also what turns on emission of the attestation schema that
/// carries its fields.
const APPLE_CLAIM_ID: &str = "apple_signature_reconstructs";

/// The attestation schema that records the Apple block. Clients accept it
/// one release before this tool emits it; see `releases/README.md`.
const APPLE_FIELDS_SCHEMA_VERSION: u32 = 2;

pub fn run(args: Args) -> Result<()> {
    require_tool("gh")?;
    require_tool("cosign")?;
    require_tool("git")?;

    // Before reading anything — the trust root below is a workspace read —
    // assert the release-checkout invariant: remote tag == local tag ==
    // HEAD, tree clean. Signing must not proceed from a checkout that
    // isn't byte-for-byte the commit the pushed tag names.
    crate::preflight::assert_release_checkout(&args.workspace_root, &args.repo, &args.tag)?;

    let trust = trust::load(&args.workspace_root)?;

    validate_attestant_id(&args.attestant_id)?;
    if args.attestant_name.trim().is_empty() {
        bail!("--attestant-name must not be empty");
    }
    if args.jurisdiction.trim().is_empty() {
        bail!("--jurisdiction must not be empty");
    }
    if args.cosign_key.trim().is_empty() {
        bail!("--cosign-key must not be empty (path to PEM, pkcs11: URI, or KMS URI)");
    }
    // Software-keyed cosign keys are passphrase-encrypted. PKCS#11 and
    // KMS-backed keys don't use COSIGN_PASSWORD — the device prompts
    // for its own PIN. We can't easily distinguish here, so we warn
    // only when the path looks like a local file and the env var is
    // unset.
    if is_local_key_path(&args.cosign_key) && std::env::var("COSIGN_PASSWORD").is_err() {
        bail!(
            "--cosign-key looks like a local file but COSIGN_PASSWORD is not set. \
             Local cosign keys are passphrase-encrypted; export COSIGN_PASSWORD \
             (or empty string for a passphrase-less key) and retry."
        );
    }
    // For a PKCS#11 key, cosign needs the PIN in COSIGN_PKCS11_PIN — its
    // own interactive prompt is unreachable against a YubiKey (it dies in
    // GetTokenInfo before prompting; see
    // docs/contributing/release-attestant-yubikey.md). If the operator
    // hasn't exported it, prompt once here (no echo) and set it so the
    // child cosign processes — `cosign public-key` below and
    // `cosign sign-blob` later — inherit it.
    if args.cosign_key.starts_with("pkcs11:") && std::env::var_os("COSIGN_PKCS11_PIN").is_none() {
        let pin = rpassword::prompt_password(
            "Enter PIN for PKCS#11 attestant key (COSIGN_PKCS11_PIN, will not echo): ",
        )
        .context("reading the PKCS#11 PIN")?;
        if pin.is_empty() {
            bail!(
                "no PIN entered. Export COSIGN_PKCS11_PIN or enter it at the prompt, then retry."
            );
        }
        // SAFETY: single-threaded at this point; set before any cosign
        // child process is spawned, so there is no concurrent env access.
        unsafe { std::env::set_var("COSIGN_PKCS11_PIN", pin) };
    }

    let release_version = args
        .tag
        .strip_prefix('v')
        .ok_or_else(|| anyhow::anyhow!("tag `{}` must start with `v`", args.tag))?
        .to_string();
    // A pre-release is built and CI-signed like any tag, but no client ever
    // installs one (`previous.rs`), so nothing about it is ever attested.
    let pre_release = !semver::Version::parse(&release_version)
        .with_context(|| format!("tag `{}` is not a release version", args.tag))?
        .pre
        .is_empty();
    if pre_release && !args.dry_run {
        bail!(
            "`{}` is a pre-release: it is never attested or offered to clients. \
             Use --dry-run to rehearse attesting it.",
            args.tag
        );
    }
    if args.dry_run {
        println!();
        println!("DRY RUN: nothing will be affirmed, signed, uploaded or marked latest.");
    }
    let git_commit = git_rev_parse(&args.workspace_root, &args.tag)?;
    let prev_tag = crate::previous::previous_release_tag(&args.workspace_root, &args.tag)?
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no release precedes `{}` — `previous_release` in attestation cannot be \
                 populated. (If this is the first release ever, manually edit the \
                 attestation skeleton or change the templates.)",
                args.tag
            )
        })?;
    let previous_release_git_commit = git_rev_parse(&args.workspace_root, &prev_tag)?;

    // Render from the templates the verifying clients actually pin: the
    // ones embedded in the *previous* release. Installed clients
    // re-render every claim from their own embedded copy and reject any
    // mismatch, so signing from the working tree's templates would break
    // the update chain whenever the templates change. In the steady
    // state the two are identical; across a template change this makes
    // the transition release verifiable automatically (the new templates
    // take effect for the release after it).
    let templates = match &args.templates_override {
        Some(path) => {
            println!();
            println!(
                "WARNING: signing from --templates {} instead of the previous \
                 release's committed templates. Installed clients verify against \
                 the templates embedded at {prev_tag}; a mismatch means they \
                 will reject this release.",
                path.display()
            );
            eidola_attestation::load_from_path(path)?
        }
        None => templates_at_tag(&args.workspace_root, &prev_tag)?,
    };

    // Print the resolved SHAs in the same format as `release-verify`'s
    // diff header, before any prompts. The `diff_reviewed` claim later
    // echoes these same SHAs inside the signed bytes; surfacing them up
    // front gives the engineer an early visual cross-check against the
    // verify scrollback so they can spot drift before affirming anything.
    println!();
    println!("== commits being attested ==");
    println!("  previous: {prev_tag}  →  {previous_release_git_commit}");
    println!("  this:     {tag}  →  {git_commit}", tag = args.tag);
    println!();
    println!(
        "Confirm these SHAs match what `release-verify` showed. They will be\n\
         recorded verbatim in the signed attestation."
    );

    // The hash the attestant signs must be the hash of the bytes clients
    // will fetch. Re-fetch, re-verify, and re-compare the release asset
    // here rather than assuming `release-verify` ran and that the
    // workspace manifest hasn't moved since: this is the same function
    // the verify subcommand goes through, so a manifest that drifted
    // after verification (or an attest run that skipped verify) stops
    // here instead of publishing an attestation every client rejects.
    let manifest_bytes =
        crate::manifest::fetch_verified_manifest(&args.workspace_root, &args.repo, &args.tag)?;
    let artifact_manifest_sha256 = sha256_hex(&manifest_bytes);

    // The claim names the doc "at the time of this release", so the hash
    // comes from the bytes committed at the tag, never the working tree: a
    // dirty or stale checkout would otherwise sign a hash of a file the
    // tag does not contain — and unlike the artifact manifest, nothing
    // downstream cross-checks this hash (the doc is not a release asset),
    // so the divergence would never be caught.
    let privacy_guarantees_doc_sha256 = match crate::previous::git_show(
        &args.workspace_root,
        &args.tag,
        "docs/privacy-guarantees.md",
    ) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(_) => bail!(
            "`docs/privacy-guarantees.md` not committed at `{}`. \
             The `privacy_guarantees_not_weakened` claim references its sha256; \
             the document must exist in the tagged source.",
            args.tag
        ),
    };

    let transition =
        crate::chain::transition(&args.workspace_root, &prev_tag, &artifact_manifest_sha256)?;

    // The engineer may not affirm what nothing checked. `manifest_reproduced`
    // is backed by the byte-equality above; this is the same posture for the
    // one other claim with a mechanical meaning — apply the published
    // signature material to the recorded unsigned build and require the
    // result to be the shipped artifact, entry for entry.
    let apple_scratch =
        tempfile::tempdir().context("creating a scratch dir for the Apple check")?;
    let manifest_unsigned_row = apple_verify::manifest_recorded_sha256(
        &manifest_bytes,
        apple_verify::MACOS_UNSIGNED_ZIP_KEY,
    )?;
    let apple = match &args.apple {
        Some(inputs) => {
            println!();
            println!("=== Reconstructing the signed macOS artifact ===");
            let assets = apple_verify::AppleAssets {
                unsigned_artifact: inputs.unsigned_artifact.clone(),
                signature_bundle: inputs.signature_bundle.clone(),
                shipped_artifact: inputs.shipped_artifact.clone(),
            };
            let result = apple_verify::verify_reconstruction(&assets, apple_scratch.path())?;
            println!("  ✓ {} reconstructs exactly", result.bundle_name);
            println!("      signing identifier: {}", result.signing_identifier);
            println!(
                "      Team ID:            {}",
                result.team_id.as_deref().unwrap_or("none (ad-hoc)")
            );
            println!("      hardened runtime:   {}", result.hardened_runtime);
            println!(
                "      shipped sha256:     {}",
                result.shipped_artifact_sha256
            );
            println!(
                "      signature sha256:   {}",
                result.signature_bundle_sha256
            );
            Some(result)
        }
        None => None,
    };

    // The templates that bind are the previous release's, so a claim
    // committed here takes effect one release later — and the fields it
    // substitutes may only appear in an attestation whose schema records
    // them, which every installed client accepts by then. Both halves
    // therefore key off the same question, and neither can move alone.
    let binding = apple_verify::apple_binding(
        templates.claims.contains_key(APPLE_CLAIM_ID),
        apple.as_ref(),
        manifest_unsigned_row.as_deref(),
    )
    .with_context(|| {
        format!(
            "deciding what {} may record about its macOS signing outputs",
            args.tag
        )
    })?;
    let attested_apple = match binding {
        apple_verify::AppleBinding::Attested => {
            println!("  ✓ the unsigned build is the one artifact-manifest.json records");
            apple.clone()
        }
        apple_verify::AppleBinding::PublishedOnly => {
            println!();
            println!(
                "Note: the templates at {prev_tag} do not declare `{APPLE_CLAIM_ID}`, so this \
                 attestation records no Apple fields — they take effect with the next release, \
                 whose binding templates are this one's. The reconstruction above was still \
                 checked, and the assets are still published; nothing is claimed about them \
                 yet."
            );
            if manifest_unsigned_row.is_none() {
                println!(
                    "      artifact-manifest.json records no `{}` row either (it arrives with \
                     manifest schema 3), so the unsigned build is not yet bound to a measured \
                     one.",
                    apple_verify::MACOS_UNSIGNED_ZIP_KEY
                );
            }
            None
        }
        apple_verify::AppleBinding::Absent => None,
    };

    let spki_der = fetch_cosign_pubkey_spki_der(&args.cosign_key)?;
    let key_fingerprint_sha256 = sha256_hex(&spki_der);

    // Pre-flight: reject keys the updater can't verify (RSA, ECDSA-P521, …)
    // before we sign and publish. Without this, cosign would happily sign
    // with, say, a YubiKey RSA-2048 slot or an awskms RSA key — the upload
    // and `--latest` would succeed, but every client's
    // `verify_blob_signature_with_spki` rejects anything outside
    // ECDSA-P256 / ECDSA-P384 / Ed25519, leaving us with a "latest"
    // release no one can install. Same allowlist, same OID dispatch as the
    // updater (single source of truth in `eidola_app_core`).
    let attestant_algorithm =
        eidola_app_core::updater::human_attestation::classify_attestant_spki_algorithm(&spki_der)
            .with_context(|| {
            format!(
                "the public key for `--cosign-key {}` is not a supported attestant key type. \
             The eidola updater only accepts ECDSA-P256, ECDSA-P384, or Ed25519; \
             refusing to sign and publish a release the updater would reject. \
             Re-issue the cosign / KMS / PKCS#11 key with one of those algorithms and retry.",
                args.cosign_key
            )
        })?;
    println!();
    println!(
        "  attestant key algorithm: {} (sha256 SPKI fingerprint: {key_fingerprint_sha256})",
        attestant_algorithm.name()
    );

    // The key must be one the clients updating to this release hold: the
    // previous release's pinned keys, not this tree's. A key this tree adds
    // is trusted only from the next release on. After a `v0.0.x` release no
    // client is installed, so this tree's keys are the ones that count.
    let installed_keys = if crate::previous::predates_public_releases(&prev_tag) {
        trust.trusted_attestant_fingerprints.clone()
    } else {
        crate::previous::policy_at(&args.workspace_root, &prev_tag)?.trusted_attestant_fingerprints
    };
    if !installed_keys
        .iter()
        .any(|fp| fp.eq_ignore_ascii_case(&key_fingerprint_sha256))
    {
        bail!(
            "signing key fingerprint `{key_fingerprint_sha256}` is not among the attestant keys \
             clients updating from {prev_tag} hold, so they would reject this attestation. Sign \
             with a key pinned in releases/trust/trust-constants.json at {prev_tag}; a key this \
             release pins is accepted from the next release on."
        );
    }

    let attested_at = rfc3339_seconds_utc(time::OffsetDateTime::now_utc())?;

    // Build the bare attestation skeleton. We splice in attestant_statement
    // + claims after the engineer affirms them.
    let mut attestation = serde_json::json!({
        "schema_version": if attested_apple.is_some() { APPLE_FIELDS_SCHEMA_VERSION } else { 1 },
        "release_version": release_version,
        "git_commit": git_commit,
        "previous_release_git_commit": previous_release_git_commit,
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "privacy_guarantees_doc_sha256": privacy_guarantees_doc_sha256,
        "attestant": {
            "id": args.attestant_id,
            "name": args.attestant_name,
            "key_fingerprint_sha256": key_fingerprint_sha256,
            "jurisdiction": args.jurisdiction,
        },
        "attested_at": attested_at,
    });

    // The verifier holds an attestation to the shape its own schema
    // declares, in both directions, so these keys are all present or all
    // absent — `apple_team_id` explicitly `null` where a signature names
    // no team, which is a fact rather than an omission.
    if let Some(apple) = &attested_apple {
        let object = attestation.as_object_mut().expect("skeleton is an object");
        object.insert(
            "apple_shipped_artifact_sha256".into(),
            apple.shipped_artifact_sha256.clone().into(),
        );
        object.insert(
            "apple_signature_bundle_sha256".into(),
            apple.signature_bundle_sha256.clone().into(),
        );
        object.insert(
            "apple_team_id".into(),
            match &apple.team_id {
                Some(team) => team.clone().into(),
                None => serde_json::Value::Null,
            },
        );
        object.insert(
            "apple_signing_identifier".into(),
            apple.signing_identifier.clone().into(),
        );
    }

    let attestation_clone = attestation.clone();
    let mut roots: BTreeMap<&str, &serde_json::Value> = BTreeMap::new();
    roots.insert("attestation", &attestation_clone);

    let (preamble, _) = eidola_attestation::render(
        &templates.attestant_statement_template.template,
        &templates.attestant_statement_template.sources,
        &roots,
    )
    .context("rendering attestant_statement_template")?;

    println!();
    println!("=== Attestant statement ===");
    print_quoted(&preamble);
    println!();
    affirm(
        args.dry_run,
        "Type 'yes' to affirm the above preamble under penalty of perjury",
    )?;

    let mut claims_json = serde_json::Map::new();
    for (claim_id, claim) in &templates.claims {
        let (rendered, fields) =
            eidola_attestation::render(&claim.template, &claim.sources, &roots)
                .with_context(|| format!("rendering claim `{claim_id}`"))?;

        println!();
        println!("=== Claim: {claim_id} ===");
        print_quoted(&rendered);
        println!();
        affirm(args.dry_run, &format!("Type 'yes' to affirm `{claim_id}`"))?;

        let mut claim_obj = serde_json::Map::new();
        claim_obj.insert("statement".to_string(), serde_json::Value::String(rendered));
        if !fields.is_empty() {
            let fields_value: serde_json::Map<String, serde_json::Value> = fields
                .into_iter()
                .map(|(k, v)| (k, serde_json::Value::String(v)))
                .collect();
            claim_obj.insert(
                "fields".to_string(),
                serde_json::Value::Object(fields_value),
            );
        }
        claims_json.insert(claim_id.clone(), serde_json::Value::Object(claim_obj));
    }

    if claims_json.is_empty() {
        bail!("templates file contains no claims — refusing to sign an empty attestation");
    }

    attestation.as_object_mut().unwrap().insert(
        "attestant_statement".to_string(),
        serde_json::Value::String(preamble),
    );
    attestation
        .as_object_mut()
        .unwrap()
        .insert("claims".to_string(), serde_json::Value::Object(claims_json));

    let attestation_filename = format!("attestation-{}.json", args.attestant_id);
    let bundle_filename = format!("attestation-{}.bundle.json", args.attestant_id);

    let tmp = tempfile::tempdir().context("creating tempdir")?;
    let attestation_path = tmp.path().join(&attestation_filename);
    let bundle_path = tmp.path().join(&bundle_filename);

    // Pretty-printed canonical form with a trailing newline. The signature
    // is over these exact bytes; the verifier downloads these bytes and
    // re-hashes them, so any drift breaks verification.
    let serialized = serde_json::to_string_pretty(&attestation)? + "\n";
    fs::write(&attestation_path, serialized.as_bytes())
        .with_context(|| format!("writing {}", attestation_path.display()))?;

    if !args.dry_run {
        println!();
        println!("=== Signing with cosign + uploading to Rekor ===");
        cosign_sign_blob(&args.cosign_key, &attestation_path, &bundle_path)?;
        let log_index = read_rekor_log_index(&bundle_path)?;
        println!("  ✓ rekor log_index = {log_index}");
        println!("      https://search.sigstore.dev/?logIndex={log_index}");

        println!();
        println!("=== Uploading attestation + bundle to release ===");
        let attestation_str = attestation_path.to_str().unwrap();
        let bundle_str = bundle_path.to_str().unwrap();
        gh_upload(&args.repo, &args.tag, &[attestation_str, bundle_str])?;
    }

    // The Apple assets reach the release through this tool rather than
    // through `scripts/release-assets.sh`, which publishes what the
    // manifest measures — and neither of these may ever be measured there:
    // their bytes are a function of a key. Names are given here rather
    // than taken from whatever the operator's file was called, so a
    // download and the attestation line naming it can be matched by eye.
    //
    // The bytes come from the reconstruction, never from the paths the
    // operator named: everything between the check and here is
    // interactive — key inspection, an affirmation per claim, a device PIN
    // — so a re-read of those paths could publish a file the signed
    // attestation does not describe. `AppleReconstruction` hands out only
    // what it staged out of the bytes it hashed, which is what makes that
    // mismatch unrepresentable rather than something to remember to check.
    if let Some(apple) = apple.as_ref().filter(|_| !args.dry_run) {
        println!();
        println!("=== Uploading the macOS signing outputs ===");
        let shipped = tmp
            .path()
            .join(format!("Eidola-{release_version}-macos-universal.zip"));
        let signature = tmp.path().join(format!(
            "eidola-gui-{release_version}-macos-universal.sigbundle.zip"
        ));
        fs::copy(apple.staged_shipped_artifact(), &shipped)
            .context("staging the verified shipped artifact for upload")?;
        fs::copy(apple.staged_signature_bundle(), &signature)
            .context("staging the verified signature material for upload")?;
        gh_upload(
            &args.repo,
            &args.tag,
            &[shipped.to_str().unwrap(), signature.to_str().unwrap()],
        )?;
    }

    println!();
    println!("=== Generating release.json ===");
    let assets = gh_list_assets(&args.repo, &args.tag)?;
    let manifest_url = asset_url(&assets, "artifact-manifest.json")?;
    let manifest_sigstore_url = asset_url(&assets, "artifact-manifest.json.sigstore")?;
    // A dry run uploaded nothing, so name where each upload would land.
    let planned_url = |name: &str| -> Result<String> {
        if args.dry_run {
            Ok(format!(
                "https://github.com/{}/releases/download/{}/{name}",
                args.repo, args.tag
            ))
        } else {
            asset_url(&assets, name)
        }
    };
    let att_url = planned_url(&attestation_filename)?;
    let att_bundle_url = planned_url(&bundle_filename)?;

    // Keep the old shape for the first accepting release. Once its
    // predecessor supports schema 3, sign the security-relevant transition
    // separately from the discovery URLs and human-readable attestation.
    let mut release_json = serde_json::json!({
        "schema_version": 1,
        "version": release_version,
        "git_commit": git_commit,
        "git_tag": args.tag,
        "released_at": attested_at,
        "previous_release": {
            "version": prev_tag
                .strip_prefix('v')
                .ok_or_else(|| anyhow::anyhow!("prior tag `{prev_tag}` does not start with `v`"))?,
            "git_commit": previous_release_git_commit,
        },
        "artifact_manifest": {
            "url": manifest_url,
            "sigstore_bundle_url": manifest_sigstore_url,
        },
        "human_attestations": [{
            "attestant_id": args.attestant_id,
            "url": att_url,
            "bundle_url": att_bundle_url,
        }],
    });
    if let Some(transition) = transition {
        release_json["schema_version"] = eidola_attestation::update_policy::RELEASE_SCHEMA.into();
        release_json["transition"] = serde_json::to_value(&transition)?;
        release_json["artifacts"] =
            serde_json::to_value(artifact_index(&manifest_bytes, &assets)?)?;
        let signature_name = format!("eidola-gui-{release_version}-macos-universal.sigbundle.zip");
        let signature_url = if args.dry_run && apple.is_some() {
            planned_url(&signature_name)
        } else {
            asset_url(&assets, &signature_name)
        };
        if let Ok(url) = signature_url {
            release_json["apple_signature_bundle"] = serde_json::json!({ "url": url });
        }
        let signature_name = format!("release-{}.bundle.json", args.attestant_id);
        release_json["release_signatures"] = serde_json::json!([{
            "url": format!("https://github.com/{}/releases/download/{}/{}", args.repo, args.tag, signature_name)
        }]);
        let index: eidola_attestation::ReleaseIndex = serde_json::from_value(release_json.clone())?;
        let statement = eidola_attestation::update_policy::release_statement(&index)?;
        let statement_path = tmp.path().join("release-statement.json");
        let signature_path = tmp.path().join(&signature_name);
        fs::write(&statement_path, &statement)?;
        println!("=== Release transition ===");
        println!("  predecessor: {prev_tag}");
        println!(
            "  required update policy: {}",
            transition.required_policy_sha256
        );
        println!(
            "  installed update policy: {}",
            transition.installed_policy_sha256
        );
        println!(
            "  checkpoint: {}",
            transition.required_policy_sha256 != transition.installed_policy_sha256
        );
        affirm(
            args.dry_run,
            "Type 'yes' to authorize this release transition",
        )?;
        if !args.dry_run {
            cosign_sign_blob(&args.cosign_key, &statement_path, &signature_path)?;
            gh_upload(&args.repo, &args.tag, &[signature_path.to_str().unwrap()])?;
        }
    }

    let release_json_path = tmp.path().join("release.json");
    let release_json_str = serde_json::to_string_pretty(&release_json)? + "\n";
    fs::write(&release_json_path, release_json_str.as_bytes())?;

    if args.dry_run {
        let out = args
            .workspace_root
            .join("target/attest-dry-run")
            .join(&args.tag);
        fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
        for entry in fs::read_dir(tmp.path())? {
            let path = entry?.path();
            if path.is_file() {
                fs::copy(&path, out.join(path.file_name().unwrap()))
                    .with_context(|| format!("copying {}", path.display()))?;
            }
        }
        println!();
        println!(
            "Dry run of {} complete: nothing was signed or published. What would have been is in {}.",
            args.tag,
            out.display()
        );
        return Ok(());
    }

    gh_upload(
        &args.repo,
        &args.tag,
        &[release_json_path.to_str().unwrap()],
    )?;

    println!();
    println!("=== Marking release as latest ===");
    let status = Command::new("gh")
        .args([
            "release", "edit", &args.tag, "--repo", &args.repo, "--latest",
        ])
        .status()
        .context("running `gh release edit --latest`")?;
    if !status.success() {
        bail!("`gh release edit --latest` failed");
    }

    println!();
    println!("Release {} attested and published as latest.", args.tag);
    Ok(())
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
                "eidola-gui-macos-universal-unsigned.zip".to_owned()
            }
            Some("file") if key.contains("-deb-") => format!("{key}.deb"),
            Some("file") if key.starts_with("eidola-cli-linux-static-") => key.clone(),
            Some("oci") => continue,
            Some("file") if key == "eidola-mobile-android-apk" => continue,
            _ => bail!("artifact {key} has no release publication rule"),
        };
        index.insert(
            key.clone(),
            serde_json::json!({ "url": asset_url(assets, &name)? }),
        );
    }
    Ok(index)
}

fn require_tool(name: &str) -> Result<()> {
    let status = Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    // Accept any tool whose `--version` invocation reached the binary;
    // we just need to confirm it's resolvable on PATH, not that it
    // implements a specific exit-code convention.
    if status.is_ok() {
        return Ok(());
    }
    bail!("required tool `{name}` not found on PATH");
}

pub(crate) fn validate_attestant_id(id: &str) -> Result<()> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        bail!("--attestant-id must be lowercase alphanumeric with dashes (e.g. `mike-prince`)");
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        write!(out, "{b:02x}").unwrap();
    }
    out
}

/// Extract the public key for `cosign_key` via `cosign public-key
/// --key <ref>` and return the PKIX SubjectPublicKeyInfo DER bytes.
/// Callers compute `sha256(spki_der)` to match
/// `TRUSTED_ATTESTANT_FINGERPRINTS` and pass the same bytes through
/// [`eidola_app_core::updater::human_attestation::classify_attestant_spki_algorithm`]
/// to verify the algorithm is on the updater's allowlist before signing.
fn fetch_cosign_pubkey_spki_der(cosign_key: &str) -> Result<Vec<u8>> {
    let out = Command::new("cosign")
        .args(["public-key", "--key", cosign_key])
        .output()
        .context("running `cosign public-key --key <ref>`")?;
    if !out.status.success() {
        bail!(
            "`cosign public-key --key {}` failed: {}",
            cosign_key,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let pem = String::from_utf8(out.stdout).context("cosign public-key output is not UTF-8")?;
    pem_public_key_to_spki_der(&pem)
}

/// Decode a single `-----BEGIN PUBLIC KEY-----` PEM block to its inner
/// PKIX SubjectPublicKeyInfo DER bytes. Mirror of the verifier-side
/// helper in `eidola_app_core::updater::human_attestation`.
fn pem_public_key_to_spki_der(pem: &str) -> Result<Vec<u8>> {
    use base64::Engine;
    let trimmed = pem.trim();
    let body = trimmed
        .strip_prefix("-----BEGIN PUBLIC KEY-----")
        .and_then(|s| s.strip_suffix("-----END PUBLIC KEY-----"))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "cosign public-key output missing `-----BEGIN/END PUBLIC KEY-----` markers"
            )
        })?
        .trim();
    let stripped: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(stripped.as_bytes())
        .context("base64-decoding cosign public-key PEM body")
}

/// True if `cosign_key` looks like a local file path rather than a
/// PKCS#11/KMS URI. cosign's URI schemes use `:` as a scheme separator
/// (`pkcs11:`, `awskms:`, `gcpkms:`, `azurekms:`, `hashivault:`); a
/// local path doesn't.
fn is_local_key_path(cosign_key: &str) -> bool {
    !matches!(
        cosign_key.split(':').next().unwrap_or(""),
        "pkcs11" | "awskms" | "gcpkms" | "azurekms" | "hashivault"
    )
}

/// Run `cosign sign-blob` against `attestation_path`, writing the
/// Sigstore Bundle v0.3 to `bundle_path`. cosign handles SHA-256 of the
/// blob, signature, Rekor upload, and bundle serialization in one
/// shot. `--yes` skips the confirmation prompt; the engineer has
/// already affirmed every claim before we get here.
fn cosign_sign_blob(cosign_key: &str, attestation_path: &Path, bundle_path: &Path) -> Result<()> {
    let status = Command::new("cosign")
        .args([
            "sign-blob",
            "--yes",
            "--key",
            cosign_key,
            "--bundle",
            bundle_path.to_str().unwrap(),
            attestation_path.to_str().unwrap(),
        ])
        .status()
        .context("running `cosign sign-blob`")?;
    if !status.success() {
        bail!(
            "`cosign sign-blob` failed; ensure the cosign key reference `{}` is reachable and \
             COSIGN_PASSWORD / device PIN is correct",
            cosign_key
        );
    }
    Ok(())
}

/// Extract the Rekor `logIndex` from a Sigstore Bundle v0.3 file. Used
/// purely for the user-facing "log_index=N" message + Sigstore search
/// URL; the verifier re-derives this independently.
fn read_rekor_log_index(bundle_path: &Path) -> Result<u64> {
    let bytes = fs::read(bundle_path)
        .with_context(|| format!("reading bundle {}", bundle_path.display()))?;
    let bundle: serde_json::Value =
        serde_json::from_slice(&bytes).context("parsing cosign-emitted bundle as JSON")?;
    let log_index_str = bundle
        .get("verificationMaterial")
        .and_then(|v| v.get("tlogEntries"))
        .and_then(|v| v.get(0))
        .and_then(|v| v.get("logIndex"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "cosign bundle missing `verificationMaterial.tlogEntries[0].logIndex` string"
            )
        })?;
    log_index_str
        .parse::<u64>()
        .with_context(|| format!("parsing bundle logIndex `{log_index_str}` as u64"))
}

fn git_rev_parse(workspace_root: &Path, refname: &str) -> Result<String> {
    let out = Command::new("git")
        .current_dir(workspace_root)
        .args(["rev-parse", &format!("{refname}^{{commit}}")])
        .output()
        .context("running `git rev-parse <ref>^{commit}`")?;
    if !out.status.success() {
        bail!(
            "`git rev-parse {refname}^{{commit}}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_string())
}

/// Load the attestation templates as committed at `tag` (via `git show`).
/// Tries the current filename first, then the pre-rename `-v1` name so a
/// release whose predecessor predates the rename still resolves.
fn templates_at_tag(workspace_root: &Path, tag: &str) -> Result<eidola_attestation::Templates> {
    const CANDIDATE_PATHS: [&str; 2] = [
        "releases/schema/attestation-templates.json",
        "releases/schema/attestation-templates-v1.json",
    ];
    for path in CANDIDATE_PATHS {
        let out = Command::new("git")
            .current_dir(workspace_root)
            .args(["show", &format!("{tag}:{path}")])
            .output()
            .context("running `git show <tag>:<templates-path>`")?;
        if !out.status.success() {
            continue;
        }
        let json = String::from_utf8(out.stdout)
            .with_context(|| format!("`{path}` at `{tag}` is not valid UTF-8"))?;
        println!("  templates: {path} @ {tag}");
        return eidola_attestation::load_from_str(&json)
            .with_context(|| format!("loading `{path}` as committed at `{tag}`"));
    }
    bail!(
        "no attestation templates found at `{tag}` (tried {CANDIDATE_PATHS:?}). \
         If this transition is deliberate, supply --templates explicitly."
    )
}

fn print_quoted(s: &str) {
    for line in s.lines() {
        println!("    {line}");
    }
}

/// Ask for affirmation, or in a dry run only say what would be asked.
fn affirm(dry_run: bool, prompt: &str) -> Result<()> {
    if dry_run {
        println!("(dry run: not asked) {prompt}");
        return Ok(());
    }
    affirm_or_abort(prompt)
}

fn affirm_or_abort(prompt: &str) -> Result<()> {
    print!("{prompt}: ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin()
        .lock()
        .read_line(&mut input)
        .context("reading stdin")?;
    if input.trim() == "yes" {
        Ok(())
    } else {
        bail!(
            "attestation aborted (got `{}`, expected `yes`)",
            input.trim()
        );
    }
}

fn gh_upload(repo: &str, tag: &str, files: &[&str]) -> Result<()> {
    let mut cmd = Command::new("gh");
    cmd.args(["release", "upload", tag, "--repo", repo, "--clobber"]);
    for f in files {
        cmd.arg(f);
    }
    let status = cmd.status().context("running `gh release upload`")?;
    if !status.success() {
        bail!("`gh release upload` failed");
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct GhAsset {
    name: String,
    url: String,
}

#[derive(serde::Deserialize)]
struct GhReleaseAssetsView {
    assets: Vec<GhAsset>,
}

fn gh_list_assets(repo: &str, tag: &str) -> Result<Vec<GhAsset>> {
    let out = Command::new("gh")
        .args(["release", "view", tag, "--repo", repo, "--json", "assets"])
        .output()
        .context("running `gh release view`")?;
    if !out.status.success() {
        bail!(
            "`gh release view {tag}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let parsed: GhReleaseAssetsView =
        serde_json::from_slice(&out.stdout).context("parsing `gh release view` JSON")?;
    Ok(parsed.assets)
}

fn asset_url(assets: &[GhAsset], name: &str) -> Result<String> {
    assets
        .iter()
        .find(|a| a.name == name)
        .map(|a| a.url.clone())
        .ok_or_else(|| anyhow::anyhow!("expected asset `{name}` not found on release"))
}

/// `t` in UTC as RFC 3339 to whole seconds, with a `Z` offset
/// (`2026-11-20T09:41:07Z`): the form `attested_at` is written in.
fn rfc3339_seconds_utc(t: time::OffsetDateTime) -> Result<String> {
    let t = t.to_offset(time::UtcOffset::UTC).replace_nanosecond(0)?;
    Ok(t.format(&time::format_description::well_known::Rfc3339)?)
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn attested_at_is_rfc3339_whole_seconds_in_utc() {
        let t = time::OffsetDateTime::from_unix_timestamp_nanos(1_795_000_000_123_456_789)
            .unwrap()
            .to_offset(time::UtcOffset::from_hms(-8, 0, 0).unwrap());
        assert_eq!(
            super::rfc3339_seconds_utc(t).unwrap(),
            "2026-11-18T11:06:40Z"
        );
    }

    use super::*;

    #[test]
    fn sha256_hex_is_lowercase_64() {
        let h = sha256_hex(b"hello");
        assert_eq!(h.len(), 64);
        assert!(
            h.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        );
    }

    #[test]
    fn validate_attestant_id_accepts_kebab_lowercase() {
        validate_attestant_id("mike-prince").unwrap();
        validate_attestant_id("a1-b2-c3").unwrap();
    }

    #[test]
    fn validate_attestant_id_rejects_uppercase_or_underscores() {
        assert!(validate_attestant_id("Mike").is_err());
        assert!(validate_attestant_id("mike_prince").is_err());
        assert!(validate_attestant_id("").is_err());
    }

    #[test]
    fn is_local_key_path_recognizes_kms_uris() {
        // KMS / hardware URIs — cosign reads these as its own key refs.
        assert!(!is_local_key_path("pkcs11:slot-id=0;object=eidola"));
        assert!(!is_local_key_path("awskms:///alias/eidola"));
        assert!(!is_local_key_path(
            "gcpkms://projects/x/locations/y/keyRings/z/cryptoKeys/q"
        ));
        assert!(!is_local_key_path(
            "azurekms://vault.vault.azure.net/keys/eidola"
        ));
        assert!(!is_local_key_path("hashivault://eidola"));
        // Local paths.
        assert!(is_local_key_path("cosign.key"));
        assert!(is_local_key_path("/home/mike/cosign.key"));
        assert!(is_local_key_path("./cosign.key"));
    }

    #[test]
    fn pem_public_key_to_spki_der_extracts_p256_spki() {
        // PEM SPKI from a real `cosign generate-key-pair` run. P-256
        // SPKI DER is 91 bytes — the same value the verifier's parallel
        // helper produces.
        let pem = "-----BEGIN PUBLIC KEY-----\n\
                   MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEJsEXjtQe9u/kRQ006UUEXIt4aY7u\n\
                   JI4fqwrk1qBM9GyGPqZYJrflz/dWImo3wdF17ZG3kmfSe/rCiQKL3x/unQ==\n\
                   -----END PUBLIC KEY-----\n";
        let der = pem_public_key_to_spki_der(pem).unwrap();
        assert_eq!(der.len(), 91);
    }

    #[test]
    fn pem_public_key_to_spki_der_rejects_certificate_block() {
        let pem = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";
        assert!(pem_public_key_to_spki_der(pem).is_err());
    }
}
