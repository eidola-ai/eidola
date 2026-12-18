//! `release-tool attest <tag>` — interactively render every claim, prompt
//! the engineer to type `yes` to affirm each, sign with both attestant
//! keys, and upload the attestation JSON and its signatures to the GitHub
//! release; then sign the release statement, the transition from the
//! previous release, the same way and upload those signatures.
//!
//! Attesting publishes nothing a client reads on its own: `release-tool
//! publish` collects every attestant's signatures, checks them as clients
//! will, and indexes them in `release.json`.
//!
//! An attestant signs everything twice over the same bytes: with its ECDSA
//! P-384 key via `cosign sign-blob` (a local PEM, a PKCS#11 URI for a
//! YubiKey / SmartCard, or any cosign-supported KMS URI), which logs the
//! signature in Rekor and writes a Sigstore Bundle v0.3, and with its
//! ML-DSA-87 key file in process, as a detached signature.
//!
//! Before any claim is shown, both keys must be the two halves of one
//! attestant the clients checking this release pin, and the ML-DSA key
//! must unseal. Every signature is checked against the pinned keys before
//! anything is uploaded. A reservation can leave a genuine release below
//! the threshold required for self-update.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::github;
use eidola_app_core::trust_root;
use zeroize::Zeroizing;

mod resume;
mod signing;

pub struct Args {
    /// The attestant's checkout of the release's tag. The tool reads only
    /// the `artifact-manifest.json` regenerated there, and writes a dry
    /// run under its `target/`.
    pub release_checkout: PathBuf,
    pub repo: String,
    pub tag: String,
    /// Cosign `--key` value: a local PEM path, a PKCS#11 URI
    /// (`pkcs11:slot-id=...;object=...`), or any KMS URI cosign
    /// supports. Passed through to cosign verbatim.
    pub cosign_key: Option<String>,
    /// The attestant's ML-DSA-87 key file.
    pub ml_dsa_key: Option<PathBuf>,
    pub attestant_id: String,
    pub attestant_name: String,
    pub jurisdiction: String,
    pub resume: bool,
    pub claims_only: bool,
    /// Stop short of every act with an effect outside this machine:
    /// affirming, signing and uploading. What would have been signed is
    /// written under `target/attest-dry-run/<tag>/` instead.
    pub dry_run: bool,
}

pub fn run(args: Args) -> Result<()> {
    require_tool("gh")?;

    validate_attestant_id(&args.attestant_id)?;
    if args.attestant_name.trim().is_empty() {
        bail!("--attestant-name must not be empty");
    }
    if args.jurisdiction.trim().is_empty() {
        bail!("--jurisdiction must not be empty");
    }
    let release_version = crate::release::tag_version(&args.tag)?;
    // A pre-release is built and CI-signed like any tag, but no client ever
    // installs one (`previous.rs`), so nothing about it is ever attested.
    let pre_release = !release_version.pre.is_empty();
    if pre_release && !args.dry_run {
        bail!(
            "`{}` is a pre-release: it is never attested or offered to clients. \
             Use --dry-run to rehearse attesting it.",
            args.tag
        );
    }
    if args.dry_run {
        println!();
        println!("DRY RUN: nothing will be affirmed, signed or uploaded.");
    }
    let release = crate::release::identify(
        &args.repo,
        &args.tag,
        Some(&args.release_checkout.join("artifact-manifest.json")),
    )?;
    let git_commit = &release.git_commit;
    let previous = &release.fields.previous_release;
    let artifact_manifest_sha256 = &release.manifest_sha256;
    if !args.resume {
        println!("  Check both commits against `release-verify` before affirming the claims.");
    }

    // From the policy those clients hold to the one this release's own
    // clients embed, as its manifest records it.
    let notes = crate::github::release_notes(&args.repo, &args.tag, release.fields.is_bootstrap())?;
    println!("\n== Release notes ==\n");
    print_quoted(&notes);
    let mut contents = eidola_attestation::trust_shapes::ReleaseContents::new(&notes)?;

    // The statement every release signer signs, in the release schema the
    // clients checking this release read.
    if !trust_root::SUPPORTED_RELEASE_SCHEMA_VERSIONS
        .contains(&eidola_attestation::update_policy::RELEASE_SCHEMA)
    {
        bail!(
            "release schema {} is not one the clients checking {} accept",
            eidola_attestation::update_policy::RELEASE_SCHEMA,
            args.tag
        );
    }
    let tmp = tempfile::tempdir().context("creating tempdir")?;

    // Both paths check the same release fields as the updater. Only publish
    // can fill in the timestamp and asset references.
    let mut index = eidola_attestation::ReleaseIndex {
        schema_version: eidola_attestation::update_policy::RELEASE_SCHEMA,
        version: release_version.to_string(),
        git_commit: git_commit.clone(),
        git_tag: args.tag.clone(),
        released_at: String::new(),
        release_notes: Some(notes),
        previous_release: previous.clone(),
        artifact_manifest: eidola_attestation::trust_shapes::ArtifactManifestRef {
            url: String::new(),
            sigstore_bundle_url: String::new(),
        },
        human_attestations: Vec::new(),
        transition: None,
        release_signatures: None,
        artifacts: None,
        apple_signature_bundle: None,
        apple_shipped_artifact: None,
    };
    let assets = github::list_assets(&args.repo, &args.tag)?;
    let signers = crate::publish::Signers::discover(&assets)?;
    if !args.resume && !args.dry_run {
        resume::require_fresh(&assets, &args.attestant_id)?;
        if !signers.release_signatures.is_empty() {
            bail!(
                "the attestation inventory has already been signed. Collect all claims before signing the release transition"
            );
        }
    }
    let mut prior_fingerprint = None;
    let mut seen = std::collections::HashSet::new();
    if args.resume || !args.dry_run {
        let trust = eidola_app_core::updater::trust::load()?;
        for id in &signers.attestations {
            let [doc, bundle, signature] = resume::attestation_names(id);
            let fetch = |name: &str| github::fetch_asset(&args.repo, &args.tag, name);
            let bytes = fetch(&doc)?;
            let att = eidola_app_core::updater::human_attestation::verify_human_attestation(
                &bytes,
                &fetch(&bundle)?,
                &fetch(&signature)?,
                &index,
                &trust,
            )
            .with_context(|| format!("verifying the existing attestation from {id}"))?;
            if att.attestant_id != *id
                || att.artifact_manifest_sha256 != *artifact_manifest_sha256
                || att.privacy_guarantees_doc_sha256 != release.fields.privacy_guarantees_sha256
            {
                bail!("the existing attestation from {id} differs from this release");
            }
            check_bootstrap_answer(release.fields.is_bootstrap(), &att)?;
            if !seen.insert(att.fingerprint_hex.clone()) {
                bail!("multiple submissions use the same signing key");
            }
            if id == &args.attestant_id {
                if att.attestant_name != args.attestant_name
                    || att.jurisdiction != args.jurisdiction
                {
                    bail!("the signed attestant identity differs from the requested one");
                }
                prior_fingerprint = Some(att.fingerprint_hex.clone());
            }
            println!("Verified {id} (Rekor {})", att.rekor_log_index);
            for withheld in &att.withheld {
                println!("  WARNING: {id} withheld {}", withheld.claim_id);
                print_quoted(&withheld.explanation);
            }
            contents.record(id, &bytes)?;
        }
    }
    if args.resume && prior_fingerprint.is_none() {
        bail!(
            "cannot resume without the existing attestation for {}",
            args.attestant_id
        );
    }

    // A resumed dry run must work without a token or access to either key.
    let signer = if args.resume && args.dry_run {
        None
    } else {
        let signer = open_signer(&args)?;
        if let Some(fingerprint) = prior_fingerprint.as_deref() {
            if fingerprint != signer.attestant.ecdsa_p384_fingerprint() {
                bail!("the uploaded attestation belongs to a different signing pair");
            }
        } else {
            if seen.contains(&signer.attestant.ecdsa_p384_fingerprint()) {
                bail!("this key already attested under a different id");
            }
            let paths = attest_claims(&args, &release, index.clone(), &signer, tmp.path())?;
            contents.record(&args.attestant_id, &fs::read(&paths[0])?)?;
            if !args.dry_run {
                println!("\n== Uploading the attestation and signatures ==");
                let files = paths.each_ref().map(|p| p.as_path());
                if let Err(error) = github::upload_new(&args.repo, &args.tag, &files) {
                    return Err(save_upload(error, tmp));
                }
            }
        }
        Some(signer)
    };

    if args.claims_only {
        println!(
            "Claims uploaded. Once all attestants have uploaded their claims, sign the transition with --resume."
        );
        return Ok(());
    }

    println!("\n== Signed inventory ==");
    for (id, digest) in &contents.attestations {
        println!("  {id}   {digest}");
    }
    index.transition = Some(eidola_attestation::trust_shapes::ReleaseTransition {
        artifact_manifest_sha256: artifact_manifest_sha256.clone(),
        required_policy_sha256: release.fields.required_policy_sha256().to_string(),
        installed_policy_sha256: release.fields.update_policy_sha256.clone(),
        contents: Some(contents),
    });
    let transition = index.transition.as_ref().context("missing transition")?;
    let statement = eidola_attestation::update_policy::release_statement(&index)?;
    if let Some(fingerprint) = prior_fingerprint.as_deref()
        && resume::already_signed(&args, &assets, fingerprint, &statement)?
    {
        return Ok(());
    }
    let statement_path = tmp.path().join("release-statement.json");
    fs::write(&statement_path, &statement)?;
    println!("\n== Release transition ==");
    match previous {
        Some(p) => println!("  v{} → {}", p.version, args.tag),
        None => println!("  {} starts the chain", args.tag),
    }
    if release.fields.is_bootstrap() {
        println!(
            "  Fresh installation required. Clients on v0.1.1 cannot self-update across this break."
        );
    } else if transition.required_policy_sha256 == transition.installed_policy_sha256 {
        println!("  Policy unchanged. No checkpoint required.");
    } else {
        println!("  Checkpoint required");
        println!("  required policy:  {}", transition.required_policy_sha256);
        println!("  installed policy: {}", transition.installed_policy_sha256);
    }
    println!("  statement sha256: {}\n", sha256_hex(&statement));
    affirm(
        args.dry_run,
        "Type 'yes' to authorize this release transition",
    )?;
    if !args.dry_run {
        let signer = signer.context("missing release signer")?;
        let [bundle, signature] = resume::signature_names(&args.attestant_id);
        let signature_path = tmp.path().join(bundle);
        let ml_dsa_signature_path = tmp.path().join(signature);
        sign_both(
            &signer,
            &statement,
            eidola_attestation::attestant_keys::RELEASE_STATEMENT_CONTEXT,
            &statement_path,
            &signature_path,
            &ml_dsa_signature_path,
        )
        .context("Release signing failed. The uploaded attestation can be reused with --resume.")?;
        println!("\n== Uploading the release signatures ==");
        let files = [signature_path.as_path(), ml_dsa_signature_path.as_path()];
        if let Err(error) = github::upload_new(&args.repo, &args.tag, &files) {
            return Err(save_upload(error, tmp));
        }
    }

    if args.dry_run {
        let mut out = args
            .release_checkout
            .join("target/attest-dry-run")
            .join(&args.tag);
        if args.resume {
            out.push("resume");
        }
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
            "Dry run of {} complete: nothing was signed or uploaded. What would have been \
             signed is in {}.",
            args.tag,
            out.display()
        );
        return Ok(());
    }

    println!("\n✓ {} attested by {}.", args.tag, args.attestant_id);
    println!(
        "  Run `release-tool publish {}` after all signatures are ready. Self-update requires enough complete attestations.",
        args.tag
    );
    Ok(())
}

fn save_upload(error: anyhow::Error, tmp: tempfile::TempDir) -> anyhow::Error {
    error.context(format!(
        "Verified files kept in {}. Check which files uploaded before retrying.",
        tmp.keep().display()
    ))
}

struct Signer<'a> {
    cosign_key: &'a str,
    pin: Option<Zeroizing<String>>,
    ml_dsa: crate::ml_dsa_key::MlDsaSigner,
    attestant: eidola_attestation::attestant_keys::AttestantKeys,
}

fn open_signer(args: &Args) -> Result<Signer<'_>> {
    require_tool("cosign")?;
    let cosign_key = args
        .cosign_key
        .as_deref()
        .context("signing requires --cosign-key or EIDOLA_ATTESTANT_COSIGN_KEY")?;
    let ml_dsa_key = args
        .ml_dsa_key
        .as_deref()
        .context("signing requires --ml-dsa-key or EIDOLA_ATTESTANT_ML_DSA_KEY")?;
    if cosign_key.trim().is_empty() {
        bail!("--cosign-key must not be empty (path to PEM, pkcs11: URI, or KMS URI)");
    }
    // Software-keyed cosign keys are passphrase-encrypted. PKCS#11 and
    // KMS-backed keys don't use COSIGN_PASSWORD — the device prompts
    // for its own PIN. We can't easily distinguish here, so we warn
    // only when the path looks like a local file and the env var is
    // unset.
    if is_local_key_path(cosign_key) && std::env::var("COSIGN_PASSWORD").is_err() {
        bail!(
            "--cosign-key looks like a local file but COSIGN_PASSWORD is not set. \
             Local cosign keys are passphrase-encrypted; export COSIGN_PASSWORD \
             (or empty string for a passphrase-less key) and retry."
        );
    }
    println!("\n== Signing keys ==");
    // Keep prompted PINs out of the parent process environment and GitHub
    // subprocesses. Each cosign operation opens its own token session.
    let pin = if cosign_key.starts_with("pkcs11:")
        && std::env::var_os("COSIGN_PKCS11_PIN").is_none()
    {
        let pin = Zeroizing::new(
            rpassword::prompt_password("> PKCS#11 PIN (hidden): ")
                .context("reading the PKCS#11 PIN")?,
        );
        if pin.is_empty() {
            bail!(
                "no PIN entered. Export COSIGN_PKCS11_PIN or enter it at the prompt, then retry."
            );
        }
        Some(pin)
    } else {
        None
    };
    let spki_der = fetch_cosign_pubkey_spki_der(cosign_key, pin.as_deref().map(String::as_str))?;
    let key_fingerprint_sha256 = sha256_hex(&spki_der);

    // Pre-flight: cosign would sign with any key it can reach, so refuse
    // anything but ECDSA P-384 here, by the same classification the updater
    // uses, before a release no client accepts can be published.
    let algorithm =
        eidola_app_core::updater::human_attestation::classify_attestant_spki_algorithm(&spki_der)
            .with_context(|| format!("the public key for `--cosign-key {cosign_key}`"))?;
    if algorithm != eidola_app_core::updater::human_attestation::AttestantKeyAlgorithm::EcdsaP384 {
        bail!(
            "`--cosign-key {}` is {}, but the cosign-signed half of an attestant is ECDSA-P384",
            cosign_key,
            algorithm.name()
        );
    }
    println!("  ECDSA-P384 SPKI sha256: {key_fingerprint_sha256}");

    // Both keys must be one attestant the clients checking this release
    // hold, which are the attestants this build carries. An attestant a
    // release adds is trusted from the release after it on.
    let attestant = trust_root::trusted_attestants()
        .into_iter()
        .find(|a| a.ecdsa_p384_spki_der() == spki_der.as_slice())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "signing key fingerprint `{key_fingerprint_sha256}` is not the P-384 key of any \
                 attestant the clients checking {} hold, so they would reject this attestation. \
                 Sign with an attestant in releases/trust/trust-constants.json at v{}.",
                args.tag,
                crate::release::OWN_VERSION
            )
        })?;
    let ml_dsa_file = signing::read_key_file(
        ml_dsa_key,
        args.dry_run,
        &mut io::stdin().lock(),
        &mut io::stderr(),
    )?;
    if crate::ml_dsa_key::public_key(&ml_dsa_file)? != attestant.ml_dsa_87_spki_der() {
        bail!(
            "{} is not the ML-DSA-87 key pinned beside ECDSA-P384 key `{key_fingerprint_sha256}` \
             (pinned ML-DSA-87 fingerprint `{}`)",
            ml_dsa_key.display(),
            attestant.ml_dsa_87_fingerprint()
        );
    }
    let ml_dsa = crate::ml_dsa_key::unseal_interactively(ml_dsa_key, &ml_dsa_file)?;
    if ml_dsa.spki_der() != attestant.ml_dsa_87_spki_der() {
        bail!(
            "{} unsealed to a key other than the pinned one",
            ml_dsa_key.display()
        );
    }
    println!(
        "  ML-DSA-87 SPKI sha256: {}",
        attestant.ml_dsa_87_fingerprint()
    );
    if !args.dry_run {
        println!("  Key unlocked. You can remove the ML-DSA media if it is separate.");
        println!("\n== Sigstore notice ==");
        println!("  Cosign uses --yes. Signing accepts the Sigstore terms and logs the");
        println!("  signature permanently in public Rekor. Submit only your own personal data.");
        println!("  https://lfprojects.org/policies/hosted-project-tools-terms-of-use/");
        println!("  https://lfprojects.org/policies/hosted-project-tools-immutable-records/");
    }

    Ok(Signer {
        cosign_key,
        pin,
        ml_dsa,
        attestant,
    })
}

const NON_WEAKENING: &str = "privacy_guarantees_not_weakened";

/// A previously uploaded document must be held to the same decision as
/// the prompt. Otherwise resumption or direct publication could bypass it.
pub(crate) fn check_bootstrap_answer(
    bootstrap: bool,
    att: &eidola_app_core::updater::VerifiedAttestation,
) -> Result<()> {
    if bootstrap
        && !att
            .withheld
            .iter()
            .any(|answer| answer.claim_id == NON_WEAKENING)
    {
        bail!(
            "{} must withhold {NON_WEAKENING} for the deliberate break after v0.1.1",
            att.attestant_id
        );
    }
    Ok(())
}

fn attest_claims(
    args: &Args,
    release: &crate::release::Release,
    mut index: eidola_attestation::ReleaseIndex,
    signer: &Signer<'_>,
    dir: &Path,
) -> Result<[PathBuf; 3]> {
    let release_version = &index.version;
    let git_commit = &release.git_commit;
    let previous = &release.fields.previous_release;
    let artifact_manifest_sha256 = &release.manifest_sha256;
    let privacy_guarantees_doc_sha256 = &release.fields.privacy_guarantees_sha256;
    let key_fingerprint_sha256 = signer.attestant.ecdsa_p384_fingerprint();
    // The templates this build carries are the ones the clients checking
    // this release embed: they re-render every claim from their own copy
    // and reject any mismatch.
    let templates = eidola_attestation::load_from_str(trust_root::ATTESTATION_TEMPLATES_JSON)
        .context("loading the attestation templates this build carries")?;
    let attested_at = rfc3339_seconds_utc(time::OffsetDateTime::now_utc())?;

    // Build the bare attestation skeleton. We splice in attestant_statement
    // + claims after the engineer affirms them.
    use eidola_attestation::update_policy::ATTESTATION_SCHEMA;
    if !trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS.contains(&ATTESTATION_SCHEMA) {
        bail!(
            "attestation schema {ATTESTATION_SCHEMA} is not one the clients checking {} accept",
            args.tag
        );
    }
    let mut attestation = serde_json::json!({
        "schema_version": ATTESTATION_SCHEMA,
        "release_version": release_version,
        "git_commit": git_commit,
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
    if let Some(previous) = previous {
        attestation["previous_release_git_commit"] = previous.git_commit.clone().into();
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

    println!("\n== Attestant statement ==");
    print_quoted(&preamble);
    println!();
    affirm(
        args.dry_run,
        "Type 'yes' to affirm the above preamble under penalty of perjury",
    )?;

    let mut claims_json = serde_json::Map::new();
    let mut claims = templates.claims.iter().collect::<Vec<_>>();
    claims.sort_by_key(|(id, _)| id.as_str() != "diff_reviewed");
    let mut review_withheld = false;
    for (claim_id, claim) in claims {
        // The first release has no previous release, so it makes no claim
        // that speaks of one.
        if previous.is_none() && !eidola_attestation::made_by_first_release(claim_id)? {
            println!("\n== Claim: {claim_id} ==");
            println!("    (not made: {} has no previous release)", args.tag);
            continue;
        }
        let (rendered, fields) =
            eidola_attestation::render(&claim.template, &claim.sources, &roots)
                .with_context(|| format!("rendering claim `{claim_id}`"))?;

        println!("\n== Claim: {claim_id} ==");
        print_quoted(&rendered);
        println!();
        let depends_on_review = matches!(
            claim_id.as_str(),
            "code_delivers_guarantees" | "no_known_backdoor"
        );
        let explanation = if release.fields.is_bootstrap() && claim_id == NON_WEAKENING {
            println!(
                "The review and disclosure guarantees are weaker than in v0.1.1. Withhold this claim and explain why, or abort."
            );
            if args.dry_run {
                Some(
                    "Rehearsal only. The review and disclosure guarantees changed after v0.1.1."
                        .to_string(),
                )
            } else {
                Some(ask_claim(&mut io::stdin().lock(), claim_id)?.context(
                    "cannot affirm unchanged guarantees for this transition. Use 'skip' and supply your explanation",
                )?)
            }
        } else if review_withheld && depends_on_review {
            println!("This claim also requires the withheld review. Recording it as withheld.");
            Some("I have withheld the review on which this claim depends.".to_string())
        } else if args.dry_run {
            None
        } else {
            ask_claim(&mut io::stdin().lock(), claim_id)?
        };
        if let Some(explanation) = explanation {
            review_withheld |= claim_id == "diff_reviewed";
            claims_json.insert(
                claim_id.clone(),
                serde_json::json!({"explanation":explanation}),
            );
            continue;
        }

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

    let exceptions: Vec<_> = claims_json
        .iter()
        .filter_map(|(id, claim)| Some((id, claim.get("explanation")?.as_str()?)))
        .collect();
    if !exceptions.is_empty() {
        println!("\nWARNING: this attestation will not count toward the required approvals.");
        for (id, reason) in exceptions {
            println!("Withheld {id}");
            print_quoted(reason);
        }
        affirm(
            args.dry_run,
            "Type 'yes' to sign and publish these reservations with your remaining claims",
        )?;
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

    let paths = resume::attestation_names(&args.attestant_id).map(|name| dir.join(name));
    let [attestation_path, bundle_path, attestation_ml_dsa_path] = &paths;

    // Pretty-printed canonical form with a trailing newline. The signature
    // is over these exact bytes; the verifier downloads these bytes and
    // re-hashes them, so any drift breaks verification.
    let serialized = serde_json::to_string_pretty(&attestation)? + "\n";
    fs::write(attestation_path, serialized.as_bytes())
        .with_context(|| format!("writing {}", attestation_path.display()))?;

    index.released_at = attested_at;
    eidola_app_core::updater::human_attestation::check_attestation_content(
        serialized.as_bytes(),
        &index,
        &key_fingerprint_sha256,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
    .context("the attestation would not verify as clients verify it")?;
    println!();
    println!("  ✓ the attestation's content verifies as clients verify it");

    if !args.dry_run {
        sign_both(
            signer,
            serialized.as_bytes(),
            eidola_attestation::attestant_keys::ATTESTATION_CONTEXT,
            attestation_path,
            bundle_path,
            attestation_ml_dsa_path,
        )?;
    }
    Ok(paths)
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

fn cosign_command(pin: Option<&str>) -> Command {
    let mut cmd = Command::new("cosign");
    if let Some(pin) = pin {
        cmd.env("COSIGN_PKCS11_PIN", pin);
    }
    cmd
}

/// Return the PKIX SubjectPublicKeyInfo DER bytes for the configured key.
fn fetch_cosign_pubkey_spki_der(cosign_key: &str, pin: Option<&str>) -> Result<Vec<u8>> {
    let out = cosign_command(pin)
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

/// Sign `statement` (already written at `statement_path`) with both of an
/// attestant's keys, and verify the pair before it can be published exactly
/// as every client will: the cosign bundle (P-384 over SHA-384 of exactly
/// these bytes, logged in a Rekor the embedded trust root pins, in the shape
/// the updater reads) and the ML-DSA-87 signature under `context`.
fn sign_both(
    signer: &Signer<'_>,
    statement: &[u8],
    context: &[u8],
    statement_path: &Path,
    bundle_path: &Path,
    ml_dsa_path: &Path,
) -> Result<()> {
    let signature = signing::sign(signer, statement, context, statement_path, bundle_path)?;
    let bundle = fs::read(bundle_path)?;
    let trust = eidola_app_core::updater::trust::load()?;
    let (_, log_index) = eidola_app_core::updater::human_attestation::verify_signed_blob(
        statement,
        &bundle,
        &signature,
        context,
        &trust,
        std::slice::from_ref(&signer.attestant),
    )
    .context(
        "the new signatures do not verify as clients will verify them. cosign must sign a \
         P-384 key over SHA-384 (cosign v3 does; v2 signs SHA-256) and log a hashedrekord \
         0.0.1 entry with an inclusion promise",
    )?;
    println!("  ✓ ECDSA-P384 · https://search.sigstore.dev/?logIndex={log_index}");
    fs::write(ml_dsa_path, &signature)
        .with_context(|| format!("writing {}", ml_dsa_path.display()))?;
    println!("  ✓ ML-DSA-87 signature ({} bytes)", signature.len());
    Ok(())
}

fn print_quoted(s: &str) {
    for line in s.lines() {
        println!("    {line}");
    }
}

/// Ask for affirmation, or in a dry run only say what would be asked.
/// A bare return, a negative answer or EOF always aborts. Only an explicit
/// skip followed by a signed explanation can create a reservation.
fn ask_claim(reader: &mut impl BufRead, id: &str) -> Result<Option<String>> {
    print!("> Affirm `{id}`? Type 'yes', 'skip' to withhold, or 'abort': ");
    io::stdout().flush()?;
    let mut input = String::new();
    reader.read_line(&mut input)?;
    match input.trim() {
        "yes" => Ok(None),
        "skip" => {
            print!(
                "> Why are you withholding this claim? This explanation will be public and signed: "
            );
            io::stdout().flush()?;
            input.clear();
            reader.read_line(&mut input)?;
            let reason = input.trim();
            eidola_attestation::update_policy::check_text(reason, 2048)?;
            Ok(Some(reason.into()))
        }
        _ => bail!("attestation aborted"),
    }
}

#[test]
fn withholding_requires_explicit_consent_and_a_reason() {
    for input in ["", "no", "abort", "skip\n", "skip\n  \n"] {
        assert!(ask_claim(&mut input.as_bytes(), "test").is_err());
    }
    assert_eq!(ask_claim(&mut &b"yes\n"[..], "test").unwrap(), None);
    assert_eq!(
        ask_claim(&mut &b"skip\nReason\n"[..], "test")
            .unwrap()
            .as_deref(),
        Some("Reason")
    );
}

fn affirm(dry_run: bool, prompt: &str) -> Result<()> {
    if dry_run {
        println!("(dry run: not asked) {prompt}");
        return Ok(());
    }
    affirm_or_abort(prompt)
}

fn affirm_or_abort(prompt: &str) -> Result<()> {
    print!("> {prompt}: ");
    io::stdout().flush()?;
    let mut input = String::new();
    io::stdin()
        .lock()
        .read_line(&mut input)
        .context("reading stdin")?;
    if input.trim() == "yes" {
        Ok(())
    } else {
        bail!("attestation aborted (expected `yes`)");
    }
}

/// `t` in UTC as RFC 3339 to whole seconds, with a `Z` offset
/// (`2026-11-20T09:41:07Z`): the form `attested_at` is written in.
pub(crate) fn rfc3339_seconds_utc(t: time::OffsetDateTime) -> Result<String> {
    let t = t.to_offset(time::UtcOffset::UTC).replace_nanosecond(0)?;
    Ok(t.format(&time::format_description::well_known::Rfc3339)?)
}

#[cfg(test)]
mod tests {
    #[test]
    fn bootstrap_requires_a_specific_signed_reservation() {
        use eidola_app_core::updater::{VerifiedAttestation, WithheldClaim};
        let mut att = VerifiedAttestation {
            attestant_id: "test".into(),
            attestant_name: "Test".into(),
            jurisdiction: "Test".into(),
            artifact_manifest_sha256: "a".repeat(64),
            fingerprint_hex: "b".repeat(64),
            rekor_log_index: 1,
            attested_at: String::new(),
            attestant_statement: String::new(),
            claims: vec![],
            privacy_guarantees_doc_sha256: "c".repeat(64),
            withheld: vec![],
        };
        assert!(super::check_bootstrap_answer(false, &att).is_ok());
        assert!(super::check_bootstrap_answer(true, &att).is_err());
        att.withheld.push(WithheldClaim {
            claim_id: "diff_reviewed".into(),
            statement: "Claim".into(),
            explanation: "Reason".into(),
        });
        assert!(super::check_bootstrap_answer(true, &att).is_err());
        att.withheld[0].claim_id = super::NON_WEAKENING.into();
        assert!(super::check_bootstrap_answer(true, &att).is_ok());
    }

    #[test]
    fn every_claim_is_classified_for_the_first_release_once() {
        let templates = eidola_attestation::load_from_str(
            eidola_app_core::trust_root::ATTESTATION_TEMPLATES_JSON,
        )
        .unwrap();
        let ids: std::collections::BTreeSet<&str> =
            templates.claims.keys().map(String::as_str).collect();
        let classified: std::collections::BTreeSet<&str> = eidola_attestation::STANDALONE_CLAIMS
            .iter()
            .chain(eidola_attestation::PREVIOUS_RELEASE_CLAIMS)
            .copied()
            .collect();
        assert_eq!(
            classified.len(),
            eidola_attestation::STANDALONE_CLAIMS.len()
                + eidola_attestation::PREVIOUS_RELEASE_CLAIMS.len(),
            "a claim is classified both ways"
        );
        assert_eq!(ids, classified);
        // A claim that substitutes the previous release is never made
        // without one.
        for (id, claim) in &templates.claims {
            if claim
                .sources
                .values()
                .any(|p| p.contains("previous_release"))
            {
                assert!(
                    !eidola_attestation::made_by_first_release(id).unwrap(),
                    "{id}"
                );
            }
        }
        assert!(eidola_attestation::made_by_first_release("an_unknown_claim").is_err());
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
