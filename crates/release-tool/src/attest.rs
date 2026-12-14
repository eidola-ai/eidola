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
//! anything is uploaded, so a release cannot be published in a shape every
//! client would refuse.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use eidola_app_core::trust_root;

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
    pub cosign_key: String,
    /// The attestant's ML-DSA-87 key file.
    pub ml_dsa_key: PathBuf,
    pub attestant_id: String,
    pub attestant_name: String,
    pub jurisdiction: String,
    /// Stop short of every act with an effect outside this machine:
    /// affirming, signing and uploading. What would have been signed is
    /// written under `target/attest-dry-run/<tag>/` instead.
    pub dry_run: bool,
}

pub fn run(args: Args) -> Result<()> {
    require_tool("gh")?;
    require_tool("cosign")?;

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
        println!("DRY RUN: nothing will be affirmed, signed or uploaded.");
    }
    let release = crate::release::identify(
        &args.repo,
        &args.tag,
        Some(&args.release_checkout.join("artifact-manifest.json")),
    )?;
    let git_commit = release.git_commit.clone();
    let previous = release.fields.previous_release.clone();
    let artifact_manifest_sha256 = release.manifest_sha256.clone();
    let privacy_guarantees_doc_sha256 = release.fields.privacy_guarantees_sha256.clone();
    println!();
    println!(
        "Confirm these commits are the ones `release-verify` showed. They are\n\
         recorded verbatim in the signed attestation."
    );

    // The templates this build carries are the ones the clients checking
    // this release embed: they re-render every claim from their own copy
    // and reject any mismatch.
    let templates = eidola_attestation::load_from_str(trust_root::ATTESTATION_TEMPLATES_JSON)
        .context("loading the attestation templates this build carries")?;
    // From the policy those clients hold to the one this release's own
    // clients embed, as its manifest records it.
    let transition = eidola_attestation::trust_shapes::ReleaseTransition {
        artifact_manifest_sha256: artifact_manifest_sha256.clone(),
        required_policy_sha256: trust_root::UPDATE_POLICY_SHA256.to_string(),
        installed_policy_sha256: release.fields.update_policy_sha256.clone(),
    };

    let spki_der = fetch_cosign_pubkey_spki_der(&args.cosign_key)?;
    let key_fingerprint_sha256 = sha256_hex(&spki_der);

    // Pre-flight: cosign would sign with any key it can reach, so refuse
    // anything but ECDSA P-384 here, by the same classification the updater
    // uses, before a release no client accepts can be published.
    let algorithm =
        eidola_app_core::updater::human_attestation::classify_attestant_spki_algorithm(&spki_der)
            .with_context(|| format!("the public key for `--cosign-key {}`", args.cosign_key))?;
    if algorithm != eidola_app_core::updater::human_attestation::AttestantKeyAlgorithm::EcdsaP384 {
        bail!(
            "`--cosign-key {}` is {}, but the cosign-signed half of an attestant is ECDSA-P384",
            args.cosign_key,
            algorithm.name()
        );
    }
    println!();
    println!("  ECDSA-P384 attestant key, sha256 SPKI fingerprint: {key_fingerprint_sha256}");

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
    let ml_dsa_file = fs::read_to_string(&args.ml_dsa_key)
        .with_context(|| format!("reading {}", args.ml_dsa_key.display()))?;
    if crate::ml_dsa_key::public_key(&ml_dsa_file)? != attestant.ml_dsa_87_spki_der() {
        bail!(
            "{} is not the ML-DSA-87 key pinned beside ECDSA-P384 key `{key_fingerprint_sha256}` \
             (pinned ML-DSA-87 fingerprint `{}`)",
            args.ml_dsa_key.display(),
            attestant.ml_dsa_87_fingerprint()
        );
    }
    let ml_dsa = crate::ml_dsa_key::unseal_interactively(&args.ml_dsa_key)?;
    if ml_dsa.spki_der() != attestant.ml_dsa_87_spki_der() {
        bail!(
            "{} unsealed to a key other than the pinned one",
            args.ml_dsa_key.display()
        );
    }
    println!(
        "  ML-DSA-87 attestant key, sha256 SPKI fingerprint: {}",
        attestant.ml_dsa_87_fingerprint()
    );

    let attested_at = rfc3339_seconds_utc(time::OffsetDateTime::now_utc())?;

    // Build the bare attestation skeleton. We splice in attestant_statement
    // + claims after the engineer affirms them.
    const ATTESTATION_SCHEMA: u32 = 1;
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
    if let Some(previous) = &previous {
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
        // The first release has no previous release, so it makes no claim
        // that speaks of one.
        if previous.is_none() && !eidola_attestation::made_by_first_release(claim_id)? {
            println!();
            println!("=== Claim: {claim_id} ===");
            println!("    (not made: {} has no previous release)", args.tag);
            continue;
        }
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
    let attestation_ml_dsa_filename = format!("attestation-{}.ml-dsa-87.sig", args.attestant_id);

    let tmp = tempfile::tempdir().context("creating tempdir")?;
    let attestation_path = tmp.path().join(&attestation_filename);
    let bundle_path = tmp.path().join(&bundle_filename);
    let attestation_ml_dsa_path = tmp.path().join(&attestation_ml_dsa_filename);

    // Pretty-printed canonical form with a trailing newline. The signature
    // is over these exact bytes; the verifier downloads these bytes and
    // re-hashes them, so any drift breaks verification.
    let serialized = serde_json::to_string_pretty(&attestation)? + "\n";
    fs::write(&attestation_path, serialized.as_bytes())
        .with_context(|| format!("writing {}", attestation_path.display()))?;

    // Held to what the clients checking this release will hold it to before
    // anything is signed. The release index carries what an attestation
    // binds to; publish fills in the rest, which this check never reads.
    let index = eidola_attestation::ReleaseIndex {
        schema_version: eidola_attestation::update_policy::RELEASE_SCHEMA,
        version: release_version.clone(),
        git_commit: git_commit.clone(),
        git_tag: args.tag.clone(),
        released_at: attested_at.clone(),
        previous_release: previous.clone(),
        artifact_manifest: eidola_attestation::trust_shapes::ArtifactManifestRef {
            url: String::new(),
            sigstore_bundle_url: String::new(),
        },
        human_attestations: Vec::new(),
        transition: Some(transition.clone()),
        release_signatures: None,
        artifacts: None,
        apple_signature_bundle: None,
        apple_shipped_artifact: None,
    };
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
        println!();
        println!("=== Signing (ECDSA-P384 via cosign, logged in Rekor; ML-DSA-87) ===");
        sign_both(
            &args.cosign_key,
            &ml_dsa,
            &attestant,
            serialized.as_bytes(),
            eidola_attestation::attestant_keys::ATTESTATION_CONTEXT,
            &attestation_path,
            &bundle_path,
            &attestation_ml_dsa_path,
        )?;

        println!();
        println!("=== Uploading the attestation and its signatures to the release ===");
        crate::github::upload(
            &args.repo,
            &args.tag,
            &[&attestation_path, &bundle_path, &attestation_ml_dsa_path],
        )?;
    }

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
    let statement = eidola_attestation::update_policy::statement(
        &eidola_attestation::update_policy::StatementFields {
            schema_version: eidola_attestation::update_policy::RELEASE_SCHEMA,
            version: &release_version,
            git_tag: &args.tag,
            git_commit: &git_commit,
            previous_release: &previous,
            transition: &transition,
        },
    )?;
    let signature_name = format!("release-{}.bundle.json", args.attestant_id);
    let ml_dsa_signature_name = format!("release-{}.ml-dsa-87.sig", args.attestant_id);
    let statement_path = tmp.path().join("release-statement.json");
    let signature_path = tmp.path().join(&signature_name);
    let ml_dsa_signature_path = tmp.path().join(&ml_dsa_signature_name);
    fs::write(&statement_path, &statement)?;
    println!();
    println!("=== Release transition ===");
    match &previous {
        Some(p) => println!("  predecessor: v{}", p.version),
        None => println!("  predecessor: none"),
    }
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
        sign_both(
            &args.cosign_key,
            &ml_dsa,
            &attestant,
            &statement,
            eidola_attestation::attestant_keys::RELEASE_STATEMENT_CONTEXT,
            &statement_path,
            &signature_path,
            &ml_dsa_signature_path,
        )?;
        crate::github::upload(
            &args.repo,
            &args.tag,
            &[&signature_path, &ml_dsa_signature_path],
        )?;
    }

    if args.dry_run {
        let out = args
            .release_checkout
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
            "Dry run of {} complete: nothing was signed or uploaded. What would have been \
             signed is in {}.",
            args.tag,
            out.display()
        );
        return Ok(());
    }

    println!();
    println!(
        "{} attested by {}. It reaches clients once `release-tool publish {}` has collected \
         enough attestations and published release.json.",
        args.tag, args.attestant_id, args.tag
    );
    Ok(())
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
/// --key <ref>` and return the PKIX SubjectPublicKeyInfo DER bytes, which
/// callers classify and match against the pinned attestants.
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
/// Sigstore Bundle v0.3 to `bundle_path`. cosign handles hashing the blob
/// (SHA-384 for a P-384 key), the signature, Rekor upload, and bundle
/// serialization in one shot. `--yes` skips the confirmation prompt; the engineer has
/// already affirmed every claim before we get here.
///
/// For a `pkcs11:` key, `COSIGN_PKCS11_IGNORE_CERTIFICATE` keeps cosign from
/// embedding the token's self-signed slot certificate: the verifier pins the
/// attestant's public key and accepts only a bundle whose verification
/// material is that key, not a certificate.
fn cosign_sign_blob(cosign_key: &str, attestation_path: &Path, bundle_path: &Path) -> Result<()> {
    let mut cosign = Command::new("cosign");
    if cosign_key.starts_with("pkcs11:") {
        cosign.env("COSIGN_PKCS11_IGNORE_CERTIFICATE", "1");
    }
    let status = cosign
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

/// Sign `statement` (already written at `statement_path`) with both of an
/// attestant's keys, and verify the pair before it can be published exactly
/// as every client will: the cosign bundle (P-384 over SHA-384 of exactly
/// these bytes, logged in a Rekor the embedded trust root pins, in the shape
/// the updater reads) and the ML-DSA-87 signature under `context`.
#[allow(clippy::too_many_arguments)]
fn sign_both(
    cosign_key: &str,
    ml_dsa: &crate::ml_dsa_key::MlDsaSigner,
    attestant: &eidola_attestation::attestant_keys::AttestantKeys,
    statement: &[u8],
    context: &[u8],
    statement_path: &Path,
    bundle_path: &Path,
    ml_dsa_path: &Path,
) -> Result<()> {
    if fs::read(statement_path)? != statement {
        bail!("{} changed before signing", statement_path.display());
    }
    cosign_sign_blob(cosign_key, statement_path, bundle_path)?;
    let signature = ml_dsa.sign(statement, context)?;
    let bundle = fs::read(bundle_path)?;
    let trust = eidola_app_core::updater::trust::load()?;
    let (_, log_index) = eidola_app_core::updater::human_attestation::verify_signed_blob(
        statement,
        &bundle,
        &signature,
        context,
        &trust,
        std::slice::from_ref(attestant),
    )
    .context(
        "the new signatures do not verify as clients will verify them. cosign must sign a \
         P-384 key over SHA-384 (cosign v3 does; v2 signs SHA-256) and log a hashedrekord \
         0.0.1 entry with an inclusion promise",
    )?;
    println!("  ✓ ECDSA-P384 signature, rekor log_index = {log_index}");
    println!("      https://search.sigstore.dev/?logIndex={log_index}");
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

/// `t` in UTC as RFC 3339 to whole seconds, with a `Z` offset
/// (`2026-11-20T09:41:07Z`): the form `attested_at` is written in.
pub(crate) fn rfc3339_seconds_utc(t: time::OffsetDateTime) -> Result<String> {
    let t = t.to_offset(time::UtcOffset::UTC).replace_nanosecond(0)?;
    Ok(t.format(&time::format_description::well_known::Rfc3339)?)
}

#[cfg(test)]
mod tests {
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
