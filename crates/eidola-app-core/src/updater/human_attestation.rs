//! Verify a human-signed release attestation.
//!
//! An attestant holds two keys (`eidola_attestation::attestant_keys`) and
//! signs every statement with both:
//!
//! - an ECDSA P-384 hardware key, through `cosign sign-blob --key …`, which
//!   signs `sha384(statement)`, posts a `hashedrekord` v0.0.1 entry to
//!   Sigstore Rekor and writes a **Sigstore Bundle v0.3** beside it;
//! - an ML-DSA-87 key, in process, as a detached signature over the
//!   statement under a context naming the statement's kind. Rekor cannot
//!   log it, so only the P-384 signature is publicly logged.
//!
//! This module reads both, walks every cryptographic binding, and returns
//! the verified facts.
//!
//! The bundle is structurally identical to the CI bundle (cosign
//! produces both) with one difference: the human path carries
//! `verificationMaterial.publicKey` (a hint plus the actual PEM PKIX
//! pubkey embedded in the rekor body) instead of
//! `verificationMaterial.certificate` (a Fulcio leaf cert). Trust is
//! anchored by the pinned attestant keys rather than by a Fulcio chain +
//! OIDC identity match.
//!
//! Pipeline (one signed statement):
//!
//! 1. **Bundle parse.** Deserialize as
//!    [`super::sigstore_bundle::CosignBundle`]; require `mediaType` to
//!    start with `application/vnd.dev.sigstore.bundle` and exactly one
//!    tlog entry; require the `publicKey` arm of `verificationMaterial`
//!    (not `certificate`).
//! 2. **Body parse.** Base64-decode the tlog entry's `canonicalizedBody`
//!    into the canonical hashedrekord JSON; require `kind=hashedrekord`,
//!    `apiVersion=0.0.1`.
//! 3. **Signer.** Decode `body.signature.publicKey.content` (PEM PKIX
//!    SubjectPublicKeyInfo); require an ECDSA P-384 key that is the P-384
//!    half of a pinned attestant. The bundle's `publicKey.hint` is
//!    producer-defined and not cross-checked.
//! 4. **Digest binding.** `messageSignature.messageDigest` must be
//!    `SHA2_384` of the statement, the body's `data.hash` must be `sha384`
//!    of it, and the body's `signature.content` must equal the bundle's
//!    `messageSignature.signature`.
//! 5. **Signatures.** The P-384 signature over `sha384(statement)`, then
//!    the detached ML-DSA-87 signature under the same attestant's pinned
//!    ML-DSA-87 key.
//! 6. **SET verify.** Reconstruct the canonical JSON
//!    `{"body":"<b64>","integratedTime":N,"logID":"<hex>","logIndex":N}`,
//!    select the pinned Rekor key by `logID`, and verify the SET signature
//!    against it. Shared with the CI path —
//!    see [`super::rekor_verify::verify_set_and_inclusion`].
//! 7. **Merkle inclusion proof.** RFC 6962 walk via
//!    [`super::merkle`]; recomputed root must equal `rootHash`. Shared
//!    with the CI path via [`super::rekor_verify`].
//!
//! See also the known gap in `docs/gaps.md` on Rekor
//! checkpoint signature verification (same caveat as the CI side).

use eidola_attestation::attestant_keys::{ATTESTATION_CONTEXT, AttestantKeys};
use serde::Deserialize;
use sha2::{Digest, Sha384};

use crate::error::AppError;
use crate::trust_root;

use super::rekor_verify;
use super::sigstore_bundle::CosignBundle;
use super::trust::TrustedRoot;
use super::{ReleaseIndex, VerifiedAttestation, VerifiedClaim};

// Re-export the attestant-key classifier so external callers (notably
// `release-tool`) can check a candidate signing key against the same
// algorithms the updater verifies — so a release can't be published in a
// shape the updater would later refuse.
pub use rekor_verify::{AttestantKeyAlgorithm, classify_attestant_spki_algorithm};

/// Verify a single human attestation end-to-end against this build's
/// pinned attestants: both signatures, the Rekor inclusion proof, the
/// structural cross-checks against the release index, and the
/// character-exact equality of every signed claim against its pinned
/// template rendering.
pub fn verify_human_attestation(
    attestation_bytes: &[u8],
    bundle_bytes: &[u8],
    ml_dsa_87_signature: &[u8],
    release: &ReleaseIndex,
    trust: &TrustedRoot,
) -> Result<VerifiedAttestation, AppError> {
    verify_human_attestation_with(
        attestation_bytes,
        bundle_bytes,
        ml_dsa_87_signature,
        release,
        trust,
        &trust_root::trusted_attestants(),
    )
}

/// [`verify_human_attestation`] against an explicit set of attestants.
/// Production passes the embedded set (through
/// [`super::ReleasePins::embedded`]); a test passes throwaway keys, and
/// everything else — signatures, Rekor, templates — runs unchanged.
pub fn verify_human_attestation_with(
    attestation_bytes: &[u8],
    bundle_bytes: &[u8],
    ml_dsa_87_signature: &[u8],
    release: &ReleaseIndex,
    trust: &TrustedRoot,
    attestants: &[AttestantKeys],
) -> Result<VerifiedAttestation, AppError> {
    let (signer, log_index) = verify_signed_blob(
        attestation_bytes,
        bundle_bytes,
        ml_dsa_87_signature,
        ATTESTATION_CONTEXT,
        trust,
        attestants,
    )?;
    verify_attestation_content(
        attestation_bytes,
        release,
        &signer.ecdsa_p384_fingerprint(),
        log_index,
        trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS,
    )
}

/// Check an attestation document as clients check it, short of its
/// signatures: the schema version, its binding to `release`, and every
/// claim against the pinned templates, including that a chain's first
/// release makes exactly the claims that hold without a previous release.
/// `release-tool attest` runs it on the document before anything is
/// signed, in a dry run too, so a document clients would refuse is never
/// signed or uploaded.
pub fn check_attestation_content(
    attestation_bytes: &[u8],
    release: &ReleaseIndex,
    fingerprint_hex: &str,
) -> Result<(), AppError> {
    verify_attestation_content(
        attestation_bytes,
        release,
        fingerprint_hex,
        0,
        trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS,
    )
    .map(drop)
}

/// Verify one attestant's two signatures over `statement`: the Sigstore
/// bundle of its P-384 signature, including Rekor binding, and its detached
/// ML-DSA-87 signature under `context`. Shared by attestation prose and the
/// release transition statement, and by `release-tool` to check what it is
/// about to publish. Returns the attestant who signed and the Rekor log
/// index.
pub fn verify_signed_blob<'a>(
    statement: &[u8],
    bundle_bytes: &[u8],
    ml_dsa_87_signature: &[u8],
    context: &[u8],
    trust: &TrustedRoot,
    attestants: &'a [AttestantKeys],
) -> Result<(&'a AttestantKeys, u64), AppError> {
    let statement_sha384: [u8; 48] = Sha384::digest(statement).into();

    // ── 1. Bundle parse (Sigstore Bundle v0.3) ──────────────────────
    let bundle: CosignBundle =
        serde_json::from_slice(bundle_bytes).map_err(|e| AppError::Update {
            message: format!("parsing attestation bundle JSON: {e}"),
        })?;
    if !bundle
        .media_type
        .starts_with("application/vnd.dev.sigstore.bundle")
    {
        return Err(AppError::Update {
            message: format!(
                "attestation bundle has unexpected mediaType `{}` (expected \
                 `application/vnd.dev.sigstore.bundle.*`)",
                bundle.media_type
            ),
        });
    }
    let vm = &bundle.verification_material;
    if vm.tlog_entries.len() != 1 {
        return Err(AppError::Update {
            message: format!(
                "attestation bundle has {} tlog entries, expected exactly 1",
                vm.tlog_entries.len()
            ),
        });
    }
    let entry = &vm.tlog_entries[0];

    // Human attestations use the `publicKey` arm of the `verificationMaterial`
    // oneof (vs. CI's `certificate`). Fail loudly on a CI-shaped bundle
    // arriving here — that's a mismatched-verifier bug. Only the arm's
    // presence is required: identity is anchored by the SPKI embedded in
    // the rekor body (step 3).
    if vm.public_key.is_none() {
        return Err(AppError::Update {
            message: "attestation bundle has no `verificationMaterial.publicKey` — \
                      human attestations carry the publicKey arm, not a Fulcio cert"
                .into(),
        });
    }
    if vm.certificate.is_some() {
        return Err(AppError::Update {
            message: "attestation bundle carries both `publicKey` and `certificate` in \
                      `verificationMaterial`; the protobuf `oneof content` requires exactly one"
                .into(),
        });
    }
    let msg_sig = bundle
        .message_signature
        .as_ref()
        .ok_or_else(|| AppError::Update {
            message: "attestation bundle has no `messageSignature` — human attestations carry the \
                  raw signature bytes there"
                .into(),
        })?;
    let signature_bytes = base64_std_decode(&msg_sig.signature, "messageSignature.signature")?;

    // ── 2. Body parse ────────────────────────────────────────────────
    let body_bytes = base64_std_decode(&entry.canonicalized_body, "tlog canonicalizedBody")?;
    let body: HashedRekordBody =
        serde_json::from_slice(&body_bytes).map_err(|e| AppError::Update {
            message: format!("parsing rekor entry body as hashedrekord: {e}"),
        })?;
    if body.kind != "hashedrekord" || body.api_version != "0.0.1" {
        return Err(AppError::Update {
            message: format!(
                "attestation rekor entry has unsupported kind/apiVersion (`{}` / `{}`); expected hashedrekord 0.0.1",
                body.kind, body.api_version
            ),
        });
    }

    // ── 3. Signer: a pinned attestant's P-384 key ────────────────────
    let pubkey_pem_bytes = base64_std_decode(
        &body.spec.signature.public_key.content,
        "attestation rekor publicKey.content",
    )?;
    let spki_der = pem_public_key_to_spki_der(&pubkey_pem_bytes)?;
    if classify_attestant_spki_algorithm(&spki_der)? != AttestantKeyAlgorithm::EcdsaP384 {
        return Err(AppError::Update {
            message: "the logged attestant key is not ECDSA-P384; the Sigstore leg of an \
                      attestant signature is the attestant's P-384 key"
                .into(),
        });
    }
    let signer = attestants
        .iter()
        .find(|a| a.ecdsa_p384_spki_der() == spki_der.as_slice())
        .ok_or_else(|| AppError::Update {
            message: format!(
                "signed by the ECDSA-P384 key with fingerprint `{}` (sha256 of PKIX \
                 SubjectPublicKeyInfo DER), which is NOT a trusted attestant key in this \
                 client — the signer is not authorized for this release line",
                hex_encode(&sha2::Sha256::digest(&spki_der))
            ),
        })?;

    // ── 4. Digest binding (SHA-384 throughout) ───────────────────────
    if msg_sig.message_digest.algorithm != "SHA2_384" {
        return Err(AppError::Update {
            message: format!(
                "attestation bundle messageDigest.algorithm is `{}`; attestant P-384 \
                 signatures are over SHA2_384",
                msg_sig.message_digest.algorithm
            ),
        });
    }
    let claimed_digest = base64_std_decode(&msg_sig.message_digest.digest, "messageDigest.digest")?;
    if claimed_digest != statement_sha384 {
        return Err(AppError::Update {
            message: "the signed statement's sha384 does not match the bundle's messageDigest \
                      — the wrong statement or bundle file was downloaded"
                .into(),
        });
    }
    if body.spec.data.hash.algorithm != "sha384" {
        return Err(AppError::Update {
            message: format!(
                "attestation rekor body hash algorithm is `{}`, expected `sha384`",
                body.spec.data.hash.algorithm
            ),
        });
    }
    let body_hash_bytes = hex_decode(&body.spec.data.hash.value).map_err(|e| AppError::Update {
        message: format!("hex-decoding attestation rekor body hash: {e}"),
    })?;
    if body_hash_bytes != statement_sha384 {
        return Err(AppError::Update {
            message: "attestation rekor body hash does not equal sha384(statement) — the \
                      tlog entry is about a different file"
                .into(),
        });
    }
    // The body's signature.content must equal the bundle's messageSignature
    // bytes — defends against a bundle that points at a tlog entry for some
    // other signing event.
    let body_sig_bytes = base64_std_decode(
        &body.spec.signature.content,
        "attestation rekor signature.content",
    )?;
    if body_sig_bytes != signature_bytes {
        return Err(AppError::Update {
            message:
                "attestation rekor body signature.content ≠ bundle messageSignature.signature \
                      — the tlog entry is about a different signing"
                    .into(),
        });
    }

    // ── 5. Both signatures ───────────────────────────────────────────
    signer
        .verify_ecdsa_p384_sha384(statement, &signature_bytes)
        .map_err(|e| AppError::Update {
            message: format!("attestant {e}"),
        })?;
    signer
        .verify_ml_dsa_87(statement, context, ml_dsa_87_signature)
        .map_err(|e| AppError::Update {
            message: format!(
                "attestant {e} under the ML-DSA-87 key paired with ECDSA-P384 key `{}`",
                signer.ecdsa_p384_fingerprint()
            ),
        })?;

    // ── 6 + 7. Shared SET + Merkle inclusion. ────────────────────────
    let log_id_bytes = base64_std_decode(&entry.log_id.key_id, "tlogEntry.logId.keyId")?;
    let log_id: [u8; 32] = log_id_bytes
        .as_slice()
        .try_into()
        .map_err(|_| AppError::Update {
            message: format!(
                "tlogEntry.logId.keyId is {} bytes, expected 32 (sha256)",
                log_id_bytes.len()
            ),
        })?;
    let log_index: u64 = entry.log_index.parse().map_err(|e| AppError::Update {
        message: format!(
            "tlogEntry.logIndex `{}` is not a valid u64: {e}",
            entry.log_index
        ),
    })?;
    let integrated_time: i64 = entry
        .integrated_time
        .parse()
        .map_err(|e| AppError::Update {
            message: format!(
                "tlogEntry.integratedTime `{}` is not a valid i64: {e}",
                entry.integrated_time
            ),
        })?;
    let inclusion_promise = entry
        .inclusion_promise
        .as_ref()
        .ok_or_else(|| AppError::Update {
            message: "tlog entry missing inclusionPromise (SignedEntryTimestamp) — required for \
                  transparency-log binding"
                .into(),
        })?;
    let set_bytes = base64_std_decode(
        &inclusion_promise.signed_entry_timestamp,
        "inclusionPromise.signedEntryTimestamp",
    )?;
    let inclusion_proof = entry
        .inclusion_proof
        .as_ref()
        .ok_or_else(|| AppError::Update {
            message: "tlog entry missing inclusionProof — required to bind the entry to a public \
                  log root"
                .into(),
        })?;
    let root_hash_bytes = base64_std_decode(&inclusion_proof.root_hash, "inclusionProof.rootHash")?;
    let root_hash: [u8; 32] =
        root_hash_bytes
            .as_slice()
            .try_into()
            .map_err(|_| AppError::Update {
                message: format!(
                    "inclusionProof.rootHash is {} bytes, expected 32",
                    root_hash_bytes.len()
                ),
            })?;
    let proof_leaf_index: u64 =
        inclusion_proof
            .log_index
            .parse()
            .map_err(|e| AppError::Update {
                message: format!(
                    "inclusionProof.logIndex `{}` is not a valid u64: {e}",
                    inclusion_proof.log_index
                ),
            })?;
    let tree_size: u64 = inclusion_proof
        .tree_size
        .parse()
        .map_err(|e| AppError::Update {
            message: format!(
                "inclusionProof.treeSize `{}` is not a valid u64: {e}",
                inclusion_proof.tree_size
            ),
        })?;
    let proof_hashes: Vec<[u8; 32]> = inclusion_proof
        .hashes
        .iter()
        .map(|h| {
            let decoded = base64_std_decode(h, "inclusionProof.hashes[]")?;
            decoded.as_slice().try_into().map_err(|_| AppError::Update {
                message: format!(
                    "inclusionProof.hashes[] entry is {} bytes, expected 32",
                    decoded.len()
                ),
            })
        })
        .collect::<Result<_, AppError>>()?;
    rekor_verify::verify_set_and_inclusion(
        &body_bytes,
        &entry.canonicalized_body,
        &set_bytes,
        integrated_time,
        log_index,
        &log_id,
        &root_hash,
        &proof_hashes,
        tree_size,
        proof_leaf_index,
        &trust.rekor_keys,
    )?;

    Ok((signer, log_index))
}

/// Parse the attestation prose, cross-check its top-level fields
/// against the release index, and verify every signed claim is the
/// character-for-character rendering of its pinned template (with
/// declared `cross_checks` resolving to the corresponding `release.x.y`
/// values).
///
/// `supported_schema_versions` is the set this client will read. It is a
/// parameter rather than a direct read of the pinned constant so the
/// rotation itself is testable: the whole point of accepting a schema one
/// release before signing it is that a client pinned to the older set
/// *refuses* the newer document, and a refusal nothing can exercise is a
/// documented intention rather than an enforced one.
fn verify_attestation_content(
    attestation_bytes: &[u8],
    release: &ReleaseIndex,
    fingerprint_hex: &str,
    rekor_log_index: u64,
    supported_schema_versions: &[u32],
) -> Result<VerifiedAttestation, AppError> {
    let attestation: serde_json::Value =
        serde_json::from_slice(attestation_bytes).map_err(|e| AppError::Update {
            message: format!("parsing attestation JSON: {e}"),
        })?;
    let prose: AttestationProse =
        serde_json::from_slice(attestation_bytes).map_err(|e| AppError::Update {
            message: format!("attestation JSON does not match schema: {e}"),
        })?;

    // Schema-version gate.
    if !supported_schema_versions.contains(&prose.schema_version) {
        return Err(AppError::Update {
            message: format!(
                "attestation schema_version {} not in supported set {:?}",
                prose.schema_version, supported_schema_versions,
            ),
        });
    }

    // Attestant pubkey fingerprint must match what we observed in the
    // signature — defends against an attestation file that names a
    // different attestant than the actual signer.
    if !prose
        .attestant
        .key_fingerprint_sha256
        .eq_ignore_ascii_case(fingerprint_hex)
    {
        return Err(AppError::Update {
            message: format!(
                "attestation says key_fingerprint_sha256=`{}` but the actual signing key has \
                 fingerprint `{}`",
                prose.attestant.key_fingerprint_sha256, fingerprint_hex
            ),
        });
    }

    // Top-level binding: attestation must pertain to *this* release.
    if prose.release_version != release.version {
        return Err(AppError::Update {
            message: format!(
                "attestation release_version `{}` ≠ release.version `{}`",
                prose.release_version, release.version
            ),
        });
    }
    if !prose.git_commit.eq_ignore_ascii_case(&release.git_commit) {
        return Err(AppError::Update {
            message: format!(
                "attestation git_commit `{}` ≠ release.git_commit `{}`",
                prose.git_commit, release.git_commit
            ),
        });
    }
    match (
        prose.previous_release_git_commit.as_deref(),
        release.previous_release.as_ref(),
    ) {
        (Some(a), Some(r)) if !a.eq_ignore_ascii_case(&r.git_commit) => {
            return Err(AppError::Update {
                message: format!(
                    "attestation previous_release_git_commit `{a}` ≠ release.previous_release.git_commit `{}`",
                    r.git_commit
                ),
            });
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(AppError::Update {
                message: "attestation and release disagree on whether a `previous_release` exists"
                    .into(),
            });
        }
        _ => {}
    }

    // Load pinned templates from build-time-embedded JSON, render each,
    // and require character-exact match with the signed statement.
    let templates = eidola_attestation::load_from_str(trust_root::ATTESTATION_TEMPLATES_JSON)
        .map_err(|e| AppError::Update {
            message: format!("loading pinned attestation templates: {e}"),
        })?;

    let release_json: serde_json::Value = serde_json::to_value(SerializableRelease::from(release))
        .map_err(|e| AppError::Update {
            message: format!("serializing ReleaseIndex for cross-check roots: {e}"),
        })?;
    let mut roots: std::collections::BTreeMap<&str, &serde_json::Value> =
        std::collections::BTreeMap::new();
    roots.insert("attestation", &attestation);
    roots.insert("release", &release_json);

    // attestant_statement preamble.
    let (rendered_preamble, _) = eidola_attestation::render(
        &templates.attestant_statement_template.template,
        &templates.attestant_statement_template.sources,
        &roots,
    )
    .map_err(|e| AppError::Update {
        message: format!("rendering attestant_statement_template: {e}"),
    })?;
    if rendered_preamble != prose.attestant_statement {
        return Err(AppError::Update {
            message: "signed attestant_statement does not equal the rendered template — \
                 either the templates have drifted or the attestation prose was tampered with"
                .into(),
        });
    }

    // Each claim. The first release of a chain has no previous release, so
    // its attestation makes exactly the claims that hold without one; every
    // other release's makes them all. Clients refuse a release without a
    // predecessor before verifying it (`check_continuity`), so only
    // `release-tool publish` reaches the first-release case.
    let first_release = release.previous_release.is_none();
    let mut withheld = Vec::new();
    let mut verified_claims: Vec<VerifiedClaim> = Vec::with_capacity(templates.claims.len());
    for (claim_id, claim_template) in &templates.claims {
        if first_release {
            let made = eidola_attestation::made_by_first_release(claim_id).map_err(|e| {
                AppError::Update {
                    message: format!("pinned attestation templates: {e}"),
                }
            })?;
            if !made {
                if prose.claims.contains_key(claim_id) {
                    return Err(AppError::Update {
                        message: format!(
                            "attestation of the first release of a chain makes claim \
                             `{claim_id}`, which speaks of a previous release"
                        ),
                    });
                }
                continue;
            }
        }
        let signed_claim = prose.claims.get(claim_id).ok_or_else(|| AppError::Update {
            message: format!(
                "attestation missing required claim `{claim_id}` (pinned by the template manifest)"
            ),
        })?;

        let (rendered, values) =
            eidola_attestation::render(&claim_template.template, &claim_template.sources, &roots)
                .map_err(|e| AppError::Update {
                message: format!("rendering claim `{claim_id}`: {e}"),
            })?;

        // Serde also accepts structs encoded as positional arrays. Signed
        // answers must be objects with an unambiguous field naming the answer.
        if !attestation["claims"][claim_id].is_object() {
            return Err(AppError::Update {
                message: format!("claim `{claim_id}` must be an object"),
            });
        }
        let signed_claim = match signed_claim {
            SignedClaim::Affirmed(affirmed) => affirmed,
            SignedClaim::Withheld(answer) => {
                if prose.schema_version != eidola_attestation::update_policy::ATTESTATION_SCHEMA
                    || release.schema_version != eidola_attestation::update_policy::RELEASE_SCHEMA
                {
                    return Err(AppError::Update {
                        message: format!(
                            "withheld claim `{claim_id}` requires the signed inventory schema"
                        ),
                    });
                }
                let explanation = match answer {
                    Reservation::Explanation(text) => {
                        eidola_attestation::update_policy::check_text(text, 2048).map_err(|e| {
                            AppError::Update {
                                message: format!("invalid explanation for `{claim_id}`: {e}"),
                            }
                        })?;
                        Some(text.clone())
                    }
                    Reservation::Withheld(true) => None,
                    Reservation::Withheld(false) => {
                        return Err(AppError::Update {
                            message: format!(
                                "claim `{claim_id}` must explicitly affirm or withhold"
                            ),
                        });
                    }
                };
                withheld.push(super::WithheldClaim {
                    claim_id: claim_id.clone(),
                    statement: rendered,
                    explanation,
                });
                continue;
            }
        };
        if rendered != signed_claim.statement {
            return Err(AppError::Update {
                message: format!("signed claim `{claim_id}` does not equal its rendered template"),
            });
        }

        // Cross-checks: for each declared mapping, the resolved
        // substitution value (taken from the *attestation* roots) must
        // also equal what's at the corresponding release path.
        for (placeholder, release_path) in &claim_template.cross_checks {
            let attestation_value = values.get(placeholder).ok_or_else(|| AppError::Update {
                message: format!(
                    "claim `{claim_id}` cross_check refers to placeholder `{placeholder}` \
                         that the template doesn't use"
                ),
            })?;
            let release_value = eidola_attestation::resolve_dotted_path(release_path, &roots)
                .map_err(|e| AppError::Update {
                    message: format!(
                        "claim `{claim_id}` cross_check `{placeholder}` → `{release_path}`: {e}"
                    ),
                })?;
            if *attestation_value != release_value {
                return Err(AppError::Update {
                    message: format!(
                        "claim `{claim_id}` cross_check `{placeholder}`: attestation value `{}` \
                         ≠ release[{release_path}] `{}`",
                        attestation_value, release_value
                    ),
                });
            }
        }

        // If the signed claim carries a `fields` object, every (key, value)
        // must equal what we resolved. Catches a coerced engineer who
        // copies a different `fields` value than the rendered statement.
        if let Some(fields) = &signed_claim.fields {
            for (k, v) in fields {
                let resolved = values.get(k).ok_or_else(|| AppError::Update {
                    message: format!(
                        "claim `{claim_id}` declares field `{k}` that the template doesn't use"
                    ),
                })?;
                if v != resolved {
                    return Err(AppError::Update {
                        message: format!(
                            "claim `{claim_id}` field `{k}` value `{v}` ≠ resolved `{resolved}`"
                        ),
                    });
                }
            }
            // Every substituted placeholder must be present in `fields`.
            for k in values.keys() {
                if !fields.contains_key(k) {
                    return Err(AppError::Update {
                        message: format!(
                            "claim `{claim_id}` is missing `fields.{k}` (the template substitutes it)"
                        ),
                    });
                }
            }
        }

        verified_claims.push(VerifiedClaim {
            claim_id: claim_id.clone(),
            statement: rendered,
        });
    }

    if verified_claims.is_empty() {
        return Err(AppError::Update {
            message: "attestation affirms no claims".into(),
        });
    }
    if withheld.iter().any(|c| c.claim_id == "diff_reviewed")
        && verified_claims.iter().any(|c| {
            matches!(
                c.claim_id.as_str(),
                "code_delivers_guarantees" | "no_known_backdoor"
            )
        })
    {
        return Err(AppError::Update {
            message: "claims based on a withheld review cannot be affirmed".into(),
        });
    }
    // Sanity: attestation can't carry extra claims the template doesn't
    // know about — that's a coerced-extra-claim attack surface.
    for claim_id in prose.claims.keys() {
        if !templates.claims.contains_key(claim_id) {
            return Err(AppError::Update {
                message: format!(
                    "attestation carries claim `{claim_id}` that the pinned template manifest \
                     does not declare"
                ),
            });
        }
    }

    Ok(VerifiedAttestation {
        attestant_id: prose.attestant.id,
        attestant_name: prose.attestant.name,
        jurisdiction: prose.attestant.jurisdiction,
        artifact_manifest_sha256: prose.artifact_manifest_sha256,
        fingerprint_hex: fingerprint_hex.to_string(),
        rekor_log_index,
        attested_at: prose.attested_at,
        attestant_statement: prose.attestant_statement,
        claims: verified_claims,
        withheld,
        privacy_guarantees_doc_sha256: prose.privacy_guarantees_doc_sha256,
    })
}

// ---------------------------------------------------------------------------
// Attestation prose JSON shape — this struct is the source of truth.
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AttestationProse {
    schema_version: u32,
    release_version: String,
    git_commit: String,
    #[serde(default)]
    previous_release_git_commit: Option<String>,
    /// Surfaced on [`VerifiedAttestation`] so the updater can bind the
    /// attested hash to the manifest it actually fetched.
    artifact_manifest_sha256: String,
    /// Compared with the digest in the verified artifact manifest.
    privacy_guarantees_doc_sha256: String,
    attestant: AttestantBlock,
    attested_at: String,
    attestant_statement: String,
    #[serde(deserialize_with = "unique_answers")]
    claims: std::collections::BTreeMap<String, SignedClaim>,
}

// A second answer must never overwrite a reservation. Deserialize from the
// original signed bytes, before a JSON Value can collapse duplicate keys.
fn unique_answers<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<std::collections::BTreeMap<String, SignedClaim>, D::Error> {
    struct Answers;
    impl<'de> serde::de::Visitor<'de> for Answers {
        type Value = std::collections::BTreeMap<String, SignedClaim>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("one answer per claim")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut answers = Self::Value::new();
            while let Some((id, answer)) = map.next_entry()? {
                if answers.insert(id, answer).is_some() {
                    return Err(serde::de::Error::custom("duplicate claim"));
                }
            }
            Ok(answers)
        }
    }
    deserializer.deserialize_map(Answers)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AttestantBlock {
    id: String,
    name: String,
    key_fingerprint_sha256: String,
    jurisdiction: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(untagged)]
enum SignedClaim {
    Affirmed(AffirmedClaim),
    Withheld(Reservation),
}

// Keep the original schema-2 {"explanation":"…"} encoding. An externally
// tagged enum admits exactly one field, so a silent reservation must carry
// its own explicit marker. Neither an empty object nor null is an answer.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Reservation {
    Explanation(String),
    Withheld(bool),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AffirmedClaim {
    statement: String,
    #[serde(default)]
    fields: Option<std::collections::BTreeMap<String, String>>,
}

/// Side-channel shape used to project a [`ReleaseIndex`] into the JSON
/// roots the template renderer walks. Mirrors the on-disk release.json
/// keys so paths like `release.previous_release.git_commit` resolve.
#[derive(serde::Serialize)]
struct SerializableRelease<'a> {
    version: &'a str,
    git_commit: &'a str,
    git_tag: &'a str,
    released_at: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_release: Option<SerializablePrev<'a>>,
}

#[derive(serde::Serialize)]
struct SerializablePrev<'a> {
    version: &'a str,
    git_commit: &'a str,
}

impl<'a> From<&'a ReleaseIndex> for SerializableRelease<'a> {
    fn from(r: &'a ReleaseIndex) -> Self {
        SerializableRelease {
            version: &r.version,
            git_commit: &r.git_commit,
            git_tag: &r.git_tag,
            released_at: &r.released_at,
            previous_release: r.previous_release.as_ref().map(|p| SerializablePrev {
                version: &p.version,
                git_commit: &p.git_commit,
            }),
        }
    }
}

/// Decode a single `-----BEGIN PUBLIC KEY-----` PEM block to its inner
/// PKIX SubjectPublicKeyInfo DER bytes. Tolerant of leading / trailing
/// whitespace; rejects any other PEM type or content outside the
/// expected markers.
fn pem_public_key_to_spki_der(pem_bytes: &[u8]) -> Result<Vec<u8>, AppError> {
    use base64::Engine;
    let pem = std::str::from_utf8(pem_bytes).map_err(|e| AppError::Update {
        message: format!("attestation rekor publicKey.content is not UTF-8 PEM: {e}"),
    })?;
    let trimmed = pem.trim();
    let body = trimmed
        .strip_prefix("-----BEGIN PUBLIC KEY-----")
        .and_then(|s| s.strip_suffix("-----END PUBLIC KEY-----"))
        .ok_or_else(|| AppError::Update {
            message:
                "attestation rekor publicKey.content missing `-----BEGIN PUBLIC KEY-----` markers \
                 — expected PEM PKIX SubjectPublicKeyInfo (cosign sign-blob output), not a cert \
                 or other key format"
                    .into(),
        })?
        .trim();
    let stripped: String = body.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD
        .decode(stripped.as_bytes())
        .map_err(|e| AppError::Update {
            message: format!("base64-decoding PEM PUBLIC KEY body: {e}"),
        })
}

// ---------------------------------------------------------------------------
// `hashedrekord` v0.0.1 body shape (same kind as the CI side, with the
// difference that `publicKey.content` is a PEM `-----BEGIN PUBLIC KEY-----`
// SPKI block here, vs. a PEM Fulcio certificate on the CI side).
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct HashedRekordBody {
    kind: String,
    #[serde(rename = "apiVersion")]
    api_version: String,
    spec: HashedRekordSpec,
}

#[derive(Deserialize)]
struct HashedRekordSpec {
    data: SpecData,
    signature: SpecSignature,
}

#[derive(Deserialize)]
struct SpecData {
    hash: SpecHash,
}

#[derive(Deserialize)]
struct SpecHash {
    algorithm: String,
    value: String,
}

#[derive(Deserialize)]
struct SpecSignature {
    /// Base64 of the raw ECDSA DER signature. Cross-checked against the bundle's
    /// `messageSignature.signature` so a malicious bundle can't point at
    /// a tlog entry for a different signing event.
    content: String,
    #[serde(rename = "publicKey")]
    public_key: SpecPublicKey,
}

#[derive(Deserialize)]
struct SpecPublicKey {
    content: String,
}

// ---------------------------------------------------------------------------
// Encoders / decoders
// ---------------------------------------------------------------------------

fn base64_std_decode(s: &str, field: &str) -> Result<Vec<u8>, AppError> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(s.as_bytes())
        .map_err(|e| AppError::Update {
            message: format!("base64-decoding `{field}`: {e}"),
        })
}

fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err(format!("hex string `{s}` has odd length"));
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pem_public_key_rejects_certificate_block() {
        // Rejects a PEM CERTIFICATE block (which the CI side uses) —
        // human attestations carry a `PUBLIC KEY` SPKI block.
        let pem = b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n";
        assert!(pem_public_key_to_spki_der(pem).is_err());
    }

    #[test]
    fn pem_public_key_decodes_real_p256_spki() {
        // A real ECDSA-P-256 PEM SPKI taken from a cosign generate-key-pair
        // output. Confirms the parser produces 91-byte DER (typical SPKI
        // length for P-256).
        let pem = b"-----BEGIN PUBLIC KEY-----\n\
                    MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEJsEXjtQe9u/kRQ006UUEXIt4aY7u\n\
                    JI4fqwrk1qBM9GyGPqZYJrflz/dWImo3wdF17ZG3kmfSe/rCiQKL3x/unQ==\n\
                    -----END PUBLIC KEY-----\n";
        let der = pem_public_key_to_spki_der(pem).unwrap();
        assert_eq!(
            der.len(),
            91,
            "P-256 SPKI DER is 91 bytes; got {}",
            der.len()
        );
    }

    #[test]
    fn bundle_rejects_wrong_media_type() {
        let bundle = br#"{
            "mediaType": "application/json",
            "verificationMaterial": {
                "publicKey": { "hint": "deadbeef" },
                "tlogEntries": []
            },
            "messageSignature": {
                "messageDigest": { "algorithm": "SHA2_256", "digest": "AAA=" },
                "signature": "AAA="
            }
        }"#;
        let trust = synthesize_empty_trust();
        let release = synthesize_release();
        let err = verify_human_attestation(b"x", bundle, &[], &release, &trust).unwrap_err();
        assert!(format!("{err}").contains("mediaType"));
    }

    #[test]
    fn bundle_rejects_wrong_log_entry_count() {
        let bundle = br#"{
            "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
            "verificationMaterial": {
                "publicKey": { "hint": "deadbeef" },
                "tlogEntries": []
            },
            "messageSignature": {
                "messageDigest": { "algorithm": "SHA2_256", "digest": "AAA=" },
                "signature": "AAA="
            }
        }"#;
        let trust = synthesize_empty_trust();
        let release = synthesize_release();
        let err = verify_human_attestation(b"x", bundle, &[], &release, &trust).unwrap_err();
        assert!(format!("{err}").contains("tlog entries"));
    }

    #[test]
    fn bundle_rejects_certificate_arm_for_humans() {
        // Sanity: CI-shaped bundles must be rejected by the human verifier.
        let bundle = br#"{
            "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
            "verificationMaterial": {
                "certificate": { "rawBytes": "AAA=" },
                "tlogEntries": [{
                    "logIndex": "1",
                    "logId": { "keyId": "AAA=" },
                    "kindVersion": { "kind": "rekord", "version": "0.0.1" },
                    "integratedTime": "1",
                    "canonicalizedBody": "AAA="
                }]
            },
            "messageSignature": {
                "messageDigest": { "algorithm": "SHA2_256", "digest": "AAA=" },
                "signature": "AAA="
            }
        }"#;
        let trust = synthesize_empty_trust();
        let release = synthesize_release();
        let err = verify_human_attestation(b"x", bundle, &[], &release, &trust).unwrap_err();
        assert!(format!("{err}").contains("publicKey"), "got: {err}");
    }

    // ── Attestation content ──────────────────────────────────────────
    //
    // These exercise the content stage directly rather than through
    // `verify_human_attestation`, because reaching the content stage needs
    // a cosign signature by a key this build pins — which no test can
    // produce (`tests/human_attestation_fixture.rs` covers everything up
    // to that pin with real cosign bytes). What is under test here is the
    // half a fixture cannot reach: the schema gate, the document's exact
    // shape, and character-exact re-rendering of every claim against the
    // committed templates.
    //
    // It is committed prose, not generated at test time — that is what
    // makes a template edit fail here loudly. Editing claim text therefore
    // means re-rendering every statement in it from
    // `releases/schema/attestation-templates.json`, which is a deliberate
    // event by design (`releases/README.md`).
    const ATTESTATION_PROSE: &str =
        include_str!("../../tests/fixtures/human_attestation/attestation-prose.json");

    /// The attestant fingerprint the fixture names; the verifier requires
    /// the prose to agree with the key that actually signed.
    const FIXTURE_FINGERPRINT: &str =
        "579b5ebe6cab42779fa288c2a1dd8afdd7a0082c28ba45b91aaea5be7a075183";

    fn fixture_release() -> ReleaseIndex {
        serde_json::from_str(
            r#"{
                "schema_version": 1,
                "version": "0.99.99",
                "git_commit": "9c3a000000000000000000000000000000000001",
                "git_tag": "v0.99.99",
                "released_at": "2026-05-31T00:00:00Z",
                "previous_release": {
                    "version": "0.99.98",
                    "git_commit": "9c3a000000000000000000000000000000000000"
                },
                "artifact_manifest": {
                    "url": "https://example.com/artifact-manifest.json",
                    "sigstore_bundle_url": "https://example.com/artifact-manifest.json.sigstore"
                },
                "human_attestations": []
            }"#,
        )
        .unwrap()
    }

    fn verify_fixture(
        attestation: &serde_json::Value,
        supported: &[u32],
    ) -> Result<VerifiedAttestation, AppError> {
        let bytes = serde_json::to_vec(attestation).unwrap();
        verify_attestation_content(
            &bytes,
            &fixture_release(),
            FIXTURE_FINGERPRINT,
            42,
            supported,
        )
    }

    fn fixture() -> serde_json::Value {
        serde_json::from_str(ATTESTATION_PROSE).unwrap()
    }

    #[test]
    fn the_committed_attestation_verifies_against_the_committed_templates() {
        let verified = verify_fixture(
            &fixture(),
            trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS,
        )
        .expect("the committed fixture must verify against the committed templates");
        assert_eq!(verified.attestant_id, "throwaway");
        // A claim is only listed if it was rendered and compared, so the
        // list is the re-render equality result for every pinned claim.
        let claims: Vec<&str> = verified
            .claims
            .iter()
            .map(|c| c.claim_id.as_str())
            .collect();
        let templates =
            eidola_attestation::load_from_str(trust_root::ATTESTATION_TEMPLATES_JSON).unwrap();
        assert_eq!(
            claims,
            templates
                .claims
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn reservations_are_explicit_signed_answers_and_require_the_new_schemas() {
        let mut doc = fixture();
        let mut release = fixture_release();
        release.schema_version = 6;
        let verify = |doc: &serde_json::Value| {
            verify_attestation_content(
                &serde_json::to_vec(doc).unwrap(),
                &release,
                doc["attestant"]["key_fingerprint_sha256"].as_str().unwrap(),
                1,
                &[1, 2],
            )
        };
        let key = "privacy_guarantees_not_weakened";
        doc["claims"][key] = serde_json::json!({"explanation":"The review obligation changed."});
        assert!(verify(&doc).is_err());
        doc["claims"][key] = serde_json::json!({"withheld": true});
        assert!(verify(&doc).is_err());
        doc["schema_version"] = 2.into();
        let silent = verify(&doc).unwrap();
        assert_eq!(silent.withheld.len(), 1);
        assert_eq!(silent.withheld[0].claim_id, key);
        assert_eq!(silent.withheld[0].explanation, None);
        assert!(!silent.claims.iter().any(|c| c.claim_id == key));
        let repeated_marker = doc
            .to_string()
            .replace(r#""withheld":true"#, r#""withheld":true,"withheld":true"#);
        assert!(serde_json::from_str::<AttestationProse>(&repeated_marker).is_err());
        for bad in [
            "{}",
            "null",
            "true",
            "[true]",
            r#"{"withheld":false}"#,
            r#"{"withheld":null}"#,
            r#"{"withheld":"true"}"#,
            r#"{"explanation":null}"#,
            r#"{"withheld":true,"explanation":"Both"}"#,
            r#"{"withheld":true,"statement":"Both"}"#,
            r#"{"withheld":true,"unknown":null}"#,
        ] {
            doc["claims"][key] = serde_json::from_str(bad).unwrap();
            assert!(verify(&doc).is_err(), "accepted {bad}");
        }
        doc["claims"][key] = serde_json::json!({"explanation":"The review obligation changed."});
        let evidence = verify(&doc).unwrap();
        assert_eq!(
            evidence.withheld[0].explanation.as_deref(),
            Some("The review obligation changed.")
        );
        assert_eq!(evidence.withheld[0].claim_id, key);
        assert!(!evidence.claims.iter().any(|c| c.claim_id == key));
        let repeated = doc.to_string().replacen(
            r#""claims":{"#,
            r#""claims":{"privacy_guarantees_not_weakened":{"statement":"also affirmative"},"#,
            1,
        );
        assert!(serde_json::from_str::<AttestationProse>(&repeated).is_err());
        let mut ambiguous = doc.clone();
        ambiguous["claims"][key]["statement"] = "also affirmative".into();
        assert!(verify(&ambiguous).is_err());
        for bad in ["", "   ", "\u{1b}[0m", "\u{202e}abc"] {
            doc["claims"][key] = serde_json::json!({"explanation":bad});
            assert!(verify(&doc).is_err());
        }
        doc["claims"].as_object_mut().unwrap().remove(key);
        assert!(verify(&doc).is_err());
        let mut doc = fixture();
        doc["schema_version"] = 2.into();
        doc["claims"]["diff_reviewed"] = serde_json::json!({"explanation":"Unable to review."});
        assert!(verify(&doc).is_err());
        doc["claims"]["diff_reviewed"] = serde_json::json!({"withheld":true});
        assert!(verify(&doc).is_err());
        doc["claims"]["code_delivers_guarantees"] = serde_json::json!({"withheld":true});
        assert!(verify(&doc).is_err());
        doc["claims"]["no_known_backdoor"] = serde_json::json!({"withheld":true});
        assert_eq!(verify(&doc).unwrap().withheld.len(), 3);
    }

    /// The schema gate: a document of a schema this client does not accept
    /// is refused even when everything in it would otherwise verify.
    #[test]
    fn an_attestation_of_a_schema_this_client_does_not_accept_is_refused() {
        let mut attestation = fixture();
        attestation["schema_version"] = serde_json::json!(2);
        let err = verify_fixture(&attestation, &[1])
            .expect_err("a client pinned to [1] must not read a schema-2 attestation");
        assert!(
            format!("{err}").contains("schema_version 2 not in supported set"),
            "got: {err}"
        );
    }

    /// The document is held to its exact shape: a field no schema this
    /// client reads defines is refused, not ignored.
    #[test]
    fn an_attestation_carrying_an_unknown_field_is_refused() {
        for field in ["apple_team_id", "android_signed_apk_sha256"] {
            let mut attestation = fixture();
            attestation[field] = serde_json::json!("00");
            let err = verify_fixture(&attestation, &[1])
                .expect_err("a field the schema does not define is refused");
            assert!(format!("{err}").contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn a_claim_whose_text_is_not_its_template_is_refused() {
        let mut attestation = fixture();
        attestation["claims"]["no_coercion"]["statement"] = serde_json::json!("Something else.");
        let err = verify_fixture(&attestation, &[1]).expect_err("altered claim text");
        assert!(format!("{err}").contains("no_coercion"), "got: {err}");
    }

    /// The fixture release as the first of its chain: no previous release.
    fn first_release() -> ReleaseIndex {
        let mut release = fixture_release();
        release.previous_release = None;
        release
    }

    /// The fixture as `release-tool attest` writes it for the first release
    /// of a chain: no previous release, and no claim that speaks of one.
    fn first_release_fixture() -> serde_json::Value {
        let mut attestation = fixture();
        let object = attestation.as_object_mut().unwrap();
        object.remove("previous_release_git_commit");
        let claims = object["claims"].as_object_mut().unwrap();
        for id in eidola_attestation::PREVIOUS_RELEASE_CLAIMS {
            claims.remove(*id).expect("the fixture makes every claim");
        }
        attestation
    }

    fn verify_first_release(
        attestation: &serde_json::Value,
    ) -> Result<VerifiedAttestation, AppError> {
        let bytes = serde_json::to_vec(attestation).unwrap();
        verify_attestation_content(
            &bytes,
            &first_release(),
            FIXTURE_FINGERPRINT,
            42,
            trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS,
        )
    }

    #[test]
    fn the_first_release_of_a_chain_verifies_without_previous_release_claims() {
        let verified = verify_first_release(&first_release_fixture())
            .expect("a first-release attestation makes exactly the standalone claims");
        let claims: Vec<&str> = verified
            .claims
            .iter()
            .map(|c| c.claim_id.as_str())
            .collect();
        let mut standalone = eidola_attestation::STANDALONE_CLAIMS.to_vec();
        standalone.sort_unstable();
        assert_eq!(claims, standalone);
    }

    #[test]
    fn the_first_release_of_a_chain_refuses_a_previous_release_claim() {
        let mut attestation = first_release_fixture();
        attestation["claims"]["code_delivers_guarantees"] =
            fixture()["claims"]["code_delivers_guarantees"].clone();
        let err = verify_first_release(&attestation)
            .expect_err("a first release makes no claim about a previous one");
        assert!(
            format!("{err}").contains("code_delivers_guarantees"),
            "got: {err}"
        );
    }

    #[test]
    fn the_first_release_of_a_chain_still_requires_every_standalone_claim() {
        let mut attestation = first_release_fixture();
        attestation["claims"]
            .as_object_mut()
            .unwrap()
            .remove("manifest_reproduced");
        let err = verify_first_release(&attestation).expect_err("a standalone claim is missing");
        assert!(
            format!("{err}").contains("missing required claim `manifest_reproduced`"),
            "got: {err}"
        );
    }

    #[test]
    fn the_content_check_holds_an_unsigned_document_to_the_client_rules() {
        let made = serde_json::to_vec(&first_release_fixture()).unwrap();
        check_attestation_content(&made, &first_release(), FIXTURE_FINGERPRINT)
            .expect("the document release-tool writes for a first release");
        let mut attestation = first_release_fixture();
        attestation["claims"]
            .as_object_mut()
            .unwrap()
            .remove("manifest_reproduced");
        let missing = serde_json::to_vec(&attestation).unwrap();
        let err = check_attestation_content(&missing, &first_release(), FIXTURE_FINGERPRINT)
            .expect_err("a standalone claim is missing");
        assert!(
            format!("{err}").contains("missing required claim `manifest_reproduced`"),
            "got: {err}"
        );
    }

    #[test]
    fn a_release_with_a_previous_release_requires_every_claim() {
        for id in eidola_attestation::PREVIOUS_RELEASE_CLAIMS {
            let mut attestation = fixture();
            attestation["claims"].as_object_mut().unwrap().remove(*id);
            let err = verify_fixture(&attestation, &[1])
                .expect_err("a release that follows another makes every claim");
            assert!(
                format!("{err}").contains(&format!("missing required claim `{id}`")),
                "{id}: {err}"
            );
        }
    }

    fn synthesize_empty_trust() -> TrustedRoot {
        TrustedRoot {
            fulcio_cas: vec![],
            rekor_keys: vec![],
            ctlog_keys: vec![],
        }
    }

    fn synthesize_release() -> ReleaseIndex {
        serde_json::from_str(
            r#"{
                "schema_version": 1,
                "version": "0.1.0",
                "git_commit": "9c3a000000000000000000000000000000000001",
                "git_tag": "v0.1.0",
                "released_at": "2026-05-26T00:00:00Z",
                "artifact_manifest": {
                    "url": "https://example/m.json",
                    "sigstore_bundle_url": "https://example/m.json.sigstore"
                },
                "human_attestations": []
            }"#,
        )
        .unwrap()
    }
}
