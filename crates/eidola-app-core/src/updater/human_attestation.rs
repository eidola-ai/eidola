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
use super::{
    AndroidSignatureAttestation, AppleSignatureAttestation, ReleaseIndex, VerifiedAttestation,
    VerifiedClaim,
};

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

/// The schema from which an attestation records the Apple signing facts
/// the installer needs, and the claim that binds them.
///
/// Below it the fields are not merely optional, they are *forbidden*: an
/// attestation that declares the older shape while carrying the newer
/// fields is not a document either release ever produced. See
/// [`check_apple_field_shape`].
const APPLE_FIELDS_SINCE_SCHEMA: u32 = 2;

/// The keys [`APPLE_FIELDS_SINCE_SCHEMA`] governs, checked for presence
/// against the raw JSON rather than the parsed struct: `serde` cannot
/// distinguish an absent key from an explicit `null`, and `apple_team_id`
/// legitimately carries `null` (a signature with no Developer ID team
/// behind it has no Team ID to record).
const APPLE_FIELDS: [&str; 4] = [
    "apple_shipped_artifact_sha256",
    "apple_signature_bundle_sha256",
    "apple_signing_identifier",
    "apple_team_id",
];

/// The schema from which an attestation also records the signed Android
/// APK: its hash and its signing certificate's. Schemas only add, so a
/// schema-3 attestation carries the Apple block too. Like the Apple fields,
/// these are forbidden below their schema ([`check_android_field_shape`]).
const ANDROID_FIELDS_SINCE_SCHEMA: u32 = 3;

/// The keys [`ANDROID_FIELDS_SINCE_SCHEMA`] governs. Neither may be `null`:
/// a release that declares this schema published a signed APK, and both
/// facts about it exist.
const ANDROID_FIELDS: [&str; 2] = [
    "android_signed_apk_sha256",
    "android_signing_certificate_sha256",
];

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
        serde_json::from_value(attestation.clone()).map_err(|e| AppError::Update {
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

    check_apple_field_shape(&attestation, prose.schema_version)?;
    check_android_field_shape(&attestation, prose.schema_version)?;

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

    // Each claim.
    let mut verified_claims: Vec<VerifiedClaim> = Vec::with_capacity(templates.claims.len());
    for (claim_id, claim_template) in &templates.claims {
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

    // Populated exactly when the declared schema records these fields.
    let apple = if prose.schema_version >= APPLE_FIELDS_SINCE_SCHEMA {
        Some(AppleSignatureAttestation {
            shipped_artifact_sha256: required_apple_string(
                prose.apple_shipped_artifact_sha256,
                "apple_shipped_artifact_sha256",
            )?,
            signature_bundle_sha256: required_apple_string(
                prose.apple_signature_bundle_sha256,
                "apple_signature_bundle_sha256",
            )?,
            team_id: prose.apple_team_id,
            signing_identifier: required_apple_string(
                prose.apple_signing_identifier,
                "apple_signing_identifier",
            )?,
        })
    } else {
        None
    };
    let android = if prose.schema_version >= ANDROID_FIELDS_SINCE_SCHEMA {
        Some(AndroidSignatureAttestation {
            signed_apk_sha256: required_android_hash(
                prose.android_signed_apk_sha256,
                "android_signed_apk_sha256",
            )?,
            signing_certificate_sha256: required_android_hash(
                prose.android_signing_certificate_sha256,
                "android_signing_certificate_sha256",
            )?,
        })
    } else {
        None
    };

    Ok(VerifiedAttestation {
        attestant_id: prose.attestant.id,
        attestant_name: prose.attestant.name,
        jurisdiction: prose.attestant.jurisdiction,
        artifact_manifest_sha256: prose.artifact_manifest_sha256,
        apple,
        android,
        fingerprint_hex: fingerprint_hex.to_string(),
        rekor_log_index,
        attested_at: prose.attested_at,
        attestant_statement: prose.attestant_statement,
        claims: verified_claims,
    })
}

/// An Apple field that carries a value, not just a key. `apple_team_id`
/// is the one that may be `null`, so it never comes through here.
fn required_apple_string(value: Option<String>, field: &str) -> Result<String, AppError> {
    value.ok_or_else(|| AppError::Update {
        message: format!(
            "attestation records `{field}` as null; only `apple_team_id` may be, and a \
             release with no signature material to name does not declare this schema"
        ),
    })
}

/// An Android field: present, not `null`, and a lowercase hex SHA-256,
/// the one spelling both facts have.
fn required_android_hash(value: Option<String>, field: &str) -> Result<String, AppError> {
    let value = value.ok_or_else(|| AppError::Update {
        message: format!(
            "attestation records `{field}` as null; a release that declares this schema \
             published a signed APK, and both facts about it exist"
        ),
    })?;
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(AppError::Update {
            message: format!(
                "attestation records `{field}` as `{value}`, not a lowercase hex SHA-256"
            ),
        });
    }
    Ok(value)
}

/// The schema an attestation *declares* is the shape it is held to, in
/// both directions.
///
/// A rotation ships acceptance one release before the engineer signs the
/// new shape, so between those releases this client reads the old document
/// and the new one as equally authentic. What it must not read as
/// authentic is a document that declares the old version while carrying
/// the new fields, or declares the new one and omits what it promises —
/// neither is a shape any release produced, and tolerating either would
/// make the version number decorative. `release.json` is held to its own
/// declared schema for the same reason (`super::check_schema_shape`).
///
/// `apple_team_id` must be *present* from [`APPLE_FIELDS_SINCE_SCHEMA`]
/// like the rest, but may be `null`: an ad-hoc or otherwise
/// team-less signature has no Team ID, and recording that as an absent key
/// would make "this release names no team" indistinguishable from "this
/// document forgot to say".
fn check_apple_field_shape(
    attestation: &serde_json::Value,
    schema_version: u32,
) -> Result<(), AppError> {
    let object = attestation.as_object().ok_or_else(|| AppError::Update {
        message: "attestation JSON is not an object".into(),
    })?;
    let present: Vec<&str> = APPLE_FIELDS
        .into_iter()
        .filter(|key| object.contains_key(*key))
        .collect();

    if schema_version < APPLE_FIELDS_SINCE_SCHEMA {
        if !present.is_empty() {
            return Err(AppError::Update {
                message: format!(
                    "attestation declares schema_version `{schema_version}` but carries {present:?}, \
                     which attestations record only from schema {APPLE_FIELDS_SINCE_SCHEMA} on"
                ),
            });
        }
    } else if present.len() != APPLE_FIELDS.len() {
        let missing: Vec<&str> = APPLE_FIELDS
            .into_iter()
            .filter(|key| !object.contains_key(*key))
            .collect();
        return Err(AppError::Update {
            message: format!(
                "attestation declares schema_version `{schema_version}` but omits {missing:?}, \
                 which every attestation from schema {APPLE_FIELDS_SINCE_SCHEMA} on records"
            ),
        });
    }

    Ok(())
}

/// [`check_apple_field_shape`]'s rule for the Android block: forbidden
/// below [`ANDROID_FIELDS_SINCE_SCHEMA`], every key present from it on.
fn check_android_field_shape(
    attestation: &serde_json::Value,
    schema_version: u32,
) -> Result<(), AppError> {
    let object = attestation.as_object().ok_or_else(|| AppError::Update {
        message: "attestation JSON is not an object".into(),
    })?;
    let (present, missing): (Vec<&str>, Vec<&str>) = ANDROID_FIELDS
        .into_iter()
        .partition(|key| object.contains_key(*key));
    if schema_version < ANDROID_FIELDS_SINCE_SCHEMA {
        if !present.is_empty() {
            return Err(AppError::Update {
                message: format!(
                    "attestation declares schema_version `{schema_version}` but carries {present:?}, \
                     which attestations record only from schema {ANDROID_FIELDS_SINCE_SCHEMA} on"
                ),
            });
        }
    } else if !missing.is_empty() {
        return Err(AppError::Update {
            message: format!(
                "attestation declares schema_version `{schema_version}` but omits {missing:?}, \
                 which every attestation from schema {ANDROID_FIELDS_SINCE_SCHEMA} on records"
            ),
        });
    }
    Ok(())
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
    /// Consumed by template rendering through the raw JSON roots rather
    /// than through this struct; modeled here so `deny_unknown_fields`
    /// accepts the documents release-tool emits. Not re-derivable by the
    /// client (the doc lives at the release commit, which the updater
    /// does not fetch).
    #[allow(dead_code)]
    privacy_guarantees_doc_sha256: String,
    /// The Apple block, recorded from [`APPLE_FIELDS_SINCE_SCHEMA`] and
    /// forbidden before it — `Option` here models "this document's schema
    /// does not record it", and presence is enforced against the raw JSON
    /// by [`check_apple_field_shape`] rather than by these types, which
    /// cannot tell an absent key from an explicit `null`.
    ///
    /// The hashes are key-dependent bytes and the identity is a person's
    /// claim about a certificate, which is exactly why none of them may
    /// appear in `artifact-manifest.json`: that document is a function of
    /// source and nothing else.
    #[serde(default)]
    apple_shipped_artifact_sha256: Option<String>,
    #[serde(default)]
    apple_signature_bundle_sha256: Option<String>,
    #[serde(default)]
    apple_team_id: Option<String>,
    #[serde(default)]
    apple_signing_identifier: Option<String>,
    /// The Android block, recorded from [`ANDROID_FIELDS_SINCE_SCHEMA`] and
    /// forbidden before it, held to that by [`check_android_field_shape`]
    /// for the reason the Apple block is: the signed APK's bytes and its
    /// certificate are functions of a key, so the manifest records only the
    /// unsigned APK.
    #[serde(default)]
    android_signed_apk_sha256: Option<String>,
    #[serde(default)]
    android_signing_certificate_sha256: Option<String>,
    attestant: AttestantBlock,
    attested_at: String,
    attestant_statement: String,
    claims: std::collections::BTreeMap<String, SignedClaim>,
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
struct SignedClaim {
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

    // ── Attestation schema 2: the Apple block ────────────────────────
    //
    // These exercise the content stage directly rather than through
    // `verify_human_attestation`, because reaching the content stage needs
    // a cosign signature by a key this build pins — which no test can
    // produce (`tests/human_attestation_fixture.rs` covers everything up
    // to that pin with real cosign bytes). What is under test here is the
    // half a fixture cannot reach: the schema gate, the field-shape rule,
    // and character-exact re-rendering of every claim against the
    // committed templates.
    //
    // The fixture's `apple_team_id` is `null` on purpose: it describes an
    // ad-hoc-signed artifact, which has no Developer ID behind it. Nothing
    // in the claim text or the verification path mentions one.
    //
    // It is committed prose, not generated at test time — that is what
    // makes a template edit fail here loudly. Editing claim text therefore
    // means re-rendering every statement in it from
    // `releases/schema/attestation-templates.json`, which is a deliberate
    // event by design (`releases/README.md`).
    const SCHEMA_TWO_ATTESTATION: &str =
        include_str!("../../tests/fixtures/human_attestation/attestation-schema-2.json");

    /// The attestant fingerprint the fixture names; the verifier requires
    /// the prose to agree with the key that actually signed.
    const FIXTURE_FINGERPRINT: &str =
        "579b5ebe6cab42779fa288c2a1dd8afdd7a0082c28ba45b91aaea5be7a075183";

    fn schema_two_release() -> ReleaseIndex {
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
            &schema_two_release(),
            FIXTURE_FINGERPRINT,
            42,
            supported,
        )
    }

    fn schema_two_fixture() -> serde_json::Value {
        serde_json::from_str(SCHEMA_TWO_ATTESTATION).unwrap()
    }

    #[test]
    fn schema_two_attestation_verifies_and_surfaces_the_apple_block() {
        let verified = verify_fixture(&schema_two_fixture(), &[1, 2])
            .expect("committed schema-2 fixture must verify against the committed templates");

        let apple = verified.apple.expect("schema 2 records the Apple block");
        assert_eq!(
            apple.signature_bundle_sha256,
            "4444444444444444444444444444444444444444444444444444444444444444"
        );
        assert_eq!(
            apple.shipped_artifact_sha256,
            "3333333333333333333333333333333333333333333333333333333333333333"
        );
        assert_eq!(apple.signing_identifier, "ai.eidola.Eidola");
        assert_eq!(apple.team_id, None, "an ad-hoc signature names no team");

        // The claim is only verified if it was rendered and compared, so
        // its presence here is the re-render equality result.
        let reconstructs = verified
            .claims
            .iter()
            .find(|c| c.claim_id == "apple_signature_reconstructs")
            .expect("the pinned templates declare the reconstruction claim");
        assert!(
            reconstructs.statement.contains(
                "yields exactly the shipped signed artifact (sha256 \
                 3333333333333333333333333333333333333333333333333333333333333333)"
            ),
            "got: {}",
            reconstructs.statement
        );
    }

    /// The teeth of accept-before-emit: a client whose pinned set is `[1]`
    /// must *refuse* a schema-2 attestation. Without the schema gate the
    /// document verifies fine — every claim renders and every cross-check
    /// passes — which is exactly why the refusal has to be enforced rather
    /// than documented.
    #[test]
    fn schema_two_attestation_is_refused_by_a_client_pinned_to_schema_one() {
        let err = verify_fixture(&schema_two_fixture(), &[1])
            .expect_err("a client pinned to [1] must not read a schema-2 attestation");
        let msg = format!("{err}");
        assert!(
            msg.contains("schema_version 2 not in supported set"),
            "expected a schema-version refusal, got: {msg}"
        );
    }

    #[test]
    fn schema_one_attestation_may_not_carry_apple_fields() {
        let mut attestation = schema_two_fixture();
        attestation["schema_version"] = serde_json::json!(1);
        let err = verify_fixture(&attestation, &[1, 2])
            .expect_err("apple fields at schema 1 are not a shape any release produced");
        let msg = format!("{err}");
        assert!(
            msg.contains("apple_shipped_artifact_sha256") && msg.contains("only from schema 2 on"),
            "got: {msg}"
        );
    }

    #[test]
    fn schema_two_attestation_must_carry_every_apple_field() {
        for field in APPLE_FIELDS {
            let mut attestation = schema_two_fixture();
            attestation.as_object_mut().unwrap().remove(field);
            let Err(err) = verify_fixture(&attestation, &[1, 2]) else {
                panic!("a schema-2 attestation omitting `{field}` must be refused");
            };
            let msg = format!("{err}");
            assert!(
                msg.contains(field) && msg.contains("from schema 2 on records"),
                "got: {msg}"
            );
        }
    }

    #[test]
    fn only_the_team_id_may_be_null_at_schema_two() {
        for field in APPLE_FIELDS {
            let mut attestation = schema_two_fixture();
            attestation[field] = serde_json::Value::Null;
            let result = verify_fixture(&attestation, &[1, 2]);
            if field == "apple_team_id" {
                assert!(
                    result.is_ok(),
                    "a team-less signature is a fact, not a malformed document"
                );
            } else {
                let msg = format!(
                    "{}",
                    result
                        .err()
                        .unwrap_or_else(|| panic!("`{field}` must not be null"))
                );
                assert!(msg.contains(field), "got: {msg}");
            }
        }
    }

    // ── Attestation schema 3: the Android block ──────────────────────
    //
    // Schema 2's document plus the signed APK's two facts. No claim
    // substitutes them yet (a claim binds one release after the templates
    // that declare it), so the schema-2 fixture's claims render unchanged
    // and the schema-3 document is that fixture with the block added.

    const SIGNED_APK: &str = "5555555555555555555555555555555555555555555555555555555555555555";
    const SIGNING_CERT: &str = "6666666666666666666666666666666666666666666666666666666666666666";

    fn schema_three_fixture() -> serde_json::Value {
        let mut attestation = schema_two_fixture();
        attestation["schema_version"] = serde_json::json!(3);
        attestation["android_signed_apk_sha256"] = serde_json::json!(SIGNED_APK);
        attestation["android_signing_certificate_sha256"] = serde_json::json!(SIGNING_CERT);
        attestation
    }

    #[test]
    fn schema_three_attestation_verifies_and_surfaces_both_blocks() {
        let verified = verify_fixture(&schema_three_fixture(), &[1, 2, 3])
            .expect("a schema-3 attestation verifies against the committed templates");
        let android = verified
            .android
            .expect("schema 3 records the Android block");
        assert_eq!(android.signed_apk_sha256, SIGNED_APK);
        assert_eq!(android.signing_certificate_sha256, SIGNING_CERT);
        assert!(
            verified.apple.is_some(),
            "schema 3 keeps schema 2's Apple block"
        );
        // Below schema 3 there is no Android block to surface.
        let verified = verify_fixture(&schema_two_fixture(), &[1, 2, 3]).unwrap();
        assert_eq!(verified.android, None);
    }

    #[test]
    fn the_committed_trust_root_accepts_schema_three() {
        assert!(
            trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS.contains(&3),
            "the accept side ships a release before anything signs schema 3"
        );
        verify_fixture(
            &schema_three_fixture(),
            trust_root::SUPPORTED_ATTESTATION_SCHEMA_VERSIONS,
        )
        .expect("this build reads a schema-3 attestation");
    }

    #[test]
    fn schema_three_attestation_is_refused_by_a_client_pinned_below_it() {
        let err = verify_fixture(&schema_three_fixture(), &[1, 2])
            .expect_err("a client pinned to [1, 2] must not read a schema-3 attestation");
        assert!(
            format!("{err}").contains("schema_version 3 not in supported set"),
            "got: {err}"
        );
    }

    #[test]
    fn schema_two_attestation_may_not_carry_android_fields() {
        for field in ANDROID_FIELDS {
            let mut attestation = schema_two_fixture();
            attestation[field] = serde_json::json!(SIGNED_APK);
            let err = verify_fixture(&attestation, &[1, 2, 3])
                .expect_err("android fields at schema 2 are not a shape any release produced");
            let msg = format!("{err}");
            assert!(
                msg.contains(field) && msg.contains("only from schema 3 on"),
                "got: {msg}"
            );
        }
    }

    #[test]
    fn schema_three_attestation_must_carry_both_blocks() {
        for field in ANDROID_FIELDS {
            let mut attestation = schema_three_fixture();
            attestation.as_object_mut().unwrap().remove(field);
            let err = verify_fixture(&attestation, &[1, 2, 3])
                .expect_err("a schema-3 attestation omitting an android field is refused");
            let msg = format!("{err}");
            assert!(
                msg.contains(field) && msg.contains("from schema 3 on records"),
                "got: {msg}"
            );
        }
        let mut attestation = schema_three_fixture();
        attestation
            .as_object_mut()
            .unwrap()
            .remove("apple_signing_identifier");
        let err = verify_fixture(&attestation, &[1, 2, 3])
            .expect_err("schemas only add: schema 3 records the Apple block too");
        assert!(
            format!("{err}").contains("apple_signing_identifier"),
            "got: {err}"
        );
    }

    #[test]
    fn android_fields_are_lowercase_hex_hashes_and_never_null() {
        for field in ANDROID_FIELDS {
            for bad in [
                serde_json::Value::Null,
                serde_json::json!("AB".repeat(32)),
                serde_json::json!(&SIGNED_APK[1..]),
                serde_json::json!(format!("sha256:{}", &SIGNED_APK[7..])),
            ] {
                let mut attestation = schema_three_fixture();
                attestation[field] = bad.clone();
                let err = verify_fixture(&attestation, &[1, 2, 3])
                    .expect_err("a malformed android field is refused");
                assert!(format!("{err}").contains(field), "{bad}: {err}");
            }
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
