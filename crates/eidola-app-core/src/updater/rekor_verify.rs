//! Shared Rekor verification: SET signature + Merkle inclusion proof.
//!
//! Both `ci_sigstore` (CI-signed `hashedrekord` with Fulcio cert) and
//! `human_attestation` (engineer-signed `hashedrekord` with PKIX SPKI
//! pubkey) end up at the same final two checks against Rekor:
//!
//! 1. The **SignedEntryTimestamp** binds `{body, integratedTime, logID,
//!    logIndex}` to a pinned Rekor public key — proof that the log
//!    actually accepted this entry.
//! 2. The **inclusion proof** anchors the entry's body hash inside a
//!    Merkle tree whose root matches the entry's stated `rootHash` —
//!    proof that the entry sits inside the same public tree everyone
//!    else verifies against.
//!
//! Body parsing and per-path cross-checks (cert chain on the CI side,
//! pubkey fingerprint on the human side) live in their respective
//! modules; only the path-agnostic SET + inclusion logic is shared here.

use sha2::{Digest, Sha256};
use signature::hazmat::PrehashVerifier;

use crate::error::AppError;

use super::merkle;
use super::trust::{KeyDetails, RekorKey};

/// Verify Rekor's SET signature over the canonical
/// `{body, integratedTime, logID, logIndex}` payload, then verify the
/// inclusion proof of `canonical_body`'s leaf hash up to
/// `proof_root_hash`.
///
/// The SET payload uses `canonical_body_b64` *verbatim* — the bundle's
/// `tlogEntries[].canonicalizedBody` string exactly as Rekor emitted
/// it — while the Merkle leaf hash is computed over the decoded
/// `canonical_body` bytes. We don't round-trip the body through our
/// own base64 encoder for the SET payload: Rekor signed whatever byte
/// sequence it chose for that b64 string, so any drift in padding,
/// alphabet, or trailing whitespace from a re-encode would silently
/// break SET verification.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_set_and_inclusion(
    canonical_body: &[u8],
    canonical_body_b64: &str,
    set_bytes: &[u8],
    integrated_time: i64,
    log_index: u64,
    log_id: &[u8; 32],
    proof_root_hash: &[u8; 32],
    proof_hashes: &[[u8; 32]],
    tree_size: u64,
    proof_leaf_index: u64,
    rekor_keys: &[RekorKey],
) -> Result<(), AppError> {
    let key = rekor_keys
        .iter()
        .find(|k| k.log_id == *log_id)
        .ok_or_else(|| AppError::Update {
            message: format!(
                "no pinned Rekor key matches the bundle's logId `{}` — \
                 either the trusted root is stale, or the bundle is from a different log",
                hex_encode(log_id)
            ),
        })?;
    // Keys ordered lexicographically by ASCII codepoint: body (0x62) <
    // integratedTime (0x69) < logID (0x6C 0x6F 0x67 0x49 0x44) <
    // logIndex (0x6C 0x6F 0x67 0x49 0x6E). `D` (0x44) < `n` (0x6E), so
    // logID precedes logIndex. Must match what Rekor actually signed.
    let signed_payload = format!(
        r#"{{"body":"{body}","integratedTime":{it},"logID":"{lid}","logIndex":{li}}}"#,
        body = canonical_body_b64,
        it = integrated_time,
        lid = hex_encode(log_id),
        li = log_index,
    );
    verify_rekor_set_signature(key, signed_payload.as_bytes(), set_bytes)?;

    let leaf_hash = merkle::hash_leaf(canonical_body);
    merkle::verify_inclusion_proof(
        proof_leaf_index,
        &leaf_hash,
        tree_size,
        proof_hashes,
        proof_root_hash,
    )
}

fn verify_rekor_set_signature(
    key: &RekorKey,
    message: &[u8],
    signature: &[u8],
) -> Result<(), AppError> {
    match key.key_details {
        KeyDetails::EcdsaP256Sha256 => {
            use spki::DecodePublicKey;
            let vk =
                p256::ecdsa::VerifyingKey::from_public_key_der(&key.spki_der).map_err(|e| {
                    AppError::Update {
                        message: format!("parsing pinned Rekor P-256 pubkey: {e}"),
                    }
                })?;
            let sig =
                p256::ecdsa::Signature::from_der(signature).map_err(|e| AppError::Update {
                    message: format!("parsing Rekor SET signature DER (P-256): {e}"),
                })?;
            let prehash = Sha256::digest(message);
            vk.verify_prehash(&prehash, &sig)
                .map_err(|e| AppError::Update {
                    message: format!("Rekor SET signature failed P-256 verify: {e}"),
                })
        }
        KeyDetails::Ed25519 => {
            use ed25519_dalek::pkcs8::DecodePublicKey;
            let vk =
                ed25519_dalek::VerifyingKey::from_public_key_der(&key.spki_der).map_err(|e| {
                    AppError::Update {
                        message: format!("parsing pinned Rekor Ed25519 pubkey: {e}"),
                    }
                })?;
            if signature.len() != 64 {
                return Err(AppError::Update {
                    message: format!(
                        "Ed25519 SET signature must be 64 bytes, got {}",
                        signature.len()
                    ),
                });
            }
            let mut sig_bytes = [0u8; 64];
            sig_bytes.copy_from_slice(signature);
            let sig = ed25519_dalek::Signature::from_bytes(&sig_bytes);
            vk.verify_strict(message, &sig)
                .map_err(|e| AppError::Update {
                    message: format!("Rekor SET signature failed Ed25519 verify: {e}"),
                })
        }
        KeyDetails::EcdsaP384Sha384 => Err(AppError::Update {
            message: "P-384 Rekor signing key encountered; not yet wired (no Rekor instance \
                      currently uses P-384)"
                .into(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Attestant key classification. The verifier checks signatures against the
// pinned keys themselves (`eidola_attestation::attestant_keys`); this names a
// candidate key's algorithm so a refusal says what the key is.
// ---------------------------------------------------------------------------

/// The attestant-key algorithms the updater verifies. Every attestant holds
/// one of each: the ECDSA P-384 key signs through cosign (SHA-384, logged in
/// Rekor) and the ML-DSA-87 key signs detached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestantKeyAlgorithm {
    EcdsaP384,
    MlDsa87,
}

impl AttestantKeyAlgorithm {
    /// Short canonical name suitable for log lines and error messages.
    pub fn name(self) -> &'static str {
        match self {
            AttestantKeyAlgorithm::EcdsaP384 => "ECDSA-P384",
            AttestantKeyAlgorithm::MlDsa87 => "ML-DSA-87",
        }
    }
}

const ACCEPTED: &str = "the updater accepts only ECDSA-P384 (SHA-384) and ML-DSA-87 attestant keys";

/// Inspect a PKIX SubjectPublicKeyInfo DER blob and classify it into one
/// of the [`AttestantKeyAlgorithm`] variants. Dispatches on the SPKI's
/// AlgorithmIdentifier OID:
///
/// - `1.2.840.10045.2.1` (id-ecPublicKey) with P-384 curve params →
///   [`AttestantKeyAlgorithm::EcdsaP384`].
/// - `2.16.840.1.101.3.4.3.19` (id-ml-dsa-87) →
///   [`AttestantKeyAlgorithm::MlDsa87`].
/// - Anything else (ECDSA P-256 or P-521, Ed25519, RSA, …) → `Err` naming
///   the algorithm where it is a common one.
pub fn classify_attestant_spki_algorithm(
    spki_der: &[u8],
) -> Result<AttestantKeyAlgorithm, AppError> {
    use der::Decode;
    let refuse = |what: &str| AppError::Update {
        message: format!("attestant key is {what}; {ACCEPTED}"),
    };
    let spki = spki::SubjectPublicKeyInfo::<spki::der::Any, spki::der::asn1::BitString>::from_der(
        spki_der,
    )
    .map_err(|e| AppError::Update {
        message: format!("parsing SPKI DER for attestant key classification: {e}"),
    })?;
    match spki.algorithm.oid.as_bytes() {
        // id-ecPublicKey  (1.2.840.10045.2.1)
        [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01] => {
            let curve_oid_any = spki.algorithm.parameters.ok_or_else(|| AppError::Update {
                message: "ecPublicKey SPKI is missing curve parameters".into(),
            })?;
            let curve_oid = curve_oid_any
                .decode_as::<spki::ObjectIdentifier>()
                .map_err(|e| AppError::Update {
                    message: format!("parsing ec curve OID: {e}"),
                })?;
            match curve_oid.as_bytes() {
                // secp384r1 (P-384) — 1.3.132.0.34
                [0x2b, 0x81, 0x04, 0x00, 0x22] => Ok(AttestantKeyAlgorithm::EcdsaP384),
                // prime256v1 (P-256) — 1.2.840.10045.3.1.7
                [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07] => Err(refuse("ECDSA-P256")),
                // secp521r1 (P-521) — 1.3.132.0.35
                [0x2b, 0x81, 0x04, 0x00, 0x23] => Err(refuse("ECDSA-P521")),
                other => Err(refuse(&format!("ECDSA on curve OID bytes {other:?}"))),
            }
        }
        // id-ml-dsa-87 (2.16.840.1.101.3.4.3.19)
        [0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x13] => {
            Ok(AttestantKeyAlgorithm::MlDsa87)
        }
        // id-Ed25519 (1.3.101.112)
        [0x2b, 0x65, 0x70] => Err(refuse("Ed25519")),
        // id-rsaEncryption (1.2.840.113549.1.1.1) — common cosign / PIV
        // failure mode, named so the operator learns the actual algorithm.
        [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01] => Err(refuse("RSA")),
        other => Err(refuse(&format!("of algorithm OID bytes {other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// Small encoders
// ---------------------------------------------------------------------------

fn hex_encode(bytes: &[u8]) -> String {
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

    // Build a minimal SubjectPublicKeyInfo carrying just an algorithm OID
    // (plus optional params, plus an empty BIT STRING for the key bits) so
    // the classifier sees a well-formed SPKI DER. The classifier only
    // inspects the AlgorithmIdentifier, so the key bits' contents don't
    // matter — only the structural validity required by `from_der`.
    fn synthetic_spki(alg_oid: &str, ec_curve_oid: Option<&str>) -> Vec<u8> {
        use der::Encode;
        use der::asn1::{Any, BitString};
        let params = ec_curve_oid.map(|curve| {
            let curve = spki::ObjectIdentifier::new(curve).expect("valid test curve OID");
            Any::from(curve)
        });
        let alg_id = spki::AlgorithmIdentifier {
            oid: spki::ObjectIdentifier::new(alg_oid).expect("valid test alg OID"),
            parameters: params,
        };
        let spki_obj = spki::SubjectPublicKeyInfo {
            algorithm: alg_id,
            subject_public_key: BitString::from_bytes(&[0u8; 32]).unwrap(),
        };
        spki_obj.to_der().expect("encoding synthetic SPKI")
    }

    #[test]
    fn classify_accepts_p384() {
        // id-ecPublicKey + secp384r1
        let der = synthetic_spki("1.2.840.10045.2.1", Some("1.3.132.0.34"));
        assert_eq!(
            classify_attestant_spki_algorithm(&der).unwrap(),
            AttestantKeyAlgorithm::EcdsaP384
        );
    }

    #[test]
    fn classify_accepts_ml_dsa_87() {
        let der = synthetic_spki("2.16.840.1.101.3.4.3.19", None);
        assert_eq!(
            classify_attestant_spki_algorithm(&der).unwrap(),
            AttestantKeyAlgorithm::MlDsa87
        );
        // ML-DSA-65 is not an attestant key.
        let der = synthetic_spki("2.16.840.1.101.3.4.3.18", None);
        assert!(classify_attestant_spki_algorithm(&der).is_err());
    }

    #[test]
    fn classify_names_the_refused_algorithm() {
        for (alg, curve, name) in [
            (
                "1.2.840.10045.2.1",
                Some("1.2.840.10045.3.1.7"),
                "ECDSA-P256",
            ),
            ("1.2.840.10045.2.1", Some("1.3.132.0.35"), "ECDSA-P521"),
            ("1.3.101.112", None, "Ed25519"),
            ("1.2.840.113549.1.1.1", None, "RSA"),
        ] {
            let err = classify_attestant_spki_algorithm(&synthetic_spki(alg, curve)).unwrap_err();
            let msg = format!("{err}");
            assert!(
                msg.contains(name) && msg.contains("ECDSA-P384") && msg.contains("ML-DSA-87"),
                "{name}: {msg}"
            );
        }
    }

    #[test]
    fn classify_rejects_unknown_algorithm() {
        // Random unassigned-looking OID — should fall through to the
        // generic rejection.
        let der = synthetic_spki("1.2.3.4.5", None);
        assert!(classify_attestant_spki_algorithm(&der).is_err());
    }
}
