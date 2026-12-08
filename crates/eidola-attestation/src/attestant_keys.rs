//! The keys a trust policy pins for each human attestant, and the one
//! reading of them that the client's build script, the client and the
//! release tool share.
//!
//! An attestant is a pair of keys, and every statement an attestant makes
//! carries a signature from each over the same bytes:
//!
//! - **ECDSA P-384 with SHA-384.** A hardware key, signed through
//!   `cosign sign-blob`, so the signature is also logged in Rekor.
//! - **ML-DSA-87** (FIPS 204, pure, with a context string per statement
//!   kind). A detached signature beside the Sigstore bundle; Rekor cannot
//!   log it.
//!
//! A verifier requires both, so forging an attestant needs both keys: the
//! post-quantum leg holds if P-384 falls, and the hardware leg holds if the
//! software ML-DSA key leaks.

use anyhow::{Context, Result, bail};
use base64::Engine;
use ml_dsa::MlDsa87;
use sha2::{Digest, Sha256, Sha384};

use crate::trust_shapes::TrustedAttestant;

/// ML-DSA context for human attestation documents.
pub const ATTESTATION_CONTEXT: &[u8] = b"eidola-attestation/v1";

/// ML-DSA context for release transition statements.
pub const RELEASE_STATEMENT_CONTEXT: &[u8] = b"eidola-release-statement/v1";

/// One attestant's pinned keys, each known to parse as its algorithm.
#[derive(Clone)]
pub struct AttestantKeys {
    ecdsa_p384: p384::ecdsa::VerifyingKey,
    ecdsa_p384_spki: Vec<u8>,
    ml_dsa_87: ml_dsa::VerifyingKey<MlDsa87>,
    ml_dsa_87_spki: Vec<u8>,
}

impl AttestantKeys {
    /// Parse both keys from SubjectPublicKeyInfo DER. Either key being of
    /// another algorithm or curve is an error.
    pub fn from_spki_der(ecdsa_p384_spki: &[u8], ml_dsa_87_spki: &[u8]) -> Result<Self> {
        use ml_dsa::pkcs8::DecodePublicKey as _;
        use p384::pkcs8::DecodePublicKey as _;
        let ecdsa_p384 = p384::ecdsa::VerifyingKey::from_public_key_der(ecdsa_p384_spki)
            .map_err(|e| anyhow::anyhow!("not an ECDSA P-384 public key: {e}"))?;
        let ml_dsa_87 = ml_dsa::VerifyingKey::<MlDsa87>::from_public_key_der(ml_dsa_87_spki)
            .map_err(|e| anyhow::anyhow!("not an ML-DSA-87 public key: {e}"))?;
        Ok(Self {
            ecdsa_p384,
            ecdsa_p384_spki: ecdsa_p384_spki.to_vec(),
            ml_dsa_87,
            ml_dsa_87_spki: ml_dsa_87_spki.to_vec(),
        })
    }

    /// Parse a `trust-constants.json` entry (standard base64 SPKI DER).
    pub fn from_entry(entry: &TrustedAttestant) -> Result<Self> {
        let b64 = base64::engine::general_purpose::STANDARD;
        let p384 = b64
            .decode(&entry.ecdsa_p384_spki)
            .context("ecdsa_p384_spki is not base64")?;
        let ml_dsa = b64
            .decode(&entry.ml_dsa_87_spki)
            .context("ml_dsa_87_spki is not base64")?;
        Self::from_spki_der(&p384, &ml_dsa)
    }

    /// `sha256(SPKI DER)` of the P-384 key, lowercase hex: the fingerprint
    /// an attestation names and Rekor's entry carries.
    pub fn ecdsa_p384_fingerprint(&self) -> String {
        hex(&Sha256::digest(&self.ecdsa_p384_spki))
    }

    /// `sha256(SPKI DER)` of the ML-DSA-87 key, lowercase hex.
    pub fn ml_dsa_87_fingerprint(&self) -> String {
        hex(&Sha256::digest(&self.ml_dsa_87_spki))
    }

    pub fn ecdsa_p384_spki_der(&self) -> &[u8] {
        &self.ecdsa_p384_spki
    }

    pub fn ml_dsa_87_spki_der(&self) -> &[u8] {
        &self.ml_dsa_87_spki
    }

    /// Verify a DER ECDSA signature over `sha384(message)`.
    pub fn verify_ecdsa_p384_sha384(&self, message: &[u8], signature_der: &[u8]) -> Result<()> {
        use p384::ecdsa::signature::hazmat::PrehashVerifier as _;
        let signature = p384::ecdsa::Signature::from_der(signature_der)
            .map_err(|e| anyhow::anyhow!("ECDSA P-384 signature is not DER: {e}"))?;
        self.ecdsa_p384
            .verify_prehash(&Sha384::digest(message), &signature)
            .map_err(|_| anyhow::anyhow!("ECDSA P-384 (SHA-384) signature does not verify"))
    }

    /// Verify an encoded ML-DSA-87 signature over `message` under `context`.
    pub fn verify_ml_dsa_87(&self, message: &[u8], context: &[u8], signature: &[u8]) -> Result<()> {
        let signature = ml_dsa::Signature::<MlDsa87>::try_from(signature).map_err(|_| {
            anyhow::anyhow!(
                "ML-DSA-87 signature is {} bytes or malformed, not an encoded ML-DSA-87 signature",
                signature.len()
            )
        })?;
        if self
            .ml_dsa_87
            .verify_with_context(message, context, &signature)
        {
            Ok(())
        } else {
            bail!("ML-DSA-87 signature does not verify")
        }
    }
}

impl PartialEq for AttestantKeys {
    fn eq(&self, other: &Self) -> bool {
        self.ecdsa_p384_spki == other.ecdsa_p384_spki && self.ml_dsa_87_spki == other.ml_dsa_87_spki
    }
}

impl Eq for AttestantKeys {}

impl std::fmt::Debug for AttestantKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttestantKeys")
            .field("ecdsa_p384", &self.ecdsa_p384_fingerprint())
            .field("ml_dsa_87", &self.ml_dsa_87_fingerprint())
            .finish()
    }
}

/// Read and check a trust policy's attestants and threshold: every key parses
/// as its algorithm, no key is pinned twice, and the threshold is at least one
/// and no more than the attestants pinned. An empty set is the one exception
/// to the last rule: it pins no signer, so nothing verifies under it.
pub fn attestant_policy(
    attestants: &[TrustedAttestant],
    threshold: u32,
) -> Result<Vec<AttestantKeys>> {
    if threshold == 0 {
        bail!("min_human_attestations must be at least 1");
    }
    let keys = attestants
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            AttestantKeys::from_entry(entry).with_context(|| format!("trusted_attestants[{i}]"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut seen = std::collections::HashSet::new();
    for key in &keys {
        for spki in [key.ecdsa_p384_spki_der(), key.ml_dsa_87_spki_der()] {
            if !seen.insert(spki.to_vec()) {
                bail!("a key is pinned more than once in trusted_attestants");
            }
        }
    }
    if !keys.is_empty() && threshold as usize > keys.len() {
        bail!(
            "min_human_attestations is {threshold} but only {} attestant(s) are pinned",
            keys.len()
        );
    }
    Ok(keys)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
pub(crate) mod test_keys {
    //! Deterministic keys for tests; never pinned anywhere.
    use super::*;

    pub fn ecdsa_p384_spki(seed: u8) -> Vec<u8> {
        use p384::pkcs8::EncodePublicKey as _;
        let mut bytes = [0u8; 48];
        bytes[47] = seed;
        let key = p384::ecdsa::SigningKey::from_slice(&bytes).unwrap();
        key.verifying_key()
            .to_public_key_der()
            .unwrap()
            .as_bytes()
            .to_vec()
    }

    pub fn ml_dsa_87(seed: u8) -> ml_dsa::SigningKey<MlDsa87> {
        ml_dsa::SigningKey::<MlDsa87>::from_seed(&[seed; 32].into())
    }

    pub fn ml_dsa_87_spki(seed: u8) -> Vec<u8> {
        use ml_dsa::Keypair as _;
        use ml_dsa::pkcs8::EncodePublicKey as _;
        ml_dsa_87(seed)
            .verifying_key()
            .to_public_key_der()
            .unwrap()
            .as_bytes()
            .to_vec()
    }

    pub fn entry(p384_seed: u8, ml_dsa_seed: u8) -> TrustedAttestant {
        let b64 = base64::engine::general_purpose::STANDARD;
        TrustedAttestant {
            ecdsa_p384_spki: b64.encode(ecdsa_p384_spki(p384_seed)),
            ml_dsa_87_spki: b64.encode(ml_dsa_87_spki(ml_dsa_seed)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_keys::*;
    use super::*;

    #[test]
    fn a_policy_pins_parsed_key_pairs_under_a_reachable_threshold() {
        let keys = attestant_policy(&[entry(1, 1), entry(2, 2)], 2).unwrap();
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);
        assert_eq!(keys[0].ecdsa_p384_fingerprint().len(), 64);

        assert!(
            attestant_policy(&[entry(1, 1)], 0).is_err(),
            "zero threshold"
        );
        assert!(attestant_policy(&[entry(1, 1)], 2).is_err(), "unreachable");
        assert!(
            attestant_policy(&[entry(1, 1), entry(1, 2)], 1).is_err(),
            "a P-384 key pinned twice"
        );
        assert!(
            attestant_policy(&[entry(1, 1), entry(2, 1)], 1).is_err(),
            "an ML-DSA key pinned twice"
        );
        assert!(attestant_policy(&[], 1).unwrap().is_empty());
    }

    #[test]
    fn each_key_must_be_its_own_algorithm() {
        let b64 = base64::engine::general_purpose::STANDARD;
        let swapped = TrustedAttestant {
            ecdsa_p384_spki: b64.encode(ml_dsa_87_spki(1)),
            ml_dsa_87_spki: b64.encode(ecdsa_p384_spki(1)),
        };
        assert!(attestant_policy(&[swapped], 1).is_err());

        // P-256 in the P-384 slot.
        let p256 = "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEJsEXjtQe9u/kRQ006UUEXIt4aY7uJI4fqwrk1qBM9GyGPqZYJrflz/dWImo3wdF17ZG3kmfSe/rCiQKL3x/unQ==";
        let p256_entry = TrustedAttestant {
            ecdsa_p384_spki: p256.into(),
            ml_dsa_87_spki: b64.encode(ml_dsa_87_spki(1)),
        };
        let err = attestant_policy(&[p256_entry], 1).unwrap_err();
        assert!(format!("{err:#}").contains("P-384"), "{err:#}");
    }

    #[test]
    fn ml_dsa_verification_is_bound_to_key_message_and_context() {
        let keys = attestant_policy(&[entry(1, 1)], 1).unwrap().remove(0);
        let signing = ml_dsa_87(1);
        let signature = signing
            .expanded_key()
            .sign_deterministic(b"statement", ATTESTATION_CONTEXT)
            .unwrap()
            .encode();
        keys.verify_ml_dsa_87(b"statement", ATTESTATION_CONTEXT, &signature)
            .unwrap();
        assert!(
            keys.verify_ml_dsa_87(b"statement", RELEASE_STATEMENT_CONTEXT, &signature)
                .is_err()
        );
        assert!(
            keys.verify_ml_dsa_87(b"statemenT", ATTESTATION_CONTEXT, &signature)
                .is_err()
        );
        assert!(
            keys.verify_ml_dsa_87(b"statement", ATTESTATION_CONTEXT, &signature[1..])
                .is_err()
        );
        let other = attestant_policy(&[entry(1, 2)], 1).unwrap().remove(0);
        assert!(
            other
                .verify_ml_dsa_87(b"statement", ATTESTATION_CONTEXT, &signature)
                .is_err()
        );
    }

    #[test]
    fn p384_verification_requires_sha384() {
        use p384::ecdsa::signature::hazmat::PrehashSigner as _;
        let mut bytes = [0u8; 48];
        bytes[47] = 1;
        let signing = p384::ecdsa::SigningKey::from_slice(&bytes).unwrap();
        let keys = attestant_policy(&[entry(1, 1)], 1).unwrap().remove(0);
        let sign = |prehash: &[u8]| -> Vec<u8> {
            let sig: p384::ecdsa::Signature = signing.sign_prehash(prehash).unwrap();
            sig.to_der().as_bytes().to_vec()
        };
        keys.verify_ecdsa_p384_sha384(b"blob", &sign(&Sha384::digest(b"blob")))
            .unwrap();
        let err = keys
            .verify_ecdsa_p384_sha384(b"blob", &sign(&Sha256::digest(b"blob")))
            .unwrap_err();
        assert!(format!("{err}").contains("SHA-384"), "{err}");
    }

    /// cosign v3's own output for a P-384 key: `cosign sign-blob --key` over
    /// `statement.txt` writes a bundle whose digest is SHA2_384, and its
    /// signature verifies here.
    #[test]
    fn cosign_signs_p384_keys_over_sha384() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cosign-p384");
        let statement = std::fs::read(format!("{dir}/statement.txt")).unwrap();
        let pem = std::fs::read_to_string(format!("{dir}/key.pub")).unwrap();
        let bundle: serde_json::Value =
            serde_json::from_slice(&std::fs::read(format!("{dir}/statement.bundle.json")).unwrap())
                .unwrap();
        let b64 = base64::engine::general_purpose::STANDARD;
        let spki = b64
            .decode(
                pem.lines()
                    .filter(|l| !l.starts_with("-----"))
                    .collect::<String>(),
            )
            .unwrap();
        let keys = AttestantKeys::from_spki_der(&spki, &ml_dsa_87_spki(1)).unwrap();
        let signature = &bundle["messageSignature"];
        assert_eq!(signature["messageDigest"]["algorithm"], "SHA2_384");
        assert_eq!(
            b64.decode(signature["messageDigest"]["digest"].as_str().unwrap())
                .unwrap(),
            Sha384::digest(&statement).to_vec()
        );
        let der = b64
            .decode(signature["signature"].as_str().unwrap())
            .unwrap();
        keys.verify_ecdsa_p384_sha384(&statement, &der).unwrap();
        assert!(keys.verify_ecdsa_p384_sha384(b"another", &der).is_err());
    }

    /// OpenSSL's ML-DSA-87 (`genpkey -algorithm ML-DSA-87`, `pkeyutl -sign
    /// -pkeyopt context-string:…`): its SPKI is the one this crate derives
    /// from the same seed, and its signature verifies under the same context
    /// and no other.
    #[test]
    fn openssl_ml_dsa_87_interoperates() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ml-dsa-87-openssl"
        );
        let spki = std::fs::read(format!("{dir}/key.spki.der")).unwrap();
        let statement = std::fs::read(format!("{dir}/statement.txt")).unwrap();
        let signature = std::fs::read(format!("{dir}/statement.sig")).unwrap();
        // `-pkeyopt hexseed:` of 32 bytes of 0x07.
        assert_eq!(spki, ml_dsa_87_spki(7));
        let keys = AttestantKeys::from_spki_der(&ecdsa_p384_spki(1), &spki).unwrap();
        keys.verify_ml_dsa_87(&statement, ATTESTATION_CONTEXT, &signature)
            .unwrap();
        assert!(
            keys.verify_ml_dsa_87(&statement, RELEASE_STATEMENT_CONTEXT, &signature)
                .is_err()
        );
    }
}
