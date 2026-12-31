//! A local, deterministic attestant, transparency log and Fulcio CA for
//! release tests. Every human signature (attestation prose and release
//! statement) is made here, by an attestant holding an ECDSA P-384 and an
//! ML-DSA-87 key, and the CI workflow's manifest signature comes from an
//! ECDSA P-384 leaf the local CA issues; all are logged in a throwaway log.
//! The real chain, signature, digest, SET and inclusion checks run over all
//! of it.
#![allow(dead_code)]

use base64::Engine;
use ed25519_dalek::{Signer, SigningKey, pkcs8::EncodePublicKey};
use eidola_app_core::updater::{ReleaseIndex, ReleasePins};
use eidola_attestation::attestant_keys::{
    ATTESTATION_CONTEXT, AttestantKeys, RELEASE_STATEMENT_CONTEXT,
};
use eidola_attestation::trust_shapes::ReleaseContents;
use eidola_attestation::update_policy::{ATTESTATION_SCHEMA, RELEASE_SCHEMA};
use serde_json::{Value, json};
use sha2::{Digest, Sha256, Sha384};
use std::sync::LazyLock;

/// The captured v0.0.8 manifest and an attestation of it by the local
/// attestant, in the shape clients read: the manifest also names the
/// privacy document the attestation speaks of.
static V0_0_8: LazyLock<(Vec<u8>, Vec<u8>)> = LazyLock::new(|| {
    let captured = include_bytes!("../fixtures/v0.0.8/artifact-manifest.json");
    let attestation = include_str!("../fixtures/v0.0.8/attestation-throwaway.json");
    let mut manifest: Value = serde_json::from_slice(captured).unwrap();
    let document: Value = serde_json::from_str(attestation).unwrap();
    manifest["privacy_guarantees_sha256"] = document["privacy_guarantees_doc_sha256"].clone();
    let manifest = serde_json::to_vec_pretty(&manifest).unwrap();
    let attestation = attestation.replace(
        &hex::encode(Sha256::digest(captured)),
        &hex::encode(Sha256::digest(&manifest)),
    );
    assert_eq!(document["schema_version"], ATTESTATION_SCHEMA);
    (manifest, attestation.into_bytes())
});

pub fn fixture_manifest() -> &'static [u8] {
    &V0_0_8.0
}

/// An attestation of the v0.0.8 release, naming the sha256 of
/// [`fixture_manifest`] and the local attestant's P-384 key.
pub fn fixture_attestation() -> &'static [u8] {
    &V0_0_8.1
}

/// One signed statement: the Sigstore bundle of the P-384 signature, and
/// the detached ML-DSA-87 signature.
pub struct Signed {
    pub bundle: Vec<u8>,
    pub ml_dsa: Vec<u8>,
}

/// The pinned attestant; [`OTHER`] is one no test context pins.
pub const ATTESTANT: u8 = 17;
pub const OTHER: u8 = 18;

fn ecdsa_p384(who: u8) -> p384::ecdsa::SigningKey {
    let mut scalar = [0u8; 48];
    scalar[47] = who;
    p384::ecdsa::SigningKey::from_slice(&scalar).unwrap()
}
fn ml_dsa(who: u8) -> ml_dsa::SigningKey<ml_dsa::MlDsa87> {
    ml_dsa::SigningKey::from_seed(&[who; 32].into())
}
fn log() -> SigningKey {
    SigningKey::from_bytes(&[29; 32])
}
/// Attestant `who`'s P-384 public key, SPKI DER.
pub fn ecdsa_p384_spki(who: u8) -> Vec<u8> {
    use p384::pkcs8::EncodePublicKey as _;
    ecdsa_p384(who)
        .verifying_key()
        .to_public_key_der()
        .unwrap()
        .as_bytes()
        .to_vec()
}
fn ml_dsa_spki(who: u8) -> Vec<u8> {
    use ml_dsa::Keypair as _;
    use ml_dsa::pkcs8::EncodePublicKey as _;
    ml_dsa(who)
        .verifying_key()
        .to_public_key_der()
        .unwrap()
        .as_bytes()
        .to_vec()
}
fn log_der() -> Vec<u8> {
    log()
        .verifying_key()
        .to_public_key_der()
        .unwrap()
        .as_bytes()
        .to_vec()
}
fn b64(bytes: impl AsRef<[u8]>) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The throwaway attestant's pinned keys.
pub fn attestant() -> AttestantKeys {
    keys(ATTESTANT)
}

pub fn keys(who: u8) -> AttestantKeys {
    AttestantKeys::from_spki_der(&ecdsa_p384_spki(who), &ml_dsa_spki(who)).unwrap()
}

/// `sha256(SPKI DER)` of the throwaway attestant's P-384 key: what its
/// attestations name.
pub fn fingerprint() -> String {
    attestant().ecdsa_p384_fingerprint()
}

/// Trust the throwaway attestant, log and Fulcio CA.
pub fn pin(pins: &mut ReleasePins) {
    pins.trusted_attestants.push(attestant());
    pins.test_rekor_key = Some(log_der());
    pins.test_fulcio_root = Some(fulcio_root_der());
}

/// Raise a release index to the current schema: notes, an artifacts index, a
/// transition whose inventory is `attestations`, release signatures at `signature_url` and
/// `ml_dsa_signature_url`, and each attestation's ML-DSA-87 signature
/// beside its bundle (`….bundle.json` → `….ml-dsa-87.sig`).
pub fn upgrade(
    index: &mut Value,
    manifest: &[u8],
    attestations: &[(&str, &[u8])],
    signature_url: String,
    ml_dsa_signature_url: String,
) {
    let policy = ReleasePins::embedded().update_policy_sha256;
    let notes = "Fixture release.\n";
    let mut contents = ReleaseContents::new(notes).unwrap();
    for (id, document) in attestations {
        contents.record(id, document).unwrap();
    }
    index["schema_version"] = RELEASE_SCHEMA.into();
    index["release_notes"] = notes.into();
    index["artifacts"] = json!({});
    index["transition"] = json!({
        "artifact_manifest_sha256": hex::encode(Sha256::digest(manifest)),
        "required_policy_sha256": policy,
        "installed_policy_sha256": policy,
        "contents": contents,
    });
    index["release_signatures"] = json!([{
        "url": signature_url,
        "ml_dsa_87_signature_url": ml_dsa_signature_url,
    }]);
    for attestation in index["human_attestations"].as_array_mut().unwrap() {
        let bundle_url = attestation["bundle_url"].as_str().unwrap().to_owned();
        attestation["ml_dsa_87_signature_url"] =
            bundle_url.replace(".bundle.json", ".ml-dsa-87.sig").into();
    }
}

/// Sign a release index's statement as the pinned attestant.
pub fn sign(index: &Value) -> Signed {
    sign_as(ATTESTANT, index)
}

/// Sign a release index's statement as attestant `who`.
pub fn sign_as(who: u8, index: &Value) -> Signed {
    let index: ReleaseIndex = serde_json::from_value(index.clone()).unwrap();
    let bytes = eidola_attestation::update_policy::release_statement(&index).unwrap();
    signed_blob(who, &bytes, RELEASE_STATEMENT_CONTEXT)
}

/// Sign an attestation document as the pinned attestant.
pub fn attest(attestation: &[u8]) -> Signed {
    signed_blob(ATTESTANT, attestation, ATTESTATION_CONTEXT)
}

/// Attestant `who`'s P-384 signature (DER) over a caller-chosen prehash.
pub fn ecdsa_p384_sign_prehash(who: u8, prehash: &[u8]) -> Vec<u8> {
    use p384::ecdsa::signature::hazmat::PrehashSigner as _;
    let sig: p384::ecdsa::Signature = ecdsa_p384(who).sign_prehash(prehash).unwrap();
    sig.to_der().as_bytes().to_vec()
}

/// Both of attestant `who`'s signatures over `bytes`, the P-384 one logged
/// as cosign does.
pub fn signed_blob(who: u8, bytes: &[u8], context: &[u8]) -> Signed {
    let digest = Sha384::digest(bytes);
    let signature = ecdsa_p384_sign_prehash(who, &digest);
    let ml_dsa = ml_dsa(who)
        .expanded_key()
        .sign_deterministic(bytes, context)
        .unwrap()
        .encode()
        .to_vec();
    Signed {
        bundle: logged_bundle(
            "sha384",
            "SHA2_384",
            &digest,
            &signature,
            &ecdsa_p384_spki(who),
        ),
        ml_dsa,
    }
}

/// A bundle for any digest, signature and key, logged in the throwaway
/// log, for tests of what the verifier refuses.
pub fn logged_bundle(
    body_algorithm: &str,
    bundle_algorithm: &str,
    digest: &[u8],
    signature: &[u8],
    spki: &[u8],
) -> Vec<u8> {
    let pem = format!(
        "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
        b64(spki)
    );
    let body = serde_json::to_vec(&json!({
        "apiVersion": "0.0.1", "kind": "hashedrekord", "spec": {
            "data": {"hash": {"algorithm": body_algorithm, "value": hex::encode(digest)}},
            "signature": {"content": b64(signature), "publicKey": {"content": b64(pem)}},
        }
    }))
    .unwrap();
    let body_b64 = b64(&body);
    let log_id = Sha256::digest(log_der());
    let set = serde_json::to_vec(&json!({
        "body": body_b64, "integratedTime": 1_800_000_000,
        "logID": hex::encode(log_id), "logIndex": 0,
    }))
    .unwrap();
    let mut leaf = vec![0];
    leaf.extend_from_slice(&body);
    serde_json::to_vec(&json!({
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {
            "publicKey": {"hint": "test release signer"},
            "tlogEntries": [{
                "logIndex": "0", "logId": {"keyId": b64(log_id)},
                "kindVersion": {"kind": "hashedrekord", "version": "0.0.1"},
                "integratedTime": "1800000000",
                "inclusionPromise": {"signedEntryTimestamp": b64(log().sign(&set).to_bytes())},
                "inclusionProof": {"logIndex": "0", "rootHash": b64(Sha256::digest(leaf)), "treeSize": "1", "hashes": []},
                "canonicalizedBody": body_b64,
            }],
        },
        "messageSignature": {"messageDigest": {"algorithm": bundle_algorithm, "digest": b64(digest)}, "signature": b64(signature)},
    })).unwrap()
}

// ---------------------------------------------------------------------------
// CI: a Fulcio CA, its leaf for the signing workflow, and the bundle cosign
// writes for `artifact-manifest.json`
// ---------------------------------------------------------------------------

/// The workflow identity the leaf names, under `tag`: the one v0.0.8's
/// clients pinned, so a test context's CI pin is unchanged.
pub fn ci_identity(tag: &str) -> String {
    format!(
        "https://github.com/eidola-ai/eidola/.github/workflows/tinfoil-build.yml@refs/tags/{tag}"
    )
}
pub const CI_ISSUER: &str = "https://token.actions.githubusercontent.com";
/// Rekor's `integratedTime` for every local entry, inside the leaf's
/// validity.
const INTEGRATED_TIME: u64 = 1_800_000_000;

fn fulcio_root_key() -> p384::ecdsa::SigningKey {
    ecdsa_p384(41)
}
fn p384_spki(key: &p384::ecdsa::SigningKey) -> Vec<u8> {
    use p384::pkcs8::EncodePublicKey as _;
    key.verifying_key()
        .to_public_key_der()
        .unwrap()
        .as_bytes()
        .to_vec()
}
fn sign_p384(key: &p384::ecdsa::SigningKey, prehash: &[u8]) -> Vec<u8> {
    use p384::ecdsa::signature::hazmat::PrehashSigner as _;
    let sig: p384::ecdsa::Signature = key.sign_prehash(prehash).unwrap();
    sig.to_der().as_bytes().to_vec()
}

/// RFC 5280 `TBSCertificate`, for encoding: `x509_cert`'s own type is
/// read-only outside its builder.
#[derive(der::Sequence)]
struct Tbs {
    #[asn1(context_specific = "0", tag_mode = "EXPLICIT")]
    version: x509_cert::Version,
    serial_number: x509_cert::serial_number::SerialNumber,
    signature: spki::AlgorithmIdentifierOwned,
    issuer: x509_cert::name::Name,
    validity: x509_cert::time::Validity,
    subject: x509_cert::name::Name,
    subject_public_key_info: spki::SubjectPublicKeyInfoOwned,
    #[asn1(context_specific = "3", tag_mode = "EXPLICIT", optional = "true")]
    extensions: Option<x509_cert::ext::Extensions>,
}

/// RFC 5280 `Certificate`, for encoding.
#[derive(der::Sequence)]
struct SignedCertificate {
    tbs_certificate: Tbs,
    signature_algorithm: spki::AlgorithmIdentifierOwned,
    signature: der::asn1::BitString,
}

/// A certificate for `subject_spki`, signed by the root key with
/// ecdsa-with-SHA384.
fn certificate(
    subject: &str,
    subject_spki: &[u8],
    not_before: u64,
    not_after: u64,
    extensions: Option<Vec<x509_cert::ext::Extension>>,
) -> Vec<u8> {
    use der::{Decode, Encode};
    use std::str::FromStr;
    let time = |t: u64| {
        x509_cert::time::Time::UtcTime(
            der::asn1::UtcTime::from_unix_duration(std::time::Duration::from_secs(t)).unwrap(),
        )
    };
    let algorithm = spki::AlgorithmIdentifierOwned {
        oid: const_oid::db::rfc5912::ECDSA_WITH_SHA_384,
        parameters: None,
    };
    let tbs = Tbs {
        version: x509_cert::Version::V3,
        serial_number: x509_cert::serial_number::SerialNumber::new(&[1]).unwrap(),
        signature: algorithm.clone(),
        issuer: x509_cert::name::Name::from_str("CN=local fulcio").unwrap(),
        validity: x509_cert::time::Validity::new(time(not_before), time(not_after)),
        subject: x509_cert::name::Name::from_str(subject).unwrap(),
        subject_public_key_info: spki::SubjectPublicKeyInfoOwned::from_der(subject_spki).unwrap(),
        extensions,
    };
    let signature = sign_p384(&fulcio_root_key(), &Sha384::digest(tbs.to_der().unwrap()));
    SignedCertificate {
        tbs_certificate: tbs,
        signature_algorithm: algorithm,
        signature: der::asn1::BitString::from_bytes(&signature).unwrap(),
    }
    .to_der()
    .unwrap()
}

/// The local Fulcio root: self-signed, P-384.
pub fn fulcio_root_der() -> Vec<u8> {
    certificate(
        "CN=local fulcio",
        &p384_spki(&fulcio_root_key()),
        0,
        2_000_000_000,
        None,
    )
}

/// Signing context for the captured v0.0.8 manifest used by update tests.
pub const CI_COMMIT: &str = "bb7773fafbaa90d40e7c7634ff7f690b54dd9be9";
pub const RUNNER: const_oid::ObjectIdentifier =
    const_oid::ObjectIdentifier::new_unwrap("1.3.6.1.4.1.57264.1.11");
pub const SOURCE: const_oid::ObjectIdentifier =
    const_oid::ObjectIdentifier::new_unwrap("1.3.6.1.4.1.57264.1.13");
const CI_CONTEXT: &[(const_oid::ObjectIdentifier, &str)] =
    &[(RUNNER, "github-hosted"), (SOURCE, CI_COMMIT)];

/// A Fulcio leaf for `identity` over `leaf_spki`, valid around
/// [`INTEGRATED_TIME`].
fn fulcio_leaf_der(
    identity: &str,
    leaf_spki: &[u8],
    context: &[(const_oid::ObjectIdentifier, &str)],
) -> Vec<u8> {
    use der::Encode;
    let san = x509_cert::ext::pkix::SubjectAltName(vec![
        x509_cert::ext::pkix::name::GeneralName::UniformResourceIdentifier(
            der::asn1::Ia5String::new(identity).unwrap(),
        ),
    ]);
    let mut extensions = vec![
        x509_cert::ext::Extension {
            extn_id: const_oid::db::rfc5280::ID_CE_SUBJECT_ALT_NAME,
            critical: true,
            extn_value: der::asn1::OctetString::new(san.to_der().unwrap()).unwrap(),
        },
        // Fulcio's OIDC issuer extension (v1): the raw issuer URL.
        x509_cert::ext::Extension {
            extn_id: const_oid::ObjectIdentifier::new_unwrap("1.3.6.1.4.1.57264.1.1"),
            critical: false,
            extn_value: der::asn1::OctetString::new(CI_ISSUER.as_bytes()).unwrap(),
        },
    ];
    for &(extn_id, value) in context {
        let der = der::asn1::Utf8StringRef::new(value)
            .unwrap()
            .to_der()
            .unwrap();
        extensions.push(x509_cert::ext::Extension {
            extn_id,
            critical: false,
            extn_value: der::asn1::OctetString::new(der).unwrap(),
        });
    }
    certificate(
        "CN=sigstore",
        leaf_spki,
        INTEGRATED_TIME - 60,
        INTEGRATED_TIME + 540,
        Some(extensions),
    )
}

/// The CI workflow's bundle for `manifest` under `tag`: a P-384 leaf, its
/// signature over SHA-384, logged.
pub fn ci_sign(manifest: &[u8], tag: &str) -> Vec<u8> {
    ci_sign_with(manifest, tag, CI_CONTEXT)
}

/// Vary the source and runner on an otherwise valid, signed and logged leaf.
pub fn ci_sign_with(
    manifest: &[u8],
    tag: &str,
    context: &[(const_oid::ObjectIdentifier, &str)],
) -> Vec<u8> {
    let leaf_key = ecdsa_p384(43);
    let digest = Sha384::digest(manifest);
    ci_bundle(
        &fulcio_leaf_der(&ci_identity(tag), &p384_spki(&leaf_key), context),
        "sha384",
        "SHA2_384",
        &digest,
        &sign_p384(&leaf_key, &digest),
    )
}

/// A CI bundle for any leaf, digest and signature, logged in the local
/// log, for tests of what the verifier refuses.
pub fn ci_bundle(
    leaf_der: &[u8],
    body_algorithm: &str,
    bundle_algorithm: &str,
    digest: &[u8],
    signature: &[u8],
) -> Vec<u8> {
    let pem = format!(
        "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
        b64(leaf_der)
    );
    let body = serde_json::to_vec(&json!({
        "apiVersion": "0.0.1", "kind": "hashedrekord", "spec": {
            "data": {"hash": {"algorithm": body_algorithm, "value": hex::encode(digest)}},
            "signature": {"content": b64(signature), "publicKey": {"content": b64(pem)}},
        }
    }))
    .unwrap();
    let body_b64 = b64(&body);
    let log_id = Sha256::digest(log_der());
    let set = serde_json::to_vec(&json!({
        "body": body_b64, "integratedTime": INTEGRATED_TIME,
        "logID": hex::encode(log_id), "logIndex": 0,
    }))
    .unwrap();
    let mut leaf = vec![0];
    leaf.extend_from_slice(&body);
    serde_json::to_vec(&json!({
        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
        "verificationMaterial": {
            "certificate": {"rawBytes": b64(leaf_der)},
            "tlogEntries": [{
                "logIndex": "0", "logId": {"keyId": b64(log_id)},
                "kindVersion": {"kind": "hashedrekord", "version": "0.0.1"},
                "integratedTime": INTEGRATED_TIME.to_string(),
                "inclusionPromise": {"signedEntryTimestamp": b64(log().sign(&set).to_bytes())},
                "inclusionProof": {"logIndex": "0", "rootHash": b64(Sha256::digest(leaf)), "treeSize": "1", "hashes": []},
                "canonicalizedBody": body_b64,
            }],
        },
        "messageSignature": {"messageDigest": {"algorithm": bundle_algorithm, "digest": b64(digest)}, "signature": b64(signature)},
    })).unwrap()
}

/// [`ci_bundle`] for a P-256 leaf, cosign's default curve, declaring and
/// signing SHA-384, so that only the leaf's curve is wrong.
pub fn ci_sign_p256(manifest: &[u8], tag: &str) -> Vec<u8> {
    use p256::ecdsa::signature::hazmat::PrehashSigner as _;
    use p256::pkcs8::EncodePublicKey as _;
    let key = p256::ecdsa::SigningKey::from_slice(&[43; 32]).unwrap();
    let spki = key.verifying_key().to_public_key_der().unwrap();
    let digest = Sha384::digest(manifest);
    let sig: p256::ecdsa::Signature = key.sign_prehash(&digest).unwrap();
    ci_bundle(
        &fulcio_leaf_der(&ci_identity(tag), spki.as_bytes(), CI_CONTEXT),
        "sha384",
        "SHA2_384",
        &digest,
        sig.to_der().as_bytes(),
    )
}

/// The P-384 leaf's signature over SHA-256, declared as SHA-384 with the
/// right SHA-384 digest: what a verifier that prehashes P-384 with SHA-256
/// would accept.
pub fn ci_sign_p384_over_sha256(manifest: &[u8], tag: &str) -> Vec<u8> {
    let leaf_key = ecdsa_p384(43);
    ci_bundle(
        &fulcio_leaf_der(&ci_identity(tag), &p384_spki(&leaf_key), CI_CONTEXT),
        "sha384",
        "SHA2_384",
        &Sha384::digest(manifest),
        &sign_p384(&leaf_key, &Sha256::digest(manifest)),
    )
}
