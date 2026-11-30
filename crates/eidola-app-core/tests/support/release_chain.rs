//! Local, deterministic signing keys for release-statement tests. The CI
//! manifest and human prose keep their real v0.0.8 signatures and log proofs.
use base64::Engine;
use ed25519_dalek::{Signer, SigningKey, pkcs8::EncodePublicKey};
use eidola_app_core::updater::{ReleaseIndex, ReleasePins};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn signer() -> SigningKey {
    SigningKey::from_bytes(&[17; 32])
}
fn log() -> SigningKey {
    SigningKey::from_bytes(&[29; 32])
}
fn der(key: &SigningKey) -> Vec<u8> {
    key.verifying_key()
        .to_public_key_der()
        .unwrap()
        .as_bytes()
        .to_vec()
}
fn b64(bytes: impl AsRef<[u8]>) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub fn pin(pins: &mut ReleasePins) {
    pins.trusted_attestant_fingerprints
        .push(hex::encode(Sha256::digest(der(&signer()))));
    pins.test_rekor_key = Some(der(&log()));
}

pub fn upgrade(index: &mut Value, manifest: &[u8], signature_url: String) {
    let policy = ReleasePins::embedded().update_policy_sha256;
    index["schema_version"] = 3.into();
    index["artifacts"] = json!({});
    index["transition"] = json!({
        "artifact_manifest_sha256": hex::encode(Sha256::digest(manifest)),
        "required_policy_sha256": policy,
        "installed_policy_sha256": policy,
    });
    index["release_signatures"] = json!([{ "url": signature_url }]);
}

pub fn sign(index: &Value) -> Vec<u8> {
    let index: ReleaseIndex = serde_json::from_value(index.clone()).unwrap();
    let bytes = eidola_attestation::update_policy::release_statement(&index).unwrap();
    signed_blob(&bytes)
}

fn signed_blob(bytes: &[u8]) -> Vec<u8> {
    let sig = signer().sign(bytes);
    let pem = format!(
        "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
        b64(der(&signer()))
    );
    let digest = Sha256::digest(bytes);
    let body = serde_json::to_vec(&json!({
        "apiVersion": "0.0.1", "kind": "hashedrekord", "spec": {
            "data": {"hash": {"algorithm": "sha256", "value": hex::encode(digest)}},
            "signature": {"content": b64(sig.to_bytes()), "publicKey": {"content": b64(pem)}},
        }
    }))
    .unwrap();
    let body_b64 = b64(&body);
    let log_id = Sha256::digest(der(&log()));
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
        "messageSignature": {"messageDigest": {"algorithm": "SHA2_256", "digest": b64(digest)}, "signature": b64(sig.to_bytes())},
    })).unwrap()
}
