//! Real-bytes fixture test for the human-attestation verifier.
//!
//! The fixture under `tests/fixtures/human_attestation/` was produced
//! with a *throwaway* ECDSA P-256 `cosign generate-key-pair` keypair (no
//! passphrase, immediately discarded), then `cosign sign-blob
//! --bundle …` against a synthetic `attestation.json`, and logged in the
//! public Rekor.
//!
//! The updater accepts only ECDSA P-384 attestant keys in a bundle, so it
//! refuses this one by its algorithm. That rejection is what this test
//! asserts: every step before it (bundle parse, body parse, public key
//! extraction from cosign's real output) succeeded, and a P-256 signature,
//! however well formed and logged, never counts.
use eidola_app_core::updater::{self, ReleaseIndex, trust};

const ATTESTATION: &[u8] = include_bytes!("fixtures/human_attestation/attestation.json");
const BUNDLE: &[u8] = include_bytes!("fixtures/human_attestation/bundle.json");

fn synthetic_release() -> ReleaseIndex {
    // Mirrors the synthetic attestation prose under
    // `tests/fixtures/human_attestation/attestation.json` — the verifier
    // cross-checks every field, so these must match.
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
            "human_attestations": [{
                "attestant_id": "throwaway",
                "url": "https://example.com/attestation-throwaway.json",
                "bundle_url": "https://example.com/attestation-throwaway.bundle.json"
            }]
        }"#,
    )
    .unwrap()
}

#[test]
fn a_logged_p256_attestation_is_refused_by_its_algorithm() {
    let release = synthetic_release();
    let trust = trust::load().expect("loading embedded sigstore trust root");

    let err = updater::human_attestation::verify_human_attestation(
        ATTESTATION,
        BUNDLE,
        &[],
        &release,
        &trust,
    )
    .expect_err("a P-256 attestant key must be refused");

    let msg = format!("{err}");
    // The algorithm refusal is the expected failure mode. Any earlier-stage
    // error (bundle parse, body parse, public key extraction) means the
    // verifier broke for cosign output.
    assert!(
        msg.contains("attestant key is ECDSA-P256")
            && msg.contains("accepts only ECDSA-P384 (SHA-384) and ML-DSA-87"),
        "expected the P-256 key to be refused by its algorithm, got: {msg}"
    );
}
