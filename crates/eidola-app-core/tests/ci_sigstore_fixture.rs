//! Fixture tests for the CI Sigstore verifier, end to end through the
//! `hashedrekord` body parser that `ci_sigstore::tests`' placeholder
//! bundles never reach.
//!
//! - v0.0.8's captured bundle, from the public Fulcio and Rekor: a P-256
//!   leaf signing SHA-256, which this build refuses, at its digest and (with
//!   the digest relabelled) at its curve, after the real Fulcio chain walk.
//! - A synthetic bundle in the shape the signing workflow now asks cosign
//!   for (P-384 leaf, SHA-384) from a local CA and log, which verifies.
//!
//!     cargo test -p eidola-app-core --test ci_sigstore_fixture

#[path = "support/release_chain.rs"]
mod release_chain;

use eidola_app_core::updater::{ci_sigstore, trust};

/// The CI identity clients pinned when v0.0.8 was signed.
const V0_0_8_IDENTITY_PATTERN: &str =
    "https://github.com/eidola-ai/eidola/.github/workflows/tinfoil-build.yml@refs/tags/v*";
const MANIFEST: &[u8] = include_bytes!("fixtures/v0.0.8/artifact-manifest.json");
const BUNDLE: &[u8] = include_bytes!("fixtures/v0.0.8/artifact-manifest.json.sigstore");

/// v0.0.8's real bundle: a P-256 Fulcio leaf signing SHA-256, cosign's
/// default. Refused at its digest.
#[test]
fn the_v0_0_8_bundle_is_refused_for_signing_sha256() {
    let trust = trust::load().expect("loading embedded sigstore trust root");
    let err = ci_sigstore::verify_ci_signature_with(
        MANIFEST,
        BUNDLE,
        &trust,
        V0_0_8_IDENTITY_PATTERN,
        "https://token.actions.githubusercontent.com",
    )
    .expect_err("a SHA-256 CI signature must be refused");
    assert!(err.to_string().contains("expected `SHA2_384`"), "{err}");
}

/// The same real bundle with its digest relabelled as SHA-384 reaches the
/// chain walk: the genuine Fulcio chain verifies, and the genuine P-256
/// leaf is then refused for its curve, before any signature is checked.
#[test]
fn a_real_p256_fulcio_leaf_is_refused_for_its_curve() {
    use base64::Engine;
    use sha2::{Digest, Sha384};
    let mut bundle: serde_json::Value = serde_json::from_slice(BUNDLE).unwrap();
    bundle["messageSignature"]["messageDigest"] = serde_json::json!({
        "algorithm": "SHA2_384",
        "digest": base64::engine::general_purpose::STANDARD.encode(Sha384::digest(MANIFEST)),
    });
    let trust = trust::load().expect("loading embedded sigstore trust root");
    let err = ci_sigstore::verify_ci_signature_with(
        MANIFEST,
        &serde_json::to_vec(&bundle).unwrap(),
        &trust,
        V0_0_8_IDENTITY_PATTERN,
        "https://token.actions.githubusercontent.com",
    )
    .expect_err("a P-256 leaf must be refused");
    assert!(
        err.to_string().contains("leaf cert key is ECDSA P-256"),
        "{err}"
    );
}

/// The embedded trust root with the local Fulcio CA and log added.
fn local_trust() -> trust::TrustedRoot {
    let mut pins = eidola_app_core::updater::ReleasePins::embedded();
    release_chain::pin(&mut pins);
    let mut trust = trust::load().expect("loading embedded sigstore trust root");
    let log = pins.test_rekor_key.unwrap();
    trust.rekor_keys.push(trust::RekorKey {
        log_id: {
            use sha2::Digest;
            sha2::Sha256::digest(&log).into()
        },
        spki_der: log,
        key_details: trust::KeyDetails::Ed25519,
        valid_from: 0,
        valid_until: None,
    });
    trust.fulcio_cas.insert(
        0,
        trust::FulcioCa {
            cert_chain_der: vec![pins.test_fulcio_root.unwrap()],
            valid_from: 0,
            valid_until: None,
        },
    );
    trust
}

/// The shape the signing workflow now produces: a P-384 Fulcio leaf signing
/// SHA-384. Synthetic: a local CA and log stand in for Fulcio and Rekor,
/// so what this proves is the verifier's side; that the public Fulcio and
/// Rekor issue and log this shape is shown only by a release run.
#[test]
fn a_p384_leaf_signing_sha384_verifies() {
    let bundle = release_chain::ci_sign(MANIFEST, "v0.0.8");
    let verified = ci_sigstore::verify_ci_signature_with(
        MANIFEST,
        &bundle,
        &local_trust(),
        V0_0_8_IDENTITY_PATTERN,
        "https://token.actions.githubusercontent.com",
    )
    .expect("a P-384/SHA-384 CI signature verifies");
    assert_eq!(verified.ci_identity, release_chain::ci_identity("v0.0.8"));
    assert_eq!(
        verified.manifest_sha256,
        <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(MANIFEST))
    );

    // The embedded pin names the dedicated signing workflow, so the same
    // signature under the retired workflow's identity does not satisfy it.
    let err = ci_sigstore::verify_ci_signature(MANIFEST, &bundle, &local_trust())
        .expect_err("a tinfoil-build.yml signature must not satisfy the embedded pin");
    assert!(
        err.to_string()
            .contains("not from the pinned release identity"),
        "{err}"
    );
}
