//! Integration tests for the updater's `FixturesFetcher` mode.
//!
//! The fixtures path exists so the verifier pipeline can be re-run against
//! captured release bytes without re-tagging on GitHub each iteration.
//! These tests exercise the dev-mode plumbing — they prove the fixtures
//! `Fetcher` reads the right file at each pipeline stage, and that the
//! verifier reaches the cryptographic stages with on-disk bytes — but they
//! do **not** attempt to construct a fully-passing crypto run. That would
//! require real Fulcio certs, Rekor entries, cosign-emitted blob
//! signatures, etc., none of which we want to invent here.
//!
//! TODO: capture a real `v0.0.1` release set into
//! `tests/fixtures/v0.0.1/` once the first signed release lands. With real
//! bytes, this file can additionally assert the full pipeline reaches the
//! `present` stage and yields a `ReleaseSummary`.

use std::path::Path;

use eidola_app_core::updater::{self, Fetcher, VerifyOptions};

/// Build a minimal `release.json` fixture that parses cleanly and advances
/// past the discover/schema/continuity stages, then references an
/// `artifact-manifest.json` and `artifact-manifest.json.sigstore` from the
/// same fixtures dir (so the URL→filename mapping is exercised).
fn write_minimal_fixture(dir: &Path) {
    let release_json = r#"{
        "schema_version": 6,
        "release_notes": "Notes.",
        "version": "9.9.9",
        "git_commit": "9c3a000000000000000000000000000000000001",
        "git_tag": "v9.9.9",
        "released_at": "2026-05-26T17:00:00Z",
        "artifact_manifest": {
            "url": "https://example.com/v9.9.9/artifact-manifest.json",
            "sigstore_bundle_url": "https://example.com/v9.9.9/artifact-manifest.json.sigstore"
        },
        "human_attestations": [{
            "attestant_id": "test-attestant",
            "url": "https://example.com/v9.9.9/attestation-test-attestant.json",
            "bundle_url": "https://example.com/v9.9.9/attestation-test-attestant.json.sigstore"
        }]
    }"#;
    let mut index: serde_json::Value = serde_json::from_str(release_json).unwrap();
    index["human_attestations"][0]["ml_dsa_87_signature_url"] =
        "https://example.com/v9.9.9/attestation-test-attestant.ml-dsa-87.sig".into();
    index["artifacts"] = serde_json::json!({});
    index["release_signatures"] = serde_json::json!([]);
    index["previous_release"] = serde_json::json!({"version":"0.0.1", "git_commit":"a".repeat(40)});
    let policy = updater::ReleasePins::embedded().update_policy_sha256;
    index["transition"] = serde_json::json!({"artifact_manifest_sha256":"a".repeat(64), "required_policy_sha256":policy, "installed_policy_sha256":policy, "contents": eidola_attestation::trust_shapes::ReleaseContents::new("Notes.").unwrap()});
    std::fs::write(
        dir.join("release.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();

    // Garbage but non-empty — the goal is to make the verifier reach the CI
    // sigstore stage and reject these bytes there, proving the fetch
    // plumbing routed them correctly.
    std::fs::write(dir.join("artifact-manifest.json"), b"not a real manifest").unwrap();
    std::fs::write(
        dir.join("artifact-manifest.json.sigstore"),
        b"not a real sigstore bundle",
    )
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn fixtures_fetcher_reaches_verify_ci_with_local_bytes() {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_fixture(dir.path());

    let fetcher = Fetcher::fixtures(dir.path());
    let opts = VerifyOptions { verbose: false };

    // The index names the installed version as its predecessor.
    let result = updater::check_for_update_with(&fetcher, opts, "0.0.1").await;

    let err = result.expect_err("expected verifier to fail at verify-ci with garbage bundle");
    let msg = format!("{err}");
    // The CI Sigstore stage should reject "not a real sigstore bundle" with
    // a JSON parse failure — that's the stage we want to have reached.
    assert!(
        msg.contains("Sigstore bundle") || msg.contains("sigstore") || msg.contains("bundle"),
        "expected verify-ci-stage error, got: {msg}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn fixtures_fetcher_no_update_when_version_not_newer() {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_fixture(dir.path());

    let fetcher = Fetcher::fixtures(dir.path());
    let opts = VerifyOptions::default();

    // Same version as the fixture ⇒ no update; verifier returns Ok(None)
    // *before* touching any of the bogus manifest/bundle bytes.
    let summary = updater::check_for_update_with(&fetcher, opts, "9.9.9")
        .await
        .expect("same-version path should be Ok(None)");
    assert!(summary.is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn fixtures_fetcher_finds_no_update_when_release_json_missing() {
    let dir = tempfile::tempdir().unwrap();
    // Deliberately do not write release.json: the fixtures counterpart of
    // nothing being marked latest, which is not an update and not an error.

    let fetcher = Fetcher::fixtures(dir.path());
    let opts = VerifyOptions::default();

    let summary = updater::check_for_update_with(&fetcher, opts, "0.0.1")
        .await
        .expect("a missing release.json is no release, not a failure");
    assert!(summary.is_none());
}
