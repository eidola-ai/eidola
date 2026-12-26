//! Failure-mode matrix tests for the update-notification flow
//! (`eidola_app_core::updates`), driven against wiremock fixture releases.
//! One test (at least) per row of the matrix in the module docs:
//!
//! - ok (verified update available: CI signature *and* human attestation)
//! - up to date (404 = nothing marked latest; latest not newer)
//! - CI side fails (tampered manifest, tampered signature, malformed
//!   bundle, wrong identity or issuer, manifest replayed under another tag)
//! - human side fails (none at all, an untrusted key, a tampered document,
//!   one sworn to another commit, the same attestation counted twice,
//!   fewer than the threshold)
//! - the index does not hold together (missing files, a tag that is not
//!   its version, an unsupported schema on a newer release)
//! - claims-changed (side-by-side comparison + acceptance flow)
//! - network failure (unresolvable host, HTTP 500, unreadable index)
//!
//! The cryptographic stages run **for real** in every test. The release is
//! the captured `v0.0.8`: its manifest, and a human attestation over that
//! same manifest (`tests/fixtures/v0.0.8/`), verified against the
//! *embedded* Sigstore trust root. v0.0.8's own CI signature is a P-256
//! leaf, which this build refuses (`ci_sigstore_fixture.rs`), so the
//! manifest's CI signature is made locally the way the signing workflow now
//! makes it: an ECDSA P-384 Fulcio leaf from a local CA, signing SHA-384.
//! The attestation and the release transition are signed by a
//! deterministic local attestant (P-384 and ML-DSA-87). All of them are
//! logged in a local log (`support/release_chain.rs`), and the real chain,
//! signature, digest, SET, and inclusion checks run over them; what only a
//! release run proves is that Fulcio and Rekor issue and log such
//! signatures. A test context moves two pins by default: the trusted
//! attestants, to the local attestant, and the CI identity, to the workflow
//! that signed v0.0.8 (the embedded pin names the workflow that signs
//! releases since). Rows that need a different pin (wrong identity, changed
//! expected claims, a higher threshold) move that pin in
//! `CheckContext`, never the crypto.

#[path = "support/release_chain.rs"]
mod release_chain;

use eidola_app_core::updates::{
    AcceptedClaims, CheckContext, CheckFailure, Claim, ReleaseAttestant, UpdateCheckResult,
    UpdateCheckSnapshot, UpdateState, attested_claims, check_for_update, check_outcome, classify,
    compare_claims, expected_claims,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const FIXTURE_MANIFEST: &[u8] = include_bytes!("fixtures/v0.0.8/artifact-manifest.json");
/// An attestation of the v0.0.8 release, naming the sha256 of
/// `FIXTURE_MANIFEST` and the local attestant's P-384 key.
const FIXTURE_ATTESTATION: &[u8] = include_bytes!("fixtures/v0.0.8/attestation-throwaway.json");

/// The CI signature over `FIXTURE_MANIFEST`: a P-384 leaf from the local
/// Fulcio CA for the workflow identity below, signing SHA-384, logged in
/// the local log (`support/release_chain.rs`).
fn fixture_bundle() -> Vec<u8> {
    release_chain::ci_sign(FIXTURE_MANIFEST, FIXTURE_TAG)
}

/// The workflow identity v0.0.8's manifest was signed under, as clients of
/// that era pinned it.
const FIXTURE_CI_IDENTITY_PATTERN: &str =
    "https://github.com/eidola-ai/eidola/.github/workflows/tinfoil-build.yml@refs/tags/v*";

/// The tag the fixture bundle's Fulcio identity is bound to
/// (`…tinfoil-build.yml@refs/tags/v0.0.8`).
const FIXTURE_TAG: &str = "v0.0.8";
/// The commit v0.0.8 was released from, and the one before it, as the
/// release and its attestation name them.
const FIXTURE_COMMIT: &str = release_chain::CI_COMMIT;
const FIXTURE_PREVIOUS_COMMIT: &str = "7ba323817820a04948ffc70e78955201c96c733f";
/// The installed version: the release v0.0.8 follows, so the fixture
/// release is the next one along its history.
const OLD_INSTALLED: &str = "0.0.6";

/// Where a fixture release's index is served, under the releases location.
const LATEST: &str = "/latest/download/release.json";

fn http_client() -> eidola_app_core::transport::Client {
    // reqwest's `rustls-no-provider` build refuses to construct a client
    // until a crypto provider is installed, even for plain-HTTP fixture
    // servers. Idempotent — mirrors what `AppCore::new` does.
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    reqwest::Client::builder()
        .build()
        .expect("plain http client")
        .into()
}

/// The bytes a fixture release serves. `None` leaves the file unserved,
/// which the mock answers with a 404.
#[derive(Clone)]
struct Files {
    manifest: Option<Vec<u8>>,
    bundle: Option<Vec<u8>>,
    attestation: Option<Vec<u8>>,
    attestation_bundle: Option<Vec<u8>>,
    attestation_ml_dsa: Option<Vec<u8>>,
}

impl Files {
    fn genuine() -> Self {
        let signed = release_chain::attest(FIXTURE_ATTESTATION);
        Self {
            manifest: Some(FIXTURE_MANIFEST.to_vec()),
            bundle: Some(fixture_bundle()),
            attestation: Some(FIXTURE_ATTESTATION.to_vec()),
            attestation_bundle: Some(signed.bundle),
            attestation_ml_dsa: Some(signed.ml_dsa),
        }
    }
}

/// A schema-1 `release.json` for `tag`, the shape `release-tool` writes,
/// with every URL pointing back at the mock server under the tag.
fn release_json(server_uri: &str, tag: &str) -> serde_json::Value {
    let version = tag.strip_prefix('v').unwrap_or(tag);
    let base = format!("{server_uri}/download/{tag}");
    let mut index = serde_json::json!({
        "schema_version": 1,
        "version": version,
        "git_commit": FIXTURE_COMMIT,
        "git_tag": tag,
        "released_at": "2026-05-31T23:53:54Z",
        "previous_release": { "version": "0.0.6", "git_commit": FIXTURE_PREVIOUS_COMMIT },
        "artifact_manifest": {
            "url": format!("{base}/artifact-manifest.json"),
            "sigstore_bundle_url": format!("{base}/artifact-manifest.json.sigstore"),
        },
        "human_attestations": [{
            "attestant_id": "throwaway",
            "url": format!("{base}/attestation-throwaway.json"),
            "bundle_url": format!("{base}/attestation-throwaway.bundle.json"),
        }],
    });
    release_chain::upgrade(
        &mut index,
        FIXTURE_MANIFEST,
        format!("{base}/release.bundle.json"),
        format!("{base}/release.ml-dsa-87.sig"),
    );
    index
}

/// Serve `index` as the latest release's `release.json`, and `files` under
/// `tag`. `delay` holds the index back, for the ordering tests.
async fn mount_release_with(
    server: &MockServer,
    tag: &str,
    index: serde_json::Value,
    files: Files,
    delay: Option<std::time::Duration>,
) {
    // Always sign the genuine index, before the caller's tampering.
    let signature = release_chain::sign(&release_json(&server.uri(), tag));
    for (name, bytes) in [
        ("release.bundle.json", signature.bundle),
        ("release.ml-dsa-87.sig", signature.ml_dsa),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/download/{tag}/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .mount(server)
            .await;
    }
    let mut response = ResponseTemplate::new(200).set_body_json(index);
    if let Some(delay) = delay {
        response = response.set_delay(delay);
    }
    Mock::given(method("GET"))
        .and(path(LATEST))
        .respond_with(response)
        .mount(server)
        .await;
    for (name, bytes) in [
        ("artifact-manifest.json", files.manifest),
        ("artifact-manifest.json.sigstore", files.bundle),
        ("attestation-throwaway.json", files.attestation),
        (
            "attestation-throwaway.bundle.json",
            files.attestation_bundle,
        ),
        (
            "attestation-throwaway.ml-dsa-87.sig",
            files.attestation_ml_dsa,
        ),
    ] {
        if let Some(bytes) = bytes {
            Mock::given(method("GET"))
                .and(path(format!("/download/{tag}/{name}")))
                .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
                .mount(server)
                .await;
        }
    }
}

/// Mount a complete release under `tag` with the given CI files and the
/// genuine attestation.
async fn mount_release(server: &MockServer, tag: &str, manifest: &[u8], bundle: &[u8]) {
    let files = Files {
        manifest: Some(manifest.to_vec()),
        bundle: Some(bundle.to_vec()),
        ..Files::genuine()
    };
    mount_release_with(server, tag, release_json(&server.uri(), tag), files, None).await;
}

/// Serve a fixed status for the latest release's index.
async fn mount_index_status(server: &MockServer, status: u16) {
    Mock::given(method("GET"))
        .and(path(LATEST))
        .respond_with(ResponseTemplate::new(status))
        .mount(server)
        .await;
}

/// Expected claims as of the captured v0.0.8 fixture release, which predates
/// the Linux GUI artifact (`eidola-gui-linux-amd64`, added with the Nix Linux
/// release pipeline) and still carries `artifact-manifest.json` schema 1
/// (no `archiveSha256`). The matrix tests exercise the check *mechanics*
/// against the real captured release, so the context pins the fixture-era
/// expected set — otherwise every row would collapse into `ClaimsChanged`.
/// (A real pre-linux-gui / schema-1 client checking a post-linux-gui /
/// schema-2 release seeing `ClaimsChanged` is by design: a new artifact
/// class or manifest shape is a threat-model change the user reviews once.)
///
/// The fixture's enclave block is likewise of the kernel-cmdline launch
/// model, which this build does not pin: it reads that block's three
/// members as unrecognized fields and expects the IGVM-model members in
/// their place. The fixture-era set states that reading of the block, so
/// the matrix rows stay about their own deltas
/// (`a_kernel_cmdline_enclave_block_is_a_changed_threat_model` in
/// `updates.rs` is the test of the enclave change itself).
fn fixture_expected_claims() -> Vec<Claim> {
    let mut claims: Vec<Claim> = expected_claims()
        .into_iter()
        .filter(|c| !c.key.starts_with("artifacts.eidola-gui-linux"))
        .filter(|c| !c.key.starts_with("enclave."))
        .map(|mut c| {
            if c.key == "manifest.schema_version" {
                c.value = "1".into();
            }
            c
        })
        .collect();
    for key in [
        "enclave.cmdline",
        "enclave.snp_measurement",
        "enclave.tdx_measurement",
    ] {
        claims.push(Claim {
            key: key.into(),
            value: "unrecognized field".into(),
        });
    }
    claims
}

fn ctx(server: &MockServer, installed: &str) -> CheckContext {
    let mut ctx = CheckContext::new(server.uri(), installed);
    ctx.expected_claims = fixture_expected_claims();
    ctx.pins.trusted_attestants = vec![];
    ctx.pins.ci_identity_pattern = FIXTURE_CI_IDENTITY_PATTERN.into();
    release_chain::pin(&mut ctx.pins);
    ctx
}

async fn check(server: &MockServer) -> UpdateCheckResult {
    check_for_update(&http_client(), &ctx(server, OLD_INSTALLED), None).await
}

// ---------------------------------------------------------------------------
// Row: ok — a real, verified update
// ---------------------------------------------------------------------------

const NON_WEAKENING: &str = "privacy_guarantees_not_weakened";

async fn signed_inventory(
    server: &MockServer,
    also_complete: bool,
    note: Option<&str>,
    tamper: impl FnOnce(&mut serde_json::Value),
) -> CheckContext {
    let mut omissions = vec![Some((NON_WEAKENING, note))];
    if also_complete {
        omissions.push(None);
    }
    signed_inventory_with_omissions(server, &omissions, |index, _| tamper(index)).await
}

/// A schema-6 release signed by the same local CA, log and test keys as
/// the historical fixture. Each signer omits one claim or signs in full.
async fn signed_inventory_with_omissions(
    server: &MockServer,
    omissions: &[Option<(&str, Option<&str>)>],
    tamper: impl FnOnce(&mut serde_json::Value, &mut [(String, Vec<u8>)]),
) -> CheckContext {
    use eidola_attestation::{attestant_keys::ATTESTATION_CONTEXT, trust_shapes::ReleaseContents};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    let mut ctx = ctx(server, OLD_INSTALLED);
    let mut manifest: Value = serde_json::from_slice(FIXTURE_MANIFEST).unwrap();
    let original: Value = serde_json::from_slice(FIXTURE_ATTESTATION).unwrap();
    manifest["privacy_guarantees_sha256"] = original["privacy_guarantees_doc_sha256"].clone();
    ctx.expected_claims = attested_claims(&manifest);
    let manifest = serde_json::to_vec(&manifest).unwrap();
    let hash = hex::encode(Sha256::digest(&manifest));
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    let notes = "Review obligations changed.\n";
    index["schema_version"] = 6.into();
    index["release_notes"] = notes.into();
    index["transition"]["artifact_manifest_sha256"] = hash.clone().into();
    index["human_attestations"] = json!([]);
    let mut contents = ReleaseContents::new(notes).unwrap();
    let mut assets = vec![
        (
            "artifact-manifest.json.sigstore".to_string(),
            release_chain::ci_sign(&manifest, FIXTURE_TAG),
        ),
        ("artifact-manifest.json".to_string(), manifest),
    ];
    for ((who, id), &omission) in [
        (release_chain::ATTESTANT, "alice"),
        (release_chain::OTHER, "bob"),
    ]
    .into_iter()
    .zip(omissions)
    {
        let keys = release_chain::keys(who);
        if who == release_chain::OTHER {
            ctx.pins.trusted_attestants.push(keys.clone());
        }
        let mut document: Value = serde_json::from_str(
            &original
                .to_string()
                .replace(
                    original["artifact_manifest_sha256"].as_str().unwrap(),
                    &hash,
                )
                .replace(
                    &release_chain::fingerprint(),
                    &keys.ecdsa_p384_fingerprint(),
                ),
        )
        .unwrap();
        document["schema_version"] = 2.into();
        document["attestant"]["id"] = id.into();
        if let Some((claim, note)) = omission {
            document["claims"]
                .as_object_mut()
                .unwrap()
                .remove(claim)
                .unwrap();
            if let Some(text) = note {
                document["notes"] = json!({(claim):text});
            }
        }
        let document = serde_json::to_vec(&document).unwrap();
        let signed = release_chain::signed_blob(who, &document, ATTESTATION_CONTEXT);
        contents.record(id, &document).unwrap();
        let base = format!("{}/download/{FIXTURE_TAG}/{id}", server.uri());
        index["human_attestations"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "attestant_id": id,
                "url": format!("{base}.json"),
                "bundle_url": format!("{base}.bundle.json"),
                "ml_dsa_87_signature_url": format!("{base}.ml-dsa-87.sig")
            }));
        assets.extend([
            (format!("{id}.json"), document),
            (format!("{id}.bundle.json"), signed.bundle),
            (format!("{id}.ml-dsa-87.sig"), signed.ml_dsa),
        ]);
    }
    index["transition"]["contents"] = serde_json::to_value(contents).unwrap();
    let signed = release_chain::sign(&index);
    assets.extend([
        ("release.bundle.json".to_string(), signed.bundle),
        ("release.ml-dsa-87.sig".to_string(), signed.ml_dsa),
    ]);
    // Publication authenticates the inventory and transition even if no
    // combination of these documents suffices for self-update.
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in &assets {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    let draft = serde_json::from_value(index.clone()).unwrap();
    let fetcher = eidola_app_core::updater::Fetcher::fixtures(dir.path());
    let summary = eidola_app_core::updater::verify_for_publication(&fetcher, &draft, &ctx.pins)
        .await
        .unwrap();
    assert!(summary.has_omissions());
    let mut higher_threshold = ctx.pins.clone();
    higher_threshold.min_human_attestations = 2;
    assert!(
        eidola_app_core::updater::verify_for_publication(&fetcher, &draft, &higher_threshold)
            .await
            .is_err()
    );
    tamper(&mut index, &mut assets);
    Mock::given(method("GET"))
        .and(path(LATEST))
        .respond_with(ResponseTemplate::new(200).set_body_json(index))
        .mount(server)
        .await;
    for (name, bytes) in assets {
        Mock::given(method("GET"))
            .and(path(format!("/download/{FIXTURE_TAG}/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .mount(server)
            .await;
    }
    ctx
}

#[tokio::test(flavor = "multi_thread")]
async fn complementary_omissions_still_leave_zero_complete_attestations() {
    let server = MockServer::start().await;
    let ctx = signed_inventory_with_omissions(
        &server,
        &[
            Some(("free_to_attest_truthfully", None)),
            Some((NON_WEAKENING, None)),
        ],
        |_, _| {},
    )
    .await;
    let result = check_for_update(&http_client(), &ctx, None).await;
    let UpdateCheckResult::Unverifiable {
        review: Some(review),
        ..
    } = result
    else {
        panic!("expected blocked update: {result:#?}");
    };
    assert_eq!(review.complete(), 0);
    assert_eq!(review.attestations.len(), 2);
    for (id, missing) in [
        ("alice", "free_to_attest_truthfully"),
        ("bob", NON_WEAKENING),
    ] {
        let att = review
            .attestations
            .iter()
            .find(|a| a.attestant_id == id)
            .unwrap();
        assert_eq!(att.unaffirmed.len(), 1);
        assert_eq!(att.unaffirmed[0].claim_id, missing);
        assert_eq!(att.claims.len(), 8);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn removing_a_claim_or_note_after_signing_is_not_a_valid_omission() {
    for (section, key) in [
        ("claims", "free_to_attest_truthfully"),
        ("notes", NON_WEAKENING),
    ] {
        let server = MockServer::start().await;
        let ctx = signed_inventory_with_omissions(
            &server,
            &[Some((NON_WEAKENING, Some("A note."))), None],
            |_, assets| {
                let (_, bytes) = assets
                    .iter_mut()
                    .find(|(name, _)| name == "alice.json")
                    .unwrap();
                let mut doc: serde_json::Value = serde_json::from_slice(bytes).unwrap();
                let map = doc[section].as_object_mut().unwrap();
                map.remove(key).unwrap();
                if map.is_empty() {
                    doc.as_object_mut().unwrap().remove(section);
                }
                *bytes = serde_json::to_vec(&doc).unwrap();
            },
        )
        .await;
        let result = check_for_update(&http_client(), &ctx, None).await;
        assert!(
            matches!(result, UpdateCheckResult::Unverifiable { review: None, .. }),
            "{result:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn signed_note_is_visible_but_cannot_substitute_for_quorum() {
    let server = MockServer::start().await;
    let ctx = signed_inventory(
        &server,
        false,
        Some("The review obligation changed."),
        |_| {},
    )
    .await;
    let result = check_for_update(&http_client(), &ctx, None).await;
    let UpdateCheckResult::Unverifiable {
        reason,
        review: Some(review),
        ..
    } = &result
    else {
        panic!("expected blocked update: {result:#?}");
    };
    assert_eq!(review.complete(), 0);
    assert!(reason.contains("The review obligation changed."));
    assert_eq!(review.release_signers, [release_chain::fingerprint()]);
    let accepted = AcceptedClaims {
        version: "0.0.8".into(),
        manifest_sha256: review.digest.clone(),
        accepted_at_ms: 1,
    };
    assert_eq!(
        check_for_update(&http_client(), &ctx, Some(&accepted)).await,
        result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn separate_complete_quorum_requires_consent_bound_to_exact_note() {
    let server = MockServer::start().await;
    let ctx = signed_inventory(&server, true, Some("First note."), |_| {}).await;
    let result = check_for_update(&http_client(), &ctx, None).await;
    let UpdateCheckResult::ClaimsChanged {
        release,
        comparison,
    } = &result
    else {
        panic!("expected a consent gate: {result:#?}");
    };
    assert_eq!(comparison.deltas.len(), 1);
    assert_eq!(
        comparison.deltas[0].attested.as_deref(),
        Some("First note.")
    );
    let review = release.review.as_ref().unwrap();
    assert_eq!(review.complete(), 1);
    assert_eq!(review.eligible.len(), 2);
    assert_eq!(review.ci.source_commit, FIXTURE_COMMIT);
    assert_eq!(review.ci.environment, "github-hosted");
    assert_eq!(review.ci.manifest_sha256, release.manifest_sha256);
    assert_eq!(
        review.previous_commit.as_deref(),
        Some(FIXTURE_PREVIOUS_COMMIT)
    );
    assert_ne!(release.manifest_sha256, release.approval_digest());
    let accepted = AcceptedClaims {
        version: release.version.clone(),
        manifest_sha256: release.approval_digest().into(),
        accepted_at_ms: 1,
    };
    assert!(matches!(
        check_for_update(&http_client(), &ctx, Some(&accepted)).await,
        UpdateCheckResult::UpdateAvailable { .. }
    ));
    let changed = MockServer::start().await;
    let ctx = signed_inventory(&changed, true, Some("A different reason."), |_| {}).await;
    assert!(matches!(
        check_for_update(&http_client(), &ctx, Some(&accepted)).await,
        UpdateCheckResult::ClaimsChanged { .. }
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_omission_without_a_note_still_blocks_or_requires_its_own_consent() {
    let server = MockServer::start().await;
    let blocked = signed_inventory(&server, false, None, |_| {}).await;
    let result = check_for_update(&http_client(), &blocked, None).await;
    let UpdateCheckResult::Unverifiable {
        reason,
        review: Some(review),
        ..
    } = &result
    else {
        panic!("expected blocked update: {result:#?}");
    };
    assert_eq!(review.complete(), 0);
    assert!(reason.contains("No note provided."));
    assert!(review.attestations[0].unaffirmed[0].note.is_none());
    assert!(review.notes.contains("Review obligations changed."));

    let server = MockServer::start().await;
    let quorate = signed_inventory(&server, true, None, |_| {}).await;
    let result = check_for_update(&http_client(), &quorate, None).await;
    let UpdateCheckResult::ClaimsChanged {
        release,
        comparison,
    } = &result
    else {
        panic!("expected a consent gate: {result:#?}");
    };
    assert_eq!(release.review.as_ref().unwrap().complete(), 1);
    assert_eq!(comparison.deltas.len(), 1);
    assert!(comparison.deltas[0].key.starts_with("unaffirmed/"));
    assert!(comparison.deltas[0].attested.is_none());
    let accepted = AcceptedClaims {
        version: release.version.clone(),
        manifest_sha256: release.approval_digest().into(),
        accepted_at_ms: 1,
    };
    assert!(matches!(
        check_for_update(&http_client(), &quorate, Some(&accepted)).await,
        UpdateCheckResult::UpdateAvailable { .. }
    ));

    // Even a note identical to the local fallback is different
    // signed evidence and requires new consent.
    let changed = MockServer::start().await;
    let explained = signed_inventory(&changed, true, Some("No note provided."), |_| {}).await;
    assert!(matches!(
        check_for_update(&http_client(), &explained, Some(&accepted)).await,
        UpdateCheckResult::ClaimsChanged { .. }
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_distributor_cannot_strip_an_attestation_or_substitute_notes() {
    for strip in [true, false] {
        let server = MockServer::start().await;
        let ctx = signed_inventory(&server, true, Some("I object."), |index| {
            if strip {
                index["human_attestations"]
                    .as_array_mut()
                    .unwrap()
                    .remove(0);
            } else {
                index["release_notes"] = "No changes.".into();
            }
        })
        .await;
        let result = check_for_update(&http_client(), &ctx, None).await;
        assert_unverifiable(
            &result,
            if strip {
                "signed inventory"
            } else {
                "release notes"
            },
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn verified_update_available() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let result = check(&server).await;

    let UpdateCheckResult::UpdateAvailable { release } = result else {
        panic!("expected UpdateAvailable, got: {result:#?}");
    };
    assert_eq!(release.version, "0.0.8");
    assert_eq!(release.tag, FIXTURE_TAG);
    assert_eq!(release.git_commit, FIXTURE_COMMIT);
    assert!(!release.claims_accepted, "no claims diff to accept");
    assert!(
        release.ci_identity.contains("tinfoil-build.yml"),
        "identity should be the pinned release workflow, got: {}",
        release.ci_identity
    );
    assert!(release.ci_identity.ends_with("@refs/tags/v0.0.8"));
    // The CI signature is the local log's one entry.
    assert_eq!(release.rekor_log_index, 0);
    assert_eq!(release.manifest_sha256.len(), 64);
    assert_eq!(
        release.release_url.as_deref(),
        Some(format!("{}/tag/v0.0.8", server.uri()).as_str())
    );
    let [attestant] = release.attestants.as_slice() else {
        panic!("one attestation was served: {:#?}", release.attestants);
    };
    assert_eq!(
        attestant,
        &ReleaseAttestant {
            name: "Throwaway Test Key".into(),
            jurisdiction: "the Test Jurisdiction".into(),
            // The local log's one entry.
            rekor_log_index: 0,
        }
    );
}

// ---------------------------------------------------------------------------
// Rows: up to date
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn up_to_date_when_latest_equals_installed() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let result = check_for_update(&http_client(), &ctx(&server, "0.0.8"), None).await;
    assert_eq!(
        result,
        UpdateCheckResult::UpToDate {
            latest_version: Some("0.0.8".into())
        }
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_release_that_is_not_newer_is_not_judged() {
    // Nothing behind the index is served, and the index declares a schema
    // this build does not read. A release that is not an update is not
    // checked, so neither fact can turn it into a warning.
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["schema_version"] = 99.into();
    let nothing = Files {
        manifest: None,
        bundle: None,
        attestation: None,
        attestation_bundle: None,
        attestation_ml_dsa: None,
    };
    mount_release_with(&server, FIXTURE_TAG, index, nothing, None).await;

    let result = check_for_update(&http_client(), &ctx(&server, "0.0.8"), None).await;
    assert_eq!(
        result,
        UpdateCheckResult::UpToDate {
            latest_version: Some("0.0.8".into())
        }
    );
    let fetched: Vec<String> = server
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .map(|r| r.url.path().to_string())
        .collect();
    assert_eq!(fetched, [LATEST], "only the index is read");
}

#[tokio::test(flavor = "multi_thread")]
async fn no_release_marked_latest_is_up_to_date() {
    // GitHub's `latest/download/<file>` answers 404 when nothing carries the
    // marker, or the release that does has no such file. Not an error, not
    // an update.
    let server = MockServer::start().await;
    mount_index_status(&server, 404).await;

    assert_eq!(
        check(&server).await,
        UpdateCheckResult::UpToDate {
            latest_version: None
        }
    );
}

// ---------------------------------------------------------------------------
// Row: network failure — quiet, never alarms
// ---------------------------------------------------------------------------

fn assert_check_failed(result: &UpdateCheckResult) {
    assert!(
        matches!(result, UpdateCheckResult::CheckFailed { .. }),
        "expected CheckFailed, got: {result:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn unreachable_feed_is_check_failed() {
    // `.invalid` is reserved (RFC 2606) and never resolves — a fast,
    // deterministic transport failure. (A dropped mock server's port can
    // be re-bound by a parallel test, so "connection refused" via port
    // reuse is racy.)
    let ctx = CheckContext::new("http://feed.invalid", OLD_INSTALLED);
    assert_check_failed(&check_for_update(&http_client(), &ctx, None).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn server_error_is_check_failed() {
    let server = MockServer::start().await;
    mount_index_status(&server, 500).await;
    assert_check_failed(&check(&server).await);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rate_limit_is_check_failed() {
    // A 403 or 429 in front of the index is the host declining to answer,
    // which says nothing about any release.
    for status in [403, 429] {
        let server = MockServer::start().await;
        mount_index_status(&server, status).await;
        assert_check_failed(&check(&server).await);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unreadable_index_is_check_failed() {
    // An index that never says what version it is never claimed an update.
    for body in [
        serde_json::json!("<!doctype html>nope"),
        serde_json::json!({ "schema_version": 1 }),
        serde_json::json!({ "version": "nightly-build" }),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(LATEST))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        assert_check_failed(&check(&server).await);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_error_on_any_file_is_check_failed() {
    // A newer release was claimed, but a file it names could not be fetched:
    // server-side trouble, not evidence of tampering. Quiet retry.
    for broken in [
        "artifact-manifest.json",
        "artifact-manifest.json.sigstore",
        "attestation-throwaway.json",
        "attestation-throwaway.bundle.json",
        "attestation-throwaway.ml-dsa-87.sig",
    ] {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(format!("/download/{FIXTURE_TAG}/{broken}")))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;
        let result = check(&server).await;
        assert!(
            matches!(
                result,
                UpdateCheckResult::CheckFailed {
                    cause: CheckFailure::Status { status: 500 },
                    ..
                }
            ),
            "a 500 on {broken} must be quiet, got: {result:#?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Rows: a newer release that does not verify — hard, visible security state
// ---------------------------------------------------------------------------

fn assert_unverifiable(result: &UpdateCheckResult, reason_contains: &str) {
    let UpdateCheckResult::Unverifiable {
        version,
        tag,
        reason,
        ..
    } = result
    else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
    assert_eq!(version, "0.0.8");
    assert_eq!(tag, FIXTURE_TAG);
    assert!(
        reason.contains(reason_contains),
        "expected reason to mention `{reason_contains}`, got: {reason}"
    );
}

async fn check_files(files: Files) -> UpdateCheckResult {
    let server = MockServer::start().await;
    let index = release_json(&server.uri(), FIXTURE_TAG);
    mount_release_with(&server, FIXTURE_TAG, index, files, None).await;
    check(&server).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_file_is_unverifiable() {
    // The release names a file that is not there — a release that does not
    // hold together, not a transient failure.
    for (name, files) in [
        (
            "artifact-manifest.json",
            Files {
                manifest: None,
                ..Files::genuine()
            },
        ),
        (
            "artifact-manifest.json.sigstore",
            Files {
                bundle: None,
                ..Files::genuine()
            },
        ),
        (
            "attestation-throwaway.json",
            Files {
                attestation: None,
                ..Files::genuine()
            },
        ),
        (
            "attestation-throwaway.bundle.json",
            Files {
                attestation_bundle: None,
                ..Files::genuine()
            },
        ),
        (
            "attestation-throwaway.ml-dsa-87.sig",
            Files {
                attestation_ml_dsa: None,
                ..Files::genuine()
            },
        ),
    ] {
        let result = check_files(files).await;
        assert_unverifiable(&result, "HTTP 404");
        let UpdateCheckResult::Unverifiable { reason, .. } = &result else {
            unreachable!()
        };
        assert!(reason.contains(name), "names {name}: {reason}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn malformed_bundle_is_unverifiable() {
    let result = check_files(Files {
        bundle: Some(b"not a sigstore bundle at all".to_vec()),
        ..Files::genuine()
    })
    .await;
    assert_unverifiable(&result, "parsing CI Sigstore bundle");
}

#[tokio::test(flavor = "multi_thread")]
async fn tampered_manifest_is_unverifiable() {
    // One byte of drift in the manifest → its hash no longer matches what
    // the (genuine) bundle signed.
    let mut tampered = FIXTURE_MANIFEST.to_vec();
    tampered.extend_from_slice(b" ");
    let result = check_files(Files {
        manifest: Some(tampered),
        ..Files::genuine()
    })
    .await;
    assert_unverifiable(&result, "does not match");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_ci_signature_that_is_not_p384_over_sha384_is_unverifiable() {
    for (what, bundle, expected) in [
        (
            "a P-256 leaf",
            release_chain::ci_sign_p256(FIXTURE_MANIFEST, FIXTURE_TAG),
            "leaf cert key is ECDSA P-256",
        ),
        (
            "a P-384 leaf signing SHA-256 under a SHA-384 label",
            release_chain::ci_sign_p384_over_sha256(FIXTURE_MANIFEST, FIXTURE_TAG),
            "P-384 (SHA-384) signature verification failed",
        ),
    ] {
        let result = check_files(Files {
            bundle: Some(bundle),
            ..Files::genuine()
        })
        .await;
        let UpdateCheckResult::Unverifiable { reason, .. } = &result else {
            panic!("{what}: expected Unverifiable, got: {result:#?}");
        };
        assert!(reason.contains(expected), "{what}: {reason}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn tampered_bundle_signature_is_unverifiable() {
    // Flip the ECDSA signature inside an otherwise-genuine bundle: the
    // digest still matches, the cert chain still verifies, but the
    // signature check over the manifest hash must fail.
    let mut bundle: serde_json::Value = serde_json::from_slice(&fixture_bundle()).unwrap();
    let sig = bundle["messageSignature"]["signature"]
        .as_str()
        .expect("fixture bundle has a messageSignature.signature")
        .to_string();
    use base64::Engine;
    let mut sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(&sig)
        .unwrap();
    let last = sig_bytes.len() - 1;
    sig_bytes[last] ^= 0x01;
    bundle["messageSignature"]["signature"] =
        serde_json::Value::String(base64::engine::general_purpose::STANDARD.encode(&sig_bytes));

    let result = check_files(Files {
        bundle: Some(serde_json::to_vec(&bundle).unwrap()),
        ..Files::genuine()
    })
    .await;
    let UpdateCheckResult::Unverifiable { .. } = &result else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
}

/// The rotation away from the workflow that signed v0.0.8 is real: under
/// this build's embedded pin, a genuine signature from that workflow is
/// refused, so nothing it can still mint verifies as a release.
#[tokio::test(flavor = "multi_thread")]
async fn a_signature_from_the_retired_signing_workflow_is_unverifiable() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.ci_identity_pattern =
        eidola_app_core::updater::ReleasePins::embedded().ci_identity_pattern;
    assert_ne!(ctx.pins.ci_identity_pattern, FIXTURE_CI_IDENTITY_PATTERN);

    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, "not from the pinned release identity");
}

#[tokio::test(flavor = "multi_thread")]
async fn wrong_identity_is_unverifiable() {
    // The fixture bundle is genuinely signed — but if the embedded pin
    // expected a different workflow identity, it must be rejected with a
    // message that names the identity failure. (We move the pin rather
    // than forge a cert: forging would require Fulcio's key. The pinned
    // pattern is the *only* thing that differs from production here.)
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.ci_identity_pattern =
        "https://github.com/someone-else/repo/.github/workflows/release.yml@refs/tags/v*".into();

    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, "not from the pinned release identity");
}

#[tokio::test(flavor = "multi_thread")]
async fn wrong_issuer_is_unverifiable() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.ci_issuer = "https://issuer.evil.example".into();

    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, "OIDC issuer");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_valid_manifest_signature_from_the_wrong_commit_or_signing_runner_is_unverifiable() {
    use release_chain::{RUNNER, SOURCE};
    for (commit, runner, reason) in [
        (
            "0000000000000000000000000000000000000000",
            "github-hosted",
            "Source Repository Digest",
        ),
        (FIXTURE_COMMIT, "self-hosted", "Runner Environment"),
    ] {
        let bundle = release_chain::ci_sign_with(
            FIXTURE_MANIFEST,
            FIXTURE_TAG,
            &[(RUNNER, runner), (SOURCE, commit)],
        );
        let result = check_files(Files {
            bundle: Some(bundle),
            ..Files::genuine()
        })
        .await;
        assert_unverifiable(&result, reason);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn authentic_manifest_under_wrong_tag_is_unverifiable() {
    // Replay attack: serve the genuine v0.0.8 manifest+bundle under a
    // v9.9.9 release. Signature verifies (it's authentic) but the Fulcio
    // identity is bound to `@refs/tags/v0.0.8`, not v9.9.9.
    let server = MockServer::start().await;
    mount_release(&server, "v9.9.9", FIXTURE_MANIFEST, &fixture_bundle()).await;

    let result = check(&server).await;
    let UpdateCheckResult::Unverifiable {
        version, reason, ..
    } = &result
    else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
    assert_eq!(version, "9.9.9");
    assert!(
        reason.contains("v0.0.8") && reason.contains("v9.9.9"),
        "reason should name both tags, got: {reason}"
    );
}

// ---------------------------------------------------------------------------
// Rows: CI's signature verifies, and the human side does not
// ---------------------------------------------------------------------------
//
// Each of these releases carries a manifest CI genuinely signed, under the
// pinned identity and bound to the right tag. That is everything a
// compromised release pipeline can produce, and none of it is enough.

#[tokio::test(flavor = "multi_thread")]
async fn a_release_ci_signed_and_nobody_attested_is_unverifiable() {
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["human_attestations"] = serde_json::json!([]);
    mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;

    assert_unverifiable(&check(&server).await, "requires ≥1");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_attestation_by_a_key_this_build_does_not_trust_is_unverifiable() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    // The embedded set, which does not hold the local attestant.
    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.trusted_attestants =
        eidola_app_core::updater::ReleasePins::embedded().trusted_attestants;

    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, &release_chain::fingerprint());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tampered_attestation_is_unverifiable() {
    // One claim's wording changed after signing: the signature over the
    // document no longer holds.
    let text = String::from_utf8(FIXTURE_ATTESTATION.to_vec()).unwrap();
    let tampered = text.replacen("not aware of any backdoor", "aware of no backdoor", 1);
    assert_ne!(tampered, text, "the fixture has to carry the phrase");
    let result = check_files(Files {
        attestation: Some(tampered.into_bytes()),
        ..Files::genuine()
    })
    .await;
    let UpdateCheckResult::Unverifiable { .. } = &result else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
}

#[tokio::test(flavor = "multi_thread")]
async fn an_attestation_of_another_commit_is_unverifiable() {
    // The index says the release was built from a different commit than the
    // one the attestant swore to. The attestation is genuine and the manifest
    // genuine; what the attestant vouched for is not what this index claims.
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    let other = "0".repeat(40);
    index["git_commit"] = other.clone().into();
    // CI agrees with the index, so this exercises the independent human check.
    let bundle = release_chain::ci_sign_with(
        FIXTURE_MANIFEST,
        FIXTURE_TAG,
        &[
            (release_chain::RUNNER, "github-hosted"),
            (release_chain::SOURCE, &other),
        ],
    );
    let files = Files {
        bundle: Some(bundle),
        ..Files::genuine()
    };
    mount_release_with(&server, FIXTURE_TAG, index, files, None).await;

    assert_unverifiable(&check(&server).await, "≠ release.git_commit");
}

#[tokio::test(flavor = "multi_thread")]
async fn one_attestation_listed_twice_counts_once() {
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    let entry = index["human_attestations"][0].clone();
    index["human_attestations"] = serde_json::json!([entry.clone(), entry]);
    mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.min_human_attestations = 2;
    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, "must be independent");
}

#[tokio::test(flavor = "multi_thread")]
async fn fewer_attestations_than_the_threshold_is_unverifiable() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.pins.min_human_attestations = 2;
    let result = check_for_update(&http_client(), &ctx, None).await;
    assert_unverifiable(&result, "requires ≥2");
}

// ---------------------------------------------------------------------------
// Rows: an attestant signs with both keys, P-384 over SHA-384
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_signature_without_its_ml_dsa_87_half_is_unverifiable() {
    // The index names no ML-DSA-87 signature, for an attestation or for the
    // release statement.
    for list in ["human_attestations", "release_signatures"] {
        let server = MockServer::start().await;
        let mut index = release_json(&server.uri(), FIXTURE_TAG);
        index[list][0]
            .as_object_mut()
            .unwrap()
            .remove("ml_dsa_87_signature_url");
        mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;
        assert_unverifiable(
            &check(&server).await,
            "carries an ML-DSA-87 signature exactly from schema",
        );
    }
    // The index names one, and it is empty.
    let result = check_files(Files {
        attestation_ml_dsa: Some(vec![]),
        ..Files::genuine()
    })
    .await;
    assert_unverifiable(&result, "ML-DSA-87 signature is 0 bytes");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_ml_dsa_87_signature_must_be_the_pinned_keys_over_this_document() {
    use eidola_attestation::attestant_keys::{ATTESTATION_CONTEXT, RELEASE_STATEMENT_CONTEXT};
    for (what, signature) in [
        (
            "under the release statement's context",
            release_chain::signed_blob(
                release_chain::ATTESTANT,
                FIXTURE_ATTESTATION,
                RELEASE_STATEMENT_CONTEXT,
            )
            .ml_dsa,
        ),
        (
            "by another attestant's ML-DSA-87 key",
            release_chain::signed_blob(
                release_chain::OTHER,
                FIXTURE_ATTESTATION,
                ATTESTATION_CONTEXT,
            )
            .ml_dsa,
        ),
        (
            "over other bytes",
            release_chain::signed_blob(
                release_chain::ATTESTANT,
                b"another document",
                ATTESTATION_CONTEXT,
            )
            .ml_dsa,
        ),
    ] {
        let result = check_files(Files {
            attestation_ml_dsa: Some(signature),
            ..Files::genuine()
        })
        .await;
        let UpdateCheckResult::Unverifiable { reason, .. } = &result else {
            panic!("{what}: expected Unverifiable, got: {result:#?}");
        };
        assert!(
            reason.contains("ML-DSA-87 signature does not verify"),
            "{what}: {reason}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_p384_signature_over_sha256_is_unverifiable() {
    use sha2::{Digest, Sha256, Sha384};
    let spki = release_chain::ecdsa_p384_spki(release_chain::ATTESTANT);
    let sha256 = Sha256::digest(FIXTURE_ATTESTATION);
    let over_sha256 = release_chain::ecdsa_p384_sign_prehash(release_chain::ATTESTANT, &sha256);
    // Declared as what it is, in a log this client trusts.
    let declared = release_chain::logged_bundle("sha256", "SHA2_256", &sha256, &over_sha256, &spki);
    // Declared as SHA-384, with the right SHA-384 digest, but the signature
    // is over the SHA-256 prehash.
    let disguised = release_chain::logged_bundle(
        "sha384",
        "SHA2_384",
        &Sha384::digest(FIXTURE_ATTESTATION),
        &over_sha256,
        &spki,
    );
    for (bundle, expected) in [
        (declared, "messageDigest.algorithm is `SHA2_256`"),
        (disguised, "ECDSA P-384 (SHA-384) signature does not verify"),
    ] {
        let result = check_files(Files {
            attestation_bundle: Some(bundle),
            ..Files::genuine()
        })
        .await;
        assert_unverifiable(&result, expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_logged_p256_or_ed25519_signature_is_unverifiable() {
    use p256::ecdsa::signature::hazmat::PrehashSigner as _;
    use p256::pkcs8::EncodePublicKey as _;
    use sha2::{Digest, Sha256};
    let sha256 = Sha256::digest(FIXTURE_ATTESTATION);
    let p256_key = p256::ecdsa::SigningKey::from_slice(&[17; 32]).unwrap();
    let p256_sig: p256::ecdsa::Signature = p256_key.sign_prehash(&sha256).unwrap();
    let p256_spki = p256_key.verifying_key().to_public_key_der().unwrap();
    let p256_bundle = release_chain::logged_bundle(
        "sha256",
        "SHA2_256",
        &sha256,
        p256_sig.to_der().as_bytes(),
        p256_spki.as_bytes(),
    );
    let ed25519_key = ed25519_dalek::SigningKey::from_bytes(&[17; 32]);
    let ed25519_spki = {
        use ed25519_dalek::pkcs8::EncodePublicKey as _;
        ed25519_key.verifying_key().to_public_key_der().unwrap()
    };
    let ed25519_bundle = release_chain::logged_bundle(
        "sha256",
        "SHA2_256",
        &sha256,
        &ed25519_dalek::Signer::sign(&ed25519_key, FIXTURE_ATTESTATION).to_bytes(),
        ed25519_spki.as_bytes(),
    );
    for (bundle, algorithm) in [(p256_bundle, "ECDSA-P256"), (ed25519_bundle, "Ed25519")] {
        let result = check_files(Files {
            attestation_bundle: Some(bundle),
            ..Files::genuine()
        })
        .await;
        assert_unverifiable(&result, &format!("attestant key is {algorithm}"));
    }
}

// ---------------------------------------------------------------------------
// Rows: a newer index that does not hold together
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_tag_that_is_not_the_version_is_unverifiable() {
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["git_tag"] = "v0.0.9".into();
    mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;

    assert_unverifiable(&check(&server).await, "a release's tag is `v0.0.8`");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_newer_release_this_build_cannot_read_is_unverifiable() {
    // Unlike the not-newer case above: this one claims to be an update.
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["schema_version"] = 99.into();
    mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;

    assert_unverifiable(&check(&server).await, "install a newer client");
}

// ---------------------------------------------------------------------------
// Row: verifies, but claims changed — side-by-side, default NOT trusted
// ---------------------------------------------------------------------------

/// An expected-claims set that this build *didn't* derive: it additionally
/// expects an `sgx` enclave claim and schema_version 2. Serving the real
/// (authentic, schema-1, snp+tdx) fixture against it produces exactly the
/// "missing expected claim types" situation of the matrix — while every
/// cryptographic stage still runs and passes for real.
fn divergent_expected_claims() -> Vec<Claim> {
    // Built on the fixture-era baseline (not the full expected_claims()) so
    // the fixture-vs-divergent comparison yields exactly the two synthetic
    // deltas below, not an extra "missing Linux GUI artifact" row.
    let mut claims = fixture_expected_claims();
    for c in claims.iter_mut() {
        if c.key == "manifest.schema_version" {
            c.value = "2".into();
        }
    }
    claims.push(Claim {
        key: "enclave.sgx_measurement".into(),
        value: "SGX enclave measurement".into(),
    });
    claims
}

#[tokio::test(flavor = "multi_thread")]
async fn changed_claims_surface_side_by_side() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.expected_claims = divergent_expected_claims();

    let result = check_for_update(&http_client(), &ctx, None).await;
    let UpdateCheckResult::ClaimsChanged {
        release,
        comparison,
    } = result
    else {
        panic!("expected ClaimsChanged, got: {result:#?}");
    };

    // Cryptographically verified — the release facts are all present...
    assert_eq!(release.version, "0.0.8");
    // The CI signature is the local log's one entry.
    assert_eq!(release.rekor_log_index, 0);
    // ...but NOT framed as an accepted update.
    assert!(!release.claims_accepted);

    // Side-by-side material: both full lists plus exactly the two deltas.
    assert_eq!(comparison.expected, divergent_expected_claims());
    assert!(!comparison.attested.is_empty());
    assert_eq!(comparison.deltas.len(), 2, "got: {:#?}", comparison.deltas);

    let schema = comparison
        .deltas
        .iter()
        .find(|d| d.key == "manifest.schema_version")
        .expect("schema_version delta");
    assert_eq!(schema.expected.as_deref(), Some("2"));
    assert_eq!(schema.attested.as_deref(), Some("1"));

    let sgx = comparison
        .deltas
        .iter()
        .find(|d| d.key == "enclave.sgx_measurement")
        .expect("sgx delta");
    assert!(
        sgx.attested.is_none(),
        "sgx claim must be absent in attested"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn accepted_claims_change_becomes_update_available() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    // First check: claims changed; capture the manifest hash.
    let mut ctx1 = ctx(&server, OLD_INSTALLED);
    ctx1.expected_claims = divergent_expected_claims();
    let first = check_for_update(&http_client(), &ctx1, None).await;
    let UpdateCheckResult::ClaimsChanged { release, .. } = first else {
        panic!("expected ClaimsChanged, got: {first:#?}");
    };

    // Re-check with the user's recorded "treat as update" choice.
    let accepted = AcceptedClaims {
        version: release.version.clone(),
        manifest_sha256: release.manifest_sha256.clone(),
        accepted_at_ms: 1,
    };
    let second = check_for_update(&http_client(), &ctx1, Some(&accepted)).await;
    let UpdateCheckResult::UpdateAvailable { release } = second else {
        panic!("expected UpdateAvailable after acceptance, got: {second:#?}");
    };
    assert!(release.claims_accepted);
}

#[tokio::test(flavor = "multi_thread")]
async fn acceptance_of_a_different_manifest_does_not_carry_over() {
    // The recorded choice is bound to one exact (version, manifest hash);
    // a different manifest under the same version must re-prompt.
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.expected_claims = divergent_expected_claims();
    let elsewhere = AcceptedClaims {
        version: "0.0.8".into(),
        manifest_sha256: "00".repeat(32), // not this manifest
        accepted_at_ms: 1,
    };

    let result = check_for_update(&http_client(), &ctx, Some(&elsewhere)).await;
    assert!(
        matches!(result, UpdateCheckResult::ClaimsChanged { .. }),
        "expected ClaimsChanged, got: {result:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_acceptance_landing_during_a_check_is_not_undone_by_it() {
    // "Treat as update" is one keystroke, and a check is a network round trip
    // — so the acceptance can land while the request that will report on that
    // very manifest is still in the air. A check that decided acceptance when
    // it *started* answers about a moment the user has moved on from: it
    // reports `ClaimsChanged` for a manifest now on record as accepted, and
    // `absorb` installs it over the `UpdateAvailable` the acceptance just
    // wrote. The warning and the button come straight back, with the
    // acceptance still sitting in the state beside them.
    //
    // So the round trip ends in a `CheckOutcome` that has decided nothing,
    // and one and the same completed check reads either way depending on what
    // is on record when it lands.
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;
    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.expected_claims = divergent_expected_claims();

    let outcome = check_outcome(&http_client(), &ctx).await;

    // What the in-flight check would have concluded, had it been asked before
    // the user acted.
    let before = classify(outcome.clone(), None);
    let UpdateCheckResult::ClaimsChanged { release, .. } = &before else {
        panic!("expected ClaimsChanged with nothing accepted, got: {before:#?}");
    };

    // The acceptance lands mid-flight, and rewrites the standing snapshot.
    let mut state = UpdateState::default();
    state.absorb(UpdateCheckSnapshot {
        checked_at_ms: 1,
        result: before.clone(),
    });
    let accepted = AcceptedClaims {
        version: release.version.clone(),
        manifest_sha256: release.manifest_sha256.clone(),
        accepted_at_ms: 2,
    };
    state.accepted = Some(accepted.clone());

    // Now the check lands, and is classified against the state as it is.
    let after = classify(outcome.clone(), state.accepted.as_ref());
    state.absorb(UpdateCheckSnapshot {
        checked_at_ms: 3,
        result: after,
    });

    let Some(UpdateCheckSnapshot {
        result: UpdateCheckResult::UpdateAvailable { release },
        ..
    }) = &state.last
    else {
        panic!(
            "the completing check must not resurrect a warning the user has \
             already answered, got: {:#?}",
            state.last
        );
    };
    assert!(release.claims_accepted, "and it says why it is an update");
    assert_eq!(
        state.accepted.as_ref().map(|a| &a.manifest_sha256),
        Some(&accepted.manifest_sha256),
        "the acceptance itself is untouched"
    );

    // The other direction, from the same completed check: an acceptance that
    // names a different manifest tolerates nothing here.
    let elsewhere = AcceptedClaims {
        manifest_sha256: "00".repeat(32),
        ..accepted
    };
    assert!(
        matches!(
            classify(outcome, Some(&elsewhere)),
            UpdateCheckResult::ClaimsChanged { .. }
        ),
        "acceptance is bound to one exact manifest"
    );
}

// ---------------------------------------------------------------------------
// AppCore wiring — `update_feed` config override, persistence across cores
// ---------------------------------------------------------------------------

#[test]
fn app_core_resolves_feed_override_and_persists_result() {
    // Plain #[test] + the core's own runtime: AppCore owns a tokio
    // runtime, and dropping it from inside another runtime's async
    // context panics — so this drives everything through `block_on` and
    // drops the cores from sync code, like the CLI does.
    let config_dir = tempfile::tempdir().unwrap();
    let data_dir = tempfile::tempdir().unwrap();

    let core = eidola_app_core::AppCore::new(
        config_dir.path().to_path_buf(),
        data_dir.path().to_path_buf(),
    )
    .expect("open core");
    assert!(core.last_update_check().is_none(), "fresh data dir");

    let snapshot = core.runtime().block_on(async {
        let server = MockServer::start().await;
        mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;
        // The `update_feed` override is a releases location; AppCore reads
        // `<it>/latest/download/release.json`.
        std::fs::write(
            config_dir.path().join("config.toml"),
            format!("update_feed = \"{}\"\n", server.uri()),
        )
        .unwrap();

        core.update_check().await
    });

    // This binary's CARGO_PKG_VERSION is newer than the fixture's v0.0.8,
    // so the wired-up check lands on UpToDate — proving the feed override,
    // the index read, and the version gate end-to-end.
    assert_eq!(
        snapshot.result,
        UpdateCheckResult::UpToDate {
            latest_version: Some("0.0.8".into())
        }
    );
    assert_eq!(core.last_update_check(), Some(snapshot.clone()));
    drop(core);

    // A second core on the same data dir sees the persisted snapshot —
    // this is how a background-poll result survives an app restart.
    let core2 = eidola_app_core::AppCore::new(
        config_dir.path().to_path_buf(),
        data_dir.path().to_path_buf(),
    )
    .expect("reopen core after the first released its database lock");
    assert_eq!(core2.last_update_check(), Some(snapshot));
}

#[test]
fn a_standing_alert_survives_a_check_that_started_before_it() {
    // Two checks overlap — an app's poll and a command-line client's, or a
    // poll and a manual one. The slower started first, so anything it copied
    // up front is a picture of the state *before* the other check found a
    // security alert; writing that picture back is how the alert disappears.
    // Only one thing may cross a network wait, and it is not the state.
    let config_dir = tempfile::tempdir().unwrap();
    let data_dir = tempfile::tempdir().unwrap();
    let core = eidola_app_core::AppCore::new(
        config_dir.path().to_path_buf(),
        data_dir.path().to_path_buf(),
    )
    .expect("open core");

    let feed = |uri: &str| {
        std::fs::write(
            config_dir.path().join("config.toml"),
            format!("update_feed = \"{uri}\"\n"),
        )
        .unwrap();
    };

    core.runtime().block_on(async {
        // The check that finishes last: a feed that fails, slowly.
        let slow = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(LATEST))
            .respond_with(ResponseTemplate::new(500).set_delay(std::time::Duration::from_secs(3)))
            .mount(&slow)
            .await;
        // The check that finishes first: the genuine bundle replayed under a
        // release newer than this build, whose Fulcio identity names another
        // tag — a real `Unverifiable`, which is exactly the state that must
        // outlive a later failure.
        let alerting = MockServer::start().await;
        mount_release(&alerting, "v9.9.9", FIXTURE_MANIFEST, &fixture_bundle()).await;

        feed(&slow.uri());
        let slow_check = core.update_check();
        tokio::pin!(slow_check);
        // Let it read the feed and get its request out, then leave it waiting.
        tokio::select! {
            _ = &mut slow_check => panic!("the slow feed answered too early to prove anything"),
            _ = request_arrived(&slow) => {}
        }

        feed(&alerting.uri());
        let alert = core.update_check().await;
        assert!(
            matches!(alert.result, UpdateCheckResult::Unverifiable { .. }),
            "the fixture has to raise a real alert: {:#?}",
            alert.result
        );

        let failed = slow_check.await;
        assert!(
            matches!(failed.result, UpdateCheckResult::Unverifiable { .. }),
            "the later-finishing check must fold into the state as it is now, \
             where the alert stands — not into the copy it started from: {:#?}",
            failed.result
        );
    });

    assert!(
        matches!(
            core.last_update_check().map(|s| s.result),
            Some(UpdateCheckResult::Unverifiable { .. })
        ),
        "and the alert is what persists"
    );
}

#[test]
fn a_newer_alert_is_not_replaced_by_an_older_check_that_finished_after_it() {
    // The sibling of the standing-alert case, and the one `absorb` cannot
    // reach: this older check does not *fail*, it succeeds with a perfectly
    // valid `UpToDate` — a cached feed answer, or simply the state of the
    // world before the release that raised the alarm was marked latest.
    // `absorb` holds an alert against a later failure; nothing about an
    // `UpToDate` says it is stale. Only start order does.
    let config_dir = tempfile::tempdir().unwrap();
    let data_dir = tempfile::tempdir().unwrap();
    let core = eidola_app_core::AppCore::new(
        config_dir.path().to_path_buf(),
        data_dir.path().to_path_buf(),
    )
    .expect("open core");

    let feed = |uri: &str| {
        std::fs::write(
            config_dir.path().join("config.toml"),
            format!("update_feed = \"{uri}\"\n"),
        )
        .unwrap();
    };

    core.runtime().block_on(async {
        // Started first, finishes last, and answers honestly: this build is
        // newer than the release the feed still calls latest.
        let slow = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(LATEST))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(release_json(&slow.uri(), FIXTURE_TAG))
                    .set_delay(std::time::Duration::from_secs(3)),
            )
            .mount(&slow)
            .await;
        // Started second, finishes first, and finds a genuine alert.
        let alerting = MockServer::start().await;
        mount_release(&alerting, "v9.9.9", FIXTURE_MANIFEST, &fixture_bundle()).await;

        feed(&slow.uri());
        let slow_check = core.update_check();
        tokio::pin!(slow_check);
        tokio::select! {
            _ = &mut slow_check => panic!("the slow feed answered too early to prove anything"),
            _ = request_arrived(&slow) => {}
        }

        feed(&alerting.uri());
        let alert = core.update_check().await;
        assert!(
            matches!(alert.result, UpdateCheckResult::Unverifiable { .. }),
            "the fixture has to raise a real alert: {:#?}",
            alert.result
        );

        let stale = slow_check.await;
        assert!(
            matches!(stale.result, UpdateCheckResult::Unverifiable { .. }),
            "a check that started earlier must not undo a newer one's alert with \
             a picture from before it — and is told what stands: {:#?}",
            stale.result
        );
    });

    assert!(
        matches!(
            core.last_update_check().map(|s| s.result),
            Some(UpdateCheckResult::Unverifiable { .. })
        ),
        "and the alert is what persists"
    );
}

#[test]
fn a_quick_failure_does_not_silence_a_slower_check_that_saw_something() {
    // The other edge of the start-order rule. A check that *failed* reached
    // no feed and drew no conclusion, so it is not a newer observation — it
    // is no observation. Counting it as one lets a network blip that started
    // a moment later throw away a real security alert for having begun first,
    // which is worse than the staleness the ordering exists to prevent.
    let config_dir = tempfile::tempdir().unwrap();
    let data_dir = tempfile::tempdir().unwrap();
    let core = eidola_app_core::AppCore::new(
        config_dir.path().to_path_buf(),
        data_dir.path().to_path_buf(),
    )
    .expect("open core");

    let feed = |uri: &str| {
        std::fs::write(
            config_dir.path().join("config.toml"),
            format!("update_feed = \"{uri}\"\n"),
        )
        .unwrap();
    };

    core.runtime().block_on(async {
        // Started first, finishes last, and actually saw the feed: the
        // genuine bundle replayed under a newer tag.
        let slow = MockServer::start().await;
        let index = release_json(&slow.uri(), "v9.9.9");
        let delay = Some(std::time::Duration::from_secs(3));
        mount_release_with(&slow, "v9.9.9", index, Files::genuine(), delay).await;
        // Started second, finishes first, and reached nothing at all.
        let offline = MockServer::start().await;
        mount_index_status(&offline, 500).await;

        feed(&slow.uri());
        let slow_check = core.update_check();
        tokio::pin!(slow_check);
        tokio::select! {
            _ = &mut slow_check => panic!("the slow feed answered too early to prove anything"),
            _ = request_arrived(&slow) => {}
        }

        feed(&offline.uri());
        let blip = core.update_check().await;
        assert!(
            matches!(blip.result, UpdateCheckResult::CheckFailed { .. }),
            "the fixture has to actually fail to prove anything: {:#?}",
            blip.result
        );

        let alert = slow_check.await;
        assert!(
            matches!(alert.result, UpdateCheckResult::Unverifiable { .. }),
            "a check that reached nothing cannot make a real verdict old: {:#?}",
            alert.result
        );
    });

    assert!(
        matches!(
            core.last_update_check().map(|s| s.result),
            Some(UpdateCheckResult::Unverifiable { .. })
        ),
        "and the alert is what persists"
    );
}

/// Resolves once `server` has received a request: the check that sent it has
/// read the feed from the config and is now waiting on the answer.
async fn request_arrived(server: &MockServer) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while server
        .received_requests()
        .await
        .unwrap_or_default()
        .is_empty()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the check never sent its request"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

// ---------------------------------------------------------------------------
// The command-line client's artifact rows across the schema-5 rotation
// ---------------------------------------------------------------------------

/// The manifest this tree emits today, at whatever schema it declares.
const WORKSPACE_MANIFEST: &[u8] = include_bytes!("../../../artifact-manifest.json");

fn workspace_manifest() -> serde_json::Value {
    serde_json::from_slice(WORKSPACE_MANIFEST).expect("the committed manifest is JSON")
}

/// The static Linux CLI rows schema 5 adds, one per architecture, as
/// `(key, platform)`.
const STATIC_CLI_ROWS: [(&str, &str); 2] = [
    ("eidola-cli-linux-static-amd64", "linux/amd64"),
    ("eidola-cli-linux-static-arm64", "linux/arm64"),
];

fn cli_deltas(manifest: &serde_json::Value) -> Vec<(String, Option<String>)> {
    compare_claims(&expected_claims(), &attested_claims(manifest))
        .into_iter()
        .filter(|d| d.key.starts_with("artifacts.eidola-cli"))
        .map(|d| (d.key, d.attested))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_authentic_release_recording_the_macos_cli_reads_cleanly_on_its_cli_rows() {
    // The real signed release, checked against this build's *own* expected
    // set rather than the fixture-era one: it records the standalone macOS
    // CLI archive, which schema 5 retires, so this is the verified path's
    // proof that accepting schema 5 did not stop this build reading a
    // release that still records the row. Other rows differ (the fixture
    // predates the current enclave and schema); the CLI rows must not.
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let mut ctx = ctx(&server, OLD_INSTALLED);
    ctx.expected_claims = expected_claims();
    let result = check_for_update(&http_client(), &ctx, None).await;
    let UpdateCheckResult::ClaimsChanged { comparison, .. } = result else {
        panic!("expected the fixture to verify and differ elsewhere, got: {result:#?}");
    };
    assert!(
        comparison
            .attested
            .iter()
            .any(|c| c.key == "artifacts.eidola-cli-macos-universal"),
        "the fixture has to record the retiring row to prove anything"
    );
    let cli: Vec<_> = comparison
        .deltas
        .iter()
        .filter(|d| d.key.starts_with("artifacts.eidola-cli"))
        .collect();
    assert!(cli.is_empty(), "CLI rows read as changed: {cli:#?}");
}

#[test]
fn this_build_tolerates_both_sides_of_the_cli_rotation() {
    // What a shipped client shows for these rows: each is expected, and
    // each may be absent, because this build reads a manifest from either
    // side of schema 5.
    let expected = expected_claims();
    let value = |key: &str| {
        expected
            .iter()
            .find(|c| c.key == key)
            .map(|c| c.value.as_str())
    };
    assert_eq!(
        value("artifacts.eidola-cli-macos-universal"),
        Some("nix (darwin/universal) or absent")
    );
    assert_eq!(
        value("artifacts.eidola-cli-linux-static-amd64"),
        Some("file (linux/amd64) or absent")
    );
    assert_eq!(
        value("artifacts.eidola-cli-linux-static-arm64"),
        Some("file (linux/arm64) or absent")
    );
    // The image row keeps its meaning: one linux/amd64 image, whatever
    // other architectures the static binary is published for.
    assert_eq!(value("artifacts.eidola-cli"), Some("oci (linux/amd64)"));
}

#[test]
fn the_committed_manifest_is_held_to_its_own_cli_rows() {
    // The manifest releases emit now, through the public surface: clean as
    // committed, and refusing either half of the CLI rotation applied
    // without the schema that records it.
    let manifest = workspace_manifest();
    let declared = manifest["schema_version"]
        .as_u64()
        .expect("an integer schema");
    assert!(cli_deltas(&manifest).is_empty());

    if declared < 5 {
        let mut dropped = manifest.clone();
        dropped["artifacts"]
            .as_object_mut()
            .unwrap()
            .remove("eidola-cli-macos-universal");
        assert_eq!(
            cli_deltas(&dropped),
            [(
                "artifacts.eidola-cli-macos-universal".to_string(),
                Some("missing (recorded through schema 4)".to_string())
            )]
        );

        for (key, platform) in STATIC_CLI_ROWS {
            let mut early = manifest.clone();
            early["artifacts"][key] = serde_json::json!({
                "platform": platform,
                "sha256": format!("sha256:{}", "9".repeat(64)),
                "type": "file"
            });
            assert_eq!(
                cli_deltas(&early),
                [(
                    format!("artifacts.{key}"),
                    Some(format!(
                        "present, but schema {declared} records it only from schema 5 on"
                    ))
                )]
            );
        }
    } else {
        let mut kept = manifest.clone();
        kept["artifacts"]["eidola-cli-macos-universal"] = serde_json::json!({
            "archiveSha256": format!("sha256:{}", "a".repeat(64)),
            "narHash": "sha256-aa",
            "platform": "darwin/universal",
            "type": "nix"
        });
        assert_eq!(
            cli_deltas(&kept),
            [(
                "artifacts.eidola-cli-macos-universal".to_string(),
                Some(format!(
                    "present, but schema {declared} records it only through schema 4"
                ))
            )]
        );

        for (key, _) in STATIC_CLI_ROWS {
            let mut dropped = manifest.clone();
            dropped["artifacts"].as_object_mut().unwrap().remove(key);
            assert_eq!(
                cli_deltas(&dropped),
                [(
                    format!("artifacts.{key}"),
                    Some("missing (recorded from schema 5 on)".to_string())
                )]
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Rows: version continuity and checkpoint discovery
// ---------------------------------------------------------------------------

/// Unverifiable, naming `version` and a reason containing `reason_contains`.
fn assert_unverifiable_naming(result: &UpdateCheckResult, version: &str, reason_contains: &str) {
    let UpdateCheckResult::Unverifiable {
        version: named,
        tag,
        reason,
        ..
    } = result
    else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
    assert_eq!(named, version);
    assert_eq!(tag, &format!("v{version}"));
    assert!(
        reason.contains(reason_contains),
        "expected reason to mention `{reason_contains}`, got: {reason}"
    );
}

/// Serve `index` as the latest release's `release.json`.
async fn mount_latest_index(server: &MockServer, index: serde_json::Value) {
    Mock::given(method("GET"))
        .and(path(LATEST))
        .respond_with(ResponseTemplate::new(200).set_body_json(index))
        .mount(server)
        .await;
}

/// Serve the genuine v0.0.8 release under its tag, `release.json` included,
/// as an earlier release than the one marked latest.
async fn mount_fixture_release_under_its_tag(server: &MockServer, files: Files) {
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["transition"]["installed_policy_sha256"] = "a".repeat(64).into();
    let signature = release_chain::sign(&index);
    for (name, bytes) in [
        ("release.bundle.json", signature.bundle),
        ("release.ml-dsa-87.sig", signature.ml_dsa),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/download/{FIXTURE_TAG}/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .mount(server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path(format!("/download/{FIXTURE_TAG}/release.json")))
        .respond_with(ResponseTemplate::new(200).set_body_json(index))
        .mount(server)
        .await;
    for (name, bytes) in [
        ("artifact-manifest.json", files.manifest),
        ("artifact-manifest.json.sigstore", files.bundle),
        ("attestation-throwaway.json", files.attestation),
        (
            "attestation-throwaway.bundle.json",
            files.attestation_bundle,
        ),
        (
            "attestation-throwaway.ml-dsa-87.sig",
            files.attestation_ml_dsa,
        ),
    ] {
        if let Some(bytes) = bytes {
            Mock::given(method("GET"))
                .and(path(format!("/download/{FIXTURE_TAG}/{name}")))
                .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
                .mount(server)
                .await;
        }
    }
}

/// A `release.json` for a release after v0.0.8, whose own files are never
/// served: the walk reads it for its history and nothing else.
fn later_index(version: &str, previous: (&str, &str)) -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "version": version,
        "git_commit": "9".repeat(40),
        "git_tag": format!("v{version}"),
        "released_at": "2026-06-30T00:00:00Z",
        "previous_release": { "version": previous.0, "git_commit": previous.1 },
        "artifact_manifest": {
            "url": "https://unserved.invalid/artifact-manifest.json",
            "sigstore_bundle_url": "https://unserved.invalid/artifact-manifest.json.sigstore",
        },
        "human_attestations": [],
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn a_release_continuing_from_the_installed_version_is_offered() {
    let server = MockServer::start().await;
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    let UpdateCheckResult::UpdateAvailable { release } = result else {
        panic!("expected UpdateAvailable, got: {result:#?}");
    };
    assert_eq!(release.version, "0.0.8");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unsigned_predecessor_version_edit_cannot_reanchor_the_chain() {
    let server = MockServer::start().await;
    let mut index = release_json(&server.uri(), FIXTURE_TAG);
    index["previous_release"]["version"] = "0.0.7".into();
    mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;
    let result = check_for_update(&http_client(), &ctx(&server, "0.0.7"), None).await;
    assert_unverifiable(&result, "messageDigest");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_two_releases_behind_is_offered_the_next_one() {
    // v0.0.9 is marked latest and follows v0.0.8, which follows the
    // installed version. v0.0.9's own files are never served: the client
    // offers v0.0.8, verified under the pins of the release it replaces.
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;
    mount_fixture_release_under_its_tag(&server, Files::genuine()).await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    let UpdateCheckResult::UpdateAvailable { release } = result else {
        panic!("expected UpdateAvailable, got: {result:#?}");
    };
    assert_eq!(release.version, "0.0.8");
    assert_eq!(release.git_commit, FIXTURE_COMMIT);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_release_this_build_cannot_parse_does_not_stop_the_next_one() {
    // The walk reads only where a release sits in the history, so a latest
    // in a schema from after this build still leads to the release it can
    // take.
    let server = MockServer::start().await;
    let mut latest = later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT));
    latest["schema_version"] = 99.into();
    latest["a_field_from_the_future"] = true.into();
    mount_latest_index(&server, latest).await;
    mount_fixture_release_under_its_tag(&server, Files::genuine()).await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    assert!(
        matches!(&result, UpdateCheckResult::UpdateAvailable { release } if release.version == "0.0.8"),
        "expected v0.0.8 to be offered, got: {result:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_next_release_has_to_verify_for_itself() {
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;
    mount_fixture_release_under_its_tag(
        &server,
        Files {
            attestation: None,
            ..Files::genuine()
        },
    )
    .await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    let UpdateCheckResult::Unverifiable { version, .. } = &result else {
        panic!("expected Unverifiable, got: {result:#?}");
    };
    assert_eq!(
        version, "0.0.9",
        "the refusal names the claimed latest release"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_history_that_disagrees_with_itself_is_unverifiable() {
    // v0.0.9 says v0.0.8 was cut from one commit; v0.0.8's own index says
    // another.
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", &"e".repeat(40)))).await;
    mount_fixture_release_under_its_tag(&server, Files::genuine()).await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    // The refusal names the release that claimed an update.
    assert_unverifiable_naming(&result, "0.0.9", "predecessor version or commit differs");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_release_missing_from_the_history_is_unverifiable() {
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    assert!(
        matches!(&result, UpdateCheckResult::Unverifiable { version, .. } if version == "0.0.9"),
        "expected Unverifiable naming 0.0.9, got: {result:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unreachable_release_in_the_history_is_check_failed() {
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;
    Mock::given(method("GET"))
        .and(path(format!("/download/{FIXTURE_TAG}/release.json")))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;

    let result = check_for_update(&http_client(), &ctx(&server, OLD_INSTALLED), None).await;
    assert_check_failed(&result);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cycle_in_the_discovery_history_is_rejected() {
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.9", &"9".repeat(40)))).await;
    assert_unverifiable_naming(&check(&server).await, "0.0.9", "not strictly older");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_fresh_install_two_releases_behind_is_offered_the_next_one() {
    // No installed version is known, but the latest is still reached one
    // release at a time: v0.0.8 is the release whose clients' pins this
    // build holds.
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;
    mount_fixture_release_under_its_tag(&server, Files::genuine()).await;

    let result = check(&server).await;
    assert!(
        matches!(&result, UpdateCheckResult::UpdateAvailable { release } if release.version == "0.0.8"),
        "expected v0.0.8 to be offered, got: {result:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_version_absent_from_the_history_is_refused() {
    let server = MockServer::start().await;
    mount_latest_index(&server, later_index("0.0.9", ("0.0.8", FIXTURE_COMMIT))).await;
    mount_fixture_release_under_its_tag(&server, Files::genuine()).await;
    let result = check_for_update(&http_client(), &ctx(&server, "0.0.7"), None).await;
    assert_unverifiable_naming(&result, "0.0.9", "does not reach installed version");
}

#[tokio::test(flavor = "multi_thread")]
async fn release_transition_policy_and_manifest_are_signed() {
    for (field, expected) in [
        ("installed_policy_sha256", "messageDigest"),
        ("artifact_manifest_sha256", "another artifact manifest"),
        ("required_policy_sha256", "checkpoint is missing"),
    ] {
        let server = MockServer::start().await;
        let mut index = release_json(&server.uri(), FIXTURE_TAG);
        index["transition"][field] = "f".repeat(64).into();
        mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;
        assert_unverifiable(&check(&server).await, expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn release_signatures_are_mandatory_independent_and_pinned() {
    for (repeat, expected) in [(false, "do not meet"), (true, "repeat a signing key")] {
        let server = MockServer::start().await;
        let mut index = release_json(&server.uri(), FIXTURE_TAG);
        let signature = index["release_signatures"][0].clone();
        index["release_signatures"] = if repeat {
            serde_json::json!([signature, signature])
        } else {
            serde_json::json!([])
        };
        mount_release_with(&server, FIXTURE_TAG, index, Files::genuine(), None).await;
        assert_unverifiable(&check(&server).await, expected);
    }
    // The attestation is by the pinned attestant; the release statement is
    // signed by an attestant this client does not pin.
    let server = MockServer::start().await;
    let other = release_chain::sign_as(
        release_chain::OTHER,
        &release_json(&server.uri(), FIXTURE_TAG),
    );
    for (name, bytes) in [
        ("release.bundle.json", other.bundle),
        ("release.ml-dsa-87.sig", other.ml_dsa),
    ] {
        Mock::given(method("GET"))
            .and(path(format!("/download/{FIXTURE_TAG}/{name}")))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(bytes))
            .with_priority(1)
            .mount(&server)
            .await;
    }
    mount_release(&server, FIXTURE_TAG, FIXTURE_MANIFEST, &fixture_bundle()).await;
    let result = check(&server).await;
    assert_unverifiable(&result, "signer is not authorized");
}
