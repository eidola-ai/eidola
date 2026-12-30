//! Selection tests complement the real signature/HTTP tests in updates_check.
use super::*;
use serde_json::{Value, json};
use std::cell::RefCell;

const POLICY: &str = "1111111111111111111111111111111111111111111111111111111111111111";

fn index(n: u32) -> Value {
    json!({
        "schema_version": 6, "release_notes": "Notes.", "version": format!("1.0.{n}"),
        "git_tag": format!("v1.0.{n}"), "git_commit": format!("{n:040x}"),
        "released_at": "2026-11-30T00:00:00Z",
        "previous_release": {"version": format!("1.0.{}", n-1), "git_commit": format!("{:040x}", n-1)},
        "artifact_manifest": {"url": "manifest", "sigstore_bundle_url": "ci"},
        "human_attestations": [], "artifacts": {}, "release_signatures": [],
        "transition": {"artifact_manifest_sha256": "a".repeat(64),
            "required_policy_sha256": POLICY, "installed_policy_sha256": POLICY,
            "contents": {"notes_sha256": human_attestation::hex_encode(&sha2::Sha256::digest("Notes.")), "attestations": {}}},
    })
}

fn history(last: u32) -> Vec<Value> {
    (1..=last).rev().map(index).collect()
}
fn bytes(history: Vec<Value>) -> Vec<Vec<u8>> {
    history
        .iter()
        .map(|v| serde_json::to_vec(v).unwrap())
        .collect()
}
fn evidence(release: &ReleaseIndex) -> ReleaseEvidence {
    ReleaseEvidence {
        summary: ReleaseSummary {
            review: None,
            version: release.version.clone(),
            git_tag: release.git_tag.clone(),
            git_commit: release.git_commit.clone(),
            released_at: release.released_at.clone(),
            previous_release: release.previous_release.clone(),
            attestations: vec![],
            skipped_versions: vec![],
            checkpoint: false,
        },
        manifest_bytes: b"{}".to_vec(),
        manifest_sha256: "a".repeat(64),
        ci_identity: "test".into(),
        ci_rekor_log_index: 0,
    }
}
fn expected() -> Vec<crate::updates::ExpectedClaim> {
    crate::updates::attested_claims(&json!({}))
        .into_iter()
        .map(Into::into)
        .collect()
}

#[tokio::test]
async fn verifies_every_hop_and_lists_all_skipped_versions() {
    let calls = RefCell::new(vec![]);
    let (_, result) = verify_chain(bytes(history(6)), "1.0.0", POLICY, &expected(), |release| {
        let calls = &calls;
        async move {
            calls.borrow_mut().push(release.version.clone());
            Ok(evidence(&release))
        }
    })
    .await
    .unwrap();
    let versions: Vec<String> = (1..=6).map(|n| format!("1.0.{n}")).collect();
    assert_eq!(*calls.borrow(), versions);
    assert_eq!(result.summary.version, "1.0.6");
    assert_eq!(result.summary.skipped_versions, versions[..5]);
    assert!(!result.summary.checkpoint);
}

#[tokio::test]
async fn never_skip_a_quorate_release_with_an_incomplete_attestation() {
    let (_, result) = verify_chain(
        bytes(history(4)),
        "1.0.0",
        POLICY,
        &expected(),
        |release| async move {
            let mut result = evidence(&release);
            if release.version == "1.0.2" {
                result.summary.attestations.push(VerifiedAttestation {
                    attestant_id: "second".into(),
                    attestant_name: "Second".into(),
                    jurisdiction: "Test".into(),
                    artifact_manifest_sha256: "a".repeat(64),
                    fingerprint_hex: "b".repeat(64),
                    rekor_log_index: 1,
                    attested_at: String::new(),
                    attestant_statement: String::new(),
                    claims: vec![],
                    privacy_guarantees_doc_sha256: "c".repeat(64),
                    unaffirmed: vec![UnaffirmedClaim {
                        claim_id: "privacy_guarantees_not_weakened".into(),
                        statement: "Claim".into(),
                        note: None,
                    }],
                });
            }
            Ok(result)
        },
    )
    .await
    .unwrap();
    assert_eq!(result.summary.version, "1.0.2");
    assert_eq!(result.summary.skipped_versions, ["1.0.1"]);
}

#[tokio::test]
async fn stops_at_first_checkpoint_before_parsing_future_schema() {
    let mut chain = history(6);
    chain[3]["transition"]["installed_policy_sha256"] = "b".repeat(64).into(); // 1.0.3
    for index in &mut chain[..3] {
        index["schema_version"] = 99.into();
        index["future_field"] = true.into();
    }
    let calls = RefCell::new(vec![]);
    let (_, result) = verify_chain(bytes(chain), "1.0.0", POLICY, &expected(), |release| {
        let calls = &calls;
        async move {
            calls.borrow_mut().push(release.version.clone());
            Ok(evidence(&release))
        }
    })
    .await
    .unwrap();
    assert_eq!(*calls.borrow(), ["1.0.1", "1.0.2", "1.0.3"]);
    assert_eq!(result.summary.skipped_versions, ["1.0.1", "1.0.2"]);
    assert!(result.summary.checkpoint);
}

#[tokio::test]
async fn a_bad_intermediate_signature_refuses_the_whole_offer() {
    let calls = RefCell::new(vec![]);
    let result = verify_chain(bytes(history(6)), "1.0.0", POLICY, &expected(), |release| {
        let calls = &calls;
        async move {
            calls.borrow_mut().push(release.version.clone());
            if release.version == "1.0.2" {
                Err(ReleaseCheckError::Rejected("bad signature".into()))
            } else {
                Ok(evidence(&release))
            }
        }
    })
    .await;
    assert!(matches!(result, Err(ReleaseCheckError::Rejected(ref m)) if m == "bad signature"));
    assert_eq!(*calls.borrow(), ["1.0.1", "1.0.2"]);
}

#[tokio::test]
async fn missing_checkpoint_wrong_predecessor_and_legacy_links_fail_closed() {
    for field in [
        "required_policy",
        "previous_version",
        "previous_commit",
        "legacy",
    ] {
        let mut chain = history(3);
        match field {
            "required_policy" => {
                chain[1]["transition"]["required_policy_sha256"] = "b".repeat(64).into()
            }
            "previous_version" => chain[1]["previous_release"]["version"] = "1.0.0".into(),
            "previous_commit" => chain[1]["previous_release"]["git_commit"] = "f".repeat(40).into(),
            _ => {
                chain[1]["schema_version"] = 2.into();
                chain[1].as_object_mut().unwrap().remove("transition");
                chain[1]
                    .as_object_mut()
                    .unwrap()
                    .remove("release_signatures");
            }
        }
        let result = verify_chain(bytes(chain), "1.0.0", POLICY, &expected(), |r| async move {
            Ok(evidence(&r))
        })
        .await;
        assert!(result.is_err(), "accepted {field}");
    }
}

#[tokio::test]
async fn a_claims_change_is_never_hidden_inside_a_skip() {
    let (_, result) = verify_chain(
        bytes(history(4)),
        "1.0.0",
        POLICY,
        &expected(),
        |r| async move {
            let mut e = evidence(&r);
            if r.version == "1.0.2" {
                e.manifest_bytes = br#"{"schema_version":99}"#.to_vec();
            }
            Ok(e)
        },
    )
    .await
    .unwrap();
    assert_eq!(result.summary.version, "1.0.2");
    assert_eq!(result.summary.skipped_versions, ["1.0.1"]);
}

#[tokio::test]
async fn discovery_work_is_bounded_even_for_a_strictly_ordered_fake_history() {
    let dir = tempfile::tempdir().unwrap();
    let last = (MAX_RELEASE_HOPS + 1) as u32;
    for n in 1..=last {
        let path = if n == last {
            dir.path().to_path_buf()
        } else {
            dir.path().join(format!("v1.0.{n}"))
        };
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join("release.json"),
            serde_json::to_vec(&index(n)).unwrap(),
        )
        .unwrap();
    }
    let err = discover_next_release(
        &Fetcher::fixtures(dir.path()),
        "unused",
        "1.0.0",
        &ReleasePins::embedded(),
        &expected(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err.error, ReleaseCheckError::Rejected(ref m) if m.contains("bounded update check"))
    );
}

#[tokio::test]
async fn duplicate_fields_and_build_metadata_cannot_alias_a_version() {
    let mut release = index(1);
    release["version"] = "1.0.1+another-build".into();
    assert!(
        verify_chain(
            bytes(vec![release]),
            "1.0.0",
            POLICY,
            &expected(),
            |r| async move { Ok(evidence(&r)) }
        )
        .await
        .is_err()
    );
    let encoded = serde_json::to_string(&index(1)).unwrap();
    let duplicated = encoded.replacen('{', "{\"version\":\"1.0.9\",", 1);
    assert!(
        verify_chain(
            vec![duplicated.into_bytes()],
            "1.0.0",
            POLICY,
            &expected(),
            |r| async move { Ok(evidence(&r)) }
        )
        .await
        .is_err()
    );
}
