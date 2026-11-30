//! Identity of update policy, independent of inference deployments.
//!
//! Release signatures cover a fixed typed statement, not discovery URLs
//! or other signatures. All signers sign the same bytes. A client keeps
//! using its embedded policy and stops at a release installing another one.

use anyhow::{Result, bail};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{ReleaseIndex, TrustConstants};

pub const RELEASE_SCHEMA: u32 = 3;

/// Hash only update-verification inputs. Formatting changes in the two
/// embedded JSON documents conservatively create a checkpoint as well.
/// The v1 encoding is fixed: future code must still reproduce old hashes.
pub fn digest(constants: &TrustConstants, templates: &[u8], sigstore: &[u8]) -> Result<String> {
    let generation = constants
        .update_verifier_generation
        .filter(|v| *v > 0)
        .ok_or_else(|| anyhow::anyhow!("missing positive update_verifier_generation"))?;
    #[derive(Serialize)]
    struct Policy<'a> {
        domain: &'static str,
        verifier_generation: u32,
        attestants: &'a [String],
        threshold: u32,
        ci_identity: &'a str,
        ci_issuer: &'a str,
        release_schemas: &'a [u32],
        attestation_schemas: &'a [u32],
        templates_sha256: String,
        sigstore_sha256: String,
    }
    let policy = Policy {
        domain: "eidola-update-policy/v1",
        verifier_generation: generation,
        attestants: &constants.trusted_attestant_fingerprints,
        threshold: constants.min_human_attestations,
        ci_identity: &constants.expected_ci_identity_pattern,
        ci_issuer: &constants.expected_ci_issuer,
        release_schemas: &constants.supported_release_schema_versions,
        attestation_schemas: &constants.supported_attestation_schema_versions,
        templates_sha256: hex_digest(templates),
        sigstore_sha256: hex_digest(sigstore),
    };
    Ok(hex_digest(&serde_json::to_vec(&policy)?))
}

/// Exact bytes signed by each release officer. Declaration order is part
/// of this format; changing it requires a new release schema. URLs remain
/// untrusted routing hints; the manifest authenticates artifact contents.
pub fn release_statement(release: &ReleaseIndex) -> Result<Vec<u8>> {
    let transition = release
        .transition
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("release has no authenticated transition"))?;
    for hash in [
        &transition.artifact_manifest_sha256,
        &transition.required_policy_sha256,
        &transition.installed_policy_sha256,
    ] {
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            bail!("release transition hashes must be lowercase SHA-256 hex");
        }
    }
    #[derive(Serialize)]
    struct Statement<'a> {
        domain: &'static str,
        schema_version: u32,
        version: &'a str,
        git_tag: &'a str,
        git_commit: &'a str,
        previous_release: &'a Option<crate::PreviousRelease>,
        transition: &'a crate::trust_shapes::ReleaseTransition,
    }
    Ok(serde_json::to_vec(&Statement {
        domain: "eidola-release/v1",
        schema_version: release.schema_version,
        version: &release.version,
        git_tag: &release.git_tag,
        git_commit: &release.git_commit,
        previous_release: &release.previous_release,
        transition,
    })?)
}

fn hex_digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn constants() -> TrustConstants {
        serde_json::from_str(include_str!("../../../releases/trust/trust-constants.json")).unwrap()
    }

    #[test]
    fn policy_v1_encoding_remains_reproducible_by_future_publishers() {
        let mut c = constants();
        c.update_verifier_generation = Some(7);
        c.trusted_attestant_fingerprints = vec!["key".into()];
        c.min_human_attestations = 2;
        c.expected_ci_identity_pattern = "ci".into();
        c.expected_ci_issuer = "issuer".into();
        c.supported_release_schema_versions = vec![3];
        c.supported_attestation_schema_versions = vec![1];
        assert_eq!(
            digest(&c, b"templates", b"roots").unwrap(),
            "dda7340a816aa5da293a859a125c60497342d99634bd7a0dd08bae8a40113ce6"
        );
    }

    #[test]
    fn every_verification_input_changes_policy_but_discovery_does_not() {
        let c = constants();
        let base = digest(&c, b"templates", b"roots").unwrap();
        for field in [
            "update_verifier_generation",
            "trusted_attestant_fingerprints",
            "min_human_attestations",
            "expected_ci_identity_pattern",
            "expected_ci_issuer",
            "supported_release_schema_versions",
            "supported_attestation_schema_versions",
        ] {
            let mut value = serde_json::to_value(&c).unwrap();
            match field {
                "update_verifier_generation" | "min_human_attestations" => {
                    value[field] = json!(999)
                }
                "trusted_attestant_fingerprints" => value[field] = json!(["new key"]),
                "supported_release_schema_versions" | "supported_attestation_schema_versions" => {
                    value[field] = json!([999])
                }
                _ => value[field] = json!("new identity"),
            }
            let changed = serde_json::from_value(value).unwrap();
            assert_ne!(
                digest(&changed, b"templates", b"roots").unwrap(),
                base,
                "{field}"
            );
        }
        assert_ne!(digest(&c, b"new templates", b"roots").unwrap(), base);
        assert_ne!(digest(&c, b"templates", b"new roots").unwrap(), base);
        let mut changed = c;
        changed.update_releases_url = "https://another.example/releases".into();
        assert_eq!(digest(&changed, b"templates", b"roots").unwrap(), base);
        changed.update_verifier_generation = None;
        assert!(digest(&changed, b"templates", b"roots").is_err());
        changed.update_verifier_generation = Some(0);
        assert!(digest(&changed, b"templates", b"roots").is_err());
    }

    #[test]
    fn statement_authenticates_identity_predecessor_manifest_and_policies() {
        let value = json!({
            "schema_version": 3, "version": "1.0.2", "git_tag": "v1.0.2", "git_commit": "b".repeat(40),
            "released_at": "today", "previous_release": {"version": "1.0.1", "git_commit": "a".repeat(40)},
            "artifact_manifest": {"url": "manifest", "sigstore_bundle_url": "ci"},
            "human_attestations": [], "artifacts": {}, "release_signatures": [{"url":"sig"}],
            "transition": {"artifact_manifest_sha256": "c".repeat(64), "required_policy_sha256": "d".repeat(64), "installed_policy_sha256": "e".repeat(64)},
        });
        let statement = |v| release_statement(&serde_json::from_value(v).unwrap()).unwrap();
        let base = statement(value.clone());
        let parsed: serde_json::Value = serde_json::from_slice(&base).unwrap();
        assert_eq!(parsed["domain"], "eidola-release/v1");
        // The serialization order is part of the signed format.
        assert_eq!(
            String::from_utf8(base.clone()).unwrap(),
            format!(
                r#"{{"domain":"eidola-release/v1","schema_version":3,"version":"1.0.2","git_tag":"v1.0.2","git_commit":"{}","previous_release":{{"version":"1.0.1","git_commit":"{}"}},"transition":{{"artifact_manifest_sha256":"{}","required_policy_sha256":"{}","installed_policy_sha256":"{}"}}}}"#,
                "b".repeat(40),
                "a".repeat(40),
                "c".repeat(64),
                "d".repeat(64),
                "e".repeat(64),
            )
        );
        for pointer in [
            "/schema_version",
            "/version",
            "/git_tag",
            "/git_commit",
            "/previous_release/version",
            "/previous_release/git_commit",
            "/transition/artifact_manifest_sha256",
            "/transition/required_policy_sha256",
            "/transition/installed_policy_sha256",
        ] {
            let mut changed = value.clone();
            *changed.pointer_mut(pointer).unwrap() = if pointer == "/schema_version" {
                json!(4)
            } else if pointer.starts_with("/transition/") {
                json!("f".repeat(64))
            } else {
                json!("changed")
            };
            assert_ne!(statement(changed), base, "{pointer}");
        }
        let mut changed = value.clone();
        changed["artifact_manifest"]["url"] = json!("mirror");
        changed["release_signatures"] = json!([]);
        changed["released_at"] = json!("tomorrow");
        assert_eq!(statement(changed), base);
        let mut invalid: ReleaseIndex = serde_json::from_value(value).unwrap();
        invalid.transition.as_mut().unwrap().installed_policy_sha256 = "E".repeat(64);
        assert!(release_statement(&invalid).is_err());
    }
}
