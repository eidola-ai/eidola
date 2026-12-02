//! Identity of update policy, independent of inference deployments.
//!
//! Release signatures cover a fixed typed statement, not discovery URLs
//! or other signatures. All signers sign the same bytes. A client keeps
//! using its embedded policy and stops at a release installing another one.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{ReleaseIndex, TrustConstants};

pub const RELEASE_SCHEMA: u32 = 3;

/// The fields of `trust-constants.json` that update policy covers, and
/// nothing else.
///
/// A publisher reads these from the *previous* release's file, written
/// against that release's [`TrustConstants`], which may have fields this
/// build has never heard of and lack ones it requires. So this shape
/// ignores unknown fields, unlike every shape in [`crate::trust_shapes`]:
/// whatever is not listed here is, by definition, not policy. A policy
/// field renamed or removed still fails the parse, which is the point.
#[derive(Debug, Clone, Deserialize)]
pub struct PolicyInputs {
    /// Absent only in releases predating authenticated release chains.
    #[serde(default)]
    pub update_verifier_generation: Option<u32>,
    pub trusted_attestant_fingerprints: Vec<String>,
    pub min_human_attestations: u32,
    pub expected_ci_identity_pattern: String,
    pub expected_ci_issuer: String,
    pub supported_release_schema_versions: Vec<u32>,
    pub supported_attestation_schema_versions: Vec<u32>,
}

impl From<&TrustConstants> for PolicyInputs {
    fn from(c: &TrustConstants) -> Self {
        Self {
            update_verifier_generation: c.update_verifier_generation,
            trusted_attestant_fingerprints: c.trusted_attestant_fingerprints.clone(),
            min_human_attestations: c.min_human_attestations,
            expected_ci_identity_pattern: c.expected_ci_identity_pattern.clone(),
            expected_ci_issuer: c.expected_ci_issuer.clone(),
            supported_release_schema_versions: c.supported_release_schema_versions.clone(),
            supported_attestation_schema_versions: c.supported_attestation_schema_versions.clone(),
        }
    }
}

/// Hash only update-verification inputs. Formatting changes in the two
/// embedded JSON documents conservatively create a checkpoint as well.
///
/// The v1 encoding is fixed: a publisher computes its predecessor's policy
/// with this function, so it must reproduce every hash an installed client
/// was built with. A change to what policy covers is a new encoding beside
/// this one (a new `domain`), never an edit to it.
pub fn digest(constants: &PolicyInputs, templates: &[u8], sigstore: &[u8]) -> Result<String> {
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

    fn digest(c: &TrustConstants, templates: &[u8], sigstore: &[u8]) -> Result<String> {
        super::digest(&c.into(), templates, sigstore)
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
    fn a_predecessor_file_hashes_as_its_own_build_hashed_it() {
        // A client hashes its constants through `TrustConstants`; a
        // publisher hashes the same file read as `PolicyInputs`.
        let file = include_str!("../../../releases/trust/trust-constants.json");
        let read: PolicyInputs = serde_json::from_str(file).unwrap();
        assert_eq!(
            super::digest(&read, b"templates", b"roots").unwrap(),
            digest(&constants(), b"templates", b"roots").unwrap()
        );
    }

    #[test]
    fn policy_inputs_ignore_fields_other_releases_carry_but_not_missing_policy() {
        let mut value = serde_json::to_value(constants()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("update_releases_url");
        object.insert(
            "update_discovery_url".into(),
            json!("https://example.invalid"),
        );
        let read: PolicyInputs = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(
            super::digest(&read, b"templates", b"roots").unwrap(),
            digest(&constants(), b"templates", b"roots").unwrap()
        );
        value.as_object_mut().unwrap().remove("expected_ci_issuer");
        assert!(serde_json::from_value::<PolicyInputs>(value).is_err());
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
