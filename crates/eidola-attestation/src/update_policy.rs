//! Identity of update policy, independent of inference deployments.
//!
//! Release signatures cover a fixed typed statement, not discovery URLs
//! or other signatures. All signers sign the same bytes. A client keeps
//! using its embedded policy and stops at a release installing another one.

use anyhow::{Result, bail};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{
    AppleSignaturePolicy, PreviousRelease, ReleaseIndex, TrustConstants, TrustedAttestant,
};

/// The `release.json` schema this build writes.
pub const RELEASE_SCHEMA: u32 = 6;
pub const ATTESTATION_SCHEMA: u32 = 2;

/// Plain text shown in a terminal, desktop, and mobile. Keep release and
/// attestation notes bounded, without embedded terminal or bidi control codes.
pub fn check_text(text: &str, max_bytes: usize) -> Result<()> {
    if text.trim().is_empty() || text.len() > max_bytes || text.chars().any(|c| {
        (c.is_control() && c != '\n')
            || matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{2028}' | '\u{2029}' | '\u{feff}')
    }) {
        bail!("expected nonempty plain text of at most {max_bytes} bytes without control characters");
    }
    Ok(())
}

impl crate::trust_shapes::ReleaseContents {
    pub fn new(notes: &str) -> Result<Self> {
        check_text(notes, 8192)?;
        Ok(Self {
            notes_sha256: hex_digest(notes.as_bytes()),
            attestations: Default::default(),
        })
    }

    pub fn record(&mut self, id: &str, document: &[u8]) -> Result<()> {
        if self
            .attestations
            .insert(id.to_string(), hex_digest(document))
            .is_some()
        {
            bail!("duplicate attestation for {id}");
        }
        Ok(())
    }
}

/// The fields of `trust-constants.json` that update policy covers, and
/// nothing else.
#[derive(Debug, Clone)]
pub struct PolicyInputs {
    pub trusted_attestants: Vec<TrustedAttestant>,
    pub min_human_attestations: u32,
    pub expected_ci_identity_pattern: String,
    pub expected_ci_issuer: String,
    pub supported_release_schema_versions: Vec<u32>,
    pub supported_attestation_schema_versions: Vec<u32>,
    pub apple_signature_policy: AppleSignaturePolicy,
}

impl From<&TrustConstants> for PolicyInputs {
    fn from(c: &TrustConstants) -> Self {
        Self {
            trusted_attestants: c.trusted_attestants.clone(),
            min_human_attestations: c.min_human_attestations,
            expected_ci_identity_pattern: c.expected_ci_identity_pattern.clone(),
            expected_ci_issuer: c.expected_ci_issuer.clone(),
            supported_release_schema_versions: c.supported_release_schema_versions.clone(),
            supported_attestation_schema_versions: c.supported_attestation_schema_versions.clone(),
            apple_signature_policy: c.apple_signature_policy.clone(),
        }
    }
}

/// Hash only update-verification inputs. Formatting changes in the two
/// embedded JSON documents conservatively create a checkpoint as well.
///
/// Only a release's own build computes its policy: its clients embed the
/// hash, its manifest records it, and the release tool built from it
/// signs the next release's transition from it. So the encoding may change
/// between releases; a change is a checkpoint like any other policy change.
/// Verifier code carries no number of its own here: what a verifier
/// accepts is named by the schema versions it supports.
pub fn digest(constants: &PolicyInputs, templates: &[u8], sigstore: &[u8]) -> Result<String> {
    #[derive(Serialize)]
    struct Policy<'a> {
        domain: &'static str,
        attestants: &'a [TrustedAttestant],
        threshold: u32,
        ci_identity: &'a str,
        ci_issuer: &'a str,
        release_schemas: &'a [u32],
        attestation_schemas: &'a [u32],
        apple_signature: &'a AppleSignaturePolicy,
        templates_sha256: String,
        sigstore_sha256: String,
    }
    let policy = Policy {
        domain: "eidola-update-policy/v4",
        attestants: &constants.trusted_attestants,
        threshold: constants.min_human_attestations,
        ci_identity: &constants.expected_ci_identity_pattern,
        ci_issuer: &constants.expected_ci_issuer,
        release_schemas: &constants.supported_release_schema_versions,
        attestation_schemas: &constants.supported_attestation_schema_versions,
        apple_signature: &constants.apple_signature_policy,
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
    match (&transition.contents, &release.release_notes) {
        (None, None) if matches!(release.schema_version, 3..=5) => (),
        (Some(contents), Some(notes)) if release.schema_version == RELEASE_SCHEMA => {
            check_text(notes, 8192)?;
            if contents.notes_sha256 != hex_digest(notes.as_bytes()) {
                bail!("release notes differ from the signed digest");
            }
        }
        _ => bail!("release notes and inventory do not match the release schema"),
    }
    statement(&StatementFields {
        schema_version: release.schema_version,
        version: &release.version,
        git_tag: &release.git_tag,
        git_commit: &release.git_commit,
        previous_release: &release.previous_release,
        transition,
    })
}

/// What a release statement covers, for a signer that has no `release.json`
/// yet: `release-tool attest` signs the statement, and `release.json` is
/// assembled around it afterwards.
pub struct StatementFields<'a> {
    pub schema_version: u32,
    pub version: &'a str,
    pub git_tag: &'a str,
    pub git_commit: &'a str,
    pub previous_release: &'a Option<PreviousRelease>,
    pub transition: &'a crate::trust_shapes::ReleaseTransition,
}

/// The exact bytes [`release_statement`] returns for a release with these
/// fields.
pub fn statement(fields: &StatementFields<'_>) -> Result<Vec<u8>> {
    let transition = fields.transition;
    if !matches!(
        (fields.schema_version, &transition.contents),
        (3..=5, None) | (RELEASE_SCHEMA, Some(_))
    ) {
        bail!("release inventory does not match the release schema");
    }
    for hash in [
        &transition.artifact_manifest_sha256,
        &transition.required_policy_sha256,
        &transition.installed_policy_sha256,
    ]
    .into_iter()
    .chain(
        transition
            .contents
            .iter()
            .flat_map(|c| std::iter::once(&c.notes_sha256).chain(c.attestations.values())),
    ) {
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
        schema_version: fields.schema_version,
        version: fields.version,
        git_tag: fields.git_tag,
        git_commit: fields.git_commit,
        previous_release: fields.previous_release,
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
    fn every_verification_input_changes_policy_but_discovery_does_not() {
        let c = constants();
        let base = digest(&c, b"templates", b"roots").unwrap();
        for field in [
            "trusted_attestants",
            "min_human_attestations",
            "expected_ci_identity_pattern",
            "expected_ci_issuer",
            "supported_release_schema_versions",
            "supported_attestation_schema_versions",
            "apple_signature_policy.signing_identifier",
            "apple_signature_policy.accepted_team_ids",
            "apple_signature_policy.entitlements",
            "apple_signature_policy.designated_requirement",
        ] {
            let mut value = serde_json::to_value(&c).unwrap();
            if let Some(member) = field.strip_prefix("apple_signature_policy.") {
                value["apple_signature_policy"][member] = match member {
                    "accepted_team_ids" => json!(["OTHERTEAM1"]),
                    "entitlements" => json!({"com.apple.security.cs.allow-jit": true}),
                    _ => json!("changed"),
                };
                let changed = serde_json::from_value(value).unwrap();
                assert_ne!(
                    digest(&changed, b"templates", b"roots").unwrap(),
                    base,
                    "{field}"
                );
                continue;
            }
            match field {
                "min_human_attestations" => value[field] = json!(999),
                "trusted_attestants" => {
                    value[field] = json!([{"ecdsa_p384_spki": "new", "ml_dsa_87_spki": "key"}])
                }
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
    }

    #[test]
    fn statement_authenticates_identity_predecessor_manifest_and_policies() {
        let value = json!({
            "schema_version": 5, "version": "1.0.2", "git_tag": "v1.0.2", "git_commit": "b".repeat(40),
            "released_at": "today", "previous_release": {"version": "1.0.1", "git_commit": "a".repeat(40)},
            "artifact_manifest": {"url": "manifest", "sigstore_bundle_url": "ci"},
            "human_attestations": [], "artifacts": {}, "release_signatures": [{"url":"sig", "ml_dsa_87_signature_url":"pq"}],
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
                r#"{{"domain":"eidola-release/v1","schema_version":5,"version":"1.0.2","git_tag":"v1.0.2","git_commit":"{}","previous_release":{{"version":"1.0.1","git_commit":"{}"}},"transition":{{"artifact_manifest_sha256":"{}","required_policy_sha256":"{}","installed_policy_sha256":"{}"}}}}"#,
                "b".repeat(40),
                "a".repeat(40),
                "c".repeat(64),
                "d".repeat(64),
                "e".repeat(64),
            )
        );
        for pointer in [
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
            *changed.pointer_mut(pointer).unwrap() = if pointer.starts_with("/transition/") {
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
        let mut with_notes: ReleaseIndex = serde_json::from_value(value.clone()).unwrap();
        with_notes.schema_version = RELEASE_SCHEMA;
        assert!(release_statement(&with_notes).is_err());
        let mut contents = crate::trust_shapes::ReleaseContents::new("Approved notes").unwrap();
        contents.record("bob", b"incomplete attestation").unwrap();
        contents.record("alice", b"approval").unwrap();
        with_notes.transition.as_mut().unwrap().contents = Some(contents);
        with_notes.release_notes = Some("Approved notes".into());
        let frozen = release_statement(&with_notes).unwrap();
        assert_ne!(frozen, base);
        with_notes
            .transition
            .as_mut()
            .unwrap()
            .contents
            .as_mut()
            .unwrap()
            .attestations
            .remove("bob");
        assert_ne!(release_statement(&with_notes).unwrap(), frozen);
        with_notes.release_notes = Some("Substitution".into());
        assert!(release_statement(&with_notes).is_err());
        assert!(check_text(" \n", 1024).is_err());
        assert!(check_text("\x1b[2J", 1024).is_err());
        let mut invalid: ReleaseIndex = serde_json::from_value(value).unwrap();
        invalid.transition.as_mut().unwrap().installed_policy_sha256 = "E".repeat(64);
        assert!(release_statement(&invalid).is_err());
    }
}
