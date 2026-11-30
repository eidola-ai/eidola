//! Produce the transition from the previous release's committed update
//! policy to this release's. No signing output enters a build input.

use std::{path::Path, process::Command};

use anyhow::{Context, Result, bail};
use eidola_attestation::{TrustConstants, trust_shapes::ReleaseTransition, update_policy};

const CONSTANTS: &str = "releases/trust/trust-constants.json";
const TEMPLATES: &str = "releases/schema/attestation-templates.json";
const SIGSTORE: &str = "releases/trust/sigstore-trusted-root.json";

pub fn transition(
    root: &Path,
    previous: &str,
    manifest_sha256: &str,
) -> Result<Option<ReleaseTransition>> {
    let before: TrustConstants =
        serde_json::from_slice(&crate::previous::git_show(root, previous, CONSTANTS)?)?;
    // Accept before emit: the first accepting release is still published
    // in the predecessor's format. Its successor enables signed chains.
    if !before
        .supported_release_schema_versions
        .contains(&update_policy::RELEASE_SCHEMA)
    {
        return Ok(None);
    }
    let after = crate::trust::load(root)?;
    let old_generation = before
        .update_verifier_generation
        .context("previous verifier generation")?;
    let new_generation = after
        .update_verifier_generation
        .context("current verifier generation")?;
    if new_generation < old_generation {
        bail!("update_verifier_generation must not decrease");
    }
    // Conservative gate: verifier/installer code and dependency changes
    // require a checkpoint even when keys and claim text are unchanged.
    let changed = Command::new("git")
        .current_dir(root)
        .args([
            "diff",
            "--quiet",
            previous,
            "HEAD",
            "--",
            "crates/eidola-app-core/src/updater",
            "crates/eidola-app-core/src/updates.rs",
            "crates/eidola-app-core/src/trust_root.rs",
            "crates/eidola-app-core/build.rs",
            "crates/eidola-app-core/Cargo.toml",
            "crates/eidola-attestation",
            "crates/eidola-apple",
            ".cargo/config.toml",
            "Cargo.lock",
            "rust-toolchain.toml",
        ])
        .status()
        .context("checking update-verifier changes")?;
    match changed.code() {
        Some(0) => {}
        Some(1) if new_generation > old_generation => {}
        Some(1) => bail!(
            "update verification, installation, or dependencies changed; bump update_verifier_generation before releasing"
        ),
        _ => bail!("git diff failed checking update-verifier changes"),
    }
    Ok(Some(ReleaseTransition {
        artifact_manifest_sha256: manifest_sha256.into(),
        required_policy_sha256: update_policy::digest(
            &before,
            &crate::previous::git_show(root, previous, TEMPLATES)?,
            &crate::previous::git_show(root, previous, SIGSTORE)?,
        )?,
        installed_policy_sha256: update_policy::digest(
            &after,
            &std::fs::read(root.join(TEMPLATES))?,
            &std::fs::read(root.join(SIGSTORE))?,
        )?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(root: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(root)
            .args([
                "-c",
                "user.name=Release test",
                "-c",
                "user.email=release@example.invalid",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    fn write(root: &Path, path: &str, data: &[u8]) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, data).unwrap();
    }
    fn commit(root: &Path) {
        git(root, &["add", "."]);
        git(root, &["commit", "-qm", "fixture"]);
    }
    fn constants(root: &Path, generation: u32, chain: bool) {
        let mut c: TrustConstants =
            serde_json::from_str(include_str!("../../../releases/trust/trust-constants.json"))
                .unwrap();
        c.update_verifier_generation = Some(generation);
        if !chain {
            c.supported_release_schema_versions.retain(|v| *v != 3);
        }
        write(root, CONSTANTS, &serde_json::to_vec(&c).unwrap());
    }
    fn repo(chain: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git(root, &["init", "-q"]);
        constants(root, 1, chain);
        write(root, TEMPLATES, b"templates");
        write(root, SIGSTORE, b"roots");
        commit(root);
        git(root, &["tag", "v1.0.0"]);
        dir
    }

    #[test]
    fn emission_waits_until_the_predecessor_accepts_chains() {
        let dir = repo(false);
        constants(dir.path(), 1, true);
        commit(dir.path());
        assert!(
            transition(dir.path(), "v1.0.0", &"a".repeat(64))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn ordinary_release_keeps_policy_and_template_rotation_changes_it() {
        let dir = repo(true);
        let root = dir.path();
        write(root, "release-notes.txt", b"ordinary release");
        commit(root);
        let t = transition(root, "v1.0.0", &"a".repeat(64))
            .unwrap()
            .unwrap();
        assert_eq!(t.required_policy_sha256, t.installed_policy_sha256);
        write(root, TEMPLATES, b"new templates");
        commit(root);
        let t = transition(root, "v1.0.0", &"a".repeat(64))
            .unwrap()
            .unwrap();
        assert_ne!(t.required_policy_sha256, t.installed_policy_sha256);
    }

    #[test]
    fn verifier_and_dependency_changes_require_a_generation_bump() {
        for path in ["crates/eidola-app-core/src/updater/mod.rs", "Cargo.lock"] {
            let dir = repo(true);
            let root = dir.path();
            write(root, path, b"changed");
            commit(root);
            assert!(
                transition(root, "v1.0.0", &"a".repeat(64))
                    .unwrap_err()
                    .to_string()
                    .contains("bump update_verifier_generation")
            );
            constants(root, 2, true);
            commit(root);
            let t = transition(root, "v1.0.0", &"a".repeat(64))
                .unwrap()
                .unwrap();
            assert_ne!(t.required_policy_sha256, t.installed_policy_sha256);
            constants(root, 0, true);
            commit(root);
            assert!(transition(root, "v1.0.0", &"a".repeat(64)).is_err());
        }
    }
}
