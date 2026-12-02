//! Produce the transition from the previous release's committed update
//! policy to this release's. No signing output enters a build input.

use std::{path::Path, process::Command};

use anyhow::{Context, Result, bail};
use eidola_attestation::{trust_shapes::ReleaseTransition, update_policy};

const TEMPLATES: &str = "releases/schema/attestation-templates.json";
const SIGSTORE: &str = "releases/trust/sigstore-trusted-root.json";

pub fn transition(
    root: &Path,
    previous: &str,
    manifest_sha256: &str,
) -> Result<Option<ReleaseTransition>> {
    let before = crate::previous::policy_at(root, previous)?;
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
            "rust-toolchain.toml",
        ])
        .status()
        .context("checking update-verifier changes")?;
    let code_changed = match changed.code() {
        Some(0) => false,
        Some(1) => true,
        _ => bail!("git diff failed checking update-verifier changes"),
    };
    if new_generation == old_generation
        && (code_changed || dependency_inputs(root, previous)? != dependency_inputs(root, "HEAD")?)
    {
        bail!(
            "update verification, installation, or dependencies changed; bump update_verifier_generation before releasing"
        );
    }
    Ok(Some(ReleaseTransition {
        artifact_manifest_sha256: manifest_sha256.into(),
        required_policy_sha256: update_policy::digest(
            &before,
            &crate::previous::git_show(root, previous, TEMPLATES)?,
            &crate::previous::git_show(root, previous, SIGSTORE)?,
        )?,
        installed_policy_sha256: update_policy::digest(
            &(&after).into(),
            &std::fs::read(root.join(TEMPLATES))?,
            &std::fs::read(root.join(SIGSTORE))?,
        )?,
    }))
}

/// Compare committed Cargo inputs, excluding only the inherited release
/// version. Dependency versions, sources, checksums, and edges still count.
/// Parsing TOML also avoids checkpoints for whitespace or comment changes.
fn dependency_inputs(root: &Path, reference: &str) -> Result<(toml::Value, toml::Value)> {
    let read = |path| -> Result<toml::Value> {
        let bytes = crate::previous::git_show(root, reference, path)?;
        toml::from_str(std::str::from_utf8(&bytes)?)
            .with_context(|| format!("parsing {reference}:{path}"))
    };
    let mut manifest = read("Cargo.toml")?;
    let version = manifest
        .get("workspace")
        .and_then(|v| v.get("package"))
        .and_then(|v| v.get("version"))
        .and_then(toml::Value::as_str)
        .context("workspace package version")?
        .to_owned();
    manifest["workspace"]["package"]["version"] = toml::Value::String("<workspace>".into());

    // Workspace crates live immediately under crates/. Read their manifests
    // at this ref: a name prefix or a source-less lock entry alone does not
    // prove that a package inherits the workspace version.
    let paths = Command::new("git")
        .current_dir(root)
        .args(["ls-tree", "-r", "--name-only", reference, "--", "crates"])
        .output()
        .context("listing committed crate manifests")?;
    if !paths.status.success() {
        bail!("git ls-tree failed listing crate manifests");
    }
    let mut inherited = std::collections::BTreeSet::new();
    for path in std::str::from_utf8(&paths.stdout)?.lines() {
        let parts: Vec<_> = path.split('/').collect();
        if parts.len() != 3 || parts[2] != "Cargo.toml" {
            continue;
        }
        let member = read(path)?;
        if member
            .get("package")
            .and_then(|v| v.get("version"))
            .and_then(|v| v.get("workspace"))
            .and_then(toml::Value::as_bool)
            == Some(true)
        {
            inherited.insert(
                member["package"]["name"]
                    .as_str()
                    .context("crate package name")?
                    .to_owned(),
            );
        }
    }
    let mut lock = read("Cargo.lock")?;
    if lock.get("version").and_then(toml::Value::as_integer) != Some(4) {
        bail!("unsupported Cargo.lock format for dependency comparison");
    }
    let packages = lock
        .get_mut("package")
        .and_then(toml::Value::as_array_mut)
        .context("Cargo.lock packages")?;
    let mut normalized = std::collections::BTreeSet::new();
    for package in packages.iter_mut() {
        let name = package
            .get("name")
            .and_then(toml::Value::as_str)
            .context("locked package name")?;
        if inherited.contains(name)
            && package.get("source").is_none()
            && package.get("version").and_then(toml::Value::as_str) == Some(version.as_str())
        {
            normalized.insert(name.to_owned());
            package["version"] = toml::Value::String("<workspace>".into());
        }
    }
    for package in packages {
        if let Some(dependencies) = package
            .get_mut("dependencies")
            .and_then(toml::Value::as_array_mut)
        {
            for dependency in dependencies {
                let id = dependency.as_str().context("locked dependency ID")?;
                if let Some((name, qualified_version)) = id.split_once(' ')
                    && normalized.contains(name)
                    && qualified_version == version
                {
                    *dependency = toml::Value::String(format!("{name} <workspace>"));
                }
            }
        }
    }
    Ok((manifest, lock))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::previous::TRUST_CONSTANTS_PATH as CONSTANTS;
    use eidola_attestation::TrustConstants;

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
    fn workspace(root: &Path, version: &str) {
        write(root, "Cargo.toml", format!("[workspace]\nmembers = [\"crates/*\"]\n[workspace.package]\nversion = \"{version}\"\n").as_bytes());
        write(
            root,
            "crates/app/Cargo.toml",
            b"[package]\nname = \"app\"\nversion.workspace = true\n",
        );
        write(
            root,
            "crates/consumer/Cargo.toml",
            b"[package]\nname = \"consumer\"\nversion.workspace = true\n",
        );
        write(
            root,
            "crates/local/Cargo.toml",
            b"[package]\nname = \"local\"\nversion = \"9.0.0\"\n",
        );
        write(
            root,
            "Cargo.lock",
            format!(
                r#"version = 4

[[package]]
name = "app"
version = "{version}"
dependencies = ["external"]

[[package]]
name = "external"
version = "1.2.3"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aaa"

[[package]]
name = "consumer"
version = "{version}"
dependencies = ["app {version}", "app 2.0.0", "local"]

[[package]]
name = "app"
version = "2.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bbb"

[[package]]
name = "local"
version = "9.0.0"
"#
            )
            .as_bytes(),
        );
    }

    fn repo(chain: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git(root, &["init", "-q"]);
        constants(root, 1, chain);
        write(root, TEMPLATES, b"templates");
        write(root, SIGSTORE, b"roots");
        workspace(root, "1.0.0");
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
    fn a_predecessor_written_in_an_older_shape_still_reads() {
        // v0.0.8's file, verbatim: it has a field this build's
        // `TrustConstants` does not know and lacks two it requires.
        let dir = repo(false);
        let root = dir.path();
        write(
            root,
            CONSTANTS,
            br#"{
  "schema_version": 1,
  "trusted_attestant_fingerprints": [
    "8a43fac439b3509114063274268dd1b3e4cd9616709c6130ebea71d931bc28e6"
  ],
  "min_human_attestations": 1,
  "expected_ci_identity_pattern": "https://github.com/eidola-ai/eidola/.github/workflows/tinfoil-build.yml@refs/tags/v*",
  "expected_ci_issuer": "https://token.actions.githubusercontent.com",
  "supported_release_schema_versions": [1],
  "supported_attestation_schema_versions": [1],
  "update_discovery_url": "https://api.github.com/repos/eidola-ai/eidola/releases/latest",
  "server_url_template": "https://gateway-{hash}.eidola.containers.tinfoil.sh",
  "server_url_hash_length": 16
}
"#,
        );
        commit(root);
        git(root, &["tag", "v1.0.1"]);
        constants(root, 1, true);
        commit(root);
        assert!(
            transition(root, "v1.0.1", &"a".repeat(64))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_chained_predecessor_with_other_non_policy_fields_keeps_its_policy() {
        // Non-policy fields renamed between releases leave the required
        // policy exactly what the predecessor's own build computed.
        let dir = repo(true);
        let root = dir.path();
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join(CONSTANTS)).unwrap()).unwrap();
        let built_with: TrustConstants = serde_json::from_value(value.clone()).unwrap();
        let object = value.as_object_mut().unwrap();
        let url = object.remove("update_releases_url").unwrap();
        object.insert("update_discovery_url".into(), url);
        write(root, CONSTANTS, &serde_json::to_vec(&value).unwrap());
        commit(root);
        git(root, &["tag", "v1.0.1"]);
        constants(root, 1, true);
        commit(root);
        let t = transition(root, "v1.0.1", &"a".repeat(64))
            .unwrap()
            .unwrap();
        assert_eq!(
            t.required_policy_sha256,
            update_policy::digest(&(&built_with).into(), b"templates", b"roots").unwrap()
        );
        assert_eq!(t.required_policy_sha256, t.installed_policy_sha256);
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
    fn a_workspace_version_bump_does_not_require_a_checkpoint() {
        let dir = repo(true);
        let root = dir.path();
        workspace(root, "1.0.1");
        commit(root);
        let t = transition(root, "v1.0.0", &"a".repeat(64))
            .unwrap()
            .unwrap();
        assert_eq!(t.required_policy_sha256, t.installed_policy_sha256);
        assert_eq!(
            dependency_inputs(root, "v1.0.0").unwrap(),
            dependency_inputs(root, "HEAD").unwrap()
        );
    }

    #[test]
    fn a_version_bump_does_not_hide_changed_dependency_inputs() {
        for change in [
            "registry version",
            "source",
            "checksum",
            "edge",
            "local version",
            "same-named registry version",
            "workspace dependency",
        ] {
            let dir = repo(true);
            let root = dir.path();
            workspace(root, "1.0.1");
            let mut lock: toml::Value =
                toml::from_str(&std::fs::read_to_string(root.join("Cargo.lock")).unwrap()).unwrap();
            let packages = lock["package"].as_array_mut().unwrap();
            match change {
                "registry version" => packages[1]["version"] = "1.2.4".into(),
                "source" => {
                    packages[1]["source"] = "git+https://example.invalid/dependency#abcdef".into()
                }
                "checksum" => packages[1]["checksum"] = "changed".into(),
                "edge" => {
                    packages[2]["dependencies"].as_array_mut().unwrap().pop();
                }
                "local version" => packages[4]["version"] = "9.0.1".into(),
                "same-named registry version" => packages[3]["version"] = "2.0.1".into(),
                _ => {
                    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
                    write(
                        root,
                        "Cargo.toml",
                        format!("{manifest}\n[workspace.dependencies]\nexternal = \"2\"\n")
                            .as_bytes(),
                    );
                }
            }
            write(
                root,
                "Cargo.lock",
                toml::to_string(&lock).unwrap().as_bytes(),
            );
            commit(root);
            let err = transition(root, "v1.0.0", &"a".repeat(64)).unwrap_err();
            assert!(
                err.to_string().contains("bump update_verifier_generation"),
                "{change}: {err}"
            );
        }
    }

    #[test]
    fn verifier_and_dependency_changes_require_a_generation_bump() {
        for path in ["crates/eidola-app-core/src/updater/mod.rs", "Cargo.lock"] {
            let dir = repo(true);
            let root = dir.path();
            if path == "Cargo.lock" {
                let lock = std::fs::read_to_string(root.join(path)).unwrap();
                write(root, path, lock.replace("1.2.3", "1.2.4").as_bytes());
            } else {
                write(root, path, b"changed");
            }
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
