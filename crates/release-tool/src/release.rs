//! Which release this build attests, and why this build is the one to
//! attest it.
//!
//! A release is checked by the clients of the release before it, so it is
//! attested by the release tool built from that release: the trust
//! constants, templates, Sigstore roots and CI pin compiled into this tool
//! are the ones those clients embed, and everything it emits is in the
//! formats they accept. Nothing here reads another release's source.
//! Everything the tool learns about the release it attests comes from that
//! release's CI-signed `artifact-manifest.json`, checked against this
//! build's CI pin, and from GitHub.
//!
//! The manifest names the release it follows (`previous_release`), so the
//! tool to use is a fact of the signed source rather than an argument:
//! this build attests exactly the releases whose `previous_release` is its
//! own version. A release naming none is the first of its chain and is
//! attested by the tool built from itself.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use eidola_app_core::trust_root;

/// The version this tool was built at: the release whose clients it speaks
/// for.
pub const OWN_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The release fields of `artifact-manifest.json`. All three are derived
/// from the release's source and covered by CI's signature over the
/// manifest.
#[derive(Debug, Clone)]
pub struct ManifestRelease {
    pub previous_release: Option<eidola_attestation::PreviousRelease>,
    /// The update policy the release's own clients embed.
    pub update_policy_sha256: String,
    /// sha256 of the release's `docs/privacy-guarantees.md`.
    pub privacy_guarantees_sha256: String,
}

/// What `attest` signs about and `publish` publishes, established by
/// [`identify`].
#[derive(Debug)]
pub struct Release {
    pub tag: String,
    /// The commit the tag names on GitHub.
    pub git_commit: String,
    /// The CI-signed manifest, exactly as published.
    pub manifest_bytes: Vec<u8>,
    pub manifest_sha256: String,
    pub fields: ManifestRelease,
}

/// Fetch and check the release `tag` names, and require this build to be
/// the tool that attests it.
///
/// `reproduced_manifest` is the manifest the attestant regenerated from the
/// tagged source; the CI-built one must equal it byte for byte. `None` skips
/// that comparison, for `publish`, which stands on the attestations of
/// those who made it.
pub fn identify(repo: &str, tag: &str, reproduced_manifest: Option<&Path>) -> Result<Release> {
    let version = tag_version(tag)?;
    // Resolve once. Check the certificate against the same commit that
    // attestants sign and publication records in the release index.
    let git_commit = crate::github::tag_commit(repo, tag)?;
    let manifest_bytes =
        crate::manifest::fetch_verified_manifest(repo, tag, &git_commit, reproduced_manifest)?;
    let fields = read_fields(&manifest_bytes)
        .with_context(|| format!("reading the release fields of {tag}'s artifact-manifest.json"))?;
    check_lineage(
        OWN_VERSION,
        trust_root::UPDATE_POLICY_SHA256,
        tag,
        &version,
        &fields,
    )?;

    if let Some(previous) = &fields.previous_release {
        check_predecessor(repo, previous)?;
    }

    let manifest_sha256 = crate::sha256_hex(&manifest_bytes);
    println!("\n== Release commits ==");
    println!("  this:     {tag}  →  {git_commit}");
    match &fields.previous_release {
        Some(p) => println!("  previous: v{}  →  {}", p.version, p.git_commit),
        None => println!("  previous: none ({tag} is the first release of its chain)"),
    }
    println!("  manifest: sha256 {manifest_sha256}");
    let policy = &fields.update_policy_sha256;
    if policy == trust_root::UPDATE_POLICY_SHA256 {
        println!("  update policy (unchanged): {policy}");
    } else {
        println!("  required policy:  {}", trust_root::UPDATE_POLICY_SHA256);
        println!("  installed policy: {policy}");
        println!("  Checkpoint required. Clients install this release before any later one.");
    }
    Ok(Release {
        tag: tag.to_string(),
        git_commit,
        manifest_bytes,
        manifest_sha256,
        fields,
    })
}

/// The version a release tag names: `vMAJOR.MINOR.PATCH[-PRE]`.
pub fn tag_version(tag: &str) -> Result<semver::Version> {
    let version = tag
        .strip_prefix('v')
        .and_then(|v| semver::Version::parse(v).ok())
        .filter(|v| v.build.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("`{tag}` is not a release tag (vMAJOR.MINOR.PATCH[-PRE])")
        })?;
    Ok(version)
}

/// The release fields of a manifest, held to their exact shape: every one
/// present (`previous_release` explicitly `null` for the first release),
/// hashes as lowercase hex.
pub fn read_fields(manifest: &[u8]) -> Result<ManifestRelease> {
    #[derive(Deserialize)]
    struct Fields {
        previous_release: Option<eidola_attestation::PreviousRelease>,
        update_policy_sha256: String,
        privacy_guarantees_sha256: String,
    }
    let value: serde_json::Value =
        serde_json::from_slice(manifest).context("the manifest is not JSON")?;
    if value.get("previous_release").is_none() {
        bail!("the manifest records no `previous_release` (null for the first release)");
    }
    let fields: Fields = serde_json::from_value(value).context("the manifest's release fields")?;
    for (name, hash, len) in [
        ("update_policy_sha256", &fields.update_policy_sha256, 64),
        (
            "privacy_guarantees_sha256",
            &fields.privacy_guarantees_sha256,
            64,
        ),
    ]
    .into_iter()
    .chain(
        fields
            .previous_release
            .as_ref()
            .map(|p| ("previous_release.git_commit", &p.git_commit, 40)),
    ) {
        if !is_lower_hex(hash, len) {
            bail!("`{name}` must be {len} lowercase hex characters, got `{hash}`");
        }
    }
    Ok(ManifestRelease {
        previous_release: fields.previous_release,
        update_policy_sha256: fields.update_policy_sha256,
        privacy_guarantees_sha256: fields.privacy_guarantees_sha256,
    })
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Whether this build (`own_version`, carrying `own_policy`) is the tool
/// that attests the release `tag` names. Pure, so every refusal is tested.
fn check_lineage(
    own_version: &str,
    own_policy: &str,
    tag: &str,
    version: &semver::Version,
    fields: &ManifestRelease,
) -> Result<()> {
    match &fields.previous_release {
        None => {
            // The first release is checked by nobody before it, so it is
            // attested by its own build: same version, same policy.
            let core = semver::Version::new(version.major, version.minor, version.patch);
            if core.to_string() != own_version {
                bail!(
                    "{tag} names no previous release, so it is the first of its chain and is \
                     attested by the release tool built from {tag} itself. This release tool \
                     was built at {own_version}."
                );
            }
            if fields.update_policy_sha256 != own_policy {
                bail!(
                    "{tag} is attested by the release tool built from its own source, but its \
                     manifest records update policy {} and this build carries {own_policy}. \
                     Build the release tool from {tag}.",
                    fields.update_policy_sha256
                );
            }
        }
        Some(previous) => {
            if previous.version != own_version {
                bail!(
                    "{tag} follows v{}, so it is attested by the release tool built from v{}: \
                     the one carrying what that release's clients check. This release tool was \
                     built at {own_version}.",
                    previous.version,
                    previous.version
                );
            }
            let previous_version = semver::Version::parse(&previous.version)
                .with_context(|| format!("previous release version `{}`", previous.version))?;
            if !previous_version.pre.is_empty() || previous_version >= *version {
                bail!(
                    "{tag} names v{} as its previous release; a previous release is a final \
                     release older than the one following it",
                    previous.version
                );
            }
        }
    }
    Ok(())
}

/// The release this tool was built from, as published: the tag names the
/// commit the manifest says, its manifest records the policy compiled into
/// this tool, and it was published (its `release.json` is on the release).
///
/// These catch a release tool built from the wrong source, and a release
/// attested before the one it follows. They do not need to resist GitHub:
/// a client checks every hop itself, so a mistake here yields a release
/// clients refuse, never one they wrongly accept.
fn check_predecessor(repo: &str, previous: &eidola_attestation::PreviousRelease) -> Result<()> {
    let previous_tag = format!("v{}", previous.version);
    let commit = crate::github::tag_commit(repo, &previous_tag)?;
    if !commit.eq_ignore_ascii_case(&previous.git_commit) {
        bail!(
            "the manifest names {previous_tag} at {}, but {previous_tag} on {repo} is {commit}",
            previous.git_commit
        );
    }
    let manifest = crate::github::fetch_asset(repo, &previous_tag, "artifact-manifest.json")?;
    let policy = read_fields(&manifest)
        .with_context(|| format!("reading {previous_tag}'s artifact-manifest.json"))?
        .update_policy_sha256;
    if policy != trust_root::UPDATE_POLICY_SHA256 {
        bail!(
            "{previous_tag}'s manifest records update policy {policy}, but this build carries {}. \
             Build the release tool from {previous_tag}.",
            trust_root::UPDATE_POLICY_SHA256
        );
    }
    let index =
        crate::github::fetch_asset(repo, &previous_tag, "release.json").with_context(|| {
            format!("{previous_tag} has no release.json: publish it before the release after it")
        })?;
    let index: serde_json::Value =
        serde_json::from_slice(&index).with_context(|| format!("{previous_tag}'s release.json"))?;
    if index["version"].as_str() != Some(previous.version.as_str())
        || !index["git_commit"]
            .as_str()
            .is_some_and(|c| c.eq_ignore_ascii_case(&previous.git_commit))
    {
        bail!("{previous_tag}'s release.json does not name {previous_tag} at its commit");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const POLICY: &str = "1111111111111111111111111111111111111111111111111111111111111111";

    fn fields(previous: Option<&str>, policy: &str) -> ManifestRelease {
        ManifestRelease {
            previous_release: previous.map(|v| eidola_attestation::PreviousRelease {
                version: v.into(),
                git_commit: "a".repeat(40),
            }),
            update_policy_sha256: policy.into(),
            privacy_guarantees_sha256: "b".repeat(64),
        }
    }

    fn check(own: &str, tag: &str, f: &ManifestRelease) -> Result<()> {
        check_lineage(own, POLICY, tag, &tag_version(tag).unwrap(), f)
    }

    #[test]
    fn a_release_is_attested_by_the_tool_of_the_release_it_follows() {
        check("0.1.0", "v0.1.1", &fields(Some("0.1.0"), &"c".repeat(64))).unwrap();
        check("0.1.0", "v0.1.1-rc.1", &fields(Some("0.1.0"), POLICY)).unwrap();
        let err = check("0.1.1", "v0.1.1", &fields(Some("0.1.0"), POLICY)).unwrap_err();
        assert!(err.to_string().contains("built from v0.1.0"), "{err}");
    }

    #[test]
    fn the_first_release_is_attested_by_its_own_tool() {
        check("0.1.0", "v0.1.0", &fields(None, POLICY)).unwrap();
        check("0.1.0", "v0.1.0-rc.1", &fields(None, POLICY)).unwrap();
        assert!(check("0.0.8", "v0.1.0", &fields(None, POLICY)).is_err());
        // Same version, other source: a build whose policy is not the
        // release's own is not its tool.
        let err = check("0.1.0", "v0.1.0", &fields(None, &"c".repeat(64))).unwrap_err();
        assert!(
            err.to_string()
                .contains("Build the release tool from v0.1.0"),
            "{err}"
        );
    }

    #[test]
    fn a_previous_release_is_an_older_final_release() {
        assert!(check("0.1.1", "v0.1.1", &fields(Some("0.1.1"), POLICY)).is_err());
        assert!(check("0.2.0", "v0.1.1", &fields(Some("0.2.0"), POLICY)).is_err());
        assert!(check("0.1.1-rc.1", "v0.1.1", &fields(Some("0.1.1-rc.1"), POLICY)).is_err());
    }

    #[test]
    fn release_fields_are_held_to_their_shape() {
        let good = json!({
            "artifacts": {}, "schema_version": 3,
            "previous_release": {"version": "0.1.0", "git_commit": "a".repeat(40)},
            "update_policy_sha256": "c".repeat(64),
            "privacy_guarantees_sha256": "d".repeat(64),
        });
        let read = |v: &serde_json::Value| read_fields(&serde_json::to_vec(v).unwrap());
        assert_eq!(
            read(&good).unwrap().previous_release.unwrap().version,
            "0.1.0"
        );

        let mut first = good.clone();
        first["previous_release"] = serde_json::Value::Null;
        assert!(read(&first).unwrap().previous_release.is_none());

        for (path, value) in [
            ("previous_release", None),
            ("update_policy_sha256", None),
            ("privacy_guarantees_sha256", Some(json!("D".repeat(64)))),
            ("update_policy_sha256", Some(json!("c".repeat(63)))),
        ] {
            let mut bad = good.clone();
            match value {
                Some(v) => bad[path] = v,
                None => {
                    bad.as_object_mut().unwrap().remove(path);
                }
            }
            assert!(read(&bad).is_err(), "accepted {path} = {:?}", bad.get(path));
        }
        let mut bad = good.clone();
        bad["previous_release"]["git_commit"] = json!("A".repeat(40));
        assert!(read(&bad).is_err());
        let mut bad = good;
        bad["previous_release"]["extra"] = json!(1);
        assert!(read(&bad).is_err());
    }
}
