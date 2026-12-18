//! Which release this build attests, and why this build is the one to
//! attest it.
//!
//! The clients installed from the previous release check the next one,
//! so its tool normally supplies their templates, keys and CI pins.
//! The first release uses its own tool. So does the single incompatible
//! transition after v0.1.1, which requires a fresh installation. For that
//! transition the predecessor and its policy remain signed history.
//!
//! The tool learns about the release from its CI-signed manifest and
//! from GitHub. Neither can elect to bootstrap an arbitrary transition.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use eidola_app_core::trust_root;

/// The version this tool was built at: the release whose clients it speaks
/// for.
pub const OWN_VERSION: &str = env!("CARGO_PKG_VERSION");

// The existing v0.1.1 clients cannot accept the changed claims. Pin the
// entire predecessor so this exception cannot move with a tag or an asset.
const BOOTSTRAP_VERSION: &str = "0.1.1";
const BOOTSTRAP_COMMIT: &str = "e46bd4e59988d5891222513bff465f05159a19b8";
const BOOTSTRAP_MANIFEST: &str = "b43fdbbd48d5a4f2ff735fa2da3556f850d6c83059ccea8fa47fa6d7e0ff9a97";
const BOOTSTRAP_POLICY: &str = "7f4281584fea491f769b1b8d4c3affc8f42e4364dc28a625fd8e25029ff2a2a8";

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

impl ManifestRelease {
    /// The special transition with a signed predecessor, distinct from the
    /// first release of a chain (which has no predecessor).
    pub fn is_bootstrap(&self) -> bool {
        self.previous_release
            .as_ref()
            .is_some_and(|p| p.version == BOOTSTRAP_VERSION && p.git_commit == BOOTSTRAP_COMMIT)
    }

    /// The policy the predecessor embeds. Only on the v0.1.1 break does
    /// this tool speak for the new release while signing the old policy.
    pub fn required_policy_sha256(&self) -> &'static str {
        if self.is_bootstrap() {
            BOOTSTRAP_POLICY
        } else {
            trust_root::UPDATE_POLICY_SHA256
        }
    }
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

    check_predecessor(repo, &fields)?;

    let manifest_sha256 = crate::sha256_hex(&manifest_bytes);
    println!("\n== Release commits ==");
    println!("  this:     {tag}  →  {git_commit}");
    match &fields.previous_release {
        Some(p) => println!("  previous: v{}  →  {}", p.version, p.git_commit),
        None => println!("  previous: none ({tag} is the first release of its chain)"),
    }
    println!("  manifest: sha256 {manifest_sha256}");
    let policy = &fields.update_policy_sha256;
    let required = fields.required_policy_sha256();
    if fields.is_bootstrap() {
        println!("  required policy:  {required}");
        println!("  installed policy: {policy}");
        println!("  Fresh installation required. v0.1.1 cannot accept the new claims.");
    } else if policy == required {
        println!("  update policy (unchanged): {policy}");
    } else {
        println!("  required policy:  {required}");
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
    if let Some(previous) = &fields.previous_release {
        let previous_version = semver::Version::parse(&previous.version)
            .with_context(|| format!("previous release version `{}`", previous.version))?;
        if !previous_version.pre.is_empty()
            || !previous_version.build.is_empty()
            || previous_version >= *version
        {
            bail!(
                "{tag} names v{} as its previous release. A previous release must be an \
                 older final release.",
                previous.version
            );
        }
        if previous.version == BOOTSTRAP_VERSION && !fields.is_bootstrap() {
            bail!("the predecessor v{BOOTSTRAP_VERSION} must name {BOOTSTRAP_COMMIT}");
        }
        if !fields.is_bootstrap() {
            if previous.version != own_version {
                bail!(
                    "{tag} follows v{}, so it is attested by the release tool built from v{}: \
                     the one carrying what that release's clients check. This release tool was \
                     built at {own_version}.",
                    previous.version,
                    previous.version
                );
            }
            return Ok(());
        }
    }

    // First release or the pinned break. RC tags build the final version.
    let core = semver::Version::new(version.major, version.minor, version.patch);
    if core.to_string() != own_version {
        bail!(
            "{tag} must be attested by the release tool built from {tag} itself. \
             This release tool was built at {own_version}."
        );
    }
    if fields.update_policy_sha256 != own_policy {
        bail!(
            "{tag} records update policy {} and this build carries {own_policy}. \
             Build the release tool from {tag}.",
            fields.update_policy_sha256
        );
    }
    Ok(())
}

/// Require a published predecessor at its recorded commit and policy,
/// including on the fresh-install transition.
fn check_predecessor(repo: &str, fields: &ManifestRelease) -> Result<()> {
    let Some(previous) = &fields.previous_release else {
        return Ok(());
    };
    let previous_tag = format!("v{}", previous.version);
    let commit = crate::github::tag_commit(repo, &previous_tag)?;
    if !commit.eq_ignore_ascii_case(&previous.git_commit) {
        bail!(
            "the manifest names {previous_tag} at {}, but {previous_tag} on {repo} is {commit}",
            previous.git_commit
        );
    }
    let manifest = crate::github::fetch_asset(repo, &previous_tag, "artifact-manifest.json")?;
    check_predecessor_manifest(fields, &previous_tag, &manifest)?;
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

fn check_predecessor_manifest(
    fields: &ManifestRelease,
    previous_tag: &str,
    manifest: &[u8],
) -> Result<()> {
    if fields.is_bootstrap() && crate::sha256_hex(manifest) != BOOTSTRAP_MANIFEST {
        bail!("{previous_tag}'s manifest does not match its pinned SHA-256 {BOOTSTRAP_MANIFEST}");
    }
    let policy = read_fields(manifest)
        .with_context(|| format!("reading {previous_tag}'s artifact-manifest.json"))?
        .update_policy_sha256;
    let required = fields.required_policy_sha256();
    if policy != required {
        bail!("{previous_tag}'s manifest records update policy {policy}, expected {required}.");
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

    fn bootstrap() -> ManifestRelease {
        let mut f = fields(Some("0.1.1"), POLICY);
        f.previous_release.as_mut().unwrap().git_commit = BOOTSTRAP_COMMIT.into();
        f
    }

    #[test]
    fn the_pinned_break_requires_the_candidate_tool_but_signs_the_old_policy() {
        let f = bootstrap();
        assert!(f.is_bootstrap());
        assert_eq!(f.required_policy_sha256(), BOOTSTRAP_POLICY);
        assert_ne!(f.update_policy_sha256, f.required_policy_sha256());
        for tag in ["v0.1.2-rc.1", "v0.1.2"] {
            check("0.1.2", tag, &f).unwrap();
            assert!(check("0.1.1", tag, &f).is_err());
            assert!(check("0.1.3", tag, &f).is_err());
            assert!(
                check_lineage(
                    "0.1.2",
                    BOOTSTRAP_POLICY,
                    tag,
                    &tag_version(tag).unwrap(),
                    &f
                )
                .is_err()
            );
        }
        assert!(check("0.1.1", "v0.1.1", &f).is_err());
        assert!(check("0.1.1", "v0.1.1-rc.1", &f).is_err());
    }

    #[test]
    fn the_exception_cannot_move_with_a_tag_or_a_manifest() {
        let wrong_commit = fields(Some("0.1.1"), POLICY);
        assert!(!wrong_commit.is_bootstrap());
        for tool in ["0.1.1", "0.1.2"] {
            assert!(check(tool, "v0.1.2", &wrong_commit).is_err());
        }
        let mut other = bootstrap();
        other.previous_release.as_mut().unwrap().version = "0.1.2".into();
        assert!(!other.is_bootstrap());
        assert_eq!(
            other.required_policy_sha256(),
            trust_root::UPDATE_POLICY_SHA256
        );
        assert!(check("0.1.3", "v0.1.3", &other).is_err());
        check("0.1.2", "v0.1.3", &other).unwrap();
        assert!(!fields(None, POLICY).is_bootstrap());

        let replacement = serde_json::to_vec(&json!({
            "previous_release": null,
            "update_policy_sha256": BOOTSTRAP_POLICY,
            "privacy_guarantees_sha256": "a".repeat(64),
        }))
        .unwrap();
        let err = check_predecessor_manifest(&bootstrap(), "v0.1.1", &replacement).unwrap_err();
        assert!(err.to_string().contains(BOOTSTRAP_MANIFEST), "{err}");
    }

    #[test]
    fn an_ordinary_predecessor_must_still_carry_this_tools_policy() {
        let f = fields(Some("0.1.2"), POLICY);
        let manifest = |policy: &str| {
            serde_json::to_vec(&json!({
                "previous_release": null,
                "update_policy_sha256": policy,
                "privacy_guarantees_sha256": "a".repeat(64),
            }))
            .unwrap()
        };
        check_predecessor_manifest(&f, "v0.1.2", &manifest(trust_root::UPDATE_POLICY_SHA256))
            .unwrap();
        assert!(check_predecessor_manifest(&f, "v0.1.2", &manifest(POLICY)).is_err());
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
