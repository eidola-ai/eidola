//! What `release-tool` reads from and writes to GitHub, through the `gh`
//! CLI: the commit a tag names, a release's published assets, and uploads.

use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// The commit `tag` names on GitHub, with annotated tag objects peeled.
pub fn tag_commit(repo: &str, tag: &str) -> Result<String> {
    let (obj_type, sha) = ref_object(repo, &format!("repos/{repo}/git/ref/tags/{tag}"))?;
    if obj_type == "commit" {
        return Ok(sha);
    }
    if obj_type == "tag" {
        let (inner_type, inner_sha) = ref_object(repo, &format!("repos/{repo}/git/tags/{sha}"))?;
        if inner_type != "commit" {
            bail!("tag `{tag}` on {repo} dereferences to a `{inner_type}` object, not a commit");
        }
        return Ok(inner_sha);
    }
    bail!("tag `{tag}` on {repo} points at a `{obj_type}` object, not a commit or tag");
}

fn ref_object(repo: &str, endpoint: &str) -> Result<(String, String)> {
    let out = Command::new("gh")
        .args([
            "api",
            endpoint,
            "--jq",
            ".object.type + \" \" + .object.sha",
        ])
        .output()
        .context("running `gh api` for a tag")?;
    if !out.status.success() {
        bail!(
            "`gh api {endpoint}` failed (does the tag exist on {repo}?): {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let text = String::from_utf8(out.stdout)?;
    let mut parts = text.trim().split(' ');
    match (parts.next(), parts.next()) {
        (Some(t), Some(s)) if !t.is_empty() && !s.is_empty() => Ok((t.to_string(), s.to_string())),
        _ => bail!("unexpected `gh api {endpoint}` output"),
    }
}

#[derive(Deserialize)]
struct ReleaseAssets {
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
}

/// The bytes of the asset `name` published on the release `tag`.
pub fn fetch_asset(repo: &str, tag: &str, name: &str) -> Result<Vec<u8>> {
    // Confirm the asset exists first, so a missing one reads as that rather
    // than as a `gh release download` error.
    let out = Command::new("gh")
        .args(["release", "view", tag, "--repo", repo, "--json", "assets"])
        .output()
        .context("running `gh release view`")?;
    if !out.status.success() {
        bail!(
            "`gh release view {tag}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let assets: ReleaseAssets =
        serde_json::from_slice(&out.stdout).context("parsing gh release view JSON")?;
    if !assets.assets.iter().any(|a| a.name == name) {
        bail!("release `{tag}` has no asset `{name}`");
    }

    let dir = tempfile::tempdir().context("creating tempdir")?;
    let dest = dir.path().join(name);
    download_asset(repo, tag, name, &dest)?;
    std::fs::read(&dest).with_context(|| format!("reading the downloaded {name}"))
}

/// Read the same reviewed plain text for signing and publication.
pub fn release_notes(repo: &str, tag: &str, bootstrap: bool) -> Result<String> {
    let text = String::from_utf8(fetch_asset(repo, tag, "release-notes.txt")?)?;
    eidola_attestation::update_policy::check_text(&text, 8192)?;
    if bootstrap && text.trim() == format!("Eidola {tag}") {
        bail!(
            "the transition after v0.1.1 needs release notes explaining the weaker guarantees and fresh installation"
        );
    }
    Ok(text)
}

/// One asset published on a release.
#[derive(Debug, Clone, Deserialize)]
pub struct GhAsset {
    pub name: String,
    pub url: String,
}

#[derive(Deserialize)]
struct GhReleaseAssetsView {
    assets: Vec<GhAsset>,
}

/// Every asset published on the release `tag`.
pub fn list_assets(repo: &str, tag: &str) -> Result<Vec<GhAsset>> {
    let out = Command::new("gh")
        .args(["release", "view", tag, "--repo", repo, "--json", "assets"])
        .output()
        .context("running `gh release view`")?;
    if !out.status.success() {
        bail!(
            "`gh release view {tag}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let parsed: GhReleaseAssetsView =
        serde_json::from_slice(&out.stdout).context("parsing `gh release view` JSON")?;
    Ok(parsed.assets)
}

/// The download URL of the asset `name`, which must be published.
pub fn asset_url(assets: &[GhAsset], name: &str) -> Result<String> {
    assets
        .iter()
        .find(|a| a.name == name)
        .map(|a| a.url.clone())
        .ok_or_else(|| anyhow::anyhow!("expected asset `{name}` not found on release"))
}

/// Download the asset `name` of release `tag` to `dest`.
pub fn download_asset(repo: &str, tag: &str, name: &str, dest: &std::path::Path) -> Result<()> {
    let status = Command::new("gh")
        .args([
            "release",
            "download",
            tag,
            "--repo",
            repo,
            "--pattern",
            name,
        ])
        .arg("--output")
        .arg(dest)
        .arg("--clobber")
        .status()
        .context("running `gh release download`")?;
    if !status.success() {
        bail!("`gh release download {tag} {name}` failed");
    }
    Ok(())
}

/// Upload `files` to the release `tag`, replacing assets of the same name.
pub fn upload(repo: &str, tag: &str, files: &[&std::path::Path]) -> Result<()> {
    upload_files(repo, tag, files, true)
}

/// Never replace an asset, including one that appeared while signing.
pub fn upload_new(repo: &str, tag: &str, files: &[&std::path::Path]) -> Result<()> {
    upload_files(repo, tag, files, false)
}

fn upload_files(repo: &str, tag: &str, files: &[&std::path::Path], replace: bool) -> Result<()> {
    let mut cmd = Command::new("gh");
    cmd.args(["release", "upload", tag, "--repo", repo]);
    if replace {
        cmd.arg("--clobber");
    }
    for f in files {
        cmd.arg(f);
    }
    let status = cmd.status().context("running `gh release upload`")?;
    if !status.success() {
        bail!("`gh release upload` failed");
    }
    Ok(())
}

/// Whether GitHub marks the release `tag` a pre-release.
pub fn is_prerelease(repo: &str, tag: &str) -> Result<bool> {
    let out = Command::new("gh")
        .args([
            "release",
            "view",
            tag,
            "--repo",
            repo,
            "--json",
            "isPrerelease",
            "--jq",
            ".isPrerelease",
        ])
        .output()
        .context("running `gh release view`")?;
    if !out.status.success() {
        bail!(
            "`gh release view {tag}` failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    match String::from_utf8_lossy(&out.stdout).trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => bail!("unexpected `gh release view --json isPrerelease` output `{other}`"),
    }
}

/// Mark the release `tag` the repository's latest.
pub fn mark_latest(repo: &str, tag: &str) -> Result<()> {
    let status = Command::new("gh")
        .args(["release", "edit", tag, "--repo", repo, "--latest"])
        .status()
        .context("running `gh release edit --latest`")?;
    if !status.success() {
        bail!("`gh release edit --latest` failed");
    }
    Ok(())
}
