//! The GitHub reads `release-tool` makes, through the `gh` CLI: the commit a
//! tag names, and a release's published assets.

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
        .arg(&dest)
        .arg("--clobber")
        .status()
        .context("running `gh release download`")?;
    if !status.success() {
        bail!("`gh release download {tag} {name}` failed");
    }
    std::fs::read(&dest).with_context(|| format!("reading the downloaded {name}"))
}
