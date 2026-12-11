//! `release-tool verify <tag>`: identify the release and check everything
//! `attest` will rely on, without signing or publishing anything.
//!
//! Sigstore verification goes through `eidola-app-core`'s verifier, the
//! code that ships to users, with the pins this build carries.

use std::path::PathBuf;

use anyhow::Result;

pub struct Args {
    /// The checkout of the release's tag holding the regenerated manifest.
    pub release_checkout: PathBuf,
    pub repo: String,
    pub tag: String,
}

pub fn run(args: Args) -> Result<()> {
    let release = crate::release::identify(
        &args.repo,
        &args.tag,
        Some(&args.release_checkout.join("artifact-manifest.json")),
    )?;
    println!();
    match &release.fields.previous_release {
        Some(previous) => println!(
            "Review the source diff these commits bound, then attest:\n  git diff {}..{}",
            previous.git_commit, release.git_commit
        ),
        None => println!(
            "{} has no previous release; review its source, then attest.",
            release.tag
        ),
    }
    Ok(())
}
