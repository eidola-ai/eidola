//! `release-tool verify <tag>`: identify the release and check everything
//! `attest` will rely on, without signing or publishing anything.
//!
//! Sigstore verification goes through `eidola-app-core`'s verifier, the
//! code that ships to users, with the pins this build carries.

use std::path::PathBuf;

use anyhow::Result;

pub struct Args {
    /// The checkout of the release's tag, holding its committed manifest.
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
    println!(
        "This does not show that anyone reproduced the build. Attesting asks for the manifest \
         SHA-256\nyour own build produced, on this machine or another you exclusively control:\n  \
         just release-reproduce {}\n",
        release.tag
    );
    match &release.fields.previous_release {
        Some(previous) => println!(
            "Before signing, make sure your review of the changes supports the claims you make.\n\
             To inspect the changes between releases, run this command.\n  git diff {}..{}",
            previous.git_commit, release.git_commit
        ),
        None => println!(
            "{} has no previous release. Review its source before signing.",
            release.tag
        ),
    }
    Ok(())
}
