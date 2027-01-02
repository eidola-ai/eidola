//! Release officer tooling. A release is attested and published by the
//! release tool built from the release it follows (`release.rs`), so the
//! trust constants, templates and policy compiled into this binary are the
//! ones its clients embed. The release subcommands run on a tag CI has
//! already built and signed:
//!
//! 1. `release-tool verify <tag>` identifies the release from its CI-signed
//!    `artifact-manifest.json`, checks CI's signature against this build's
//!    pin, requires it to equal the manifest committed at the tag byte
//!    for byte, and checks this build is the one to attest it.
//!
//! 2. `release-tool attest <tag>` asks for the SHA-256 of the manifest the
//!    attestant's own build produced, does the same checks, refuses a hash
//!    other than the published manifest's, then walks every claim in the
//!    templates this build carries. Each claim requires typing `yes`.
//!    On full affirmation it signs the attestation with both attestant
//!    keys: the ECDSA P-384 key through `cosign sign-blob --key <ref>` (a
//!    local PEM, a PKCS#11 URI for a YubiKey/SmartCard, or a KMS URI),
//!    which posts a `hashedrekord` entry to Rekor, and the ML-DSA-87 key
//!    file in process. It signs the release transition the same way and
//!    uploads the attestation and every signature to the GitHub release.
//!
//! 3. `release-tool publish <tag>` collects every attestant's signatures
//!    from the release and verifies them with the updater's own verifier
//!    and threshold, checks the signed macOS app reconstructs from the
//!    measured unsigned build and carries the pinned signature, then
//!    uploads `release.json` and marks the release latest. It reproduces
//!    nothing, so it runs unattended in CI; `--rehearse` runs every check
//!    but the threshold and publishes nothing.
//!
//! The tool reads no git history: which release it attests, and from
//! which, is recorded in the signed manifest. `just release-verify`,
//! `just release-attest` and `just release-publish` build it from the
//! right tag.
//!
//! `apple detach|apply|inspect|check-signed` are local, cross-platform
//! operations over the detached Apple-signature contract. They invoke no
//! Apple tools.
//!
//! The release workflow shells out to `gh` and `cosign`, which must be on PATH. For
//! local PEM cosign keys the engineer also needs `COSIGN_PASSWORD` in
//! the environment; for PKCS#11 / KMS keys, the device or KMS handles
//! its own auth (PIN, IAM, ...).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

mod apple_verify;
mod attest;
mod github;
mod manifest;
mod ml_dsa_key;
mod pkcs11;
mod provenance;
mod publish;
mod release;
mod trust;
mod verify;

#[derive(Parser)]
#[command(
    name = "release-tool",
    about = "Eidola release officer's verify, attest and publish workflow",
    version
)]
struct Cli {
    /// The GitHub repo releases are published to (default: the one this
    /// build's clients discover releases in).
    #[arg(long, global = true, env = "EIDOLA_RELEASE_REPO")]
    repo: Option<String>,

    /// The checkout of the release's tag, holding its committed
    /// `artifact-manifest.json` (default: the current directory). Read by
    /// `verify` and `attest`.
    #[arg(long, global = true)]
    release_checkout: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Identify the release and check everything `attest` relies on.
    Verify {
        /// The release tag, e.g. `v0.5.0`.
        tag: String,
    },

    /// Interactively render and affirm each claim, sign the attestation
    /// and the release transition with both attestant keys (posting to
    /// Rekor), and upload the signatures to the release.
    Attest {
        /// The release tag, e.g. `v0.5.0`.
        tag: String,

        /// Cosign key reference. One of: a local PEM path
        /// (`/path/to/cosign.key` — passphrase from `COSIGN_PASSWORD`),
        /// a PKCS#11 URI (for a YubiKey, get a PIN-free one from
        /// `release-tool pkcs11 list` and supply the PIN via
        /// `COSIGN_PKCS11_PIN`), or any KMS URI cosign supports
        /// (`awskms:...`, `gcpkms:...`, `azurekms:...`,
        /// `hashivault:...`). Passed through to `cosign sign-blob --key`
        /// verbatim. Read from `EIDOLA_ATTESTANT_COSIGN_KEY` if set.
        ///
        /// The underlying key must be ECDSA-P384: cosign then signs
        /// SHA-384 of the statement, and every other algorithm is refused
        /// up front because the updater verifies no other. release-tool
        /// fetches the pubkey with `cosign public-key --key <ref>` and
        /// checks it is the P-384 half of a pinned attestant before signing.
        #[arg(
            long,
            env = "EIDOLA_ATTESTANT_COSIGN_KEY",
            required_unless_present = "resume"
        )]
        cosign_key: Option<String>,

        /// The attestant's ML-DSA-87 key file (`release-tool ml-dsa
        /// keygen`), the other half of the same pinned attestant. Its
        /// passphrase is asked for before any claim is shown.
        #[arg(
            long,
            env = "EIDOLA_ATTESTANT_ML_DSA_KEY",
            required_unless_present = "resume"
        )]
        ml_dsa_key: Option<PathBuf>,

        /// Short attestant identifier — used as the filename suffix
        /// (`attestation-<id>.json`) and recorded in `release.json`. The
        /// attestant's keys are what the client actually matches against
        /// its pinned `trusted_attestants`.
        #[arg(long, env = "EIDOLA_ATTESTANT_ID")]
        attestant_id: String,

        /// Attestant's full legal name, substituted verbatim into the
        /// "under penalty of perjury" preamble.
        #[arg(long, env = "EIDOLA_ATTESTANT_NAME")]
        attestant_name: String,

        /// Jurisdiction whose perjury laws apply (e.g.
        /// `the State of California, United States`).
        #[arg(long, env = "EIDOLA_ATTESTANT_JURISDICTION")]
        jurisdiction: String,

        /// Verify and reuse this attestant's uploaded attestation. Only
        /// sign the release transition if both of its signatures are
        /// missing. With --dry-run, do the public checks without opening
        /// either key.
        #[arg(long)]
        resume: bool,

        /// Upload only the signed claims. For several attestants, collect
        /// everyone's statements first, then use --resume to sign the same inventory.
        #[arg(long, conflicts_with_all = ["resume", "dry_run"])]
        claims_only: bool,

        /// Do everything but affirm, sign and upload: verify the manifest,
        /// compute the transition, render every claim (without asking for
        /// affirmation) and write the attestation and release statement it
        /// would sign under `target/attest-dry-run/<tag>/`. The only way to
        /// attest a pre-release tag, which is never published.
        #[arg(long)]
        dry_run: bool,
    },

    /// Verify every attestation and release signature on the release as
    /// clients will, check the signed macOS app, then upload `release.json`
    /// and mark the release latest. Needs `gh` authenticated with
    /// permission to edit the release (`GH_TOKEN`).
    Publish {
        /// The release tag, e.g. `v0.5.0`.
        tag: String,

        /// Run every check except the attestation threshold, upload
        /// nothing, and write the draft `release.json` and a summary to
        /// `--out`. The only way to run against a pre-release tag.
        #[arg(long, requires = "out")]
        rehearse: bool,

        /// Where `--rehearse` writes its draft.
        #[arg(long, requires = "rehearse")]
        out: Option<PathBuf>,
    },

    /// Detach, apply, or inspect a macOS app's code signatures.
    #[command(subcommand)]
    Apple(AppleCommand),

    /// PKCS#11 helpers for hardware attestant keys (YubiKey / SmartCard /
    /// HSM).
    #[command(subcommand)]
    Pkcs11(Pkcs11Command),

    /// Generate and inspect the attestant's passphrase-sealed ML-DSA-87 key
    /// file.
    #[command(subcommand)]
    MlDsa(MlDsaCommand),

    /// Informational hardware-provenance evidence for attestant keys
    /// (NOT consulted by trust evaluation — see
    /// releases/trust/attestant-provenance/README.md).
    #[command(subcommand)]
    Provenance(ProvenanceCommand),
}

#[derive(Subcommand)]
enum AppleCommand {
    /// Lift signatures and sealed resources from a signed app.
    Detach {
        /// Signed source app.
        signed_bundle: PathBuf,
        /// Reproducible unsigned app whose hashes the placement record pins.
        unsigned_bundle: PathBuf,
        /// Directory that will hold the placement record and detached tree.
        output_dir: PathBuf,
    },
    /// Reconstruct a signed app in place from detached material.
    Apply {
        /// Writable copy of the reproducible unsigned app.
        unsigned_bundle: PathBuf,
        /// Detached root holding `eidola-placement.json` and the app tree.
        detached: PathBuf,
    },
    /// Structurally parse embedded claims; does not authenticate Apple trust.
    Inspect {
        /// Signed app to inspect.
        bundle: PathBuf,
    },
    /// Check macOS signing outputs as the desktop updater will: the
    /// signature material applied to the unsigned zip must reproduce the
    /// signed zip, and the app must carry the pinned signature (identifier,
    /// Team ID, hardened runtime, entitlements, designated requirement).
    /// Exits nonzero on any mismatch. Does not authenticate Apple's
    /// certificate chain.
    CheckSigned {
        /// The reproducible unsigned zip.
        #[arg(long)]
        unsigned_artifact: PathBuf,
        /// The detached signature material.
        #[arg(long)]
        signature_bundle: PathBuf,
        /// The Developer ID-signed zip.
        #[arg(long)]
        shipped_artifact: PathBuf,
        /// An `artifact-manifest.json` whose `eidola-gui-macos-universal-zip`
        /// row the unsigned zip must match.
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ProvenanceCommand {
    /// Verify each committed provenance bundle's attestation certificate
    /// matches the fingerprint its meta.json claims, and report which
    /// fingerprints are currently pinned.
    Check {
        /// Provenance directory (default:
        /// `releases/trust/attestant-provenance`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },

    /// Capture a YubiKey-PIV attestation bundle via `ykman` and fill its
    /// meta.json from the attestation cert. Other key sources fill the same
    /// bundle shape by hand.
    Capture {
        /// Attestant identifier — the bundle subdirectory name.
        #[arg(long, env = "EIDOLA_ATTESTANT_ID")]
        attestant_id: String,

        /// PIV slot holding the signing key.
        #[arg(long, default_value = "9c")]
        slot: String,

        /// Provenance directory (default:
        /// `releases/trust/attestant-provenance`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },

    /// (Re)derive meta.json fields from a bundle's committed attestation
    /// certificate — no device or `ykman` needed. Runs offline over one
    /// bundle (`--attestant-id`) or all of them.
    Enrich {
        /// A single bundle to enrich; omit to enrich every bundle.
        #[arg(long, env = "EIDOLA_ATTESTANT_ID")]
        attestant_id: Option<String>,

        /// Provenance directory (default:
        /// `releases/trust/attestant-provenance`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum MlDsaCommand {
    /// Generate an ML-DSA-87 key, seal it under a passphrase and write it to
    /// a new file. Prints the public key to pin as `ml_dsa_87_spki`.
    Keygen {
        /// Where to write the key file. Must not exist.
        #[arg(long)]
        out: PathBuf,
    },
    /// Print a key file's public key and fingerprint, without its
    /// passphrase.
    PublicKey {
        /// The key file.
        key: PathBuf,
    },
}

#[derive(Subcommand)]
enum Pkcs11Command {
    /// List signing keys on a PKCS#11 token and print PIN-free cosign
    /// `--key` URIs (no `pin-value`, no `slot-id`). Reads only public
    /// objects, so it never prompts for or emits a PIN.
    List {
        /// Path to the PKCS#11 module (`libykcs11.dylib` / `.so`).
        /// Defaults to probing the well-known install locations.
        #[arg(long, env = "EIDOLA_PKCS11_MODULE")]
        module_path: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    // Install the pure-Rust rustls crypto provider, matching the rest of
    // the workspace's TLS choice. Idempotent across re-installs.
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());

    let cli = Cli::parse();

    match cli.command {
        Command::Apple(command) => match command {
            AppleCommand::Detach {
                signed_bundle,
                unsigned_bundle,
                output_dir,
            } => {
                let root = eidola_apple::detach(&signed_bundle, &unsigned_bundle, &output_dir)?;
                println!("{}", root.display());
                Ok(())
            }
            AppleCommand::Apply {
                unsigned_bundle,
                detached,
            } => {
                eidola_apple::apply(&unsigned_bundle, &detached)?;
                println!("{}", unsigned_bundle.display());
                Ok(())
            }
            AppleCommand::Inspect { bundle } => {
                let facts = eidola_apple::inspect(&bundle)?;
                println!("{}", serde_json::to_string_pretty(&facts)?);
                Ok(())
            }
            AppleCommand::CheckSigned {
                unsigned_artifact,
                signature_bundle,
                shipped_artifact,
                manifest,
            } => apple_verify::check_signed(
                &apple_verify::AppleAssets {
                    unsigned_artifact,
                    signature_bundle,
                    shipped_artifact,
                },
                manifest.as_deref(),
            ),
        },
        // PKCS#11 helpers are device-local and need neither a workspace nor
        // a GitHub repo, so resolve those only for the release subcommands.
        Command::Pkcs11(Pkcs11Command::List { module_path }) => {
            pkcs11::run(pkcs11::Args { module_path })
        }
        Command::MlDsa(MlDsaCommand::Keygen { out }) => ml_dsa_key::keygen(&out),
        Command::MlDsa(MlDsaCommand::PublicKey { key }) => ml_dsa_key::print_public_key_of(&key),
        Command::Provenance(cmd) => {
            // Needs the workspace (for trust-constants.json and the default
            // provenance directory) but not a GitHub repo.
            let workspace_root = cli
                .release_checkout
                .map_or_else(std::env::current_dir, Ok)?;
            match cmd {
                ProvenanceCommand::Check { dir } => provenance::check(provenance::CheckArgs {
                    workspace_root,
                    dir,
                }),
                ProvenanceCommand::Capture {
                    attestant_id,
                    slot,
                    dir,
                } => provenance::capture(provenance::CaptureArgs {
                    workspace_root,
                    attestant_id,
                    slot,
                    dir,
                }),
                ProvenanceCommand::Enrich { attestant_id, dir } => {
                    provenance::enrich(provenance::EnrichArgs {
                        workspace_root,
                        attestant_id,
                        dir,
                    })
                }
            }
        }
        Command::Verify { tag } => verify::run(verify::Args {
            release_checkout: cli
                .release_checkout
                .map_or_else(std::env::current_dir, Ok)?,
            repo: resolve_repo(cli.repo.as_deref())?,
            tag,
        }),
        Command::Attest {
            tag,
            cosign_key,
            ml_dsa_key,
            attestant_id,
            attestant_name,
            jurisdiction,
            resume,
            claims_only,
            dry_run,
        } => attest::run(attest::Args {
            release_checkout: cli
                .release_checkout
                .map_or_else(std::env::current_dir, Ok)?,
            repo: resolve_repo(cli.repo.as_deref())?,
            tag,
            cosign_key,
            ml_dsa_key,
            attestant_id,
            attestant_name,
            jurisdiction,
            resume,
            claims_only,
            dry_run,
        }),
        Command::Publish { tag, rehearse, out } => publish::run(publish::Args {
            repo: resolve_repo(cli.repo.as_deref())?,
            tag,
            rehearse_out: out.filter(|_| rehearse),
        }),
    }
}

/// The repo releases go to: `--repo`, or the one this build's clients
/// discover releases in.
fn resolve_repo(override_repo: Option<&str>) -> Result<String> {
    if let Some(r) = override_repo {
        return Ok(r.to_string());
    }
    let url = eidola_app_core::trust_root::UPDATE_RELEASES_URL;
    parse_owner_repo(url.strip_suffix("/releases").unwrap_or(url))
        .with_context(|| format!("parsing the repo from `{url}`"))
}

/// Lowercase hex sha256.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Accept both `git@github.com:owner/repo.git` and
/// `https://github.com/owner/repo.git` (with or without the `.git` suffix)
/// and emit `owner/repo`.
fn parse_owner_repo(url: &str) -> Result<String> {
    let stripped = url.trim().trim_end_matches('/').trim_end_matches(".git");
    let after = stripped
        .strip_prefix("git@github.com:")
        .or_else(|| stripped.strip_prefix("https://github.com/"))
        .or_else(|| stripped.strip_prefix("http://github.com/"))
        .or_else(|| stripped.strip_prefix("ssh://git@github.com/"))
        .ok_or_else(|| anyhow::anyhow!("unrecognized GitHub URL form"))?;
    let parts: Vec<&str> = after.splitn(2, '/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("could not extract owner/repo from `{url}`");
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

/// The text of a JSON document this tool publishes or commits: indented, each
/// object's members by name, whatever order they were put in, and a last
/// newline.
fn json_document(mut document: serde_json::Value) -> Result<String> {
    document.sort_all_objects();
    Ok(serde_json::to_string_pretty(&document)? + "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_documents_members_are_by_name() {
        let document = serde_json::json!({"b": [{"d": 1, "c": 2}], "a": {"f": 1, "e": 2}});
        let text = json_document(document).unwrap();
        let order: String = text.chars().filter(char::is_ascii_alphabetic).collect();
        assert_eq!(order, "aefbcd");
        assert!(text.ends_with("}\n"));
    }

    #[test]
    fn parse_ssh_url() {
        assert_eq!(
            parse_owner_repo("git@github.com:eidola-ai/eidola.git").unwrap(),
            "eidola-ai/eidola"
        );
    }

    #[test]
    fn parse_https_url_without_suffix() {
        assert_eq!(
            parse_owner_repo("https://github.com/eidola-ai/eidola").unwrap(),
            "eidola-ai/eidola"
        );
    }

    #[test]
    fn parse_https_url_with_suffix() {
        assert_eq!(
            parse_owner_repo("https://github.com/eidola-ai/eidola.git").unwrap(),
            "eidola-ai/eidola"
        );
    }

    #[test]
    fn parse_unrecognized_url_errors() {
        assert!(parse_owner_repo("https://gitlab.com/foo/bar").is_err());
    }
}
