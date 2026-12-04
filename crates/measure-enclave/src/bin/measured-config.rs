//! Print the bytes a platform config is measured as, and their digest.
//!
//! The counterpart of the provider's `tinfoil container config <file>`: the
//! measured form goes to standard output and its SHA-256 (the deployment's
//! HOST_DATA, and the config half of its MRCONFIGID) to standard error, as
//! `sha256:<hex>`. A config pinning a release before
//! `eidola_common::platform_config::JSON_CONFIG_MIN_VERSION` is measured as
//! its own bytes, which are printed unchanged.
//!
//! Usage:
//!   cargo run -p measure-enclave --bin measured-config -- deploy/gateway/tinfoil-config.yml

use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use eidola_common::platform_config;
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(about = "Print the measured form of a platform config and its SHA-256")]
struct Cli {
    /// The `tinfoil-config.yml` to translate.
    config: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let bytes =
        std::fs::read(&cli.config).with_context(|| format!("reading {}", cli.config.display()))?;
    let measured = platform_config::measured(&bytes, &cli.config.display().to_string())
        .map_err(anyhow::Error::msg)?;
    std::io::stdout().write_all(&measured.bytes)?;
    eprintln!("sha256:{}", hex::encode(Sha256::digest(&measured.bytes)));
    Ok(())
}
