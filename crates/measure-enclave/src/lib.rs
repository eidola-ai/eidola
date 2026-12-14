//! Measurement computations shared by this crate's binaries.

pub mod engine_enclaves;
mod igvm_parameters;
pub mod platform_endorsements;
pub mod snp_igvm;
pub mod tdx_igvm;

/// (Image file name, SHA-256, launch digest or MRTD) from each release
/// manifest. Keep old known answers when the deployments move to a new pin.
#[cfg(test)]
fn published_images(tee: &str) -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    let prefix = format!("tinfoil-{tee}-");
    include_str!("../tests/fixtures/published-igvms.txt")
        .lines()
        .filter(move |line| line.starts_with(&prefix))
        .map(|line| {
            let (name, hashes) = line.split_once(' ').unwrap();
            let (sha256, measurement) = hashes.split_once(' ').unwrap();
            (name, sha256, measurement)
        })
}
