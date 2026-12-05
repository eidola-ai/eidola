//! The process-default rustls provider Arti's TLS to relays runs on.
//!
//! Arti's rustls runtime reads `CryptoProvider::get_default()` and panics if
//! there is none, so the provider must be installed before a `TorClient` is
//! built. Eidola's provider is `eidola_tls::provider()`, as for every other
//! unattested TLS connection it makes, so Tor's link TLS offers its hybrid
//! post-quantum groups first.

use rustls::crypto::CryptoProvider;

use crate::TorError;

/// Install `eidola_tls::provider()` as the process-default provider, or check
/// that the one already installed is the same.
///
/// Providers have no identity, so "the same" means offering the same cipher
/// suites, key-exchange groups and signature schemes, in the same order: a
/// provider that differs in any of them is a different backend, and Tor's TLS
/// is refused rather than run on it.
pub(crate) fn ensure() -> Result<(), TorError> {
    let ours = eidola_tls::provider();
    if CryptoProvider::get_default().is_none() {
        // Losing a race with another installer is fine: what matters is what
        // ends up installed, checked below.
        let _ = ours.clone().install_default();
    }
    match CryptoProvider::get_default() {
        Some(installed) if same_provider(installed, &ours) => Ok(()),
        _ => Err(TorError::IncompatibleCryptoProvider),
    }
}

/// Whether `a` and `b` offer the same algorithms.
fn same_provider(a: &CryptoProvider, b: &CryptoProvider) -> bool {
    let suites = |p: &CryptoProvider| {
        p.cipher_suites
            .iter()
            .map(|s| s.suite())
            .collect::<Vec<_>>()
    };
    let groups = |p: &CryptoProvider| p.kx_groups.iter().map(|g| g.name()).collect::<Vec<_>>();
    let schemes = |p: &CryptoProvider| p.signature_verification_algorithms.supported_schemes();
    suites(a) == suites(b) && groups(a) == groups(b) && schemes(a) == schemes(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ours_is_the_same_as_itself() {
        assert!(same_provider(
            &eidola_tls::provider(),
            &eidola_tls::provider()
        ));
    }

    #[test]
    fn stock_rustcrypto_is_different() {
        assert!(!same_provider(
            &rustls_rustcrypto_groups_only(),
            &eidola_tls::provider()
        ));
    }

    /// Our provider with the stock RustCrypto groups (no hybrids).
    fn rustls_rustcrypto_groups_only() -> CryptoProvider {
        let mut provider = eidola_tls::provider();
        provider.kx_groups.retain(|g| u16::from(g.name()) < 0x0100);
        provider
    }

    #[test]
    fn a_provider_offering_less_is_different() {
        let ours = eidola_tls::provider();
        let mut fewer = eidola_tls::provider();
        fewer.cipher_suites.truncate(1);
        assert!(!same_provider(&fewer, &ours));
        let mut fewer = eidola_tls::provider();
        fewer.kx_groups.truncate(1);
        assert!(!same_provider(&fewer, &ours));
    }

    #[test]
    fn ensure_installs_and_then_accepts() {
        ensure().unwrap();
        assert!(CryptoProvider::get_default().is_some());
        ensure().unwrap();
    }
}
