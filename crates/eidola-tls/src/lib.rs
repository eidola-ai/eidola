//! The rustls crypto providers Eidola's TLS connections are made with.
//!
//! Cipher suites, signatures and randomness are RustCrypto's
//! `rustls-rustcrypto`. The key exchanges are this crate's: the two
//! ECDHE-MLKEM hybrids of RFC 10024, [`SecP384r1MlKem1024`] and
//! [`X25519MlKem768`] (TLS 1.3 only), and plain ECDHE on secp384r1, X25519
//! and secp256r1, all over the same RustCrypto curve and ML-KEM crates and
//! all checking a peer's share as TLS requires.
//!
//! [`provider`] is the process default, for every connection that is not to
//! an attested enclave: third-party services, the updater, the database and
//! Tor's TLS to relays. It offers, in order, `SecP384r1MLKEM1024`,
//! `X25519MLKEM768`, `secp384r1`, `X25519` and `secp256r1`. The first
//! ClientHello carries a `SecP384r1MLKEM1024` share and, from the same P-384
//! key, a `secp384r1` share, so a peer with either needs no
//! HelloRetryRequest. The 256-bit curves come last and are there only for
//! peers that support nothing above them: most Tor relays offer only
//! `X25519MLKEM768`, `X25519` and P-256.
//!
//! Attested connections offer only [`attested_kx_groups`].

mod ecdh;
mod hybrid;

use rustls::crypto::{CryptoProvider, SupportedKxGroup};

pub use hybrid::{SECP384R1_MLKEM1024, SecP384r1MlKem1024, X25519_MLKEM768, X25519MlKem768};

/// The groups an attested connection offers, in order: `SecP384r1MLKEM1024`,
/// then `X25519MLKEM768`. Only hybrids: an attested connection's key exchange
/// is never classical alone.
pub fn attested_kx_groups() -> Vec<&'static dyn SupportedKxGroup> {
    vec![&SecP384r1MlKem1024, &X25519MlKem768]
}

/// The roots WebPKI servers are verified against, compiled in.
#[cfg(feature = "client")]
pub fn webpki_roots() -> rustls::RootCertStore {
    webpki_roots::TLS_SERVER_ROOTS.iter().cloned().collect()
}

/// A client's configuration with this crate's [`provider`], trusting the
/// WebPKI roots.
#[cfg(feature = "client")]
pub fn client_config() -> rustls::ClientConfig {
    client_config_with(webpki_roots())
}

/// [`client_config`] trusting `roots` alone.
#[cfg(feature = "client")]
pub fn client_config_with(roots: rustls::RootCertStore) -> rustls::ClientConfig {
    rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(provider()))
        .with_safe_default_protocol_versions()
        .expect("the provider has a cipher suite for a default protocol version")
        .with_root_certificates(roots)
        .with_no_client_auth()
}

/// The process-default provider: `rustls-rustcrypto` with the hybrid groups
/// preferred.
pub fn provider() -> CryptoProvider {
    let mut kx_groups = attested_kx_groups();
    kx_groups.extend([
        &ecdh::SECP384R1 as &dyn SupportedKxGroup,
        &ecdh::X25519_PLAIN,
        &ecdh::SECP256R1,
    ]);
    CryptoProvider {
        kx_groups,
        ..rustls_rustcrypto::provider()
    }
}
