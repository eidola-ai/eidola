//! The TLS client configurations this crate connects with.
//!
//! An attested connection uses its own provider, independent of the process
//! default: TLS 1.3 only; the key exchanges `SecP384r1MLKEM1024`, then
//! `X25519MLKEM768`, then plain `secp384r1` (never a 256-bit curve alone);
//! and the server's CertificateVerify accepted only as
//! `ecdsa_secp384r1_sha384`. An enclave that cannot complete such a handshake
//! is refused; nothing falls back to a weaker group, version or signature. The certificate chain is still
//! verified with every WebPKI algorithm the provider has, because public CAs
//! sign enclave leaves with RSA.
//!
//! Plain TLS ([`crate::pipe::TlsPipe`]) uses the process-default provider.

use std::sync::{Arc, OnceLock};

use rustls::SignatureScheme;
use rustls::crypto::{CryptoProvider, WebPkiSupportedAlgorithms};
use rustls::pki_types::{SignatureVerificationAlgorithm, alg_id};

use crate::Error;

type SchemeMapping = (
    SignatureScheme,
    &'static [&'static dyn SignatureVerificationAlgorithm],
);

/// The rustls provider every attested connection is made with.
pub(crate) fn attested_provider() -> CryptoProvider {
    let base = eidola_tls::provider();
    CryptoProvider {
        cipher_suites: base
            .cipher_suites
            .into_iter()
            .filter(|suite| suite.version() == &rustls::version::TLS13)
            .collect(),
        kx_groups: eidola_tls::attested_kx_groups(),
        signature_verification_algorithms: WebPkiSupportedAlgorithms {
            all: base.signature_verification_algorithms.all,
            mapping: p384_handshake_signatures(),
        },
        ..base
    }
}

/// Handshake signatures restricted to ECDSA P-384 with SHA-384: the scheme
/// advertised in `signature_algorithms`, mapped only to the verifier for a
/// P-384 key. Empty (so every handshake fails) if the provider has none.
fn p384_handshake_signatures() -> &'static [SchemeMapping] {
    static MAPPING: OnceLock<Vec<SchemeMapping>> = OnceLock::new();
    MAPPING.get_or_init(|| {
        let all = eidola_tls::provider().signature_verification_algorithms.all;
        all.iter()
            .position(|alg| {
                alg.public_key_alg_id() == alg_id::ECDSA_P384
                    && alg.signature_alg_id() == alg_id::ECDSA_SHA384
            })
            .map(|i| vec![(SignatureScheme::ECDSA_NISTP384_SHA384, &all[i..=i])])
            .unwrap_or_default()
    })
}

/// The TLS client configuration every attested connection is made with: the
/// caller's roots verbatim, [`attested_provider`], and ALPN pinned to
/// HTTP/1.1, so the connection the check attests is the one the application
/// request then uses.
///
/// The root store comes from the caller — no bundled or OS source is
/// consulted here. The gateway (running inside an enclave with no system
/// trust store) supplies `webpki-roots`; the CLI / macOS app supply
/// `rustls-native-certs` so developers can install local dev CAs in their
/// keychain. The AMD attestation ARK is deliberately never a TLS root.
pub(crate) fn attested_config(
    tls_roots: rustls::RootCertStore,
) -> Result<rustls::ClientConfig, Error> {
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(attested_provider()))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| Error::Tls(format!("attested TLS configuration: {e}")))?
        .with_root_certificates(tls_roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(config)
}

/// Plain TLS to the caller's roots with the process-default provider, ALPN
/// pinned to HTTP/1.1.
pub(crate) fn plain_config(tls_roots: rustls::RootCertStore) -> rustls::ClientConfig {
    let mut config = rustls::ClientConfig::builder()
        .with_root_certificates(tls_roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    config
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attested_provider_offers_the_hybrids_then_secp384r1() {
        let groups: Vec<u16> = attested_provider()
            .kx_groups
            .iter()
            .map(|g| u16::from(g.name()))
            .collect();
        assert_eq!(
            groups,
            [
                eidola_tls::SECP384R1_MLKEM1024,
                eidola_tls::X25519_MLKEM768,
                u16::from(rustls::NamedGroup::secp384r1)
            ]
        );
    }

    #[test]
    fn attested_provider_is_tls13_only() {
        let provider = attested_provider();
        assert!(!provider.cipher_suites.is_empty());
        assert!(
            provider
                .cipher_suites
                .iter()
                .all(|s| s.version() == &rustls::version::TLS13)
        );
    }

    #[test]
    fn handshake_signatures_are_p384_sha384_only() {
        let algorithms = attested_provider().signature_verification_algorithms;
        assert_eq!(
            algorithms.supported_schemes(),
            [SignatureScheme::ECDSA_NISTP384_SHA384]
        );
        let verifiers = algorithms.mapping[0].1;
        assert_eq!(verifiers.len(), 1);
        assert_eq!(verifiers[0].public_key_alg_id(), alg_id::ECDSA_P384);
        assert_eq!(verifiers[0].signature_alg_id(), alg_id::ECDSA_SHA384);
    }

    #[test]
    fn chain_verification_keeps_rsa() {
        let all = attested_provider().signature_verification_algorithms.all;
        assert!(
            all.iter()
                .any(|a| a.public_key_alg_id() == alg_id::RSA_ENCRYPTION)
        );
        assert!(all.len() > 1);
    }
}
