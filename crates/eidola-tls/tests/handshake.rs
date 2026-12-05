//! Full rustls handshakes, client and server both in this process, over the
//! groups this crate provides: which group each pairing negotiates, whether
//! it costs a HelloRetryRequest, and that both ends then share keys.
//!
//! The server presents a bare P-384 SPKI as its "certificate", and the client
//! verifies the handshake signature against that key: certificate chains are
//! not what is under test.

use std::sync::Arc;

use p384::pkcs8::{EncodePrivateKey, EncodePublicKey};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, SupportedKxGroup, verify_tls13_signature_with_raw_key};
use rustls::pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer,
    UnixTime,
};
use rustls::sign::CertifiedKey;
use rustls::{
    ClientConfig, ClientConnection, DigitallySignedStruct, HandshakeKind, NamedGroup, ServerConfig,
    ServerConnection, SignatureScheme,
};

/// Accepts the server's bare SPKI and checks the handshake signature with it.
#[derive(Debug)]
struct RawKey(CryptoProvider);

impl ServerCertVerifier for RawKey {
    fn verify_server_cert(
        &self,
        _: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is not under test".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature_with_raw_key(
            message,
            &SubjectPublicKeyInfoDer::from(cert.as_ref()),
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ECDSA_NISTP384_SHA384]
    }

    fn requires_raw_public_keys(&self) -> bool {
        true
    }
}

fn with_groups(groups: Vec<&'static dyn SupportedKxGroup>) -> CryptoProvider {
    CryptoProvider {
        kx_groups: groups,
        ..eidola_tls::provider()
    }
}

fn group(name: NamedGroup) -> &'static dyn SupportedKxGroup {
    eidola_tls::provider()
        .kx_groups
        .into_iter()
        .find(|g| g.name() == name)
        .unwrap()
}

fn server(provider: CryptoProvider) -> ServerConnection {
    let key = <p384::SecretKey as p384::elliptic_curve::Generate>::try_generate_from_rng(
        &mut getrandom::SysRng,
    )
    .unwrap();
    let spki = key.public_key().to_public_key_der().unwrap();
    let pkcs8 = key.to_pkcs8_der().unwrap();
    let signer = provider
        .key_provider
        .load_private_key(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
            pkcs8.as_bytes().to_vec(),
        )))
        .unwrap();
    let certified = CertifiedKey::new(vec![CertificateDer::from(spki.as_bytes().to_vec())], signer);
    let config = ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(
            rustls::server::AlwaysResolvesServerRawPublicKeys::new(Arc::new(certified)),
        ));
    ServerConnection::new(Arc::new(config)).unwrap()
}

fn client(provider: CryptoProvider) -> ClientConnection {
    let verifier = RawKey(provider.clone());
    let config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth();
    ClientConnection::new(Arc::new(config), "server.test".try_into().unwrap()).unwrap()
}

/// Run the handshake to completion, then send a message each way.
fn handshake(
    client: &mut ClientConnection,
    server: &mut ServerConnection,
) -> Result<(), rustls::Error> {
    fn pump(
        from: &mut impl std::ops::DerefMut<Target = rustls::ConnectionCommon<impl Sized>>,
        to: &mut impl std::ops::DerefMut<Target = rustls::ConnectionCommon<impl Sized>>,
    ) -> Result<bool, rustls::Error> {
        let mut buf = Vec::new();
        while from.wants_write() {
            from.write_tls(&mut buf).unwrap();
        }
        if buf.is_empty() {
            return Ok(false);
        }
        let mut slice = &buf[..];
        while !slice.is_empty() {
            to.read_tls(&mut slice).unwrap();
            to.process_new_packets()?;
        }
        Ok(true)
    }
    for _ in 0..10 {
        let a = pump(client, server)?;
        let b = pump(server, client)?;
        if !a && !b && !client.is_handshaking() && !server.is_handshaking() {
            break;
        }
    }
    use std::io::{Read, Write};
    client.writer().write_all(b"ping").unwrap();
    pump(client, server)?;
    let mut got = [0u8; 4];
    server.reader().read_exact(&mut got).unwrap();
    assert_eq!(&got, b"ping");
    server.writer().write_all(b"pong").unwrap();
    pump(server, client)?;
    client.reader().read_exact(&mut got).unwrap();
    assert_eq!(&got, b"pong");
    Ok(())
}

/// The group negotiated between `client` and `server` groups, and whether a
/// HelloRetryRequest was needed.
fn negotiate(
    client_groups: Vec<&'static dyn SupportedKxGroup>,
    server_groups: Vec<&'static dyn SupportedKxGroup>,
) -> (NamedGroup, bool) {
    let mut c = client(with_groups(client_groups));
    let mut s = server(with_groups(server_groups));
    handshake(&mut c, &mut s).unwrap();
    let negotiated = c.negotiated_key_exchange_group().unwrap().name();
    assert_eq!(
        s.negotiated_key_exchange_group().unwrap().name(),
        negotiated
    );
    (
        negotiated,
        c.handshake_kind() == Some(HandshakeKind::FullWithHelloRetryRequest),
    )
}

fn secp384r1_mlkem1024() -> NamedGroup {
    NamedGroup::from(eidola_tls::SECP384R1_MLKEM1024)
}

#[test]
fn attested_offer_against_each_server() {
    let attested = eidola_tls::attested_kx_groups;
    let cases: [(Vec<&'static dyn SupportedKxGroup>, NamedGroup, bool); 4] = [
        (attested(), secp384r1_mlkem1024(), false),
        (
            vec![&eidola_tls::SecP384r1MlKem1024],
            secp384r1_mlkem1024(),
            false,
        ),
        (
            vec![&eidola_tls::X25519MlKem768],
            NamedGroup::X25519MLKEM768,
            true,
        ),
        // The P-384 half of the first share is also offered on its own.
        (
            vec![group(NamedGroup::secp384r1)],
            NamedGroup::secp384r1,
            false,
        ),
    ];
    for (server_groups, want, hrr) in cases {
        let names: Vec<_> = server_groups.iter().map(|g| g.name()).collect();
        assert_eq!(
            negotiate(attested(), server_groups),
            (want, hrr),
            "{names:?}"
        );
    }
}

#[test]
fn attested_offer_refuses_256_bit_curves() {
    for server_group in [NamedGroup::X25519, NamedGroup::secp256r1] {
        let mut c = client(with_groups(eidola_tls::attested_kx_groups()));
        let mut s = server(with_groups(vec![group(server_group)]));
        let err = handshake(&mut c, &mut s).unwrap_err();
        assert!(
            matches!(
                err,
                rustls::Error::PeerIncompatible(rustls::PeerIncompatible::NoKxGroupsInCommon)
                    | rustls::Error::AlertReceived(rustls::AlertDescription::HandshakeFailure)
            ),
            "{server_group:?}: {err:?}"
        );
    }
}

#[test]
fn process_default_reaches_classical_only_servers() {
    for (server_group, hrr) in [
        (NamedGroup::secp384r1, false),
        (NamedGroup::X25519, true),
        (NamedGroup::secp256r1, true),
    ] {
        assert_eq!(
            negotiate(eidola_tls::provider().kx_groups, vec![group(server_group)]),
            (server_group, hrr)
        );
    }
}

#[test]
fn the_process_default_prefers_the_hybrids() {
    let names: Vec<u16> = eidola_tls::provider()
        .kx_groups
        .iter()
        .map(|g| u16::from(g.name()))
        .collect();
    assert_eq!(names, [0x11ed, 0x11ec, 0x0018, 0x001d, 0x0017]);
    let attested: Vec<u16> = eidola_tls::attested_kx_groups()
        .iter()
        .map(|g| u16::from(g.name()))
        .collect();
    assert_eq!(attested, [0x11ed, 0x11ec, 0x0018]);
}
