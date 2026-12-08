//! The ECDHE-MLKEM hybrid key exchanges for TLS 1.3 (RFC 10024):
//! `SecP384r1MLKEM1024` and `X25519MLKEM768`.
//!
//! Each share is an ECDH share and an ML-KEM value concatenated, and the
//! shared secret the two component secrets concatenated. The order differs
//! between the groups:
//!
//! | Group | Client share | Server share | Shared secret |
//! |---|---|---|---|
//! | `SecP384r1MLKEM1024` | P-384 point ‖ ek (97 + 1568) | P-384 point ‖ ct (97 + 1568) | ECDH ‖ ML-KEM (48 + 32) |
//! | `X25519MLKEM768` | ek ‖ X25519 (1184 + 32) | ct ‖ X25519 (1088 + 32) | ML-KEM ‖ ECDH (32 + 32) |
//!
//! Peer input is checked as the RFC requires: an encapsulation key must pass
//! the FIPS 203 §7.2 check, a ciphertext must have the parameter set's
//! length, a P-384 point must be an uncompressed point on the curve, and an
//! all-zero X25519 secret is refused. Each failure is an `illegal_parameter`
//! alert ([`PeerMisbehaved::InvalidKeyShare`]).
//!
//! Both groups are TLS 1.3 only. Each exposes its ECDH half as a hybrid
//! component, so a client offering the hybrid first and the plain ECDH group
//! later sends both shares from one ECDH key.

use ml_kem::{Decapsulate, KeyExport};
use rustls::crypto::{ActiveKeyExchange, CompletedKeyExchange, SharedSecret, SupportedKxGroup};
use rustls::{Error, NamedGroup, ProtocolVersion};
use zeroize::Zeroizing;

use crate::ecdh::{Ecdh, P384, X25519, invalid_share, random};

/// `SecP384r1MLKEM1024` (0x11ED): ML-KEM-1024 with ECDHE on secp384r1.
#[derive(Debug)]
pub struct SecP384r1MlKem1024;

/// `X25519MLKEM768` (0x11EC): ML-KEM-768 with ECDHE on X25519.
#[derive(Debug)]
pub struct X25519MlKem768;

/// The codepoint of `SecP384r1MLKEM1024`.
pub const SECP384R1_MLKEM1024: u16 = 0x11ed;
/// The codepoint of `X25519MLKEM768`.
pub const X25519_MLKEM768: u16 = 0x11ec;

/// One hybrid group: its codepoint, its components, and which goes first.
pub(crate) trait Hybrid: Send + Sync + 'static {
    const CODEPOINT: u16;
    type Ecdh: Ecdh;
    /// Whether the ML-KEM value precedes the ECDH share in both shares and
    /// in the shared secret.
    const KEM_FIRST: bool;
    const EK_LEN: usize;
    const CT_LEN: usize;
    type Dk: Send + Sync;

    /// The decapsulation key for a 64-byte seed `(d, z)`, and its encoded
    /// encapsulation key.
    fn keygen(seed: &[u8; 64]) -> (Self::Dk, Vec<u8>);
    /// The shared secret in `ct`, which must be `CT_LEN` long.
    fn decapsulate(dk: &Self::Dk, ct: &[u8]) -> Option<Zeroizing<[u8; 32]>>;
    /// The ciphertext and shared secret for encapsulation key `ek` and
    /// randomness `m`, if `ek` passes the FIPS 203 §7.2 check.
    fn encapsulate(ek: &[u8], m: &[u8; 32]) -> Option<(Vec<u8>, Zeroizing<[u8; 32]>)>;

    fn name() -> NamedGroup {
        NamedGroup::from(Self::CODEPOINT)
    }
}

macro_rules! hybrid {
    ($group:ty, $codepoint:expr, $ecdh:ty, $kem_first:expr, $kem:ident, $ek_len:expr, $ct_len:expr) => {
        impl Hybrid for $group {
            const CODEPOINT: u16 = $codepoint;
            type Ecdh = $ecdh;
            const KEM_FIRST: bool = $kem_first;
            const EK_LEN: usize = $ek_len;
            const CT_LEN: usize = $ct_len;
            type Dk = ml_kem::$kem::DecapsulationKey;

            fn keygen(seed: &[u8; 64]) -> (Self::Dk, Vec<u8>) {
                let dk = Self::Dk::from_seed((*seed).into());
                let ek = dk.encapsulation_key().to_bytes().to_vec();
                (dk, ek)
            }

            fn decapsulate(dk: &Self::Dk, ct: &[u8]) -> Option<Zeroizing<[u8; 32]>> {
                let ct = ml_kem::$kem::Ciphertext::try_from(ct).ok()?;
                Some(Zeroizing::new(dk.decapsulate(&ct).into()))
            }

            fn encapsulate(ek: &[u8], m: &[u8; 32]) -> Option<(Vec<u8>, Zeroizing<[u8; 32]>)> {
                let ek = ml_kem::array::Array::try_from(ek).ok()?;
                let ek = ml_kem::$kem::EncapsulationKey::new(&ek).ok()?;
                let (ct, k) = ek.encapsulate_deterministic(&(*m).into());
                Some((ct.to_vec(), Zeroizing::new(k.into())))
            }
        }
    };
}

hybrid!(
    SecP384r1MlKem1024,
    SECP384R1_MLKEM1024,
    P384,
    false,
    ml_kem_1024,
    1568,
    1568
);
hybrid!(
    X25519MlKem768,
    X25519_MLKEM768,
    X25519,
    true,
    ml_kem_768,
    1184,
    1088
);

/// `ecdh` and `kem` in `H`'s order.
fn join<H: Hybrid>(ecdh: &[u8], kem: &[u8]) -> Vec<u8> {
    let (first, second) = if H::KEM_FIRST {
        (kem, ecdh)
    } else {
        (ecdh, kem)
    };
    let mut out = Vec::with_capacity(first.len() + second.len());
    out.extend_from_slice(first);
    out.extend_from_slice(second);
    out
}

/// `share` split into its (ECDH, ML-KEM) parts, if it is exactly
/// `kem_len` plus the ECDH share length long.
fn split<H: Hybrid>(share: &[u8], kem_len: usize) -> Option<(&[u8], &[u8])> {
    let ecdh_len = H::Ecdh::SHARE_LEN;
    if share.len() != ecdh_len + kem_len {
        return None;
    }
    Some(if H::KEM_FIRST {
        let (kem, ecdh) = share.split_at(kem_len);
        (ecdh, kem)
    } else {
        share.split_at(ecdh_len)
    })
}

/// A client's hybrid key exchange, waiting for the server's share.
pub(crate) struct ClientExchange<H: Hybrid> {
    ecdh: <H::Ecdh as Ecdh>::Secret,
    /// Where the ECDH share sits inside `share`.
    ecdh_at: core::ops::Range<usize>,
    dk: H::Dk,
    share: Vec<u8>,
}

impl<H: Hybrid> ClientExchange<H> {
    /// The client side from an ECDH secret and share and an ML-KEM seed.
    pub(crate) fn new(ecdh: <H::Ecdh as Ecdh>::Secret, ecdh_share: &[u8], seed: &[u8; 64]) -> Self {
        let (dk, ek) = H::keygen(seed);
        let share = join::<H>(ecdh_share, &ek);
        let start = if H::KEM_FIRST { ek.len() } else { 0 };
        Self {
            ecdh,
            ecdh_at: start..start + ecdh_share.len(),
            dk,
            share,
        }
    }

    /// The shared secret with the server's share.
    pub(crate) fn finish(&self, server_share: &[u8]) -> Result<Zeroizing<Vec<u8>>, Error> {
        let (ecdh_share, ct) = split::<H>(server_share, H::CT_LEN).ok_or_else(invalid_share)?;
        let ecdh = H::Ecdh::agree(&self.ecdh, ecdh_share)?;
        let kem = H::decapsulate(&self.dk, ct).ok_or_else(invalid_share)?;
        Ok(Zeroizing::new(join::<H>(&ecdh, kem.as_ref())))
    }
}

/// The server side: the server's share and the shared secret for
/// `client_share`, from an ECDH secret and share and the encapsulation
/// randomness `m`.
pub(crate) fn server_exchange<H: Hybrid>(
    client_share: &[u8],
    ecdh: (<H::Ecdh as Ecdh>::Secret, Vec<u8>),
    m: &[u8; 32],
) -> Result<(Vec<u8>, Zeroizing<Vec<u8>>), Error> {
    let (peer_ecdh, ek) = split::<H>(client_share, H::EK_LEN).ok_or_else(invalid_share)?;
    let (ct, kem) = H::encapsulate(ek, m).ok_or_else(invalid_share)?;
    let (secret, ecdh_share) = ecdh;
    let ecdh_secret = H::Ecdh::agree(&secret, peer_ecdh)?;
    Ok((
        join::<H>(&ecdh_share, &ct),
        Zeroizing::new(join::<H>(&ecdh_secret, kem.as_ref())),
    ))
}

impl<H: Hybrid> ActiveKeyExchange for ClientExchange<H> {
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        let secret = self.finish(peer_pub_key)?;
        Ok(SharedSecret::from(&secret[..]))
    }

    fn hybrid_component(&self) -> Option<(NamedGroup, &[u8])> {
        Some((H::Ecdh::GROUP, &self.share[self.ecdh_at.clone()]))
    }

    fn complete_hybrid_component(
        self: Box<Self>,
        peer_pub_key: &[u8],
    ) -> Result<SharedSecret, Error> {
        let secret = H::Ecdh::agree(&self.ecdh, peer_pub_key)?;
        Ok(SharedSecret::from(&secret[..]))
    }

    fn pub_key(&self) -> &[u8] {
        &self.share
    }

    fn group(&self) -> NamedGroup {
        H::name()
    }
}

macro_rules! supported_group {
    ($group:ty) => {
        impl SupportedKxGroup for $group {
            fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
                let (secret, share) = <<$group as Hybrid>::Ecdh as Ecdh>::generate()?;
                let seed = random::<64>()?;
                Ok(Box::new(ClientExchange::<$group>::new(
                    secret, &share, &seed,
                )))
            }

            fn start_and_complete(
                &self,
                peer_pub_key: &[u8],
            ) -> Result<CompletedKeyExchange, Error> {
                let ecdh = <<$group as Hybrid>::Ecdh as Ecdh>::generate()?;
                let m = random::<32>()?;
                let (pub_key, secret) = server_exchange::<$group>(peer_pub_key, ecdh, &m)?;
                Ok(CompletedKeyExchange {
                    group: <$group as Hybrid>::name(),
                    pub_key,
                    secret: SharedSecret::from(&secret[..]),
                })
            }

            fn ffdhe_group(&self) -> Option<rustls::ffdhe_groups::FfdheGroup<'static>> {
                None
            }

            fn name(&self) -> NamedGroup {
                <$group as Hybrid>::name()
            }

            fn usable_for_version(&self, version: ProtocolVersion) -> bool {
                version == ProtocolVersion::TLSv1_3
            }
        }
    };
}

supported_group!(SecP384r1MlKem1024);
supported_group!(X25519MlKem768);

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::PeerMisbehaved;
    use sha2::{Digest, Sha256};

    // Component values from Go 1.27's crypto/ecdh and crypto/mlkem (with
    // crypto/mlkem/mlkemtest for deterministic encapsulation), for the
    // inputs below: an independent implementation of every component.
    const P384_CLIENT_PUB: &str = "0414708c0252ee1ccf223812081ddbb31262cc809ed84cabc6935773aa61a3461f97d5f2bf1e7e8c388053fa4356ff665860141f361889048b26271a66011bf32541029bac67d47b637d76fb437beab6c2884f847394c37e04f7125b30e791f9f5";
    const P384_SERVER_PUB: &str = "04dcd1d3e36f25e675bda55b28b3cfbe3d284287e1f9d16ac575b76c3c7036df30fe2a8f9be472194323e98b7441fd8eab4f8c2842a047ff97feeb592f6c00f252d07c5089eff7b3dd47498178e64989c5fa1257dc00dbc644bbc864ba5616aae4";
    const P384_SHARED: &str = "bd1d8f9b1bdbde260ccebc3e005443a5bbf0a2054fa58c72b297778b80809af08879fe74cbaa73db0866d63ababe015a";
    const X25519_CLIENT_PUB: &str =
        "5869aff450549732cbaaed5e5df9b30a6da31cb0e5742bad5ad4a1a768f1a67b";
    const X25519_SERVER_PUB: &str =
        "0233f006ef4bed144ea0a5bb46c7067c7c2acec5f8cc811f3df59fdcd5ac7614";
    const X25519_SHARED: &str = "12dbeb7ddd739f81cc8405c62766de8d2a2464b640126a63352a62f29850d81d";
    const MLKEM1024_EK_SHA256: &str =
        "3a05c1d65fcaec3bec38e85c46d68bbcebf4070bf604e77024b5c19d7163b627";
    const MLKEM1024_CT_SHA256: &str =
        "bb618137353738cd2febce0b1c5b78ddda1273527ba57d8f2fbf797d40f6794f";
    const MLKEM1024_SS: &str = "8aff338413816884f062fb8a2215ba492be4196d4c244bb23d39882087a1044d";
    const MLKEM768_EK_SHA256: &str =
        "db4782927013b79c13111f87949d9c9d39ca8c25dd52155d98d6e7f2bad55087";
    const MLKEM768_CT_SHA256: &str =
        "ca79253054a2eecd04af27fc615a7a5784b4a64d9f3063fc7c75ccf79aa6720b";
    const MLKEM768_SS: &str = "e3e0f2018f13494021f464f503dd7784359944a24e5a6c6a9a0e3c8eba9406c3";

    fn seq<const N: usize>(start: u8) -> [u8; N] {
        core::array::from_fn(|i| start.wrapping_add(i as u8))
    }

    fn sha256(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn p384_client() -> ClientExchange<SecP384r1MlKem1024> {
        let (secret, share) = P384::from_scalar(&seq(0x11)).unwrap();
        ClientExchange::new(secret, &share, &seq(0x01))
    }

    fn x25519_client() -> ClientExchange<X25519MlKem768> {
        let (secret, share) = X25519::from_scalar(seq(0x21));
        ClientExchange::new(secret, &share, &seq(0x01))
    }

    #[test]
    fn secp384r1_mlkem1024_matches_independent_components() {
        let client = p384_client();
        let share = client.pub_key();
        assert_eq!(share.len(), 97 + 1568);
        assert_eq!(hex::encode(&share[..97]), P384_CLIENT_PUB);
        assert_eq!(sha256(&share[97..]), MLKEM1024_EK_SHA256);
        assert_eq!(
            client.hybrid_component(),
            Some((NamedGroup::secp384r1, &share[..97]))
        );

        let server_ecdh = P384::from_scalar(&seq(0x41)).unwrap();
        let (server_share, server_secret) =
            server_exchange::<SecP384r1MlKem1024>(share, server_ecdh, &seq(0x80)).unwrap();
        assert_eq!(server_share.len(), 97 + 1568);
        assert_eq!(hex::encode(&server_share[..97]), P384_SERVER_PUB);
        assert_eq!(sha256(&server_share[97..]), MLKEM1024_CT_SHA256);
        assert_eq!(
            hex::encode(&server_secret[..]),
            format!("{P384_SHARED}{MLKEM1024_SS}")
        );

        let client_secret = client.finish(&server_share).unwrap();
        assert_eq!(client_secret, server_secret);
    }

    #[test]
    fn x25519_mlkem768_matches_independent_components() {
        let client = x25519_client();
        let share = client.pub_key();
        assert_eq!(share.len(), 1184 + 32);
        assert_eq!(sha256(&share[..1184]), MLKEM768_EK_SHA256);
        assert_eq!(hex::encode(&share[1184..]), X25519_CLIENT_PUB);
        assert_eq!(
            client.hybrid_component(),
            Some((NamedGroup::X25519, &share[1184..]))
        );

        let server_ecdh = X25519::from_scalar(seq(0x51));
        let (server_share, server_secret) =
            server_exchange::<X25519MlKem768>(share, server_ecdh, &seq(0x80)).unwrap();
        assert_eq!(server_share.len(), 1088 + 32);
        assert_eq!(sha256(&server_share[..1088]), MLKEM768_CT_SHA256);
        assert_eq!(hex::encode(&server_share[1088..]), X25519_SERVER_PUB);
        assert_eq!(
            hex::encode(&server_secret[..]),
            format!("{MLKEM768_SS}{X25519_SHARED}")
        );

        let client_secret = client.finish(&server_share).unwrap();
        assert_eq!(client_secret, server_secret);
    }

    #[test]
    fn the_hybrid_component_completes_alone() {
        let client = Box::new(p384_client());
        let server_pub = hex::decode(P384_SERVER_PUB).unwrap();
        let secret = client.complete_hybrid_component(&server_pub).unwrap();
        assert_eq!(hex::encode(secret.secret_bytes()), P384_SHARED);
    }

    fn assert_invalid(result: Result<impl Sized, Error>) {
        assert!(matches!(
            result.map(|_| ()),
            Err(Error::PeerMisbehaved(PeerMisbehaved::InvalidKeyShare))
        ));
    }

    #[test]
    fn an_encapsulation_key_failing_the_modulus_check_is_refused() {
        let client = p384_client();
        let mut share = client.pub_key().to_vec();
        // The first 12-bit coefficient of the encoded vector becomes 0xfff,
        // above q = 3329.
        share[97] = 0xff;
        share[98] |= 0x0f;
        let server_ecdh = P384::generate().unwrap();
        assert_invalid(server_exchange::<SecP384r1MlKem1024>(
            &share,
            server_ecdh,
            &seq(0x80),
        ));
    }

    #[test]
    fn shares_of_the_wrong_length_are_refused() {
        let client = p384_client();
        let share = client.pub_key();
        for bad in [&share[..share.len() - 1], &[share, &[0][..]].concat()[..]] {
            assert_invalid(server_exchange::<SecP384r1MlKem1024>(
                bad,
                P384::generate().unwrap(),
                &seq(0x80),
            ));
        }
        let server_ecdh = P384::from_scalar(&seq(0x41)).unwrap();
        let (server_share, _) =
            server_exchange::<SecP384r1MlKem1024>(share, server_ecdh, &seq(0x80)).unwrap();
        assert_invalid(client.finish(&server_share[..server_share.len() - 1]));
        assert_invalid(client.finish(&[&server_share[..], &[0]].concat()));
    }

    #[test]
    fn hybrids_are_tls13_only_and_named_by_their_codepoints() {
        for (group, codepoint) in [
            (&SecP384r1MlKem1024 as &dyn SupportedKxGroup, 0x11ed),
            (&X25519MlKem768, 0x11ec),
        ] {
            assert_eq!(u16::from(group.name()), codepoint);
            assert_eq!(group.name(), NamedGroup::from(codepoint));
            assert!(group.usable_for_version(ProtocolVersion::TLSv1_3));
            assert!(!group.usable_for_version(ProtocolVersion::TLSv1_2));
        }
    }

    #[test]
    fn random_exchanges_agree() {
        for group in [
            &SecP384r1MlKem1024 as &dyn SupportedKxGroup,
            &X25519MlKem768,
        ] {
            let client = group.start().unwrap();
            let server = group.start_and_complete(client.pub_key()).unwrap();
            let server_secret = server.secret.secret_bytes().to_vec();
            let client_secret = client.complete(&server.pub_key).unwrap();
            assert_eq!(client_secret.secret_bytes(), server_secret);
        }
    }
}
