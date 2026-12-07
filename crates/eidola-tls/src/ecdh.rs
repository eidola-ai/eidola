//! Elliptic-curve Diffie-Hellman: the classical half of each hybrid, and
//! the plain groups offered after the hybrids.
//!
//! A peer's share is checked as RFC 8446 §4.2.8.2 and §7.4.2 require: a NIST
//! curve point must be uncompressed and on the curve, and an X25519 exchange
//! that yields the all-zero secret is refused. Each failure is an
//! `illegal_parameter` alert ([`PeerMisbehaved::InvalidKeyShare`]).

use core::fmt;
use core::marker::PhantomData;

use rustls::crypto::{ActiveKeyExchange, SharedSecret, SupportedKxGroup};
use rustls::{Error, NamedGroup, PeerMisbehaved};
use zeroize::Zeroizing;

pub(crate) fn invalid_share() -> Error {
    PeerMisbehaved::InvalidKeyShare.into()
}

pub(crate) fn random<const N: usize>() -> Result<Zeroizing<[u8; N]>, Error> {
    let mut bytes = Zeroizing::new([0u8; N]);
    getrandom::fill(bytes.as_mut()).map_err(|_| Error::FailedToGetRandomBytes)?;
    Ok(bytes)
}

/// An elliptic-curve Diffie-Hellman group, alone or as half of a hybrid.
pub(crate) trait Ecdh: Send + Sync + 'static {
    const GROUP: NamedGroup;
    /// Encoded share length.
    const SHARE_LEN: usize;
    type Secret: Send + Sync;

    /// A fresh secret and its share.
    fn generate() -> Result<(Self::Secret, Vec<u8>), Error>;
    /// The shared secret with `peer`'s share, or an invalid-share error.
    fn agree(secret: &Self::Secret, peer: &[u8]) -> Result<Zeroizing<Vec<u8>>, Error>;
}

/// ECDHE on secp384r1, shares in the uncompressed SEC1 form TLS 1.3 requires.
pub(crate) struct P384;

impl P384 {
    /// The secret and share for scalar bytes `d`, if `d` is a valid scalar.
    pub(crate) fn from_scalar(d: &[u8; 48]) -> Option<(p384::SecretKey, Vec<u8>)> {
        let secret = p384::SecretKey::from_bytes(&(*d).into()).ok()?;
        let share = secret.public_key().to_sec1_bytes().into_vec();
        Some((secret, share))
    }
}

impl Ecdh for P384 {
    const GROUP: NamedGroup = NamedGroup::secp384r1;
    const SHARE_LEN: usize = 97;
    type Secret = p384::SecretKey;

    fn generate() -> Result<(Self::Secret, Vec<u8>), Error> {
        // A uniformly random 48-byte string is a valid scalar with
        // overwhelming probability; redraw otherwise.
        loop {
            if let Some(pair) = Self::from_scalar(&*random::<48>()?) {
                return Ok(pair);
            }
        }
    }

    fn agree(secret: &Self::Secret, peer: &[u8]) -> Result<Zeroizing<Vec<u8>>, Error> {
        if peer.len() != Self::SHARE_LEN || peer[0] != 0x04 {
            return Err(invalid_share());
        }
        let peer = p384::PublicKey::from_sec1_bytes(peer).map_err(|_| invalid_share())?;
        let shared = p384::ecdh::diffie_hellman(secret.to_nonzero_scalar(), peer.as_affine());
        Ok(Zeroizing::new(shared.raw_secret_bytes().to_vec()))
    }
}

/// ECDHE on X25519.
pub(crate) struct X25519;

impl X25519 {
    /// The secret and share for scalar bytes `k`.
    pub(crate) fn from_scalar(k: [u8; 32]) -> (x25519_dalek::StaticSecret, Vec<u8>) {
        let secret = x25519_dalek::StaticSecret::from(k);
        let share = x25519_dalek::PublicKey::from(&secret).as_bytes().to_vec();
        (secret, share)
    }
}

impl Ecdh for X25519 {
    const GROUP: NamedGroup = NamedGroup::X25519;
    const SHARE_LEN: usize = 32;
    type Secret = x25519_dalek::StaticSecret;

    fn generate() -> Result<(Self::Secret, Vec<u8>), Error> {
        Ok(Self::from_scalar(*random::<32>()?))
    }

    fn agree(secret: &Self::Secret, peer: &[u8]) -> Result<Zeroizing<Vec<u8>>, Error> {
        let peer: [u8; 32] = peer.try_into().map_err(|_| invalid_share())?;
        let shared = secret.diffie_hellman(&x25519_dalek::PublicKey::from(peer));
        if !shared.was_contributory() {
            return Err(invalid_share());
        }
        Ok(Zeroizing::new(shared.as_bytes().to_vec()))
    }
}

/// ECDHE on secp256r1, shares in the uncompressed SEC1 form TLS 1.3 requires.
pub(crate) struct P256;

impl Ecdh for P256 {
    const GROUP: NamedGroup = NamedGroup::secp256r1;
    const SHARE_LEN: usize = 65;
    type Secret = p256::SecretKey;

    fn generate() -> Result<(Self::Secret, Vec<u8>), Error> {
        loop {
            if let Ok(secret) = p256::SecretKey::from_bytes(&(*random::<32>()?).into()) {
                let share = secret.public_key().to_sec1_bytes().into_vec();
                return Ok((secret, share));
            }
        }
    }

    fn agree(secret: &Self::Secret, peer: &[u8]) -> Result<Zeroizing<Vec<u8>>, Error> {
        if peer.len() != Self::SHARE_LEN || peer[0] != 0x04 {
            return Err(invalid_share());
        }
        let peer = p256::PublicKey::from_sec1_bytes(peer).map_err(|_| invalid_share())?;
        let shared = p256::ecdh::diffie_hellman(secret.to_nonzero_scalar(), peer.as_affine());
        Ok(Zeroizing::new(shared.raw_secret_bytes().to_vec()))
    }
}

/// A plain ECDHE group, for TLS 1.3 and 1.2.
pub(crate) struct Plain<E>(PhantomData<E>);

pub(crate) static SECP384R1: Plain<P384> = Plain(PhantomData);
pub(crate) static X25519_PLAIN: Plain<X25519> = Plain(PhantomData);
pub(crate) static SECP256R1: Plain<P256> = Plain(PhantomData);

impl<E: Ecdh> fmt::Debug for Plain<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", E::GROUP)
    }
}

struct PlainExchange<E: Ecdh> {
    secret: E::Secret,
    share: Vec<u8>,
}

impl<E: Ecdh> SupportedKxGroup for Plain<E> {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        let (secret, share) = E::generate()?;
        Ok(Box::new(PlainExchange::<E> { secret, share }))
    }

    fn ffdhe_group(&self) -> Option<rustls::ffdhe_groups::FfdheGroup<'static>> {
        None
    }

    fn name(&self) -> NamedGroup {
        E::GROUP
    }
}

impl<E: Ecdh> ActiveKeyExchange for PlainExchange<E> {
    fn complete(self: Box<Self>, peer_pub_key: &[u8]) -> Result<SharedSecret, Error> {
        let secret = E::agree(&self.secret, peer_pub_key)?;
        Ok(SharedSecret::from(&secret[..]))
    }

    fn pub_key(&self) -> &[u8] {
        &self.share
    }

    fn ffdhe_group(&self) -> Option<rustls::ffdhe_groups::FfdheGroup<'static>> {
        None
    }

    fn group(&self) -> NamedGroup {
        E::GROUP
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P384_SERVER_PUB: &str = "04dcd1d3e36f25e675bda55b28b3cfbe3d284287e1f9d16ac575b76c3c7036df30fe2a8f9be472194323e98b7441fd8eab4f8c2842a047ff97feeb592f6c00f252d07c5089eff7b3dd47498178e64989c5fa1257dc00dbc644bbc864ba5616aae4";

    fn seq<const N: usize>(start: u8) -> [u8; N] {
        core::array::from_fn(|i| start.wrapping_add(i as u8))
    }

    fn assert_invalid(result: Result<impl Sized, Error>) {
        assert!(matches!(
            result.map(|_| ()),
            Err(Error::PeerMisbehaved(PeerMisbehaved::InvalidKeyShare))
        ));
    }

    #[test]
    fn a_compressed_or_off_curve_p384_share_is_refused() {
        let (secret, _) = P384::from_scalar(&seq(0x11)).unwrap();
        let server = P384::from_scalar(&seq(0x41)).unwrap().0;
        let compressed =
            p384::elliptic_curve::sec1::ToSec1Point::to_compressed_point(&server.public_key());
        assert_invalid(P384::agree(&secret, &compressed));
        let mut off_curve = hex::decode(P384_SERVER_PUB).unwrap();
        off_curve[96] ^= 1;
        assert_invalid(P384::agree(&secret, &off_curve));
    }

    #[test]
    fn an_all_zero_x25519_secret_is_refused() {
        let (secret, _) = X25519::from_scalar(seq(0x21));
        // The identity and a small-order point both give an all-zero secret.
        assert_invalid(X25519::agree(&secret, &[0; 32]));
        let mut order_one = [0; 32];
        order_one[0] = 1;
        assert_invalid(X25519::agree(&secret, &order_one));
    }

    #[test]
    fn plain_groups_check_shares_too() {
        let exchange = X25519_PLAIN.start().unwrap();
        assert_invalid(exchange.complete(&[0; 32]));
        let exchange = SECP384R1.start().unwrap();
        let (server, _) = P384::from_scalar(&seq(0x41)).unwrap();
        let compressed =
            p384::elliptic_curve::sec1::ToSec1Point::to_compressed_point(&server.public_key());
        assert_invalid(exchange.complete(&compressed));
        let (p256_secret, _) = P256::generate().unwrap();
        let compressed =
            p256::elliptic_curve::sec1::ToSec1Point::to_compressed_point(&p256_secret.public_key());
        let exchange = SECP256R1.start().unwrap();
        assert_invalid(exchange.complete(&compressed));
    }

    #[test]
    fn plain_groups_agree() {
        for group in [
            &SECP384R1 as &dyn SupportedKxGroup,
            &X25519_PLAIN,
            &SECP256R1,
        ] {
            let client = group.start().unwrap();
            let server = group.start_and_complete(client.pub_key()).unwrap();
            let server_secret = server.secret.secret_bytes().to_vec();
            assert_eq!(
                client.complete(&server.pub_key).unwrap().secret_bytes(),
                server_secret
            );
        }
    }
}
