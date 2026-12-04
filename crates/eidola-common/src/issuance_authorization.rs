//! The authorization an account service gives a client to have one blinded
//! issuance request signed by the gateway.
//!
//! Issuance is split across two servers. The account service authenticates
//! the account, applies its rules (terms, closure, balance), debits it, and
//! signs an **issuance authorization**: an ed25519 signature over the issuer
//! key, the credit amount and a digest of the client's exact issuance request.
//! The client relays it, with that request, to the gateway, which checks the
//! signature against the authority keys it is configured with, recomputes the
//! digest from the request it was given, and signs the credential. The issuer
//! key never leaves the gateway, and the gateway never sees the account.
//!
//! **A replayed authorization is harmless.** The digest pins the client's
//! commitment ([`issuance_request_digest`] covers the whole CBOR request), so
//! the only request an authorization admits is the one it was signed for, and
//! signing that request again under the same key yields a credential with the
//! same nullifier: whoever presents it twice holds two credentials of which
//! only one can ever be spent. So the gateway keeps no record of which
//! authorizations it has honoured, and the account service can return a
//! stored authorization to every retry of a paid issuance.
//!
//! Both servers link this module (behind the `issuance-authorization`
//! feature), so the digest and the signed message are one implementation.
//!
//! # Wire form
//!
//! The authorization travels as one unpadded base64url string (RFC 4648 §5)
//! of [`ENCODED_LEN`] bytes:
//!
//! ```text
//! version (1) ‖ authority public key (32) ‖ issuer key id (32)
//!   ‖ credits (8, big-endian, positive) ‖ request digest (32) ‖ signature (64)
//! ```
//!
//! The signature is over [`signed_message`]: a domain label followed by the
//! issuer key id, the credits and the request digest, exactly as encoded.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};

/// The wire form's version byte.
pub const VERSION: u8 = 1;

/// Length of the decoded wire form, in bytes.
pub const ENCODED_LEN: usize = 1 + 32 + 32 + 8 + 32 + 64;

/// Domain label at the head of every signed message.
const SIGNED_LABEL: &[u8] = b"eidola/issuance-authorization/v1";

/// Domain label at the head of every request digest.
const DIGEST_LABEL: &[u8] = b"eidola-issuance-request-v1";

/// The digest an issuance is identified by: SHA-256 over a version tag, the
/// CBOR issuance request (length-prefixed), the credit amount and the issuer
/// key id (hex, as the client names it). The account service matches an
/// idempotent retry on it and signs it into the authorization; the gateway
/// recomputes it from the request it is asked to sign.
pub fn issuance_request_digest(
    issuance_cbor: &[u8],
    credits: i64,
    issuer_key_id: &str,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(DIGEST_LABEL);
    h.update((issuance_cbor.len() as u64).to_be_bytes());
    h.update(issuance_cbor);
    h.update(credits.to_be_bytes());
    h.update(issuer_key_id.as_bytes());
    h.finalize().into()
}

/// The bytes an authorization's signature covers.
pub fn signed_message(
    issuer_key_id: &[u8; 32],
    credits: i64,
    request_digest: &[u8; 32],
) -> Vec<u8> {
    let mut message = Vec::with_capacity(SIGNED_LABEL.len() + 32 + 8 + 32);
    message.extend_from_slice(SIGNED_LABEL);
    message.extend_from_slice(issuer_key_id);
    message.extend_from_slice(&credits.to_be_bytes());
    message.extend_from_slice(request_digest);
    message
}

/// Why an authorization was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorizationError {
    /// Not the wire form: bad base64url, wrong length or version, or a
    /// credit amount that is not positive.
    Malformed,
    /// Signed by a key that is not one of the configured authorities.
    UnknownAuthority,
    /// The signature does not verify, or it does not cover the request it
    /// was presented with.
    BadSignature,
}

impl std::fmt::Display for AuthorizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed issuance authorization",
            Self::UnknownAuthority => "issuance authorization from an unknown authority",
            Self::BadSignature => "issuance authorization does not verify for this request",
        })
    }
}

impl std::error::Error for AuthorizationError {}

/// A parsed issuance authorization. Parsing checks only its shape;
/// [`IssuanceAuthorization::verify`] checks what it says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssuanceAuthorization {
    authority: [u8; 32],
    issuer_key_id: [u8; 32],
    credits: i64,
    request_digest: [u8; 32],
    signature: [u8; 64],
}

impl IssuanceAuthorization {
    /// Parse the wire form.
    pub fn decode(text: &str) -> Result<Self, AuthorizationError> {
        let bytes = URL_SAFE_NO_PAD
            .decode(text)
            .map_err(|_| AuthorizationError::Malformed)?;
        Self::from_bytes(&bytes)
    }

    /// Parse the decoded wire form.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AuthorizationError> {
        if bytes.len() != ENCODED_LEN || bytes[0] != VERSION {
            return Err(AuthorizationError::Malformed);
        }
        let take = |at: usize| -> [u8; 32] { bytes[at..at + 32].try_into().expect("32 bytes") };
        let credits = i64::from_be_bytes(bytes[65..73].try_into().expect("8 bytes"));
        if credits <= 0 {
            return Err(AuthorizationError::Malformed);
        }
        Ok(Self {
            authority: take(1),
            issuer_key_id: take(33),
            credits,
            request_digest: take(73),
            signature: bytes[105..].try_into().expect("64 bytes"),
        })
    }

    /// The decoded wire form.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(ENCODED_LEN);
        out.push(VERSION);
        out.extend_from_slice(&self.authority);
        out.extend_from_slice(&self.issuer_key_id);
        out.extend_from_slice(&self.credits.to_be_bytes());
        out.extend_from_slice(&self.request_digest);
        out.extend_from_slice(&self.signature);
        out
    }

    /// The wire form.
    pub fn encode(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.to_bytes())
    }

    /// The issuer key the credential is to be signed under (SHA-256 of its
    /// public key).
    pub fn issuer_key_id(&self) -> [u8; 32] {
        self.issuer_key_id
    }

    /// The credit amount the credential is to carry.
    pub fn credits(&self) -> i64 {
        self.credits
    }

    /// Check this authorization for `issuance_cbor`: it must be signed by one
    /// of `authorities`, and cover exactly this request (its digest is
    /// recomputed here from the request, the credits and the issuer key).
    pub fn verify(
        &self,
        authorities: &AuthorityKeys,
        issuance_cbor: &[u8],
    ) -> Result<(), AuthorizationError> {
        let authority = authorities
            .0
            .iter()
            .find(|key| key.as_bytes() == &self.authority)
            .ok_or(AuthorizationError::UnknownAuthority)?;
        let digest =
            issuance_request_digest(issuance_cbor, self.credits, &hex_lower(&self.issuer_key_id));
        if digest != self.request_digest {
            return Err(AuthorizationError::BadSignature);
        }
        authority
            .verify_strict(
                &signed_message(&self.issuer_key_id, self.credits, &self.request_digest),
                &Signature::from_bytes(&self.signature),
            )
            .map_err(|_| AuthorizationError::BadSignature)
    }
}

/// The account service's signing key.
pub struct IssuanceSigner(SigningKey);

impl IssuanceSigner {
    /// The key whose 32-byte seed is `seed`.
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        Self(SigningKey::from_bytes(seed))
    }

    /// The key whose seed is written as 64 hex digits.
    pub fn from_hex(text: &str) -> Result<Self, InvalidKey> {
        Ok(Self::from_seed(
            &decode_hex_32(text.trim()).ok_or(InvalidKey)?,
        ))
    }

    /// The public key, as 64 lowercase hex digits: the value the gateway's
    /// authority list names this signer by.
    pub fn public_key_hex(&self) -> String {
        hex_lower(self.0.verifying_key().as_bytes())
    }

    /// Authorize signing the request whose digest is `request_digest`
    /// ([`issuance_request_digest`]) under `issuer_key_id` for `credits`.
    /// Deterministic: the same inputs always give the same authorization.
    pub fn sign(
        &self,
        issuer_key_id: [u8; 32],
        credits: i64,
        request_digest: [u8; 32],
    ) -> Result<IssuanceAuthorization, AuthorizationError> {
        if credits <= 0 {
            return Err(AuthorizationError::Malformed);
        }
        let signature = self
            .0
            .sign(&signed_message(&issuer_key_id, credits, &request_digest));
        Ok(IssuanceAuthorization {
            authority: self.0.verifying_key().to_bytes(),
            issuer_key_id,
            credits,
            request_digest,
            signature: signature.to_bytes(),
        })
    }
}

impl std::fmt::Debug for IssuanceSigner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IssuanceSigner(<redacted>)")
    }
}

/// The authority public keys a gateway honours. More than one only while a
/// signing key is rotated.
#[derive(Clone, Debug)]
pub struct AuthorityKeys(Vec<VerifyingKey>);

impl AuthorityKeys {
    /// Parse a comma-separated list of public keys, each 64 hex digits.
    /// Whitespace around an entry is ignored; an empty list is refused.
    pub fn parse(text: &str) -> Result<Self, InvalidKey> {
        let keys = text
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(|entry| {
                VerifyingKey::from_bytes(&decode_hex_32(entry).ok_or(InvalidKey)?)
                    .map_err(|_| InvalidKey)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if keys.is_empty() {
            return Err(InvalidKey);
        }
        Ok(Self(keys))
    }

    /// How many keys are configured.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Never true for a parsed list.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A key that is not 64 hex digits, or not a valid ed25519 public key. Says
/// nothing about the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidKey;

impl std::fmt::Display for InvalidKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expected an ed25519 key as 64 hex digits")
    }
}

impl std::error::Error for InvalidKey {}

/// Lowercase hex, as issuer key ids are written.
pub fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// 32 bytes from exactly 64 hex digits (either case).
pub fn decode_hex_32(text: &str) -> Option<[u8; 32]> {
    let text = text.as_bytes();
    if text.len() != 64 {
        return None;
    }
    let nibble = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for (i, pair) in text.chunks_exact(2).enumerate() {
        out[i] = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY_ID: [u8; 32] = [7; 32];

    fn signer(fill: u8) -> IssuanceSigner {
        IssuanceSigner::from_seed(&[fill; 32])
    }

    fn authorities(signers: &[&IssuanceSigner]) -> AuthorityKeys {
        AuthorityKeys::parse(
            &signers
                .iter()
                .map(|s| s.public_key_hex())
                .collect::<Vec<_>>()
                .join(","),
        )
        .unwrap()
    }

    fn authorize(signer: &IssuanceSigner, cbor: &[u8], credits: i64) -> IssuanceAuthorization {
        let digest = issuance_request_digest(cbor, credits, &hex_lower(&KEY_ID));
        signer.sign(KEY_ID, credits, digest).unwrap()
    }

    #[test]
    fn an_authorization_round_trips_its_wire_form_and_verifies() {
        let s = signer(1);
        let auth = authorize(&s, b"request", 5_000);
        let wire = auth.encode();
        assert_eq!(URL_SAFE_NO_PAD.decode(&wire).unwrap().len(), ENCODED_LEN);
        let parsed = IssuanceAuthorization::decode(&wire).unwrap();
        assert_eq!(parsed, auth);
        assert_eq!(parsed.credits(), 5_000);
        assert_eq!(parsed.issuer_key_id(), KEY_ID);
        parsed.verify(&authorities(&[&s]), b"request").unwrap();
    }

    #[test]
    fn signing_is_deterministic() {
        let s = signer(1);
        assert_eq!(authorize(&s, b"r", 1), authorize(&s, b"r", 1));
    }

    #[test]
    fn an_authorization_covers_only_its_own_request() {
        let s = signer(1);
        let auth = authorize(&s, b"request", 5_000);
        assert_eq!(
            auth.verify(&authorities(&[&s]), b"another request"),
            Err(AuthorizationError::BadSignature)
        );
    }

    #[test]
    fn an_unknown_authority_is_refused_and_rotation_accepts_either() {
        let (old, new) = (signer(1), signer(2));
        let auth = authorize(&old, b"r", 1);
        assert_eq!(
            auth.verify(&authorities(&[&new]), b"r"),
            Err(AuthorizationError::UnknownAuthority)
        );
        auth.verify(&authorities(&[&new, &old]), b"r").unwrap();
    }

    #[test]
    fn an_edited_amount_key_or_signature_does_not_verify() {
        let s = signer(1);
        let keys = authorities(&[&s]);
        let auth = authorize(&s, b"r", 10);
        let bytes = auth.to_bytes();
        // credits (last byte of the amount), the key id, the signature.
        for at in [72, 40, ENCODED_LEN - 1] {
            let mut edited = bytes.clone();
            edited[at] ^= 1;
            let edited = IssuanceAuthorization::from_bytes(&edited).unwrap();
            assert_eq!(
                edited.verify(&keys, b"r"),
                Err(AuthorizationError::BadSignature),
                "byte {at}"
            );
        }
    }

    #[test]
    fn only_the_wire_form_parses() {
        let s = signer(1);
        let bytes = authorize(&s, b"r", 10).to_bytes();
        assert!(IssuanceAuthorization::from_bytes(&bytes[1..]).is_err());
        let mut versioned = bytes.clone();
        versioned[0] = 2;
        assert!(IssuanceAuthorization::from_bytes(&versioned).is_err());
        let mut zero = bytes.clone();
        zero[65..73].copy_from_slice(&0i64.to_be_bytes());
        assert!(IssuanceAuthorization::from_bytes(&zero).is_err());
        assert!(IssuanceAuthorization::decode("not base64url!").is_err());
        assert!(IssuanceAuthorization::decode(&(URL_SAFE_NO_PAD.encode(&bytes) + "=")).is_err());
        assert!(s.sign(KEY_ID, 0, [0; 32]).is_err());
    }

    #[test]
    fn authority_lists_parse_strictly() {
        let s = signer(3);
        assert_eq!(
            AuthorityKeys::parse(&format!(" {} ,", s.public_key_hex()))
                .unwrap()
                .len(),
            1
        );
        assert!(AuthorityKeys::parse("").is_err());
        assert!(AuthorityKeys::parse("abcd").is_err());
        assert!(IssuanceSigner::from_hex(&"0".repeat(63)).is_err());
        assert_eq!(
            IssuanceSigner::from_hex(&hex_lower(&[3; 32]))
                .unwrap()
                .public_key_hex(),
            s.public_key_hex()
        );
    }

    #[test]
    fn the_digest_covers_every_part_of_the_request() {
        let base = issuance_request_digest(b"cbor", 100, "key");
        assert_ne!(base, issuance_request_digest(b"cbor!", 100, "key"));
        assert_ne!(base, issuance_request_digest(b"cbor", 101, "key"));
        assert_ne!(base, issuance_request_digest(b"cbor", 100, "other"));
        // The CBOR is length-prefixed, so its bytes cannot move into the key.
        assert_ne!(
            issuance_request_digest(b"ab", 1, "c"),
            issuance_request_digest(b"a", 1, "bc")
        );
    }

    #[test]
    fn hex_round_trips() {
        let bytes: [u8; 32] = std::array::from_fn(|i| i as u8 * 7);
        assert_eq!(decode_hex_32(&hex_lower(&bytes)), Some(bytes));
        assert_eq!(
            decode_hex_32(&hex_lower(&bytes).to_uppercase()),
            Some(bytes)
        );
        assert_eq!(decode_hex_32(&"g".repeat(64)), None);
    }
}
