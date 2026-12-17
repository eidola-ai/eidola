//! The authorization an account service gives a client to have one blinded
//! issuance request signed by the gateway.
//!
//! Issuance is split across two servers. The account service authenticates
//! the account, applies its rules (terms, closure, balance), debits it, and
//! issues an **issuance authorization**: an HMAC-SHA256 tag over the issuer
//! key, the credit amount and a digest of the client's exact issuance
//! request. The client relays it, with that request, to the gateway, which
//! checks the tag under the authorization keys it is configured with,
//! recomputes the digest from the request it was given, and signs the
//! credential. The issuer key never leaves the gateway, and the gateway never
//! sees the account.
//!
//! **Why a MAC and not a signature.** The gateway, the only verifier, already
//! holds every issuer key and could mint credit without any authorization, so
//! keeping the authorizing key from it would protect nothing. A shared key
//! makes the authorization as strong as SHA-256, which a quantum computer
//! does not break, rather than adding a dependence on elliptic curves.
//!
//! **A replayed authorization is harmless.** The digest pins the client's
//! commitment ([`issuance_request_digest`] covers the whole CBOR request), so
//! the only request an authorization admits is the one it was made for, and
//! signing that request again under the same issuer key yields a credential
//! with the same nullifier: whoever presents it twice holds two credentials of
//! which only one can ever be spent. So the gateway keeps no record of which
//! authorizations it has honoured, and the account service answers every
//! retry of a paid issuance with an authorization made afresh, under the key
//! it holds then, from what it stored when it debited.
//!
//! Both servers link this module (behind the `issuance-authorization`
//! feature), so the digest and the authenticated message are one
//! implementation.
//!
//! # Wire form
//!
//! The authorization travels as one unpadded base64url string (RFC 4648 §5)
//! of [`ENCODED_LEN`] bytes:
//!
//! ```text
//! version (1) ‖ authorization key id (8) ‖ issuer key id (32)
//!   ‖ credits (8, big-endian, positive) ‖ tag (32)
//! ```
//!
//! The tag is HMAC-SHA256, under the key the key id names, over a domain
//! label, every byte before the tag, and the request digest. The digest is
//! not sent: the gateway computes it from the request it is asked to sign, so
//! a tag made for any other request does not verify. A key id is the head of
//! a hash of its key ([`AuthorizationKey::id`]): it says which configured key
//! to check under, and nothing about the key.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hmac::{KeyInit, Mac};
use sha2::{Digest, Sha256};

type HmacSha256 = hmac::Hmac<Sha256>;

/// The wire form's version byte.
pub const VERSION: u8 = 1;

/// Length of an authorization key id, in bytes.
pub const KEY_ID_LEN: usize = 8;

/// Length of the decoded wire form, in bytes.
pub const ENCODED_LEN: usize = 1 + KEY_ID_LEN + 32 + 8 + 32;

/// Where the tag starts in the decoded wire form.
const TAG_AT: usize = ENCODED_LEN - 32;

/// Domain label at the head of every authenticated message.
const MAC_LABEL: &[u8] = b"eidola/issuance-authorization/v1";

/// Domain label at the head of every key id's hash.
const KEY_ID_LABEL: &[u8] = b"eidola/issuance-authorization-key-id/v1";

/// Domain label at the head of every request digest.
const DIGEST_LABEL: &[u8] = b"eidola-issuance-request-v1";

/// The longest CBOR issuance request either server reads, in bytes. A
/// well-formed one is a point and three scalars, 206 bytes over P-384; the bound
/// keeps a request from making either server hash or parse more than that
/// before anything else is checked.
pub const MAX_ISSUANCE_REQUEST_LEN: usize = 256;

/// The CBOR issuance request from its wire form (unpadded base64url), or
/// `None` when it is not base64url or decodes to more than
/// [`MAX_ISSUANCE_REQUEST_LEN`] bytes. The length is checked before
/// decoding.
pub fn decode_issuance_request(text: &str) -> Option<Vec<u8>> {
    if text.len() > MAX_ISSUANCE_REQUEST_LEN.div_ceil(3) * 4 {
        return None;
    }
    URL_SAFE_NO_PAD
        .decode(text)
        .ok()
        .filter(|bytes| bytes.len() <= MAX_ISSUANCE_REQUEST_LEN)
}

/// The digest an issuance is identified by: SHA-256 over a version tag, the
/// CBOR issuance request (length-prefixed), the credit amount and the issuer
/// key id (hex, as the client names it). The account service matches an
/// idempotent retry on it and authenticates it in the authorization; the
/// gateway recomputes it from the request it is asked to sign.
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

/// Why an authorization was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthorizationError {
    /// Not the wire form: bad base64url, wrong length or version, or a
    /// credit amount that is not positive.
    Malformed,
    /// Made under a key that is not one of the configured authorization keys.
    UnknownKey,
    /// The tag does not verify, or it does not cover the request it was
    /// presented with.
    BadTag,
}

impl std::fmt::Display for AuthorizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed issuance authorization",
            Self::UnknownKey => "issuance authorization under an unknown key",
            Self::BadTag => "issuance authorization does not verify for this request",
        })
    }
}

impl std::error::Error for AuthorizationError {}

/// A parsed issuance authorization. Parsing checks only its shape;
/// [`IssuanceAuthorization::verify`] checks what it says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssuanceAuthorization {
    key_id: [u8; KEY_ID_LEN],
    issuer_key_id: [u8; 32],
    credits: i64,
    tag: [u8; 32],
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
        let at = 1 + KEY_ID_LEN;
        let credits = i64::from_be_bytes(bytes[at + 32..at + 40].try_into().expect("8 bytes"));
        if credits <= 0 {
            return Err(AuthorizationError::Malformed);
        }
        Ok(Self {
            key_id: bytes[1..at].try_into().expect("key id"),
            issuer_key_id: bytes[at..at + 32].try_into().expect("32 bytes"),
            credits,
            tag: bytes[TAG_AT..].try_into().expect("32 bytes"),
        })
    }

    /// The decoded wire form.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = header(&self.key_id, &self.issuer_key_id, self.credits);
        out.extend_from_slice(&self.tag);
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

    /// Check this authorization for `issuance_cbor`: its tag must verify
    /// under the one of `keys` it names over exactly this request (whose
    /// digest is computed here from the request, the credits and the issuer
    /// key). The tag is compared in constant time.
    pub fn verify(
        &self,
        keys: &AuthorizationKeys,
        issuance_cbor: &[u8],
    ) -> Result<(), AuthorizationError> {
        let key = keys
            .0
            .iter()
            .find(|key| key.id() == self.key_id)
            .ok_or(AuthorizationError::UnknownKey)?;
        let digest =
            issuance_request_digest(issuance_cbor, self.credits, &hex_lower(&self.issuer_key_id));
        key.mac(
            &header(&self.key_id, &self.issuer_key_id, self.credits),
            &digest,
        )
        .verify_slice(&self.tag)
        .map_err(|_| AuthorizationError::BadTag)
    }
}

/// The wire form up to the tag.
fn header(key_id: &[u8; KEY_ID_LEN], issuer_key_id: &[u8; 32], credits: i64) -> Vec<u8> {
    let mut out = Vec::with_capacity(ENCODED_LEN);
    out.push(VERSION);
    out.extend_from_slice(key_id);
    out.extend_from_slice(issuer_key_id);
    out.extend_from_slice(&credits.to_be_bytes());
    out
}

/// A 32-byte authorization key, shared by the account service (which makes
/// authorizations under it) and the gateway (which checks them).
#[derive(Clone)]
pub struct AuthorizationKey([u8; 32]);

impl AuthorizationKey {
    /// The key whose bytes are `key`.
    pub fn from_bytes(key: [u8; 32]) -> Self {
        Self(key)
    }

    /// The key written as 64 hex digits.
    pub fn from_hex(text: &str) -> Result<Self, InvalidKey> {
        decode_hex_32(text.trim()).map(Self).ok_or(InvalidKey)
    }

    /// This key's id: the first [`KEY_ID_LEN`] bytes of SHA-256 over a domain
    /// label and the key. Safe to log; it says nothing about the key.
    pub fn id(&self) -> [u8; KEY_ID_LEN] {
        let mut h = Sha256::new();
        h.update(KEY_ID_LABEL);
        h.update(self.0);
        let digest: [u8; 32] = h.finalize().into();
        digest[..KEY_ID_LEN].try_into().expect("key id")
    }

    /// This key's id as lowercase hex, as both servers log it.
    pub fn id_hex(&self) -> String {
        hex_lower(&self.id())
    }

    /// Authorize signing the request whose digest is `request_digest`
    /// ([`issuance_request_digest`]) under `issuer_key_id` for `credits`.
    /// Deterministic: the same inputs always give the same authorization.
    pub fn authorize(
        &self,
        issuer_key_id: [u8; 32],
        credits: i64,
        request_digest: [u8; 32],
    ) -> Result<IssuanceAuthorization, AuthorizationError> {
        if credits <= 0 {
            return Err(AuthorizationError::Malformed);
        }
        let key_id = self.id();
        let tag = self
            .mac(&header(&key_id, &issuer_key_id, credits), &request_digest)
            .finalize()
            .into_bytes()
            .into();
        Ok(IssuanceAuthorization {
            key_id,
            issuer_key_id,
            credits,
            tag,
        })
    }

    /// The MAC over the domain label, the wire form's `header` and
    /// `request_digest`, ready to finalize or verify.
    fn mac(&self, header: &[u8], request_digest: &[u8; 32]) -> HmacSha256 {
        let mut mac = <HmacSha256 as KeyInit>::new_from_slice(&self.0)
            .expect("HMAC takes a key of any length");
        mac.update(MAC_LABEL);
        mac.update(header);
        mac.update(request_digest);
        mac
    }
}

impl std::fmt::Debug for AuthorizationKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AuthorizationKey({})", self.id_hex())
    }
}

/// The authorization keys a gateway honours. More than one only while the
/// key is rotated.
pub struct AuthorizationKeys(Vec<AuthorizationKey>);

impl AuthorizationKeys {
    /// Parse a whitespace-separated list of keys
    /// ([`crate::env::secret_list_entries`]), each 64 hex digits; an empty
    /// list is refused.
    pub fn parse(text: &str) -> Result<Self, InvalidKey> {
        let keys = crate::env::secret_list_entries(text)
            .map(AuthorizationKey::from_hex)
            .collect::<Result<Vec<_>, _>>()?;
        if keys.is_empty() {
            return Err(InvalidKey);
        }
        Ok(Self(keys))
    }

    /// The configured keys' ids, as lowercase hex.
    pub fn ids_hex(&self) -> Vec<String> {
        self.0.iter().map(AuthorizationKey::id_hex).collect()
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

impl From<AuthorizationKey> for AuthorizationKeys {
    /// The list holding only `key`.
    fn from(key: AuthorizationKey) -> Self {
        Self(vec![key])
    }
}

impl std::fmt::Debug for AuthorizationKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.0.iter()).finish()
    }
}

/// A key that is not 64 hex digits. Says nothing about the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidKey;

impl std::fmt::Display for InvalidKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expected a 32-byte key as 64 hex digits")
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

    fn key(fill: u8) -> AuthorizationKey {
        AuthorizationKey::from_bytes([fill; 32])
    }

    fn keys(fills: &[u8]) -> AuthorizationKeys {
        AuthorizationKeys::parse(
            &fills
                .iter()
                .map(|fill| hex_lower(&[*fill; 32]))
                .collect::<Vec<_>>()
                .join(" "),
        )
        .unwrap()
    }

    fn authorize(key: &AuthorizationKey, cbor: &[u8], credits: i64) -> IssuanceAuthorization {
        let digest = issuance_request_digest(cbor, credits, &hex_lower(&KEY_ID));
        key.authorize(KEY_ID, credits, digest).unwrap()
    }

    #[test]
    fn an_authorization_round_trips_its_wire_form_and_verifies() {
        let k = key(1);
        let auth = authorize(&k, b"request", 5_000);
        let wire = auth.encode();
        assert_eq!(URL_SAFE_NO_PAD.decode(&wire).unwrap().len(), ENCODED_LEN);
        let parsed = IssuanceAuthorization::decode(&wire).unwrap();
        assert_eq!(parsed, auth);
        assert_eq!(parsed.credits(), 5_000);
        assert_eq!(parsed.issuer_key_id(), KEY_ID);
        parsed.verify(&keys(&[1]), b"request").unwrap();
    }

    #[test]
    fn the_tag_is_hmac_sha256_over_the_label_the_fields_and_the_digest() {
        let k = key(1);
        let bytes = authorize(&k, b"request", 5_000).to_bytes();
        let mut mac = <HmacSha256 as KeyInit>::new_from_slice(&[1; 32]).unwrap();
        mac.update(MAC_LABEL);
        mac.update(&bytes[..TAG_AT]);
        mac.update(&issuance_request_digest(
            b"request",
            5_000,
            &hex_lower(&KEY_ID),
        ));
        assert_eq!(&mac.finalize().into_bytes()[..], &bytes[TAG_AT..]);
    }

    #[test]
    fn authorizing_is_deterministic() {
        let k = key(1);
        assert_eq!(authorize(&k, b"r", 1), authorize(&k, b"r", 1));
    }

    #[test]
    fn an_authorization_covers_only_its_own_request() {
        let auth = authorize(&key(1), b"request", 5_000);
        assert_eq!(
            auth.verify(&keys(&[1]), b"another request"),
            Err(AuthorizationError::BadTag)
        );
    }

    #[test]
    fn an_unknown_key_is_refused_and_rotation_accepts_either() {
        let auth = authorize(&key(1), b"r", 1);
        assert_eq!(
            auth.verify(&keys(&[2]), b"r"),
            Err(AuthorizationError::UnknownKey)
        );
        auth.verify(&keys(&[2, 1]), b"r").unwrap();
    }

    #[test]
    fn an_edited_key_id_amount_issuer_key_or_tag_does_not_verify() {
        let k = key(1);
        let auth = authorize(&k, b"r", 10);
        let bytes = auth.to_bytes();
        // The key id, the issuer key id, the amount's last byte, the tag.
        for (at, refusal) in [
            (1, AuthorizationError::UnknownKey),
            (20, AuthorizationError::BadTag),
            (48, AuthorizationError::BadTag),
            (ENCODED_LEN - 1, AuthorizationError::BadTag),
        ] {
            let mut edited = bytes.clone();
            edited[at] ^= 1;
            let edited = IssuanceAuthorization::from_bytes(&edited).unwrap();
            assert_eq!(edited.verify(&keys(&[1]), b"r"), Err(refusal), "byte {at}");
        }
    }

    #[test]
    fn a_tag_made_under_another_key_with_its_id_does_not_verify() {
        // Someone who knows only a key's id cannot make its tags.
        let mut bytes = authorize(&key(2), b"r", 10).to_bytes();
        bytes[1..1 + KEY_ID_LEN].copy_from_slice(&key(1).id());
        let forged = IssuanceAuthorization::from_bytes(&bytes).unwrap();
        assert_eq!(
            forged.verify(&keys(&[1]), b"r"),
            Err(AuthorizationError::BadTag)
        );
    }

    #[test]
    fn only_the_wire_form_parses() {
        let k = key(1);
        let bytes = authorize(&k, b"r", 10).to_bytes();
        assert!(IssuanceAuthorization::from_bytes(&bytes[1..]).is_err());
        let mut versioned = bytes.clone();
        versioned[0] = 2;
        assert!(IssuanceAuthorization::from_bytes(&versioned).is_err());
        let mut zero = bytes.clone();
        let at = 1 + KEY_ID_LEN + 32;
        zero[at..at + 8].copy_from_slice(&0i64.to_be_bytes());
        assert!(IssuanceAuthorization::from_bytes(&zero).is_err());
        assert!(IssuanceAuthorization::decode("not base64url!").is_err());
        assert!(IssuanceAuthorization::decode(&(URL_SAFE_NO_PAD.encode(&bytes) + "=")).is_err());
        assert!(k.authorize(KEY_ID, 0, [0; 32]).is_err());
    }

    #[test]
    fn key_lists_parse_strictly_and_ids_name_keys() {
        let (old, new) = (hex_lower(&[3; 32]), hex_lower(&[4; 32]));
        let len = |text: &str| AuthorizationKeys::parse(text).map(|keys| keys.len());
        assert_eq!(len(&format!(" {old} \n")).unwrap(), 1);
        assert_eq!(len(&format!("{old} {new}")).unwrap(), 2);
        assert!(len(&format!("{old},{new}")).is_err());
        assert!(len(&format!("{old}, {new}")).is_err());
        assert!(AuthorizationKeys::parse("").is_err());
        assert!(AuthorizationKeys::parse("abcd").is_err());
        assert!(AuthorizationKey::from_hex(&"0".repeat(63)).is_err());
        assert_eq!(
            AuthorizationKey::from_hex(&hex_lower(&[3; 32]))
                .unwrap()
                .id(),
            key(3).id()
        );
        assert_ne!(key(3).id(), key(4).id());
        assert_eq!(
            keys(&[3, 4]).ids_hex(),
            vec![key(3).id_hex(), key(4).id_hex()]
        );
        // Neither the key nor its hex ever reaches a debug line.
        let shown = format!("{:?}", keys(&[3]));
        assert!(!shown.contains(&hex_lower(&[3; 32])), "{shown}");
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
    fn an_issuance_request_is_read_only_up_to_its_bound() {
        let largest = vec![7u8; MAX_ISSUANCE_REQUEST_LEN];
        assert_eq!(
            decode_issuance_request(&URL_SAFE_NO_PAD.encode(&largest)),
            Some(largest.clone())
        );
        let over = vec![7u8; MAX_ISSUANCE_REQUEST_LEN + 1];
        assert_eq!(
            decode_issuance_request(&URL_SAFE_NO_PAD.encode(&over)),
            None
        );
        assert_eq!(decode_issuance_request(&"A".repeat(1 << 20)), None);
        assert_eq!(decode_issuance_request("not base64url!"), None);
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
