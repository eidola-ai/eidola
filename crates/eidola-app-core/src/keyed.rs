//! The body of a request sent under a prefix-cache key, whose key is **claimed
//! at the moment the transport first asks for the body's bytes** — after the
//! connection is open, TLS is up and the peer's attestation has passed, which
//! is when anything in the body can first be observed.
//!
//! That is the one invariant the rotation rule needs: **a key is judged at the
//! instant it becomes observable.** Judged earlier — when the request was
//! prepared or built — a slow connection, a slow attestation, or a process
//! suspended in between could carry a key past its idle TTL or maximum age
//! before anyone saw it. And the claim stamps the lineage's use only then, so
//! a request whose connection never opened (DNS, refused, a failed handshake
//! or attestation) never asks for its body, claims nothing, and leaves the
//! lineage's idle clock where it was; one that asked may have been delivered,
//! and is counted at that instant.
//!
//! Which key the claim's answer puts here, and what that does to the client
//! carrying the request, is [`crate::client_pool::ClientPool::key_to_send`].

use std::future::Future;
use std::ops::Range;

use serde_json::Value;

use crate::prefix_cache::CacheKey;

/// The request member that carries the key.
const CACHE_KEY_MEMBER: &str = "cache_key";

/// What a keyed request body carries in its `cache_key` member until the
/// transport starts writing it: a well-formed key (32 zero bytes) of exactly a
/// real key's length, so the body's length — and its `Content-Length` — is
/// fixed before the key is chosen. Never sent.
pub(crate) const CACHE_KEY_PLACEHOLDER: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

/// A keyed body's bytes, complete but for the key.
pub(crate) struct KeyedBody {
    bytes: Vec<u8>,
    key_at: Range<usize>,
}

impl KeyedBody {
    /// `body` as [`crate::wire_body`] would write it, with its `cache_key`
    /// member written first, so where the key goes is known by construction
    /// whatever the other members hold.
    pub(crate) fn new(body: &Value, padding: crate::Padding) -> Self {
        let mut bytes = format!("{{\"{CACHE_KEY_MEMBER}\":\"").into_bytes();
        let key_at = bytes.len()..bytes.len() + CACHE_KEY_PLACEHOLDER.len();
        bytes.extend_from_slice(CACHE_KEY_PLACEHOLDER.as_bytes());
        bytes.push(b'"');
        let members = body.as_object().expect("a request body is an object");
        for (name, value) in members.iter().filter(|(name, _)| *name != CACHE_KEY_MEMBER) {
            bytes.push(b',');
            serde_json::to_writer(&mut bytes, name).expect("a JSON string serializes");
            bytes.push(b':');
            serde_json::to_writer(&mut bytes, value).expect("a JSON value serializes");
        }
        bytes.push(b'}');
        Self {
            bytes: padding.pad(bytes),
            key_at,
        }
    }

    /// The transport body, one chunk of the returned length, whose key is
    /// what `claim` answers when the transport first asks for it. A claim
    /// that fails fails the request.
    pub(crate) fn claimed_by(
        self,
        claim: impl Future<Output = Result<CacheKey, std::io::Error>>
        + tinfoil_verifier::pipe::MaybeSend
        + 'static,
    ) -> (crate::transport::Body, usize) {
        let Self { mut bytes, key_at } = self;
        let len = bytes.len();
        let chunk = async move {
            let key = claim.await?;
            bytes[key_at].copy_from_slice(key.as_str().as_bytes());
            Ok::<_, std::io::Error>(bytes::Bytes::from(bytes))
        };
        (crate::transport::deferred_body(chunk), len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Padding;

    /// The bytes are the ones the unkeyed writer gives the same value, and
    /// the slot is the member itself, whatever a message or another member
    /// holds.
    #[test]
    fn the_key_goes_in_the_member_and_every_other_byte_is_the_bodys() {
        let member = format!("\"cache_key\":\"{CACHE_KEY_PLACEHOLDER}\"");
        let body = serde_json::json!({
            "cache_key": CACHE_KEY_PLACEHOLDER,
            "model": "m",
            "messages": [{"role": "user", "content": format!("{member} \u{1F512}\n")}],
            "stream": true,
            "tools": [{"cache_key": CACHE_KEY_PLACEHOLDER}],
        });
        for padding in [Padding::None, Padding::Gateway, Padding::Node] {
            let KeyedBody { mut bytes, key_at } = KeyedBody::new(&body, padding);
            assert_eq!(bytes, crate::wire_body(&body, padding));
            bytes[key_at].fill(b'k');
            let mut expected = body.clone();
            expected["cache_key"] = "k".repeat(CACHE_KEY_PLACEHOLDER.len()).into();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), expected);
        }
    }
}
