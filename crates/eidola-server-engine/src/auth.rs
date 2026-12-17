//! Caller authentication.
//!
//! A caller (the gateway, or whoever runs the node for their own use) authenticates with
//! a bearer token. The node's tokens are a secret delivered as `GATEWAY_TOKEN` (under the
//! environment's prefix): one token, or up to [`MAX_CALLER_TOKENS`] separated by
//! whitespace (`eidola_common::env::secret_list_entries`), which no token can contain.
//! Nothing else about them is configured: boot refuses to start when the variable lists
//! none, when any token is not of the token shape
//! (`eidola_common::engine_deployment::is_gateway_token`), or when one is listed twice,
//! and the node then accepts a bearer that equals any of them.
//!
//! Each token is a separately revocable credential. Rotating the gateway's token lists
//! the old and new ones while the gateway moves over, then drops the old one; a second
//! caller gets a token of its own, which removing it from the list revokes without
//! touching the gateway's. A change takes effect when the node restarts.
//!
//! Per request, the presented bearer's SHA-256 digest is compared in constant time with
//! the digest of every slot, held or not, with no early exit, so the comparison depends
//! neither on where a bearer differs from a token, nor on the presented length, which
//! token matched or how many are configured.
//!
//! This check is about money, not privacy: it keeps anyone but the callers the operator
//! chose (who bill) from spending the node's GPUs. No privacy property depends on who
//! can call the node, so no token is bound to the node's measurement: a measured binding
//! would hold the operator, who holds the tokens, to nothing a client can use, and would
//! make rotating one a new engine identity.

use eidola_common::engine_deployment::{
    GATEWAY_TOKEN_MAX_LEN, GATEWAY_TOKEN_MIN_LEN, is_gateway_token,
};
use sha2::{Digest, Sha256};
use subtle::{Choice, ConstantTimeEq};
use zeroize::Zeroize;

/// Most tokens a node accepts at once: enough for two callers each mid-rotation.
pub const MAX_CALLER_TOKENS: usize = 4;

/// The accepted tokens, held only as SHA-256 digests in a fixed number of slots.
pub struct CallerTokens {
    digests: [[u8; 32]; MAX_CALLER_TOKENS],
    /// `1` for a slot holding a token, `0` for an unused one.
    held: [u8; MAX_CALLER_TOKENS],
}

impl std::fmt::Debug for CallerTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CallerTokens(<redacted>)")
    }
}

impl Drop for CallerTokens {
    fn drop(&mut self) {
        self.digests.zeroize();
    }
}

impl CallerTokens {
    /// Holds the tokens listed in `value`, read from the variable `name`. The error
    /// names the variable, never a value.
    pub fn new(mut value: String, name: &str) -> Result<Self, String> {
        let result = Self::parse(&value, name);
        value.zeroize();
        result
    }

    fn parse(value: &str, name: &str) -> Result<Self, String> {
        let mut tokens = CallerTokens {
            digests: [[0; 32]; MAX_CALLER_TOKENS],
            held: [0; MAX_CALLER_TOKENS],
        };
        for (count, token) in eidola_common::env::secret_list_entries(value).enumerate() {
            if count == MAX_CALLER_TOKENS {
                return Err(format!("{name} lists more than {MAX_CALLER_TOKENS} tokens"));
            }
            if !is_gateway_token(token) {
                return Err(format!(
                    "{name} must be one to {MAX_CALLER_TOKENS} whitespace-separated tokens, each \
                     {GATEWAY_TOKEN_MIN_LEN} to {GATEWAY_TOKEN_MAX_LEN} visible ASCII characters"
                ));
            }
            let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
            if tokens.digests[..count].contains(&digest) {
                return Err(format!("{name} lists a token twice"));
            }
            tokens.digests[count] = digest;
            tokens.held[count] = 1;
        }
        if tokens.held[0] == 0 {
            return Err(format!("{name} lists no token"));
        }
        Ok(tokens)
    }

    /// Whether an `Authorization` header value is `Bearer <one of these tokens>`.
    pub fn accepts(&self, authorization: Option<&[u8]>) -> bool {
        let Some(value) = authorization else {
            return false;
        };
        let Some(presented) = value.strip_prefix(b"Bearer ") else {
            return false;
        };
        let digest: [u8; 32] = Sha256::digest(presented).into();
        let mut accepted = Choice::from(0);
        for (slot, &held) in self.digests.iter().zip(&self.held) {
            accepted |= digest.ct_eq(slot) & Choice::from(held);
        }
        bool::from(accepted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bearer(token: &str) -> Vec<u8> {
        format!("Bearer {token}").into_bytes()
    }

    #[test]
    fn accepts_only_the_token() {
        let t = CallerTokens::new("s3cret-gateway-token".into(), "GATEWAY_TOKEN").unwrap();
        assert!(t.accepts(Some(b"Bearer s3cret-gateway-token")));
        assert!(!t.accepts(Some(b"Bearer s3cret-gateway-token ")));
        assert!(!t.accepts(Some(b"Bearer other-gateway-token")));
        assert!(!t.accepts(Some(b"bearer s3cret-gateway-token")));
        assert!(!t.accepts(Some(b"s3cret-gateway-token")));
        assert!(!t.accepts(Some(b"Bearer ")));
        assert!(!t.accepts(None));
        assert_eq!(format!("{t:?}"), "CallerTokens(<redacted>)");
    }

    #[test]
    fn accepts_each_listed_token_and_nothing_else() {
        let listed = [
            "old-gateway-token-1",
            "new-gateway-token-2",
            "second-caller-tok3",
        ];
        let t = CallerTokens::new(listed.join(" "), "GATEWAY_TOKEN").unwrap();
        for token in listed {
            assert!(t.accepts(Some(&bearer(token))), "{token}");
        }
        assert!(!t.accepts(Some(&bearer(&listed.join(" ")))));
        assert!(!t.accepts(Some(&bearer("removed-gateway-tok0"))));

        // Dropping a token from the list revokes it and only it.
        let t = CallerTokens::new(listed[1..].join(" "), "GATEWAY_TOKEN").unwrap();
        assert!(!t.accepts(Some(&bearer(listed[0]))));
        assert!(t.accepts(Some(&bearer(listed[1]))));
        assert!(t.accepts(Some(&bearer(listed[2]))));
    }

    #[test]
    fn holds_at_most_the_bounded_count() {
        let tokens: Vec<String> = (0..=MAX_CALLER_TOKENS)
            .map(|i| format!("caller-token-number-{i}"))
            .collect();
        let t = CallerTokens::new(tokens[..MAX_CALLER_TOKENS].join(" "), "GATEWAY_TOKEN").unwrap();
        for token in &tokens[..MAX_CALLER_TOKENS] {
            assert!(t.accepts(Some(&bearer(token))), "{token}");
        }
        let e = CallerTokens::new(tokens.join(" "), "ENGINE_GATEWAY_TOKEN").unwrap_err();
        assert!(e.starts_with("ENGINE_GATEWAY_TOKEN lists more than"), "{e}");
        assert!(
            !tokens.iter().any(|token| e.contains(token.as_str())),
            "{e}"
        );
    }

    /// Any run of whitespace separates tokens, so a secret may hold one per line.
    #[test]
    fn any_whitespace_separates_tokens() {
        let t = CallerTokens::new(
            " old-gateway-token-1\nnew-gateway-token-2\t second-caller-tok3\n".into(),
            "GATEWAY_TOKEN",
        )
        .unwrap();
        assert!(t.accepts(Some(&bearer("old-gateway-token-1"))));
        assert!(t.accepts(Some(&bearer("new-gateway-token-2"))));
        assert!(t.accepts(Some(&bearer("second-caller-tok3"))));
        assert!(!t.accepts(Some(&bearer(" old-gateway-token-1"))));
    }

    /// A comma is an ordinary token character, never a separator.
    #[test]
    fn a_token_may_contain_a_comma() {
        let token = "first-half-of-token,second-half-of-token";
        let t = CallerTokens::new(token.into(), "GATEWAY_TOKEN").unwrap();
        assert!(t.accepts(Some(&bearer(token))));
        for half in token.split(',') {
            assert!(!t.accepts(Some(&bearer(half))), "{half}");
        }
    }

    #[test]
    fn refuses_a_malformed_list_without_echoing() {
        let good = "s3cret-gateway-token";
        for bad in [
            "short".to_string(),
            "has a space-in-it".to_string(),
            "non-ascii-tøken-xx".to_string(),
            format!("{good} short"),
            format!("{good} non-ascii-tøken-xx"),
        ] {
            let e = CallerTokens::new(bad.clone(), "ENGINE_GATEWAY_TOKEN").unwrap_err();
            assert!(
                e.starts_with("ENGINE_GATEWAY_TOKEN must be"),
                "{bad:?}: {e}"
            );
            assert!(!e.contains(good) && !e.contains("short"), "{e}");
        }
        for empty in [" ", " \n\t"] {
            let e = CallerTokens::new(empty.into(), "ENGINE_GATEWAY_TOKEN").unwrap_err();
            assert_eq!(e, "ENGINE_GATEWAY_TOKEN lists no token");
        }
    }

    #[test]
    fn refuses_a_token_listed_twice_without_echoing() {
        let token = "s3cret-gateway-token";
        let e = CallerTokens::new(
            format!("{token} other-gateway-token {token}"),
            "GATEWAY_TOKEN",
        )
        .unwrap_err();
        assert_eq!(e, "GATEWAY_TOKEN lists a token twice");
    }
}
