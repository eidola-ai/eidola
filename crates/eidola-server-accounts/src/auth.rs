//! Account authentication: HTTP Basic, the username the account UUID and the
//! password the secret returned at account creation.
//!
//! The secret is 32 random bytes the server generated, so it needs no
//! password hash: SHA-256 of it is as hard to invert as the secret is to
//! guess, and costs nothing to check. (A memory-hard hash on every request is
//! what an unauthenticated caller could make this server spend.) The stored
//! digest is compared in constant time.

use axum::extract::FromRequestParts;
use axum::http::header::AUTHORIZATION;
use axum::http::request::Parts;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use rand_core::Rng;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::AppState;
use crate::error::ServerError;

/// Length of an account secret, in bytes, before encoding.
pub const SECRET_BYTES: usize = 32;

/// A fresh account secret, as returned to the client (unpadded base64url).
pub fn new_secret() -> String {
    let mut bytes = [0u8; SECRET_BYTES];
    anonymous_credits::OsRng.fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

/// What `account.secret_hash` stores for `secret`: SHA-256 of its UTF-8
/// bytes, as 64 lowercase hex digits.
pub fn hash_secret(secret: &str) -> String {
    hex::encode(Sha256::digest(secret.as_bytes()))
}

/// Whether `secret` is the one `stored` was made from, in constant time.
pub fn secret_matches(secret: &str, stored: &str) -> bool {
    let Ok(stored) = hex::decode(stored) else {
        return false;
    };
    let presented = Sha256::digest(secret.as_bytes());
    stored.len() == presented.len() && bool::from(presented.as_slice().ct_eq(&stored))
}

/// Axum extractor that authenticates an account by HTTP Basic auth.
pub struct BasicAuth(pub uuid::Uuid);

fn refused(message: &str) -> ServerError {
    ServerError::Unauthorized {
        message: message.to_string(),
    }
}

impl FromRequestParts<AppState> for BasicAuth {
    type Rejection = ServerError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let header = parts
            .headers
            .get(AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| refused("missing authorization header"))?;
        let encoded = header
            .strip_prefix("Basic ")
            .ok_or_else(|| refused("expected Basic auth"))?;
        let decoded = STANDARD
            .decode(encoded)
            .map_err(|_| refused("invalid base64 in authorization header"))?;
        let decoded = String::from_utf8(decoded)
            .map_err(|_| refused("invalid utf-8 in authorization header"))?;
        let (account_id, secret) = decoded
            .split_once(':')
            .ok_or_else(|| refused("invalid Basic auth format"))?;
        let account_id =
            uuid::Uuid::parse_str(account_id).map_err(|_| refused("invalid account_id"))?;

        let account = crate::db::get_account_by_id(&state.db_pool, account_id)
            .await
            .map_err(|e| match e {
                ServerError::NotFound { .. } => refused("invalid credentials"),
                other => other,
            })?;
        if !secret_matches(secret, &account.secret_hash) {
            return Err(refused("invalid credentials"));
        }
        Ok(BasicAuth(account_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_matches_only_its_own_hash() {
        let secret = new_secret();
        assert_eq!(URL_SAFE_NO_PAD.decode(&secret).unwrap().len(), SECRET_BYTES);
        let stored = hash_secret(&secret);
        assert_eq!(stored.len(), 64);
        assert!(secret_matches(&secret, &stored));
        assert!(!secret_matches(&new_secret(), &stored));
        assert!(!secret_matches(&secret, "not hex"));
        assert!(!secret_matches(&secret, &stored[..62]));
    }

    #[test]
    fn the_stored_hash_is_plain_sha256() {
        // The schema documents the column as SHA-256 hex; a support tool or a
        // test fixture writes it the same way.
        assert_eq!(
            hash_secret("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
