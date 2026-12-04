//! `POST /v1/account/credentials`: debit an account for an issuance and
//! authorize the gateway to sign it.
//!
//! The issuer key lives only in the gateway. This server decides whether the
//! account may have the credential (terms, closure, balance), debits it, and
//! returns an issuance authorization (`eidola_common::issuance_authorization`)
//! the client relays with its blinded request to the gateway's
//! `POST /v1/credentials/issue`. The authorization covers the request's digest,
//! so it signs nothing but the commitment the client sent here.

use anonymous_credit_tokens::{IssuanceRequest, credit_to_scalar};
use axum::Json;
use axum::extract::State;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::issuance_authorization::{IssuanceAuthorization, issuance_request_digest};
use eidola_common::spend_credentials::ACT_L;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use uuid::Uuid;

use crate::AppState;
use crate::auth::BasicAuth;
use crate::db::{self, IssuanceKeyState, IssuanceRecord, StoredIssuance};
use crate::error::{ErrorResponse, ServerError};

/// Request body for `POST /v1/account/credentials`.
#[derive(Deserialize, ToSchema)]
pub struct IssueCredentialsRequest {
    /// Base64url-encoded CBOR `IssuanceRequest`.
    pub issuance_request: String,
    /// Number of credits to issue.
    pub credits: i64,
    /// 64 lowercase hex digits (32 random bytes) the client chose for this
    /// issuance and kept before sending it. A retry under the same key and the
    /// same request receives the authorization the first attempt was given,
    /// with no second debit; the same key with any other request is refused
    /// (`409`).
    pub idempotency_key: String,
    /// The issuer key the client expects to be signed under: the current
    /// issuing key it read from the gateway's `GET /v1/keys`. Refused (`409`)
    /// before any debit when it has stopped issuing, so a credential is never
    /// paid for under a key the client would not accept.
    pub issuer_key_id: String,
}

/// Response for `POST /v1/account/credentials`.
#[derive(Serialize, ToSchema)]
pub struct IssueCredentialsResponse {
    /// The issuance authorization (unpadded base64url): relay it with the
    /// same `issuance_request` to the gateway's `POST /v1/credentials/issue`.
    pub authorization: String,
    /// Issuer key identifier: hex-encoded SHA-256(pkI_serialized).
    pub issuer_key_id: String,
    /// Number of credits authorized.
    pub credits: i64,
    /// Stable identity of this issuance and all ledger allocations funding it.
    pub issuance_id: String,
}

/// Length in bytes of an issuance idempotency key.
pub const IDEMPOTENCY_KEY_BYTES: usize = 32;

/// An idempotency key from its wire form: exactly 64 lowercase hex digits.
fn decode_idempotency_key(text: &str) -> Option<[u8; IDEMPOTENCY_KEY_BYTES]> {
    if text.len() != IDEMPOTENCY_KEY_BYTES * 2
        || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    let mut out = [0u8; IDEMPOTENCY_KEY_BYTES];
    hex::decode_to_slice(text, &mut out).ok()?;
    Some(out)
}

/// The refusal of an issuance whose named key has stopped issuing, decided
/// under the account lock on the database clock: nothing was or will be
/// debited under its idempotency key.
fn key_retired() -> ServerError {
    ServerError::Conflict {
        message: "the named issuer key has stopped issuing".to_string(),
    }
}

fn key_pending() -> ServerError {
    ServerError::ServiceUnavailable(
        "the named issuer key is not the current issuing key yet".into(),
    )
}

/// [`answer_stored`], setting `outcome` to `replayed`, or to `mismatch` when
/// the idempotency key was used for another request.
fn replay(
    stored: StoredIssuance,
    digest: &[u8; 32],
    outcome: &mut &'static str,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    let answer = answer_stored(stored, digest);
    *outcome = if answer.is_ok() {
        "replayed"
    } else {
        "mismatch"
    };
    answer
}

/// The authorization stored under the request's idempotency key, or the
/// refusal when it answered a different request.
fn answer_stored(
    stored: StoredIssuance,
    digest: &[u8; 32],
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    if stored.request_digest.as_slice() != digest.as_slice() {
        return Err(ServerError::Conflict {
            message: "this idempotency key was already used for a different issuance request"
                .to_string(),
        });
    }
    let authorization = IssuanceAuthorization::from_bytes(&stored.issuance_authorization)
        .map_err(|_| ServerError::Internal("stored issuance authorization is malformed".into()))?;
    Ok(Json(IssueCredentialsResponse {
        authorization: authorization.encode(),
        issuer_key_id: stored.issuer_key_id,
        credits: stored.credits,
        issuance_id: stored.issuance_id.to_string(),
    }))
}

/// `POST /v1/account/credentials` — debit for and authorize an issuance.
///
/// Idempotent per `(account, idempotency_key)`: the first request debits and
/// stores the authorization in one transaction, and a retry with the same key
/// and request is answered from what was stored, so a response lost on the
/// way back costs nothing. A stored issuance is answered before the terms gate
/// and the key check, because it was already paid for. A named key that has
/// stopped issuing is refused with `409`, and one that does not issue yet with
/// `503`, both decided under the account lock on the database clock.
#[utoipa::path(
    post,
    path = "/v1/account/credentials",
    tag = "Linked",
    request_body = IssueCredentialsRequest,
    security(("basic" = [])),
    responses(
        (status = 200, description = "Issuance authorized, or the stored authorization of an earlier attempt under the same idempotency key", body = IssueCredentialsResponse),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 401, description = "Invalid credentials", body = ErrorResponse),
        (status = 402, description = "Insufficient credit balance", body = ErrorResponse),
        (status = 409, description = "The idempotency key was used for a different request, the named issuer key has stopped issuing, or the account is closing or closed; no new debit can occur under this key", body = ErrorResponse),
        (status = 428, description = "Terms acceptance required", body = ErrorResponse),
        (status = 503, description = "Credential issuance not configured, or the named issuer key is not the current issuing key yet; try again", body = ErrorResponse),
    )
)]
pub async fn issue_credentials(
    BasicAuth(account_id): BasicAuth,
    State(state): State<AppState>,
    Json(request): Json<IssueCredentialsRequest>,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    // Counted, never logged: a timestamped line per issuance could be matched
    // by time against the anonymous spends that follow.
    let mut outcome = "invalid";
    let result = issue(&state, account_id, request, &mut outcome).await;
    crate::telemetry::metrics::credential_issuance(outcome);
    result
}

/// [`issue_credentials`] for one authenticated request, setting `outcome` to
/// the label its answer is counted under.
async fn issue(
    state: &AppState,
    account_id: Uuid,
    request: IssueCredentialsRequest,
    outcome: &mut &'static str,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    if request.credits <= 0 {
        return Err(ServerError::BadRequest {
            message: "credits must be greater than 0".to_string(),
        });
    }
    // Decode errors say only what the wire form is, never anything about the
    // value presented.
    let idempotency_key = decode_idempotency_key(&request.idempotency_key).ok_or_else(|| {
        ServerError::BadRequest {
            message: format!(
                "idempotency_key must be {} lowercase hex digits",
                IDEMPOTENCY_KEY_BYTES * 2
            ),
        }
    })?;
    let issuance_cbor = URL_SAFE_NO_PAD
        .decode(&request.issuance_request)
        .map_err(|_| ServerError::BadRequest {
            message: "invalid base64 in issuance_request".to_string(),
        })?;
    // What the gateway will parse and sign: a request it would refuse is
    // never debited for.
    IssuanceRequest::from_cbor(&issuance_cbor).map_err(|_| ServerError::BadRequest {
        message: "invalid CBOR issuance request".to_string(),
    })?;
    credit_to_scalar::<ACT_L>(request.credits as u128).map_err(|_| ServerError::BadRequest {
        message: "invalid credit amount".to_string(),
    })?;

    let digest = issuance_request_digest(&issuance_cbor, request.credits, &request.issuer_key_id);
    *outcome = "failed";

    // A retry of an issuance already paid for is answered from what was
    // stored, whatever has changed since: the terms in force, the current key.
    if let Some(stored) =
        db::find_credential_issuance(&state.db_pool, account_id, &idempotency_key).await?
    {
        return replay(stored, &digest, outcome);
    }

    // The client verifies the credential against the key it named and refuses
    // any other, so authorizing under a key that is not issuing would debit
    // for a credential it never stores. Decided under the account lock, on the
    // database clock `record_credential_issuance` debits on: a key that has
    // stopped issuing there can never again be debited for, which makes the
    // `409` final for the client and a retry arriving after its stored
    // authorization was pruned safe.
    match db::resolve_issuance_key(
        &state.db_pool,
        account_id,
        &idempotency_key,
        &request.issuer_key_id,
    )
    .await?
    {
        IssuanceKeyState::Stored(stored) => return replay(stored, &digest, outcome),
        IssuanceKeyState::Retired => {
            *outcome = "key_retired";
            return Err(key_retired());
        }
        IssuanceKeyState::Pending => {
            *outcome = "key_pending";
            return Err(key_pending());
        }
        IssuanceKeyState::Issuing => {}
    }

    // Conversion is a gated operation: the account must have accepted the
    // currently required documents (a no-op when the gate is off). After the
    // key check, so a retry under a retired key is answered with the final
    // refusal whatever the terms in force.
    crate::account::ensure_terms_accepted(state, account_id)
        .await
        .inspect_err(|e| {
            if matches!(e, ServerError::TermsAcceptanceRequired { .. }) {
                *outcome = "terms_required";
            }
        })?;

    let Some(authorization_key) = state.issuance_key.as_ref() else {
        *outcome = "unconfigured";
        return Err(ServerError::ServiceUnavailable(
            "credential issuance is not configured".to_string(),
        ));
    };
    // An issuing key's id is the hex SHA-256 the schema holds it to.
    let key_id = eidola_common::issuance_authorization::decode_hex_32(&request.issuer_key_id)
        .ok_or_else(|| ServerError::Internal("issuer key id is not 32 bytes of hex".into()))?;
    let authorization = authorization_key
        .authorize(key_id, request.credits, digest)
        .map_err(|_| ServerError::Internal("issuance authorization failed".into()))?;

    // The decision that debits, under the account lock: an attempt under the
    // same key that committed meanwhile is found here, and its authorization
    // returned instead of a second debit.
    let issuance_id = match db::record_credential_issuance(
        &state.db_pool,
        account_id,
        &idempotency_key,
        &digest,
        &request.issuer_key_id,
        request.credits,
        &authorization.to_bytes(),
    )
    .await?
    {
        IssuanceRecord::Issued { issuance_id } => issuance_id,
        IssuanceRecord::Stored(stored) => return replay(stored, &digest, outcome),
        IssuanceRecord::Retired => {
            *outcome = "key_retired";
            return Err(key_retired());
        }
        IssuanceRecord::Pending => {
            *outcome = "key_pending";
            return Err(key_pending());
        }
        IssuanceRecord::Closed => {
            *outcome = "closed";
            return Err(ServerError::Conflict {
                message: "account is closing or closed".into(),
            });
        }
        IssuanceRecord::Insufficient => {
            *outcome = "insufficient";
            return Err(ServerError::PaymentRequired {
                message: "insufficient balance".to_string(),
            });
        }
    };

    *outcome = "issued";
    Ok(Json(IssueCredentialsResponse {
        authorization: authorization.encode(),
        issuer_key_id: request.issuer_key_id,
        credits: request.credits,
        issuance_id: issuance_id.to_string(),
    }))
}

/// Periodic pruning check interval: 1 hour, plus up to five minutes of jitter.
const PRUNE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);
const PRUNE_JITTER_SECS: u64 = 300;

/// The retention past a key's `accept_until` stored issuances are kept for:
/// the deadline the gateway prunes the key's nullifiers on.
pub const RETENTION_PAST_ACCEPT: std::time::Duration =
    std::time::Duration::from_secs(eidola_common::issuer_calendar::RETENTION_PAST_ACCEPT_SECS);

/// Prune stored issuances once their key can be used for nothing: a
/// credential signed from one could no longer be spent, and a retry arriving
/// after pruning is refused by the key check before anything is debited.
pub fn spawn_issuance_pruning(pool: deadpool_postgres::Pool) {
    use rand_core::RngCore;
    tokio::spawn(async move {
        loop {
            let jitter = rand_core::OsRng.next_u64() % PRUNE_JITTER_SECS;
            tokio::time::sleep(PRUNE_INTERVAL + std::time::Duration::from_secs(jitter)).await;
            match db::prune_expired_issuances(&pool, RETENTION_PAST_ACCEPT).await {
                Ok(0) => {}
                Ok(n) => tracing::info!("pruned {n} stored issuance(s) of retired issuer keys"),
                Err(e) => tracing::warn!("issuance pruning failed: {e}"),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_idempotency_key_has_exactly_one_wire_form() {
        let key = "ab".repeat(32);
        assert_eq!(decode_idempotency_key(&key), Some([0xab; 32]));
        assert_eq!(decode_idempotency_key(&key.to_uppercase()), None);
        assert_eq!(decode_idempotency_key(&key[2..]), None);
        assert_eq!(decode_idempotency_key(&format!("{key}00")), None);
        assert_eq!(decode_idempotency_key(&"zz".repeat(32)), None);
    }
}
