//! `POST /v1/account/credentials`: debit an account for an issuance and
//! authorize the gateway to sign it.
//!
//! The issuer key lives only in the gateway. This server decides whether the
//! account may have the credential (terms, closure, balance), debits it, and
//! returns an issuance authorization (`eidola_common::issuance_authorization`)
//! the client relays with its blinded request to the gateway's
//! `POST /v1/credentials/issue`. The authorization covers the request's digest,
//! so it signs nothing but the commitment the client sent here.
//!
//! What is stored is what was debited for (the digest, the issuer key and the
//! amount), never the authorization: every answer, the first and each retry,
//! is authorized afresh from it under the key this server holds then, so a
//! rotated authorization key strands no issuance already paid for.

use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anonymous_credits::p384::{IssuanceRequest, Params, Scalar, credit_to_scalar};
use axum::Json;
use axum::extract::State;
use eidola_billing::issuance::{self, IssuanceKeyState, IssuanceRecord, StoredIssuance};
use eidola_common::issuance_authorization::{
    AuthorizationKey, decode_hex_32, decode_issuance_request, issuance_request_digest,
};
use eidola_common::spend_credentials::{ACT_L, DOMAIN_SEPARATOR};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use utoipa::ToSchema;
use uuid::Uuid;

use crate::AppState;
use crate::auth::BasicAuth;
use crate::db;
use crate::error::{ErrorResponse, ServerError};
use crate::telemetry::metrics::{self, IssuanceOutcome};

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
    /// A retry may be answered with a different one (made under a rotated
    /// key); each covers the same request, key and amount.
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
    key: &AuthorizationKey,
    stored: StoredIssuance,
    digest: &[u8; 32],
    outcome: &mut IssuanceOutcome,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    if stored.request_digest.as_slice() != digest.as_slice() {
        *outcome = IssuanceOutcome::Mismatch;
        return Err(ServerError::Conflict {
            message: "this idempotency key was already used for a different issuance request"
                .to_string(),
        });
    }
    *outcome = IssuanceOutcome::Replayed;
    answer(
        key,
        digest,
        stored.issuer_key_id,
        stored.credits,
        stored.issuance_id,
    )
}

/// The answer for an issuance debited for: an authorization under `key` of
/// the request whose digest is `digest`, for `credits` under the issuer key
/// `issuer_key_id`.
fn answer(
    key: &AuthorizationKey,
    digest: &[u8; 32],
    issuer_key_id: String,
    credits: i64,
    issuance_id: Uuid,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    // An issuer key's id is the hex SHA-256 the schema holds it to.
    let issuer_key = decode_hex_32(&issuer_key_id)
        .ok_or_else(|| ServerError::Internal("issuer key id is not 32 bytes of hex".into()))?;
    let authorization = key
        .authorize(issuer_key, credits, *digest)
        .map_err(|_| ServerError::Internal("issuance authorization failed".into()))?;
    Ok(Json(IssueCredentialsResponse {
        authorization: authorization.encode(),
        issuer_key_id,
        credits,
        issuance_id: issuance_id.to_string(),
    }))
}

/// This deployment's issuance parameters, derived from its domain separator
/// ([`DOMAIN_SEPARATOR`]): built once per process, when [`AppState::new`]
/// forces them, and shared by every check.
pub fn params() -> &'static Params {
    static PARAMS: LazyLock<Params> = LazyLock::new(|| {
        Params::from_domain_separator(DOMAIN_SEPARATOR)
            .expect("the deployment's domain separator is well formed")
    });
    &PARAMS
}

/// Whether the gateway would sign `request` for `credits` under this
/// deployment's parameters: exactly the checks its signing makes first
/// (`IssuanceRequest::verify`), none of which depends on the issuer's key.
fn gateway_would_sign(request: &IssuanceRequest, credits: Scalar) -> bool {
    request.verify::<ACT_L>(params(), credits).is_ok()
}

/// The refusal of an issuance under a key stored with another deployment's
/// domain separator: the gateway refuses to load such a key, so it would
/// never sign under it.
fn foreign_key() -> ServerError {
    ServerError::Internal("the named issuer key is not under this deployment's parameters".into())
}

/// How many issuance proofs may wait for a thread, per thread.
pub const QUEUED_PER_THREAD: usize = 4;

/// The longest a proof check waits for a thread before it is refused.
pub const CHECK_WAIT: Duration = Duration::from_secs(2);

/// Where issuance proofs are checked ([`gateway_would_sign`]), and how many
/// at once.
///
/// A check is P-384 work done before anything is debited, for any
/// authenticated account whatever its balance. So it runs on a blocking
/// thread, not on the async workers that serve every other request, at most
/// `threads` at once and behind a bounded queue. Past the queue, or past
/// [`CHECK_WAIT`] waiting, a request is refused for load
/// ([`ServerError::Overloaded`]) before anything is debited, and its client
/// keeps the issuance pending and asks again.
#[derive(Clone)]
pub struct ProofChecks {
    /// One permit per check running.
    running: Arc<Semaphore>,
    /// One permit per check admitted, running or waiting.
    admitted: Arc<Semaphore>,
    wait: Duration,
}

impl Default for ProofChecks {
    /// Half this machine's parallelism, and at least one: the async workers
    /// keep the rest whatever proofs arrive.
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        Self::new(NonZeroUsize::new(cores / 2).unwrap_or(NonZeroUsize::MIN))
    }
}

impl ProofChecks {
    /// Check on at most `threads` threads at once.
    pub fn new(threads: NonZeroUsize) -> Self {
        Self::with_wait(threads, CHECK_WAIT)
    }

    /// [`ProofChecks::new`], waiting `wait` for a thread rather than
    /// [`CHECK_WAIT`].
    pub fn with_wait(threads: NonZeroUsize, wait: Duration) -> Self {
        let threads = threads.get();
        Self {
            running: Arc::new(Semaphore::new(threads)),
            admitted: Arc::new(Semaphore::new(threads * (1 + QUEUED_PER_THREAD))),
            wait,
        }
    }

    /// Run `check` on a blocking thread once one is free: refused when the
    /// queue is full, or when no thread frees within the wait. Admission is
    /// held until `check` returns, even if the caller has gone.
    pub async fn check<T: Send + 'static>(
        &self,
        check: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, ServerError> {
        let Ok(admitted) = self.admitted.clone().try_acquire_owned() else {
            return Err(overloaded());
        };
        let running =
            match tokio::time::timeout(self.wait, self.running.clone().acquire_owned()).await {
                Ok(Ok(running)) => running,
                _ => return Err(overloaded()),
            };
        tokio::task::spawn_blocking(move || {
            let _permits = (admitted, running);
            check()
        })
        .await
        .map_err(|_| ServerError::Internal("an issuance proof check did not complete".into()))
    }
}

fn overloaded() -> ServerError {
    ServerError::Overloaded("too many issuance requests are being checked; try again".into())
}

/// `POST /v1/account/credentials` — debit for and authorize an issuance.
///
/// Idempotent per `(account, idempotency_key)`: the first request debits and
/// stores the issuance in one transaction, and a retry with the same key and
/// request is authorized again from what was stored, so a response lost on
/// the way back costs nothing. A stored issuance is answered before the terms gate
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
        (status = 200, description = "Issuance authorized, or an earlier attempt under the same idempotency key authorized again", body = IssueCredentialsResponse),
        (status = 400, description = "Invalid request, including an issuance request the gateway would not sign", body = ErrorResponse),
        (status = 401, description = "Invalid credentials", body = ErrorResponse),
        (status = 402, description = "Insufficient credit balance", body = ErrorResponse),
        (status = 409, description = "The idempotency key was used for a different request, the named issuer key has stopped issuing, or the account is closing or closed; no new debit can occur under this key", body = ErrorResponse),
        (status = 428, description = "Terms acceptance required", body = ErrorResponse),
        (status = 503, description = "Credential issuance not configured, the named issuer key is not the current issuing key yet, or the service is at capacity checking issuance requests (with `Retry-After`); nothing was debited, try again", body = ErrorResponse, headers(("Retry-After" = u32, description = "Seconds to wait before trying again, sent when the service refused for load"))),
    )
)]
pub async fn issue_credentials(
    BasicAuth(account_id): BasicAuth,
    State(state): State<AppState>,
    Json(request): Json<IssueCredentialsRequest>,
) -> Result<Json<IssueCredentialsResponse>, ServerError> {
    // Counted, never logged: a timestamped line per issuance could be matched
    // by time against the anonymous spends that follow.
    let mut outcome = IssuanceOutcome::Invalid;
    let result = issue(&state, account_id, request, &mut outcome).await;
    metrics::credential_issuance(outcome);
    // Only the attempt that debited; a replay debits nothing.
    if let (Ok(Json(issued)), IssuanceOutcome::Issued) = (&result, outcome) {
        metrics::credential_debited(issued.credits);
    }
    result
}

/// [`issue_credentials`] for one authenticated request, setting `outcome` to
/// the label its answer is counted under.
async fn issue(
    state: &AppState,
    account_id: Uuid,
    request: IssueCredentialsRequest,
    outcome: &mut IssuanceOutcome,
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
    // The same bound and decoding the gateway applies.
    let issuance_cbor = decode_issuance_request(&request.issuance_request).ok_or_else(|| {
        ServerError::BadRequest {
            message: "issuance_request is not a bounded base64url string".to_string(),
        }
    })?;
    let issuance_request =
        IssuanceRequest::from_cbor(&issuance_cbor).map_err(|_| ServerError::BadRequest {
            message: "invalid CBOR issuance request".to_string(),
        })?;
    let credit_scalar = credit_to_scalar::<ACT_L>(request.credits as u128).map_err(|_| {
        ServerError::BadRequest {
            message: "invalid credit amount".to_string(),
        }
    })?;

    // Every answer, a retry's too, carries an authorization made now.
    let Some(authorization_key) = state.issuance_key.as_ref() else {
        *outcome = IssuanceOutcome::Unconfigured;
        return Err(ServerError::ServiceUnavailable(
            "credential issuance is not configured".to_string(),
        ));
    };

    let digest = issuance_request_digest(&issuance_cbor, request.credits, &request.issuer_key_id);
    *outcome = IssuanceOutcome::Failed;

    // The lookups before the proof check share one connection, and the terms
    // gate and the debit after it another, so none is held while the proof is
    // checked. Each statement still commits on its own, and one that fails is
    // answered with its error, never sent again.
    let client = db::checkout(&state.db_pool).await?;

    // A retry of an issuance already paid for is authorized again from what
    // was stored, whatever has changed since: the terms in force, the current
    // key.
    if let Some(stored) =
        issuance::find_credential_issuance(&client, account_id, &idempotency_key).await?
    {
        return replay(authorization_key, stored, &digest, outcome);
    }

    // The client verifies the credential against the key it named and refuses
    // any other, so authorizing under a key that is not issuing would debit
    // for a credential it never stores. Decided under the account lock, on the
    // database clock `record_credential_issuance` debits on: a key that has
    // stopped issuing there can never again be debited for, which makes the
    // `409` final for the client and a retry arriving after its stored
    // authorization was pruned safe.
    match issuance::resolve_issuance_key(
        &client,
        account_id,
        &idempotency_key,
        &request.issuer_key_id,
    )
    .await?
    {
        IssuanceKeyState::Stored(stored) => {
            return replay(authorization_key, stored, &digest, outcome);
        }
        IssuanceKeyState::Retired => {
            *outcome = IssuanceOutcome::KeyRetired;
            return Err(key_retired());
        }
        IssuanceKeyState::Pending => {
            *outcome = IssuanceOutcome::KeyPending;
            return Err(key_pending());
        }
        IssuanceKeyState::Issuing => {}
    }

    // A request the gateway would refuse to sign is never debited for: its
    // refusal comes after the debit, and nothing could then complete it.
    let domain_separator = db::issuer_key_domain_separator(&client, &request.issuer_key_id)
        .await?
        .ok_or_else(|| ServerError::Internal("an issuing key has no row".into()))?;
    drop(client);
    if domain_separator != DOMAIN_SEPARATOR {
        return Err(foreign_key());
    }
    let would_sign = state
        .proof_checks
        .check(move || gateway_would_sign(&issuance_request, credit_scalar))
        .await
        .inspect_err(|e| {
            if matches!(e, ServerError::Overloaded(_)) {
                *outcome = IssuanceOutcome::Overloaded;
            }
        })?;
    if !would_sign {
        *outcome = IssuanceOutcome::Invalid;
        return Err(ServerError::BadRequest {
            message: "the issuance request's proof does not verify".to_string(),
        });
    }

    // Conversion is a gated operation: the account must have accepted the
    // currently required documents (a no-op when the gate is off). After the
    // key check, so a retry under a retired key is answered with the final
    // refusal whatever the terms in force.
    let client = db::checkout(&state.db_pool).await?;
    crate::account::ensure_terms_accepted(&client, account_id)
        .await
        .inspect_err(|e| {
            if matches!(e, ServerError::TermsAcceptanceRequired { .. }) {
                *outcome = IssuanceOutcome::TermsRequired;
            }
        })?;

    // The decision that debits, under the account lock: an attempt under the
    // same idempotency key that committed meanwhile is found here, and
    // authorized again instead of debited a second time.
    let issuance_id = match issuance::record_credential_issuance(
        &client,
        account_id,
        &idempotency_key,
        &digest,
        &request.issuer_key_id,
        request.credits,
    )
    .await?
    {
        IssuanceRecord::Issued { issuance_id } => issuance_id,
        IssuanceRecord::Stored(stored) => {
            return replay(authorization_key, stored, &digest, outcome);
        }
        IssuanceRecord::Retired => {
            *outcome = IssuanceOutcome::KeyRetired;
            return Err(key_retired());
        }
        IssuanceRecord::Pending => {
            *outcome = IssuanceOutcome::KeyPending;
            return Err(key_pending());
        }
        IssuanceRecord::Closed => {
            *outcome = IssuanceOutcome::Closed;
            return Err(ServerError::Conflict {
                message: "account is closing or closed".into(),
            });
        }
        IssuanceRecord::Insufficient => {
            *outcome = IssuanceOutcome::Insufficient;
            return Err(ServerError::PaymentRequired {
                message: "insufficient balance".to_string(),
            });
        }
    };

    *outcome = IssuanceOutcome::Issued;
    answer(
        authorization_key,
        &digest,
        request.issuer_key_id,
        request.credits,
        issuance_id,
    )
}

/// Periodic pruning check interval: 1 hour, plus up to five minutes of jitter.
const PRUNE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);
const PRUNE_JITTER_SECS: u64 = 300;

/// Heap blocks one pruning batch walks: about 2.4 MiB of the issuance table,
/// so one batch's transaction, and the WAL it writes, stay small however
/// large the cohort a key retires with. Each issuance deleted takes its
/// allocations with it, so a block costs several times a nullifier block.
const PRUNE_BATCH_BLOCKS: std::num::NonZeroU32 = std::num::NonZeroU32::new(300).unwrap();

/// Pause between pruning batches, spreading a pass's writes out.
const PRUNE_BATCH_PAUSE: std::time::Duration = std::time::Duration::from_millis(100);

/// The retention past a key's `accept_until` stored issuances are kept for:
/// the deadline the gateway prunes the key's nullifiers on.
pub const RETENTION_PAST_ACCEPT: std::time::Duration =
    std::time::Duration::from_secs(eidola_common::issuer_calendar::RETENTION_PAST_ACCEPT_SECS);

/// Prune stored issuances once their key can be used for nothing: a
/// credential signed from one could no longer be spent, and a retry arriving
/// after pruning is refused by the key check before anything is debited.
pub fn spawn_issuance_pruning(pool: deadpool_postgres::Pool) {
    use rand_core::Rng;
    tokio::spawn(async move {
        loop {
            let jitter = anonymous_credits::OsRng.next_u64() % PRUNE_JITTER_SECS;
            tokio::time::sleep(PRUNE_INTERVAL + std::time::Duration::from_secs(jitter)).await;
            match issuance::prune_retired_issuances(
                &pool,
                RETENTION_PAST_ACCEPT,
                PRUNE_BATCH_BLOCKS,
                PRUNE_BATCH_PAUSE,
            )
            .await
            {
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

    /// **Proof checks are bounded and refuse promptly past their bound.**
    /// With the one thread busy and its queue full, the next check is
    /// refused at once; those queued past the wait are refused when it ends;
    /// and every permit comes back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn proof_checks_are_bounded_and_refused_promptly() {
        use std::sync::mpsc;
        use std::time::Instant;

        let wait = Duration::from_millis(300);
        let checks = ProofChecks::with_wait(NonZeroUsize::MIN, wait);
        let (started, on_start) = mpsc::channel();
        let (release, on_release) = mpsc::channel::<()>();
        let running = tokio::spawn({
            let checks = checks.clone();
            async move {
                checks
                    .check(move || {
                        started.send(()).unwrap();
                        on_release.recv().unwrap();
                    })
                    .await
            }
        });
        tokio::task::spawn_blocking(move || on_start.recv().unwrap())
            .await
            .unwrap();

        let queued: Vec<_> = (0..QUEUED_PER_THREAD)
            .map(|i| {
                let checks = checks.clone();
                tokio::spawn(async move { checks.check(move || i).await })
            })
            .collect();
        let until = Instant::now() + Duration::from_secs(10);
        while checks.admitted.available_permits() > 0 {
            assert!(Instant::now() < until, "the queue never filled");
            tokio::task::yield_now().await;
        }

        let at = Instant::now();
        assert!(matches!(
            checks.check(|| ()).await,
            Err(ServerError::Overloaded(_))
        ));
        assert!(at.elapsed() < wait / 2, "{:?}", at.elapsed());
        for queued in queued {
            assert!(matches!(
                queued.await.unwrap(),
                Err(ServerError::Overloaded(_))
            ));
        }

        release.send(()).unwrap();
        running.await.unwrap().unwrap();
        assert_eq!(checks.running.available_permits(), 1);
        assert_eq!(checks.admitted.available_permits(), 1 + QUEUED_PER_THREAD);
        assert_eq!(checks.check(|| 7).await.unwrap(), 7);
    }

    /// A refusal for load is a `503` that says when to ask again, which the
    /// client keeps pending.
    #[test]
    fn a_refusal_for_load_says_when_to_ask_again() {
        use axum::response::IntoResponse;
        let response = overloaded().into_response();
        assert_eq!(
            response.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            response.headers()[axum::http::header::RETRY_AFTER],
            crate::error::RETRY_AFTER_SECS.to_string().as_str()
        );
    }

    /// The check runs whole: a request whose proof verifies under the
    /// deployment's parameters is one the gateway would sign, and one under
    /// other parameters is not.
    #[tokio::test]
    async fn a_proof_is_checked_off_the_async_workers() {
        use anonymous_credits::p384::PreIssuance;
        let other = Params::new("eidola", "test", "dev", "2");
        let request = PreIssuance::random(anonymous_credits::OsRng)
            .request(params(), anonymous_credits::OsRng);
        let foreign =
            PreIssuance::random(anonymous_credits::OsRng).request(&other, anonymous_credits::OsRng);
        let credits = credit_to_scalar::<ACT_L>(100).unwrap();
        let checks = ProofChecks::default();
        for (request, expected) in [(request, true), (foreign, false)] {
            let would_sign = checks
                .check(move || gateway_would_sign(&request, credits))
                .await
                .unwrap();
            assert_eq!(would_sign, expected);
        }
    }

    /// **The check is the gateway's signing, short of the signature.** For
    /// every amount and every request, honest or not, the check answers
    /// exactly as an issuer key signing it would.
    #[test]
    fn the_check_is_exactly_whether_a_key_would_sign() {
        use anonymous_credits::p384::{PreIssuance, PrivateKey};
        let issuer = PrivateKey::random(anonymous_credits::OsRng);
        let honest = PreIssuance::random(anonymous_credits::OsRng)
            .request(params(), anonymous_credits::OsRng);
        let other = Params::new("eidola", "test", "dev", "2");
        let foreign =
            PreIssuance::random(anonymous_credits::OsRng).request(&other, anonymous_credits::OsRng);
        let max = (1u128 << ACT_L) - 1;
        for request in [honest, foreign] {
            for credits in [0, 1, 100, max, max + 1] {
                let credits = credit_to_scalar::<128>(credits).unwrap();
                let signs = issuer
                    .issue::<ACT_L>(
                        params(),
                        &request,
                        credits,
                        Scalar::ONE,
                        anonymous_credits::OsRng,
                    )
                    .is_ok();
                assert_eq!(gateway_would_sign(&request, credits), signs);
            }
        }
    }
}
