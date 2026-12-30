//! Top-level HTTP handlers: health, models, the account service's location,
//! chat completions.

use std::time::{Duration, Instant, SystemTime};

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request, State};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::pricing::{self, Prompt, TokenPricing};
use eidola_common::spend_credentials::partial_returns;
use opentelemetry::KeyValue;
use serde::de::DeserializeOwned;
use tokio::sync::mpsc;
use tracing::error;

use crate::AppState;
use crate::auth::{ActSpend, AuthContext, AuthMethod};
use crate::backend::{BackendStreamEvent, ResolvedModel};
use crate::credentials::{self, KeyUse, RecordedSpend, RefundStage, SignedRefund, VerifiedSpend};
use crate::engine_trust::protocol::ValidatedRequest;
use crate::error::ServerError;
use crate::padding::{self, Cadence, StreamEvent};
use crate::response::{
    EidolaStreamMetadata, RefundInfo, build_privacy_metadata, build_verification_metadata,
};
use crate::types::{
    CachedPrefixMember, ChatCompletionChunk, ChatCompletionRequest, ErrorResponse, Model,
    ModelsResponse, Usage,
};

/// Legacy liveness check. Use `/health/live` for new deployments.
#[utoipa::path(
    get,
    path = "/health",
    tag = "Public",
    responses(
        (status = 200, description = "Gateway is responsive", body = Object, example = json!({"status": "ok"}))
    )
)]
pub async fn health() -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(serde_json::json!({"status": "ok"})),
    )
}

/// The gateway can respond to HTTP requests.
#[utoipa::path(
    get,
    path = "/health/live",
    tag = "Public",
    responses(
        (status = 200, description = "Gateway is responsive", body = String, content_type = "text/plain", example = "ok")
    )
)]
pub async fn live() -> impl IntoResponse {
    ([(header::CACHE_CONTROL, "no-store")], "ok")
}

/// The gateway has started, and can reach PostgreSQL, which has had the
/// schema migration this build needs.
/// Engine availability is tracked separately for each model.
#[utoipa::path(
    get,
    path = "/health/ready",
    tag = "Public",
    responses(
        (status = 200, description = "Ready for traffic", body = String, content_type = "text/plain", example = "ok"),
        (status = 503, description = "Unavailable", body = String, content_type = "text/plain", example = "unavailable")
    )
)]
pub async fn ready(State(state): State<AppState>) -> impl IntoResponse {
    // A query of its own, so readiness holds whatever the pool's recycling
    // policy checks when it hands out a pooled connection.
    let check = tokio::time::timeout(Duration::from_secs(2), async {
        let client = crate::db::checkout(&state.db_pool).await.ok()?;
        eidola_postgres::has_migration(&client, crate::db::SCHEMA_MIGRATION)
            .await
            .ok()
    })
    .await
    .ok()
    .flatten();
    if let Some(current) = check {
        state.schema_seen(current);
    }
    let (status, body) = match check {
        Some(true) => (StatusCode::OK, "ok"),
        _ => (StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    };
    (status, [(header::CACHE_CONTROL, "no-store")], body)
}

/// Response for `GET /v1/accounts`.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct AccountsResponse {
    /// The account service's origin (no trailing slash): accounts, terms,
    /// purchases, balances, and the authorization a credential issuance is
    /// relayed with.
    #[schema(example = "https://accounts.eidola.ai")]
    pub base_url: String,
}

/// Where the account service is.
///
/// The gateway serves nothing tied to an account. A client reaches the
/// account service at the origin published here, under the same attested
/// connection it trusts this gateway's answers over.
#[utoipa::path(
    get,
    path = "/v1/accounts",
    tag = "Public",
    responses(
        (status = 200, description = "The account service's origin", body = AccountsResponse),
        (status = 503, description = "This deployment names no account service", body = ErrorResponse)
    )
)]
pub async fn accounts(
    State(state): State<AppState>,
) -> Result<Json<AccountsResponse>, ServerError> {
    state
        .accounts_base_url
        .clone()
        .map(|base_url| Json(AccountsResponse { base_url }))
        .ok_or_else(|| ServerError::ServiceUnavailable("no account service is configured".into()))
}

/// List available models.
///
/// One entry per weights hash, with its tags, source, per-file manifest,
/// lifecycle and the engine deployments that serve it (`docs/model-identity.md`),
/// and whether an engine for it is taking traffic as the list is answered
/// (`availability`). Every model this build serves and has not retired is
/// listed, available or not, so a reference to it keeps resolving; a request
/// for an unavailable one is refused as unavailable and charged the request
/// fee, so a client should not send one. Availability is advisory: it can
/// change between this answer and a request.
#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "Public",
    responses(
        (status = 200, description = "List of available models", body = ModelsResponse)
    )
)]
pub async fn list_models(State(state): State<AppState>) -> impl IntoResponse {
    let listed = state.catalog.list(|sha256| {
        state
            .engines
            .as_ref()
            .is_some_and(|engines| engines.serving(sha256))
    });
    // Availability is live state: no cache may answer for this process.
    ([(header::CACHE_CONTROL, "no-store")], Json(listed))
}

// ---------------------------------------------------------------------------
// Billing helpers
// ---------------------------------------------------------------------------

/// Extract the shared pricing contract's inputs from a request and compute
/// its chargeable prompt tokens.
///
/// The walk itself is [`eidola_common::prompt_charge`] — the single
/// implementation the client calls too, which is what makes "both sides
/// compute the same function of the same request" structural rather than a
/// convention two crates maintain in parallel. The only server-side work is
/// handing it the request's `messages` and `tools` arrays as JSON.
///
/// The `to_value` conversion is deliberate and cheap in context: this runs
/// two or three times per chat completion, against a request the server
/// already fully re-serializes to forward upstream, on the far side of an
/// LLM call. Reconstructing the walk over the typed struct to avoid it would
/// reintroduce exactly the drift the consolidation removed.
pub(crate) fn chargeable_prompt_tokens_for(request: &ChatCompletionRequest) -> u64 {
    let Ok(value) = serde_json::to_value(request) else {
        // Unreachable in practice (the request was deserialized from JSON and
        // every field is serializable). Falling back to the message count
        // alone keeps the constants' floor rather than charging nothing.
        return eidola_common::chargeable_prompt_tokens(0, request.messages.len() as u64);
    };
    let messages = value
        .get("messages")
        .and_then(|m| m.as_array())
        .map(|m| m.as_slice())
        .unwrap_or(&[]);
    let tools = value
        .get("tools")
        .and_then(|t| t.as_array())
        .map(Vec::as_slice);
    eidola_common::prompt_charge(messages, tools).chargeable_prompt_tokens()
}

/// The effective completion-token ceiling for a request: its
/// `max_completion_tokens`, falling back to the model's declared
/// `max_output_tokens`, and to its context length only for a row that
/// declares none.
///
/// A request that reaches pricing never has the field absent when its model
/// declares a ceiling: `chat_completions` writes the declared ceiling into a
/// request that named none ([`ValidatedRequest::default_completion_ceiling`]),
/// so the node is asked for exactly what was priced. The fallbacks keep this
/// total for any caller.
pub(crate) fn effective_max_completion(request: &ChatCompletionRequest, model: &Model) -> u64 {
    request
        .max_completion_tokens
        .map(|t| t as u64)
        .or(model.max_output_tokens)
        .unwrap_or(model.context_length)
}

/// Refuse a request asking for more completion than the model's declared
/// ceiling.
///
/// **Refused, not clamped.** The client sized its hold on what it sent, and
/// the hold, the server's pre-flight minimum and the settlement cap are all
/// the same function of that request; quietly lowering the field would
/// answer a different request from the one priced and leave the caller
/// unable to tell why its answer stopped short. A refusal after the
/// nullifier is recorded is charged the request fee, as every validation
/// refusal is, and is padded like every other response. With the ceiling
/// written into a request that named none, every accepted request's
/// completion side is the declared ceiling at most, whoever the client is.
fn check_completion_ceiling(
    request: &ChatCompletionRequest,
    model: &Model,
) -> Result<(), ServerError> {
    match (request.max_completion_tokens, model.max_output_tokens) {
        (Some(asked), Some(declared)) if u64::from(asked) > declared => {
            Err(ServerError::BadRequest {
                message: "max_completion_tokens exceeds this model's max_output_tokens".to_string(),
            })
        }
        _ => Ok(()),
    }
}

/// How a request's prompt to `model` is priced: by its declared cached prefix
/// when it carries one (refused before pricing when its limit is past the
/// model's window, [`check_declared_prompt`]), otherwise by the byte
/// contract's chargeable tokens capped at the model's window
/// (`eidola_common::pricing::Prompt::counted`, the client's function too).
pub(crate) fn priced_prompt(request: &ChatCompletionRequest, model: &Model) -> Prompt {
    match request.cached_prefix {
        Some(CachedPrefixMember(prefix)) => Prompt::Declared {
            cached_tokens: u64::from(prefix.cached_tokens),
            new_tokens: u64::from(prefix.new_tokens),
        },
        None => Prompt::counted(chargeable_prompt_tokens_for(request), model.context_length),
    }
}

/// Everything a request's price is a function of, fixed from the request and
/// its model before it is dispatched: the hold, every charge it can settle at,
/// and nothing an engine reports about its cache.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestPrice {
    /// A model priced per request: its flat price in credits.
    per_request: Option<u128>,
    rates: Option<TokenPricing>,
    prompt: Prompt,
    max_completion: u64,
}

impl RequestPrice {
    /// The price of `request` to `model`.
    pub(crate) fn of(request: &ChatCompletionRequest, model: &Model) -> Self {
        let prompt = priced_prompt(request, model);
        Self {
            per_request: model
                .pricing
                .per_request
                .as_ref()
                .map(|p| (p.value as u128).div_ceil(p.scale_factor as u128)),
            rates: model.pricing.token_pricing(),
            prompt,
            max_completion: effective_max_completion(request, model),
        }
    }

    /// The hold: the most the request can cost, which the client presents
    /// exactly (`eidola_common::pricing::TokenPricing::hold` / `request_hold`). `None`
    /// for a declared prompt to a model that sells no cached rate, which
    /// cannot be priced.
    pub(crate) fn hold(&self) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.hold(self.prompt, self.max_completion),
        }
    }

    /// The charge for `prompt_tokens` and `completion_tokens` as reported,
    /// clamped to the request's bounds, with rates selected by the capped
    /// reported prompt count (`eidola_common::pricing::TokenPricing::charge`).
    fn charge(&self, prompt_tokens: u64, completion_tokens: u64) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.charge(
                self.prompt,
                self.max_completion,
                prompt_tokens,
                completion_tokens,
            ),
        }
    }

    /// An admitted stream with no usage count pays the maximum prompt-only
    /// candidate; a flat-priced request pays its flat price and fee.
    fn unreported_prompt_charge(&self) -> Option<u128> {
        match self.per_request {
            Some(flat) => Some(pricing::request_hold(flat)),
            None => self.rates?.hold(self.prompt, 0),
        }
    }

    /// The tokens a declared prompt prices at the cached rate.
    fn declared_cached_tokens(&self) -> Option<u64> {
        match self.prompt {
            Prompt::Declared { cached_tokens, .. } => Some(cached_tokens),
            Prompt::Counted { .. } => None,
        }
    }
}

/// What a request that ended early costs: the fee, the prompt and the output
/// the engine had generated by the last chunk the gateway received from it,
/// priced and clamped like any usage; before any count arrived, the maximum
/// prompt-only hold across reachable tiers, since the engine has begun on
/// the prompt. No unreported output is charged. `hold` stands in for a
/// price that cannot be computed, which validation has already refused.
///
/// **Generated, not delivered.** The count is the engine's running one, which
/// rides on every delta chunk the gateway receives; it covers output still in
/// the gateway's buffers toward a client that has gone, the chunks queued
/// between the relay and the handler included (`read_queued_counts`). A
/// client cannot make output it caused free by leaving: the engine is
/// released at once, and what it produced up to then is charged. What the
/// engine produced after the last chunk the relay handed over (at most the
/// steps in flight before the cancel reaches it) is not counted: the
/// gateway's count is the one it can vouch for.
pub(crate) fn early_cost(usage: Option<&Usage>, price: &RequestPrice, hold: u128) -> u128 {
    match usage {
        Some(u) => price.charge(u64::from(u.prompt_tokens), u64::from(u.completion_tokens)),
        None => price.unreported_prompt_charge(),
    }
    .unwrap_or(hold)
    .min(hold)
}

/// What a completed request costs: its usage priced and clamped to the
/// contract (`eidola_common::pricing::TokenPricing::charge`), or the whole hold when
/// the upstream reported no usage.
///
/// Only `prompt_tokens` and `completion_tokens` are read: what the engine
/// reports about its prefix cache (`prompt_tokens_details.cached_tokens`) is
/// never an input, nor its reasoning breakdown
/// (`completion_tokens_details.reasoning_tokens`, part of `completion_tokens`
/// and forwarded to the client as reported). A declared prompt is priced by
/// its declaration.
pub(crate) fn settled_cost(usage: Option<&Usage>, price: &RequestPrice, hold: u128) -> u128 {
    usage
        .and_then(|u| price.charge(u64::from(u.prompt_tokens), u64::from(u.completion_tokens)))
        .unwrap_or(hold)
        .min(hold)
}

/// Send a request to the engines that serve its model, as a stream.
async fn dispatch_stream(
    state: &AppState,
    request: &ValidatedRequest,
) -> Result<mpsc::Receiver<Result<BackendStreamEvent, ServerError>>, ServerError> {
    engines(state)?.send_stream(request).await
}

/// The engine router. Every catalog row is pinned, and a gateway pinning any
/// model starts with a router unless its deployment supplies no
/// `ENGINE_TOKEN`; without one nothing can be routed, and the request is
/// refused as unavailable.
fn engines(state: &AppState) -> Result<&crate::engine_router::EngineRouter, ServerError> {
    state.engines.as_ref().ok_or_else(|| {
        ServerError::ServiceUnavailable("no engine is available for this model".to_string())
    })
}

/// Issue a refund token, returning `refund_credits` to the client.
///
/// `refund_credits` is the number of credits to return (i.e., the `t` parameter
/// in the ACT spec — the resulting token will have `c - s + t` credits).
///
/// The refund token is also stored in the nullifier row, sealed under the
/// client's refund recovery key (`ActSpend::refund_key`), so the client can recover
/// it via `POST /v1/credentials/refund` if the response is lost.
///
/// The refund is signed under the spent credential's own key
/// (`credentials::sign_refund` takes the key from `act`, and nothing else).
pub(crate) async fn issue_refund_async(
    state: &AppState,
    spend: &RecordedSpend,
    refund_credits: u128,
) -> Result<RefundInfo, ServerError> {
    // Signed off the async workers, as a paid verification: never refused,
    // and ahead of any unpaid one waiting (`verification::ProofVerifier::paid`).
    let key = {
        let cache = state.credential_key_cache.read().await;
        credentials::spent_key(&cache, &spend.act, SystemTime::now())?
    };
    // The spend as presented, so that a verification still queued keeps
    // nothing of the request alive.
    let signing = spend.act.clone();
    let (refund_cbor, key_id) = state
        .proof_verifier
        .paid(move || credentials::sign_refund_under(&key, &signing, refund_credits))
        .await??;

    // Best-effort store in DB for client recovery, sealed under the client's
    // key: the token carries the refund amount, and Postgres is outside the
    // enclave. Failure here is not fatal — the refund is still returned in the
    // response. Counted, not logged: a spend's refund is a per-request event
    // on the anonymous path.
    if credentials::store_sealed_refund(state, spend, &key_id, &refund_cbor)
        .await
        .is_err()
    {
        crate::telemetry::metrics::REFUND_STORE_FAILURES.add(1, &[]);
    }

    Ok(RefundInfo {
        refund: URL_SAFE_NO_PAD.encode(&refund_cbor),
        issuer_key_id: key_id,
    })
}

/// The longest this gateway lets a paid request run: a request still running
/// then is ended, and settled as a request that ended early. A resource bound
/// on the gateway's own work (an engine slot, a connection, a task), not part
/// of the payment contract: whether a provisional refund is final is decided
/// by whether a request is still being served (`credentials::LiveSpends`),
/// not by the clock. Thirty minutes is far past any completion a catalogued
/// model's declared ceiling allows at the engine's speed, so only a stalled
/// request or a client that will not read reaches it.
pub(crate) const MAX_REQUEST_DURATION: Duration = Duration::from_secs(30 * 60);

/// How long past its deadline (or, for a stream cut off there, past the cut)
/// a stream offers its terminal metadata to a client that is not reading: the
/// refund is already stored, so this bounds only how long the task waits to
/// hand it over in band, on every ending.
const DEADLINE_DELIVERY_GRACE: Duration = Duration::from_secs(5);

/// How long a stream's client may take nothing at all before the stream is
/// ended as if it had gone.
///
/// The client-facing stream writes a frame every tick (50 ms) while its
/// client reads, so this is a client, and every buffer between it and this
/// server, that has accepted nothing for that long. A client that stops
/// reading but keeps its connection open would otherwise hold its engine's
/// admission slot to the request's deadline, at the price of what was
/// generated before the backpressure reached the engine: a few cheap requests
/// could hold every slot. A minute is long past a reader's hiccups (TCP
/// retransmissions, a brief loss of signal); the cost of a shorter one is a
/// paused reader's answer cut off, settled on what was generated like any
/// early ending.
pub(crate) const CLIENT_STALL_LIMIT: Duration = Duration::from_secs(60);

/// The answer to a request ended at its deadline
/// ([`MAX_REQUEST_DURATION`] after its nullifier was recorded).
fn request_deadline_error() -> ServerError {
    ServerError::Backend {
        status: 504,
        error_type: "timeout".to_string(),
        message: "the request reached its deadline and was ended".to_string(),
    }
}

/// The answer to a request ended because the gateway is shutting down.
fn request_shutdown_error() -> ServerError {
    ServerError::ServiceUnavailable(
        "the gateway is shutting down and ended the request".to_string(),
    )
}

/// When a paid request is ended if it has not ended by itself: at its
/// deadline, or sooner, when the gateway shutting down ends every request it
/// still serves (`credentials::LiveSpends::drain`). Either way it is settled
/// as the request it was at that moment: ended early on what was generated,
/// or, before its engine answered, as [`open_upstream`] settles a request its
/// deadline ends.
#[derive(Clone)]
pub(crate) struct RequestLimit {
    deadline: tokio::time::Instant,
    live: std::sync::Arc<credentials::LiveSpends>,
}

impl RequestLimit {
    /// The limit of a request served by `state`, `duration` from now.
    fn from_now(state: &AppState, duration: Duration) -> Self {
        Self {
            deadline: tokio::time::Instant::now() + duration,
            live: state.live_spends.clone(),
        }
    }

    /// Why the request is to end, if it is already.
    fn passed(&self) -> Option<EarlyEnding> {
        if tokio::time::Instant::now() >= self.deadline {
            Some(EarlyEnding::Deadline)
        } else if self.live.is_ending() {
            Some(EarlyEnding::Shutdown)
        } else {
            None
        }
    }

    /// Resolves when the request is to end, saying why.
    async fn reached(&self) -> EarlyEnding {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(self.deadline) => EarlyEnding::Deadline,
            () = self.live.ending() => EarlyEnding::Shutdown,
        }
    }
}

/// The fixed class of the error a refund-bearing response answers
/// (`ServerError::label`), carried on the response for the request counter.
#[derive(Debug, Clone, Copy)]
struct RefusalLabel(&'static str);

/// Build an HTTP error response that carries a request's refunds, one per
/// input in input order.
fn error_response_with_refunds(
    error: &ServerError,
    refunds: Vec<RefundInfo>,
) -> axum::response::Response {
    let status = error.status_code();
    let mut body = error.to_error_response();
    body.refunds = refunds
        .into_iter()
        .map(|r| serde_json::to_value(r).unwrap())
        .collect();
    let mut response = (status, Json(body)).into_response();
    response
        .extensions_mut()
        .insert(RefusalLabel(error.label()));
    response
}

/// The inputs of one paid request, in the order it presented them.
#[derive(Clone)]
pub(crate) struct PaidInputs(Vec<RecordedSpend>);

impl PaidInputs {
    /// The request's hold: the sum of its shares, already checked not to
    /// overflow ([`check_presented_spends`]).
    fn hold(&self) -> u128 {
        self.0.iter().map(|spend| spend.share).sum()
    }
}

/// Settle a request charged `charge` across its inputs: the charge, clamped
/// to the hold, is consumed in input order
/// (`eidola_common::spend_credentials::partial_returns`), and each input's
/// refund is signed under its own key and stored over its own provisional
/// refund. A charge of nothing returns every share whole; a charge of the
/// hold returns nothing but each credential's untouched balance `c − s`.
///
/// An input whose refund cannot be signed is retried alone with `t = 0`,
/// which still returns its untouched balance; its partial return never moves
/// to another input, which would cross keys. The refunds come back in input
/// order, or none at all if any input's could not be signed even at `t = 0`:
/// `refunds[i]` answers input `i`, so a gap is never closed up. Every refund
/// that was signed is stored, and the client recovers each input by its own
/// nullifier.
pub(crate) async fn settle_inputs(
    state: &AppState,
    inputs: &PaidInputs,
    charge: u128,
) -> Vec<RefundInfo> {
    let shares: Vec<u128> = inputs.0.iter().map(|spend| spend.share).collect();
    let returns = partial_returns(&shares, charge.min(inputs.hold()))
        .unwrap_or_else(|| vec![0; shares.len()]);
    let mut refunds = Vec::with_capacity(shares.len());
    let mut complete = true;
    let count = |outcome: &'static str| {
        crate::telemetry::metrics::CREDENTIAL_REFUNDS.add(1, &[KeyValue::new("outcome", outcome)]);
    };
    for (spend, t) in inputs.0.iter().zip(returns) {
        match issue_refund_async(state, spend, t).await {
            Ok(info) => {
                count("issued");
                refunds.push(info);
            }
            // No amount in the log: `t` is a function of the prompt's
            // chargeable bytes and the upstream's token counts, the same
            // content-derived quantity the `PaymentRequired` redaction keeps
            // out of logs.
            Err(e) if t > 0 => {
                error!("CRITICAL: failed to issue refund: {e}, retrying with zero");
                match issue_refund_async(state, spend, 0).await {
                    Ok(info) => {
                        count("zero_fallback");
                        refunds.push(info);
                    }
                    Err(e2) => {
                        error!("CRITICAL: failed to issue fallback zero refund: {e2}");
                        count("failed");
                        complete = false;
                    }
                }
            }
            Err(e) => {
                error!("CRITICAL: failed to issue zero refund: {e}");
                count("failed");
                complete = false;
            }
        }
    }
    if complete { refunds } else { Vec::new() }
}

// ---------------------------------------------------------------------------
// Chat completions
// ---------------------------------------------------------------------------

/// The cheap checks of one presented spend, before any proof is verified:
/// the challenge digest, the key it names (loaded, and still accepting
/// spends), the proof's request context against that key's, and a share of
/// at least one credit, which it returns (`credentials::presented_share`).
async fn check_spend_statics(state: &AppState, act: &ActSpend) -> Result<u128, ServerError> {
    let master_key = &state.credential_master_key;

    // Verify the challenge_digest matches our expected TokenChallenge.
    let expected_digest = credentials::compute_challenge_digest();
    if act.challenge_digest != expected_digest {
        return Err(ServerError::Unauthorized {
            message: "invalid challenge_digest in token".to_string(),
        });
    }

    // Ensure the issuer key is loaded into the cache and still accepting
    // spends. The deadline is checked again once the proof is verified,
    // before the nullifier is recorded.
    credentials::load_key(
        &state.credential_key_cache,
        master_key,
        &state.db_pool,
        &act.issuer_key_hash,
        KeyUse::Spend,
    )
    .await?;

    // Verify the spend proof's request_context matches what we expect.
    {
        let cache = state.credential_key_cache.read().await;
        let key = credentials::usable_key(
            &cache,
            &act.issuer_key_hash,
            KeyUse::Spend,
            SystemTime::now(),
        )?;
        credentials::check_presented_context(key, act)?;
    }

    credentials::presented_share(act)
}

/// The key each spend names, shared out of the cache, while it still
/// accepts spends.
async fn spending_keys(
    state: &AppState,
    acts: impl IntoIterator<Item = &ActSpend>,
) -> Result<Vec<std::sync::Arc<credentials::DecryptedIssuerKey>>, ServerError> {
    let cache = state.credential_key_cache.read().await;
    let now = SystemTime::now();
    acts.into_iter()
        .map(|act| {
            credentials::usable_key(&cache, &act.issuer_key_hash, KeyUse::Spend, now).cloned()
        })
        .collect()
}

/// Every presented spend of a request, checked and verified, before anything
/// is recorded: the cheap checks for every input first ([`check_spend_statics`],
/// the hold's sum, distinct nullifiers), then each proof, stopping at the
/// first that does not verify. Returns them in input order, each with its
/// share and the `t = 0` refund its verification signed (its provisional
/// refund).
///
/// **Verification.** The proofs are verified in one unpaid admission
/// (`verification::ProofVerifier::unpaid`), off the async workers, under
/// keys shared out of the cache, whose deadlines are checked again once
/// they are verified. The `t = 0` refund each verification signs is stored
/// with its nullifier, so a crash before settlement costs the spend its hold
/// and never the credential's untouched balance; the refund signed at
/// settlement verifies the proof once more, since the ACT crate verifies only
/// as part of signing a refund for a fixed amount, and this request's amount
/// is not known until its response is settled (`credentials::verify_and_refund`).
///
/// **Distinct nullifiers, per key.** Two inputs with one nullifier are two
/// spends of one credential instance, which ACT lets a client produce (with
/// different shares) and which is exactly the fork nullifiers exist to stop;
/// the whole request is refused. The atomic insert would refuse it too.
pub(crate) async fn check_presented_spends(
    state: &AppState,
    acts: Vec<ActSpend>,
) -> Result<Vec<VerifiedSpend>, ServerError> {
    let mut shares = Vec::with_capacity(acts.len());
    for act in &acts {
        shares.push(check_spend_statics(state, act).await?);
    }
    if eidola_common::spend_credentials::hold(&shares).is_none() {
        return Err(ServerError::BadRequest {
            message: "the shares of this request overflow".to_string(),
        });
    }
    for (i, act) in acts.iter().enumerate() {
        let repeated = acts[i + 1..].iter().any(|other| {
            other.issuer_key_hash == act.issuer_key_hash
                && other.spend_proof.nullifier().to_bytes()
                    == act.spend_proof.nullifier().to_bytes()
        });
        if repeated {
            return Err(ServerError::BadRequest {
                message: "a request presents the same credential twice".to_string(),
            });
        }
    }
    let keys = spending_keys(state, &acts).await?;
    let verified = state
        .proof_verifier
        .unpaid(move || {
            keys.iter()
                .zip(acts)
                .zip(shares)
                .map(|((key, act), share)| {
                    Ok(VerifiedSpend {
                        provisional: credentials::verify_presented_spend(key, &act)?,
                        act,
                        share,
                    })
                })
                .collect::<Result<Vec<_>, ServerError>>()
        })
        .await??;
    spending_keys(state, verified.iter().map(|spend| &spend.act)).await?;
    Ok(verified)
}

/// Validate the model and the request's hold (the sum of its inputs'
/// shares) against the request, returning the resolved model and the
/// request's price.
///
/// Called after the nullifiers are recorded, so a refusal here is charged the
/// request fee ([`refuse_paid`]). `resolution` is the request's `model`,
/// resolved at the edge (`Catalog::resolve`); a malformed reference never
/// gets here ([`refuse_malformed_model`]).
fn validate_request(
    hold: u128,
    request: &ChatCompletionRequest,
    resolution: Result<&ResolvedModel, crate::models::ModelRefError>,
) -> Result<(ResolvedModel, RequestPrice), ServerError> {
    // The model, resolved to its weights hash, and its pricing.
    let resolved = resolution.map_err(ServerError::ModelReference)?.clone();

    // No completion past the declared ceiling, whatever the client.
    check_completion_ceiling(request, &resolved.model)?;

    // A declared cached prefix the model can price and its window can hold.
    check_declared_prompt(request, &resolved.model)?;

    // The presented hold must be exactly the worst-case cost (the shared
    // contract's hold), neither less nor more.
    let price = RequestPrice::of(request, &resolved.model);
    check_hold_equals_worst_case(hold, &price)?;

    Ok((resolved, price))
}

/// Refuse a declared cached prefix this model cannot honour: one to a model
/// that sells no cached prompt rate (its price could not be computed), or one
/// whose prompt limit (`cached_tokens + new_tokens`) is past the model's
/// context window (no prompt it covers could be served whole). Fixed messages:
/// the declared numbers are request-derived and never logged.
fn check_declared_prompt(
    request: &ChatCompletionRequest,
    model: &Model,
) -> Result<(), ServerError> {
    let Some(CachedPrefixMember(prefix)) = request.cached_prefix else {
        return Ok(());
    };
    if model.pricing.per_request.is_some() || model.pricing.per_cached_prompt_token.is_none() {
        return Err(ServerError::BadRequest {
            message: "this model sells no cached prompt rate, so a request to it may declare no \
                      cached_prefix"
                .to_string(),
        });
    }
    if prefix.prompt_limit() > model.context_length {
        return Err(ServerError::BadRequest {
            message: "cached_prefix declares a prompt longer than this model's context window"
                .to_string(),
        });
    }
    Ok(())
}

/// Pre-flight go/no-go: refuse a spend whose hold is not exactly the
/// worst-case cost — the same formula the client used to size its hold —
/// before anything is sent upstream. Pure so it is directly unit-testable.
///
/// **Exactly, not at least.** A hold below the worst case could be charged
/// more than it holds; a hold above it is a number the client chose beyond
/// what the request needs, a degree of freedom it could be recognised by, and
/// with an exact hold a request settled without reported usage is charged
/// the worst case and never more. Refused after the nullifier is recorded,
/// like every validation refusal, so it is charged the request fee (or the
/// whole hold, where the hold is smaller than the fee).
fn check_hold_equals_worst_case(
    charge_credits: u128,
    price: &RequestPrice,
) -> Result<(), ServerError> {
    let Some(wc) = price.hold() else {
        return Err(ServerError::BadRequest {
            message: "this request's prompt cannot be priced for this model".to_string(),
        });
    };
    if charge_credits < wc {
        return Err(ServerError::PaymentRequired {
            message: format!(
                "insufficient charge: {} credits provided, {} required (worst case)",
                charge_credits, wc
            ),
            available: charge_credits as i64,
        });
    }
    if charge_credits > wc {
        // No amount in the message: `BadRequest` is logged as it reads.
        return Err(ServerError::BadRequest {
            message: "the hold exceeds this request's worst-case cost; it must equal it"
                .to_string(),
        });
    }
    Ok(())
}

/// Create a chat completion.
///
/// Paid with one or two ACT (Anonymous Credit Token) spends in the body's
/// `credentials` member. Every spend proof is verified, every nullifier is
/// recorded, all or none, each with a provisional refund of nothing, and when
/// the request ends each is replaced by its input's final refund: the charge
/// is consumed in input order, and each input's unspent credits return under
/// its own issuer key.
///
/// `model` is `tag`, `tag@sha256:<hex>` or `sha256:<hex>` (a full SHA-256 in
/// lowercase hex), resolved to the model's weights hash before anything else.
/// A digest, when present, decides alone; a bare tag resolves through this
/// build's catalog. The response's `model` is `tag@sha256:<hex>` (or
/// `sha256:<hex>` for a hash named alone).
#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    tag = "Unlinked",
    request_body = ChatCompletionRequest,
    responses(
        (status = 200, description = "The answer, as server-sent events written in fixed-size frames on a fixed tick: `ChatCompletionChunk` events, then an `EidolaStreamMetadata` event carrying the privacy and verification metadata and the refunds, then `[DONE]`. A stream that ended early (its engine failed, its client stopped reading, it reached the gateway's deadline, or the gateway ended it to shut down) carries the metadata event, charged for what was generated, and no `[DONE]`", content_type = "text/event-stream", body = ChatCompletionChunk),
        (status = 400, description = "Invalid request; a member the request type does not name, at any depth; a request outside what a node serves (an image part, a `tool_choice` other than `auto` or `none`, a tool with `strict: true`, stop sequences, sampling or a continuation past their bounds) or, for a model that resolves, a conversation its prompt format does not render; a request that does not set `stream` to true (every chat answer is a stream), a malformed model reference (`invalid_model_reference`: not `tag`, `tag@sha256:<hex>` or `sha256:<hex>`), a `cached_prefix` without a `cache_key` or with no cached token, a malformed refund recovery key, more than two credentials, one credential presented twice, a share of zero, or a credential in a header (refused before any credential is spent); or, after the credentials are spent and charged only the request fee (each share's remainder refunded, in input order): a hold above the worst-case cost, a completion ceiling past the model's `max_output_tokens`, a `cached_prefix` to a model that sells no cached prompt rate or declaring a prompt longer than its context window", body = ErrorResponse),
        (status = 401, description = "Authentication failed", body = ErrorResponse),
        (status = 402, description = "A hold below the worst-case cost (charged the request fee, or the whole hold where it is smaller)", body = ErrorResponse),
        (status = 404, description = "The model reference names no model (`model_not_found`); charged the request fee", body = ErrorResponse),
        (status = 409, description = "A credential already spent (`conflict`; none of the request's credentials is recorded, nothing charged); or the engine refused the request's declared cached prefix before computing anything: `cached_prefix_missing` (its cache does not hold that many of the prompt's leading tokens under the request's `cache_key`) or `prompt_budget_exceeded` (the prompt is longer than `cached_tokens + new_tokens`), charged the request fee; send it again without the declaration", body = ErrorResponse),
        (status = 410, description = "The model reference names a retired model (`model_retired`); charged the request fee", body = ErrorResponse),
        (status = 502, description = "Inference engine error; charged the request fee when the engine produced nothing", body = ErrorResponse),
        (status = 408, description = "The request body did not arrive within the gateway's read deadline; nothing spent", body = ErrorResponse),
        (status = 503, description = "No engine is available for the model, charged the request fee; or, before anything is spent, the gateway is at capacity reading request bodies or verifying credentials (with `Retry-After`) or is shutting down; or the gateway, shutting down, ended the request before its engine answered: charged the request fee for a declared cached prefix, the whole hold otherwise", body = ErrorResponse, headers(("Retry-After" = u32, description = "Seconds to wait before trying again, sent when the gateway refused for load")))
    )
)]
pub async fn chat_completions(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    ChatRequest(mut validated, reading): ChatRequest,
) -> Result<axum::response::Response, ServerError> {
    // The model reference is resolved to a weights hash here, at the edge:
    // the request is rewritten to name the hash, so routing, the node,
    // billing, logs and telemetry see only the hash, never the tag the
    // client sent. A malformed reference is refused before anything is
    // spent; a well-formed one that names no served model is refused after
    // the credential is spent, charged the request fee, like every
    // validation refusal.
    let resolution = state.catalog.resolve(&validated.request().model);
    if let Ok(resolved) = &resolution {
        validated.resolve_model(&resolved.model.sha256);
        // A request that names no completion ceiling asks for the model's
        // declared one — written into the request, so pricing, settlement
        // and the body the node receives all read one number. Left absent,
        // the node would fill the rest of its window, past what was priced.
        validated.default_completion_ceiling(resolved.model.max_output_tokens);
    }
    // The counter's `model` label must come from the catalog, never the
    // caller's string (the fixed-list rule bounding label cardinality): the
    // resolved hash, with anything unresolved collapsing to `other`.
    let model_label = resolution
        .as_ref()
        .map(|r| r.model.sha256.clone())
        .unwrap_or_else(|_| "other".to_string());
    let stream = validated.request().stream;

    // **Before any proof is verified**: a request a node would refuse is
    // refused while nothing is spent, which costs the gateway a parse and
    // costs the client nothing. Proof verification is the expensive step, so
    // nothing a client can make fail cheaply may come after it.
    let presented = refuse_unstreamed(validated.request())
        .and_then(|()| crate::auth::refuse_header_credentials(&headers))
        .and_then(|()| refuse_malformed_model(resolution.as_ref().err().copied()))
        .and_then(|()| refuse_unserved(&mut validated, resolution.as_ref().ok()))
        .and_then(|()| crate::auth::presented_spends(validated.request().credentials()));
    let result = match presented {
        Ok(acts) => chat_completions_phases(&state, acts, validated, resolution, reading).await,
        Err(e) => Err(e),
    };

    // An `Ok` from the phases can still be an error *response* — a
    // refund-bearing 4xx/5xx built after the credential was spent — so
    // the status label reads the response, not the `Result`. `rejected`
    // is the pre-flight refusals (a request refused from its body alone, an
    // invalid or duplicate credential). A streaming request counts
    // `ok` once the SSE response opens; how the stream itself ends is
    // `CHAT_STREAM_OUTCOME`'s job. `reason` is the refusal's fixed class.
    let (status, reason) = match &result {
        Ok(response) if response.status().is_success() => ("ok", "none"),
        Ok(response) => (
            "error",
            response
                .extensions()
                .get::<RefusalLabel>()
                .map_or("other", |label| label.0),
        ),
        Err(e) => ("rejected", e.label()),
    };
    crate::telemetry::metrics::CHAT_REQUESTS.add(
        1,
        &[
            KeyValue::new("model", model_label),
            KeyValue::new("stream", if stream { "true" } else { "false" }),
            KeyValue::new("status", status),
            KeyValue::new("reason", reason),
        ],
    );

    result
}

/// Refuse a chat request that does not ask for a stream, before anything is
/// spent. A chat answer is served only as a stream: a stream hands its client
/// what it paid for whatever ends the request, which one answer written at
/// the end cannot (`docs/anonymous-credits.md` → Ending a request early). A
/// client that reads one whole answer asks for a stream and assembles it.
/// `stream_options` is the gateway's to decide: every request reaches the
/// engine asking for its usage, and the final usage chunk reaches the client
/// whatever it asked.
fn refuse_unstreamed(request: &ChatCompletionRequest) -> Result<(), ServerError> {
    if request.stream {
        return Ok(());
    }
    Err(ServerError::BadRequest {
        message: "a chat completion is served only as a stream: set `stream` to true".to_string(),
    })
}

/// Refuse, before anything is spent, a `model` that is not a reference at
/// all (not `tag`, `tag@sha256:<hex>` or `sha256:<hex>`): its shape is the
/// body's alone, like any other member's. A well-formed reference that names
/// no model, or a retired one, is refused after the spend, charged the
/// request fee ([`validate_request`]).
fn refuse_malformed_model(
    unresolved: Option<crate::models::ModelRefError>,
) -> Result<(), ServerError> {
    match unresolved {
        Some(e @ crate::models::ModelRefError::Malformed) => Err(ServerError::ModelReference(e)),
        _ => Ok(()),
    }
}

/// Refuse, before anything is spent, a request no node serving its model
/// would answer: one outside the node's accepted subset, or, for a model that
/// resolved, a conversation its prompt format does not render (both by the
/// node's own rules, `engine_router::subset`). A well-formed reference that
/// did not resolve is refused after the spend, charged the request fee.
fn refuse_unserved(
    validated: &mut ValidatedRequest,
    resolved: Option<&ResolvedModel>,
) -> Result<(), ServerError> {
    crate::engine_router::subset::check(validated)?;
    // Every catalog row names an implemented architecture (`models`).
    if let Some(architecture) = resolved
        .and_then(|r| eidola_common::architecture::Architecture::from_name(&r.model.architecture))
    {
        crate::engine_router::subset::check_prompt(validated, architecture)?;
    }
    Ok(())
}

async fn chat_completions_phases(
    state: &AppState,
    acts: Vec<ActSpend>,
    validated: ValidatedRequest,
    resolution: Result<ResolvedModel, crate::models::ModelRefError>,
    reading: BodyPermit,
) -> Result<axum::response::Response, ServerError> {
    // Phase 1: Check and verify every input. Errors here mean a token is
    // invalid/malformed — no nullifier recorded, no refund needed.
    let spends = check_presented_spends(state, acts).await?;
    // The request is paid for: it stops counting against the memory set
    // aside for unverified bodies.
    drop(reading);

    // Phases 2 to 4, in a task that outlives this handler.
    run_paid_request(
        state.clone(),
        validated,
        resolution,
        record_inputs(state.clone(), spends),
    )
    .await
}

/// Phase 2: Record every nullifier, all or none, each with its provisional
/// refund (`t = 0`) stored beside it. After this succeeds, every input is
/// consumed and a refund MUST be issued for each on every subsequent code
/// path; the final ones overwrite the provisional ones.
///
/// Every input enters this process's live set first, so there is no instant
/// at which a provisional refund is stored and recovery could take it for one
/// a crash left behind; each leaves when the last holder of its input lets
/// go, after its final refund's write has been attempted. A process shutting
/// down lets none enter, and so records nothing.
pub(crate) async fn record_inputs(
    state: AppState,
    spends: Vec<VerifiedSpend>,
) -> Result<PaidInputs, ServerError> {
    let lives = spends
        .iter()
        .map(|spend| state.live_spends.serve(&spend.act))
        .collect::<Result<Vec<_>, _>>()?;
    let recording: Vec<(&ActSpend, &SignedRefund)> = spends
        .iter()
        .map(|spend| (&spend.act, &spend.provisional))
        .collect();
    let recorded = credentials::record_spends(&state, &recording, RefundStage::Provisional).await?;
    let Some(recorded) = recorded else {
        return Err(ServerError::Conflict {
            message: "credential already spent (duplicate nullifier)".to_string(),
        });
    };
    Ok(PaidInputs(
        spends
            .into_iter()
            .zip(recorded)
            .zip(lives)
            .map(|((spend, sealed), live)| RecordedSpend {
                act: spend.act,
                share: spend.share,
                provisional: std::sync::Arc::new(sealed),
                _live: std::sync::Arc::new(live),
            })
            .collect(),
    ))
}

/// Record a verified request's inputs (`recording`) and serve it, in a task
/// of its own, answering with what the task returns.
///
/// **The task outlives its caller.** A client that goes away drops the
/// handler's future wherever it is waiting; were recording or anything after
/// it awaited there, the nullifiers could be recorded with nothing left to
/// settle them, and recovery would declare each provisional refund final: the
/// whole hold charged for nothing. So recording, the validation refusal, the
/// dispatch and every settlement run here, and a request
/// whose handler has gone still ends with its final refunds stored for
/// recovery. A request whose handler went away before its engine answered is
/// dispatched to its answer like any other: a refusal settles charged the
/// request fee ([`refuse_paid`]), and an opened stream finds its client gone at once, releases the
/// engine and settles as that early ending ([`forward_stream`]). The deadline
/// bounds it.
pub(crate) async fn run_paid_request(
    state: AppState,
    validated: ValidatedRequest,
    resolution: Result<ResolvedModel, crate::models::ModelRefError>,
    recording: impl Future<Output = Result<PaidInputs, ServerError>> + Send + 'static,
) -> Result<axum::response::Response, ServerError> {
    run_paid_request_within(
        state,
        validated,
        resolution,
        recording,
        MAX_REQUEST_DURATION,
    )
    .await
}

/// [`run_paid_request`] with the request's deadline `duration` from its
/// start rather than [`MAX_REQUEST_DURATION`]: what tests of the deadline
/// run.
pub(crate) async fn run_paid_request_within(
    state: AppState,
    validated: ValidatedRequest,
    resolution: Result<ResolvedModel, crate::models::ModelRefError>,
    recording: impl Future<Output = Result<PaidInputs, ServerError>> + Send + 'static,
    duration: Duration,
) -> Result<axum::response::Response, ServerError> {
    let answer = tokio::spawn(async move {
        let limit = RequestLimit::from_now(&state, duration);
        let inputs = recording.await?;

        // --- POINT OF NO RETURN: every nullifier is recorded ---
        // From here on, we MUST issue a refund for every input on any error,
        // and the request ends by `limit` whatever the engine does.
        let request = validated.request();

        // Phase 3: Validate the request (model, hold). On failure, every
        // input's share is returned but for the request fee.
        let (resolved, price) =
            match validate_request(inputs.hold(), request, resolution.as_ref().map_err(|e| *e)) {
                Ok(validated) => validated,
                Err(e) => return Ok(refuse_paid(&state, &inputs, &e).await),
            };

        // Phase 4: Handle the request.
        handle_streaming_request(state.clone(), &validated, inputs, &resolved, price, limit).await
    })
    .await;
    answer.map_err(|_| ServerError::Internal("the request's task failed".to_string()))?
}

/// Answer a paid request refused before an engine produced anything (by
/// validation, the node's subset, an engine's refusal, no engine at all, or a
/// declared cached prefix the engine does not hold): charged the request fee,
/// or the whole hold where the hold is smaller
/// (`eidola_common::pricing::refused_charge`), consumed from the inputs in
/// input order like any charge, the rest of each share returned.
async fn refuse_paid(
    state: &AppState,
    inputs: &PaidInputs,
    error: &ServerError,
) -> axum::response::Response {
    let refunds = settle_inputs(state, inputs, pricing::refused_charge(inputs.hold())).await;
    error_response_with_refunds(error, refunds)
}

/// Open the engine's stream for a paid request. A refusal, or no engine
/// answering, is settled here as a refusal ([`refuse_paid`]). Not opened by
/// the deadline, a request that declares a cached prefix is refused for the
/// request fee too: its engine opens its stream only once it has admitted
/// the request, and the router waits for that as long as the deadline allows
/// (`engine_router::STREAM_HEADERS_LIMIT`), so it was not admitted, and
/// nothing of it was computed but, should admission and the deadline meet,
/// the step that admitted it. Any other request's stream opens at acceptance
/// and the router gives up on its headers far inside the deadline, so one not
/// opened by then is past what the router bounds: the engine may have begun,
/// and the whole hold is charged. Either way the error is the request's
/// answer, its refunds in it. A request the gateway's shutdown ends
/// ([`RequestLimit`]) is settled the same way, and one ended before it was
/// sent to any engine is refused for the request fee.
async fn open_upstream(
    state: &AppState,
    validated: &ValidatedRequest,
    inputs: &PaidInputs,
    limit: &RequestLimit,
) -> Opened {
    let error = |ended| match ended {
        EarlyEnding::Shutdown => request_shutdown_error(),
        _ => request_deadline_error(),
    };
    if let Some(ended) = limit.passed() {
        return Opened::Answered(refuse_paid(state, inputs, &error(ended)).await);
    }
    let ended = tokio::select! {
        opened = dispatch_stream(state, validated) => match opened {
            Ok(rx) => return Opened::Stream(rx),
            // Nothing was generated: the engine refused it or never took it.
            Err(e) => return Opened::Answered(refuse_paid(state, inputs, &e).await),
        },
        ended = limit.reached() => ended,
    };
    let error = error(ended);
    if validated.request().cached_prefix.is_some() {
        return Opened::Answered(refuse_paid(state, inputs, &error).await);
    }
    let refunds = settle_inputs(state, inputs, inputs.hold()).await;
    Opened::Answered(error_response_with_refunds(&error, refunds))
}

/// What opening a paid request's engine stream came to.
enum Opened {
    Stream(mpsc::Receiver<Result<BackendStreamEvent, ServerError>>),
    /// Settled without a stream; this is the request's answer.
    Answered(axum::response::Response),
}

/// Per-stream timing accumulator behind the streaming instruments.
///
/// Lives for exactly one stream and reports once, when the stream terminates.
/// Everything it holds is a duration or a count: it never sees content, and no
/// value it produces is attributed to an individual request — each one lands
/// in a histogram bucket or a counter keyed only by model.
struct StreamTiming {
    model_id: String,
    dispatched_at: Instant,
    first_chunk_at: Option<Instant>,
    last_chunk_at: Option<Instant>,
    chunks: u64,
    /// Output chunks stamped strictly after `first_chunk_at`. Chunk stamps
    /// have socket-read resolution — every SSE event parsed out of one
    /// read shares one stamp — so this, not `chunks`, is what says how
    /// much of the stream the observed timing window actually covers (see
    /// `observations`).
    chunks_after_first: u64,
    max_gap: Duration,
}

impl StreamTiming {
    fn new(model_id: String, dispatched_at: Instant) -> Self {
        Self {
            model_id,
            dispatched_at,
            first_chunk_at: None,
            last_chunk_at: None,
            chunks: 0,
            chunks_after_first: 0,
            max_gap: Duration::ZERO,
        }
    }

    fn model_attr(&self) -> [KeyValue; 1] {
        [KeyValue::new("model", self.model_id.clone())]
    }

    /// Note an output-bearing chunk, at the instant the upstream reader
    /// took it off the socket (see [`BackendStreamEvent`] — handler-side
    /// arrival would additionally fold this process's channel buffering
    /// into every gap; the socket stamp removes that, though a client
    /// slow enough to exhaust the bounded buffers still throttles the
    /// socket itself). Records time-to-first-token on the first one and
    /// tracks the largest inter-chunk gap after that.
    fn on_chunk(&mut self, at: Instant) {
        match self.last_chunk_at {
            None => {
                self.first_chunk_at = Some(at);
                crate::telemetry::metrics::CHAT_TTFT.record(
                    at.duration_since(self.dispatched_at).as_secs_f64(),
                    &self.model_attr(),
                );
            }
            Some(previous) => {
                self.max_gap = self.max_gap.max(at.duration_since(previous));
                if self.first_chunk_at.is_some_and(|first| at > first) {
                    self.chunks_after_first += 1;
                }
            }
        }
        self.last_chunk_at = Some(at);
        self.chunks += 1;
    }

    /// The max-gap and output-rate observations this stream yields, or
    /// `None` where no meaningful observation exists. Pure, so the
    /// arithmetic is unit-testable apart from the instruments.
    ///
    /// Both need real inter-chunk timing to exist: when every output chunk
    /// shared one socket-read stamp (a coalesced read — common for short
    /// responses), no timing was observed at all, and recording anyway
    /// would fabricate a perfectly smooth zero gap and an unbounded rate.
    ///
    /// The rate's window opens at the first stamp, so it covers generating
    /// only the chunks stamped after it — `chunks_after_first` of
    /// `chunks`. The numerator is scaled to that share of the total
    /// tokens; computing the share from stamped-after counts rather than
    /// chunk ordinals is what keeps a coalesced burst honest (499 chunks
    /// in one read followed by 1 more is 1/500 of the tokens across the
    /// window, not 499/500). Assumes tokens spread roughly evenly across
    /// chunks — exact in the common one-token-per-chunk case.
    fn observations(&self, completion_tokens: Option<u64>) -> (Option<f64>, Option<f64>) {
        if self.chunks < 2 || self.chunks_after_first == 0 {
            return (None, None);
        }
        let (Some(first), Some(last)) = (self.first_chunk_at, self.last_chunk_at) else {
            return (None, None);
        };

        let gap = Some(self.max_gap.as_secs_f64());

        let generation = last.duration_since(first).as_secs_f64();
        let rate = match completion_tokens {
            Some(tokens) if tokens > 0 && generation > 0.0 => {
                let tokens_in_window =
                    tokens as f64 * self.chunks_after_first as f64 / self.chunks as f64;
                Some(tokens_in_window / generation)
            }
            _ => None,
        };

        (gap, rate)
    }

    /// Report the stream's outcome. Called exactly once, on every terminal
    /// path, at the moment the terminal condition is observed — before
    /// refund settlement and metadata delivery, which are our own
    /// post-stream work: the duration histogram is documented as
    /// dispatch-to-final-chunk, and recording it later would let a slow
    /// database read as an upstream generation regression. `ended_at` is
    /// the upstream-side stamp of that terminal event where one exists
    /// (the Done event carries one); error paths pass their observation
    /// time.
    ///
    /// The output rate is measured across the *generation* window (first chunk
    /// to last), not the whole stream: time-to-first-token is already its own
    /// histogram, and leaving prefill in the denominator would make the rate
    /// move for two unrelated reasons at once.
    fn finish(self, reason: &'static str, completion_tokens: Option<u64>, ended_at: Instant) {
        let attrs = self.model_attr();

        crate::telemetry::metrics::CHAT_STREAM_OUTCOME.add(
            1,
            &[
                KeyValue::new("model", self.model_id.clone()),
                KeyValue::new("reason", reason),
            ],
        );
        crate::telemetry::metrics::CHAT_STREAM_DURATION.record(
            ended_at.duration_since(self.dispatched_at).as_secs_f64(),
            &attrs,
        );

        let (gap, rate) = self.observations(completion_tokens);
        if let Some(gap) = gap {
            crate::telemetry::metrics::CHAT_INTER_TOKEN_GAP_MAX.record(gap, &attrs);
        }
        if let Some(rate) = rate {
            crate::telemetry::metrics::CHAT_OUTPUT_RATE.record(rate, &attrs);
        }
    }
}

/// Whether a streamed chunk carries generated output — content, reasoning,
/// or tool-call fragments. The role preamble, the bare finish-reason chunk,
/// and the usage-only final chunk (which we force via `include_usage`) carry
/// none, and must not feed [`StreamTiming`]: they would start the
/// time-to-first-token clock before the first generated token and stretch
/// the generation window the output rate and max-gap instruments measure.
fn carries_output(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.iter().any(|choice| {
        let delta = &choice.delta;
        delta.content.as_deref().is_some_and(|s| !s.is_empty())
            || delta
                .reasoning_content
                .as_deref()
                .is_some_and(|s| !s.is_empty())
            || delta.reasoning.as_deref().is_some_and(|s| !s.is_empty())
            || delta.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
    })
}

/// Whether a streamed chunk is the engine's running count and nothing else:
/// `usage`, on choices that say nothing (no role, output, finish reason or
/// `continuable`). The node sends one for a step that generated tokens and
/// gave out no text (a tool call still being read, held-back text); it is
/// kept for billing and never offered to the client. The final usage chunk
/// has no choices and is not one of these.
fn carries_only_a_count(chunk: &ChatCompletionChunk) -> bool {
    chunk.usage.is_some()
        && !chunk.choices.is_empty()
        && chunk.choices.iter().all(|choice| {
            let delta = &choice.delta;
            choice.finish_reason.is_none()
                && choice.continuable.is_none()
                && delta.role.is_none()
                && delta.content.is_none()
                && delta.reasoning_content.is_none()
                && delta.reasoning.is_none()
                && delta.tool_calls.is_none()
        })
}

/// Handle a streaming chat completion request.
async fn handle_streaming_request(
    state: AppState,
    validated: &ValidatedRequest,
    inputs: PaidInputs,
    resolved: &ResolvedModel,
    price: RequestPrice,
    limit: RequestLimit,
) -> Result<axum::response::Response, ServerError> {
    let model = &resolved.model;
    let charge_credits = inputs.hold();
    let auth_context = AuthContext {
        method: AuthMethod::AnonymousCredential,
    };

    // Stream timing is measured from upstream dispatch, not from request
    // arrival: everything before this point is our own verification work,
    // which the HTTP-level histogram already covers.
    let dispatched_at = Instant::now();
    let upstream_rx = match open_upstream(&state, validated, &inputs, &limit).await {
        Opened::Stream(rx) => rx,
        Opened::Answered(answer) => return Ok(answer),
    };

    // Events for the client, framed by `padding` into fixed-size writes on a
    // fixed tick, the waiting bytes bounded (see `padding::EventSender::send`).
    let (tx, padded) = padding::channel(Cadence::CLIENT_FACING);

    // Move values into the spawned task. The task refunds every input
    // itself, each under the key that input names.
    let spent = inputs;
    let model_id = model.sha256.clone();
    let echo = resolved.echo.clone();
    let provider = crate::engine_router::PROVIDER;

    tokio::spawn(async move {
        // Every terminal metadata write is abandoned by then.
        let delivery_until = limit.deadline + DEADLINE_DELIVERY_GRACE;
        let mut timing = StreamTiming::new(model_id.clone(), dispatched_at);
        let (ending, final_usage) =
            forward_stream(upstream_rx, &tx, &limit, &echo, &mut timing).await;
        match ending {
            StreamEnding::Done(meta, at) => {
                let is_tee = meta.tee_type.is_some();
                timing.finish(
                    "done",
                    final_usage.as_ref().map(|u| u.completion_tokens as u64),
                    at,
                );

                // Record token usage metrics (safe: only model + counts).
                if let Some(usage) = &final_usage {
                    let model_attr = KeyValue::new("model", model_id.clone());
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        usage.prompt_tokens as u64,
                        &[model_attr.clone(), KeyValue::new("type", "prompt")],
                    );
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        usage.completion_tokens as u64,
                        &[model_attr, KeyValue::new("type", "completion")],
                    );
                }
                // The prompt tokens a settled request was charged at the
                // cached rate: its declaration, never the engine's report of
                // its cache.
                if let Some(cached) = price.declared_cached_tokens() {
                    crate::telemetry::metrics::CHAT_TOKENS.add(
                        cached,
                        &[
                            KeyValue::new("model", model_id.clone()),
                            KeyValue::new("type", "declared_cached_prompt"),
                        ],
                    );
                }

                let privacy = build_privacy_metadata(&auth_context, is_tee, &meta.provider);
                let verification = build_verification_metadata(None);

                // Compute the refund from usage, with the charge clamped
                // to the pricing contract.
                let cost = settled_cost(final_usage.as_ref(), &price, charge_credits);
                let refunds = settle_inputs(&state, &spent, cost).await;
                // Settled: the spends leave the live set before the refunds
                // are handed over, which may take as long as the client.
                drop(spent);

                send_metadata_event(
                    &tx,
                    refunds,
                    privacy,
                    verification,
                    meta.chat_id.unwrap_or_default(),
                    true,
                    delivery_until,
                )
                .await;
            }
            StreamEnding::Early(reason) => {
                // Settled on what the engine generated up to its last chunk
                // (`early_cost`), consumed from the inputs in input order
                // like any charge; the engine was released before this.
                timing.finish(reason.label(), None, Instant::now());
                let cost = early_cost(final_usage.as_ref(), &price, charge_credits);
                let refunds = settle_inputs(&state, &spent, cost).await;
                drop(spent);
                if reason != EarlyEnding::ClientGone {
                    // A client cut off at the deadline, by the shutdown or
                    // for not reading is offered its refund in band for the
                    // grace alone.
                    let until = if matches!(
                        reason,
                        EarlyEnding::Deadline | EarlyEnding::Shutdown | EarlyEnding::ClientStalled
                    ) {
                        tokio::time::Instant::now() + DEADLINE_DELIVERY_GRACE
                    } else {
                        delivery_until
                    };
                    let privacy = build_privacy_metadata(&auth_context, true, provider);
                    let verification = build_verification_metadata(None);
                    // No `[DONE]`: the answer did not finish, and the
                    // client must not take what arrived for a whole one.
                    send_metadata_event(
                        &tx,
                        refunds,
                        privacy,
                        verification,
                        String::new(),
                        false,
                        until,
                    )
                    .await;
                }
            }
        }
    });

    Ok(padding::padded_sse_response(padded))
}

/// Send the stream's metadata event, carrying its refunds, then `[DONE]` when
/// `finished` (the engine said it was done). A stream that ended early gets
/// the metadata and no `[DONE]`, so a client reads it as the interrupted
/// answer it is and still finds its refund in band.
///
/// Abandoned at `until`, whatever ending it closes, and as soon as the client
/// has stopped reading ([`CLIENT_STALL_LIMIT`]): a client that holds its
/// connection open without reading holds the task no longer than it could
/// while the engine was still answering, and the refund is stored before
/// this runs.
#[allow(clippy::too_many_arguments)]
async fn send_metadata_event(
    tx: &padding::EventSender,
    refunds: Vec<RefundInfo>,
    privacy: crate::response::PrivacyMetadata,
    verification: crate::response::VerificationMetadata,
    chat_id: String,
    finished: bool,
    until: tokio::time::Instant,
) {
    let stream_meta = EidolaStreamMetadata::new(chat_id, privacy, verification, refunds);
    let json_str = serde_json::to_string(&stream_meta).unwrap();
    let delivered = async {
        let _ = tx.send(StreamEvent::Json(json_str)).await;
        if finished {
            let _ = tx.send(StreamEvent::Done).await;
        }
    };
    tokio::select! {
        () = delivered => {}
        () = tokio::time::sleep_until(until) => {}
        () = tx.stalled(CLIENT_STALL_LIMIT) => {}
    }
}

/// Why a request ended before the engine said it was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EarlyEnding {
    /// The client went away (its stream was dropped).
    ClientGone,
    /// The client stopped reading ([`CLIENT_STALL_LIMIT`]).
    ClientStalled,
    /// The request reached its deadline ([`MAX_REQUEST_DURATION`]).
    Deadline,
    /// The gateway, shutting down, ended it ([`RequestLimit`]).
    Shutdown,
    /// The engine failed partway.
    UpstreamError,
    /// The engine's channel closed without a `Done`.
    ChannelClosed,
}

impl EarlyEnding {
    /// The fixed label the stream-outcome counter uses.
    fn label(self) -> &'static str {
        match self {
            EarlyEnding::ClientGone => "client_disconnect",
            EarlyEnding::ClientStalled => "client_stalled",
            EarlyEnding::Deadline => "deadline",
            EarlyEnding::Shutdown => "shutdown",
            EarlyEnding::UpstreamError => "upstream_error",
            EarlyEnding::ChannelClosed => "channel_closed",
        }
    }
}

/// How a forwarded stream ended.
enum StreamEnding {
    /// The engine finished.
    Done(crate::backend::BackendMeta, Instant),
    /// It ended early; the engine has been released.
    Early(EarlyEnding),
}

/// Forward the engine's stream to the client until it ends, and say how it
/// ended, with the last usage the engine reported (its running count, or its
/// final one).
///
/// The client going away, the client no longer reading
/// ([`CLIENT_STALL_LIMIT`]) and the deadline are watched while the engine is
/// still working (a long prefill sends nothing) and while a chunk waits for
/// room in the client's stream, and on any of them, or on any
/// early ending, the upstream receiver is dropped before this returns, which
/// ends the engine's work at once (the relay closes its connection, and the
/// node cancels the request in its scheduler). The engine's running count
/// rides on every delta chunk, and alone on a chunk with an empty delta for a
/// step that gave out no text ([`carries_only_a_count`], kept and not
/// forwarded); it is kept before the client is offered the chunk, so what was
/// generated is counted whether or not it was delivered; only the final usage
/// chunk (no choices) reaches the client, as the stream always carried it. Every chunk names the model as `echo`, the client's
/// reference resolved. Chunks that wait together for the client's frames are
/// merged (`padding::EventSender::send_chunk`).
async fn forward_stream(
    mut upstream_rx: mpsc::Receiver<Result<BackendStreamEvent, ServerError>>,
    tx: &padding::EventSender,
    limit: &RequestLimit,
    echo: &str,
    timing: &mut StreamTiming,
) -> (StreamEnding, Option<Usage>) {
    let mut final_usage: Option<Usage> = None;
    loop {
        let next = tokio::select! {
            biased;
            () = tx.closed() => Err(EarlyEnding::ClientGone),
            ended = limit.reached() => Err(ended),
            () = tx.stalled(CLIENT_STALL_LIMIT) => Err(EarlyEnding::ClientStalled),
            event = upstream_rx.recv() => Ok(event),
        };
        let event = match next {
            Ok(Some(event)) => event,
            Ok(None) => return (StreamEnding::Early(EarlyEnding::ChannelClosed), final_usage),
            Err(early) => {
                read_queued_counts(&mut upstream_rx, &mut final_usage);
                return (StreamEnding::Early(early), final_usage);
            }
        };
        match event {
            Ok(BackendStreamEvent::Chunk(mut chunk, at)) => {
                echo.clone_into(&mut chunk.model);
                if carries_output(&chunk) {
                    timing.on_chunk(at);
                }
                if chunk.usage.is_some() {
                    final_usage.clone_from(&chunk.usage);
                    if carries_only_a_count(&chunk) {
                        continue;
                    }
                    if !chunk.choices.is_empty() {
                        chunk.usage = None;
                    }
                }
                let sent = tokio::select! {
                    biased;
                    sent = tx.send_chunk(chunk) => sent.map_err(|_| EarlyEnding::ClientGone),
                    // A client reading too slowly to take the stream holds
                    // the request past its deadline no more than an engine
                    // does, and one that has stopped reading holds it no
                    // longer than the stall limit.
                    ended = limit.reached() => Err(ended),
                    () = tx.stalled(CLIENT_STALL_LIMIT) => Err(EarlyEnding::ClientStalled),
                };
                if let Err(early) = sent {
                    read_queued_counts(&mut upstream_rx, &mut final_usage);
                    return (StreamEnding::Early(early), final_usage);
                }
            }
            Ok(BackendStreamEvent::Done(meta, at)) => {
                // Prefer usage from the chunks, then from meta.
                if final_usage.is_none() {
                    final_usage.clone_from(&meta.usage);
                }
                return (StreamEnding::Done(meta, at), final_usage);
            }
            // The relay counted the failure by its reason
            // (`engine.stream.failures`).
            Err(_) => return (StreamEnding::Early(EarlyEnding::UpstreamError), final_usage),
        }
    }
}

/// For a stream its client or its deadline ended: keep the latest running
/// count among the chunks the relay had already handed over, queued toward
/// [`forward_stream`] and not yet taken. Each carries a count the engine
/// reported to the gateway, so the early charge covers them like the ones
/// taken. The receiver is closed first, which ends the relay at once (its
/// `closed()` resolves, as on a drop) and queues nothing more while this
/// reads; the one chunk a relay may hold in a send that the close refuses is
/// not counted, like the steps after it.
fn read_queued_counts(
    upstream_rx: &mut mpsc::Receiver<Result<BackendStreamEvent, ServerError>>,
    final_usage: &mut Option<Usage>,
) {
    upstream_rx.close();
    while let Ok(event) = upstream_rx.try_recv() {
        if let Ok(BackendStreamEvent::Chunk(chunk, _)) = event
            && chunk.usage.is_some()
        {
            final_usage.clone_from(&chunk.usage);
        }
    }
}

/// `Json<T>` wrapper that counts the rejection's class on failure
/// (`http.server.body.rejected`) and answers it with a fixed message for
/// that class.
///
/// Why we need this: `Json<T>` rejections fail the request before the
/// handler runs (the extractor runs first), so the handler's own counters
/// can't see them. With `#[serde(deny_unknown_fields)]` on
/// `ChatCompletionRequest`, an unrecognized field — for instance a
/// client sending an OpenAI-extension key the server hasn't added —
/// becomes a 422, and the client sees an opaque "(422): unknown error".
/// This wrapper makes those failures visible to operators, as a rate by
/// class: a refusal is a per-request condition, so it is counted, never
/// logged.
///
/// **Privacy:** the rejection message produced by axum + serde **can
/// echo client-authored body values** — `deny_unknown_fields` quotes the
/// unrecognized field name verbatim, and serde's data errors quote the
/// offending scalar (`invalid type: string "<the whole string>",
/// expected u32`). So neither the counter nor the client gets it: the
/// counter records the class, and the client gets a fixed message for the class
/// (`refusal`), with the rejection's own status. Sent to the client, the
/// detail would be its own data over its own attested connection, but the
/// response's length would carry the echoed value to anyone watching the
/// ciphertext, padding or not (a bucket is a function of length).
///
/// A body longer than [`crate::MAX_REQUEST_BODY_BYTES`] is refused (413), and
/// every body is read under a [`BodyPermit`] and a deadline (`checked_body`).
///
/// Before any of that, the body's JSON shape is held to the limits an
/// Eidola-hosted engine enforces (`eidola_common::engine_protocol::
/// check_request_json`: at most `MAX_REQUEST_JSON_VALUES` values, nested at
/// most `MAX_REQUEST_JSON_DEPTH` deep), with nothing parsed yet: a body the
/// node would refuse for its size in values is refused here first, with a
/// 400.
pub struct LoggedJson<T>(pub T);

impl<S, T> FromRequest<S> for LoggedJson<T>
where
    Json<T>: FromRequest<S, Rejection = JsonRejection>,
    S: Send + Sync,
    T: DeserializeOwned,
{
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, bytes, _permit) = checked_body::<T>(req).await?;
        parse_logged(parts, bytes, state).await.map(Self)
    }
}

/// How long a large request body may take to arrive: its permit is one of
/// few, and a sender that stalls must not keep it.
const LARGE_BODY_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// How long a request body within [`crate::UNGATED_REQUEST_BODY_BYTES`] may
/// take to arrive: a sender that stalls must not keep its share of the
/// budget.
const SMALL_BODY_READ_TIMEOUT: Duration = Duration::from_secs(60);

/// The memory set aside for request bodies read and parsed before any
/// credential is verified, and how long each may take to arrive.
pub(crate) struct BodyBudgets {
    /// Bodies past [`crate::UNGATED_REQUEST_BODY_BYTES`]: one permit each,
    /// at most [`crate::large_body_permits`].
    large: std::sync::Arc<tokio::sync::Semaphore>,
    large_timeout: Duration,
    /// Bodies within it: a permit per byte [`small_body_charge`] counts,
    /// [`crate::SMALL_BODY_MEMORY_BUDGET_BYTES`] in all.
    small: std::sync::Arc<tokio::sync::Semaphore>,
    small_timeout: Duration,
}

impl BodyBudgets {
    fn new(
        large_permits: usize,
        large_timeout: Duration,
        small_bytes: usize,
        small_timeout: Duration,
    ) -> Self {
        Self {
            large: std::sync::Arc::new(tokio::sync::Semaphore::new(large_permits)),
            large_timeout,
            small: std::sync::Arc::new(tokio::sync::Semaphore::new(small_bytes)),
            small_timeout,
        }
    }
}

/// The gateway's request body budgets.
static BODY_BUDGETS: std::sync::LazyLock<BodyBudgets> = std::sync::LazyLock::new(|| {
    BodyBudgets::new(
        crate::large_body_permits(),
        LARGE_BODY_READ_TIMEOUT,
        crate::SMALL_BODY_MEMORY_BUDGET_BYTES,
        SMALL_BODY_READ_TIMEOUT,
    )
});

/// What a body within [`crate::UNGATED_REQUEST_BODY_BYTES`] counts against
/// the small-body budget while it is read: the body and its text copied into
/// the parse (`eidola_common::engine_deployment::read_slot_bytes` without the
/// per-value term), at the length it declares, or at that limit when it
/// declares none. Its parse's nodes are counted once it has arrived
/// ([`small_body_parse_charge`]).
fn small_body_charge(declared: Option<u64>) -> u32 {
    let len = declared.unwrap_or(crate::UNGATED_REQUEST_BODY_BYTES as u64);
    let bytes = eidola_common::engine_deployment::read_slot_bytes(len, 0);
    u32::try_from(bytes).expect("a small body's charge fits a u32")
}

/// What the parse of a small body of `values` JSON values counts against the
/// small-body budget beside [`small_body_charge`]: the nodes of its trees
/// (`eidola_common::engine_deployment::PARSE_PER_VALUE_BYTES` a value), taken
/// after the values are counted and before anything is parsed.
fn small_body_parse_charge(values: usize) -> u32 {
    let bytes =
        (values as u64).saturating_mul(eidola_common::engine_deployment::PARSE_PER_VALUE_BYTES);
    u32::try_from(bytes).expect("a small body's parse charge fits a u32")
}

/// The hold a request body has on the memory set aside for unverified bodies
/// ([`BodyBudgets`]): taken before the body is read and kept while it and its
/// parse are held unverified (`None` only where a test builds a request by
/// hand).
pub struct BodyPermit(#[allow(dead_code)] Option<tokio::sync::OwnedSemaphorePermit>);

/// The body's bytes, within the size limit and held to the JSON shape limits
/// (see [`LoggedJson`]), read within the gateway's budgets ([`BODY_BUDGETS`]).
// The error is the refusal itself, built once and returned as the extractor's
// rejection.
#[allow(clippy::result_large_err)]
async fn checked_body<T>(
    req: Request,
) -> Result<(axum::http::request::Parts, axum::body::Bytes, BodyPermit), axum::response::Response> {
    checked_body_within::<T>(req, &BODY_BUDGETS).await
}

/// [`checked_body`] within `budgets`.
///
/// **Size.** A body that declares a length of at most
/// [`crate::UNGATED_REQUEST_BODY_BYTES`], or declares none, is read up to that
/// many bytes, under a share of the small-body budget ([`small_body_charge`]).
/// Once it has arrived and its values are counted, it takes its parse's
/// share too ([`small_body_parse_charge`]). One that declares more, up to
/// [`crate::MAX_REQUEST_BODY_BYTES`], takes one of the few large-body
/// permits, sized for the largest parse. Either is refused (503) when its
/// budget has no room, so the memory unverified bodies and their parses take is bounded;
/// one that declares more than that is refused (413) unread. A body is held in
/// one buffer as it arrives ([`read_whole`]), so it takes what it is counted
/// at however many TCP segments carry it.
///
/// **Time.** Every body is read under a deadline, and one that has not
/// arrived by then is refused (408). Its permit is released then, or when the
/// request is refused, completed, or dropped by a client that went away.
#[allow(clippy::result_large_err)]
async fn checked_body_within<T>(
    req: Request,
    budgets: &BodyBudgets,
) -> Result<(axum::http::request::Parts, axum::body::Bytes, BodyPermit), axum::response::Response> {
    use axum::http::StatusCode;
    let rejected =
        |class| crate::telemetry::metrics::body_rejected(std::any::type_name::<T>(), class);
    let too_large = || {
        rejected("too_large");
        refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "the request body is too large",
        )
    };
    let unreadable = |status| {
        rejected(if status == StatusCode::REQUEST_TIMEOUT {
            "read_timeout"
        } else {
            "unreadable"
        });
        refusal(status, "the request body could not be read")
    };
    let (parts, body) = req.into_parts();
    let declared = parts
        .headers
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    // Load, not an incident: `Overloaded` is answered without a log line.
    let no_room = |message: &str| {
        rejected("no_permit");
        ServerError::Overloaded(message.to_string()).into_response()
    };
    let (bytes, mut permit, small) = match declared {
        Some(len) if len > crate::MAX_REQUEST_BODY_BYTES as u64 => return Err(too_large()),
        Some(len) if len > crate::UNGATED_REQUEST_BODY_BYTES as u64 => {
            let Ok(permit) = budgets.large.clone().try_acquire_owned() else {
                return Err(no_room("too many large requests are being read; try again"));
            };
            let read = read_whole(body, len as usize, len as usize);
            match tokio::time::timeout(budgets.large_timeout, read).await {
                Ok(Ok(bytes)) => (bytes, permit, false),
                Ok(Err(_)) => return Err(unreadable(StatusCode::BAD_REQUEST)),
                Err(_) => return Err(unreadable(StatusCode::REQUEST_TIMEOUT)),
            }
        }
        _ => {
            let Ok(permit) = budgets
                .small
                .clone()
                .try_acquire_many_owned(small_body_charge(declared))
            else {
                return Err(no_room("too many requests are being read; try again"));
            };
            let limit = crate::UNGATED_REQUEST_BODY_BYTES;
            let read = read_whole(body, declared.map_or(0, |len| len as usize), limit);
            match tokio::time::timeout(budgets.small_timeout, read).await {
                Ok(Ok(bytes)) => (bytes, permit, true),
                Ok(Err(BodyReadError::TooLarge)) => return Err(too_large()),
                Ok(Err(BodyReadError::Broken)) => return Err(unreadable(StatusCode::BAD_REQUEST)),
                Err(_) => return Err(unreadable(StatusCode::REQUEST_TIMEOUT)),
            }
        }
    };
    // A malformed body goes on to axum's parse, which refuses it as it always has
    // (and, since the scan counts values as it goes, holds no more of them before
    // the error than the cap).
    use eidola_common::engine_protocol::{
        JsonShapeError, MAX_REQUEST_JSON_VALUES, check_request_json,
    };
    let values = match check_request_json(&bytes) {
        Ok(shape) => shape.values,
        // A value takes at least a byte.
        Err(JsonShapeError::Malformed) => bytes.len().min(MAX_REQUEST_JSON_VALUES),
        Err(shape @ (JsonShapeError::TooManyValues | JsonShapeError::TooDeep)) => {
            rejected(if shape == JsonShapeError::TooDeep {
                "too_deep"
            } else {
                "too_many_values"
            });
            return Err(ServerError::BadRequest {
                message: shape.to_string(),
            }
            .into_response());
        }
    };
    // A small body's parse is counted once its values are: a large body's
    // permit already holds the most any body's parse takes.
    if small {
        let Ok(nodes) = budgets
            .small
            .clone()
            .try_acquire_many_owned(small_body_parse_charge(values))
        else {
            return Err(no_room("too many requests are being read; try again"));
        };
        permit.merge(nodes);
    }
    Ok((parts, bytes, BodyPermit(Some(permit))))
}

/// Why [`read_whole`] could not read a body.
enum BodyReadError {
    /// It went past its limit.
    TooLarge,
    /// It failed to arrive whole.
    Broken,
}

/// The body's bytes, copied as they arrive into one buffer: `expected` bytes
/// at first (what it declares), grown only as more arrives, to `limit` at
/// most.
///
/// A frame hyper hands over is a slice of the read buffer it was read into,
/// at least 8 KiB, and keeps all of that buffer alive while it is held. A
/// body kept as its frames would hold a buffer per TCP segment, so one sent
/// a few bytes at a time would take hundreds of times its length, past what
/// the body budgets count. Each frame is copied and dropped instead, which
/// hands its buffer back to the connection for the next read: the body takes
/// its own length (at most twice that while growing past `expected`).
async fn read_whole(
    body: axum::body::Body,
    expected: usize,
    limit: usize,
) -> Result<axum::body::Bytes, BodyReadError> {
    use futures_util::StreamExt;
    let mut buf = Vec::with_capacity(expected.min(limit));
    let mut frames = body.into_data_stream();
    while let Some(frame) = frames.next().await {
        let frame = frame.map_err(|_| BodyReadError::Broken)?;
        let len = buf.len() + frame.len();
        if len > limit {
            return Err(BodyReadError::TooLarge);
        }
        if len > buf.capacity() {
            let grown = len.max(buf.capacity() * 2).min(limit);
            buf.reserve_exact(grown - buf.len());
        }
        buf.extend_from_slice(&frame);
    }
    Ok(buf.into())
}

/// A request over a body [`checked_body`] has already read and held to the
/// size limits, for axum's own extractors to parse: the router's limit for
/// unread bodies does not apply to it.
fn read_body(parts: axum::http::request::Parts, bytes: axum::body::Bytes) -> Request {
    let mut req = Request::from_parts(parts, axum::body::Body::from(bytes));
    axum::extract::DefaultBodyLimit::disable().apply(&mut req);
    req
}

/// axum's `Json` over `bytes`: its value, or its refusal, counted by class.
#[allow(clippy::result_large_err)]
async fn parse_logged<T, S>(
    parts: axum::http::request::Parts,
    bytes: axum::body::Bytes,
    state: &S,
) -> Result<T, axum::response::Response>
where
    Json<T>: FromRequest<S, Rejection = JsonRejection>,
    S: Send + Sync,
{
    match Json::<T>::from_request(read_body(parts, bytes), state).await {
        Ok(Json(value)) => Ok(value),
        Err(rejection) => {
            // Class only — the rejection's message can quote body
            // values (see the type-level privacy note).
            let (class, message) = match &rejection {
                JsonRejection::JsonDataError(_) => (
                    "data",
                    "the request body does not match the expected schema",
                ),
                JsonRejection::JsonSyntaxError(_) => {
                    ("syntax", "the request body is not valid JSON")
                }
                JsonRejection::MissingJsonContentType(_) => (
                    "missing_content_type",
                    "expected a request with `Content-Type: application/json`",
                ),
                JsonRejection::BytesRejection(_) => ("bytes", "the request body could not be read"),
                _ => ("other", "invalid request body"),
            };
            crate::telemetry::metrics::body_rejected(std::any::type_name::<T>(), class);
            Err(refusal(rejection.status(), message))
        }
    }
}

/// A body refusal: `status`, and a fixed message that quotes nothing from the
/// request.
fn refusal(status: axum::http::StatusCode, message: &'static str) -> axum::response::Response {
    (
        status,
        Json(ErrorResponse::new(message, "invalid_request_error")),
    )
        .into_response()
}

/// The chat request: [`LoggedJson`]'s checks and refusals, keeping the body's
/// bytes with the strict parse. A request bound for an Eidola-hosted engine
/// is forwarded from its bytes (`engine_trust::protocol::ValidatedRequest`),
/// whose only constructor parses exactly those bytes.
///
/// The content type and the JSON syntax are checked first by axum's own
/// extractor over a parse that keeps nothing; a body that fails any check is
/// refused by axum's parse of the strict type, exactly as before.
pub struct ChatRequest(pub ValidatedRequest, pub BodyPermit);

impl<S: Send + Sync> FromRequest<S> for ChatRequest {
    type Rejection = axum::response::Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let (parts, bytes, permit) = checked_body::<ChatCompletionRequest>(req).await?;
        let shape_ok = Json::<serde::de::IgnoredAny>::from_request(
            read_body(parts.clone(), bytes.clone()),
            state,
        )
        .await
        .is_ok();
        if shape_ok && let Ok(validated) = ValidatedRequest::from_bytes(bytes.clone()) {
            return Ok(Self(validated, permit));
        }
        parse_logged::<ChatCompletionRequest, S>(parts, bytes.clone(), state).await?;
        // axum accepted a body the strict parse refused; both parse the same
        // bytes with the same type, so this is not reached.
        ValidatedRequest::from_bytes(bytes)
            .map(|validated| Self(validated, permit))
            .map_err(|_| {
                ServerError::BadRequest {
                    message: "invalid request body".to_string(),
                }
                .into_response()
            })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// A request's inputs as if recorded and served by `state`, with nothing
    /// on any row (`RecordedSpend::unrecorded`).
    pub(crate) fn paid_inputs(
        state: &super::AppState,
        acts: Vec<super::ActSpend>,
        shares: Vec<u128>,
    ) -> super::PaidInputs {
        super::PaidInputs(
            acts.into_iter()
                .zip(shares)
                .map(|(act, share)| {
                    super::RecordedSpend::unrecorded(&state.live_spends, act, share)
                })
                .collect(),
        )
    }

    impl super::RequestLimit {
        /// A limit at `deadline` alone, on a live set of its own.
        pub(crate) fn at(deadline: tokio::time::Instant) -> Self {
            Self {
                deadline,
                live: Default::default(),
            }
        }
    }

    use super::*;
    use crate::backend::PRICING_SCALE_FACTOR;

    #[tokio::test]
    async fn database_failure_only_fails_readiness() {
        use tower::ServiceExt;

        let state = crate::credentials::tests::unreachable_state(Default::default());
        state.db_pool.close();
        let (router, _) = crate::build_router().with_state(state).split_for_parts();
        let app = padding::shape(router);
        for (path, expected, body) in [
            ("/health/live", StatusCode::OK, "ok"),
            (
                "/health/ready",
                StatusCode::SERVICE_UNAVAILABLE,
                "unavailable",
            ),
            ("/health", StatusCode::OK, r#"{"status":"ok"}"#),
        ] {
            let req = Request::builder()
                .uri(path)
                .body(axum::body::Body::empty())
                .unwrap();
            let response = app.clone().oneshot(req).await.unwrap();
            assert_eq!(response.status(), expected, "{path}");
            assert_eq!(
                response.headers()[header::CACHE_CONTROL],
                "no-store, no-transform"
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(bytes.len(), padding::MIN_BODY_BUCKET);
            assert_eq!(std::str::from_utf8(&bytes).unwrap().trim_end(), body);
        }
    }

    #[tokio::test]
    #[ignore = "requires DATABASE_URL"]
    async fn readiness_recovers_when_a_database_connection_is_free() {
        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").unwrap(),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let state = AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            pool.clone(),
            [0; 32],
            Default::default(),
            None,
            None,
        );
        let mut held = Vec::new();
        for _ in 0..pool.status().max_size {
            held.push(pool.get().await.unwrap());
        }
        let check = async || ready(State(state.clone())).await.into_response().status();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), check())
                .await
                .unwrap(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(held);
        assert_eq!(check().await, StatusCode::OK);
    }

    /// Readiness needs the migration this build needs, or a later one, and
    /// says once in the log when a database lacks it.
    #[tokio::test]
    #[ignore = "requires DATABASE_URL"]
    async fn readiness_needs_the_schema_migration() {
        use eidola_postgres::has_migration;

        use crate::db::SCHEMA_MIGRATION;

        let pool = eidola_postgres::create_pool(
            &std::env::var("DATABASE_URL").unwrap(),
            None,
            eidola_postgres::test_support::ssl_cert().as_deref(),
            eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
        )
        .unwrap();
        let client = pool.get().await.unwrap();
        for (number, has) in [
            (SCHEMA_MIGRATION - 1, true),
            (SCHEMA_MIGRATION, true),
            (SCHEMA_MIGRATION + 1000, false),
        ] {
            assert_eq!(has_migration(&client, number).await.unwrap(), has);
        }
        // A database from before migrations were recorded, then one whose
        // grants were not applied after it.
        client
            .batch_execute("BEGIN; SET LOCAL search_path = pg_catalog")
            .await
            .unwrap();
        assert!(!has_migration(&client, SCHEMA_MIGRATION).await.unwrap());
        client
            .batch_execute("ROLLBACK; BEGIN; SET LOCAL ROLE pg_monitor")
            .await
            .unwrap();
        assert!(!has_migration(&client, SCHEMA_MIGRATION).await.unwrap());
        client.batch_execute("ROLLBACK").await.unwrap();
        // Any other failure is the database's, not its schema's.
        client.simple_query("BEGIN").await.unwrap();
        assert!(client.simple_query("SELECT 1/0").await.is_err());
        assert!(has_migration(&client, SCHEMA_MIGRATION).await.is_err());
    }

    #[tokio::test]
    async fn a_schema_behind_this_build_is_logged_once() {
        let state = crate::credentials::tests::unreachable_state(Default::default());
        assert!(!state.schema_seen(true));
        assert!(state.schema_seen(false));
        assert!(!state.schema_seen(false));
        assert!(state.schema_seen(true));
        assert!(!state.schema_seen(true));
    }

    /// Readiness asks the database a question of its own: a connection the
    /// pool hands out that cannot answer one is not ready, whatever the
    /// pool's recycling policy checked before handing it out.
    #[tokio::test]
    #[ignore = "requires DATABASE_URL"]
    async fn readiness_queries_the_connection_it_checks_out() {
        use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod};

        for recycling in [RecyclingMethod::Verified, RecyclingMethod::Fast] {
            let config =
                eidola_postgres::parse_database_url(&std::env::var("DATABASE_URL").unwrap())
                    .unwrap();
            let tls = eidola_postgres::tls_connector(
                eidola_postgres::test_support::ssl_cert().as_deref(),
            )
            .unwrap();
            let manager = ManagerConfig {
                recycling_method: recycling,
            };
            let pool = Pool::builder(Manager::from_config(config, tls, manager))
                .max_size(1)
                .build()
                .unwrap();
            let state = AppState::new(
                crate::backend::Catalog::new(None).unwrap(),
                None,
                pool.clone(),
                [0; 32],
                Default::default(),
                None,
                None,
            );
            let check = async || ready(State(state.clone())).await.into_response().status();
            assert_eq!(check().await, StatusCode::OK);
            // Return the pool's one connection inside an aborted transaction:
            // it is open, and answers every query with an error.
            {
                let client = pool.get().await.unwrap();
                client.simple_query("BEGIN").await.unwrap();
                assert!(client.simple_query("SELECT 1/0").await.is_err());
            }
            assert_eq!(check().await, StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    /// Compute the worst-case cost in credits for a request — the hold it must
    /// present, exactly ([`RequestPrice::hold`]).
    ///
    /// The client sizes its hold with the identical function of the identical
    /// request (`eidola_common::pricing`), so the client and server go/no-go
    /// decisions agree bit-for-bit.
    pub(crate) fn worst_case_cost(request: &ChatCompletionRequest, model: &Model) -> Option<u128> {
        RequestPrice::of(request, model).hold()
    }

    /// The extractor's result over `body`: the value, or the refusal's status and text.
    async fn extract(body: String) -> Result<serde_json::Value, (axum::http::StatusCode, String)> {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();
        match LoggedJson::<serde_json::Value>::from_request(req, &()).await {
            Ok(LoggedJson(v)) => Ok(v),
            Err(response) => {
                let status = response.status();
                let text = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                Err((status, String::from_utf8_lossy(&text).into_owned()))
            }
        }
    }

    /// The extractor's result as status and text, for comparing refusals.
    async fn refusal_of(response: axum::response::Response) -> (axum::http::StatusCode, String) {
        let status = response.status();
        let text = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&text).into_owned())
    }

    fn chat_request(body: &str, content_type: Option<&str>) -> Request {
        let mut builder = Request::builder().method("POST");
        if let Some(content_type) = content_type {
            builder = builder.header("content-type", content_type);
        }
        builder
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

    /// The chat extractor keeps the exact body bytes with the strict parse,
    /// and refuses everything the plain extractor refuses, identically.
    #[tokio::test]
    async fn the_chat_extractor_keeps_the_bytes_and_refuses_as_before() {
        let valid = r#"{"model":"m", "messages":[{"role":"user","content":"hi"}]}"#;
        let ChatRequest(validated, _) =
            ChatRequest::from_request(chat_request(valid, Some("application/json")), &())
                .await
                .unwrap_or_else(|_| panic!("accepted"));
        assert_eq!(validated.raw(), valid.as_bytes());
        assert_eq!(validated.request().model, "m");

        let deep = format!("{}{}", "[".repeat(65), "]".repeat(65));
        let cases: Vec<(String, Option<&str>)> = vec![
            (
                r#"{"model":"m","messages":[],"extra":1}"#.into(),
                Some("application/json"),
            ),
            (
                r#"{"model":"m","messages":"#.into(),
                Some("application/json"),
            ),
            (
                r#"{"model":7,"messages":[]}"#.into(),
                Some("application/json"),
            ),
            (valid.into(), None),
            (valid.into(), Some("text/plain")),
            (deep, Some("application/json")),
        ];
        for (body, content_type) in cases {
            let chat = match ChatRequest::from_request(chat_request(&body, content_type), &()).await
            {
                Ok(_) => panic!("accepted {body:?}"),
                Err(response) => refusal_of(response).await,
            };
            let plain = match LoggedJson::<ChatCompletionRequest>::from_request(
                chat_request(&body, content_type),
                &(),
            )
            .await
            {
                Ok(_) => panic!("the plain extractor accepted {body:?}"),
                Err(response) => refusal_of(response).await,
            };
            assert_eq!(chat, plain, "{body:?} {content_type:?}");
        }
        // A suffixed JSON media type is JSON to both.
        assert!(
            ChatRequest::from_request(chat_request(valid, Some("application/vnd.x+json")), &())
                .await
                .is_ok()
        );
    }

    /// The size limits on the shaped router, at their boundaries: a body that
    /// declares its length is read up to `MAX_REQUEST_BODY_BYTES` (24 MiB,
    /// what a node reads less what forwarding can add) and refused one byte
    /// past it; one that declares none is read up to
    /// `UNGATED_REQUEST_BODY_BYTES`; a large body is read only under a
    /// permit, and refused while none is free. Every refusal says what it is
    /// and is padded like any other response.
    #[tokio::test]
    async fn request_bodies_are_held_to_the_size_limits() {
        use axum::http::StatusCode;
        use tower::ServiceExt;
        async fn body_only(LoggedJson(_): LoggedJson<serde_json::Value>) -> &'static str {
            "ok"
        }
        let (router, _) = crate::build_router()
            .route("/body", axum::routing::post(body_only))
            .with_state(crate::credentials::tests::unreachable_state(
                Default::default(),
            ))
            .split_for_parts();
        let app = padding::shape(router);
        let post = async |len: usize, declared: bool| {
            let mut request = Request::builder()
                .method("POST")
                .uri("/body")
                .header("content-type", "application/json");
            if declared {
                request = request.header("content-length", len);
            }
            let body = format!("\"{}\"", "x".repeat(len - 2));
            let response = app
                .clone()
                .oneshot(request.body(axum::body::Body::from(body)).unwrap())
                .await
                .unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            assert!(bytes.len().is_power_of_two() && bytes.len() >= padding::MIN_BODY_BUCKET);
            (status, String::from_utf8_lossy(&bytes).into_owned())
        };

        const MAX: usize = 24 * 1024 * 1024;
        const UNGATED: usize = 2 * 1024 * 1024;
        assert_eq!(crate::MAX_REQUEST_BODY_BYTES, MAX);
        assert_eq!(crate::UNGATED_REQUEST_BODY_BYTES, UNGATED);
        const {
            assert!(
                MAX + eidola_common::engine_protocol::FORWARDED_BODY_GROWTH_BYTES
                    <= eidola_common::engine_protocol::MAX_REQUEST_BODY_BYTES
            )
        };

        assert_eq!(post(MAX, true).await.0, StatusCode::OK);
        let (status, text) = post(MAX + 1, true).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(text.contains("the request body is too large"), "{text}");

        // Without a declared length, the ungated limit is the limit.
        assert_eq!(post(UNGATED, false).await.0, StatusCode::OK);
        let (status, text) = post(UNGATED + 1, false).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(text.contains("the request body is too large"), "{text}");

        // With every permit taken, a large body is refused and a small one
        // is still read.
        let permits = crate::large_body_permits();
        assert_eq!(permits, 9);
        let held = BODY_BUDGETS
            .large
            .acquire_many(permits as u32)
            .await
            .unwrap();
        let (status, text) = post(UNGATED + 1, true).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("too many large requests"), "{text}");
        assert_eq!(post(UNGATED, true).await.0, StatusCode::OK);
        drop(held);
        assert_eq!(post(UNGATED + 1, true).await.0, StatusCode::OK);
        assert_eq!(BODY_BUDGETS.large.available_permits(), permits);
    }

    /// A request whose body sends `sent` and then nothing more, declaring
    /// `declared` as its length (or nothing, sent chunked).
    fn stalled_request(sent: &'static [u8], declared: Option<usize>) -> Request {
        use futures_util::StreamExt;
        let body =
            futures_util::stream::iter([Ok::<_, std::io::Error>(bytes::Bytes::from_static(sent))])
                .chain(futures_util::stream::pending());
        let mut builder = Request::builder()
            .method("POST")
            .header("content-type", "application/json");
        if let Some(len) = declared {
            builder = builder.header("content-length", len);
        }
        builder.body(axum::body::Body::from_stream(body)).unwrap()
    }

    /// Budgets for the tests: `small` bytes for small bodies, and short
    /// deadlines.
    fn test_budgets(small: usize, timeout: Duration) -> BodyBudgets {
        BodyBudgets::new(1, timeout, small, timeout)
    }

    async fn read_within(
        request: Request,
        budgets: &BodyBudgets,
    ) -> Result<BodyPermit, (axum::http::StatusCode, String)> {
        match checked_body_within::<serde_json::Value>(request, budgets).await {
            Ok((_, _, permit)) => Ok(permit),
            Err(response) => Err(refusal_of(response).await),
        }
    }

    /// **Every body is read under a deadline, and gives its budget back.**
    /// A body that stops arriving short of what it declares (well under the
    /// ungated limit, at it, or past it under a large-body permit) or that
    /// declares nothing is refused 408 at the deadline, and its share of the
    /// budget is free again.
    #[tokio::test]
    async fn an_incomplete_body_times_out_and_releases_its_budget() {
        use axum::http::StatusCode;
        let timeout = Duration::from_millis(200);
        let small = small_body_charge(None) as usize;
        let budgets = test_budgets(small, timeout);
        for declared in [
            Some(100),
            Some(crate::UNGATED_REQUEST_BODY_BYTES),
            Some(crate::UNGATED_REQUEST_BODY_BYTES + 1),
            None,
        ] {
            let read = read_within(stalled_request(b"{\"a\":", declared), &budgets);
            let Ok(refused) = tokio::time::timeout(timeout * 10, read).await else {
                panic!("{declared:?}: an incomplete body was waited on past its deadline");
            };
            let Err((status, text)) = refused else {
                panic!("{declared:?}: an incomplete body was read");
            };
            assert_eq!(status, StatusCode::REQUEST_TIMEOUT, "{declared:?}: {text}");
            assert_eq!(budgets.small.available_permits(), small, "{declared:?}");
            assert_eq!(budgets.large.available_permits(), 1, "{declared:?}");
        }
    }

    /// **Small bodies share one budget.** While bodies being read hold it
    /// all, the next is refused at once (503, with `Retry-After`), not
    /// queued; a reader dropped by a client that went away gives its share
    /// back, and a body that arrives whole is read.
    #[tokio::test]
    async fn small_bodies_cannot_exceed_their_budget() {
        use axum::http::StatusCode;
        let each = small_body_charge(Some(1_000)) as usize;
        let budgets = std::sync::Arc::new(test_budgets(2 * each, Duration::from_secs(60)));
        let stalled: Vec<_> = (0..2)
            .map(|_| {
                let budgets = budgets.clone();
                tokio::spawn(async move {
                    read_within(stalled_request(b"{", Some(1_000)), &budgets).await
                })
            })
            .collect();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while budgets.small.available_permits() > 0 {
            assert!(
                std::time::Instant::now() < until,
                "the stalled bodies took no budget"
            );
            tokio::task::yield_now().await;
        }

        let request = |body: &'static str| {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .header("content-length", body.len())
                .body(axum::body::Body::from(body))
                .unwrap()
        };
        let refused = checked_body_within::<serde_json::Value>(request("{}"), &budgets)
            .await
            .err()
            .expect("a body past the budget is refused");
        assert_eq!(
            refused
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .unwrap(),
            "1"
        );
        let (status, text) = refusal_of(refused).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(text.contains("too many requests are being read"), "{text}");

        for reader in stalled {
            reader.abort();
            let _ = reader.await;
        }
        assert_eq!(budgets.small.available_permits(), 2 * each);
        let permit = read_within(request("{}"), &budgets).await.unwrap();
        assert_eq!(
            budgets.small.available_permits(),
            2 * each - small_body_charge(Some(2)) as usize - small_body_parse_charge(1) as usize,
            "a body read holds its share, and its parse's, while it is held"
        );
        drop(permit);
        assert_eq!(budgets.small.available_permits(), 2 * each);
    }

    /// **A small body's parse is counted by its values.** A body that fits
    /// the budget as bytes but not with its parse's nodes is refused (503)
    /// before anything is parsed, and gives back what it took; with room for
    /// both, it holds both until it is dropped.
    #[tokio::test]
    async fn a_small_bodys_parse_is_counted_by_its_values() {
        use axum::http::StatusCode;
        let values = 1_000;
        let body = format!("[{}0]", "0,".repeat(values - 1));
        let request = || {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .header("content-length", body.len())
                .body(axum::body::Body::from(body.clone()))
                .unwrap()
        };
        let read = small_body_charge(Some(body.len() as u64)) as usize;
        let counted = eidola_common::engine_protocol::check_request_json(body.as_bytes())
            .unwrap()
            .values;
        let parse = small_body_parse_charge(counted) as usize;
        assert!(parse > read, "the nodes outweigh the text here");

        let tight = test_budgets(read + parse - 1, Duration::from_secs(60));
        let (status, text) = read_within(request(), &tight).await.err().unwrap();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{text}");
        assert_eq!(tight.small.available_permits(), read + parse - 1);

        let room = test_budgets(read + parse, Duration::from_secs(60));
        let permit = read_within(request(), &room).await.unwrap();
        assert_eq!(room.small.available_permits(), 0);
        drop(permit);
        assert_eq!(room.small.available_permits(), read + parse);
    }

    /// Chat, recovery and issuance read their bodies through the same
    /// checks: each refuses a body past the JSON value limit with the same
    /// fixed refusal, which only that collection path gives.
    #[tokio::test]
    async fn every_body_route_reads_through_the_same_checks() {
        use tower::ServiceExt;
        let (router, _) = crate::build_router()
            .with_state(crate::credentials::tests::unreachable_state(
                Default::default(),
            ))
            .split_for_parts();
        let too_many = format!(
            "[{}0]",
            "0,".repeat(eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES)
        );
        for path in [
            "/v1/chat/completions",
            "/v1/credentials/refund",
            "/v1/credentials/issue",
        ] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(too_many.clone()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let (status, text) = refusal_of(response).await;
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{path}");
            assert!(text.contains("JSON values"), "{path}: {text}");
        }
    }

    /// A body past the engine's JSON value or depth limit is refused with a 400 before
    /// anything is parsed; one at the limits, and a malformed one, go on as before.
    #[tokio::test]
    async fn a_body_past_the_json_shape_limits_is_refused() {
        use eidola_common::engine_protocol::{MAX_REQUEST_JSON_DEPTH, MAX_REQUEST_JSON_VALUES};
        let bad = axum::http::StatusCode::BAD_REQUEST;
        let values = |n: usize| format!("[{}0]", "0,".repeat(n - 2));
        assert!(extract(values(MAX_REQUEST_JSON_VALUES)).await.is_ok());
        let (status, text) = extract(values(MAX_REQUEST_JSON_VALUES + 1))
            .await
            .unwrap_err();
        assert_eq!(status, bad);
        assert!(text.contains("JSON values"), "{text}");
        let nested = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));
        assert!(extract(nested(MAX_REQUEST_JSON_DEPTH)).await.is_ok());
        let (status, text) = extract(nested(MAX_REQUEST_JSON_DEPTH + 1))
            .await
            .unwrap_err();
        assert_eq!(status, bad);
        assert!(text.contains("deeper"), "{text}");
        // Malformed JSON is axum's refusal, unchanged.
        let (status, _) = extract("[1,".into()).await.unwrap_err();
        assert_eq!(status, bad);
        // A body past the value limit is refused for it whatever its strings
        // hold: one that is not UTF-8 never reaches a parser that allocates
        // per value.
        let mut hostile = values(MAX_REQUEST_JSON_VALUES + 1).into_bytes();
        let end = hostile.len() - 1;
        hostile.splice(end..end, *b",\"\xff\"");
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(hostile))
            .unwrap();
        let Err(response) = LoggedJson::<serde_json::Value>::from_request(req, &()).await else {
            panic!("accepted");
        };
        let (status, text) = refusal_of(response).await;
        assert_eq!(status, bad);
        assert!(text.contains("JSON values"), "{text}");
    }
    use crate::types::{
        Capability, Modality, ModelCapabilities, ModelPricing, OutputBudgetClass,
        PinnedWeightsCapability, PromptCacheCapability, ScaledPrice,
    };

    /// A token-priced model with easy integer math at `PRICING_SCALE_FACTOR`:
    /// 1 credit per prompt token, 2 credits per completion token.
    /// **A chat request that does not ask for a stream is refused before
    /// anything is spent**, ahead of every check of its credentials: here a
    /// credential that would itself be refused, which a request asking for a
    /// stream is refused for instead. The refusal names what to change.
    #[tokio::test]
    async fn a_request_that_does_not_ask_for_a_stream_is_refused_before_any_spend() {
        let state = crate::AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            eidola_postgres::create_pool(
                "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
                None,
                None,
                eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
            )
            .unwrap(),
            [0u8; 32],
            std::sync::Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
        );
        let ask = |stream: &str| {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{stream},"credentials":[{{"token":"not-a-token","refund_key":"{}"}}]}}"#,
                "0".repeat(64)
            );
            ChatRequest(
                ValidatedRequest::from_bytes(axum::body::Bytes::from(body)).unwrap(),
                BodyPermit(None),
            )
        };
        for blocking in ["", r#","stream":false"#] {
            let refused = chat_completions(
                State(state.clone()),
                axum::http::HeaderMap::new(),
                ask(blocking),
            )
            .await
            .unwrap_err();
            let ServerError::BadRequest { message } = &refused else {
                panic!("refused as a bad request: {refused:?}");
            };
            assert!(message.contains("`stream` to true"), "{message}");
            assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);
        }
        let streamed = chat_completions(
            State(state.clone()),
            axum::http::HeaderMap::new(),
            ask(r#","stream":true"#),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(streamed, ServerError::Unauthorized { .. }),
            "a request asking for a stream reaches its credential's checks: {streamed:?}"
        );
    }

    /// **A request no node would serve is refused before any spend**, ahead
    /// of every check of its credentials: here a credential that would itself
    /// be refused, which the request is refused for instead.
    #[tokio::test]
    async fn a_request_a_node_would_refuse_is_refused_before_any_spend() {
        let state = crate::AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            eidola_postgres::create_pool(
                "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
                None,
                None,
                eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
            )
            .unwrap(),
            [0u8; 32],
            std::sync::Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
        );
        let ask = |extra: &str| {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":true{extra},"credentials":[{{"token":"not-a-token","refund_key":"{}"}}]}}"#,
                "0".repeat(64)
            );
            ChatRequest(
                ValidatedRequest::from_bytes(axum::body::Bytes::from(body)).unwrap(),
                BodyPermit(None),
            )
        };
        for unserved in [
            r#","tool_choice":"required""#,
            r#","tools":[{"type":"function","function":{"name":"f","strict":true}}]"#,
            r#","temperature":-1"#,
            r#","stop":"""#,
        ] {
            let refused = chat_completions(
                State(state.clone()),
                axum::http::HeaderMap::new(),
                ask(unserved),
            )
            .await
            .unwrap_err();
            assert!(
                matches!(refused, ServerError::BadRequest { .. }),
                "{unserved}: {refused:?}"
            );
        }
        let served = chat_completions(State(state.clone()), axum::http::HeaderMap::new(), ask(""))
            .await
            .unwrap_err();
        assert!(
            matches!(served, ServerError::Unauthorized { .. }),
            "a request a node serves reaches its credential's checks: {served:?}"
        );
    }

    /// **A malformed model reference is refused before any spend**, ahead of
    /// every check of its credentials (here a credential that would itself be
    /// refused), as `invalid_model_reference`. A well-formed reference that
    /// names no model still reaches the credential's checks, to be refused
    /// after the spend and charged the request fee. So do the structural
    /// `cached_prefix` refusals: they are the node's subset, refused first.
    #[tokio::test]
    async fn a_malformed_model_reference_is_refused_before_any_spend() {
        let state = crate::AppState::new(
            crate::backend::Catalog::new(None).unwrap(),
            None,
            eidola_postgres::create_pool(
                "postgres://nobody@127.0.0.1:1/none?sslmode=verify-full",
                None,
                None,
                eidola_common::env::DEFAULT_DATABASE_POOL_SIZE,
            )
            .unwrap(),
            [0u8; 32],
            std::sync::Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
            None,
            None,
        );
        let ask = |model: &str, extra: &str| {
            let body = format!(
                r#"{{"model":{},"messages":[{{"role":"user","content":"hi"}}],"stream":true{extra},"credentials":[{{"token":"not-a-token","refund_key":"{}"}}]}}"#,
                serde_json::to_string(model).unwrap(),
                "0".repeat(64)
            );
            ChatRequest(
                ValidatedRequest::from_bytes(axum::body::Bytes::from(body)).unwrap(),
                BodyPermit(None),
            )
        };
        let answer = |model: &str, extra: &str| {
            chat_completions(
                State(state.clone()),
                axum::http::HeaderMap::new(),
                ask(model, extra),
            )
        };
        let hex = "a".repeat(64);
        for malformed in [
            String::new(),
            "bad@ref".to_string(),
            "m@sha256:".to_string(),
            format!("sha256:{}", "A".repeat(64)),
            format!("sha256:{}", &hex[1..]),
            format!("m@sha256:{hex}0"),
        ] {
            let refused = answer(&malformed, "").await.unwrap_err();
            assert!(
                matches!(
                    refused,
                    ServerError::ModelReference(crate::models::ModelRefError::Malformed)
                ),
                "{malformed:?}: {refused:?}"
            );
            assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(refused.label(), "invalid_model_reference");
        }
        // Well-formed and unknown: on to the credentials, to be paid for.
        for unknown in [
            "m".to_string(),
            format!("sha256:{hex}"),
            format!("m@sha256:{hex}"),
        ] {
            let reached = answer(&unknown, "").await.unwrap_err();
            assert!(
                matches!(reached, ServerError::Unauthorized { .. }),
                "{unknown:?} reaches its credential's checks: {reached:?}"
            );
        }
        // A declared cached prefix without its key, or with no cached token,
        // is refused before any spend too.
        let key = format!(r#","cache_key":"{}""#, "A".repeat(43));
        for undeclarable in [
            r#","cached_prefix":{"cached_tokens":1,"new_tokens":1}"#.to_string(),
            format!(r#"{key},"cached_prefix":{{"cached_tokens":0,"new_tokens":1}}"#),
        ] {
            let refused = answer("m", &undeclarable).await.unwrap_err();
            assert!(
                matches!(refused, ServerError::BadRequest { .. }),
                "{undeclarable}: {refused:?}"
            );
        }
        let declared = format!(r#"{key},"cached_prefix":{{"cached_tokens":1,"new_tokens":1}}"#);
        let reached = answer("m", &declared).await.unwrap_err();
        assert!(
            matches!(reached, ServerError::Unauthorized { .. }),
            "a well-formed declaration reaches its credential's checks: {reached:?}"
        );
    }

    pub(crate) fn test_model() -> Model {
        Model {
            id: "test-model".to_string(),
            sha256: "3".repeat(64),
            tags: vec![],
            architecture: "MimoV26Flash".to_string(),
            weights: crate::types::WeightsProvenance {
                repo: "example/fixture".to_string(),
                revision: "4".repeat(40),
                files: vec![],
            },
            lifecycle: crate::types::ModelLifecycle {
                status: crate::types::LifecycleStatus::Current,
                retire_after: None,
            },
            deployments: vec![],
            name: "Test Model".to_string(),
            description: String::new(),
            context_length: 8192,
            max_output_tokens: Some(4096),
            output_budget_class: OutputBudgetClass::Standard,
            capabilities: ModelCapabilities {
                tool_calling: Capability::new(true),
                reasoning: Capability::new(false),
                input_modalities: vec![Modality::Text],
                output_modalities: vec![Modality::Text],
                prompt_cache: PromptCacheCapability::unsupported(),
                pinned_weights: PinnedWeightsCapability {
                    supported: true,
                    sha256: Some("3".repeat(64)),
                    repo: Some("example/test-model".to_string()),
                    revision: Some("4".repeat(40)),
                },
            },
            pricing: ModelPricing {
                prompt_tiers: Vec::new(),
                per_prompt_token: ScaledPrice {
                    value: PRICING_SCALE_FACTOR,
                    scale_factor: PRICING_SCALE_FACTOR,
                },
                per_completion_token: ScaledPrice {
                    value: 2 * PRICING_SCALE_FACTOR,
                    scale_factor: PRICING_SCALE_FACTOR,
                },
                per_cached_prompt_token: None,
                per_request: None,
            },
        }
    }

    /// Parse a request from the exact JSON shape a client sends, so byte
    /// counting exercises the real deserialization path.
    fn request(contents: &[&str], max_completion_tokens: u32) -> ChatCompletionRequest {
        let messages: Vec<serde_json::Value> = contents
            .iter()
            .map(|c| serde_json::json!({"role": "user", "content": c}))
            .collect();
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }))
        .expect("valid request")
    }

    /// Parse a chunk from the exact JSON shape the upstream sends.
    fn chunk(json: serde_json::Value) -> ChatCompletionChunk {
        serde_json::from_value(json).expect("valid chunk")
    }

    fn tiered_model() -> Model {
        let mut model = cached_model();
        model.context_length = 1_048_576;
        model.pricing = serde_json::from_str(include_str!(
            "../../eidola-common/tests/fixtures/prompt-tier-pricing.json"
        ))
        .unwrap();
        model
    }

    #[test]
    fn gateway_and_client_have_identical_candidate_holds() {
        let base = RequestPrice::of(&request(&["hi"], 100), &tiered_model());
        // The app-core fixture test checks these same golden values.
        for (length, counted_hold, declared_hold) in [
            (2000, 3100, 1601),
            (2001, 5802, 2802),
            (4000, 9800, 3802),
            (4001, 17029, 5029),
            (4002, 17033, 5030),
        ] {
            for (prompt, expected) in [
                (
                    Prompt::Counted {
                        chargeable_tokens: length,
                    },
                    counted_hold,
                ),
                (
                    Prompt::Declared {
                        cached_tokens: length - 1,
                        new_tokens: 1,
                    },
                    declared_hold,
                ),
            ] {
                let price = RequestPrice { prompt, ..base };
                assert_eq!(price.hold(), Some(expected));
                assert!(check_hold_equals_worst_case(expected, &price).is_ok());
                for wrong in [expected - 1, expected + 1] {
                    assert!(check_hold_equals_worst_case(wrong, &price).is_err());
                }
            }
        }
    }

    #[test]
    fn a_large_byte_bound_does_not_select_the_settlement_tier() {
        let mut model = tiered_model();
        model.pricing.prompt_tiers.truncate(1);
        model.pricing.prompt_tiers[0].prompt_tokens_gte = 262_145;
        let req = request(&[&"cat ".repeat(100_000)], 8192);
        let bound = priced_prompt(&req, &model).token_limit();
        assert!(bound > 262_145);
        let price = RequestPrice::of(&req, &model);
        assert_eq!(price.hold(), Some(FEE + u128::from(bound) * 2 + 8192 * 8));
        assert_eq!(price.charge(100_000, 100), Some(FEE + 100_000 + 100));
        assert_eq!(price.charge(262_144, 100), Some(FEE + 262_144 + 100));
        assert_eq!(
            price.charge(262_145, 100),
            Some(FEE + 262_145 * 2 + 100 * 8)
        );
    }

    /// A counted prompt whose byte bound passes the model's window is held as
    /// one at exactly the window, the bound the client computes too.
    #[test]
    fn a_counted_bound_past_the_window_is_held_at_the_window() {
        let model = test_model();
        let req = request(&[&"x".repeat(30_000)], 100);
        assert!(chargeable_prompt_tokens_for(&req) > model.context_length);
        let price = RequestPrice::of(&req, &model);
        assert_eq!(
            price.prompt,
            Prompt::counted(chargeable_prompt_tokens_for(&req), model.context_length)
        );
        assert_eq!(price.prompt.token_limit(), 8192);
        let hold = FEE + 8192 + 100 * 2;
        assert_eq!(price.hold(), Some(hold));
        assert!(check_hold_equals_worst_case(hold, &price).is_ok());
        assert_eq!(price.charge(u64::MAX, u64::MAX), Some(hold));
        assert_eq!(price.charge(8000, 100), Some(FEE + 8000 + 100 * 2));
    }

    /// Qwen4-35B-A3B as the compiled catalog serves it: about 900,000 real
    /// tokens of prompt, with its whole output ceiling, hold what a prompt
    /// at exactly its window holds, under one standard credential.
    #[test]
    fn qwen4s_worst_hold_is_under_one_standard_credential() {
        let model = crate::backend::Catalog::new(None)
            .unwrap()
            .resolve("qwen4-35b-a3b")
            .unwrap()
            .model;
        assert_eq!(model.context_length, 1_048_576);
        let ceiling = model.max_output_tokens.unwrap();
        let req = request(
            &[&"hello ".repeat(900_000)],
            u32::try_from(ceiling).unwrap(),
        );
        let bound = chargeable_prompt_tokens_for(&req);
        assert!(bound > 3 * model.context_length, "{bound}");
        let price = RequestPrice::of(&req, &model);
        let at_window = Prompt::Counted {
            chargeable_tokens: model.context_length,
        };
        assert_eq!(price.prompt, at_window);
        // 1,048,576 × 0.63 = 660,603; 65,536 × 1.63 = 106,824.
        let hold = FEE + 660_603 + 106_824;
        assert_eq!(price.hold(), Some(hold));
        assert!(hold < 1_000_000);
        assert!(check_hold_equals_worst_case(hold, &price).is_ok());
        for reported in [900_000, model.context_length, u64::MAX] {
            assert!(price.charge(reported, ceiling).unwrap() <= hold);
        }
        assert_eq!(price.charge(u64::MAX, u64::MAX), Some(hold));
        // The uncapped bound would hold more than two standard credentials.
        let uncapped = RequestPrice {
            prompt: Prompt::Counted {
                chargeable_tokens: bound,
            },
            ..price
        };
        assert!(uncapped.hold().unwrap() > 2_000_000);
    }

    #[test]
    fn tiered_settlement_uses_reports_and_fallbacks_cover_missing_counts() {
        let mut model = tiered_model();
        // The middle tier is dearer than the last, including for prompt-only
        // settlement. Using only the rates at the bound would miss it.
        model.pricing.prompt_tiers[0].per_prompt_token.value = 20_000_000;
        model.pricing.prompt_tiers[0]
            .per_cached_prompt_token
            .as_mut()
            .unwrap()
            .value = 5_000_000;
        for declared in [false, true] {
            let mut req = request(&[&"x".repeat(6000)], 100);
            if declared {
                req.cached_prefix = Some(CachedPrefixMember(
                    eidola_common::engine_protocol::CachedPrefix {
                        cached_tokens: 3840,
                        new_tokens: 161,
                    },
                ));
            }
            let prompt = priced_prompt(&req, &model);
            let price = RequestPrice::of(&req, &model);
            let prompt_max = if declared {
                3840 * 5 + 161 * 20
            } else {
                u128::from(prompt.token_limit()) * 20
            };
            let hold = FEE + prompt_max + 800;
            assert_eq!(price.hold(), Some(hold));
            assert_eq!(early_cost(None, &price, hold), FEE + prompt_max);
            assert_eq!(settled_cost(None, &price, hold), hold);
            assert_eq!(pricing::refused_charge(hold), FEE);
            for reported in [1000, 2000, 2001, 4000, 4001, u32::MAX] {
                let capped = u64::from(reported).min(prompt.token_limit());
                let (p, c, o) = if capped >= 4001 {
                    (4_000_000, 1_000_000, 250_000)
                } else if capped >= 2001 {
                    (20_000_000, 5_000_000, 8_000_000)
                } else {
                    (1_000_000, 250_000, 1_000_000)
                };
                let rates = eidola_common::pricing::TokenRates {
                    prompt: p,
                    cached_prompt: Some(c),
                    completion: o,
                };
                for completion in [0, 3, 100, u32::MAX] {
                    for cached in [0, 1000] {
                        let usage: Usage = serde_json::from_value(serde_json::json!({
                            "prompt_tokens": reported, "completion_tokens": completion, "total_tokens": 0,
                            "prompt_tokens_details": {"cached_tokens": cached},
                        })).unwrap();
                        let expected = pricing::token_charge(
                            &rates,
                            prompt,
                            100,
                            capped,
                            u64::from(completion),
                        )
                        .unwrap();
                        assert_eq!(settled_cost(Some(&usage), &price, hold), expected);
                        assert_eq!(early_cost(Some(&usage), &price, hold), expected);
                        assert!((FEE..=hold).contains(&expected));
                        assert_eq!(early_cost(Some(&usage), &price, FEE), FEE);
                    }
                }
            }
            assert_eq!(early_cost(None, &price, FEE), FEE);
            let invalid = RequestPrice {
                rates: None,
                ..price
            };
            assert_eq!(early_cost(None, &invalid, hold), hold);
            assert_eq!(settled_cost(None, &invalid, hold), hold);
        }
    }

    #[test]
    fn carries_output_ignores_non_token_chunks() {
        // Role preamble with an empty content string.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        }))));
        // Bare finish-reason chunk.
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        }))));
        // Forced usage-only final chunk (empty choices).
        assert!(!carries_output(&chunk(serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        }))));
    }

    #[test]
    fn carries_output_accepts_content_reasoning_and_tool_calls() {
        for delta in [
            serde_json::json!({"content": "Hi"}),
            serde_json::json!({"reasoning_content": "hmm"}),
            serde_json::json!({"reasoning": "hmm"}),
            serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
        ] {
            assert!(
                carries_output(&chunk(serde_json::json!({
                    "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                }))),
                "delta should count as output: {delta}"
            );
        }
    }

    /// Drive `StreamTiming` with synthetic socket-read stamps and check the
    /// pure `observations` math — the instruments themselves record to the
    /// global (no-op in tests) meter and aren't asserted here.
    #[test]
    fn stream_observations_scale_to_the_observed_window() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);

        // Per-token streaming, one stamp per chunk: window spans 2 of 3
        // chunks → rate = 3 tokens * 2/3 over 20 ms = 100 tok/s; max gap
        // is the larger interval.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(108));
        timing.on_chunk(at(120));
        let (gap, rate) = timing.observations(Some(3));
        assert_eq!(gap, Some(0.012));
        assert_eq!(rate, Some(100.0));

        // A coalesced burst: 4 chunks share one read, 1 more arrives 30 ms
        // later. The window covers generating 1 of 5 chunks, so the rate is
        // 500 * 1/5 / 0.030 — not 500 * 4/5 / 0.030.
        let mut timing = StreamTiming::new("m".into(), t0);
        for _ in 0..4 {
            timing.on_chunk(at(100));
        }
        timing.on_chunk(at(130));
        let (gap, rate) = timing.observations(Some(500));
        assert_eq!(gap, Some(0.030));
        assert!((rate.unwrap() - 500.0 / 5.0 / 0.030).abs() < 1e-9);
    }

    /// Streams that yield no usable inter-chunk timing must yield no
    /// observation at all — recording would fabricate a perfectly smooth
    /// zero gap and an unbounded rate.
    #[test]
    fn stream_observations_skip_unobservable_windows() {
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);

        // Everything in one coalesced read: one shared stamp.
        let mut timing = StreamTiming::new("m".into(), t0);
        for _ in 0..3 {
            timing.on_chunk(at(100));
        }
        assert_eq!(timing.observations(Some(50)), (None, None));

        // A single chunk.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        assert_eq!(timing.observations(Some(50)), (None, None));

        // No chunks at all.
        let timing = StreamTiming::new("m".into(), t0);
        assert_eq!(timing.observations(Some(50)), (None, None));

        // Real timing but zero (or absent) reported tokens: the gap stands,
        // the rate does not — 0 tok/s would read as a stall.
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(110));
        assert_eq!(timing.observations(Some(0)), (Some(0.010), None));
        let mut timing = StreamTiming::new("m".into(), t0);
        timing.on_chunk(at(100));
        timing.on_chunk(at(110));
        assert_eq!(timing.observations(None), (Some(0.010), None));
    }

    /// The request fee, as the pricing contract charges it.
    const FEE: u128 = pricing::REQUEST_FEE_CREDITS as u128;

    /// What `usage` settles `req` to model `model` at.
    fn charge(usage: &Usage, req: &ChatCompletionRequest, model: &Model) -> u128 {
        settled_cost(Some(usage), &RequestPrice::of(req, model), u128::MAX)
    }

    /// [`test_model`] selling a cached prompt token at a quarter credit.
    pub(crate) fn cached_model() -> Model {
        let mut model = test_model();
        model.pricing.per_cached_prompt_token = Some(ScaledPrice {
            value: PRICING_SCALE_FACTOR / 4,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        model
    }

    /// `request(contents, max_completion_tokens)` declaring a cached prefix.
    fn declared(
        contents: &[&str],
        max_completion_tokens: u32,
        cached_tokens: u32,
        new_tokens: u32,
    ) -> ChatCompletionRequest {
        let mut req = request(contents, max_completion_tokens);
        req.cached_prefix = Some(CachedPrefixMember(
            eidola_common::engine_protocol::CachedPrefix {
                cached_tokens,
                new_tokens,
            },
        ));
        req
    }

    #[test]
    fn worst_case_cost_uses_the_shared_contract() {
        // One 12-byte message, max 100 completion tokens.
        // chargeable prompt = ceil(12*2/3) + 8*1 + 32 = 8 + 8 + 32 = 48.
        // wc = fee + 48 * 1 credit + 100 * 2 credits = 1,248.
        let req = request(&["hello world!"], 100);
        assert_eq!(chargeable_prompt_tokens_for(&req), 48);
        assert_eq!(worst_case_cost(&req, &test_model()), Some(1_248));
        // The cached rate prices nothing for a request that declares nothing.
        assert_eq!(worst_case_cost(&req, &cached_model()), Some(1_248));
    }

    /// **A declared prompt is held and charged by its declaration**, its
    /// cached part at the cached rate and the rest at the prompt rate, against
    /// hand-computed numbers: never by the byte contract, and never by what
    /// the engine reports about its cache.
    #[test]
    fn a_declared_prompt_is_held_and_charged_by_its_declaration() {
        // 1,024 cached at 0.25 = 256; 300 new at 1 = 300; 100 completion at
        // 2 = 200.
        let req = declared(&["hello world!"], 100, 1_024, 300);
        let model = cached_model();
        let price = RequestPrice::of(&req, &model);
        assert_eq!(price.hold(), Some(FEE + 256 + 300 + 200));
        let usage = |prompt: u32, completion: u32| Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            completion_tokens_details: None,
        };
        // 1,100 reported: 76 computed past the declared prefix.
        assert_eq!(charge(&usage(1_100, 40), &req, &model), FEE + 256 + 76 + 80);
        // Shorter than the prefix: the prefix is still charged whole.
        assert_eq!(charge(&usage(10, 0), &req, &model), FEE + 256);
        // Past the budget: the budget.
        assert_eq!(
            charge(&usage(9_999, 9_999), &req, &model),
            FEE + 256 + 300 + 200
        );
        // Before any count, an early ending is the fee and the whole prompt
        // the declaration covers.
        assert_eq!(early_cost(None, &price, u128::MAX), FEE + 256 + 300);
        assert_eq!(price.declared_cached_tokens(), Some(1_024));
        assert_eq!(
            RequestPrice::of(&request(&["hi"], 1), &model).declared_cached_tokens(),
            None
        );
    }

    /// A declared prompt to a model that sells no cached rate cannot be
    /// priced and is refused, as is one whose prompt limit is past the
    /// model's context window; both are validation refusals, after the
    /// nullifier, so they are charged the fee.
    #[test]
    fn a_declaration_a_model_cannot_price_or_hold_is_refused() {
        let req = declared(&["hi"], 100, 256, 10);
        let uncached = test_model();
        assert_eq!(worst_case_cost(&req, &uncached), None);
        let refused = check_declared_prompt(&req, &uncached).unwrap_err();
        assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);
        assert!(!refused.to_string().contains("256"), "{refused}");
        assert!(matches!(
            check_hold_equals_worst_case(5_000, &RequestPrice::of(&req, &uncached)),
            Err(ServerError::BadRequest { .. })
        ));

        let mut per_request = cached_model();
        per_request.pricing.per_request = Some(ScaledPrice {
            value: 5 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        assert!(check_declared_prompt(&req, &per_request).is_err());

        let cached = cached_model(); // a context window of 8,192
        assert!(check_declared_prompt(&req, &cached).is_ok());
        assert!(check_declared_prompt(&declared(&["hi"], 1, 8_000, 192), &cached).is_ok());
        let past = check_declared_prompt(&declared(&["hi"], 1, 8_000, 193), &cached).unwrap_err();
        assert!(!past.to_string().contains("8000"), "{past}");
        assert!(!past.to_string().contains("8193"), "{past}");
        assert!(check_declared_prompt(&request(&["hi"], 1), &uncached).is_ok());
    }

    /// **A stream that ends early is charged for what was generated**: the
    /// fee and the engine's last running count, priced and clamped by the
    /// contract; before any count, the fee and the prompt at the contract's
    /// cap. Never nothing (a client could otherwise generate freely and
    /// leave), never the whole hold for what was not produced.
    #[test]
    fn an_early_ending_is_charged_for_what_was_generated() {
        let req = request(&["hello world!"], 100);
        let model = test_model();
        let chargeable = chargeable_prompt_tokens_for(&req);
        let price = RequestPrice::of(&req, &model);
        let hold = price.hold().unwrap();
        let usage = |prompt: u32, completion: u32| Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            completion_tokens_details: None,
        };
        // The test model charges one credit a prompt token, two a completion
        // token.
        let prompt = u32::try_from(chargeable).unwrap();
        assert_eq!(
            early_cost(Some(&usage(prompt, 7)), &price, hold),
            FEE + u128::from(prompt) + 14
        );
        assert_eq!(
            early_cost(None, &price, hold),
            FEE + u128::from(prompt),
            "nothing reported yet: the fee and the prompt, which the engine has begun on"
        );
        // Clamped like any usage, so never past the hold.
        assert_eq!(
            early_cost(Some(&usage(prompt + 1000, 1_000_000)), &price, hold),
            hold
        );
        assert!(early_cost(Some(&usage(prompt, 1)), &price, hold) < hold);
    }

    /// The forwarding loop, driven directly: a channel standing in for the
    /// engine's relay, and a padded stream standing in for the client.
    mod forwarding {
        use super::*;
        use crate::backend::BackendMeta;

        const CADENCE: Cadence = Cadence {
            frames: eidola_common::stream_shape::Cadence::new(256, Duration::from_millis(5)),
            max_backlog_bytes: 1 << 20,
        };

        fn delta(text: &str, running: Option<(u32, u32)>) -> BackendStreamEvent {
            let mut chunk = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}],
            });
            if let Some((p, c)) = running {
                chunk["usage"] = serde_json::json!({
                    "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
                });
            }
            BackendStreamEvent::Chunk(serde_json::from_value(chunk).unwrap(), Instant::now())
        }

        fn timing() -> StreamTiming {
            StreamTiming::new("m".to_string(), Instant::now())
        }

        /// **The client leaving releases the engine at once and keeps the
        /// count**: the loop returns on the disconnect, even with the engine
        /// sending nothing, having dropped its receiver (which is what makes
        /// the relay close the engine's connection), and with the engine's
        /// last running count, which the early charge is computed from.
        #[tokio::test]
        async fn a_client_that_leaves_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            up_tx.send(Ok(delta("b", Some((30, 9))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let forward = forward_stream(up_rx, &tx, &limit, "m", &mut timing);
            tokio::pin!(forward);
            // Both chunks are taken, then the engine goes quiet (a prefill, a
            // slow step) and the client leaves.
            let early = tokio::select! {
                ended = &mut forward => Some(ended),
                () = tokio::time::sleep(Duration::from_millis(100)) => None,
            };
            assert!(early.is_none(), "nothing ended yet");
            drop(padded);
            let (ending, usage) = tokio::time::timeout(Duration::from_secs(5), forward)
                .await
                .expect("the disconnect is noticed without waiting for the engine");
            assert!(matches!(
                ending,
                StreamEnding::Early(EarlyEnding::ClientGone)
            ));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(9));
            assert!(up_tx.is_closed(), "the engine's receiver was dropped");
        }

        /// **A client that stops reading releases the engine within the
        /// stall limit and keeps the count**: nothing takes the stream's
        /// frames, so the loop ends as `ClientStalled` once the limit has
        /// passed, not at the deadline, with the engine's receiver dropped and
        /// its last running count kept for the early charge.
        #[tokio::test(start_paused = true)]
        async fn a_client_that_stops_reading_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            // Held, never read.
            let (tx, _padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            up_tx.send(Ok(delta("b", Some((30, 7))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + MAX_REQUEST_DURATION;
            let started = tokio::time::Instant::now();
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(matches!(
                ending,
                StreamEnding::Early(EarlyEnding::ClientStalled)
            ));
            let waited = started.elapsed();
            assert!(
                waited >= CLIENT_STALL_LIMIT
                    && waited < CLIENT_STALL_LIMIT + Duration::from_secs(1),
                "{waited:?}"
            );
            assert_eq!(usage.map(|u| u.completion_tokens), Some(7));
            assert!(up_tx.is_closed(), "the engine's receiver was dropped");
        }

        /// **A slow reader is not a stalled one, nor a quiet engine**: a
        /// client taking the stream's frames at their rate keeps the stream
        /// going while the engine sends nothing for longer than the stall
        /// limit (a long prefill: the frames are padding), and then while
        /// the engine outruns it, each send waiting for room; the stream ends
        /// as the engine's answer does.
        #[tokio::test(start_paused = true)]
        async fn a_slow_reader_is_not_taken_for_a_stalled_one() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            let reader = tokio::spawn(padded.map(|f| f.unwrap().len()).fold(0, async |n, l| n + l));
            // Eight times what the stream holds waiting, so the sends wait
            // on the reader for most of the run.
            let text = "x".repeat(4096);
            let chunks = 8 * CADENCE.max_backlog_bytes / text.len();
            let engine = tokio::spawn(async move {
                tokio::time::sleep(2 * CLIENT_STALL_LIMIT).await;
                for i in 0..chunks {
                    let c = u32::try_from(i).unwrap();
                    up_tx.send(Ok(delta(&text, Some((30, c))))).await.unwrap();
                }
                let meta = BackendMeta {
                    provider: "eidola".to_string(),
                    chat_id: Some("c".to_string()),
                    backend_model: "m".to_string(),
                    tee_type: None,
                    usage: None,
                };
                let _ = up_tx
                    .send(Ok(BackendStreamEvent::Done(meta, Instant::now())))
                    .await;
            });
            let deadline = tokio::time::Instant::now() + MAX_REQUEST_DURATION;
            let started = tokio::time::Instant::now();
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, _) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(
                matches!(ending, StreamEnding::Done(..)),
                "not cut as stalled"
            );
            assert!(
                started.elapsed() > 4 * CLIENT_STALL_LIMIT,
                "the reader set the pace: {:?}",
                started.elapsed()
            );
            engine.await.unwrap();
            drop(tx);
            assert!(reader.await.unwrap() > 8 * CADENCE.max_backlog_bytes);
        }

        /// **An early ending reads the counts already handed over**: chunks
        /// the relay has queued toward the loop when the client leaves or
        /// the deadline passes carry later counts than the last one taken,
        /// and the early charge is computed from the latest of them, the
        /// engine's receiver closed all the same. On paused time, so the
        /// 100 ms the first chunk is given and the 300 ms deadline keep their
        /// order however the test's thread is scheduled.
        #[tokio::test(start_paused = true)]
        async fn an_early_ending_reads_the_counts_already_queued() {
            for client_leaves in [true, false] {
                let (up_tx, up_rx) = mpsc::channel(8);
                let (tx, padded) = padding::channel(CADENCE);
                up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
                let deadline = tokio::time::Instant::now() + Duration::from_millis(300);
                let mut timing = timing();
                let limit = RequestLimit::at(deadline);
                let forward = forward_stream(up_rx, &tx, &limit, "m", &mut timing);
                tokio::pin!(forward);
                // The first chunk is taken and forwarded.
                let early = tokio::select! {
                    ended = &mut forward => Some(ended),
                    () = tokio::time::sleep(Duration::from_millis(100)) => None,
                };
                assert!(early.is_none(), "nothing ended yet");
                // Three more reach the queue as the stream ends early, before
                // the loop runs again.
                for count in [5, 7, 9] {
                    up_tx.send(Ok(delta("b", Some((30, count))))).await.unwrap();
                }
                let _padded = if client_leaves {
                    drop(padded);
                    None
                } else {
                    tokio::time::sleep_until(deadline).await;
                    Some(padded)
                };
                let (ending, usage) = tokio::time::timeout(Duration::from_secs(5), forward)
                    .await
                    .expect("the early ending is noticed");
                let expected = if client_leaves {
                    EarlyEnding::ClientGone
                } else {
                    EarlyEnding::Deadline
                };
                assert!(
                    matches!(ending, StreamEnding::Early(e) if e == expected),
                    "{expected:?}"
                );
                assert_eq!(
                    usage.map(|u| u.completion_tokens),
                    Some(9),
                    "{expected:?}: the latest count that reached the gateway"
                );
                assert!(
                    up_tx.is_closed(),
                    "{expected:?}: the engine's receiver closed"
                );
            }
        }

        /// The deadline ends the loop the same way, engine quiet or not.
        #[tokio::test]
        async fn the_deadline_releases_the_engine_and_keeps_the_count() {
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, _padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 4))))).await.unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = tokio::time::timeout(
                Duration::from_secs(5),
                forward_stream(up_rx, &tx, &limit, "m", &mut timing),
            )
            .await
            .expect("the deadline ends it");
            assert!(matches!(ending, StreamEnding::Early(EarlyEnding::Deadline)));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(4));
            assert!(up_tx.is_closed());
        }

        /// **An early ending carries its refund and no `[DONE]`**, so a
        /// client reads it as the interrupted answer it is; a finished one
        /// ends with `[DONE]` as always.
        #[tokio::test]
        async fn an_early_ending_sends_its_refund_and_no_done() {
            use futures_util::StreamExt;
            for finished in [false, true] {
                let (tx, padded) = padding::channel(CADENCE);
                let auth = AuthContext {
                    method: AuthMethod::AnonymousCredential,
                };
                let refund = RefundInfo {
                    refund: "r".to_string(),
                    issuer_key_id: "k".to_string(),
                };
                send_metadata_event(
                    &tx,
                    vec![refund],
                    build_privacy_metadata(&auth, true, "p"),
                    build_verification_metadata(None),
                    String::new(),
                    finished,
                    tokio::time::Instant::now() + Duration::from_secs(5),
                )
                .await;
                drop(tx);
                let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.contains("\"refunds\""), "{text}");
                assert_eq!(text.contains("[DONE]"), finished, "{text}");
            }
        }

        /// **The terminal metadata write is abandoned once its client has
        /// stopped reading**, not at the request's deadline: with the stream
        /// full and nothing taking its frames, the write gives up within the
        /// stall limit though its own bound is the deadline thirty minutes on,
        /// so a client that stops reading after the engine has finished holds
        /// the task no longer than one that stops while it is answering.
        #[tokio::test(start_paused = true)]
        async fn a_metadata_write_to_a_client_that_stopped_reading_is_abandoned() {
            // Held, never read.
            let (tx, _padded) = padding::channel(CADENCE);
            // The stream full: the metadata event must wait for room.
            tx.send(StreamEvent::Json("x".repeat(CADENCE.max_backlog_bytes)))
                .await
                .unwrap();
            let auth = AuthContext {
                method: AuthMethod::AnonymousCredential,
            };
            let refund = RefundInfo {
                refund: "r".to_string(),
                issuer_key_id: "k".to_string(),
            };
            let started = tokio::time::Instant::now();
            send_metadata_event(
                &tx,
                vec![refund],
                build_privacy_metadata(&auth, true, "p"),
                build_verification_metadata(None),
                String::new(),
                true,
                started + MAX_REQUEST_DURATION + DEADLINE_DELIVERY_GRACE,
            )
            .await;
            let waited = started.elapsed();
            assert!(
                waited >= CLIENT_STALL_LIMIT
                    && waited < CLIENT_STALL_LIMIT + Duration::from_secs(1),
                "{waited:?}"
            );
        }

        /// A chunk carrying the running count alone (a step that generated
        /// tokens and gave out no text) is kept for billing and never reaches
        /// the client: a stream cut after it is charged by its count, and the
        /// client's bytes are those of the stream without it.
        #[tokio::test]
        async fn a_count_alone_is_kept_and_never_forwarded() {
            use futures_util::StreamExt;
            let count_alone = |p: u32, c: u32| {
                let chunk = serde_json::json!({
                    "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
                    "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c},
                });
                BackendStreamEvent::Chunk(serde_json::from_value(chunk).unwrap(), Instant::now())
            };
            let run = async |with_counts: bool| {
                let (up_tx, up_rx) = mpsc::channel(8);
                let (tx, padded) = padding::channel(CADENCE);
                up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
                if with_counts {
                    up_tx.send(Ok(count_alone(30, 40))).await.unwrap();
                    up_tx.send(Ok(count_alone(30, 80))).await.unwrap();
                }
                // The engine's connection breaks while a tool call is read.
                drop(up_tx);
                let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
                let mut timing = timing();
                let limit = RequestLimit::at(deadline);
                let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
                assert!(matches!(
                    ending,
                    StreamEnding::Early(EarlyEnding::ChannelClosed)
                ));
                drop(tx);
                let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
                // The events, without the padding between them (the number
                // of padding frames follows the clock).
                let events: Vec<String> = String::from_utf8(bytes)
                    .unwrap()
                    .lines()
                    .filter(|line| line.starts_with("data:"))
                    .map(|line| line.trim_end().to_string())
                    .collect();
                (usage.map(|u| u.completion_tokens), events)
            };
            let (count, events) = run(true).await;
            assert_eq!(count, Some(80), "the cut is charged by the last count");
            let (plain_count, plain_events) = run(false).await;
            assert_eq!(plain_count, Some(3));
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(events, plain_events, "the client's events are unchanged");
        }

        /// A completed stream forwards no running count to the client: only
        /// the final usage chunk (no choices) carries usage, as it always did.
        #[tokio::test]
        async fn the_running_count_never_reaches_the_client() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            up_tx.send(Ok(delta("a", Some((30, 3))))).await.unwrap();
            let final_usage = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
            });
            up_tx
                .send(Ok(BackendStreamEvent::Chunk(
                    serde_json::from_value(final_usage).unwrap(),
                    Instant::now(),
                )))
                .await
                .unwrap();
            let meta = BackendMeta {
                provider: "eidola".to_string(),
                chat_id: Some("c".to_string()),
                backend_model: "m".to_string(),
                tee_type: None,
                usage: None,
            };
            up_tx
                .send(Ok(BackendStreamEvent::Done(meta, Instant::now())))
                .await
                .unwrap();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (ending, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert!(matches!(ending, StreamEnding::Done(..)));
            assert_eq!(usage.map(|u| u.completion_tokens), Some(5));
            drop(tx);
            let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
            let text = String::from_utf8(bytes).unwrap();
            assert_eq!(text.matches("\"usage\"").count(), 1, "{text}");
            assert!(text.contains("\"completion_tokens\":5"));
            assert!(!text.contains("\"completion_tokens\":3"));
        }

        /// The final usage chunk reaches the client with the engine's
        /// reasoning breakdown, as the engine reported it.
        #[tokio::test]
        async fn the_final_usage_carries_the_reasoning_breakdown() {
            use futures_util::StreamExt;
            let (up_tx, up_rx) = mpsc::channel(8);
            let (tx, padded) = padding::channel(CADENCE);
            let final_usage = serde_json::json!({
                "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35,
                    "completion_tokens_details": {"reasoning_tokens": 4}},
            });
            up_tx
                .send(Ok(BackendStreamEvent::Chunk(
                    serde_json::from_value(final_usage).unwrap(),
                    Instant::now(),
                )))
                .await
                .unwrap();
            drop(up_tx);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
            let mut timing = timing();
            let limit = RequestLimit::at(deadline);
            let (_, usage) = forward_stream(up_rx, &tx, &limit, "m", &mut timing).await;
            assert_eq!(
                usage.and_then(|u| u.completion_tokens_details),
                Some(crate::types::CompletionTokensDetails {
                    reasoning_tokens: 4
                })
            );
            drop(tx);
            let bytes: Vec<u8> = padded.map(|frame| frame.unwrap().to_vec()).concat().await;
            let text = String::from_utf8(bytes).unwrap();
            assert!(
                text.contains(r#""completion_tokens_details":{"reasoning_tokens":4}"#),
                "{text}"
            );
        }
    }

    #[test]
    fn preflight_requires_the_hold_to_equal_the_worst_case() {
        let counted = request(&["hello world!"], 100);
        let declared = declared(&["hello world!"], 100, 512, 40);
        let model = cached_model();
        for req in [&counted, &declared] {
            let price = RequestPrice::of(req, &model);
            let wc = price.hold().unwrap();

            // One credit short → 402 PaymentRequired, before anything upstream.
            let err = check_hold_equals_worst_case(wc - 1, &price)
                .expect_err("hold below the minimum must be rejected");
            assert!(
                matches!(err, ServerError::PaymentRequired { .. }),
                "got {err:?}"
            );

            // One credit over → refused too, and the log line names no amount.
            let err = check_hold_equals_worst_case(wc + 1, &price)
                .expect_err("a hold above the worst case must be rejected");
            assert!(matches!(err, ServerError::BadRequest { .. }), "got {err:?}");
            assert!(!err.to_string().contains(&(wc + 1).to_string()));

            // The hold without the fee → refused.
            assert!(check_hold_equals_worst_case(wc - FEE, &price).is_err());

            // Exactly the worst case → accepted.
            check_hold_equals_worst_case(wc, &price).expect("the exact hold is accepted");
        }
        // The declared hold is its declaration's: 512 at 0.25, 40 at 1, 100
        // completion at 2; the counted one is the byte contract's 48 at 1.
        assert_eq!(
            RequestPrice::of(&declared, &model).hold(),
            Some(FEE + 128 + 40 + 200)
        );
        assert_eq!(
            RequestPrice::of(&counted, &model).hold(),
            Some(FEE + 48 + 200)
        );
    }

    #[test]
    fn preflight_rejects_old_bytes_as_tokens_hold_for_tiny_messages() {
        // The defect the contract fixes: 40 one-byte messages have 40
        // content bytes, but the chat template adds per-message tokens the
        // old bytes-as-tokens hold never covered. The old-style hold
        // (fee + bytes × prompt_rate + max_completion × completion_rate)
        // must fail pre-flight instead of under-funding the charge.
        let contents: Vec<&str> = vec!["x"; 40];
        let req = request(&contents, 100);
        let model = test_model();
        let old_style_hold = FEE + 40 + 100 * 2;
        assert!(
            check_hold_equals_worst_case(old_style_hold, &RequestPrice::of(&req, &model)).is_err(),
            "bytes-as-tokens hold must be below the contract minimum"
        );
    }

    #[test]
    fn token_dense_usage_is_clamped_to_the_contract() {
        // Same request as above: chargeable prompt = 48, max completion 100.
        let req = request(&["hello world!"], 100);
        let model = test_model();

        // Upstream reports 1000 actual prompt tokens (> chargeable): the
        // prompt component is charged at the clamp, not the actual count.
        let usage = Usage {
            prompt_tokens: 1000,
            completion_tokens: 50,
            total_tokens: 1050,
            completion_tokens_details: None,
        };
        let cost = charge(&usage, &req, &model);
        assert_eq!(
            cost,
            FEE + 48 + 50 * 2,
            "prompt clamped to 48, completion real"
        );

        // And the refund reflects the clamped charge.
        let wc = worst_case_cost(&req, &model).unwrap();
        assert_eq!(wc - cost, 248 - 148);
    }

    #[test]
    fn completion_usage_is_clamped_defensively() {
        // The model already stops at max_completion_tokens; a usage report
        // claiming more is clamped anyway.
        let req = request(&["hello world!"], 100);
        let model = test_model();
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 500,
            total_tokens: 510,
            completion_tokens_details: None,
        };
        assert_eq!(charge(&usage, &req, &model), FEE + 10 + 100 * 2);
    }

    #[test]
    fn per_request_pricing_ignores_token_clamps() {
        let mut model = test_model();
        model.pricing.per_request = Some(ScaledPrice {
            value: 5 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        let req = request(&["hi"], 100);
        assert_eq!(worst_case_cost(&req, &model), Some(FEE + 5));
        let usage = Usage {
            prompt_tokens: 1_000_000,
            completion_tokens: 1_000_000,
            total_tokens: 2_000_000,
            completion_tokens_details: None,
        };
        assert_eq!(charge(&usage, &req, &model), FEE + 5);
        assert_eq!(
            early_cost(None, &RequestPrice::of(&req, &model), u128::MAX),
            FEE + 5
        );
    }

    /// **No completion past the declared ceiling, and an absent field is the
    /// declared ceiling.** A request asking for more than the model's
    /// `max_output_tokens` is refused rather than clamped — its hold was sized
    /// on what it sent — and one naming none is priced at the declared
    /// ceiling, never at the context window.
    #[test]
    fn the_completion_side_is_held_to_the_declared_ceiling() {
        let model = test_model(); // declares 4096, context 8192
        assert!(check_completion_ceiling(&request(&["hi"], 4_096), &model).is_ok());
        assert!(check_completion_ceiling(&request(&["hi"], 1), &model).is_ok());
        let refused = check_completion_ceiling(&request(&["hi"], 4_097), &model).unwrap_err();
        assert_eq!(refused.status_code(), axum::http::StatusCode::BAD_REQUEST);

        let absent: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert!(check_completion_ceiling(&absent, &model).is_ok());
        assert_eq!(effective_max_completion(&absent, &model), 4_096);
        assert_eq!(
            worst_case_cost(&absent, &model),
            worst_case_cost(&request(&["hi"], 4_096), &model),
            "an absent field is priced as the declared ceiling"
        );

        // A row declaring nothing keeps the window as its last resort.
        let mut undeclared = test_model();
        undeclared.max_output_tokens = None;
        assert!(check_completion_ceiling(&request(&["hi"], 8_000), &undeclared).is_ok());
        assert_eq!(effective_max_completion(&absent, &undeclared), 8_192);
    }

    /// **Every refusal after the nullifiers are recorded is charged the
    /// request fee and nothing more**, consumed from the inputs in input
    /// order like any charge: a model reference that does not resolve (or
    /// names a retired model), a completion ceiling past the declared one, a
    /// hold below or above the worst case, a declared cached prefix the model
    /// sells no rate for or whose prompt limit is past its window, and no
    /// engine to send it to. Driven through `run_paid_request` with two
    /// inputs whose first share is smaller than the fee, so the fee spans
    /// both; the refunds complete to exactly `share − allocated fee` each. A
    /// hold smaller than the fee is charged whole.
    #[test]
    fn every_refusal_after_recording_is_charged_the_fee() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(refusals_after_recording())
            })
            .unwrap()
            .join()
            .unwrap();
    }

    async fn refusals_after_recording() {
        use crate::credentials::tests::{Cache, DAY, add_key, spend, unreachable_state};
        use crate::models::ModelRefError;

        const CREDITS: u128 = 100_000;
        let body = |extra: &str| {
            format!(
                r#"{{"model":"test-model","messages":[{{"role":"user","content":"hello world!"}}],"max_completion_tokens":100,"stream":true{extra}}}"#
            )
        };
        let key = r#","cache_key":"_-0123456789abcdefghijklmnopqrstuvwxyzABCDE""#;
        let declaring = format!(r#"{key},"cached_prefix":{{"cached_tokens":512,"new_tokens":40}}"#);
        let past_window =
            format!(r#"{key},"cached_prefix":{{"cached_tokens":8000,"new_tokens":193}}"#);
        let counted = body("");
        let over_ceiling = counted.replace(
            "\"max_completion_tokens\":100",
            "\"max_completion_tokens\":4097",
        );
        let hold_of = |text: &str, model: &Model| {
            let request: ChatCompletionRequest = serde_json::from_str(text).unwrap();
            worst_case_cost(&request, model)
        };
        let counted_hold = hold_of(&counted, &test_model()).unwrap();
        let resolved = |model: Model| -> Result<ResolvedModel, ModelRefError> {
            Ok(ResolvedModel {
                model,
                echo: "test-model".to_string(),
            })
        };

        // The case, its body, its resolution, the hold presented, and the
        // status answered.
        type Case = (
            &'static str,
            String,
            Result<ResolvedModel, ModelRefError>,
            u128,
            u16,
        );
        let cases: Vec<Case> = vec![
            (
                "unknown model",
                counted.clone(),
                Err(ModelRefError::Unknown),
                counted_hold,
                404,
            ),
            (
                "retired model",
                counted.clone(),
                Err(ModelRefError::Retired),
                counted_hold,
                410,
            ),
            (
                "past the completion ceiling",
                over_ceiling,
                resolved(test_model()),
                counted_hold,
                400,
            ),
            (
                "hold below",
                counted.clone(),
                resolved(test_model()),
                counted_hold - 1,
                402,
            ),
            (
                "hold above",
                counted.clone(),
                resolved(test_model()),
                counted_hold + 1,
                400,
            ),
            (
                "hold without the fee",
                counted.clone(),
                resolved(test_model()),
                counted_hold - FEE,
                402,
            ),
            (
                "declared, no cached rate",
                body(&declaring),
                resolved(test_model()),
                counted_hold,
                400,
            ),
            (
                "declared past the window",
                body(&past_window),
                resolved(cached_model()),
                hold_of(&body(&past_window), &cached_model()).unwrap(),
                400,
            ),
            (
                "no engine",
                counted.clone(),
                resolved(test_model()),
                counted_hold,
                503,
            ),
            (
                "declared, no engine",
                body(&declaring),
                resolved(cached_model()),
                hold_of(&body(&declaring), &cached_model()).unwrap(),
                503,
            ),
            // A hold smaller than the fee is charged whole.
            (
                "a hold under the fee",
                counted.clone(),
                Err(ModelRefError::Unknown),
                700,
                404,
            ),
        ];

        let mut keys = Cache::new();
        let hash = add_key(&mut keys, SystemTime::now() + DAY);
        let params = crate::credentials::params().clone();
        let public = keys[&hash].secret_key.public().clone();
        let mut spends = Vec::new();
        for (_, _, _, hold, _) in &cases {
            // A first share smaller than the fee, so the fee spans both.
            let first = 600.min(*hold - 1);
            let shares = [first, hold - first];
            let (a, a_pre) = spend(&keys[&hash], CREDITS, shares[0]);
            let (b, b_pre) = spend(&keys[&hash], CREDITS, shares[1]);
            spends.push((shares, [(a, a_pre), (b, b_pre)]));
        }
        let state = unreachable_state(keys);

        for ((case, text, resolution, hold, status), (shares, inputs)) in
            cases.into_iter().zip(spends)
        {
            let validated = ValidatedRequest::from_bytes(bytes::Bytes::from(text)).unwrap();
            let acts = inputs.iter().map(|(act, _)| act.clone()).collect();
            let paid = paid_inputs(&state, acts, shares.to_vec());
            let recording = async move { Ok(paid) };
            let response = run_paid_request(state.clone(), validated, resolution, recording)
                .await
                .unwrap();
            assert_eq!(response.status().as_u16(), status, "{case}");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let answer: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let refunds = answer["refunds"].as_array().expect("refunds");
            assert_eq!(refunds.len(), 2, "{case}: one refund per input");

            let charged = pricing::refused_charge(hold);
            assert_eq!(charged, FEE.min(hold), "{case}");
            let returns = partial_returns(&shares, charged).unwrap();
            assert_eq!(returns.iter().sum::<u128>(), hold - charged, "{case}");
            for (i, ((act, pre), refund)) in inputs.iter().zip(refunds).enumerate() {
                let refund = anonymous_credits::p384::Refund::from_cbor(
                    &URL_SAFE_NO_PAD
                        .decode(refund["refund"].as_str().unwrap())
                        .unwrap(),
                )
                .unwrap();
                let next = pre
                    .to_credit_token(&params, &act.spend_proof, &refund, &public)
                    .unwrap();
                assert_eq!(
                    anonymous_credits::p384::scalar_to_credit::<
                        { eidola_common::spend_credentials::ACT_L },
                    >(&next.credits())
                    .unwrap(),
                    CREDITS - shares[i] + returns[i],
                    "{case}: input {i}"
                );
            }
        }
    }

    /// The two halves are wired into the handler: the default is applied
    /// before anything reads the request, and the refusal sits beside the
    /// charge check it precedes. A source scan, because the handler needs a
    /// database and what is asserted is that a call exists in a place.
    #[test]
    fn the_handler_applies_the_ceiling_before_pricing() {
        let source = include_str!("handlers.rs");
        let body_of = |name: &str| {
            let start = source
                .find(&format!("fn {name}("))
                .unwrap_or_else(|| panic!("{name} exists"));
            let end = start + source[start..].find("\n}\n").expect("a closing brace");
            &source[start..end]
        };
        let handler = body_of("chat_completions");
        let default = handler
            .find("default_completion_ceiling(")
            .expect("chat_completions gives an absent ceiling the declared one");
        let first_read = handler
            .find("chat_completions_phases(")
            .expect("and then runs the phases");
        assert!(
            default < first_read,
            "the default precedes every read of the request"
        );

        let validate = body_of("validate_request");
        let check = validate
            .find("check_completion_ceiling(")
            .expect("validate_request refuses a ceiling past the declared one");
        let declared = validate
            .find("check_declared_prompt(")
            .expect("validate_request refuses a declaration the model cannot price or hold");
        let charge = validate
            .find("check_hold_equals_worst_case(")
            .expect("and checks the charge");
        assert!(check < charge, "{validate}");
        assert!(declared < charge, "{validate}");
    }

    /// **A request's charge never depends on whether its prompt was served
    /// from an engine's prefix cache.** Two usage reports in the exact shape
    /// an Eidola engine sends (`eidola-server-engine`'s `usage()`), alike but
    /// for `prompt_tokens_details.cached_tokens` — none of the prompt cached,
    /// and nearly all of it — settle to one charge, for a token-priced model
    /// (with and without a cached rate) and a per-request-priced one, with and
    /// without the contract's clamp biting, and for a counted prompt and a
    /// declared one. A discount for a cache hit would make the charge, which
    /// the refund reveals, say whether this prompt's prefix was seen before;
    /// a declared prompt is priced by its declaration alone.
    #[test]
    fn the_settled_charge_ignores_prefix_cache_hits() {
        let engine_usage = |cached: u32| -> Usage {
            serde_json::from_value(serde_json::json!({
                "prompt_tokens": 900,
                "completion_tokens": 250,
                "total_tokens": 1_150,
                "prompt_tokens_details": {"cached_tokens": cached},
            }))
            .expect("the engine's usage shape parses")
        };
        let cold = engine_usage(0);
        let warm = engine_usage(896);

        let token_priced = test_model();
        let cached = cached_model();
        let mut per_request = test_model();
        per_request.pricing.per_request = Some(ScaledPrice {
            value: 7 * PRICING_SCALE_FACTOR,
            scale_factor: PRICING_SCALE_FACTOR,
        });
        let price = |model: &Model, prompt: Prompt| RequestPrice {
            prompt,
            max_completion: 4_096,
            ..RequestPrice::of(&request(&["hi"], 1), model)
        };
        for model in [&token_priced, &cached, &per_request] {
            // Chargeable prompt above the reported count (the usual case) and
            // below it (the clamp charging the contract's figure); a declared
            // prompt whose cached part is below the report and above it.
            let mut prompts = vec![
                Prompt::Counted {
                    chargeable_tokens: 2_000,
                },
                Prompt::Counted {
                    chargeable_tokens: 500,
                },
            ];
            if model.pricing.per_cached_prompt_token.is_some() {
                prompts.push(Prompt::Declared {
                    cached_tokens: 768,
                    new_tokens: 500,
                });
                prompts.push(Prompt::Declared {
                    cached_tokens: 1_024,
                    new_tokens: 0,
                });
            }
            for prompt in prompts {
                let price = price(model, prompt);
                let settle = |usage: &Usage| settled_cost(Some(usage), &price, 99_999);
                assert_eq!(settle(&cold), settle(&warm), "{} with {prompt:?}", model.id);
            }
        }
        // And the figure is the full price of every prompt token reported,
        let counted = Prompt::Counted {
            chargeable_tokens: 2_000,
        };
        assert_eq!(
            settled_cost(Some(&warm), &price(&token_priced, counted), 99_999),
            FEE + 900 + 2 * 250
        );
        // or, declared, its declaration's: 768 at 0.25, 132 at 1.
        let declared = Prompt::Declared {
            cached_tokens: 768,
            new_tokens: 500,
        };
        assert_eq!(
            settled_cost(Some(&cold), &price(&cached, declared), 99_999),
            FEE + 192 + 132 + 2 * 250
        );
    }

    /// **The reasoning breakdown is forwarded, never priced.** Usage reports
    /// alike but for `completion_tokens_details.reasoning_tokens` (none of the
    /// output, all of it, or absent) settle, and cut early, to one charge:
    /// reasoning tokens are completion tokens, charged once as such.
    #[test]
    fn the_charge_ignores_the_reasoning_breakdown() {
        let engine_usage = |reasoning: Option<u32>| -> Usage {
            let mut usage = serde_json::json!({
                "prompt_tokens": 900,
                "completion_tokens": 250,
                "total_tokens": 1_150,
                "prompt_tokens_details": {"cached_tokens": 0},
            });
            if let Some(r) = reasoning {
                usage["completion_tokens_details"] = serde_json::json!({"reasoning_tokens": r});
            }
            serde_json::from_value(usage).expect("the engine's usage shape parses")
        };
        let reports = [
            engine_usage(None),
            engine_usage(Some(0)),
            engine_usage(Some(250)),
        ];
        assert_eq!(
            reports[2].completion_tokens_details,
            Some(crate::types::CompletionTokensDetails {
                reasoning_tokens: 250
            })
        );
        let price = RequestPrice {
            prompt: Prompt::Counted {
                chargeable_tokens: 2_000,
            },
            max_completion: 4_096,
            ..RequestPrice::of(&request(&["hi"], 1), &test_model())
        };
        for usage in &reports {
            assert_eq!(
                settled_cost(Some(usage), &price, 99_999),
                FEE + 900 + 2 * 250
            );
            assert_eq!(
                early_cost(Some(usage), &price, 99_999),
                settled_cost(Some(&reports[0]), &price, 99_999)
            );
        }
    }

    /// Tripwire against client/server drift: the client sizes its hold from
    /// the (role, content) string pairs it sends (summing `content.len()`
    /// and counting messages — see `prepare_turn` in eidola-app-core); the
    /// server recomputes from the parsed `ChatCompletionRequest`. Both must
    /// feed identical inputs into the one shared formula.
    #[test]
    fn client_and_server_prompt_terms_agree() {
        // Multi-byte UTF-8 included: byte length, not char count, is the input.
        let contents = ["hello", "héllo wörld", "日本語のテキスト", ""];

        // Client side: raw content strings, exactly as app-core computes.
        let client_bytes: u64 = contents.iter().map(|c| c.len() as u64).sum();
        let client_term =
            eidola_common::chargeable_prompt_tokens(client_bytes, contents.len() as u64);

        // Server side: the parsed request.
        let req = request(&contents, 100);
        let server_term = chargeable_prompt_tokens_for(&req);

        assert_eq!(client_term, server_term);
    }

    // -----------------------------------------------------------------
    // The pricing contract's tool-calling extension
    // -----------------------------------------------------------------

    /// The cross-crate pricing fixture: one user post, one assistant tool
    /// call, one tool result, and one advertised tool.
    ///
    /// The same logical request is pinned three times — here (the server's
    /// walk over the parsed struct), in `eidola-common`'s
    /// `cross_crate_tool_round_fixture` (the arithmetic), and in
    /// `eidola-app-core`'s `prompt_charge_matches_the_shared_contract_fixture`
    /// (the client's walk over its `serde_json::Value` messages). All three
    /// must produce 230 chargeable prompt tokens; change one and the other
    /// two fail.
    const TOOL_ROUND_FIXTURE: &str = r#"{
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "calc", "arguments": "{\"expr\":\"2+2\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "4"}
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "calc",
                "description": "Evaluate arithmetic.",
                "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}
            }}
        ]
    }"#;

    #[test]
    fn tool_round_fixture_charges_the_pinned_contract_value() {
        let req: ChatCompletionRequest = serde_json::from_str(TOOL_ROUND_FIXTURE).unwrap();
        // Content bytes: 12 ("what is 2+2?") + 0 (null) + 1 ("4") = 13.
        // Tool call:     93 (the whole entry, compact JSON).
        // Tool schema:   154 (compact JSON).
        // ceil(260*2/3) + 8*3 + 32 = 174 + 24 + 32 = 230.
        let call_bytes =
            eidola_common::json_text_bytes(&req.messages[1].tool_calls.as_ref().unwrap()[0].0);
        assert_eq!(
            call_bytes, 93,
            "the fixture's call entry must stay 93 bytes"
        );
        let tool_bytes = eidola_common::json_text_bytes(&req.tools.as_ref().unwrap()[0].0);
        assert_eq!(tool_bytes, 154, "the fixture's schema must stay 154 bytes");
        assert_eq!(chargeable_prompt_tokens_for(&req), 230);
    }

    #[test]
    fn tool_call_arguments_are_charged() {
        // The margin leak this closes: an assistant message whose whole
        // payload is a tool call has no `content` string at all.
        let with_call: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "assistant", "content": null, "tool_calls": [
                {"id": "c", "type": "function",
                 "function": {"name": "calc", "arguments": "{\"expr\":\"2+2\"}"}}
            ]}],
        }))
        .unwrap();
        let without: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "assistant", "content": null}],
        }))
        .unwrap();

        // The whole 88-byte entry ⇒ ceil(88*2/3) = 59 more tokens.
        assert_eq!(
            chargeable_prompt_tokens_for(&with_call) - chargeable_prompt_tokens_for(&without),
            59
        );
    }

    #[test]
    fn tool_call_framing_bytes_are_charged() {
        // The proxy forwards the *whole* call entry upstream, and the chat
        // template — which the proxy cannot see — decides what it renders
        // into the prompt. Mistral's renders the call id; Qwen's and
        // Llama's don't. Charging only `function.{name,arguments}` would let
        // the id, the `type`, and any provider extension ride free while
        // still counting toward upstream `prompt_tokens`, which the clamp
        // then discards. So the whole entry is measured.
        let with_long_id = |id: &str| -> ChatCompletionRequest {
            serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "assistant", "content": null, "tool_calls": [
                    {"id": id, "type": "function",
                     "function": {"name": "calc", "arguments": "{}"}}
                ]}],
            }))
            .unwrap()
        };

        let short = with_long_id("c");
        let realistic = with_long_id("call_9tK2mQz7Xb4LpR1vN8sYcE0d");
        assert!(
            chargeable_prompt_tokens_for(&realistic) > chargeable_prompt_tokens_for(&short),
            "a longer call id is more forwarded bytes and must cost more"
        );

        // Every member of the entry counts, a namespace a format renders
        // included: the entry is forwarded as it arrived.
        let with_namespace: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "assistant", "content": null, "tool_calls": [
                {"id": "c", "type": "function",
                 "function": {"name": "calc", "arguments": "{}"},
                 "namespace": "0123456789abcdef"}
            ]}],
        }))
        .unwrap();
        assert!(
            chargeable_prompt_tokens_for(&with_namespace) > chargeable_prompt_tokens_for(&short),
            "a forwarded member must not ride free"
        );
    }

    #[test]
    fn advertised_tool_schemas_are_charged() {
        let base = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let mut with_tools = base.clone();
        with_tools["tools"] = serde_json::json!([
            {"type": "function", "function": {
                "name": "calc",
                "description": "Evaluate arithmetic.",
                "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}}
            }}
        ]);

        let plain: ChatCompletionRequest = serde_json::from_value(base).unwrap();
        let tooled: ChatCompletionRequest = serde_json::from_value(with_tools).unwrap();

        // 2 content bytes alone ⇒ ceil(4/3) = 2 byte-term tokens; with the
        // 154-byte schema ⇒ ceil(312/3) = 104. The schema costs 102 tokens.
        assert_eq!(
            chargeable_prompt_tokens_for(&tooled) - chargeable_prompt_tokens_for(&plain),
            102
        );
    }

    #[test]
    fn tool_result_content_is_charged_once_as_ordinary_content() {
        // `role: "tool"` content is an ordinary content string — pinned so
        // the tool-call accounting can never start double-counting it.
        let as_tool: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "tool", "tool_call_id": "c", "content": "a result"}],
        }))
        .unwrap();
        let as_user: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "a result"}],
        }))
        .unwrap();
        assert_eq!(
            chargeable_prompt_tokens_for(&as_tool),
            chargeable_prompt_tokens_for(&as_user)
        );
    }

    #[test]
    fn a_tool_less_request_charges_exactly_what_it_did_before() {
        // Regression guard for the overwhelming majority of traffic: no
        // `tools`, no `tool_calls` ⇒ the pre-tool-calling value, unchanged.
        let req = request(&["hello world!"], 100);
        assert_eq!(chargeable_prompt_tokens_for(&req), 48);
    }

    #[test]
    fn the_clamp_rises_with_the_tool_bytes_it_charges() {
        // The contract's third role: `charged_prompt = min(actual,
        // chargeable)`. The tools schema really is in the upstream prompt,
        // so charging its bytes must also *raise* the cap — otherwise the
        // server would keep clamping real tool-round usage down to a
        // content-only ceiling and eat the difference.
        let req: ChatCompletionRequest = serde_json::from_str(TOOL_ROUND_FIXTURE).unwrap();
        let model = test_model();
        let chargeable = chargeable_prompt_tokens_for(&req);
        assert_eq!(chargeable, 230);

        // Upstream reports 150 real prompt tokens — above a content-only
        // ceiling (13 bytes ⇒ ceil(26/3) + 24 + 32 = 65), below the extended
        // one, so it is now charged in full instead of being clamped away.
        let usage = Usage {
            prompt_tokens: 150,
            completion_tokens: 10,
            total_tokens: 160,
            completion_tokens_details: None,
        };
        assert_eq!(charge(&usage, &req, &model), FEE + 150 + 10 * 2);
    }
}
