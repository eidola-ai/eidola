//! The spends that pay for a request: checked, recorded, and refunded what the
//! request did not cost.

use std::time::SystemTime;

use axum::Json;
use axum::response::IntoResponse;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use eidola_common::spend_credentials::partial_returns;
use opentelemetry::KeyValue;
use tracing::error;

use crate::AppState;
use crate::auth::ActSpend;
use crate::credentials::{self, KeyUse, RecordedSpend, RefundStage, SignedRefund, VerifiedSpend};
use crate::error::ServerError;
use crate::response::RefundInfo;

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

/// The fixed class of the error a refund-bearing response answers
/// (`ServerError::label`), carried on the response for the request counter.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RefusalLabel(pub(crate) &'static str);

/// Build an HTTP error response that carries a request's refunds, one per
/// input in input order.
pub(crate) fn error_response_with_refunds(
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
    pub(crate) fn hold(&self) -> u128 {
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

/// The cheap checks of one presented spend, before any proof is verified:
/// the challenge digest, the key it names (loaded, and still accepting
/// spends), the proof's request context against that key's, and a share of
/// at least one credit, which it returns (`credentials::presented_share`).
async fn check_spend_statics(state: &AppState, act: &ActSpend) -> Result<u128, ServerError> {
    let master_key = &state.credential_master_key;

    credentials::check_challenge(act)?;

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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A request's inputs as if recorded and served by `state`, with nothing
    /// on any row (`RecordedSpend::unrecorded`).
    pub(crate) fn paid_inputs(
        state: &AppState,
        acts: Vec<ActSpend>,
        shares: Vec<u128>,
    ) -> PaidInputs {
        PaidInputs(
            acts.into_iter()
                .zip(shares)
                .map(|(act, share)| RecordedSpend::unrecorded(&state.live_spends, act, share))
                .collect(),
        )
    }
}
