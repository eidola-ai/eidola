//! Top-level HTTP handlers: health, models, the account service's location,
//! and the two routes that answer a paid request.

use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use eidola_common::items::{Request as ItemsBody, events::ClientEvent};
use eidola_common::pricing;
use opentelemetry::KeyValue;
use tokio::sync::mpsc;

use crate::AppState;
use crate::auth::ActSpend;
use crate::backend::{BackendStreamEvent, ResolvedModel};
use crate::body::{BodyPermit, ChatRequest, ItemsRequest};
use crate::charge::{RequestPrice, check_completion_ceiling, check_declared_prompt};
use crate::engine_trust::protocol::Validated;
use crate::error::ServerError;
use crate::request::PaidRequest;
use crate::settlement::{
    PaidInputs, RefusalLabel, check_presented_spends, error_response_with_refunds, record_inputs,
    settle_inputs,
};
use crate::stream::{
    EarlyEnding, MAX_REQUEST_DURATION, RequestLimit, handle_streaming_request,
    request_deadline_error, request_shutdown_error,
};
use crate::types::{ChatCompletionChunk, ChatCompletionRequest, ErrorResponse, ModelsResponse};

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

/// Send a request to the engines that serve its model, as a stream.
async fn dispatch_stream<R: PaidRequest>(
    state: &AppState,
    request: &Validated<R>,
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
    request: &impl PaidRequest,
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
pub(crate) fn check_hold_equals_worst_case(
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
    ChatRequest(validated, reading): ChatRequest,
) -> Result<axum::response::Response, ServerError> {
    answer(state, headers, validated, reading).await
}

/// Answer a list of items, or continue the last of them.
///
/// Paid, priced, refused and refunded as `POST /v1/chat/completions` is, with
/// the same credentials in the same member. A request says what a
/// conversation is made of in the order it was made (messages, reasoning,
/// function calls and their outputs), and the answer is more of the same:
/// each output item is given out as it is generated, and can be sent back as
/// it came.
#[utoipa::path(
    post,
    path = "/v1/responses",
    tag = "Unlinked",
    request_body = ItemsBody,
    responses(
        (status = 200, description = "The answer, as server-sent events written in fixed-size frames on a fixed tick: `response.created`, each output item (`item.started`, `item.delta`s, `item.done`), `response.done`, then a `response.refund` event carrying the privacy and verification metadata and the refunds, then `[DONE]`. A stream that ended early (its engine failed, its client stopped reading, it reached the gateway's deadline, or the gateway ended it to shut down) carries the `response.refund` event, charged for what was generated, and no `[DONE]`", content_type = "text/event-stream", body = ClientEvent),
        (status = 400, description = "Invalid request; a member the request type does not name; a request outside what a node serves (an empty `input`, an `incomplete` item other than the last, `phase`, `status` or `tokens` on a system or user message, a tool with `strict: true`, stop sequences, sampling or a continuation past their bounds) or, for a model that resolves, a conversation its prompt format does not render; a malformed model reference (`invalid_model_reference`: not `tag`, `tag@sha256:<hex>` or `sha256:<hex>`), a `cached_prefix` without a `cache_key` or with no cached token, a malformed refund recovery key, more than two credentials, one credential presented twice, a share of zero, or a credential in a header (refused before any credential is spent); or, after the credentials are spent and charged only the request fee (each share's remainder refunded, in input order): a hold above the worst-case cost, a `max_output_tokens` past the model's, a `cached_prefix` to a model that sells no cached prompt rate or declaring a prompt longer than its context window", body = ErrorResponse),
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
pub async fn responses(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    ItemsRequest(validated, reading): ItemsRequest,
) -> Result<axum::response::Response, ServerError> {
    answer(state, headers, validated, reading).await
}

/// Answer a paid request, whichever route it came by.
async fn answer<R: PaidRequest>(
    state: AppState,
    headers: axum::http::HeaderMap,
    mut validated: Validated<R>,
    reading: BodyPermit,
) -> Result<axum::response::Response, ServerError> {
    // The model reference is resolved to a weights hash here, at the edge:
    // the request is rewritten to name the hash, so routing, the node,
    // billing, logs and telemetry see only the hash, never the tag the
    // client sent. A malformed reference is refused before anything is
    // spent; a well-formed one that names no served model is refused after
    // the credential is spent, charged the request fee, like every
    // validation refusal.
    let resolution = state.catalog.resolve(validated.request().model());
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
    let stream = validated.request().streams();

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
        Ok(acts) => paid_phases(&state, acts, validated, resolution, reading).await,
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
fn refuse_unstreamed(request: &impl PaidRequest) -> Result<(), ServerError> {
    if request.streams() {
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
fn refuse_unserved<R: PaidRequest>(
    validated: &mut Validated<R>,
    resolved: Option<&ResolvedModel>,
) -> Result<(), ServerError> {
    R::check(validated)?;
    if let Some(resolved) = resolved {
        R::check_prompt(validated, resolved.architecture)?;
    }
    Ok(())
}

async fn paid_phases<R: PaidRequest>(
    state: &AppState,
    acts: Vec<ActSpend>,
    validated: Validated<R>,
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
pub(crate) async fn run_paid_request<R: PaidRequest>(
    state: AppState,
    validated: Validated<R>,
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
pub(crate) async fn run_paid_request_within<R: PaidRequest>(
    state: AppState,
    validated: Validated<R>,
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
pub(crate) async fn open_upstream<R: PaidRequest>(
    state: &AppState,
    validated: &Validated<R>,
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
    if validated.request().cached_prefix().is_some() {
        return Opened::Answered(refuse_paid(state, inputs, &error).await);
    }
    let refunds = settle_inputs(state, inputs, inputs.hold()).await;
    Opened::Answered(error_response_with_refunds(&error, refunds))
}

/// What opening a paid request's engine stream came to.
pub(crate) enum Opened {
    Stream(mpsc::Receiver<Result<BackendStreamEvent, ServerError>>),
    /// Settled without a stream; this is the request's answer.
    Answered(axum::response::Response),
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::charge::tests::{FEE, cached_model, declared, request, test_model, worst_case_cost};
    use crate::engine_trust::protocol::ValidatedRequest;
    use crate::padding;
    use crate::settlement::tests::paid_inputs;
    use crate::types::Model;
    use axum::extract::Request;
    use base64::Engine;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use eidola_common::spend_credentials::partial_returns;
    use std::time::SystemTime;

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

    /// A request for items is refused before any spend as a chat request is,
    /// in the same order, through the router the server runs.
    #[tokio::test]
    async fn the_items_route_refuses_before_any_spend() {
        use tower::ServiceExt;

        let state = crate::credentials::tests::unreachable_state(Default::default());
        let (router, _) = crate::build_router().with_state(state).split_for_parts();
        let app = padding::shape(router);
        let asks = r#"[{"type":"message","role":"user","content":"hi"}]"#;
        let model = &crate::models::MODEL_CATALOG[0].sha256;
        let credentials = r#""credentials":[{"token":"AAAA","refund_key":"AAAA"}]"#;
        for (case, body, status, says) in [
            (
                "a malformed model",
                format!(r#"{{"model":"a b@","input":{asks}}}"#),
                400,
                "model",
            ),
            (
                "no credentials",
                format!(r#"{{"model":"sha256:{model}","input":{asks}}}"#),
                401,
                "credential",
            ),
            (
                "a member no request has",
                format!(r#"{{"model":"sha256:{model}","input":{asks},"stream":true}}"#),
                422,
                "",
            ),
            (
                "nothing asked",
                format!(r#"{{"model":"sha256:{model}","input":[],{credentials}}}"#),
                400,
                "input",
            ),
            (
                "nothing asked of no model",
                format!(r#"{{"model":"no-such-model","input":[],{credentials}}}"#),
                400,
                "input",
            ),
        ] {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            let got = response.status().as_u16();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert_eq!(got, status, "{case}: {text}");
            assert!(text.contains(says), "{case}: {text}");
            assert_eq!(bytes.len(), padding::MIN_BODY_BUCKET, "{case}");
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
                architecture: eidola_common::architecture::Architecture::MimoV26Flash,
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
                .find(&format!("fn {name}<"))
                .or_else(|| source.find(&format!("fn {name}(")))
                .unwrap_or_else(|| panic!("{name} exists"));
            let end = start + source[start..].find("\n}\n").expect("a closing brace");
            &source[start..end]
        };
        let handler = body_of("answer");
        let default = handler
            .find("default_completion_ceiling(")
            .expect("the handler gives an absent ceiling the declared one");
        let first_read = handler
            .find("paid_phases(")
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
}
