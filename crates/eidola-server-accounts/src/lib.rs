//! Eidola's account service: the linked account API and the Stripe webhook
//! receiver.
//!
//! Everything tied to a known account lives here, outside the attested
//! gateway: accounts, terms acceptance, prices, checkout and the billing
//! portal, balances and the ledger, billing repair, and the debit for a
//! credential issuance. The issuer key does not: an issuance is debited here
//! and returned as an authorization (`eidola_common::issuance_authorization`)
//! that the client relays to the gateway, which signs. Balance mutations go
//! through `eidola-billing` and the schema's functions only.

use std::future::{Future, IntoFuture};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{DefaultBodyLimit, MatchedPath, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use eidola_billing::BillingError;
use eidola_billing::runtime::DatabaseHealth;
use eidola_billing::store::Store;
use eidola_billing::stripe::StripeClient;
use eidola_common::issuance_authorization::AuthorizationKey;
use eidola_telemetry::trace::Traceparent;
use opentelemetry::trace::{SpanContext, TraceContextExt};
use tokio::net::TcpListener;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;
use utoipa::OpenApi;
use utoipa_axum::{router::OpenApiRouter, routes};

pub mod account;
pub mod api_doc;
pub mod auth;
mod body;
pub mod credentials;
pub mod db;
pub mod error;
pub mod helpers;
pub mod telemetry;
pub mod terms;
pub mod webhooks;

/// How long active requests may run after a shutdown signal.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(30);

/// Shared application state (Clone via inner Arc).
#[derive(Clone)]
pub struct AppState {
    inner: Arc<AppStateInner>,
}

pub struct AppStateInner {
    pub db_pool: deadpool_postgres::Pool,
    /// Absent: the Stripe-backed endpoints answer `503`.
    pub stripe: Option<StripeClient>,
    /// Absent: issuance answers `503` (stored authorizations are still
    /// returned to retries).
    pub issuance_key: Option<AuthorizationKey>,
    /// Absent: the webhook route answers `503`.
    pub webhooks: Option<webhooks::Receiver>,
    /// The database's state as this process last found it, shared by the
    /// health check and the webhook route.
    pub database: Arc<DatabaseHealth>,
    /// Where issuance proofs are checked, off the async workers.
    pub proof_checks: credentials::ProofChecks,
}

impl AppState {
    pub fn new(
        db_pool: deadpool_postgres::Pool,
        stripe: Option<StripeClient>,
        issuance_key: Option<AuthorizationKey>,
        webhook_secret: Option<String>,
    ) -> Result<Self, BillingError> {
        // Built here, so no issuance check waits for the one build.
        credentials::params();
        let database = Arc::new(DatabaseHealth::new());
        let webhooks = webhook_secret
            .map(|secret| {
                webhooks::Receiver::new(Store::new(db_pool.clone()), secret, database.clone())
            })
            .transpose()?;
        Ok(Self {
            inner: Arc::new(AppStateInner {
                db_pool,
                stripe,
                issuance_key,
                webhooks,
                database,
                proof_checks: credentials::ProofChecks::default(),
            }),
        })
    }
}

impl std::ops::Deref for AppState {
    type Target = AppStateInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// The account API with its OpenAPI document: what `generate-openapi`
/// publishes.
pub fn build_router() -> OpenApiRouter<AppState> {
    OpenApiRouter::with_openapi(api_doc::ApiDoc::openapi())
        .routes(routes!(live))
        .routes(routes!(ready))
        .routes(routes!(healthz))
        .routes(routes!(account::list_prices))
        .routes(routes!(account::create_account, account::get_account))
        .routes(routes!(account::get_terms))
        .routes(routes!(account::accept_terms))
        .routes(routes!(account::get_subscription))
        .routes(routes!(account::create_portal_session))
        .routes(routes!(account::create_checkout))
        .routes(routes!(
            account::reconcile_billing,
            account::get_reconciliation
        ))
        .routes(routes!(account::get_balances))
        .routes(routes!(account::get_ledger))
        .routes(routes!(credentials::issue_credentials))
}

/// Every route this server serves: the account API, its OpenAPI document,
/// the Stripe webhook and the health checks.
pub fn app(state: AppState) -> axum::Router {
    let (router, api) = build_router().split_for_parts();
    let spec = api.to_json().expect("OpenAPI spec serialization failed");
    router
        .route(
            "/openapi.json",
            get(move || {
                let spec = spec.clone();
                async move { ([("content-type", "application/json")], spec) }
            }),
        )
        .route("/v1/webhooks/stripe", post(webhooks::stripe_webhook))
        .route_layer(axum::middleware::from_fn(measure))
        .layer(axum::middleware::map_request(body::one_buffer))
        .layer(DefaultBodyLimit::max(body::MAX_BODY_BYTES))
        .with_state(state)
}

/// The account service can respond to HTTP requests.
#[utoipa::path(
    get,
    path = "/health/live",
    tag = "Public",
    responses(
        (status = 200, description = "Account service is responsive", body = String, content_type = "text/plain", example = "ok")
    )
)]
async fn live() -> impl IntoResponse {
    ([(header::CACHE_CONTROL, "no-store")], "ok")
}

/// The database answers, admits this build's billing ingress protocol, and
/// has had the schema migration this build needs.
/// Stripe is optional and is never contacted by a health check.
#[utoipa::path(
    get,
    path = "/health/ready",
    tag = "Public",
    responses(
        (status = 200, description = "Ready for traffic", body = String, content_type = "text/plain", example = "ok"),
        (status = 503, description = "Unavailable", body = String, content_type = "text/plain", example = "unavailable")
    )
)]
async fn ready(State(state): State<AppState>) -> impl IntoResponse {
    let status = readiness(&state).await;
    let body = if status.is_success() {
        "ok"
    } else {
        "unavailable"
    };
    (status, [(header::CACHE_CONTROL, "no-store")], body)
}

/// Legacy readiness check with an empty body. Use `/health/ready` for new deployments.
#[utoipa::path(
    get,
    path = "/healthz",
    tag = "Public",
    responses(
        (status = 200, description = "Ready for traffic"),
        (status = 503, description = "Unavailable")
    )
)]
async fn healthz(State(state): State<AppState>) -> impl IntoResponse {
    (
        readiness(&state).await,
        [(header::CACHE_CONTROL, "no-store")],
    )
}

async fn readiness(state: &AppState) -> StatusCode {
    // Bound the complete check, including waiting for a connection.
    let store = Store::new(state.db_pool.clone());
    let check = async {
        store.check_ingress_protocol().await?;
        store.check_schema().await
    };
    let result = tokio::time::timeout(Duration::from_secs(2), check)
        .await
        .unwrap_or_else(|_| Err(BillingError::Database("readiness check timed out".into())));
    state
        .database
        .observe("server", result.as_ref().map(|_| ()));
    match result {
        Ok(()) => StatusCode::OK,
        Err(_) => StatusCode::SERVICE_UNAVAILABLE,
    }
}

/// Time each routed request under its matched route template, which is fixed
/// in code, inside an `http.request` span that is exported only when the
/// request carries a sampled `traceparent` (`telemetry`).
async fn measure(request: Request, next: Next) -> Response {
    let method = match *request.method() {
        Method::GET => "GET",
        Method::POST => "POST",
        _ => "other",
    };
    let route = request
        .extensions()
        .get::<MatchedPath>()
        .map(|path| path.as_str().to_string())
        .unwrap_or_else(|| "unmatched".to_string());

    let span = tracing::info_span!(
        "http.request",
        otel.kind = "server",
        http.request.method = method,
        http.route = %route,
        http.response.status_code = tracing::field::Empty,
        otel.status_code = tracing::field::Empty,
    );
    // Before the handler runs: the first child span started under this one
    // causes it to be built, fixing its sampled flag.
    if let Some(parent) = requested_trace_parent(request.headers()) {
        // Fails only when no OpenTelemetry layer is installed, when nothing
        // is exported anyway.
        let _ = span.set_parent(opentelemetry::Context::new().with_remote_span_context(parent));
    }

    async move {
        let started = std::time::Instant::now();
        let response = next.run(request).await;
        let status = response.status().as_u16();
        let span = tracing::Span::current();
        span.record("http.response.status_code", status);
        // A server error fails the span (OpenTelemetry's HTTP conventions),
        // without the ERROR event that would otherwise be the way to say so.
        if response.status().is_server_error() {
            span.record("otel.status_code", "error");
        }
        telemetry::metrics::http_request(method, route, status, started.elapsed());
        response
    }
    .instrument(span)
    .await
}

/// The sampled remote parent a request asked to be traced under, or `None`
/// (`eidola_telemetry::trace::Traceparent` decides), counting every
/// `traceparent` received.
fn requested_trace_parent(headers: &HeaderMap) -> Option<SpanContext> {
    let lines = headers.get_all("traceparent");
    let read = Traceparent::read(lines.iter().map(|line| line.as_bytes()))?;
    telemetry::metrics::traceparent_received(read.outcome());
    read.sampled_parent()
}

/// Check the database admits this build, then serve until `shutdown`,
/// allowing active requests [`SHUTDOWN_GRACE`] to finish. A shutdown during
/// the startup check ends it at once. Unacknowledged webhook deliveries
/// remain Stripe's to retry.
pub async fn serve(
    listener: TcpListener,
    state: AppState,
    shutdown: impl Future<Output = ()>,
) -> Result<(), BillingError> {
    tokio::pin!(shutdown);
    let store = Store::new(state.db_pool.clone());
    tokio::select! {
        biased;
        () = &mut shutdown => return Ok(()),
        result = store.check_ingress_protocol() => result?,
    }
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let server = axum::serve(listener, app(state))
        .with_graceful_shutdown(async move {
            let _ = stopped.await;
        })
        .into_future();
    tokio::pin!(server);
    let failed = |_| BillingError::Network("account service listener failed".into());
    tokio::select! {
        result = &mut server => result.map_err(failed),
        () = &mut shutdown => {
            let _ = stop.send(());
            match tokio::time::timeout(SHUTDOWN_GRACE, &mut server).await {
                Ok(result) => result.map_err(failed),
                Err(_) => {
                    tracing::warn!("shutdown grace elapsed; unfinished requests were dropped");
                    Ok(())
                }
            }
        }
    }
}
