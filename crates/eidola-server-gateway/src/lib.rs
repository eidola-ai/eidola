//! Eidola gateway library
//!
//! This module exposes the gateway's internal types for testing and reuse.

use std::sync::Arc;

use utoipa::OpenApi;
use utoipa_axum::{router::OpenApiRouter, routes};

pub mod answer;
pub mod api_doc;
pub mod auth;
pub mod backend;
pub mod body;
pub mod charge;
pub mod coalesce;
pub mod credentials;
pub mod db;
pub mod engine_router;
pub mod engine_trust;
pub mod error;
pub mod handlers;
pub mod helpers;
pub mod models;
pub mod padding;
pub mod response;
pub mod settlement;
pub mod shutdown;
pub mod stream;
pub mod telemetry;
pub mod types;
pub mod verification;

/// Largest request body a JSON route reads, in bytes; a longer one is
/// refused with 413. Shared with the node's limit
/// (`eidola_common::engine_protocol`), so a body accepted here is never one a
/// node refuses for its size.
pub const MAX_REQUEST_BODY_BYTES: usize =
    eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES;

/// Largest request body that is a small one, in bytes: read and parsed under
/// the small bodies' budget ([`SMALL_BODY_MEMORY_BUDGET_BYTES`]). Also the
/// largest read at all from a request that does not declare its length or on
/// a route that is not JSON (the router's `DefaultBodyLimit`).
pub const UNGATED_REQUEST_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Memory the gateway lets large request bodies (those past
/// [`UNGATED_REQUEST_BODY_BYTES`]) take as bytes, from before they are read
/// until their credentials are verified: each counts the length it declares.
///
/// With [`LARGE_BODY_PARSE_BUDGET_BYTES`], the 2 GiB set aside for large
/// bodies before any credential is verified.
pub const LARGE_BODY_READ_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Memory the gateway lets the parses of large request bodies take before any
/// credential is verified: each counts its text copied into the parse and its
/// parse's nodes ([`body::large_body_parse_charge`]), once it has arrived and
/// its values are counted.
///
/// Apart from the bodies' own budget, so that bodies still arriving, which
/// may take many minutes, never hold what one that has arrived waits for.
/// Nothing that holds a share of this waits for a sender.
pub const LARGE_BODY_PARSE_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

// Any one body fits both budgets: its parse, waited for, can always be given.
const _: () = assert!(MAX_REQUEST_BODY_BYTES <= LARGE_BODY_READ_BUDGET_BYTES);
const _: () = assert!(
    MAX_REQUEST_BODY_BYTES as u64 * eidola_common::engine_deployment::PARSE_PER_TEXT_BYTE
        + eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES as u64
            * eidola_common::engine_deployment::PARSE_PER_VALUE_BYTES
        <= LARGE_BODY_PARSE_BUDGET_BYTES as u64
);

/// Memory the gateway lets request bodies within
/// [`UNGATED_REQUEST_BODY_BYTES`] take while they are read and parsed, before
/// any credential is verified: each counts its declared length (or that
/// limit, when it declares none) and its text copied into the parse while it
/// is read, and its parse's nodes once its values are counted. Apart from the
/// large bodies' budgets, so that no number of those keeps a small one out.
pub const SMALL_BODY_MEMORY_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Shared application state (Clone via inner Arc).
#[derive(Clone)]
pub struct AppState {
    inner: Arc<AppStateInner>,
}

pub struct AppStateInner {
    pub catalog: backend::Catalog,
    /// The router to Eidola-hosted engines; `None` when this build pins none.
    pub engines: Option<engine_router::EngineRouter>,
    pub db_pool: deadpool_postgres::Pool,
    pub credential_master_key: [u8; 32],
    pub credential_key_cache: credentials::KeyCache,
    /// The account service's origin, published at `GET /v1/accounts`; `None`
    /// answers `503`.
    pub accounts_base_url: Option<String>,
    /// The keys an issuance authorization must be made under; `None` answers
    /// every issuance `503`.
    pub issuance_keys: Option<eidola_common::issuance_authorization::AuthorizationKeys>,
    /// The spends this process is serving right now (`credentials::LiveSpends`).
    pub live_spends: Arc<credentials::LiveSpends>,
    /// Where and how many spend proofs are verified at once.
    pub proof_verifier: verification::ProofVerifier,
    /// Whether the last readiness check found the database's schema older than
    /// this build needs, so the log says so once ([`AppState::schema_seen`]).
    schema_behind: std::sync::atomic::AtomicBool,
}

impl AppState {
    pub fn new(
        catalog: backend::Catalog,
        engines: Option<engine_router::EngineRouter>,
        db_pool: deadpool_postgres::Pool,
        credential_master_key: [u8; 32],
        credential_key_cache: credentials::KeyCache,
        accounts_base_url: Option<String>,
        issuance_keys: Option<eidola_common::issuance_authorization::AuthorizationKeys>,
    ) -> Self {
        // Built here, so no request waits for the one build.
        credentials::params();
        Self {
            inner: Arc::new(AppStateInner {
                catalog,
                engines,
                db_pool,
                credential_master_key,
                credential_key_cache,
                accounts_base_url,
                issuance_keys,
                live_spends: Arc::default(),
                proof_verifier: verification::ProofVerifier::default(),
                schema_behind: Default::default(),
            }),
        }
    }

    /// Note whether the database has had the migration this build needs,
    /// logging when that changes. Returns whether it logged.
    pub(crate) fn schema_seen(&self, current: bool) -> bool {
        let was_behind = self
            .inner
            .schema_behind
            .swap(!current, std::sync::atomic::Ordering::Relaxed);
        if was_behind != current {
            return false;
        }
        if current {
            tracing::info!("the database has had the schema migration this build needs");
        } else {
            tracing::error!(
                "not ready: the database has not had schema migration {:04}, which this build \
                 needs, or this role may not read schema_migration: apply the migrations \
                 (crates/eidola-schema/README.md), then the grants",
                db::SCHEMA_MIGRATION
            );
        }
        true
    }

    /// This state, verifying proofs with `verifier`. Called before the state
    /// is shared.
    pub fn with_proof_verifier(mut self, verifier: verification::ProofVerifier) -> Self {
        Arc::get_mut(&mut self.inner)
            .expect("the proof verifier is set before the state is shared")
            .proof_verifier = verifier;
        self
    }
}

impl std::ops::Deref for AppState {
    type Target = AppStateInner;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Build the `OpenApiRouter` with all routes registered.
///
/// Used by both the server (`main.rs`) and the OpenAPI spec generator tool.
pub fn build_router() -> OpenApiRouter<AppState> {
    OpenApiRouter::with_openapi(api_doc::ApiDoc::openapi())
        .routes(routes!(handlers::health))
        .routes(routes!(handlers::live))
        .routes(routes!(handlers::ready))
        .routes(routes!(handlers::list_models))
        .routes(routes!(handlers::responses))
        .routes(routes!(handlers::accounts))
        .routes(routes!(credentials::list_keys))
        .routes(routes!(credentials::issue_credentials))
        .routes(routes!(credentials::recover_refund))
        .layer(axum::extract::DefaultBodyLimit::max(
            UNGATED_REQUEST_BODY_BYTES,
        ))
}
