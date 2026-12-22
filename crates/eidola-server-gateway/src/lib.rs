//! Eidola gateway library
//!
//! This module exposes the gateway's internal types for testing and reuse.

use std::sync::Arc;

use utoipa::OpenApi;
use utoipa_axum::{router::OpenApiRouter, routes};

pub mod api_doc;
pub mod auth;
pub mod backend;
pub mod coalesce;
pub mod credentials;
pub mod db;
pub mod engine_router;
pub mod engine_trust;
pub mod error;
pub mod handlers;
pub mod helpers;
pub mod middleware;
pub mod models;
pub mod padding;
pub mod response;
pub mod shutdown;
pub mod telemetry;
pub mod types;
pub mod verification;

/// Build a `rustls::ClientConfig` with Mozilla root CA certificates.
///
/// Used to configure reqwest clients when using `rustls-no-provider` (which
/// does not bundle any root certificates).
pub fn tls_config() -> rustls::ClientConfig {
    let mut root_store = rustls::RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    rustls::ClientConfig::builder()
        .with_root_certificates(root_store)
        .with_no_client_auth()
}

/// Largest request body a JSON route reads, in bytes; a longer one is
/// refused with 413. Shared with the node's limit
/// (`eidola_common::engine_protocol`), so a body accepted here is never one a
/// node refuses for its size.
pub const MAX_REQUEST_BODY_BYTES: usize =
    eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES;

/// Largest request body read without a large-body permit, in bytes, and the
/// largest read at all from a request that does not declare its length or on
/// a route that is not JSON (the router's `DefaultBodyLimit`).
pub const UNGATED_REQUEST_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Memory the gateway lets large request bodies (those past
/// [`UNGATED_REQUEST_BODY_BYTES`]) take while they are read and parsed, before
/// any credential is verified.
pub const LARGE_BODY_MEMORY_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Memory the gateway lets request bodies within
/// [`UNGATED_REQUEST_BODY_BYTES`] take while they are read and parsed, before
/// any credential is verified: each counts its declared length (or that
/// limit, when it declares none) and its text copied into the parse while it
/// is read, and its parse's nodes once its values are counted.
pub const SMALL_BODY_MEMORY_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// How many large request bodies are read and parsed at once: the budget over
/// the most one takes (`eidola_common::engine_deployment::read_slot_bytes` at
/// the largest body and the JSON value cap: the body, its text copied into
/// the parse, and the parse's nodes; measured for the node, which holds one
/// tree more than the gateway does, and for the gateway with the checks it
/// makes before verifying a spend by `tests/parse_memory.rs`).
pub fn large_body_permits() -> usize {
    let each = eidola_common::engine_deployment::read_slot_bytes(
        MAX_REQUEST_BODY_BYTES as u64,
        eidola_common::engine_protocol::MAX_REQUEST_JSON_VALUES as u64,
    );
    (LARGE_BODY_MEMORY_BUDGET_BYTES / each) as usize
}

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
        .routes(routes!(handlers::chat_completions))
        .routes(routes!(handlers::accounts))
        .routes(routes!(credentials::list_keys))
        .routes(routes!(credentials::issue_credentials))
        .routes(routes!(credentials::recover_refund))
        .layer(axum::extract::DefaultBodyLimit::max(
            UNGATED_REQUEST_BODY_BYTES,
        ))
}
