//! The account service: the account API and the Stripe webhook receiver.
//!
//! Every variable is read under `EIDOLA_ENV_PREFIX` (`eidola_common::env`;
//! deployments use `ACCOUNTS_`), never by a bare name once a prefix is
//! set:
//!
//! - `DATABASE_URL` (required), `DATABASE_PASSWORD`, `DATABASE_SSL_CERT`
//! - `DATABASE_POOL_SIZE`: connections in the pool, 1 to 128 (default 8)
//! - `BIND_ADDR` (default `0.0.0.0:8080`)
//! - `STRIPE_API_KEY`: prices, checkout, subscription and portal (absent: `503`)
//! - `STRIPE_WEBHOOK_SECRET`: the webhook destination's signing secret
//!   (absent: the webhook route answers `503`)
//! - `ISSUANCE_AUTHORIZATION_KEY`: the 32-byte key issuance authorizations
//!   are made under (HMAC-SHA256), as 64 hex digits (absent: issuance
//!   answers `503`); the gateway's `ISSUANCE_AUTHORIZATION_KEYS` must hold it
//! - `TERMS_FEED_BASE_URL`, `TERMS_REFRESH_SECS`, and the static pins
//!   `TERMS_OF_SERVICE_SHA256` / `PRIVACY_POLICY_SHA256` (`terms`)
//! - `OTEL_*` and `RUST_LOG` (`telemetry`)

use std::net::SocketAddr;

use eidola_billing::stripe::StripeClient;
use eidola_common::env::Env;
use eidola_common::issuance_authorization::AuthorizationKey;
use eidola_server_accounts::db::{self, RecordRequiredOutcome};
use eidola_server_accounts::{AppState, credentials, telemetry, terms};
use tracing::{error, info, warn};

#[tokio::main]
async fn main() {
    let _ = eidola_tls::provider().install_default();
    let env = match Env::from_process() {
        Ok(env) => env,
        Err(e) => {
            eprintln!("Configuration error: {e}");
            std::process::exit(1);
        }
    };
    let otel = telemetry::init(&env);
    info!("environment variable prefix: {:?}", env.prefix());
    let result = run(&env).await;
    if let Err(e) = &result {
        error!("account service stopped: {e}");
    }
    if let Some(otel) = otel {
        otel.shutdown();
    }
    if result.is_err() {
        std::process::exit(1);
    }
}

fn optional(env: &Env, name: &str) -> Option<String> {
    env.var(name).filter(|s| !s.is_empty())
}

async fn run(env: &Env) -> Result<(), String> {
    let bind_addr: SocketAddr = optional(env, "BIND_ADDR")
        .unwrap_or_else(|| "0.0.0.0:8080".to_string())
        .parse()
        .map_err(|e| format!("invalid {}: {e}", env.name("BIND_ADDR")))?;
    let database_url = optional(env, "DATABASE_URL")
        .ok_or_else(|| format!("{} is required", env.name("DATABASE_URL")))?;
    let issuance_key = optional(env, "ISSUANCE_AUTHORIZATION_KEY")
        .map(|hex| {
            AuthorizationKey::from_hex(&hex)
                .map_err(|e| format!("{}: {e}", env.name("ISSUANCE_AUTHORIZATION_KEY")))
        })
        .transpose()?;
    let terms_seed = terms::seed_from_env(env)?;
    let terms_feed_base_url =
        optional(env, "TERMS_FEED_BASE_URL").map(|s| s.trim_end_matches('/').to_string());
    let terms_refresh =
        eidola_server_accounts::helpers::refresh_secs_from_env(env, "TERMS_REFRESH_SECS", 600)?;

    let pool = eidola_billing::connection::create_pool(
        &database_url,
        optional(env, "DATABASE_PASSWORD").as_deref(),
        optional(env, "DATABASE_SSL_CERT").as_deref(),
        env.database_pool_size()?,
    )?;
    eidola_billing::metrics::register_db_pool(pool.clone());

    let stripe = optional(env, "STRIPE_API_KEY").map(StripeClient::new);
    if stripe.is_none() {
        warn!(
            "{} not set: prices, checkout, subscription and portal answer 503",
            env.name("STRIPE_API_KEY")
        );
    }
    let webhook_secret = optional(env, "STRIPE_WEBHOOK_SECRET");
    if webhook_secret.is_none() {
        warn!(
            "{} not set: the Stripe webhook route answers 503",
            env.name("STRIPE_WEBHOOK_SECRET")
        );
    }
    match &issuance_key {
        Some(key) => info!(
            "issuance authorizations are made under key id {}",
            key.id_hex()
        ),
        None => warn!(
            "{} not set: credential issuance answers 503",
            env.name("ISSUANCE_AUTHORIZATION_KEY")
        ),
    }

    // Static terms pins go through the feed's monotonic upsert. A pin that
    // contradicts the recorded history is an operator error worth refusing to
    // start over.
    for doc in &terms_seed {
        match db::record_required_document(&pool, doc, None)
            .await
            .map_err(|e| e.to_string())?
        {
            RecordRequiredOutcome::Recorded => info!(
                "terms gate: {} seeded at version {} ({})",
                doc.document, doc.version, doc.sha256
            ),
            RecordRequiredOutcome::AlreadyRecorded => info!(
                "terms gate: {} version {} already on record",
                doc.document, doc.version
            ),
            RecordRequiredOutcome::HashConflict { stored_sha256 } => {
                return Err(format!(
                    "terms gate: seed for {} version {} has hash {} but that version is \
                     recorded with hash {stored_sha256}; fix the pin or publish a new version",
                    doc.document, doc.version, doc.sha256
                ));
            }
        }
    }
    if let Some(base_url) = terms_feed_base_url {
        info!("terms feed: polling {base_url} every {terms_refresh:?}");
        terms::spawn_terms_feed_task(pool.clone(), base_url, terms_refresh);
    } else if terms_seed.is_empty() {
        let required = match db::checkout(&pool).await {
            Ok(client) => db::get_required_documents(&client).await,
            Err(e) => Err(e),
        };
        match required {
            Ok(required) if required.is_empty() => warn!(
                "terms gate is off: neither {} nor a terms seed is set, and no required \
                 document is on record, so accounts are never asked to accept terms",
                env.name("TERMS_FEED_BASE_URL")
            ),
            Ok(_) => {}
            Err(e) => warn!("terms gate: reading the required documents failed: {e}"),
        }
    }

    credentials::spawn_issuance_pruning(pool.clone());
    db::spawn_keepalive(pool.clone(), std::time::Duration::from_secs(60));

    let state =
        AppState::new(pool, stripe, issuance_key, webhook_secret).map_err(|e| e.to_string())?;
    let shutdown = eidola_billing::runtime::shutdown_signal().map_err(|e| e.to_string())?;
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .map_err(|e| format!("could not bind {bind_addr}: {e}"))?;
    info!("listening on http://{bind_addr}");
    eidola_server_accounts::serve(listener, state, shutdown)
        .await
        .map_err(|e| e.to_string())
}
