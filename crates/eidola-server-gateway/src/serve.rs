//! Eidola gateway - A privacy-transparent AI proxy.
//!
//! The gateway takes a conversation as a list of items and routes it to Eidola's own inference engines, in confidential VMs it
//! attests against the deployments pinned in its own build, enriching
//! responses with inline privacy metadata and cryptographic verification.

use std::net::SocketAddr;

use axum::http::StatusCode;
use tokio::net::TcpListener;
use tracing::{error, info, warn};

use eidola_common::env::Env;
use eidola_common::issuance_authorization::AuthorizationKeys;
use eidola_server_gateway::AppState;
use eidola_server_gateway::backend::Catalog;
use eidola_server_gateway::credentials;
use eidola_server_gateway::telemetry;
use eidola_telemetry::http::{RequestMetrics, observe};

/// Server configuration.
struct Config {
    bind_addr: SocketAddr,
    database_url: String,
    database_password: Option<String>,
    database_ssl_cert: Option<String>,
    /// How many database connections this process may hold
    /// (`DATABASE_POOL_SIZE`).
    database_pool_size: std::num::NonZeroUsize,
    credential_master_key: [u8; 32],
    /// The account service's origin, published at `GET /v1/accounts`
    /// (`ACCOUNTS_BASE_URL`).
    accounts_base_url: Option<String>,
    /// The keys issuance authorizations are checked against
    /// (`ISSUANCE_AUTHORIZATION_KEYS`).
    issuance_keys: Option<AuthorizationKeys>,
    /// The bearer token Eidola's inference nodes verify (`ENGINE_TOKEN`).
    /// Required when this build pins an engine deployment.
    engine_token: Option<String>,
    /// How often the engine placement table is re-read.
    engine_placement_refresh: std::time::Duration,
    /// How many spend proofs are verified at once
    /// (`PROOF_VERIFICATION_THREADS`).
    proof_verification_threads: std::num::NonZeroUsize,
}

impl Config {
    async fn load(env: &Env) -> Result<Self, String> {
        let bind_addr = env
            .var("BIND_ADDR")
            .unwrap_or_else(|| "127.0.0.1:8443".to_string())
            .parse()
            .map_err(|e| format!("invalid {}: {}", env.name("BIND_ADDR"), e))?;

        let database_url = env.var("DATABASE_URL").ok_or_else(|| {
            format!(
                "{} environment variable is required",
                env.name("DATABASE_URL")
            )
        })?;

        let database_password = env.var("DATABASE_PASSWORD").filter(|s| !s.is_empty());

        let database_ssl_cert = env.var("DATABASE_SSL_CERT").filter(|s| !s.is_empty());

        let database_pool_size = env.database_pool_size()?;

        let accounts_base_url = env
            .var("ACCOUNTS_BASE_URL")
            .filter(|s| !s.is_empty())
            .map(|raw| {
                eidola_server_gateway::helpers::parse_accounts_base_url(&raw)
                    .map_err(|e| format!("{}: {e}", env.name("ACCOUNTS_BASE_URL")))
            })
            .transpose()?;

        let issuance_keys = env
            .var("ISSUANCE_AUTHORIZATION_KEYS")
            .filter(|s| !s.is_empty())
            .map(|raw| {
                AuthorizationKeys::parse(&raw).map_err(|e| {
                    format!(
                        "{} must list whitespace-separated keys: {e}",
                        env.name("ISSUANCE_AUTHORIZATION_KEYS")
                    )
                })
            })
            .transpose()?;

        // The gateway's token for Eidola's inference nodes: a secret, like the
        // others. Absent, the gateway starts without an engine router (see
        // `main`).
        let engine_token = env.var("ENGINE_TOKEN").filter(|s| !s.is_empty());

        let master_key_var = env.name("CREDENTIAL_MASTER_KEY");
        let credential_master_key_hex = env
            .var("CREDENTIAL_MASTER_KEY")
            .ok_or_else(|| format!("{master_key_var} environment variable is required"))?;
        // The hex error is discarded, not interpolated: its Display quotes
        // the offending character — a byte of the configured master key.
        let key_bytes = hex::decode(&credential_master_key_hex)
            .map_err(|_| format!("invalid {master_key_var} hex"))?;
        let credential_master_key: [u8; 32] = key_bytes
            .try_into()
            .map_err(|_| format!("{master_key_var} must be exactly 32 bytes (64 hex chars)"))?;

        // A refresh period drives a detached loop where zero is a
        // live-process failure (a panicked ticker), so it is refused here.
        let engine_placement_refresh = env.refresh_secs("ENGINE_PLACEMENT_REFRESH_SECS", 30)?;

        let proof_verification_threads = match env
            .var("PROOF_VERIFICATION_THREADS")
            .filter(|s| !s.is_empty())
        {
            Some(raw) => raw.parse().map_err(|_| {
                format!(
                    "{} must be a whole number of threads, at least one",
                    env.name("PROOF_VERIFICATION_THREADS")
                )
            })?,
            None => eidola_server_gateway::verification::default_threads(),
        };

        Ok(Config {
            bind_addr,
            database_url,
            database_password,
            database_ssl_cert,
            database_pool_size,
            credential_master_key,
            accounts_base_url,
            issuance_keys,
            engine_token,
            engine_placement_refresh,
            proof_verification_threads,
        })
    }
}

/// Engine wiring supplied by a development executable, never by environment
/// variables in the production binary. Everything else boots identically.
pub struct EngineSetup {
    pub models: Vec<eidola_server_gateway::engine_router::EngineModel>,
    pub clients: eidola_server_gateway::engine_router::ClientFactory,
}

pub async fn run(
    engine_setup: Option<EngineSetup>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // Install the pure-Rust crypto provider for TLS (must be done before any TLS operations)
    rustls::crypto::CryptoProvider::install_default(eidola_tls::provider())
        .expect("failed to install rustls crypto provider");

    // Every variable below is read under this prefix, so it is read first:
    // nothing, not even logging, is configured before it.
    let env = match Env::from_process() {
        Ok(env) => env,
        Err(e) => {
            eprintln!("Configuration error: {e}");
            std::process::exit(1);
        }
    };

    // Initialize logging + optional OpenTelemetry (when OTEL_EXPORTER_OTLP_ENDPOINT is set).
    let otel_guard = telemetry::init(&env);
    info!(target: "eidola_server_gateway", "Environment variable prefix: {:?}", env.prefix());

    let result = start(&env, engine_setup).await;
    if let Err(e) = &result {
        error!(target: "eidola_server_gateway", "gateway stopped: {e}");
    }
    // The global subscriber and meter provider hold the exporters until the
    // process ends, so nothing buffered leaves unless it is flushed here.
    if let Some(guard) = otel_guard {
        guard.shutdown();
    }
    result
}

/// Configure and serve until shutdown. A failure is returned, not logged:
/// [`run`] logs it once, before telemetry is flushed.
async fn start(
    env: &Env,
    engine_setup: Option<EngineSetup>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let config = Config::load(env)
        .await
        .map_err(|e| format!("Configuration error: {e}"))?;

    info!(target: "eidola_server_gateway", "Starting Eidola server on {}", config.bind_addr);

    // Create database connection pool
    let db_pool = eidola_postgres::create_pool(
        &config.database_url,
        config.database_password.as_deref(),
        config.database_ssl_cert.as_deref(),
        config.database_pool_size,
    )
    .map_err(|e| format!("Database pool error: {e}"))?;
    eidola_postgres::metrics::register_pool(db_pool.clone());

    if config.accounts_base_url.is_none() {
        warn!(target: "eidola_server_gateway",
            "{} not set: GET /v1/accounts answers 503",
            env.name("ACCOUNTS_BASE_URL")
        );
    }
    match &config.issuance_keys {
        Some(keys) => info!(target: "eidola_server_gateway",
            "credential issuance accepts authorization key id(s) {}", keys.ids_hex().join(", ")
        ),
        None => warn!(target: "eidola_server_gateway",
            "{} not set: credential issuance answers 503",
            env.name("ISSUANCE_AUTHORIZATION_KEYS")
        ),
    }

    // Credential key cache. Key windows come from the public calendar
    // (`eidola_common::issuer_calendar`), not from configuration.
    let credential_key_cache: credentials::KeyCache = Default::default();

    // The router to Eidola-hosted engines, when this build pins any. Each
    // upstream's client attests against its model's compiled-in pins; the
    // placement table only says where engines are. A first placement read and
    // probe run before the server listens, so a healthy deployment takes
    // traffic from the start; a failure there is not fatal (the refresh task
    // keeps trying, and requests for those models are refused meanwhile).
    //
    // Without `ENGINE_TOKEN` there is no router: no node would accept this
    // gateway, so it serves the catalog, keys and issuance, and refuses
    // every inference request as unavailable, with its charge refunded.
    if config.engine_token.is_none()
        && !eidola_server_gateway::engine_trust::PINNED_MODELS.is_empty()
    {
        error!(target: "eidola_server_gateway",
            "ENGINE_TOKEN is not set: this build pins engine deployments and cannot reach them; \
             inference requests are refused until the deployment supplies it"
        );
    }
    let require_ready_engine = engine_setup.is_some();
    let engines = match config.engine_token.clone() {
        Some(token) if !eidola_server_gateway::engine_trust::PINNED_MODELS.is_empty() => {
            use eidola_server_gateway::engine_router::{self, placement};
            let token = eidola_server_gateway::engine_trust::protocol::EngineToken::new(token)
                .map_err(|e| format!("ENGINE_TOKEN: {e}"))?;
            let setup = match engine_setup {
                Some(setup) => setup,
                None => {
                    let models = engine_router::EngineModel::compiled()?;
                    EngineSetup {
                        models,
                        clients: engine_router::attesting_client_factory(
                            engine_router::AttestationRoots {
                                tls_roots: eidola_tls::webpki_roots(),
                                trusted_ark_der: None,
                                trusted_ask_der: None,
                            },
                        ),
                    }
                }
            };
            let router = engine_router::EngineRouter::new(
                setup.models,
                token,
                setup.clients,
                engine_router::RouterConfig {
                    placement_refresh: config.engine_placement_refresh,
                    ..Default::default()
                },
            );
            let source: std::sync::Arc<dyn placement::PlacementSource> =
                std::sync::Arc::new(placement::PostgresPlacement(db_pool.clone()));
            info!(target: "eidola_server_gateway", "Reading engine placement and probing engines...");
            router.refresh(source.as_ref()).await;
            if require_ready_engine
                && router
                    .upstream_states()
                    .iter()
                    .any(|(_, ready, _)| *ready == 0)
            {
                return Err("local CPU engine did not pass its attested probe; rerun just dev/services and inspect engine-shim logs".into());
            }
            router.spawn(source);
            telemetry::metrics::register_engine_router(router.clone());
            Some(router)
        }
        _ => None,
    };

    // The catalog, priced. `PRICING_OVERRIDES` is keyed by weights hash, and
    // an override that names no served model, or does not fit its pricing,
    // refuses the boot rather than being ignored.
    let pricing_overrides = env.var("PRICING_OVERRIDES").filter(|s| !s.is_empty());
    let catalog = Catalog::new(pricing_overrides.as_deref())?;

    // Create shared state
    let state = AppState::new(
        catalog,
        engines,
        db_pool,
        config.credential_master_key,
        credential_key_cache,
        config.accounts_base_url,
        config.issuance_keys,
    )
    .with_proof_verifier(eidola_server_gateway::verification::ProofVerifier::new(
        config.proof_verification_threads,
    ));
    info!(target: "eidola_server_gateway",
        "Verifying spend proofs on up to {} thread(s)", config.proof_verification_threads
    );

    // Verify that this server's clock agrees with the database clock
    // before doing anything that writes time-anchored state. A skewed
    // node would otherwise create issuer keys with bogus issuance
    // windows that other (correctly-clocked) nodes would never
    // produce, polluting shared state.
    eidola_server_gateway::db::check_clock_skew(
        &state.db_pool,
        eidola_server_gateway::db::MAX_CLOCK_SKEW,
    )
    .await
    .map_err(|e| format!("Database clock skew check failed: {e}"))?;

    // Provision issuer keys on boot and start periodic rotation task.
    match credentials::ensure_keys(
        &state.credential_key_cache,
        &state.credential_master_key,
        &state.db_pool,
    )
    .await
    {
        Ok(key_hash) => {
            info!(target: "eidola_server_gateway", "Issuer key ready: {}", hex::encode(key_hash))
        }
        Err(e) => {
            warn!(target: "eidola_server_gateway", "Failed to provision issuer keys on boot: {}", e)
        }
    }

    credentials::spawn_key_rotation_task(
        state.credential_key_cache.clone(),
        state.credential_master_key,
        state.db_pool.clone(),
    );

    // Keep the database connection pool warm and prevent serverless Postgres
    // (e.g. Neon) from autosuspending the compute during quiet periods.
    eidola_postgres::spawn_keepalive(state.db_pool.clone(), std::time::Duration::from_secs(60));

    // Build the router with OpenAPI integration
    let live_spends = state.live_spends.clone();
    let (router, api) = eidola_server_gateway::build_router()
        .with_state(state)
        .split_for_parts();

    // Store the generated OpenAPI spec for the /openapi.json endpoint
    let api_json = api.to_json().expect("OpenAPI spec serialization failed");
    let router = router.route(
        "/openapi.json",
        axum::routing::get(move || {
            let spec = api_json.clone();
            async move { (StatusCode::OK, [("content-type", "application/json")], spec) }
        }),
    );
    // Every response shaped, refusals and 404s included (`padding::shape`);
    // observed outside that, so the metrics see what the client got.
    let app =
        eidola_server_gateway::padding::shape(router).layer(axum::middleware::from_fn_with_state(
            RequestMetrics::new(telemetry::metrics::LATENCY_BUCKETS),
            observe,
        ));

    let listener = TcpListener::bind(config.bind_addr).await?;
    info!(target: "eidola_server_gateway", "Listening on http://{}", config.bind_addr);
    eidola_server_gateway::shutdown::serve(listener, app, live_spends, shutdown_signal()).await?;

    Ok(())
}

/// Wait for SIGINT or SIGTERM, which start the drain (`shutdown::serve`).
async fn shutdown_signal() {
    use tokio::signal;

    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => info!(target: "eidola_server_gateway", "received SIGINT, shutting down"),
        _ = terminate => info!(target: "eidola_server_gateway", "received SIGTERM, shutting down"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_openapi_spec_generation() {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());

        // Build the full router to capture paths from handler annotations.
        let (_, spec) = eidola_server_gateway::build_router().split_for_parts();

        // Verify basic info
        assert_eq!(spec.info.title, "Eidola API");
        assert_eq!(spec.info.version, "0.0.0");

        // Verify paths exist
        for path in ["/health/live", "/health/ready", "/health"] {
            assert!(spec.paths.paths.contains_key(path), "missing {path}");
        }
        assert!(
            spec.paths.paths.contains_key("/v1/models"),
            "missing /v1/models path"
        );
        for path in [
            "/v1/responses",
            "/v1/keys",
            "/v1/accounts",
            "/v1/credentials/issue",
        ] {
            assert!(spec.paths.paths.contains_key(path), "missing {path}");
        }
        // The gateway authenticates no account: HTTP Basic is the account
        // service's.
        let schemes = &spec.components.as_ref().unwrap().security_schemes;
        assert!(
            !schemes.contains_key("basic"),
            "the gateway authenticates no account"
        );

        // Verify schemas exist
        let schemas = spec.components.as_ref().unwrap();
        assert!(
            schemas.schemas.contains_key("ResponseRequest"),
            "missing ResponseRequest schema"
        );
        let schema = |name: &str| serde_json::to_string(&schemas.schemas[name]).unwrap();
        assert!(schema("ItemToolDefinition").contains("schemas/ItemTool"));
        assert!(schema("ResponseRequest").contains("schemas/ItemToolDefinition"));

        // The published `cache_key` pattern admits exactly the texts the
        // decoder accepts: every byte leading, in the middle and last in an
        // otherwise valid key, and keys of the wrong length.
        let request: serde_json::Value = serde_json::from_str(&schema("ResponseRequest")).unwrap();
        let pattern = request["properties"]["cache_key"]["pattern"]
            .as_str()
            .expect("cache_key publishes a pattern");
        let pattern = regex::Regex::new(pattern).unwrap();
        // 32 bytes 0x00..0x1f.
        const KEY: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";
        let mut texts = vec![String::new(), KEY[..42].to_string(), format!("{KEY}A")];
        for c in (0u8..=255).map(char::from) {
            texts.push(format!("{}{c}", &KEY[..42]));
            texts.push(format!("{c}{}", &KEY[1..]));
            texts.push(format!("{}{c}{}", &KEY[..20], &KEY[21..]));
        }
        let mut accepted = 0;
        for text in texts {
            let published = pattern.is_match(&text);
            let key: Result<eidola_common::items::CacheKey, _> =
                serde_json::from_value(text.clone().into());
            assert_eq!(published, key.is_ok(), "{text:?}");
            accepted += usize::from(published);
        }
        // 16 canonical last characters, 64 leading and 64 in the middle.
        assert_eq!(accepted, 16 + 64 + 64);

        // Verify JSON serialization works
        let json = spec.to_json().expect("failed to serialize to JSON");
        assert!(json.contains("Eidola API"));
        assert!(json.contains("/v1/responses"));
    }
}
