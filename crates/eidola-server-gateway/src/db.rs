//! Database connection pool and query helpers.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use deadpool_postgres::{Manager, ManagerConfig, Object, Pool, RecyclingMethod};
use eidola_telemetry::trace::in_span;
use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use tokio_postgres::config::SslMode;
use tokio_postgres::types::Type;
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::credentials::SealedRefundToken;
use crate::error::ServerError;

// --- Connections ---
//
// Every connection is TLS, with the server's certificate chain and hostname
// verified: there is no plaintext mode, for production, development or
// tests. A database whose certificate does not chain to a WebPKI root is
// trusted through `DATABASE_SSL_CERT`, which is how a local development
// database and the test database are reached (`scripts/dev-postgres-tls.sh`).

/// Create a connection pool of at most `max_size` connections from a
/// PostgreSQL connection string.
pub fn create_pool(
    database_url: &str,
    database_password: Option<&str>,
    database_ssl_cert: Option<&str>,
    max_size: NonZeroUsize,
) -> Result<Pool, String> {
    // `Verified` issues a cheap liveness check before handing a connection
    // out of the pool. It costs one round trip per checkout, and keeps a
    // socket the server has dropped (a managed database's resize, failover
    // or idle timeout) from being handed to a request. Nothing else relies
    // on it: readiness runs its own query (`handlers::ready`).
    build_pool(
        database_url,
        database_password,
        database_ssl_cert,
        max_size,
        RecyclingMethod::Verified,
    )
}

/// [`create_pool`] with the recycling policy named.
pub(crate) fn build_pool(
    database_url: &str,
    database_password: Option<&str>,
    database_ssl_cert: Option<&str>,
    max_size: NonZeroUsize,
    recycling_method: RecyclingMethod,
) -> Result<Pool, String> {
    let mut pg_config = parse_database_url(database_url)?;
    let tls = tls_connector(database_ssl_cert)?;

    if let Some(database_password) = database_password.filter(|value| !value.is_empty()) {
        pg_config.password(database_password);
    }

    limit_transport(&mut pg_config);
    let manager = Manager::from_config(pg_config, tls, ManagerConfig { recycling_method });
    Pool::builder(manager)
        .max_size(max_size.get())
        .runtime(deadpool_postgres::Runtime::Tokio1)
        .create_timeout(Some(CREATE_TIMEOUT))
        .recycle_timeout(Some(RECYCLE_TIMEOUT))
        .post_create(limit_statements())
        .build()
        .map_err(|e| format!("failed to build connection pool: {}", e))
}

// --- Time limits ---
//
// Every wait on the database is bounded, so that a request answers with an
// error rather than waiting out an outage. A spend that meets one takes the
// path of any other database error (`credentials::record_spends`).
//
// The statement limit is the server's own `statement_timeout`: the server
// cancels the statement and its transaction, so nothing it was doing lands.
// It never cancels a commit, since the server stops the clock before it
// commits. Nothing here gives up on a statement from this side while its
// connection is alive: a commit abandoned that way could still land, with
// its acknowledgement lost. A connection is given up only when its peer has
// stopped answering at the TCP level, which loses an acknowledgement no more
// than a partition already does.

/// How long a checkout may take in all ([`checkout`]): the wait for a free
/// connection, and the recycling checks and new connections that go into
/// handing one out.
pub const CHECKOUT_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a new connection may take: TCP, TLS, authentication and the
/// session's settings.
pub const CREATE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a TCP connection attempt may take, to each address.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a pooled connection may take to answer the check made before it
/// is handed out. One that takes longer is closed, and the checkout goes on
/// to another.
pub const RECYCLE_TIMEOUT: Duration = Duration::from_secs(2);

/// The server's limit on each statement, `statement_timeout`, set on every
/// connection. Every statement this gateway sends touches a handful of rows
/// by key, or one bounded batch of pruning.
pub const STATEMENT_TIMEOUT: Duration = Duration::from_secs(5);

/// TCP keepalive on every connection: the first probe after this long without
/// traffic, then one every [`KEEPALIVE_INTERVAL`], and the connection closed
/// after [`KEEPALIVE_RETRIES`] go unanswered. A server that is only slow still
/// answers probes, so this ends only a connection whose peer is gone.
pub const KEEPALIVE_IDLE: Duration = Duration::from_secs(5);
pub const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(2);
pub const KEEPALIVE_RETRIES: u32 = 3;

/// How long data sent on a connection may go unacknowledged before the
/// connection is closed (`TCP_USER_TIMEOUT`, Linux only). Keepalive covers a
/// connection waiting for an answer; this covers one still sending.
pub const TCP_USER_TIMEOUT: Duration = Duration::from_secs(10);

/// Bound every connection's TCP connect and give it keepalives and a user
/// timeout, whatever the connection string asks for.
fn limit_transport(pg_config: &mut tokio_postgres::Config) {
    pg_config
        .connect_timeout(CONNECT_TIMEOUT)
        .keepalives(true)
        .keepalives_idle(KEEPALIVE_IDLE)
        .keepalives_interval(KEEPALIVE_INTERVAL)
        .keepalives_retries(KEEPALIVE_RETRIES)
        .tcp_user_timeout(TCP_USER_TIMEOUT);
}

/// Set [`STATEMENT_TIMEOUT`] on each new connection, for its whole session.
/// A session setting, rather than a startup option, so that it holds through
/// any proxy in front of the server that passes a session through.
fn limit_statements() -> deadpool_postgres::Hook {
    deadpool_postgres::Hook::async_fn(|client, _| {
        Box::pin(async move {
            client
                .batch_execute(&format!(
                    "SET statement_timeout = {}",
                    STATEMENT_TIMEOUT.as_millis()
                ))
                .await
                .map_err(deadpool_postgres::HookError::Backend)
        })
    })
}

/// The newest schema migration this gateway's queries need
/// (`crates/eidola-schema/migrations`). Raise it with the first query that
/// needs a later one. The gateway is not ready on a database without it.
pub const SCHEMA_MIGRATION: i64 = 3;

/// Whether the database has had migration `number`, or a later one. One that
/// has no record of migrations, or whose record this role may not read, is
/// taken not to have.
pub async fn has_migration(
    client: &tokio_postgres::Client,
    number: i64,
) -> Result<bool, tokio_postgres::Error> {
    use tokio_postgres::error::SqlState;

    let newest = client
        .query_one("SELECT max(number) FROM schema_migration", &[])
        .await;
    match newest {
        Ok(row) => Ok(row.get::<_, Option<i64>>(0) >= Some(number)),
        Err(e)
            if matches!(
                e.code(),
                Some(&SqlState::UNDEFINED_TABLE | &SqlState::INSUFFICIENT_PRIVILEGE)
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// Check a connection out of `pool` within [`CHECKOUT_TIMEOUT`], recording
/// how long that took (`db.pool.checkout.duration`): the wait for a free
/// slot, plus a new connection's handshake or a pooled one's recycling check.
pub async fn checkout(pool: &Pool) -> Result<Object, ServerError> {
    let get = async {
        tokio::time::timeout(CHECKOUT_TIMEOUT, pool.get())
            .await
            .unwrap_or(Err(deadpool_postgres::PoolError::Timeout(
                deadpool_postgres::TimeoutType::Wait,
            )))
    };
    timed(get, crate::telemetry::metrics::db_pool_checkout)
        .await
        .map_err(|e| ServerError::Internal(format!("db pool error: {e}")))
}

/// Await a pool checkout, recording its duration through `record` exactly
/// once: as `ok` or `error` when it returns, or as `canceled` when it is
/// dropped first (a deadline, such as readiness's, gave up waiting), so the
/// waits that fail readiness are counted too.
async fn timed<T, E>(
    get: impl std::future::Future<Output = Result<T, E>>,
    record: fn(Duration, &'static str),
) -> Result<T, E> {
    struct Timer {
        started: Instant,
        record: fn(Duration, &'static str),
        outcome: &'static str,
    }
    impl Drop for Timer {
        fn drop(&mut self) {
            (self.record)(self.started.elapsed(), self.outcome);
        }
    }
    let mut timer = Timer {
        started: Instant::now(),
        record,
        outcome: "canceled",
    };
    let result = get.await;
    timer.outcome = if result.is_ok() { "ok" } else { "error" };
    result
}

/// Parse a connection string into a configuration that requires TLS.
///
/// The TLS is rustls with the certificate chain and the server's hostname
/// verified, so `require`, `verify-ca` and `verify-full` all mean libpq's
/// `verify-full` here; the latter two are rewritten to `require` because the
/// driver does not parse them. `prefer`, which is also the driver's default
/// when no `sslmode` is given, is read as `require`: it would fall back to
/// plaintext whenever the other end declines TLS, and on the network path
/// that end can be anyone, who can then ask for the password in cleartext.
/// `disable` is refused.
pub fn parse_database_url(database_url: &str) -> Result<tokio_postgres::Config, String> {
    let normalized_url = database_url
        .replace("sslmode=verify-full", "sslmode=require")
        .replace("sslmode=verify-ca", "sslmode=require");

    let mut pg_config: tokio_postgres::Config = normalized_url
        .parse()
        .map_err(|e| format!("invalid DATABASE_URL: {}", e))?;

    match pg_config.get_ssl_mode() {
        SslMode::Disable => {
            return Err("invalid DATABASE_URL: sslmode=disable is refused; every \
                 database connection is verified TLS (use sslmode=verify-full, and \
                 DATABASE_SSL_CERT for a database outside the WebPKI)"
                .to_string());
        }
        SslMode::Prefer => {
            pg_config.ssl_mode(SslMode::Require);
        }
        _ => {}
    }
    Ok(pg_config)
}

/// The TLS every database connection is made with: the compiled-in WebPKI
/// roots, plus the roots in `database_ssl_cert` (PEM) when given. The extra
/// roots are trusted alongside the WebPKI's, not instead of them.
pub fn tls_connector(database_ssl_cert: Option<&str>) -> Result<MakeRustlsConnect, String> {
    let mut root_store = rustls::RootCertStore::empty();
    root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

    if let Some(database_ssl_cert) = database_ssl_cert.filter(|value| !value.is_empty()) {
        let certificates = CertificateDer::pem_slice_iter(database_ssl_cert.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("invalid DATABASE_SSL_CERT PEM: {e:?}"))?;

        if certificates.is_empty() {
            return Err("DATABASE_SSL_CERT did not contain any PEM certificates".to_string());
        }

        let (added, ignored) = root_store.add_parsable_certificates(certificates);
        if added == 0 {
            return Err(
                "DATABASE_SSL_CERT did not contain any usable root certificates".to_string(),
            );
        }
        if ignored > 0 {
            tracing::warn!("Ignored {ignored} invalid certificate(s) in DATABASE_SSL_CERT");
        }
    }

    let config = rustls::ClientConfig::builder_with_provider(Arc::new(eidola_tls::provider()))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("database TLS configuration: {e}"))?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    Ok(MakeRustlsConnect::new(config))
}

/// The root a test database's certificate chains to, from `DATABASE_SSL_CERT`
/// as the gateway itself reads it (`scripts/dev-postgres-tls.sh` makes one).
#[cfg(test)]
pub(crate) fn test_ssl_cert() -> Option<String> {
    std::env::var("DATABASE_SSL_CERT").ok()
}

/// A TCP proxy in front of the test database that can hold every byte, both
/// ways and on new connections, until released: a database that has stopped
/// answering while its TCP still acknowledges (a hung server, or a partition
/// behind a proxy). Nothing on the TCP level notices such a database, so
/// only the time limits above can.
#[cfg(test)]
pub(crate) struct HoldingProxy {
    port: u16,
    upstream: tokio_postgres::Config,
    held: tokio::sync::watch::Sender<bool>,
}

#[cfg(test)]
impl HoldingProxy {
    /// A proxy to the database `database_url` names, passing traffic.
    pub(crate) async fn start(database_url: &str) -> Self {
        use tokio::net::{TcpListener, TcpStream};

        let upstream = parse_database_url(database_url).unwrap();
        let host = match &upstream.get_hosts()[0] {
            tokio_postgres::config::Host::Tcp(host) => host.clone(),
            #[cfg(unix)]
            tokio_postgres::config::Host::Unix(_) => panic!("the test database must be on TCP"),
        };
        let port = upstream.get_ports().first().copied().unwrap_or(5432);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (held, gate) = tokio::sync::watch::channel(false);
        let proxy = Self {
            port: listener.local_addr().unwrap().port(),
            upstream,
            held,
        };
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let (host, mut gate) = (host.clone(), gate.clone());
                tokio::spawn(async move {
                    if gate.wait_for(|held| !*held).await.is_err() {
                        return;
                    }
                    let Ok(outbound) = TcpStream::connect((host.as_str(), port)).await else {
                        return;
                    };
                    let (from_client, to_client) = inbound.into_split();
                    let (from_server, to_server) = outbound.into_split();
                    tokio::join!(
                        Self::pipe(from_client, to_server, gate.clone()),
                        Self::pipe(from_server, to_client, gate),
                    );
                });
            }
        });
        proxy
    }

    async fn pipe(
        mut from: tokio::net::tcp::OwnedReadHalf,
        mut to: tokio::net::tcp::OwnedWriteHalf,
        mut gate: tokio::sync::watch::Receiver<bool>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut buffer = vec![0; 16 * 1024];
        while let Ok(read @ 1..) = from.read(&mut buffer).await {
            if gate.wait_for(|held| !*held).await.is_err()
                || to.write_all(&buffer[..read]).await.is_err()
            {
                return;
            }
        }
    }

    /// A connection string for the database through this proxy: to the
    /// proxy's address, with the database's host name for TLS.
    pub(crate) fn url(&self) -> String {
        let host = match &self.upstream.get_hosts()[0] {
            tokio_postgres::config::Host::Tcp(host) => host.clone(),
            #[cfg(unix)]
            tokio_postgres::config::Host::Unix(_) => unreachable!(),
        };
        let mut url = format!(
            "host={host} hostaddr=127.0.0.1 port={} user={} dbname={} sslmode=require",
            self.port,
            self.upstream.get_user().unwrap(),
            self.upstream
                .get_dbname()
                .or(self.upstream.get_user())
                .unwrap(),
        );
        if let Some(password) = self.upstream.get_password() {
            url.push_str(&format!(
                " password='{}'",
                std::str::from_utf8(password).unwrap()
            ));
        }
        url
    }

    /// Hold every byte from now on, or pass them again.
    pub(crate) fn hold(&self, held: bool) {
        self.held.send_replace(held);
    }
}

/// Maximum tolerated clock skew between this server and the database.
/// Anything beyond this is treated as a misconfigured time source and
/// causes time-sensitive operations to fail closed.
pub const MAX_CLOCK_SKEW: std::time::Duration = std::time::Duration::from_secs(10);

/// Log-safe rendering of a `tokio_postgres` error: its `Display` (a fixed
/// string per error kind — "db error", "connection closed", …) plus the
/// SQLSTATE code when one exists. Never its `Debug`: that prints the
/// server-authored message and DETAIL, and Postgres quotes row values
/// there — a unique-violation DETAIL carries the conflicting key's
/// values verbatim. The SQLSTATE alone (23505 unique_violation, 23514
/// check_violation, …) names the failure class from a bounded vocabulary
/// without carrying any value.
fn db_error_summary(e: &tokio_postgres::Error) -> String {
    match e.code() {
        Some(code) => format!("{e} (sqlstate {})", code.code()),
        None => e.to_string(),
    }
}

/// Verify that this server's wall clock and the database's wall clock
/// agree to within `max_skew`. Returns the earlier of the two readings it
/// compared, an instant both clocks agree has passed. Errors if the query
/// fails or the drift exceeds `max_skew`.
///
/// The check brackets `SELECT clock_timestamp()` between two
/// `SystemTime::now()` reads on the server and compares the database
/// time against the *midpoint* of the bracket. This bounds the noise
/// contributed by network latency to RTT/2, which is several orders
/// of magnitude below any reasonable skew threshold even on
/// transcontinental links.
///
/// Use this as a precondition for any code path that writes
/// time-anchored state derived from the server's clock (e.g.,
/// issuer key rotation). Per-request code paths that only consume
/// already-stored validity windows do not need to call this.
pub async fn check_clock_skew(
    pool: &Pool,
    max_skew: std::time::Duration,
) -> Result<SystemTime, ServerError> {
    use crate::telemetry::metrics;

    let client = checkout(pool).await.inspect_err(|_| {
        metrics::DB_CLOCK_SKEW_CHECK_FAILURES
            .add(1, &[opentelemetry::KeyValue::new("reason", "pool")]);
    })?;

    let t1 = SystemTime::now();
    let row = client
        .query_one("SELECT clock_timestamp()", &[])
        .await
        .map_err(|e| {
            metrics::DB_CLOCK_SKEW_CHECK_FAILURES
                .add(1, &[opentelemetry::KeyValue::new("reason", "query")]);
            ServerError::Internal(format!("clock skew query failed: {}", db_error_summary(&e)))
        })?;
    let t2 = SystemTime::now();

    let db_time: SystemTime = row.get(0);
    let half_rtt = t2.duration_since(t1).unwrap_or_default() / 2;
    let server_mid = t1 + half_rtt;

    // Compute the signed drift (positive = db ahead) for the gauge,
    // and the unsigned magnitude for the threshold comparison.
    let (drift, signed_secs, direction) = match db_time.duration_since(server_mid) {
        Ok(d) => (d, d.as_secs_f64(), "ahead of"),
        Err(e) => {
            let d = e.duration();
            (d, -d.as_secs_f64(), "behind")
        }
    };

    metrics::DB_CLOCK_SKEW_SECONDS.record(signed_secs, &[]);

    if drift > max_skew {
        metrics::DB_CLOCK_SKEW_CHECK_FAILURES
            .add(1, &[opentelemetry::KeyValue::new("reason", "exceeded")]);
        return Err(ServerError::Internal(format!(
            "database clock is {direction} server by {drift:?}, \
             which exceeds the {max_skew:?} maximum tolerated skew. \
             Check NTP/chrony on this host."
        )));
    }

    tracing::debug!("db clock check: {direction} server by {drift:?}");
    Ok(db_time.min(server_mid))
}

/// Spawn a background task that issues `SELECT 1` against the pool on a
/// fixed interval. This serves two purposes when running against a
/// serverless Postgres like Neon: it keeps the upstream compute from
/// autosuspending during quiet periods, and it ensures `deadpool` always
/// has at least one warm, recently-validated connection so the first
/// real request after an idle stretch does not pay a cold-start penalty.
pub fn spawn_keepalive(pool: Pool, interval: std::time::Duration) {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Skip the immediate first tick — startup already touches the pool.
        ticker.tick().await;
        loop {
            ticker.tick().await;
            match checkout(&pool).await {
                Ok(client) => {
                    if let Err(e) = client.execute("SELECT 1", &[]).await {
                        tracing::warn!("db keepalive query failed: {e}");
                    }
                }
                Err(e) => tracing::warn!("db keepalive pool checkout failed: {e}"),
            }
        }
    });
}

/// One `engine_placement` row: where an operator says an engine deployment
/// of a model can be reached. Availability only, never trust (see
/// `engine_router::placement`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePlacementRow {
    pub model_id: String,
    /// The deployment's config hash (`engine-enclaves.json`'s
    /// `config_sha256`).
    pub deployment: String,
    pub base_url: String,
    pub enabled: bool,
}

/// Most `engine_placement` rows one read takes. The database is outside the
/// enclave, and every admissible row becomes an upstream with a client and a
/// probe of its own, so the table cannot make the gateway build without
/// bound; far above any real fleet.
pub const MAX_ENGINE_PLACEMENT_ROWS: i64 = 256;

/// The `engine_placement` rows, at most [`MAX_ENGINE_PLACEMENT_ROWS`] of
/// them. Only the named columns are read, so a column a later gateway adds
/// does not disturb this one: the table is shared by every gateway version
/// running against the database, and grows additively.
pub async fn get_engine_placement(pool: &Pool) -> Result<Vec<EnginePlacementRow>, ServerError> {
    let client = checkout(pool).await?;

    let rows = client
        .query(
            "SELECT model_id, deployment, base_url, enabled \
             FROM engine_placement ORDER BY model_id, base_url LIMIT $1",
            &[&MAX_ENGINE_PLACEMENT_ROWS],
        )
        .await
        .map_err(|e| {
            ServerError::Internal(format!(
                "query engine_placement failed: {}",
                db_error_summary(&e)
            ))
        })?;

    if rows.len() as i64 == MAX_ENGINE_PLACEMENT_ROWS {
        tracing::warn!(
            "engine_placement holds at least {MAX_ENGINE_PLACEMENT_ROWS} rows; the rest are not read"
        );
    }
    Ok(rows
        .iter()
        .map(|r| EnginePlacementRow {
            model_id: r.get("model_id"),
            deployment: r.get("deployment"),
            base_url: r.get("base_url"),
            enabled: r.get("enabled"),
        })
        .collect())
}

// --- Issuer Key queries ---

/// A row from the `issuer_key` table.
pub struct IssuerKeyRow {
    pub id: String,
    pub private_key_enc: Vec<u8>,
    pub public_key: Vec<u8>,
    pub domain_separator: String,
    pub issue_from: SystemTime,
    pub issue_until: SystemTime,
    pub accept_until: SystemTime,
}

/// Insert a new issuer key within a serializable transaction to prevent races.
///
/// The `check` callback receives, inside the transaction, every key whose
/// `issue_from` is one of `issue_froms` (the epochs the caller needs), and
/// returns `Ok(Some(key))` to insert or `Ok(None)` to skip. This ensures the
/// "is a new key needed?" check and the insert are atomic.
pub async fn insert_issuer_key_checked<F>(
    pool: &Pool,
    issue_froms: &[SystemTime],
    check: F,
) -> Result<Option<IssuerKeyRow>, ServerError>
where
    F: FnOnce(&[IssuerKeyRow]) -> Result<Option<IssuerKeyRow>, ServerError>,
{
    let mut client = checkout(pool).await?;

    let tx = client
        .build_transaction()
        .isolation_level(tokio_postgres::IsolationLevel::Serializable)
        .start()
        .await
        .map_err(|e| {
            ServerError::Internal(format!(
                "begin transaction failed: {}",
                db_error_summary(&e)
            ))
        })?;

    // Read the keys for the wanted epochs inside the transaction.
    let rows = tx
        .query(
            "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key WHERE issue_from = ANY($1)",
            &[&issue_froms],
        )
        .await
        .map_err(|e| {
            ServerError::Internal(format!(
                "query issuer_keys by epoch failed: {}",
                db_error_summary(&e)
            ))
        })?;

    let present: Vec<IssuerKeyRow> = rows.iter().map(map_issuer_key_row).collect();

    let key = match check(&present)? {
        Some(k) => k,
        None => {
            tx.rollback().await.map_err(|e| {
                ServerError::Internal(format!("rollback failed: {}", db_error_summary(&e)))
            })?;
            return Ok(None);
        }
    };

    tx.execute(
        "INSERT INTO issuer_key \
            (id, private_key_enc, public_key, domain_separator, \
             issue_from, issue_until, accept_until) \
         VALUES ($1, $2, $3, $4, $5, $6, $7)",
        &[
            &key.id.as_str(),
            &key.private_key_enc.as_slice(),
            &key.public_key.as_slice(),
            &key.domain_separator.as_str(),
            &key.issue_from,
            &key.issue_until,
            &key.accept_until,
        ],
    )
    .await
    .map_err(|e| {
        ServerError::Internal(format!(
            "insert issuer_key failed: {}",
            db_error_summary(&e)
        ))
    })?;

    tx.commit()
        .await
        .map_err(|e| ServerError::Internal(format!("commit failed: {}", db_error_summary(&e))))?;

    Ok(Some(key))
}

/// Retrieve all issuer keys that are still accepted (accept_until > now()),
/// plus any future keys (issue_from > now()). Ordered by issue_from ASC.
pub async fn get_valid_issuer_keys(pool: &Pool) -> Result<Vec<IssuerKeyRow>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_valid_issuer_keys",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            let rows = client
                .query(
                    "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key WHERE accept_until > now() \
             ORDER BY issue_from ASC",
                    &[],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "query valid issuer_keys failed: {}",
                        db_error_summary(&e)
                    ))
                })?;

            Ok(rows.iter().map(map_issuer_key_row).collect())
        },
    )
    .await
}

fn map_issuer_key_row(r: &tokio_postgres::Row) -> IssuerKeyRow {
    IssuerKeyRow {
        id: r.get("id"),
        private_key_enc: r.get("private_key_enc"),
        public_key: r.get("public_key"),
        domain_separator: r.get("domain_separator"),
        issue_from: r.get("issue_from"),
        issue_until: r.get("issue_until"),
        accept_until: r.get("accept_until"),
    }
}

/// Retrieve an issuer key by its hex-encoded hash, if it is still retained:
/// `accept_until + retain_past_accept > now()`. The caller decides on its
/// own clock whether the key is usable for what it wants
/// (`credentials::key_usable`).
pub async fn get_issuer_key_by_hash(
    pool: &Pool,
    key_hash: &[u8],
    retain_past_accept: std::time::Duration,
) -> Result<Option<IssuerKeyRow>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_issuer_key",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let id = hex::encode(key_hash);
            let retain_secs = retain_past_accept.as_secs_f64();
            let client = checkout(pool).await?;

            let row = client
                .query_opt(
                    "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key \
             WHERE id = $1 AND accept_until + make_interval(secs => $2) > now()",
                    &[&id, &retain_secs],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "query issuer_key by hash failed: {}",
                        db_error_summary(&e)
                    ))
                })?;

            Ok(row.as_ref().map(map_issuer_key_row))
        },
    )
    .await
}

/// One batch of nullifier pruning, in one statement, sent with its parameter
/// types so that a batch is one exchange with no separate prepare.
///
/// Parameters: `$1` the cutoff (a key is retired when its `accept_until` is
/// before it), `$2` the first heap block, `$3` how many blocks. The batch
/// takes a transaction-scoped advisory lock, keyed to the table, without
/// waiting: while another session holds it, `held` is false and nothing is
/// deleted, so one gateway prunes at a time and nothing about a gateway is
/// stored, and the batch skips its other reads too. A pass starting at block
/// 0 with no retired key's nullifier left ends there: one primary-key probe
/// per retired key, ordered by the key's columns so that the planner probes
/// the index rather than scanning the heap for a row. Otherwise the batch
/// deletes retired keys' rows in its block range: rows of consecutive keys
/// interleave in the heap, and walking it in physical order touches each page
/// once per pass and bounds what one batch dirties.
/// `more` says whether blocks remain past the range.
pub(crate) const PRUNE_NULLIFIER_BATCH: &str = "\
WITH lock AS (
    SELECT pg_try_advisory_xact_lock(
        hashtext('eidola-nullifier-prune'), 'nullifier'::regclass::oid::INTEGER
    ) AS held
), retired AS (
    SELECT coalesce(array_agg(id), '{}') AS ids FROM issuer_key
    WHERE accept_until < $1
), pending AS (
    SELECT CASE WHEN NOT (SELECT held FROM lock) THEN FALSE
                WHEN $2::BIGINT > 0 THEN TRUE ELSE EXISTS (
        SELECT 1 FROM issuer_key k CROSS JOIN LATERAL (
            SELECT 1 FROM nullifier n WHERE n.issuer_key_id = k.id ORDER BY n.value LIMIT 1
        ) probe
        WHERE k.accept_until < $1
    ) END AS has_work
), deleted AS (
    DELETE FROM nullifier
    WHERE (SELECT held FROM lock) AND (SELECT has_work FROM pending)
      AND ctid >= format('(%s,0)', $2::BIGINT)::tid
      AND ctid < format('(%s,0)', $2::BIGINT + $3::BIGINT)::tid
      AND issuer_key_id = ANY ((SELECT ids FROM retired)::TEXT[])
    RETURNING 1
)
SELECT (SELECT held FROM lock) AS held,
       (SELECT count(*) FROM deleted) AS pruned,
       (SELECT has_work FROM pending)
           AND $2::BIGINT + $3::BIGINT
               < pg_relation_size('nullifier') / current_setting('block_size')::BIGINT AS more";

/// One batch of pruning, as [`prune_nullifier_batch`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneBatch {
    /// Another session holds the pruning lock; this one did nothing.
    Busy,
    /// `pruned` nullifiers were deleted. The pass continues from `next_block`,
    /// or is complete when it is `None`.
    Pruned {
        pruned: i64,
        next_block: Option<u32>,
    },
}

/// Delete the nullifiers, in heap blocks `[from_block, from_block + blocks)`,
/// of every key whose `accept_until` is before `retired_before`: one bounded
/// batch of a pass that starts at block 0.
///
/// `credentials::prune_retired_nullifiers` sets the cutoff once per pass, from
/// a clock-checked reading, `RETENTION_PAST_ACCEPT` before it, the same
/// margin that bounds every use of a key, so a nullifier outlives anything
/// that could accept a spend of it. Needs only `SELECT` on `issuer_key` and
/// `SELECT`, `DELETE` on `nullifier`.
pub async fn prune_nullifier_batch(
    pool: &Pool,
    retired_before: SystemTime,
    from_block: u32,
    blocks: std::num::NonZeroU32,
) -> Result<PruneBatch, ServerError> {
    in_span(
        tracing::info_span!(
            "db.prune_nullifier_batch",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let (from, count) = (i64::from(from_block), i64::from(blocks.get()));
            let client = checkout(pool).await?;
            let row = client
                .query_typed_one(
                    PRUNE_NULLIFIER_BATCH,
                    &[
                        (&retired_before, Type::TIMESTAMPTZ),
                        (&from, Type::INT8),
                        (&count, Type::INT8),
                    ],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "nullifier pruning failed: {}",
                        db_error_summary(&e)
                    ))
                })?;
            if !row.get::<_, bool>("held") {
                return Ok(PruneBatch::Busy);
            }
            let next_block = if row.get::<_, bool>("more") {
                u32::try_from(from + count).ok()
            } else {
                None
            };
            Ok(PruneBatch::Pruned {
                pruned: row.get("pruned"),
                next_block,
            })
        },
    )
    .await
}

/// One nullifier row to record: the issuer key id, the nullifier value, and
/// the sealed refund stored beside it.
pub struct NullifierRecord<'a> {
    pub issuer_key_id: &'a str,
    pub value: &'a [u8],
    pub refund_token: &'a SealedRefundToken,
}

/// Atomically record a nullifier with its sealed refund token, in one
/// statement, so no recorded nullifier is ever without a refund. Returns
/// `true` if successfully recorded, `false` if the nullifier was already
/// present (double-spend attempt), in which case nothing is written.
pub async fn record_nullifier(
    pool: &Pool,
    issuer_key_id: &str,
    value: &[u8],
    refund_token: &SealedRefundToken,
) -> Result<bool, ServerError> {
    record_nullifiers(
        pool,
        &[NullifierRecord {
            issuer_key_id,
            value,
            refund_token,
        }],
    )
    .await
}

/// Record every one of a request's nullifiers, each with its sealed refund
/// token, **all or none**: `true` if every row was inserted, `false` if any
/// was already present (a replay, a recovery that raced the request, or the
/// same nullifier twice in `rows`), in which case nothing is written.
///
/// One transaction, one multi-row `INSERT … ON CONFLICT DO NOTHING` whose
/// count is compared with the number of rows: anything short of all of them
/// rolls the transaction back. A concurrent transaction inserting a shared
/// nullifier waits on the first's uncommitted row and then sees it (or, if
/// the first rolled back, inserts it), so two requests sharing an input can
/// never both record it. Rows are inserted sorted by (issuer key id, value),
/// so two requests sharing nullifiers in opposite orders lock them in the
/// same order and cannot deadlock.
///
/// What the database sees is what one request is: its rows commit together.
/// That discloses the request's input count and key set to whoever watches
/// the database, never an amount (`docs/anonymous-credits.md` → What Postgres may hold).
pub async fn record_nullifiers(
    pool: &Pool,
    rows: &[NullifierRecord<'_>],
) -> Result<bool, ServerError> {
    in_span(
        tracing::info_span!(
            "db.record_nullifiers",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let mut sorted: Vec<&NullifierRecord<'_>> = rows.iter().collect();
            sorted.sort_by(|a, b| (a.issuer_key_id, a.value).cmp(&(b.issuer_key_id, b.value)));
            let key_ids: Vec<&str> = sorted.iter().map(|r| r.issuer_key_id).collect();
            let values: Vec<&[u8]> = sorted.iter().map(|r| r.value).collect();
            let tokens: Vec<&[u8]> = sorted.iter().map(|r| r.refund_token.as_bytes()).collect();

            let mut client = checkout(pool).await?;
            let tx = client.transaction().await.map_err(|e| {
                ServerError::Internal(format!(
                    "begin transaction failed: {}",
                    db_error_summary(&e)
                ))
            })?;
            let inserted = tx
                .execute(
                    "INSERT INTO nullifier (issuer_key_id, value, refund_token) \
             SELECT * FROM unnest($1::text[], $2::bytea[], $3::bytea[]) \
             ON CONFLICT DO NOTHING",
                    &[&key_ids, &values, &tokens],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "record_nullifiers failed: {}",
                        db_error_summary(&e)
                    ))
                })?;
            if inserted != rows.len() as u64 {
                tx.rollback().await.map_err(|e| {
                    ServerError::Internal(format!("rollback failed: {}", db_error_summary(&e)))
                })?;
                return Ok(false);
            }
            tx.commit().await.map_err(|e| {
                ServerError::Internal(format!("commit failed: {}", db_error_summary(&e)))
            })?;
            Ok(true)
        },
    )
    .await
}

/// Store a sealed refund token on an existing nullifier row. Only a
/// [`SealedRefundToken`] is accepted: the CBOR token carries the refund
/// amount and is never written to Postgres in the clear.
pub async fn store_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
    refund_token: &SealedRefundToken,
) -> Result<(), ServerError> {
    in_span(
        tracing::info_span!(
            "db.store_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            client
                .execute(
                    "UPDATE nullifier SET refund_token = $3 \
             WHERE issuer_key_id = $1 AND value = $2",
                    &[&issuer_key_id, &nullifier_value, &refund_token.as_bytes()],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "store_refund_token failed: {}",
                        db_error_summary(&e)
                    ))
                })?;

            Ok(())
        },
    )
    .await
}

/// Replace the sealed refund token on a nullifier row with `new`, **only if**
/// it is still exactly `expected`: `true` if it was replaced. A
/// compare-and-swap, so of two writers racing over one row (settlement
/// storing the final refund over the provisional one, and recovery declaring
/// the provisional one final) exactly one wins, and the other sees it lost:
/// under Postgres's row lock the loser re-checks its condition against the
/// winner's row and matches nothing.
pub async fn replace_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
    expected: &SealedRefundToken,
    new: &SealedRefundToken,
) -> Result<bool, ServerError> {
    in_span(
        tracing::info_span!(
            "db.replace_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;
            let replaced = client
                .execute(
                    "UPDATE nullifier SET refund_token = $4 \
             WHERE issuer_key_id = $1 AND value = $2 AND refund_token = $3",
                    &[
                        &issuer_key_id,
                        &nullifier_value,
                        &expected.as_bytes(),
                        &new.as_bytes(),
                    ],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "replace_refund_token failed: {}",
                        db_error_summary(&e)
                    ))
                })?;
            Ok(replaced > 0)
        },
    )
    .await
}

/// Retrieve the sealed refund token stored for a nullifier. Returns `None` if
/// the nullifier does not exist or no refund token has been stored yet; the
/// caller opens what comes back ([`crate::credentials::open_refund_token`]).
pub async fn get_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
) -> Result<Option<SealedRefundToken>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            let row = client
                .query_opt(
                    "SELECT refund_token FROM nullifier \
             WHERE issuer_key_id = $1 AND value = $2",
                    &[&issuer_key_id, &nullifier_value],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "get_refund_token failed: {}",
                        db_error_summary(&e)
                    ))
                })?;

            Ok(row
                .and_then(|r| r.get::<_, Option<Vec<u8>>>("refund_token"))
                .map(SealedRefundToken::from_stored))
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static RECORDED: std::cell::RefCell<Vec<&'static str>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    fn record(_: Duration, outcome: &'static str) {
        RECORDED.with(|recorded| recorded.borrow_mut().push(outcome));
    }

    #[tokio::test]
    async fn every_checkout_is_recorded_once_even_when_abandoned() {
        let ready = timed(async { Ok::<_, ()>(()) }, record).await;
        assert!(ready.is_ok());
        let failed = timed(async { Err::<(), _>(()) }, record).await;
        assert!(failed.is_err());
        let abandoned = tokio::time::timeout(
            Duration::from_millis(10),
            timed(std::future::pending::<Result<(), ()>>(), record),
        )
        .await;
        assert!(abandoned.is_err());
        assert_eq!(
            RECORDED.with(|recorded| recorded.take()),
            ["ok", "error", "canceled"]
        );
    }

    fn ssl_mode(url: &str) -> SslMode {
        parse_database_url(url).unwrap().get_ssl_mode()
    }

    #[test]
    fn every_mode_but_disable_requires_tls() {
        for url in [
            "postgres://u@db.example.com/d",
            "postgres://u@db.example.com/d?sslmode=prefer",
            "postgres://u@db.example.com/d?sslmode=require",
            "postgres://u@db.example.com/d?sslmode=verify-ca",
            "postgres://u@db.example.com/d?sslmode=verify-full",
            "host=db.example.com user=u dbname=d",
            "host=db.example.com user=u dbname=d sslmode=verify-full",
        ] {
            assert_eq!(ssl_mode(url), SslMode::Require, "{url}");
        }
    }

    /// **Every wait on the database is bounded**, against Postgres: a
    /// statement the server takes too long over is cancelled by the server
    /// at [`STATEMENT_TIMEOUT`], and a checkout from a database that has
    /// stopped answering fails at [`CHECKOUT_TIMEOUT`], however many pooled
    /// connections it tries before a new one. Once it answers again, so does
    /// the pool.
    #[tokio::test]
    #[ignore = "requires DATABASE_URL"]
    async fn every_database_wait_is_bounded() {
        const POOLED: usize = 6;
        let proxy = HoldingProxy::start(&std::env::var("DATABASE_URL").unwrap()).await;
        let pool = create_pool(
            &proxy.url(),
            None,
            test_ssl_cert().as_deref(),
            NonZeroUsize::new(POOLED).unwrap(),
        )
        .unwrap();
        let margin = Duration::from_secs(3);
        // Every pooled connection's check together takes longer than a
        // checkout may.
        assert!(RECYCLE_TIMEOUT * POOLED as u32 > CHECKOUT_TIMEOUT + margin);
        let mut pooled = Vec::new();
        for _ in 0..POOLED {
            pooled.push(checkout(&pool).await.unwrap());
        }
        drop(pooled);
        assert_eq!(pool.status().available, POOLED);

        let client = checkout(&pool).await.unwrap();
        let sleep = format!("SELECT pg_sleep({})", 3 * STATEMENT_TIMEOUT.as_secs());
        let error = tokio::time::timeout(STATEMENT_TIMEOUT + margin, client.simple_query(&sleep))
            .await
            .expect("a statement ran past the statement limit")
            .unwrap_err();
        assert_eq!(
            error.code(),
            Some(&tokio_postgres::error::SqlState::QUERY_CANCELED)
        );
        drop(client);

        proxy.hold(true);
        let started = Instant::now();
        let checkout_result = tokio::time::timeout(CHECKOUT_TIMEOUT + margin, checkout(&pool))
            .await
            .expect("a checkout waited past the checkout limit");
        assert!(checkout_result.is_err());
        assert!(started.elapsed() >= CHECKOUT_TIMEOUT);

        proxy.hold(false);
        checkout(&pool)
            .await
            .unwrap()
            .simple_query("SELECT 1")
            .await
            .unwrap();
    }

    /// A connection string cannot loosen the transport's limits.
    #[test]
    fn the_transport_limits_hold_whatever_the_connection_string_says() {
        let mut config = parse_database_url(
            "postgres://u@db.example.com/d?connect_timeout=0&keepalives=0\
             &keepalives_idle=7200&tcp_user_timeout=0",
        )
        .unwrap();
        limit_transport(&mut config);
        assert_eq!(config.get_connect_timeout(), Some(&CONNECT_TIMEOUT));
        assert!(config.get_keepalives());
        assert_eq!(config.get_keepalives_idle(), KEEPALIVE_IDLE);
        assert_eq!(config.get_keepalives_interval(), Some(KEEPALIVE_INTERVAL));
        assert_eq!(config.get_keepalives_retries(), Some(KEEPALIVE_RETRIES));
        assert_eq!(config.get_tcp_user_timeout(), Some(&TCP_USER_TIMEOUT));
    }

    #[test]
    fn plaintext_is_refused() {
        for url in [
            "postgres://u@localhost/d?sslmode=disable",
            "host=localhost user=u dbname=d sslmode=disable",
        ] {
            let error = parse_database_url(url).unwrap_err();
            assert!(
                error.contains("sslmode=disable is refused"),
                "{url}: {error}"
            );
            assert!(
                create_pool(
                    url,
                    None,
                    None,
                    eidola_common::env::DEFAULT_DATABASE_POOL_SIZE
                )
                .is_err(),
                "{url}"
            );
        }
    }

    #[test]
    fn options_the_driver_does_not_know_are_refused() {
        // libpq's spelling of "trust the system store" is not an option the
        // driver parses; the compiled-in WebPKI roots are its equivalent.
        assert!(
            parse_database_url(
                "postgres://u@db.example.com/d?sslmode=verify-full&sslrootcert=system"
            )
            .is_err()
        );
        assert!(parse_database_url("postgres://u@db.example.com/d?sslmode=allow").is_err());
    }
}
