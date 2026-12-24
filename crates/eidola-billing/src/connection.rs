//! Database connections use the caller's PostgreSQL identity and verified TLS.
//!
//! Every connection is TLS, with the server's certificate chain and hostname
//! verified: there is no plaintext mode, for production, development or
//! tests. A database whose certificate does not chain to a WebPKI root is
//! trusted through `DATABASE_SSL_CERT`, which is how a local development
//! database and the test database are reached (`scripts/dev-postgres-tls.sh`).

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deadpool_postgres::{
    Hook, HookError, Manager, ManagerConfig, Object, Pool, PoolBuilder, PoolError, RecyclingMethod,
    Runtime, TimeoutType,
};
use rustls_pki_types::CertificateDer;
use rustls_pki_types::pem::PemObject;
use tokio_postgres::config::SslMode;
use tokio_postgres_rustls::MakeRustlsConnect;

/// Create a connection pool of at most `max_size` connections from a
/// PostgreSQL connection string. The store detaches up to eight more from it
/// to hold session locks (`Store::claim_event` and reconciliation), outside
/// that bound.
pub fn create_pool(
    database_url: &str,
    database_password: Option<&str>,
    database_ssl_cert: Option<&str>,
    max_size: NonZeroUsize,
) -> Result<Pool, String> {
    let mut pg_config = parse_database_url(database_url)?;
    let tls = tls_connector(database_ssl_cert)?;

    if let Some(database_password) = database_password.filter(|value| !value.is_empty()) {
        pg_config.password(database_password);
    }

    pool_builder(pg_config, tls)
        .max_size(max_size.get())
        .build()
        .map_err(|e| format!("failed to build connection pool: {}", e))
}

/// A pool over `pg_config` with every time limit below applied; what
/// [`create_pool`] builds, open to further hooks.
pub fn pool_builder(mut pg_config: tokio_postgres::Config, tls: MakeRustlsConnect) -> PoolBuilder {
    limit_transport(&mut pg_config);
    // `Verified` issues a cheap liveness check before handing a connection
    // out of the pool. It costs one round trip per checkout, and keeps a
    // socket the server has dropped (a managed database's resize, failover
    // or idle timeout) from being handed to a request.
    let manager_config = ManagerConfig {
        recycling_method: RecyclingMethod::Verified,
    };
    let manager = Manager::from_config(pg_config, tls, manager_config);

    Pool::builder(manager)
        .runtime(Runtime::Tokio1)
        .create_timeout(Some(CREATE_TIMEOUT))
        .recycle_timeout(Some(RECYCLE_TIMEOUT))
        .post_create(limit_statements())
}

// --- Time limits ---
//
// Every wait on the database is bounded, so that a request answers with an
// error rather than waiting out an outage.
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
/// connection. A statement that may rightly take longer, such as pruning,
/// sets its own limit for its transaction (`SET LOCAL`).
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
fn limit_statements() -> Hook {
    Hook::async_fn(|client, _| {
        Box::pin(async move {
            client
                .batch_execute(&format!(
                    "SET statement_timeout = {}",
                    STATEMENT_TIMEOUT.as_millis()
                ))
                .await
                .map_err(HookError::Backend)
        })
    })
}

/// Check a connection out of `pool` within [`CHECKOUT_TIMEOUT`], recording
/// how long that took (`db.pool.checkout.duration`): the wait for a free
/// slot, plus a new connection's handshake or a pooled one's recycling check.
pub async fn checkout(pool: &Pool) -> Result<Object, PoolError> {
    let get = async {
        tokio::time::timeout(CHECKOUT_TIMEOUT, pool.get())
            .await
            .unwrap_or(Err(PoolError::Timeout(TimeoutType::Wait)))
    };
    timed(get, crate::metrics::db_pool_checkout).await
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

    /// A TCP proxy in front of the test database that can hold every byte, both
    /// ways and on new connections, until released: a database that has stopped
    /// answering while its TCP still acknowledges (a hung server, or a partition
    /// behind a proxy). Nothing on the TCP level notices such a database, so
    /// only the time limits above can.
    struct HoldingProxy {
        port: u16,
        upstream: tokio_postgres::Config,
        held: tokio::sync::watch::Sender<bool>,
    }

    impl HoldingProxy {
        /// A proxy to the database `database_url` names, passing traffic.
        async fn start(database_url: &str) -> Self {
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
        fn url(&self) -> String {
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
        fn hold(&self, held: bool) {
            self.held.send_replace(held);
        }
    }

    /// **Every wait on the database is bounded**, against Postgres: a
    /// statement the server takes too long over is cancelled by the server
    /// at [`STATEMENT_TIMEOUT`], and a checkout from a database that has
    /// stopped answering fails at [`CHECKOUT_TIMEOUT`], however many pooled
    /// connections it tries before a new one. Once it answers again, so does
    /// the pool.
    #[tokio::test]
    #[ignore = "requires BILLING_TEST_DATABASE_URL"]
    async fn every_database_wait_is_bounded() {
        const POOLED: usize = 6;
        let proxy = HoldingProxy::start(&std::env::var("BILLING_TEST_DATABASE_URL").unwrap()).await;
        let pool = create_pool(
            &proxy.url(),
            None,
            std::env::var("DATABASE_SSL_CERT").ok().as_deref(),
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
                create_pool(url, None, None, NonZeroUsize::MIN).is_err(),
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
