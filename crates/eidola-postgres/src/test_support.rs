//! For tests against a real, disposable PostgreSQL database.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

use deadpool_postgres::{Pool, PoolBuilder};
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::{parse_database_url, pool_builder, tls_connector};

/// The root a test database's certificate chains to, from `DATABASE_SSL_CERT`
/// as the services read it (`scripts/dev-postgres-tls.sh` makes one).
pub fn ssl_cert() -> Option<String> {
    std::env::var("DATABASE_SSL_CERT").ok()
}

/// A schema of its own in the database `BILLING_TEST_DATABASE_URL` names,
/// with `sql` applied. Dropping this drops the schema, whether or not the
/// test passed.
pub struct TestDatabase {
    /// A pool made as the services make theirs. Its connections see `schema`
    /// and no other, so a missing table is not found in `public` instead.
    pub pool: Pool,
    /// A connection outside the pool, with the same search path.
    pub admin: tokio_postgres::Client,
    /// The schema's name, which every connection here also carries as its
    /// application name.
    pub schema: String,
    config: tokio_postgres::Config,
    tls: MakeRustlsConnect,
}

impl TestDatabase {
    pub async fn new(sql: &str) -> Self {
        Self::with_pool(sql, |builder| builder).await
    }

    /// As [`TestDatabase::new`], with the pool's builder adjusted by `adjust`.
    pub async fn with_pool(sql: &str, adjust: impl FnOnce(PoolBuilder) -> PoolBuilder) -> Self {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        // The services' HTTP clients use the process's provider.
        let _ = eidola_tls::provider().install_default();
        let url = std::env::var("BILLING_TEST_DATABASE_URL")
            .expect("BILLING_TEST_DATABASE_URL must name a disposable PostgreSQL database");
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let schema = format!(
            "test_{}_{nanos}_{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        );
        let tls = tls_connector(ssl_cert().as_deref()).unwrap();
        let mut config = parse_database_url(&url).unwrap();
        config.application_name(&schema);
        config.options(format!("-c search_path={schema}"));

        let admin = connect(&config, &tls).await.unwrap();
        // Extensions are shared by schemas: made once, outside the schemas
        // the tests drop.
        admin
            .batch_execute(&format!(
                "SELECT pg_advisory_lock(812441); \
                 CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA public; \
                 SELECT pg_advisory_unlock(812441); \
                 CREATE SCHEMA {schema}"
            ))
            .await
            .unwrap();
        admin.batch_execute(sql).await.unwrap();
        let pool = adjust(pool_builder(config.clone(), tls.clone()).max_size(8))
            .build()
            .unwrap();
        Self {
            pool,
            admin,
            schema,
            config,
            tls,
        }
    }

    /// A pool whose connections act as `role`.
    pub fn pool_as(&self, role: &str) -> Pool {
        let mut config = self.config.clone();
        config.options(format!("-c search_path={} -c role={role}", self.schema));
        pool_builder(config, self.tls.clone())
            .max_size(2)
            .build()
            .unwrap()
    }
}

async fn connect(
    config: &tokio_postgres::Config,
    tls: &MakeRustlsConnect,
) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
    let (client, connection) = config.connect(tls.clone()).await?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    Ok(client)
}

impl Drop for TestDatabase {
    /// Drops the schema on a thread and runtime of its own, over a connection
    /// of its own: the test's runtime cannot be relied on here, since this
    /// may run while a failed test unwinds. The test's connections end first,
    /// so none holds a lock on what is dropped.
    fn drop(&mut self) {
        let (mut config, tls) = (self.config.clone(), self.tls.clone());
        config.application_name("cleanup");
        let schema = self.schema.clone();
        let dropped = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let admin = connect(&config, &tls).await?;
                admin
                    .execute(
                        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
                         WHERE application_name = $1",
                        &[&schema],
                    )
                    .await?;
                admin
                    .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
                    .await
            })
        })
        .join();
        if !std::thread::panicking() {
            dropped.unwrap().unwrap();
        }
    }
}

/// A TCP proxy in front of the test database that can hold every byte, both
/// ways and on new connections, until released: a database that has stopped
/// answering while its TCP still acknowledges (a hung server, or a partition
/// behind a proxy). Nothing on the TCP level notices such a database, so
/// only this crate's time limits can.
pub struct HoldingProxy {
    port: u16,
    upstream: tokio_postgres::Config,
    held: tokio::sync::watch::Sender<bool>,
}

impl HoldingProxy {
    /// A proxy to the database `database_url` names, passing traffic.
    pub async fn start(database_url: &str) -> Self {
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
    pub fn url(&self) -> String {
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
    pub fn hold(&self, held: bool) {
        self.held.send_replace(held);
    }
}
