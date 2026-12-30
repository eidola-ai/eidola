//! For tests against a real, disposable PostgreSQL database.

use crate::parse_database_url;

/// The root a test database's certificate chains to, from `DATABASE_SSL_CERT`
/// as the services read it (`scripts/dev-postgres-tls.sh` makes one).
pub fn ssl_cert() -> Option<String> {
    std::env::var("DATABASE_SSL_CERT").ok()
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
