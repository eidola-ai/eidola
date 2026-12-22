//! The disposable stack a run measures: a fresh database (in a Postgres
//! container of the harness's own, or created on a local server it is given),
//! a degradable proxy in front of it, the mock engine node, and the account
//! service and development gateway as child processes whose memory is
//! sampled.
//!
//! Nothing here touches a database it did not create: a given server must be
//! on loopback, and the harness works only inside the database it creates
//! there and drops at the end.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use tokio_postgres::Client;
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::dbproxy::DbProxy;
use crate::engine::{self, EngineConfig, MockEngine};

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// The development keys every local stack uses (`compose.yaml`); not secrets.
const ISSUANCE_KEY: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const MASTER_KEY: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const ENGINE_TOKEN: &str = "load-harness-engine-token";

/// How long a new container's server may take to answer.
const SERVER_START: Duration = Duration::from_secs(90);

/// Where the database server comes from.
#[derive(Clone)]
pub enum DatabaseSource {
    /// A Postgres container started (and removed) by the harness.
    Docker { image: String },
    /// A loopback server reached by `url`, trusting `ca_pem`; the harness
    /// creates a database of its own on it (the role needs `CREATEDB`).
    Existing { url: String, ca_pem: Option<String> },
}

/// A database the harness created, and the server it lives on.
pub struct Database {
    admin: tokio_postgres::Config,
    tls: MakeRustlsConnect,
    pub ca_pem: Option<String>,
    pub name: String,
    /// The server's address, which the proxy forwards to.
    pub upstream: SocketAddr,
    _container: Option<Container>,
    _tls_dir: Option<tempdir::Dir>,
}

/// A container the harness started, removed when this is dropped: on every
/// path, a failed start and a panic included.
struct Container(String);

impl Drop for Container {
    fn drop(&mut self) {
        let _ = std::process::Command::new("docker")
            .args(["rm", "--force", &self.0])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// A temporary directory removed on drop, without another dependency.
pub mod tempdir {
    use std::path::{Path, PathBuf};

    pub struct Dir(PathBuf);

    impl Dir {
        pub fn new(label: &str) -> std::io::Result<Self> {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "eidola-load-{label}-{}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path)?;
            Ok(Self(path))
        }

        pub fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn is_loopback(host: &tokio_postgres::config::Host) -> bool {
    match host {
        tokio_postgres::config::Host::Tcp(h) => {
            h == "localhost"
                || h.parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        }
        #[cfg(unix)]
        tokio_postgres::config::Host::Unix(_) => false,
    }
}

/// A URL for database `name` on the server `admin` names, connecting to
/// `via` (`hostaddr`) while verifying the server's certificate for its own
/// host name, which the proxy passes through.
fn proxied_url(admin: &tokio_postgres::Config, name: &str, via: SocketAddr) -> String {
    let user = percent_encoded(admin.get_user().unwrap_or("postgres"));
    let host = match admin.get_hosts().first() {
        Some(tokio_postgres::config::Host::Tcp(host)) if host.contains(':') => format!("[{host}]"),
        Some(tokio_postgres::config::Host::Tcp(host)) => host.clone(),
        _ => via.ip().to_string(),
    };
    format!(
        "postgres://{user}@{host}:{}/{name}?hostaddr={}&sslmode=verify-full",
        via.port(),
        via.ip()
    )
}

/// `text` as a URL's user name: every byte but the unreserved ones escaped.
fn percent_encoded(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                char::from(b).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The loopback address `config` names that the server answers on, asked
/// until `limit` passes (a new container's server may not listen yet): what
/// the proxy forwards to. A name such as `localhost` can have several, and
/// the server need not listen on all of them.
async fn loopback_upstream(
    config: &tokio_postgres::Config,
    limit: Duration,
) -> Result<SocketAddr, Error> {
    let deadline = tokio::time::Instant::now() + limit;
    let port = config.get_ports().first().copied().unwrap_or(5432);
    let Some(tokio_postgres::config::Host::Tcp(host)) = config.get_hosts().first() else {
        return Err("the database URL names no TCP host".into());
    };
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
        .await?
        .filter(|addr| addr.ip().is_loopback())
        .collect();
    loop {
        for addr in &addrs {
            let connect = tokio::net::TcpStream::connect(addr);
            if let Ok(Ok(_)) = tokio::time::timeout(Duration::from_secs(2), connect).await {
                return Ok(*addr);
            }
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(
                format!("nothing answers on {host}'s loopback addresses ({addrs:?})").into(),
            );
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

async fn docker(args: &[&str]) -> Result<String, Error> {
    let out = tokio::process::Command::new("docker")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .await?;
    if !out.status.success() {
        return Err(format!(
            "docker {}: {}",
            args.first().copied().unwrap_or_default(),
            String::from_utf8_lossy(&out.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

impl Database {
    pub async fn create(source: DatabaseSource) -> Result<Self, Error> {
        let (admin_url, ca_pem, container, tls_dir) = match source {
            DatabaseSource::Existing { url, ca_pem } => (url, ca_pem, None, None),
            DatabaseSource::Docker { image } => {
                let dir = tempdir::Dir::new("postgres-tls")?;
                let made = tokio::process::Command::new(
                    workspace_root().join("scripts/dev-postgres-tls.sh"),
                )
                .arg(dir.path())
                .stdout(Stdio::null())
                .status()
                .await?;
                if !made.success() {
                    return Err("scripts/dev-postgres-tls.sh failed".into());
                }
                let name = format!("eidola-load-{}", std::process::id());
                let container = Container(name.clone());
                let tls_mount = format!("{}:/tls:ro", dir.path().display());
                // The server refuses a key others can read; it is copied into
                // place for the server's own user before the server starts.
                docker(&[
                    "run",
                    "--detach",
                    "--rm",
                    "--name",
                    &name,
                    "--publish",
                    "127.0.0.1::5432",
                    "--volume",
                    &tls_mount,
                    "--env",
                    "POSTGRES_USER=eidola",
                    "--env",
                    "POSTGRES_DB=eidola",
                    "--env",
                    "POSTGRES_HOST_AUTH_METHOD=trust",
                    "--entrypoint",
                    "sh",
                    &image,
                    "-c",
                    "install -m 600 -o postgres -g postgres /tls/server.key /etc/server.key \
                     && exec docker-entrypoint.sh postgres -c ssl=on \
                     -c ssl_cert_file=/tls/server.pem -c ssl_key_file=/etc/server.key \
                     -c hba_file=/tls/pg_hba.conf -c max_connections=300",
                ])
                .await?;
                let published = docker(&["port", &name, "5432/tcp"]).await?;
                let published = published.lines().next().unwrap_or_default().to_string();
                let ca = std::fs::read_to_string(dir.path().join("ca.pem"))?;
                (
                    format!("postgres://eidola@{published}/eidola?sslmode=verify-full"),
                    Some(ca),
                    Some(container),
                    Some(dir),
                )
            }
        };
        let admin = eidola_billing::connection::parse_database_url(&admin_url)?;
        if admin.get_hosts().is_empty() || !admin.get_hosts().iter().all(is_loopback) {
            return Err("the load harness only creates databases on a loopback server".into());
        }
        let upstream = loopback_upstream(&admin, SERVER_START).await?;
        let tls = eidola_billing::connection::tls_connector(ca_pem.as_deref())?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let db = Self {
            admin,
            tls,
            ca_pem,
            name: format!("eidola_load_{}_{nanos}", std::process::id()),
            upstream,
            _container: container,
            _tls_dir: tls_dir,
        };
        // A new container's server answers TLS only once its first start,
        // init scripts and all, is over.
        let admin_client = db.connect_admin_waiting(SERVER_START).await?;
        admin_client
            .batch_execute(&format!("CREATE DATABASE {} TEMPLATE template0", db.name))
            .await?;
        let client = db.connect().await?;
        client.batch_execute(eidola_schema::SCHEMA).await?;
        Ok(db)
    }

    async fn connect_admin_waiting(&self, limit: Duration) -> Result<Client, Error> {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            match self.admin.connect(self.tls.clone()).await {
                Ok((client, connection)) => {
                    tokio::spawn(connection);
                    return Ok(client);
                }
                Err(e) if tokio::time::Instant::now() >= deadline => return Err(e.into()),
                Err(_) => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
    }

    /// A session in the harness's database.
    pub async fn connect(&self) -> Result<Client, Error> {
        let mut config = self.admin.clone();
        config.dbname(&self.name);
        let (client, connection) = config.connect(self.tls.clone()).await?;
        tokio::spawn(connection);
        Ok(client)
    }

    /// The URL the servers use: this database, through `via`.
    pub fn url_via(&self, via: SocketAddr) -> String {
        proxied_url(&self.admin, &self.name, via)
    }

    fn password(&self) -> Option<String> {
        self.admin
            .get_password()
            .map(|p| String::from_utf8_lossy(p).into_owned())
    }

    /// Route the development gateway's one model to `base_url`.
    pub async fn place_engine(&self, base_url: &str) -> Result<(), Error> {
        let client = self.connect().await?;
        client
            .execute(
                "INSERT INTO engine_placement(model_id, deployment, base_url, enabled) \
                 VALUES ($1, $2, $3, true)",
                &[&engine::served_weights(), &engine::DEPLOYMENT, &base_url],
            )
            .await?;
        Ok(())
    }

    /// Credit `account` as a manual adjustment under its lock, as
    /// `scripts/dev-credit.sh` does; issuance, spends and refunds stay real.
    pub async fn fund(
        &self,
        client: &mut Client,
        account: &str,
        credits: i64,
    ) -> Result<(), Error> {
        let tx = client.transaction().await?;
        // Fails on no row: a missing or closed account receives nothing.
        tx.query_one(
            "SELECT 1 FROM account WHERE id = $1::text::uuid AND billing_state = 'open' FOR UPDATE",
            &[&account],
        )
        .await?;
        tx.execute(
            "INSERT INTO credit_ledger(account_id, delta, reason, memo) \
             VALUES ($1::text::uuid, $2, 'manual_adjustment', 'Load harness seed credits')",
            &[&account, &credits],
        )
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Drop the database and any container. Best effort.
    pub async fn destroy(self) {
        if let Ok((admin, connection)) = self.admin.connect(self.tls.clone()).await {
            tokio::spawn(connection);
            let _ = admin
                .batch_execute(&format!(
                    "DROP DATABASE IF EXISTS {} WITH (FORCE)",
                    self.name
                ))
                .await;
        }
        // The container goes with `self`.
    }
}

/// A free loopback port. The listener is dropped before the child binds it.
fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port())
}

/// One server process, its log in the run's directory.
pub struct Server {
    child: tokio::process::Child,
    pub base_url: String,
    pub pid: u32,
    pub log: PathBuf,
}

impl Server {
    async fn spawn(
        binary: &Path,
        envs: &[(&str, String)],
        log: PathBuf,
        ready_path: &str,
        limit: Duration,
    ) -> Result<Self, Error> {
        let port = free_port()?;
        let base_url = format!("http://127.0.0.1:{port}");
        let file = std::fs::File::create(&log)?;
        let mut command = tokio::process::Command::new(binary);
        command
            .env_clear()
            .env("BIND_ADDR", format!("127.0.0.1:{port}"))
            .env("RUST_LOG", "warn")
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .stderr(file)
            .kill_on_drop(true);
        for (k, v) in envs {
            command.env(k, v);
        }
        let child = command
            .spawn()
            .map_err(|e| format!("{}: {e}", binary.display()))?;
        let pid = child.id().ok_or("the server exited at once")?;
        let mut server = Self {
            child,
            base_url,
            pid,
            log,
        };
        server.wait_ready(ready_path, limit).await?;
        Ok(server)
    }

    async fn wait_ready(&mut self, path: &str, limit: Duration) -> Result<(), Error> {
        let client = reqwest::Client::new();
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return Err(format!(
                    "{} exited ({status}) before it was ready; its log: {}",
                    self.base_url,
                    self.log.display()
                )
                .into());
            }
            if let Ok(r) = client.get(format!("{}{path}", self.base_url)).send().await
                && r.status().is_success()
            {
                return Ok(());
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(format!(
                    "{} was not ready within {limit:?}; its log: {}",
                    self.base_url,
                    self.log.display()
                )
                .into());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
    }
}

/// Peak and latest resident memory of a process, sampled.
#[derive(Clone, Default)]
pub struct MemorySampler {
    peak_kib: Arc<AtomicU64>,
    last_kib: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

impl MemorySampler {
    /// Sample `pid`'s resident set every `period` until stopped.
    pub fn start(pid: u32, period: Duration) -> Self {
        let sampler = Self::default();
        let s = sampler.clone();
        tokio::spawn(async move {
            while !s.stop.load(Ordering::Relaxed) {
                if let Some(kib) = rss_kib(pid).await {
                    s.last_kib.store(kib, Ordering::Relaxed);
                    s.peak_kib.fetch_max(kib, Ordering::Relaxed);
                }
                tokio::time::sleep(period).await;
            }
        });
        sampler
    }

    /// The peak since the last reset, and the latest sample, in KiB.
    pub fn read(&self) -> (u64, u64) {
        (
            self.peak_kib.load(Ordering::Relaxed),
            self.last_kib.load(Ordering::Relaxed),
        )
    }

    /// Start a new peak from the latest sample.
    pub fn reset_peak(&self) {
        self.peak_kib
            .store(self.last_kib.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A process's resident set in KiB, from `ps` (macOS and Linux alike).
async fn rss_kib(pid: u32) -> Option<u64> {
    let out = tokio::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .stdin(Stdio::null())
        .output()
        .await
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// How the stack is put together.
pub struct StackConfig {
    pub database: DatabaseSource,
    pub gateway_bin: PathBuf,
    pub accounts_bin: PathBuf,
    pub engine: EngineConfig,
    /// The gateway's and the account service's `DATABASE_POOL_SIZE`.
    pub pool_size: usize,
    /// The gateway's `PROOF_VERIFICATION_THREADS`.
    pub verification_threads: usize,
    /// The gateway's async worker threads (`TOKIO_WORKER_THREADS`), standing
    /// in for its enclave's vCPUs.
    pub gateway_workers: usize,
}

/// The running stack.
pub struct Stack {
    pub db: Database,
    pub proxy: DbProxy,
    pub engine: MockEngine,
    pub accounts: Server,
    pub gateway: Server,
    pub gateway_memory: MemorySampler,
    pub run_dir: tempdir::Dir,
}

impl Stack {
    pub async fn start(config: StackConfig) -> Result<Self, Error> {
        crate::install_crypto();
        let run_dir = tempdir::Dir::new("run")?;
        let db = Database::create(config.database.clone()).await?;
        match Self::start_on(&db, &config, &run_dir).await {
            Ok((proxy, engine, accounts, gateway)) => {
                let gateway_memory = MemorySampler::start(gateway.pid, Duration::from_millis(100));
                Ok(Self {
                    db,
                    proxy,
                    engine,
                    accounts,
                    gateway,
                    gateway_memory,
                    run_dir,
                })
            }
            // Whatever started is dropped (and so stopped) by now. The run
            // directory stays: the error may point at a server's log in it.
            Err(e) => {
                db.destroy().await;
                eprintln!("kept the run directory: {}", run_dir.path().display());
                std::mem::forget(run_dir);
                Err(e)
            }
        }
    }

    /// Everything but the database, which is dropped if this fails.
    async fn start_on(
        db: &Database,
        config: &StackConfig,
        run_dir: &tempdir::Dir,
    ) -> Result<(DbProxy, MockEngine, Server, Server), Error> {
        let proxy = DbProxy::start(db.upstream).await?;
        let engine = engine::start(
            ENGINE_TOKEN,
            config.engine,
            &run_dir.path().join("engine-certs"),
        )
        .await?;
        db.place_engine(&engine.base_url).await?;

        let mut common = vec![
            ("DATABASE_URL", db.url_via(proxy.addr)),
            ("DATABASE_POOL_SIZE", config.pool_size.to_string()),
        ];
        if let Some(ca) = &db.ca_pem {
            common.push(("DATABASE_SSL_CERT", ca.clone()));
        }
        if let Some(password) = db.password() {
            common.push(("DATABASE_PASSWORD", password));
        }

        let mut accounts_env = common.clone();
        accounts_env.push(("ISSUANCE_AUTHORIZATION_KEY", ISSUANCE_KEY.into()));
        // Required documents, so registration accepts them and issuance
        // checks the acceptance, as in production.
        for (var, text) in [
            ("TERMS_OF_SERVICE_SHA256", "load harness terms of service"),
            ("PRIVACY_POLICY_SHA256", "load harness privacy policy"),
        ] {
            accounts_env.push((
                var,
                hex::encode(<sha2::Sha256 as sha2::Digest>::digest(text)),
            ));
        }
        let accounts = Server::spawn(
            &config.accounts_bin,
            &accounts_env,
            run_dir.path().join("accounts.log"),
            "/health/ready",
            Duration::from_secs(60),
        )
        .await?;

        let mut gateway_env = common;
        gateway_env.extend([
            ("CREDENTIAL_MASTER_KEY", MASTER_KEY.to_string()),
            ("ACCOUNTS_BASE_URL", accounts.base_url.clone()),
            ("ISSUANCE_AUTHORIZATION_KEYS", ISSUANCE_KEY.to_string()),
            ("ENGINE_TOKEN", ENGINE_TOKEN.to_string()),
            ("ENGINE_PLACEMENT_REFRESH_SECS", "2".to_string()),
            ("DEV_ENGINE_CERT_DIR", engine.cert_dir.display().to_string()),
            (
                "PROOF_VERIFICATION_THREADS",
                config.verification_threads.to_string(),
            ),
            ("TOKIO_WORKER_THREADS", config.gateway_workers.to_string()),
        ]);
        // The development gateway listens only once its engine passes the
        // attested probe; readiness is then the database.
        let gateway = Server::spawn(
            &config.gateway_bin,
            &gateway_env,
            run_dir.path().join("gateway.log"),
            "/health/ready",
            Duration::from_secs(120),
        )
        .await?;
        Ok((proxy, engine, accounts, gateway))
    }

    /// Stop everything and drop the database. The run directory (and the
    /// servers' logs) go too unless `keep` is set; its path is returned.
    pub async fn stop(self, keep: bool) -> Option<PathBuf> {
        self.gateway_memory.stop();
        self.gateway.stop().await;
        self.accounts.stop().await;
        drop(self.engine);
        drop(self.proxy);
        self.db.destroy().await;
        if keep {
            let path = self.run_dir.path().to_path_buf();
            std::mem::forget(self.run_dir);
            Some(path)
        } else {
            None
        }
    }
}

/// The servers' binaries beside this executable: in the target directory
/// (`eidola-load`) or its `deps/` (a test).
pub fn sibling(relative: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    [dir.join(relative), dir.parent()?.join(relative)]
        .into_iter()
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The servers reach the database through the proxy, and verify its
    /// certificate for the host the URL names.
    #[test]
    fn the_servers_url_keeps_the_database_host() {
        let via: SocketAddr = "127.0.0.1:6000".parse().unwrap();
        for (url, host) in [
            ("postgres://u@localhost:5432/eidola", "localhost"),
            ("postgres://u@[::1]:5432/eidola", "::1"),
        ] {
            let admin = eidola_billing::connection::parse_database_url(url).unwrap();
            // As the servers read it.
            let proxied =
                eidola_billing::connection::parse_database_url(&proxied_url(&admin, "load", via))
                    .unwrap();
            assert_eq!(
                proxied.get_hosts(),
                [tokio_postgres::config::Host::Tcp(host.into())],
                "{url}"
            );
            assert_eq!(proxied.get_hostaddrs(), [via.ip()], "{url}");
            assert_eq!(proxied.get_ports(), [via.port()], "{url}");
            assert_eq!(proxied.get_dbname(), Some("load"));
        }
        // A user name with URL delimiters in it survives the round trip.
        let admin = eidola_billing::connection::parse_database_url(
            "postgres://load%3Auser%40x@localhost/e",
        )
        .unwrap();
        let proxied =
            eidola_billing::connection::parse_database_url(&proxied_url(&admin, "load", via))
                .unwrap();
        assert_eq!(proxied.get_user(), Some("load:user@x"));
        assert_eq!(proxied.get_password(), None);
    }

    /// The proxy forwards to the loopback address the URL names that the
    /// server answers on, not to 127.0.0.1 whatever it names.
    #[tokio::test]
    async fn the_upstream_is_the_named_loopback_address_that_answers() {
        let v4 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let v4_port = v4.local_addr().unwrap().port();
        let v6 = tokio::net::TcpListener::bind("[::1]:0").await.unwrap();
        let v6_port = v6.local_addr().unwrap().port();
        for (url, expected) in [
            (
                format!("postgres://u@127.0.0.1:{v4_port}/db"),
                format!("127.0.0.1:{v4_port}"),
            ),
            (
                format!("postgres://u@[::1]:{v6_port}/db"),
                format!("[::1]:{v6_port}"),
            ),
            // `localhost` may resolve to ::1 first; only 127.0.0.1 answers.
            (
                format!("postgres://u@localhost:{v4_port}/db"),
                format!("127.0.0.1:{v4_port}"),
            ),
        ] {
            let config = eidola_billing::connection::parse_database_url(&url).unwrap();
            assert_eq!(
                loopback_upstream(&config, Duration::ZERO).await.unwrap(),
                expected.parse::<SocketAddr>().unwrap(),
                "{url}"
            );
        }
    }

    /// A server that starts listening a little later is waited for.
    #[tokio::test]
    async fn the_upstream_waits_for_the_server_to_listen() {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let late = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_secs(10)).await;
            drop(listener);
        });
        let config = eidola_billing::connection::parse_database_url(&format!(
            "postgres://u@127.0.0.1:{port}/db"
        ))
        .unwrap();
        assert_eq!(
            loopback_upstream(&config, Duration::from_secs(5))
                .await
                .unwrap(),
            SocketAddr::from(([127, 0, 0, 1], port))
        );
        late.abort();
    }
}
