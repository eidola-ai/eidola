//! `eidola-input-mirror serve` runs the proxy; `eidola-input-mirror check`
//! reads its record afterwards. See the library documentation and
//! `docs/build-input-mirror.md`.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context as _;
use clap::{Args, Parser, Subcommand};
use eidola_input_mirror::record::{self, Recorder};
use eidola_input_mirror::sigv4::Credentials;
use eidola_input_mirror::spool::Spool;
use eidola_input_mirror::store::{DirStore, HttpStore, S3Writer, Store};
use eidola_input_mirror::{Mode, Proxy};
use reqwest::Url;

#[derive(Parser)]
#[command(about = "Caching proxy for the release images' pinned build inputs")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the proxy on 127.0.0.1 until interrupted (SIGINT or SIGTERM),
    /// then finish pending uploads and exit.
    Serve(Box<ServeArgs>),
    /// Summarize a record; fail if its proxy ran mirror-only and missed.
    Check {
        /// The record `serve` wrote.
        #[arg(long)]
        record: PathBuf,
    },
}

#[derive(Args)]
struct ServeArgs {
    #[arg(long, value_enum)]
    mode: Mode,
    /// Port on 127.0.0.1 to listen on (0 picks one and logs it).
    #[arg(long, default_value_t = 5055)]
    port: u16,
    /// Where to write the JSON-lines record of what was served and missed.
    #[arg(long)]
    record: PathBuf,
    /// The mirror's public base URL.
    #[arg(long, default_value = "https://mirror.eidola.ai/")]
    mirror_url: Url,
    /// Keep the mirror in this local directory instead (writable in
    /// read-write mode without credentials).
    #[arg(long)]
    store_dir: Option<PathBuf>,
    /// The upstream registry mirrored as `docker.io`.
    #[arg(long, default_value = "https://registry-1.docker.io/")]
    registry: Url,
    /// Directory for content in transit (default: a directory under the
    /// system temporary directory).
    #[arg(long)]
    work_dir: Option<PathBuf>,
    #[command(flatten)]
    s3: S3Args,
}

/// The mirror's S3 write endpoint and credentials. Read-write mode needs all
/// four of endpoint, bucket and key pair; without them it runs read-through.
#[derive(Args)]
struct S3Args {
    #[arg(long, env = "MIRROR_S3_ENDPOINT")]
    s3_endpoint: Option<Url>,
    #[arg(long, env = "MIRROR_S3_BUCKET")]
    s3_bucket: Option<String>,
    #[arg(long, env = "MIRROR_S3_REGION", default_value = "auto")]
    s3_region: String,
    #[arg(long, env = "MIRROR_S3_ACCESS_KEY_ID", hide_env_values = true)]
    s3_access_key_id: Option<String>,
    #[arg(long, env = "MIRROR_S3_SECRET_ACCESS_KEY", hide_env_values = true)]
    s3_secret_access_key: Option<String>,
}

impl S3Args {
    fn writer(self) -> Option<S3Writer> {
        let nonempty = |v: Option<String>| v.filter(|v| !v.is_empty());
        Some(S3Writer {
            endpoint: self.s3_endpoint?,
            bucket: nonempty(self.s3_bucket)?,
            region: self.s3_region,
            credentials: Credentials {
                access_key_id: nonempty(self.s3_access_key_id)?,
                secret_access_key: nonempty(self.s3_secret_access_key)?,
            },
        })
    }
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .init();
    match Cli::parse().command {
        Command::Serve(args) => tokio::runtime::Runtime::new()?.block_on(serve(*args)),
        Command::Check { record } => record::check(&record).map(drop),
    }
}

async fn serve(args: ServeArgs) -> anyhow::Result<()> {
    let client = eidola_input_mirror::http_client()?;
    let work_dir = args.work_dir.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("eidola-input-mirror-{}", std::process::id()))
    });
    let spool = Spool::new(&work_dir)?;
    let recorder = Recorder::create(&args.record)?;
    let listener =
        tokio::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, args.port)))
            .await
            .with_context(|| format!("binding 127.0.0.1:{}", args.port))?;
    let addr = listener.local_addr()?;

    match args.store_dir {
        Some(dir) => {
            let store = DirStore::new(dir);
            run(
                args.mode,
                store,
                spool,
                client,
                args.registry,
                recorder,
                listener,
                addr,
            )
            .await
        }
        None => {
            let writer = args.s3.writer();
            let store = HttpStore::new(args.mirror_url, client.clone(), writer);
            run(
                args.mode,
                store,
                spool,
                client,
                args.registry,
                recorder,
                listener,
                addr,
            )
            .await
        }
    }?;
    std::fs::remove_dir_all(&work_dir).ok();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run<S: Store>(
    mode: Mode,
    store: S,
    spool: Spool,
    client: reqwest::Client,
    registry: Url,
    recorder: Recorder,
    listener: tokio::net::TcpListener,
    addr: SocketAddr,
) -> anyhow::Result<()> {
    let proxy = Arc::new(Proxy::new(mode, store, spool, client, registry, recorder));
    tracing::info!(%addr, mode = %proxy.mode(), "listening");
    axum::serve(listener, proxy.clone().router())
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    tracing::info!("finishing uploads");
    proxy.drain().await;
    tracing::info!("stopped");
    Ok(())
}

async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("installing the SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}
