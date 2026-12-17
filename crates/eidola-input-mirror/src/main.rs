//! `eidola-input-mirror serve` runs the proxy; `eidola-input-mirror check`
//! reads its record afterwards; `eidola-input-mirror nix-uploads` lists the
//! store paths a Nix job uploads to it. See the library documentation and
//! `docs/contributing/build-input-mirror.md`.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context as _;
use clap::{Args, Parser, Subcommand};
use eidola_input_mirror::pins::Pins;
use eidola_input_mirror::record::{self, Recorder};
use eidola_input_mirror::sigv4::Credentials;
use eidola_input_mirror::spool::Spool;
use eidola_input_mirror::store::{DirStore, HttpStore, S3Writer, Store};
use eidola_input_mirror::{Destinations, Mode, Proxy, UpstreamClient, Upstreams};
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
        /// The job's Nix builds substituted through the proxy: fail if they
        /// asked it for nothing.
        #[arg(long)]
        nix: bool,
    },
    /// Print the store paths a job's Nix builds fetched themselves, which
    /// `nix copy` uploads through `/nix/upload/`, one per line.
    NixUploads {
        /// The output of `nix path-info --all --json`.
        #[arg(long)]
        path_info: PathBuf,
        /// The output of `nix flake archive --json --dry-run`.
        #[arg(long)]
        flake_archive: PathBuf,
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
    /// crates.io's sparse index, served under `/crates/`.
    #[arg(long, default_value = "https://index.crates.io/")]
    crates_index: Url,
    /// Where crates.io serves packages (`<URL><name>/<name>-<version>.crate`).
    #[arg(long, default_value = "https://static.crates.io/crates/")]
    crates_download: Url,
    /// The Nix binary cache the `/nix/` substituter fronts.
    #[arg(long, default_value = "https://cache.nixos.org/")]
    nix_cache: Url,
    /// Directory for content in transit. One that does not exist is created
    /// and removed on exit; an existing one must be owned by this user and
    /// writable by no other, and is left in place (default: a new private
    /// directory under the system temporary directory, removed on exit).
    #[arg(long)]
    work_dir: Option<PathBuf>,
    /// The SHA-256 each `/http/` URL is pinned to where a request names no
    /// pin of its own, one `<sha256> <url>` per line
    /// (`scripts/check-containerfile-fetch.py --pins`). Content of a URL
    /// pinned to nothing is served but never published.
    #[arg(long)]
    pins: Option<PathBuf>,
    #[command(flatten)]
    s3: S3Args,
}

/// The mirror's S3 write endpoint and credentials. Read-write mode needs all
/// four of endpoint, bucket and key pair; without them it runs read-through.
/// An empty value counts as absent: CI passes every one of them, empty where
/// the job does not hold the `mirror-write` environment.
#[derive(Args)]
struct S3Args {
    #[arg(long, env = "MIRROR_S3_ENDPOINT")]
    s3_endpoint: Option<String>,
    #[arg(long, env = "MIRROR_S3_BUCKET")]
    s3_bucket: Option<String>,
    /// Default `auto` (R2's).
    #[arg(long, env = "MIRROR_S3_REGION")]
    s3_region: Option<String>,
    #[arg(long, env = "MIRROR_S3_ACCESS_KEY_ID", hide_env_values = true)]
    s3_access_key_id: Option<String>,
    #[arg(long, env = "MIRROR_S3_SECRET_ACCESS_KEY", hide_env_values = true)]
    s3_secret_access_key: Option<String>,
}

impl S3Args {
    fn writer(self) -> anyhow::Result<Option<S3Writer>> {
        let nonempty = |v: Option<String>| v.filter(|v| !v.trim().is_empty());
        let (Some(endpoint), Some(bucket), Some(access_key_id), Some(secret_access_key)) = (
            nonempty(self.s3_endpoint),
            nonempty(self.s3_bucket),
            nonempty(self.s3_access_key_id),
            nonempty(self.s3_secret_access_key),
        ) else {
            return Ok(None);
        };
        Ok(Some(S3Writer {
            endpoint: Url::parse(endpoint.trim()).context("MIRROR_S3_ENDPOINT is not a URL")?,
            bucket,
            region: nonempty(self.s3_region).unwrap_or_else(|| "auto".into()),
            credentials: Credentials {
                access_key_id,
                secret_access_key,
            },
        }))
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
        Command::Check { record, nix } => record::check(&record, nix).map(drop),
        Command::NixUploads {
            path_info,
            flake_archive,
        } => {
            let read = |path: &PathBuf| -> anyhow::Result<serde_json::Value> {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?;
                serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
            };
            for path in eidola_input_mirror::nix_uploads::select(
                &read(&path_info)?,
                &read(&flake_archive)?,
            )? {
                println!("{path}");
            }
            Ok(())
        }
    }
}

async fn serve(args: ServeArgs) -> anyhow::Result<()> {
    // Before anything is recorded, so a SIGTERM never finds the default
    // action (an exit without the record's clean-shutdown event).
    let shutdown = shutdown_signal()?;
    let client = UpstreamClient::new(Destinations::public())?;
    let spool = match &args.work_dir {
        Some(dir) => Spool::new(dir)?,
        None => Spool::private()?,
    };
    let pins = match &args.pins {
        Some(path) => Pins::load(path)?,
        None => Pins::default(),
    };
    let recorder = Recorder::create(&args.record)?;
    let upstreams = Upstreams {
        registry: args.registry,
        crates_index: args.crates_index,
        crates_download: args.crates_download,
        nix_cache: args.nix_cache,
    };
    let listener =
        tokio::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, args.port)))
            .await
            .with_context(|| format!("binding 127.0.0.1:{}", args.port))?;
    let addr = listener.local_addr()?;

    match args.store_dir {
        Some(dir) => {
            let store = DirStore::new(dir);
            run(
                args.mode, store, spool, client, upstreams, pins, recorder, listener, addr,
                shutdown,
            )
            .await
        }
        None => {
            let writer = args.s3.writer()?;
            let store =
                HttpStore::new(args.mirror_url, eidola_input_mirror::http_client()?, writer);
            run(
                args.mode, store, spool, client, upstreams, pins, recorder, listener, addr,
                shutdown,
            )
            .await
        }
    }?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run<S: Store>(
    mode: Mode,
    store: S,
    spool: Spool,
    client: UpstreamClient,
    upstreams: Upstreams,
    pins: Pins,
    recorder: Recorder,
    listener: tokio::net::TcpListener,
    addr: SocketAddr,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let proxy =
        Arc::new(Proxy::new(mode, store, spool, client, upstreams, recorder).with_pins(pins));
    tracing::info!(%addr, mode = %proxy.mode(), "listening");
    axum::serve(listener, proxy.clone().router())
        .with_graceful_shutdown(shutdown)
        .await?;
    tracing::info!("finishing uploads");
    proxy.drain().await;
    proxy.stopped();
    tracing::info!("stopped");
    Ok(())
}

/// Resolves on SIGINT or SIGTERM; the handlers are installed when this is
/// called, not when the future is first polled.
fn shutdown_signal() -> anyhow::Result<impl std::future::Future<Output = ()> + Send + 'static> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    Ok(async move {
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
        }
    })
}
