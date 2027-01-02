//! `eidola-load`: run the load harness against a disposable local stack and
//! print its aggregate report as Markdown. See `just load`.

use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use eidola_loadtest::engine::EngineConfig;
use eidola_loadtest::load::{AbuseLoad, PaidLoad};
use eidola_loadtest::stack::{DatabaseSource, StackConfig, sibling};
use eidola_loadtest::{RunConfig, default_classes, default_phases};

#[derive(Parser)]
#[command(about = "Load the paid gateway path and the account service on a disposable local stack")]
struct Args {
    /// The development gateway entry point (default: `examples/local_gateway`
    /// beside this executable).
    #[arg(long)]
    gateway_bin: Option<PathBuf>,
    /// The account service (default: `eidola-server-accounts` beside this
    /// executable).
    #[arg(long)]
    accounts_bin: Option<PathBuf>,
    /// A loopback Postgres server to create the run's database on, instead
    /// of a container of the harness's own. Its role needs CREATEDB.
    #[arg(long)]
    database_url: Option<String>,
    /// The root that server's certificate chains to (PEM file).
    #[arg(long)]
    database_ca: Option<PathBuf>,
    /// The Postgres image of the harness's own container.
    #[arg(long, default_value = "postgres:17")]
    postgres_image: String,

    /// Paid arrivals a second.
    #[arg(long, default_value_t = 4.0)]
    rate: f64,
    /// Seconds of paid arrivals.
    #[arg(long, default_value_t = 30)]
    duration: u64,
    /// Bytes of a long prompt (past 2 MiB, it is read under the large bodies' budget).
    #[arg(long, default_value_t = 3 * 1024 * 1024)]
    long_bytes: usize,
    /// Bytes a second a slow reader takes.
    #[arg(long, default_value_t = 16 * 1024)]
    slow_rate: u32,
    /// Paid requests in flight at most.
    #[arg(long, default_value_t = 256)]
    max_in_flight: usize,

    /// Accounts registered in the burst, and at once.
    #[arg(long, default_value_t = 32)]
    accounts: usize,
    #[arg(long, default_value_t = 16)]
    register_concurrency: usize,
    /// Issuances at once.
    #[arg(long, default_value_t = 8)]
    issue_concurrency: usize,
    /// Recovery lookups of settled spends.
    #[arg(long, default_value_t = 32)]
    lookups: usize,

    /// Skip the unauthenticated load.
    #[arg(long)]
    no_abuse: bool,
    /// Junk proofs, and at once.
    #[arg(long, default_value_t = 400)]
    junk: usize,
    #[arg(long, default_value_t = 32)]
    junk_concurrency: usize,
    /// Slow small and large bodies, held up to `slow_seconds`.
    #[arg(long, default_value_t = 64)]
    slow_small: usize,
    #[arg(long, default_value_t = 16)]
    slow_large: usize,
    #[arg(long, default_value_t = 70)]
    slow_seconds: u64,
    /// Bytes a second each slow body is sent at.
    #[arg(long, default_value_t = 1024)]
    trickle_rate: u32,
    /// Milliseconds between a slow body's sends: each is a TCP segment.
    #[arg(long, default_value_t = 100)]
    trickle_interval_ms: u64,

    /// Skip the degraded-database phases; otherwise each lasts this long.
    #[arg(long)]
    no_degraded: bool,
    #[arg(long, default_value_t = 15)]
    phase_seconds: u64,
    /// Paid arrivals a second during the degraded phases.
    #[arg(long, default_value_t = 2.0)]
    degraded_rate: f64,

    /// Gateway and account service database pool size.
    #[arg(long, default_value_t = 8)]
    pool_size: usize,
    /// Gateway proof verification threads (production: 1).
    #[arg(long, default_value_t = 1)]
    verification_threads: usize,
    /// Gateway async worker threads (the enclave has 2 vCPUs).
    #[arg(long, default_value_t = 2)]
    gateway_workers: usize,
    /// Mock engine output tokens a second per stream.
    #[arg(long, default_value_t = 50)]
    tokens_per_second: u32,
    /// Mock engine requests at once.
    #[arg(long, default_value_t = 64)]
    engine_requests: usize,

    /// Keep the run directory, with the servers' logs.
    #[arg(long)]
    keep: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args = Args::parse();
    let binary = |given: Option<PathBuf>, default: &str| {
        given.or_else(|| sibling(default)).ok_or_else(|| {
            format!("{default} not found beside this executable; build it (`just load` does) or pass its path")
        })
    };
    let database = match args.database_url {
        Some(url) => DatabaseSource::Existing {
            url,
            ca_pem: args.database_ca.map(std::fs::read_to_string).transpose()?,
        },
        None => DatabaseSource::Docker {
            image: args.postgres_image,
        },
    };
    let classes = default_classes(args.long_bytes, args.slow_rate);
    let limit = Duration::from_secs(120);
    let stack = StackConfig {
        database,
        gateway_bin: binary(args.gateway_bin, "examples/local_gateway")?,
        accounts_bin: binary(args.accounts_bin, "eidola-server-accounts")?,
        engine: EngineConfig {
            tokens_per_second: args.tokens_per_second,
            prefill_tokens_per_second: 20_000,
            max_requests: args.engine_requests,
        },
        pool_size: args.pool_size,
        verification_threads: args.verification_threads,
        gateway_workers: args.gateway_workers,
    };
    let config = RunConfig {
        accounts: args.accounts,
        register_concurrency: args.register_concurrency,
        issue_concurrency: args.issue_concurrency,
        paid: PaidLoad {
            rate: args.rate,
            duration: Duration::from_secs(args.duration),
            classes: classes.clone(),
            limit,
            max_in_flight: args.max_in_flight,
        },
        abuse: (!args.no_abuse).then(|| {
            (
                AbuseLoad {
                    junk: args.junk,
                    junk_concurrency: args.junk_concurrency,
                    oversized: 8,
                    slow_small: args.slow_small,
                    slow_large: args.slow_large,
                    trickle: args.trickle_rate,
                    trickle_interval: Duration::from_millis(args.trickle_interval_ms),
                    slow_limit: Duration::from_secs(args.slow_seconds),
                },
                args.rate / 2.0,
            )
        }),
        lookups: (args.lookups, 8),
        degraded: if args.no_degraded {
            Vec::new()
        } else {
            default_phases(Duration::from_secs(args.phase_seconds), args.degraded_rate)
        },
        settle_limit: Duration::from_secs(90),
        keep: args.keep,
    };
    let report = eidola_loadtest::run(stack, config).await?;
    println!("{}", report.markdown());
    Ok(())
}
