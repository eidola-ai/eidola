//! The whole harness, for a few seconds, so it keeps working: registration,
//! issuance, a paid mix, junk proofs and an oversized body, recovery lookups
//! and a reset of every database connection, with every spend settled.
//!
//! Ignored by default: it needs a disposable loopback Postgres server
//! (`BILLING_TEST_DATABASE_URL`, with `DATABASE_SSL_CERT` for its root; the
//! role needs CREATEDB; without it, Docker) and the binaries a workspace test
//! build makes beside this test (`cargo test --no-run`): the development
//! gateway (`examples/local_gateway`) and the account service. CI runs it with
//! the other database tests.

use std::time::Duration;

use eidola_loadtest::client::Reader;
use eidola_loadtest::dbproxy::Fault;
use eidola_loadtest::engine::EngineConfig;
use eidola_loadtest::load::{AbuseLoad, Class, DegradedPhase, PaidLoad};
use eidola_loadtest::stack::{DatabaseSource, Stack, StackConfig, sibling};
use eidola_loadtest::{RunConfig, run};

fn binary(name: &str) -> std::path::PathBuf {
    sibling(name).unwrap_or_else(|| {
        panic!(
            "{name} is not beside this test; build the workspace tests (`cargo test --no-run`), \
             or `cargo build -p eidola-server-gateway --features local-dev --example \
             local_gateway -p eidola-server-accounts`"
        )
    })
}

/// One stack at a time: databases are named for this process, and the
/// failed start looks for any left behind.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn database() -> DatabaseSource {
    match std::env::var("BILLING_TEST_DATABASE_URL") {
        Ok(url) => DatabaseSource::Existing {
            url,
            ca_pem: std::env::var("DATABASE_SSL_CERT").ok(),
        },
        Err(_) => DatabaseSource::Docker {
            image: "postgres:17".into(),
        },
    }
}

/// A stack that fails to start drops the database it made.
#[tokio::test]
#[ignore = "needs a disposable Postgres server"]
async fn a_failed_start_drops_its_database() {
    let _serial = SERIAL.lock().await;
    let database = database();
    let stack = StackConfig {
        database: database.clone(),
        gateway_bin: "/nonexistent/gateway".into(),
        accounts_bin: "/nonexistent/accounts".into(),
        engine: EngineConfig {
            tokens_per_second: 400,
            prefill_tokens_per_second: 1_000_000,
            max_requests: 1,
        },
        pool_size: 1,
        verification_threads: 1,
        gateway_workers: 1,
    };
    assert!(Stack::start(stack).await.is_err());
    // A container goes with its database; a given server must not keep it.
    let DatabaseSource::Existing { url, ca_pem } = database else {
        return;
    };
    let config = eidola_billing::connection::parse_database_url(&url).unwrap();
    let tls = eidola_billing::connection::tls_connector(ca_pem.as_deref()).unwrap();
    let (client, connection) = config.connect(tls).await.unwrap();
    tokio::spawn(connection);
    let left: i64 = client
        .query_one(
            "SELECT count(*) FROM pg_database WHERE datname LIKE $1",
            &[&format!("eidola_load_{}_%", std::process::id())],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(left, 0, "the failed start's database is gone");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs a disposable Postgres server and the workspace test build's server binaries"]
async fn a_short_run_settles_every_spend() {
    let _serial = SERIAL.lock().await;
    let stack = StackConfig {
        database: database(),
        gateway_bin: binary("examples/local_gateway"),
        accounts_bin: binary("eidola-server-accounts"),
        engine: EngineConfig {
            tokens_per_second: 400,
            prefill_tokens_per_second: 1_000_000,
            max_requests: 16,
        },
        pool_size: 4,
        verification_threads: 1,
        gateway_workers: 2,
    };
    let class = |name, prompt_bytes, reader| Class {
        name,
        weight: 1,
        prompt_bytes,
        max_completion_tokens: 8,
        reader,
    };
    let classes = vec![
        class("short", 512, Reader::Fast),
        // Past the gateway's ungated size: read under a large-body permit.
        class("long", 2 * 1024 * 1024 + 4096, Reader::Fast),
        class("slow reader", 512, Reader::Slow(32 * 1024)),
    ];
    let phase = |name, fault, seconds| DegradedPhase {
        name,
        fault,
        duration: Duration::from_secs(seconds),
        rate: 2.0,
        issuances: 1,
    };
    let config = RunConfig {
        accounts: 3,
        register_concurrency: 3,
        issue_concurrency: 2,
        paid: PaidLoad {
            rate: 4.0,
            duration: Duration::from_secs(2),
            classes,
            limit: Duration::from_secs(60),
            max_in_flight: 32,
        },
        abuse: Some((
            AbuseLoad {
                junk: 6,
                junk_concurrency: 3,
                oversized: 2,
                slow_small: 0,
                slow_large: 0,
                trickle: 1024,
                trickle_interval: Duration::from_millis(100),
                slow_limit: Duration::from_secs(2),
            },
            1.0,
        )),
        lookups: (2, 2),
        degraded: vec![
            phase("connections reset", Fault::Reset, 1),
            phase("recovered", Fault::None, 3),
        ],
        settle_limit: Duration::from_secs(60),
        keep: false,
    };
    let report = run(stack, config).await.expect("the run completes");
    println!("{}", report.markdown());

    let a = &report.accounts;
    assert_eq!(a.register_outcomes.get("201"), 3, "registration");
    assert!(
        a.authorize_outcomes.get("200") > 0,
        "issuance was authorized"
    );
    assert_eq!(
        a.sign_outcomes.get("200"),
        a.authorize_outcomes.get("200"),
        "every authorized issuance was signed"
    );
    assert_eq!(
        report.accounts.terms_accepted, 6,
        "each of 3 accounts accepted both required documents"
    );
    let (_, paid, settled, _) = &report.paid[0];
    assert!(paid.requests() > 0, "paid requests were sent");
    for (class, c) in &paid.classes {
        assert_eq!(
            c.outcomes.get("200"),
            c.outcomes.total(),
            "{class}: every answer 200"
        );
        assert_eq!(
            c.completed,
            c.outcomes.total(),
            "{class}: every answer complete"
        );
    }
    assert_eq!(
        settled.in_band, settled.spends,
        "every spend settled in band"
    );
    let (abuse, _) = report.abuse.as_ref().expect("unauthenticated load ran");
    assert_eq!(abuse.junk.get("200"), 0, "no junk proof was served");
    assert_eq!(abuse.oversized.get("413"), 2, "oversized bodies refused");
    for (name, _, s, _) in &report.paid {
        assert_eq!(s.unresolved.total(), 0, "{name}: every spend settled");
    }
    assert!(!report.degraded.is_empty(), "degraded phases ran");
    for phase in &report.degraded {
        assert_eq!(
            phase.settlement.unresolved.total(),
            0,
            "{}: every spend settled",
            phase.phase.name
        );
    }
    assert_eq!(
        report.lookups.as_ref().map(|s| s.unresolved.total()),
        Some(0),
        "recovery lookups settled"
    );
}
