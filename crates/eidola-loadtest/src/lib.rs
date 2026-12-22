//! A load harness for the paid gateway path and the account service.
//!
//! It starts a disposable stack (a fresh database behind a degradable proxy,
//! a mock engine node behind an attestation shim, and the account service and
//! development gateway as child processes), drives it with paid chat at an
//! arrival rate and size mix, unauthenticated abuse of the pre-payment
//! limits, registration, issuance and recovery, and repeats the paid load
//! with the database slowed, reset and partitioned. It reports latency
//! percentiles, refusals by status, settlement of every spend, readiness and
//! the gateway's resident memory: aggregates only.
//!
//! What it cannot tell: how real nodes behave under a mixed workload (the
//! mock node only admits and streams), and the gateway enclave's real memory
//! ceiling (this measures a host process, without the enclave's kernel, shim
//! or TLS termination).

pub mod client;
pub mod dbproxy;
pub mod engine;
pub mod load;
pub mod stack;
pub mod stats;

use std::sync::Arc;
use std::time::Duration;

use crate::client::Reader;
use crate::dbproxy::Fault;
use crate::load::{
    AbuseLoad, AbuseStats, AccountStats, Class, DegradedPhase, Harness, PaidLoad, PaidStats,
    PhaseResult, Settlement,
};
use crate::stack::{Error, Stack, StackConfig};
use crate::stats::{Latencies, Table, Tally, mib};

/// What one run does.
pub struct RunConfig {
    pub accounts: usize,
    pub register_concurrency: usize,
    pub issue_concurrency: usize,
    pub paid: PaidLoad,
    /// Unauthenticated load, with paid arrivals a second beside it.
    pub abuse: Option<(AbuseLoad, f64)>,
    /// Recovery lookups of settled spends, and at once.
    pub lookups: (usize, usize),
    pub degraded: Vec<DegradedPhase>,
    /// The longest recovery is asked for a spend's final refund.
    pub settle_limit: Duration,
    /// Keep the run directory (the servers' logs).
    pub keep: bool,
}

/// The default mix: short chat, long prompts past the gateway's ungated
/// body size, and streams read slower than the gateway writes them.
pub fn default_classes(long_bytes: usize, slow_rate: u32) -> Vec<Class> {
    vec![
        Class {
            name: "short",
            weight: 7,
            prompt_bytes: 2 * 1024,
            max_completion_tokens: 128,
            reader: Reader::Fast,
        },
        Class {
            name: "long",
            weight: 1,
            prompt_bytes: long_bytes,
            max_completion_tokens: 64,
            reader: Reader::Fast,
        },
        Class {
            name: "slow reader",
            weight: 2,
            prompt_bytes: 2 * 1024,
            max_completion_tokens: 128,
            reader: Reader::Slow(slow_rate),
        },
    ]
}

/// The default degraded-database phases.
pub fn default_phases(window: Duration, rate: f64) -> Vec<DegradedPhase> {
    let phase = |name, fault| DegradedPhase {
        name,
        fault,
        duration: window,
        rate,
        issuances: 4,
    };
    vec![
        phase("baseline", Fault::None),
        phase("latency 50 ms", Fault::Latency(Duration::from_millis(50))),
        phase(
            "latency 500 ms (pool saturated)",
            Fault::Latency(Duration::from_millis(500)),
        ),
        phase("connections reset", Fault::Reset),
        phase("recovered after reset", Fault::None),
        phase("partitioned", Fault::Blackhole),
        phase("recovered after partition", Fault::None),
    ]
}

/// Everything a run measured.
pub struct Report {
    pub setup: Vec<(String, String)>,
    pub accounts: AccountStats,
    pub paid: Vec<(String, PaidStats, Settlement, u64)>,
    pub abuse: Option<(AbuseStats, u64)>,
    pub lookups: Option<Settlement>,
    pub degraded: Vec<PhaseResult>,
    pub gateway_end_rss_kib: u64,
    pub engine_refused: u64,
}

/// The process's rustls provider, which reqwest and the database
/// connections are built without: installed once, by whatever needs it first.
pub(crate) fn install_crypto() {
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
}

impl RunConfig {
    /// Refuse what cannot run, before anything is started.
    fn check(&self) -> Result<(), Error> {
        let rates = std::iter::once(("--rate", self.paid.rate))
            .chain(
                self.abuse
                    .iter()
                    .map(|(_, rate)| ("the rate beside unauthenticated load", *rate)),
            )
            .chain(self.degraded.iter().map(|p| ("--degraded-rate", p.rate)));
        for (name, rate) in rates {
            if !(rate.is_finite() && rate > 0.0) {
                return Err(
                    format!("{name} must be a positive number of requests a second").into(),
                );
            }
        }
        Ok(())
    }
}

/// Start `stack`, run `config` against it, stop it.
pub async fn run(stack: StackConfig, config: RunConfig) -> Result<Report, Error> {
    config.check()?;
    let mut setup = vec![
        ("database pool".into(), stack.pool_size.to_string()),
        (
            "proof verification threads".into(),
            stack.verification_threads.to_string(),
        ),
        (
            "gateway async workers".into(),
            stack.gateway_workers.to_string(),
        ),
        (
            "mock engine".into(),
            format!(
                "{} tokens/s a stream, {} prefill tokens/s, {} requests at once",
                stack.engine.tokens_per_second,
                stack.engine.prefill_tokens_per_second,
                stack.engine.max_requests
            ),
        ),
        (
            "host".into(),
            format!(
                "{} {}, {} cores",
                std::env::consts::OS,
                std::env::consts::ARCH,
                std::thread::available_parallelism().map_or(0, |n| n.get())
            ),
        ),
    ];
    let stack = Stack::start(stack).await?;
    let result = tokio::select! {
        result = drive(&stack, &config, &mut setup) => result,
        _ = tokio::signal::ctrl_c() => Err("interrupted".into()),
    };
    let (engine_refused, _) = stack.engine.counts();
    let end_rss = stack.gateway_memory.read().1;
    if let Some(path) = stack.stop(config.keep).await {
        eprintln!("kept the run directory: {}", path.display());
    }
    let mut report = result?;
    report.setup = setup;
    report.gateway_end_rss_kib = end_rss;
    report.engine_refused = engine_refused;
    Ok(report)
}

async fn drive(
    stack: &Stack,
    config: &RunConfig,
    setup: &mut Vec<(String, String)>,
) -> Result<Report, Error> {
    let mut accounts = AccountStats::default();
    let harness = Arc::new(
        Harness::new(
            stack,
            config.accounts,
            config.register_concurrency,
            &config.paid.classes,
            &mut accounts,
        )
        .await?,
    );
    setup.push((
        "credential size (credits)".into(),
        harness.credential_credits.to_string(),
    ));

    let abuse_paid = config.abuse.as_ref().map_or(0, |(load, rate)| {
        (rate * load.slow_limit.as_secs_f64()).ceil() as usize + 1
    });
    let degraded: usize = config
        .degraded
        .iter()
        .map(|p| (p.rate * p.duration.as_secs_f64()).ceil() as usize * 2 + p.issuances)
        .sum();
    let needed =
        config.paid.expected_requests() * 2 + abuse_paid * 2 + config.lookups.0 + degraded + 16;
    harness
        .fund(
            stack,
            needed + config.degraded.iter().map(|p| p.issuances).sum::<usize>(),
        )
        .await?;
    harness
        .issue(needed, config.issue_concurrency, &mut accounts)
        .await;
    setup.push((
        "credentials issued before the load".into(),
        harness.credentials().to_string(),
    ));

    let mut report = Report {
        setup: Vec::new(),
        accounts,
        paid: Vec::new(),
        abuse: None,
        lookups: None,
        degraded: Vec::new(),
        gateway_end_rss_kib: 0,
        engine_refused: 0,
    };

    eprintln!("==> paid mix");
    stack.gateway_memory.reset_peak();
    let mut paid = harness.paid(&config.paid).await;
    let peak = stack.gateway_memory.read().0;
    let settled = harness.settle(&mut paid, config.settle_limit).await;
    report.paid.push(("paid mix".into(), paid, settled, peak));

    if let Some((load, rate)) = &config.abuse {
        eprintln!("==> unauthenticated load");
        stack.gateway_memory.reset_peak();
        let background = PaidLoad {
            rate: *rate,
            duration: load.slow_limit,
            ..config.paid.clone()
        };
        let gateway: std::net::SocketAddr = stack
            .gateway
            .base_url
            .trim_start_matches("http://")
            .parse()?;
        let (abuse, mut paid) =
            tokio::join!(harness.abuse(gateway, load), harness.paid(&background));
        let peak = stack.gateway_memory.read().0;
        let settled = harness.settle(&mut paid, config.settle_limit).await;
        report
            .paid
            .push(("beside unauthenticated load".into(), paid, settled, peak));
        report.abuse = Some((abuse, peak));
    }

    if config.lookups.0 > 0 {
        eprintln!("==> recovery lookups and issuance replays");
        report.lookups = Some(
            harness
                .recovery_lookups(config.lookups.0, config.lookups.1, &mut report.accounts)
                .await,
        );
        harness.replay_issuances(&mut report.accounts).await;
    }

    if !config.degraded.is_empty() {
        eprintln!("==> degraded database");
        let mut phases = harness
            .degraded(
                stack,
                &config.degraded,
                &config.paid.classes,
                config.paid.limit,
            )
            .await;
        for phase in &mut phases {
            phase.settlement = harness.settle(&mut phase.paid, config.settle_limit).await;
        }
        report.degraded = phases;
    }
    Ok(report)
}

fn row_latency(name: &str, outcomes: &Tally, latency: &Latencies) -> Vec<String> {
    vec![
        name.to_string(),
        outcomes.total().to_string(),
        outcomes.summary(),
        latency.summary(),
    ]
}

fn settlement_row(name: &str, s: &Settlement) -> Vec<String> {
    vec![
        name.to_string(),
        s.spends.to_string(),
        s.in_band.to_string(),
        s.recovered.to_string(),
        s.unresolved.summary(),
        s.fee_only.to_string(),
        s.beyond_fee_incomplete.to_string(),
        s.whole_hold_incomplete.to_string(),
        s.recovery_latency.summary(),
    ]
}

fn pct(part: u64, whole: u64) -> String {
    if whole == 0 {
        "-".into()
    } else {
        format!("{:.0}%", 100.0 * part as f64 / whole as f64)
    }
}

fn secs(d: Option<Duration>) -> String {
    d.map_or("-".into(), |d| format!("{:.1} s", d.as_secs_f64()))
}

impl Report {
    /// The report as Markdown.
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        let mut t = Table::new(&["setting", "value"]);
        for (k, v) in &self.setup {
            t.row(vec![k.clone(), v.clone()]);
        }
        t.row(vec![
            "build".into(),
            if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .into(),
        ]);
        out.push_str("### Setup\n\n");
        out.push_str(&t.render());

        out.push_str("\n### Account service (and the gateway's issuance signature)\n\n");
        let a = &self.accounts;
        let mut t = Table::new(&["operation", "n", "outcomes", "p50 / p95 / p99 ms"]);
        t.row(row_latency(
            &format!(
                "register (create, then accept the required documents: {} in all)",
                a.terms_accepted
            ),
            &a.register_outcomes,
            &a.register,
        ));
        t.row(row_latency(
            "authorize issuance",
            &a.authorize_outcomes,
            &a.authorize,
        ));
        t.row(row_latency(
            "sign issuance (gateway)",
            &a.sign_outcomes,
            &a.sign,
        ));
        t.row(row_latency(
            "authorize again (same key)",
            &a.replay_outcomes,
            &a.replay,
        ));
        t.row(row_latency(
            "refund recovery lookup (gateway)",
            &a.recover_outcomes,
            &a.recover,
        ));
        out.push_str(&t.render());

        out.push_str("\n### Paid chat\n\n");
        let mut t = Table::new(&[
            "load",
            "class",
            "n",
            "outcomes",
            "head p50/95/99 ms",
            "first content p50/95/99 ms",
            "total p50/95/99 ms",
            "complete",
        ]);
        for (name, paid, _, _) in &self.paid {
            for (class, c) in &paid.classes {
                t.row(vec![
                    name.clone(),
                    class.to_string(),
                    c.outcomes.total().to_string(),
                    c.outcomes.summary(),
                    c.head.summary(),
                    c.first_content.summary(),
                    c.total.summary(),
                    c.completed.to_string(),
                ]);
            }
            if paid.dropped + paid.no_credential > 0 {
                t.row(vec![
                    name.clone(),
                    "not sent".into(),
                    (paid.dropped + paid.no_credential).to_string(),
                    format!(
                        "in-flight cap×{}, no credential×{}",
                        paid.dropped, paid.no_credential
                    ),
                    "-".into(),
                    "-".into(),
                    "-".into(),
                    "-".into(),
                ]);
            }
        }
        out.push_str(&t.render());

        out.push_str("\n### Settlement of every spend\n\n");
        let mut t = Table::new(&[
            "load",
            "spends",
            "in band",
            "by recovery",
            "unresolved",
            "fee or less",
            "past fee, answer incomplete",
            "whole hold, answer incomplete",
            "recovery p50/95/99 ms",
        ]);
        for (name, _, s, _) in &self.paid {
            t.row(settlement_row(name, s));
        }
        if let Some(s) = &self.lookups {
            t.row(settlement_row("recovery lookups", s));
        }
        for p in &self.degraded {
            t.row(settlement_row(
                &format!("degraded: {}", p.phase.name),
                &p.settlement,
            ));
        }
        out.push_str(&t.render());
        let causes: Vec<String> = self
            .paid
            .iter()
            .map(|(name, _, s, _)| (name.as_str(), s))
            .chain(self.lookups.iter().map(|s| ("recovery lookups", s)))
            .chain(self.degraded.iter().map(|p| (p.phase.name, &p.settlement)))
            .filter(|(_, s)| s.incomplete_causes.total() > 0)
            .map(|(name, s)| format!("{name}: {}", s.incomplete_causes.summary()))
            .collect();
        if !causes.is_empty() {
            out.push_str(&format!(
                "\nCharged past the fee without a complete answer (the answer, and how it settled): {}.\n",
                causes.join("; ")
            ));
        }

        out.push_str("\n### Gateway resident memory\n\n");
        let mut t = Table::new(&["load", "peak MiB"]);
        for (name, _, _, peak) in &self.paid {
            t.row(vec![name.clone(), mib(*peak)]);
        }
        for p in &self.degraded {
            t.row(vec![
                format!("degraded: {}", p.phase.name),
                mib(p.rss_peak_kib),
            ]);
        }
        t.row(vec!["at the end".into(), mib(self.gateway_end_rss_kib)]);
        out.push_str(&t.render());

        if let Some((abuse, _)) = &self.abuse {
            out.push_str("\n### Unauthenticated load\n\n");
            let mut t = Table::new(&["kind", "n", "outcomes", "p50 / p95 / p99 ms"]);
            t.row(row_latency("junk proof", &abuse.junk, &abuse.junk_latency));
            t.row(row_latency(
                "oversized declared length",
                &abuse.oversized,
                &Latencies::default(),
            ));
            t.row(row_latency(
                "slow small body",
                &abuse.slow_small,
                &abuse.slow_small_latency,
            ));
            t.row(row_latency(
                "slow large body",
                &abuse.slow_large,
                &abuse.slow_large_latency,
            ));
            out.push_str(&t.render());
            out.push_str(&format!(
                "\n`Retry-After` on refusals: junk proofs {} of {}, slow bodies {}.\n",
                abuse.junk_retry_after,
                abuse.junk.total(),
                abuse.slow_retry_after
            ));
        }

        if !self.degraded.is_empty() {
            out.push_str("\n### Degraded database\n\n");
            let mut t = Table::new(&[
                "phase",
                "window",
                "gateway ready",
                "accounts ready",
                "gateway not ready after",
                "ready again after",
                "paid outcomes",
                "paid total p50/95/99 ms",
                "issuance outcomes",
                "RSS peak MiB",
            ]);
            for p in &self.degraded {
                let mut outcomes = Tally::default();
                let mut total = Latencies::default();
                for c in p.paid.classes.values() {
                    outcomes.merge(&c.outcomes);
                    total.extend(&c.total);
                }
                let unsent = p.paid.dropped + p.paid.no_credential;
                let outcomes = if unsent > 0 {
                    format!(
                        "{}; not sent ×{unsent} (in-flight cap×{}, no credential×{})",
                        outcomes.summary(),
                        p.paid.dropped,
                        p.paid.no_credential
                    )
                } else {
                    outcomes.summary()
                };
                let issuance = format!(
                    "authorize {}; sign {}",
                    p.accounts.authorize_outcomes.summary(),
                    p.accounts.sign_outcomes.summary()
                );
                t.row(vec![
                    p.phase.name.to_string(),
                    format!("{:.0} s", p.phase.duration.as_secs_f64()),
                    pct(p.readiness.gateway_ready, p.readiness.samples),
                    pct(p.readiness.accounts_ready, p.readiness.samples),
                    secs(p.readiness.gateway_down_after),
                    secs(p.readiness.gateway_up_after),
                    outcomes,
                    total.summary(),
                    issuance,
                    mib(p.rss_peak_kib),
                ]);
            }
            out.push_str(&t.render());
        }
        out.push_str(&format!(
            "\nThe mock engine refused {} requests for capacity.\n",
            self.engine_refused
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stack::DatabaseSource;

    fn config(rate: f64, degraded_rate: f64) -> RunConfig {
        RunConfig {
            accounts: 1,
            register_concurrency: 1,
            issue_concurrency: 1,
            paid: PaidLoad {
                rate,
                duration: Duration::from_secs(1),
                classes: default_classes(1024, 1024),
                limit: Duration::from_secs(1),
                max_in_flight: 1,
            },
            abuse: None,
            lookups: (0, 1),
            degraded: default_phases(Duration::from_secs(1), degraded_rate),
            settle_limit: Duration::from_secs(1),
            keep: false,
        }
    }

    /// A rate that cannot be drawn from is refused before any stack starts.
    #[tokio::test]
    async fn a_rate_that_is_not_positive_is_refused_up_front() {
        let stack = || StackConfig {
            database: DatabaseSource::Existing {
                url: "postgres://u@127.0.0.1:1/none".into(),
                ca_pem: None,
            },
            gateway_bin: "/nonexistent".into(),
            accounts_bin: "/nonexistent".into(),
            engine: crate::engine::EngineConfig {
                tokens_per_second: 1,
                prefill_tokens_per_second: 1,
                max_requests: 1,
            },
            pool_size: 1,
            verification_threads: 1,
            gateway_workers: 1,
        };
        for (rate, degraded_rate) in [(0.0, 1.0), (1.0, 0.0), (f64::NAN, 1.0), (-1.0, 1.0)] {
            let refused = run(stack(), config(rate, degraded_rate))
                .await
                .err()
                .unwrap();
            assert!(refused.to_string().contains("rate"), "{refused}");
        }
    }

    /// A degraded phase's arrivals that were never sent are reported.
    #[test]
    fn a_degraded_phase_reports_unsent_arrivals() {
        let phase = default_phases(Duration::from_secs(1), 1.0)[0];
        let mut paid = PaidStats::default();
        paid.dropped = 5;
        paid.no_credential = 2;
        let report = Report {
            setup: Vec::new(),
            accounts: AccountStats::default(),
            paid: Vec::new(),
            abuse: None,
            lookups: None,
            degraded: vec![PhaseResult {
                phase,
                paid,
                accounts: AccountStats::default(),
                readiness: Default::default(),
                rss_peak_kib: 0,
                settlement: Settlement::default(),
            }],
            gateway_end_rss_kib: 0,
            engine_refused: 0,
        };
        let markdown = report.markdown();
        assert!(
            markdown.contains("not sent ×7 (in-flight cap×5, no credential×2)"),
            "{markdown}"
        );
    }
}
