//! The workloads: account registration and issuance, paid requests at an arrival
//! rate and size mix, unauthenticated abuse of the pre-payment limits, refund
//! recovery, and all of it again with the database degraded.
//!
//! Every spend a run makes is settled before the run reports: from the
//! answer's own refunds, or by recovery. Records of individual requests stay
//! in memory and only their aggregates are reported.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anonymous_credits::OsRng;
use eidola_common::items::{Item, ROUTE, Role};
use rand_core::Rng;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::task::JoinSet;

use crate::client::{
    Account, Answer, Credential, Endpoints, IssuerKey, ModelPrice, Outcome, PendingIssuance,
    Reader, Spend, request_body,
};
use crate::dbproxy::Fault;
use crate::stack::{Error, Stack};
use crate::stats::{Latencies, Tally};

/// The tag of the model the development gateway serves.
pub const MODEL_TAG: &str = "qwen3.5-2b";

/// One kind of paid request in the mix.
#[derive(Clone, Copy, Debug)]
pub struct Class {
    pub name: &'static str,
    /// Relative weight in the mix.
    pub weight: u32,
    /// Bytes of message text.
    pub prompt_bytes: usize,
    pub max_output_tokens: u32,
    pub reader: Reader,
}

/// A paid workload: Poisson arrivals at `rate` a second for `duration`.
#[derive(Clone, Debug)]
pub struct PaidLoad {
    pub rate: f64,
    pub duration: Duration,
    pub classes: Vec<Class>,
    /// The longest a client waits for one answer.
    pub limit: Duration,
    /// Requests in flight at most; an arrival past it is counted and dropped.
    pub max_in_flight: usize,
}

impl PaidLoad {
    pub fn expected_requests(&self) -> usize {
        (self.rate * self.duration.as_secs_f64()).ceil() as usize
    }
}

/// What the harness shares across workloads.
pub struct Harness {
    pub ep: Endpoints,
    pub key: Arc<IssuerKey>,
    pub price: ModelPrice,
    pub accounts: Vec<Account>,
    pool: Mutex<Vec<Credential>>,
    /// The size every credential is issued at: the largest hold in the mix.
    pub credential_credits: u128,
    /// Issuances kept for a retry under the same idempotency key.
    replays: Mutex<Vec<(usize, PendingIssuance)>>,
    /// Issuances made so far: each goes to the next account in turn, so the
    /// funding of each covers its share.
    issued: std::sync::atomic::AtomicUsize,
}

/// Account service results.
#[derive(Default)]
pub struct AccountStats {
    pub register: Latencies,
    pub register_outcomes: Tally,
    /// Required documents accepted at registration, over all accounts.
    pub terms_accepted: u64,
    pub authorize: Latencies,
    pub authorize_outcomes: Tally,
    pub sign: Latencies,
    pub sign_outcomes: Tally,
    pub replay: Latencies,
    pub replay_outcomes: Tally,
    pub recover: Latencies,
    pub recover_outcomes: Tally,
}

/// One class's results.
#[derive(Default)]
pub struct ClassStats {
    pub outcomes: Tally,
    pub head: Latencies,
    pub first_content: Latencies,
    pub total: Latencies,
    pub completed: u64,
    pub retry_after: u64,
}

/// A spend kept until it is settled.
struct SpendRecord {
    spend: Spend,
    refunds: Option<serde_json::Value>,
    completed: bool,
    outcome: Outcome,
}

/// One paid phase's results.
#[derive(Default)]
pub struct PaidStats {
    pub classes: BTreeMap<&'static str, ClassStats>,
    pub dropped: u64,
    pub no_credential: u64,
    spends: Vec<SpendRecord>,
}

impl PaidStats {
    fn merge_record(&mut self, class: &'static str, answer: &Answer) {
        let c = self.classes.entry(class).or_default();
        c.outcomes.add(answer.outcome.unwrap_or(Outcome::Transport));
        if let Some(h) = answer.head {
            c.head.record(h);
        }
        if let Some(f) = answer.first_content {
            c.first_content.record(f);
        }
        c.total.record(answer.total);
        c.completed += u64::from(answer.completed);
        c.retry_after += u64::from(answer.retry_after);
    }

    pub fn requests(&self) -> u64 {
        self.classes.values().map(|c| c.outcomes.total()).sum()
    }
}

/// How every spend of a run ended.
#[derive(Default, Debug)]
pub struct Settlement {
    pub spends: u64,
    /// Settled by the refunds the answer carried.
    pub in_band: u64,
    /// Settled by recovery: the stored final refund, or the refund of a
    /// spend the gateway never recorded.
    pub recovered: u64,
    /// No final refund by the end, by the last recovery answer.
    pub unresolved: Tally,
    pub charged: u128,
    /// Charged the request fee or less.
    pub fee_only: u64,
    /// Charged past the fee without a complete answer.
    pub beyond_fee_incomplete: u64,
    /// Charged the whole hold without a complete answer.
    pub whole_hold_incomplete: u64,
    /// The answers of the spends charged past the fee without a complete
    /// answer, and how they settled.
    pub incomplete_causes: Tally,
    pub recovery_latency: Latencies,
}

fn text(bytes: usize) -> String {
    const WORDS: &str =
        "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor ";
    WORDS.repeat(bytes / WORDS.len() + 1)[..bytes].to_string()
}

fn input(prompt_bytes: usize) -> Vec<Item> {
    let message = |role, text: String| Item::Message {
        role,
        content: text.into(),
        phase: None,
        status: None,
        tokens: None,
    };
    vec![
        message(Role::System, "You are a load test.".to_string()),
        message(Role::User, text(prompt_bytes)),
    ]
}

/// A uniform draw in `(0, 1]`.
fn unit() -> f64 {
    ((OsRng.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
}

impl Harness {
    /// Read the model and key, register `accounts` accounts (a burst, timed),
    /// and fund each.
    pub async fn new(
        stack: &Stack,
        accounts: usize,
        concurrency: usize,
        classes: &[Class],
        stats: &mut AccountStats,
    ) -> Result<Self, Error> {
        let ep = Endpoints::new(&stack.gateway.base_url, &stack.accounts.base_url);
        let price = ep.model(MODEL_TAG).await?;
        let key = Arc::new(ep.issuer_key().await?);
        let credential_credits = classes
            .iter()
            .filter_map(|c| price.hold(&input(c.prompt_bytes), c.max_output_tokens))
            .max()
            .ok_or("the mix has no priced class")?;
        let registered = register(&ep, accounts, concurrency, stats).await;
        if registered.is_empty() {
            return Err("no account could be registered".into());
        }
        Ok(Self {
            ep,
            key,
            price,
            accounts: registered,
            pool: Mutex::default(),
            credential_credits,
            replays: Mutex::default(),
            issued: Default::default(),
        })
    }

    /// Fund every account for `credentials` credentials in all.
    pub async fn fund(&self, stack: &Stack, credentials: usize) -> Result<(), Error> {
        let mut client = stack.db.connect().await?;
        let each = (credentials / self.accounts.len() + 2) as u128 * self.credential_credits;
        for account in &self.accounts {
            stack
                .db
                .fund(&mut client, &account.id, i64::try_from(each)?)
                .await?;
        }
        Ok(())
    }

    /// Issue `count` credentials, `concurrency` at once, across the accounts.
    pub async fn issue(
        self: &Arc<Self>,
        count: usize,
        concurrency: usize,
        stats: &mut AccountStats,
    ) {
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut tasks = JoinSet::new();
        for _ in 0..concurrency.max(1) {
            let (h, next) = (self.clone(), next.clone());
            tasks.spawn(async move {
                let mut local = AccountStats::default();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= count {
                        break;
                    }
                    let account = h.issued.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                        % h.accounts.len();
                    let pending = PendingIssuance::new(&h.key, h.credential_credits);
                    let issued = h.ep.issue(&h.accounts[account], &h.key, &pending).await;
                    local.authorize_outcomes.add(issued.authorize.0);
                    local.authorize.record(issued.authorize.1);
                    if let Some((outcome, took)) = issued.sign {
                        local.sign_outcomes.add(outcome);
                        local.sign.record(took);
                    }
                    if let Some(credential) = issued.credential {
                        h.pool.lock().unwrap().push(credential);
                        let mut replays = h.replays.lock().unwrap();
                        if replays.len() < 64 {
                            replays.push((account, pending));
                        }
                    }
                }
                local
            });
        }
        while let Some(Ok(local)) = tasks.join_next().await {
            stats.authorize.extend(&local.authorize);
            stats.authorize_outcomes.merge(&local.authorize_outcomes);
            stats.sign.extend(&local.sign);
            stats.sign_outcomes.merge(&local.sign_outcomes);
        }
    }

    pub fn credentials(&self) -> usize {
        self.pool.lock().unwrap().len()
    }

    fn take_credential(&self) -> Option<Credential> {
        self.pool.lock().unwrap().pop()
    }

    /// Ask again for issuances already paid for: the account service's
    /// stored lookup, then the gateway's signature.
    pub async fn replay_issuances(&self, stats: &mut AccountStats) {
        let replays = std::mem::take(&mut *self.replays.lock().unwrap());
        for (account, pending) in &replays {
            let issued = self
                .ep
                .issue(&self.accounts[*account], &self.key, pending)
                .await;
            stats.replay_outcomes.add(issued.authorize.0);
            stats.replay.record(issued.authorize.1);
        }
    }

    /// One paid request of `class`, its spend kept for settlement.
    async fn paid_request(
        &self,
        class: Class,
        limit: Duration,
    ) -> Result<(Answer, Option<SpendRecord>), ()> {
        let input = input(class.prompt_bytes);
        let hold = self.price.hold(&input, class.max_output_tokens).ok_or(())?;
        let credential = self.take_credential().ok_or(())?;
        let key = self.key.clone();
        let spend = tokio::task::spawn_blocking(move || Spend::new(credential, &key, hold))
            .await
            .map_err(|_| ())?
            .map_err(|_| ())?;
        let body = request_body(
            MODEL_TAG,
            &input,
            class.max_output_tokens,
            spend.member.clone(),
        );
        let answer = self.ep.ask(body, class.reader, limit).await;
        let record = SpendRecord {
            refunds: answer.refunds.clone(),
            completed: answer.completed,
            outcome: answer.outcome.unwrap_or(Outcome::Transport),
            spend,
        };
        Ok((answer, Some(record)))
    }

    /// Run `load`, then return its results (spends still unsettled).
    pub async fn paid(self: &Arc<Self>, load: &PaidLoad) -> PaidStats {
        let stats = Arc::new(Mutex::new(PaidStats::default()));
        let total_weight: u32 = load.classes.iter().map(|c| c.weight).sum();
        let in_flight = Arc::new(tokio::sync::Semaphore::new(load.max_in_flight));
        let mut tasks = JoinSet::new();
        let started = Instant::now();
        let mut next = Duration::ZERO;
        while next < load.duration {
            tokio::time::sleep_until((started + next).into()).await;
            next += Duration::from_secs_f64(-unit().ln() / load.rate);
            let mut pick = (OsRng.next_u32() % total_weight.max(1)) as i64;
            let class = *load
                .classes
                .iter()
                .find(|c| {
                    pick -= i64::from(c.weight);
                    pick < 0
                })
                .unwrap_or(&load.classes[0]);
            let Ok(permit) = in_flight.clone().try_acquire_owned() else {
                stats.lock().unwrap().dropped += 1;
                continue;
            };
            let (h, stats, limit) = (self.clone(), stats.clone(), load.limit);
            tasks.spawn(async move {
                let _permit = permit;
                match h.paid_request(class, limit).await {
                    Ok((answer, record)) => {
                        let mut s = stats.lock().unwrap();
                        s.merge_record(class.name, &answer);
                        s.spends.extend(record);
                    }
                    Err(()) => stats.lock().unwrap().no_credential += 1,
                }
            });
        }
        while tasks.join_next().await.is_some() {}
        Arc::try_unwrap(stats)
            .ok()
            .map(|m| m.into_inner().unwrap())
            .unwrap_or_default()
    }

    /// Settle every spend in `stats`: by its answer's refunds, or by asking
    /// recovery until its refund is final or `limit` passes.
    pub async fn settle(self: &Arc<Self>, stats: &mut PaidStats, limit: Duration) -> Settlement {
        let records = std::mem::take(&mut stats.spends);
        let settlement = Arc::new(Mutex::new(Settlement::default()));
        let queue = Arc::new(Mutex::new(records));
        let mut tasks = JoinSet::new();
        for _ in 0..16 {
            let (h, queue, settlement) = (self.clone(), queue.clone(), settlement.clone());
            tasks.spawn(async move {
                loop {
                    let Some(record) = queue.lock().unwrap().pop() else {
                        break;
                    };
                    let (charged, how) = h.settle_one(&record, limit).await;
                    let mut s = settlement.lock().unwrap();
                    s.spends += 1;
                    match (charged, how) {
                        (Some(charged), Ok(Some(took))) => {
                            s.recovered += 1;
                            s.recovery_latency.record(took);
                            s.account(charged, &record, "by recovery");
                        }
                        (Some(charged), Ok(None)) => {
                            s.in_band += 1;
                            s.account(charged, &record, "in band");
                        }
                        (_, Err(last)) => s.unresolved.add(last),
                        (None, Ok(_)) => s.unresolved.add("unreadable refund"),
                    }
                }
            });
        }
        while tasks.join_next().await.is_some() {}
        Arc::try_unwrap(settlement)
            .ok()
            .map(|m| m.into_inner().unwrap())
            .unwrap_or_default()
    }

    /// The charge of one spend, and how it settled: `Ok(None)` in band,
    /// `Ok(Some(took))` by recovery, `Err(last outcome)` not at all.
    async fn settle_one(
        &self,
        record: &SpendRecord,
        limit: Duration,
    ) -> (Option<u128>, Result<Option<Duration>, String>) {
        if let Some(refund) = record.refunds.as_ref().and_then(|r| r.get(0)) {
            return (record.spend.charged(refund, &self.key).ok(), Ok(None));
        }
        let started = Instant::now();
        let mut last = String::from("not asked");
        while started.elapsed() < limit {
            match self.ep.recover(&record.spend.member).await {
                Ok(Some(refund)) => {
                    return (
                        record.spend.charged(&refund, &self.key).ok(),
                        Ok(Some(started.elapsed())),
                    );
                }
                Ok(None) => last = "provisional".into(),
                Err(outcome) => last = outcome.to_string(),
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        (None, Err(last))
    }

    /// Ask recovery again for spends already settled: the stored-refund
    /// lookup, `concurrency` at once.
    pub async fn recovery_lookups(
        self: &Arc<Self>,
        count: usize,
        concurrency: usize,
        stats: &mut AccountStats,
    ) -> Settlement {
        // Spends to look up: short requests made for the purpose.
        let class = Class {
            name: "lookup",
            weight: 1,
            prompt_bytes: 256,
            max_output_tokens: 4,
            reader: Reader::Fast,
        };
        let mut records = Vec::new();
        for _ in 0..count {
            if let Ok((_, Some(record))) = self.paid_request(class, Duration::from_secs(60)).await {
                records.push(record);
            }
        }
        let records = Arc::new(records);
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut tasks = JoinSet::new();
        for _ in 0..concurrency.max(1) {
            let (h, records, next) = (self.clone(), records.clone(), next.clone());
            tasks.spawn(async move {
                let mut local = AccountStats::default();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(record) = records.get(i) else { break };
                    let started = Instant::now();
                    let outcome = match h.ep.recover(&record.spend.member).await {
                        Ok(Some(_)) => Outcome::Status(200),
                        Ok(None) => Outcome::Status(299),
                        Err(o) => o,
                    };
                    local.recover.record(started.elapsed());
                    local.recover_outcomes.add(outcome);
                }
                local
            });
        }
        while let Some(Ok(local)) = tasks.join_next().await {
            stats.recover.extend(&local.recover);
            stats.recover_outcomes.merge(&local.recover_outcomes);
        }
        let mut paid = PaidStats {
            spends: Arc::try_unwrap(records).ok().unwrap_or_default(),
            ..Default::default()
        };
        self.settle(&mut paid, Duration::from_secs(30)).await
    }
}

impl Settlement {
    fn account(&mut self, charged: u128, record: &SpendRecord, how: &str) {
        self.charged += charged;
        let fee = u128::from(eidola_common::pricing::REQUEST_FEE_CREDITS);
        if charged <= fee {
            self.fee_only += 1;
        } else if !record.completed {
            self.beyond_fee_incomplete += 1;
            self.incomplete_causes
                .add(format!("{}, settled {how}", record.outcome));
            if charged >= record.spend.hold {
                self.whole_hold_incomplete += 1;
            }
        }
    }

    pub fn merge(&mut self, other: Settlement) {
        self.spends += other.spends;
        self.in_band += other.in_band;
        self.recovered += other.recovered;
        self.unresolved.merge(&other.unresolved);
        self.charged += other.charged;
        self.fee_only += other.fee_only;
        self.beyond_fee_incomplete += other.beyond_fee_incomplete;
        self.whole_hold_incomplete += other.whole_hold_incomplete;
        self.incomplete_causes.merge(&other.incomplete_causes);
        self.recovery_latency.extend(&other.recovery_latency);
    }
}

async fn register(
    ep: &Endpoints,
    count: usize,
    concurrency: usize,
    stats: &mut AccountStats,
) -> Vec<Account> {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut tasks = JoinSet::new();
    for _ in 0..concurrency.max(1) {
        let (ep, next) = (ep.clone(), next.clone());
        tasks.spawn(async move {
            let mut out = (Vec::new(), Latencies::default(), Tally::default(), 0);
            while next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < count {
                let started = Instant::now();
                let (outcome, account, accepted) = ep.register().await;
                out.1.record(started.elapsed());
                out.2.add(outcome);
                out.0.extend(account);
                out.3 += accepted as u64;
            }
            out
        });
    }
    let mut accounts = Vec::new();
    while let Some(Ok((a, l, t, accepted))) = tasks.join_next().await {
        accounts.extend(a);
        stats.register.extend(&l);
        stats.register_outcomes.merge(&t);
        stats.terms_accepted += accepted;
    }
    accounts
}

/// Results of the unauthenticated workloads.
#[derive(Default)]
pub struct AbuseStats {
    pub junk: Tally,
    pub junk_latency: Latencies,
    pub junk_retry_after: u64,
    pub oversized: Tally,
    pub slow_small: Tally,
    pub slow_small_latency: Latencies,
    pub slow_large: Tally,
    pub slow_large_latency: Latencies,
    pub slow_retry_after: u64,
}

/// What an unauthenticated workload sends.
#[derive(Clone, Debug)]
pub struct AbuseLoad {
    /// Junk proofs in all, and at once.
    pub junk: usize,
    pub junk_concurrency: usize,
    /// Bodies declaring more than the gateway reads.
    pub oversized: usize,
    /// Small bodies trickled, and large ones (past the ungated size, so each
    /// counts against the large bodies' budget).
    pub slow_small: usize,
    pub slow_large: usize,
    /// Bytes a second each slow body is trickled at.
    pub trickle: u32,
    /// How often a slow body sends: each send is one small TCP segment, so
    /// this sets how many pieces the body arrives in.
    pub trickle_interval: Duration,
    /// The longest a slow body is kept up.
    pub slow_limit: Duration,
}

/// Read an HTTP response head from `stream`; its status and whether it
/// carries `Retry-After`.
async fn read_head(stream: &mut tokio::net::tcp::OwnedReadHalf) -> Option<(u16, bool)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..end]).to_ascii_lowercase();
            let status = head.split_whitespace().nth(1)?.parse().ok()?;
            return Some((status, head.contains("\nretry-after:")));
        }
    }
}

/// Declare `declared` bytes and trickle them at `rate` bytes a second, a
/// send each `step`, until the gateway answers or `limit` passes.
async fn slow_body(
    addr: SocketAddr,
    declared: usize,
    (rate, step): (u32, Duration),
    limit: Duration,
) -> (Outcome, bool, Duration) {
    let started = Instant::now();
    let Ok(stream) = tokio::net::TcpStream::connect(addr).await else {
        return (Outcome::Transport, false, started.elapsed());
    };
    let (mut read, mut write) = stream.into_split();
    let head = format!(
        "POST {ROUTE} HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\ncontent-length: {declared}\r\n\r\n"
    );
    if write.write_all(head.as_bytes()).await.is_err() {
        return (Outcome::Transport, false, started.elapsed());
    }
    let trickle = async move {
        let per_step = ((f64::from(rate) * step.as_secs_f64()) as usize).max(1);
        let mut sent = 0;
        while sent < declared {
            let n = per_step.min(declared - sent);
            if write.write_all(&vec![b' '; n]).await.is_err() {
                break;
            }
            sent += n;
            tokio::time::sleep(step).await;
        }
        std::future::pending::<()>().await;
    };
    tokio::select! {
        head = read_head(&mut read) => match head {
            Some((status, retry_after)) => (Outcome::Status(status), retry_after, started.elapsed()),
            None => (Outcome::Transport, false, started.elapsed()),
        },
        () = trickle => unreachable!(),
        () = tokio::time::sleep(limit) => (Outcome::Transport, false, started.elapsed()),
    }
}

/// Declare more than the gateway reads, and send nothing more.
async fn oversized(addr: SocketAddr) -> Outcome {
    let Ok(stream) = tokio::net::TcpStream::connect(addr).await else {
        return Outcome::Transport;
    };
    let (mut read, mut write) = stream.into_split();
    let declared = eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES + 1;
    let head = format!(
        "POST {ROUTE} HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\ncontent-length: {declared}\r\n\r\n"
    );
    if write.write_all(head.as_bytes()).await.is_err() {
        return Outcome::Transport;
    }
    match tokio::time::timeout(Duration::from_secs(30), read_head(&mut read)).await {
        Ok(Some((status, _))) => Outcome::Status(status),
        _ => Outcome::Transport,
    }
}

impl Harness {
    /// The unauthenticated workloads, all at once.
    pub async fn abuse(self: &Arc<Self>, gateway: SocketAddr, load: &AbuseLoad) -> AbuseStats {
        let stats = Arc::new(Mutex::new(AbuseStats::default()));
        let mut tasks = JoinSet::new();

        // Junk proofs: a real key, the right hold, one proof byte changed.
        let class_bytes = 2048;
        let input = input(class_bytes);
        let junk = self.price.hold(&input, 32).and_then(|hold| {
            let credential = self.take_credential()?;
            Spend::new(credential, &self.key, hold).ok()
        });
        if let Some(junk) = junk {
            let body = Arc::new(request_body(MODEL_TAG, &input, 32, junk.corrupted_member()));
            let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            for _ in 0..load.junk_concurrency.max(1) {
                let (ep, body, next, stats, count) = (
                    self.ep.clone(),
                    body.clone(),
                    next.clone(),
                    stats.clone(),
                    load.junk,
                );
                tasks.spawn(async move {
                    while next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < count {
                        let answer = ep
                            .ask((*body).clone(), Reader::Fast, Duration::from_secs(30))
                            .await;
                        let mut s = stats.lock().unwrap();
                        s.junk.add(answer.outcome.unwrap_or(Outcome::Transport));
                        s.junk_latency.record(answer.total);
                        s.junk_retry_after += u64::from(answer.retry_after);
                    }
                });
            }
        }
        for _ in 0..load.oversized {
            let stats = stats.clone();
            tasks.spawn(async move {
                let outcome = oversized(gateway).await;
                stats.lock().unwrap().oversized.add(outcome);
            });
        }
        let large = eidola_common::engine_protocol::GATEWAY_MAX_REQUEST_BODY_BYTES / 6;
        for (count, declared, large_body) in [
            (load.slow_small, 64 * 1024, false),
            (load.slow_large, large, true),
        ] {
            for _ in 0..count {
                let (stats, rate, limit) = (
                    stats.clone(),
                    (load.trickle, load.trickle_interval),
                    load.slow_limit,
                );
                tasks.spawn(async move {
                    let (outcome, retry_after, took) =
                        slow_body(gateway, declared, rate, limit).await;
                    let mut s = stats.lock().unwrap();
                    s.slow_retry_after += u64::from(retry_after);
                    if large_body {
                        s.slow_large.add(outcome);
                        s.slow_large_latency.record(took);
                    } else {
                        s.slow_small.add(outcome);
                        s.slow_small_latency.record(took);
                    }
                });
            }
        }
        while tasks.join_next().await.is_some() {}
        Arc::try_unwrap(stats)
            .ok()
            .map(|m| m.into_inner().unwrap())
            .unwrap_or_default()
    }
}

/// Readiness over a window: samples, and how many were ready.
#[derive(Clone, Copy, Debug, Default)]
pub struct Readiness {
    pub samples: u64,
    pub gateway_ready: u64,
    pub accounts_ready: u64,
    /// From the window's start to the gateway's first not-ready answer, and
    /// to its first ready one after that.
    pub gateway_down_after: Option<Duration>,
    pub gateway_up_after: Option<Duration>,
}

/// Polls both servers' readiness, `period` apart, into the current window.
pub struct ReadinessProbe {
    current: Arc<Mutex<(Instant, Readiness)>>,
    task: tokio::task::JoinHandle<()>,
}

impl ReadinessProbe {
    pub fn start(ep: &Endpoints, period: Duration) -> Self {
        let current = Arc::new(Mutex::new((Instant::now(), Readiness::default())));
        let (ep, window) = (ep.clone(), current.clone());
        let task = tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()
                .expect("an HTTP client");
            let ready = |url: String| {
                let client = client.clone();
                async move {
                    client
                        .get(url)
                        .send()
                        .await
                        .is_ok_and(|r| r.status().is_success())
                }
            };
            loop {
                let (g, a) = tokio::join!(
                    ready(format!("{}/health/ready", ep.gateway)),
                    ready(format!("{}/health/ready", ep.accounts))
                );
                {
                    let mut w = window.lock().unwrap();
                    let since = w.0.elapsed();
                    let r = &mut w.1;
                    r.samples += 1;
                    r.gateway_ready += u64::from(g);
                    r.accounts_ready += u64::from(a);
                    if !g && r.gateway_down_after.is_none() {
                        r.gateway_down_after = Some(since);
                    }
                    if g && r.gateway_down_after.is_some() && r.gateway_up_after.is_none() {
                        r.gateway_up_after = Some(since);
                    }
                }
                tokio::time::sleep(period).await;
            }
        });
        Self { current, task }
    }

    /// End the current window and start another.
    pub fn next_window(&self) -> Readiness {
        let mut w = self.current.lock().unwrap();
        let done = w.1;
        *w = (Instant::now(), Readiness::default());
        done
    }
}

impl Drop for ReadinessProbe {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// One window of a degraded-database run.
#[derive(Clone, Copy, Debug)]
pub struct DegradedPhase {
    pub name: &'static str,
    pub fault: Fault,
    pub duration: Duration,
    /// Paid arrivals a second during the window.
    pub rate: f64,
    /// Issuances attempted during the window.
    pub issuances: usize,
}

/// One window's results.
pub struct PhaseResult {
    pub phase: DegradedPhase,
    pub paid: PaidStats,
    pub accounts: AccountStats,
    pub readiness: Readiness,
    pub rss_peak_kib: u64,
    /// Filled in once every phase is over.
    pub settlement: Settlement,
}

impl Harness {
    /// Run each phase in turn under its fault, a paid load and issuances
    /// beside it, readiness polled throughout. Spends are left for
    /// settlement.
    pub async fn degraded(
        self: &Arc<Self>,
        stack: &Stack,
        phases: &[DegradedPhase],
        classes: &[Class],
        limit: Duration,
    ) -> Vec<PhaseResult> {
        // Faults change on a timetable: a phase's requests that outlast it
        // (held by a partition, say) finish, or time out, in later phases.
        let probe = ReadinessProbe::start(&self.ep, Duration::from_millis(200));
        let mut running = Vec::new();
        for phase in phases {
            stack.proxy.set(phase.fault);
            stack.gateway_memory.reset_peak();
            probe.next_window();
            let load = PaidLoad {
                rate: phase.rate,
                duration: phase.duration,
                classes: classes.to_vec(),
                limit,
                max_in_flight: 512,
            };
            let (h, issuances) = (self.clone(), phase.issuances);
            let task = tokio::spawn(async move {
                let mut accounts = AccountStats::default();
                let (paid, ()) = tokio::join!(h.paid(&load), async {
                    h.issue(issuances, 2, &mut accounts).await;
                });
                (paid, accounts)
            });
            tokio::time::sleep(phase.duration).await;
            eprintln!("==> degraded database: {} done", phase.name);
            running.push((
                *phase,
                probe.next_window(),
                stack.gateway_memory.read().0,
                task,
            ));
        }
        stack.proxy.set(Fault::None);
        let mut results = Vec::new();
        for (phase, readiness, rss_peak_kib, task) in running {
            let (paid, accounts) = task.await.unwrap_or_default();
            results.push(PhaseResult {
                phase,
                paid,
                accounts,
                readiness,
                rss_peak_kib,
                settlement: Settlement::default(),
            });
        }
        results
    }
}
