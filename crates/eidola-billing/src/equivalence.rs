//! The queries that replaced the schema's functions, held to those functions
//! as v0.1.0 released them (`eidola_schema::ANCHOR`, frozen, so these tests
//! outlive the functions' removal from the schema). Each runs beside its
//! function on the same seeded data, and the two must leave the same state
//! and answer the same. Needs `BILLING_TEST_DATABASE_URL`, a disposable
//! database; each test works in schemas of its own.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::time::Duration;

use deadpool_postgres::{Manager, Pool, Transaction};
use uuid::Uuid;

use crate::issuance::{self, IssuanceKeyState};

/// The anchor's functions these tests compare with.
const REFERENCE_FUNCTIONS: [&str; 5] = [
    "billing_collect_debt",
    "billing_set_dispute_target",
    "billing_refresh_charge",
    "resolve_issuance_key",
    "prune_expired_issuances",
];

/// A function's `CREATE` statement, exactly as the anchor has it.
fn reference_function(name: &str) -> &'static str {
    let sql = eidola_schema::ANCHOR;
    let at = sql
        .find(&format!("FUNCTION {name}("))
        .unwrap_or_else(|| panic!("the anchor defines {name}"));
    let start = sql[..at].rfind("CREATE").unwrap();
    let body = start + sql[start..].find("$$").unwrap() + 2;
    let end = body + sql[body..].find("$$;").unwrap() + 3;
    &sql[start..end]
}

struct Db {
    pool: Pool,
    root: tokio_postgres::Client,
    schema: String,
    reference: String,
}

impl Db {
    /// A fresh `schema.sql` in a schema of its own, which the pool's
    /// connections use, and the anchor's functions in another, which nothing
    /// reaches unless it names it.
    async fn new() -> Self {
        let url = std::env::var("BILLING_TEST_DATABASE_URL")
            .expect("BILLING_TEST_DATABASE_URL must name a disposable PostgreSQL database");
        let tls =
            crate::connection::tls_connector(std::env::var("DATABASE_SSL_CERT").ok().as_deref())
                .unwrap();
        let (root, connection) = crate::connection::parse_database_url(&url)
            .unwrap()
            .connect(tls.clone())
            .await
            .unwrap();
        tokio::spawn(async move { connection.await.unwrap() });
        let id = Uuid::new_v4().simple();
        let (schema, reference) = (format!("billing_eq_{id}"), format!("billing_ref_{id}"));
        root.batch_execute(&format!(
            "CREATE SCHEMA {schema}; CREATE SCHEMA {reference}; SET search_path TO {schema}"
        ))
        .await
        .unwrap();
        root.batch_execute(eidola_schema::SCHEMA).await.unwrap();
        root.batch_execute(&format!("SET search_path TO {reference}"))
            .await
            .unwrap();
        for name in REFERENCE_FUNCTIONS {
            root.batch_execute(reference_function(name)).await.unwrap();
        }
        root.batch_execute(&format!("SET search_path TO {schema}"))
            .await
            .unwrap();
        let mut config = crate::connection::parse_database_url(&url).unwrap();
        config.options(format!("-c search_path={schema}"));
        let pool = Pool::builder(Manager::new(config, tls))
            .max_size(4)
            .build()
            .unwrap();
        Self {
            pool,
            root,
            schema,
            reference,
        }
    }

    /// Within `tx`, resolve names first among the anchor's functions, so that
    /// a reference function's own calls reach the anchor's too.
    async fn use_reference(&self, tx: &Transaction<'_>) {
        tx.batch_execute(&format!(
            "SET LOCAL search_path TO {}, {}",
            self.reference, self.schema
        ))
        .await
        .unwrap();
    }

    async fn finish(self) {
        self.pool.close();
        self.root
            .batch_execute(&format!(
                "DROP SCHEMA {} CASCADE; DROP SCHEMA {} CASCADE",
                self.schema, self.reference
            ))
            .await
            .unwrap();
    }
}

/// SplitMix64: a seeded sequence, so a failing case replays.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `[lo, hi]`.
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
    fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[(self.next() % of.len() as u64) as usize]
    }
}

const DISPUTE_STATUSES: [&str; 7] = [
    "needs_response",
    "under_review",
    "lost",
    "won",
    "warning_needs_response",
    "warning_under_review",
    "warning_closed",
];

/// One seeded account's purchases and disputes (with their amounts).
struct Seeded {
    account: Uuid,
    purchases: Vec<String>,
    disputes: Vec<(String, i64)>,
}

/// Seeds one account with what billing records: paid and free purchases,
/// some expired, some partly spent; refunds in and outside Stripe; and
/// disputes in every status, with targets and debts (fractional ones too)
/// and the clawbacks they already took, partly reversed. Ledger times are
/// distinct, so every ordering the procedures read is decided by the data.
async fn seed(db: &Db, rng: &mut Rng) -> Seeded {
    let c = db.pool.get().await.unwrap();
    let account = Uuid::new_v4();
    let state = rng.pick(&["open", "open", "open", "closing", "closed"]);
    c.execute(
        "INSERT INTO account (id, secret_hash, billing_state, billing_close_requested_at) \
         VALUES ($1, 'seeded', $2, CASE WHEN $2 = 'open' THEN NULL \
                                       ELSE now() - make_interval(days => $3) END)",
        &[&account, &state, &(rng.range(0, 30) as i32)],
    )
    .await
    .unwrap();
    if rng.chance(30) {
        c.execute(
            "INSERT INTO credit_ledger (account_id, delta, reason) \
             VALUES ($1, $2, 'manual_adjustment')",
            &[&account, &rng.range(1, 500)],
        )
        .await
        .unwrap();
    }
    let mut purchases = Vec::new();
    // Paid purchases: id, paid, credits.
    let mut paid_purchases: Vec<(String, i64, i64)> = Vec::new();
    let mut disputes = Vec::new();
    let mut tick = 0_f64;
    for _ in 0..rng.range(1, 4) {
        let id = format!("pur_{}", Uuid::new_v4().simple());
        let operation = Uuid::new_v4();
        let currency = if rng.chance(80) { "usd" } else { "eur" };
        let paid = if rng.chance(25) {
            0
        } else {
            rng.range(1, 2000)
        };
        let credits = rng.range(1, 3000);
        let bought = rng.range(3_600, 40 * 86_400) as f64;
        let lasts = rng.range(3_600, 60 * 86_400) as f64;
        c.execute(
            "INSERT INTO billing_operation (id, account_id, kind, reason) \
             VALUES ($1, $2, 'purchase', 'seeded')",
            &[&operation, &account],
        )
        .await
        .unwrap();
        c.execute(
            "INSERT INTO billing_purchase (id, account_id, operation_id, charge_id, currency, \
             paid_minor, credits, purchased_at, expires_at, kind) \
             VALUES ($1, $2, $3, CASE WHEN $5::BIGINT > 0 THEN 'ch_' || $1 END, $4, $5, $6, \
                     now() - make_interval(secs => $7), \
                     now() - make_interval(secs => $7) + make_interval(secs => $8), 'purchase')",
            &[
                &id, &account, &operation, &currency, &paid, &credits, &bought, &lasts,
            ],
        )
        .await
        .unwrap();
        tick += 1.0;
        c.execute(
            "INSERT INTO credit_ledger (account_id, delta, reason, purchase_id, \
             billing_operation_id, expires_at, created_at) \
             SELECT account_id, credits, 'purchase', id, operation_id, expires_at, \
                    purchased_at + make_interval(secs => $2) \
             FROM billing_purchase WHERE id = $1",
            &[&id, &tick],
        )
        .await
        .unwrap();
        for _ in 0..rng.range(0, 2) {
            tick += 1.0;
            c.execute(
                "INSERT INTO credit_ledger (account_id, delta, reason, purchase_id, expires_at, \
                 created_at) \
                 SELECT account_id, -$2::BIGINT, 'manual_adjustment', id, expires_at, \
                        purchased_at + make_interval(secs => $3) \
                 FROM billing_purchase WHERE id = $1",
                &[&id, &rng.range(1, credits.max(2) / 2), &tick],
            )
            .await
            .unwrap();
        }
        if paid > 0 {
            if rng.chance(30) {
                c.execute(
                    "INSERT INTO billing_refund_observation (id, account_id, charge_id, \
                     amount_minor, currency, status) VALUES ($1, $2, 'ch_' || $3, $4, $5, $6)",
                    &[
                        &format!("re_{}", Uuid::new_v4().simple()),
                        &account,
                        &id,
                        &rng.range(1, paid),
                        &currency,
                        &rng.pick(&["succeeded", "succeeded", "pending", "failed"]),
                    ],
                )
                .await
                .unwrap();
            }
            if rng.chance(15) {
                let refund = Uuid::new_v4();
                c.execute(
                    "INSERT INTO billing_operation (id, account_id, kind, reason) \
                     VALUES ($1, $2, 'refund', 'seeded')",
                    &[&refund, &account],
                )
                .await
                .unwrap();
                c.execute(
                    "INSERT INTO billing_refund_operation (id, purchase_id, credits, \
                     amount_minor, state) VALUES ($1, $2, 0, $3, 'succeeded')",
                    &[&refund, &id, &rng.range(1, paid)],
                )
                .await
                .unwrap();
                c.execute(
                    "INSERT INTO billing_external_refund (operation_id, reference) VALUES ($1, $2)",
                    &[&refund, &format!("wire_{}", refund.simple())],
                )
                .await
                .unwrap();
            }
            paid_purchases.push((id.clone(), paid, credits));
        }
        purchases.push(id);
    }
    for (purchase, paid, _) in paid_purchases.clone() {
        for _ in 0..rng.range(0, 2) {
            let id = format!("dp_{}", Uuid::new_v4().simple());
            let operation = Uuid::new_v4();
            let amount = rng.range(1, paid);
            // Targets and debts as the procedures leave them: whole, or with
            // a fraction of a minor unit from a lot's price.
            let target = match rng.range(0, 2) {
                0 => "0".to_string(),
                1 => rng.range(1, amount).to_string(),
                _ => format!("{}::NUMERIC / 7", rng.range(1, amount * 7)),
            };
            let debt = if rng.chance(50) {
                "0".to_string()
            } else {
                format!("{}::NUMERIC / 3", rng.range(1, amount * 3))
            };
            c.execute(
                "INSERT INTO billing_operation (id, account_id, kind, reason) \
                 VALUES ($1, $2, 'dispute', 'seeded')",
                &[&operation, &account],
            )
            .await
            .unwrap();
            c.execute(
                &format!(
                    "INSERT INTO billing_dispute (id, purchase_id, operation_id, amount_minor, \
                     status, target_minor, debt_minor) \
                     VALUES ($1, $2, $3, $4, $5, {target}, {debt})"
                ),
                &[
                    &id,
                    &purchase,
                    &operation,
                    &amount,
                    &rng.pick(&DISPUTE_STATUSES),
                ],
            )
            .await
            .unwrap();
            if target != "0" {
                for _ in 0..rng.range(0, 3) {
                    let (lot, lot_paid, lot_credits) =
                        &paid_purchases[rng.range(0, paid_purchases.len() as i64 - 1) as usize];
                    let taken = rng.range(1, 200);
                    let restored = rng.range(0, taken);
                    tick += 1.0;
                    let ledger: Uuid = c
                        .query_one(
                            "INSERT INTO credit_ledger (account_id, delta, reason, purchase_id, \
                             billing_operation_id, expires_at, created_at) \
                             SELECT $1, -$2::BIGINT, 'dispute_clawback', id, $3, expires_at, \
                                    purchased_at + make_interval(secs => $4) \
                             FROM billing_purchase WHERE id = $5 RETURNING id",
                            &[&account, &taken, &operation, &tick, lot],
                        )
                        .await
                        .unwrap()
                        .get(0);
                    c.execute(
                        "INSERT INTO billing_dispute_effect (ledger_id, dispute_id, purchase_id, \
                         credits, restored_credits, cash_minor) \
                         VALUES ($1, $2, $3, $4, $5, $4::BIGINT::NUMERIC * $6::BIGINT / $7::BIGINT)",
                        &[&ledger, &id, lot, &taken, &restored, lot_paid, lot_credits],
                    )
                    .await
                    .unwrap();
                }
            }
            disputes.push((id, amount));
        }
    }
    Seeded {
        account,
        purchases,
        disputes,
    }
}

/// A ledger entry: its name (its id, or `newN` for the Nth entry added),
/// delta, reason, expiry, purchase and operation.
type Entry = (
    String,
    i64,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
);

/// What a procedure leaves for an account: its ledger in order; its
/// disputes' targets and debts as `NUMERIC` text, scale included; and their
/// allocations.
#[derive(Debug, PartialEq)]
struct State {
    ledger: Vec<Entry>,
    disputes: Vec<(String, String, String)>,
    effects: Vec<(String, String, String, i64, i64, String)>,
}

async fn state(tx: &Transaction<'_>, account: Uuid, before: &BTreeSet<Uuid>) -> State {
    let mut names = BTreeMap::new();
    let mut ledger = Vec::new();
    let mut added = 0;
    for row in tx
        .query(
            "SELECT id, delta, reason, expires_at::TEXT, purchase_id, billing_operation_id::TEXT \
             FROM credit_ledger WHERE account_id = $1 ORDER BY created_at, id",
            &[&account],
        )
        .await
        .unwrap()
    {
        let id: Uuid = row.get(0);
        let name = if before.contains(&id) {
            id.to_string()
        } else {
            added += 1;
            format!("new{added}")
        };
        names.insert(id, name.clone());
        ledger.push((
            name,
            row.get(1),
            row.get(2),
            row.get(3),
            row.get(4),
            row.get(5),
        ));
    }
    let disputes = tx
        .query(
            "SELECT d.id, d.target_minor::TEXT, d.debt_minor::TEXT FROM billing_dispute d \
             JOIN billing_purchase p ON p.id = d.purchase_id WHERE p.account_id = $1 \
             ORDER BY d.id",
            &[&account],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| (r.get(0), r.get(1), r.get(2)))
        .collect();
    let mut effects: Vec<_> = tx
        .query(
            "SELECT e.ledger_id, e.dispute_id, e.purchase_id, e.credits, e.restored_credits, \
             e.cash_minor::TEXT FROM billing_dispute_effect e \
             JOIN billing_dispute d ON d.id = e.dispute_id \
             JOIN billing_purchase p ON p.id = d.purchase_id WHERE p.account_id = $1",
            &[&account],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| {
            (
                names[&r.get::<_, Uuid>(0)].clone(),
                r.get(1),
                r.get(2),
                r.get(3),
                r.get(4),
                r.get(5),
            )
        })
        .collect();
    effects.sort();
    State {
        ledger,
        disputes,
        effects,
    }
}

#[derive(Debug)]
enum Op {
    Refresh(String),
    Collect(String),
    Target(String, String),
}

/// Runs `op` by the anchor's function (`old`) or by the binary's queries, in
/// a transaction that is rolled back, and returns what it left, or that it
/// failed.
async fn run(db: &Db, account: Uuid, op: &Op, old: bool) -> Result<State, String> {
    let mut client = db.pool.get().await.unwrap();
    let before: BTreeSet<Uuid> = client
        .query(
            "SELECT id FROM credit_ledger WHERE account_id = $1",
            &[&account],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    let tx = client.transaction().await.unwrap();
    let outcome = if old {
        db.use_reference(&tx).await;
        let r = db.reference.as_str();
        let called = match op {
            Op::Refresh(p) => {
                tx.execute(&format!("SELECT {r}.billing_refresh_charge($1)"), &[p])
                    .await
            }
            Op::Collect(d) => {
                tx.execute(&format!("SELECT {r}.billing_collect_debt($1)"), &[d])
                    .await
            }
            Op::Target(d, t) => {
                tx.execute(
                    &format!("SELECT {r}.billing_set_dispute_target($1, $2::TEXT::NUMERIC)"),
                    &[d, t],
                )
                .await
            }
        };
        called.map(|_| ()).map_err(|e| format!("{:?}", e.code()))
    } else {
        match op {
            Op::Refresh(p) => crate::debt::refresh_charge(&tx, p).await,
            Op::Collect(d) => crate::debt::collect_debt(&tx, d).await,
            Op::Target(d, t) => crate::debt::set_dispute_target(&tx, d, t).await,
        }
        .map_err(|e| e.to_string())
    };
    let result = match outcome {
        Ok(()) => Ok(state(&tx, account, &before).await),
        Err(e) => Err(e),
    };
    tx.rollback().await.unwrap();
    result
}

/// **Dispute targets and debt collection are the anchor's functions.** On
/// many seeded accounts, refreshing every charge, collecting every dispute's
/// debt, and moving every dispute's target up, down, to zero and to
/// fractions leave exactly what the functions leave: the same ledger entries
/// in the same order, the same allocations, and the same targets and debts
/// to the last digit of their scale.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn dispute_settlement_matches_the_anchor_functions() {
    let db = Db::new().await;
    let mut rng = Rng(0x5eed_d15b);
    let (mut compared, mut clawbacks, mut reversals) = (0, 0, 0);
    for _ in 0..60 {
        let seeded = seed(&db, &mut rng).await;
        let mut ops: Vec<Op> = seeded
            .purchases
            .iter()
            .map(|p| Op::Refresh(p.clone()))
            .collect();
        for (d, amount) in &seeded.disputes {
            ops.push(Op::Collect(d.clone()));
            for target in [
                "0".to_string(),
                amount.to_string(),
                rng.range(1, *amount).to_string(),
                rng.range(*amount, amount * 2).to_string(),
                format!("{}.{:04}", rng.range(0, *amount), rng.range(0, 9999)),
                format!("{:.9}", rng.range(1, amount * 3) as f64 / 3.0),
            ] {
                ops.push(Op::Target(d.clone(), target));
            }
        }
        for op in &ops {
            let old = run(&db, seeded.account, op, true)
                .await
                .unwrap_or_else(|e| panic!("{op:?} failed by the function: {e}"));
            let new = run(&db, seeded.account, op, false)
                .await
                .unwrap_or_else(|e| panic!("{op:?} failed by the binary's queries: {e}"));
            assert_eq!(new, old, "{op:?}");
            compared += 1;
            for entry in new.ledger.iter().filter(|e| e.0.starts_with("new")) {
                match entry.2.as_str() {
                    "dispute_clawback" => clawbacks += 1,
                    "dispute_reversal" => reversals += 1,
                    other => panic!("unexpected entry {other}"),
                }
            }
        }
    }
    // The cases reached both loops, many times over.
    assert!(compared > 500, "{compared} compared");
    assert!(clawbacks > 100, "{clawbacks} clawbacks");
    assert!(reversals > 100, "{reversals} reversals");
    db.finish().await;
}

/// An issuer key with windows relative to now, in seconds.
async fn add_key(
    db: &Db,
    label: &str,
    issue_from: f64,
    issue_until: f64,
    accept_until: f64,
) -> String {
    db.root
        .query_one(
            "INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, \
             issue_from, issue_until, accept_until) \
             VALUES (encode(sha256(convert_to($1, 'UTF8')), 'hex'), '\\x01', convert_to($1, 'UTF8'), \
                     'test', now() + make_interval(secs => $2), \
                     now() + make_interval(secs => $3), now() + make_interval(secs => $4)) \
             RETURNING id",
            &[&label, &issue_from, &issue_until, &accept_until],
        )
        .await
        .unwrap()
        .get(0)
}

/// Records `per_key` issuances under each of `keys` for `account`, each with
/// its debit and allocation, the keys' rows interleaved in the heap as they
/// are across a rollover.
async fn add_issuances(db: &Db, account: Uuid, keys: &[String], per_key: i32) {
    db.root
        .execute(
            "WITH spec AS MATERIALIZED (
                 SELECT k.key, k.ord, n, gen_random_uuid() AS ledger, gen_random_uuid() AS issuance
                 FROM unnest($2::TEXT[]) WITH ORDINALITY AS k(key, ord),
                      generate_series(1, $3) AS n),
             entries AS (
                 INSERT INTO credit_ledger (id, account_id, delta, reason, credential_key_id,
                                            credential_credits)
                 SELECT ledger, $1, -1, 'credential_issuance', key, 1 FROM spec),
             issuances AS (
                 INSERT INTO credential_issuance (account_id, idempotency_key, request_digest,
                                                  issuer_key_id, credits, issuance_id)
                 SELECT $1, sha256(convert_to(issuance::TEXT, 'UTF8')),
                        sha256(convert_to(ledger::TEXT, 'UTF8')), key, 1, issuance
                 FROM spec ORDER BY n, ord)
             INSERT INTO credential_issuance_allocation (issuance_id, account_id, issuer_key_id,
                                                         ledger_entry_id)
             SELECT issuance, $1, key, ledger FROM spec",
            &[&account, &keys, &per_key],
        )
        .await
        .unwrap();
}

/// Every stored issuance, and how many allocations there are.
async fn issuances(db: &Db) -> (BTreeSet<Uuid>, i64) {
    let ids = db
        .root
        .query("SELECT issuance_id FROM credential_issuance", &[])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    let allocations: i64 = db
        .root
        .query_one("SELECT count(*) FROM credential_issuance_allocation", &[])
        .await
        .unwrap()
        .get(0);
    (ids, allocations)
}

/// **Where an issuance stands is decided as the anchor's function decides
/// it**: a stored issuance whatever key is named; otherwise a key that is
/// issuing, not yet issuing, retired, at the end of its window, or unknown.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn resolving_an_issuance_matches_the_anchor_function() {
    let db = Db::new().await;
    let account = Uuid::new_v4();
    db.root
        .execute(
            "INSERT INTO account (id, secret_hash) VALUES ($1, 'seeded')",
            &[&account],
        )
        .await
        .unwrap();
    let keys = [
        add_key(&db, "issuing", -3_600.0, 3_600.0, 7_200.0).await,
        add_key(&db, "pending", 3_600.0, 7_200.0, 10_800.0).await,
        add_key(&db, "retired", -7_200.0, -3_600.0, 3_600.0).await,
        add_key(&db, "long gone", -86_400.0, -43_200.0, -36_000.0).await,
        add_key(&db, "closing", -3_600.0, 1.0, 3_600.0).await,
        "f".repeat(64),
    ];
    add_issuances(&db, account, &keys[..1], 1).await;
    let stored: Vec<u8> = db
        .root
        .query_one("SELECT idempotency_key FROM credential_issuance", &[])
        .await
        .unwrap()
        .get(0);
    let fresh = vec![9_u8; 32];
    let mut seen = BTreeSet::new();
    let started = std::time::Instant::now();
    // Twice: the second time, the closing key's window has shut.
    for round in 0..2 {
        if round == 1 {
            tokio::time::sleep(Duration::from_millis(1_200).saturating_sub(started.elapsed()))
                .await;
        }
        for key in &keys {
            for idem in [&stored, &fresh] {
                let mut client = db.pool.get().await.unwrap();
                let tx = client.transaction().await.unwrap();
                db.use_reference(&tx).await;
                let row = tx
                    .query_one(
                        &format!(
                            "SELECT outcome, request_digest, issuer_key_id, credits, issuance_id \
                             FROM {}.resolve_issuance_key($1, $2, $3)",
                            db.reference
                        ),
                        &[&account, idem, key],
                    )
                    .await
                    .unwrap();
                tx.rollback().await.unwrap();
                let old = match row.get::<_, &str>("outcome") {
                    "stored" => IssuanceKeyState::Stored(issuance::StoredIssuance::from_row(&row)),
                    "retired" => IssuanceKeyState::Retired,
                    "pending" => IssuanceKeyState::Pending,
                    "issuing" => IssuanceKeyState::Issuing,
                    other => panic!("{other}"),
                };
                let new = issuance::resolve_issuance_key(&client, account, idem, key)
                    .await
                    .unwrap();
                assert_eq!(new, old, "key {key}, round {round}");
                let outcome = format!("{new:?}");
                seen.insert(outcome.split('(').next().unwrap().to_string());
            }
        }
    }
    assert_eq!(seen.len(), 4, "every outcome was reached: {seen:?}");
    db.finish().await;
}

/// **Pruning in batches removes exactly what the anchor's single statement
/// removes**: every issuance (and its allocations) of each key past its
/// retention, and nothing of a key within it, over a table several batches
/// long; and a pass with nothing left to prune removes nothing.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn pruning_in_batches_matches_the_anchor_function() {
    let db = Db::new().await;
    let account = Uuid::new_v4();
    db.root
        .execute(
            "INSERT INTO account (id, secret_hash) VALUES ($1, 'seeded')",
            &[&account],
        )
        .await
        .unwrap();
    const RETAIN: f64 = 3_600.0;
    let keys = [
        // Retired past the retention: pruned.
        add_key(&db, "a", -9.0 * 86_400.0, -8.0 * 86_400.0, -7.0 * 86_400.0).await,
        add_key(&db, "b", -86_400.0, -7_300.0, -RETAIN - 60.0).await,
        // Within the retention, or still accepting: kept.
        add_key(&db, "c", -86_400.0, -7_200.0, -RETAIN + 60.0).await,
        add_key(&db, "d", -3_600.0, 3_600.0, 7_200.0).await,
    ];
    add_issuances(&db, account, &keys, 400).await;
    let blocks: i64 = db
        .root
        .query_one(
            "SELECT pg_relation_size('credential_issuance') / current_setting('block_size')::BIGINT",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(
        blocks > 4,
        "the table spans several batches ({blocks} blocks)"
    );

    for _ in 0..2 {
        let mut client = db.pool.get().await.unwrap();
        let tx = client.transaction().await.unwrap();
        db.use_reference(&tx).await;
        let want: i64 = tx
            .query_one(
                &format!(
                    "SELECT {}.prune_expired_issuances(make_interval(secs => $1))",
                    db.reference
                ),
                &[&RETAIN],
            )
            .await
            .unwrap()
            .get(0);
        let left: BTreeSet<Uuid> = tx
            .query("SELECT issuance_id FROM credential_issuance", &[])
            .await
            .unwrap()
            .iter()
            .map(|r| r.get(0))
            .collect();
        let allocations: i64 = tx
            .query_one("SELECT count(*) FROM credential_issuance_allocation", &[])
            .await
            .unwrap()
            .get(0);
        tx.rollback().await.unwrap();
        drop(client);

        let pruned = issuance::prune_retired_issuances(
            &db.pool,
            Duration::from_secs_f64(RETAIN),
            NonZeroU32::MIN,
            Duration::ZERO,
        )
        .await
        .unwrap();
        assert_eq!(pruned, want);
        assert_eq!(issuances(&db).await, (left, allocations));
    }
    let (left, allocations) = issuances(&db).await;
    assert_eq!(
        (left.len(), allocations),
        (800, 800),
        "the two kept keys' issuances"
    );
    db.finish().await;
}
