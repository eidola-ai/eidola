//! Real PostgreSQL tests. Each test creates a unique schema in the explicitly
//! supplied disposable database; none reads or changes another schema's data.

use std::num::NonZeroU32;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

mod support;

use deadpool_postgres::Pool;
use eidola_billing::issuance::{
    IssuanceRecord, PruneBatch, prune_issuance_batch, prune_retired_issuances,
    record_credential_issuance,
};
use eidola_billing::observation::{
    AccountState, DisputeObservation, DisputeStatus, Purchase, PurchaseKind, RefundObservation,
    RefundState, RefundStatus,
};
use eidola_billing::store::{RefundAmount, RefundRequest, Store};
use eidola_postgres::test_support::TestDatabase;
use support::Locked as _;
use uuid::Uuid;

struct Fixture {
    pool: Pool,
    store: Store,
    account: Uuid,
    key: String,
    database: TestDatabase,
}

fn now() -> SystemTime {
    UNIX_EPOCH
        + Duration::from_secs(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        )
}

async fn fixture() -> Fixture {
    let database = TestDatabase::new(eidola_schema::SCHEMA).await;
    let (pool, root) = (database.pool.clone(), &database.admin);
    let account = Uuid::new_v4();
    root.execute(
        "INSERT INTO account(id,secret_hash,stripe_customer_id) VALUES($1,'test secret hash',$2)",
        &[&account, &format!("cus_{account}")],
    )
    .await
    .unwrap();
    let key:String=root.query_one("INSERT INTO issuer_key(id,private_key_enc,public_key,domain_separator,issue_from,issue_until,accept_until) \
        VALUES(encode(sha256('test public key'::BYTEA),'hex'),'test private key'::BYTEA,'test public key'::BYTEA,'test', \
        now()-interval '1 day',now()+interval '1 day',now()+interval '2 days') RETURNING id", &[]).await.unwrap().get(0);
    Fixture {
        store: Store::new(pool.clone()),
        pool,
        account,
        key,
        database,
    }
}

fn purchase(name: &str, credits: i64, paid: i64) -> Purchase {
    Purchase {
        id: format!("{name}_{}", Uuid::new_v4()),
        charge_id: if paid > 0 {
            Some(format!("ch_{}", Uuid::new_v4()))
        } else {
            None
        },
        payment_intent: None,
        invoice_id: None,
        currency: "usd".into(),
        paid_minor: paid,
        credits,
        purchased_at: now(),
        expires_at: now() + Duration::from_secs(86400),
        kind: PurchaseKind::OneTime,
    }
}

fn refund(f: &Fixture, p: &Purchase, amount: RefundAmount) -> RefundRequest {
    RefundRequest {
        id: Uuid::new_v4(),
        account_id: f.account,
        purchase_id: p.id.clone(),
        amount,
        reason: "support case".into(),
    }
}

fn dispute(p: &Purchase, amount: i64, status: &str) -> DisputeObservation {
    DisputeObservation {
        id: format!("dp_{}", Uuid::new_v4()),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: amount,
        currency: p.currency.clone(),
        status: DisputeStatus::parse(status).unwrap(),
    }
}

async fn balance(f: &Fixture) -> i64 {
    eidola_billing::balance::available_balance(&f.pool.get().await.unwrap(), f.account)
        .await
        .unwrap()
}

async fn issue(f: &Fixture, amount: i64, id: u8) -> &'static str {
    match record_credential_issuance(
        &f.pool.get().await.unwrap(),
        f.account,
        &[id; 32],
        &[id; 32],
        &f.key,
        amount,
    )
    .await
    .unwrap()
    {
        IssuanceRecord::Issued { .. } => "issued",
        IssuanceRecord::Stored(_) => "stored",
        IssuanceRecord::Retired => "retired",
        IssuanceRecord::Pending => "pending",
        IssuanceRecord::Closed => "closed",
        IssuanceRecord::Insufficient => "insufficient",
    }
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn an_issuance_records_every_allocation_and_retries_and_prunes_as_one() {
    let f = fixture().await;
    let a = purchase("a", 1000, 100);
    let mut b = purchase("b", 1000, 200);
    b.expires_at = a.expires_at;
    f.store.record_purchase(f.account, &a).await.unwrap();
    f.store.record_purchase(f.account, &b).await.unwrap();
    assert_eq!(issue(&f, 1500, 7).await, "issued");
    let c = f.pool.get().await.unwrap();
    let read = "SELECT ci.issuance_id, ci.credits, cl.purchase_id, cl.credential_credits \
                FROM credential_issuance ci \
                JOIN credential_issuance_allocation ca ON ca.issuance_id=ci.issuance_id \
                JOIN credit_ledger cl ON cl.id=ca.ledger_entry_id \
                WHERE ci.account_id=$1 ORDER BY cl.purchase_id";
    let rows = c.query(read, &[&f.account]).await.unwrap();
    assert_eq!(rows.len(), 2);
    let issuance_id: Uuid = rows[0].get(0);
    for (row, purchase, credits) in [(&rows[0], &a, 1000_i64), (&rows[1], &b, 500)] {
        assert_eq!(row.get::<_, Uuid>(0), issuance_id);
        assert_eq!(row.get::<_, i64>(1), 1500);
        assert_eq!(row.get::<_, String>(2), purchase.id);
        assert_eq!(row.get::<_, i64>(3), credits);
    }
    assert_eq!(issue(&f, 1500, 7).await, "stored");
    let retried = c.query(read, &[&f.account]).await.unwrap();
    assert_eq!(retried.len(), 2);
    assert_eq!(retried[0].get::<_, Uuid>(0), issuance_id);
    assert_eq!(balance(&f).await, 500);

    // Neither a purchase credit nor a different account's debit may fund it.
    let purchase_credit: Uuid = c
        .query_one(
            "SELECT id FROM credit_ledger WHERE purchase_id=$1 AND delta>0",
            &[&a.id],
        )
        .await
        .unwrap()
        .get(0);
    let err = c
        .execute(
            "INSERT INTO credential_issuance_allocation VALUES($1,$2,$3,$4)",
            &[&issuance_id, &f.account, &f.key, &purchase_credit],
        )
        .await
        .unwrap_err();
    assert_eq!(
        err.code(),
        Some(&tokio_postgres::error::SqlState::FOREIGN_KEY_VIOLATION)
    );
    let other = Uuid::new_v4();
    c.execute(
        "INSERT INTO account(id,secret_hash) VALUES($1,'test')",
        &[&other],
    )
    .await
    .unwrap();
    c.execute(
        "INSERT INTO credit_ledger(account_id,delta,reason) VALUES($1,100,'manual_adjustment')",
        &[&other],
    )
    .await
    .unwrap();
    // An issuance debit of the other account that funds nothing yet.
    let other_debits: Vec<Uuid> = vec![
        c.query_one(
            "INSERT INTO credit_ledger(account_id,delta,reason,credential_key_id,credential_credits) \
             VALUES($1,-100,'credential_issuance',$2,100) RETURNING id",
            &[&other, &f.key],
        )
        .await
        .unwrap()
        .get(0),
    ];
    for allocation_account in [f.account, other] {
        let err = c
            .execute(
                "INSERT INTO credential_issuance_allocation VALUES($1,$2,$3,$4)",
                &[&issuance_id, &allocation_account, &f.key, &other_debits[0]],
            )
            .await
            .unwrap_err();
        assert_eq!(
            err.code(),
            Some(&tokio_postgres::error::SqlState::FOREIGN_KEY_VIOLATION)
        );
    }
    // A failed issuance insert rolls back the debit as well as its allocation.
    assert!(
        record_credential_issuance(&c, f.account, &[8; 32], &[0; 31], &f.key, 100)
            .await
            .is_err()
    );
    assert_eq!(balance(&f).await, 500);
    assert_eq!(c.query(read, &[&f.account]).await.unwrap().len(), 2);

    c.execute(
        "UPDATE issuer_key SET issue_until=now()-interval '3 hours', \
               accept_until=now()-interval '2 hours' WHERE id=$1",
        &[&f.key],
    )
    .await
    .unwrap();
    let pruned = prune_retired_issuances(
        &f.pool,
        Duration::from_secs(3600),
        NonZeroU32::MIN,
        Duration::ZERO,
    )
    .await
    .unwrap();
    assert_eq!(pruned, 1);
    assert_eq!(
        c.query_one("SELECT count(*) FROM credential_issuance_allocation", &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        0
    );
    assert_eq!(c.query_one("SELECT count(*) FROM credit_ledger WHERE account_id=$1 AND reason='credential_issuance'", &[&f.account]).await.unwrap().get::<_, i64>(0), 2);
    assert_eq!(issue(&f, 1500, 7).await, "retired");
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_purchase_operation_must_belong_to_its_account() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let c = f.pool.get().await.unwrap();
    let other = Uuid::new_v4();
    c.execute(
        "INSERT INTO account(id,secret_hash) VALUES($1,'test')",
        &[&other],
    )
    .await
    .unwrap();
    let op: Uuid = c.query_one(
        "INSERT INTO billing_operation(account_id,kind,reason) VALUES($1,'purchase','test') RETURNING id", &[&other]
    ).await.unwrap().get(0);
    let err = c
        .execute(
            "UPDATE billing_purchase SET operation_id=$1 WHERE id=$2",
            &[&op, &p.id],
        )
        .await
        .unwrap_err();
    assert_eq!(
        err.code(),
        Some(&tokio_postgres::error::SqlState::FOREIGN_KEY_VIOLATION)
    );
    assert_eq!(balance(&f).await, 1000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn closure_request_timestamp_is_required_and_survives_completion() {
    let f = fixture().await;
    let c = f.pool.get().await.unwrap();
    for invalid in [
        "UPDATE account SET billing_state='closing' WHERE id=$1",
        "UPDATE account SET billing_state='closed' WHERE id=$1",
        "UPDATE account SET billing_close_requested_at=now() WHERE id=$1",
    ] {
        let err = c.execute(invalid, &[&f.account]).await.unwrap_err();
        assert_eq!(
            err.code(),
            Some(&tokio_postgres::error::SqlState::CHECK_VIOLATION)
        );
    }
    assert!(f.store.begin_close(f.account).await.unwrap());
    let requested: SystemTime = c.query_one(
        "SELECT billing_close_requested_at FROM account WHERE id=$1 AND billing_state='closing'", &[&f.account]
    ).await.unwrap().get(0);
    assert!(!f.store.begin_close(f.account).await.unwrap());
    assert!(f.store.finalize_close(f.account).await.unwrap());
    let finished: SystemTime = c
        .query_one(
            "SELECT billing_close_requested_at FROM account WHERE id=$1 AND billing_state='closed'",
            &[&f.account],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(requested, finished);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn purchase_identity_not_event_delivery_controls_grants() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    assert!(f.store.record_purchase(f.account, &p).await.unwrap());
    assert!(!f.store.record_purchase(f.account, &p).await.unwrap());
    let mut changed = p.clone();
    changed.credits = 2000;
    assert!(f.store.record_purchase(f.account, &changed).await.is_err());
    assert_eq!(balance(&f).await, 1000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn equal_expiries_keep_purchase_prices_and_issuance_provenance() {
    let f = fixture().await;
    let a = purchase("a", 1000, 100);
    let mut b = purchase("b", 1000, 200);
    b.expires_at = a.expires_at;
    f.store.record_purchase(f.account, &a).await.unwrap();
    f.store.record_purchase(f.account, &b).await.unwrap();
    assert_eq!(issue(&f, 500, 1).await, "issued");
    let ra = f
        .store
        .prepare_refund(&refund(&f, &a, RefundAmount::Credits(500)))
        .await
        .unwrap();
    let rb = f
        .store
        .prepare_refund(&refund(&f, &b, RefundAmount::Credits(1000)))
        .await
        .unwrap();
    assert_eq!(ra.amount_minor, 50);
    assert_eq!(rb.amount_minor, 200);
    assert_eq!(balance(&f).await, 0);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn refund_reservation_and_issuance_cannot_spend_one_balance_twice() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let request = refund(&f, &p, RefundAmount::Credits(1000));
    let (held, minted) = tokio::join!(f.store.prepare_refund(&request), issue(&f, 1000, 1));
    assert_eq!(held.is_ok(), minted == "insufficient");
    assert!(minted == "issued" || minted == "insufficient");
    assert_eq!(balance(&f).await, 0);
    if held.is_ok() {
        assert_eq!(
            f.store.prepare_refund(&request).await.unwrap().id,
            request.id
        );
    }
}

/// A failed lookup of the operation is reported as itself, not taken for an
/// operation that does not exist yet.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_failed_refund_lookup_is_not_an_unknown_refund() {
    let f = fixture().await;
    let p = purchase("purchase", 100, 1000);
    f.store.record_purchase(f.account, &p).await.unwrap();
    f.pool
        .get()
        .await
        .unwrap()
        .batch_execute("ALTER TABLE billing_refund_operation RENAME TO renamed")
        .await
        .unwrap();
    let error = f
        .store
        .prepare_refund(&refund(&f, &p, RefundAmount::Credits(10)))
        .await
        .unwrap_err();
    // undefined_table, not the in_failed_sql_transaction a later statement
    // would answer.
    assert_eq!(error.to_string(), "billing database: 42P01");
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn failed_refunds_keep_holds_and_expired_entitlements_can_retry() {
    let f = fixture().await;
    let mut p = purchase("purchase", 1000, 100);
    p.expires_at = now() + Duration::from_secs(2);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let r = refund(&f, &p, RefundAmount::Credits(1000));
    f.store.prepare_refund(&r).await.unwrap();
    f.store.mark_submitted(r.id).await.unwrap();
    assert!(f.store.release_refund(r.id).await.is_err());
    let observation = RefundObservation {
        id: "re_failed".into(),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: 100,
        currency: "usd".into(),
        status: RefundStatus::Failed,
        operation_id: Some(r.id),
    };
    f.store
        .observe_refund(f.account, &observation)
        .await
        .unwrap();
    assert_eq!(balance(&f).await, 0);
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(f.store.release_refund(r.id).await.is_err());
    let next = Uuid::new_v4();
    let retry = f
        .store
        .retry_refund(r.id, next, "retry failed payment")
        .await
        .unwrap();
    assert_eq!(retry.state, RefundState::Prepared);
    assert_eq!(retry.credits, 1000);
    assert_eq!(retry.amount_minor, 100);
    f.store
        .observe_refund(f.account, &observation)
        .await
        .unwrap(); // old failure cannot regress supersession
    assert_eq!(
        f.store.get_refund(r.id).await.unwrap().state,
        RefundState::Superseded
    );
    f.store
        .confirm_external_refund(next, "bank transfer case 123")
        .await
        .unwrap();
    assert_eq!(
        f.store.get_refund(next).await.unwrap().state,
        RefundState::Succeeded
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn alternate_payouts_preserve_settlement_and_count_unexpected_provider_returns() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let r = refund(&f, &p, RefundAmount::Credits(500));
    f.store.prepare_refund(&r).await.unwrap();
    let mut observation = RefundObservation {
        id: "re_failed".into(),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: 50,
        currency: "usd".into(),
        status: RefundStatus::Failed,
        operation_id: Some(r.id),
    };
    f.store
        .observe_refund(f.account, &observation)
        .await
        .unwrap();
    f.store
        .confirm_external_refund(r.id, "bank-transfer")
        .await
        .unwrap();
    for status in [RefundStatus::Failed, RefundStatus::Canceled] {
        observation.status = status;
        f.store
            .observe_refund(f.account, &observation)
            .await
            .unwrap();
        assert_eq!(
            f.store.get_refund(r.id).await.unwrap().state,
            RefundState::Succeeded
        );
        assert!(f.store.release_refund(r.id).await.is_err());
        assert!(
            f.store
                .retry_refund(r.id, Uuid::new_v4(), "duplicate")
                .await
                .is_err()
        );
    }
    for status in [RefundStatus::Pending, RefundStatus::Succeeded] {
        observation.status = status;
        f.store
            .observe_refund(f.account, &observation)
            .await
            .unwrap();
        assert_eq!(
            f.store.get_refund(r.id).await.unwrap().state,
            RefundState::Succeeded
        );
        assert!(
            f.store
                .review_issues(f.account)
                .await
                .unwrap()
                .iter()
                .any(|i| i.reason == "externally_settled_refund_returned_money")
        );
        // The alternate payout and the unexpected provider return consume the
        // whole original payment, despite naming the same operation.
        assert!(
            f.store
                .prepare_refund(&refund(&f, &p, RefundAmount::CashOnly(1)))
                .await
                .is_err()
        );
    }
    assert_eq!(balance(&f).await, 500);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn outside_refunds_are_cash_observations_without_credit_clawback() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let r = RefundObservation {
        id: "re_external".into(),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: 100,
        currency: "usd".into(),
        status: RefundStatus::Succeeded,
        operation_id: None,
    };
    f.store.observe_refund(f.account, &r).await.unwrap();
    f.store.observe_refund(f.account, &r).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
    assert!(
        f.store
            .prepare_refund(&refund(&f, &p, RefundAmount::CashOnly(1)))
            .await
            .is_err()
    );
    assert_eq!(
        f.store
            .prepare_refund(&refund(&f, &p, RefundAmount::Credits(1000)))
            .await
            .unwrap()
            .amount_minor,
        0
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn partial_refund_then_partial_or_full_dispute_never_deducts_twice() {
    for disputed in [80, 100] {
        let f = fixture().await;
        let p = purchase("purchase", 1000, 100);
        f.store.record_purchase(f.account, &p).await.unwrap();
        let request = refund(&f, &p, RefundAmount::Credits(200));
        let op = f.store.prepare_refund(&request).await.unwrap();
        let r = RefundObservation {
            id: "re_partial".into(),
            charge_id: p.charge_id.clone().unwrap(),
            amount_minor: 20,
            currency: "usd".into(),
            status: RefundStatus::Succeeded,
            operation_id: Some(op.id),
        };
        f.store.observe_refund(f.account, &r).await.unwrap();
        let d = dispute(&p, disputed, "needs_response");
        f.store.observe_dispute(f.account, &d).await.unwrap();
        assert_eq!(balance(&f).await, 0);
        assert!(f.store.debts(f.account).await.unwrap().is_empty());
        f.store.observe_dispute(f.account, &d).await.unwrap();
        assert_eq!(balance(&f).await, 0);
        let mut won = d;
        won.status = DisputeStatus::Won;
        f.store.observe_dispute(f.account, &won).await.unwrap();
        assert_eq!(balance(&f).await, 800);
    }
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn pending_goodwill_refund_does_not_reduce_a_chargeback() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let r = RefundObservation {
        id: "re_pending".into(),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: 20,
        currency: "usd".into(),
        status: RefundStatus::Pending,
        operation_id: None,
    };
    f.store.observe_refund(f.account, &r).await.unwrap();
    let d = dispute(&p, 100, "needs_response");
    f.store.observe_dispute(f.account, &d).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    let mut failed = r;
    failed.status = RefundStatus::Failed;
    f.store.observe_refund(f.account, &failed).await.unwrap();
    assert_eq!(balance(&f).await, 0);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn cash_debt_survives_original_expiry_uses_other_lot_prices_and_leaves_free_credits() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    assert_eq!(issue(&f, 1000, 1).await, "issued");
    let mut d = dispute(&p, 100, "lost");
    f.store.observe_dispute(f.account, &d).await.unwrap();
    assert_eq!(balance(&f).await, -1000);
    let b = purchase("premium", 1000, 200);
    f.store.record_purchase(f.account, &b).await.unwrap();
    assert_eq!(balance(&f).await, 500);
    assert!(f.store.debts(f.account).await.unwrap().is_empty());
    assert_eq!(issue(&f, 500, 2).await, "issued");
    d.status = DisputeStatus::Won;
    f.store.observe_dispute(f.account, &d).await.unwrap();
    assert_eq!(balance(&f).await, 500);
    let fresh = fixture().await;
    let p = purchase("payment", 1000, 100);
    fresh
        .store
        .record_purchase(fresh.account, &p)
        .await
        .unwrap();
    issue(&fresh, 1000, 1).await;
    fresh
        .store
        .observe_dispute(fresh.account, &dispute(&p, 100, "lost"))
        .await
        .unwrap();
    let free = purchase("free", 77, 0);
    fresh
        .store
        .record_purchase(fresh.account, &free)
        .await
        .unwrap();
    assert_eq!(balance(&fresh).await, 77);
    assert_eq!(issue(&fresh, 77, 2).await, "issued");
    assert_eq!(balance(&fresh).await, -1000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn reversal_preserves_expiry_and_won_before_created_creates_no_credit() {
    let f = fixture().await;
    let mut p = purchase("purchase", 1000, 100);
    p.expires_at = now() + Duration::from_secs(2);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let won = dispute(&p, 100, "won");
    f.store.observe_dispute(f.account, &won).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
    let mut d = dispute(&p, 100, "lost");
    f.store.observe_dispute(f.account, &d).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    tokio::time::sleep(Duration::from_secs(3)).await;
    d.status = DisputeStatus::Won;
    f.store.observe_dispute(f.account, &d).await.unwrap();
    assert_eq!(balance(&f).await, 0);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn purchase_and_chargeback_apply_atomically_and_validation_rolls_back() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    let d = dispute(&p, 100, "lost");
    f.store
        .apply_observations(f.account, std::slice::from_ref(&p), &[], &[d])
        .await
        .unwrap();
    assert_eq!(balance(&f).await, 0);
    let q = purchase("invalid", 1000, 100);
    let mut invalid = dispute(&q, 100, "lost");
    invalid.currency = "eur".into();
    assert!(
        f.store
            .apply_observations(f.account, std::slice::from_ref(&q), &[], &[invalid])
            .await
            .is_err()
    );
    assert!(
        !f.store
            .list_purchases(f.account)
            .await
            .unwrap()
            .contains(&q)
    );
    assert_eq!(balance(&f).await, 0);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn unmatched_cash_is_recorded_without_blocking_unrelated_purchases() {
    let f = fixture().await;
    let p = purchase("known", 1000, 100);
    let r = RefundObservation {
        id: "re_unknown".into(),
        charge_id: "ch_unknown".into(),
        amount_minor: 100,
        currency: "usd".into(),
        status: RefundStatus::Succeeded,
        operation_id: None,
    };
    f.store
        .apply_observations(f.account, &[p], &[r], &[])
        .await
        .unwrap();
    assert_eq!(balance(&f).await, 1000);
    assert_eq!(
        f.pool
            .get()
            .await
            .unwrap()
            .query_one("SELECT count(*) FROM billing_unmatched_observation", &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        1
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn closing_freezes_refund_eligibility_and_keeps_idempotent_issuance_recovery() {
    let f = fixture().await;
    let mut p = purchase("purchase", 1000, 100);
    p.expires_at = now() + Duration::from_secs(2);
    f.store.record_purchase(f.account, &p).await.unwrap();
    assert_eq!(issue(&f, 100, 1).await, "issued");
    f.store.begin_close(f.account).await.unwrap();
    assert_eq!(issue(&f, 100, 1).await, "stored");
    assert_eq!(issue(&f, 100, 2).await, "closed");
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(
        f.store.list_refundable_purchases(f.account).await.unwrap()[0].1,
        900
    );
    let r = refund(&f, &p, RefundAmount::Credits(900));
    f.store.prepare_refund(&r).await.unwrap();
    assert!(f.store.finalize_close(f.account).await.is_err());
    f.store
        .confirm_external_refund(r.id, "alternate closure payout")
        .await
        .unwrap();
    f.store.finalize_close(f.account).await.unwrap();
    assert_eq!(
        f.store.account_state(f.account).await.unwrap(),
        AccountState::Closed
    );
    let late = purchase("late", 500, 50);
    f.store.record_purchase(f.account, &late).await.unwrap();
    assert_eq!(issue(&f, 100, 3).await, "closed");
    assert_eq!(
        f.store.list_refundable_purchases(f.account).await.unwrap()[0].1,
        500
    );
}

/// Every change is made on the connection holding the account's lock: with it
/// gone, another worker may hold the lock, and this one can write nothing.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_guard_that_lost_its_lock_changes_nothing() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let mut guard = f.store.lock_reconciliation(f.account).await.unwrap();
    let ended: i64 = f
        .pool
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT count(pg_terminate_backend(pid,5000)) FROM pg_locks \
             WHERE locktype='advisory' AND classid=hashtext('eidola-billing-reconciliation')::oid \
             AND objid=hashtext($1)::oid",
            &[&f.account.to_string()],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(ended, 1);

    let r = refund(&f, &p, RefundAmount::Credits(500));
    assert!(guard.prepare_refund(&r).await.is_err());
    assert!(guard.begin_close("lost lock").await.is_err());
    assert!(guard.finalize_close().await.is_err());
    assert!(f.store.list_refunds(f.account).await.unwrap().is_empty());
    assert_eq!(
        f.store.account_state(f.account).await.unwrap(),
        AccountState::Open
    );
    assert_eq!(balance(&f).await, 1000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn guard_cancellation_releases_database_lock_and_pool_capacity() {
    let f = fixture().await;
    let guard = f.store.lock_reconciliation(f.account).await.unwrap();
    assert!(f.store.lock_reconciliation(f.account).await.is_err());
    drop(guard);
    let mut next = None;
    for _ in 0..50 {
        match f.store.lock_reconciliation(f.account).await {
            Ok(g) => {
                next = Some(g);
                break;
            }
            Err(_) => tokio::task::yield_now().await,
        }
    }
    let mut next = next.expect("dropping a guard closes its lock connection");
    let p = purchase("purchase", 1000, 100);
    next.apply_observations(&[p], &[], &[]).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
    next.release().await.unwrap();
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn partial_rounding_is_cumulative_and_can_cancel_credits_after_all_cash_returned() {
    for (credits, paid, expected) in [(2, 1, vec![1, 0]), (3, 100, vec![33, 34, 33])] {
        let f = fixture().await;
        let p = purchase("tiny", credits, paid);
        f.store.record_purchase(f.account, &p).await.unwrap();
        for cash in expected {
            let op = f
                .store
                .prepare_refund(&refund(&f, &p, RefundAmount::Credits(1)))
                .await
                .unwrap();
            assert_eq!(op.amount_minor, cash);
        }
        assert_eq!(balance(&f).await, 0);
    }
    let f = fixture().await;
    let p = purchase("goodwill", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let op = f
        .store
        .prepare_refund(&refund(&f, &p, RefundAmount::CashOnly(100)))
        .await
        .unwrap();
    f.store
        .confirm_external_refund(op.id, "full goodwill payout")
        .await
        .unwrap();
    assert_eq!(balance(&f).await, 1000);
    f.store.begin_close(f.account).await.unwrap();
    let cancel = f
        .store
        .prepare_refund(&refund(&f, &p, RefundAmount::Credits(1000)))
        .await
        .unwrap();
    assert_eq!(cancel.amount_minor, 0);
    assert_eq!(cancel.state, RefundState::Succeeded);
    f.store.finalize_close(f.account).await.unwrap();
    assert_eq!(balance(&f).await, 0);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn dispute_reversal_services_other_debt_before_restored_credits_can_issue() {
    let f = fixture().await;
    let a = purchase("a", 1000, 100);
    let b = purchase("b", 1000, 100);
    f.store.record_purchase(f.account, &a).await.unwrap();
    f.store.record_purchase(f.account, &b).await.unwrap();
    assert_eq!(issue(&f, 1000, 1).await, "issued");
    let mut d1 = dispute(&a, 100, "lost");
    let mut d2 = dispute(&b, 100, "lost");
    f.store.observe_dispute(f.account, &d1).await.unwrap();
    f.store.observe_dispute(f.account, &d2).await.unwrap();
    assert_eq!(balance(&f).await, -1000);
    d1.status = DisputeStatus::Won;
    f.store.observe_dispute(f.account, &d1).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    assert_eq!(issue(&f, 1, 2).await, "insufficient");
    d2.status = DisputeStatus::Won;
    f.store.observe_dispute(f.account, &d2).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
    f.store.observe_dispute(f.account, &d1).await.unwrap();
    f.store.observe_dispute(f.account, &d2).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn durable_local_intents_and_provider_retries_survive_process_loss() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    let op = f
        .store
        .prepare_refund(&refund(&f, &p, RefundAmount::Credits(100)))
        .await
        .unwrap();
    let pending = f.store.pending_events(100).await.unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].object_id, op.id.to_string());
    f.store
        .claim_event(&pending[0].id)
        .await
        .unwrap()
        .unwrap()
        .fail("provider_unavailable")
        .await
        .unwrap();
    assert!(f.store.pending_events(100).await.unwrap().is_empty());
    let first = f.store.mark_submitted(op.id).await.unwrap();
    let second = f.store.mark_submitted(op.id).await.unwrap();
    assert_eq!(first.submitted_at, second.submitted_at);
    f.store.mark_refund_rejected(op.id).await.unwrap();
    f.store.release_refund(op.id).await.unwrap();
    assert_eq!(balance(&f).await, 1000);
    f.store.begin_close(f.account).await.unwrap();
    assert_eq!(
        f.store.pending_events(100).await.unwrap()[0].kind,
        "billing.close.resume"
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn inbox_claims_exclude_other_connections_and_recheck_stale_candidates() {
    let f = fixture().await;
    let other = Store::new(f.pool.clone());
    f.store
        .enqueue_event("evt_claim", "v1.refund.updated", "re_claim")
        .await
        .unwrap();
    let selected = other.pending_events(32).await.unwrap();
    let claim = f.store.claim_event("evt_claim").await.unwrap().unwrap();
    assert!(other.claim_event("evt_claim").await.unwrap().is_none());
    claim.complete(None).await.unwrap();
    assert!(other.claim_event(&selected[0].id).await.unwrap().is_none());
    assert!(other.pending_events(32).await.unwrap().is_empty());
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn only_an_account_repair_row_can_hold_a_report() {
    let f = fixture().await;
    let report = eidola_billing::service::ReconcileReport::default();
    f.store
        .enqueue_event("evt_report", "v1.refund.updated", "re_report")
        .await
        .unwrap();
    let claim = f.store.claim_event("evt_report").await.unwrap().unwrap();
    assert!(claim.complete(Some(&report)).await.is_err());
    f.store.request_reconciliation(f.account).await.unwrap();
    let id = format!("billing.reconcile:{}", f.account);
    let claim = f.store.claim_event(&id).await.unwrap().unwrap();
    claim.complete(Some(&report)).await.unwrap();
    let status = f.store.reconciliation_status(f.account).await.unwrap();
    assert_eq!(status.completed_generation, 1);
    assert!(status.report.is_some());
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_lost_inbox_connection_cannot_complete_work_claimed_by_its_replacement() {
    let f = fixture().await;
    let status = f.store.request_reconciliation(f.account).await.unwrap();
    assert_eq!(status.requested_generation, 1);
    let id = format!("billing.reconcile:{}", f.account);
    let old = f.store.claim_event(&id).await.unwrap().unwrap();
    let c = f.pool.get().await.unwrap();
    let killed: bool = c.query_one(
        "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype='advisory' AND granted \
         AND classid=hashtext('eidola-billing-event')::OID AND objid=hashtext($1)::OID AND objsubid=2",
        &[&id],
    ).await.unwrap().get(0);
    assert!(killed);
    f.store.request_reconciliation(f.account).await.unwrap();
    let replacement = f.store.claim_event(&id).await.unwrap().unwrap();
    assert!(old.complete(None).await.is_err());
    assert_eq!(
        f.store
            .reconciliation_status(f.account)
            .await
            .unwrap()
            .completed_generation,
        0
    );
    // Cancellation drops the session; there is no lease timeout before recovery.
    drop(replacement);
    let recovered = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(claim) = f.store.claim_event(&id).await.unwrap() {
                break claim;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(recovered.event().generation, 2);
    recovered
        .complete(Some(&eidola_billing::service::ReconcileReport::default()))
        .await
        .unwrap();
    assert_eq!(
        f.store
            .reconciliation_status(f.account)
            .await
            .unwrap()
            .completed_generation,
        2
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_repair_requested_during_processing_survives_completion_of_the_older_generation() {
    let f = fixture().await;
    let idle = f.store.reconciliation_status(f.account).await.unwrap();
    assert_eq!(
        (idle.requested_generation, idle.completed_generation),
        (0, 0)
    );
    f.store.request_reconciliation(f.account).await.unwrap();
    let id = format!("billing.reconcile:{}", f.account);
    let first = f.store.claim_event(&id).await.unwrap().unwrap();
    f.store.request_reconciliation(f.account).await.unwrap();
    let mut report = eidola_billing::service::ReconcileReport {
        purchases: 1,
        ..Default::default()
    };
    first.complete(Some(&report)).await.unwrap();
    let pending = f.store.reconciliation_status(f.account).await.unwrap();
    assert_eq!(
        (pending.requested_generation, pending.completed_generation),
        (2, 1)
    );
    assert_eq!(pending.report.unwrap().purchases, 1);
    let second = f.store.claim_event(&id).await.unwrap().unwrap();
    report.purchases = 2;
    second.complete(Some(&report)).await.unwrap();
    let complete = f.store.reconciliation_status(f.account).await.unwrap();
    assert_eq!(
        (complete.requested_generation, complete.completed_generation),
        (2, 2)
    );
    assert_eq!(complete.report.unwrap().purchases, 2);
    assert!(f.store.pending_events(32).await.unwrap().is_empty());
    assert_eq!(
        f.store
            .reconciliation_status(Uuid::new_v4())
            .await
            .unwrap()
            .requested_generation,
        0
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn repeated_repair_requests_do_not_bypass_backoff_or_grow_the_queue() {
    let f = fixture().await;
    f.store.request_reconciliation(f.account).await.unwrap();
    let id = format!("billing.reconcile:{}", f.account);
    f.store
        .claim_event(&id)
        .await
        .unwrap()
        .unwrap()
        .fail("provider_unavailable")
        .await
        .unwrap();
    for _ in 0..10 {
        f.store.request_reconciliation(f.account).await.unwrap();
    }
    assert!(f.store.pending_events(32).await.unwrap().is_empty());
    let row = f
        .pool
        .get()
        .await
        .unwrap()
        .query_one("SELECT count(*),max(attempts) FROM billing_event", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, i64>(0), 1);
    assert_eq!(row.get::<_, i32>(1), 1);
    let status = f.store.reconciliation_status(f.account).await.unwrap();
    assert_eq!(status.requested_generation, 11);
    assert_eq!(status.last_error.as_deref(), Some("provider_unavailable"));
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_hot_repair_returns_to_the_back_of_due_work_after_each_generation() {
    let f = fixture().await;
    f.store.request_reconciliation(f.account).await.unwrap();
    let id = format!("billing.reconcile:{}", f.account);
    let first = f.store.claim_event(&id).await.unwrap().unwrap();
    f.store
        .enqueue_event("evt_waiting", "v1.refund.updated", "re_waiting")
        .await
        .unwrap();
    f.store.request_reconciliation(f.account).await.unwrap();
    first
        .complete(Some(&eidola_billing::service::ReconcileReport::default()))
        .await
        .unwrap();
    let due = f.store.pending_events(32).await.unwrap();
    assert_eq!(due.len(), 2);
    assert_eq!(due[0].id, "evt_waiting");
    assert_eq!(due[1].id, id);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn chargebacks_offset_closure_refunds_even_after_frozen_credits_expire() {
    let f = fixture().await;
    let mut a = purchase("a", 1000, 100);
    let mut b = purchase("b", 1000, 100);
    a.expires_at = now() + Duration::from_secs(2);
    b.expires_at = a.expires_at;
    f.store.record_purchase(f.account, &a).await.unwrap();
    f.store.record_purchase(f.account, &b).await.unwrap();
    issue(&f, 1000, 1).await;
    f.store.begin_close(f.account).await.unwrap();
    tokio::time::sleep(Duration::from_secs(3)).await;
    f.store
        .observe_dispute(f.account, &dispute(&a, 100, "lost"))
        .await
        .unwrap();
    assert!(
        f.store
            .list_refundable_purchases(f.account)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(f.store.debts(f.account).await.unwrap().is_empty());
    f.store.finalize_close(f.account).await.unwrap();
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn late_collected_invoices_keep_actual_expiry_and_are_refundable_after_closure() {
    let f = fixture().await;
    let mut expired = purchase("late_invoice", 1000, 100);
    expired.kind = PurchaseKind::SubscriptionRenewal;
    expired.expires_at = now() - Duration::from_secs(86400);
    f.store.record_purchase(f.account, &expired).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    assert!(
        f.store
            .list_refundable_purchases(f.account)
            .await
            .unwrap()
            .is_empty()
    );
    f.store.begin_close(f.account).await.unwrap();
    f.store.finalize_close(f.account).await.unwrap();
    let mut late = purchase("late_after_close", 1000, 100);
    late.kind = PurchaseKind::SubscriptionRenewal;
    late.purchased_at = SystemTime::now();
    late.expires_at = now() - Duration::from_secs(3600);
    f.store.record_purchase(f.account, &late).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    assert_eq!(
        f.store.list_refundable_purchases(f.account).await.unwrap()[0].1,
        1000
    );
    let op = f
        .store
        .prepare_refund(&refund(&f, &late, RefundAmount::Credits(1000)))
        .await
        .unwrap();
    assert_eq!(op.amount_minor, 100);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn dispute_received_before_purchase_is_attached_before_grant_becomes_visible() {
    let f = fixture().await;
    let p = purchase("delayed", 1000, 100);
    let d = dispute(&p, 100, "lost");
    f.store
        .apply_observations(f.account, &[], &[], &[d])
        .await
        .unwrap();
    assert_eq!(balance(&f).await, 0);
    f.store.record_purchase(f.account, &p).await.unwrap();
    assert_eq!(balance(&f).await, 0);
    let pending: i64 = f
        .pool
        .get()
        .await
        .unwrap()
        .query_one(
            "SELECT count(*) FROM billing_unmatched_observation WHERE kind='dispute'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(pending, 0);
}

/// A commit reports what it changed for the worker's counters: a purchase
/// the first time it is recorded, a refund status when it is new or changed,
/// a dispute when it opens and when it closes. Reapplying the same snapshot
/// reports nothing.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_commit_reports_only_what_it_changed() {
    let f = fixture().await;
    let p = purchase("purchase", 1000, 100);
    let mut d = dispute(&p, 40, "needs_response");
    let mut r = RefundObservation {
        id: format!("re_{}", Uuid::new_v4()),
        charge_id: p.charge_id.clone().unwrap(),
        amount_minor: 10,
        currency: "usd".into(),
        status: RefundStatus::Pending,
        operation_id: None,
    };
    let applied = f
        .store
        .apply_observations(
            f.account,
            std::slice::from_ref(&p),
            std::slice::from_ref(&r),
            std::slice::from_ref(&d),
        )
        .await
        .unwrap();
    assert_eq!(applied.purchases.len(), 1);
    assert_eq!(applied.purchases[0].paid_minor, 100);
    assert_eq!(applied.refunds, vec![(RefundStatus::Pending, false)]);
    assert_eq!(applied.disputes, vec!["opened"]);

    let applied = f
        .store
        .apply_observations(
            f.account,
            std::slice::from_ref(&p),
            std::slice::from_ref(&r),
            std::slice::from_ref(&d),
        )
        .await
        .unwrap();
    assert!(applied.purchases.is_empty());
    assert!(applied.refunds.is_empty());
    assert!(applied.disputes.is_empty());

    r.status = RefundStatus::Succeeded;
    d.status = DisputeStatus::Lost;
    let applied = f
        .store
        .apply_observations(f.account, &[], &[r], &[d])
        .await
        .unwrap();
    assert_eq!(applied.refunds, vec![(RefundStatus::Succeeded, false)]);
    assert_eq!(applied.disputes, vec!["lost"]);
}

/// The backlog is read in aggregate across the whole inbox and refund
/// operations.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn the_backlog_is_read_in_aggregate() {
    let f = fixture().await;
    assert!(
        f.store
            .enqueue_event("evt_backlog", "v1.refund.updated", "re_backlog")
            .await
            .unwrap()
    );
    let p = purchase("purchase", 1000, 100);
    f.store.record_purchase(f.account, &p).await.unwrap();
    f.store
        .prepare_refund(&refund(&f, &p, RefundAmount::Credits(100)))
        .await
        .unwrap();
    let backlog = f.store.backlog().await.unwrap();
    let work = |kind: &str| {
        backlog
            .work
            .iter()
            .find(|(k, ..)| k == kind)
            .map(|(_, pending, failing, age)| (*pending, *failing, *age))
    };
    let (pending, failing, age) = work("v1.refund.updated").unwrap();
    assert_eq!((pending, failing), (1, 0));
    assert!(age >= 0.0);
    assert_eq!(work("billing.refund.resume").unwrap().0, 1);
    assert_eq!(
        backlog
            .refunds
            .iter()
            .find(|(state, ..)| state == "prepared")
            .map(|(_, count, _)| *count),
        Some(1)
    );
    assert_eq!(backlog.jobs_needing_review, 0);
    assert!(backlog.unmatched.is_empty());
}

/// Issuance pruning walks the table in batches of a bounded number of heap
/// blocks, sparing live keys' rows, and one account service at a time: while
/// another session holds the pruning lock, a pass does nothing. Prunes as a
/// role granted only what the account service's pruning needs (`SELECT` on
/// `issuer_key`'s public columns, `SELECT` and `DELETE` on
/// `credential_issuance`); the allocations go through their foreign key.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn issuance_pruning_runs_in_bounded_batches_one_session_at_a_time() {
    let f = fixture().await;
    let admin = f.pool.get().await.unwrap();
    let schema: String = admin
        .query_one("SELECT current_schema()", &[])
        .await
        .unwrap()
        .get(0);
    let role = format!("{schema}_accounts");
    admin
        .batch_execute(&format!(
            "CREATE ROLE {role} NOLOGIN; GRANT {role} TO CURRENT_USER; \
             GRANT USAGE ON SCHEMA {schema} TO {role}; \
             GRANT SELECT (id, domain_separator, issue_from, issue_until, accept_until) \
                 ON {schema}.issuer_key TO {role}; \
             GRANT SELECT, DELETE ON {schema}.credential_issuance TO {role}"
        ))
        .await
        .unwrap();
    let accounts = f.database.pool_as(&role);

    // A retired key and a live one, their issuances interleaved in the heap.
    let retired: String = admin
        .query_one(
            "INSERT INTO issuer_key(id,private_key_enc,public_key,domain_separator,issue_from,issue_until,accept_until) \
             VALUES(encode(sha256('retired key'::BYTEA),'hex'),'\\x01','retired key'::BYTEA,'test', \
             now()-interval '9 days',now()-interval '8 days',now()-interval '7 days') RETURNING id",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    const PER_KEY: i64 = 300;
    let seed = |from: i64| {
        let (admin, account, keys) = (&admin, f.account, [retired.clone(), f.key.clone()]);
        async move {
            admin
                .execute(
                    "WITH spec AS MATERIALIZED ( \
                         SELECT key, gen_random_uuid() AS ledger, gen_random_uuid() AS issuance \
                         FROM generate_series($3::BIGINT, $3 + $4 - 1) AS n, unnest($2::TEXT[]) AS key), \
                     entries AS ( \
                         INSERT INTO credit_ledger(id,account_id,delta,reason,credential_key_id,credential_credits) \
                         SELECT ledger,$1,-1,'credential_issuance',key,1 FROM spec), \
                     issuances AS ( \
                         INSERT INTO credential_issuance(account_id,idempotency_key,request_digest,issuer_key_id,credits,issuance_id) \
                         SELECT $1,sha256(convert_to(issuance::TEXT,'UTF8')),sha256(convert_to(ledger::TEXT,'UTF8')),key,1,issuance FROM spec) \
                     INSERT INTO credential_issuance_allocation(issuance_id,account_id,issuer_key_id,ledger_entry_id) \
                     SELECT issuance,$1,key,ledger FROM spec",
                    &[&account, &keys.to_vec(), &from, &PER_KEY],
                )
                .await
                .unwrap();
        }
    };
    seed(0).await;
    let count = |key: String| {
        let admin = &admin;
        async move {
            let row = admin
                .query_one(
                    "SELECT (SELECT count(*) FROM credential_issuance WHERE issuer_key_id=$1), \
                            (SELECT count(*) FROM credential_issuance_allocation WHERE issuer_key_id=$1)",
                    &[&key],
                )
                .await
                .unwrap();
            (row.get::<_, i64>(0), row.get::<_, i64>(1))
        }
    };
    const RETAIN: Duration = Duration::from_secs(3600);
    const ONE: NonZeroU32 = NonZeroU32::MIN;

    // While another session holds the lock, neither a batch nor a pass
    // touches anything.
    let mut holder = f.pool.get().await.unwrap();
    let held = holder.transaction().await.unwrap();
    held.execute(
        "SELECT pg_advisory_xact_lock(hashtext('eidola-issuance-prune'), \
         'credential_issuance'::regclass::oid::INTEGER)",
        &[],
    )
    .await
    .unwrap();
    let client = accounts.get().await.unwrap();
    assert_eq!(
        prune_issuance_batch(&client, RETAIN, 0, ONE).await.unwrap(),
        PruneBatch::Busy
    );
    assert_eq!(
        prune_retired_issuances(&accounts, RETAIN, ONE, Duration::ZERO)
            .await
            .unwrap(),
        0
    );
    assert_eq!(count(retired.clone()).await, (PER_KEY, PER_KEY));
    held.rollback().await.unwrap();

    // One block at a time: every batch prunes only part of the retired
    // cohort, and the pass ends once it reaches the end of the table.
    let mut batches = Vec::new();
    let mut from_block = 0;
    loop {
        match prune_issuance_batch(&client, RETAIN, from_block, ONE)
            .await
            .unwrap()
        {
            PruneBatch::Busy => panic!("nothing else holds the lock"),
            PruneBatch::Pruned { pruned, next_block } => {
                batches.push(pruned);
                match next_block {
                    Some(next) => {
                        assert_eq!(next, from_block + 1);
                        from_block = next;
                    }
                    None => break,
                }
            }
        }
    }
    assert!(batches.len() > 1);
    assert!(batches.iter().all(|&pruned| pruned < PER_KEY));
    assert_eq!(batches.iter().sum::<i64>(), PER_KEY);
    assert_eq!(count(retired.clone()).await, (0, 0));
    assert_eq!(count(f.key.clone()).await, (PER_KEY, PER_KEY));

    // A pass that meets the lock after its first batch waits and carries on
    // from where it was.
    seed(PER_KEY).await;
    let pass = tokio::spawn({
        let accounts = accounts.clone();
        async move { prune_retired_issuances(&accounts, RETAIN, ONE, Duration::from_millis(200)).await }
    });
    let contend = async {
        while count(retired.clone()).await.0 == PER_KEY {
            if pass.is_finished() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let held = holder.transaction().await.unwrap();
        held.execute(
            "SELECT pg_advisory_xact_lock(hashtext('eidola-issuance-prune'), \
             'credential_issuance'::regclass::oid::INTEGER)",
            &[],
        )
        .await
        .unwrap();
        let remaining = count(retired.clone()).await;
        assert!(remaining.0 > 0, "the lock was taken before the pass ended");
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert_eq!(count(retired.clone()).await, remaining);
        assert!(!pass.is_finished(), "a pass waits out a busy batch");
        held.rollback().await.unwrap();
    };
    contend.await;
    assert_eq!(pass.await.unwrap().unwrap(), PER_KEY);
    assert_eq!(count(retired.clone()).await, (0, 0));
    assert_eq!(count(f.key.clone()).await, (2 * PER_KEY, 2 * PER_KEY));

    // With nothing left to prune, a pass ends at its first batch.
    assert_eq!(
        prune_issuance_batch(&client, RETAIN, 0, ONE).await.unwrap(),
        PruneBatch::Pruned {
            pruned: 0,
            next_block: None
        }
    );
    drop(client);
    drop(holder);
    accounts.close();
    admin
        .batch_execute(&format!(
            "REVOKE ALL ON ALL TABLES IN SCHEMA {schema} FROM {role}; \
             REVOKE USAGE ON SCHEMA {schema} FROM {role}; DROP ROLE {role}"
        ))
        .await
        .unwrap();
}

/// A subscription period paid `paid` days ago that ends `ends` days from now.
fn period(credits: i64, paid: u64, ends: i64) -> Purchase {
    const DAY: u64 = 86_400;
    let ends_at = Duration::from_secs(ends.unsigned_abs() * DAY);
    Purchase {
        purchased_at: now() - Duration::from_secs(paid * DAY),
        expires_at: if ends < 0 {
            now() - ends_at
        } else {
            now() + ends_at
        },
        kind: PurchaseKind::SubscriptionRenewal,
        ..purchase("in", credits, 1_000)
    }
}

async fn summary(f: &Fixture) -> eidola_billing::balance::BalanceSummary {
    f.store.balance_summary(f.account).await.unwrap()
}

/// The 30-day rate of an account holding just these purchases.
async fn rate(purchases: &[Purchase]) -> i64 {
    let f = fixture().await;
    for p in purchases {
        f.store.record_purchase(f.account, p).await.unwrap();
    }
    summary(&f).await.subscription_grant_30d
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_subscription_grant_is_its_current_periods_monthly_rate() {
    // None, and a one-time purchase, which is no subscription.
    assert_eq!(rate(&[]).await, 0);
    assert_eq!(rate(&[purchase("cs", 5_000, 500)]).await, 0);

    // A month of any length is the whole grant, also when paid late or read
    // on its last day.
    for (paid, ends) in [(0, 28), (10, 20), (0, 31), (30, 1), (0, 5)] {
        assert_eq!(rate(&[period(10_000, paid, ends)]).await, 10_000);
    }
    // Nor does a payment stamped just before its period start add a month.
    let mut early = period(10_000, 0, 31);
    early.purchased_at -= Duration::from_secs(3_600);
    assert_eq!(rate(&[early]).await, 10_000);
    // Longer periods come to the monthly plan they equal, in either kind of
    // year and when paid some days late.
    for (months, paid, ends) in [
        (2, 0, 59),
        (2, 0, 62),
        (3, 0, 89),
        (3, 0, 92),
        (6, 0, 181),
        (6, 0, 184),
        (12, 0, 365),
        (12, 200, 166),
        (12, 0, 345),
        (24, 0, 731),
        (36, 0, 1_095),
    ] {
        assert_eq!(
            rate(&[period(10_000 * months, paid, ends)]).await,
            10_000,
            "{months} months over {} days",
            paid as i64 + ends
        );
    }
    // Rounded down.
    assert_eq!(rate(&[period(10_011, 0, 365)]).await, 834);
    // The largest grant.
    assert_eq!(rate(&[period(i64::MAX, 0, 30)]).await, i64::MAX);

    // A period that has ended is not current, and its renewal counts alone.
    assert_eq!(rate(&[period(10_000, 31, -1)]).await, 0);
    assert_eq!(
        rate(&[period(10_000, 40, -10), period(12_000, 10, 20)]).await,
        12_000
    );
    // Subscriptions current at once are summed, each rounded by itself.
    assert_eq!(
        rate(&[period(10_000, 3, 27), period(120_011, 3, 362)]).await,
        20_000
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn conversions_leave_the_subscription_grant_and_refunds_lower_it() {
    let f = fixture().await;
    let p = period(10_000, 5, 25);
    f.store.record_purchase(f.account, &p).await.unwrap();
    assert_eq!(issue(&f, 4_000, 1).await, "issued");
    let spent = summary(&f).await;
    assert_eq!(spent.available, 6_000);
    assert_eq!(spent.subscription_grant_30d, 10_000);
    assert_eq!(spent.converted_30d, 4_000);

    // A refund takes back unspent credits; releasing it returns them.
    let request = refund(&f, &p, RefundAmount::Credits(5_000));
    f.store.prepare_refund(&request).await.unwrap();
    assert_eq!(summary(&f).await.subscription_grant_30d, 5_000);
    f.store.release_refund(request.id).await.unwrap();
    assert_eq!(summary(&f).await.subscription_grant_30d, 10_000);

    // A chargeback takes what is unspent, and the converted credits stay.
    f.store
        .observe_dispute(f.account, &dispute(&p, 1_000, "lost"))
        .await
        .unwrap();
    let disputed = summary(&f).await;
    assert_eq!(disputed.subscription_grant_30d, 4_000);
    assert_eq!(disputed.converted_30d, 4_000);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn conversions_are_counted_for_thirty_days_and_remembered_for_good() {
    let f = fixture().await;
    let c = f.pool.get().await.unwrap();
    f.store
        .record_purchase(f.account, &purchase("cs", 10_000, 1_000))
        .await
        .unwrap();
    // Credits of no purchase, and a debit that is no conversion.
    for delta in [1_000_i64, -300] {
        c.execute(
            "INSERT INTO credit_ledger(account_id,delta,reason) VALUES($1,$2,'manual_adjustment')",
            &[&f.account, &delta],
        )
        .await
        .unwrap();
    }
    let none = summary(&f).await;
    assert_eq!((none.converted_30d, none.ever_converted), (0, false));

    let converted = async |credits: i64, hours_ago: i32| {
        c.execute(
            "INSERT INTO credit_ledger(account_id,delta,reason,credential_key_id,credential_credits,created_at) \
             VALUES($1,-$2::BIGINT,'credential_issuance',$3,$2,now()-make_interval(hours=>$4))",
            &[&f.account, &credits, &f.key, &hours_ago],
        )
        .await
        .unwrap();
        let s = summary(&f).await;
        (s.converted_30d, s.ever_converted)
    };
    assert_eq!(converted(70, 30 * 24 + 1).await, (0, true));
    assert_eq!(converted(200, 30 * 24 - 1).await, (200, true));
    // One issuance across two lots is counted whole.
    assert_eq!(issue(&f, 10_100, 1).await, "issued");
    assert_eq!(summary(&f).await.converted_30d, 10_300);

    // Another account's conversions are its own.
    let other = Uuid::new_v4();
    c.execute(
        "INSERT INTO account(id,secret_hash) VALUES($1,'test')",
        &[&other],
    )
    .await
    .unwrap();
    let other = f.store.balance_summary(other).await.unwrap();
    assert_eq!((other.converted_30d, other.ever_converted), (0, false));

    // The issuance's row is pruned with its key; the ledger still tells.
    c.execute("DELETE FROM credential_issuance_allocation", &[])
        .await
        .unwrap();
    c.execute("DELETE FROM credential_issuance", &[])
        .await
        .unwrap();
    let pruned = summary(&f).await;
    assert_eq!(
        (pruned.converted_30d, pruned.ever_converted),
        (10_300, true)
    );
}
