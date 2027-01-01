//! The balances endpoint against PostgreSQL: the facts that size a client's
//! automatic conversions, on the wire. What each counts is tested with the
//! query, in `eidola-billing`. Run with BILLING_TEST_DATABASE_URL and
//! --ignored.

use std::time::{Duration, SystemTime};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use base64::Engine;
use eidola_billing::observation::{Purchase, PurchaseKind};
use eidola_billing::store::Store;
use eidola_postgres::test_support::TestDatabase;
use eidola_server_accounts::{AppState, auth, db};
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

const ACCOUNT_SECRET: &str = "balances-test-secret";

async fn balances(state: &AppState, account: Uuid) -> Value {
    let router = eidola_server_accounts::build_router()
        .with_state(state.clone())
        .split_for_parts()
        .0;
    let credentials =
        base64::engine::general_purpose::STANDARD.encode(format!("{account}:{ACCOUNT_SECRET}"));
    let response = router
        .oneshot(
            Request::get("/v1/account/balances")
                .header("authorization", format!("Basic {credentials}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn balances_carry_the_grant_and_the_conversions() {
    let database = TestDatabase::new(eidola_schema::SCHEMA).await;
    let state = AppState::new(database.pool.clone(), None, None, None).unwrap();
    let account = Uuid::new_v4();
    db::insert_account(&database.pool, account, &auth::hash_secret(ACCOUNT_SECRET))
        .await
        .unwrap();

    let empty = balances(&state, account).await;
    assert_eq!(empty["available"], json!(0));
    assert_eq!(empty["subscription_grant_30d"], json!(0));
    assert_eq!(empty["converted_30d"], json!(0));
    assert_eq!(empty["ever_converted"], json!(false));

    let now = SystemTime::now();
    let mut guard = Store::new(database.pool.clone())
        .lock_reconciliation(account)
        .await
        .unwrap();
    guard
        .apply_observations(
            &[Purchase {
                id: "in_year".into(),
                charge_id: Some("ch_year".into()),
                payment_intent: None,
                invoice_id: None,
                currency: "usd".into(),
                paid_minor: 12_000,
                credits: 120_000,
                purchased_at: now,
                expires_at: now + Duration::from_secs(365 * 86_400),
                kind: PurchaseKind::SubscriptionStart,
            }],
            &[],
            &[],
        )
        .await
        .unwrap();
    guard.release().await.unwrap();
    database
        .pool
        .get()
        .await
        .unwrap()
        .batch_execute(&format!(
            "INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, \
                 issue_from, issue_until, accept_until) \
             VALUES (encode(sha256('key'), 'hex'), '\\x00', 'key', 'test', now(), \
                 now() + interval '1 day', now() + interval '2 days'); \
             INSERT INTO credit_ledger (account_id, delta, reason, purchase_id, expires_at, \
                 credential_key_id, credential_credits) \
             SELECT '{account}', -3000, 'credential_issuance', id, expires_at, \
                 encode(sha256('key'), 'hex'), 3000 FROM billing_purchase"
        ))
        .await
        .unwrap();

    let converted = balances(&state, account).await;
    assert_eq!(converted["available"], json!(117_000));
    assert_eq!(converted["subscription_grant_30d"], json!(10_000));
    assert_eq!(converted["converted_30d"], json!(3_000));
    assert_eq!(converted["ever_converted"], json!(true));
}
