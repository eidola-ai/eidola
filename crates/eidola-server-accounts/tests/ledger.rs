//! The ledger endpoint against PostgreSQL: cursor pages in `(created_at, id)`
//! order, their bounds, and that an entry committed after a cursor was handed
//! out is never behind it. Each test runs in its own schema of an explicitly
//! selected test database. Run with BILLING_TEST_DATABASE_URL and --ignored.

use std::time::Duration;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use base64::Engine;
use deadpool_postgres::Pool;
use eidola_server_accounts::AppState;
use eidola_server_accounts::db;
use serde_json::Value;
use tower::ServiceExt;
use uuid::Uuid;

const ACCOUNT_SECRET: &str = "ledger-test-secret";

struct TestDb {
    pool: Pool,
    admin: tokio_postgres::Client,
    schema: String,
}

impl TestDb {
    async fn new() -> Self {
        let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
        let url = std::env::var("BILLING_TEST_DATABASE_URL")
            .expect("set BILLING_TEST_DATABASE_URL to a dedicated test database");
        let tls = eidola_billing::connection::tls_connector(
            std::env::var("DATABASE_SSL_CERT").ok().as_deref(),
        )
        .unwrap();
        let (admin, connection) = eidola_billing::connection::parse_database_url(&url)
            .unwrap()
            .connect(tls.clone())
            .await
            .unwrap();
        tokio::spawn(async move { connection.await.unwrap() });
        admin
            .batch_execute("SELECT pg_advisory_lock(812441); CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA public; SELECT pg_advisory_unlock(812441)")
            .await
            .unwrap();
        let schema = format!("billing_ledger_{}", Uuid::new_v4().simple());
        admin
            .batch_execute(&format!("CREATE SCHEMA {schema}"))
            .await
            .unwrap();
        let mut config = eidola_billing::connection::parse_database_url(&url).unwrap();
        config.options(format!("-c search_path={schema},public"));
        let pool = eidola_billing::connection::pool_builder(config, tls)
            .max_size(8)
            .build()
            .unwrap();
        pool.get()
            .await
            .unwrap()
            .batch_execute(eidola_schema::SCHEMA)
            .await
            .unwrap();
        Self {
            pool,
            admin,
            schema,
        }
    }

    async fn account(&self) -> Uuid {
        let id = Uuid::new_v4();
        let hash = eidola_server_accounts::auth::hash_secret(ACCOUNT_SECRET);
        db::insert_account(&self.pool, id, &hash).await.unwrap();
        id
    }

    /// A manual credit, through the same column defaults every writer uses.
    async fn credit(&self, account: Uuid, credits: i64) {
        self.pool
            .get()
            .await
            .unwrap()
            .execute(
                "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
                 VALUES ($1, $2, 'manual_adjustment', 'test')",
                &[&account, &credits],
            )
            .await
            .unwrap();
    }

    /// The account's entry ids in the order the endpoint promises.
    async fn ids(&self, account: Uuid) -> Vec<String> {
        self.pool
            .get()
            .await
            .unwrap()
            .query(
                "SELECT id FROM credit_ledger WHERE account_id = $1 ORDER BY created_at, id",
                &[&account],
            )
            .await
            .unwrap()
            .iter()
            .map(|row| row.get::<_, Uuid>(0).to_string())
            .collect()
    }

    async fn finish(self) {
        self.pool.close();
        self.admin
            .batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema))
            .await
            .unwrap();
    }
}

async fn get_ledger(state: &AppState, account: Uuid, query: &str) -> (StatusCode, Value) {
    let router = eidola_server_accounts::build_router()
        .with_state(state.clone())
        .split_for_parts()
        .0;
    let auth = format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{account}:{ACCOUNT_SECRET}"))
    );
    let response = router
        .oneshot(
            Request::get(format!("/v1/account/ledger{query}"))
                .header("authorization", auth)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn page_ids(page: &Value) -> Vec<String> {
    page["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap().to_string())
        .collect()
}

/// Following `next_cursor` reads every entry once, in `(created_at, id)`
/// order, including several entries written in one transaction;
/// no parameters read the first page; the last page has no cursor; a limit
/// out of bounds, a malformed cursor and another account's entry are refused.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn cursor_pages_read_every_entry_once_in_order() {
    let db = TestDb::new().await;
    let state = AppState::new(db.pool.clone(), None, None, None).unwrap();
    let account = db.account().await;
    for credits in [100, 200, 300, 400] {
        db.credit(account, credits).await;
    }
    // Several entries written in one transaction.
    let mut c = db.pool.get().await.unwrap();
    let tx = c.transaction().await.unwrap();
    for credits in [500_i64, 600] {
        tx.execute(
            "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
             VALUES ($1, $2, 'manual_adjustment', 'test')",
            &[&account, &credits],
        )
        .await
        .unwrap();
    }
    tx.commit().await.unwrap();
    drop(c);
    db.credit(account, -50).await;
    let expected = db.ids(account).await;

    let (status, all) = get_ledger(&state, account, "").await;
    assert_eq!(status, StatusCode::OK, "{all}");
    assert_eq!(page_ids(&all), expected);
    assert!(all.get("next_cursor").is_none());

    let mut read = Vec::new();
    let mut query = "?limit=2".to_string();
    let mut pages = 0;
    loop {
        let (status, page) = get_ledger(&state, account, &query).await;
        assert_eq!(status, StatusCode::OK, "{page}");
        let ids = page_ids(&page);
        assert!(ids.len() <= 2);
        read.extend(ids);
        pages += 1;
        match page.get("next_cursor").and_then(Value::as_str) {
            Some(cursor) => {
                assert_eq!(Some(cursor), read.last().map(String::as_str));
                query = format!("?limit=2&cursor={cursor}");
            }
            None => break,
        }
    }
    assert_eq!(read, expected);
    assert_eq!(pages, expected.len().div_ceil(2));

    let stranger = db.account().await;
    db.credit(stranger, 1).await;
    let foreign = db.ids(stranger).await.remove(0);
    for query in [
        "?limit=0".to_string(),
        "?limit=1001".to_string(),
        "?limit=many".to_string(),
        "?cursor=not-an-entry".to_string(),
        format!("?cursor={foreign}"),
        format!("?cursor={}", Uuid::new_v4()),
    ] {
        let (status, body) = get_ledger(&state, account, &query).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
    }
    let (status, page) = get_ledger(&state, account, "?limit=1000").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(page_ids(&page), expected);
    db.finish().await;
}

/// A writer whose transaction began before a cursor was handed out, but
/// which wrote and committed after, still lands after that cursor: an
/// entry's time is read when it is written, under the account lock, not when
/// its transaction began.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn an_entry_committed_later_is_never_behind_a_cursor() {
    let db = TestDb::new().await;
    let state = AppState::new(db.pool.clone(), None, None, None).unwrap();
    let account = db.account().await;
    db.credit(account, 1_000).await;

    let mut late = db.pool.get().await.unwrap();
    let late = late.transaction().await.unwrap();
    late.execute("SELECT now()", &[]).await.unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    db.credit(account, -10).await;
    let (status, page) = get_ledger(&state, account, "").await;
    assert_eq!(status, StatusCode::OK);
    let cursor = page_ids(&page).pop().unwrap();

    // As every ledger writer does: the account lock, then the entry.
    late.execute(
        "SELECT 1 FROM account WHERE id = $1 FOR UPDATE",
        &[&account],
    )
    .await
    .unwrap();
    late.execute(
        "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
         VALUES ($1, -20, 'manual_adjustment', 'test')",
        &[&account],
    )
    .await
    .unwrap();
    late.commit().await.unwrap();

    let (status, next) = get_ledger(&state, account, &format!("?cursor={cursor}")).await;
    assert_eq!(status, StatusCode::OK, "{next}");
    let deltas: Vec<i64> = next["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["delta"].as_i64().unwrap())
        .collect();
    assert_eq!(deltas, [-20], "the later debit is missing after the cursor");
    db.finish().await;
}
