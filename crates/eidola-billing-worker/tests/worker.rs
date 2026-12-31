//! The worker's runtime against disposable PostgreSQL.

use std::time::Duration;

use eidola_billing::service::BillingService;
use eidola_billing::stripe::StripeClient;
use eidola_billing_worker::runtime::work;
use eidola_postgres::test_support::TestDatabase;

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn worker_shutdown_interrupts_a_blocked_startup_check() {
    for table in ["billing_protocol", "schema_migration"] {
        shutdown_interrupts_a_startup_blocked_on(table).await;
    }
}

async fn shutdown_interrupts_a_startup_blocked_on(table: &str) {
    let db = TestDatabase::new(eidola_schema::SCHEMA).await;
    let mut locker = db.pool.get().await.unwrap();
    let transaction = locker.transaction().await.unwrap();
    transaction
        .batch_execute(&format!("LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE"))
        .await
        .unwrap();

    let (stop, stopped) = tokio::sync::oneshot::channel();
    let shutdown = async {
        let _ = stopped.await;
    };
    let stripe =
        StripeClient::new("sk_test_unused".into()).with_base_url("http://127.0.0.1:9".into());
    let task = tokio::spawn(work(
        BillingService::new(db.pool.clone(), stripe),
        32,
        Duration::from_secs(5),
        shutdown,
    ));

    // Prove startup reached the blocked database read before signaling, rather
    // than merely exercising an already-ready shutdown future.
    tokio::time::timeout(Duration::from_secs(5), async {
        let relation = format!("{}.{table}", db.schema);
        loop {
            let blocked: bool = db
                .admin
                .query_one(
                    "SELECT EXISTS(SELECT 1 FROM pg_locks WHERE relation=$1::text::regclass \
                     AND mode='AccessShareLock' AND NOT granted)",
                    &[&relation],
                )
                .await
                .unwrap()
                .get(0);
            if blocked {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("runtime never reached the blocked check");
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("shutdown waited for the blocked startup query")
        .unwrap()
        .unwrap();

    // The lock was held throughout the completion assertion above.
    transaction.rollback().await.unwrap();
    drop(locker);
}
