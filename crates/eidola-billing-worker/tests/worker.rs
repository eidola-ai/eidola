//! The worker's runtime against disposable PostgreSQL.

use std::time::Duration;

use deadpool_postgres::Pool;
use eidola_billing::service::BillingService;
use eidola_billing::stripe::StripeClient;
use eidola_billing_worker::runtime::work;
use uuid::Uuid;

struct TestDb {
    pool: Pool,
    admin: tokio_postgres::Client,
    schema: String,
}

impl TestDb {
    async fn new() -> Self {
        let _ = eidola_tls::provider().install_default();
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
        admin.batch_execute("SELECT pg_advisory_lock(812441); CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA public; SELECT pg_advisory_unlock(812441)")
            .await.unwrap();
        let schema = format!("billing_worker_{}", Uuid::new_v4().simple());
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

    async fn finish(self) {
        self.pool.close();
        self.admin
            .batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema))
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn worker_shutdown_interrupts_a_blocked_startup_check() {
    for table in ["billing_protocol", "schema_migration"] {
        shutdown_interrupts_a_startup_blocked_on(table).await;
    }
}

async fn shutdown_interrupts_a_startup_blocked_on(table: &str) {
    let db = TestDb::new().await;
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
    db.finish().await;
}
