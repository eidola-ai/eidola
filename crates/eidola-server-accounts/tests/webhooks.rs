//! The account service's Stripe webhook route and health check against
//! disposable PostgreSQL.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use deadpool_postgres::Pool;
use eidola_server_accounts::{AppState, serve};
use hmac::{Hmac, KeyInit, Mac};
use reqwest::{Client, StatusCode};
use serde_json::json;
use sha2::Sha256;
use uuid::Uuid;

const SECRET: &str = "whsec_receiver_test";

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
        let schema = format!("billing_receiver_{}", Uuid::new_v4().simple());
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

struct Receiver {
    url: String,
    client: Client,
    stop: tokio::sync::oneshot::Sender<()>,
    task: tokio::task::JoinHandle<Result<(), eidola_billing::BillingError>>,
}

impl Receiver {
    async fn start(pool: Pool) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let state = AppState::new(pool, None, None, Some(SECRET.into())).unwrap();
        let task = tokio::spawn(serve(listener, state, async {
            let _ = stopped.await;
        }));
        let client = Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        assert_eq!(
            client
                .get(format!("{url}/healthz"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        Self {
            url,
            client,
            stop,
            task,
        }
    }

    async fn check_probe(&self, path: &str, status: StatusCode, body: &str) {
        let response = self
            .client
            .get(format!("{}{path}", self.url))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), status, "{path}");
        assert_eq!(response.headers()["cache-control"], "no-store");
        assert_eq!(response.text().await.unwrap(), body);
    }

    async fn post(&self, body: Vec<u8>, signature: String) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/webhooks/stripe", self.url))
            .header("content-type", "application/json")
            .header("stripe-signature", signature)
            .body(body)
            .send()
            .await
            .unwrap()
    }

    async fn finish(self) {
        self.stop.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(2), self.task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

fn signature(body: &[u8], secret: &str) -> String {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    signature_at(body, secret, timestamp)
}

fn signature_at(body: &[u8], secret: &str, timestamp: u64) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).unwrap();
    mac.update(timestamp.to_string().as_bytes());
    mac.update(b".");
    mac.update(body);
    format!(
        "t={timestamp},v1={}",
        hex::encode(mac.finalize().into_bytes())
    )
}

/// A thin event notification in the shape Stripe documents. Every member
/// other than the event, type and related object IDs must be dropped.
fn event(id: &str, kind: &str, object_id: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "id": id,
        "object": "v2.core.event",
        "type": kind,
        "created": "2026-01-01T00:00:00.000Z",
        "livemode": false,
        "context": null,
        "reason": {"type": "request", "request": {
            "id": "req_never_persist_this",
            "idempotency_key": "never persist this"
        }},
        "related_object": {
            "id": object_id,
            "type": "refund",
            "url": format!("/v1/never_persist_this/{object_id}")
        },
        "snapshot_event": "evt_never_persist_this"
    }))
    .unwrap()
}

/// A snapshot event, which carries the related object's contents.
fn snapshot_event(id: &str, kind: &str, object_id: &str) -> Vec<u8> {
    serde_json::to_vec(
        &json!({"id":id,"object":"event","type":kind,"data":{"object":{
            "id":object_id,"amount":500,"customer_email":"never persist this"
        }}}),
    )
    .unwrap()
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_acknowledges_committed_identities_and_rejects_conflicting_duplicates() {
    let db = TestDb::new().await;
    // No provider client or Stripe API credentials enter receiver construction.
    let receiver = Receiver::start(db.pool.clone()).await;
    let body = event("evt_durable", "v1.refund.created", "re_durable");
    for _ in 0..2 {
        assert_eq!(
            receiver
                .post(body.clone(), signature(&body, SECRET))
                .await
                .status(),
            StatusCode::OK
        );
        let client = db.pool.get().await.unwrap();
        let rows = client
            .query(
                "SELECT id,kind,object_id,completed_at IS NULL FROM billing_event",
                &[],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<_, String>(0), "evt_durable");
        assert_eq!(rows[0].get::<_, String>(1), "v1.refund.created");
        assert_eq!(rows[0].get::<_, String>(2), "re_durable");
        assert!(rows[0].get::<_, bool>(3));
        let stored: serde_json::Value = client
            .query_one("SELECT to_jsonb(e) FROM billing_event e", &[])
            .await
            .unwrap()
            .get(0);
        let stored = stored.to_string();
        for dropped in [
            "never persist this",
            "never_persist_this",
            "req_",
            "2026-01-01",
        ] {
            assert!(!stored.contains(dropped), "{dropped}");
        }
    }
    let conflicting = event("evt_durable", "v1.refund.created", "re_changed");
    assert_eq!(
        receiver
            .post(conflicting.clone(), signature(&conflicting, SECRET))
            .await
            .status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_never_acknowledges_an_observation_it_failed_to_persist() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute(
            "ALTER TABLE billing_event ADD CONSTRAINT reject_test_write CHECK (false) NOT VALID",
        )
        .await
        .unwrap();
    let body = event("evt_failed", "v1.charge.dispute.created", "dp_failed");
    let response = receiver.post(body.clone(), signature(&body, SECRET)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        !response
            .text()
            .await
            .unwrap()
            .contains("never persist this")
    );
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_checks_signatures_identifiers_and_body_size_before_inserting() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    let valid = event("evt_forged", "v1.charge.dispute.created", "dp_forged");
    assert_eq!(
        receiver
            .post(valid.clone(), signature(&valid, "whsec_wrong"))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    let malformed = event("evt_bad", "v1.refund.created", "../refunds/re_other");
    assert_eq!(
        receiver
            .post(malformed.clone(), signature(&malformed, SECRET))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    // A snapshot event is authentic but refused, whether or not its type has
    // a thin counterpart this receiver supports.
    for snapshot in [
        snapshot_event("evt_snapshot", "refund.created", "re_snapshot"),
        snapshot_event("evt_snapshot", "v1.refund.created", "re_snapshot"),
        snapshot_event("evt_snapshot", "customer.updated", "cus_snapshot"),
    ] {
        let response = receiver
            .post(snapshot.clone(), signature(&snapshot, SECRET))
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            !response
                .text()
                .await
                .unwrap()
                .contains("never persist this")
        );
    }
    let oversized = vec![b' '; 2 * 1024 * 1024 + 1];
    assert_eq!(
        receiver
            .post(oversized.clone(), signature(&oversized, SECRET))
            .await
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    let ignored = event("evt_ignored", "v1.customer.updated", "cus_ignored");
    assert_eq!(
        receiver
            .post(ignored.clone(), signature(&ignored, SECRET))
            .await
            .status(),
        StatusCode::OK
    );
    let count: i64 = db
        .pool
        .get()
        .await
        .unwrap()
        .query_one("SELECT count(*) FROM billing_event", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(count, 0);
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_ignores_unsupported_no_id_events_but_requires_ids_for_supported_events() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    // Some thin event types have no related object.
    let no_meter = serde_json::to_vec(&json!({
        "id":"evt_no_meter", "object":"v2.core.event",
        "type":"v1.billing.meter.no_meter_found", "related_object":null
    }))
    .unwrap();
    assert_eq!(
        receiver
            .post(no_meter.clone(), signature(&no_meter, "whsec_wrong"))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        receiver
            .post(no_meter.clone(), signature(&no_meter, SECRET))
            .await
            .status(),
        StatusCode::OK
    );
    for invalid in [
        json!({"id":"evt_paid", "object":"v2.core.event", "type":"v1.invoice.paid",
            "related_object":null}),
        json!({"id":"evt_paid", "object":"v2.core.event", "type":"v1.invoice.paid",
            "related_object":{"type":"invoice"}}),
        json!({"object":"v2.core.event", "type":"v1.invoice.paid",
            "related_object":{"id":"in_paid"}}),
    ] {
        let body = serde_json::to_vec(&invalid).unwrap();
        assert_eq!(
            receiver
                .post(body.clone(), signature(&body, SECRET))
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
    }
    let count: i64 = db
        .pool
        .get()
        .await
        .unwrap()
        .query_one("SELECT count(*) FROM billing_event", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(count, 0);
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_allows_bounded_clock_skew_but_rejects_ancient_and_far_future_signatures() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    // Exact +/-300s boundaries are covered with a deterministic clock in the
    // verifier tests; leave room for HTTP/database scheduling at this boundary.
    for (name, timestamp, expected) in [
        ("recent", now - 240, StatusCode::OK),
        ("slightly_ahead", now + 1, StatusCode::OK),
        ("ahead", now + 240, StatusCode::OK),
        ("ancient", now - 360, StatusCode::BAD_REQUEST),
        ("far_future", now + 360, StatusCode::BAD_REQUEST),
    ] {
        let body = event(
            &format!("evt_{name}"),
            "v1.refund.created",
            &format!("re_{name}"),
        );
        assert_eq!(
            receiver
                .post(body.clone(), signature_at(&body, SECRET, timestamp))
                .await
                .status(),
            expected
        );
    }
    let count: i64 = db
        .pool
        .get()
        .await
        .unwrap()
        .query_one("SELECT count(*) FROM billing_event", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(count, 3);
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn receiver_accepts_rotating_signatures_and_reports_incompatible_ingress() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    // Receiver admission remains available while execution protocol changes.
    // The worker, not ingress, must refuse an incompatible financial algorithm.
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute("UPDATE billing_protocol SET execution_version=999")
        .await
        .unwrap();
    receiver
        .check_probe("/health/ready", StatusCode::OK, "ok")
        .await;
    // A database without the migration this build needs, whether it has had an
    // earlier one or records none, fails readiness and nothing else.
    for (lose, restore) in [
        (
            "UPDATE schema_migration SET number = 1",
            "UPDATE schema_migration SET number = 3",
        ),
        (
            "DELETE FROM schema_migration",
            "INSERT INTO schema_migration (number, name) VALUES (3, 'restored')",
        ),
    ] {
        let client = db.pool.get().await.unwrap();
        client.batch_execute(lose).await.unwrap();
        receiver
            .check_probe("/health/live", StatusCode::OK, "ok")
            .await;
        receiver
            .check_probe(
                "/health/ready",
                StatusCode::SERVICE_UNAVAILABLE,
                "unavailable",
            )
            .await;
        client.batch_execute(restore).await.unwrap();
        receiver
            .check_probe("/health/ready", StatusCode::OK, "ok")
            .await;
    }
    let body = event("evt_rotation", "v1.refund.created", "re_rotation");
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let matching = signature_at(&body, SECRET, timestamp);
    let other = signature_at(&body, "whsec_rotated", timestamp);
    for (first, second) in [(&matching, &other), (&other, &matching)] {
        let header = format!("{first}, {}", second.split_once(',').unwrap().1);
        assert_eq!(
            receiver.post(body.clone(), header).await.status(),
            StatusCode::OK
        );
    }
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute("UPDATE billing_protocol SET ingress_version=999")
        .await
        .unwrap();
    receiver
        .check_probe("/health/live", StatusCode::OK, "ok")
        .await;
    receiver
        .check_probe(
            "/health/ready",
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
        )
        .await;
    receiver
        .check_probe("/healthz", StatusCode::SERVICE_UNAVAILABLE, "")
        .await;
    assert_eq!(
        receiver
            .post(body.clone(), signature(&body, SECRET))
            .await
            .status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_blocked_ingress_check_fails_only_readiness_and_recovers() {
    let db = TestDb::new().await;
    let receiver = Receiver::start(db.pool.clone()).await;
    let mut locker = db.pool.get().await.unwrap();
    let transaction = locker.transaction().await.unwrap();
    transaction
        .batch_execute("LOCK TABLE billing_protocol IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();

    // The server must answer before the client's five-second timeout.
    receiver
        .check_probe("/health/live", StatusCode::OK, "ok")
        .await;
    receiver
        .check_probe(
            "/health/ready",
            StatusCode::SERVICE_UNAVAILABLE,
            "unavailable",
        )
        .await;
    transaction.rollback().await.unwrap();
    drop(locker);
    receiver
        .check_probe("/health/ready", StatusCode::OK, "ok")
        .await;
    receiver.check_probe("/healthz", StatusCode::OK, "").await;

    receiver.finish().await;
    db.finish().await;
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn shutdown_interrupts_a_blocked_startup_protocol_check() {
    let db = TestDb::new().await;
    let mut locker = db.pool.get().await.unwrap();
    let transaction = locker.transaction().await.unwrap();
    transaction
        .batch_execute("LOCK TABLE billing_protocol IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();

    let (stop, stopped) = tokio::sync::oneshot::channel();
    let shutdown = async {
        let _ = stopped.await;
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let state = AppState::new(db.pool.clone(), None, None, Some(SECRET.into())).unwrap();
    let task = tokio::spawn(serve(listener, state, shutdown));

    // Prove startup reached the blocked database read before signaling, rather
    // than merely exercising an already-ready shutdown future.
    tokio::time::timeout(Duration::from_secs(5), async {
        let relation = format!("{}.billing_protocol", db.schema);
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
    .expect("runtime never reached the blocked protocol check");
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
