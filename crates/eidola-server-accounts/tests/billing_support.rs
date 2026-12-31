//! Billing boundary tests use a separate schema in an explicitly selected test
//! database. Run with BILLING_TEST_DATABASE_URL and --ignored.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::{Body, Bytes, to_bytes},
    extract::State,
    http::{Method, Request, StatusCode, Uri},
    response::IntoResponse,
};
use base64::Engine;
use eidola_billing::stripe::StripeClient;
use eidola_postgres::test_support::TestDatabase;
use eidola_server_accounts::AppState;
use serde_json::{Value, json};
use tower::ServiceExt;
use uuid::Uuid;

const ACCOUNT_SECRET: &str = "billing-boundary-secret";

struct TestDb(TestDatabase);

impl std::ops::Deref for TestDb {
    type Target = TestDatabase;

    fn deref(&self) -> &TestDatabase {
        &self.0
    }
}

impl TestDb {
    async fn new() -> Self {
        Self(TestDatabase::new(eidola_schema::SCHEMA).await)
    }

    fn state(&self, stripe: Option<StripeClient>) -> AppState {
        AppState::new(self.pool.clone(), stripe, None, None).unwrap()
    }

    async fn account(&self, customer: &str, state: &str) -> Uuid {
        let id = Uuid::new_v4();
        let hash = eidola_server_accounts::auth::hash_secret(ACCOUNT_SECRET);
        self.pool.get().await.unwrap().execute(
            "INSERT INTO account (id, secret_hash, stripe_customer_id, billing_state, billing_close_requested_at) VALUES ($1,$2,$3,$4,CASE WHEN $4 = 'open' THEN NULL ELSE clock_timestamp() END)",
            &[&id,&hash,&customer,&state],
        ).await.unwrap();
        id
    }
}

fn router(state: AppState) -> axum::Router {
    eidola_server_accounts::build_router()
        .with_state(state)
        .split_for_parts()
        .0
}

fn auth(account: Uuid) -> String {
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{account}:{ACCOUNT_SECRET}"))
    )
}

async fn accepted_versions(fixture: &TestDb, account: Uuid) -> Vec<i64> {
    let read = "SELECT version FROM account_acceptance WHERE account_id=$1 ORDER BY version";
    let c = fixture.pool.get().await.unwrap();
    let rows = c.query(read, &[&account]).await.unwrap();
    rows.iter().map(|r| r.get(0)).collect()
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn acceptance_is_bound_to_the_exact_document_version_and_keeps_history() {
    use eidola_server_accounts::db::{self, RequiredDocumentRow};

    let fixture = TestDb::new().await;
    let account = fixture.account("cus_terms", "open").await;
    let first = RequiredDocumentRow {
        document: "terms_of_service".into(),
        version: 1,
        sha256: "a".repeat(64),
        url: "https://example.test/terms".into(),
    };
    db::record_required_document(&fixture.pool, &first, None)
        .await
        .unwrap();
    for (document, version, hash) in [
        ("terms_of_service", 2, first.sha256.clone()),
        ("terms_of_service", 1, "b".repeat(64)),
        ("privacy_policy", 1, first.sha256.clone()),
    ] {
        assert!(
            db::insert_acceptance(&fixture.pool, account, document, version, &hash)
                .await
                .is_err()
        );
    }
    assert!(accepted_versions(&fixture, account).await.is_empty());
    let app = router(fixture.state(None));
    // The balance read is how an owner learns of a requirement before a
    // conversion is refused: it names what is outstanding, and nothing else.
    let outstanding = || async {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/account/balances")
                    .header("authorization", auth(account))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        response_json(response, StatusCode::OK).await["terms_outstanding"].clone()
    };
    assert_eq!(outstanding().await, json!(["terms_of_service"]));
    let accept = |hash: &str| {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/account/terms")
            .header("authorization", auth(account))
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"document":"terms_of_service","sha256":hash}).to_string(),
            ))
            .unwrap()
    };
    assert_eq!(
        app.clone()
            .oneshot(accept(&first.sha256))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(outstanding().await, json!([]));
    let c = fixture.pool.get().await.unwrap();
    let read = "SELECT accepted_at FROM account_acceptance WHERE account_id=$1 AND version=1";
    let accepted: SystemTime = c.query_one(read, &[&account]).await.unwrap().get(0);
    assert_eq!(
        app.clone()
            .oneshot(accept(&first.sha256))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        c.query_one(read, &[&account])
            .await
            .unwrap()
            .get::<_, SystemTime>(0),
        accepted
    );

    let second = RequiredDocumentRow {
        version: 2,
        sha256: "b".repeat(64),
        ..first.clone()
    };
    db::record_required_document(&fixture.pool, &second, None)
        .await
        .unwrap();
    assert_eq!(outstanding().await, json!(["terms_of_service"]));
    assert_eq!(
        app.clone()
            .oneshot(accept(&first.sha256))
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    assert_eq!(
        app.clone()
            .oneshot(accept(&second.sha256))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(outstanding().await, json!([]));
    assert_eq!(accepted_versions(&fixture, account).await, [1, 2]);
    assert_eq!(
        c.query_one(read, &[&account])
            .await
            .unwrap()
            .get::<_, SystemTime>(0),
        accepted
    );
    drop(c);
}

#[derive(Debug, Clone)]
struct ProviderRequest {
    method: Method,
    uri: String,
    body: String,
}

#[derive(Clone)]
struct Provider {
    requests: Arc<Mutex<Vec<ProviderRequest>>>,
    responses: Arc<HashMap<String, Value>>,
}

async fn provider_request(
    State(provider): State<Provider>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> impl IntoResponse {
    let response = provider.responses.get(uri.path()).cloned();
    provider.requests.lock().unwrap().push(ProviderRequest {
        method,
        uri: uri.to_string(),
        body: String::from_utf8(body.to_vec()).unwrap(),
    });
    match response {
        Some(value) => (StatusCode::OK, axum::Json(value)),
        None => (
            StatusCode::NOT_FOUND,
            axum::Json(json!({"error":{"type":"invalid_request_error"}})),
        ),
    }
}

async fn stripe(responses: HashMap<String, Value>) -> (StripeClient, Provider) {
    let provider = Provider {
        requests: Arc::default(),
        responses: Arc::new(responses),
    };
    let app = axum::Router::new()
        .fallback(provider_request)
        .with_state(provider.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let _ = rustls::crypto::CryptoProvider::install_default(eidola_tls::provider());
    (
        StripeClient::new("sk_test".into()).with_base_url(format!("http://{address}")),
        provider,
    )
}

fn empty_provider() -> HashMap<String, Value> {
    [
        "/charges",
        "/checkout/sessions",
        "/invoices",
        "/subscriptions",
    ]
    .into_iter()
    .map(|path| (path.into(), json!({"data":[],"has_more":false})))
    .collect()
}

fn repair_request(method: &str, account: Uuid) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri("/v1/account/reconcile")
        .header("authorization", auth(account))
        .body(Body::empty())
        .unwrap()
}

async fn response_json(response: axum::response::Response, status: StatusCode) -> Value {
    let actual = response.status();
    let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
    assert_eq!(actual, status, "{}", String::from_utf8_lossy(&bytes));
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn repair_is_durable_without_stripe_and_survives_terms_closure_and_gateway_restart() {
    let db = TestDb::new().await;
    // A newer executor can retain the same stable ingress protocol. This old
    // gateway must still enqueue/read repairs without executing billing code.
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute("UPDATE billing_protocol SET execution_version=2")
        .await
        .unwrap();
    let own = db.account("cus_own", "open").await;
    let other = db.account("cus_other", "open").await;
    db.pool.get().await.unwrap().execute(
        "INSERT INTO required_document_version(document,version,sha256,url) VALUES ('terms_of_service',2,$1,'https://example.test/terms')",
        &[&"ab".repeat(32)],
    ).await.unwrap();
    for (index, state) in ["open", "closed"].into_iter().enumerate() {
        db.pool
            .get()
            .await
            .unwrap()
            .execute(
                "UPDATE account SET billing_state=$2, billing_close_requested_at=CASE WHEN $2='open' THEN NULL ELSE COALESCE(billing_close_requested_at,clock_timestamp()) END WHERE id=$1",
                &[&own, &state],
            )
            .await
            .unwrap();
        // This gateway has no Stripe client. Neither enqueue nor status reads
        // may perform provider work or require accepted terms/an open account.
        let mut request = repair_request("POST", own);
        *request.uri_mut() = format!("/v1/account/reconcile?account_id={other}&customer=cus_other")
            .parse()
            .unwrap();
        let response = router(db.state(None)).oneshot(request).await.unwrap();
        let status = response_json(response, StatusCode::ACCEPTED).await;
        assert_eq!(status["state"], "pending");
        assert_eq!(status["requested_generation"], index + 1);
        assert_eq!(status["completed_generation"], 0);
        assert!(status["report"].is_null());
        // A fresh application state proves the request is durable, not a
        // process-local notification. Foreign query parameters cannot scope it.
        let response = router(db.state(None))
            .oneshot(repair_request("GET", own))
            .await
            .unwrap();
        assert_eq!(response_json(response, StatusCode::OK).await, status);
    }
    let response = router(db.state(None))
        .oneshot(repair_request("GET", other))
        .await
        .unwrap();
    let status = response_json(response, StatusCode::OK).await;
    assert_eq!(status["state"], "idle");
    assert_eq!(status["requested_generation"], 0);
    assert!(status["report"].is_null());
    let rows = db
        .pool
        .get()
        .await
        .unwrap()
        .query("SELECT kind, object_id FROM billing_event", &[])
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get::<_, String>(0), "billing.account.reconcile");
    assert_eq!(rows[0].get::<_, String>(1), own.to_string());
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn repair_rejects_caller_chosen_effects_without_enqueuing_work() {
    let db = TestDb::new().await;
    let own = db.account("cus_own", "open").await;
    let other = db.account("cus_other", "open").await;
    let response = router(db.state(None)).oneshot(Request::builder().method("POST")
        .uri("/v1/account/reconcile")
        .header("authorization", auth(own)).header("content-type", "application/json")
        .body(Body::from(json!({"account_id":other,"customer":"cus_other","credits":999999,"charge_id":"ch_other"}).to_string())).unwrap())
        .await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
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
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn repair_and_status_require_account_authentication() {
    let db = TestDb::new().await;
    for method in ["POST", "GET"] {
        let response = router(db.state(None))
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri("/v1/account/reconcile")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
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
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn failed_durable_repair_write_is_not_accepted() {
    let db = TestDb::new().await;
    let own = db.account("cus_own", "open").await;
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute(
            "ALTER TABLE billing_event ADD CONSTRAINT reject_test_write CHECK (false) NOT VALID",
        )
        .await
        .unwrap();
    let response = router(db.state(None))
        .oneshot(repair_request("POST", own))
        .await
        .unwrap();
    assert!(response.status().is_server_error());
}

fn checkout_request(account: Uuid) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/account/checkout")
        .header("authorization", auth(account))
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"price_id":"price_1","success_url":"https://example.test/paid",
                "cancel_url":"https://example.test/canceled"})
            .to_string(),
        ))
        .unwrap()
}

fn checkout_provider() -> HashMap<String, Value> {
    let mut responses = empty_provider();
    responses.insert("/prices/price_1".into(), json!({"id":"price_1","active":true,"currency":"usd",
        "unit_amount":1500,"type":"one_time","recurring":null,"lookup_key":null,
        "product":{"id":"prod_1","name":"Credits","description":null,"metadata":{"credits":"20000000"}}}));
    responses.insert(
        "/checkout/sessions".into(),
        json!({"url":"https://checkout.stripe.test/session"}),
    );
    responses
}

/// Every price offered is one checkout accepts.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_price_checkout_would_refuse_is_not_listed() {
    let db = TestDb::new().await;
    let price = |id: &str, credits: &str| {
        json!({"id":id,"active":true,"currency":"usd","unit_amount":1500,"type":"one_time",
            "recurring":null,"lookup_key":null,
            "product":{"id":"prod_1","name":"Credits","description":null,"metadata":{"credits":credits}}})
    };
    let (stripe, _) = stripe(HashMap::from([(
        "/prices".into(),
        json!({"data":[price("price_zero","0"),price("price_1","20000000"),price("price_debt","-1")],
            "has_more":false}),
    )]))
    .await;
    let response = router(db.state(Some(stripe)))
        .oneshot(Request::get("/v1/prices").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let listed = response_json(response, StatusCode::OK).await;
    let ids: Vec<_> = listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|price| price["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["price_1"]);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn checkout_reports_active_account_work_as_retryable_without_calling_stripe() {
    let db = TestDb::new().await;
    let own = db.account("cus_own", "open").await;
    let (stripe, provider) = stripe(checkout_provider()).await;
    let app = router(db.state(Some(stripe)));
    let guard = eidola_billing::store::Store::new(db.pool.clone())
        .lock_reconciliation(own)
        .await
        .unwrap();

    let response = app.clone().oneshot(checkout_request(own)).await.unwrap();
    let error = response_json(response, StatusCode::SERVICE_UNAVAILABLE).await;
    assert_eq!(error["error"]["type"], "service_unavailable");
    assert!(provider.requests.lock().unwrap().is_empty());

    guard.release().await.unwrap();
    let response = app.oneshot(checkout_request(own)).await.unwrap();
    let checkout = response_json(response, StatusCode::OK).await;
    assert_eq!(
        checkout["checkout_url"],
        "https://checkout.stripe.test/session"
    );
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn checkout_snapshots_the_selected_grant_and_closure_refuses_new_checkout() {
    let db = TestDb::new().await;
    db.pool
        .get()
        .await
        .unwrap()
        .batch_execute("UPDATE billing_protocol SET execution_version=2")
        .await
        .unwrap();
    let own = db.account("cus_own", "open").await;
    let (stripe, provider) = stripe(checkout_provider()).await;
    let app = router(db.state(Some(stripe)));
    let response = app.clone().oneshot(checkout_request(own)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let requests = provider.requests.lock().unwrap().clone();
    let create = requests
        .iter()
        .find(|request| request.method == Method::POST && request.uri == "/checkout/sessions")
        .unwrap();
    assert!(
        create
            .body
            .contains("metadata%5Beidola_credits%5D=20000000")
    );
    assert!(
        create
            .body
            .contains("payment_intent_data%5Bmetadata%5D%5Beidola_credits%5D=20000000")
    );
    assert!(
        create
            .body
            .contains("metadata%5Beidola_expiry%5D=purchase_year")
    );
    let calls = requests.len();
    drop(requests);
    db.pool
        .get()
        .await
        .unwrap()
        .execute(
            "UPDATE account SET billing_state='closed', billing_close_requested_at=clock_timestamp() WHERE id=$1",
            &[&own],
        )
        .await
        .unwrap();
    let response = app.oneshot(checkout_request(own)).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert_eq!(provider.requests.lock().unwrap().len(), calls);
}

#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn late_invoice_payment_records_cash_and_original_expiry_without_spendable_credit() {
    let db = TestDb::new().await;
    let own = db.account("cus_own", "open").await;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let mut responses = empty_provider();
    responses.insert(
        "/charges".into(),
        json!({"has_more":false,"data":[{
        "id":"ch_late","customer":"cus_own","payment_intent":"pi_late",
        "amount":1500,"amount_refunded":0,"currency":"usd","paid":true,
        "captured":true,"status":"succeeded","created":now-60}]}),
    );
    responses.insert("/refunds".into(), json!({"has_more":false,"data":[]}));
    responses.insert("/disputes".into(), json!({"has_more":false,"data":[]}));
    responses.insert(
        "/payment_intents/pi_late".into(),
        json!({"id":"pi_late","customer":"cus_own",
        "latest_charge":"ch_late","status":"succeeded","currency":"usd","amount_received":1500}),
    );
    responses.insert(
        "/invoice_payments".into(),
        json!({"has_more":false,"data":[{
        "id":"inpay_late","invoice":"in_late","status":"paid","amount_paid":1500,"currency":"usd",
        "payment":{"type":"payment_intent","payment_intent":"pi_late"}}]}),
    );
    responses.insert("/invoices".into(), json!({"has_more":false,"data":[{
        "id":"in_late","customer":"cus_own","status":"paid","amount_paid":1500,
        "total":1500,"starting_balance":0,"currency":"usd","billing_reason":"subscription_cycle",
        "parent":{"type":"subscription_details","subscription_details":{"subscription":"sub_late",
            "metadata":{"eidola_schema":"1","eidola_credits":"20000000","eidola_expiry":"billing_period","eidola_price":"price_late"}}},
        "lines":{"has_more":false,"data":[{"id":"il_late","quantity":1,
            "period":{"start":now-2600000,"end":now-3600},
            "pricing":{"type":"price_details","price_details":{"price":"price_late"}},
            "parent":{"type":"subscription_item_details","subscription_item_details":{"proration":false}}}]},
        "status_transitions":{"paid_at":now-60}}]}));
    let (stripe, provider) = stripe(responses).await;
    let response = router(db.state(None))
        .oneshot(repair_request("POST", own))
        .await
        .unwrap();
    let pending = response_json(response, StatusCode::ACCEPTED).await;
    assert_eq!(pending["state"], "pending");
    assert!(provider.requests.lock().unwrap().is_empty());
    // The independently deployed worker executes the financial workflow.
    let result = eidola_billing::service::BillingService::new(db.pool.clone(), stripe)
        .drain_events(32)
        .await
        .unwrap();
    assert_eq!(result.completed, 1);
    let response = router(db.state(None))
        .oneshot(repair_request("GET", own))
        .await
        .unwrap();
    let status = response_json(response, StatusCode::OK).await;
    assert_eq!(status["state"], "complete");
    assert_eq!(status["requested_generation"], 1);
    assert_eq!(status["completed_generation"], 1);
    let report = &status["report"];
    assert_eq!(report["purchases"], 1);
    assert!(
        report["review"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["reason"] == "paid_after_service_period")
    );
    let client = db.pool.get().await.unwrap();
    let row = client
        .query_one(
            "SELECT paid_minor, expires_at <= purchased_at, account_id FROM billing_purchase \
             WHERE id='in_late'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, i64>(0), 1500);
    assert!(row.get::<_, bool>(1));
    assert_eq!(
        eidola_billing::balance::available_balance(&client, row.get(2))
            .await
            .unwrap(),
        0
    );
    let response = router(db.state(None))
        .oneshot(repair_request("POST", own))
        .await
        .unwrap();
    let again = response_json(response, StatusCode::ACCEPTED).await;
    assert_eq!(again["state"], "pending");
    assert_eq!(again["requested_generation"], 2);
    assert_eq!(again["completed_generation"], 1);
    assert_eq!(again["report"], status["report"]);
}

/// The account's `terms_outstanding` and `terms_upcoming`.
async fn terms_lists(app: &axum::Router, account: Uuid) -> (Value, Value) {
    let request = Request::builder()
        .uri("/v1/account/balances")
        .header("authorization", auth(account))
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let balances = response_json(response, StatusCode::OK).await;
    (
        balances["terms_outstanding"].clone(),
        balances["terms_upcoming"].clone(),
    )
}

/// Existing accounts are held to a version from the date it names, and to the
/// earliest date among the versions they skipped, while new accounts are held
/// to the latest at once. The gate and the balance read agree throughout.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_dated_version_holds_existing_accounts_from_the_earliest_date_they_skipped() {
    use eidola_server_accounts::{db, terms};
    use sha2::Digest;

    let fixture = TestDb::new().await;
    let (stripe, _provider) = stripe(checkout_provider()).await;
    let app = router(fixture.state(Some(stripe)));
    let c = fixture.pool.get().await.unwrap();

    // The site: only the terms are published there.
    let site = Arc::new(Mutex::new(String::new()));
    let served = site.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let route = axum::routing::get(move || async move { served.lock().unwrap().clone() });
    let server = axum::Router::new().route("/terms/source.md", route);
    tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
    let http = reqwest::Client::new();
    // Publish a version, poll, and return the hash that accepts it.
    let publish = async |version: i64, front_matter: &str| {
        let source = format!("+++\nversion = {version}\n{front_matter}\n+++\n\n# Terms\n");
        *site.lock().unwrap() = source.clone();
        terms::poll_once(&fixture.pool, &http, &base).await;
        hex::encode(sha2::Sha256::digest(source))
    };
    let accept = async |account: Uuid, sha256: &str| {
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/account/terms")
            .header("authorization", auth(account))
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"document":"terms_of_service","sha256":sha256}).to_string(),
            ))
            .unwrap();
        app.clone().oneshot(request).await.unwrap().status()
    };
    let checkout = async |account: Uuid| {
        let response = app.clone().oneshot(checkout_request(account)).await;
        response.unwrap().status()
    };
    let recorded = async || -> i64 {
        let count = "SELECT count(*) FROM required_document_version";
        c.query_one(count, &[]).await.unwrap().get(0)
    };
    let outstanding = (json!(["terms_of_service"]), json!([]));
    let clear = (json!([]), json!([]));
    let upcoming = |version: i64, required_at: &str| {
        let document =
            json!({"document":"terms_of_service","version":version,"required_at":required_at});
        (json!([]), json!([document]))
    };

    // Undated: required of everyone on sight.
    let prompt = fixture.account("cus_prompt", "open").await;
    let late = fixture.account("cus_late", "open").await;
    let v1 = publish(1, "").await;
    for account in [prompt, late] {
        assert_eq!(terms_lists(&app, account).await, outstanding);
        assert_eq!(checkout(account).await, StatusCode::PRECONDITION_REQUIRED);
        assert_eq!(accept(account, &v1).await, StatusCode::NO_CONTENT);
        assert_eq!(terms_lists(&app, account).await, clear);
    }

    // Dated: only an account that has accepted nothing is blocked before it.
    let v2 = publish(2, "required_from = \"2090-01-01\"").await;
    let grace = upcoming(2, "2090-01-01T12:00:00Z");
    assert_eq!(terms_lists(&app, late).await, grace);
    assert_eq!(checkout(late).await, StatusCode::OK);
    let fresh = fixture.account("cus_fresh", "open").await;
    assert_eq!(terms_lists(&app, fresh).await, outstanding);
    assert_eq!(checkout(fresh).await, StatusCode::PRECONDITION_REQUIRED);
    assert_eq!(accept(fresh, &v2).await, StatusCode::NO_CONTENT);
    assert_eq!(terms_lists(&app, fresh).await, clear);

    // A date that cannot be read records nothing.
    for bad in ["\"2090-02-29\"", "\"soon\"", "2089-01-01", ""] {
        publish(3, &format!("required_from = {bad}")).await;
        assert_eq!(recorded().await, 2, "{bad}");
    }
    assert_eq!(terms_lists(&app, late).await, grace);

    // A newer version shortens the deadline, and never extends it.
    let v3 = publish(3, "required_from = \"2089-01-01\"").await;
    let shortened = upcoming(3, "2089-01-01T12:00:00Z");
    assert_eq!(terms_lists(&app, late).await, shortened);
    let v4 = publish(4, "required_from = \"2095-01-01\"").await;
    let kept = upcoming(4, "2089-01-01T12:00:00Z");
    assert_eq!(terms_lists(&app, late).await, kept);
    // An account that skipped nothing sooner has the newest version's date.
    let current = fixture.account("cus_current", "open").await;
    db::insert_acceptance(&fixture.pool, current, "terms_of_service", 3, &v3)
        .await
        .unwrap();
    let own = upcoming(4, "2095-01-01T12:00:00Z");
    assert_eq!(terms_lists(&app, current).await, own);

    // Version 3's date passes, with version 4 already out and not yet due.
    c.execute(
        "UPDATE required_document_version SET first_required_at=now() WHERE version=3",
        &[],
    )
    .await
    .unwrap();
    for account in [prompt, late] {
        assert_eq!(terms_lists(&app, account).await, outstanding);
        assert_eq!(checkout(account).await, StatusCode::PRECONDITION_REQUIRED);
    }
    assert_eq!(terms_lists(&app, current).await, own);
    assert_eq!(accept(prompt, &v3).await, StatusCode::CONFLICT);
    assert_eq!(accept(prompt, &v4).await, StatusCode::NO_CONTENT);
    assert_eq!(terms_lists(&app, prompt).await, clear);
    assert_eq!(checkout(prompt).await, StatusCode::OK);

    // A version published after the date has passed does not reopen it.
    let v5 = publish(5, "required_from = \"2096-01-01\"").await;
    let next = upcoming(5, "2096-01-01T12:00:00Z");
    assert_eq!(terms_lists(&app, prompt).await, next);
    assert_eq!(terms_lists(&app, late).await, outstanding);
    assert_eq!(accept(late, &v5).await, StatusCode::NO_CONTENT);
    assert_eq!(terms_lists(&app, late).await, clear);

    // Each document stands on its own, and a first version's date spares no
    // one, since every account has accepted nothing before it.
    let privacy = db::RequiredDocumentRow {
        document: "privacy_policy".into(),
        version: 1,
        sha256: "c".repeat(64),
        url: "https://example.test/privacy".into(),
    };
    let tomorrow = SystemTime::now() + std::time::Duration::from_secs(86_400);
    db::record_required_document(&fixture.pool, &privacy, Some(tomorrow))
        .await
        .unwrap();
    assert_eq!(
        terms_lists(&app, prompt).await,
        (json!(["privacy_policy"]), next.1)
    );

    // A date already past means from the moment of recording.
    publish(6, "required_from = \"2020-01-01\"").await;
    let since: bool = c
        .query_one(
            "SELECT first_required_at BETWEEN now() - interval '1 minute' AND now() \
             FROM required_document_version WHERE version=6",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(since);
    assert_eq!(
        terms_lists(&app, prompt).await,
        (json!(["privacy_policy", "terms_of_service"]), json!([]))
    );
    drop(c);
}

/// Send `method path` as `account`, and return its answer with the paths
/// Stripe was asked for meanwhile, in order.
async fn asked(
    app: &axum::Router,
    provider: &Provider,
    account: Uuid,
    (method, path): (&str, &str),
    status: StatusCode,
) -> (Value, Vec<String>) {
    provider.requests.lock().unwrap().clear();
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("authorization", auth(account))
        .body(Body::empty())
        .unwrap();
    let answer = response_json(app.clone().oneshot(request).await.unwrap(), status).await;
    let requests = provider.requests.lock().unwrap();
    let paths = requests
        .iter()
        .map(|r| format!("{} {}", r.method, r.uri.split('?').next().unwrap()))
        .collect();
    (answer, paths)
}

/// Reading the subscription asks Stripe for nothing but the subscription: a
/// portal session is a write, and its latency would hold up the answer. The
/// portal asks Stripe about a subscription only when no recorded payment
/// already shows a relationship to manage.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn the_subscription_read_and_the_portal_ask_stripe_for_no_more_than_they_need() {
    const READ: (&str, &str) = ("GET", "/v1/account/subscription");
    const PORTAL: (&str, &str) = ("POST", "/v1/account/portal");
    let db = TestDb::new().await;
    let mut responses = empty_provider();
    responses.insert(
        "/billing_portal/sessions".into(),
        json!({"url":"https://billing.stripe.test/session"}),
    );
    let (stripe, provider) = stripe(responses).await;
    let app = router(db.state(Some(stripe)));

    let new = db.account("cus_new", "open").await;
    let (answer, paths) = asked(&app, &provider, new, READ, StatusCode::OK).await;
    assert_eq!(answer["state"], "none");
    assert_eq!(paths, ["GET /subscriptions"]);
    let (_, paths) = asked(&app, &provider, new, PORTAL, StatusCode::NOT_FOUND).await;
    assert_eq!(paths, ["GET /subscriptions"]);

    let paid = db.account("cus_paid", "open").await;
    db.pool
        .get()
        .await
        .unwrap()
        .execute(
            "WITH operation AS (INSERT INTO billing_operation(account_id,kind,reason) \
                 VALUES ($1,'purchase','test') RETURNING id) \
             INSERT INTO billing_purchase(id,account_id,operation_id,currency,paid_minor,credits, \
                 expires_at,purchased_at,kind) \
             SELECT 'free',$1,id,'usd',0,100,now()+interval '1 day',now(),'purchase' FROM operation",
            &[&paid],
        )
        .await
        .unwrap();
    let (answer, paths) = asked(&app, &provider, paid, READ, StatusCode::OK).await;
    assert_eq!(answer["state"], "inactive");
    assert_eq!(paths, ["GET /subscriptions"]);
    let (answer, paths) = asked(&app, &provider, paid, PORTAL, StatusCode::OK).await;
    assert_eq!(answer["portal_url"], "https://billing.stripe.test/session");
    assert_eq!(paths, ["POST /billing_portal/sessions"]);
}
