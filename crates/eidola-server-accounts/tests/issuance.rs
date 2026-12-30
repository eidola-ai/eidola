//! Credential issuance against PostgreSQL: the debit, its idempotency, the
//! key check under the account lock, the authorization the gateway verifies,
//! and pruning. Each test runs in its own schema of an explicitly selected
//! test database. Run with BILLING_TEST_DATABASE_URL and --ignored.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use anonymous_credits::OsRng;
use anonymous_credits::p384::{Params, PreIssuance};
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use deadpool_postgres::{Hook, Pool};
use eidola_billing::store::{Purchase, Store};
use eidola_common::issuance_authorization::{
    AuthorizationError, AuthorizationKey, AuthorizationKeys, IssuanceAuthorization,
};
use eidola_common::spend_credentials::DOMAIN_SEPARATOR;
use eidola_server_accounts::AppState;
use eidola_server_accounts::credentials::RETENTION_PAST_ACCEPT;
use eidola_server_accounts::db::{self, IssuanceKeyState, IssuanceRecord};
use rand_core::Rng;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tower::ServiceExt;
use uuid::Uuid;

const ACCOUNT_SECRET: &str = "issuance-test-secret";

/// The parameters a client derives from the deployment's domain separator,
/// which every test issuer key is stored with.
fn params() -> Params {
    Params::from_domain_separator(DOMAIN_SEPARATOR).unwrap()
}

struct TestDb {
    pool: Pool,
    /// Connections checked out of `pool`, new or recycled.
    checkouts: Arc<AtomicUsize>,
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
        let schema = format!("billing_issuance_{}", Uuid::new_v4().simple());
        admin
            .batch_execute(&format!("CREATE SCHEMA {schema}"))
            .await
            .unwrap();
        let mut config = eidola_billing::connection::parse_database_url(&url).unwrap();
        config.options(format!("-c search_path={schema},public"));
        let checkouts = Arc::new(AtomicUsize::new(0));
        let count = |checkouts: &Arc<AtomicUsize>| {
            let checkouts = checkouts.clone();
            Hook::sync_fn(move |_, _| {
                checkouts.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };
        let pool = eidola_billing::connection::pool_builder(config, tls)
            .max_size(8)
            .post_create(count(&checkouts))
            .post_recycle(count(&checkouts))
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
            checkouts,
            admin,
            schema,
        }
    }

    /// An open account funded with `credits`.
    async fn funded_account(&self, credits: i64) -> Uuid {
        let id = Uuid::new_v4();
        let hash = eidola_server_accounts::auth::hash_secret(ACCOUNT_SECRET);
        db::insert_account(&self.pool, id, &hash).await.unwrap();
        self.pool
            .get()
            .await
            .unwrap()
            .execute(
                "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
                 VALUES ($1, $2, 'manual_adjustment', 'test funding')",
                &[&id, &credits],
            )
            .await
            .unwrap();
        id
    }

    /// An issuer key row whose windows are the given offsets in seconds from
    /// the database clock. The account service reads only its public columns,
    /// so its private half is a placeholder. Returns its id.
    async fn key(&self, issue_from: f64, issue_until: f64, accept_until: f64) -> String {
        self.key_under(DOMAIN_SEPARATOR, issue_from, issue_until, accept_until)
            .await
    }

    /// [`TestDb::key`], stored with `domain_separator`.
    async fn key_under(
        &self,
        domain_separator: &str,
        issue_from: f64,
        issue_until: f64,
        accept_until: f64,
    ) -> String {
        let mut public_key = [0u8; 32];
        OsRng.fill_bytes(&mut public_key);
        let id = hex::encode(Sha256::digest(public_key));
        self.pool
            .get()
            .await
            .unwrap()
            .execute(
                "INSERT INTO issuer_key (id, private_key_enc, public_key, domain_separator, \
                 issue_from, issue_until, accept_until) VALUES ($1, '\\x00', $2, $6, \
                 clock_timestamp() + make_interval(secs => $3), \
                 clock_timestamp() + make_interval(secs => $4), \
                 clock_timestamp() + make_interval(secs => $5))",
                &[
                    &id,
                    &public_key.as_slice(),
                    &issue_from,
                    &issue_until,
                    &accept_until,
                    &domain_separator,
                ],
            )
            .await
            .unwrap();
        id
    }

    async fn balance(&self, account: Uuid) -> i64 {
        db::get_available_balance(&self.pool, account)
            .await
            .unwrap()
    }

    async fn finish(self) {
        self.pool.close();
        self.admin
            .batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema))
            .await
            .unwrap();
    }
}

/// An issuing key: opened an hour ago, issuing for a day.
const ISSUING: (f64, f64, f64) = (-3_600.0, 86_400.0, 172_800.0);

/// Run `test` on a thread whose stack holds an issuer's `Params`.
fn on_large_stack<F, Fut>(test: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(test())
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A client's blinded issuance request, as CBOR.
fn blinded_request(params: &Params) -> Vec<u8> {
    PreIssuance::random(OsRng)
        .request(params, OsRng)
        .to_cbor()
        .unwrap()
}

async fn post_issuance(
    state: &AppState,
    account: Uuid,
    cbor: &[u8],
    credits: i64,
    idempotency_key: &str,
    issuer_key_id: &str,
) -> (StatusCode, Value) {
    let router = eidola_server_accounts::build_router()
        .with_state(state.clone())
        .split_for_parts()
        .0;
    let auth = format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{account}:{ACCOUNT_SECRET}"))
    );
    let body = json!({
        "issuance_request": URL_SAFE_NO_PAD.encode(cbor),
        "credits": credits,
        "idempotency_key": idempotency_key,
        "issuer_key_id": issuer_key_id,
    });
    let response = router
        .oneshot(
            Request::post("/v1/account/credentials")
                .header("authorization", auth)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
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

/// A fresh issuance behind the terms gate checks a connection out once to
/// authenticate, once for the lookups before the proof check, and once for
/// the terms gate and the debit; a retry answered from what was stored, once
/// after authenticating.
#[test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
fn an_issuance_checks_out_one_connection_per_phase() {
    on_large_stack(|| async {
        let db = TestDb::new().await;
        let state = AppState::new(
            db.pool.clone(),
            None,
            Some(AuthorizationKey::from_bytes([0x11; 32])),
            None,
        )
        .unwrap();
        let account = db.funded_account(5_000).await;
        let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
        for document in ["terms_of_service", "privacy_policy"] {
            let row = db::RequiredDocumentRow {
                document: document.to_string(),
                version: 1,
                sha256: "ab".repeat(32),
                url: "https://example.invalid/terms".to_string(),
            };
            db::record_required_document(&db.pool, &row, None)
                .await
                .unwrap();
            db::insert_acceptance(&db.pool, account, document, 1, &row.sha256)
                .await
                .unwrap();
        }
        let cbor = blinded_request(&params());
        let idem = "3d".repeat(32);

        for expected in [3, 2] {
            let before = db.checkouts.load(Ordering::SeqCst);
            let (status, body) = post_issuance(&state, account, &cbor, 1_000, &idem, &key_id).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(db.checkouts.load(Ordering::SeqCst) - before, expected);
        }
        assert_eq!(db.balance(account).await, 4_000);
        db.finish().await;
    });
}

/// An issuance refused for load answers `503` and debits nothing.
#[test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
fn an_issuance_refused_for_load_debits_nothing() {
    on_large_stack(|| async {
        let db = TestDb::new().await;
        let state = AppState::new(
            db.pool.clone(),
            None,
            Some(AuthorizationKey::from_bytes([0x11; 32])),
            None,
        )
        .unwrap();
        let account = db.funded_account(5_000).await;
        let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
        /// Lets the held checks end when dropped, so a failed test ends too.
        struct Hold(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Hold {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }

        // More checks than the service admits, holding every thread until the
        // answer is in.
        let hold = Hold(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        for _ in 0..4_096 {
            let (checks, held) = (state.proof_checks.clone(), hold.0.clone());
            tokio::spawn(async move {
                let held = move || {
                    while held.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                };
                let _ = checks.check(held).await;
            });
        }
        tokio::task::yield_now().await;

        let (status, body) = post_issuance(
            &state,
            account,
            &blinded_request(&params()),
            1_000,
            &"4e".repeat(32),
            &key_id,
        )
        .await;
        drop(hold);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["type"], "overloaded");
        assert_eq!(db.balance(account).await, 5_000);
        db.finish().await;
    });
}

/// A document version the account has not accepted leaves issuance alone
/// until its date, and refuses it, with nothing debited, from then on.
#[test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
fn an_issuance_is_refused_only_once_a_versions_date_has_passed() {
    on_large_stack(|| async {
        let db = TestDb::new().await;
        let state = AppState::new(
            db.pool.clone(),
            None,
            Some(AuthorizationKey::from_bytes([0x11; 32])),
            None,
        )
        .unwrap();
        let account = db.funded_account(5_000).await;
        let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
        let mut row = db::RequiredDocumentRow {
            document: "terms_of_service".to_string(),
            version: 1,
            sha256: "ab".repeat(32),
            url: "https://example.invalid/terms".to_string(),
        };
        db::record_required_document(&db.pool, &row, None)
            .await
            .unwrap();
        db::insert_acceptance(&db.pool, account, &row.document, 1, &row.sha256)
            .await
            .unwrap();
        row.version = 2;
        row.sha256 = "cd".repeat(32);
        let tomorrow = SystemTime::now() + Duration::from_secs(86_400);
        db::record_required_document(&db.pool, &row, Some(tomorrow))
            .await
            .unwrap();
        let cbor = blinded_request(&params());

        let issue = async |idem: &str| {
            post_issuance(&state, account, &cbor, 1_000, &idem.repeat(32), &key_id).await
        };
        let (status, body) = issue("3d").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        db.pool
            .get()
            .await
            .unwrap()
            .execute(
                "UPDATE required_document_version SET first_required_at=now() WHERE version=2",
                &[],
            )
            .await
            .unwrap();
        let (status, body) = issue("4e").await;
        assert_eq!(status, StatusCode::PRECONDITION_REQUIRED, "{body}");
        assert_eq!(db.balance(account).await, 4_000);
        db.finish().await;
    });
}

/// Issuance through the endpoint: the authorization verifies under the
/// gateway's authorization keys for exactly the request and amount the client
/// sent, under the issuer key it named, and for no other request or key; a
/// retry under the same idempotency key is authorized again and not debited
/// again, under whichever authorization key the service holds by then; a
/// mismatched retry, a request whose proof does not verify, one over the
/// size bound, a key that has stopped issuing and one that does not issue
/// yet are refused before any debit; and a fresh idempotency key is a fresh
/// issuance.
#[test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
fn an_issuance_is_authorized_once_debited_once_and_verifies_only_for_its_request() {
    on_large_stack(|| async {
        let db = TestDb::new().await;
        let key = AuthorizationKey::from_bytes([0x11; 32]);
        let accepted = AuthorizationKeys::from(key.clone());
        let state = AppState::new(db.pool.clone(), None, Some(key), None).unwrap();
        let account = db.funded_account(5_000).await;
        let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
        let params = params();
        let cbor = blinded_request(&params);
        let idem = "5a".repeat(32);

        let (status, first) = post_issuance(&state, account, &cbor, 1_000, &idem, &key_id).await;
        assert_eq!(status, StatusCode::OK, "{first}");
        assert_eq!(first["issuer_key_id"], key_id.as_str());
        assert_eq!(first["credits"], 1_000);
        assert_eq!(db.balance(account).await, 4_000);

        // What the gateway checks: this authorization key, this request, this
        // amount, this issuer key.
        let authorization =
            IssuanceAuthorization::decode(first["authorization"].as_str().unwrap()).unwrap();
        authorization.verify(&accepted, &cbor).unwrap();
        assert_eq!(hex::encode(authorization.issuer_key_id()), key_id);
        assert_eq!(authorization.credits(), 1_000);
        // Not for another client's request, and not under another key.
        let other = blinded_request(&params);
        assert_eq!(
            authorization.verify(&accepted, &other),
            Err(AuthorizationError::BadTag)
        );
        let stranger = AuthorizationKeys::from(AuthorizationKey::from_bytes([0x22; 32]));
        assert_eq!(
            authorization.verify(&stranger, &cbor),
            Err(AuthorizationError::UnknownKey)
        );

        // The same request again: the same authorization, no second debit.
        let (status, again) = post_issuance(&state, account, &cbor, 1_000, &idem, &key_id).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(again["authorization"], first["authorization"]);
        assert_eq!(again["issuance_id"], first["issuance_id"]);
        assert_eq!(db.balance(account).await, 4_000);

        // After the authorization key is rotated, the retry is authorized
        // under the new key, and still not debited.
        let rotated = AuthorizationKey::from_bytes([0x33; 32]);
        let rotated_state =
            AppState::new(db.pool.clone(), None, Some(rotated.clone()), None).unwrap();
        let (status, after) =
            post_issuance(&rotated_state, account, &cbor, 1_000, &idem, &key_id).await;
        assert_eq!(status, StatusCode::OK, "{after}");
        assert_eq!(after["issuance_id"], first["issuance_id"]);
        let reauthorized =
            IssuanceAuthorization::decode(after["authorization"].as_str().unwrap()).unwrap();
        reauthorized
            .verify(&AuthorizationKeys::from(rotated), &cbor)
            .unwrap();
        assert_eq!(
            reauthorized.verify(&accepted, &cbor),
            Err(AuthorizationError::UnknownKey)
        );
        assert_eq!(db.balance(account).await, 4_000);

        // A request whose proof does not verify against the key's parameters
        // (made for another deployment's) would be refused by the gateway, so
        // it is refused here, undebited; so is one over the size bound.
        let foreign = blinded_request(&Params::new("someone", "else", "x", "y"));
        let oversized = vec![0u8; 4_096];
        for request in [&foreign, &oversized] {
            let (status, _) =
                post_issuance(&state, account, request, 1_000, &"4c".repeat(32), &key_id).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
        assert_eq!(db.balance(account).await, 4_000);

        // The same idempotency key with another amount or request: refused.
        for (request, credits) in [(&cbor, 2_000), (&other, 1_000)] {
            let (status, _) =
                post_issuance(&state, account, request, credits, &idem, &key_id).await;
            assert_eq!(status, StatusCode::CONFLICT);
        }
        assert_eq!(db.balance(account).await, 4_000);

        // A key that has stopped issuing is final; an unknown key reads the
        // same; one that does not issue yet is to be tried again.
        let retired = db.key(-172_800.0, -3_600.0, 86_400.0).await;
        let pending = db.key(86_400.0, 172_800.0, 259_200.0).await;
        for (key, expected) in [
            (retired.as_str(), StatusCode::CONFLICT),
            ("00".repeat(32).as_str(), StatusCode::CONFLICT),
            (pending.as_str(), StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let (status, _) =
                post_issuance(&state, account, &other, 1_000, &"6b".repeat(32), key).await;
            assert_eq!(status, expected, "under {key}");
        }
        assert_eq!(db.balance(account).await, 4_000);

        // A key stored with another deployment's domain separator is one the
        // gateway would never sign under: refused, undebited, even for a
        // request made under that separator's parameters.
        let foreign_key = db
            .key_under("ACT-v1:someone:else:x:y", ISSUING.0, ISSUING.1, ISSUING.2)
            .await;
        for request in [&other, &foreign] {
            let (status, _) = post_issuance(
                &state,
                account,
                request,
                1_000,
                &"6c".repeat(32),
                &foreign_key,
            )
            .await;
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        }
        assert_eq!(db.balance(account).await, 4_000);

        // A fresh idempotency key is a fresh issuance.
        let (status, fresh) =
            post_issuance(&state, account, &other, 1_000, &"7c".repeat(32), &key_id).await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(fresh["issuance_id"], first["issuance_id"]);
        assert_eq!(db.balance(account).await, 3_000);
        db.finish().await;
    });
}

/// Without an authorization key nothing is debited: issuance answers `503`.
#[test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
fn issuance_without_an_authorization_key_debits_nothing() {
    on_large_stack(|| async {
        let db = TestDb::new().await;
        let state = AppState::new(db.pool.clone(), None, None, None).unwrap();
        let account = db.funded_account(5_000).await;
        let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
        let cbor = blinded_request(&params());
        let (status, _) =
            post_issuance(&state, account, &cbor, 1_000, &"5a".repeat(32), &key_id).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(db.balance(account).await, 5_000);
        db.finish().await;
    });
}

/// Two issuances of one account's whole balance cannot both pass the
/// balance check: the second waits for the first, then sees the balance it
/// spent. Without that, a client sending issuances in parallel converts its
/// balance into anonymous credentials once per request.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn concurrent_issuances_cannot_spend_one_balance_twice() {
    let db = TestDb::new().await;
    let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    let account = db.funded_account(1_000).await;

    // Another balance mutation takes the whole balance, as every one does
    // under the account lock, and has not committed.
    let mut first = db.pool.get().await.unwrap();
    let tx = first.transaction().await.unwrap();
    tx.execute(
        "SELECT 1 FROM account WHERE id = $1 FOR UPDATE",
        &[&account],
    )
    .await
    .unwrap();
    tx.execute(
        "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
         VALUES ($1, -1000, 'manual_adjustment', 'test')",
        &[&account],
    )
    .await
    .unwrap();

    // The second must wait for it rather than read the same balance.
    let second = {
        let pool = db.pool.clone();
        let key_id = key_id.clone();
        tokio::spawn(async move {
            db::record_credential_issuance(
                &db::checkout(&pool).await.unwrap(),
                account,
                &[3u8; 32],
                &[0u8; 32],
                &key_id,
                1_000,
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        !second.is_finished(),
        "a second debit of the same account ran while the first was open"
    );
    tx.commit().await.unwrap();
    assert_eq!(
        second.await.unwrap().unwrap(),
        IssuanceRecord::Insufficient,
        "the second issuance was granted out of a balance already spent"
    );
    assert_eq!(db.balance(account).await, 0);
    drop(first);
    db.finish().await;
}

/// The debit reads the unexpired lots once, under the account lock: it never
/// takes from an expired lot, takes the earliest expiry first and
/// never-expiring credits last, and refuses an amount the lots' total cannot
/// cover even when the positive lots alone could.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_debit_takes_unexpired_lots_in_expiry_order_against_their_total() {
    let db = TestDb::new().await;
    let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    // A never-expiring credit of 100.
    let account = db.funded_account(100).await;
    let store = Store::new(db.pool.clone());
    let day = Duration::from_secs(86_400);
    let now = SystemTime::now();
    let purchase =
        |name: &str, credits: i64, purchased_at: SystemTime, expires_at: SystemTime| Purchase {
            id: format!("{name}_{}", Uuid::new_v4()),
            account_id: account,
            charge_id: None,
            payment_intent: None,
            invoice_id: None,
            currency: "usd".into(),
            paid_minor: 0,
            credits,
            expires_at,
            purchased_at,
            kind: "purchase".into(),
        };
    let expired = purchase("expired", 1_000, now - 2 * day, now - day);
    let later = purchase("later", 300, now, now + 2 * day);
    let sooner = purchase("sooner", 200, now, now + day);
    for p in [&expired, &later, &sooner] {
        store.record_purchase(p).await.unwrap();
    }
    let issue = |n: u8, credits: i64| {
        let pool = db.pool.clone();
        let key_id = key_id.clone();
        async move {
            db::record_credential_issuance(
                &db::checkout(&pool).await.unwrap(),
                account,
                &[n; 32],
                &[n; 32],
                &key_id,
                credits,
            )
            .await
            .unwrap()
        }
    };
    assert_eq!(db.balance(account).await, 600);
    assert_eq!(issue(1, 601).await, IssuanceRecord::Insufficient);
    let IssuanceRecord::Issued { issuance_id } = issue(2, 550).await else {
        panic!("an issuance the unexpired lots cover is debited");
    };
    let taken: Vec<(Option<String>, i64)> = db
        .pool
        .get()
        .await
        .unwrap()
        .query(
            "SELECT cl.purchase_id, cl.credential_credits FROM credit_ledger cl \
             JOIN credential_issuance_allocation ca ON ca.ledger_entry_id = cl.id \
             WHERE ca.issuance_id = $1 ORDER BY cl.created_at, cl.id",
            &[&issuance_id],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| (row.get(0), row.get(1)))
        .collect();
    assert_eq!(
        taken,
        [
            (Some(sooner.id.clone()), 200),
            (Some(later.id.clone()), 300),
            (None, 50),
        ]
    );
    assert_eq!(db.balance(account).await, 50);

    // Drive the never-expiring credits below zero, then fund a fresh lot:
    // the lot alone holds 500, but the account's total is 400.
    db.pool
        .get()
        .await
        .unwrap()
        .execute(
            "INSERT INTO credit_ledger (account_id, delta, reason, memo) \
             VALUES ($1, -150, 'manual_adjustment', 'test')",
            &[&account],
        )
        .await
        .unwrap();
    assert_eq!(db.balance(account).await, -100);
    store
        .record_purchase(&purchase("fresh", 500, now, now + day))
        .await
        .unwrap();
    assert_eq!(db.balance(account).await, 400);
    assert_eq!(issue(3, 500).await, IssuanceRecord::Insufficient);
    assert!(matches!(issue(4, 400).await, IssuanceRecord::Issued { .. }));
    assert_eq!(db.balance(account).await, 0);
    db.finish().await;
}

/// A retry racing its own original: two attempts under one idempotency key,
/// released together, debit once and both find the one stored issuance.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn an_issuance_racing_its_own_retry_is_debited_once() {
    let db = TestDb::new().await;
    let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    let account = db.funded_account(5_000).await;

    // Hold the account lock so both attempts queue behind it.
    let mut holder = db.pool.get().await.unwrap();
    let tx = holder.transaction().await.unwrap();
    tx.execute(
        "SELECT 1 FROM account WHERE id = $1 FOR UPDATE",
        &[&account],
    )
    .await
    .unwrap();
    let attempt = || {
        let pool = db.pool.clone();
        let key_id = key_id.clone();
        tokio::spawn(async move {
            db::record_credential_issuance(
                &db::checkout(&pool).await.unwrap(),
                account,
                &[9u8; 32],
                &[1u8; 32],
                &key_id,
                1_000,
            )
            .await
        })
    };
    let a = attempt();
    let b = attempt();
    tokio::time::sleep(Duration::from_millis(300)).await;
    tx.commit().await.unwrap();
    let outcomes = [a.await.unwrap().unwrap(), b.await.unwrap().unwrap()];

    let issued: Vec<_> = outcomes
        .iter()
        .filter_map(|o| match o {
            IssuanceRecord::Issued { issuance_id } => Some(*issuance_id),
            _ => None,
        })
        .collect();
    let stored: Vec<_> = outcomes
        .iter()
        .filter_map(|o| match o {
            IssuanceRecord::Stored(s) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(issued.len(), 1, "exactly one attempt debits: {outcomes:?}");
    assert_eq!(
        stored.len(),
        1,
        "the other finds what it stored: {outcomes:?}"
    );
    assert_eq!(stored[0].issuance_id, issued[0]);
    assert_eq!(db.balance(account).await, 4_000);
    drop(holder);
    db.finish().await;
}

/// An issuance held behind the account lock past the statement limit fails
/// with nothing debited, as any database error does, and its retry under the
/// same idempotency key debits once the lock is free.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn an_issuance_held_past_the_statement_limit_debits_nothing() {
    use eidola_billing::connection::STATEMENT_TIMEOUT;

    let db = TestDb::new().await;
    let key_id = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    let account = db.funded_account(5_000).await;
    let record = async || {
        db::record_credential_issuance(
            &db::checkout(&db.pool).await.unwrap(),
            account,
            &[9u8; 32],
            &[1u8; 32],
            &key_id,
            1_000,
        )
        .await
    };

    let mut holder = db.pool.get().await.unwrap();
    let tx = holder.transaction().await.unwrap();
    tx.execute(
        "SELECT 1 FROM account WHERE id = $1 FOR UPDATE",
        &[&account],
    )
    .await
    .unwrap();
    let held = tokio::time::timeout(STATEMENT_TIMEOUT + Duration::from_secs(3), record())
        .await
        .expect("an issuance waited past the statement limit");
    assert!(held.is_err(), "{held:?}");
    tx.rollback().await.unwrap();
    assert_eq!(db.balance(account).await, 5_000);

    assert!(matches!(
        record().await.unwrap(),
        IssuanceRecord::Issued { .. }
    ));
    assert!(matches!(record().await.unwrap(), IssuanceRecord::Stored(_)));
    assert_eq!(db.balance(account).await, 4_000);
    drop(holder);
    db.finish().await;
}

/// Pruning runs under the same statement limit as a request: each batch is
/// sized to finish far inside it. A batch held past it, here on a row lock,
/// ends the pass with an error instead of holding a connection, keeps what
/// earlier batches committed, and the next pass prunes what is left.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn a_pruning_batch_held_past_the_statement_limit_leaves_the_rest_to_the_next_pass() {
    use eidola_billing::connection::STATEMENT_TIMEOUT;

    let db = TestDb::new().await;
    let retired = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    let account = db.funded_account(5_000).await;
    db::record_credential_issuance(
        &db::checkout(&db.pool).await.unwrap(),
        account,
        &[1u8; 32],
        &[0u8; 32],
        &retired,
        100,
    )
    .await
    .unwrap();
    db.pool
        .get()
        .await
        .unwrap()
        .execute(
            "UPDATE issuer_key SET issue_from = clock_timestamp() - interval '10 days', \
             issue_until = clock_timestamp() - interval '9 days', \
             accept_until = clock_timestamp() - interval '8 days' WHERE id = $1",
            &[&retired],
        )
        .await
        .unwrap();
    let prune = || {
        db::prune_expired_issuances(
            &db.pool,
            RETENTION_PAST_ACCEPT,
            std::num::NonZeroU32::MIN,
            Duration::ZERO,
        )
    };

    let mut holder = db.pool.get().await.unwrap();
    let held = holder.transaction().await.unwrap();
    held.execute(
        "SELECT 1 FROM credential_issuance WHERE issuer_key_id = $1 FOR UPDATE",
        &[&retired],
    )
    .await
    .unwrap();
    let stalled = tokio::time::timeout(STATEMENT_TIMEOUT + Duration::from_secs(3), prune())
        .await
        .expect("a pruning batch waited past the statement limit");
    assert!(stalled.is_err(), "{stalled:?}");
    held.commit().await.unwrap();
    drop(holder);

    assert_eq!(prune().await.unwrap(), 1);
    db.finish().await;
}

/// Stored issuances go with their key's nullifiers, and not before.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn stored_issuances_are_pruned_on_their_keys_deadline() {
    let db = TestDb::new().await;
    // Both issuing while an issuance is recorded under each; then one is
    // given windows that closed long ago.
    let retired = db.key(ISSUING.0, ISSUING.1, ISSUING.2).await;
    let live = db.key(-7_200.0, 86_400.0, 172_800.0).await;
    let account = db.funded_account(5_000).await;
    for (idem, key) in [([1u8; 32], &retired), ([2u8; 32], &live)] {
        let outcome = db::record_credential_issuance(
            &db::checkout(&db.pool).await.unwrap(),
            account,
            &idem,
            &[0u8; 32],
            key,
            100,
        )
        .await
        .unwrap();
        assert!(matches!(outcome, IssuanceRecord::Issued { .. }));
    }
    db.pool
        .get()
        .await
        .unwrap()
        .execute(
            "UPDATE issuer_key SET issue_from = clock_timestamp() - interval '10 days', \
             issue_until = clock_timestamp() - interval '9 days', \
             accept_until = clock_timestamp() - interval '8 days' WHERE id = $1",
            &[&retired],
        )
        .await
        .unwrap();
    assert!(
        db::prune_expired_issuances(
            &db.pool,
            RETENTION_PAST_ACCEPT,
            std::num::NonZeroU32::MIN,
            Duration::ZERO
        )
        .await
        .unwrap()
            >= 1
    );
    assert!(
        db::find_credential_issuance(&db::checkout(&db.pool).await.unwrap(), account, &[1u8; 32])
            .await
            .unwrap()
            .is_none(),
        "a retired key's stored issuance survived pruning"
    );
    assert!(
        db::find_credential_issuance(&db::checkout(&db.pool).await.unwrap(), account, &[2u8; 32])
            .await
            .unwrap()
            .is_some(),
        "a live key's stored issuance was pruned"
    );
    db.finish().await;
}

/// An attempt that passed the key check and then stalled across its key's
/// issue window never debits once a retry has been refused for that key: the
/// client abandons on that refusal, so a later debit would charge the account
/// for a credential it never receives. Both decisions are taken under the
/// account lock on the database clock.
#[tokio::test]
#[ignore = "requires BILLING_TEST_DATABASE_URL"]
async fn an_attempt_stalled_past_its_keys_window_never_debits_after_a_retry_is_refused() {
    let db = TestDb::new().await;
    let key_id = db.key(-86_400.0, 2.0, 86_400.0).await;
    let account = db.funded_account(5_000).await;
    let idem = [7u8; 32];

    // While the window is open, nothing is final: the original may land.
    assert_eq!(
        db::resolve_issuance_key(
            &db::checkout(&db.pool).await.unwrap(),
            account,
            &idem,
            &key_id
        )
        .await
        .unwrap(),
        IssuanceKeyState::Issuing
    );

    tokio::time::sleep(Duration::from_millis(2_500)).await;

    // The retry, refused for the retired key: the verdict the client abandons
    // the issuance on.
    assert_eq!(
        db::resolve_issuance_key(
            &db::checkout(&db.pool).await.unwrap(),
            account,
            &idem,
            &key_id
        )
        .await
        .unwrap(),
        IssuanceKeyState::Retired
    );
    // The original, arriving at the debit only now, debits nothing.
    assert_eq!(
        db::record_credential_issuance(
            &db::checkout(&db.pool).await.unwrap(),
            account,
            &idem,
            &[1u8; 32],
            &key_id,
            1_000,
        )
        .await
        .unwrap(),
        IssuanceRecord::Retired
    );
    assert_eq!(db.balance(account).await, 5_000);
    assert!(
        db::find_credential_issuance(&db::checkout(&db.pool).await.unwrap(), account, &idem)
            .await
            .unwrap()
            .is_none()
    );
    db.finish().await;
}
