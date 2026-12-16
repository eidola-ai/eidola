//! Queries over the account tables of the shared schema
//! (`crates/eidola-schema/schema.sql`). The one balance mutation here is the
//! issuance debit ([`record_credential_issuance`]); every other one goes
//! through `eidola_billing::store`. Of `issuer_key` it reads only public
//! columns.

use std::time::SystemTime;

use deadpool_postgres::{Object, Pool};
use tokio_postgres::types::ToSql;
use uuid::Uuid;

use crate::error::ServerError;

/// Log-safe rendering of a `tokio_postgres` error: its `Display` (a fixed
/// string per error kind) plus the SQLSTATE when one exists. Never its
/// `Debug`, which quotes row values from the server's message and DETAIL.
pub(crate) fn db_error_summary(e: &tokio_postgres::Error) -> String {
    match e.code() {
        Some(code) => format!("{e} (sqlstate {})", code.code()),
        None => e.to_string(),
    }
}

fn failed(what: &str) -> impl FnOnce(tokio_postgres::Error) -> ServerError + '_ {
    move |e| ServerError::Internal(format!("{what} failed: {}", db_error_summary(&e)))
}

/// Check a connection out of `pool` (timed, `eidola_billing::connection::checkout`).
/// A request that runs several statements in turn checks out once and passes
/// the connection along.
pub async fn checkout(pool: &Pool) -> Result<Object, ServerError> {
    eidola_billing::connection::checkout(pool)
        .await
        .map_err(|e| ServerError::Internal(format!("db pool error: {e}")))
}

// --- Accounts ---

/// A row from the `account` table.
pub struct AccountRow {
    pub id: Uuid,
    pub secret_hash: String,
    pub stripe_customer_id: Option<String>,
    pub billing_state: String,
    pub created_at: SystemTime,
}

fn map_account(row: &tokio_postgres::Row) -> AccountRow {
    AccountRow {
        id: row.get("id"),
        secret_hash: row.get("secret_hash"),
        stripe_customer_id: row.get("stripe_customer_id"),
        billing_state: row.get("billing_state"),
        created_at: row.get("created_at"),
    }
}

/// Insert a new account and return its `created_at` timestamp.
pub async fn insert_account(
    pool: &Pool,
    id: Uuid,
    secret_hash: &str,
) -> Result<SystemTime, ServerError> {
    let row = checkout(pool)
        .await?
        .query_one(
            "INSERT INTO account (id, secret_hash) VALUES ($1, $2) RETURNING created_at",
            &[&id, &secret_hash],
        )
        .await
        .map_err(failed("insert account"))?;
    Ok(row.get("created_at"))
}

/// Retrieve an account by ID.
pub async fn get_account_by_id(pool: &Pool, id: Uuid) -> Result<AccountRow, ServerError> {
    checkout(pool)
        .await?
        .query_opt(
            "SELECT id, secret_hash, stripe_customer_id, billing_state, created_at \
             FROM account WHERE id = $1",
            &[&id],
        )
        .await
        .map_err(failed("query account"))?
        .as_ref()
        .map(map_account)
        .ok_or_else(|| ServerError::NotFound {
            message: "account not found".to_string(),
        })
}

/// Set the Stripe customer ID on an account (only if currently NULL).
///
/// Returns the customer ID that is now set on the account. If another request
/// raced and set it first, the existing value is returned instead of the
/// provided one.
pub async fn set_stripe_customer_id(
    pool: &Pool,
    id: Uuid,
    customer_id: &str,
) -> Result<String, ServerError> {
    let rows_updated = checkout(pool)
        .await?
        .execute(
            "UPDATE account SET stripe_customer_id = $1, updated_at = now() \
             WHERE id = $2 AND stripe_customer_id IS NULL",
            &[&customer_id, &id],
        )
        .await
        .map_err(failed("update stripe customer"))?;
    if rows_updated == 1 {
        return Ok(customer_id.to_string());
    }
    get_account_by_id(pool, id)
        .await?
        .stripe_customer_id
        .ok_or_else(|| ServerError::Internal("failed to set stripe_customer_id".to_string()))
}

// --- Required documents and acceptance ---

/// The currently required version of one legal document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequiredDocumentRow {
    pub document: String,
    pub version: i64,
    pub sha256: String,
    pub url: String,
}

/// Outcome of recording an observed document version.
#[derive(Debug, PartialEq, Eq)]
pub enum RecordRequiredOutcome {
    /// A new (document, version) row was recorded.
    Recorded,
    /// This exact (document, version, sha256) was already on record.
    AlreadyRecorded,
    /// A row for this (document, version) exists **with a different hash**:
    /// the published bytes changed without a version increment. Nothing is
    /// written; the stored hash remains authoritative.
    HashConflict { stored_sha256: String },
}

/// Record that a document version was observed as published. Append-only:
/// one row per (document, version), first observation wins, so the current
/// requirement (the highest version per document) never regresses.
pub async fn record_required_document(
    pool: &Pool,
    doc: &RequiredDocumentRow,
) -> Result<RecordRequiredOutcome, ServerError> {
    let client = checkout(pool).await?;
    let rows = client
        .execute(
            "INSERT INTO required_document_version (document, version, sha256, url) \
             VALUES ($1, $2, $3, $4) \
             ON CONFLICT (document, version) DO NOTHING",
            &[&doc.document, &doc.version, &doc.sha256, &doc.url],
        )
        .await
        .map_err(failed("record required_document_version"))?;
    if rows == 1 {
        return Ok(RecordRequiredOutcome::Recorded);
    }
    let stored_sha256: String = client
        .query_one(
            "SELECT sha256 FROM required_document_version WHERE document = $1 AND version = $2",
            &[&doc.document, &doc.version],
        )
        .await
        .map_err(failed("query required_document_version"))?
        .get("sha256");
    if stored_sha256 == doc.sha256 {
        Ok(RecordRequiredOutcome::AlreadyRecorded)
    } else {
        Ok(RecordRequiredOutcome::HashConflict { stored_sha256 })
    }
}

/// The currently required version of every gated document: the highest
/// recorded version per document. Empty when the gate is off.
pub async fn get_required_documents(
    client: &Object,
) -> Result<Vec<RequiredDocumentRow>, ServerError> {
    let rows = client
        .query(
            "SELECT DISTINCT ON (document) document, version, sha256, url \
             FROM required_document_version ORDER BY document, version DESC",
            &[],
        )
        .await
        .map_err(failed("query required_document_version"))?;
    Ok(rows
        .iter()
        .map(|r| RequiredDocumentRow {
            document: r.get("document"),
            version: r.get("version"),
            sha256: r.get("sha256"),
            url: r.get("url"),
        })
        .collect())
}

/// Record acceptance of a document version. Append-only and idempotent:
/// re-accepting keeps the original timestamp.
pub async fn insert_acceptance(
    pool: &Pool,
    account_id: Uuid,
    document: &str,
    version: i64,
    sha256: &str,
) -> Result<(), ServerError> {
    checkout(pool)
        .await?
        .execute(
            "INSERT INTO account_acceptance (account_id, document, version, sha256) \
             VALUES ($1, $2, $3, $4) \
             ON CONFLICT DO NOTHING",
            &[&account_id, &document, &version, &sha256],
        )
        .await
        .map_err(failed("insert acceptance"))?;
    Ok(())
}

/// The highest version of each document the account has ever accepted.
pub async fn get_accepted_versions(
    client: &Object,
    account_id: Uuid,
) -> Result<Vec<(String, i64)>, ServerError> {
    let rows = client
        .query(
            "SELECT document, MAX(version) AS version \
             FROM account_acceptance WHERE account_id = $1 GROUP BY document",
            &[&account_id],
        )
        .await
        .map_err(failed("query acceptances"))?;
    Ok(rows
        .iter()
        .map(|r| (r.get("document"), r.get("version")))
        .collect())
}

// --- Credential issuance ---

/// What [`record_credential_issuance`] found or did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssuanceRecord {
    /// Debited now and stored under the idempotency key.
    Issued { issuance_id: Uuid },
    /// An earlier attempt under this idempotency key was debited; this is
    /// what it stored. Nothing was debited now.
    Stored(StoredIssuance),
    /// The named key's issue window has closed by the database clock, read
    /// under the account lock (or the key is unknown); nothing debited.
    Retired,
    /// The named key's issue window has not opened yet by the database clock;
    /// nothing debited.
    Pending,
    /// Account closure permanently forbids new issuances. Stored retries are
    /// answered before this check, so no paid authorization is lost.
    Closed,
    /// The balance could not cover the amount; nothing debited.
    Insufficient,
}

/// What [`resolve_issuance_key`] found: the stored issuance under the
/// idempotency key, or where the named key stands by the database clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssuanceKeyState {
    /// An earlier attempt under this idempotency key was debited.
    Stored(StoredIssuance),
    /// Nothing is stored and the named key has stopped issuing (or is
    /// unknown), so nothing can ever be debited under this idempotency key.
    Retired,
    /// Nothing is stored and the named key does not issue yet.
    Pending,
    /// Nothing is stored and the named key is the one issuing now.
    Issuing,
}

/// A stored issuance (a `credential_issuance` row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredIssuance {
    pub request_digest: Vec<u8>,
    pub issuer_key_id: String,
    pub credits: i64,
    pub issuance_id: Uuid,
}

fn map_stored_issuance(r: &tokio_postgres::Row) -> StoredIssuance {
    StoredIssuance {
        request_digest: r.get("request_digest"),
        issuer_key_id: r.get("issuer_key_id"),
        credits: r.get("credits"),
        issuance_id: r.get("issuance_id"),
    }
}

/// The issuance stored under `(account_id, idempotency_key)`, if any. A
/// lock-free read, used only to answer a retry early; the decision that
/// debits is [`record_credential_issuance`]'s, under the account lock.
pub async fn find_credential_issuance(
    client: &Object,
    account_id: Uuid,
    idempotency_key: &[u8],
) -> Result<Option<StoredIssuance>, ServerError> {
    Ok(client
        .query_opt(
            "SELECT request_digest, issuer_key_id, credits, issuance_id \
             FROM credential_issuance WHERE account_id = $1 AND idempotency_key = $2",
            &[&account_id, &idempotency_key],
        )
        .await
        .map_err(failed("credential issuance lookup"))?
        .as_ref()
        .map(map_stored_issuance))
}

/// Where an issuance stands before anything is decided on its behalf: under
/// the account lock [`record_credential_issuance`] takes, on the same
/// database clock, so a refusal is ordered against every attempt under the
/// idempotency key still in flight.
pub async fn resolve_issuance_key(
    client: &Object,
    account_id: Uuid,
    idempotency_key: &[u8],
    issuer_key_id: &str,
) -> Result<IssuanceKeyState, ServerError> {
    let row = client
        .query_one(
            "SELECT outcome, request_digest, issuer_key_id, credits, issuance_id \
             FROM resolve_issuance_key($1, $2, $3)",
            &[&account_id, &idempotency_key, &issuer_key_id],
        )
        .await
        .map_err(failed("credential issuance key check"))?;
    let outcome: String = row.get("outcome");
    Ok(match outcome.as_str() {
        "stored" => IssuanceKeyState::Stored(map_stored_issuance(&row)),
        "retired" => IssuanceKeyState::Retired,
        "pending" => IssuanceKeyState::Pending,
        "issuing" => IssuanceKeyState::Issuing,
        other => {
            return Err(ServerError::Internal(format!(
                "unexpected issuance key outcome {other:?}"
            )));
        }
    })
}

/// Locks the account row, which every balance mutation takes first and holds
/// until it commits.
const LOCK_ACCOUNT: &str = "SELECT 1 FROM account WHERE id = $1 FOR UPDATE";

/// The issuance decision and debit, as one statement run after
/// [`LOCK_ACCOUNT`] in the same transaction, so its snapshot is taken under
/// the lock. `$1` account, `$2` idempotency key, `$3` request digest, `$4`
/// issuer key id, `$5` credits.
///
/// In order: the issuance stored under the idempotency key; the named key's
/// issue window, by one clock reading taken under the lock; the account's
/// billing state; then the debit. The account's unexpired lots are read once,
/// as two index ranges over `idx_ledger_account_lots` (expired history is
/// never read). If their total covers the amount, the positive lots are
/// taken earliest expiry first, never-expiring credits last, each as one
/// `credential_issuance` entry, and the issuance and its allocations are
/// written with them. A total that falls short is exactly an available
/// balance that does: debt only lowers a total already at or below zero.
/// Nothing is written unless the entries taken add up to the amount.
const ISSUE: &str = "\
WITH clock AS MATERIALIZED (SELECT clock_timestamp() AS now),
stored AS MATERIALIZED (
    SELECT request_digest, issuer_key_id, credits, issuance_id
    FROM credential_issuance WHERE account_id = $1 AND idempotency_key = $2),
verdict AS MATERIALIZED (
    SELECT CASE
        WHEN EXISTS (SELECT 1 FROM stored) THEN 'stored'
        WHEN NOT EXISTS (SELECT 1 FROM issuer_key ik, clock
                         WHERE ik.id = $4 AND ik.issue_until > clock.now) THEN 'retired'
        WHEN EXISTS (SELECT 1 FROM issuer_key ik, clock
                     WHERE ik.id = $4 AND ik.issue_from > clock.now) THEN 'pending'
        WHEN NOT EXISTS (SELECT 1 FROM account WHERE id = $1) THEN 'unknown'
        WHEN EXISTS (SELECT 1 FROM account WHERE id = $1 AND billing_state <> 'open') THEN 'closed'
        ELSE 'debit' END AS outcome),
lots AS MATERIALIZED (
    SELECT purchase_id, expires_at, SUM(delta)::BIGINT AS amount
    FROM (SELECT purchase_id, expires_at, delta FROM credit_ledger
          WHERE account_id = $1 AND expires_at > (SELECT now FROM clock)
          UNION ALL
          SELECT purchase_id, expires_at, delta FROM credit_ledger
          WHERE account_id = $1 AND expires_at IS NULL) live
    WHERE (SELECT outcome FROM verdict) = 'debit'
    GROUP BY purchase_id, expires_at),
funds AS MATERIALIZED (SELECT COALESCE(SUM(amount), 0)::BIGINT AS total FROM lots),
takes AS MATERIALIZED (
    SELECT purchase_id, expires_at, ord, LEAST(amount, $5::BIGINT - before) AS take
    FROM (SELECT purchase_id, expires_at, amount,
                 row_number() OVER w AS ord,
                 COALESCE(SUM(amount) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)::BIGINT
                     AS before
          FROM lots WHERE amount > 0
          WINDOW w AS (ORDER BY expires_at NULLS LAST, purchase_id NULLS LAST)) positive
    WHERE before < $5::BIGINT AND (SELECT total FROM funds) >= $5::BIGINT),
covered AS MATERIALIZED (SELECT COALESCE(SUM(take), 0) = $5::BIGINT AS ok FROM takes),
debits AS (
    INSERT INTO credit_ledger (account_id, delta, reason, expires_at, purchase_id,
                               credential_key_id, credential_credits)
    SELECT $1, -take, 'credential_issuance', expires_at, purchase_id, $4, take
    FROM takes WHERE (SELECT ok FROM covered) ORDER BY ord
    RETURNING id),
issuance AS (
    INSERT INTO credential_issuance (account_id, idempotency_key, request_digest,
                                     issuer_key_id, credits)
    SELECT $1, $2, $3, $4, $5::BIGINT WHERE (SELECT ok FROM covered)
    RETURNING issuance_id),
allocations AS (
    INSERT INTO credential_issuance_allocation (issuance_id, account_id, issuer_key_id,
                                                ledger_entry_id)
    SELECT issuance.issuance_id, $1, $4, debits.id FROM issuance, debits)
SELECT CASE
           WHEN v.outcome <> 'debit' THEN v.outcome
           WHEN (SELECT ok FROM covered) THEN 'issued'
           WHEN (SELECT total FROM funds) < $5::BIGINT THEN 'insufficient'
           ELSE 'unallocated' END AS outcome,
       s.request_digest, s.issuer_key_id, s.credits,
       COALESCE(s.issuance_id, (SELECT issuance_id FROM issuance)) AS issuance_id
FROM verdict v LEFT JOIN stored s ON TRUE";

/// Debit an account for a credential issuance and store it, once per
/// idempotency key, in one transaction under the account row lock.
///
/// The transaction is sent as one pipeline (`BEGIN`, [`LOCK_ACCOUNT`],
/// [`ISSUE`], `COMMIT`), so the lock is held for the server's work alone,
/// never a round trip to this process; `COMMIT` after a failed statement
/// rolls back. Once sent, the pipeline runs to its end even if this future
/// is dropped, as a single statement would.
pub async fn record_credential_issuance(
    client: &Object,
    account_id: Uuid,
    idempotency_key: &[u8],
    request_digest: &[u8],
    issuer_key_id: &str,
    credits: i64,
) -> Result<IssuanceRecord, ServerError> {
    let lock = client
        .prepare_cached(LOCK_ACCOUNT)
        .await
        .map_err(failed("credential issuance prepare"))?;
    let issue = client
        .prepare_cached(ISSUE)
        .await
        .map_err(failed("credential issuance prepare"))?;
    let lock_params: [&(dyn ToSql + Sync); 1] = [&account_id];
    let issue_params: [&(dyn ToSql + Sync); 5] = [
        &account_id,
        &idempotency_key,
        &request_digest,
        &issuer_key_id,
        &credits,
    ];
    // `biased`: polled in order, so the four requests are sent in order on
    // the first poll.
    let (_, _, row, _) = tokio::try_join!(
        biased;
        client.batch_execute("BEGIN"),
        client.query(&lock, &lock_params),
        client.query_one(&issue, &issue_params),
        client.batch_execute("COMMIT"),
    )
    .map_err(failed("credential issuance debit"))?;
    let outcome: String = row.get("outcome");
    Ok(match outcome.as_str() {
        "issued" => IssuanceRecord::Issued {
            issuance_id: row.get("issuance_id"),
        },
        "stored" => IssuanceRecord::Stored(map_stored_issuance(&row)),
        "retired" => IssuanceRecord::Retired,
        "pending" => IssuanceRecord::Pending,
        "closed" => IssuanceRecord::Closed,
        "insufficient" => IssuanceRecord::Insufficient,
        other => {
            return Err(ServerError::Internal(format!(
                "unexpected issuance outcome {other:?}"
            )));
        }
    })
}

/// The domain separator of the issuer key `issuer_key_id` (`ACT-v1:` and the
/// four parts of its parameters), if the key is held.
pub async fn issuer_key_domain_separator(
    client: &Object,
    issuer_key_id: &str,
) -> Result<Option<String>, ServerError> {
    Ok(client
        .query_opt(
            "SELECT domain_separator FROM issuer_key WHERE id = $1",
            &[&issuer_key_id],
        )
        .await
        .map_err(failed("issuer key lookup"))?
        .map(|row| row.get("domain_separator")))
}

/// Delete the stored issuances of every key retired at least
/// `retain_past_accept` ago: the deadline the gateway prunes nullifiers on.
pub async fn prune_expired_issuances(
    pool: &Pool,
    retain_past_accept: std::time::Duration,
) -> Result<i64, ServerError> {
    let retain_secs = retain_past_accept.as_secs_f64();
    Ok(checkout(pool)
        .await?
        .query_one(
            "SELECT prune_expired_issuances(make_interval(secs => $1)) AS pruned",
            &[&retain_secs],
        )
        .await
        .map_err(failed("prune_expired_issuances"))?
        .get("pruned"))
}

// --- Balances and ledger ---

/// An account's available balance: its unexpired credits, read as two
/// index ranges over `idx_ledger_account_lots` so expired history is never
/// read. Cash debt from lost disputes is money in its original currency,
/// never an at-par overdraft, so its credit equivalent is shown only when no
/// positive credits remain.
const AVAILABLE_BALANCE: &str = "\
WITH balance AS (
    SELECT COALESCE(SUM(delta), 0)::BIGINT AS credits
    FROM (SELECT delta FROM credit_ledger WHERE account_id = $1 AND expires_at > now()
          UNION ALL
          SELECT delta FROM credit_ledger WHERE account_id = $1 AND expires_at IS NULL) live
), debt AS (
    SELECT COALESCE(SUM(CEIL(d.debt_minor * p.credits / NULLIF(p.paid_minor, 0))), 0)::BIGINT AS credits
    FROM billing_dispute d JOIN billing_purchase p ON p.id = d.purchase_id
    WHERE p.account_id = $1
) SELECT CASE WHEN balance.credits > 0 THEN balance.credits
              ELSE balance.credits - debt.credits END AS balance
FROM balance, debt";

/// Current balance, including the shared billing ledger's outstanding debt.
pub async fn get_available_balance(pool: &Pool, account_id: Uuid) -> Result<i64, ServerError> {
    Ok(checkout(pool)
        .await?
        .query_one(AVAILABLE_BALANCE, &[&account_id])
        .await
        .map_err(failed("balance query"))?
        .get("balance"))
}

/// A single balance pool row.
pub struct BalancePoolRow {
    pub expires_at: Option<SystemTime>,
    pub pool_amount: i64,
    pub source_reason: Option<String>,
}

/// Balance pools and total available balance for an account. Unexpired
/// entries are read as two index ranges (`idx_ledger_account_lots`), never
/// the expired history.
pub async fn get_balance_pools(
    pool: &Pool,
    account_id: Uuid,
) -> Result<(i64, Vec<BalancePoolRow>), ServerError> {
    let total = get_available_balance(pool, account_id).await?;
    let rows = checkout(pool)
        .await?
        .query(
            "SELECT cl.expires_at, cl.pool_amount, p.kind AS source_reason \
             FROM (SELECT purchase_id, expires_at, SUM(delta)::bigint AS pool_amount \
                   FROM (SELECT purchase_id, expires_at, delta FROM credit_ledger \
                         WHERE account_id = $1 AND expires_at > now() \
                         UNION ALL \
                         SELECT purchase_id, expires_at, delta FROM credit_ledger \
                         WHERE account_id = $1 AND expires_at IS NULL) live \
                   GROUP BY purchase_id, expires_at HAVING SUM(delta) != 0) cl \
             LEFT JOIN billing_purchase p ON p.id = cl.purchase_id \
             ORDER BY cl.expires_at NULLS LAST, cl.purchase_id",
            &[&account_id],
        )
        .await
        .map_err(failed("balance pools query"))?;
    let pools = rows
        .iter()
        .map(|row| BalancePoolRow {
            expires_at: row.get("expires_at"),
            pool_amount: row.get("pool_amount"),
            source_reason: row.get("source_reason"),
        })
        .collect();
    Ok((total, pools))
}

/// A single ledger entry row.
pub struct LedgerEntryRow {
    pub id: Uuid,
    pub delta: i64,
    pub reason: String,
    pub expires_at: Option<SystemTime>,
    pub created_at: SystemTime,
    pub credential_key_id: Option<String>,
    pub credential_credits: Option<i64>,
}

/// Whether a reconciled payment has ever funded this account.
pub async fn has_stripe_ledger_history(pool: &Pool, account_id: Uuid) -> Result<bool, ServerError> {
    Ok(checkout(pool)
        .await?
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM billing_purchase WHERE account_id = $1)",
            &[&account_id],
        )
        .await
        .map_err(failed("stripe ledger history query"))?
        .get(0))
}

/// Up to `limit` of an account's ledger entries in `(created_at, id)` order,
/// starting after the entry `after` when given. `None` when `after` is not
/// one of this account's entries. An account's entries commit in this order
/// (`credit_ledger.created_at`), so a page never skips one committed later.
pub async fn get_ledger_page(
    pool: &Pool,
    account_id: Uuid,
    after: Option<Uuid>,
    limit: i64,
) -> Result<Option<Vec<LedgerEntryRow>>, ServerError> {
    let client = checkout(pool).await?;
    let rows = match after {
        None => {
            client
                .query(
                    "SELECT id, delta, reason, expires_at, created_at, credential_key_id, \
                     credential_credits FROM credit_ledger WHERE account_id = $1 \
                     ORDER BY created_at, id LIMIT $2",
                    &[&account_id, &limit],
                )
                .await
        }
        Some(after) => {
            let Some(anchor) = client
                .query_opt(
                    "SELECT created_at FROM credit_ledger WHERE id = $1 AND account_id = $2",
                    &[&after, &account_id],
                )
                .await
                .map_err(failed("ledger cursor query"))?
            else {
                return Ok(None);
            };
            let created_at: SystemTime = anchor.get("created_at");
            client
                .query(
                    "SELECT id, delta, reason, expires_at, created_at, credential_key_id, \
                     credential_credits FROM credit_ledger WHERE account_id = $1 \
                     AND (created_at, id) > ($2, $3) ORDER BY created_at, id LIMIT $4",
                    &[&account_id, &created_at, &after, &limit],
                )
                .await
        }
    }
    .map_err(failed("ledger query"))?;
    Ok(Some(
        rows.iter()
            .map(|row| LedgerEntryRow {
                id: row.get("id"),
                delta: row.get("delta"),
                reason: row.get("reason"),
                expires_at: row.get("expires_at"),
                created_at: row.get("created_at"),
                credential_key_id: row.get("credential_key_id"),
                credential_credits: row.get("credential_credits"),
            })
            .collect(),
    ))
}

/// Keep the pool warm and a serverless Postgres from suspending in quiet
/// periods: `SELECT 1` every `interval`.
pub fn spawn_keepalive(pool: Pool, interval: std::time::Duration) {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            match checkout(&pool).await {
                Ok(client) => {
                    if let Err(e) = client.execute("SELECT 1", &[]).await {
                        tracing::warn!("db keepalive query failed: {}", db_error_summary(&e));
                    }
                }
                Err(e) => tracing::warn!("db keepalive pool checkout failed: {e}"),
            }
        }
    });
}
