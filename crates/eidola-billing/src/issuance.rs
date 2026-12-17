//! The debit for a credential issuance: the account service's one balance
//! mutation, run on the connection it already holds for the request.

use deadpool_postgres::ClientWrapper;
use tokio_postgres::types::ToSql;
use uuid::Uuid;

use crate::BillingError;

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

/// A stored issuance (a `credential_issuance` row).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredIssuance {
    pub request_digest: Vec<u8>,
    pub issuer_key_id: String,
    pub credits: i64,
    pub issuance_id: Uuid,
}

impl StoredIssuance {
    /// Reads a stored issuance from a row with its four columns.
    pub fn from_row(r: &tokio_postgres::Row) -> Self {
        Self {
            request_digest: r.get("request_digest"),
            issuer_key_id: r.get("issuer_key_id"),
            credits: r.get("credits"),
            issuance_id: r.get("issuance_id"),
        }
    }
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
    client: &ClientWrapper,
    account_id: Uuid,
    idempotency_key: &[u8],
    request_digest: &[u8],
    issuer_key_id: &str,
    credits: i64,
) -> Result<IssuanceRecord, BillingError> {
    let lock = client.prepare_cached(LOCK_ACCOUNT).await?;
    let issue = client.prepare_cached(ISSUE).await?;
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
    )?;
    let outcome: String = row.get("outcome");
    Ok(match outcome.as_str() {
        "issued" => IssuanceRecord::Issued {
            issuance_id: row.get("issuance_id"),
        },
        "stored" => IssuanceRecord::Stored(StoredIssuance::from_row(&row)),
        "retired" => IssuanceRecord::Retired,
        "pending" => IssuanceRecord::Pending,
        "closed" => IssuanceRecord::Closed,
        "insufficient" => IssuanceRecord::Insufficient,
        other => {
            return Err(BillingError::Database(format!(
                "unexpected issuance outcome {other:?}"
            )));
        }
    })
}
