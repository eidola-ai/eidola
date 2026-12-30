//! Credential issuances: the debit for one (the account service's one
//! balance mutation), the check of where one stands that precedes it, both
//! run on the connection the account service already holds for the request,
//! and the pruning of stored issuances once their key can be used for nothing.

use std::num::NonZeroU32;
use std::time::Duration;

use deadpool_postgres::{ClientWrapper, Pool};
use eidola_telemetry::trace::in_span;
use tokio_postgres::types::{ToSql, Type};
use uuid::Uuid;

use crate::BillingError;
use crate::balance::LOCK_ACCOUNT;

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

/// The issuance stored under `(account_id, idempotency_key)`, if any. A
/// lock-free read, used only to answer a retry early; the decision that
/// debits is [`record_credential_issuance`]'s, under the account lock.
pub async fn find_credential_issuance(
    client: &ClientWrapper,
    account_id: Uuid,
    idempotency_key: &[u8],
) -> Result<Option<StoredIssuance>, BillingError> {
    in_span(
        tracing::info_span!(
            "db.find_credential_issuance",
            otel.status_code = tracing::field::Empty
        ),
        async {
            Ok(client
                .query_opt(
                    "SELECT request_digest, issuer_key_id, credits, issuance_id \
                     FROM credential_issuance WHERE account_id = $1 AND idempotency_key = $2",
                    &[&account_id, &idempotency_key],
                )
                .await?
                .as_ref()
                .map(StoredIssuance::from_row))
        },
    )
    .await
}

/// Debit an account for a credential issuance and store it, once per
/// idempotency key, in one transaction under the account row lock
/// ([`ISSUE`], sent as [`under_account_lock`] sends it).
pub async fn record_credential_issuance(
    client: &ClientWrapper,
    account_id: Uuid,
    idempotency_key: &[u8],
    request_digest: &[u8],
    issuer_key_id: &str,
    credits: i64,
) -> Result<IssuanceRecord, BillingError> {
    let row = in_span(
        tracing::info_span!(
            "db.record_credential_issuance",
            otel.status_code = tracing::field::Empty
        ),
        under_account_lock(
            client,
            account_id,
            ISSUE,
            &[
                &account_id,
                &idempotency_key,
                &request_digest,
                &issuer_key_id,
                &credits,
            ],
        ),
    )
    .await?;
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

/// Runs `statement` with `params` in one transaction after [`LOCK_ACCOUNT`]
/// on `account_id`, so its snapshot is taken under the lock, and returns its
/// one row.
///
/// The transaction is sent as one pipeline (`BEGIN`, the lock, the statement,
/// `COMMIT`), so the lock is held for the server's work alone, never a round
/// trip to this process; `COMMIT` after a failed statement rolls back. Once
/// sent, the pipeline runs to its end even if this future is dropped, as a
/// single statement would.
async fn under_account_lock(
    client: &ClientWrapper,
    account_id: Uuid,
    statement: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<tokio_postgres::Row, BillingError> {
    let lock = client.prepare_cached(LOCK_ACCOUNT).await?;
    let statement = client.prepare_cached(statement).await?;
    let lock_params: [&(dyn ToSql + Sync); 1] = [&account_id];
    // `biased`: polled in order, so the four requests are sent in order on
    // the first poll.
    let (_, _, row, _) = tokio::try_join!(
        biased;
        client.batch_execute("BEGIN"),
        client.query(&lock, &lock_params),
        client.query_one(&statement, params),
        client.batch_execute("COMMIT"),
    )?;
    Ok(row)
}

/// What [`resolve_issuance_key`] found: the stored issuance under the
/// idempotency key, or where the named key stands by the database clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IssuanceKeyState {
    /// An earlier attempt under this idempotency key was debited.
    Stored(StoredIssuance),
    /// Nothing is stored and the named key has stopped issuing (or is
    /// unknown). [`record_credential_issuance`] refuses such a key on the same
    /// clock, so nothing can ever be debited under this idempotency key.
    Retired,
    /// Nothing is stored and the named key does not issue yet.
    Pending,
    /// Nothing is stored and the named key is the one issuing now.
    Issuing,
}

/// Where an issuance stands, as one statement run after [`LOCK_ACCOUNT`] in
/// the same transaction. `$1` account, `$2` idempotency key, `$3` issuer key
/// id. The stored issuance under the idempotency key, if any; otherwise the
/// named key's issue window by one clock reading taken under the lock.
const RESOLVE: &str = "\
WITH stored AS MATERIALIZED (
    SELECT request_digest, issuer_key_id, credits, issuance_id
    FROM credential_issuance WHERE account_id = $1 AND idempotency_key = $2),
issuer AS MATERIALIZED (SELECT issue_from, issue_until FROM issuer_key WHERE id = $3),
clock AS MATERIALIZED (SELECT clock_timestamp() AS now)
SELECT CASE
           WHEN s.issuance_id IS NOT NULL THEN 'stored'
           WHEN i.issue_until IS NULL OR i.issue_until <= c.now THEN 'retired'
           WHEN i.issue_from > c.now THEN 'pending'
           ELSE 'issuing' END AS outcome,
       s.request_digest, s.issuer_key_id, s.credits, s.issuance_id
FROM clock c LEFT JOIN issuer i ON TRUE LEFT JOIN stored s ON TRUE";

/// Decide where an issuance stands before anything is decided on its behalf:
/// under the account lock [`record_credential_issuance`] takes, on the same
/// database clock, so a refusal is ordered against every attempt under the
/// idempotency key still in flight. Writes nothing.
pub async fn resolve_issuance_key(
    client: &ClientWrapper,
    account_id: Uuid,
    idempotency_key: &[u8],
    issuer_key_id: &str,
) -> Result<IssuanceKeyState, BillingError> {
    let row = in_span(
        tracing::info_span!(
            "db.resolve_issuance_key",
            otel.status_code = tracing::field::Empty
        ),
        under_account_lock(
            client,
            account_id,
            RESOLVE,
            &[&account_id, &idempotency_key, &issuer_key_id],
        ),
    )
    .await?;
    let outcome: String = row.get("outcome");
    Ok(match outcome.as_str() {
        "stored" => IssuanceKeyState::Stored(StoredIssuance::from_row(&row)),
        "retired" => IssuanceKeyState::Retired,
        "pending" => IssuanceKeyState::Pending,
        "issuing" => IssuanceKeyState::Issuing,
        other => {
            return Err(BillingError::Database(format!(
                "unexpected issuance key outcome {other:?}"
            )));
        }
    })
}

/// One batch of issuance pruning, in one statement, sent with its parameter
/// types so that a batch is one exchange with no separate prepare.
///
/// Parameters: `$1` the retention past a key's `accept_until`, in seconds (a
/// key is retired once `accept_until` plus it is before the statement's
/// `now()`), `$2` the first heap block, `$3` how many blocks. The batch takes
/// a transaction-scoped advisory lock, keyed to the table, without waiting:
/// while another session holds it, `held` is false and nothing is deleted or
/// read, so one account service prunes at a time and nothing about one is
/// stored. A pass starting at block 0 with no retired key's issuance left ends
/// there: one probe of `idx_credential_issuance_key` per retired key, written
/// as an ordered range so that the planner reads the index; for an equality
/// it expects an early match and scans the heap, all of it when none is left.
/// Otherwise the batch deletes retired keys' issuances in its block range,
/// and with them their allocations (`ON DELETE CASCADE`); the ledger entries
/// stay. Rows of consecutive keys interleave in the heap, and walking it in
/// physical order touches each page once per pass and bounds what one batch
/// dirties. `more` says whether blocks remain past the range.
pub const PRUNE_ISSUANCE_BATCH: &str = "\
WITH lock AS (
    SELECT pg_try_advisory_xact_lock(
        hashtext('eidola-issuance-prune'), 'credential_issuance'::regclass::oid::INTEGER
    ) AS held
), retired AS (
    SELECT coalesce(array_agg(id), '{}') AS ids FROM issuer_key
    WHERE (SELECT held FROM lock) AND accept_until + make_interval(secs => $1) < now()
), pending AS (
    SELECT CASE WHEN NOT (SELECT held FROM lock) THEN FALSE
                WHEN $2::BIGINT > 0 THEN TRUE ELSE EXISTS (
        SELECT 1 FROM unnest((SELECT ids FROM retired)::TEXT[]) AS k(id) CROSS JOIN LATERAL (
            SELECT 1 FROM credential_issuance ci
            WHERE ci.issuer_key_id >= k.id AND ci.issuer_key_id <= k.id
            ORDER BY ci.issuer_key_id LIMIT 1
        ) probe
    ) END AS has_work
), deleted AS (
    DELETE FROM credential_issuance
    WHERE (SELECT has_work FROM pending)
      AND ctid >= format('(%s,0)', $2::BIGINT)::tid
      AND ctid < format('(%s,0)', $2::BIGINT + $3::BIGINT)::tid
      AND issuer_key_id = ANY ((SELECT ids FROM retired)::TEXT[])
    RETURNING 1
)
SELECT (SELECT held FROM lock) AS held,
       (SELECT count(*) FROM deleted) AS pruned,
       (SELECT has_work FROM pending)
           AND $2::BIGINT + $3::BIGINT
               < pg_relation_size('credential_issuance') / current_setting('block_size')::BIGINT AS more";

/// One batch of pruning, as [`prune_issuance_batch`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneBatch {
    /// Another session holds the pruning lock; this one did nothing.
    Busy,
    /// `pruned` issuances were deleted. The pass continues from `next_block`,
    /// or is complete when it is `None`.
    Pruned {
        pruned: i64,
        next_block: Option<u32>,
    },
}

/// Delete the stored issuances, in heap blocks `[from_block, from_block +
/// blocks)`, of every key retired at least `retain_past_accept` ago
/// ([`PRUNE_ISSUANCE_BATCH`]): one bounded batch of a pass that starts at
/// block 0. Needs only `SELECT` on `issuer_key`'s `id` and `accept_until`,
/// and `SELECT`, `DELETE` on `credential_issuance`.
pub async fn prune_issuance_batch(
    client: &ClientWrapper,
    retain_past_accept: Duration,
    from_block: u32,
    blocks: NonZeroU32,
) -> Result<PruneBatch, BillingError> {
    if retain_past_accept.is_zero() {
        return Err(BillingError::Invalid(
            "retention past accept_until must be positive".into(),
        ));
    }
    let (retain, from, count) = (
        retain_past_accept.as_secs_f64(),
        i64::from(from_block),
        i64::from(blocks.get()),
    );
    let row = in_span(
        tracing::info_span!(
            "db.prune_issuance_batch",
            otel.status_code = tracing::field::Empty
        ),
        async {
            client
                .query_typed_one(
                    PRUNE_ISSUANCE_BATCH,
                    &[
                        (&retain, Type::FLOAT8),
                        (&from, Type::INT8),
                        (&count, Type::INT8),
                    ],
                )
                .await
        },
    )
    .await?;
    if !row.get::<_, bool>("held") {
        return Ok(PruneBatch::Busy);
    }
    let next_block = if row.get::<_, bool>("more") {
        u32::try_from(from + count).ok()
    } else {
        None
    };
    Ok(PruneBatch::Pruned {
        pruned: row.get("pruned"),
        next_block,
    })
}

/// Prune the stored issuances of every key retired at least
/// `retain_past_accept` ago, one batch of `blocks` heap blocks at a time with
/// `pause` between batches, each on a connection checked out for it alone.
/// Returns how many were pruned.
///
/// A pass that finds another session holding the pruning lock at its first
/// batch gives way: that one is pruning the same rows. Later in the pass the
/// lock may belong to a pass that has just started, so the batch waits a
/// pause and tries the same blocks again. Each batch commits on its own, so
/// the future may be dropped at any point; the next pass starts over and
/// finds only what is left.
pub async fn prune_retired_issuances(
    pool: &Pool,
    retain_past_accept: Duration,
    blocks: NonZeroU32,
    pause: Duration,
) -> Result<i64, BillingError> {
    let mut total = 0;
    let mut from_block = 0;
    loop {
        let client = eidola_postgres::checkout(pool).await?;
        let batch = prune_issuance_batch(&client, retain_past_accept, from_block, blocks).await?;
        drop(client);
        match batch {
            PruneBatch::Busy if from_block == 0 => return Ok(total),
            PruneBatch::Busy => {}
            PruneBatch::Pruned { pruned, next_block } => {
                total += pruned;
                let Some(next_block) = next_block else {
                    return Ok(total);
                };
                from_block = next_block;
            }
        }
        tokio::time::sleep(pause).await;
    }
}
