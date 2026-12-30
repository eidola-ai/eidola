//! Queries over the gateway's tables. Connections come from `eidola_postgres`.

use std::time::SystemTime;

use deadpool_postgres::{Object, Pool};
use eidola_postgres::error_summary;
use eidola_telemetry::trace::in_span;
use tokio_postgres::error::SqlState;
use tokio_postgres::types::Type;

use crate::credentials::SealedRefundToken;
use crate::error::ServerError;

/// The newest schema migration this gateway's queries need
/// (`crates/eidola-schema/migrations`). Raise it with the first query that
/// needs a later one. The gateway is not ready on a database without it.
pub const SCHEMA_MIGRATION: i64 = 3;

/// Check a connection out of `pool` (`eidola_postgres::checkout`: bounded and
/// timed).
pub async fn checkout(pool: &Pool) -> Result<Object, ServerError> {
    eidola_postgres::checkout(pool)
        .await
        .map_err(|e| ServerError::Internal(format!("db pool error: {e}")))
}

/// Maximum tolerated clock skew between this server and the database.
/// Anything beyond this is treated as a misconfigured time source and
/// causes time-sensitive operations to fail closed.
pub const MAX_CLOCK_SKEW: std::time::Duration = std::time::Duration::from_secs(10);

/// Verify that this server's wall clock and the database's wall clock
/// agree to within `max_skew`. Returns the earlier of the two readings it
/// compared, an instant both clocks agree has passed. Errors if the query
/// fails or the drift exceeds `max_skew`.
///
/// The check brackets `SELECT clock_timestamp()` between two
/// `SystemTime::now()` reads on the server and compares the database
/// time against the *midpoint* of the bracket. This bounds the noise
/// contributed by network latency to RTT/2, which is several orders
/// of magnitude below any reasonable skew threshold even on
/// transcontinental links.
///
/// Use this as a precondition for any code path that writes
/// time-anchored state derived from the server's clock (e.g.,
/// issuer key rotation). Per-request code paths that only consume
/// already-stored validity windows do not need to call this.
pub async fn check_clock_skew(
    pool: &Pool,
    max_skew: std::time::Duration,
) -> Result<SystemTime, ServerError> {
    use crate::telemetry::metrics;

    let client = checkout(pool).await.inspect_err(|_| {
        metrics::DB_CLOCK_SKEW_CHECK_FAILURES
            .add(1, &[opentelemetry::KeyValue::new("reason", "pool")]);
    })?;

    let t1 = SystemTime::now();
    let row = client
        .query_one("SELECT clock_timestamp()", &[])
        .await
        .map_err(|e| {
            metrics::DB_CLOCK_SKEW_CHECK_FAILURES
                .add(1, &[opentelemetry::KeyValue::new("reason", "query")]);
            ServerError::Internal(format!("clock skew query failed: {}", error_summary(&e)))
        })?;
    let t2 = SystemTime::now();

    let db_time: SystemTime = row.get(0);
    let half_rtt = t2.duration_since(t1).unwrap_or_default() / 2;
    let server_mid = t1 + half_rtt;

    // Compute the signed drift (positive = db ahead) for the gauge,
    // and the unsigned magnitude for the threshold comparison.
    let (drift, signed_secs, direction) = match db_time.duration_since(server_mid) {
        Ok(d) => (d, d.as_secs_f64(), "ahead of"),
        Err(e) => {
            let d = e.duration();
            (d, -d.as_secs_f64(), "behind")
        }
    };

    metrics::DB_CLOCK_SKEW_SECONDS.record(signed_secs, &[]);

    if drift > max_skew {
        metrics::DB_CLOCK_SKEW_CHECK_FAILURES
            .add(1, &[opentelemetry::KeyValue::new("reason", "exceeded")]);
        return Err(ServerError::Internal(format!(
            "database clock is {direction} server by {drift:?}, \
             which exceeds the {max_skew:?} maximum tolerated skew. \
             Check NTP/chrony on this host."
        )));
    }

    tracing::debug!("db clock check: {direction} server by {drift:?}");
    Ok(db_time.min(server_mid))
}

/// One `engine_placement` row: where an operator says an engine deployment
/// of a model can be reached. Availability only, never trust (see
/// `engine_router::placement`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePlacementRow {
    pub model_id: String,
    /// The deployment's config hash (`engine-enclaves.json`'s
    /// `config_sha256`).
    pub deployment: String,
    pub base_url: String,
    pub enabled: bool,
}

/// Most `engine_placement` rows one read takes. The database is outside the
/// enclave, and every admissible row becomes an upstream with a client and a
/// probe of its own, so the table cannot make the gateway build without
/// bound; far above any real fleet.
pub const MAX_ENGINE_PLACEMENT_ROWS: i64 = 256;

/// The `engine_placement` rows, at most [`MAX_ENGINE_PLACEMENT_ROWS`] of
/// them. Only the named columns are read, so a column a later gateway adds
/// does not disturb this one: the table is shared by every gateway version
/// running against the database, and grows additively.
pub async fn get_engine_placement(pool: &Pool) -> Result<Vec<EnginePlacementRow>, ServerError> {
    let client = checkout(pool).await?;

    let rows = client
        .query(
            "SELECT model_id, deployment, base_url, enabled \
             FROM engine_placement ORDER BY model_id, base_url LIMIT $1",
            &[&MAX_ENGINE_PLACEMENT_ROWS],
        )
        .await
        .map_err(|e| {
            ServerError::Internal(format!(
                "query engine_placement failed: {}",
                error_summary(&e)
            ))
        })?;

    if rows.len() as i64 == MAX_ENGINE_PLACEMENT_ROWS {
        tracing::warn!(
            "engine_placement holds at least {MAX_ENGINE_PLACEMENT_ROWS} rows; the rest are not read"
        );
    }
    Ok(rows
        .iter()
        .map(|r| EnginePlacementRow {
            model_id: r.get("model_id"),
            deployment: r.get("deployment"),
            base_url: r.get("base_url"),
            enabled: r.get("enabled"),
        })
        .collect())
}

// --- Issuer Key queries ---

/// A row from the `issuer_key` table.
pub struct IssuerKeyRow {
    pub id: String,
    pub private_key_enc: Vec<u8>,
    pub public_key: Vec<u8>,
    pub domain_separator: String,
    pub issue_from: SystemTime,
    pub issue_until: SystemTime,
    pub accept_until: SystemTime,
}

/// Why no key was minted.
#[derive(Debug)]
pub enum MintError {
    /// Another instance minted the same epoch's key meanwhile, and its row is
    /// there to be read: the transaction could not be serialized with that
    /// one's, or the table already held a key for the epoch.
    LostRace(ServerError),
    Failed(ServerError),
}

impl MintError {
    fn during(what: &'static str) -> impl FnOnce(tokio_postgres::Error) -> Self {
        move |e| {
            let error = ServerError::Internal(format!("{what} failed: {}", error_summary(&e)));
            match e.code() {
                Some(&SqlState::T_R_SERIALIZATION_FAILURE | &SqlState::UNIQUE_VIOLATION) => {
                    Self::LostRace(error)
                }
                _ => Self::Failed(error),
            }
        }
    }
}

impl From<ServerError> for MintError {
    fn from(error: ServerError) -> Self {
        Self::Failed(error)
    }
}

/// Insert a new issuer key within a serializable transaction to prevent races.
///
/// The `check` callback receives, inside the transaction, every key whose
/// `issue_from` is one of `issue_froms` (the epochs the caller needs), and
/// returns `Ok(Some(key))` to insert or `Ok(None)` to skip. This ensures the
/// "is a new key needed?" check and the insert are atomic, and a race lost to
/// another instance is [`MintError::LostRace`].
pub async fn insert_issuer_key_checked<F>(
    pool: &Pool,
    issue_froms: &[SystemTime],
    check: F,
) -> Result<Option<IssuerKeyRow>, MintError>
where
    F: FnOnce(&[IssuerKeyRow]) -> Result<Option<IssuerKeyRow>, ServerError>,
{
    let mut client = checkout(pool).await?;

    let tx = client
        .build_transaction()
        .isolation_level(tokio_postgres::IsolationLevel::Serializable)
        .start()
        .await
        .map_err(MintError::during("begin transaction"))?;

    // Read the keys for the wanted epochs inside the transaction.
    let rows = tx
        .query(
            "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key WHERE issue_from = ANY($1)",
            &[&issue_froms],
        )
        .await
        .map_err(MintError::during("query issuer_keys by epoch"))?;

    let present: Vec<IssuerKeyRow> = rows.iter().map(map_issuer_key_row).collect();

    let key = match check(&present)? {
        Some(k) => k,
        None => {
            tx.rollback().await.map_err(MintError::during("rollback"))?;
            return Ok(None);
        }
    };

    tx.execute(
        "INSERT INTO issuer_key \
            (id, private_key_enc, public_key, domain_separator, \
             issue_from, issue_until, accept_until) \
         VALUES ($1, $2, $3, $4, $5, $6, $7)",
        &[
            &key.id.as_str(),
            &key.private_key_enc.as_slice(),
            &key.public_key.as_slice(),
            &key.domain_separator.as_str(),
            &key.issue_from,
            &key.issue_until,
            &key.accept_until,
        ],
    )
    .await
    .map_err(MintError::during("insert issuer_key"))?;

    tx.commit().await.map_err(MintError::during("commit"))?;

    Ok(Some(key))
}

/// Retrieve all issuer keys that are still accepted (accept_until > now()),
/// plus any future keys (issue_from > now()). Ordered by issue_from ASC.
pub async fn get_valid_issuer_keys(pool: &Pool) -> Result<Vec<IssuerKeyRow>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_valid_issuer_keys",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            let rows = client
                .query(
                    "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key WHERE accept_until > now() \
             ORDER BY issue_from ASC",
                    &[],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "query valid issuer_keys failed: {}",
                        error_summary(&e)
                    ))
                })?;

            Ok(rows.iter().map(map_issuer_key_row).collect())
        },
    )
    .await
}

fn map_issuer_key_row(r: &tokio_postgres::Row) -> IssuerKeyRow {
    IssuerKeyRow {
        id: r.get("id"),
        private_key_enc: r.get("private_key_enc"),
        public_key: r.get("public_key"),
        domain_separator: r.get("domain_separator"),
        issue_from: r.get("issue_from"),
        issue_until: r.get("issue_until"),
        accept_until: r.get("accept_until"),
    }
}

/// Retrieve an issuer key by its hex-encoded hash, if it is still retained:
/// `accept_until + retain_past_accept > now()`. The caller decides on its
/// own clock whether the key is usable for what it wants
/// (`credentials::key_usable`).
pub async fn get_issuer_key_by_hash(
    pool: &Pool,
    key_hash: &[u8],
    retain_past_accept: std::time::Duration,
) -> Result<Option<IssuerKeyRow>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_issuer_key",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let id = hex::encode(key_hash);
            let retain_secs = retain_past_accept.as_secs_f64();
            let client = checkout(pool).await?;

            let row = client
                .query_opt(
                    "SELECT id, private_key_enc, public_key, domain_separator, \
                    issue_from, issue_until, accept_until \
             FROM issuer_key \
             WHERE id = $1 AND accept_until + make_interval(secs => $2) > now()",
                    &[&id, &retain_secs],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "query issuer_key by hash failed: {}",
                        error_summary(&e)
                    ))
                })?;

            Ok(row.as_ref().map(map_issuer_key_row))
        },
    )
    .await
}

/// One batch of nullifier pruning, in one statement, sent with its parameter
/// types so that a batch is one exchange with no separate prepare.
///
/// Parameters: `$1` the cutoff (a key is retired when its `accept_until` is
/// before it), `$2` the first heap block, `$3` how many blocks. The batch
/// takes a transaction-scoped advisory lock, keyed to the table, without
/// waiting: while another session holds it, `held` is false and nothing is
/// deleted, so one gateway prunes at a time and nothing about a gateway is
/// stored, and the batch skips its other reads too. A pass starting at block
/// 0 with no retired key's nullifier left ends there: one primary-key probe
/// per retired key, ordered by the key's columns so that the planner probes
/// the index rather than scanning the heap for a row. Otherwise the batch
/// deletes retired keys' rows in its block range: rows of consecutive keys
/// interleave in the heap, and walking it in physical order touches each page
/// once per pass and bounds what one batch dirties.
/// `more` says whether blocks remain past the range.
pub(crate) const PRUNE_NULLIFIER_BATCH: &str = "\
WITH lock AS (
    SELECT pg_try_advisory_xact_lock(
        hashtext('eidola-nullifier-prune'), 'nullifier'::regclass::oid::INTEGER
    ) AS held
), retired AS (
    SELECT coalesce(array_agg(id), '{}') AS ids FROM issuer_key
    WHERE accept_until < $1
), pending AS (
    SELECT CASE WHEN NOT (SELECT held FROM lock) THEN FALSE
                WHEN $2::BIGINT > 0 THEN TRUE ELSE EXISTS (
        SELECT 1 FROM issuer_key k CROSS JOIN LATERAL (
            SELECT 1 FROM nullifier n WHERE n.issuer_key_id = k.id ORDER BY n.value LIMIT 1
        ) probe
        WHERE k.accept_until < $1
    ) END AS has_work
), deleted AS (
    DELETE FROM nullifier
    WHERE (SELECT held FROM lock) AND (SELECT has_work FROM pending)
      AND ctid >= format('(%s,0)', $2::BIGINT)::tid
      AND ctid < format('(%s,0)', $2::BIGINT + $3::BIGINT)::tid
      AND issuer_key_id = ANY ((SELECT ids FROM retired)::TEXT[])
    RETURNING 1
)
SELECT (SELECT held FROM lock) AS held,
       (SELECT count(*) FROM deleted) AS pruned,
       (SELECT has_work FROM pending)
           AND $2::BIGINT + $3::BIGINT
               < pg_relation_size('nullifier') / current_setting('block_size')::BIGINT AS more";

/// One batch of pruning, as [`prune_nullifier_batch`] reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneBatch {
    /// Another session holds the pruning lock; this one did nothing.
    Busy,
    /// `pruned` nullifiers were deleted. The pass continues from `next_block`,
    /// or is complete when it is `None`.
    Pruned {
        pruned: i64,
        next_block: Option<u32>,
    },
}

/// Delete the nullifiers, in heap blocks `[from_block, from_block + blocks)`,
/// of every key whose `accept_until` is before `retired_before`: one bounded
/// batch of a pass that starts at block 0.
///
/// `credentials::prune_retired_nullifiers` sets the cutoff once per pass, from
/// a clock-checked reading, `RETENTION_PAST_ACCEPT` before it, the same
/// margin that bounds every use of a key, so a nullifier outlives anything
/// that could accept a spend of it. Needs only `SELECT` on `issuer_key` and
/// `SELECT`, `DELETE` on `nullifier`.
pub async fn prune_nullifier_batch(
    pool: &Pool,
    retired_before: SystemTime,
    from_block: u32,
    blocks: std::num::NonZeroU32,
) -> Result<PruneBatch, ServerError> {
    in_span(
        tracing::info_span!(
            "db.prune_nullifier_batch",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let (from, count) = (i64::from(from_block), i64::from(blocks.get()));
            let client = checkout(pool).await?;
            let row = client
                .query_typed_one(
                    PRUNE_NULLIFIER_BATCH,
                    &[
                        (&retired_before, Type::TIMESTAMPTZ),
                        (&from, Type::INT8),
                        (&count, Type::INT8),
                    ],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "nullifier pruning failed: {}",
                        error_summary(&e)
                    ))
                })?;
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
        },
    )
    .await
}

/// One nullifier row to record: the issuer key id, the nullifier value, and
/// the sealed refund stored beside it.
pub struct NullifierRecord<'a> {
    pub issuer_key_id: &'a str,
    pub value: &'a [u8],
    pub refund_token: &'a SealedRefundToken,
}

/// Atomically record a nullifier with its sealed refund token, in one
/// statement, so no recorded nullifier is ever without a refund. Returns
/// `true` if successfully recorded, `false` if the nullifier was already
/// present (double-spend attempt), in which case nothing is written.
pub async fn record_nullifier(
    pool: &Pool,
    issuer_key_id: &str,
    value: &[u8],
    refund_token: &SealedRefundToken,
) -> Result<bool, ServerError> {
    record_nullifiers(
        pool,
        &[NullifierRecord {
            issuer_key_id,
            value,
            refund_token,
        }],
    )
    .await
}

/// Record every one of a request's nullifiers, each with its sealed refund
/// token, **all or none**: `true` if every row was inserted, `false` if any
/// was already present (a replay, a recovery that raced the request, or the
/// same nullifier twice in `rows`), in which case nothing is written.
///
/// One transaction, one multi-row `INSERT … ON CONFLICT DO NOTHING` whose
/// count is compared with the number of rows: anything short of all of them
/// rolls the transaction back. A concurrent transaction inserting a shared
/// nullifier waits on the first's uncommitted row and then sees it (or, if
/// the first rolled back, inserts it), so two requests sharing an input can
/// never both record it. Rows are inserted sorted by (issuer key id, value),
/// so two requests sharing nullifiers in opposite orders lock them in the
/// same order and cannot deadlock.
///
/// What the database sees is what one request is: its rows commit together.
/// That discloses the request's input count and key set to whoever watches
/// the database, never an amount (`docs/anonymous-credits.md` → What Postgres may hold).
pub async fn record_nullifiers(
    pool: &Pool,
    rows: &[NullifierRecord<'_>],
) -> Result<bool, ServerError> {
    in_span(
        tracing::info_span!(
            "db.record_nullifiers",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let mut sorted: Vec<&NullifierRecord<'_>> = rows.iter().collect();
            sorted.sort_by(|a, b| (a.issuer_key_id, a.value).cmp(&(b.issuer_key_id, b.value)));
            let key_ids: Vec<&str> = sorted.iter().map(|r| r.issuer_key_id).collect();
            let values: Vec<&[u8]> = sorted.iter().map(|r| r.value).collect();
            let tokens: Vec<&[u8]> = sorted.iter().map(|r| r.refund_token.as_bytes()).collect();

            let mut client = checkout(pool).await?;
            let tx = client.transaction().await.map_err(|e| {
                ServerError::Internal(format!("begin transaction failed: {}", error_summary(&e)))
            })?;
            let inserted = tx
                .execute(
                    "INSERT INTO nullifier (issuer_key_id, value, refund_token) \
             SELECT * FROM unnest($1::text[], $2::bytea[], $3::bytea[]) \
             ON CONFLICT DO NOTHING",
                    &[&key_ids, &values, &tokens],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "record_nullifiers failed: {}",
                        error_summary(&e)
                    ))
                })?;
            if inserted != rows.len() as u64 {
                tx.rollback().await.map_err(|e| {
                    ServerError::Internal(format!("rollback failed: {}", error_summary(&e)))
                })?;
                return Ok(false);
            }
            tx.commit().await.map_err(|e| {
                ServerError::Internal(format!("commit failed: {}", error_summary(&e)))
            })?;
            Ok(true)
        },
    )
    .await
}

/// Store a sealed refund token on an existing nullifier row. Only a
/// [`SealedRefundToken`] is accepted: the CBOR token carries the refund
/// amount and is never written to Postgres in the clear.
pub async fn store_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
    refund_token: &SealedRefundToken,
) -> Result<(), ServerError> {
    in_span(
        tracing::info_span!(
            "db.store_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            client
                .execute(
                    "UPDATE nullifier SET refund_token = $3 \
             WHERE issuer_key_id = $1 AND value = $2",
                    &[&issuer_key_id, &nullifier_value, &refund_token.as_bytes()],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "store_refund_token failed: {}",
                        error_summary(&e)
                    ))
                })?;

            Ok(())
        },
    )
    .await
}

/// Replace the sealed refund token on a nullifier row with `new`, **only if**
/// it is still exactly `expected`: `true` if it was replaced. A
/// compare-and-swap, so of two writers racing over one row (settlement
/// storing the final refund over the provisional one, and recovery declaring
/// the provisional one final) exactly one wins, and the other sees it lost:
/// under Postgres's row lock the loser re-checks its condition against the
/// winner's row and matches nothing.
pub async fn replace_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
    expected: &SealedRefundToken,
    new: &SealedRefundToken,
) -> Result<bool, ServerError> {
    in_span(
        tracing::info_span!(
            "db.replace_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;
            let replaced = client
                .execute(
                    "UPDATE nullifier SET refund_token = $4 \
             WHERE issuer_key_id = $1 AND value = $2 AND refund_token = $3",
                    &[
                        &issuer_key_id,
                        &nullifier_value,
                        &expected.as_bytes(),
                        &new.as_bytes(),
                    ],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!(
                        "replace_refund_token failed: {}",
                        error_summary(&e)
                    ))
                })?;
            Ok(replaced > 0)
        },
    )
    .await
}

/// Retrieve the sealed refund token stored for a nullifier. Returns `None` if
/// the nullifier does not exist or no refund token has been stored yet; the
/// caller opens what comes back ([`crate::credentials::open_refund_token`]).
pub async fn get_refund_token(
    pool: &Pool,
    issuer_key_id: &str,
    nullifier_value: &[u8],
) -> Result<Option<SealedRefundToken>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_refund_token",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let client = checkout(pool).await?;

            let row = client
                .query_opt(
                    "SELECT refund_token FROM nullifier \
             WHERE issuer_key_id = $1 AND value = $2",
                    &[&issuer_key_id, &nullifier_value],
                )
                .await
                .map_err(|e| {
                    ServerError::Internal(format!("get_refund_token failed: {}", error_summary(&e)))
                })?;

            Ok(row
                .and_then(|r| r.get::<_, Option<Vec<u8>>>("refund_token"))
                .map(SealedRefundToken::from_stored))
        },
    )
    .await
}
