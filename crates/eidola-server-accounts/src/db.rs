//! Queries over the account tables of the shared schema
//! (`crates/eidola-schema/schema.sql`): accounts, terms and ledger pages.
//! Balances, purchases and issuances are `eidola_billing`'s, whose `Store`
//! the handlers share (`AppState::billing`). Of `issuer_key` this reads only
//! public columns.

use std::time::SystemTime;

use deadpool_postgres::{Object, Pool};
use eidola_postgres::error_summary;
use eidola_telemetry::trace::in_span;
use uuid::Uuid;

use crate::error::ServerError;

fn failed(what: &str) -> impl FnOnce(tokio_postgres::Error) -> ServerError + '_ {
    move |e| ServerError::Internal(format!("{what} failed: {}", error_summary(&e)))
}

/// Check a connection out of `pool` (timed, `eidola_postgres::checkout`).
/// A request that runs several statements in turn checks out once and passes
/// the connection along.
pub async fn checkout(pool: &Pool) -> Result<Object, ServerError> {
    in_span(
        tracing::info_span!("db.checkout", otel.status_code = tracing::field::Empty),
        async {
            eidola_postgres::checkout(pool)
                .await
                .map_err(|e| ServerError::Internal(format!("db pool error: {e}")))
        },
    )
    .await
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
    in_span(
        tracing::info_span!(
            "db.insert_account",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let row = checkout(pool)
                .await?
                .query_one(
                    "INSERT INTO account (id, secret_hash) VALUES ($1, $2) RETURNING created_at",
                    &[&id, &secret_hash],
                )
                .await
                .map_err(failed("insert account"))?;
            Ok(row.get("created_at"))
        },
    )
    .await
}

/// Retrieve an account by ID.
pub async fn get_account_by_id(pool: &Pool, id: Uuid) -> Result<AccountRow, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_account_by_id",
            otel.status_code = tracing::field::Empty
        ),
        async {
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
        },
    )
    .await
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
    in_span(
        tracing::info_span!(
            "db.set_stripe_customer_id",
            otel.status_code = tracing::field::Empty
        ),
        async {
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
                .ok_or_else(|| {
                    ServerError::Internal("failed to set stripe_customer_id".to_string())
                })
        },
    )
    .await
}

// --- Required documents and acceptance ---

/// The latest version of one legal document.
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
/// version (the highest per document) never regresses. The version is required
/// of existing accounts from `required_from`, or from now if that is `None` or
/// already past.
pub async fn record_required_document(
    pool: &Pool,
    doc: &RequiredDocumentRow,
    required_from: Option<SystemTime>,
) -> Result<RecordRequiredOutcome, ServerError> {
    in_span(
        tracing::info_span!("db.record_required_document", otel.status_code = tracing::field::Empty),
        async {
            let client = checkout(pool).await?;
            let rows = client
                .execute(
                    "INSERT INTO required_document_version \
                         (document, version, sha256, url, first_required_at) \
                     VALUES ($1, $2, $3, $4, GREATEST(now(), $5::timestamptz)) \
                     ON CONFLICT (document, version) DO NOTHING",
                    &[
                        &doc.document,
                        &doc.version,
                        &doc.sha256,
                        &doc.url,
                        &required_from,
                    ],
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
        },
    )
    .await
}

/// The latest version of every gated document: the highest recorded per
/// document, which new accounts must accept and the only one anyone can.
/// Empty when the gate is off.
pub async fn get_required_documents(
    client: &Object,
) -> Result<Vec<RequiredDocumentRow>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_required_documents",
            otel.status_code = tracing::field::Empty
        ),
        async {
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
        },
    )
    .await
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
    in_span(
        tracing::info_span!(
            "db.insert_acceptance",
            otel.status_code = tracing::field::Empty
        ),
        async {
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
        },
    )
    .await
}

/// A document whose latest version an account has not accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnacceptedDocument {
    pub document: String,
    /// The latest version, the only one that can be accepted.
    pub version: i64,
    /// This account's deadline: the earliest `first_required_at` among the
    /// versions newer than the highest one it has accepted.
    pub required_at: SystemTime,
    /// Whether the account is refused purchases and issuance over this
    /// document now: its deadline has passed, or it has accepted no version.
    pub blocking: bool,
}

/// Every document whose latest version the account has not accepted, and
/// whether each blocks it yet, by the database's clock. Taking the earliest
/// deadline means a newer version can bring one forward and never put it off.
pub async fn get_unaccepted_documents(
    client: &Object,
    account_id: Uuid,
) -> Result<Vec<UnacceptedDocument>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.get_unaccepted_documents",
            otel.status_code = tracing::field::Empty
        ),
        async {
            let rows = client
                .query(
                    "SELECT r.document, MAX(r.version) AS version, \
                            MIN(r.first_required_at) AS required_at, \
                            a.version IS NULL OR MIN(r.first_required_at) <= now() AS blocking \
                     FROM required_document_version r \
                     LEFT JOIN (SELECT document, MAX(version) AS version \
                                FROM account_acceptance WHERE account_id = $1 \
                                GROUP BY document) a ON a.document = r.document \
                     WHERE a.version IS NULL OR r.version > a.version \
                     GROUP BY r.document, a.version ORDER BY r.document",
                    &[&account_id],
                )
                .await
                .map_err(failed("query unaccepted documents"))?;
            Ok(rows
                .iter()
                .map(|r| UnacceptedDocument {
                    document: r.get("document"),
                    version: r.get("version"),
                    required_at: r.get("required_at"),
                    blocking: r.get("blocking"),
                })
                .collect())
        },
    )
    .await
}

// --- Issuer keys ---

/// The domain separator of the issuer key `issuer_key_id` (`ACT-v1:` and the
/// four parts of its parameters), if the key is held.
pub async fn issuer_key_domain_separator(
    client: &Object,
    issuer_key_id: &str,
) -> Result<Option<String>, ServerError> {
    in_span(
        tracing::info_span!(
            "db.issuer_key_domain_separator",
            otel.status_code = tracing::field::Empty
        ),
        async {
            Ok(client
                .query_opt(
                    "SELECT domain_separator FROM issuer_key WHERE id = $1",
                    &[&issuer_key_id],
                )
                .await
                .map_err(failed("issuer key lookup"))?
                .map(|row| row.get("domain_separator")))
        },
    )
    .await
}

// --- Ledger ---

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
    in_span(
        tracing::info_span!("db.get_ledger_page", otel.status_code = tracing::field::Empty),
        async {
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
        },
    )
    .await
}
