//! An account's available balance, as the account service reports it and the
//! issuance debit ([`crate::issuance`]) checks it.

use deadpool_postgres::GenericClient;
use uuid::Uuid;

use crate::BillingError;

/// An account's available balance (`$1` the account): its unexpired credits,
/// read as two index ranges over `idx_ledger_account_lots` so expired history
/// is never read. Cash debt from lost disputes is money in its original
/// currency, never an at-par overdraft, so its credit equivalent is shown only
/// when no positive credits remain.
pub const AVAILABLE_BALANCE: &str = "\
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

/// Locks the account row, which every balance mutation takes first and holds
/// until it commits.
pub(crate) const LOCK_ACCOUNT: &str = "SELECT 1 FROM account WHERE id = $1 FOR UPDATE";

/// The available balance of `account_id` ([`AVAILABLE_BALANCE`]).
pub async fn available_balance(
    client: &impl GenericClient,
    account_id: Uuid,
) -> Result<i64, BillingError> {
    Ok(client
        .query_one(AVAILABLE_BALANCE, &[&account_id])
        .await?
        .get("balance"))
}
