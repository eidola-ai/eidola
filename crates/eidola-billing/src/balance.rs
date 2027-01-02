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

/// An account's balance, with what sizes its automatic conversions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BalanceSummary {
    /// [`AVAILABLE_BALANCE`].
    pub available: i64,
    /// What the account's current subscription periods grant per 30 days
    /// ([`balance_summary`]).
    pub subscription_grant_30d: i64,
    /// Credits converted to credentials in the last 30 days.
    pub converted_30d: i64,
    /// Whether any credits were ever converted.
    pub ever_converted: bool,
}

/// Reads `account_id`'s [`BalanceSummary`] in one statement, so from one
/// snapshot.
///
/// **The grant.** A subscription purchase is current until it expires, which
/// is when its period ends. It counts at what it granted less what refunds,
/// clawbacks and adjustments have taken back. Conversions are not subtracted,
/// so spending leaves the rate alone; for the same reason a refund or
/// clawback lowers it only by the unspent credits it took. The purchase's
/// credits are divided by the calendar months in its period, a month counting
/// as 30 days, so twelve months' credits for a year come to exactly the
/// monthly plan's. Each purchase rounds down to a whole credit, and current
/// purchases are summed. A purchase does not name its subscription, so one
/// bought to replace another counts beside it until the older expires.
///
/// **The months.** A period's start is not stored, only when it was paid and
/// when it ends. `n` calendar months are at most `31n` days, and for any
/// whole number of months up to three years more than `31(n - 1) + 1`, so the
/// days from payment to the end, less one, divided by 31 and rounded up, give
/// `n`. A monthly period paid late is still one month; a yearly one paid
/// more than about three weeks late counts as eleven. A period shorter than a
/// month counts as a month, so the rate is never above what was granted.
///
/// **Conversions** come from the ledger, which is never pruned, not from
/// `credential_issuance`, which is. The first one is found in `created_at`
/// order so that `idx_ledger_account_history` serves it.
///
/// Sums are `NUMERIC`, and only the results are narrowed to `BIGINT`.
pub async fn balance_summary(
    client: &impl GenericClient,
    account_id: Uuid,
) -> Result<BalanceSummary, BillingError> {
    let row = client
        .query_one(&balance_summary_sql(), &[&account_id])
        .await?;
    Ok(BalanceSummary {
        available: row.get("balance"),
        subscription_grant_30d: row.get("subscription_grant_30d"),
        converted_30d: row.get("converted_30d"),
        ever_converted: row.get("ever_converted"),
    })
}

/// [`balance_summary`]'s statement (`$1` the account).
fn balance_summary_sql() -> String {
    format!(
        "\
SELECT available.balance,
    (SELECT COALESCE(SUM(per_month), 0)::BIGINT
     FROM (SELECT FLOOR(GREATEST(SUM(l.delta), 0) / GREATEST(CEIL(
                      (EXTRACT(EPOCH FROM p.expires_at - p.purchased_at) - 86400) / (31 * 86400)
                  ), 1)) AS per_month
           FROM credit_ledger l JOIN billing_purchase p ON p.id = l.purchase_id
           WHERE l.account_id = $1 AND l.expires_at > now()
             AND l.reason <> 'credential_issuance' AND p.kind = 'subscription_renewal'
           GROUP BY p.id) grants) AS subscription_grant_30d,
    (SELECT COALESCE(-SUM(delta), 0)::BIGINT FROM credit_ledger
     WHERE account_id = $1 AND reason = 'credential_issuance'
       AND created_at > now() - INTERVAL '720 hours') AS converted_30d,
    (SELECT created_at FROM credit_ledger
     WHERE account_id = $1 AND reason = 'credential_issuance'
     ORDER BY created_at LIMIT 1) IS NOT NULL AS ever_converted
FROM ({AVAILABLE_BALANCE}) available"
    )
}
