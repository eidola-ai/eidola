//! Dispute targets and the cash debt they leave: every credit effect of a
//! dispute, run inside the caller's transaction under the account row lock.
//!
//! Cash amounts are `NUMERIC` and never leave the database as a Rust number:
//! each step's arithmetic is SQL, and a running amount is carried between
//! steps as `NUMERIC`'s own text, which reads back to the same value and scale.

use deadpool_postgres::Transaction;
use tokio_postgres::Row;
use tokio_postgres::types::ToSql;
use uuid::Uuid;

use crate::BillingError;

/// Locks the account row, which every balance mutation holds until it commits.
const LOCK_ACCOUNT: &str = "SELECT 1 FROM account WHERE id = $1 FOR UPDATE";

/// A dispute to collect for (`$1`), with its purchase's account and currency.
const COLLECTION: &str = "\
SELECT bd.purchase_id, bd.operation_id, bd.debt_minor::TEXT AS debt,
       bd.debt_minor <= 0 AS settled, p.account_id, p.currency
FROM billing_dispute bd JOIN billing_purchase p ON p.id = bd.purchase_id
WHERE bd.id = $1";

/// The paid lots a debt is collected from (`$1` account, `$2` currency, `$3`
/// the disputed purchase, taken first), each with its remaining credits:
/// unexpired ones, or once closure began, those unexpired when it began and
/// those bought since; earliest expiry first.
const COLLECTION_LOTS: &str = "\
SELECT p.id, p.expires_at, p.credits, p.paid_minor, COALESCE(SUM(cl.delta), 0)::BIGINT AS remaining
FROM billing_purchase p JOIN credit_ledger cl ON cl.purchase_id = p.id
WHERE p.account_id = $1 AND p.currency = $2 AND p.paid_minor > 0
  AND (p.expires_at > COALESCE((SELECT billing_close_requested_at FROM account WHERE id = $1), clock_timestamp())
       OR p.purchased_at >= (SELECT billing_close_requested_at FROM account WHERE id = $1))
GROUP BY p.id HAVING SUM(cl.delta) > 0
ORDER BY (p.id = $3) DESC, p.expires_at, p.id";

/// Collects from one lot: takes the whole credits the debt `$1` buys at the
/// lot's price (`$4` paid for `$3` credits), rounded down and at most the
/// `$2` remaining, as a clawback under the dispute's operation, and records
/// the allocation and its cash value. Returns the debt left. `$5` account,
/// `$6` the lot's expiry, `$7` the lot, `$8` operation, `$9` dispute.
const COLLECT_FROM_LOT: &str = "\
WITH step AS MATERIALIZED (
    SELECT take, take::NUMERIC * $4::BIGINT / $3::BIGINT AS value
    FROM (SELECT LEAST($2::BIGINT, FLOOR($1::TEXT::NUMERIC * $3::BIGINT / $4::BIGINT)::BIGINT) AS take) t
    WHERE take > 0),
entry AS (
    INSERT INTO credit_ledger (account_id, delta, reason, expires_at, purchase_id, billing_operation_id)
    SELECT $5::UUID, -take, 'dispute_clawback', $6::TIMESTAMPTZ, $7::TEXT, $8::UUID FROM step
    RETURNING id),
effect AS (
    INSERT INTO billing_dispute_effect (ledger_id, dispute_id, purchase_id, credits, cash_minor)
    SELECT entry.id, $9::TEXT, $7::TEXT, step.take, step.value FROM entry, step)
SELECT debt::TEXT AS debt, debt <= 0 AS settled
FROM (SELECT COALESCE((SELECT GREATEST(0, $1::TEXT::NUMERIC - value) FROM step),
                      $1::TEXT::NUMERIC) AS debt) d";

const SET_DEBT: &str = "UPDATE billing_dispute SET debt_minor = $2::TEXT::NUMERIC WHERE id = $1";

/// Consume dispute `dispute`'s outstanding cash debt using credits at each
/// lot's own price. Integer credits are rounded down: never an extra credit
/// to round cash.
pub(crate) async fn collect_debt(tx: &Transaction<'_>, dispute: &str) -> Result<(), BillingError> {
    let d = query_opt(tx, COLLECTION, &[&dispute])
        .await?
        .ok_or_else(|| BillingError::NotFound("dispute not found".into()))?;
    let account: Uuid = d.get("account_id");
    let operation: Uuid = d.get("operation_id");
    let purchase: String = d.get("purchase_id");
    let currency: String = d.get("currency");
    let mut debt: String = d.get("debt");
    let mut settled: bool = d.get("settled");
    query(tx, LOCK_ACCOUNT, &[&account]).await?;
    for lot in query(tx, COLLECTION_LOTS, &[&account, &currency, &purchase]).await? {
        if settled {
            break;
        }
        let id: String = lot.get("id");
        let expires_at: std::time::SystemTime = lot.get("expires_at");
        let (credits, paid, remaining): (i64, i64, i64) = (
            lot.get("credits"),
            lot.get("paid_minor"),
            lot.get("remaining"),
        );
        let step = query_one(
            tx,
            COLLECT_FROM_LOT,
            &[
                &debt,
                &remaining,
                &credits,
                &paid,
                &account,
                &expires_at,
                &id,
                &operation,
                &dispute,
            ],
        )
        .await?;
        debt = step.get("debt");
        settled = step.get("settled");
    }
    query(tx, SET_DEBT, &[&dispute, &debt]).await?;
    Ok(())
}

/// A dispute whose target moves to `$2`: whether that raises it, whether it
/// clears it, and if not, the release left once outstanding debt has
/// absorbed what it can (`release`) and the debt left (`debt`).
const RETARGET: &str = "\
SELECT p.account_id, bd.operation_id,
       $2::TEXT::NUMERIC > bd.target_minor AS raise, $2::TEXT::NUMERIC = 0 AS clear,
       (bd.target_minor - $2::TEXT::NUMERIC - x.absorbed)::TEXT AS release,
       bd.target_minor - $2::TEXT::NUMERIC - x.absorbed <= 0 AS released,
       (bd.debt_minor - x.absorbed)::TEXT AS debt
FROM billing_dispute bd JOIN billing_purchase p ON p.id = bd.purchase_id,
     LATERAL (SELECT LEAST(bd.target_minor - $2::TEXT::NUMERIC, bd.debt_minor) AS absorbed) x
WHERE bd.id = $1";

/// A raised target (`$2`) adds the difference to the dispute's debt.
const RAISE_TARGET: &str = "\
UPDATE billing_dispute SET debt_minor = debt_minor + $2::TEXT::NUMERIC - target_minor,
    target_minor = $2::TEXT::NUMERIC WHERE id = $1";

/// A dispute's unreversed allocations (`$1`), most recent first.
const EFFECTS: &str = "\
SELECT e.ledger_id, e.purchase_id, e.credits, e.restored_credits, e.cash_minor::TEXT AS cash,
       cl.expires_at
FROM billing_dispute_effect e JOIN credit_ledger cl ON cl.id = e.ledger_id
WHERE e.dispute_id = $1 AND e.restored_credits < e.credits
ORDER BY cl.created_at DESC, e.ledger_id";

/// Reverses one allocation: all of what is left of it when the target is
/// cleared (`$2` = 0), otherwise the whole credits the release `$1` covers at
/// the allocation's own price (`$5` cash for `$3` credits, `$4` already
/// restored), rounded up. Restores them with the allocation's original expiry
/// and returns the release left. `$6` account, `$7` expiry, `$8` purchase,
/// `$9` operation, `$10` the allocation's ledger entry.
const RESTORE_FROM_EFFECT: &str = "\
WITH step AS MATERIALIZED (
    SELECT restore, restore::NUMERIC * $5::TEXT::NUMERIC / $3::BIGINT AS amount
    FROM (SELECT CASE WHEN $2::TEXT::NUMERIC = 0 THEN $3::BIGINT - $4::BIGINT
                      ELSE LEAST($3::BIGINT - $4::BIGINT,
                                 CEIL($1::TEXT::NUMERIC * $3::BIGINT / $5::TEXT::NUMERIC)::BIGINT)
                 END AS restore) r
    WHERE restore > 0),
entry AS (
    INSERT INTO credit_ledger (account_id, delta, reason, expires_at, purchase_id, billing_operation_id)
    SELECT $6::UUID, restore, 'dispute_reversal', $7::TIMESTAMPTZ, $8::TEXT, $9::UUID FROM step),
effect AS (
    UPDATE billing_dispute_effect SET restored_credits = restored_credits + step.restore
    FROM step WHERE ledger_id = $10::UUID)
SELECT release::TEXT AS release, release <= 0 AS released
FROM (SELECT COALESCE((SELECT $1::TEXT::NUMERIC - amount FROM step),
                      $1::TEXT::NUMERIC) AS release) r";

/// The target `$2` reached: a cleared target owes nothing; otherwise the debt
/// `$3` grows by any release `$4` reversals overshot.
const SETTLE_TARGET: &str = "\
UPDATE billing_dispute SET target_minor = $2::TEXT::NUMERIC,
    debt_minor = CASE WHEN $2::TEXT::NUMERIC = 0 THEN 0
                      ELSE $3::TEXT::NUMERIC + GREATEST(0, -$4::TEXT::NUMERIC) END
WHERE id = $1";

/// Move dispute `dispute` toward the authoritative cash target `target` (a
/// `NUMERIC`'s text), reversing recorded allocations (not today's price or
/// expiry) when a refund overlaps or the dispute is won.
pub(crate) async fn set_dispute_target(
    tx: &Transaction<'_>,
    dispute: &str,
    target: &str,
) -> Result<(), BillingError> {
    let d = query_opt(tx, RETARGET, &[&dispute, &target])
        .await?
        .ok_or_else(|| BillingError::NotFound("dispute not found".into()))?;
    let account: Uuid = d.get("account_id");
    let operation: Uuid = d.get("operation_id");
    query(tx, LOCK_ACCOUNT, &[&account]).await?;
    if d.get::<_, bool>("raise") {
        query(tx, RAISE_TARGET, &[&dispute, &target]).await?;
        return collect_debt(tx, dispute).await;
    }
    let clear: bool = d.get("clear");
    let debt: String = d.get("debt");
    let mut release: String = d.get("release");
    let mut released: bool = d.get("released");
    for effect in query(tx, EFFECTS, &[&dispute]).await? {
        if released && !clear {
            break;
        }
        let ledger: Uuid = effect.get("ledger_id");
        let purchase: String = effect.get("purchase_id");
        let expires_at: Option<std::time::SystemTime> = effect.get("expires_at");
        let (credits, restored): (i64, i64) =
            (effect.get("credits"), effect.get("restored_credits"));
        let cash: String = effect.get("cash");
        let step = query_one(
            tx,
            RESTORE_FROM_EFFECT,
            &[
                &release,
                &target,
                &credits,
                &restored,
                &cash,
                &account,
                &expires_at,
                &purchase,
                &operation,
                &ledger,
            ],
        )
        .await?;
        release = step.get("release");
        released = step.get("released");
    }
    query(tx, SETTLE_TARGET, &[&dispute, &target, &debt, &release]).await?;
    Ok(())
}

const PURCHASE: &str =
    "SELECT account_id, charge_id, paid_minor FROM billing_purchase WHERE id = $1";

/// What is left of purchase `$3`'s payment (`$1`, charge `$2`) after its
/// succeeded refunds and the refunds paid outside Stripe.
const UNREFUNDED: &str = "\
SELECT GREATEST(0, $1::BIGINT
    - COALESCE((SELECT SUM(amount_minor) FROM billing_refund_observation WHERE charge_id = $2
                AND status = 'succeeded'), 0)
    - COALESCE((SELECT SUM(r.amount_minor) FROM billing_external_refund e
                JOIN billing_refund_operation r ON r.id = e.operation_id WHERE r.purchase_id = $3), 0)
)::TEXT AS remaining";

/// A purchase's disputes (`$1`), and whether each still claims cash.
const DISPUTES: &str = "\
SELECT id, status IN ('needs_response', 'under_review', 'lost') AS active, amount_minor
FROM billing_dispute WHERE purchase_id = $1 ORDER BY id";

/// A dispute's target: what it claims (`$2`, when `$1` it is active) of the
/// `$3` left, and what is left after it.
const TARGET: &str = "\
SELECT t::TEXT AS target, ($3::TEXT::NUMERIC - t)::TEXT AS remaining
FROM (SELECT CASE WHEN $1::BOOLEAN THEN LEAST($2::BIGINT, $3::TEXT::NUMERIC) ELSE 0 END AS t) x";

/// Every dispute of account `$1` with debt outstanding.
const DEBTORS: &str = "\
SELECT bd.id FROM billing_dispute bd JOIN billing_purchase bp ON bp.id = bd.purchase_id
WHERE bp.account_id = $1 AND bd.debt_minor > 0 ORDER BY bd.id";

/// Bring every dispute of purchase `purchase` to the cash its charge still
/// stands for, in dispute order, then settle the account's outstanding debts.
pub(crate) async fn refresh_charge(
    tx: &Transaction<'_>,
    purchase: &str,
) -> Result<(), BillingError> {
    let p = query_opt(tx, PURCHASE, &[&purchase])
        .await?
        .ok_or_else(|| BillingError::NotFound("purchase not found".into()))?;
    let account: Uuid = p.get("account_id");
    let charge: Option<String> = p.get("charge_id");
    let paid: i64 = p.get("paid_minor");
    query(tx, LOCK_ACCOUNT, &[&account]).await?;
    let mut remaining: String = query_one(tx, UNREFUNDED, &[&paid, &charge, &purchase])
        .await?
        .get("remaining");
    for d in query(tx, DISPUTES, &[&purchase]).await? {
        let id: String = d.get("id");
        let (active, amount): (bool, i64) = (d.get("active"), d.get("amount_minor"));
        let step = query_one(tx, TARGET, &[&active, &amount, &remaining]).await?;
        let target: String = step.get("target");
        set_dispute_target(tx, &id, &target).await?;
        remaining = step.get("remaining");
    }
    // A win can restore paid credits another outstanding dispute is owed.
    // Settle those debts before any restored credit becomes convertible.
    for d in query(tx, DEBTORS, &[&account]).await? {
        collect_debt(tx, &d.get::<_, String>("id")).await?;
    }
    Ok(())
}

async fn query(
    tx: &Transaction<'_>,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<Vec<Row>, BillingError> {
    let statement = tx.prepare_cached(sql).await?;
    Ok(tx.query(&statement, params).await?)
}

async fn query_one(
    tx: &Transaction<'_>,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<Row, BillingError> {
    let statement = tx.prepare_cached(sql).await?;
    Ok(tx.query_one(&statement, params).await?)
}

async fn query_opt(
    tx: &Transaction<'_>,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<Option<Row>, BillingError> {
    let statement = tx.prepare_cached(sql).await?;
    Ok(tx.query_opt(&statement, params).await?)
}
