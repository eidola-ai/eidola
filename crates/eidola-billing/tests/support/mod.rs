//! The guard's operations as one call each: take the account's lock, run,
//! release. A lock still being released by a test's earlier work is waited for.

use std::time::Duration;

use eidola_billing::BillingError;
use eidola_billing::observation::{DisputeObservation, Purchase, RefundObservation};
use eidola_billing::store::{Applied, ReconciliationGuard, RefundOperation, RefundRequest, Store};
use uuid::Uuid;

pub async fn lock(store: &Store, account: Uuid) -> ReconciliationGuard {
    for _ in 0..200 {
        match store.lock_reconciliation(account).await {
            Err(BillingError::Conflict(_) | BillingError::Busy) => {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            guard => return guard.unwrap(),
        }
    }
    panic!("the account's lock was never free");
}

macro_rules! locked {
    ($store:expr, $account:expr, $guard:ident => $run:expr) => {{
        let mut $guard = lock($store, $account).await;
        let result = $run.await;
        $guard.release().await.unwrap();
        result
    }};
}

#[allow(async_fn_in_trait, dead_code)]
pub trait Locked {
    async fn apply_observations(
        &self,
        account: Uuid,
        purchases: &[Purchase],
        refunds: &[RefundObservation],
        disputes: &[DisputeObservation],
    ) -> Result<Applied, BillingError>;
    /// Whether the purchase was new.
    async fn record_purchase(&self, account: Uuid, p: &Purchase) -> Result<bool, BillingError>;
    async fn observe_refund(
        &self,
        account: Uuid,
        r: &RefundObservation,
    ) -> Result<(), BillingError>;
    async fn observe_dispute(
        &self,
        account: Uuid,
        d: &DisputeObservation,
    ) -> Result<(), BillingError>;
    async fn prepare_refund(&self, r: &RefundRequest) -> Result<RefundOperation, BillingError>;
    async fn mark_submitted(&self, id: Uuid) -> Result<RefundOperation, BillingError>;
    async fn mark_refund_rejected(&self, id: Uuid) -> Result<(), BillingError>;
    async fn release_refund(&self, id: Uuid) -> Result<(), BillingError>;
    async fn retry_refund(
        &self,
        id: Uuid,
        new_id: Uuid,
        reason: &str,
    ) -> Result<RefundOperation, BillingError>;
    async fn confirm_external_refund(&self, id: Uuid, reference: &str) -> Result<(), BillingError>;
    async fn begin_close(&self, account: Uuid) -> Result<bool, BillingError>;
    async fn finalize_close(&self, account: Uuid) -> Result<bool, BillingError>;
}

impl Locked for Store {
    async fn apply_observations(
        &self,
        account: Uuid,
        purchases: &[Purchase],
        refunds: &[RefundObservation],
        disputes: &[DisputeObservation],
    ) -> Result<Applied, BillingError> {
        locked!(self, account, guard => guard.apply_observations(purchases, refunds, disputes))
    }

    async fn record_purchase(&self, account: Uuid, p: &Purchase) -> Result<bool, BillingError> {
        self.apply_observations(account, std::slice::from_ref(p), &[], &[])
            .await
            .map(|applied| !applied.purchases.is_empty())
    }

    async fn observe_refund(
        &self,
        account: Uuid,
        r: &RefundObservation,
    ) -> Result<(), BillingError> {
        self.apply_observations(account, &[], std::slice::from_ref(r), &[])
            .await
            .map(drop)
    }

    async fn observe_dispute(
        &self,
        account: Uuid,
        d: &DisputeObservation,
    ) -> Result<(), BillingError> {
        self.apply_observations(account, &[], &[], std::slice::from_ref(d))
            .await
            .map(drop)
    }

    async fn prepare_refund(&self, r: &RefundRequest) -> Result<RefundOperation, BillingError> {
        locked!(self, r.account_id, guard => guard.prepare_refund(r))
    }

    async fn mark_submitted(&self, id: Uuid) -> Result<RefundOperation, BillingError> {
        locked!(self, self.get_refund(id).await?.account_id, guard => guard.mark_submitted(id))
    }

    async fn mark_refund_rejected(&self, id: Uuid) -> Result<(), BillingError> {
        locked!(self, self.get_refund(id).await?.account_id, guard => guard.mark_refund_rejected(id))
    }

    async fn release_refund(&self, id: Uuid) -> Result<(), BillingError> {
        locked!(self, self.get_refund(id).await?.account_id, guard => guard.release_refund(id))
    }

    async fn retry_refund(
        &self,
        id: Uuid,
        new_id: Uuid,
        reason: &str,
    ) -> Result<RefundOperation, BillingError> {
        locked!(self, self.get_refund(id).await?.account_id, guard => guard.retry_refund(id, new_id, reason))
    }

    async fn confirm_external_refund(&self, id: Uuid, reference: &str) -> Result<(), BillingError> {
        locked!(self, self.get_refund(id).await?.account_id, guard => guard.confirm_external_refund(id, reference))
    }

    async fn begin_close(&self, account: Uuid) -> Result<bool, BillingError> {
        locked!(self, account, guard => guard.begin_close("account closure requested"))
    }

    async fn finalize_close(&self, account: Uuid) -> Result<bool, BillingError> {
        locked!(self, account, guard => guard.finalize_close())
    }
}
