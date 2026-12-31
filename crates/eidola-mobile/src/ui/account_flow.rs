//! The account steps the phone runs outside any one screen: creating an
//! account, linking one, and the way back from a checkout. What they change is
//! read from the shared account and wallet stores
//! (`eidola_gui_common::stores`), for the default Eidola backend.
//!
//! **An operation here is the app's, not a screen's**: the reader may leave
//! the screen that asked while it runs, and what follows it (the new account's
//! standing read) still happens. Its outcome waits for whichever screen looks.

use std::sync::Arc;

use eidola_app_core::error::AppError;
use eidola_app_core::{AppCore, BalancesResult, TermsAcceptance, TermsDocument};
use eidola_gui_common::stores::{self as shared, AccountStore, ConfigStore};
use gpui::{Context, Entity, Task};
use tokio::sync::oneshot;

/// The backend id the phone's account belongs to: the default Eidola backend.
pub const EIDOLA_BACKEND: &str = eidola_app_core::EIDOLA_BACKEND_ID;

pub struct AccountFlow {
    core: Arc<AppCore>,
    account: Entity<AccountStore>,
    config: Entity<ConfigStore>,
    create_task: Option<Task<()>>,
    create_outcome: Option<Result<CreatedAccount, AppError>>,
    link_task: Option<Task<()>>,
    link_outcome: Option<Result<i64, AppError>>,
    /// The account a checkout or billing link went to the browser for, until
    /// the app comes back.
    checkout_out: Option<String>,
}

/// An account this profile created, as the first run shows it.
#[derive(Debug, Clone)]
pub struct CreatedAccount {
    pub id: String,
    pub secret: String,
    /// Where its acceptance of the terms stands, as the server reported it
    /// after the creation.
    pub terms: TermsAcceptance,
}

/// The answer of a request the shared store runs. The sender goes only with
/// the core's runtime.
pub(super) async fn answer<T>(
    request: Option<oneshot::Receiver<Result<T, AppError>>>,
) -> Result<T, AppError> {
    let dropped = || AppError::Internal {
        message: "background task cancelled".into(),
    };
    request
        .ok_or_else(dropped)?
        .await
        .unwrap_or_else(|_| Err(dropped()))
}

impl AccountFlow {
    pub fn new(core: Arc<AppCore>, stores: &shared::Stores) -> Self {
        Self {
            core,
            account: stores.account.clone(),
            config: stores.config.clone(),
            create_task: None,
            create_outcome: None,
            link_task: None,
            link_outcome: None,
            checkout_out: None,
        }
    }

    /// Create an account, recording acceptance of `accepted`: the snapshot
    /// [`AccountStore::terms`] held when the reader agreed. Refused while a
    /// creation or a link runs.
    pub fn create(&mut self, accepted: Vec<TermsDocument>, cx: &mut Context<Self>) -> bool {
        if self.identity_busy() {
            return false;
        }
        self.create_outcome = None;
        let request = self
            .account
            .read(cx)
            .request_account_create(EIDOLA_BACKEND, accepted);
        self.create_task = Some(cx.spawn(async move |this, cx| {
            let result = answer(request).await;
            this.update(cx, |this, cx| {
                this.create_task = None;
                this.create_outcome = Some(result.map(|created| CreatedAccount {
                    id: created.id,
                    secret: created.secret,
                    terms: created.terms,
                }));
                if matches!(this.create_outcome, Some(Ok(_))) {
                    this.identity_changed(None, cx);
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
        true
    }

    pub fn creating(&self) -> bool {
        self.create_task.is_some()
    }

    pub fn create_outcome(&self) -> Option<&Result<CreatedAccount, AppError>> {
        self.create_outcome.as_ref()
    }

    /// Link an existing account: its balance is read with the candidate
    /// credentials, and they are written only if the check passes
    /// (`AppCore::link_verified_account`), so a bad attempt leaves the profile
    /// as it was and a reader who leaves while the check is out leaves no
    /// account behind. Refused while a creation or a link runs.
    pub fn link(&mut self, id: String, secret: String, cx: &mut Context<Self>) -> bool {
        if self.identity_busy() {
            return false;
        }
        self.link_outcome = None;
        let request = self
            .account
            .read(cx)
            .request_verify_account(EIDOLA_BACKEND, id, secret);
        self.link_task = Some(cx.spawn(async move |this, cx| {
            let result = answer(request).await;
            this.update(cx, |this, cx| this.land_link(result, cx)).ok();
        }));
        cx.notify();
        true
    }

    fn land_link(&mut self, result: Result<BalancesResult, AppError>, cx: &mut Context<Self>) {
        self.link_task = None;
        self.link_outcome = Some(result.map(|balances| {
            let available = balances.available;
            self.identity_changed(Some(balances), cx);
            available
        }));
        cx.notify();
    }

    /// Settle the running link as if the server had answered `result`.
    #[cfg(feature = "dev")]
    pub fn land_link_for_test(
        &mut self,
        result: Result<BalancesResult, AppError>,
        cx: &mut Context<Self>,
    ) {
        self.land_link(result, cx);
    }

    fn identity_changed(&mut self, balances: Option<BalancesResult>, cx: &mut Context<Self>) {
        self.config.update(cx, |c, cx| c.refresh(cx));
        self.account.update(cx, |a, cx| {
            a.account_identity_changed(EIDOLA_BACKEND, balances, cx)
        });
    }

    pub fn linking(&self) -> bool {
        self.link_task.is_some()
    }

    /// A creation or a link is running: each writes the profile's account,
    /// so neither starts while the other runs.
    pub fn identity_busy(&self) -> bool {
        self.create_task.is_some() || self.link_task.is_some()
    }

    /// The last link's outcome: the balance it read, or the refusal.
    pub fn link_outcome(&self) -> Option<&Result<i64, AppError>> {
        self.link_outcome.as_ref()
    }

    /// A first run opens: settled outcomes of earlier visits are not news.
    /// Operations still running stay, and so does an account created but not
    /// saved here, whose secret exists nowhere else.
    pub fn forget_settled_outcomes(&mut self, cx: &mut Context<Self>) {
        if !matches!(
            self.create_outcome,
            Some(Err(AppError::AccountNotSaved { .. }))
        ) {
            self.create_outcome = None;
        }
        self.link_outcome = None;
        self.account
            .update(cx, |a, cx| a.forget_acceptance(EIDOLA_BACKEND, cx));
    }

    /// Turn the Eidola backend off, which is what keeps the first run from
    /// opening again for a reader who goes on without an account.
    pub fn disable_eidola(&self) -> impl Future<Output = Result<(), AppError>> + 'static {
        let core = self.core.clone();
        async move { core.set_backend_enabled(EIDOLA_BACKEND.into(), false).await }
    }

    /// A link minted for the account named went to the browser.
    pub fn checkout_opened(&mut self, minted_for: String) {
        self.checkout_out = Some(minted_for);
    }

    /// The app came back to the foreground: after a checkout, read the
    /// balance (and the subscription a purchase may have started) again,
    /// unless the profile holds another account by now.
    pub fn returned_to_foreground(&mut self, cx: &mut Context<Self>) {
        let Some(minted_for) = self.checkout_out.take() else {
            return;
        };
        self.account.update(cx, |a, cx| {
            if a.mint_is_current(EIDOLA_BACKEND, &minted_for, None) {
                a.refresh_balances(EIDOLA_BACKEND, cx);
                a.refresh_subscription(EIDOLA_BACKEND, cx);
            }
        });
    }
}
