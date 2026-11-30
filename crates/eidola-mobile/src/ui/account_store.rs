//! The account and the wallet, as the phone shows them: the same reads and
//! writes as the desktop app's account and wallet stores
//! (`crates/eidola-gui/src/stores/account.rs`, `wallet.rs`), cut to what the
//! phone offers.
//!
//! - **The configured account** is a snapshot of the default Eidola
//!   backend's account as app-core's config state carries it
//!   ([`AccountStore::config`]), re-read on `Change::Config`. It is a cache:
//!   anything deciding whether a credential-bearing round trip still belongs
//!   to the account configured *now* asks [`AccountStore::mint_is_current`],
//!   which reads app-core's own copy of the account past it (the desktop's
//!   rule).
//! - **Balances, prices, the subscription and the terms** are live server
//!   reads, each a [`Loadable`] with its own supersede slot. Nothing on the
//!   bus invalidates them; the screens that show them ask on every visit.
//!   A purchase finishes in the browser, so the first time the app comes back
//!   to the foreground after a checkout link went out, the balance is read
//!   again ([`AccountStore::returned_to_foreground`]).
//! - **State that describes an account does not outlive it**: creating,
//!   linking and resetting all drop the subscription and the balance
//!   ([`AccountStore::identity_changed`], [`AccountStore::reset`]).
//! - **The account steps turn the Eidola backend on** when it is off: a
//!   disabled backend is sent nothing, and a terms read, a creation and a
//!   link each need it. Left without an account, they turn it off again
//!   ([`AccountStore::leave_account_steps`]); with one, it stays on.
//! - **The wallet's lifecycle** ([`WalletStore`]) is read-only here, re-read
//!   on `Change::Wallet` and `Change::Account` naming the default Eidola
//!   backend (another gateway's event is not the phone's to answer).

use std::rc::Rc;

use eidola_app_core::error::AppError;
use eidola_app_core::{
    AppCore, BalancesResult, CheckoutMint, ConfigState, CredentialLifecycleInfo, PortalMint,
    PriceInfo, SubscriptionInfo, TermsAcceptance, TermsDocument,
};
use gpui::{Context, Task};

use super::loadable::Loadable;

/// The backend id the account belongs to: the default Eidola backend.
pub const EIDOLA_BACKEND: &str = eidola_app_core::EIDOLA_BACKEND_ID;

pub struct AccountStore {
    core: Rc<AppCore>,
    config: ConfigState,
    balances: Loadable<BalancesResult>,
    balances_task: Option<Task<()>>,
    prices: Loadable<Vec<PriceInfo>>,
    prices_task: Option<Task<()>>,
    subscription: Loadable<SubscriptionInfo>,
    subscription_task: Option<Task<()>>,
    terms: Loadable<Vec<TermsDocument>>,
    terms_task: Option<Task<()>>,
    /// Whether the Eidola backend is enabled (`None` until read). Choosing to
    /// go on without an account disables it, which is what keeps the first
    /// run from opening again.
    eidola_enabled: Loadable<bool>,
    backends_task: Option<Task<()>>,
    /// The account steps turned the Eidola backend on (a disabled backend is
    /// sent nothing, so a terms read, a creation or a link needs it on), and
    /// no account has come of them yet: leaving them turns it off again
    /// ([`Self::leave_account_steps`]).
    steps_turned_on: bool,
    /// The last account write that was refused (a reset).
    op_error: Option<AppError>,
    /// A checkout link went to the browser and the balance has not been
    /// read since the app came back.
    checkout_out: bool,
    create_task: Option<Task<()>>,
    create_outcome: Option<Result<CreatedAccount, AppError>>,
    reset_task: Option<Task<()>>,
    link_task: Option<Task<()>>,
    link_outcome: Option<Result<i64, AppError>>,
    accept_task: Option<Task<()>>,
    accept_outcome: Option<Result<TermsAcceptance, AppError>>,
}

/// An account this profile created, as the first run shows it.
#[derive(Debug, Clone)]
pub struct CreatedAccount {
    pub id: String,
    pub secret: String,
    /// Where its acceptance of the terms stands, as the server reported it
    /// after the creation.
    pub terms: TermsAcceptance,
    /// The snapshot the reader agreed to.
    pub agreed: Vec<TermsDocument>,
}

impl AccountStore {
    pub fn new(core: Rc<AppCore>, cx: &mut Context<Self>) -> Self {
        let config = core.config_state();
        let mut store = Self {
            core,
            config,
            balances: Loadable::NotLoaded,
            balances_task: None,
            prices: Loadable::NotLoaded,
            prices_task: None,
            subscription: Loadable::NotLoaded,
            subscription_task: None,
            terms: Loadable::NotLoaded,
            terms_task: None,
            eidola_enabled: Loadable::NotLoaded,
            backends_task: None,
            steps_turned_on: false,
            op_error: None,
            checkout_out: false,
            create_task: None,
            create_outcome: None,
            reset_task: None,
            link_task: None,
            link_outcome: None,
            accept_task: None,
            accept_outcome: None,
        };
        store.refresh_backends(cx);
        store
    }

    pub fn config(&self) -> &ConfigState {
        &self.config
    }

    pub fn has_account(&self) -> bool {
        self.config.has_account && self.config.has_account_secret
    }

    pub fn balances(&self) -> &Loadable<BalancesResult> {
        &self.balances
    }

    pub fn prices(&self) -> &Loadable<Vec<PriceInfo>> {
        &self.prices
    }

    pub fn subscription(&self) -> &Loadable<SubscriptionInfo> {
        &self.subscription
    }

    pub fn terms(&self) -> &Loadable<Vec<TermsDocument>> {
        &self.terms
    }

    pub fn eidola_enabled(&self) -> &Loadable<bool> {
        &self.eidola_enabled
    }

    pub fn op_error(&self) -> Option<&AppError> {
        self.op_error.as_ref()
    }

    /// The config changed: re-read the snapshot. Credentials that changed
    /// under the store (from anywhere) take the account's state with them.
    pub fn on_config_changed(&mut self, cx: &mut Context<Self>) {
        let config = self.core.config_state();
        let identity_moved = (
            config.account_id.as_deref(),
            config.account_secret.as_deref(),
        ) != (
            self.config.account_id.as_deref(),
            self.config.account_secret.as_deref(),
        );
        self.config = config;
        if identity_moved {
            self.forget_account_scoped_state();
        }
        cx.notify();
    }

    fn forget_account_scoped_state(&mut self) {
        self.balances = Loadable::NotLoaded;
        self.balances_task = None;
        self.subscription = Loadable::NotLoaded;
        self.subscription_task = None;
        self.checkout_out = false;
    }

    /// The configured account is now a different one (created or linked):
    /// drop what the last one owned and read the new one's standing.
    /// Called on the commit, never on the attempt.
    pub fn identity_changed(&mut self, cx: &mut Context<Self>) {
        self.config = self.core.config_state();
        self.forget_account_scoped_state();
        self.refresh_balances(cx);
        self.refresh_subscription(cx);
        cx.notify();
    }

    pub fn refresh_balances(&mut self, cx: &mut Context<Self>) {
        if !self.has_account() {
            self.balances = Loadable::NotLoaded;
            return;
        }
        self.balances = std::mem::replace(&mut self.balances, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.balances_task = Some(cx.spawn(async move |this, cx| {
            let result = core.account_balances(EIDOLA_BACKEND).await;
            this.update(cx, |this, cx| {
                this.balances_task = None;
                this.balances =
                    std::mem::replace(&mut this.balances, Loadable::NotLoaded).resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    /// A verified account's balance, as the check that linked it read it.
    pub fn set_balances(&mut self, balances: BalancesResult, cx: &mut Context<Self>) {
        self.balances = Loadable::Loaded {
            value: balances,
            stale: false,
        };
        self.balances_task = None;
        cx.notify();
    }

    pub fn refresh_prices(&mut self, cx: &mut Context<Self>) {
        self.prices = std::mem::replace(&mut self.prices, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.prices_task = Some(cx.spawn(async move |this, cx| {
            let result = core.account_prices(EIDOLA_BACKEND).await;
            this.update(cx, |this, cx| {
                this.prices_task = None;
                this.prices =
                    std::mem::replace(&mut this.prices, Loadable::NotLoaded).resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    pub fn refresh_subscription(&mut self, cx: &mut Context<Self>) {
        if !self.has_account() {
            self.subscription = Loadable::NotLoaded;
            return;
        }
        self.subscription =
            std::mem::replace(&mut self.subscription, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.subscription_task = Some(cx.spawn(async move |this, cx| {
            let result = core.account_subscription(EIDOLA_BACKEND).await;
            this.update(cx, |this, cx| {
                this.subscription_task = None;
                this.subscription =
                    std::mem::replace(&mut this.subscription, Loadable::NotLoaded).resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    /// Re-read the documents the server requires acceptance of. The consent
    /// screen renders this snapshot, and creation submits the same value.
    /// Part of the account steps: the backend is turned on for it if it is
    /// off ([`switch_on_for_account_steps`]).
    pub fn refresh_terms(&mut self, cx: &mut Context<Self>) {
        self.terms = std::mem::replace(&mut self.terms, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.terms_task = Some(cx.spawn(async move |this, cx| {
            let switched = switch_on_for_account_steps(&core).await;
            let result = match &switched {
                Ok(_) => core.current_terms(EIDOLA_BACKEND).await,
                Err(e) => Err(e.clone()),
            };
            this.update(cx, |this, cx| {
                this.note_switched(&switched);
                this.terms_task = None;
                this.terms =
                    std::mem::replace(&mut this.terms, Loadable::NotLoaded).resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    pub fn refresh_backends(&mut self, cx: &mut Context<Self>) {
        self.eidola_enabled =
            std::mem::replace(&mut self.eidola_enabled, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.backends_task = Some(cx.spawn(async move |this, cx| {
            let result = core.list_backends().await.map(|backends| {
                backends
                    .iter()
                    .find(|b| b.id == EIDOLA_BACKEND)
                    .is_some_and(|b| b.enabled)
            });
            this.update(cx, |this, cx| {
                this.backends_task = None;
                this.eidola_enabled =
                    std::mem::replace(&mut this.eidola_enabled, Loadable::NotLoaded)
                        .resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    /// The account steps were left without an account: if they turned the
    /// Eidola backend on, it goes off again, as it was (so the first run
    /// stays closed).
    pub fn leave_account_steps(&mut self, cx: &mut Context<Self>) {
        if !self.steps_turned_on || self.has_account() {
            return;
        }
        self.steps_turned_on = false;
        let off = self.set_eidola_enabled(false);
        cx.spawn(async move |_, _| {
            if let Err(e) = off.await {
                log::error!("could not turn the Eidola backend off: {e}");
            }
        })
        .detach();
    }

    /// Whether the account steps turned the Eidola backend on (test seam).
    #[doc(hidden)]
    pub fn steps_turned_on(&self) -> bool {
        self.steps_turned_on
    }

    fn note_switched(&mut self, switched: &Result<bool, AppError>) {
        if matches!(switched, Ok(true)) {
            self.steps_turned_on = true;
        }
    }

    /// Turn the Eidola backend on or off. Going on without an account turns
    /// it off (so the first run does not open again); the account steps turn
    /// it on, since a disabled backend is sent nothing.
    pub fn set_eidola_enabled(
        &self,
        enabled: bool,
    ) -> impl std::future::Future<Output = Result<(), AppError>> + 'static {
        let core = self.core.clone();
        async move {
            core.set_backend_enabled(EIDOLA_BACKEND.into(), enabled)
                .await
        }
    }

    /// Create an account, recording acceptance of `accepted`: the snapshot
    /// this store's [`terms`](Self::terms) held when the reader agreed.
    ///
    /// **The operation is the store's, not a screen's**: the reader may leave
    /// the screen that asked while it runs, and what follows the creation
    /// (the Eidola backend turned back on, the new account's standing read)
    /// still happens. Its outcome waits here for whichever screen looks
    /// ([`Self::create_outcome`]). Refused while one is running.
    pub fn create(&mut self, accepted: Vec<TermsDocument>, cx: &mut Context<Self>) -> bool {
        if self.identity_busy() {
            return false;
        }
        self.create_outcome = None;
        let core = self.core.clone();
        let agreed = accepted.clone();
        self.create_task = Some(cx.spawn(async move |this, cx| {
            let switched = switch_on_for_account_steps(&core).await;
            let result = match &switched {
                Ok(_) => core.account_create(EIDOLA_BACKEND, accepted).await,
                Err(e) => Err(e.clone()),
            };
            this.update(cx, |this, cx| {
                this.note_switched(&switched);
                if result.is_ok() {
                    // The backend stays on: it is what the account is for.
                    this.steps_turned_on = false;
                }
                this.create_task = None;
                this.create_outcome = Some(result.map(|created| CreatedAccount {
                    id: created.id,
                    secret: created.secret,
                    terms: created.terms,
                    agreed,
                }));
                if matches!(this.create_outcome, Some(Ok(_))) {
                    this.identity_changed(cx);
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

    /// Link an existing account: set its credentials, then read its balance;
    /// a refused check rolls the credentials back, so a bad attempt leaves the
    /// profile as it was.
    ///
    /// **The check and its rollback are one operation, owned here**: the
    /// credentials are written before the balance is read, so a reader who
    /// leaves the screen while the read is out must not take the rollback
    /// with them (an unchecked pair would stay configured, and the first run
    /// would never open again). Refused while one is running.
    pub fn link(&mut self, id: String, secret: String, cx: &mut Context<Self>) -> bool {
        if self.identity_busy() {
            return false;
        }
        self.link_outcome = None;
        let core = self.core.clone();
        self.link_task = Some(cx.spawn(async move |this, cx| {
            let switched = switch_on_for_account_steps(&core).await;
            let result = async {
                switched.clone()?;
                core.set_account_credentials(EIDOLA_BACKEND, id, secret)
                    .await?;
                match core.account_balances(EIDOLA_BACKEND).await {
                    Ok(balances) => Ok(balances),
                    Err(e) => {
                        if let Err(reset) = core.reset_account(EIDOLA_BACKEND).await {
                            log::error!("could not roll back a refused link: {reset}");
                        }
                        Err(e)
                    }
                }
            }
            .await;
            this.update(cx, |this, cx| {
                this.note_switched(&switched);
                if result.is_ok() {
                    this.steps_turned_on = false;
                }
                this.link_task = None;
                match result {
                    Ok(balances) => {
                        this.link_outcome = Some(Ok(balances.available));
                        this.identity_changed(cx);
                        this.set_balances(balances, cx);
                    }
                    Err(e) => this.link_outcome = Some(Err(e)),
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
        true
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

    /// Record the configured account's acceptance of `presented`: the
    /// snapshot the reader agreed to on screen. The standing the server then
    /// reports waits in [`Self::accept_outcome`]. Refused while one is
    /// running.
    pub fn accept_terms(&mut self, presented: Vec<TermsDocument>, cx: &mut Context<Self>) -> bool {
        if self.accept_task.is_some() {
            return false;
        }
        self.accept_outcome = None;
        let core = self.core.clone();
        self.accept_task = Some(cx.spawn(async move |this, cx| {
            let result = core.accept_terms(EIDOLA_BACKEND, presented).await;
            this.update(cx, |this, cx| {
                this.accept_task = None;
                this.accept_outcome = Some(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
        true
    }

    pub fn accepting(&self) -> bool {
        self.accept_task.is_some()
    }

    pub fn accept_outcome(&self) -> Option<&Result<TermsAcceptance, AppError>> {
        self.accept_outcome.as_ref()
    }

    /// A new agreement page opens: the last one's outcome is not its own.
    pub fn forget_accept_outcome(&mut self) {
        if self.accept_task.is_none() {
            self.accept_outcome = None;
        }
    }

    /// A first run opens: settled outcomes of earlier visits are not news.
    /// Operations still running stay, and so does an account created but not
    /// saved here, whose secret exists nowhere else.
    pub fn forget_settled_outcomes(&mut self) {
        if !matches!(
            self.create_outcome,
            Some(Err(AppError::AccountNotSaved { .. }))
        ) {
            self.create_outcome = None;
        }
        self.link_outcome = None;
        self.accept_outcome = None;
    }

    /// Mint a checkout link for `price_id`, under the account configured
    /// when the request is signed ([`CheckoutMint::minted_for`]).
    pub fn request_checkout(
        &self,
        price_id: String,
    ) -> impl std::future::Future<Output = Result<CheckoutMint, AppError>> + 'static {
        let core = self.core.clone();
        async move { core.account_checkout(EIDOLA_BACKEND, price_id).await }
    }

    /// Mint a billing-portal session at the moment of use (it is short-lived).
    pub fn request_portal(
        &self,
    ) -> impl std::future::Future<Output = Result<PortalMint, AppError>> + 'static {
        let core = self.core.clone();
        async move { core.account_portal(EIDOLA_BACKEND).await }
    }

    /// Whether a link minted for `minted_for` belongs to the account this
    /// profile holds **now**: app-core's own copy of the account, read past
    /// this store's snapshot, which lags it by a bus tick.
    pub fn mint_is_current(&self, minted_for: &str) -> bool {
        self.core.account_fingerprint(EIDOLA_BACKEND).as_deref() == Some(minted_for)
    }

    /// A checkout link went to the browser.
    pub fn checkout_opened(&mut self) {
        self.checkout_out = true;
    }

    /// The app came back to the foreground: after a checkout, read the
    /// balance (and the subscription a purchase may have started) again.
    pub fn returned_to_foreground(&mut self, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.checkout_out) {
            self.refresh_balances(cx);
            self.refresh_subscription(cx);
        }
    }

    /// Forget this profile's account credentials. The wallet's credentials
    /// stay (they are spendable without an account); the balance and the
    /// subscription go with the account they described. A database write, so
    /// it runs as a task of the store's; its outcome lands when it commits.
    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.op_error = None;
        let core = self.core.clone();
        self.reset_task = Some(cx.spawn(async move |this, cx| {
            let result = core.reset_account(EIDOLA_BACKEND).await;
            this.update(cx, |this, cx| {
                this.reset_task = None;
                match result {
                    Ok(()) => {
                        this.config = this.core.config_state();
                        this.forget_account_scoped_state();
                    }
                    Err(e) => this.op_error = Some(e),
                }
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }
}

/// The wallet's credentials and where each stands (read-only).
pub struct WalletStore {
    core: Rc<AppCore>,
    lifecycle: Loadable<Vec<CredentialLifecycleInfo>>,
    task: Option<Task<()>>,
}

impl WalletStore {
    pub fn new(core: Rc<AppCore>) -> Self {
        Self {
            core,
            lifecycle: Loadable::NotLoaded,
            task: None,
        }
    }

    pub fn lifecycle(&self) -> &Loadable<Vec<CredentialLifecycleInfo>> {
        &self.lifecycle
    }

    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        self.lifecycle = std::mem::replace(&mut self.lifecycle, Loadable::NotLoaded).to_loading();
        let core = self.core.clone();
        self.task = Some(cx.spawn(async move |this, cx| {
            let result = core.wallet_lifecycle(EIDOLA_BACKEND).await;
            this.update(cx, |this, cx| {
                this.task = None;
                this.lifecycle =
                    std::mem::replace(&mut this.lifecycle, Loadable::NotLoaded).resolve(result);
                cx.notify();
            })
            .ok();
        }));
        cx.notify();
    }

    /// Re-read only if something is on screen or was asked for.
    pub fn on_changed(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.lifecycle, Loadable::NotLoaded) {
            self.refresh(cx);
        }
    }
}

/// Turn the Eidola backend on for the account steps, if it is off, and
/// answer whether this turned it on. A disabled backend is sent nothing
/// (`AppError::BackendDisabled`), and a reader setting up an account is
/// asking for the backend the account is for.
async fn switch_on_for_account_steps(core: &AppCore) -> Result<bool, AppError> {
    let on = core
        .list_backends()
        .await?
        .iter()
        .find(|b| b.id == EIDOLA_BACKEND)
        .is_some_and(|b| b.enabled);
    if on {
        return Ok(false);
    }
    core.set_backend_enabled(EIDOLA_BACKEND.into(), true)
        .await?;
    Ok(true)
}
