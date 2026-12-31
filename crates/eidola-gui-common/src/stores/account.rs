//! `AccountStore` — balances, prices, the required-terms snapshot, and
//! account lifecycle (create / link / reset / checkout).
//!
//! **A change at one gateway is answered at that gateway alone**
//! ([`AccountStore::on_account_changed`]): `Change::Account(backend)` names
//! it, and only a gateway a surface has read is read again.
//!
//! **What describes an account does not outlive it.** The balance, the
//! subscription, an acceptance of the terms and a refused reset go the moment
//! the gateway's credentials are not the ones they were read under, whoever
//! changed them ([`AccountStore::on_config_changed`]). Prices and the terms'
//! documents are public, and stay.
//!
//! Two method shapes, distinguished by who owns the task:
//!
//! - `refresh_balances` / `refresh_prices` / `refresh_terms` —
//!   **fire-and-notify** supersede
//!   slots. The store owns the task; callers observe the `Loadable`.
//! - `request_checkout` / `request_account_create` / `request_verify_account`
//!   — **awaitable**. They return a `oneshot::Receiver`; the *caller* awaits it
//!   inside the caller's own slot, so the answer dies with the caller. The
//!   durable write still happens core-side and the bus still emits.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use eidola_app_core::config;
use eidola_app_core::error::AppError;
use eidola_app_core::{
    AccountCreateResult, AccountTerms, AppCore, BalancesResult, CheckoutMint, PortalMint,
    PriceInfo, SubscriptionInfo, TermsAcceptance, TermsDocument, UpcomingTerms,
};
use gpui::{Context, Task};
use tokio::sync::oneshot;

use crate::bridge::bridge;
use crate::loadable::Loadable;

pub struct AccountStore {
    app_core: Option<Arc<AppCore>>,
    /// Each Eidola gateway's account cells and their slots, keyed by backend
    /// id. A read lands in the cell of the backend it was issued for, so a
    /// surface that has moved on to another gateway can never be handed the
    /// previous one's answer: the key is the guard.
    accounts: HashMap<String, Cells>,
    /// What each gateway's account has to accept, as app-core last learned it
    /// from anyone's read ([`AppCore::account_terms`]). Apart from `accounts`,
    /// whose keys are the gateways a surface has read: one is asked again on
    /// `Change::Account`, and knowing this is no reason to ask.
    account_terms: BTreeMap<String, AccountTerms>,
}

/// One gateway's account surface.
#[derive(Default)]
struct Cells {
    /// The account these cells describe ([`AppCore::account_fingerprint`]).
    account: Option<String>,
    balances: Loadable<BalancesResult>,
    prices: Loadable<Vec<PriceInfo>>,
    /// The account's subscription standing. Core-side this is a live read
    /// that persists nothing, so nothing on the bus ever invalidates it —
    /// it is refreshed when a surface that shows it opens, and by that
    /// surface's own retry.
    subscription: Loadable<SubscriptionInfo>,
    /// The document versions the server currently requires acceptance of —
    /// **the snapshot a consent surface renders and then hands back to
    /// `request_account_create`**, so what is agreed to is what was shown.
    /// Empty `Loaded` means the server runs no acceptance gate.
    terms: Loadable<Vec<TermsDocument>>,
    /// The owner's acceptance of the snapshot in `terms` for an existing
    /// account ([`AccountStore::request_accept_terms`]): in flight, or the
    /// standing the server reported after it.
    acceptance: Loadable<TermsAcceptance>,
    /// Supersede slots — replacing cancels the predecessor. `Loading` on a
    /// cell implies its slot is `Some`.
    balances_task: Option<Task<()>>,
    /// Whether the balance read in flight answers a surface, so its upcoming
    /// versions' documents are read too. Kept when a `Change::Account` read
    /// supersedes the surface's.
    documents_wanted: bool,
    prices_task: Option<Task<()>>,
    subscription_task: Option<Task<()>>,
    terms_task: Option<Task<()>>,
    acceptance_task: Option<Task<()>>,
    reset_task: Option<Task<()>>,
    /// The last account-lifecycle write error (today: reset), or `None`.
    /// Honest-states rule: a failed Settings button must say so. Cleared at the
    /// start of the next attempt and on success; rendered by `AccountView`.
    account_op_error: Option<AppError>,
}

/// An empty cell, for a gateway nothing has been read for.
static EMPTY: std::sync::LazyLock<EmptyCells> = std::sync::LazyLock::new(EmptyCells::default);

#[derive(Default)]
struct EmptyCells {
    balances: Loadable<BalancesResult>,
    prices: Loadable<Vec<PriceInfo>>,
    subscription: Loadable<SubscriptionInfo>,
    terms: Loadable<Vec<TermsDocument>>,
    acceptance: Loadable<TermsAcceptance>,
}

/// Whether the documents read so far include every upcoming version.
fn covers(terms: &Loadable<Vec<TermsDocument>>, upcoming: &[UpcomingTerms]) -> bool {
    let documents = terms.value().map(Vec::as_slice).unwrap_or_default();
    upcoming.iter().all(|u| {
        documents
            .iter()
            .any(|d| d.document == u.document && d.version >= u.version)
    })
}

/// Whether a balance read is followed by a read of the documents it names, so
/// they are shown together: always while the account is refused over them.
/// While it is not, which may go on for weeks, only when a surface asked for
/// the balance and once per version, so a background conversion never leads
/// to that request.
fn needs_documents(
    balances: &BalancesResult,
    terms: &Loadable<Vec<TermsDocument>>,
    for_surface: bool,
) -> bool {
    !balances.terms_outstanding.is_empty()
        || (for_surface && !covers(terms, &balances.terms_upcoming))
}

impl AccountStore {
    pub fn new(app_core: Option<Arc<AppCore>>) -> Self {
        Self {
            account_terms: app_core
                .as_ref()
                .map(|c| c.account_terms())
                .unwrap_or_default(),
            app_core,
            accounts: HashMap::new(),
        }
    }

    /// A stub store with fixture balances/prices/subscription for the seeded
    /// gateway (tests).
    pub fn stub(
        balances: Option<BalancesResult>,
        prices: Vec<PriceInfo>,
        subscription: Option<SubscriptionInfo>,
    ) -> Self {
        let cells = Cells {
            balances: match balances {
                Some(b) => Loadable::loaded(b),
                None => Loadable::NotLoaded,
            },
            prices: if prices.is_empty() {
                Loadable::NotLoaded
            } else {
                Loadable::loaded(prices)
            },
            subscription: match subscription {
                Some(s) => Loadable::loaded(s),
                None => Loadable::NotLoaded,
            },
            ..Cells::default()
        };
        Self {
            app_core: None,
            account_terms: BTreeMap::new(),
            accounts: HashMap::from([(eidola_app_core::EIDOLA_BACKEND_ID.to_string(), cells)]),
        }
    }

    fn cells(&mut self, backend: &str) -> &mut Cells {
        self.accounts
            .entry(backend.to_string())
            .or_insert_with(|| Cells {
                account: self
                    .app_core
                    .as_ref()
                    .and_then(|c| c.account_fingerprint(backend)),
                ..Cells::default()
            })
    }

    // -- Reads --------------------------------------------------------------

    pub fn balances(&self, backend: &str) -> &Loadable<BalancesResult> {
        self.accounts
            .get(backend)
            .map(|c| &c.balances)
            .unwrap_or(&EMPTY.balances)
    }

    pub fn prices(&self, backend: &str) -> &Loadable<Vec<PriceInfo>> {
        self.accounts
            .get(backend)
            .map(|c| &c.prices)
            .unwrap_or(&EMPTY.prices)
    }

    pub fn subscription(&self, backend: &str) -> &Loadable<SubscriptionInfo> {
        self.accounts
            .get(backend)
            .map(|c| &c.subscription)
            .unwrap_or(&EMPTY.subscription)
    }

    /// The document versions a consent surface must show before an account is
    /// created. See [`AccountStore::request_account_create`].
    pub fn terms(&self, backend: &str) -> &Loadable<Vec<TermsDocument>> {
        self.accounts
            .get(backend)
            .map(|c| &c.terms)
            .unwrap_or(&EMPTY.terms)
    }

    /// The owner's acceptance from an account surface. See
    /// [`AccountStore::request_accept_terms`].
    pub fn acceptance(&self, backend: &str) -> &Loadable<TermsAcceptance> {
        self.accounts
            .get(backend)
            .map(|c| &c.acceptance)
            .unwrap_or(&EMPTY.acceptance)
    }

    /// Whether an acceptance is on its way to `backend`.
    pub fn accepting(&self, backend: &str) -> bool {
        self.accounts
            .get(backend)
            .is_some_and(|c| c.acceptance_task.is_some())
    }

    /// A new agreement page opens: the last one's outcome is not its own. One
    /// still on its way stays.
    pub fn forget_acceptance(&mut self, backend: &str, cx: &mut Context<Self>) {
        let cells = self.cells(backend);
        if cells.acceptance_task.is_none() {
            cells.acceptance = Loadable::NotLoaded;
            cx.notify();
        }
    }

    /// True while either cell is doing an initial load — the panes' "Loading…"
    /// hint (replaces the old shared `busy` flag for account surfaces).
    pub fn is_loading(&self, backend: &str) -> bool {
        let balances = self.balances(backend);
        let prices = self.prices(backend);
        balances.is_loading() || prices.is_loading() || balances.is_stale() || prices.is_stale()
    }

    /// What `backend`'s account has to accept; `None` when nothing is known.
    pub fn account_terms(&self, backend: &str) -> Option<&AccountTerms> {
        self.account_terms.get(backend)
    }

    /// Answer `Change::Terms`: take app-core's copy again, asking no gateway.
    pub fn refresh_account_terms(&mut self, cx: &mut Context<Self>) {
        if let Some(core) = &self.app_core {
            self.account_terms = core.account_terms();
            cx.notify();
        }
    }

    /// Test-only: seat what `backend`'s account has to accept.
    #[doc(hidden)]
    pub fn set_account_terms_for_test(
        &mut self,
        backend: &str,
        terms: AccountTerms,
        cx: &mut Context<Self>,
    ) {
        self.account_terms.insert(backend.to_string(), terms);
        cx.notify();
    }

    // -- Refresh (fire-and-notify) -----------------------------------------

    /// Re-read `backend`'s balance for a surface showing it, and the
    /// documents of any terms it names to accept.
    pub fn refresh_balances(&mut self, backend: &str, cx: &mut Context<Self>) {
        self.cells(backend).documents_wanted = true;
        self.read_balances(backend, cx);
    }

    fn read_balances(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.balances = std::mem::take(&mut cells.balances).to_loading();
        cells.balances_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.account_balances(&backend).await }).await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                let for_surface = std::mem::take(&mut cells.documents_wanted);
                let review = result
                    .as_ref()
                    .is_ok_and(|b| needs_documents(b, &cells.terms, for_surface));
                cells.balances = std::mem::take(&mut cells.balances).resolve(result);
                cells.balances_task = None;
                if review && cells.terms_task.is_none() {
                    this.refresh_terms_snapshot(&key, cx);
                }
                cx.notify();
            });
        }));
        cx.notify();
    }

    pub fn refresh_prices(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.prices = std::mem::take(&mut cells.prices).to_loading();
        cells.prices_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.account_prices(&backend).await }).await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.prices = std::mem::take(&mut cells.prices).resolve(result);
                cells.prices_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Re-read the account's subscription standing. Only meaningful with an
    /// account configured; callers gate on that the way they gate balances.
    pub fn refresh_subscription(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.subscription = std::mem::take(&mut cells.subscription).to_loading();
        cells.subscription_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(
                core,
                |c| async move { c.account_subscription(&backend).await },
            )
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.subscription = std::mem::take(&mut cells.subscription).resolve(result);
                cells.subscription_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Re-read the document versions the server requires acceptance of.
    ///
    /// A consent surface calls this when it opens and renders the resulting
    /// snapshot; the *same* snapshot is what
    /// [`AccountStore::request_account_create`] then submits. Public data —
    /// no account needed, and nothing here is account-scoped.
    ///
    /// **A step of the reader's account setup**, like the creation and the
    /// link: each enters it first (`AppCore::enter_account_setup`, ticketed
    /// now), which turns a disabled gateway on for it.
    pub fn refresh_terms(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let ticket = core.account_setup_ticket();
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.terms = std::mem::take(&mut cells.terms).to_loading();
        cells.terms_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, move |c| async move {
                c.enter_account_setup(&backend, ticket).await?;
                c.current_terms(&backend).await
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.terms = std::mem::take(&mut cells.terms).resolve(result);
                cells.terms_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Re-read the required documents for an existing account whose balance
    /// read named some to accept: the snapshot the Account pane shows and
    /// then submits ([`AccountStore::request_accept_terms`]). Unlike
    /// [`AccountStore::refresh_terms`] it is not a step of account setup, so
    /// it enables nothing.
    fn refresh_terms_snapshot(&mut self, backend: &str, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.terms = std::mem::take(&mut cells.terms).to_loading();
        cells.terms_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(
                core,
                move |c| async move { c.current_terms(&backend).await },
            )
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.terms = std::mem::take(&mut cells.terms).resolve(result);
                cells.terms_task = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Record the owner's acceptance of `presented` — **the snapshot the
    /// surface rendered**, read from [`AccountStore::terms`] — for the account
    /// `backend` holds, then re-read the balance, which says whether anything
    /// is still owed, now or by a date. Acceptance is recorded exactly as
    /// at account creation (`AppCore::accept_terms`), and it lets this
    /// process convert credits again.
    pub fn request_accept_terms(
        &mut self,
        backend: &str,
        presented: Vec<TermsDocument>,
        cx: &mut Context<Self>,
    ) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        let cells = self.cells(&key);
        cells.acceptance = std::mem::take(&mut cells.acceptance).to_loading();
        cells.acceptance_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, move |c| async move {
                c.accept_terms(&backend, presented).await
            })
            .await;
            let _ = this.update(cx, |this, cx| {
                let cells = this.cells(&key);
                cells.acceptance = std::mem::take(&mut cells.acceptance).resolve(result);
                cells.acceptance_task = None;
                this.refresh_balances(&key, cx);
            });
        }));
        cx.notify();
    }

    /// Answer `Change::Account(backend)`: re-read **that** gateway's balance,
    /// and only if a surface has read it — an event at one gateway never
    /// becomes a request at another, and a gateway nothing has shown is read
    /// when a surface asks for it.
    pub fn on_account_changed(&mut self, backend: &str, cx: &mut Context<Self>) {
        if self.accounts.contains_key(backend) {
            self.read_balances(backend, cx);
        }
    }

    /// Whether a surface has read anything for `backend` (test seam).
    #[doc(hidden)]
    pub fn has_read_for_test(&self, backend: &str) -> bool {
        self.accounts.contains_key(backend)
    }

    /// Test-only: put the terms cell in an arbitrary state so a behavior test
    /// can render a consent surface without a backend.
    #[doc(hidden)]
    pub fn set_terms_for_test(
        &mut self,
        backend: &str,
        cell: Loadable<Vec<TermsDocument>>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).terms = cell;
        cx.notify();
    }

    /// Answer `Change::Config`, which every account write emits: where the
    /// credentials are not the ones a gateway's cells were read under, drop
    /// what described the account they named. Local; nothing is asked of a
    /// gateway.
    pub fn on_config_changed(&mut self, cx: &mut Context<Self>) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let moved: Vec<String> = self
            .accounts
            .iter()
            .filter(|(backend, cells)| core.account_fingerprint(backend) != cells.account)
            .map(|(backend, _)| backend.clone())
            .collect();
        for backend in moved {
            self.forget_account_scoped_state(&backend, cx);
        }
    }

    /// Drop everything this store holds that describes *a particular account*
    /// of `backend`. Cleared rather than marked stale: a surface that shows
    /// nothing while the next account is read is honest, and one that shows
    /// the last account's balance or subscription under the next one's name is
    /// not.
    fn forget_account_scoped_state(&mut self, backend: &str, cx: &mut Context<Self>) {
        let account = self
            .app_core
            .as_ref()
            .and_then(|c| c.account_fingerprint(backend));
        let cells = self.cells(backend);
        cells.account = account;
        cells.balances = Loadable::NotLoaded;
        cells.balances_task = None;
        cells.documents_wanted = false;
        cells.subscription = Loadable::NotLoaded;
        cells.subscription_task = None;
        cells.acceptance = Loadable::NotLoaded;
        cells.acceptance_task = None;
        cells.account_op_error = None;
        cx.notify();
    }

    /// `backend`'s configured account is now a *different* account: drop what
    /// the old one owned and read the new one's standing. `balances` is what
    /// the check that linked it read, when there was one.
    ///
    /// **Called on the commit, never on the attempt.** Creating and linking
    /// both refuse outright when credentials already exist, so an attempt may
    /// change nothing, and an Account pane already open has to keep what it
    /// shows.
    pub fn account_identity_changed(
        &mut self,
        backend: &str,
        balances: Option<BalancesResult>,
        cx: &mut Context<Self>,
    ) {
        self.forget_account_scoped_state(backend, cx);
        match balances {
            Some(balances) => self.cells(backend).balances = Loadable::loaded(balances),
            None => self.refresh_balances(backend, cx),
        }
        self.refresh_subscription(backend, cx);
    }

    /// The name of the credentials `backend` speaks for **right now**, read
    /// straight from app-core.
    ///
    /// Deliberately not `ConfigStore`: that snapshot is a *cache* refreshed
    /// from the bus, and every account write commits and then emits
    /// `Change::Config`, so between the commit and the next bus tick the
    /// cached id still names the account that has just been replaced.
    /// Anything deciding whether a credential-bearing round trip still belongs
    /// to the configured account has to read past that lag, or it is asking
    /// the stale copy about the staleness it exists to detect.
    ///
    /// `fallback` — the caller's cached `(id, secret)` — answers on a stub
    /// store, which has no config to read.
    ///
    /// **The pair, not the account id.** A profile can be reset and
    /// reconfigured with the same id under a different secret, and an id-only
    /// answer calls those two the same thing — so the name is
    /// [`eidola_app_core::config::fingerprint_of`], which is also the
    /// name the mint reports itself by, making the two comparable. Read from
    /// app-core's own copy of the account, which each account write
    /// refreshes as it commits.
    pub fn account_fingerprint(
        &self,
        backend: &str,
        fallback: Option<(&str, &str)>,
    ) -> Option<String> {
        match self.app_core.as_ref() {
            Some(core) => core.account_fingerprint(backend),
            None => fallback.map(|(id, secret)| config::fingerprint_of(id, secret)),
        }
    }

    /// Whether a link the mint says it signed for `minted_for` may still be
    /// opened — that is, whether `backend` still holds those credentials.
    pub fn mint_is_current(
        &self,
        backend: &str,
        minted_for: &str,
        fallback: Option<(&str, &str)>,
    ) -> bool {
        self.account_fingerprint(backend, fallback).as_deref() == Some(minted_for)
    }

    /// Test-only: put the subscription cell in an arbitrary state, so a
    /// behavior test or driver scene can render "checking" and "couldn't
    /// check" without a backend that stalls or fails on cue.
    #[doc(hidden)]
    pub fn set_subscription_for_test(
        &mut self,
        backend: &str,
        cell: Loadable<SubscriptionInfo>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).subscription = cell;
        cx.notify();
    }

    /// Test-only: seat `backend`'s balance, as a read would.
    #[doc(hidden)]
    pub fn set_balances_for_test(
        &mut self,
        backend: &str,
        balances: BalancesResult,
        cx: &mut Context<Self>,
    ) {
        let cells = self.cells(backend);
        cells.balances = Loadable::loaded(balances);
        cells.balances_task = None;
        cx.notify();
    }

    /// Test-only: seat `backend`'s prices.
    #[doc(hidden)]
    pub fn set_prices_for_test(
        &mut self,
        backend: &str,
        prices: Vec<PriceInfo>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).prices = Loadable::loaded(prices);
        cx.notify();
    }

    // -- Awaitable (caller owns the task) ----------------------------------

    /// Create a checkout session for `price_id` on `backend`; the caller
    /// awaits the returned receiver inside its own task. `None` on a stub.
    ///
    /// **The whole mint travels, never the URL alone.** The link and the
    /// identity it was signed under are one answer, and a caller that could
    /// hold the first without the second is a caller that can open a link it
    /// cannot vouch for — see [`CheckoutMint`].
    pub fn request_checkout(
        &self,
        backend: &str,
        price_id: String,
    ) -> Option<oneshot::Receiver<Result<CheckoutMint, AppError>>> {
        let core = self.app_core.clone()?;
        let backend = backend.to_string();
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let _ = tx.send(core.account_checkout(&backend, price_id).await);
        });
        Some(rx)
    }

    /// Create an anonymous account on `backend`, recording its acceptance of
    /// `accepted_terms` — **the snapshot the caller rendered**, read from
    /// [`AccountStore::terms`]. The caller (the consent flow) awaits the
    /// returned receiver inside its own task and refreshes config on success.
    /// `None` on a stub.
    ///
    /// The snapshot is a parameter rather than something app-core re-reads,
    /// so a document version advancing while the consent screen was open is
    /// refused by the server instead of silently recorded — see
    /// `AppCore::account_create`.
    pub fn request_account_create(
        &self,
        backend: &str,
        accepted_terms: Vec<TermsDocument>,
    ) -> Option<oneshot::Receiver<Result<AccountCreateResult, AppError>>> {
        let core = self.app_core.clone()?;
        let backend = backend.to_string();
        let ticket = core.account_setup_ticket();
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let result = match core.enter_account_setup(&backend, ticket).await {
                Ok(_) => core.account_create(&backend, accepted_terms).await,
                Err(e) => Err(e),
            };
            let _ = tx.send(result);
        });
        Some(rx)
    }

    /// The reader left account setup at `backend` (the onboarding window
    /// closed): a gateway setup turned on goes off again unless an account
    /// came of it (`AppCore::leave_account_setup`, ticketed now, so it wins
    /// over a setup step still on its way).
    pub fn leave_account_setup(&self, backend: &str) {
        let Some(core) = self.app_core.clone() else {
            return;
        };
        let backend = backend.to_string();
        let ticket = core.account_setup_ticket();
        crate::bridge::spawn(core.clone(), async move {
            if let Err(e) = core.leave_account_setup(&backend, ticket).await {
                eprintln!("eidola-gui: could not leave the account setup: {e}");
            }
        });
    }

    /// Verify an *existing* account entered by the user: its balance is read
    /// with the candidate credentials, and they are linked to `backend` only
    /// if that succeeds (`AppCore::link_verified_account`) — a refused pair
    /// is never written, so a setup left while the check is out sees no
    /// account. The caller (onboarding "existing account" slide) awaits the
    /// returned receiver in its own task slot. `None` on a stub.
    pub fn request_verify_account(
        &self,
        backend: &str,
        id: String,
        secret: String,
    ) -> Option<oneshot::Receiver<Result<BalancesResult, AppError>>> {
        let core = self.app_core.clone()?;
        let backend = backend.to_string();
        let ticket = core.account_setup_ticket();
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let result = async {
                core.enter_account_setup(&backend, ticket).await?;
                // Checked before anything is written: a refused pair never
                // reaches the profile (`AppCore::link_verified_account`).
                core.link_verified_account(&backend, id, secret).await
            }
            .await;
            let _ = tx.send(result);
        });
        Some(rx)
    }

    /// Mint a billing-portal session on `backend` for the click that is
    /// about to open it. The link is short-lived, so it is asked for at the
    /// moment of use rather than held from whenever the pane last read — the
    /// same shape as `request_checkout`, down to the mint carrying the
    /// identity it was signed under ([`PortalMint`]). The caller awaits
    /// inside its own slot. `None` on a stub.
    pub fn request_portal(
        &self,
        backend: &str,
    ) -> Option<oneshot::Receiver<Result<PortalMint, AppError>>> {
        let core = self.app_core.clone()?;
        let backend = backend.to_string();
        let (tx, rx) = oneshot::channel();
        crate::bridge::spawn(core.clone(), async move {
            let _ = tx.send(core.account_portal(&backend).await);
        });
        Some(rx)
    }

    // -- Account lifecycle writes ------------------------------------------

    /// `backend`'s last account-lifecycle error, if the most recent attempt
    /// failed. Cleared at the start of the next attempt and on success.
    pub fn account_op_error(&self, backend: &str) -> Option<&AppError> {
        self.accounts
            .get(backend)
            .and_then(|c| c.account_op_error.as_ref())
    }

    /// Test-only: set the account-op error directly so a behavior test can
    /// render the failure banner without a failing backend.
    #[doc(hidden)]
    pub fn set_account_op_error_for_test(
        &mut self,
        backend: &str,
        error: Option<AppError>,
        cx: &mut Context<Self>,
    ) {
        self.cells(backend).account_op_error = error;
        cx.notify();
    }

    /// Reset `backend`'s account (forget its local keys). The wallet's
    /// credentials stay: they are spendable without an account. A refusal is
    /// kept beside the control ([`AccountStore::account_op_error`]).
    pub fn reset_account(&mut self, backend: &str, cx: &mut Context<Self>) {
        let app_core = self.app_core.clone();
        let cells = self.cells(backend);
        cells.account_op_error = None;
        cx.notify();
        let Some(core) = app_core else {
            return;
        };
        let key = backend.to_string();
        let backend = key.clone();
        cells.reset_task = Some(cx.spawn(async move |this, cx| {
            let result = bridge(core, |c| async move { c.reset_account(&backend).await }).await;
            let _ = this.update(cx, |this, cx| {
                this.cells(&key).reset_task = None;
                match result {
                    Ok(()) => this.forget_account_scoped_state(&key, cx),
                    Err(e) => this.cells(&key).account_op_error = Some(e),
                }
                cx.notify();
            });
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A background conversion's balance read never leads to the documents of
    /// a version that is not required yet.
    #[test]
    fn only_a_surface_leads_to_reading_the_documents_of_an_upcoming_version() {
        let balances = |outstanding: &[&str], upcoming: &[i64]| BalancesResult {
            available: 0,
            pools: Vec::new(),
            terms_outstanding: outstanding.iter().map(|d| d.to_string()).collect(),
            terms_upcoming: upcoming
                .iter()
                .map(|version| UpcomingTerms {
                    document: "terms_of_service".into(),
                    version: *version,
                    required_at: 0,
                })
                .collect(),
        };
        let unread = Loadable::NotLoaded;
        assert!(needs_documents(&balances(&[], &[5]), &unread, true));
        assert!(!needs_documents(&balances(&[], &[5]), &unread, false));
        assert!(!needs_documents(&balances(&[], &[]), &unread, true));
        assert!(needs_documents(
            &balances(&["privacy_policy"], &[]),
            &unread,
            false
        ));
    }

    /// The documents are read again only for an upcoming version not among
    /// them, so weeks of balance reads do not each ask for the same ones.
    #[test]
    fn documents_already_read_cover_the_versions_they_name() {
        let document = |document: &str, version| TermsDocument {
            document: document.into(),
            version,
            url: "https://example.invalid/".into(),
            sha256: "c".repeat(64),
        };
        let upcoming = [UpcomingTerms {
            document: "terms_of_service".into(),
            version: 5,
            required_at: 0,
        }];
        let read = |docs| Loadable::loaded(docs);
        assert!(covers(&Loadable::NotLoaded, &[]));
        assert!(!covers(&Loadable::NotLoaded, &upcoming));
        assert!(!covers(
            &read(vec![
                document("terms_of_service", 4),
                document("privacy_policy", 5)
            ]),
            &upcoming
        ));
        assert!(covers(
            &read(vec![document("terms_of_service", 5)]),
            &upcoming
        ));
        assert!(covers(
            &read(vec![document("terms_of_service", 6)]),
            &upcoming
        ));
    }
}
