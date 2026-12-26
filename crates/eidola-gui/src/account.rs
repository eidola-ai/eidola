//! Account settings pane — balance, pools, plans, and the reset door.
//!
//! Money stays boring and honest: the balance is one line, pools are
//! hairline rows with humanized expiries, and the plans list reuses the
//! onboarding presentation (`crate::plans`) so purchase looks the same
//! everywhere. Reset is destructive-ish (it forgets the local account keys),
//! so it sits behind a two-step inline confirm — no modal.
//!
//! **One gateway's account at a time.** With one Eidola gateway enabled the
//! pane is exactly that gateway's; with more, a quiet switcher at the top
//! chooses which (`crate::gateway_switch`). Every read and write names the
//! chosen gateway, and the store keys its cells by it, so a read for the
//! gateway just left lands in that gateway's cell and never on this page.
//! What the pane has set in motion for an account (a reveal, an armed reset,
//! a checkout or portal on its way) belongs to the gateway it was set in
//! motion on: a switch drops it, and a landing from before the switch is
//! refused by its generation (`gateway_switch::Selection`).

use eidola_app_core::error::AppError;
use eidola_app_core::{CheckoutMint, PortalMint, SubscriptionState};
use gpui::{
    App, AppContext, AsyncApp, ClipboardItem, Context, Entity, InteractiveElement, IntoElement,
    ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Subscription,
    WeakEntity, Window, div, prelude::FluentBuilder, text,
};
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, IconName, Sizable, StyledExt,
    button::{Button, ButtonVariants},
    h_flex,
    input::{Input, InputEvent, InputState},
    label::Label,
    v_flex,
};

use crate::copied::{Copied, copied_line};
use crate::error_copy;
use crate::i18n::fmt::{self, Future};
use crate::i18n::msg;
use crate::loadable::Loadable;
use crate::onboarding::{CheckoutFailure, checkout_error_copy};
use crate::plans::{self, format_credits};
use crate::probe::Probe as _;
use crate::stores::{AccountStore, BackendsStore, ConfigStore};

/// The probe names of the two credential fields, which also name their copy
/// buttons to [`Copied`].
const ACCOUNT_ID: &str = "settings/account/id";
const ACCOUNT_SECRET: &str = "settings/account/secret";

pub struct AccountView {
    config: Entity<ConfigStore>,
    account: Entity<AccountStore>,
    backends: Entity<BackendsStore>,
    /// Which gateway the page shows and which reads that starts
    /// (`gateway_switch::Selection`). Its generation moves whenever the page
    /// starts showing another gateway; a view-owned task captures it as it
    /// leaves and lands only if it still matches.
    selection: crate::gateway_switch::Selection,
    /// The pane's own handle: where the keyboard goes when the control it stood
    /// on goes away.
    root_focus: gpui::FocusHandle,
    chips: crate::gateway_switch::ChipFocus,
    /// Two-step reset: the first click arms this; the second actually
    /// resets. Any other interaction (cancel) disarms.
    confirm_reset: bool,
    /// Price id of an in-flight checkout-session request, if any.
    checkout_pending: Option<String>,
    checkout_error: Option<CheckoutFailure>,
    /// View-owned checkout task (the awaitable `request_checkout` is awaited
    /// here, in the view's own slot — it dies with the window).
    checkout_task: Option<gpui::Task<()>>,
    /// "Manage subscription" mints a fresh billing-portal session on the
    /// click, so it is a real request with its own in-flight marker, its own
    /// error, and its own view-owned slot — the checkout shape exactly.
    manage_pending: bool,
    manage_error: Option<CheckoutFailure>,
    manage_task: Option<gpui::Task<()>>,
    account_id_input: Entity<InputState>,
    account_secret_input: Entity<InputState>,
    account_id_seed: Option<SharedString>,
    account_secret_seed: Option<SharedString>,
    account_secret_revealed: bool,
    /// The copy button that just copied.
    copied: Copied,
    /// The door to a reset and the way out of its confirmation. Each unmounts
    /// as the other appears, so the keyboard is handed across.
    reset_focus: gpui::FocusHandle,
    keep_focus: gpui::FocusHandle,
    _subscriptions: Vec<Subscription>,
}

impl AccountView {
    pub fn new(stores: crate::stores::Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let config = stores.config.clone();
        let account = stores.account.clone();
        let backends = stores.backends.clone();
        let account_id_input = cx.new(|cx| InputState::new(window, cx));
        let account_secret_input = cx.new(|cx| InputState::new(window, cx).masked(true));
        let _subscriptions = vec![
            cx.observe(&config, |_, _, cx| cx.notify()),
            cx.observe(&account, |_, _, cx| cx.notify()),
            // The registry decides which gateways can be chosen; a chosen one
            // that is disabled or removed falls back to the first enabled.
            // It is then read — while the pane is the one Settings shows, since
            // a page nobody is looking at has no reason to ask a gateway
            // anything; activation reads it otherwise.
            cx.observe_in(&backends, window, |this, backends, window, cx| {
                this.chips
                    .release_gone(&backends, &this.root_focus, window, cx);
                let step = this.selection.registry_changed(backends.read(cx));
                this.take_step(step, cx);
                cx.notify();
            }),
            cx.subscribe_in(
                &account_id_input,
                window,
                |this, _, ev: &InputEvent, window, cx| {
                    if matches!(ev, InputEvent::Change) {
                        this.sync_account_credential_inputs(window, cx);
                    }
                },
            ),
            cx.subscribe_in(
                &account_secret_input,
                window,
                |this, _, ev: &InputEvent, window, cx| {
                    if matches!(ev, InputEvent::Change) {
                        this.sync_account_credential_inputs(window, cx);
                    }
                },
            ),
            // A control that went away under the keyboard (a confirmation
            // answered, a notice accepted, a retry that worked) leaves it on
            // the pane rather than nowhere.
            cx.on_focus_lost(window, |this, window, cx| {
                if this.selection.is_active() {
                    window.focus(&this.root_focus, cx);
                }
            }),
        ];

        // Nothing is fetched here. `SettingsView` builds every pane when the
        // *window* opens, so a constructor-time read is a read for a reader
        // who may never come, and the only one they ever get if they do —
        // see `pane_activated`.
        Self {
            config,
            account,
            backends,
            selection: crate::gateway_switch::Selection::new(),
            root_focus: cx.focus_handle(),
            chips: crate::gateway_switch::ChipFocus::default(),
            confirm_reset: false,
            checkout_pending: None,
            checkout_error: None,
            checkout_task: None,
            manage_pending: false,
            manage_error: None,
            manage_task: None,
            account_id_input,
            account_secret_input,
            account_id_seed: None,
            account_secret_seed: None,
            account_secret_revealed: false,
            copied: Copied::default(),
            reset_focus: cx.focus_handle(),
            keep_focus: cx.focus_handle(),
            _subscriptions,
        }
    }

    /// The reader has selected this pane — ask for everything it shows.
    ///
    /// This is where the pane's remote reads live, not the constructor:
    /// `SettingsView` eagerly builds all six panes at window creation, so
    /// construction happens once, for whoever opened Settings, whatever pane
    /// they then chose. Every one of these cells is a live server read that
    /// **no `Change` can invalidate** — the balance moves when a webhook
    /// credits the account and the subscription moves when the reader
    /// cancels in the browser portal, and neither of those is a local commit
    /// for the bus to announce. Selecting the pane is therefore the moment
    /// it is honest to ask.
    ///
    /// Each cell owns its own supersede slot, so re-selecting the pane
    /// quickly replaces an in-flight read rather than stacking on it, and a
    /// re-read over a value renders `Loaded { stale }` — never a blank.
    pub fn pane_activated(&mut self, cx: &mut Context<Self>) {
        let step = self.selection.activate(self.backends.read(cx));
        self.take_step(step, cx);
    }

    /// Settings has moved off this pane.
    pub fn pane_deactivated(&mut self) {
        self.selection.deactivate();
    }

    /// Carry out what a change of the selection asks: a move drops what was
    /// set in motion for the previous gateway's account, and a read asks for
    /// everything the page shows about the gateway named.
    fn take_step(&mut self, step: crate::gateway_switch::Step, cx: &mut Context<Self>) {
        if step.moved {
            self.forget_account_scoped_view_state();
        }
        if let Some(backend) = step.read {
            self.read_gateway(&backend, cx);
        }
    }

    /// Ask for everything the page shows about `backend`.
    fn read_gateway(&mut self, backend: &str, cx: &mut Context<Self>) {
        let backend = backend.to_string();
        let has_account = self.config.read(cx).account(&backend).has_account();
        self.account.update(cx, |s, cx| {
            s.refresh_prices(&backend, cx);
            if has_account {
                s.refresh_balances(&backend, cx);
                s.refresh_subscription(&backend, cx);
            }
        });
    }

    /// The gateway whose account the page shows: the chosen one while it is
    /// an enabled gateway, else the first enabled one, else the seeded one.
    pub fn backend(&self, cx: &App) -> String {
        self.selection.backend(self.backends.read(cx))
    }

    /// Choose the gateway whose account the page shows.
    pub fn select_gateway(&mut self, id: &str, cx: &mut Context<Self>) {
        let step = self.selection.choose(id, self.backends.read(cx));
        self.take_step(step, cx);
        cx.notify();
    }

    /// Show `id`'s account to a reader who followed a notice about it. A
    /// hidden pane reads nothing here: being shown reads the gateway chosen,
    /// and only that one. A pane already showing it reads the balance again,
    /// since the notice may be newer than the balance on screen.
    pub fn show_gateway(&mut self, id: &str, cx: &mut Context<Self>) {
        let mut step = self.selection.choose(id, self.backends.read(cx));
        if !self.selection.is_active() {
            step.read = None;
        } else if step.read.is_none() {
            let backend = self.backend(cx);
            self.account
                .update(cx, |s, cx| s.refresh_balances(&backend, cx));
        }
        self.take_step(step, cx);
        cx.notify();
    }

    /// Test seam: the pane's own handle, and the switcher choice for `id`.
    #[doc(hidden)]
    pub fn focus_for_test(&self, id: &str) -> (gpui::FocusHandle, Option<gpui::FocusHandle>) {
        (self.root_focus.clone(), self.chips.handle_for_test(id))
    }

    /// Test seam: the current selection generation.
    #[doc(hidden)]
    pub fn selection_generation_for_test(&self) -> u64 {
        self.selection.generation()
    }

    // --- Reset flow (public so behavior tests drive the same path) -------

    pub fn reset_armed(&self) -> bool {
        self.confirm_reset
    }

    pub fn request_reset(&mut self, cx: &mut Context<Self>) {
        self.confirm_reset = true;
        cx.notify();
    }

    pub fn cancel_reset(&mut self, cx: &mut Context<Self>) {
        self.confirm_reset = false;
        cx.notify();
    }

    pub fn confirm_reset(&mut self, cx: &mut Context<Self>) {
        if !self.confirm_reset {
            return;
        }
        self.confirm_reset = false;
        let backend = self.backend(cx);
        self.account
            .update(cx, |s, cx| s.reset_account(&backend, cx));
        cx.notify();
    }

    // --- Checkout (same flow as the onboarding plans page) ---------------

    pub fn checkout_pending(&self) -> Option<&str> {
        self.checkout_pending.as_deref()
    }

    pub fn checkout_error(&self) -> Option<&CheckoutFailure> {
        self.checkout_error.as_ref()
    }

    pub fn begin_checkout(&mut self, price_id: String, cx: &mut Context<Self>) {
        if self.checkout_pending.is_some() {
            return;
        }
        self.checkout_pending = Some(price_id.clone());
        self.checkout_error = None;
        cx.notify();

        let backend = self.backend(cx);
        let Some(rx) = self.account.read(cx).request_checkout(&backend, price_id) else {
            // Stub core: the in-flight marker above is the observable state.
            return;
        };
        let generation = self.selection.generation();
        // Own the await in the view's own slot — the checkout request dies
        // with this window (per the doctrine's `request_*` shape).
        self.checkout_task = Some(cx.spawn(
            async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "checkout task cancelled".into(),
                    })
                });
                let _ = this.update(cx, |this, cx| this.land_checkout(generation, res, cx));
            },
        ));
    }

    /// Land a checkout mint issued under `generation`. One issued for a
    /// gateway the page has since moved off lands nowhere: its link belongs to
    /// another account, and its pending marker was dropped with the switch.
    pub fn land_checkout(
        &mut self,
        generation: u64,
        res: Result<CheckoutMint, AppError>,
        cx: &mut Context<Self>,
    ) {
        if generation != self.selection.generation() {
            return;
        }
        self.finish_checkout(res, cx);
    }

    /// Land a checkout mint. Public so behavior tests drive the same path the
    /// request's own task does.
    pub fn finish_checkout(&mut self, res: Result<CheckoutMint, AppError>, cx: &mut Context<Self>) {
        self.checkout_pending = None;
        self.checkout_task = None;
        match res {
            Ok(mint) => {
                if self.mint_is_current(&mint.minted_for, cx) {
                    cx.open_url(&mint.url);
                } else {
                    self.checkout_error = Some(CheckoutFailure::StaleMint);
                }
            }
            Err(e) => self.checkout_error = Some(CheckoutFailure::Refused(e)),
        }
        cx.notify();
    }

    // --- Manage subscription (the billing portal) ------------------------

    pub fn manage_pending(&self) -> bool {
        self.manage_pending
    }

    pub fn manage_error(&self) -> Option<&CheckoutFailure> {
        self.manage_error.as_ref()
    }

    /// Open the billing portal. The portal link is a short-lived session, so
    /// this asks for a fresh one now rather than opening the one the pane
    /// fetched when it opened.
    pub fn begin_manage(&mut self, cx: &mut Context<Self>) {
        if self.manage_pending {
            return;
        }
        self.manage_pending = true;
        self.manage_error = None;
        cx.notify();

        let backend = self.backend(cx);
        let Some(rx) = self.account.read(cx).request_portal(&backend) else {
            // Stub core: the in-flight marker above is the observable state.
            return;
        };
        let generation = self.selection.generation();
        self.manage_task = Some(cx.spawn(
            async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
                let res = rx.await.unwrap_or_else(|_| {
                    Err(AppError::Internal {
                        message: "billing portal task cancelled".into(),
                    })
                });
                let _ = this.update(cx, |this, cx| {
                    if generation == this.selection.generation() {
                        this.finish_manage(res, cx)
                    }
                });
            },
        ));
    }

    /// Land a billing-portal mint. Public so behavior tests drive the same
    /// path the request's own task does.
    pub fn finish_manage(&mut self, res: Result<PortalMint, AppError>, cx: &mut Context<Self>) {
        self.manage_pending = false;
        self.manage_task = None;
        match res {
            Ok(mint) => {
                if self.mint_is_current(&mint.minted_for, cx) {
                    cx.open_url(&mint.url);
                } else {
                    self.manage_error = Some(CheckoutFailure::StaleMint);
                }
            }
            // The server refuses a portal for an account with no payment
            // relationship, which is not a state this door is offered in —
            // so anything landing here is the mint itself failing, and the
            // error says so.
            Err(e) => self.manage_error = Some(CheckoutFailure::Refused(e)),
        }
        cx.notify();
    }

    /// The configured credential pair as the *cache* has it. Only ever the
    /// stub's answer — see [`AccountStore::account_fingerprint`], which reads
    /// past it.
    fn cached_credentials(&self, cx: &App) -> Option<(String, String)> {
        let account = self.config.read(cx).account(&self.backend(cx));
        Some((account.account_id?, account.account_secret?))
    }

    /// Whether a link the mint signed for `minted_for` still belongs to the
    /// credentials configured now.
    ///
    /// Both doors mint against the credentials held at click time, and both
    /// take a round trip the reader can outrun — resetting, creating or
    /// linking an account in the meantime. Opening anyway would put the
    /// previous identity's billing portal, or a checkout that funds an
    /// account the reader no longer holds the secret for, in front of them
    /// under the current account's name.
    ///
    /// **The identity comes from the answering side, not from a look this
    /// view took before dispatching.** Only the process that signed the
    /// request knows which credentials it used, and every look this view can
    /// take of its own profile is what a swap-and-restore inside the round
    /// trip defeats: an account replaced and replaced back leaves a
    /// before-and-after comparison agreeing about a link minted for a third
    /// thing in between. It is compared against a fingerprint of the current
    /// config read **fresh here**, where the answer is still knowable.
    fn mint_is_current(&self, minted_for: &str, cx: &App) -> bool {
        let fallback = self.cached_credentials(cx);
        self.account.read(cx).mint_is_current(
            &self.backend(cx),
            minted_for,
            fallback.as_ref().map(|(i, s)| (i.as_str(), s.as_str())),
        )
    }

    fn account_credentials(&self, cx: &App) -> (Option<SharedString>, Option<SharedString>) {
        let account = self.config.read(cx).account(&self.backend(cx));
        (
            account.account_id.map(SharedString::from),
            account.account_secret.map(SharedString::from),
        )
    }

    fn sync_account_credential_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (account_id, account_secret) = self.account_credentials(cx);
        let id_changed = sync_readonly_input(
            &self.account_id_input,
            &mut self.account_id_seed,
            account_id,
            window,
            cx,
        );
        let secret_changed = sync_readonly_input(
            &self.account_secret_input,
            &mut self.account_secret_seed,
            account_secret,
            window,
            cx,
        );
        if id_changed || secret_changed {
            self.forget_account_scoped_view_state();
        }
        self.account_secret_input.update(cx, |s, cx| {
            s.set_masked(!self.account_secret_revealed, window, cx)
        });
    }

    /// Drop everything this pane holds that describes *a particular account*.
    ///
    /// Each field here is something the reader consented to, armed, or set in
    /// motion **for the account that was configured at the time**, and none of
    /// it means anything about the next one: a reveal is consent to show one
    /// secret; an armed reset names the account it was armed over; a pending
    /// checkout or portal is work started under credentials that are gone, and
    /// its task's answer is addressed to nobody, so it is dropped rather than
    /// awaited. Left standing, each reads as a fact about the new identity —
    /// the new account's billing button inheriting "Opening…" and refusing
    /// every click until a request it has nothing to do with lands.
    ///
    /// **Keyed on the credentials on display, not on an identity-change
    /// event.** `AccountStore::account_identity_changed` is raised by creating
    /// and linking, and *not* by reset — which is done from this very pane —
    /// so a hook there could never be total. Observing the state instead makes
    /// it total by construction: whatever moved the credentials, and wherever
    /// from, the pane notices they are not the ones its state describes. The
    /// money decision does **not** ride on this — see `mint_is_current`, which
    /// reads the authoritative config precisely because this cache lags it by
    /// a bus tick.
    fn forget_account_scoped_view_state(&mut self) {
        self.account_secret_revealed = false;
        self.confirm_reset = false;
        self.checkout_pending = None;
        self.checkout_task = None;
        self.checkout_error = None;
        self.manage_pending = false;
        self.manage_task = None;
        self.manage_error = None;
    }

    /// Whether the secret is currently shown in the clear. Public so probe and
    /// behavior tests drive and read the same path the reveal control does.
    pub fn account_secret_revealed(&self) -> bool {
        self.account_secret_revealed
    }

    pub fn toggle_account_secret_revealed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.account_secret_revealed = !self.account_secret_revealed;
        self.account_secret_input.update(cx, |s, cx| {
            s.set_masked(!self.account_secret_revealed, window, cx)
        });
        cx.notify();
    }
}

impl Render for AccountView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_account_credential_inputs(window, cx);
        let theme = cx.theme();
        let backend = self.backend(cx);
        let seeded = backend == eidola_app_core::EIDOLA_BACKEND_ID;
        let has_account = self.config.read(cx).account(&backend).has_account();
        let account = self.account.read(cx);
        let balances = account.balances(&backend).value().cloned();
        let prices = account
            .prices(&backend)
            .value()
            .cloned()
            .unwrap_or_default();
        let busy = account.is_loading(&backend);
        let subscription = account.subscription(&backend).value().cloned();
        let words = |e: &AppError| error_copy::text(e, cx);
        let subscription_error = account.subscription(&backend).error().map(words);
        let subscription_loading = account.subscription(&backend).is_loading();
        // The documents a terms notice shows and then submits, and the
        // acceptance in flight or refused.
        let terms_documents = account.terms(&backend).clone();
        let terms_error = account.terms(&backend).error().map(words);
        let accepting = account.acceptance(&backend).is_loading();
        let acceptance_error = account.acceptance(&backend).error().map(words);
        // Only an answered *and* affirmative read filters the plans. An
        // unanswered or failed one leaves every plan offered: the server is
        // the authority on whether a second subscription is allowed, and it
        // refuses honestly, whereas hiding plans on a guess would strand a
        // reader who has none.
        let subscribed = subscription
            .as_ref()
            .is_some_and(|s| s.state == SubscriptionState::Active);
        let core_error = account
            .balances(&backend)
            .error()
            .or_else(|| account.prices(&backend).error())
            .map(words);
        // The last account create/reset failure, if any — surfaced so the
        // Settings button never silently does nothing (honest-states rule).
        let account_op_error = account.account_op_error(&backend).map(words);

        let mut col = v_flex()
            .id("account-pane")
            .track_focus(&self.root_focus)
            .probe(
                "settings/account/pane",
                gpui::Role::Region,
                msg::account_heading(cx),
            )
            .px_6()
            .py_5()
            .gap_4()
            .w_full();
        // The switcher, only while there is a choice to make.
        if let Some(switcher) = crate::gateway_switch::switcher(
            "settings/account/gateway",
            self.backends.read(cx),
            &backend,
            crate::gateway_switch::Surface::Account,
            &self.chips,
            cx.listener(|this, id: &String, _, cx| this.select_gateway(id, cx)),
            cx,
        ) {
            col = col.child(switcher);
        }

        // --- Account ----------------------------------------------------
        col = col.child(section_header(msg::account_heading(cx), cx));
        if has_account {
            let (account_id, account_secret) = self.account_credentials(cx);
            let mut account_block = v_flex().gap_3();
            if let Some(account_id) = account_id {
                account_block = account_block.child(account_credential_input(
                    CredentialField {
                        id_prefix: ACCOUNT_ID,
                        label: msg::account_id_label(cx),
                        copy: msg::account_id_copy(cx),
                        copied: self
                            .copied
                            .latest(ACCOUNT_ID)
                            .map(|copy| (copy, msg::account_id_copied(cx))),
                        state: &self.account_id_input,
                        value: account_id,
                        reveal: None,
                    },
                    cx,
                ));
            }
            if let Some(account_secret) = account_secret {
                account_block = account_block.child(account_credential_input(
                    CredentialField {
                        id_prefix: ACCOUNT_SECRET,
                        label: msg::account_secret_label(cx),
                        copy: msg::account_secret_copy(cx),
                        copied: self
                            .copied
                            .latest(ACCOUNT_SECRET)
                            .map(|copy| (copy, msg::account_secret_copied(cx))),
                        state: &self.account_secret_input,
                        value: account_secret,
                        reveal: Some(self.account_secret_revealed),
                    },
                    cx,
                ));
            }

            if self.confirm_reset {
                account_block = account_block.child(
                    v_flex()
                        .pt_2()
                        .gap_2()
                        .child(
                            div()
                                .id("reset-warning")
                                .probe(
                                    "settings/account/reset-warning",
                                    gpui::Role::Alert,
                                    msg::account_reset_warning(cx),
                                )
                                .text_sm()
                                .text_color(theme.danger)
                                .child(msg::account_reset_warning(cx)),
                        )
                        .child(
                            h_flex()
                                .gap_2()
                                .child(
                                    // Probed wrapper for the a11y role/label —
                                    // shrink-wraps the button so its bounds are
                                    // an honest click target.
                                    div()
                                        .id("confirm-reset-wrap")
                                        .probe(
                                            "settings/account/reset-confirm",
                                            gpui::Role::Button,
                                            msg::account_reset_confirm(cx),
                                        )
                                        .on_click(
                                            cx.listener(|this, _, _, cx| this.confirm_reset(cx)),
                                        )
                                        .child(
                                            Button::new("confirm-reset")
                                                .role(RoleOverride::Presentational)
                                                .danger()
                                                .small()
                                                .label(msg::account_reset_confirm(cx))
                                                .tab_stop(false),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("cancel-reset-wrap")
                                        .track_focus(&tab_stop(&self.keep_focus))
                                        .probe(
                                            "settings/account/reset-cancel",
                                            gpui::Role::Button,
                                            msg::account_reset_keep(cx),
                                        )
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.cancel_reset(cx);
                                            window.focus(&this.reset_focus, cx);
                                        }))
                                        .child(
                                            Button::new("cancel-reset")
                                                .role(RoleOverride::Presentational)
                                                .ghost()
                                                .small()
                                                .label(msg::account_reset_keep(cx))
                                                .tab_stop(false),
                                        ),
                                ),
                        ),
                );
            } else {
                account_block = account_block.child(
                    h_flex().pt_1().text_xs().child(
                        div()
                            .id("request-reset")
                            .track_focus(&tab_stop(&self.reset_focus))
                            .probe(
                                "settings/account/reset",
                                gpui::Role::Button,
                                msg::account_reset(cx),
                            )
                            .cursor_pointer()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.danger))
                            .child(msg::account_reset(cx))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.request_reset(cx);
                                // Onto the answer that changes nothing.
                                window.focus(&this.keep_focus, cx);
                            })),
                    ),
                );
            }
            col = col.child(account_block);
        } else if !seeded {
            // Get Started — the one door that shows the documents an account
            // creation accepts — is about the seeded gateway. An added
            // gateway's account is created or linked where that consent is
            // also shown: the command line.
            col = col.child(
                div()
                    .id("account-gateway-none")
                    .probe(
                        "settings/account/gateway-none",
                        gpui::Role::Label,
                        crate::gateway_switch::no_account_text(
                            self.backends.read(cx),
                            &backend,
                            cx,
                        ),
                    )
                    .text_color(theme.muted_foreground)
                    .child(crate::gateway_switch::no_account_text(
                        self.backends.read(cx),
                        &backend,
                        cx,
                    )),
            );
        } else {
            col = col
                .child(note(
                    "settings/account/none",
                    msg::account_none(cx, crate::actions::primary_chord("N")),
                    cx,
                ))
                .child(
                    h_flex().child(
                        // This opens the Get Started flow rather than creating
                        // an account here. Creating one records acceptance of
                        // the current terms of service and privacy policy, and
                        // that acceptance may only ever be submitted for
                        // documents the user was actually shown — which is a
                        // consent screen, not a button. Get Started is where
                        // that screen lives; keeping it the only door means
                        // there is no second path that could skip it.
                        //
                        // Probed wrapper for the a11y role/label — shrink-wraps
                        // the button so its bounds are an honest click target.
                        div()
                            .id("create-account-wrap")
                            .probe(
                                "settings/account/create",
                                gpui::Role::Button,
                                msg::account_set_up(cx),
                            )
                            .on_click(|_, window, cx| {
                                window.dispatch_action(Box::new(crate::actions::GetStarted), cx);
                            })
                            .child(
                                Button::new("create-account")
                                    .role(RoleOverride::Presentational)
                                    .primary()
                                    .small()
                                    .label(msg::account_set_up(cx))
                                    .tab_stop(false),
                            ),
                    ),
                );
        }

        // Account-lifecycle failure — rendered right under the Account
        // controls so a failed button click is never silent.
        if let Some(err) = account_op_error {
            col = col.child(
                div()
                    .id("account-error")
                    .probe("settings/account/error", gpui::Role::Alert, err.clone())
                    .child(error_banner(err, cx)),
            );
        }

        // --- Balance ------------------------------------------------------
        if has_account {
            col = col.child(
                div()
                    .pt_2()
                    .child(section_header(msg::account_balance_heading(cx), cx)),
            );
            if let Some(b) = balances.as_ref() {
                col = col.child(
                    h_flex()
                        .id("account-balance")
                        // The figure and its unit are two node-less `div`s, so
                        // the balance reached assistive technology nowhere. It
                        // rides as the value under a stable name, which is also
                        // what keeps a refreshed figure from renaming the node.
                        .probe_value(
                            "settings/account/balance",
                            gpui::Role::Label,
                            msg::account_balance_heading(cx),
                            msg::account_balance_amount(
                                cx,
                                b.available,
                                format_credits(cx, b.available),
                            ),
                        )
                        .items_baseline()
                        .gap_2()
                        .child(
                            div()
                                .text_xl()
                                .child(SharedString::from(format_credits(cx, b.available))),
                        )
                        .child(
                            div()
                                .text_color(theme.muted_foreground)
                                .child(msg::account_balance_unit(cx, b.available)),
                        ),
                );
                let now = eidola_app_core::now_ms();
                for (idx, pool) in b.pools.iter().enumerate() {
                    let mut line = msg::account_pool(
                        cx,
                        pool.source.clone(),
                        pool.amount,
                        format_credits(cx, pool.amount),
                    );
                    if let Some(exp) = pool.expires_at {
                        line = msg::account_pool_expiring(
                            cx,
                            line.to_string(),
                            expiry_copy(exp, now, cx).to_string(),
                        );
                    }
                    let mut row = h_flex()
                        .id(("account-pool", idx))
                        // Source, amount and humanized expiry are one rendered
                        // line; it is the value, indexed so repeated pools are
                        // distinguishable by name (S8's repeated-label rule).
                        .probe_value(
                            format!("settings/account/pool/{idx}"),
                            gpui::Role::Label,
                            msg::account_pool_name(cx, fmt::number(cx, idx as i64 + 1)),
                            line.clone(),
                        )
                        .w_full()
                        .py_1p5()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(line);
                    if idx > 0 {
                        row = row.border_t_1().border_color(theme.border);
                    }
                    col = col.child(row);
                }
                if !b.terms_outstanding.is_empty() || !b.terms_upcoming.is_empty() {
                    col = col.child(terms_notice(
                        &backend,
                        b,
                        &terms_documents,
                        terms_error.clone(),
                        accepting,
                        acceptance_error.clone(),
                        cx,
                    ));
                }
            } else {
                col = col.child(note(
                    "settings/account/balance-empty",
                    if busy {
                        msg::account_loading(cx)
                    } else {
                        msg::account_not_loaded(cx)
                    },
                    cx,
                ));
            }
            col = col.child(
                h_flex().text_xs().child(
                    div()
                        .id("refresh-balances")
                        .probe(
                            "settings/account/refresh-balances",
                            gpui::Role::Button,
                            msg::account_refresh_name(cx),
                        )
                        .cursor_pointer()
                        .text_color(theme.muted_foreground)
                        .hover(|s| s.text_color(theme.foreground))
                        .child(msg::account_refresh(cx))
                        .on_click(cx.listener(|this, _, _, cx| {
                            let backend = this.backend(cx);
                            this.account
                                .update(cx, |s, cx| s.refresh_balances(&backend, cx));
                        })),
                ),
            );
        }

        // --- Subscription ---------------------------------------------------
        // Only with an account: without one there is nothing to have a
        // subscription, and the pane never asked.
        if has_account {
            // A failed read with nothing behind it is a blank the reader
            // can't get past — the panel says so and offers the way back.
            // A failed *re-read* over a known answer is not: that keeps its
            // value on screen (below) with a quiet note beside it, so the
            // section never blanks over a refresh error.
            let failed_cold = subscription_error.is_some() && subscription.is_none();
            // Any answered read draws the section — including `NoCustomer`.
            // What that state withholds is the **billing door**, not the
            // answer: an account money has never moved for has no payment
            // relationship to be let into, and a portal session minted for
            // it would be a door onto an empty room. It still needs the
            // answer and the way to ask again, because the reader who
            // completes their first checkout is in exactly this state with
            // the pane already open in front of them.
            let answered = subscription.is_some();

            if failed_cold {
                let err = subscription_error.clone().unwrap_or_default();
                let headline = msg::account_subscription_failed(cx);
                col = col.child(
                    div()
                        .pt_2()
                        .child(section_header(msg::account_subscription_heading(cx), cx)),
                );
                col = col.child(crate::participants::load_error_panel(
                    "settings/account/subscription-retry",
                    headline,
                    &err,
                    msg::account_subscription_retry(cx),
                    cx,
                    cx.listener(|this, _, _, cx| {
                        let backend = this.backend(cx);
                        this.account
                            .update(cx, |s, cx| s.refresh_subscription(&backend, cx));
                    }),
                ));
            } else if subscription_loading {
                col = col
                    .child(
                        div()
                            .pt_2()
                            .child(section_header(msg::account_subscription_heading(cx), cx)),
                    )
                    .child(
                        div()
                            .id("subscription-loading")
                            .probe_value(
                                "settings/account/subscription",
                                gpui::Role::Label,
                                msg::account_subscription_heading(cx),
                                msg::account_subscription_checking(cx),
                            )
                            .text_color(theme.muted_foreground)
                            .child(msg::account_subscription_checking(cx)),
                    );
            } else if answered {
                let info = subscription.as_ref().expect("answered implies a value");
                // Three standings, three sentences — and only two doors. The
                // lapsed one is not offered "manage your subscription",
                // because there isn't one; what it still has is a payment
                // relationship, which the server now asserts only for an
                // account money has actually moved for. `NoCustomer` gets
                // the sentence and the re-check but no door at all.
                let (summary, door) = match info.state {
                    SubscriptionState::Active => (
                        subscription_summary(
                            info.status.as_deref(),
                            info.current_period_end,
                            eidola_app_core::now_ms(),
                            cx,
                        ),
                        Some((
                            msg::account_manage(cx),
                            "settings/account/manage-subscription",
                            msg::account_manage_note(cx),
                        )),
                    ),
                    SubscriptionState::Inactive => (
                        msg::account_subscription_inactive(cx),
                        Some((
                            msg::account_billing(cx),
                            "settings/account/billing-portal",
                            msg::account_billing_note(cx),
                        )),
                    ),
                    SubscriptionState::NoCustomer => (msg::account_subscription_none(cx), None),
                };

                col = col
                    .child(
                        div()
                            .pt_2()
                            .child(section_header(msg::account_subscription_heading(cx), cx)),
                    )
                    .child(
                        div()
                            .id("subscription-summary")
                            .probe_value(
                                "settings/account/subscription",
                                gpui::Role::Label,
                                msg::account_subscription_heading(cx),
                                summary.clone(),
                            )
                            .child(summary),
                    );

                // The door is offered on the **standing**, and the standing is
                // all the read carries: minting a portal session is its own
                // request, made at the click. A door gated on a link fetched
                // when the pane opened would vanish for a paying customer
                // over a blip in a call they never needed.
                if let Some((portal_label, portal_probe, portal_note)) = door {
                    let portal_label = if self.manage_pending {
                        msg::account_opening(cx)
                    } else {
                        portal_label
                    };
                    col = col
                        .child(
                            h_flex().pt_1().child(
                                // Probed wrapper for the a11y role/label —
                                // shrink-wraps the button so its bounds are an
                                // honest click target.
                                div()
                                    .id("billing-portal-wrap")
                                    .probe(portal_probe, gpui::Role::Button, portal_label.clone())
                                    .aria_description(portal_note.clone())
                                    .on_click(cx.listener(|this, _, _, cx| this.begin_manage(cx)))
                                    .child({
                                        // Solid while a subscription stands —
                                        // managing it is the reason to be in
                                        // this section. Lapsed, the same
                                        // accent steps back to an outline: the
                                        // plans below are what that reader
                                        // most likely came for, and two solid
                                        // buttons on one pane are two shouts.
                                        let door = Button::new("billing-portal")
                                            .role(RoleOverride::Presentational)
                                            .primary();
                                        let door = if subscribed { door } else { door.outline() };
                                        door.small().label(portal_label).tab_stop(false)
                                    }),
                            ),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme.muted_foreground)
                                .child(portal_note),
                        );
                }

                if let Some(err) = self
                    .manage_error
                    .as_ref()
                    .map(|f| checkout_error_copy(f, cx))
                {
                    col = col.child(
                        div()
                            .id("manage-subscription-error")
                            .probe(
                                "settings/account/manage-error",
                                gpui::Role::Alert,
                                err.clone(),
                            )
                            .text_sm()
                            .text_color(theme.danger)
                            .child(err),
                    );
                }

                // A re-read that failed over a known answer keeps that answer
                // on screen — above, and in what the plans below offer — so
                // all it owes the reader is that it may be out of date.
                if subscription_error.is_some() {
                    col = col.child(
                        div()
                            .id("subscription-stale")
                            .probe(
                                "settings/account/subscription-stale",
                                gpui::Role::Alert,
                                msg::account_subscription_stale(cx),
                            )
                            .pt_1()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(msg::account_subscription_stale(cx)),
                    );
                }

                // **The way to ask again, always.** Nothing on the bus can
                // invalidate this cell, and the reader's own act of changing
                // it happens in a browser window this app never hears about:
                // they cancel in the portal, come back to a Settings window
                // that never closed, and the pane has no reason to have
                // asked since. Selecting the pane re-reads
                // (`pane_activated`), but a reader who never left it needs a
                // door, and one offered only after a failure is a door that
                // opens only when it is already too late.
                col = col.child(
                    h_flex().pt_1().text_xs().child(
                        div()
                            .id("subscription-recheck")
                            .probe(
                                "settings/account/subscription-retry",
                                gpui::Role::Button,
                                msg::account_subscription_check_again(cx),
                            )
                            .cursor_pointer()
                            .text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                            .child(msg::account_subscription_check_again(cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                let backend = this.backend(cx);
                                this.account
                                    .update(cx, |s, cx| s.refresh_subscription(&backend, cx));
                            })),
                    ),
                );
            }
        }

        // --- Plans ----------------------------------------------------------
        // A subscription in force means the server refuses a second one, so
        // the recurring plans come out and the one-time top-ups stay.
        let offered = plans::offered_plans(&prices, subscribed);
        if offered.is_empty() {
            col = col.child(note(
                "settings/account/plans-empty",
                if busy {
                    msg::account_plans_loading(cx)
                } else if subscribed {
                    msg::account_plans_none_topups(cx)
                } else {
                    msg::account_plans_none(cx)
                },
                cx,
            ));
        } else {
            let weak = cx.entity().downgrade();
            let on_select: plans::PlanSelectHandler =
                std::rc::Rc::new(move |price_id, _window, app| {
                    let _ = weak.update(app, |this, cx| this.begin_checkout(price_id, cx));
                });
            col = col.child(plans::plan_rows(
                &offered,
                self.checkout_pending.as_deref(),
                on_select,
                "settings/account",
                cx,
            ));
        }
        if let Some(err) = self
            .checkout_error
            .as_ref()
            .map(|f| checkout_error_copy(f, cx))
        {
            col = col.child(
                div()
                    .id("account-checkout-error")
                    .probe(
                        "settings/account/checkout-error",
                        gpui::Role::Alert,
                        err.clone(),
                    )
                    .text_sm()
                    .text_color(theme.danger)
                    .child(err),
            );
        }

        if let Some(err) = core_error {
            col = col.child(
                div()
                    .id("account-read-error")
                    .probe(
                        "settings/account/read-error",
                        gpui::Role::Alert,
                        err.clone(),
                    )
                    .child(error_banner(err, cx)),
            );
        }

        col
    }
}

/// A [`Future`] as the messages about a deadline select on it: the unit, and
/// how many of it.
fn future_token(until: Option<Future>) -> (&'static str, i64) {
    match until {
        Some(Future::Today) => ("today", 0),
        Some(Future::Tomorrow) => ("tomorrow", 0),
        Some(Future::Days(n)) => ("days", n),
        Some(Future::Weeks(n)) => ("weeks", n),
        Some(Future::Months(n)) => ("months", n),
        Some(Future::Years(n)) => ("years", n),
        None => ("past", 0),
    }
}

/// When a credit pool expires: "expires today", "expires in 5d", …
fn expiry_copy(expires_ms: i64, now_ms: i64, cx: &App) -> SharedString {
    let (when, amount) = future_token(Future::until(expires_ms, now_ms));
    msg::account_expiry(cx, when, amount)
}

/// The one-line reading of an in-force subscription: what its status means
/// and, when known, when the current period ends. `status` is the payment
/// processor's own word for it; anything outside the three in-force
/// statuses is reported plainly rather than dressed up, because being
/// wrong about someone's billing is worse than being terse.
fn subscription_summary(
    status: Option<&str>,
    period_end_ms: Option<i64>,
    now_ms: i64,
    cx: &App,
) -> SharedString {
    let standing = match status {
        Some(status) => msg::account_subscription_status(cx, status.to_string()),
        None => msg::account_subscription_in_force(cx),
    };
    let Some(end) = period_end_ms else {
        return standing;
    };
    let (when, amount) = future_token(Future::until(end, now_ms));
    let period = msg::account_subscription_period(cx, when, amount);
    msg::account_subscription_summary(cx, standing.to_string(), period.to_string())
}

/// The settings a tracked handle needs to be the tab stop its probe makes of an
/// element that has none (`gateway_switch::ChipFocus`).
fn tab_stop(handle: &gpui::FocusHandle) -> gpui::FocusHandle {
    handle
        .clone()
        .tab_stop(!crate::focus::tab_stops_suppressed())
        .tab_index(0)
}

/// A quiet line of the page that stands where something else would: nothing
/// here yet, or not read yet.
fn note(name: &'static str, words: SharedString, cx: &App) -> impl IntoElement {
    div()
        .id(name)
        .probe(name, gpui::Role::Label, words.clone())
        .text_color(cx.theme().muted_foreground)
        .child(words)
}

/// Push `value` into a read-only field, returning whether the credential it
/// holds is a **different** one than before (including gaining or losing one).
fn sync_readonly_input(
    state: &Entity<InputState>,
    seed: &mut Option<SharedString>,
    value: Option<SharedString>,
    window: &mut Window,
    cx: &mut Context<AccountView>,
) -> bool {
    if seed != &value {
        let text = value.clone().unwrap_or_default();
        state.update(cx, |s, cx| s.set_value(text.to_string(), window, cx));
        *seed = value;
        return true;
    }

    if let Some(value) = seed.as_ref()
        && state.read(cx).value().as_ref() != value.as_ref()
    {
        let text = value.clone();
        state.update(cx, |s, cx| s.set_value(text.to_string(), window, cx));
    }
    false
}

/// One credential on the page: a read-only field with a copy button and, for
/// the secret, a reveal.
struct CredentialField<'a> {
    /// The probe name of the field; its controls hang under it, and the element
    /// ids derive from it, since this paints once per credential.
    id_prefix: &'static str,
    label: SharedString,
    copy: SharedString,
    /// While this field's copy button has just copied: which copy it was, and
    /// what to say.
    copied: Option<(usize, SharedString)>,
    state: &'a Entity<InputState>,
    value: SharedString,
    /// Whether the value is shown in the clear, for a field that can hide it.
    reveal: Option<bool>,
}

fn account_credential_input(
    field: CredentialField<'_>,
    cx: &Context<AccountView>,
) -> impl IntoElement {
    let CredentialField {
        id_prefix,
        label,
        copy,
        copied,
        state,
        value,
        reveal,
    } = field;
    let theme = cx.theme();
    v_flex()
        .gap_1()
        .child(
            h_flex()
                .gap_2()
                .items_baseline()
                .child(
                    div()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child(label.clone()),
                )
                .children(copied.map(|(copy, words)| {
                    copied_line(copy, format!("{id_prefix}/copied"), words, cx)
                })),
        )
        .child(
            div()
                .id(SharedString::from(format!("{id_prefix}-input")))
                .probe_bounds(id_prefix, gpui::Role::TextInput, label.clone())
                .w_full()
                .child(
                    Input::new(state)
                        .aria_label(label)
                        .py(crate::theme::INPUT_PY)
                        .suffix(
                            h_flex()
                                .gap_0p5()
                                .when_some(reveal, |el, revealed| {
                                    let reveal_label = if revealed {
                                        msg::account_secret_hide(cx)
                                    } else {
                                        msg::account_secret_show(cx)
                                    };
                                    el.child(
                                        // Probed wrapper for the a11y role/label —
                                        // shrink-wraps the button so its bounds are
                                        // an honest click target. Both the name and
                                        // the element id derive from `id_prefix`:
                                        // this component paints once per credential.
                                        div()
                                            .id(SharedString::from(format!(
                                                "{id_prefix}-reveal-wrap"
                                            )))
                                            .probe(
                                                SharedString::from(format!("{id_prefix}/reveal")),
                                                gpui::Role::Button,
                                                reveal_label.clone(),
                                            )
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.toggle_account_secret_revealed(window, cx)
                                            }))
                                            .child(
                                                Button::new(SharedString::from(format!(
                                                    "{id_prefix}-reveal"
                                                )))
                                                .role(RoleOverride::Presentational)
                                                .ghost()
                                                .xsmall()
                                                .icon(if revealed {
                                                    IconName::EyeOff
                                                } else {
                                                    IconName::Eye
                                                })
                                                .tooltip(reveal_label)
                                                .tab_stop(false),
                                            ),
                                    )
                                })
                                .child(
                                    div()
                                        .id(SharedString::from(format!("{id_prefix}-copy-wrap")))
                                        .probe(
                                            SharedString::from(format!("{id_prefix}/copy")),
                                            gpui::Role::Button,
                                            copy.clone(),
                                        )
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                value.to_string(),
                                            ));
                                            this.copied.mark(id_prefix, cx, |v| &mut v.copied);
                                        }))
                                        .child(
                                            Button::new(SharedString::from(format!(
                                                "{id_prefix}-copy"
                                            )))
                                            .role(RoleOverride::Presentational)
                                            .ghost()
                                            .xsmall()
                                            .icon(IconName::Copy)
                                            .tooltip(copy)
                                            .tab_stop(false),
                                        ),
                                ),
                        ),
                ),
        )
}

fn section_header(label: SharedString, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .text_color(theme.muted_foreground)
        .text_sm()
        .font_medium()
        .child(text!(id = label.clone(), label))
}

/// A terms document's published title.
fn terms_document_name(document: &str, cx: &App) -> SharedString {
    match document {
        "terms_of_service" => msg::onboarding_link_terms_of_service(cx),
        "privacy_policy" => msg::onboarding_link_privacy_policy(cx),
        other => SharedString::from(other.replace('_', " ")),
    }
}

/// A terms document's name as an element id.
fn terms_document_slug(document: &str) -> String {
    document
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// The notice under the balance when `balances` names documents to accept:
/// a status while the account is refused over them, and a quiet note with the
/// date each is required from while it is not yet. Then the documents (read
/// for this notice, shown before anything is agreed), and the control that
/// records acceptance of exactly those.
fn terms_notice(
    backend: &str,
    balances: &eidola_app_core::BalancesResult,
    documents: &Loadable<Vec<eidola_app_core::TermsDocument>>,
    documents_error: Option<SharedString>,
    accepting: bool,
    acceptance_error: Option<SharedString>,
    cx: &Context<AccountView>,
) -> impl IntoElement {
    let theme = cx.theme();
    let mut col = v_flex().id("account-terms").pt_2().gap_2();
    if !balances.terms_outstanding.is_empty() {
        let notice = msg::account_terms_outstanding(cx);
        col = col.child(
            div()
                .id("account-terms-notice")
                // A standing notice: it is there for as long as the terms are
                // owed, so it is said without interrupting.
                .probe("settings/account/terms", gpui::Role::Status, notice.clone())
                .child(notice),
        );
    }
    if !balances.terms_upcoming.is_empty() {
        let notice = msg::account_terms_upcoming(cx);
        col = col.child(
            div()
                .id("account-terms-upcoming")
                .probe(
                    "settings/account/terms/upcoming",
                    gpui::Role::Label,
                    notice.clone(),
                )
                .text_color(theme.muted_foreground)
                .child(notice),
        );
        for terms in &balances.terms_upcoming {
            let line = msg::account_terms_upcoming_document(
                cx,
                terms_document_name(&terms.document, cx).to_string(),
                terms.version,
                crate::i18n::fmt::date_utc(cx, terms.required_at),
            );
            let slug = terms_document_slug(&terms.document);
            col = col.child(
                div()
                    .id(SharedString::from(format!("account-terms-upcoming-{slug}")))
                    .probe(
                        SharedString::from(format!("settings/account/terms/upcoming/{slug}")),
                        gpui::Role::Label,
                        line.clone(),
                    )
                    .child(line),
            );
        }
    }
    match documents.value() {
        Some(docs) => {
            for doc in docs {
                let name = terms_document_name(&doc.document, cx);
                let label = msg::onboarding_document_version(cx, name.to_string(), doc.version);
                let slug = terms_document_slug(&doc.document);
                let url = SharedString::from(doc.url.clone());
                col = col.child(
                    div()
                        .id(SharedString::from(format!("account-terms-link-{slug}")))
                        .probe(
                            SharedString::from(format!("settings/account/terms/link/{slug}")),
                            gpui::Role::Link,
                            label.clone(),
                        )
                        .cursor_pointer()
                        .text_color(theme.link)
                        .hover(|s| s.underline())
                        .child(msg::onboarding_link_external(cx, label.to_string()))
                        .on_click(move |_, _, cx| cx.open_url(url.as_ref())),
                );
            }
        }
        // Not being read either: the version was named by a background read,
        // and the Refresh above reads the documents.
        None if !documents.is_loading() => {}
        None => {
            let loading = msg::account_terms_loading(cx);
            col = col.child(
                div()
                    .id("account-terms-loading")
                    .probe(
                        "settings/account/terms/loading",
                        gpui::Role::Label,
                        loading.clone(),
                    )
                    .text_color(theme.muted_foreground)
                    .child(loading),
            );
        }
    }
    if let Some(err) = documents_error {
        col = col.child(
            div()
                .id("account-terms-read-error")
                .probe(
                    "settings/account/terms/read-error",
                    gpui::Role::Alert,
                    err.clone(),
                )
                .child(error_banner(err, cx)),
        );
    }
    // The sentence affirmed is the control's label and accessible name, and
    // the control exists only once the documents it agrees to are on screen.
    if let Some(presented) = documents.value().filter(|d| !d.is_empty()).cloned() {
        // While the acceptance is on its way the control says so instead.
        let consent = if accepting {
            msg::account_terms_accepting(cx)
        } else {
            msg::onboarding_consent_agree(cx)
        };
        let backend = backend.to_owned();
        col = col.child(
            h_flex().child(
                div()
                    .id("account-terms-accept-wrap")
                    .probe(
                        "settings/account/terms/accept",
                        gpui::Role::Button,
                        consent.clone(),
                    )
                    .probe_disabled(accepting)
                    .when(!accepting, |el| {
                        el.on_click(cx.listener(move |this, _, _, cx| {
                            let presented = presented.clone();
                            this.account.update(cx, |s, cx| {
                                s.request_accept_terms(&backend, presented, cx)
                            });
                        }))
                    })
                    .child(
                        Button::new("account-terms-accept")
                            .role(RoleOverride::Presentational)
                            .primary()
                            .small()
                            .label(consent)
                            .tab_stop(false),
                    ),
            ),
        );
    }
    if let Some(err) = acceptance_error {
        col = col.child(
            div()
                .id("account-terms-error")
                .probe(
                    "settings/account/terms/error",
                    gpui::Role::Alert,
                    err.clone(),
                )
                .child(error_banner(err, cx)),
        );
    }
    col
}

fn error_banner(message: SharedString, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    h_flex()
        .gap_2()
        .px_3()
        .py_2()
        .rounded_md()
        .bg(theme.danger.opacity(0.08))
        .text_color(theme.danger)
        .child(Label::new(message))
}
