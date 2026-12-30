//! The account and the wallet: the desktop's Settings ▸ Account and Wallet
//! panes (`crates/eidola-gui/src/account.rs`, `wallet.rs`), on a phone.
//!
//! - **With no account, the screen offers the first run's account steps, not
//!   a creation of its own**: creating an account records acceptance of the
//!   terms, which may be submitted only for documents the reader was shown,
//!   and the consent step is the one screen that shows them.
//! - **The credentials are shown, the secret masked until asked for**, each
//!   with a Copy verb.
//! - **The balance and its pools**, read on every visit; the subscription's
//!   standing, with its billing door minted at the tap and opened only for
//!   the account it was minted for.
//! - **Terms to accept are said with the balance**, whose read names them: a
//!   refusal while the account is refused over them, a quiet note with the date
//!   while it is not yet, and one way to the page that records agreement.
//! - **Reset is two steps**, inline: an armed warning, then "Reset account"
//!   or "Keep account".
//! - **State that describes an account does not outlive it**: the reveal,
//!   the armed reset and a billing door in flight are dropped the moment the
//!   credentials on display change, from wherever they changed.
//! - **The wallet is read-only**: every credential with where it stands
//!   (active, in flight, spent, expired).

use eidola_app_core::error::AppError;
use eidola_app_core::wallet_expiry::{EXPIRY_NOTICE_WINDOW_MS, WalletExpiry};
use eidola_app_core::{CredentialLifecycleInfo, PortalMint, SubscriptionState};
use gpui::{
    App, Context, EventEmitter, InteractiveElement as _, IntoElement, ListAlignment, ListState,
    MouseButton, ParentElement as _, Render, Role, ScrollHandle, SharedString,
    StatefulInteractiveElement as _, Styled as _, Task, Window, div, list,
    prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme as _, Icon};
use gpui_kit_assets::IconName;

use super::account_flow::{EIDOLA_BACKEND, answer};
use super::i18n::{fmt, msg, shared};
use super::nav::{Dest, NavEvent};
use super::now_ms;
use super::onboarding::document_name;
use super::shell_copy;
use super::stores::Stores;
use super::widgets::{
    Pill, copy_row, copy_row_spoken, error_note, header, keep_keyboard, note, pill, section,
    spoken_status, standing_refusal, status_note, value_row,
};
use super::{GUTTER, TOUCH, scaled};
use crate::protocol::ShellError;
use eidola_gui_common::loadable::Loadable;
use eidola_gui_common::probe::Probe as _;

/// Credits grouped for reading, as the reader's language groups them ("1,250").
pub fn format_credits(cx: &App, credits: i64) -> String {
    fmt::number(cx, credits)
}

/// A pool's expiry, in words.
pub fn expiry_words(expires_ms: i64, cx: &App) -> SharedString {
    ahead_words(fmt::Future::until(expires_ms, now_ms()), cx)
}

/// How far ahead an expiry is, in words; `None` is one that has passed.
fn ahead_words(ahead: Option<fmt::Future>, cx: &App) -> SharedString {
    match ahead {
        None => msg::account_expired(cx),
        Some(fmt::Future::Today) => msg::account_expires_today(cx),
        Some(fmt::Future::Tomorrow) => msg::account_expires_tomorrow(cx),
        Some(fmt::Future::Days(n)) => msg::account_expires_days(cx, n),
        Some(fmt::Future::Weeks(n)) => msg::account_expires_weeks(cx, n),
        Some(fmt::Future::Months(n)) => msg::account_expires_months(cx, n),
        Some(fmt::Future::Years(n)) => msg::account_expires_years(cx, n),
    }
}

/// Why a billing door was not opened.
#[derive(Debug)]
enum DoorFailure {
    /// The account changed while the link was minted: it was not opened.
    StaleMint,
    Refused(AppError),
    /// The shell could not hand the link to the browser.
    Shell(ShellError),
}

pub struct AccountView {
    stores: Stores,
    scroll: ScrollHandle,
    /// The credentials this screen's state describes; when the profile's
    /// change, everything below is dropped.
    shown_for: Option<(String, String)>,
    reveal_secret: bool,
    reset_armed: bool,
    portal_task: Option<Task<()>>,
    portal_error: Option<DoorFailure>,
}

impl EventEmitter<NavEvent> for AccountView {}

impl AccountView {
    pub fn new(stores: Stores, cx: &mut Context<Self>) -> Self {
        cx.observe(&stores.account, |this, _, cx| {
            this.forget_if_identity_moved(cx);
            cx.notify();
        })
        .detach();
        cx.observe(&stores.shared.config, |this, _, cx| {
            this.forget_if_identity_moved(cx);
            cx.notify();
        })
        .detach();
        // Live reads: a purchase made elsewhere announces nothing here, so
        // they are asked on every visit.
        stores.refresh_standing(cx);
        let shown_for = stores.credentials(cx);
        Self {
            stores,
            scroll: ScrollHandle::new(),
            shown_for,
            reveal_secret: false,
            reset_armed: false,
            portal_task: None,
            portal_error: None,
        }
    }

    fn forget_if_identity_moved(&mut self, cx: &mut Context<Self>) {
        let now = self.stores.credentials(cx);
        if now != self.shown_for {
            self.shown_for = now;
            self.reveal_secret = false;
            self.reset_armed = false;
            self.portal_task = None;
            self.portal_error = None;
        }
    }

    fn open_portal(&mut self, cx: &mut Context<Self>) {
        if self.portal_task.is_some() {
            return;
        }
        self.portal_error = None;
        let mint = self.stores.account.read(cx).request_portal(EIDOLA_BACKEND);
        self.portal_task = Some(cx.spawn(async move |this, cx| {
            let result = answer(mint).await;
            this.update(cx, |this, cx| this.land_portal(result, cx))
                .ok();
        }));
        cx.notify();
    }

    fn land_portal(&mut self, result: Result<PortalMint, AppError>, cx: &mut Context<Self>) {
        self.portal_task = None;
        match result {
            Ok(mint)
                if self.stores.account.read(cx).mint_is_current(
                    EIDOLA_BACKEND,
                    &mint.minted_for,
                    None,
                ) =>
            {
                let open = self.stores.host.open_external(mint.url);
                let minted_for = mint.minted_for;
                self.portal_task = Some(cx.spawn(async move |this, cx| {
                    let opened = open.await;
                    this.update(cx, |this, cx| {
                        this.portal_task = None;
                        if let Err(e) = opened {
                            this.portal_error = Some(DoorFailure::Shell(e));
                        } else {
                            this.stores
                                .account_flow
                                .update(cx, |f, _| f.checkout_opened(minted_for));
                        }
                        cx.notify();
                    })
                    .ok();
                }));
            }
            Ok(_) => self.portal_error = Some(DoorFailure::StaleMint),
            Err(e) => self.portal_error = Some(DoorFailure::Refused(e)),
        }
        cx.notify();
    }

    fn render_signed_out(&self, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .pt(px(16.))
            .child(note(msg::account_none(cx), cx))
            .child(div().px(GUTTER).child(pill(
                "account/set-up",
                shared::account_set_up(cx),
                Pill::Primary,
                true,
                Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::To(Dest::SetUpAccount)))),
                cx,
            )))
    }

    fn render_balance(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let balances = self
            .stores
            .account
            .read(cx)
            .balances(EIDOLA_BACKEND)
            .clone();
        let mut col = div().flex().flex_col();
        match &balances {
            Loadable::NotLoaded | Loadable::Loading => {
                col = col.child(status_note(
                    "account/balance/loading",
                    shared::account_loading(cx),
                    cx,
                ));
            }
            Loadable::Failed { prior: None, error } => {
                col = col
                    .child(error_note(
                        "account/balance/error",
                        msg::account_balance_failed(
                            cx,
                            eidola_gui_common::error_copy::text(error, cx).to_string(),
                        ),
                        cx,
                    ))
                    .child(div().px(GUTTER).child(pill(
                        "account/balance/retry",
                        msg::account_retry(cx),
                        Pill::Secondary,
                        true,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.stores
                                .account
                                .update(cx, |a, cx| a.refresh_balances(EIDOLA_BACKEND, cx))
                        })),
                        cx,
                    )));
            }
            _ => {
                let Some(value) = balances.value() else {
                    return col;
                };
                let credits = format_credits(cx, value.available);
                col = col.child(value_row(
                    "account/balance",
                    msg::account_balance(cx),
                    shared::wallet_pane_credits(cx, value.available, credits),
                    false,
                    cx,
                ));
                for (idx, pool) in value.pools.iter().enumerate() {
                    let expiry = pool.expires_at.map(|ms| expiry_words(ms, cx));
                    let line = match expiry {
                        Some(when) => msg::account_pool_expiring(
                            cx,
                            pool.amount,
                            format_credits(cx, pool.amount),
                            when.to_string(),
                        ),
                        None => msg::account_pool(cx, pool.amount, format_credits(cx, pool.amount)),
                    };
                    col = col.child(
                        div()
                            .id(("account-pool", idx))
                            .probe(format!("account/pool/{idx}"), Role::Label, line.clone())
                            .px(GUTTER)
                            .py(px(2.))
                            .text_size(scaled(cx, 14.))
                            .text_color(cx.theme().muted_foreground)
                            .child(line),
                    );
                }
                if let Loadable::Failed { error, .. } = &balances {
                    col = col.child(error_note(
                        "account/balance/stale",
                        msg::account_balance_stale(
                            cx,
                            eidola_gui_common::error_copy::text(error, cx).to_string(),
                        ),
                        cx,
                    ));
                }
                col = col.child(div().px(GUTTER).pt(px(8.)).child(pill(
                    "account/balance/refresh",
                    shared::account_refresh(cx),
                    Pill::Secondary,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.stores
                            .account
                            .update(cx, |a, cx| a.refresh_balances(EIDOLA_BACKEND, cx))
                    })),
                    cx,
                )));
            }
        }
        col
    }

    /// What the last balance read says the account has to accept, now or by a
    /// date, and the way to the agreement page.
    fn render_terms(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let balances = self
            .stores
            .account
            .read(cx)
            .balances(EIDOLA_BACKEND)
            .value()?
            .clone();
        if balances.terms_outstanding.is_empty() && balances.terms_upcoming.is_empty() {
            return None;
        }
        let mut col = div().flex().flex_col().pt(px(12.));
        if !balances.terms_outstanding.is_empty() {
            col = col.child(standing_refusal(
                "account/terms",
                shared::account_terms_outstanding(cx),
                cx,
            ));
        }
        if !balances.terms_upcoming.is_empty() {
            let quiet = |name: String, text: SharedString, cx: &App| {
                div()
                    .id(SharedString::from(name.clone()))
                    .probe(name, Role::Label, text.clone())
                    .child(note(text, cx))
            };
            col = col.child(quiet(
                "account/terms/upcoming".into(),
                msg::account_terms_upcoming(cx),
                cx,
            ));
            for terms in &balances.terms_upcoming {
                let line = shared::account_terms_upcoming_document(
                    cx,
                    document_name(&terms.document, cx).to_string(),
                    terms.version,
                    fmt::date_utc(cx, terms.required_at),
                );
                let slug = terms.document.replace('_', "-");
                col = col.child(quiet(format!("account/terms/upcoming/{slug}"), line, cx));
            }
        }
        Some(col.child(div().px(GUTTER).pt(px(4.)).child(pill(
            "account/terms/review",
            msg::onboarding_cta_review_terms(cx),
            Pill::Secondary,
            true,
            Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::To(Dest::AcceptTerms)))),
            cx,
        ))))
    }

    fn render_subscription(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let subscription = self
            .stores
            .account
            .read(cx)
            .subscription(EIDOLA_BACKEND)
            .clone();
        let opening = self.portal_task.is_some();
        let mut col = div().flex().flex_col().gap_2();
        let door = |name: &'static str, label: SharedString, cx: &mut Context<Self>| {
            div().px(GUTTER).child(pill(
                name,
                if opening {
                    shared::account_opening(cx)
                } else {
                    label
                },
                Pill::Secondary,
                !opening,
                Box::new(cx.listener(|this, _, _, cx| this.open_portal(cx))),
                cx,
            ))
        };
        match subscription.value() {
            None if subscription.error().is_some() => {
                col = col.child(error_note(
                    "account/subscription/error",
                    msg::account_subscription_failed(cx),
                    cx,
                ));
            }
            None => {
                col = col.child(status_note(
                    "account/subscription/checking",
                    shared::account_subscription_checking(cx),
                    cx,
                ))
            }
            Some(info) => {
                match info.state {
                    SubscriptionState::Active => {
                        let standing = match info.status.as_deref() {
                            Some("active") => msg::account_subscription_active(cx),
                            Some("trialing") => msg::account_subscription_trialing(cx),
                            Some("past_due") => msg::account_subscription_past_due(cx),
                            Some(other) => msg::account_subscription_other(cx, other.to_string()),
                            None => shared::account_subscription_in_force(cx),
                        };
                        col = col.child(note(standing, cx)).child(door(
                            "account/manage",
                            shared::account_manage(cx),
                            cx,
                        ));
                    }
                    SubscriptionState::Inactive => {
                        col = col
                            .child(note(shared::account_subscription_inactive(cx), cx))
                            .child(door("account/billing", shared::account_billing(cx), cx));
                    }
                    SubscriptionState::NoCustomer => {
                        col = col.child(note(shared::account_subscription_none(cx), cx));
                    }
                }
                if subscription.error().is_some() {
                    col = col.child(note(shared::account_subscription_stale(cx), cx));
                }
            }
        }
        if opening {
            col = col.child(spoken_status(
                "account/opening",
                shared::account_opening(cx),
            ));
        }
        if let Some(failure) = &self.portal_error {
            let text = match failure {
                DoorFailure::StaleMint => shared::onboarding_checkout_stale_mint(cx),
                DoorFailure::Refused(e) => msg::account_door_failed(
                    cx,
                    eidola_gui_common::error_copy::text(e, cx).to_string(),
                ),
                DoorFailure::Shell(e) => {
                    msg::account_door_failed(cx, shell_copy::text(e, cx).to_string())
                }
            };
            col = col.child(error_note("account/billing/error", text, cx));
        }
        col.child(div().px(GUTTER).child(pill(
            "account/subscription/check",
            shared::account_subscription_check_again(cx),
            Pill::Secondary,
            true,
            Box::new(cx.listener(|this, _, _, cx| {
                this.stores
                    .account
                    .update(cx, |a, cx| a.refresh_subscription(EIDOLA_BACKEND, cx))
            })),
            cx,
        )))
    }

    fn render_reset(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut col = div().flex().flex_col().gap_2().pt(px(8.));
        if self.reset_armed {
            col = col
                .child(error_note(
                    "account/reset/warning",
                    msg::account_reset_warning(cx),
                    cx,
                ))
                .child(
                    div()
                        .px(GUTTER)
                        .flex()
                        .gap_2()
                        .child(pill(
                            "account/reset/confirm",
                            shared::account_reset_confirm(cx),
                            Pill::Danger,
                            true,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.reset_armed = false;
                                this.stores
                                    .account
                                    .update(cx, |a, cx| a.reset_account(EIDOLA_BACKEND, cx));
                            })),
                            cx,
                        ))
                        .child(pill(
                            "account/reset/keep",
                            shared::account_reset_keep(cx),
                            Pill::Secondary,
                            true,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.reset_armed = false;
                                cx.notify();
                            })),
                            cx,
                        )),
                );
        } else {
            col = col.child(div().px(GUTTER).child(pill(
                "account/reset",
                shared::account_reset(cx),
                Pill::Secondary,
                true,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.reset_armed = true;
                    cx.notify();
                })),
                cx,
            )));
        }
        col
    }
}

impl Render for AccountView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let credentials = self.stores.credentials(cx);
        let op_error = self
            .stores
            .account
            .read(cx)
            .account_op_error(EIDOLA_BACKEND)
            .map(|e| eidola_gui_common::error_copy::text(e, cx).to_string());
        let back = Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::Back)));
        let mut body =
            eidola_gui_common::reveal::follow_focus(div(), &self.scroll, px(0.), |_, _| {})
                .id("account-body")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .pb(px(32.));
        match credentials {
            None => body = body.child(self.render_signed_out(cx)),
            Some((id, secret)) => {
                let theme = cx.theme().clone();
                let reveal = self.reveal_secret;
                let spoken_secret: SharedString = if reveal {
                    secret.clone().into()
                } else {
                    msg::account_secret_hidden(cx)
                };
                let shown_secret: SharedString = if reveal {
                    secret.clone().into()
                } else {
                    "•".repeat(24).into()
                };
                let reveal_label = if reveal {
                    msg::account_hide_secret(cx)
                } else {
                    msg::account_show_secret(cx)
                };
                body = body
                    .child(section(msg::account_section_credentials(cx), cx))
                    .child(copy_row(
                        "account/id",
                        shared::account_id_label(cx),
                        id.clone().into(),
                        id,
                        cx,
                    ))
                    .child(
                        div()
                            .flex()
                            .items_end()
                            .child(div().flex_1().min_w_0().child(copy_row_spoken(
                                "account/secret",
                                shared::account_secret_label(cx),
                                shown_secret,
                                spoken_secret,
                                // The secret itself, masked or not: the mask
                                // is for the screen, not the clipboard.
                                secret,
                                cx,
                            )))
                            .child(
                                div()
                                    .id("account-secret-reveal")
                                    .probe("account/secret/reveal", Role::Button, reveal_label)
                                    .flex_none()
                                    .size(TOUCH)
                                    .mr(px(8.))
                                    .mb(px(8.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .rounded_full()
                                    .on_mouse_down(MouseButton::Left, keep_keyboard)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.reveal_secret = !this.reveal_secret;
                                        cx.notify();
                                    }))
                                    .child(
                                        Icon::new(if reveal {
                                            IconName::EyeOff
                                        } else {
                                            IconName::Eye
                                        })
                                        .size(px(20.))
                                        .text_color(theme.muted_foreground),
                                    ),
                            ),
                    )
                    .child(note(msg::account_secret_note(cx), cx))
                    .child(section(shared::account_balance_heading(cx), cx))
                    .child(self.render_balance(cx))
                    .children(self.render_terms(cx))
                    .child(div().px(GUTTER).pt(px(12.)).child(pill(
                        "account/purchase",
                        msg::account_add_credit(cx),
                        Pill::Primary,
                        true,
                        Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::To(Dest::Purchase)))),
                        cx,
                    )))
                    .child(section(shared::account_subscription_heading(cx), cx))
                    .child(self.render_subscription(cx))
                    .child(section(msg::account_section_reset(cx), cx))
                    .child(self.render_reset(cx));
            }
        }
        if let Some(error) = op_error {
            body = body.child(error_note(
                "account/op-error",
                msg::account_op_failed(cx, error),
                cx,
            ));
        }
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header(
                "account",
                shared::settings_account(cx),
                Some(back),
                None,
                cx,
            ))
            .child(body)
    }
}

pub struct WalletView {
    stores: Stores,
    list: ListState,
    count: usize,
    /// Rows above the credentials when `count` was set: the note, and the
    /// expiry summary when it has something to say.
    head: usize,
}

impl EventEmitter<NavEvent> for WalletView {}

impl WalletView {
    pub fn new(stores: Stores, cx: &mut Context<Self>) -> Self {
        cx.observe(&stores.wallet, |_, _, cx| cx.notify()).detach();
        stores
            .wallet
            .update(cx, |w, cx| w.refresh(EIDOLA_BACKEND, cx));
        Self {
            stores,
            list: ListState::new(0, ListAlignment::Top, px(600.)),
            count: 0,
            head: 1,
        }
    }

    /// The expiry summary, when there is a deadline ahead or value lost.
    fn shown_expiry(&self, cx: &App) -> Option<WalletExpiry> {
        self.stores
            .wallet
            .read(cx)
            .expiry(EIDOLA_BACKEND)
            .value()
            .filter(|e| !e.keys.is_empty())
            .cloned()
    }

    fn render_row(&mut self, ix: usize, cx: &mut Context<Self>) -> gpui::AnyElement {
        if ix == 0 {
            return note(shared::wallet_pane_note(cx), cx).into_any_element();
        }
        if self.head == 2 && ix == 1 {
            return match self.shown_expiry(cx) {
                Some(expiry) => expiry_summary(&expiry, now_ms(), cx).into_any_element(),
                None => div().into_any_element(),
            };
        }
        let Some(cred) = self
            .stores
            .wallet
            .read(cx)
            .lifecycle(EIDOLA_BACKEND)
            .value()
            .and_then(|rows| rows.get(ix - self.head))
            .cloned()
        else {
            return div().into_any_element();
        };
        wallet_row(ix - self.head, &cred, cx).into_any_element()
    }
}

/// What the wallet screen shows below its header.
#[derive(Debug, PartialEq, Eq)]
enum WalletBody {
    /// No credentials: the note, the expiry summary when it has something to
    /// say (a conversion awaiting its answer has value before any credential
    /// exists), and the empty-wallet line.
    Empty { expiry: bool },
    /// A list of `count` rows: `head` of them (the note, then the expiry
    /// summary when shown) above the credentials.
    List { head: usize, count: usize },
}

fn wallet_body(credentials: usize, expiry: bool) -> WalletBody {
    if credentials == 0 {
        return WalletBody::Empty { expiry };
    }
    let head = 1 + usize::from(expiry);
    WalletBody::List {
        head,
        count: credentials + head,
    }
}

/// When the wallet's value must be spent by, and what expired unspent: a
/// notice when a meaningful amount reaches its deadline within days, each
/// deadline still ahead, and the total already lost.
fn expiry_summary(expiry: &WalletExpiry, now: i64, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    let mut lines: Vec<SharedString> = Vec::new();
    let mut col = div().id("wallet-expiry").flex().flex_col().gap(px(4.));
    let mut summary = div()
        .px(GUTTER)
        .py(px(10.))
        .flex()
        .flex_col()
        .gap(px(8.))
        .border_b_1()
        .border_color(theme.border);
    if let Some(n) = expiry.notice(now) {
        let text = shared::wallet_expiry_notice(
            cx,
            n.credits,
            format_credits(cx, n.credits),
            EXPIRY_NOTICE_WINDOW_MS / 86_400_000,
            fmt::date_time_utc(cx, n.first_deadline),
        );
        summary = summary.child(
            div()
                .id("wallet-expiry-notice")
                .probe("wallet/expiry/notice", Role::Alert, text.clone())
                .px(px(12.))
                .py(px(10.))
                .rounded_lg()
                .border_1()
                .border_color(theme.warning)
                .text_size(scaled(cx, 14.))
                .text_color(theme.warning)
                .child(text),
        );
    }
    for key in expiry.upcoming(now) {
        let held = key.held();
        let line = shared::wallet_expiry_row(
            cx,
            held,
            format_credits(cx, held),
            fmt::date_time_utc(cx, key.spend_until),
            // Whole days, which change only at instants the store's tick
            // wakes for (`WalletExpiry::next_change`).
            ahead_words(fmt::Future::until(key.spend_until, now), cx).to_string(),
        );
        lines.push(line.clone());
        col = col.child(div().text_size(scaled(cx, 14.)).child(line));
        let mut details = Vec::new();
        if key.settling > 0 {
            details.push(shared::wallet_expiry_settling(
                cx,
                key.settling,
                format_credits(cx, key.settling),
            ));
        }
        if key.converting > 0 {
            details.push(shared::wallet_expiry_converting(
                cx,
                key.converting,
                format_credits(cx, key.converting),
            ));
        }
        for detail in details {
            lines.push(detail.clone());
            col = col.child(
                div()
                    .text_size(scaled(cx, 13.))
                    .text_color(theme.muted_foreground)
                    .child(detail),
            );
        }
    }
    let lapsed = expiry.lapsed_total(now);
    if let Some(last) = lapsed.last_deadline {
        let mut lost = vec![shared::wallet_expired_total(
            cx,
            lapsed.credits,
            format_credits(cx, lapsed.credits),
            fmt::date_time_utc(cx, last),
        )];
        if lapsed.converting > 0 {
            lost.push(shared::wallet_expired_converting(
                cx,
                lapsed.converting,
                format_credits(cx, lapsed.converting),
            ));
        }
        for line in lost {
            lines.push(line.clone());
            col = col.child(
                div()
                    .text_size(scaled(cx, 13.))
                    .text_color(theme.muted_foreground)
                    .child(line),
            );
        }
    }
    // Every line is read as one text; the notice above it is announced apart.
    summary.child(col.probe_value(
        "wallet/expiry",
        Role::Label,
        shared::wallet_expiry_heading(cx),
        lines.join("\n"),
    ))
}

fn wallet_row(ix: usize, cred: &CredentialLifecycleInfo, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    let settled = matches!(cred.state.as_str(), "spent" | "expired");
    let held = cred.spend_amount.unwrap_or(0);
    let (state_line, color) = match cred.state.as_str() {
        "active" => (
            shared::wallet_pane_active(cx, cred.generation),
            theme.muted_foreground,
        ),
        "spending" => (
            shared::wallet_pane_spending(cx, held, format_credits(cx, held)),
            theme.warning,
        ),
        "spent" => (
            shared::wallet_pane_spent(cx, held, format_credits(cx, held)),
            theme.muted_foreground,
        ),
        "expired" => (shared::wallet_pane_expired(cx), theme.muted_foreground),
        other => (
            msg::wallet_other(cx, other.to_string()),
            theme.muted_foreground,
        ),
    };
    let nonce: String = cred.nonce.chars().take(16).collect();
    let credits = shared::wallet_pane_credits(cx, cred.credits, format_credits(cx, cred.credits));
    div()
        .id(("wallet-row", ix))
        .probe(
            format!("wallet/row/{ix}"),
            Role::Label,
            fmt::enumeration(cx, &[&credits, &state_line]),
        )
        .px(GUTTER)
        .py(px(10.))
        .flex()
        .items_center()
        .gap_3()
        .border_b_1()
        .border_color(theme.border)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .font_family(super::theme::MONO_FAMILY)
                        .text_size(scaled(cx, 14.))
                        .when(settled, |d| d.text_color(theme.muted_foreground))
                        .child(format!("{nonce}…")),
                )
                .child(
                    div()
                        .text_size(scaled(cx, 13.))
                        .text_color(color)
                        .child(state_line),
                ),
        )
        .child(
            div()
                .flex_none()
                .text_size(scaled(cx, 15.))
                .when(settled, |d| d.text_color(theme.muted_foreground))
                .child(credits),
        )
}

impl Render for WalletView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let lifecycle = self
            .stores
            .wallet
            .read(cx)
            .lifecycle(EIDOLA_BACKEND)
            .clone();
        let back = Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::Back)));
        let refresh = div()
            .id("wallet-refresh")
            .probe("wallet/refresh", Role::Button, shared::account_refresh(cx))
            .min_h(TOUCH)
            .px(px(12.))
            .flex()
            .items_center()
            .text_size(scaled(cx, 15.))
            .text_color(cx.theme().link)
            .on_mouse_down(MouseButton::Left, keep_keyboard)
            .on_click(cx.listener(|this, _, _, cx| {
                this.stores
                    .wallet
                    .update(cx, |w, cx| w.refresh(EIDOLA_BACKEND, cx))
            }))
            .child(shared::account_refresh(cx))
            .into_any_element();
        let body = match &lifecycle {
            Loadable::NotLoaded | Loadable::Loading => div()
                .flex_1()
                .child(status_note(
                    "wallet/loading",
                    shared::account_loading(cx),
                    cx,
                ))
                .into_any_element(),
            Loadable::Failed { prior: None, error } => div()
                .flex_1()
                .child(error_note(
                    "wallet/error",
                    msg::wallet_failed(
                        cx,
                        eidola_gui_common::error_copy::text(error, cx).to_string(),
                    ),
                    cx,
                ))
                .into_any_element(),
            _ => {
                let rows = lifecycle.value().map(Vec::len).unwrap_or(0);
                let expiry = self.shown_expiry(cx);
                match wallet_body(rows, expiry.is_some()) {
                    WalletBody::Empty { expiry: shown } => div()
                        .flex_1()
                        .child(note(shared::wallet_pane_note(cx), cx))
                        .when_some(expiry.filter(|_| shown), |d, expiry| {
                            d.child(expiry_summary(&expiry, now_ms(), cx))
                        })
                        .child(note(shared::wallet_pane_empty(cx), cx))
                        .into_any_element(),
                    WalletBody::List { head, count } => {
                        if count != self.count || head != self.head {
                            self.head = head;
                            self.count = count;
                            self.list.reset(self.count);
                        }
                        list(
                            self.list.clone(),
                            cx.processor(|this, ix, _, cx| this.render_row(ix, cx)),
                        )
                        .flex_1()
                        .size_full()
                        .into_any_element()
                    }
                }
            }
        };
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header(
                "wallet",
                shared::settings_wallet(cx),
                Some(back),
                Some(refresh),
                cx,
            ))
            .child(div().flex_1().min_h_0().flex().flex_col().child(body))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expiry summary is shown whenever it has something to say, with
    /// credentials or without: an unanswered first conversion holds value
    /// before any credential exists.
    #[test]
    fn the_expiry_summary_shows_with_or_without_credentials() {
        assert_eq!(wallet_body(0, true), WalletBody::Empty { expiry: true });
        assert_eq!(wallet_body(0, false), WalletBody::Empty { expiry: false });
        assert_eq!(wallet_body(3, true), WalletBody::List { head: 2, count: 5 });
        assert_eq!(
            wallet_body(3, false),
            WalletBody::List { head: 1, count: 4 }
        );
    }
}
