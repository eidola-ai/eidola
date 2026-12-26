//! Wallet settings pane — the anonymous spend credentials, with their honest
//! lifecycle states.
//!
//! The listing comes from the local `credential_lifecycle` view (via
//! `Core::fetch_wallet` → `AppCore::wallet_lifecycle`), so every credential
//! the wallet has ever held is shown with the state the database actually
//! computes: **active** (spendable), **in flight** (a spend is unsettled —
//! recoverable), **spent** (settled into a successor), **expired** (issuer
//! key lapsed). No active/in-flight split into separate lists; one history,
//! newest first, hairline rules between rows.
//!
//! Above the listing, an **expiry summary** (`eidola_app_core::wallet_expiry`):
//! what each deadline still ahead holds, a notice when a meaningful amount
//! reaches its deadline within days, and what already expired unspent. It is
//! read from this device alone and classified against the clock at render.
//!
//! **One gateway's wallet at a time**, chosen as the Account pane chooses
//! (`crate::gateway_switch`): no switcher with one gateway enabled, a quiet
//! one with more. The store keys its cells by gateway, so a listing read for
//! the gateway just left lands in that gateway's cell, never on this page.

use eidola_app_core::CredentialLifecycleInfo;
use eidola_app_core::error::AppError;
use eidola_app_core::wallet_expiry::{self, EXPIRY_NOTICE_WINDOW_MS, TimeLeft, WalletExpiry};
use gpui::{
    App, Context, Entity, InteractiveElement, IntoElement, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Window, div, prelude::FluentBuilder as _,
    text,
};
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, Disableable, Sizable, StyledExt, WindowExt,
    button::{Button, ButtonVariants},
    h_flex,
    notification::{Notification, NotificationType},
    v_flex,
};

use crate::error_copy;
use crate::i18n::{fmt, msg};
use crate::plans::format_credits;
use crate::probe::{Probe as _, readable};
use crate::stores::{BackendsStore, WalletStore};

pub struct WalletView {
    wallet: Entity<WalletStore>,
    backends: Entity<BackendsStore>,
    /// Which gateway the page shows, and which read that starts
    /// (`gateway_switch::Selection`).
    selection: crate::gateway_switch::Selection,
    /// The pane's own handle: where the keyboard goes when the control it stood
    /// on goes away.
    root_focus: gpui::FocusHandle,
    chips: crate::gateway_switch::ChipFocus,
    _subscriptions: Vec<Subscription>,
}

impl WalletView {
    pub fn new(stores: crate::stores::Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let wallet = stores.wallet.clone();
        let backends = stores.backends.clone();
        let _subscriptions = vec![
            cx.observe(&wallet, |_, _, cx| cx.notify()),
            // A chosen gateway that is disabled or removed falls back to the
            // first enabled one, which is then read while the pane is shown.
            cx.observe_in(&backends, window, |this, backends, window, cx| {
                this.chips
                    .release_gone(&backends, &this.root_focus, window, cx);
                let step = this.selection.registry_changed(backends.read(cx));
                this.take_step(step, cx);
                cx.notify();
            }),
            // Recovering the last credential in flight takes its own button
            // away; the keyboard stays on the pane.
            cx.on_focus_lost(window, |this, window, cx| {
                if this.selection.is_active() {
                    window.focus(&this.root_focus, cx);
                }
            }),
        ];
        // Nothing is read here: Settings builds every pane when its window
        // opens, and the gateway the page shows is known only once it is
        // shown (`pane_activated`).
        Self {
            wallet,
            backends,
            selection: crate::gateway_switch::Selection::new(),
            root_focus: cx.focus_handle(),
            chips: crate::gateway_switch::ChipFocus::default(),
            _subscriptions,
        }
    }

    /// Test seam: the pane's own handle, and the switcher choice for `id`.
    #[doc(hidden)]
    pub fn focus_for_test(&self, id: &str) -> (gpui::FocusHandle, Option<gpui::FocusHandle>) {
        (self.root_focus.clone(), self.chips.handle_for_test(id))
    }

    /// Settings shows this pane: read the wallet of the gateway it shows.
    pub fn pane_activated(&mut self, cx: &mut Context<Self>) {
        let step = self.selection.activate(self.backends.read(cx));
        self.take_step(step, cx);
        cx.notify();
    }

    /// Settings has moved off this pane.
    pub fn pane_deactivated(&mut self) {
        self.selection.deactivate();
    }

    /// The gateway whose wallet the page shows.
    pub fn backend(&self, cx: &gpui::App) -> String {
        self.selection.backend(self.backends.read(cx))
    }

    /// Choose the gateway whose wallet the page shows.
    pub fn select_gateway(&mut self, id: &str, cx: &mut Context<Self>) {
        let step = self.selection.choose(id, self.backends.read(cx));
        self.take_step(step, cx);
        cx.notify();
    }

    fn take_step(&mut self, step: crate::gateway_switch::Step, cx: &mut Context<Self>) {
        if let Some(backend) = step.read {
            self.wallet.update(cx, |s, cx| s.refresh(&backend, cx));
        }
    }

    fn recover_all(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let weak_window = window.window_handle();
        let backend = self.backend(cx);
        self.wallet.update(cx, |s, cx| {
            s.recover(&backend, cx, move |_, recovered, cx| {
                let notice = recovery_notice(&recovered, cx);
                let _ = weak_window.update(cx, |_, window, cx| {
                    window.push_notification(notice, cx);
                });
            });
        });
    }

    fn render_row(
        &self,
        idx: usize,
        count: usize,
        cred: &CredentialLifecycleInfo,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let settled = matches!(cred.state.as_str(), "spent" | "expired");
        let nonce_short: String = cred.nonce.chars().take(16).collect();

        let amount = cred.spend_amount.unwrap_or(0);
        let (state_line, state_color) = match cred.state.as_str() {
            "active" => (
                msg::wallet_pane_active(cx, fmt::number(cx, cred.generation)),
                theme.muted_foreground,
            ),
            "spending" => (
                msg::wallet_pane_spending(cx, amount, format_credits(cx, amount)),
                theme.warning,
            ),
            "spent" => (
                msg::wallet_pane_spent(cx, amount, format_credits(cx, amount)),
                theme.muted_foreground,
            ),
            "expired" => (msg::wallet_pane_expired(cx), theme.muted_foreground),
            other => (
                SharedString::from(other.to_string()),
                theme.muted_foreground,
            ),
        };
        let nonce_label = SharedString::from(format!("{nonce_short}…"));
        let credits = msg::wallet_pane_credits(cx, cred.credits, format_credits(cx, cred.credits));

        let mut nonce_el = div()
            .text_sm()
            .font_family("Menlo")
            .child(nonce_label.clone());
        let mut credits_el = div().child(credits.clone());
        if settled {
            nonce_el = nonce_el.text_color(theme.muted_foreground);
            credits_el = credits_el.text_color(theme.muted_foreground);
        }

        let mut row = h_flex()
            .id(("credential", idx))
            // What it is worth and what became of it are the row's value: a
            // credential's name is only the start of its identifier.
            .probe_value(
                format!("settings/wallet/credential/{idx}"),
                gpui::Role::ListItem,
                msg::wallet_pane_credential(cx, nonce_label.to_string()),
                msg::wallet_pane_row_value(cx, credits.to_string(), state_line.to_string()),
            )
            .aria_position_in_set(idx)
            .aria_size_of_set(count)
            .w_full()
            .py_2()
            .gap_3()
            .items_center()
            .child(
                v_flex()
                    .flex_1()
                    .gap_0p5()
                    .child(nonce_el)
                    .child(div().text_xs().text_color(state_color).child(state_line)),
            )
            .child(credits_el);
        if idx > 0 {
            row = row.border_t_1().border_color(theme.border);
        }
        row
    }
}

/// What a recovery came to. The notification's own card has no words to a
/// screen reader, so the sentence in it is a node: a result is a status, and a failure an alert.
#[doc(hidden)]
pub fn recovery_notice(recovered: &Result<Vec<String>, AppError>, cx: &App) -> Notification {
    let (kind, role, words) = match recovered {
        Ok(recovered) => (
            NotificationType::Info,
            gpui::Role::Status,
            msg::wallet_pane_recovered(cx, recovered.len() as i64),
        ),
        Err(e) => (
            NotificationType::Error,
            gpui::Role::Alert,
            msg::wallet_pane_recover_failed(cx, error_copy::text(e, cx).to_string()),
        ),
    };
    Notification::new().with_type(kind).content(move |_, _, _| {
        div()
            .id("wallet-recovery")
            .probe("settings/wallet/recovery", role, words.clone())
            .text_sm()
            .child(words.clone())
            .into_any_element()
    })
}

/// How long until `deadline`, in words ([`wallet_expiry::time_left`]).
fn time_left(cx: &App, deadline: i64, now: i64) -> SharedString {
    match wallet_expiry::time_left(deadline, now) {
        TimeLeft::Days(n) => msg::wallet_expiry_in_days(cx, n),
        TimeLeft::Hours(n) => msg::wallet_expiry_in_hours(cx, n),
        TimeLeft::Minutes(n) => msg::wallet_expiry_in_minutes(cx, n),
    }
}

/// The expiry summary for `expiry` at `now`: a notice when a meaningful amount
/// reaches its deadline soon, each deadline still ahead with what it holds,
/// and what already expired unspent.
fn render_expiry(expiry: &WalletExpiry, now: i64, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    let mut col = v_flex()
        .w_full()
        .gap_1p5()
        .child(
            div()
                .text_sm()
                .font_medium()
                .text_color(theme.muted_foreground)
                .child(readable(msg::wallet_expiry_heading(cx))),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(readable(msg::wallet_expiry_explainer(cx))),
        );

    if let Some(notice) = expiry.notice(now) {
        let text = msg::wallet_expiry_notice(
            cx,
            notice.credits,
            format_credits(cx, notice.credits),
            EXPIRY_NOTICE_WINDOW_MS / 86_400_000,
            fmt::date_time_utc(cx, notice.first_deadline),
        );
        col = col.child(
            div()
                .id("wallet-expiry-notice")
                .probe(
                    "settings/wallet/expiry/notice",
                    gpui::Role::Alert,
                    text.clone(),
                )
                .w_full()
                .px_3()
                .py_2()
                .rounded_md()
                .border_1()
                .border_color(theme.warning)
                .text_sm()
                .text_color(theme.warning)
                .child(text),
        );
    }

    let mut any_ahead = false;
    for (idx, key) in expiry.upcoming(now).enumerate() {
        any_ahead = true;
        let held = key.held();
        let line = msg::wallet_expiry_row(
            cx,
            held,
            format_credits(cx, held),
            fmt::date_time_utc(cx, key.spend_until),
            time_left(cx, key.spend_until, now).to_string(),
        );
        let mut details = Vec::new();
        if key.settling > 0 {
            details.push(msg::wallet_expiry_settling(
                cx,
                key.settling,
                format_credits(cx, key.settling),
            ));
        }
        if key.converting > 0 {
            details.push(msg::wallet_expiry_converting(
                cx,
                key.converting,
                format_credits(cx, key.converting),
            ));
        }
        let spoken = std::iter::once(line.clone())
            .chain(details.iter().cloned())
            .collect::<Vec<_>>()
            .join("\n");
        let mut row = v_flex()
            .id(("wallet-expiry-row", idx))
            // The deadline's line and its qualifications are read as one.
            .probe(
                format!("settings/wallet/expiry/{idx}"),
                gpui::Role::Label,
                spoken,
            )
            .w_full()
            .child(div().text_sm().child(line));
        for detail in details {
            row = row.child(
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(detail),
            );
        }
        col = col.child(row);
    }
    if !any_ahead {
        col = col.child(
            div()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(readable(msg::wallet_expiry_nothing_held(cx))),
        );
    }

    let lapsed = expiry.lapsed_total(now);
    let mut lost = vec![match lapsed.last_deadline {
        Some(last) => msg::wallet_expired_total(
            cx,
            lapsed.credits,
            format_credits(cx, lapsed.credits),
            fmt::date_time_utc(cx, last),
        ),
        None => msg::wallet_expired_none(cx),
    }];
    if lapsed.converting > 0 {
        lost.push(msg::wallet_expired_converting(
            cx,
            lapsed.converting,
            format_credits(cx, lapsed.converting),
        ));
    }
    let spoken = lost
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    let mut lost_el = v_flex()
        .id("wallet-expired")
        .probe("settings/wallet/expired", gpui::Role::Label, spoken)
        .w_full()
        .text_xs()
        .text_color(theme.muted_foreground);
    for line in lost {
        lost_el = lost_el.child(line);
    }
    col.child(lost_el)
}

impl Render for WalletView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let backend = self.backend(cx);
        let switcher = crate::gateway_switch::switcher(
            "settings/wallet/gateway",
            self.backends.read(cx),
            &backend,
            crate::gateway_switch::Surface::Wallet,
            &self.chips,
            cx.listener(|this, id: &String, _, cx| this.select_gateway(id, cx)),
            cx,
        );
        let store = self.wallet.read(cx);
        let busy = store.is_loading(&backend);
        let error = store
            .lifecycle(&backend)
            .error()
            .map(|e| error_copy::text(e, cx));
        let answered = store.lifecycle(&backend).has_value();
        let rows = store.lifecycle_rows(&backend).to_vec();
        let any_spending = rows.iter().any(|r| r.state == "spending");
        let expiry = store.expiry(&backend).value().cloned();

        let mut col = v_flex()
            .id("wallet-pane")
            .track_focus(&self.root_focus)
            .probe(
                "settings/wallet/pane",
                gpui::Role::Region,
                msg::wallet_pane_name(cx),
            )
            .px_6()
            .py_5()
            .gap_3()
            .w_full();
        if let Some(switcher) = switcher {
            col = col.child(switcher);
        }
        if let Some(expiry) = &expiry {
            col = col.child(render_expiry(expiry, eidola_app_core::now_ms(), cx));
        }

        let mut header = h_flex().w_full().justify_between().items_center().child(
            div()
                .text_sm()
                .font_medium()
                .text_color(theme.muted_foreground)
                .child(text!(msg::wallet_pane_heading(cx))),
        );
        let mut actions = h_flex().gap_2();
        if any_spending {
            actions = actions.child(
                // Probed wrapper for the a11y role/label — shrink-wraps the
                // button so its bounds are an honest click target.
                div()
                    .id("recover-all-wrap")
                    .probe(
                        "settings/wallet/recover",
                        gpui::Role::Button,
                        msg::wallet_pane_recover(cx),
                    )
                    // One predicate decides both the tab stop and the
                    // activation — see `updates.rs`'s check affordance for why
                    // `tab_stop(false)` alone leaves a focused wrapper able to
                    // re-invoke an in-flight recovery on a second Enter.
                    .map(|d| {
                        if busy {
                            d.probe_disabled(true)
                        } else {
                            d.on_click(cx.listener(|this, _, window, cx| {
                                this.recover_all(window, cx);
                            }))
                        }
                    })
                    .child(
                        Button::new("recover-all")
                            .role(RoleOverride::Presentational)
                            .small()
                            .label(msg::wallet_pane_recover(cx))
                            .disabled(busy)
                            .tab_stop(false),
                    ),
            );
        }
        actions = actions.child(
            // Probed wrapper for the a11y role/label — shrink-wraps the
            // button so its bounds are an honest click target.
            div()
                .id("refresh-credentials-wrap")
                .probe(
                    "settings/wallet/refresh",
                    gpui::Role::Button,
                    msg::wallet_pane_refresh_name(cx),
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    let backend = this.backend(cx);
                    this.wallet.update(cx, |s, cx| s.refresh(&backend, cx));
                }))
                .child(
                    Button::new("refresh-credentials")
                        .role(RoleOverride::Presentational)
                        .ghost()
                        .small()
                        .label(msg::wallet_pane_refresh(cx))
                        .tab_stop(false),
                ),
        );
        header = header.child(actions);
        col = col.child(header);

        col = col.child(
            div()
                .id("wallet-note")
                .probe(
                    "settings/wallet/note",
                    gpui::Role::Label,
                    msg::wallet_pane_note(cx),
                )
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(msg::wallet_pane_note(cx)),
        );

        if rows.is_empty() {
            // "No credentials" is an answer, so it waits for one: before the
            // first read lands this says it is reading, and a read that failed
            // says only that, below.
            let words = if answered {
                Some(msg::wallet_pane_empty(cx))
            } else {
                error.is_none().then(|| msg::wallet_pane_loading(cx))
            };
            col = col.children(words.map(|words| {
                div()
                    .id("wallet-empty")
                    .probe("settings/wallet/empty", gpui::Role::Label, words.clone())
                    .py_8()
                    .w_full()
                    .text_color(theme.muted_foreground)
                    .child(words)
            }));
        } else {
            let mut list = v_flex()
                .id("wallet-credentials")
                .probe(
                    "settings/wallet/credentials",
                    gpui::Role::List,
                    msg::wallet_pane_heading(cx),
                )
                .w_full()
                .pt_1();
            for (idx, cred) in rows.iter().enumerate() {
                list = list.child(self.render_row(idx, rows.len(), cred, cx));
            }
            col = col.child(list);
        }

        if let Some(err) = error {
            col = col.child(
                div()
                    .id("wallet-error")
                    .probe("settings/wallet/error", gpui::Role::Alert, err.clone())
                    .text_sm()
                    .text_color(theme.danger)
                    .child(err),
            );
        }

        col
    }
}
