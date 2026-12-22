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
//! The page is English, so its words are pinned to the source locale until
//! the page is localized as a whole.
//!
//! **One gateway's wallet at a time**, chosen as the Account pane chooses
//! (`crate::gateway_switch`): no switcher with one gateway enabled, a quiet
//! one with more. The store keys its cells by gateway, so a listing read for
//! the gateway just left lands in that gateway's cell, never on this page.

use eidola_app_core::CredentialLifecycleInfo;
use eidola_app_core::wallet_expiry::{EXPIRY_NOTICE_WINDOW_MS, WalletExpiry, deadline_utc};
use gpui::{
    Context, Entity, InteractiveElement, IntoElement, ParentElement, Render, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Window, div, prelude::FluentBuilder as _,
};
use gpui_component::RoleOverride;
use gpui_component::{
    ActiveTheme, Disableable, Sizable, StyledExt, WindowExt,
    button::{Button, ButtonVariants},
    h_flex,
    notification::Notification,
    v_flex,
};

use crate::i18n::msg_in;
use crate::network_copy::Voice;
use crate::plans::format_credits;
use crate::probe::Probe as _;
use crate::stores::{BackendsStore, WalletStore};

pub struct WalletView {
    wallet: Entity<WalletStore>,
    backends: Entity<BackendsStore>,
    /// Which gateway the page shows, and which read that starts
    /// (`gateway_switch::Selection`).
    selection: crate::gateway_switch::Selection,
    /// The pane's own handle: where the keyboard goes when the switcher
    /// choice it stood on goes away.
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
                let message = if recovered.is_empty() {
                    "No credentials could be recovered.".to_string()
                } else {
                    format!("Recovered {} credential(s).", recovered.len())
                };
                let _ = weak_window.update(cx, |_, window, cx| {
                    window.push_notification(Notification::info(SharedString::from(message)), cx);
                });
            });
        });
    }

    fn render_row(
        &self,
        idx: usize,
        cred: &CredentialLifecycleInfo,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let settled = matches!(cred.state.as_str(), "spent" | "expired");
        let nonce_short: String = cred.nonce.chars().take(16).collect();

        let (state_line, state_color) = match cred.state.as_str() {
            "active" => (
                format!("active · generation {}", cred.generation),
                theme.muted_foreground,
            ),
            "spending" => (
                format!(
                    "in flight — {} credits held",
                    format_credits(cred.spend_amount.unwrap_or(0))
                ),
                theme.warning,
            ),
            "spent" => (
                format!(
                    "spent — {} credits charged",
                    format_credits(cred.spend_amount.unwrap_or(0))
                ),
                theme.muted_foreground,
            ),
            "expired" => ("expired".to_string(), theme.muted_foreground),
            other => (other.to_string(), theme.muted_foreground),
        };

        let mut nonce_el = div()
            .text_sm()
            .font_family("Menlo")
            .child(SharedString::from(format!("{nonce_short}…")));
        let mut credits_el = div().child(SharedString::from(format!(
            "{} credits",
            format_credits(cred.credits)
        )));
        if settled {
            nonce_el = nonce_el.text_color(theme.muted_foreground);
            credits_el = credits_el.text_color(theme.muted_foreground);
        }

        let mut row = h_flex()
            .w_full()
            .py_2()
            .gap_3()
            .items_center()
            .child(
                v_flex().flex_1().gap_0p5().child(nonce_el).child(
                    div()
                        .text_xs()
                        .text_color(state_color)
                        .child(SharedString::from(state_line)),
                ),
            )
            .child(credits_el);
        if idx > 0 {
            row = row.border_t_1().border_color(theme.border);
        }
        row
    }
}

/// How long until `deadline`, in the coarsest whole unit that is at least one:
/// days, else hours, else minutes (never "in 0 minutes").
fn time_left(tag: &str, deadline: i64, now: i64) -> SharedString {
    const MINUTE: i64 = 60_000;
    let left = (deadline - now).max(0);
    match left {
        l if l >= 24 * 60 * MINUTE => msg_in::wallet_expiry_in_days(tag, l / (24 * 60 * MINUTE)),
        l if l >= 60 * MINUTE => msg_in::wallet_expiry_in_hours(tag, l / (60 * MINUTE)),
        l => msg_in::wallet_expiry_in_minutes(tag, (l / MINUTE).max(1)),
    }
}

/// The expiry summary for `expiry` at `now`: a notice when a meaningful amount
/// reaches its deadline soon, each deadline still ahead with what it holds,
/// and what already expired unspent.
fn render_expiry(expiry: &WalletExpiry, now: i64, cx: &gpui::App) -> impl IntoElement {
    let theme = cx.theme();
    let tag = Voice::english().tag(cx);
    let mut col = v_flex()
        .w_full()
        .gap_1p5()
        .child(
            div()
                .text_sm()
                .font_medium()
                .text_color(theme.muted_foreground)
                .child(msg_in::wallet_expiry_heading(tag)),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(msg_in::wallet_expiry_explainer(tag)),
        );

    if let Some(notice) = expiry.notice(now) {
        let text = msg_in::wallet_expiry_notice(
            tag,
            notice.credits,
            format_credits(notice.credits),
            EXPIRY_NOTICE_WINDOW_MS / 86_400_000,
            deadline_utc(notice.first_deadline),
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
        let line = msg_in::wallet_expiry_row(
            tag,
            held,
            format_credits(held),
            deadline_utc(key.spend_until),
            time_left(tag, key.spend_until, now).to_string(),
        );
        let mut details = Vec::new();
        if key.settling > 0 {
            details.push(msg_in::wallet_expiry_settling(
                tag,
                key.settling,
                format_credits(key.settling),
            ));
        }
        if key.converting > 0 {
            details.push(msg_in::wallet_expiry_converting(
                tag,
                key.converting,
                format_credits(key.converting),
            ));
        }
        let spoken = std::iter::once(line.clone())
            .chain(details.iter().cloned())
            .collect::<Vec<_>>()
            .join("; ");
        let mut row = v_flex()
            .id(("wallet-expiry-row", idx))
            // The deadline's line and its qualifications are one value; the
            // index keeps repeated rows distinguishable by name.
            .probe_value(
                format!("settings/wallet/expiry/{idx}"),
                gpui::Role::Label,
                format!("Deadline {}", idx + 1),
                SharedString::from(spoken),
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
                .child(msg_in::wallet_expiry_nothing_held(tag)),
        );
    }

    let lapsed = expiry.lapsed_total(now);
    let mut lost = vec![match lapsed.last_deadline {
        Some(last) => msg_in::wallet_expired_total(
            tag,
            lapsed.credits,
            format_credits(lapsed.credits),
            deadline_utc(last),
        ),
        None => msg_in::wallet_expired_none(tag),
    }];
    if lapsed.converting > 0 {
        lost.push(msg_in::wallet_expired_converting(
            tag,
            lapsed.converting,
            format_credits(lapsed.converting),
        ));
    }
    let spoken = lost
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let mut lost_el = v_flex()
        .id("wallet-expired")
        .probe_value(
            "settings/wallet/expired",
            gpui::Role::Label,
            "Expired unspent",
            SharedString::from(spoken),
        )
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
        // A recovery over Tor or the SOCKS pool fails in their terms; the page
        // is English, so their words are pinned to English with it.
        let error = store.lifecycle(&backend).error().map(|e| {
            crate::network_copy::error_or_display(e, crate::network_copy::Voice::english(), cx)
                .to_string()
        });
        let rows = store.lifecycle_rows(&backend).to_vec();
        let any_spending = rows.iter().any(|r| r.state == "spending");
        let expiry = store.expiry(&backend).value().cloned();

        let mut col = v_flex()
            .track_focus(&self.root_focus)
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
                .child("Credentials"),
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
                        "Recover in-flight",
                    )
                    // One predicate decides both the tab stop and the
                    // activation — see `updates.rs`'s check affordance for why
                    // `tab_stop(false)` alone leaves a focused wrapper able to
                    // re-invoke an in-flight recovery on a second Enter.
                    .map(|d| {
                        if busy {
                            d.tab_stop(false)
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
                            .label("Recover in-flight")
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
                    "Refresh credentials",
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
                        .label("Refresh")
                        .tab_stop(false),
                ),
        );
        header = header.child(actions);
        col = col.child(header);

        col = col.child(div().text_xs().text_color(theme.muted_foreground).child(
            "Anonymous spend credentials provision themselves from your balance — \
                     the server cannot link them back to your account.",
        ));

        if rows.is_empty() {
            col = col.child(
                div()
                    .py_8()
                    .w_full()
                    .text_color(theme.muted_foreground)
                    .child("No credentials yet — they appear when you start chatting."),
            );
        } else {
            let mut list = v_flex().w_full().pt_1();
            for (idx, cred) in rows.iter().enumerate() {
                list = list.child(self.render_row(idx, cred, cx));
            }
            col = col.child(list);
        }

        if let Some(err) = error {
            col = col.child(
                div()
                    .text_sm()
                    .text_color(theme.danger)
                    .child(SharedString::from(err)),
            );
        }

        col
    }
}
