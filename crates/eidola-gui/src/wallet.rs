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
//! **One gateway's wallet at a time**, chosen as the Account pane chooses
//! (`crate::gateway_switch`): no switcher with one gateway enabled, a quiet
//! one with more. The store keys its cells by gateway, so a listing read for
//! the gateway just left lands in that gateway's cell, never on this page.

use eidola_app_core::CredentialLifecycleInfo;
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
                    format_credits(cx, cred.spend_amount.unwrap_or(0))
                ),
                theme.warning,
            ),
            "spent" => (
                format!(
                    "spent — {} credits charged",
                    format_credits(cx, cred.spend_amount.unwrap_or(0))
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
            format_credits(cx, cred.credits)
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

        let mut col = v_flex()
            .track_focus(&self.root_focus)
            .px_6()
            .py_5()
            .gap_3()
            .w_full();
        if let Some(switcher) = switcher {
            col = col.child(switcher);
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
