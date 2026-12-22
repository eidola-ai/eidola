//! Settings ▸ Network — how this profile's requests reach the internet.
//!
//! A lens over [`NetworkStore`] (the default transport, Tor's status, the SOCKS
//! pool) and [`BackendsStore`] (what each backend resolves to). Four sections,
//! in the order a reader needs them:
//!
//! 1. **Default** — Direct, Tor or SOCKS proxies, one choice, each with a line
//!    saying what it does. Choosing Tor warms it, so its status starts moving
//!    at once.
//! 2. **What uses it** — the Eidola service and each OpenAI-compatible server,
//!    and what each one's requests go over now (following the default, or by
//!    a setting of its own), plus the updater. Each backend's *own* setting is
//!    chosen in Settings ▸ Backends, beside the rest of that backend; this is
//!    the overview.
//! 3. **Tor** — its status, live (`Change::Tor`), shown whenever something
//!    resolves to Tor or Tor is doing anything at all.
//! 4. **SOCKS proxies** — always shown, because a pool is worth filling
//!    *before* anything is switched to it (switching first makes every request
//!    fail until it is filled): the hand-entered proxies with their Remove,
//!    the add form, and Mullvad's list. The help text says what the pool
//!    protects against and what it does not.
//!
//! **Every string the pane shows is Fluent, in the reader's language**
//! (`locales/*/network.ftl`, worded through `network_copy`); the nav label is
//! with the other panes' in `menus.ftl`.

use std::cell::RefCell;
use std::collections::HashMap;

use eidola_app_core::{
    BackendInfo, BackendKind, BackendTransport, SocksPoolInfo, SocksProxyInfo, TorState,
};
use gpui::{
    App, AppContext, Context, Entity, FocusHandle, Focusable, InteractiveElement, IntoElement,
    ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder, px,
};
use gpui_component::{
    ActiveTheme, Sizable, StyledExt, h_flex,
    input::{Input, InputContentType, InputState},
    switch::Switch,
    v_flex,
};

use crate::i18n::msg;
use crate::loadable::Loadable;
use crate::network_copy::{self, Voice};
use crate::participants::{ghost_button_labeled, load_error_panel};
use crate::probe::{Probe as _, readable};
use crate::stores::network::{NetworkOp, parse_countries, parse_credentials, parse_proxy_address};
use crate::stores::{BackendsStore, NetworkStore, Stores};

/// The subtrees a verb in this pane can unmount from under the keyboard (the
/// Proxy pane's `slot` rule): each Retry replaces the surface it stands in,
/// Start now / Try again are replaced by the status they start, Fetch again by
/// "Fetching…", a refusal's × takes its band away, and a proxy's Remove takes
/// its whole row.
pub const RETRY_SLOT: &str = "retry";
pub const POOL_RETRY_SLOT: &str = "pool-retry";
pub const FOLLOWS_RETRY_SLOT: &str = "follows-retry";
pub const TOR_START_SLOT: &str = "tor-start";
pub const TOR_RETRY_SLOT: &str = "tor-retry";
pub const MULLVAD_REFRESH_SLOT: &str = "mullvad-refresh";

/// One hand-entered proxy row's slot.
fn proxy_slot(endpoint: &str) -> String {
    format!("proxy:{endpoint}")
}

/// The three choices, in the order the pane offers them.
const TRANSPORTS: [BackendTransport; 3] = [
    BackendTransport::Direct,
    BackendTransport::Tor,
    BackendTransport::Socks5h,
];

pub struct NetworkSettingsView {
    network: Entity<NetworkStore>,
    backends: Entity<BackendsStore>,
    /// The pane's own handle — where a verb that unmounts itself hands the
    /// keyboard back to. It carries a `Region` role, so the adapter has a node
    /// to report focus on.
    focus_handle: FocusHandle,
    address: Entity<InputState>,
    username: Entity<InputState>,
    password: Entity<InputState>,
    countries: Entity<InputState>,
    /// The country list the field was last seeded from, so a change made
    /// elsewhere reseeds it and the reader's own typing is left alone.
    countries_seeded: Option<Vec<String>>,
    slot_focus: RefCell<HashMap<String, FocusHandle>>,
    _subscriptions: Vec<gpui::Subscription>,
}

impl NetworkSettingsView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let network = stores.network.clone();
        let backends = stores.backends.clone();
        let _subscriptions = vec![
            cx.observe(&network, |_, _, cx| cx.notify()),
            cx.observe(&backends, |_, _, cx| cx.notify()),
        ];
        let address = cx
            .new(|cx| InputState::new(window, cx).placeholder(msg::network_socks_add_address(cx)));
        let username = cx
            .new(|cx| InputState::new(window, cx).placeholder(msg::network_socks_add_username(cx)));
        let password = cx.new(|cx| {
            InputState::new(window, cx)
                .masked(true)
                .placeholder(msg::network_socks_add_password(cx))
        });
        let countries = cx.new(|cx| {
            InputState::new(window, cx).placeholder(msg::network_mullvad_countries_placeholder(cx))
        });
        Self {
            network,
            backends,
            focus_handle: cx.focus_handle(),
            address,
            username,
            password,
            countries,
            countries_seeded: None,
            slot_focus: RefCell::new(HashMap::new()),
            _subscriptions,
        }
    }

    /// Test seam: the handle a disappearing subtree tracks, once painted.
    #[doc(hidden)]
    pub fn slot_focus_for_test(&self, key: &str) -> Option<FocusHandle> {
        self.slot_focus.borrow().get(key).cloned()
    }

    /// Test seam: the slot key a hand-entered proxy's row lives in.
    #[doc(hidden)]
    pub fn proxy_slot_for_test(endpoint: &str) -> String {
        proxy_slot(endpoint)
    }

    /// Test seam: fill the add form.
    #[doc(hidden)]
    pub fn fill_add_form_for_test(
        &mut self,
        address: &str,
        username: &str,
        password: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        for (state, text) in [
            (&self.address, address),
            (&self.username, username),
            (&self.password, password),
        ] {
            state.update(cx, |s, cx| s.set_value(text.to_string(), window, cx));
        }
    }

    /// Test seam: what the add form's fields hold.
    #[doc(hidden)]
    pub fn add_form_for_test(&self, cx: &App) -> (String, String, String) {
        (
            self.address.read(cx).value().to_string(),
            self.username.read(cx).value().to_string(),
            self.password.read(cx).value().to_string(),
        )
    }

    pub fn set_default(&mut self, transport: BackendTransport, cx: &mut Context<Self>) {
        self.network
            .update(cx, |s, cx| s.set_default(transport, cx));
        cx.notify();
    }

    /// Start Tor now. **The verb is replaced by the status it starts**, so the
    /// press hands the keyboard back from its slot.
    pub fn warm_tor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hand_back_focus_from(TOR_START_SLOT, window, cx);
        self.network.update(cx, |s, cx| s.warm_tor(cx));
        cx.notify();
    }

    /// Add the proxy the form describes.
    ///
    /// What could not be sent at all — an address that is not `host:port`,
    /// half a credential — is refused **here**, filed under the form's own
    /// key so it renders in the band beneath it, and the fields keep what was
    /// typed. An accepted add clears the form, the password first: nothing of
    /// it is kept in this view once it has been handed to the store.
    pub fn add_proxy(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let address = self.address.read(cx).value().to_string();
        let username = self.username.read(cx).value().to_string();
        let password = self.password.read(cx).value().to_string();
        let parsed = parse_proxy_address(&address)
            .and_then(|endpoint| Ok((endpoint, parse_credentials(&username, &password)?)));
        match parsed {
            Err(refusal) => {
                self.network
                    .update(cx, |s, cx| s.refuse(NetworkOp::AddProxy, refusal, cx));
            }
            Ok((endpoint, credentials)) => {
                self.network
                    .update(cx, |s, cx| s.add_proxy(endpoint, credentials, cx));
                for state in [&self.password, &self.username, &self.address] {
                    state.update(cx, |s, cx| s.set_value(String::new(), window, cx));
                }
            }
        }
        cx.notify();
    }

    /// Remove a hand-entered proxy. **Its row goes with it**, and the Remove
    /// is the only tab stop in the row.
    pub fn remove_proxy(
        &mut self,
        endpoint: eidola_app_core::SocksEndpoint,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.hand_back_focus_from(&proxy_slot(&endpoint.to_string()), window, cx);
        self.network
            .update(cx, |s, cx| s.remove_proxy(endpoint, cx));
        cx.notify();
    }

    /// Turn Mullvad's list on (for the countries in the field) or off. The
    /// switch derives its next press from what it renders, and the store
    /// advances the preset as the write leaves, so two presses are two.
    pub fn set_mullvad(&mut self, on: bool, cx: &mut Context<Self>) {
        if !on {
            self.network.update(cx, |s, cx| s.set_preset(None, cx));
            cx.notify();
            return;
        }
        match parse_countries(&self.countries.read(cx).value()) {
            Ok(countries) => self
                .network
                .update(cx, |s, cx| s.use_mullvad(countries, cx)),
            Err(refusal) => self
                .network
                .update(cx, |s, cx| s.refuse(NetworkOp::Preset, refusal, cx)),
        }
        cx.notify();
    }

    /// Apply the countries field to the preset that is on.
    pub fn apply_countries(&mut self, cx: &mut Context<Self>) {
        match parse_countries(&self.countries.read(cx).value()) {
            Ok(countries) => {
                self.countries_seeded = Some(countries.clone());
                self.network
                    .update(cx, |s, cx| s.use_mullvad(countries, cx));
            }
            Err(refusal) => self
                .network
                .update(cx, |s, cx| s.refuse(NetworkOp::Preset, refusal, cx)),
        }
        cx.notify();
    }

    /// Read Tor's status again, from the panel a failed first read left. The
    /// panel goes with the press (the read leaves `Failed`), so the keyboard
    /// is handed back from it.
    pub fn retry_tor_status(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hand_back_focus_from(TOR_RETRY_SLOT, window, cx);
        self.network.update(cx, |s, cx| s.refresh_tor(cx));
        cx.notify();
    }

    /// Fetch Mullvad's list again. The verb becomes "Fetching…".
    pub fn refresh_preset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hand_back_focus_from(MULLVAD_REFRESH_SLOT, window, cx);
        self.network.update(cx, |s, cx| s.refresh_preset(cx));
        cx.notify();
    }

    fn refresh(&mut self, slot: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.hand_back_focus_from(slot, window, cx);
        self.network.update(cx, |s, cx| s.refresh(cx));
        cx.notify();
    }

    /// Read the backend registry again, from the panel a failed first read
    /// left under "What uses it" or the stale strip a failed re-read did:
    /// that section is the registry's, so its retry is the registry's too.
    pub fn refresh_backends(&mut self, slot: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.hand_back_focus_from(slot, window, cx);
        self.backends.update(cx, |s, cx| s.refresh(cx));
        cx.notify();
    }

    pub fn dismiss_refusal(
        &mut self,
        op: NetworkOp,
        band: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.hand_back_focus_from(band, window, cx);
        self.network.update(cx, |s, cx| s.clear_op_error(&op, cx));
        cx.notify();
    }

    fn slot(&self, key: &str, cx: &App) -> FocusHandle {
        self.slot_focus
            .borrow_mut()
            .entry(key.to_string())
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    /// Put the keyboard back on the pane when the subtree named by `key` — the
    /// one this verb is about to unmount — is where it was (the Proxy pane's
    /// rule: asked of the disappearing subtree, never of the pane).
    fn hand_back_focus_from(&self, key: &str, window: &mut Window, cx: &mut Context<Self>) {
        if !self.slot(key, cx).contains_focused(window, cx) {
            return;
        }
        self.focus_handle.focus(window, cx);
    }

    /// Reseed the countries field when the stored list moved under it.
    fn sync_countries(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let stored = self
            .network
            .read(cx)
            .pool()
            .value()
            .and_then(|p| p.preset.as_ref())
            .map(|p| p.countries.clone());
        let Some(stored) = stored else {
            return;
        };
        if self.countries_seeded.as_ref() == Some(&stored) {
            return;
        }
        let text = stored.join(", ");
        self.countries
            .update(cx, |s, cx| s.set_value(text, window, cx));
        self.countries_seeded = Some(stored);
    }

    /// One control's refusal, **under that control**, its accessible name
    /// carrying the control's name.
    fn refusal_band(
        &self,
        op: NetworkOp,
        probe_base: &str,
        subject: SharedString,
        cx: &Context<Self>,
    ) -> Option<gpui::AnyElement> {
        let message =
            network_copy::network_error(self.network.read(cx).op_error(&op)?, Voice::Active, cx);
        let theme = cx.theme();
        let band = format!("{probe_base}/error");
        let dismiss = format!("{band}/dismiss");
        let slot = band.clone();
        Some(
            h_flex()
                .id(SharedString::from(band.clone()))
                .track_focus(&self.slot(&band, cx))
                .probe(
                    band.clone(),
                    gpui::Role::Alert,
                    msg::network_error_about(cx, subject.to_string(), message.to_string()),
                )
                .w_full()
                .gap_2()
                .items_start()
                .child(div().flex_1().min_w_0().child(notice_band(message, cx)))
                .child(
                    div()
                        .id(SharedString::from(dismiss.clone()))
                        .probe(
                            dismiss,
                            gpui::Role::Button,
                            msg::network_error_dismiss_name(cx, subject.to_string()),
                        )
                        .cursor_pointer()
                        .text_color(theme.muted_foreground)
                        .hover(|s| s.text_color(theme.foreground))
                        .child("×")
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.dismiss_refusal(op.clone(), &slot, window, cx)
                        })),
                )
                .into_any_element(),
        )
    }
}

impl Focusable for NetworkSettingsView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for NetworkSettingsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.network
            .update(cx, |s, _| s.forget_op_errors_absent_from_pool());
        self.sync_countries(window, cx);
        let theme = cx.theme();
        let store = self.network.read(cx);
        let default = store.default_transport().clone();
        let pool = store.pool().clone();
        let tor = store.tor().clone();
        let warming = store.warming_tor();
        let refreshing = store.refreshing_preset();
        let warm_error = store.warm_error().cloned();
        let registry = self.backends.read(cx).state().clone();
        let backends: Vec<BackendInfo> = registry.value().cloned().unwrap_or_default();

        let mut col = v_flex()
            .id("network-pane")
            .track_focus(&self.focus_handle)
            .probe(
                "settings/network/pane",
                gpui::Role::Region,
                msg::network_title(cx),
            )
            .px_6()
            .py_5()
            .gap_4()
            .w_full()
            .child(
                div()
                    .text_color(theme.muted_foreground)
                    .text_sm()
                    .font_medium()
                    .child(readable(msg::network_title(cx))),
            )
            .child(
                div()
                    .max_w(px(520.))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(readable(msg::network_lead(cx))),
            );

        // A failed *initial* read of the default leaves nothing to choose
        // from: the way back is a Retry, not three chips none of which is on.
        if let Loadable::Failed { error, prior: None } = &default {
            return col.child(
                div()
                    .id("network-retry-slot")
                    .track_focus(&self.slot(RETRY_SLOT, cx))
                    .child(load_error_panel(
                        "settings/network/retry",
                        msg::network_failed(cx),
                        &crate::error_copy::text(error, cx),
                        msg::network_retry(cx),
                        cx,
                        cx.listener(|this, _, window, cx| this.refresh(RETRY_SLOT, window, cx)),
                    )),
            );
        }
        let Some(default_value) = default.value().cloned() else {
            return col.child(loading_line(
                "settings/network/loading",
                msg::network_loading(cx),
                cx,
            ));
        };
        if matches!(&default, Loadable::Failed { prior: Some(_), .. }) {
            col = col.child(self.stale_strip("settings/network/stale", Reread::Network, cx));
        }

        // --- 1. The default ---------------------------------------------------
        let mut choices = v_flex().gap_2();
        for transport in TRANSPORTS {
            choices = choices.child(self.default_choice(&transport, &default_value, cx));
        }
        col = col
            .child(section_header(msg::network_default(cx), cx))
            .child(choices);
        if let Some(band) = self.refusal_band(
            NetworkOp::Default,
            "settings/network/default",
            msg::network_default(cx),
            cx,
        ) {
            col = col.child(band);
        }

        // --- 2. What uses it ------------------------------------------------
        // The registry's own read: "Failed is not empty", so a first read
        // that failed is a Retry rather than a section that silently names
        // no backend, and a failed re-read keeps the rows it last had,
        // marked, with a retry of its own. The updater follows the default
        // whatever the registry says.
        col = col.child(section_header(msg::network_follows(cx), cx));
        let mut follows = v_flex().gap_1();
        match &registry {
            Loadable::Failed { error, prior: None } => {
                follows = follows.child(
                    div()
                        .id("network-follows-retry-slot")
                        .track_focus(&self.slot(FOLLOWS_RETRY_SLOT, cx))
                        .child(load_error_panel(
                            "settings/network/follows/retry",
                            msg::network_follows_failed(cx),
                            &crate::error_copy::text(error, cx),
                            msg::network_retry(cx),
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.refresh_backends(FOLLOWS_RETRY_SLOT, window, cx)
                            }),
                        )),
                );
            }
            Loadable::NotLoaded | Loadable::Loading => {
                follows = follows.child(loading_line(
                    "settings/network/follows/loading",
                    msg::network_loading(cx),
                    cx,
                ));
            }
            _ => {
                if matches!(&registry, Loadable::Failed { prior: Some(_), .. }) {
                    follows = follows.child(self.stale_strip(
                        "settings/network/follows/stale",
                        Reread::Backends,
                        cx,
                    ));
                }
                for (index, backend) in backends.iter().filter(|b| offers_transport(b)).enumerate()
                {
                    let resolves = resolution(backend, Some(&default_value));
                    let how = network_copy::route(&resolves, Voice::Active, cx).to_string();
                    let name = crate::backends_settings::spoken_name(backend, cx);
                    let line = if backend.transport == eidola_app_core::TransportSetting::Default {
                        msg::network_follows_default(cx, name, how)
                    } else {
                        msg::network_follows_own(cx, name, how)
                    };
                    follows = follows.child(readout(
                        format!("settings/network/follows/{index}"),
                        line,
                        cx,
                    ));
                }
            }
        }
        follows = follows.child(readout(
            "settings/network/follows/updates".to_string(),
            msg::network_follows_updates(
                cx,
                network_copy::route(&default_value, Voice::Active, cx).to_string(),
            ),
            cx,
        ));
        col = col.child(follows).child(
            div()
                .max_w(px(520.))
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::network_follows_note(cx))),
        );

        // --- 3. Tor -----------------------------------------------------------
        let tor_in_use = default_value == BackendTransport::Tor
            || backends
                .iter()
                .any(|b| resolution(b, Some(&default_value)) == BackendTransport::Tor);
        let tor_state = tor.value().cloned();
        let tor_active = !matches!(tor_state, None | Some(TorState::Off));
        if tor_in_use || tor_active {
            col = col.child(section_header(msg::network_tor(cx), cx));
            // "Failed is not empty": a first read that failed is a Retry, not
            // a "Checking Tor…" with nothing behind it; a failed re-read
            // keeps the last status, marked as such, with its own retry.
            match &tor {
                Loadable::Failed { error, prior: None } => {
                    col = col.child(
                        div()
                            .id("network-tor-retry-slot")
                            .track_focus(&self.slot(TOR_RETRY_SLOT, cx))
                            .child(load_error_panel(
                                "settings/network/tor/retry",
                                msg::network_tor_failed(cx),
                                &crate::error_copy::text(error, cx),
                                msg::network_retry(cx),
                                cx,
                                cx.listener(|this, _, window, cx| {
                                    this.retry_tor_status(window, cx)
                                }),
                            )),
                    );
                }
                _ => {
                    if matches!(&tor, Loadable::Failed { prior: Some(_), .. }) {
                        col = col.child(self.stale_strip(
                            "settings/network/tor/stale",
                            Reread::Network,
                            cx,
                        ));
                    }
                    col = col.child(self.tor_section(
                        tor_state.as_ref(),
                        warming,
                        warm_error.as_ref(),
                        cx,
                    ));
                }
            }
        }

        // --- 4. SOCKS proxies -----------------------------------------------
        col = col.child(section_header(msg::network_socks(cx), cx));
        col = col.child(
            v_flex()
                .gap_2()
                .max_w(px(520.))
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::network_socks_note(cx)))
                .child(readable(msg::network_socks_vpn_note(cx))),
        );
        let socks_in_use = default_value == BackendTransport::Socks5h
            || backends
                .iter()
                .any(|b| resolution(b, Some(&default_value)) == BackendTransport::Socks5h);
        match &pool {
            Loadable::Failed { error, prior: None } => {
                col = col.child(
                    div()
                        .id("network-pool-retry-slot")
                        .track_focus(&self.slot(POOL_RETRY_SLOT, cx))
                        .child(load_error_panel(
                            "settings/network/socks/retry",
                            msg::network_pool_failed(cx),
                            &crate::error_copy::text(error, cx),
                            msg::network_retry(cx),
                            cx,
                            cx.listener(|this, _, window, cx| {
                                this.refresh(POOL_RETRY_SLOT, window, cx)
                            }),
                        )),
                );
            }
            Loadable::NotLoaded | Loadable::Loading => {
                col = col.child(loading_line(
                    "settings/network/socks/loading",
                    msg::network_loading(cx),
                    cx,
                ));
            }
            _ => {
                if matches!(&pool, Loadable::Failed { prior: Some(_), .. }) {
                    col = col.child(self.stale_strip(
                        "settings/network/socks/stale",
                        Reread::Network,
                        cx,
                    ));
                }
                let pool = pool.value().cloned().unwrap_or(SocksPoolInfo {
                    proxies: Vec::new(),
                    preset: None,
                    refreshed_at: None,
                });
                col = col.child(self.pool_section(&pool, socks_in_use, refreshing, cx));
            }
        }
        col
    }
}

impl NetworkSettingsView {
    /// One of the three choices: its chip and the line saying what it does.
    fn default_choice(
        &self,
        transport: &BackendTransport,
        current: &BackendTransport,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let token = network_copy::token(transport);
        let name = network_copy::name(transport, Voice::Active, cx);
        let note = match transport {
            BackendTransport::Tor => msg::network_note_tor(cx),
            BackendTransport::Socks5h => msg::network_note_socks(cx),
            _ => msg::network_note_direct(cx),
        };
        let chosen = transport.clone();
        h_flex()
            .gap_3()
            .items_start()
            .child(h_flex().w(px(120.)).flex_none().child(choice_chip(
                SharedString::from(format!("network-default-{token}")),
                SharedString::from(format!("settings/network/default/{token}")),
                name.clone(),
                msg::network_default_name(cx, name.to_string()),
                transport == current,
                cx,
                cx.listener(move |this, _, _, cx| this.set_default(chosen.clone(), cx)),
            )))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .max_w(px(400.))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(readable(note)),
            )
    }

    /// Tor's status line, and the verb that starts it where there is one.
    fn tor_section(
        &self,
        state: Option<&TorState>,
        warming: bool,
        warm_error: Option<&eidola_app_core::error::AppError>,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let status = network_copy::tor_status(state, Voice::Active, cx);
        // Offered only where pressing it can start something, and withheld
        // while a warm-up is already running — a control over a settled
        // decision is not a control.
        let verb = match state {
            Some(TorState::NotStarted) if !warming => {
                Some((msg::network_tor_start(cx), msg::network_tor_start_name(cx)))
            }
            Some(TorState::Failed { .. }) if !warming => Some((
                msg::network_tor_try_again(cx),
                msg::network_tor_try_again_name(cx),
            )),
            _ => None,
        };
        let failure =
            warm_error.and_then(|e| network_copy::warm_error(e, state, Voice::Active, cx));
        v_flex()
            .gap_1()
            .child(
                h_flex()
                    .id("network-tor-row")
                    .track_focus(&self.slot(TOR_START_SLOT, cx))
                    .gap_3()
                    .items_center()
                    .child(
                        div()
                            .id("network-tor-status")
                            // A readout that changes only when what it says
                            // changes (`Change::Tor` is coalesced to what a
                            // surface would show), so its value is settled.
                            .probe_value(
                                "settings/network/tor/status",
                                gpui::Role::Label,
                                status.clone(),
                                status.clone(),
                            )
                            .flex_1()
                            .min_w_0()
                            .text_sm()
                            .text_color(theme.foreground)
                            .child(status),
                    )
                    .when_some(verb, |el, (label, name)| {
                        el.child(ghost_button_labeled(
                            SharedString::from("network-tor-start"),
                            SharedString::from("settings/network/tor/start"),
                            label,
                            name,
                            false,
                            cx,
                            cx.listener(|this, _, window, cx| this.warm_tor(window, cx)),
                        ))
                    }),
            )
            .when_some(failure, |el, message| {
                el.child(
                    div()
                        .id("network-tor-error")
                        .probe(
                            "settings/network/tor/error",
                            gpui::Role::Alert,
                            message.clone(),
                        )
                        .child(notice_band(message, cx)),
                )
            })
    }

    /// The pool: the empty-pool warning, the hand-entered rows, the add form,
    /// and Mullvad's list.
    fn pool_section(
        &self,
        pool: &SocksPoolInfo,
        in_use: bool,
        refreshing: bool,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let mut col = v_flex().gap_2().w_full();
        if in_use && pool.proxies.is_empty() {
            col = col.child(
                div()
                    .id("network-socks-empty-warning")
                    .probe(
                        "settings/network/socks/empty-warning",
                        gpui::Role::Alert,
                        msg::network_socks_empty_warning(cx),
                    )
                    .child(notice_band(msg::network_socks_empty_warning(cx), cx)),
            );
        }
        let manual: Vec<&SocksProxyInfo> = pool
            .proxies
            .iter()
            .filter(|p| p.provider.is_none())
            .collect();
        if manual.is_empty() {
            col = col.child(
                div()
                    .id("network-socks-none")
                    .probe(
                        "settings/network/socks/none",
                        gpui::Role::Label,
                        msg::network_socks_empty(cx),
                    )
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(msg::network_socks_empty(cx)),
            );
        }
        for (index, proxy) in manual.iter().enumerate() {
            col = col.child(self.proxy_row(index, proxy, cx));
            if let Some(band) = self.refusal_band(
                NetworkOp::RemoveProxy(proxy.endpoint.clone()),
                &format!("settings/network/socks/{index}"),
                SharedString::from(proxy.endpoint.to_string()),
                cx,
            ) {
                col = col.child(band);
            }
        }

        // The add form.
        col = col.child(
            div()
                .pt_2()
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(readable(msg::network_socks_add_heading(cx))),
        );
        // Two lines, because the content column is narrow: the address, then
        // the optional credentials beside the verb that sends all three.
        col = col
            .child(text_field(
                "network-socks-address-wrap",
                "settings/network/socks/add/address",
                msg::network_socks_add_address_name(cx),
                &self.address,
                None,
            ))
            .child(
                h_flex()
                    .w_full()
                    .gap_2()
                    .child(text_field(
                        "network-socks-username-wrap",
                        "settings/network/socks/add/username",
                        msg::network_socks_add_username(cx),
                        &self.username,
                        None,
                    ))
                    .child(text_field(
                        "network-socks-password-wrap",
                        "settings/network/socks/add/password",
                        msg::network_socks_add_password(cx),
                        &self.password,
                        // A password field to assistive technology too: a
                        // masked input with no content type still hands its
                        // text over as the node's value.
                        Some(InputContentType::Password),
                    ))
                    .child(ghost_button_labeled(
                        SharedString::from("network-socks-add"),
                        SharedString::from("settings/network/socks/add"),
                        msg::network_socks_add(cx),
                        msg::network_socks_add_name(cx),
                        true,
                        cx,
                        cx.listener(|this, _, window, cx| this.add_proxy(window, cx)),
                    )),
            );
        if let Some(band) = self.refusal_band(
            NetworkOp::AddProxy,
            "settings/network/socks/add",
            msg::network_socks_add_heading(cx),
            cx,
        ) {
            col = col.child(band);
        }

        // Mullvad's list.
        col = col.child(self.mullvad_section(pool, refreshing, cx));
        col
    }

    fn proxy_row(
        &self,
        index: usize,
        proxy: &SocksProxyInfo,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let address = proxy.endpoint.to_string();
        let summary = msg::network_socks_row(
            cx,
            address.clone(),
            if proxy.username.is_some() {
                "set"
            } else {
                "none"
            },
            proxy.username.clone().unwrap_or_default(),
        );
        let endpoint = proxy.endpoint.clone();
        h_flex()
            .id(SharedString::from(format!("network-socks-row-{index}")))
            .track_focus(&self.slot(&proxy_slot(&address), cx))
            .w_full()
            .gap_2()
            .items_center()
            .child(
                div()
                    .id(SharedString::from(format!("network-socks-{index}")))
                    .probe_value(
                        format!("settings/network/socks/{index}"),
                        gpui::Role::ListItem,
                        summary.clone(),
                        summary.clone(),
                    )
                    .flex_1()
                    .min_w_0()
                    .text_sm()
                    .text_color(theme.foreground)
                    .child(summary),
            )
            .child(ghost_button_labeled(
                SharedString::from(format!("network-socks-remove-{index}")),
                SharedString::from(format!("settings/network/socks/{index}/remove")),
                msg::network_socks_remove(cx),
                msg::network_socks_remove_name(cx, address),
                false,
                cx,
                cx.listener(move |this, _, window, cx| {
                    this.remove_proxy(endpoint.clone(), window, cx)
                }),
            ))
    }

    fn mullvad_section(
        &self,
        pool: &SocksPoolInfo,
        refreshing: bool,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        let on = pool.preset.is_some();
        let count = pool.proxies.iter().filter(|p| p.provider.is_some()).count();
        let mut col = v_flex().gap_2().pt_2().w_full().child(
            h_flex()
                .gap_3()
                .items_center()
                .child(
                    div()
                        .id("network-mullvad")
                        // The widget is the node (a `Switch` is focus-bearing);
                        // the wrapper is the driver's selector only.
                        .probe_bounds(
                            "settings/network/mullvad",
                            gpui::Role::Switch,
                            msg::network_mullvad_use_name(cx),
                        )
                        .child(
                            Switch::new("network-mullvad-switch")
                                .accessibility_label(msg::network_mullvad_use_name(cx))
                                .small()
                                .checked(on)
                                .on_click(cx.listener(move |this, checked: &bool, _, cx| {
                                    this.set_mullvad(*checked, cx);
                                })),
                        ),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme.foreground)
                        .child(msg::network_mullvad(cx)),
                ),
        );
        col = col.child(
            div()
                .max_w(px(520.))
                .text_xs()
                .text_color(theme.muted_foreground.opacity(0.8))
                .child(readable(msg::network_mullvad_note(cx))),
        );
        col = col.child(
            h_flex()
                .w_full()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .w(px(96.))
                        .flex_none()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(msg::network_mullvad_countries(cx)),
                )
                .child(text_field(
                    "network-mullvad-countries-wrap",
                    "settings/network/mullvad/countries",
                    msg::network_mullvad_countries_name(cx),
                    &self.countries,
                    None,
                ))
                .when(on, |el| {
                    el.child(ghost_button_labeled(
                        SharedString::from("network-mullvad-apply"),
                        SharedString::from("settings/network/mullvad/apply"),
                        msg::network_mullvad_countries_apply(cx),
                        msg::network_mullvad_countries_apply_name(cx),
                        false,
                        cx,
                        cx.listener(|this, _, _, cx| this.apply_countries(cx)),
                    ))
                }),
        );
        if on {
            let (unit, ago) = fetched_ago(pool.refreshed_at, now_ms());
            let fetched = msg::network_mullvad_fetched(cx, unit, ago);
            let listed = msg::network_mullvad_count(cx, count as u64);
            // Two sentences, painted as two; the readout's value carries both.
            let summary = SharedString::from(format!("{listed} {fetched}"));
            col = col.child(
                h_flex()
                    .id("network-mullvad-row")
                    .track_focus(&self.slot(MULLVAD_REFRESH_SLOT, cx))
                    .gap_3()
                    .items_center()
                    .child(
                        div()
                            .id("network-mullvad-status")
                            .probe_value(
                                "settings/network/mullvad/status",
                                gpui::Role::Label,
                                summary.clone(),
                                summary.clone(),
                            )
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(div().child(listed))
                            .child(div().child(fetched)),
                    )
                    .child(if refreshing {
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(readable(msg::network_mullvad_refreshing(cx)))
                            .into_any_element()
                    } else {
                        ghost_button_labeled(
                            SharedString::from("network-mullvad-refresh"),
                            SharedString::from("settings/network/mullvad/refresh"),
                            msg::network_mullvad_refresh(cx),
                            msg::network_mullvad_refresh_name(cx),
                            false,
                            cx,
                            cx.listener(|this, _, window, cx| this.refresh_preset(window, cx)),
                        )
                        .into_any_element()
                    }),
            );
        }
        for (op, base) in [
            (NetworkOp::Preset, "settings/network/mullvad"),
            (NetworkOp::RefreshPreset, "settings/network/mullvad/refresh"),
        ] {
            if let Some(band) = self.refusal_band(op, base, msg::network_mullvad(cx), cx) {
                col = col.child(band);
            }
        }
        col
    }

    /// The quiet strip over a cell whose refresh failed.
    fn stale_strip(
        &self,
        probe_name: &'static str,
        reread: Reread,
        cx: &Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.theme();
        h_flex()
            .id(probe_name)
            .track_focus(&self.slot(probe_name, cx))
            .gap_2()
            .items_center()
            .child(
                div()
                    .id(SharedString::from(format!("{probe_name}/line")))
                    .probe(probe_name, gpui::Role::Label, msg::network_stale(cx))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(msg::network_stale(cx)),
            )
            .child(ghost_button_labeled(
                SharedString::from(format!("{probe_name}/retry")),
                SharedString::from(format!("{probe_name}-retry")),
                msg::network_retry(cx),
                msg::network_retry(cx),
                false,
                cx,
                cx.listener(move |this, _, window, cx| match reread {
                    Reread::Network => this.refresh(probe_name, window, cx),
                    Reread::Backends => this.refresh_backends(probe_name, window, cx),
                }),
            ))
    }
}

/// Which store a stale strip's retry reads again: the one whose value it
/// stands over.
#[derive(Clone, Copy)]
enum Reread {
    Network,
    Backends,
}

/// Whether a backend is one whose transport the reader may choose: the Eidola
/// service and each OpenAI-compatible server. Local engines are always direct.
pub fn offers_transport(backend: &BackendInfo) -> bool {
    matches!(backend.kind, BackendKind::Eidola | BackendKind::OpenAi)
}

/// What a backend's requests go over now: its setting, resolved against the
/// default **as the network store holds it** — so a default just chosen moves
/// every follower at once, rather than when the registry is next read. With
/// no default in hand, the registry's own resolution.
pub fn resolution(backend: &BackendInfo, default: Option<&BackendTransport>) -> BackendTransport {
    match default {
        Some(default) => backend.transport.resolve(default),
        None => backend.resolved_transport.clone(),
    }
}

/// How long ago the list was fetched, as the unit token and count the
/// `network-mullvad-fetched` message selects on.
pub fn fetched_ago(refreshed_at: Option<i64>, now_ms: i64) -> (&'static str, u64) {
    let Some(at) = refreshed_at else {
        return ("never", 0);
    };
    let minutes = (now_ms.saturating_sub(at).max(0) / 60_000) as u64;
    match minutes {
        0 => ("now", 0),
        1..=59 => ("minutes", minutes),
        60..=1439 => ("hours", minutes / 60),
        _ => ("days", minutes / 1440),
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// A selectable chip whose accessible name says what the group is about
/// ("Default transport: Tor") while its text is the choice alone — the group
/// label is a node-less div, so it is folded into each choice's own name.
fn choice_chip(
    id: SharedString,
    probe_name: SharedString,
    label: SharedString,
    name: SharedString,
    active: bool,
    cx: &App,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> gpui::Stateful<gpui::Div> {
    let theme = cx.theme();
    let el = div()
        .id(id)
        .probe(probe_name, gpui::Role::Button, name)
        .aria_toggled(active.into())
        .cursor_pointer()
        .px_2()
        .py_0p5()
        .rounded_md()
        .text_sm();
    let el = if active {
        el.bg(theme.sidebar_accent)
            .text_color(theme.sidebar_accent_foreground)
    } else {
        el.text_color(theme.muted_foreground)
            .hover(|s| s.text_color(theme.foreground))
    };
    el.child(label).on_click(on_click)
}

/// A one-line readout on its own `Label` node, the sentence as its value.
fn readout(probe_name: String, line: SharedString, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .id(SharedString::from(probe_name.clone()))
        .probe_value(probe_name, gpui::Role::Label, line.clone(), line.clone())
        .text_sm()
        .text_color(theme.foreground)
        .child(line)
}

/// A labeled single-line field: the widget is the accessible node, the
/// wrapper the driver's selector (the two-regime rule).
fn text_field(
    id: &'static str,
    probe_name: &'static str,
    name: SharedString,
    state: &Entity<InputState>,
    content_type: Option<InputContentType>,
) -> impl IntoElement {
    div()
        .id(id)
        .probe_bounds(probe_name, gpui::Role::TextInput, name.clone())
        .flex_1()
        .min_w_0()
        .child(
            Input::new(state)
                .aria_label(name)
                .map(|input| match content_type {
                    Some(content_type) => input.content_type(content_type),
                    None => input,
                })
                .py(crate::theme::INPUT_PY),
        )
}

fn loading_line(probe_name: &'static str, message: SharedString, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .id(probe_name)
        .probe(probe_name, gpui::Role::Label, message.clone())
        .text_xs()
        .text_color(theme.muted_foreground)
        .child(message)
}

/// A danger band whose message wraps (the Proxy pane's `notice_band`).
fn notice_band(message: SharedString, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .w_full()
        .max_w(px(520.))
        .px_3()
        .py_2()
        .rounded_md()
        .bg(theme.danger.opacity(0.08))
        .text_color(theme.danger)
        .text_xs()
        .child(message)
}

fn section_header(label: SharedString, cx: &App) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .pt_2()
        .text_color(theme.muted_foreground)
        .text_sm()
        .font_medium()
        .child(readable(label))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_fetch_is_bucketed_for_reading() {
        let now = 10_000_000_000;
        assert_eq!(fetched_ago(None, now), ("never", 0));
        assert_eq!(fetched_ago(Some(now - 30_000), now), ("now", 0));
        assert_eq!(fetched_ago(Some(now - 5 * 60_000), now), ("minutes", 5));
        assert_eq!(fetched_ago(Some(now - 3 * 3_600_000), now), ("hours", 3));
        assert_eq!(fetched_ago(Some(now - 2 * 86_400_000), now), ("days", 2));
        // A clock that moved backwards reads as just now, never as negative.
        assert_eq!(fetched_ago(Some(now + 60_000), now), ("now", 0));
    }
}
