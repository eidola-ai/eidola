//! Settings window — a calm two-pane surface. A narrow nav list (General ·
//! Backends · Network · Templates · Agents · Proxy · Account · Wallet) sits on
//! a `theme.sidebar` band down the left edge; the selected pane renders in the
//! content column. No primary-button
//! tab strip, no boxes-in-boxes: the nav is quiet text, the content is
//! hairline rows.
//!
//! **Account and Wallet are gated on an Eidola gateway being enabled** — an
//! account *is* a gateway's configuration, and with none enabled ("on-device
//! only") there is nothing to bill. With several, each pane chooses which. Nav visibility
//! doubles as state; disabling eidola while one of those panes is selected
//! falls the selection back to Backends (see `effective_selected`). The
//! gating is optimistic: until the `BackendsStore` snapshot loads, the
//! singleton reads as enabled (matching `BackendsStore::is_enabled`), so the
//! panes render rather than flashing hidden on a cold open.
//!
//! Settings deliberately keeps **no raw-data dumps** — measurement hex,
//! attestation documents, and the request log live in the Record window
//! (⇧⌘L); the panes here summarize and link there.

use std::collections::HashMap;

use gpui::{
    App, AppContext, Context, Entity, FocusHandle, InteractiveElement, IntoElement, ParentElement,
    Render, ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};

use crate::account::AccountView;
use crate::actions::CloseWindow;
use crate::agents_settings::AgentsSettingsView;
use crate::backends_settings::BackendsSettingsView;
use crate::focus::TabRegion as _;
use crate::general::GeneralView;
use crate::i18n::msg;
use crate::network_settings::NetworkSettingsView;
use crate::probe::Probe as _;
use crate::proxy_settings::ProxySettingsView;
use crate::stores::{BackendsStore, Stores};
use crate::templates_settings::TemplatesSettingsView;
use crate::wallet::WalletView;

/// Vertical reserve at the top of the nav band so the macOS traffic lights
/// (at `point(14, 11)` per `lib.rs::transparent_titlebar`) / the Linux CSD
/// window controls sit on empty chrome rather than over the first nav item.
const NAV_TOP_RESERVE: gpui::Pixels = crate::titlebar::DRAG_BAND_HEIGHT;

/// Width of the nav band. Narrow on purpose — a few words, not a sidebar.
const NAV_WIDTH: gpui::Pixels = gpui::px(132.);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SettingsPane {
    General,
    Backends,
    Network,
    Templates,
    Agents,
    Proxy,
    Account,
    Wallet,
}

impl SettingsPane {
    /// The pane's name in the nav, in the active locale.
    pub fn label(self, cx: &App) -> SharedString {
        match self {
            SettingsPane::General => msg::settings_general(cx),
            SettingsPane::Backends => msg::settings_backends(cx),
            SettingsPane::Network => msg::settings_network(cx),
            SettingsPane::Templates => msg::settings_templates(cx),
            SettingsPane::Agents => msg::settings_agents(cx),
            SettingsPane::Proxy => msg::settings_proxy(cx),
            SettingsPane::Account => msg::settings_account(cx),
            SettingsPane::Wallet => msg::settings_wallet(cx),
        }
    }

    /// What the pane's nav item is called in code (its element id and probe),
    /// the same in every locale.
    fn key(self) -> &'static str {
        match self {
            SettingsPane::General => "general",
            SettingsPane::Backends => "backends",
            SettingsPane::Network => "network",
            SettingsPane::Templates => "templates",
            SettingsPane::Agents => "agents",
            SettingsPane::Proxy => "proxy",
            SettingsPane::Account => "account",
            SettingsPane::Wallet => "wallet",
        }
    }

    /// Whether this pane is only shown while the eidola backend is enabled.
    /// Account (its config) and Wallet (its credentials) both are.
    fn requires_eidola(self) -> bool {
        matches!(self, SettingsPane::Account | SettingsPane::Wallet)
    }
}

pub struct SettingsView {
    selected: SettingsPane,
    /// The pane whose `pane_activated` hook has already run for the current
    /// visit. All six panes are built at *window* creation, so construction
    /// is not activation; this is what tells the two apart. See
    /// `sync_active_pane`.
    activated: Option<SettingsPane>,
    general: Entity<GeneralView>,
    backends: Entity<BackendsSettingsView>,
    network: Entity<NetworkSettingsView>,
    proxy: Entity<ProxySettingsView>,
    templates: Entity<TemplatesSettingsView>,
    agents: Entity<AgentsSettingsView>,
    account: Entity<AccountView>,
    wallet: Entity<WalletView>,
    /// The backend registry — read to gate the Account/Wallet nav items on
    /// the eidola singleton being enabled (observed so a bus-driven flip
    /// re-renders the nav and reconciles the selection).
    backends_store: Entity<BackendsStore>,
    /// Focus handle the root tracks. We attach `CloseWindow`'s listener to
    /// the root; the focused node has to be at-or-below it for the listener
    /// to be in the dispatch path, so we `focus()` the handle on
    /// construction.
    focus_handle: FocusHandle,
    /// Each nav item's own handle, minted when it is first drawn. The nav is
    /// one tab stop — the selected item — and the arrow keys move both the
    /// selection and the focus ([`SettingsView::nav_key`]).
    nav_focus: HashMap<SettingsPane, FocusHandle>,
    /// Tracks the content column's scroll so the right-edge overlay indicator
    /// (shown only while scrolling) can bind to it. One handle for every pane —
    /// switching panes resets to the top, which the shared container does.
    body_scroll: ScrollHandle,
}

impl SettingsView {
    pub fn new(stores: Stores, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let general = cx.new(|cx| GeneralView::new(stores.config.clone(), window, cx));
        let backends = cx.new(|cx| BackendsSettingsView::new(stores.clone(), window, cx));
        let network = cx.new(|cx| NetworkSettingsView::new(stores.clone(), window, cx));
        let templates = cx.new(|cx| TemplatesSettingsView::new(stores.clone(), window, cx));
        let agents = cx.new(|cx| AgentsSettingsView::new(stores.clone(), window, cx));
        let proxy = cx.new(|cx| ProxySettingsView::new(stores.clone(), window, cx));
        let account = cx.new(|cx| AccountView::new(stores.clone(), window, cx));
        let wallet = cx.new(|cx| WalletView::new(stores.clone(), window, cx));
        let backends_store = stores.backends.clone();

        // Observe the registry: an eidola enable/disable flip both re-renders
        // the nav (visibility) and reconciles a now-hidden selection back to
        // Backends (see `effective_selected`) — which is a pane change like
        // any other, so it runs the activation hook too.
        cx.observe(&backends_store, |this, _, cx| {
            this.selected = this.effective_selected(cx);
            this.sync_active_pane(cx);
            cx.notify();
        })
        .detach();

        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        let mut this = Self {
            selected: SettingsPane::General,
            activated: None,
            general,
            backends,
            network,
            proxy,
            templates,
            agents,
            account,
            wallet,
            backends_store,
            focus_handle,
            nav_focus: HashMap::new(),
            body_scroll: ScrollHandle::new(),
        };
        this.sync_active_pane(cx);
        this
    }

    /// Run the shown pane's activation hook when the shown pane changes.
    ///
    /// **Construction is not activation.** All six panes are built in
    /// `new`, at *window* creation, so a pane's constructor runs once for a
    /// reader who may never select it — and never again for one who selects
    /// it, leaves, and comes back. A pane whose data no `Change` can
    /// invalidate (see `AccountView`) therefore has no other moment to ask,
    /// and neither has a pane whose gateway is known only once it is shown
    /// (Account and Wallet, `gateway_switch::Selection`).
    ///
    /// Called from every place the *shown* pane can change and nowhere else:
    /// `new`, `select`, and the registry observer (the two inputs to
    /// `effective_selected`). Panes not listed here need nothing — their
    /// stores are refreshed by the invalidation bus.
    fn sync_active_pane(&mut self, cx: &mut Context<Self>) {
        let pane = self.effective_selected(cx);
        if self.activated == Some(pane) {
            return;
        }
        match self.activated {
            Some(SettingsPane::Account) => self.account.update(cx, |v, _| v.pane_deactivated()),
            Some(SettingsPane::Wallet) => self.wallet.update(cx, |v, _| v.pane_deactivated()),
            _ => {}
        }
        self.activated = Some(pane);
        match pane {
            SettingsPane::Account => self.account.update(cx, |v, cx| v.pane_activated(cx)),
            // The gateway the pane shows is read when it is shown, whichever
            // that is by then (`gateway_switch::Selection`).
            SettingsPane::Wallet => self.wallet.update(cx, |v, cx| v.pane_activated(cx)),
            SettingsPane::General => self.general.update(cx, |v, cx| v.pane_activated(cx)),
            // Detection is a live read of this machine, so the Local detail
            // showing again asks again.
            SettingsPane::Backends => self.backends.update(cx, |v, cx| v.pane_activated(cx)),
            SettingsPane::Network
            | SettingsPane::Templates
            | SettingsPane::Agents
            | SettingsPane::Proxy => {}
        }
    }

    /// Whether any Eidola gateway is enabled (gates the Account/Wallet panes,
    /// which show one gateway's account and wallet at a time). Optimistic
    /// while the registry snapshot hasn't loaded — matches
    /// `BackendsStore::is_enabled`, so a cold open shows the panes rather than
    /// hiding them until the first fetch lands.
    fn eidola_enabled(&self, cx: &gpui::App) -> bool {
        self.backends_store.read(cx).any_gateway_enabled()
    }

    /// The pane actually shown: `selected`, unless it requires eidola and the
    /// backend is disabled — then Backends (never a blank body / phantom nav
    /// highlight).
    fn effective_selected(&self, cx: &gpui::App) -> SettingsPane {
        if self.selected.requires_eidola() && !self.eidola_enabled(cx) {
            SettingsPane::Backends
        } else {
            self.selected
        }
    }

    /// The nav panes currently visible: General and Backends always, then
    /// Account and Wallet while the eidola backend is enabled. The one source
    /// of truth for both the rendered nav and the gating behavior tests.
    pub fn visible_panes(&self, cx: &gpui::App) -> Vec<SettingsPane> {
        let mut panes = vec![
            SettingsPane::General,
            SettingsPane::Backends,
            SettingsPane::Network,
            SettingsPane::Templates,
            SettingsPane::Agents,
            SettingsPane::Proxy,
        ];
        if self.eidola_enabled(cx) {
            panes.push(SettingsPane::Account);
            panes.push(SettingsPane::Wallet);
        }
        panes
    }

    /// The focus handle the view tracks. Exposed so behavior tests can
    /// dispatch actions through it the same way real keystrokes would.
    pub fn focus_handle(&self) -> FocusHandle {
        self.focus_handle.clone()
    }

    pub fn selected(&self) -> SettingsPane {
        self.selected
    }

    /// Switch panes. Public so the nav rows and behavior tests share one
    /// path.
    pub fn select(&mut self, pane: SettingsPane, cx: &mut Context<Self>) {
        if self.selected != pane {
            self.selected = pane;
            self.sync_active_pane(cx);
            cx.notify();
        }
    }

    /// Show `gateway`'s account: where a terms notice outside this window
    /// leads.
    pub fn show_account(&mut self, gateway: &str, cx: &mut Context<Self>) {
        self.account.update(cx, |v, cx| v.show_gateway(gateway, cx));
        self.select(SettingsPane::Account, cx);
    }

    /// The General pane entity — exposed for behavior tests asserting the
    /// option-reveal state.
    pub fn general(&self) -> Entity<GeneralView> {
        self.general.clone()
    }

    /// The Backends pane entity — exposed for behavior tests asserting the
    /// list, each backend's detail and the add flow.
    pub fn backends_pane(&self) -> Entity<BackendsSettingsView> {
        self.backends.clone()
    }

    /// The Account pane entity — a top-level pane again, exposed for tests
    /// asserting the reset-confirm / checkout flows.
    pub fn account_pane(&self) -> Entity<AccountView> {
        self.account.clone()
    }

    /// The Wallet pane entity — exposed for tests asserting which gateway it
    /// shows.
    pub fn wallet_pane(&self) -> Entity<WalletView> {
        self.wallet.clone()
    }

    /// The Space Templates pane entity — exposed for behavior tests asserting
    /// the template CRUD + set-default flows.
    pub fn templates_pane(&self) -> Entity<TemplatesSettingsView> {
        self.templates.clone()
    }

    /// The Agents pane entity — exposed for behavior tests asserting the
    /// shared-agent edit / retire / notebook flows.
    pub fn agents_pane(&self) -> Entity<AgentsSettingsView> {
        self.agents.clone()
    }

    /// The Network pane entity — exposed for tests asserting the transport
    /// choices, Tor's status and the SOCKS pool.
    pub fn network_pane(&self) -> Entity<NetworkSettingsView> {
        self.network.clone()
    }

    /// The Proxy pane entity — exposed for behavior tests asserting the
    /// binding editor and the key lifecycle.
    pub fn proxy_pane(&self) -> Entity<ProxySettingsView> {
        self.proxy.clone()
    }

    /// The arrow keys, Home and End, with the focus on the nav: show the pane
    /// they land on and take the focus to it. Returns whether the key was one.
    fn nav_key(
        &mut self,
        event: &gpui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let panes = self.visible_panes(cx);
        let shown = self.effective_selected(cx);
        let current = panes.iter().position(|p| *p == shown).unwrap_or(0);
        let Some(target) = crate::focus::roving_target(&event.keystroke, current, panes.len())
        else {
            return false;
        };
        let pane = panes[target];
        self.select(pane, cx);
        self.nav_handle(pane, cx).focus(window, cx);
        true
    }

    fn nav_handle(&mut self, pane: SettingsPane, cx: &mut App) -> FocusHandle {
        self.nav_focus
            .entry(pane)
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    fn nav_item(
        &mut self,
        pane: SettingsPane,
        active_pane: SettingsPane,
        (position, total): (usize, usize),
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = active_pane == pane;
        let label = pane.label(cx);
        let handle = self
            .nav_handle(pane, cx)
            .tab_stop(active && !crate::focus::tab_stops_suppressed());
        let theme = cx.theme();
        let mut item = div()
            .id(pane.key())
            .track_focus(&handle)
            .probe(
                format!("settings/nav/{}", pane.key()),
                gpui::Role::Tab,
                label.clone(),
            )
            .aria_selected(active)
            .aria_position_in_set(position)
            .aria_size_of_set(total)
            .w_full()
            .px_2p5()
            .py_1()
            .rounded(px(6.))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| this.select(pane, cx)))
            .child(label);
        if active {
            item = item
                .bg(theme.sidebar_accent)
                .text_color(theme.sidebar_foreground);
        } else {
            item = item
                .text_color(theme.muted_foreground)
                .hover(|s| s.text_color(theme.sidebar_foreground));
        }
        item
    }
}

impl Render for SettingsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // The pane actually shown, and the nav highlight, both track the
        // effective selection so disabling eidola while on Account/Wallet
        // never leaves a blank body or a phantom highlight.
        let effective = self.effective_selected(cx);
        let visible = self.visible_panes(cx);

        let body: gpui::AnyElement = match effective {
            SettingsPane::General => self.general.clone().into_any_element(),
            SettingsPane::Backends => self.backends.clone().into_any_element(),
            SettingsPane::Network => self.network.clone().into_any_element(),
            SettingsPane::Templates => self.templates.clone().into_any_element(),
            SettingsPane::Agents => self.agents.clone().into_any_element(),
            SettingsPane::Proxy => self.proxy.clone().into_any_element(),
            SettingsPane::Account => self.account.clone().into_any_element(),
            SettingsPane::Wallet => self.wallet.clone().into_any_element(),
        };

        // Nav items: General/Backends always, Account/Wallet gated. Built with
        // a plain loop (each `nav_item` takes `&mut cx` in turn) *before* the
        // `theme` borrow below, so the mutable-cx loop and the theme's
        // immutable borrow don't overlap.
        let mut nav_items: Vec<gpui::AnyElement> = Vec::with_capacity(visible.len());
        let total = visible.len();
        for (i, pane) in visible.into_iter().enumerate() {
            nav_items.push(
                self.nav_item(pane, effective, (i, total), cx)
                    .into_any_element(),
            );
        }
        let sections = msg::settings_sections(cx);
        let content = msg::settings_content(cx, effective.label(cx).as_str());

        let theme = cx.theme();
        crate::chrome::round_client_corners(h_flex(), window)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|_, _: &CloseWindow, window, _| {
                window.remove_window();
            }))
            .relative()
            .size_full()
            .items_start()
            .bg(theme.background)
            .text_color(theme.foreground)
            .child(
                crate::chrome::round_bl_client_corner(
                    crate::chrome::round_tl_client_corner(v_flex(), window),
                    window,
                )
                .id("settings-nav")
                // The band's items are already `Role::Tab`; naming their
                // container makes them a set rather than loose tabs
                // hanging off the window root.
                .probe("settings/nav", gpui::Role::TabList, sections)
                .tab_region(crate::focus::region::NAV)
                .aria_orientation(gpui::Orientation::Vertical)
                .on_key_down(cx.listener(|this, event, window, cx| {
                    if this.nav_key(event, window, cx) {
                        cx.stop_propagation();
                    }
                }))
                .w(NAV_WIDTH)
                .h_full()
                .flex_none()
                .bg(theme.sidebar)
                .border_r_1()
                .border_color(theme.sidebar_border)
                .pt(NAV_TOP_RESERVE)
                .px_2()
                .gap_0p5()
                .children(nav_items),
            )
            // The scroll container needs the same width discipline as the
            // chat transcript (see the scroll-container invariant in
            // crates/eidola-gui/AGENTS.md): wrap it in a flex column that
            // owns the leftover width, and give the scroll div `.w_full()`
            // so taffy stretches it instead of content-sizing it — without
            // this, long pane text refuses to wrap and rows shrink to
            // content width.
            .child(
                v_flex()
                    .id("settings-content")
                    // The pane's landmark, named for the pane it holds — the
                    // one place AT can jump past the nav band to the settings
                    // themselves.
                    .probe("settings/content", gpui::Role::Main, content)
                    .tab_region(crate::focus::region::MAIN)
                    .relative()
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .child(
                        crate::reveal::follow_focus(
                            div(),
                            &self.body_scroll,
                            NAV_TOP_RESERVE,
                            |_, _| {},
                        )
                        .id("settings-body")
                        .w_full()
                        .flex_1()
                        .overflow_y_scroll()
                        .track_scroll(&self.body_scroll)
                        .child(body),
                    )
                    // Overlay indicator: a sibling of the scroll container, so
                    // it tracks the viewport's right edge without scrolling off.
                    .child(crate::scrollbar::vertical(
                        "settings-scrollbar",
                        &self.body_scroll,
                        window,
                    )),
            )
            // Drag band last so it paints atop the sidebar/body columns and
            // wins hit-testing across the full-width traffic-light reserve.
            .child(crate::titlebar::drag_band(
                "settings-titlebar",
                NAV_TOP_RESERVE,
                window,
                cx,
            ))
    }
}
