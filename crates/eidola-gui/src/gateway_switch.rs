//! Which Eidola gateway's account and wallet a pane shows.
//!
//! With one gateway enabled there is nothing to choose and nothing is drawn:
//! the Account and Wallet panes look as they always have. With more, a quiet
//! row of choices at the top of each pane names the gateways (`switcher`).
//! The choice is the pane's own (view-local, like a disclosure); which
//! gateways it can name is the registry's (`BackendsStore::enabled_gateways`),
//! so one that is disabled or removed falls back to the first enabled one
//! (`effective`).
//!
//! **Its words are pinned to English with the panes around it**
//! (`msg_in(SOURCE_LOCALE)`): both panes are still English as a whole, and a
//! translated row inside them is the failure the wholesale rule names. The
//! messages are in every locale already, so the panes' extraction swaps one
//! value.

use std::rc::Rc;

use gpui::{
    App, InteractiveElement, IntoElement, ParentElement, SharedString, StatefulInteractiveElement,
    Styled, Window, div, prelude::FluentBuilder, px,
};
use gpui_component::{ActiveTheme, h_flex};

use crate::i18n::{SOURCE_LOCALE, msg_in};
use crate::probe::Probe as _;
use crate::stores::BackendsStore;

/// Which pane a switcher stands in — what its choices' accessible names say
/// they show.
#[derive(Clone, Copy, Debug)]
pub enum Surface {
    Account,
    Wallet,
}

/// The gateway a pane shows: `selected` while it is an enabled gateway, else
/// the first enabled one, else the seeded one (which is also the answer
/// before the registry has been read).
pub fn effective(backends: &BackendsStore, selected: &str) -> String {
    let enabled = backends.enabled_gateways();
    if enabled.iter().any(|b| b.id == selected) {
        return selected.to_string();
    }
    enabled
        .first()
        .map(|b| b.id.clone())
        .unwrap_or_else(|| eidola_app_core::EIDOLA_BACKEND_ID.to_string())
}

/// The row of choices, when there is more than one gateway to choose from.
/// `prefix` is the probe name the choices hang under
/// (`<prefix>/<backend id>`); `on_select` receives the chosen backend's id.
pub fn switcher(
    prefix: &'static str,
    backends: &BackendsStore,
    current: &str,
    surface: Surface,
    on_select: impl Fn(&String, &mut Window, &mut App) + 'static,
    cx: &App,
) -> Option<gpui::AnyElement> {
    let gateways = backends.enabled_gateways();
    if gateways.len() < 2 {
        return None;
    }
    let theme = cx.theme();
    let on_select = Rc::new(on_select);
    let mut chips = h_flex().flex_wrap().gap_1();
    for gateway in gateways {
        let active = gateway.id == current;
        let name = gateway.display_name.clone();
        let aria = match surface {
            Surface::Account => msg_in::gateway_switcher_account_name(SOURCE_LOCALE, name.clone()),
            Surface::Wallet => msg_in::gateway_switcher_wallet_name(SOURCE_LOCALE, name.clone()),
        };
        let id = gateway.id.clone();
        let on_select = on_select.clone();
        chips = chips.child(
            div()
                .id(SharedString::from(format!("{prefix}/{}", gateway.id)))
                .probe(format!("{prefix}/{}", gateway.id), gpui::Role::Button, aria)
                .aria_selected(active)
                .cursor_pointer()
                .px_2()
                .py_0p5()
                .rounded_md()
                .text_xs()
                .map(|el| {
                    if active {
                        el.bg(theme.sidebar_accent)
                            .text_color(theme.sidebar_accent_foreground)
                    } else {
                        el.text_color(theme.muted_foreground)
                            .hover(|s| s.text_color(theme.foreground))
                    }
                })
                .child(SharedString::from(name))
                .on_click(move |_, window, cx| on_select(&id, window, cx)),
        );
    }
    Some(
        h_flex()
            .w_full()
            .gap_3()
            .items_center()
            .child(
                div()
                    .w(px(72.))
                    .flex_none()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(msg_in::gateway_switcher_label(SOURCE_LOCALE)),
            )
            .child(chips)
            .into_any_element(),
    )
}

/// What the Account pane says for an added gateway with no account: where
/// one is created or linked, since Get Started is about the seeded gateway.
pub fn no_account_text(backends: &BackendsStore, backend: &str) -> SharedString {
    let name = backends
        .get(backend)
        .map(|b| b.display_name.clone())
        .unwrap_or_else(|| backend.to_string());
    msg_in::gateway_no_account(SOURCE_LOCALE, name, backend.to_string())
}
