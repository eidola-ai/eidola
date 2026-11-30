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

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use gpui::{
    App, FocusHandle, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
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

/// Which gateway a pane shows, and the rule that keeps its reads with it:
/// **a pane that shows a gateway has started that gateway's read.** Both the
/// Account and the Wallet pane hold one, and every way the shown gateway can
/// change goes through it, each answering with a [`Step`] that names the read
/// to start:
///
/// - **shown** ([`Self::activate`]): the pane reads whatever it shows now —
///   the effective gateway, whichever it is by then;
/// - **a choice** ([`Self::choose`]): the chosen gateway, when the page moved;
/// - **the registry** ([`Self::registry_changed`]): the gateway it fell back
///   to, while the pane is shown — a hidden pane reads when it is next shown,
///   since a page nobody is looking at has no reason to ask a gateway
///   anything.
///
/// The **generation** moves whenever the page starts showing another
/// gateway, so a task that captured it lands only on the page it left from.
pub struct Selection {
    /// The gateway the reader chose; [`Self::backend`] falls back from it.
    selected: String,
    /// The gateway the page last showed (`None` before it first did).
    shown: Option<String>,
    /// Whether the pane is shown (between `activate` and `deactivate`).
    active: bool,
    generation: u64,
}

/// What a change of [`Selection`] asks of its pane.
#[derive(Debug, PartialEq, Eq)]
pub struct Step {
    /// The page now shows another gateway than it did.
    pub moved: bool,
    /// The gateway whose read to start, if any.
    pub read: Option<String>,
}

impl Default for Selection {
    fn default() -> Self {
        Self::new()
    }
}

impl Selection {
    /// A pane not yet shown, on the seeded gateway's choice.
    pub fn new() -> Self {
        Self {
            selected: eidola_app_core::EIDOLA_BACKEND_ID.to_string(),
            shown: None,
            active: false,
            generation: 0,
        }
    }

    /// The gateway the page shows ([`effective`] of the choice).
    pub fn backend(&self, backends: &BackendsStore) -> String {
        effective(backends, &self.selected)
    }

    /// Bumped whenever the page starts showing another gateway.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether the pane is shown.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// The pane is shown: read what it shows.
    pub fn activate(&mut self, backends: &BackendsStore) -> Step {
        self.active = true;
        let moved = self.settle(backends);
        Step {
            moved,
            read: Some(self.backend(backends)),
        }
    }

    /// The pane is no longer shown.
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// The reader chose `id`: read it if the page moved to it.
    pub fn choose(&mut self, id: &str, backends: &BackendsStore) -> Step {
        self.selected = id.to_string();
        let moved = self.settle(backends);
        Step {
            moved,
            read: moved.then(|| self.backend(backends)),
        }
    }

    /// The registry moved: read the gateway the page fell back to, if it
    /// moved and the pane is shown.
    pub fn registry_changed(&mut self, backends: &BackendsStore) -> Step {
        let moved = self.settle(backends);
        Step {
            moved,
            read: (moved && self.active).then(|| self.backend(backends)),
        }
    }

    fn settle(&mut self, backends: &BackendsStore) -> bool {
        let now = self.backend(backends);
        if self.shown.as_deref() == Some(now.as_str()) {
            return false;
        }
        self.shown = Some(now);
        self.generation += 1;
        true
    }
}

/// The switcher's choices' focus handles, by gateway. Each choice is a tab
/// stop (a probed `Role::Button`, like the add form's kind), so the keyboard
/// can stand on one, and **a choice that goes away under it hands the
/// keyboard to its pane**: its gateway disabled or removed elsewhere, or the
/// whole row, once one gateway is left ([`Self::release_gone`]).
#[derive(Default)]
pub struct ChipFocus(RefCell<HashMap<String, FocusHandle>>);

impl ChipFocus {
    /// The handle the choice for `id` tracks.
    pub fn handle(&self, id: &str, cx: &App) -> FocusHandle {
        self.0
            .borrow_mut()
            .entry(id.to_string())
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    /// The handle the choice for `id` paints with, as a tab stop. A tracked
    /// handle carries its own tab settings (the element's `tab_index` applies
    /// only to a handle the element makes itself), so they are set here as
    /// the probe sets them on its own: a stop at index 0, unless the surface
    /// is covered ([`crate::focus::Covered`]).
    fn tab_stop(&self, id: &str, cx: &App) -> FocusHandle {
        self.handle(id, cx)
            .tab_stop(!crate::focus::tab_stops_suppressed())
            .tab_index(0)
    }

    /// The registry moved: when the keyboard stood on a choice it no longer
    /// offers, hand it to `home`.
    pub fn release_gone(
        &self,
        backends: &gpui::Entity<BackendsStore>,
        home: &FocusHandle,
        window: &mut Window,
        cx: &mut App,
    ) {
        let enabled = backends.read(cx).enabled_gateways();
        let offered: Vec<String> = if enabled.len() < 2 {
            Vec::new()
        } else {
            enabled.iter().map(|b| b.id.clone()).collect()
        };
        let mut handles = self.0.borrow_mut();
        let stranded = handles
            .iter()
            .any(|(id, h)| !offered.contains(id) && h.is_focused(window));
        handles.retain(|id, _| offered.contains(id));
        drop(handles);
        if stranded {
            window.focus(home, cx);
        }
    }

    /// Test seam: the handle of the choice for `id`, once painted.
    #[doc(hidden)]
    pub fn handle_for_test(&self, id: &str) -> Option<FocusHandle> {
        self.0.borrow().get(id).cloned()
    }
}

/// The row of choices, when there is more than one gateway to choose from.
/// `prefix` is the probe name the choices hang under
/// (`<prefix>/<backend id>`); `on_select` receives the chosen backend's id.
pub fn switcher(
    prefix: &'static str,
    backends: &BackendsStore,
    current: &str,
    surface: Surface,
    focus: &ChipFocus,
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
                .track_focus(&focus.tab_stop(&gateway.id, cx))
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
