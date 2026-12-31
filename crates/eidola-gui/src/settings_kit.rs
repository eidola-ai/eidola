//! What the panes of the Settings window are built from: headers, rows, bands,
//! and the focus bookkeeping of verbs that take themselves off the screen.

use std::cell::RefCell;
use std::collections::HashMap;

use gpui::{
    AnyElement, App, Div, FocusHandle, InteractiveElement, IntoElement, ParentElement, Role,
    SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};
use gpui_component::{ActiveTheme, StyledExt, h_flex};

use crate::probe::{Probe as _, readable};

/// The heading of one group of settings.
pub fn section_header(label: SharedString, cx: &App) -> Div {
    div()
        .text_color(cx.theme().muted_foreground)
        .text_sm()
        .font_medium()
        .child(readable(label))
}

/// One setting: its label in a fixed column, its control in the rest.
pub fn field_row(label: SharedString, cx: &App, child: impl IntoElement) -> impl IntoElement {
    h_flex()
        .w_full()
        .gap_4()
        .py_1()
        .items_start()
        .child(
            div()
                .w(px(144.))
                .flex_none()
                .text_sm()
                .text_color(cx.theme().muted_foreground)
                .child(label),
        )
        .child(div().flex_1().min_w_0().child(child))
}

/// One selectable option in a row of them.
pub fn choice_chip(
    id: impl Into<gpui::ElementId>,
    label: SharedString,
    active: bool,
    cx: &App,
) -> Stateful<Div> {
    let theme = cx.theme();
    let el = div()
        .id(id)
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
    el.child(label)
}

/// A read that has not answered, said plainly, so a cell in flight never shows
/// the empty state it may not land on. The sentence is what the surface says,
/// so it has its own accessibility node.
pub fn loading_line(probe_name: &'static str, message: SharedString, cx: &App) -> impl IntoElement {
    div()
        .id(probe_name)
        .probe(probe_name, Role::Label, message.clone())
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(message)
}

/// A danger band for a whole explanation: it wraps, where
/// `participants::error_banner` is for one short line.
pub fn notice_band(message: SharedString, cx: &App) -> impl IntoElement {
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

/// A refusal standing under its control ([`refusal_band`]).
pub struct Refusal {
    pub probe: String,
    /// The band's own handle, so the × can tell whether it held the keyboard
    /// when it takes the band away.
    pub focus: FocusHandle,
    /// What a screen reader hears of the band.
    pub label: SharedString,
    pub dismiss_label: SharedString,
    /// The message as it is painted.
    pub message: AnyElement,
}

/// A refusal's message in the danger band, with an × that dismisses it.
pub fn refusal_band(
    refusal: Refusal,
    cx: &App,
    on_dismiss: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let theme = cx.theme();
    let dismiss = format!("{}/dismiss", refusal.probe);
    h_flex()
        .id(SharedString::from(refusal.probe.clone()))
        .track_focus(&refusal.focus)
        .probe(refusal.probe, Role::Alert, refusal.label)
        .w_full()
        .gap_2()
        .items_start()
        .child(div().flex_1().min_w_0().child(refusal.message))
        .child(
            div()
                .id(SharedString::from(dismiss.clone()))
                .probe(dismiss, Role::Button, refusal.dismiss_label)
                .cursor_pointer()
                .text_color(theme.muted_foreground)
                .hover(|s| s.text_color(theme.foreground))
                .child("×")
                .on_click(on_dismiss),
        )
        .into_any_element()
}

/// The subtrees of a pane that a verb inside them can take off the screen, each
/// with the focus handle it tracks, minted on first use. Interior-mutable so
/// the pane's `&self` row builders can mint.
///
/// A verb whose press removes the verb has to ask whether **the subtree about
/// to stop being painted** holds the keyboard ([`Self::holds_focus`]), and hand
/// it to something that stays when it does: otherwise the window is left on a
/// handle nobody paints. Asking the pane instead answers yes for every control
/// in it, and moving the keyboard unasked takes a reader who is working
/// elsewhere away from their place.
#[derive(Default)]
pub struct FocusSlots(RefCell<HashMap<String, FocusHandle>>);

impl FocusSlots {
    pub fn slot(&self, key: &str, cx: &App) -> FocusHandle {
        self.0
            .borrow_mut()
            .entry(key.to_string())
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    pub fn holds_focus(&self, key: &str, window: &Window, cx: &App) -> bool {
        self.slot(key, cx).contains_focused(window, cx)
    }

    /// Give the keyboard to `target` when the subtree `key` holds it.
    pub fn hand_back(&self, key: &str, target: &FocusHandle, window: &mut Window, cx: &mut App) {
        if self.holds_focus(key, window, cx) {
            target.focus(window, cx);
        }
    }

    /// The handle `key` tracks, once something has painted it.
    pub fn get(&self, key: &str) -> Option<FocusHandle> {
        self.0.borrow().get(key).cloned()
    }

    /// Forget a subtree that is gone for good.
    pub fn remove(&self, key: &str) {
        self.0.borrow_mut().remove(key);
    }
}
