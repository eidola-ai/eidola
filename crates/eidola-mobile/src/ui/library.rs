//! The Library, phone-style: the reader's conversations, newest activity
//! first, as a table of contents — a title in the prose face, and when it was
//! last active. A tap opens one; the pen in the corner starts a new one.

use eidola_app_core::SpaceInfo;
use gpui::{
    Context, EventEmitter, InteractiveElement as _, IntoElement, ListAlignment, ListState,
    MouseButton, ParentElement as _, Render, Role, SharedString, StatefulInteractiveElement as _,
    Styled as _, Window, div, list, prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme as _, Icon};
use gpui_kit_assets::IconName;

use super::i18n::{msg, shared};
use super::stores::Stores;
use super::widgets::{Pill, keep_keyboard, pill, screen_focus, spoken_status};
use super::{GUTTER, HEADER_HEIGHT, TOUCH, fmt_when, scaled};
use eidola_gui_common::loadable::Loadable;
use eidola_gui_common::probe::Probe as _;

#[derive(Clone, Debug)]
pub enum LibraryEvent {
    Open(String),
    New,
    Settings,
}

pub struct LibraryView {
    stores: Stores,
    list: ListState,
    /// The ids of the rows the list holds, in order: a re-list that changes
    /// them resets the list's measurements.
    ids: Vec<String>,
}

impl EventEmitter<LibraryEvent> for LibraryView {}

impl LibraryView {
    pub fn new(stores: Stores, cx: &mut Context<Self>) -> Self {
        cx.observe(&stores.spaces, |_, _, cx| cx.notify()).detach();
        Self {
            stores,
            list: ListState::new(0, ListAlignment::Top, px(800.)),
            ids: Vec::new(),
        }
    }

    fn sync_rows(&mut self, rows: &[SpaceInfo]) {
        let ids: Vec<String> = rows.iter().map(|s| s.id.clone()).collect();
        if ids != self.ids {
            self.list.reset(ids.len());
            self.ids = ids;
        }
    }

    fn render_row(&mut self, ix: usize, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(info) = self
            .stores
            .spaces
            .read(cx)
            .index()
            .value()
            .and_then(|rows| rows.get(ix))
            .cloned()
        else {
            return div().into_any_element();
        };
        let theme = cx.theme();
        let title = row_title(&info, cx);
        let when = fmt_when(cx, info.last_activity_at);
        let rows = self.ids.len();
        // The first words, under a title that is not them already.
        let snippet = info
            .title
            .as_ref()
            .and(info.snippet.clone())
            .filter(|s| Some(s.trim()) != info.title.as_deref().map(str::trim))
            .map(SharedString::from);
        let id = info.id.clone();
        let row = div()
            .id(("library-row", ix))
            .probe(
                format!("library/row/{ix}"),
                Role::Button,
                msg::library_row_label(cx, title.to_string(), when.to_string()),
            )
            .when_some(snippet.clone(), |d, snippet| d.aria_description(snippet))
            .w_full()
            .min_h(px(72.))
            .px(GUTTER)
            .py(px(12.))
            .flex()
            .flex_col()
            .justify_center()
            .gap(px(2.))
            .border_b_1()
            .border_color(theme.border)
            .active(|s| s.bg(theme.secondary))
            .on_click(cx.listener(move |_, _, _, cx| cx.emit(LibraryEvent::Open(id.clone()))))
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .gap_3()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .font_family(eidola_theme::FONT_FAMILY)
                            .text_size(scaled(cx, 19.))
                            .line_height(scaled(cx, 26.))
                            .truncate()
                            .child(title),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_size(scaled(cx, 13.))
                            .text_color(theme.muted_foreground)
                            .child(when),
                    ),
            )
            .children(snippet.map(|s| {
                div()
                    .text_size(scaled(cx, 14.))
                    .text_color(theme.muted_foreground)
                    .truncate()
                    .child(s)
            }));
        div()
            .id(("library-item", ix))
            .role(Role::ListItem)
            .aria_position_in_set(ix)
            .aria_size_of_set(rows)
            .w_full()
            .child(row)
            .into_any_element()
    }
}

fn row_title(info: &SpaceInfo, cx: &gpui::App) -> SharedString {
    info.title
        .clone()
        .or_else(|| info.snippet.clone())
        .map(SharedString::from)
        .unwrap_or_else(|| msg::library_untitled(cx))
}

impl Render for LibraryView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let index = self.stores.spaces.read(cx).index().clone();
        let theme = cx.theme().clone();
        if let Some(rows) = index.value() {
            self.sync_rows(rows);
        }

        let header = div()
            .min_h(HEADER_HEIGHT)
            .flex_none()
            .flex()
            // Large text leaves the buttons no room beside the title: they
            // take a line of their own.
            .flex_wrap()
            .items_center()
            .pl(GUTTER)
            .pr(px(8.))
            .child(
                div()
                    .id("library-title")
                    .probe("library/title", Role::Label, msg::library_title(cx))
                    .when_some(screen_focus(cx), |d, focus| d.track_focus(&focus))
                    .font_family(eidola_theme::FONT_FAMILY)
                    .max_w_full()
                    .truncate()
                    .text_size(scaled(cx, 28.))
                    .line_height(scaled(cx, 36.))
                    .child(msg::library_title(cx)),
            )
            .child(
                div()
                    .flex_none()
                    .ml_auto()
                    .flex()
                    .child(
                        div()
                            .id("library-settings")
                            .probe(
                                "library/settings",
                                Role::Button,
                                shared::window_title_settings(cx),
                            )
                            .size(TOUCH)
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded_full()
                            .active(|s| s.bg(theme.secondary))
                            .on_mouse_down(MouseButton::Left, keep_keyboard)
                            .on_click(cx.listener(|_, _, _, cx| cx.emit(LibraryEvent::Settings)))
                            .child(
                                Icon::new(IconName::Settings)
                                    .size(px(22.))
                                    .text_color(theme.foreground),
                            ),
                    )
                    .child(
                        div()
                            .id("library-new")
                            .probe("library/new", Role::Button, msg::library_new(cx))
                            .size(TOUCH)
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded_full()
                            .active(|s| s.bg(theme.secondary))
                            .on_mouse_down(MouseButton::Left, keep_keyboard)
                            .on_click(cx.listener(|_, _, _, cx| cx.emit(LibraryEvent::New)))
                            .child(
                                Icon::new(IconName::SquarePen)
                                    .size(px(22.))
                                    .text_color(theme.foreground),
                            ),
                    ),
            );

        let body = match &index {
            // Blank rather than flashing words at every launch.
            Loadable::NotLoaded | Loadable::Loading => div()
                .flex_1()
                .child(spoken_status("library/loading", msg::library_loading(cx)))
                .into_any_element(),
            Loadable::Failed { prior: None, .. } => centered(
                Role::Alert,
                msg::library_load_failed(cx),
                Some((
                    "library/retry",
                    shared::library_retry(cx),
                    cx.listener(|this, _, _, cx| {
                        this.stores.spaces.update(cx, |s, cx| s.refresh(cx));
                    }),
                )),
                cx,
            ),
            _ if self.ids.is_empty() => centered(
                Role::Label,
                msg::library_empty(cx),
                Some((
                    "library/start",
                    msg::library_empty_start(cx),
                    cx.listener(|_, _, _, cx| cx.emit(LibraryEvent::New)),
                )),
                cx,
            ),
            _ => list(
                self.list.clone(),
                cx.processor(|this, ix, _, cx| this.render_row(ix, cx)),
            )
            .flex_1()
            .size_full()
            .into_any_element(),
        };

        // A refresh that failed over rows still shown: they are dated, so say
        // so, with the way to ask again.
        let stale = matches!(&index, Loadable::Failed { prior: Some(_), .. });

        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header)
            .when(stale, |d| {
                d.child(
                    div()
                        .id("library-refresh")
                        .probe(
                            "library/refresh-retry",
                            Role::Button,
                            msg::library_refresh_failed(cx),
                        )
                        .mx(GUTTER)
                        .min_h(TOUCH)
                        .flex()
                        .items_center()
                        .justify_center()
                        .rounded_lg()
                        .bg(theme.secondary)
                        .text_size(scaled(cx, 14.))
                        .text_color(theme.secondary_foreground)
                        .on_mouse_down(MouseButton::Left, keep_keyboard)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.stores.spaces.update(cx, |s, cx| s.refresh(cx));
                        }))
                        .child(div().min_w_0().child(msg::library_refresh_failed(cx))),
                )
            })
            .child(
                eidola_gui_common::reveal::follow_focus_in_list(div(), &self.list)
                    .id("library-list")
                    .when(!self.ids.is_empty(), |d| {
                        d.role(Role::List).aria_label(msg::library_title(cx))
                    })
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(body),
            )
    }
}

/// A centred line with an optional verb beneath it.
fn centered(
    role: Role,
    line: SharedString,
    verb: Option<(
        &'static str,
        SharedString,
        impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
    )>,
    cx: &gpui::App,
) -> gpui::AnyElement {
    let theme = cx.theme();
    div()
        .flex_1()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_4()
        .px(GUTTER)
        .child(
            div()
                .id("library-line")
                .max_w_full()
                .probe("library/line", role, line.clone())
                .font_family(eidola_theme::FONT_FAMILY)
                .text_size(scaled(cx, 19.))
                .text_color(theme.muted_foreground)
                .text_center()
                .child(line),
        )
        .children(verb.map(|(name, label, on_click)| {
            pill(name, label, Pill::Primary, true, Box::new(on_click), cx)
        }))
        .into_any_element()
}
