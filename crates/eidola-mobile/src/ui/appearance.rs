//! Appearance: the desktop's Settings ▸ General appearance axes that apply on
//! a phone — day and night, the time-of-day light, a fixed light, and the
//! text size — and the app's language, each written to the profile's config and applied live through
//! the bus (`Change::Config` → `theme::wire_config`).
//!
//! **One difference, said on the screen**: a webview cannot read the
//! timezone's coordinates, so "Auto" and the time-of-day light follow a fixed
//! clock (day from 06:00 to 18:00) rather than the sun (`theme`'s module
//! docs).
//!
//! **The language** is the profile's `language` key, the one the desktop
//! reads: unset, it follows the phone's; set, it names a shipped locale. Each
//! language is listed by its own name, so that a reader can find theirs in an
//! app that speaks another.

use eidola_app_core::config::{
    AppearanceSetting, FONT_SCALE_DEFAULT, FONT_SCALE_MAX, FONT_SCALE_MIN, LightCharacter,
    TimeOfDayTint, font_scale_step_down, font_scale_step_up,
};
use eidola_app_core::error::AppError;
use gpui::{
    App, ClickEvent, Context, EventEmitter, InteractiveElement as _, IntoElement, MouseButton,
    ParentElement as _, Render, Role, ScrollHandle, SharedString, StatefulInteractiveElement as _,
    Styled as _, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme as _, Icon};
use gpui_kit_assets::IconName;

use super::i18n::{fmt, msg, shared};
use super::nav::NavEvent;
use super::stores::Stores;
use super::widgets::{error_note, header, keep_keyboard, note, section};
use super::{GUTTER, TOUCH, scaled};
use eidola_gui_common::i18n::{LanguagePreference, preference};
use eidola_gui_common::probe::Probe as _;

pub struct AppearanceView {
    stores: Stores,
    scroll: ScrollHandle,
    error: Option<AppError>,
}

impl EventEmitter<NavEvent> for AppearanceView {}

impl AppearanceView {
    pub fn new(stores: Stores, cx: &mut Context<Self>) -> Self {
        cx.observe(&stores.shared.config, |_, _, cx| cx.notify())
            .detach();
        Self {
            stores,
            scroll: ScrollHandle::new(),
            error: None,
        }
    }

    fn write(&mut self, result: Result<(), AppError>, cx: &mut Context<Self>) {
        self.error = result.err();
        cx.notify();
    }
}

/// The shipped languages, each in its own words.
// not localized: a language's own name is the same in every language
const LANGUAGES: [(&str, &str); 5] = [
    ("en", "English"),
    ("es", "Español"),
    ("fr", "Français"),
    ("zh-Hans", "简体中文"),
    ("zh-Hant", "繁體中文"),
];

/// From this text size up, choices that share a row at smaller sizes stand
/// one above the other: their words no longer fit side by side.
const STACK_CHOICES_FROM: f32 = 1.25;

/// One choice of a segmented row.
fn chip(
    name: String,
    label: SharedString,
    accessible: SharedString,
    selected: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    cx: &App,
) -> impl IntoElement {
    let theme = cx.theme();
    div()
        .id(SharedString::from(name.clone()))
        .probe(name, Role::RadioButton, accessible)
        .aria_toggled(selected.into())
        .when(super::theme::font_scale(cx) < STACK_CHOICES_FROM, |d| {
            d.flex_1()
        })
        .min_w_0()
        .min_h(TOUCH)
        .px(px(6.))
        .flex()
        .items_center()
        .justify_center()
        .rounded_full()
        .text_size(scaled(cx, 15.))
        .when(selected, |d| {
            d.bg(theme.primary).text_color(theme.primary_foreground)
        })
        .when(!selected, |d| d.text_color(theme.foreground))
        .on_mouse_down(MouseButton::Left, keep_keyboard)
        .on_click(on_click)
        .child(label)
}

fn chips(
    name: &'static str,
    label: SharedString,
    children: Vec<gpui::AnyElement>,
    cx: &App,
) -> impl IntoElement {
    div()
        .id(name)
        .probe(name, Role::RadioGroup, label)
        .mx(GUTTER)
        .p(px(3.))
        .flex()
        .when(super::theme::font_scale(cx) >= STACK_CHOICES_FROM, |d| {
            d.flex_col()
        })
        .gap_1()
        .rounded(px(27.))
        .bg(cx.theme().secondary)
        .children(children)
}

impl AppearanceView {
    /// The languages, one to a row: following the phone, then each shipped
    /// one.
    fn render_languages(&self, stored: Option<&str>, cx: &mut Context<Self>) -> impl IntoElement {
        let chosen = match preference(stored) {
            LanguagePreference::System => None,
            LanguagePreference::Fixed(tag) => Some(tag),
        };
        let theme = cx.theme().clone();
        let rows = std::iter::once((None, shared::general_language_system(cx))).chain(
            LANGUAGES
                .iter()
                .map(|&(tag, name)| (Some(tag), SharedString::from(name))),
        );
        let rows: Vec<_> = rows
            .map(|(tag, name)| {
                let selected = chosen == tag;
                let key = format!("appearance/language/{}", tag.unwrap_or("system"));
                div()
                    .id(SharedString::from(key.clone()))
                    .probe(key, Role::RadioButton, name.clone())
                    .aria_toggled(selected.into())
                    .w_full()
                    .min_h(TOUCH)
                    .px(GUTTER)
                    .py(px(8.))
                    .flex()
                    .items_center()
                    .gap_3()
                    .active(|s| s.bg(theme.secondary))
                    .on_mouse_down(MouseButton::Left, keep_keyboard)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let r = this.stores.core.set_language(tag.map(str::to_owned));
                        this.write(r, cx)
                    }))
                    .child(div().flex_1().text_size(scaled(cx, 16.)).child(name))
                    .when(selected, |d| {
                        d.child(
                            Icon::new(IconName::Check)
                                .size(px(20.))
                                .text_color(theme.primary),
                        )
                    })
            })
            .collect();
        div()
            .id("appearance-language")
            .probe(
                "appearance/language",
                Role::RadioGroup,
                shared::general_language(cx),
            )
            .flex()
            .flex_col()
            .children(rows)
    }
}

impl Render for AppearanceView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let config = self
            .stores
            .shared
            .config
            .read(cx)
            .state()
            .cloned()
            .unwrap_or_else(|| self.stores.core.config_state());
        let back = Box::new(cx.listener(|_, _, _, cx| cx.emit(NavEvent::Back)));

        let day_night: Vec<gpui::AnyElement> = [
            (
                AppearanceSetting::System,
                "system",
                shared::general_day_night_system(cx),
            ),
            (
                AppearanceSetting::Auto,
                "auto",
                shared::general_day_night_auto(cx),
            ),
            (
                AppearanceSetting::Day,
                "day",
                shared::general_day_night_day(cx),
            ),
            (
                AppearanceSetting::Night,
                "night",
                shared::general_day_night_night(cx),
            ),
        ]
        .into_iter()
        .map(|(value, key, label)| {
            let accessible = shared::general_day_night_choice(cx, label.to_string());
            chip(
                format!("appearance/day-night/{key}"),
                label,
                accessible,
                config.appearance == value,
                cx.listener(move |this, _, _, cx| {
                    let r = this.stores.core.set_appearance(value);
                    this.write(r, cx)
                }),
                cx,
            )
            .into_any_element()
        })
        .collect();

        let tint: Vec<gpui::AnyElement> = [
            (TimeOfDayTint::On, "on", shared::general_on(cx)),
            (TimeOfDayTint::Off, "off", shared::general_off(cx)),
        ]
        .into_iter()
        .map(|(value, key, label)| {
            let accessible = shared::general_time_of_day_choice(cx, label.to_string());
            chip(
                format!("appearance/time-of-day/{key}"),
                label,
                accessible,
                config.time_of_day_tint == value,
                cx.listener(move |this, _, _, cx| {
                    let r = this.stores.core.set_time_of_day_tint(value);
                    this.write(r, cx)
                }),
                cx,
            )
            .into_any_element()
        })
        .collect();

        let light: Vec<gpui::AnyElement> = [
            (LightCharacter::Cool, "cool", shared::general_light_cool(cx)),
            (
                LightCharacter::Neutral,
                "neutral",
                shared::general_light_neutral(cx),
            ),
            (LightCharacter::Warm, "warm", shared::general_light_warm(cx)),
        ]
        .into_iter()
        .map(|(value, key, label)| {
            let accessible = shared::general_light_choice(cx, label.to_string());
            chip(
                format!("appearance/light/{key}"),
                label,
                accessible,
                config.light_character == value,
                cx.listener(move |this, _, _, cx| {
                    let r = this.stores.core.set_light_character(value);
                    this.write(r, cx)
                }),
                cx,
            )
            .into_any_element()
        })
        .collect();

        let scale = config.font_scale;
        let percent = fmt::percent(cx, (scale * 100.0).round() as i64);
        let at_min = scale <= FONT_SCALE_MIN + 1e-3;
        let at_max = scale >= FONT_SCALE_MAX - 1e-3;
        let theme = cx.theme().clone();
        let step = |name: &'static str,
                    icon: IconName,
                    label: SharedString,
                    enabled: bool,
                    next: f32,
                    cx: &mut Context<Self>| {
            div()
                .id(name)
                .probe(name, Role::Button, label)
                .size(TOUCH)
                .flex()
                .items_center()
                .justify_center()
                .rounded_full()
                .bg(theme.secondary)
                .probe_disabled(!enabled)
                .when(!enabled, |d| d.opacity(0.4))
                .on_mouse_down(MouseButton::Left, keep_keyboard)
                .when(enabled, |d| {
                    d.on_click(cx.listener(move |this, _, _, cx| {
                        let r = this.stores.core.set_font_scale(next);
                        this.write(r, cx)
                    }))
                })
                .child(Icon::new(icon).size(px(20.)))
        };
        let size_row = div()
            .mx(GUTTER)
            .flex()
            .flex_wrap()
            .items_center()
            .gap_3()
            .child(step(
                "appearance/text-size/smaller",
                IconName::Minus,
                shared::general_text_size_smaller_name(cx, percent.clone()),
                !at_min,
                font_scale_step_down(scale),
                cx,
            ))
            .child(
                div()
                    .id("appearance-text-size")
                    // A step says where it landed.
                    .probe("appearance/text-size", Role::Status, percent.clone())
                    .flex_1()
                    .text_center()
                    .font_family(eidola_theme::FONT_FAMILY)
                    .text_size(scaled(cx, 19.))
                    .child(percent.clone()),
            )
            .child(step(
                "appearance/text-size/larger",
                IconName::Plus,
                shared::general_text_size_larger_name(cx, percent.clone()),
                !at_max,
                font_scale_step_up(scale),
                cx,
            ))
            .child(
                div()
                    .id("appearance-text-size-reset")
                    .probe(
                        "appearance/text-size/reset",
                        Role::Button,
                        shared::general_text_size_reset_name(cx),
                    )
                    .min_h(TOUCH)
                    .min_w(TOUCH)
                    .px(px(12.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_size(scaled(cx, 15.))
                    .text_color(theme.link)
                    .on_mouse_down(MouseButton::Left, keep_keyboard)
                    .on_click(cx.listener(|this, _, _, cx| {
                        let r = this.stores.core.set_font_scale(FONT_SCALE_DEFAULT);
                        this.write(r, cx)
                    }))
                    .child(shared::general_text_size_reset(cx)),
            );

        let mut body =
            eidola_gui_common::reveal::follow_focus(div(), &self.scroll, px(0.), |_, _| {})
                .id("appearance-body")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .track_scroll(&self.scroll)
                .pb(px(32.))
                .child(section(shared::general_day_night(cx), cx))
                .child(chips(
                    "appearance/day-night",
                    shared::general_day_night(cx),
                    day_night,
                    cx,
                ))
                .child(note(msg::appearance_day_night_note(cx), cx))
                .child(section(shared::general_time_of_day(cx), cx))
                .child(chips(
                    "appearance/time-of-day",
                    shared::general_time_of_day(cx),
                    tint,
                    cx,
                ))
                .child(note(msg::appearance_time_of_day_note(cx), cx));
        if config.time_of_day_tint == TimeOfDayTint::Off {
            body = body
                .child(section(shared::general_light(cx), cx))
                .child(chips(
                    "appearance/light",
                    shared::general_light(cx),
                    light,
                    cx,
                ))
                .child(note(shared::general_light_note(cx), cx));
        }
        body = body
            .child(section(shared::general_text_size(cx), cx))
            .child(size_row)
            .child(note(msg::appearance_text_size_note(cx), cx))
            .child(section(shared::general_language(cx), cx))
            .child(self.render_languages(config.language.as_deref(), cx))
            .child(note(msg::appearance_language_note(cx), cx));
        if let Some(error) = &self.error {
            body = body.child(error_note(
                "appearance/error",
                msg::appearance_failed(
                    cx,
                    eidola_gui_common::error_copy::text(error, cx).to_string(),
                ),
                cx,
            ));
        }
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(header(
                "appearance",
                shared::general_appearance(cx),
                Some(back),
                None,
                cx,
            ))
            .child(body)
    }
}
