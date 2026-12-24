//! The Circadian look on the phone: the palettes, faces and prose the desktop
//! app uses (`eidola-theme`), wired to this app's config, its webview's
//! appearance (`prefers-color-scheme`, which follows the device) and its clock.
//!
//! One difference from the desktop app, stated rather than hidden: the
//! desktop app finds the sun from the timezone's tzdb coordinates, which a
//! webview cannot read, so here the schedule runs on the fixed clock
//! ([`DayPhases::Clock`]: sunrise 06:00, sunset 18:00) — the same degradation
//! the desktop app takes in a zone without coordinates.
//!
//! And one more: **the faces are the bundle's own**. gpui's web text system
//! shapes only fonts loaded into it (the browser's system fonts are reached
//! only by the canvas fallback, for emoji and CJK), so the desktop's system UI
//! font and its Menlo/Courier code faces do not exist here, and naming one
//! that does not resolve is a panic. The chrome is therefore set in the prose
//! face, Newsreader ([`UI_FAMILY`]), and code in KaTeX Typewriter
//! ([`MONO_FAMILY`]), which the markdown editor already embeds for math.
//!
//! **Text is sized by two settings at once**: the app's own (Appearance ▸ Text
//! size, the profile's `font_scale`) times the device's, which the page
//! measures ([`set_system_text_size`]) and nothing stores.

use std::rc::Rc;
use std::time::Duration;

use eidola_app_core::config::{FONT_SCALE_MAX, FONT_SCALE_MIN};
use eidola_theme::{
    AppearanceSetting, DayPhases, LightCharacter, ThemeSettings, TimeOfDayTint, circadian_day,
    circadian_night, resolve,
};
use gpui::{App, Global, Window};
use gpui_component::{Theme, ThemeMode};
use gpui_markdown_editor::MarkdownStyle;

/// The chrome's face: the bundle's Newsreader (see the module docs).
pub const UI_FAMILY: &str = eidola_theme::FONT_FAMILY;
/// The code face: KaTeX Typewriter, embedded with the editor's math fonts.
pub const MONO_FAMILY: &str = "KaTeX_Typewriter";

/// What the page's text sample measures at the device's default text size:
/// iOS's body text, and the size the sample is given elsewhere.
const SYSTEM_TEXT_SIZE_DEFAULT: f32 = 17.;

struct ThemeState {
    settings: ThemeSettings,
    /// The device's text size as a factor, 1 at its default.
    system_text: f32,
    applied: Option<(ThemeMode, LightCharacter)>,
}

impl Global for ThemeState {}

/// Load the faces, refuse remote images in post bodies, and apply the
/// neutral palettes under the webview's appearance. After
/// `gpui_component::init`.
pub fn install(cx: &mut App) {
    eidola_gui_common::theme::set_prose_monospace(MONO_FAMILY.into(), cx);
    if let Err(e) = eidola_theme::load_fonts(cx) {
        log::error!("failed to register Newsreader fonts: {e}");
    }
    if let Err(e) = gpui_markdown_editor::math::register_katex_fonts(cx.text_system()) {
        log::error!("failed to register the KaTeX fonts: {e}");
    }
    // Every post body renders text the reader did not write: only the app's
    // own assets resolve as images, never a URL in a model's answer.
    cx.set_global(gpui_markdown_editor::image::ImageSources::EmbeddedOnly);
    if !cx.has_global::<ThemeState>() {
        cx.set_global(ThemeState {
            settings: ThemeSettings {
                appearance: AppearanceSetting::System,
                tint: TimeOfDayTint::Off,
                character: LightCharacter::Neutral,
                font_scale: eidola_app_core::config::FONT_SCALE_DEFAULT,
            },
            system_text: 1.,
            applied: None,
        });
    }
    apply(None, cx);
}

/// The settings from the profile's config, applied if they changed.
pub fn set_settings(settings: ThemeSettings, cx: &mut App) {
    let state = cx.global_mut::<ThemeState>();
    if state.settings != settings {
        state.settings = settings;
        apply(None, cx);
    }
}

/// The device's text size, as the page's sample measures it in px.
pub fn set_system_text_size(size: f32, cx: &mut App) {
    let factor = system_text_factor(size);
    let state = cx.global_mut::<ThemeState>();
    if state.system_text != factor {
        state.system_text = factor;
        apply(None, cx);
    }
}

/// `size` against the default, kept to the range the app's own setting has. A
/// size that is no size leaves text as it is.
fn system_text_factor(size: f32) -> f32 {
    if !size.is_finite() || size <= 0. {
        return 1.;
    }
    (size / SYSTEM_TEXT_SIZE_DEFAULT).clamp(FONT_SCALE_MIN, FONT_SCALE_MAX)
}

/// The two settings together, kept to the range every screen is laid out for.
fn combined_scale(own: f32, system: f32) -> f32 {
    (own * system).clamp(FONT_SCALE_MIN, FONT_SCALE_MAX)
}

/// The settings a config snapshot carries.
pub fn settings_of(state: &eidola_app_core::ConfigState) -> ThemeSettings {
    ThemeSettings {
        appearance: state.appearance,
        tint: state.time_of_day_tint,
        character: state.light_character,
        font_scale: state.font_scale,
    }
}

/// Resolve the settings against the webview's appearance and the clock and
/// install the palettes. The one path the theme changes through.
pub fn apply(window: Option<&mut Window>, cx: &mut App) {
    let settings = cx.global::<ThemeState>().settings;
    let scale = font_scale(cx);
    let system_is_dark = ThemeMode::from(
        window
            .as_ref()
            .map(|w| w.appearance())
            .unwrap_or_else(|| cx.window_appearance()),
    )
    .is_dark();
    let (mode, character) = resolve(settings, system_is_dark, local_minutes(), DayPhases::Clock);
    {
        let theme = Theme::global_mut(cx);
        theme.light_theme = Rc::new(circadian_day(character, scale));
        theme.dark_theme = Rc::new(circadian_night(character, scale));
    }
    Theme::change(mode, window, cx);
    use_bundled_faces(cx);
    cx.global_mut::<ThemeState>().applied = Some((mode, character));
    for handle in cx.windows() {
        handle.update(cx, |_, window, _| window.refresh()).ok();
    }
}

/// Install a fixed (mode, character) pair, bypassing the settings and clock:
/// the development bundle's palette switch for screenshots.
#[cfg(feature = "dev")]
pub fn apply_fixed(mode: ThemeMode, cx: &mut App) {
    let scale = font_scale(cx);
    {
        let theme = Theme::global_mut(cx);
        theme.light_theme = Rc::new(circadian_day(LightCharacter::Neutral, scale));
        theme.dark_theme = Rc::new(circadian_night(LightCharacter::Neutral, scale));
    }
    Theme::change(mode, None, cx);
    use_bundled_faces(cx);
    for handle in cx.windows() {
        handle.update(cx, |_, window, _| window.refresh()).ok();
    }
}

/// Point the theme's UI and mono families at faces the bundle carries.
fn use_bundled_faces(cx: &mut App) {
    eidola_gui_common::theme::set_font_scale(font_scale(cx), cx);
    eidola_gui_common::theme::snapshot_ring_colors(cx);
    let theme = Theme::global_mut(cx);
    theme.font_family = UI_FAMILY.into();
    theme.mono_font_family = MONO_FAMILY.into();
}

/// Once a minute, re-apply when the resolved pair crossed a slot boundary.
/// App-lifetime, so detached: nothing ever cancels it.
pub fn start_clock(cx: &mut App) {
    cx.spawn(async move |cx| {
        loop {
            cx.background_executor()
                .timer(Duration::from_secs(60))
                .await;
            cx.update(|cx| {
                let state = cx.global::<ThemeState>();
                let settings = state.settings;
                let applied = state.applied;
                let dark = ThemeMode::from(cx.window_appearance()).is_dark();
                if applied != Some(resolve(settings, dark, local_minutes(), DayPhases::Clock)) {
                    apply(None, cx);
                }
            });
        }
    })
    .detach();
}

/// Follow the device's light/dark switch live (it reaches the webview as
/// `prefers-color-scheme`). Only `system` acts on it; [`apply`] decides.
pub fn observe_window_appearance(window: &mut Window) {
    window
        .observe_window_appearance(|window, cx| apply(Some(window), cx))
        .detach();
}

/// The type-scale factor in force: the app's setting and the device's.
pub fn font_scale(cx: &App) -> f32 {
    cx.try_global::<ThemeState>()
        .map(|s| combined_scale(s.settings.font_scale, s.system_text))
        .unwrap_or(eidola_app_core::config::FONT_SCALE_DEFAULT)
}

/// Prose for the mobile account and onboarding screens, including their
/// document readers and text fields. The shared SpaceView supplies its own
/// post and draft typography from `eidola-gui-common`.
///
/// These compact screens use a gentler heading ramp (h1 1.5×,
/// h2 1.3×, h3 1.15×, h4–h6 1.05× the body, against the desktop's 2.5× / 1.75×
/// / 1.25× / 1.125×), so a heading does not take the screen from the words
/// beneath it. Size still carries the hierarchy, at the desktop's uniform
/// Medium weight.
pub fn prose_style(cx: &App) -> MarkdownStyle {
    let mut style =
        eidola_theme::prose::prose_style(cx, font_scale(cx)).heading_font_size(|level, base| {
            match level {
                1 => base * 1.5,
                2 => base * 1.3,
                3 => base * 1.15,
                _ => base * 1.05,
            }
        });
    style.mono_font_family = MONO_FAMILY.into();
    style.inline_code_font_family = MONO_FAMILY.into();
    style.alert_titles = eidola_gui_common::editor_words::alert_titles(cx);
    style
}

/// Minutes since local midnight: the browser's clock on wasm32; natively
/// (tests) UTC, which only has to be a time of day.
fn local_minutes() -> f32 {
    #[cfg(target_family = "wasm")]
    {
        let now = js_sys::Date::new_0();
        (now.get_hours() * 60 + now.get_minutes()) as f32
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        ((secs % 86_400) / 60) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_devices_text_size_is_a_factor_in_range() {
        assert_eq!(system_text_factor(17.), 1.);
        // Android at 1.3, as its WebView reports it.
        assert!((system_text_factor(22.1) - 1.3).abs() < 1e-3);
        // iOS's smallest and its largest accessibility size.
        assert!((system_text_factor(14.) - 0.8235).abs() < 1e-3);
        assert_eq!(system_text_factor(53.), FONT_SCALE_MAX);
        for not_a_size in [0., -1., f32::NAN, f32::INFINITY] {
            assert_eq!(system_text_factor(not_a_size), 1.);
        }
    }

    #[test]
    fn the_two_settings_multiply_within_range() {
        assert_eq!(combined_scale(1.25, 1.), 1.25);
        assert!((combined_scale(1.25, 1.3) - 1.625).abs() < 1e-3);
        assert_eq!(combined_scale(1.5, 1.5), FONT_SCALE_MAX);
        assert_eq!(combined_scale(0.8, 0.8), FONT_SCALE_MIN);
    }
}
