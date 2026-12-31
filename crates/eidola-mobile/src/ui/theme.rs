//! What the shared theme driver (`eidola_gui_common::theme`) is told on the
//! phone.
//!
//! **The clock has no sun.** The desktop app finds it from the timezone's tzdb
//! coordinates, which a webview cannot read, so here the schedule runs on the
//! fixed clock ([`DayPhases::Clock`]: sunrise 06:00, sunset 18:00), as the
//! desktop app's does in a zone without coordinates.
//!
//! **The faces are the bundle's own.** gpui's web text system shapes only
//! fonts loaded into it (the browser's system fonts are reached only by the canvas fallback, for emoji and CJK), so the desktop's system UI
//! font and its Menlo/Courier code faces do not exist here, and naming one
//! that does not resolve is a panic. The chrome is therefore set in the prose
//! face, Newsreader ([`UI_FAMILY`]), and code in KaTeX Typewriter
//! ([`MONO_FAMILY`]), which the markdown editor already embeds for math.
//!
//! **Text is sized by two settings at once**: the app's own (Appearance ▸ Text
//! size, the profile's `font_scale`) times the device's, which the page
//! measures ([`set_system_text_size`]) and nothing stores.

use eidola_app_core::config::{FONT_SCALE_MAX, FONT_SCALE_MIN};
use eidola_gui_common::theme::{DayPhases, Faces, ThemeHost};
use gpui::App;
use gpui_markdown_editor::MarkdownStyle;

pub use eidola_gui_common::theme::{font_scale, observe_window_appearance, wire_config};

/// The chrome's face: the bundle's Newsreader (see the module docs).
pub const UI_FAMILY: &str = eidola_theme::FONT_FAMILY;
/// The code face: KaTeX Typewriter, embedded with the editor's math fonts.
pub const MONO_FAMILY: &str = "KaTeX_Typewriter";

/// What the page's text sample measures at the device's default text size:
/// iOS's body text, and the size the sample is given elsewhere.
const SYSTEM_TEXT_SIZE_DEFAULT: f32 = 17.;

/// Load the faces and apply the neutral palettes under the webview's
/// appearance. After `gpui_component::init`.
pub fn install(cx: &mut App) {
    if let Err(e) = gpui_markdown_editor::math::register_katex_fonts(cx.text_system()) {
        log::error!("failed to register the KaTeX fonts: {e}");
    }
    let installed = eidola_gui_common::theme::install(
        ThemeHost {
            now: |_, _| (local_minutes(), DayPhases::Clock),
            faces: Some(Faces {
                ui: UI_FAMILY,
                mono: MONO_FAMILY,
            }),
        },
        cx,
    );
    if let Err(e) = installed {
        log::error!("failed to register the Newsreader fonts: {e}");
    }
}

/// The device's text size, as the page's sample measures it in px.
pub fn set_system_text_size(size: f32, cx: &mut App) {
    eidola_gui_common::theme::set_text_factor(system_text_factor(size), cx);
}

/// `size` against the default, kept to the range the app's own setting has. A
/// size that is no size leaves text as it is.
fn system_text_factor(size: f32) -> f32 {
    if !size.is_finite() || size <= 0. {
        return 1.;
    }
    (size / SYSTEM_TEXT_SIZE_DEFAULT).clamp(FONT_SCALE_MIN, FONT_SCALE_MAX)
}

/// Show a palette whatever the settings and clock say: the development
/// bundle's switch for screenshots.
#[cfg(feature = "dev")]
pub fn apply_fixed(mode: gpui_component::ThemeMode, cx: &mut App) {
    let neutral = eidola_app_core::config::LightCharacter::Neutral;
    eidola_gui_common::theme::apply_fixed(mode, neutral, cx);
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
}
