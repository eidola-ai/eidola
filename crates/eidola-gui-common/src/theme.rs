//! The theme driver every host runs, and the typography views read from it.
//!
//! `eidola-theme` holds the look: palettes, faces, and the pure schedule that
//! picks a palette ([`resolve`]). This module holds the one that is on screen.
//! A host calls [`install`] once with what only it knows (a [`ThemeHost`]),
//! which applies the *neutral* palettes, so tests and the UI driver stay
//! deterministic. An app then calls [`wire_config`], which follows the
//! profile's settings and starts the clock; a host without a `ConfigStore`
//! (the notepad) calls [`set_settings`] and [`start_clock`] itself. Everything
//! that changes the theme goes through [`apply`], bar the QA seam
//! [`apply_fixed`].

use std::rc::Rc;
use std::time::Duration;

use eidola_app_core::config::{
    AppearanceSetting, FONT_SCALE_DEFAULT, FONT_SCALE_MAX, FONT_SCALE_MIN, LightCharacter,
    TimeOfDayTint,
};
pub use eidola_theme::{DayPhases, ThemeSettings};
use eidola_theme::{circadian_day, circadian_night, resolve};
use gpui::{App, AsyncApp, Entity, Global, SharedString, Window, WindowAppearance};
use gpui_component::{Theme, ThemeMode};

use crate::stores::ConfigStore;

/// What the driver needs of its host.
#[derive(Clone, Copy)]
pub struct ThemeHost {
    /// Minutes since local midnight, and where today's day and night fall. The
    /// flag says whether anything will read the second: a host whose answer
    /// costs a file read answers [`DayPhases::Clock`] when nothing will.
    pub now: fn(sun: bool, cx: &mut App) -> (f32, DayPhases),
    /// The faces to set the chrome and code in, on a platform whose own fonts
    /// cannot be named. `None` leaves the theme's.
    pub faces: Option<Faces>,
}

#[derive(Clone, Copy)]
pub struct Faces {
    pub ui: &'static str,
    pub mono: &'static str,
}

struct ThemeState {
    host: ThemeHost,
    settings: ThemeSettings,
    /// The device's own text size as a factor, 1 at its default
    /// ([`set_text_factor`]).
    text_factor: f32,
    /// The (mode, character) pair on screen, which the clock compares against.
    applied: Option<(ThemeMode, LightCharacter)>,
    /// The native window appearance last forced on the app ([`sync_chrome`]),
    /// `None` while the windows follow the OS.
    chrome: Option<WindowAppearance>,
}

impl Global for ThemeState {}

/// Load the faces and apply the neutral palettes under the system appearance.
/// Call once, after `gpui_component::init`. The error is the prose faces'
/// registration, for the host to report: the theme is installed all the same,
/// with prose in the system UI font.
pub fn install(host: ThemeHost, cx: &mut App) -> gpui::Result<()> {
    let faces = eidola_theme::load_fonts(cx);
    if let Some(faces) = host.faces {
        set_prose_monospace(faces.mono.into(), cx);
    }
    // Every post body, a model's reply included, is a `MarkdownEditor`, so
    // `![alt](url)` in text the reader did not write would otherwise choose a
    // fetch from any host or a read of any local path. Only the app's own
    // assets resolve; everything else shows its markdown. Set here because
    // every context runs `install`. A host that renders files the reader
    // opened (the notepad) sets `Any` after this call.
    cx.set_global(gpui_markdown_editor::image::ImageSources::EmbeddedOnly);
    if !cx.has_global::<ThemeState>() {
        cx.set_global(ThemeState {
            host,
            settings: ThemeSettings {
                appearance: AppearanceSetting::System,
                tint: TimeOfDayTint::Off,
                character: LightCharacter::Neutral,
                font_scale: FONT_SCALE_DEFAULT,
            },
            text_factor: 1.,
            applied: None,
            chrome: None,
        });
    }
    apply(None, cx);
    faces
}

/// Follow the profile's settings, now and at every change of them, and start
/// the clock. Called once per app; the observation is app-lifetime, so
/// detached.
pub fn wire_config(config: &Entity<ConfigStore>, cx: &mut App) {
    let follow = |config: Entity<ConfigStore>, cx: &mut App| {
        let settings = config.read(cx).state().map(|s| ThemeSettings {
            appearance: s.appearance,
            tint: s.time_of_day_tint,
            character: s.light_character,
            font_scale: s.font_scale,
        });
        if let Some(settings) = settings {
            set_settings(settings, cx);
        }
    };
    follow(config.clone(), cx);
    cx.observe(config, follow).detach();
    start_clock(cx);
}

/// The settings the theme is resolved from.
pub fn settings(cx: &App) -> ThemeSettings {
    cx.global::<ThemeState>().settings
}

/// Install new settings, and re-apply if they changed.
pub fn set_settings(settings: ThemeSettings, cx: &mut App) {
    let state = cx.global_mut::<ThemeState>();
    if state.settings != settings {
        state.settings = settings;
        apply(None, cx);
    }
}

/// Scale text by the device's own text size as well as the app's setting.
pub fn set_text_factor(factor: f32, cx: &mut App) {
    let state = cx.global_mut::<ThemeState>();
    if state.text_factor != factor {
        state.text_factor = factor;
        apply(None, cx);
    }
}

/// The app's text size and the device's together, kept to the range every
/// screen is laid out for.
fn combined_scale(own: f32, device: f32) -> f32 {
    (own * device).clamp(FONT_SCALE_MIN, FONT_SCALE_MAX)
}

/// Once a minute, re-apply if the resolved pair moved to a new slot. Called
/// once per process; app-lifetime, so detached.
pub fn start_clock(cx: &mut App) {
    cx.spawn(async move |cx: &mut AsyncApp| {
        loop {
            cx.background_executor()
                .timer(Duration::from_secs(60))
                .await;
            cx.update(|cx| {
                let system_is_dark = ThemeMode::from(cx.window_appearance()).is_dark();
                let now = resolved(system_is_dark, cx);
                if cx.global::<ThemeState>().applied != Some(now) {
                    apply(None, cx);
                }
            });
        }
    })
    .detach();
}

/// The pair the settings call for at this moment.
fn resolved(system_is_dark: bool, cx: &mut App) -> (ThemeMode, LightCharacter) {
    let state = cx.global::<ThemeState>();
    let (now, settings) = (state.host.now, state.settings);
    let sun = settings.tint == TimeOfDayTint::On || settings.appearance == AppearanceSetting::Auto;
    let (minutes, phases) = now(sun, cx);
    resolve(settings, system_is_dark, minutes, phases)
}

/// Resolve the settings against the clock and the OS appearance, and put the
/// result on screen. The one path the theme changes through.
pub fn apply(window: Option<&mut Window>, cx: &mut App) {
    let follows_system = settings(cx).appearance == AppearanceSetting::System;
    // The OS appearance is an input here, so any override has to be gone
    // before it is read: it is what the OS would be reported as.
    if follows_system {
        sync_chrome(None, cx);
    }
    let system_is_dark = ThemeMode::from(
        window
            .as_ref()
            .map(|w| w.appearance())
            .unwrap_or_else(|| cx.window_appearance()),
    )
    .is_dark();
    let (mode, character) = resolved(system_is_dark, cx);
    if !follows_system {
        sync_chrome(Some(mode), cx);
    }
    show(mode, character, window, cx);
    cx.global_mut::<ThemeState>().applied = Some((mode, character));
}

/// Show one (mode, character) pair, whatever the settings and the clock say:
/// for the UI driver, screenshots, and tests that want to see a tint. The text
/// size stays in force.
pub fn apply_fixed(mode: ThemeMode, character: LightCharacter, cx: &mut App) {
    sync_chrome(Some(mode), cx);
    show(mode, character, None, cx);
}

/// Install the pair's palettes and faces, and refresh every window.
fn show(mode: ThemeMode, character: LightCharacter, window: Option<&mut Window>, cx: &mut App) {
    let state = cx.global::<ThemeState>();
    let scale = combined_scale(state.settings.font_scale, state.text_factor);
    let faces = state.host.faces;
    cx.set_global(FontScale(scale));
    {
        let theme = Theme::global_mut(cx);
        theme.light_theme = Rc::new(circadian_day(character, scale));
        theme.dark_theme = Rc::new(circadian_night(character, scale));
    }
    Theme::change(mode, window, cx);
    if let Some(faces) = faces {
        let theme = Theme::global_mut(cx);
        theme.font_family = faces.ui.into();
        theme.mono_font_family = faces.mono.into();
    }
    snapshot_ring_colors(cx);
    // An update of the window this was dispatched in fails harmlessly:
    // `Theme::change` refreshed it.
    for handle in cx.windows() {
        handle.update(cx, |_, window, _| window.refresh()).ok();
    }
}

/// Make the native window chrome (the traffic lights, the window border)
/// match the palette on screen. AppKit draws them from the app's
/// `NSAppearance`; elsewhere this does nothing.
///
/// `None` lets the windows follow the OS, which `system` needs to hear of a
/// change at all: a forced appearance stops windows reporting one. Every other
/// setting ignores the OS, so it can force the resolved mode. Only a change is
/// sent.
fn sync_chrome(mode: Option<ThemeMode>, cx: &mut App) {
    let wanted = mode.map(|m| {
        if m.is_dark() {
            WindowAppearance::Dark
        } else {
            WindowAppearance::Light
        }
    });
    if cx.global::<ThemeState>().chrome != wanted {
        cx.global_mut::<ThemeState>().chrome = wanted;
        cx.set_window_appearance(wanted);
    }
}

/// Test seam: the native window appearance forced on the app, or `None` while
/// windows follow the OS. The platform half does nothing under test.
#[doc(hidden)]
pub fn chrome_override_for_test(cx: &App) -> Option<WindowAppearance> {
    cx.global::<ThemeState>().chrome
}

/// Follow the system's Light/Dark switch live. Call from the `open_window`
/// builder of each window. Goes through [`apply`], so a pinned appearance
/// ignores it.
///
/// **On Linux the change is applied by a spawned task, not inline.** gpui
/// delivers it from inside the desktop portal's event callback, which holds the
/// Wayland client's `RefCell`. Applying the theme there marks windows dirty,
/// the surrounding `update` repaints them synchronously, and the glyph path
/// borrows the same cell: a panic at startup on GNOME, which sends its colour
/// scheme at every launch. `cx.defer` is not enough, since deferred callbacks
/// run in the same flush. macOS and the browser have no such reentrancy.
pub fn observe_window_appearance(window: &mut Window) {
    window
        .observe_window_appearance(|window, cx| {
            #[cfg(any(target_os = "macos", target_family = "wasm"))]
            apply(Some(window), cx);

            #[cfg(not(any(target_os = "macos", target_family = "wasm")))]
            {
                let handle = window.window_handle();
                cx.spawn(async move |cx| {
                    handle
                        .update(cx, |_, window, cx| apply(Some(window), cx))
                        .ok();
                })
                .detach();
            }
        })
        .detach();
}

/// Snapshot the focus ring's two colors out of the palette that was just
/// installed, so `probe_inner` — which has no `App` to ask — can build the
/// ring. The ring is the
/// palette's own accent (`ring`: a muted blue-grey by day, the brand's warm
/// orange by night) at the day/night alpha; the spacer is the paper it sits on.
fn snapshot_ring_colors(cx: &App) {
    let theme = gpui_component::Theme::global(cx);
    let alpha = if theme.is_dark() {
        crate::focus::RING_ALPHA_NIGHT
    } else {
        crate::focus::RING_ALPHA_DAY
    };
    crate::focus::set_ring_colors(crate::focus::RingColors {
        ring: gpui::Hsla {
            a: alpha,
            ..theme.ring
        },
        paper: theme.background,
    });
}

/// The type-scale factor in force (the app's setting and the device's) (`1.0` when the
/// theme hasn't been installed yet, e.g. a bare test `App`). Read by the prose
/// surface ([`crate::space_view::prose_style`]) — the one place the type ramp
/// is spelled in absolute pixels rather than `rems()`, so it doesn't ride the
/// scaled `rem_size` automatically and must multiply the factor itself.
pub fn font_scale(cx: &App) -> f32 {
    cx.try_global::<FontScale>()
        .map_or(eidola_app_core::config::FONT_SCALE_DEFAULT, |s| s.0)
}

struct FontScale(f32);
impl gpui::Global for FontScale {}

/// Vertical padding for a single-line gpui-component `Input`, in rems so it
/// follows the type scale. The widget's default (8px a side inside a 2rem
/// frame) leaves less room than its 1.25rem line at our font sizes, and the
/// line is centered and clipped to that room, which cuts off descenders. A
/// quarter rem a side keeps the frame height and gives the line its full
/// height. Applied at every `Input` site.
pub const INPUT_PY: gpui::Rems = gpui::Rems(0.25);

/// The ground of a failure card that floats over the page: the paper with a
/// breath of the danger colour in it, opaque so that no text shows through.
/// Its words are `foreground`; the danger colour itself is too dim on it at
/// night.
pub fn danger_ground(theme: &gpui_component::Theme) -> gpui::Hsla {
    theme.background.blend(theme.danger.opacity(0.1))
}

/// The label of a default-size (Medium) gpui-component `Button`, at the 1rem
/// the app's buttons are designed at. The component sets a Medium button's
/// content to 0.875rem, which a `text_base()` on the button cannot reach, so
/// the label goes in as its own child instead of through `Button::label`.
pub fn button_label(label: impl Into<SharedString>) -> impl gpui::IntoElement {
    use gpui::{ParentElement as _, Styled as _};
    gpui::div()
        .min_w_0()
        .whitespace_nowrap()
        .text_ellipsis()
        .text_base()
        .child(label.into())
}

struct ProseMonospace(SharedString);
impl gpui::Global for ProseMonospace {}
fn set_prose_monospace(family: SharedString, cx: &mut App) {
    cx.set_global(ProseMonospace(family));
}
/// The code face prose is set in, where the host supplies one.
pub fn prose_monospace(cx: &App) -> Option<SharedString> {
    cx.try_global::<ProseMonospace>().map(|f| f.0.clone())
}

/// Web's embedded Newsreader face has no disclosure triangles. Use the
/// bundled chevrons there; native hosts keep their existing text and metrics.
pub fn disclosure(expanded: bool) -> gpui::AnyElement {
    use gpui::IntoElement as _;
    #[cfg(target_arch = "wasm32")]
    {
        use gpui::Styled as _;
        gpui_component::Icon::new(if expanded {
            gpui_component::IconName::ChevronDown
        } else {
            gpui_component::IconName::ChevronRight
        })
        .size(gpui::px(12.))
        .into_any_element()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        (if expanded { "▾" } else { "▸" }).into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host() -> ThemeHost {
        ThemeHost {
            now: |_, _| (12. * 60., DayPhases::Clock),
            faces: None,
        }
    }

    /// Every post body renders text the reader did not write, so the theme
    /// every host installs must leave only the app's own assets resolvable as
    /// images.
    #[gpui::test]
    fn install_admits_only_the_apps_own_images(cx: &mut gpui::TestAppContext) {
        use gpui_markdown_editor::image::ImageSources;
        cx.update(|cx| {
            gpui_component::init(cx);
            install(host(), cx).unwrap();
            assert_eq!(*cx.global::<ImageSources>(), ImageSources::EmbeddedOnly);
        });
    }

    #[gpui::test]
    fn the_apps_text_size_and_the_devices_multiply_within_range(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            gpui_component::init(cx);
            install(host(), cx).unwrap();
            let mut scale = |own: f32, device: f32| {
                let settings = ThemeSettings {
                    font_scale: own,
                    ..settings(cx)
                };
                set_settings(settings, cx);
                set_text_factor(device, cx);
                font_scale(cx)
            };
            assert_eq!(scale(1.25, 1.), 1.25);
            assert!((scale(1.25, 1.3) - 1.625).abs() < 1e-3);
            assert_eq!(scale(1.5, 1.5), FONT_SCALE_MAX);
            assert_eq!(scale(0.8, 0.8), FONT_SCALE_MIN);
        });
    }

    fn contrast(a: gpui::Hsla, b: gpui::Hsla) -> f32 {
        let luminance = |color: gpui::Hsla| {
            let c = color.to_rgb();
            let linear = |v: f32| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * linear(c.r) + 0.7152 * linear(c.g) + 0.0722 * linear(c.b)
        };
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    /// The cards, strips and panels that float over a conversation.
    #[gpui::test]
    fn floating_surfaces_are_opaque_and_legible_in_every_palette(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            gpui_component::init(cx);
            for character in [
                LightCharacter::Cool,
                LightCharacter::Neutral,
                LightCharacter::Warm,
            ] {
                for config in [circadian_day(character, 1.), circadian_night(character, 1.)] {
                    let name = config.name.clone();
                    Theme::global_mut(cx).apply_config(&std::rc::Rc::new(config));
                    let theme = Theme::global(cx);
                    for (ground, words) in [
                        (danger_ground(theme), theme.foreground),
                        (danger_ground(theme), theme.muted_foreground),
                        (theme.muted, theme.muted_foreground),
                        (theme.background, theme.muted_foreground),
                        (theme.popover, theme.muted_foreground),
                        (theme.popover, theme.foreground),
                    ] {
                        assert_eq!(ground.a, 1., "{name}");
                        let contrast = contrast(ground, words);
                        assert!(contrast >= 4.5, "{name}: {contrast} on {ground:?}");
                    }
                }
            }
        });
    }
}
