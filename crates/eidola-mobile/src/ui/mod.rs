//! The phone interface, on gpui: one window, a stack of screens over the
//! Library, the desktop app's look and voice adapted to a phone.
//!
//! - [`app`]: boot, the screen stack ([`nav`]), the frame that avoids the
//!   notch and keyboard, and the bundle's confirmation after its first frame.
//! - [`stores`]: the shared GUI's Library/Space entities, together with
//!   mobile [`account_store`] and [`update_store`] services.
//! - [`host`]: what the interface asks of the shell and the page.
//! - [`library`], [`conversation_view`]: navigation around the shared SpaceView.
//! - [`onboarding`], [`settings`], [`account_view`], [`purchase`],
//!   [`appearance`], [`updates_view`], [`about`]: the first run, and
//!   everything else a reader needs; [`widgets`] their shared pieces.
//! - [`shell_copy`]: what a failed shell call says to the reader.
//! - [`theme`], [`i18n`]: the shared Circadian look and the compile-time
//!   locales, wired to this app.
//!
//! What a screen reader is told is annotated with the shared
//! [`Probe`](eidola_gui_common::probe::Probe): a role, a localized name, and a
//! stable probe name. gpui's web backend mirrors the resulting tree into the
//! page as invisible elements over the canvas, which is what VoiceOver and
//! TalkBack read. In a development bundle (feature `dev`) the probe name is
//! also its element's `id`, by which the UI tests find it; a release bundle
//! carries no names.
//!
//! The interface is target-independent; only its entry point (`crate::web`)
//! is wasm32.

pub mod about;
pub mod account_store;
pub mod account_view;
pub mod app;
pub mod appearance;
pub mod conversation_view;
pub mod host;
pub mod i18n;
pub mod library;
pub mod loadable;
pub mod nav;
pub mod onboarding;
pub mod purchase;
pub mod settings;
pub mod shell_copy;
pub mod stores;
pub mod theme;
pub mod update_store;
pub mod updates_view;
pub mod widgets;

use gpui::{App, AppContext as _, Pixels, SharedString, WindowOptions, px};

use i18n::fmt;

/// Side margin of the reading column and the screens' chrome.
pub const GUTTER: Pixels = px(20.);
/// A screen's header bar.
pub const HEADER_HEIGHT: Pixels = px(52.);
/// The smallest touch target. A CSS pixel is one iOS point and one Android dp:
/// Apple asks for 44, Android for 48.
pub const TOUCH: Pixels = px(48.);

// The icons the interface draws, embedded: the web build of the icon crate
// would otherwise fetch them from a CDN, and the shell allows no other origin.
gpui_kit_assets::icon_assets!(
    pub Icons,
    [
        Check,
        ChevronDown,
        ChevronLeft,
        ChevronRight,
        Close,
        Eye,
        EyeOff,
        Minus,
        Plus,
        Settings,
        SquarePen
    ]
);

/// Initialise the libraries, the theme and the source locale. Before the
/// window opens.
pub fn init(cx: &mut App) {
    #[cfg(feature = "dev")]
    eidola_gui_common::probe::set_probes_enabled(true);
    gpui_component::init(cx);
    gpui_markdown_editor::init(cx);
    theme::install(cx);
    widgets::install_screen_focus(cx);
    use eidola_gui_common::actions::{FindInSpace, ToggleInspector};
    use gpui_markdown_editor::secondary_key_binding;
    cx.bind_keys([
        gpui::KeyBinding::new(
            "cmd-alt-i",
            gpui::Unbind("inspector::ToggleInspector".into()),
            None,
        ),
        gpui::KeyBinding::new(
            "ctrl-shift-i",
            gpui::Unbind("inspector::ToggleInspector".into()),
            None,
        ),
        secondary_key_binding("secondary-alt-i", ToggleInspector, None, cx),
        secondary_key_binding("secondary-f", FindInSpace, None, cx),
    ]);
}

/// Open the app's window over `boot`.
pub fn open_window(boot: app::Boot, preferred_languages: Vec<String>, cx: &mut App) {
    let opening = cx.open_window(WindowOptions::default(), move |window, cx| {
        theme::observe_window_appearance(window);
        let view = cx.new(|cx| app::AppView::new(boot, preferred_languages, window, cx));
        cx.new(|cx| gpui_component::Root::new(view, window, cx))
    });
    // The app's only window, opened once at launch: the opening has no owner
    // to outlive, and dropping it would cancel the window.
    cx.spawn(async move |_| {
        if let Err(e) = opening.await {
            log::error!("failed to open the window: {e}");
        }
    })
    .detach();
}

/// A length in the screens' type scale: `size` at 100%, scaled by the reader's
/// text size, the app's setting and the device's. For text and its line height; targets
/// and icons keep their size.
pub fn scaled(cx: &App, size: f32) -> Pixels {
    px(size * theme::font_scale(cx))
}

/// When a conversation was last active, in the reader's local time and
/// language: the time of day for today, else the date.
pub fn fmt_when(cx: &App, ms: i64) -> SharedString {
    fmt_when_at(cx, local(ms), local(now_ms()))
}

fn fmt_when_at(cx: &App, at: fmt::DateTime, now: fmt::DateTime) -> SharedString {
    if at.date == now.date {
        fmt::time(cx, at, fmt::Clock::Minutes).into()
    } else {
        fmt::date(cx, at.date).into()
    }
}

/// A unix-millis time on the reader's own clock: the browser's timezone on
/// wasm32, UTC natively.
fn local(ms: i64) -> fmt::DateTime {
    #[cfg(target_family = "wasm")]
    {
        let date = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms as f64));
        // Minutes to add to local time to reach UTC, so negative east of it.
        let offset_secs = -(date.get_timezone_offset() * 60.0) as i32;
        fmt::DateTime::at_offset(ms, offset_secs)
    }
    #[cfg(not(target_family = "wasm"))]
    {
        fmt::DateTime::utc(ms)
    }
}

/// Unix milliseconds, using the browser clock on wasm (std's clock cannot run there).
pub(crate) fn now_ms() -> i64 {
    #[cfg(target_family = "wasm")]
    {
        js_sys::Date::now() as i64
    }
    #[cfg(not(target_family = "wasm"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[gpui::test]
    fn a_time_reads_as_the_language_writes_it(cx: &mut gpui::TestAppContext) {
        cx.update(|cx| {
            // 2027-06-01 21:05 UTC.
            let at = fmt::DateTime::utc(1_811_883_900_000);
            let next_day = fmt::DateTime::utc(1_811_883_900_000 + 86_400_000);
            for (tag, today, earlier) in [
                ("en", "9:05 PM", "Jun 1, 2027"),
                ("fr", "21:05", "1 juin 2027"),
            ] {
                i18n::apply(tag, cx);
                assert_eq!(fmt_when_at(cx, at, at), today);
                assert_eq!(fmt_when_at(cx, at, next_day), earlier);
            }
        });
    }
}
