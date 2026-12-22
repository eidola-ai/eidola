//! The system's "Reduce motion" setting, as gpui's own flag
//! ([`App::reduce_motion`]): the page glides, the onboarding snap and gpui's
//! animations all read that one.
//!
//! macOS only. gpui reads neither desktop's setting, and on Linux it is spread
//! over portals and desktop-specific stores, so animations run there.

use gpui::App;
use gpui_component::Root;

/// Take the setting now, and again whenever a window comes to the front: it is
/// changed in another app, so the reader is always coming back from there.
pub fn follow_system(cx: &mut App) {
    read_setting(cx);
    cx.observe_new(|_: &mut Root, window, cx| {
        if let Some(window) = window {
            cx.observe_window_activation(window, |_, _, cx| read_setting(cx))
                .detach();
        }
    })
    .detach();
}

fn read_setting(cx: &mut App) {
    #[cfg(target_os = "macos")]
    {
        let reduce =
            objc2_app_kit::NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion();
        if cx.reduce_motion() != reduce {
            cx.set_reduce_motion(reduce);
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = cx;
}
