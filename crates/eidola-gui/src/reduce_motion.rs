//! The system's "Reduce motion" setting, as gpui's own flag
//! ([`App::reduce_motion`]): the page glides, the onboarding snap and gpui's
//! animations all read that one.
//!
//! gpui reads neither desktop's setting. macOS answers a call; on Linux the
//! settings portal does, and says when the setting changes.

use gpui::App;

/// Take the setting now and keep it current.
pub fn follow_system(cx: &mut App) {
    #[cfg(target_os = "macos")]
    macos::follow(cx);
    #[cfg(target_os = "linux")]
    linux::follow(cx);
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let _ = cx;
}

#[cfg(target_os = "macos")]
mod macos {
    use gpui::App;
    use gpui_component::Root;
    use objc2_app_kit::NSWorkspace;

    /// Read now, and again whenever a window comes to the front: the setting is
    /// changed in another app, so the reader is always coming back from there.
    pub fn follow(cx: &mut App) {
        read(cx);
        cx.observe_new(|_: &mut Root, window, cx| {
            if let Some(window) = window {
                cx.observe_window_activation(window, |_, _, cx| read(cx))
                    .detach();
            }
        })
        .detach();
    }

    fn read(cx: &mut App) {
        cx.set_reduce_motion(
            NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion(),
        );
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use ashpd::desktop::settings::{
        APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY, ReducedMotion, Settings,
    };
    use futures_util::StreamExt as _;
    use gpui::{App, AsyncApp};

    /// GNOME's own switch, which its portal passes on.
    const GNOME: (&str, &str) = ("org.gnome.desktop.interface", "enable-animations");

    /// Runs for the life of the app. A desktop with no settings portal leaves
    /// the flag alone, and animations run.
    pub fn follow(cx: &mut App) {
        cx.spawn(async move |cx| {
            if let Err(error) = listen(cx).await {
                eprintln!("[eidola] the desktop's motion setting is not available: {error}");
            }
        })
        .detach();
    }

    async fn listen(cx: &mut AsyncApp) -> ashpd::Result<()> {
        let settings = Settings::new().await?;
        // Subscribed before the first read, so no change falls between them.
        let mut changes = settings.receive_setting_changed().await?;
        apply(&settings, cx).await;
        while let Some(change) = changes.next().await {
            let key = (change.namespace(), change.key());
            if key == (APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY) || key == GNOME {
                apply(&settings, cx).await;
            }
        }
        Ok(())
    }

    /// Either setting asking for less motion is enough: a desktop has one or
    /// the other, or keeps the two together.
    async fn apply(settings: &Settings, cx: &mut AsyncApp) {
        let preferred = settings.reduced_motion().await.ok();
        let animated = settings.read::<bool>(GNOME.0, GNOME.1).await.ok();
        if preferred.is_none() && animated.is_none() {
            return;
        }
        let reduce = preferred == Some(ReducedMotion::ReducedMotion) || animated == Some(false);
        cx.update(|cx| cx.set_reduce_motion(reduce));
    }
}
