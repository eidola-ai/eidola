//! The desktop's reduced-motion setting, for [`eidola_gui_common::motion`].

use gpui::App;
use tokio::sync::watch;

/// Follow the system's setting for the life of the process.
pub fn install(cx: &mut App) {
    eidola_gui_common::motion::follow(watch_system(cx), cx);
}

/// System Settings → Accessibility → Display → Reduce motion.
#[cfg(target_os = "macos")]
fn watch_system(_: &App) -> watch::Receiver<bool> {
    use objc2_app_kit::{NSWorkspace, NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification};

    let workspace = NSWorkspace::sharedWorkspace();
    let (tx, rx) = watch::channel(workspace.accessibilityDisplayShouldReduceMotion());
    let on_change = block2::RcBlock::new(move |_| {
        tx.send_replace(NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion());
    });
    // SAFETY: the name is AppKit's constant, no object is filtered on, and the
    // block owns everything it uses, which is `Send`. The center keeps the
    // observer until it is removed, and it never is.
    unsafe {
        workspace
            .notificationCenter()
            .addObserverForName_object_queue_usingBlock(
                Some(NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification),
                None,
                None,
                &on_change,
            );
    }
    rx
}

/// The desktop portal's `reduced-motion`, or GNOME's "Animations" switch on a
/// desktop whose portal has no such setting. No portal means no preference.
#[cfg(target_os = "linux")]
fn watch_system(cx: &App) -> watch::Receiver<bool> {
    use ashpd::desktop::settings::{ReducedMotion, Settings};
    use futures::StreamExt as _;

    const GNOME: (&str, &str) = ("org.gnome.desktop.interface", "enable-animations");

    let (tx, rx) = watch::channel(false);
    cx.background_executor()
        .spawn(async move {
            let Ok(settings) = Settings::new().await else {
                return;
            };
            if let Ok(motion) = settings.reduced_motion().await {
                tx.send_replace(motion == ReducedMotion::ReducedMotion);
                if let Ok(mut changes) = settings.receive_reduced_motion_changed().await {
                    while let Some(motion) = changes.next().await {
                        tx.send_replace(motion == ReducedMotion::ReducedMotion);
                    }
                }
            } else if let Ok(animations) = settings.read::<bool>(GNOME.0, GNOME.1).await {
                tx.send_replace(!animations);
                if let Ok(mut changes) = settings
                    .receive_setting_changed_with_args::<bool>(GNOME.0, GNOME.1)
                    .await
                {
                    while let Some(animations) = changes.next().await {
                        if let Ok(animations) = animations {
                            tx.send_replace(!animations);
                        }
                    }
                }
            }
        })
        .detach();
    rx
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn watch_system(_: &App) -> watch::Receiver<bool> {
    watch::channel(false).1
}
