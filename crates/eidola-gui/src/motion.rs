//! The desktop's reduced-motion setting.
//!
//! gpui's own animations and the conversation's glides ask
//! `App::reduce_motion`, and gpui has no platform code that sets it.

use gpui::App;
use tokio::sync::watch;

/// Follow the system's setting for the life of the process.
pub fn install(cx: &mut App) {
    follow(watch_system(cx), cx);
}

/// Keep `App::reduce_motion` at what `setting` holds, from now on.
fn follow(mut setting: watch::Receiver<bool>, cx: &mut App) {
    cx.set_reduce_motion(*setting.borrow_and_update());
    cx.spawn(async move |cx| {
        while setting.changed().await.is_ok() {
            let reduce = *setting.borrow_and_update();
            cx.update(|cx| cx.set_reduce_motion(reduce));
        }
    })
    .detach();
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

#[cfg(test)]
mod tests {
    #[gpui::test]
    fn the_setting_is_followed_from_the_first_value(cx: &mut gpui::TestAppContext) {
        let (tx, rx) = tokio::sync::watch::channel(true);
        cx.update(|cx| super::follow(rx, cx));
        assert!(cx.update(|cx| cx.reduce_motion()));
        tx.send_replace(false);
        cx.run_until_parked();
        assert!(!cx.update(|cx| cx.reduce_motion()));
        tx.send_replace(true);
        cx.run_until_parked();
        assert!(cx.update(|cx| cx.reduce_motion()));
    }
}
