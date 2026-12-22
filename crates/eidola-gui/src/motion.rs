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

/// The desktop portal's `reduced-motion` and GNOME's "Animations" switch. A
/// portal that is missing or slow leaves animations running meanwhile.
#[cfg(target_os = "linux")]
fn watch_system(cx: &App) -> watch::Receiver<bool> {
    let (tx, rx) = watch::channel(false);
    cx.background_executor()
        .spawn(async move {
            if let Err(error) = watch_portal(tx).await {
                eprintln!("eidola-gui: the desktop's motion setting is not available: {error}");
            }
        })
        .detach();
    rx
}

#[cfg(target_os = "linux")]
async fn watch_portal(tx: watch::Sender<bool>) -> ashpd::Result<()> {
    use ashpd::desktop::settings::{
        APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY, ReducedMotion, Settings,
    };
    use futures_util::StreamExt as _;

    const GNOME: (&str, &str) = ("org.gnome.desktop.interface", "enable-animations");

    let read = async |settings: &Settings| {
        let preferred = settings.reduced_motion().await.ok();
        let animations = settings.read::<bool>(GNOME.0, GNOME.1).await.ok();
        if let Some(reduce) = reduces(
            preferred.map(|motion| motion == ReducedMotion::ReducedMotion),
            animations,
        ) {
            tx.send_replace(reduce);
        }
    };
    let settings = Settings::new().await?;
    // Subscribed before the first read, so no change falls between them.
    let mut changes = settings.receive_setting_changed().await?;
    read(&settings).await;
    while let Some(change) = changes.next().await {
        let key = (change.namespace(), change.key());
        if key == (APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY) || key == GNOME {
            read(&settings).await;
        }
    }
    Ok(())
}

/// Whether to reduce motion, given what each of a Linux desktop's two settings
/// says. Either one asking is enough: a desktop has one, or both, and need not
/// keep them together. `None` when neither can be read.
#[cfg(any(target_os = "linux", test))]
fn reduces(prefers_less: Option<bool>, animations: Option<bool>) -> Option<bool> {
    if prefers_less.is_none() && animations.is_none() {
        return None;
    }
    Some(prefers_less == Some(true) || animations == Some(false))
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn watch_system(_: &App) -> watch::Receiver<bool> {
    watch::channel(false).1
}

#[cfg(test)]
mod tests {
    use super::reduces;

    #[test]
    fn either_linux_setting_asks_for_less_motion() {
        assert_eq!(reduces(None, None), None);
        assert_eq!(reduces(Some(true), None), Some(true));
        assert_eq!(reduces(None, Some(false)), Some(true));
        assert_eq!(reduces(Some(false), Some(false)), Some(true));
        assert_eq!(reduces(Some(true), Some(true)), Some(true));
        assert_eq!(reduces(Some(false), Some(true)), Some(false));
    }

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
