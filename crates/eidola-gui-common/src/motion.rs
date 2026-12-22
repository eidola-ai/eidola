//! The reader's reduced-motion setting.
//!
//! gpui's own animations and this crate's glides ask `App::reduce_motion`, and
//! gpui has no platform code that sets it. Each host watches its system's
//! setting and hands it here.

use gpui::App;
use tokio::sync::watch;

/// Keep `App::reduce_motion` at what `setting` holds, from now on.
pub fn follow(mut setting: watch::Receiver<bool>, cx: &mut App) {
    cx.set_reduce_motion(*setting.borrow_and_update());
    cx.spawn(async move |cx| {
        while setting.changed().await.is_ok() {
            let reduce = *setting.borrow_and_update();
            cx.update(|cx| cx.set_reduce_motion(reduce));
        }
    })
    .detach();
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
