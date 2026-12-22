//! The device's reduced-motion setting, as the page reports it.

use tokio::sync::watch;

thread_local! {
    static REDUCE: watch::Sender<bool> = watch::channel(false).0;
}

/// The page read the setting, or it changed.
pub fn set_reduced(reduce: bool) {
    REDUCE.with(|r| r.send_replace(reduce));
}

/// Follow the setting for the page's lifetime.
pub(super) fn install(cx: &mut gpui::App) {
    let setting = REDUCE.with(watch::Sender::subscribe);
    eidola_gui_common::motion::follow(setting, cx);
}
