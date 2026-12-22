//! What a copy button says once it has copied: a line beside it, for a moment.
//!
//! The clipboard is invisible, so a button that only wrote to it leaves every
//! reader guessing, and one using a screen reader most of all. The line is a
//! status, so it is spoken as it appears, without interrupting; it goes away by itself, and copying
//! something else moves it there.

use std::time::Duration;

use gpui::{
    App, Context, InteractiveElement, IntoElement, ParentElement, Role, SharedString, Styled, Task,
    div,
};
use gpui_component::ActiveTheme;

use crate::probe::Probe as _;

/// How long the line stands. Long enough to be found by a glance and spoken in
/// full.
const STANDS_FOR: Duration = Duration::from_secs(3);

/// Which of a view's copy buttons last copied, while it still says so.
#[derive(Default)]
pub struct Copied {
    key: Option<SharedString>,
    /// Counts the copies, so that each paints a line of its own: a line that
    /// stayed the same would not be spoken for a second copy.
    count: usize,
    expiry: Option<Task<()>>,
}

impl Copied {
    /// The button named `key` copied. `slot` reaches this value in its view, so
    /// the line can be taken down when its time is up.
    pub fn mark<V: 'static>(
        &mut self,
        key: impl Into<SharedString>,
        cx: &mut Context<V>,
        slot: fn(&mut V) -> &mut Copied,
    ) {
        self.key = Some(key.into());
        self.count += 1;
        self.expiry = Some(cx.spawn(async move |view, cx| {
            cx.background_executor().timer(STANDS_FOR).await;
            let _ = view.update(cx, |view, cx| {
                slot(view).key = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Which copy this was, if the button named `key` is the one that just
    /// copied: what [`copied_line`] asks for.
    pub fn latest(&self, key: &str) -> Option<usize> {
        self.key
            .as_ref()
            .is_some_and(|k| k == key)
            .then_some(self.count)
    }
}

/// The line itself, for the copy [`Copied::latest`] numbered, under the probe
/// name `name`.
pub fn copied_line(
    copy: usize,
    name: impl Into<SharedString>,
    words: SharedString,
    cx: &App,
) -> impl IntoElement {
    let name = name.into();
    div()
        .id((name.clone(), copy))
        .probe_value(name, Role::Status, words.clone(), words.clone())
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(words)
}
