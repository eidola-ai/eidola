//! What a copy button says once it has copied: a line beside it, for a moment.
//!
//! The clipboard is invisible, so a button that only wrote to it leaves every
//! reader guessing, and one using a screen reader most of all. The line is an
//! alert, so it is spoken as it appears; it goes away by itself, and copying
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
        self.expiry = Some(cx.spawn(async move |view, cx| {
            cx.background_executor().timer(STANDS_FOR).await;
            let _ = view.update(cx, |view, cx| {
                slot(view).key = None;
                cx.notify();
            });
        }));
        cx.notify();
    }

    /// Whether the button named `key` is the one that just copied.
    pub fn is(&self, key: &str) -> bool {
        self.key.as_ref().is_some_and(|k| k == key)
    }
}

/// The line itself, under the probe name `name`.
pub fn copied_line(
    name: impl Into<SharedString>,
    words: SharedString,
    cx: &App,
) -> impl IntoElement {
    let name = name.into();
    div()
        .id(name.clone())
        .probe(name, Role::Alert, words.clone())
        .text_xs()
        .text_color(cx.theme().muted_foreground)
        .child(words)
}
