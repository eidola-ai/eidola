//! The keyboard's way through a window too short for its page: every control
//! Tab goes to is in sight, and Tab goes to every control.
//!
//! Beside `mod a11y` in the test crate, whose tree says what has the focus.
#![allow(dead_code)]

use std::collections::BTreeSet;

use eidola_gui_common::focus::is_tab_stop;
use eidola_gui_common::probe;
use gpui::{
    AnyWindowHandle, AppContext as _, Bounds, Pixels, Role, TestAppContext, VisualTestContext,
};

use super::a11y;

/// Tab through the window, forward and then back, and hold the controls under
/// `prefix` to two things: each is `in_sight` when the keyboard is on it, and
/// the keyboard was on each, `aside` from those named by these beginnings (a
/// control the arrow keys reach, say). Returns the controls it was on.
#[track_caller]
pub fn tab_through(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    prefix: &str,
    aside: &[&str],
    in_sight: impl Fn(&str, Bounds<Pixels>) -> bool,
) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut offered = BTreeSet::new();
    let mut hidden = BTreeSet::new();
    for key in ["tab", "shift-tab"] {
        for _ in 0..60 {
            press(cx, window, key);
            let entries = painted(cx, window);
            let tree = a11y::tree(cx, window);
            for node in tree.root.walk() {
                if let Some(name) = &node.probe
                    && name.starts_with(prefix)
                    && !node.disabled
                    && entries
                        .iter()
                        .any(|(n, e)| n == name && is_tab_stop(e.role))
                {
                    offered.insert(name.clone());
                }
            }
            let Some(focused) = tree.focused() else {
                continue;
            };
            // A text field is named by the wrapper that knows where it is.
            let Some((name, entry)) = entries.iter().find(|(name, entry)| {
                focused.probe.as_ref().map_or_else(
                    || focused.label.as_deref() == Some(&*entry.label),
                    |probe| probe == name,
                )
            }) else {
                continue;
            };
            if name.starts_with(prefix)
                && (is_tab_stop(entry.role) || entry.role == Role::TextInput)
            {
                if !in_sight(name, entry.bounds) {
                    hidden.insert(format!("{key} to {name} at {:?}", entry.bounds));
                }
                seen.insert(name.clone());
            }
        }
    }
    let missed: Vec<_> = offered
        .difference(&seen)
        .filter(|name| !aside.iter().any(|start| name.starts_with(start)))
        .collect();
    assert!(
        hidden.is_empty() && missed.is_empty(),
        "{prefix}: out of sight: {hidden:#?}\nnever reached: {missed:#?}\nreached: {seen:#?}"
    );
    seen
}

/// Press a key and let it go.
fn press(cx: &mut TestAppContext, window: AnyWindowHandle, key: &'static str) {
    let mut cx = VisualTestContext::from_window(window, cx);
    cx.simulate_keystrokes(key);
    cx.simulate_event(gpui::KeyUpEvent {
        keystroke: gpui::Keystroke::parse(key).expect("a key"),
    });
    cx.run_until_parked();
}

/// What a fresh frame records.
fn painted(cx: &mut TestAppContext, window: AnyWindowHandle) -> Vec<(String, probe::ProbeEntry)> {
    let id = window.window_id().as_u64();
    probe::clear_window(id);
    cx.update_window(window, |_, window, _| window.refresh())
        .expect("the window is open");
    cx.run_until_parked();
    probe::window_entries(id)
}
