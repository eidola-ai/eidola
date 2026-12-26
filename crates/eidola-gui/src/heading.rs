//! A page's heading, as every platform's screen reader finds one.

use gpui::{SharedString, StatefulInteractiveElement};
use gpui_markdown_editor::accessibility::roles::HEADING;

use crate::probe::Probe;

/// Make `el` the first-level heading `words`, under the probe name `name`.
pub fn title<E: Probe + StatefulInteractiveElement>(
    el: E,
    name: &'static str,
    words: SharedString,
) -> E {
    let el = el.probe(name, HEADING, words).aria_level(1);
    if cfg!(target_os = "macos") {
        // There the level is read from the heading's value.
        el.aria_numeric_value(1.)
    } else {
        el
    }
}
