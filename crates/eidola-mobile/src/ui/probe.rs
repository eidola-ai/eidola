//! Probes — one annotation for assistive technology and for UI tests, as in
//! the desktop app (`crates/eidola-gui-common/src/probe.rs`).
//!
//! `el.id(..).probe(name, role, label)` sets the element's role and accessible
//! label (its accessible name is the localized `label`; the probe `name` is a
//! stable slash-scoped selector that never localizes). gpui's web backend
//! mirrors the resulting accessibility tree into the page as invisible elements
//! over the canvas, which is what VoiceOver and TalkBack read.
//!
//! In a development bundle (feature `dev`) the name is also the node's
//! accessibility id, which becomes its element's `id`: the UI tests find
//! elements by it (XCUITest's `identifier`, UIAutomator's `resource-id`) in the
//! same tree a screen reader uses, and tap their centres. A release bundle
//! carries no names.

use gpui::{Role, SharedString, StatefulInteractiveElement};

/// A probed element's role and label. Bounded on
/// [`StatefulInteractiveElement`], so an element must carry an id first.
pub trait Probe: StatefulInteractiveElement + Sized {
    fn probe(
        self,
        name: impl Into<SharedString>,
        role: Role,
        label: impl Into<SharedString>,
    ) -> Self {
        let element = self.role(role).aria_label(label.into());
        #[cfg(feature = "dev")]
        let element = element.accessibility_id(name.into());
        #[cfg(not(feature = "dev"))]
        let _ = name;
        element
    }
}

impl<T: StatefulInteractiveElement + Sized> Probe for T {}
