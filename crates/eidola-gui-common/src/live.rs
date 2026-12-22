//! Live regions: text a screen reader speaks when it appears or changes,
//! without the reader moving to it.
//!
//! gpui's `div` has no builder for AccessKit's `live` property, and the desktop
//! adapters announce only from a node that carries it. [`LiveRegion::live`]
//! wraps an annotated element and sets the property on that element's own node,
//! so there is still one node, with the role, label and value it already had.
//!
//! The adapters speak a node's **value**, once when the node appears and again
//! only when the value changes. So the wrapped element needs `aria_value`
//! (`probe_value`), its text must be a finished sentence rather than something
//! that grows by the token, and saying the same sentence twice in a row takes a
//! new element id.

use gpui::accesskit::{self, Live};
use gpui::{
    A11ySubtreeBuilder, App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId,
    IntoElement, LayoutId, Pixels, Window,
};

/// How soon a change is spoken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Urgency {
    /// After what is being spoken now: a result, a finished reply.
    Polite,
    /// At once: something failed or stopped.
    Assertive,
}

/// Any element with an id and a role can be made a live region.
pub trait LiveRegion: IntoElement + Sized {
    fn live(self, urgency: Urgency) -> LiveElement<Self::Element> {
        LiveElement {
            inner: self.into_element(),
            urgency,
        }
    }
}

impl<T: IntoElement> LiveRegion for T {}

/// See [`LiveRegion::live`]. Everything but the one property is the wrapped
/// element's.
pub struct LiveElement<E> {
    inner: E,
    urgency: Urgency,
}

impl<E: Element> Element for LiveElement<E> {
    type RequestLayoutState = E::RequestLayoutState;
    type PrepaintState = E::PrepaintState;

    fn id(&self) -> Option<ElementId> {
        self.inner.id()
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        self.inner.source_location()
    }

    fn request_layout(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        self.inner.request_layout(id, inspector_id, window, cx)
    }

    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        self.inner
            .prepaint(id, inspector_id, bounds, state, window, cx)
    }

    fn paint(
        &mut self,
        id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        self.inner
            .paint(id, inspector_id, bounds, state, prepaint, window, cx)
    }

    fn a11y_role(&self) -> Option<accesskit::Role> {
        self.inner.a11y_role()
    }

    fn write_a11y_info(&self, node: &mut accesskit::Node) {
        self.inner.write_a11y_info(node);
        node.set_live(match self.urgency {
            Urgency::Polite => Live::Polite,
            Urgency::Assertive => Live::Assertive,
        });
    }

    fn a11y_synthetic_children(
        &mut self,
        prepaint: &mut Self::PrepaintState,
        builder: &mut A11ySubtreeBuilder,
    ) {
        self.inner.a11y_synthetic_children(prepaint, builder)
    }
}

#[cfg(test)]
mod tests {
    use gpui::{InteractiveElement as _, Role, StatefulInteractiveElement as _, div};

    use super::*;

    #[test]
    fn a_live_region_keeps_its_own_node_and_adds_only_the_urgency() {
        let element = div()
            .id("status")
            .role(Role::Status)
            .aria_value("Gemma replied.")
            .live(Urgency::Polite);
        assert_eq!(element.id(), Some("status".into()));
        assert_eq!(element.a11y_role(), Some(Role::Status));

        let mut node = accesskit::Node::new(Role::Status);
        element.write_a11y_info(&mut node);
        assert_eq!(node.live(), Some(Live::Polite));
        assert_eq!(node.value(), Some("Gemma replied."));
    }
}
