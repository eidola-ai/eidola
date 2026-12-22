//! Keeping the keyboard's place on screen: a scrolling surface moves just far
//! enough to show the control the keyboard went to.
//!
//! gpui moves the focus without scrolling, and reports neither where the
//! focused element is nor that the focus moved. So the two ends meet over an
//! action, which travels exactly the path from the focused element outward:
//! every tab stop ([`crate::probe`]) answers [`RevealFocused`] with its own
//! painted bounds, and the scrolling surface around it ([`follow_focus`]) sends
//! it when the focus changes and scrolls to what came back.
//!
//! Only a keyboard's move is followed. A control under the pointer is already
//! where the reader is looking, and moving the page under a click loses it.

use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    App, Bounds, Div, InteractiveElement, ParentElement, Pixels, ScrollHandle, Styled,
    WeakFocusHandle, Window, canvas, point, px,
};

use crate::space_view::keyboard::{RevealViewport, scroll_into_view};

gpui::actions!(
    reveal,
    [
        /// Asks the focused control where it is, on behalf of the surface that
        /// scrolls it.
        RevealFocused
    ]
);

/// Room left between a revealed control and the edge it came from, enough for
/// its focus ring and a glimpse of what is next.
const MARGIN: Pixels = px(24.);

thread_local! {
    /// The innermost answer to the [`RevealFocused`] under way.
    static ANSWER: Cell<Option<Bounds<Pixels>>> = const { Cell::new(None) };
}

/// Make `el` answer [`RevealFocused`] when it, or a widget inside it, has the
/// focus.
pub(crate) fn answers<E: InteractiveElement + ParentElement>(el: E) -> E {
    let painted = Rc::new(Cell::new(Bounds::default()));
    let bounds = painted.clone();
    el.on_action(move |_: &RevealFocused, _, cx: &mut App| {
        if ANSWER.get().is_none() {
            ANSWER.set(Some(bounds.get()));
        }
        cx.propagate();
    })
    .child(
        canvas(move |bounds, _, _| painted.set(bounds), |_, _, _, _| {})
            .absolute()
            .top_0()
            .left_0()
            .size_full(),
    )
}

/// Make `el`, the container `handle` tracks, scroll to keep the keyboard's
/// focus in view. It adds no child, so the handle's items stay the caller's.
/// `top_inset` is how much of its top something else is painted over.
/// `scrolled` runs after each such move, for a surface that keeps scroll state
/// of its own.
pub fn follow_focus(
    el: Div,
    handle: &ScrollHandle,
    top_inset: Pixels,
    scrolled: impl Fn(&mut Window, &mut App) + 'static,
) -> Div {
    let handle = handle.clone();
    el.on_action(move |_: &RevealFocused, window, cx: &mut App| {
        let Some(control) = ANSWER.take() else { return };
        let offset = handle.offset();
        let y = target(
            control,
            handle.bounds(),
            top_inset,
            offset.y,
            handle.max_offset().y,
        );
        if y != offset.y {
            handle.set_offset(point(offset.x, y));
            scrolled(window, cx);
            window.refresh();
        }
    })
    .on_children_prepainted(|_, window, cx| ask_when_focus_moves(window, cx))
}

fn ask_when_focus_moves(window: &mut Window, cx: &mut App) {
    let now = window.focused(cx).map(|focus| focus.downgrade());
    let last = window.use_keyed_state("followed-focus", cx, |_, _| None::<WeakFocusHandle>);
    if *last.read(cx) == now {
        return;
    }
    last.update(cx, |last, _| *last = now.clone());
    if now.is_some() && window.last_input_was_keyboard() {
        // After this frame, whose bounds the controls answer with.
        window.defer(cx, |window, cx| {
            ANSWER.set(None);
            window.dispatch_action(Box::new(RevealFocused), cx);
        });
    }
}

/// The offset that shows `control`, both rectangles in window coordinates.
fn target(
    control: Bounds<Pixels>,
    viewport: Bounds<Pixels>,
    top_inset: Pixels,
    offset: Pixels,
    max_offset: Pixels,
) -> Pixels {
    let top = control.top() - viewport.top() - offset;
    px(scroll_into_view(
        top.as_f32(),
        (top + control.size.height).as_f32(),
        RevealViewport {
            height: viewport.size.height.as_f32(),
            top_inset: top_inset.as_f32(),
            bottom_inset: 0.,
        },
        offset.as_f32(),
        -max_offset.as_f32(),
        MARGIN.as_f32(),
    ))
}
