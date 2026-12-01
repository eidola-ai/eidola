//! Bridge a direct finger drag into an existing view drag controller. Claiming
//! the gesture at its hitbox keeps it from turning into a page scroll or text
//! selection; the view's window-global listener follows movement and release.

use gpui::{
    Context, DispatchPhase, HitboxBehavior, IntoElement, Styled, TouchDragEvent, TouchPhase,
};

pub(crate) fn drag_start<V: 'static>(
    cx: &Context<V>,
    start: impl Fn(&mut V, &TouchDragEvent, &mut gpui::Window, &mut Context<V>) + 'static,
) -> impl IntoElement {
    let view = cx.entity().downgrade();
    gpui::canvas(
        |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
        move |_, hitbox, window, _| {
            window.on_mouse_event(move |event: &TouchDragEvent, phase, window, cx| {
                if phase != DispatchPhase::Bubble
                    || event.phase != TouchPhase::Started
                    || !hitbox.is_hovered(window)
                {
                    return;
                }
                window.prevent_default();
                cx.stop_propagation();
                view.update(cx, |view, cx| start(view, event, window, cx))
                    .ok();
            });
        },
    )
    .absolute()
    .inset_0()
}
