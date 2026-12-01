//! Shared window/content geometry. Native framing stays in the desktop host.
use gpui::{
    Bounds, Decorations, Edges, Pixels, Point, ResizeEdge, Size, Styled, Tiling, Window, point, px,
    size,
};
/// Shadow / resize-border reach outside the visible frame, on untiled edges.
pub const SHADOW_SIZE: Pixels = px(12.);

/// Width of the visible frame's border (the `.border_*_1()` calls below).
/// Part of [`content_insets`] so view-side geometry math lands exactly on the
/// frame's content box.
pub const FRAME_BORDER: Pixels = px(1.);

/// How far the resize hit band reaches *inside* the visible frame edge, so
/// the resize cursor is discoverable at the border itself, not only out in
/// the (invisible once the shadow fades) margin.
pub const RESIZE_INNER_REACH: Pixels = px(4.);

/// Window corner radius when client-decorated and untiled. 12px matches the
/// GNOME (Adwaita) window radius so the frame sits naturally among native
/// windows.
pub const CORNER_RADIUS: Pixels = px(12.);

/// Height of the window-controls buttons (matches the 36px title strip).
pub const CONTROL_HEIGHT: Pixels = px(36.);
/// Width of one window-control button.
pub const CONTROL_WIDTH: Pixels = px(40.);

/// The per-side gap between a window's surface and its content box that a
/// **creation-time** size must add to reach a wanted content width: there is no
/// `Window` to ask yet, and a window opens untiled, so this is the widest
/// [`content_insets`] can be. Zero off Linux (and harmlessly generous if the
/// compositor then insists on server-side decorations).
pub fn opening_content_inset() -> Pixels {
    if cfg!(target_os = "linux") {
        SHADOW_SIZE + FRAME_BORDER
    } else {
        px(0.)
    }
}

/// Is this window currently drawing its own decorations? False on macOS, on
/// server-decorated Wayland windows, and in test contexts.
pub fn is_client_decorated(window: &Window) -> bool {
    cfg!(target_os = "linux") && matches!(window.window_decorations(), Decorations::Client { .. })
}

/// Horizontal room a view's top-right content must leave for the
/// window-controls cluster. Zero when no chrome is drawn (macOS, SSD).
pub fn controls_reserve(window: &Window) -> Pixels {
    if !is_client_decorated(window) {
        return px(0.);
    }
    let caps = window.window_controls();
    let mut buttons = 1; // close is always shown
    if caps.maximize {
        buttons += 1;
    }
    if caps.minimize {
        buttons += 1;
    }
    CONTROL_WIDTH * buttons as f32
}

/// Per-side distance from the window surface's edge to the visible frame's
/// content box: shadow padding + frame border on untiled edges when client-
/// decorated, zero everywhere else (macOS, SSD, tests, tiled edges).
pub fn content_insets(window: &Window) -> Edges<Pixels> {
    if !cfg!(target_os = "linux") {
        return Edges::default();
    }
    let Decorations::Client { tiling } = window.window_decorations() else {
        return Edges::default();
    };
    let side = SHADOW_SIZE + FRAME_BORDER;
    let inset = |tiled: bool| if tiled { px(0.) } else { side };
    Edges {
        top: inset(tiling.top),
        bottom: inset(tiling.bottom),
        left: inset(tiling.left),
        right: inset(tiling.right),
    }
}

/// The size of the window's *content box* — the viewport minus the chrome's
/// shadow padding and frame border. Any view math that anchors to the window
/// bottom/right (floating overlays, scroll ranges, dock positions) must use
/// this instead of `window.viewport_size()`, or the result lands in the
/// shadow band. Identical to the viewport when no chrome is drawn.
pub fn content_size(window: &Window) -> Size<Pixels> {
    let viewport = window.viewport_size();
    let insets = content_insets(window);
    size(
        viewport.width - insets.left - insets.right,
        viewport.height - insets.top - insets.bottom,
    )
}

/// The window content-box height — the same value onboarding's `min_h` slide
/// floor is measured against. Test seam for the size-to-content contract.
#[doc(hidden)]
pub fn content_height_for_test(window: &Window) -> f32 {
    content_size(window).height.as_f32()
}

/// Whether a window-coordinate position falls in the resize hit band (the
/// shadow margin plus [`RESIZE_INNER_REACH`] inside the frame). Drag bands
/// check this on mouse-down so a press at the very edge starts a *resize*,
/// never arms a window move.
pub fn in_resize_band(window: &Window, pos: Point<Pixels>) -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    let Decorations::Client { tiling } = window.window_decorations() else {
        return false;
    };
    let size = window.window_bounds().get_bounds().size;
    resize_edge(pos, SHADOW_SIZE, size, tiling).is_some()
}

/// Round all four corners of a full-bleed surface to match the window's
/// client-side frame (no-op on macOS / SSD / tiled edges). Apply to any
/// surface that spans the whole window (view roots) — see the module docs.
pub fn round_client_corners<E: Styled>(el: E, window: &Window) -> E {
    round_bottom_client_corners(round_top_client_corners(el, window), window)
}

/// Round the *top* corners of a full-bleed surface to match the window's
/// client-side frame (no-op on macOS / SSD / tiled edges). Apply to any
/// surface that owns the window's top edge but not its bottom (e.g. the
/// space view's gradient title band) — see the module docs.
pub fn round_top_client_corners<E: Styled>(el: E, window: &Window) -> E {
    round_tr_client_corner(round_tl_client_corner(el, window), window)
}

/// Round the *bottom* corners (see [`round_top_client_corners`]).
pub fn round_bottom_client_corners<E: Styled>(el: E, window: &Window) -> E {
    round_br_client_corner(round_bl_client_corner(el, window), window)
}

/// Round only the top-left window corner — for a surface that owns the
/// window's top-left but not its top-right (e.g. the Settings nav band).
pub fn round_tl_client_corner<E: Styled>(el: E, window: &Window) -> E {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return el;
    };
    if !cfg!(target_os = "linux") || tiling.top || tiling.left {
        return el;
    }
    el.rounded_tl(CORNER_RADIUS)
}

/// Round only the top-right window corner (see [`round_tl_client_corner`]).
pub fn round_tr_client_corner<E: Styled>(el: E, window: &Window) -> E {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return el;
    };
    if !cfg!(target_os = "linux") || tiling.top || tiling.right {
        return el;
    }
    el.rounded_tr(CORNER_RADIUS)
}

/// Round only the bottom-left window corner — for a surface that owns the
/// window's bottom-left but not its bottom-right (e.g. the Settings nav
/// band, which spans the window's full height on the left).
pub fn round_bl_client_corner<E: Styled>(el: E, window: &Window) -> E {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return el;
    };
    if !cfg!(target_os = "linux") || tiling.bottom || tiling.left {
        return el;
    }
    el.rounded_bl(CORNER_RADIUS)
}

/// Round only the bottom-right window corner (see [`round_bl_client_corner`]).
pub fn round_br_client_corner<E: Styled>(el: E, window: &Window) -> E {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return el;
    };
    if !cfg!(target_os = "linux") || tiling.bottom || tiling.right {
        return el;
    }
    el.rounded_br(CORNER_RADIUS)
}

/// Vertical clearance a full-height *right-edge* overlay strip (the space
/// view's minimap) needs at each end to stay out of the window's rounded
/// corner arcs. Zero whenever the right-side corners aren't rounded
/// (macOS, SSD, tests, tiled).
pub fn corner_clearance(window: &Window) -> Pixels {
    let Decorations::Client { tiling } = window.window_decorations() else {
        return px(0.);
    };
    if !cfg!(target_os = "linux") || tiling.right || (tiling.top && tiling.bottom) {
        return px(0.);
    }
    CORNER_RADIUS
}

pub fn resize_edge(
    pos: Point<Pixels>,
    shadow_size: Pixels,
    window_size: Size<Pixels>,
    tiling: Tiling,
) -> Option<ResizeEdge> {
    let bounds = Bounds::new(Point::default(), window_size).inset(shadow_size * 1.5);
    if bounds.contains(&pos) {
        return None;
    }

    let edge_reach = shadow_size + RESIZE_INNER_REACH;

    let corner_size = size(shadow_size * 1.5, shadow_size * 1.5);
    let top_left = Bounds::new(point(px(0.), px(0.)), corner_size);
    if !tiling.top && !tiling.left && top_left.contains(&pos) {
        return Some(ResizeEdge::TopLeft);
    }
    let top_right = Bounds::new(
        point(window_size.width - corner_size.width, px(0.)),
        corner_size,
    );
    if !tiling.top && !tiling.right && top_right.contains(&pos) {
        return Some(ResizeEdge::TopRight);
    }
    let bottom_left = Bounds::new(
        point(px(0.), window_size.height - corner_size.height),
        corner_size,
    );
    if !tiling.bottom && !tiling.left && bottom_left.contains(&pos) {
        return Some(ResizeEdge::BottomLeft);
    }
    let bottom_right = Bounds::new(
        point(
            window_size.width - corner_size.width,
            window_size.height - corner_size.height,
        ),
        corner_size,
    );
    if !tiling.bottom && !tiling.right && bottom_right.contains(&pos) {
        return Some(ResizeEdge::BottomRight);
    }

    if !tiling.top && pos.y < edge_reach {
        Some(ResizeEdge::Top)
    } else if !tiling.bottom && pos.y > window_size.height - edge_reach {
        Some(ResizeEdge::Bottom)
    } else if !tiling.left && pos.x < edge_reach {
        Some(ResizeEdge::Left)
    } else if !tiling.right && pos.x > window_size.width - edge_reach {
        Some(ResizeEdge::Right)
    } else {
        None
    }
}
