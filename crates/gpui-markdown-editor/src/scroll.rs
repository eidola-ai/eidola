//! Where a page goes to keep up with the editor on it. The editor lays out at
//! its full height and never scrolls itself, so whatever holds it does.
//!
//! Offsets are gpui's: zero at the top and negative further down.

use std::ops::Range;

/// The offset that shows `span` of the content in a viewport of this height,
/// moving as little as it can. `margins` are the room to keep above and below
/// it, and `max` is how far the page scrolls.
pub fn reveal(span: Range<f32>, viewport: f32, offset: f32, max: f32, margins: (f32, f32)) -> f32 {
    let (above, below) = margins;
    let mut top = -offset;
    if span.start - above < top {
        top = span.start - above;
    } else if span.end + below > top + viewport {
        top = span.end + below - viewport;
    }
    -top.clamp(0.0, max.max(0.0))
}

/// How much to add to the offset this frame, for a selection dragged to
/// `pointer`. It is zero but within `band` of an edge of `viewport`, and grows
/// from there to `speed` at the edge and past it.
pub fn drag_step(pointer: f32, viewport: Range<f32>, band: f32, speed: f32) -> f32 {
    if band <= 0.0 || viewport.is_empty() {
        return 0.0;
    }
    let from_top = viewport.start + band - pointer;
    let from_bottom = pointer - (viewport.end - band);
    let into_band = if from_top > 0.0 {
        from_top
    } else if from_bottom > 0.0 {
        -from_bottom
    } else {
        return 0.0;
    };
    (into_band / band).clamp(-1.0, 1.0) * speed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_in_view_stays_put() {
        assert_eq!(
            reveal(300.0..320.0, 800.0, -100.0, 2000.0, (8.0, 8.0)),
            -100.0
        );
    }

    #[test]
    fn what_is_out_of_view_comes_in_by_its_margin() {
        let margins = (40.0, 8.0);
        let below = reveal(900.0..920.0, 800.0, 0.0, 2000.0, margins);
        assert_eq!(below, -(920.0 + 8.0 - 800.0));
        let above = reveal(500.0..520.0, 800.0, -600.0, 2000.0, margins);
        assert_eq!(above, -(500.0 - 40.0));
    }

    #[test]
    fn a_page_stays_within_its_ends() {
        let margins = (8.0, 8.0);
        assert_eq!(reveal(10.0..30.0, 800.0, -50.0, 2000.0, (24.0, 24.0)), 0.0);
        assert_eq!(reveal(5000.0..5020.0, 800.0, 0.0, 2000.0, margins), -2000.0);
        // One that fits does not scroll, wherever the caret is.
        assert_eq!(reveal(90.0..108.0, 100.0, 0.0, 0.0, margins), 0.0);
    }

    #[test]
    fn a_drag_scrolls_towards_the_edge_it_is_near() {
        let step = |pointer| drag_step(pointer, 40.0..680.0, 56.0, 32.0);
        for neutral in [96.0, 340.0, 624.0] {
            assert_eq!(step(neutral), 0.0);
        }
        assert_eq!((step(68.0), step(652.0)), (16.0, -16.0));
        assert_eq!((step(40.0), step(-500.0)), (32.0, 32.0));
        assert_eq!((step(680.0), step(5000.0)), (-32.0, -32.0));
    }

    #[test]
    fn no_band_and_no_viewport_scroll_nothing() {
        assert_eq!(drag_step(10.0, 0.0..680.0, 0.0, 32.0), 0.0);
        assert_eq!(drag_step(10.0, 0.0..0.0, 56.0, 32.0), 0.0);
    }
}
