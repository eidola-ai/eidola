//! The focus model — what is focusable, what the ring looks like, and when it
//! shows.
//!
//! **One internal focus model, two audiences.** The same focus state feeds the
//! app-drawn ring (keyboard-heavy users with no assistive technology enabled —
//! and, on Linux, the *entire* keyboard story, since there is no Full Keyboard
//! Access equivalent) and the AccessKit tree (VoiceOver / FKA track it, and
//! FKA's focus/press actions route back in). Both come from one annotation:
//! [`crate::probe::Probe::probe`] applies the focus attributes alongside the
//! role and label it already applied.
//!
//! **Focusability is derived from the role**, not declared per call site. That
//! keeps the single-annotation doctrine — a probe stays three arguments — and
//! makes the classification reviewable in one place instead of 166:
//!
//! - [`is_tab_stop`] — the interactive roles. Focusable *and* in the Tab order.
//! - [`is_focusable`] — the above plus [`Role::Article`] (a post): focusable so
//!   the ring and the AccessKit focus report work, but **not** a Tab stop —
//!   posts are the space tree's arrow-key surface, and Tab is the
//!   between-region device (see [`crate::space_view`]'s keyboard map).
//! - everything else — landmarks (`Main` / `Navigation` / `Region` / `List` /
//!   `TabList` / `Group` / `Menu`), **structure** (`ListItem`), static readouts
//!   (`Label`), alerts and headings — is a container, a row or a readout, never
//!   a focus target. See [`is_tab_stop`] for why `ListItem` counts as structure
//!   even though plenty of our list rows are clickable.
//!
//! **A probed wrapper around a `gpui-component` widget is the control** — it
//! carries the role, the label, the focus handle, the ring *and* the
//! activation, and the widget inside is taken out of the tab order
//! (`.tab_stop(false)`). Two gpui facts force that shape, and they pull in
//! opposite directions:
//!
//! 1. **Enter/Space runs only the focused element's own click listeners**
//!    (`div.rs` registers the whole keyboard-click block only when that element
//!    has some). A focusable wrapper with no handler is a tab stop that can
//!    never be activated.
//! 2. **A focused element with no a11y node reports no focus at all.**
//!    `A11y::set_focus` is a no-op unless the node was pushed (which needs a
//!    role), and `finalize` then falls back to `ROOT_NODE_ID` — so focusing the
//!    inner widget, which is made presentational, tells assistive technology
//!    that focus is on the *window*.
//!
//! Letting the widget keep the tab stop satisfies (1) and violates (2);
//! wrapping without hoisting does the reverse. Hoisting satisfies both, and its
//! feared cost turned out not to exist: `Button::clickable()` gates only a
//! `stop_propagation` guard, never any styling, so a `Button` with no
//! `on_click` still hovers, presses and disables exactly as before. The mouse
//! path stays single-fire because the widget no longer stops propagation, so
//! the click bubbles to the wrapper's one handler. (VoiceOver was never
//! affected either way: `Window::handle_a11y_action`'s `Action::Click` fallback
//! synthesizes a mouse press at the node's centre, which hit-tests through.)
//!
//! **The hazard hoisting introduces is `disabled`**, and it is the one thing a
//! call site must remember: the widget's disabled state no longer guards the
//! keyboard, so a wrapper around a dynamically-disabled control calls
//! [`crate::probe::Probe::probe_disabled`], which also says so. (The *pointer* is still refused
//! inside the widget, which stops propagation on mouse-down when disabled, so
//! the wrapper never arms a click.) Pinned by
//! `a_disabled_control_is_not_a_tab_stop`.
//!
//! Two exceptions:
//!
//! - **`Switch`** is not hoisted at all: the widget tracks its own focus
//!   handle, sets its own role, toggled state and label, and activates from
//!   its own `on_click` (pointer, Enter and Space alike), so it is the control
//!   and its wrapper is a bounds-only probe with no handler — the
//!   focus-bearing regime `Input` follows.
//! - **`Input` / `MarkdownEditor`** is the model's one remaining hole, which is
//!   why **`Role::TextInput` is excluded from [`is_focusable`] outright**: a
//!   tab stop on the wrapper would land focus on a div that cannot type, mere
//!   focusability would let a click on its padding steal focus from the field,
//!   and no hoist exists — typing needs the field's own handle. Reaching one by
//!   Tab needs per-site plumbing plus an upstream fix (`Input` applies
//!   `.tab_index(…)` to the element rather than to the tracked handle, where
//!   gpui reads it, so it is not a tab stop today). The composer is the one
//!   that matters and it is covered by design rather than by Tab: a space opens
//!   with it focused, and type-to-compose routes any printable character to it from
//!   anywhere in the window.
//!
//! Fact (2) also governs [`crate::probe::Probe::probe_delegating`], which
//! survives for one case: a **row of a roving-focus list**, where the list
//! carries the role *and* the handle, so there is a node to report focus on.
//!
//! **The ring is `:focus-visible`, and gpui owns the condition.** `Window`
//! tracks the last input modality (`KeyDown` → keyboard, `MouseDown` /
//! `MouseMove` → mouse) and `InteractiveElement::focus_visible` applies its
//! style only while the element is focused *and* the last input was a key. So
//! a mouse user never sees a ring, and we never had to invent the rule.
//!
//! **The ring is drawn as a box shadow**, which is what lets one annotation
//! ring 166 differently-shaped elements: a shadow is not part of layout (so
//! nothing shifts when it appears) and gpui paints it with **the element's own
//! corner radii**, so a pill chip rings as a pill and a square row rings
//! square, with no radius argument at any call site. Two shadows stack: the
//! outer one is the accent ring, the inner one is a paper-colored spacer that
//! punches the 1px gap between the element edge and the ring. Drop shadows
//! paint before the element's background, in insertion order, so the spacer
//! covers the inner rim of the ring beneath it.

use std::sync::RwLock;

use gpui::{BoxShadow, Hsla, Pixels, Role, px};

/// Ring thickness. Mike's call (candidate A, the hairline) — present, never
/// glowing; the IDE register rather than the Aqua halo.
pub const RING_WIDTH: Pixels = px(1.5);

/// How far outside the element's own bounds the ring's inner edge sits.
pub const RING_OFFSET: Pixels = px(1.);

/// Ring alpha on day paper.
pub const RING_ALPHA_DAY: f32 = 0.55;

/// Ring alpha on night paper. Luminance contrast on a dark ground needs more
/// signal; night raises the **alpha**, never the thickness — one device, one
/// weight, everywhere.
pub const RING_ALPHA_NIGHT: f32 = 0.70;

/// The two colors the ring is built from, snapshotted out of the theme.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingColors {
    /// The ring itself — the theme accent (`ring`) at the day/night alpha.
    pub ring: Hsla,
    /// The paper the 1px gap is punched in — the theme background.
    pub paper: Hsla,
}

impl Default for RingColors {
    fn default() -> Self {
        // A neutral mid-grey standing in for an un-installed theme (a bare
        // test `App`). Never seen in production: `theme::install` seeds the
        // real pair before the first window paints.
        Self {
            ring: gpui::hsla(0., 0., 0.5, RING_ALPHA_DAY),
            paper: gpui::hsla(0., 0., 1., 1.),
        }
    }
}

/// The live ring colors. Written by `theme::apply` / `apply_fixed` (the only
/// paths that ever change the palette) and read by `probe_inner`, which has no
/// `App` to ask — a probe is a pure element decoration, and threading a
/// context through 166 call sites to fetch two colors would be the wrong
/// trade. Uncontended `RwLock` read, once per probed element per frame.
static RING: RwLock<Option<RingColors>> = RwLock::new(None);

/// Record the palette's ring colors. Called from `theme::apply*`.
pub fn set_ring_colors(colors: RingColors) {
    *RING.write().unwrap() = Some(colors);
}

/// The current ring colors (the neutral default before a theme is installed).
pub fn ring_colors() -> RingColors {
    RING.read().unwrap().unwrap_or_default()
}

/// The ring, as a box-shadow stack. Outer = the accent ring
/// (`RING_OFFSET + RING_WIDTH` of spread); inner = the paper spacer
/// (`RING_OFFSET` of spread) painted over it, leaving a 1px gap between the
/// element's edge and the ring.
pub fn ring_shadows(colors: RingColors) -> Vec<BoxShadow> {
    ring_shadows_at(colors, RING_OFFSET)
}

/// [`ring_shadows`] with the gap widened. One caller: a post's reading column
/// (see [`crate::space_view::post`]), which the ring frames rather than hugs —
/// prose has no chrome of its own to sit against, so a 1px gap reads as an
/// underline on the first line rather than as a ring.
pub fn ring_shadows_at(colors: RingColors, offset: Pixels) -> Vec<BoxShadow> {
    vec![
        BoxShadow::new(px(0.), px(0.), colors.ring).spread_radius(offset + RING_WIDTH),
        BoxShadow::new(px(0.), px(0.), colors.paper).spread_radius(offset),
    ]
}

/// How far outside a **post's reading column** its ring sits. A post row is
/// full-bleed — its own bounds run to both window edges, where a surrounding
/// ring degenerates into two horizontal rules with its sides off-screen — so
/// the space view rings the reading column instead, and gives it room to read
/// as a frame around the prose.
pub const POST_RING_OFFSET: Pixels = px(6.);

/// Whether a role names an element that takes part in Tab navigation.
///
/// **Interactive roles only** — the ones whose whole meaning is "activate me".
/// A role that merely names *structure* never becomes a tab stop, however
/// clickable a particular instance of it happens to be, because the
/// classification cannot see the instance: making a structural role a stop
/// hands a tab stop to every *static* one too, and a focusable element with no
/// click listener of its own is a stop gpui's Enter/Space can never activate
/// (see the module docs).
///
/// [`Role::ListItem`] is the one that had to be taken back out. `listitem` is
/// a structural role — the interactive members of a list are `ListBoxOption`,
/// `Link`, `Button`, or the list's own roving cursor — and treating it as a
/// stop made two things wrong at once: a *static* row (a declined tool round
/// in a trace, a footnote rail entry with nowhere to navigate) became a stop
/// that does nothing, and the *clickable* rows it was there for live in
/// `uniform_list`s, where a per-row stop can only ever reach the materialized
/// window anyway. Both listings (Library, Record) now rove instead, and a row
/// that really is a link says `Link` — which `space_view::traces` already did,
/// switching role by whether the round links anywhere.
///
/// See the module docs for why `TextInput` is absent and why `Article` is
/// focusable without being a stop.
pub fn is_tab_stop(role: Role) -> bool {
    matches!(
        role,
        Role::Button
            | Role::DefaultButton
            | Role::Link
            | Role::Tab
            | Role::CheckBox
            | Role::RadioButton
            | Role::Switch
            | Role::ListBoxOption
            | Role::MenuItem
            | Role::MenuItemCheckBox
            | Role::MenuItemRadio
            | Role::Slider
            | Role::DisclosureTriangle
    )
}

thread_local! {
    /// Whether the elements being built right now sit **behind** a surface that
    /// covers them. See [`Covered`].
    static COVERED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a control built at this moment should be left out of the tab order —
/// read by `probe`, which is where a role becomes a stop.
pub fn tab_stops_suppressed() -> bool {
    COVERED.with(|c| c.get())
}

/// Where a key moves the cursor of a vertical set of `len` items that is one
/// tab stop: a menu, or a column of tabs. Up and Down wrap around, Home and End
/// go to the ends. `None` for any other key, and for one held with a modifier.
///
/// The set gives each item a [`gpui::FocusHandle`] of its own and leaves the
/// tab stop on the item the cursor is at, so the focused item, its ring and what
/// assistive technology reports are one thing.
pub fn roving_target(keystroke: &gpui::Keystroke, current: usize, len: usize) -> Option<usize> {
    if len == 0 || keystroke.modifiers.modified() {
        return None;
    }
    match keystroke.key.as_str() {
        "down" => Some((current + 1) % len),
        "up" => Some((current + len - 1) % len),
        "home" => Some(0),
        "end" => Some(len - 1),
        _ => None,
    }
}

/// **A surface that covers the window takes the tab order with it.**
///
/// gpui builds the frame's tab order from what *painted*, and painting on top
/// takes nothing away: a full-window overlay leaves every control beneath it
/// mounted and reachable, so Tab walks out of the visible surface into
/// affordances the reader cannot see and Enter activates one. `Overlay`
/// containment answers the mouse and `transient_overlay_open` answers the
/// *root's* key handler, but neither touches traversal, and a covered control
/// runs its own listeners once focus reaches it.
///
/// The cure is gpui's own bit rather than a second focus system: while one of
/// these guards stands, `probe` derives **no tab stop** from a role, so a
/// covered subtree contributes nothing to the frame's tab map — the same
/// `tab_stop(false)` a disabled control takes, applied at the one place a role
/// becomes a stop rather than at every site. Nothing else changes: the roles,
/// the labels and `focusable()` all stay, so the covered content is still
/// readable to assistive technology and still focusable programmatically.
///
/// **It is a render-time scope, so it covers what is *built* inside it.** A
/// child produced later — a `uniform_list`'s item closure, which runs at
/// prepaint — escapes, and so does a **tracked** focus handle, whose own
/// `tab_stop` gpui reads instead of the element's. Both are true of the covered
/// content today: its lists are `probe_delegating` rows (no stops of their own)
/// and its tracked handles are containers rather than controls.
///
/// Restores the previous value on drop, so a surface that covers content inside
/// another one nests, and a panic mid-render cannot leave the flag set.
pub struct Covered {
    previous: bool,
}

impl Covered {
    /// Suppress tab stops while this guard lives, when `covered` is true.
    /// Passing `false` **un**-covers: the surface doing the covering builds its
    /// own controls inside one of these, which is what keeps them reachable.
    pub fn new(covered: bool) -> Self {
        let previous = COVERED.with(|c| c.replace(covered));
        Self { previous }
    }
}

impl Drop for Covered {
    fn drop(&mut self) {
        COVERED.with(|c| c.set(self.previous));
    }
}

/// Whether a role names an element that can hold focus at all — every tab
/// stop, plus the post article, which the space tree's arrow keys focus
/// directly.
///
/// A post is focusable but **does not wear the automatic ring**: the row is
/// full-bleed, so a ring on its own bounds is two window-wide rules. The space
/// view draws the post's ring around its reading column instead
/// ([`POST_RING_OFFSET`]), which is also why it needs no `:focus-visible`
/// guard — tree focus arrives only from the keyboard, by construction.
pub fn is_focusable(role: Role) -> bool {
    is_tab_stop(role) || matches!(role, Role::Article)
}

/// Tab-order region indices. Tab order is **explicitly grouped per region**
/// (the landmarks are the groups) rather than following paint order:
/// each landmark container declares [`TabRegion::tab_region`], which gives
/// gpui's tab-stop tree a two-level path — region first, then paint order
/// within the region. Renumbering a region is one constant here; adding an
/// affordance inside one never renumbers anything.
///
/// **Why the numbers are negative.** gpui orders tab stops by path, and a
/// shorter path always sorts before a longer one that shares its prefix — so
/// an *ungrouped* affordance (path `[0]`) precedes every member of a group at
/// index `0` or above (path `[0, …]`), whatever its paint order. Making the
/// content regions negative therefore puts them *ahead* of the ungrouped
/// floating chrome, which is what the reading order wants: in a space window
/// the conversation comes before the composer, the notices and the pickers,
/// and the minimap — a table of contents, not a way in — comes last.
///
/// So the full order in any window is: `NAV`, `MAIN`, the window's ungrouped
/// floating chrome, `AUX`. The numbers are sparse so a region can be inserted
/// between two without touching the rest.
pub mod region {
    /// The conversation window's **find bar** — chrome the reader opened over
    /// the page and is acting in, so Tab reaches it before the conversation
    /// itself rather than after every post.
    pub const FIND: isize = -30;
    /// A window's primary navigation — the Settings nav band, the Record
    /// section strip, the Backends tab strip.
    pub const NAV: isize = -20;
    /// The window's main content.
    pub const MAIN: isize = -10;
    /// Secondary navigation that follows the content — the space window's
    /// minimap.
    pub const AUX: isize = 10;
}

/// Declare an element a **tab-order region**: its own place in the window's
/// order, with its children numbered from zero inside it.
///
/// `tab_stop(false)` is the point of the helper — [`gpui::InteractiveElement::tab_index`]
/// makes an element a stop as a side effect, and a landmark container is not
/// somewhere Tab should ever land.
pub trait TabRegion: gpui::InteractiveElement + Sized {
    /// See [`region`] for the indices and the ordering rule.
    fn tab_region(self, index: isize) -> Self {
        self.tab_index(index).tab_group().tab_stop(false)
    }
}

impl<T: gpui::InteractiveElement + Sized> TabRegion for T {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interactive_roles_are_tab_stops_and_containers_are_not() {
        for role in [
            Role::Button,
            Role::Link,
            Role::Tab,
            Role::CheckBox,
            Role::ListBoxOption,
            Role::MenuItem,
            Role::Slider,
        ] {
            assert!(is_tab_stop(role), "{role:?} should be a tab stop");
            assert!(is_focusable(role));
        }
        for role in [
            Role::ListItem,
            Role::Main,
            Role::Navigation,
            Role::Region,
            Role::List,
            Role::ListBox,
            Role::TabList,
            Role::Group,
            Role::Menu,
            Role::Label,
            Role::Alert,
            Role::Heading,
        ] {
            assert!(!is_tab_stop(role), "{role:?} should not be a tab stop");
            assert!(!is_focusable(role), "{role:?} should not be focusable");
        }
    }

    #[test]
    fn a_post_is_focusable_but_not_a_tab_stop() {
        // Posts are the arrow-key surface; Tab moves between regions.
        assert!(is_focusable(Role::Article));
        assert!(!is_tab_stop(Role::Article));
    }

    #[test]
    fn a_text_input_wrapper_is_neither() {
        // The field inside owns its focus — see the module docs.
        assert!(!is_focusable(Role::TextInput));
        assert!(!is_tab_stop(Role::TextInput));
    }

    #[test]
    fn the_region_order_puts_ungrouped_chrome_between_main_and_aux() {
        // The subtle, breakable half of the tab-order design: gpui sorts a
        // shorter tab path before a longer one sharing its prefix, so an
        // *ungrouped* affordance (path `[0]`) precedes every member of a group
        // at index >= 0. Content regions must therefore be negative, or the
        // space window's floating composer would tab before its conversation.
        const {
            assert!(
                region::FIND < region::NAV,
                "a bar the reader opened over the page leads everything"
            )
        };
        const { assert!(region::NAV < region::MAIN, "navigation leads") };
        const { assert!(region::MAIN < 0, "main precedes ungrouped chrome") };
        const { assert!(region::AUX > 0, "auxiliary navigation follows it") };
    }

    #[test]
    fn the_ring_is_a_gap_then_a_hairline() {
        let colors = RingColors::default();
        let shadows = ring_shadows(colors);
        assert_eq!(shadows.len(), 2);
        // Outer first (painted behind), spacer second (painted over it).
        assert_eq!(shadows[0].spread_radius, RING_OFFSET + RING_WIDTH);
        assert_eq!(shadows[0].color, colors.ring);
        assert_eq!(shadows[1].spread_radius, RING_OFFSET);
        assert_eq!(shadows[1].color, colors.paper);
        // Never blurred, never offset — a ring, not a shadow.
        assert!(shadows.iter().all(|s| s.blur_radius == px(0.)));
        assert!(shadows.iter().all(|s| !s.inset));
    }
}
