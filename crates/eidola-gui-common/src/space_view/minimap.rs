//! The topology minimap — a right-edge bar whose rows are the levels of the
//! selected path. Each row's height is the *selected* post's real (cached)
//! height shared by every column in the row (unselected siblings are purely
//! topological), and the band gaps mirror the real inter-post spacing — so the
//! selected path is a true spatial map of the document. The selected branch is
//! drawn dark where it's on-screen and medium where it's scrolled off; siblings
//! (one horizontal gesture away) are drawn light.
//!
//! Unlike the mockup, positions come from the cached layout heights + the live
//! scroll offset, not a per-frame `canvas` sweep of every post — so the minimap
//! costs nothing per frame beyond reading the selection.

use gpui::{
    Animation, AnimationExt, AnyElement, Context, Hsla, InteractiveElement, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, WeakEntity, Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::{ActiveTheme, h_flex, v_flex};

use crate::focus::TabRegion as _;
use crate::i18n::{fmt, msg};
use crate::overlay::{Contain as _, Overlay};
use crate::probe::Probe as _;

use super::model::{NodeSrc, TreeNode};
use super::{
    BAND_HEIGHT, MINIMAP_COL_GAP, MINIMAP_FADE, MINIMAP_FIND_WIDTH, MINIMAP_HIDE_DELAY,
    MINIMAP_WIDTH, SpaceView,
};

// ---------------------------------------------------------------------------
// The scrollbar-like minimap interaction — pure mapping math + drag state.
//
// The minimap column is a linear 1:1 image of the scrollable document: with
// `scale = viewport_h / total_h`, a document position `doc` maps to minimap-local
// y `doc * scale`, and inversely a minimap-local y `m` maps to document position
// `m / scale`. A document element with doc-space top `doc_top` paints at screen y
// `doc_top + scroll_y` (scroll sign convention: `scroll_y <= 0`, scrolling down
// makes it more negative). The "handle" (the dark on-screen indicator) occupies
// minimap y-range `[t0, t1]` with `t0 = (-scroll_y) * scale`, `t1 = t0 +
// viewport_h * scale`.
// ---------------------------------------------------------------------------

/// An in-flight scrollbar-style minimap drag. Snapshotted at drag start: the
/// selected branch is locked for the drag's duration, so `scale` and the scroll
/// `floor` stay valid (the page height can't change without a branch switch,
/// which a drag never does).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MinimapDrag {
    /// The grabbed offset within the handle, in minimap-local y (px). On a handle
    /// press this is `m - t0` (no jump); on a track press it's half the handle
    /// height (the handle jumps to center on the cursor).
    pub(crate) grab: f32,
    /// `viewport_h / total_h` at drag start (stable while the branch is fixed).
    pub(crate) scale: f32,
    /// The most-negative valid `page_scroll` y for the locked branch (the floor).
    pub(crate) floor: f32,
}

/// The document position under a press at minimap-local y `m`: `m / scale`.
pub(crate) fn doc_at_minimap_y(m: f32, scale: f32) -> f32 {
    if scale <= 0.0 { 0.0 } else { m / scale }
}

/// The vertical fraction (0..1) within a cell whose document range is
/// `[doc_top, doc_top + height]`, for a press at minimap-local y `m`.
pub(crate) fn cell_fraction(m: f32, scale: f32, doc_top: f32, height: f32) -> f32 {
    if height <= 0.0 {
        return 0.0;
    }
    ((doc_at_minimap_y(m, scale) - doc_top) / height).clamp(0.0, 1.0)
}

/// The `page_scroll` y that lands document point `doc_click` directly under a
/// cursor at minimap-local y `m` (direct manipulation), clamped to `[floor, 0]`.
pub(crate) fn scroll_for_press(m: f32, doc_click: f32, floor: f32) -> f32 {
    (m - doc_click).clamp(floor, 0.0)
}

/// The handle's minimap y-range `[t0, t1]` for a given `scroll_y`.
pub(crate) fn handle_range(scroll_y: f32, viewport_h: f32, scale: f32) -> (f32, f32) {
    let t0 = -scroll_y * scale;
    (t0, t0 + viewport_h * scale)
}

/// The grab offset for a press at minimap-local y `m`: pressing on the handle
/// grabs at the press offset (`m - t0`, no jump); pressing the track outside it
/// jumps the handle center to the cursor (`viewport_h * scale / 2`).
pub(crate) fn drag_grab(m: f32, scroll_y: f32, viewport_h: f32, scale: f32) -> f32 {
    let (t0, t1) = handle_range(scroll_y, viewport_h, scale);
    if m >= t0 && m <= t1 {
        m - t0
    } else {
        viewport_h * scale / 2.0
    }
}

/// The `page_scroll` y during a drag, for a cursor at minimap-local y `m`:
/// `t0' = m - grab`, `scroll_y = -t0' / scale`, clamped to `[floor, 0]`.
pub(crate) fn drag_scroll(m: f32, grab: f32, scale: f32, floor: f32) -> f32 {
    if scale <= 0.0 {
        return 0.0;
    }
    let t0 = m - grab;
    (-t0 / scale).clamp(floor, 0.0)
}

/// Characters of post text a minimap cell's accessible label carries.
const LABEL_MAX_CHARS: usize = 56;

/// A post's text as a screen reader should hear it: embed markers resolved
/// away, markdown punctuation dropped, whitespace folded, truncated on a word
/// boundary.
///
/// The minimap's labels used to be the only place a post's *text* reached
/// assistive technology, and they were `content.chars().take(56)` — raw. So
/// VoiceOver read the wire format aloud ("You: That's the sentence I keep
/// snagging on: {{ embed 1 }} If") and cut mid-word with no ellipsis. Post
/// bodies now carry their own text ([`spoken_text`], wave C); this stays the
/// map's short form.
///
/// Deliberately *not* a markdown renderer: it drops the delimiters that are
/// pure punctuation to the ear (block markers at a line's head, emphasis runs,
/// code-span backticks) and leaves everything else — including link and image
/// syntax — alone rather than guessing. Pure, so it is unit-tested without a
/// window.
pub(crate) fn spoken_snippet(
    content: &str,
    references: &[eidola_app_core::PostReference],
    max: usize,
) -> String {
    let without_embeds = super::references::strip_embed_blocks(content, references);
    // Block markers are per line; the inline pass runs over the joined text so
    // a fenced block's opening and closing fences pair as one code span and
    // its body is spoken verbatim.
    let deblocked: Vec<&str> = without_embeds
        .lines()
        .map(|line| strip_block_markers(line.trim()))
        .collect();
    super::references::snippet_to(&strip_inline_markup(&deblocked.join(" ")), max)
}

/// A settled post's **whole** text as a screen reader should hear it — the
/// same pipeline as [`spoken_snippet`] with no truncation. This is what a post
/// row carries as its `aria_value` (wave C), so the conversation is readable
/// rather than merely enumerable.
///
/// Two consequences worth knowing, both deliberate: line structure folds to
/// single spaces (an accessible value is one string, and the snippet pipeline
/// already flattens), and a **recognized embed block is dropped** — the quoted
/// passage belongs to the post it was quoted from and is reachable through the
/// footnote rail, so replaying it inside the quoting post's value would read
/// the same passage twice.
pub(crate) fn spoken_text(content: &str, references: &[eidola_app_core::PostReference]) -> String {
    spoken_snippet(content, references, usize::MAX)
}

/// Drop a line's leading markdown block markers — headings, blockquotes,
/// bullets, ordered-list numbers — repeatedly, so `"> # Heading"` reduces
/// too. Mirrors app-core's `derive_space_title`, which does the same job for
/// auto-titles (it is private there, and this is a GUI presentation concern).
fn strip_block_markers(line: &str) -> &str {
    let mut s = line;
    loop {
        let mut t = s.trim_start_matches(['#', '>']).trim_start();
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = t.strip_prefix(marker) {
                t = rest.trim_start();
            }
        }
        let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits > 0
            && let Some(rest) = t[digits..]
                .strip_prefix(". ")
                .or_else(|| t[digits..].strip_prefix(") "))
        {
            t = rest.trim_start();
        }
        if t == s {
            return s;
        }
        s = t;
    }
}

/// One tokenized span of the inline pass.
enum Piece {
    /// Literal text — escapes already resolved, code spans already unwrapped.
    Text(String),
    /// A run of `*` or `_` that may or may not be an emphasis delimiter.
    Delim {
        ch: char,
        run: usize,
        flanking: bool,
    },
}

/// Drop the inline delimiters that are punctuation to the ear, and **only**
/// those.
///
/// Deleting every `*` and backtick unconditionally (the first version of this)
/// corrupts exactly the posts this app is most likely to carry: `` `x * y` ``
/// was spoken as "x y", losing the operator, and a literal `\*` lost the
/// character entirely. So the scan is positional:
///
/// - a backslash escape yields the escaped character, without the backslash;
/// - a **code span** is spoken *verbatim* — its content is code, so nothing
///   inside it is markup — and only its backticks are dropped. An unclosed
///   run stays literal. Joining the lines first means a fenced block's two
///   fences pair here as well;
/// - a `*` / `_` run is dropped only when it reads as a **delimiter**: not
///   whitespace-flanked on both sides (`2 * 3` is arithmetic), not intraword
///   for `_` (`snake_case`), and only when that delimiter appears flanking at
///   least twice, so an unpaired `2*3` stays literal.
///
/// The residual miss cases, stated rather than parsed away: a document mixing
/// a real `*emphasis*` with an unpaired intraword `2*3` drops that lone
/// asterisk too (both are "flanking", and pairing them properly is a parser's
/// job), and link/image syntax is left alone entirely. Wave C exposes post
/// bodies properly; this is a label heuristic, not a renderer.
fn strip_inline_markup(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces: Vec<Piece> = Vec::new();
    let mut buf = String::new();
    let mut i = 0;

    while i < chars.len() {
        match chars[i] {
            // CommonMark §2.4 — the escaped punctuation is literal text.
            '\\' if chars.get(i + 1).is_some_and(|c| c.is_ascii_punctuation()) => {
                buf.push(chars[i + 1]);
                i += 2;
            }
            '`' => {
                let open = backtick_run(&chars, i);
                match closing_backticks(&chars, i + open, open) {
                    Some(close) => {
                        buf.extend(code_span_body(&chars[i + open..close]));
                        i = close + open;
                    }
                    None => {
                        buf.extend(std::iter::repeat_n('`', open));
                        i += open;
                    }
                }
            }
            c @ ('*' | '_') => {
                let run = chars[i..].iter().take_while(|&&x| x == c).count();
                if !buf.is_empty() {
                    pieces.push(Piece::Text(std::mem::take(&mut buf)));
                }
                let flanking = is_flanking(&chars, i, run, c);
                pieces.push(Piece::Delim {
                    ch: c,
                    run,
                    flanking,
                });
                i += run;
            }
            c => {
                buf.push(c);
                i += 1;
            }
        }
    }
    if !buf.is_empty() {
        pieces.push(Piece::Text(buf));
    }

    let paired = |ch: char| {
        pieces
            .iter()
            .filter(|p| matches!(p, Piece::Delim { ch: d, flanking: true, .. } if *d == ch))
            .count()
            >= 2
    };
    let (stars, unders) = (paired('*'), paired('_'));

    let mut out = String::with_capacity(text.len());
    for piece in &pieces {
        match piece {
            Piece::Text(t) => out.push_str(t),
            Piece::Delim { ch, run, flanking } => {
                let is_delimiter = *flanking && if *ch == '*' { stars } else { unders };
                if !is_delimiter {
                    out.extend(std::iter::repeat_n(*ch, *run));
                }
            }
        }
    }
    out
}

/// Whether a `*`/`_` run reads as an emphasis delimiter rather than as
/// literal punctuation in the text.
fn is_flanking(chars: &[char], i: usize, run: usize, c: char) -> bool {
    let before = (i > 0).then(|| chars[i - 1]);
    let after = chars.get(i + run).copied();
    let is_space = |x: Option<char>| x.is_none_or(|x| x.is_whitespace());
    // Air on both sides: `2 * 3` is a multiplication sign, not markup.
    if is_space(before) && is_space(after) {
        return false;
    }
    // `_` never delimits inside a word, so `snake_case` survives.
    if c == '_'
        && before.is_some_and(|x| x.is_alphanumeric())
        && after.is_some_and(|x| x.is_alphanumeric())
    {
        return false;
    }
    true
}

fn backtick_run(chars: &[char], i: usize) -> usize {
    chars[i..].iter().take_while(|&&c| c == '`').count()
}

/// The index of the next run of *exactly* `len` backticks at or after `from`.
fn closing_backticks(chars: &[char], from: usize, len: usize) -> Option<usize> {
    let mut i = from;
    while i < chars.len() {
        if chars[i] == '`' {
            let n = backtick_run(chars, i);
            if n == len {
                return Some(i);
            }
            i += n;
        } else {
            i += 1;
        }
    }
    None
}

/// CommonMark §6.1: a code span padded with one space at each end (and with
/// some non-space content) drops that pair.
fn code_span_body(inner: &[char]) -> Vec<char> {
    if inner.len() > 2
        && inner.first() == Some(&' ')
        && inner.last() == Some(&' ')
        && inner.iter().any(|c| *c != ' ')
    {
        inner[1..inner.len() - 1].to_vec()
    } else {
        inner.to_vec()
    }
}

impl SpaceView {
    /// Whether a map column reads as the reader's **own**: the composer draft,
    /// or a transcript row the reader wrote.
    ///
    /// Both take the draft's `info` hue, so the map's own-colored blocks are
    /// one color and everything an agent said is the scroll's. `role` is the
    /// structural half of that question and the one the rest of the view already
    /// branches on (the edit affordance gates on the same test), so the map and
    /// the gutter cannot disagree about whose post this is.
    fn column_is_own(&self, node: &TreeNode) -> bool {
        match node.src {
            NodeSrc::Draft => true,
            NodeSrc::Msg(i) => self.posts.get(i).is_some_and(|p| p.role.as_ref() == "user"),
            // A streaming turn is the responding participant's, never the
            // reader's.
            NodeSrc::Streaming(_) => false,
        }
    }

    /// How wide the strip is drawn this frame.
    ///
    /// [`MINIMAP_WIDTH`] unless a find session is open **and** the selected path
    /// is forked — the two conditions together, because the wider strip exists
    /// for exactly one reason: a sibling column then has a match count to carry,
    /// and 36px split `flex_1` between two of them has no room for one. The
    /// threading decides *how much* room, so an unthreaded conversation has no
    /// sibling columns to give room to and keeps the resting width — opening the
    /// bar changes nothing at all on screen, which is the whole point.
    ///
    /// **Bounded above twice: by [`MINIMAP_FIND_WIDTH`] and by the gutter it
    /// overlays.** No *document* geometry reads this width — the map's scroll
    /// image is `scale = strip_h / total_h`, the drag maps a window-space *y*,
    /// and the page never subtracted the strip — but the strip is painted over
    /// the page and contains the mouse while it is up, so its **footprint** is
    /// not free. Beyond the reading column's own margin it covers prose: at the
    /// narrowest window this app opens (480px), the compact layout leaves a 40px
    /// inset either side of a 400px column, and a strip past that reaches into
    /// the text, obscuring line ends and taking their clicks from selection and
    /// from links. Never narrower than at rest, so the widening can only ever
    /// add.
    ///
    /// One accessor for every surface that needs the number: the map draws
    /// itself at it and the find bar insets its controls by it, so the two
    /// cannot overlap however the threading changes the width next frame.
    pub(crate) fn minimap_width(
        &self,
        page_width: gpui::Pixels,
        rem: f32,
        cx: &gpui::App,
    ) -> gpui::Pixels {
        if self.find.is_none() {
            return MINIMAP_WIDTH;
        }
        let turns = self.stream_overlays(cx);
        let tree = self.effective_tree(page_width, &turns);
        let needed = strip_width_for_columns(
            self.selected_levels(&tree, page_width)
                .iter()
                .map(|(sibs, _)| sibs.len())
                .max()
                .unwrap_or(1),
            rem,
        );
        // The margin between the reading column and the window edge — half of
        // whatever the page has beyond its column, in either gutter scheme.
        let gutter =
            (page_width.as_f32() - super::layout::page_layout(page_width).body_width) / 2.0;
        px(needed
            .min(MINIMAP_FIND_WIDTH.as_f32())
            .min(gutter)
            .max(MINIMAP_WIDTH.as_f32()))
    }

    /// Record a scroll event for the minimap's show/hide. `moved` is whether the
    /// position actually changed. Called for every scroll event, whichever
    /// container handled it.
    pub(crate) fn note_scroll_activity(
        &mut self,
        phase: gpui::TouchPhase,
        moved: bool,
        cx: &mut Context<Self>,
    ) {
        match phase {
            gpui::TouchPhase::Started => self.minimap_gesturing = true,
            // `Cancelled` unwinds like `Ended`: the gesture is over either way,
            // so the minimap must stop gesturing and re-arm its hide timer.
            gpui::TouchPhase::Ended | gpui::TouchPhase::Cancelled => self.minimap_gesturing = false,
            gpui::TouchPhase::Moved => {}
        }
        if moved {
            self.minimap_visible = true;
            // The reader's own scrolling takes the page back from any
            // navigation glide in flight (`nav::PageGlide`) — and from the
            // post-submit pin's forcing phase.
            self.cancel_page_glide();
            self.demote_tail_pin_for_reader();
        }
        if moved || matches!(phase, gpui::TouchPhase::Ended | gpui::TouchPhase::Cancelled) {
            self.arm_minimap_hide(cx);
            cx.notify();
        }
    }

    /// (Re)start the linger timer: after [`MINIMAP_HIDE_DELAY`] of quiet (no
    /// gesture, cursor off the bar), fade the minimap out.
    pub(crate) fn arm_minimap_hide(&mut self, cx: &mut Context<Self>) {
        self.minimap_hide_task = Some(cx.spawn(async move |this: WeakEntity<Self>, cx| {
            cx.background_executor().timer(MINIMAP_HIDE_DELAY).await;
            this.update(cx, |this, cx| {
                if this.minimap_gesturing || this.minimap_hovered {
                    this.arm_minimap_hide(cx);
                } else if this.minimap_visible {
                    this.minimap_visible = false;
                    this.minimap_fade_gen = this.minimap_fade_gen.wrapping_add(1);
                    cx.notify();
                }
            })
            .ok();
        }));
    }

    /// A cheap hash of the layout inputs the minimap reads, so `render`
    /// schedules exactly one catch-up frame when they change.
    pub(crate) fn minimap_signature(
        &self,
        page_width: gpui::Pixels,
        viewport_h: gpui::Pixels,
        turns: &[(u64, Option<gpui::SharedString>)],
    ) -> f32 {
        // The turns' structure (count + targets, not the live partials) drives
        // the map — a fan-out adding a second streaming leaf must reshape it.
        let tree = self.effective_tree(page_width, turns);
        let selected = self.selected_total_height(&tree, page_width, viewport_h);
        // Use the *clamped* scroll position (see `clamped_scroll_y`) so transient
        // momentum overshoot past the ends doesn't schedule a catch-up frame
        // that would re-render the minimap mid-overshoot.
        let scroll_y = self.clamped_scroll_y();
        viewport_h.as_f32()
            + self.composer_content_h.borrow().as_f32() * 5.0
            + scroll_y * 19.0
            + selected * 3.0
            + self.posts.len() as f32
            + turns.len() as f32 * 7.0
    }

    /// A screen-reader / table-of-contents label for a map column: the post's
    /// byline plus a short snippet ("You: I keep circling back to…"), or "Draft"
    /// / "Eidola, responding" for the overlays.
    fn node_label(&self, node: &TreeNode, cx: &gpui::App) -> SharedString {
        match node.src {
            NodeSrc::Streaming(seq) => {
                // The responding participant's label, resolved live like the
                // streaming post's byline ("Eidola" fallback for synthetic
                // turns).
                let pid = self
                    .space
                    .read(cx)
                    .streams()
                    .iter()
                    .find(|t| t.seq == seq)
                    .and_then(|t| t.participant_id.clone());
                msg::chat_map_responding(cx, self.participant_label(pid.as_deref(), cx).to_string())
            }
            NodeSrc::Draft => msg::chat_map_draft(cx),
            NodeSrc::Msg(i) => {
                let Some(p) = self.posts.get(i) else {
                    return msg::chat_map_post(cx);
                };
                let snippet = spoken_snippet(&p.content, &p.references, LABEL_MAX_CHARS);
                if snippet.is_empty() {
                    p.byline.clone()
                } else {
                    msg::chat_map_node(cx, p.byline.to_string(), snippet)
                }
            }
        }
    }

    /// The topology minimap (see the module docs). Reads the selected path's
    /// cached heights; positions derive from the live page scroll offset.
    pub(crate) fn render_minimap(
        &self,
        roots: &[TreeNode],
        page_width: gpui::Pixels,
        viewport_h: gpui::Pixels,
        window: &Window,
        cx: &Context<Self>,
    ) -> AnyElement {
        let fg = cx.theme().scrollbar_thumb;
        let light = fg.opacity(0.18);
        let medium = cx.theme().scrollbar_thumb.opacity(0.45);
        let dark = cx.theme().scrollbar_thumb_hover.opacity(0.78);
        // The reader's own blocks — the draft and the reader's posts — read in
        // the `info` hue, the one a draft carries everywhere else (its byline,
        // its branch dot). The on-screen / off-screen / sibling opacity ramp is
        // the scroll colors'.
        let info = cx.theme().info;
        // Cells are click-to-navigate only while the map is up (it's a transient
        // overlay; a faded-out 36px strip must not steal clicks).
        let interactive = self.mobile || self.minimap_visible;

        // Keep the strip's colored cells out of the window's rounded corner
        // arcs (the chrome frame cannot clip to the curve — gpui masks are
        // rectangular): inset both ends by the corner radius and scale the
        // map into the reduced run. Zero inset when no corner is rounded.
        let clearance = crate::chrome::corner_clearance(window);
        let rem = window.rem_size().as_f32();
        // How wide the map gets this frame — its threading's ask, and only
        // while a find session is open (see [`SpaceView::minimap_width`]).
        let strip_w = self.minimap_width(page_width, rem, cx);
        let mut container = div()
            .id("space-minimap")
            // A navigation landmark, not a plain group: the strip *is* this
            // window's table of contents, and `Navigation` maps to
            // `AXLandmarkNavigation`, so AT can jump straight to it — which is
            // what makes its position at the end of the reading order right
            // rather than a burial (see AGENTS.md → Accessibility).
            .probe("space/minimap", gpui::Role::Navigation, msg::chat_map(cx))
            .tab_region(crate::focus::region::AUX)
            .absolute()
            .top_0()
            .bottom_0()
            .right_0()
            .pt(clearance)
            .pb(clearance)
            .w(strip_w);
        // Translucent chrome over live content (see `crate::overlay`), and
        // **only while the map is up**: a press on a visible cell is the map's
        // own (it navigates or drags), but a faded-out 36px strip must contain
        // nothing at all or it would swallow clicks on the post gutters beneath
        // it. The wheel always passes through — this strip *is* the page's
        // scroll indicator.
        if interactive {
            container = container.contain_mouse(Overlay::Fade);
        }

        // The find ticks read the editor's own match washes, so a tick and the
        // highlight it points at are the same colour in both palettes.
        let match_wash = super::prose_style(cx).highlight_overlay_color;
        let match_current = super::prose_style(cx).highlight_accent_color;
        // The numeral sits on the wash, so it takes the reading foreground
        // rather than the scrollbar hue.
        let count_fg = cx.theme().foreground;

        let levels = self.selected_levels(roots, page_width);
        // The same top headroom the scrollable document uses (zero for an empty
        // notebook), so the map's scale matches the real scroll range exactly —
        // no phantom reserve band above a sole composer.
        let reserve = self.doc_reserve();
        let selected_h = self.selected_total_height(roots, page_width, viewport_h);
        // A floating, off-branch draft pads the page bottom (item 4); fold it
        // into the denominator + a trailing spacer so the scroll indicator maps
        // 1:1 to the real scrollable height on every branch.
        let pad = self.floating_pad(roots, page_width, viewport_h);
        let total_h = reserve + selected_h + pad;
        // The indicator reflects the *clamped* scroll position (the page
        // hard-stops at the ends; the raw offset transiently overshoots during
        // momentum), so the visible-window never slides past the end and
        // flickers back — see `clamped_scroll_y`.
        let scroll_y = self.clamped_scroll_y();

        let strip_h = viewport_h - clearance * 2.;
        if total_h > 0.0 && strip_h > px(0.) && !levels.is_empty() {
            let scale = strip_h.as_f32() / total_h;
            let mut col = v_flex().w_full();

            // The reserve scrolls off like content: dark at the very top. Absent
            // entirely for an empty notebook (no headroom → no band).
            if reserve > 0.0 {
                let reserve_top = scroll_y;
                col = col.child(selected_column(
                    Some((reserve_top, reserve)),
                    viewport_h.as_f32(),
                    px(reserve * scale),
                    dark,
                    medium,
                ));
            }

            // Accumulate the document top of each level's selected node.
            let mut doc_y = reserve;
            for (level, (sibs, active)) in levels.iter().enumerate() {
                if level > 0 {
                    col = col.child(div().w_full().h(px(BAND_HEIGHT.as_f32() * scale)));
                    doc_y += BAND_HEIGHT.as_f32();
                }
                let node = sibs[*active];
                let h = self.node_height(node, page_width, viewport_h);
                let row_h = px(h * scale);
                let screen_top = doc_y + scroll_y;

                let mut row = h_flex().w_full().h(row_h).gap(MINIMAP_COL_GAP);
                for (i, sib) in sibs.iter().enumerate() {
                    let is_active = i == *active;
                    // **What an inactive sibling carries: the matches
                    // reachable only through that branch** — its own and its
                    // whole subtree's. `None` while no session is open, while
                    // the whole-space pass has not settled (a number on its way
                    // is indistinguishable from a right one), and where the
                    // branch holds nothing.
                    let branch_count = (!is_active).then(|| self.find_branch_count(sib)).flatten();
                    // Whether *this cell* can hold *this number*. Two of its
                    // three inputs are the level's (the sibling count divides
                    // the strip's width, the row's height is this post's share
                    // of the document) and the third is the cell's own, which
                    // is why the question is asked here rather than once a row.
                    let numeral_fits = branch_count.is_some_and(|n| {
                        branch_count_fits(
                            strip_w.as_f32(),
                            sibs.len(),
                            MINIMAP_COL_GAP.as_f32(),
                            row_h.as_f32(),
                            rem,
                            n,
                        )
                    });
                    // The reader's own columns use `info`; everything an agent
                    // said the scroll colors.
                    let (on, off, flat) = if self.column_is_own(sib) {
                        (info.opacity(0.78), info.opacity(0.45), info.opacity(0.22))
                    } else {
                        (dark, medium, light)
                    };
                    let cell = if is_active {
                        selected_column(Some((screen_top, h)), viewport_h.as_f32(), row_h, on, off)
                    } else if branch_count.is_some() {
                        // **The tint is the fallback where the numeral does not
                        // fit, and the signal where it does.** A sibling with
                        // matches reads in the highlight's own wash — the same
                        // colour the ticks and the editor's match layer paint —
                        // so the map says "there is something down there" at
                        // every width, and the numeral adds *how much* when the
                        // column is wide enough to say it legibly.
                        div().w_full().h_full().bg(match_wash)
                    } else {
                        div().w_full().h_full().bg(flat)
                    };
                    // **Find ticks, on the selected column only.** The minimap
                    // is a spatial map of *this* branch, and a tick says where
                    // in the document a match is — which is a question only the
                    // selected column's cells can answer, since a sibling's
                    // cell is a flat topological block with no interior
                    // geometry. Positioned by the match's byte fraction, the
                    // same honest estimate the reveal's first phase takes: it
                    // moves once the post is really measured, exactly as the
                    // cells themselves do under the warm pass.
                    let ticks: Vec<(f32, bool)> = if is_active {
                        self.find_ticks(&sib.id)
                    } else {
                        Vec::new()
                    };

                    // Each column is a selectable entry in the map's "table of
                    // contents" — a labelled button that, on mousedown, either
                    // navigates to a different branch (positioning by the click's
                    // vertical offset within the item) or, on the selected branch,
                    // begins a scrollbar-style drag (see `minimap_press`).
                    let sib_id = sib.id.clone();
                    let mut wrap = div()
                        .id(SharedString::from(format!("space-mm-{level}-{i}")))
                        .probe(
                            SharedString::from(format!("space/minimap/cell/{level}/{i}")),
                            gpui::Role::Button,
                            // **The exact count is always in the name**, even
                            // where the numeral does not fit in the cell — the
                            // tint says "something is down there" and this says
                            // how much. `node_label` is already the label
                            // source, so this is a string change on a node that
                            // has a role, a name and a listener already.
                            match branch_count {
                                Some(n) => msg::chat_map_node_matches(
                                    cx,
                                    self.node_label(sib, cx).to_string(),
                                    msg::find_branch_count(cx, fmt::number(cx, n as i64))
                                        .to_string(),
                                ),
                                None => self.node_label(sib, cx),
                            },
                        )
                        .aria_selected(is_active)
                        // **A faded-out strip contributes no tab stops.** The
                        // cell's press handler is attached only while the map is
                        // up (below), so an invisible column is a `Role::Button`
                        // with no listener of its own — which the role-derived
                        // focus model would still make a stop, and gpui's
                        // Enter/Space runs only the focused element's *own*
                        // click listeners, so Tab would walk N dead stops at the
                        // end of every space window's order. Tab-stopness
                        // therefore shares the predicate that decides
                        // activation, exactly as a disabled control's does
                        // (`crate::focus`). It is still annotated at rest, so
                        // the map stays readable to assistive technology — and
                        // VoiceOver activation is unaffected either way, since
                        // `Action::Click` synthesizes a press rather than
                        // invoking listeners. Giving the cells a *real*
                        // keyboard activation is the recorded follow-up
                        // (task 12); the arrow keys over the post tree are the
                        // conversation's navigation surface today.
                        .when(!interactive, |d| d.tab_stop(false))
                        .relative()
                        .flex_1()
                        .h_full()
                        .child(cell)
                        .children(ticks.into_iter().map(|(fraction, current)| {
                            let y = (row_h.as_f32() * fraction - MATCH_TICK_H / 2.0)
                                .clamp(0.0, (row_h.as_f32() - MATCH_TICK_H).max(0.0));
                            div()
                                .absolute()
                                .left_0()
                                .right_0()
                                .top(px(y))
                                .h(px(MATCH_TICK_H))
                                .bg(if current { match_current } else { match_wash })
                        }))
                        // The numeral, where the column is wide enough for one.
                        // Registry-free and role-free: the cell above already
                        // speaks the exact count as part of its own name, so a
                        // node here would say it twice.
                        .children(branch_count.filter(|_| numeral_fits).map(|n| {
                            div()
                                .absolute()
                                .inset_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_xs()
                                .text_color(count_fg)
                                .child(fmt::number(cx, n as i64))
                        }));
                    if interactive {
                        // Snapshot this cell's rendered geometry (its level's
                        // document top and the row height, both shared across the
                        // row's columns) so the handler can map the press.
                        let cell_doc_top = doc_y;
                        let cell_h = h;
                        let touch_id = sib_id.clone();
                        if self.mobile {
                            wrap = wrap.child(crate::touch::drag_start(
                                cx,
                                move |this, event, window, cx| {
                                    this.minimap_press(
                                        touch_id.clone(),
                                        is_active,
                                        cell_doc_top,
                                        cell_h,
                                        scale,
                                        event.start_position.y.as_f32(),
                                        window,
                                        cx,
                                    );
                                },
                            ));
                        }
                        wrap = wrap.cursor_pointer().on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                this.minimap_press(
                                    sib_id.clone(),
                                    is_active,
                                    cell_doc_top,
                                    cell_h,
                                    scale,
                                    ev.position.y.as_f32(),
                                    window,
                                    cx,
                                );
                            }),
                        );
                    }
                    row = row.child(wrap);
                }
                col = col.child(row);
                doc_y += h;
            }
            // Trailing scroll room for a floating off-branch draft.
            if pad > 0.0 {
                col = col.child(div().w_full().h(px(pad * scale)));
            }
            container = container.child(col);
            // An invisible, hitbox-free overlay that (prepaint) records the
            // container's absolute bounds — so a mousedown/drag can convert a
            // window-space y into a minimap-local y — and (paint) registers the
            // window-global move/up listeners a scrollbar-style drag needs to keep
            // tracking after the cursor leaves the 36px strip. `on_mouse_event`
            // listeners are cleared each frame, so they are re-registered every
            // frame (mirroring `gpui_component::Scrollbar`); they no-op unless a
            // drag is actually in flight, so registering unconditionally is cheap
            // and avoids a first-move gap.
            let bounds_cell = self.minimap_bounds.clone();
            let strip_clearance = clearance;
            let weak = cx.entity().downgrade();
            container = container.child(
                gpui::canvas(
                    move |mut bounds, _, _| {
                        // The interactive strip starts `clearance` below the
                        // container's padding-box top (the `.pt(clearance)`
                        // corner inset on Linux CSD). Record the *strip* top, not
                        // the container top, so `minimap_local_y` yields a
                        // strip-relative y — the origin the scrollbar mapping
                        // math (`handle_range`, `drag_grab`, …) is measured from
                        // (0 = first cell). Zero off Linux CSD, so macOS/tests
                        // are unchanged.
                        bounds.origin.y += strip_clearance;
                        bounds_cell.set(Some(bounds));
                    },
                    move |_bounds, _, window, _cx| {
                        let touch_weak = weak.clone();
                        window.on_mouse_event(move |event: &gpui::TouchDragEvent, phase, _, cx| {
                            if phase != gpui::DispatchPhase::Bubble {
                                return;
                            }
                            touch_weak
                                .update(cx, |this, cx| {
                                    if this.minimap_drag.is_none() {
                                        return;
                                    }
                                    match event.phase {
                                        gpui::TouchPhase::Moved => {
                                            this.minimap_drag_move(event.position.y.as_f32(), cx)
                                        }
                                        gpui::TouchPhase::Ended | gpui::TouchPhase::Cancelled => {
                                            this.minimap_drag_end(cx)
                                        }
                                        gpui::TouchPhase::Started => return,
                                    }
                                    cx.stop_propagation();
                                })
                                .ok();
                        });
                        let move_weak = weak.clone();
                        window.on_mouse_event(move |ev: &MouseMoveEvent, _phase, _window, cx| {
                            let Some(this) = move_weak.upgrade() else {
                                return;
                            };
                            this.update(cx, |this, cx| {
                                if this.minimap_drag.is_none() {
                                    return;
                                }
                                if !ev.dragging() {
                                    // Button released without a delivered up event.
                                    this.minimap_drag_end(cx);
                                    return;
                                }
                                cx.stop_propagation();
                                this.minimap_drag_move(ev.position.y.as_f32(), cx);
                            });
                        });
                        let up_weak = weak.clone();
                        window.on_mouse_event(move |_ev: &MouseUpEvent, _phase, _window, cx| {
                            let Some(this) = up_weak.upgrade() else {
                                return;
                            };
                            this.update(cx, |this, cx| this.minimap_drag_end(cx));
                        });
                    },
                )
                // Pin to the container's top-left. Without an explicit inset an
                // `absolute` element takes its *static* position — here, after
                // `col` (which fills the container), so its recorded origin.y
                // would be the container's BOTTOM (≈ window height), not its top.
                // A mousedown's window-y minus that bogus origin is negative,
                // which reads as below every handle range → every press became a
                // track press that clamped the scroll to the very top.
                .absolute()
                .top_0()
                .left_0()
                .size_full(),
            );
        }

        if self.mobile || self.minimap_visible {
            container
                .opacity(
                    if self.mobile && !self.minimap_gesturing && self.minimap_drag.is_none() {
                        0.4
                    } else {
                        1.0
                    },
                )
                .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                    this.minimap_hovered = *hovered;
                    this.arm_minimap_hide(cx);
                    cx.notify();
                }))
                .into_any_element()
        } else if self.minimap_fade_gen == 0 {
            container.opacity(0.0).into_any_element()
        } else {
            container
                .with_animation(
                    ("space-minimap-fade", self.minimap_fade_gen),
                    Animation::new(MINIMAP_FADE),
                    |el, delta| el.opacity(1.0 - delta),
                )
                .into_any_element()
        }
    }

    /// Minimap-local y of a window-space y, using the strip top recorded last
    /// frame (the container's padding-box top plus the CSD corner clearance, so
    /// 0 is the first cell — the origin the scrollbar mapping math expects).
    fn minimap_local_y(&self, window_y: f32) -> f32 {
        let top = self
            .minimap_bounds
            .get()
            .map(|b| b.origin.y.as_f32())
            .unwrap_or(0.0);
        window_y - top
    }

    /// Handle a mousedown on a minimap cell. A press on a **different** branch
    /// (not the selected path) switches to it and positions by the click's
    /// vertical offset within the item (direct manipulation), completing the
    /// interaction — no drag follows, because switching branches changes the page
    /// height. A press on the **selected** branch (or the on-screen handle) begins
    /// a scrollbar-style drag locked to that branch (see [`MinimapDrag`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn minimap_press(
        &mut self,
        node_id: SharedString,
        is_active: bool,
        cell_doc_top: f32,
        cell_height: f32,
        scale: f32,
        window_y: f32,
        window: &mut gpui::Window,
        cx: &mut Context<Self>,
    ) {
        // Direct manipulation of the page — it takes the offset from any
        // navigation glide in flight, and from the post-submit pin's forcing
        // phase.
        self.cancel_page_glide();
        self.demote_tail_pin_for_reader();
        let m = self.minimap_local_y(window_y);
        // Content box, not the raw surface — on Linux CSD the surface includes
        // the shadow padding, which must not enter the scroll/branch geometry.
        let viewport = self.page_size(window);
        let page_width = viewport.width;
        let window_h = viewport.height;

        if !is_active {
            // Different branch: navigate + complete. Position so the pressed
            // document point lands under the cursor on the new page.
            let fraction = cell_fraction(m, scale, cell_doc_top, cell_height);
            let turns = self.stream_overlays(cx);
            let tree = self.effective_tree(page_width, &turns);
            if super::model::node_ref(&tree, &node_id).is_none() {
                return;
            }
            // Order matters: switch the branch first, then read the new layout —
            // the doc positions sum heights along the *selected* path.
            self.select_path_to(&tree, &node_id, page_width);
            if let Some(new_top) = self.selected_path_doc_top(&tree, &node_id, page_width, window_h)
            {
                let new_h = super::model::node_ref(&tree, &node_id)
                    .map(|n| self.node_height(n, page_width, window_h))
                    .unwrap_or(cell_height);
                let doc_click = new_top + fraction * new_h;
                // Clamp against the *new* branch's scroll range (its height
                // changed with the switch).
                let total = self.doc_reserve()
                    + self.selected_total_height(&tree, page_width, window_h)
                    + self.floating_pad(&tree, page_width, window_h);
                let floor = (window_h.as_f32() - total).min(0.0);
                let y = scroll_for_press(m, doc_click, floor);
                self.set_page_scroll_y(y);
            }
            self.minimap_visible = true;
            self.arm_minimap_hide(cx);
            cx.notify();
            return;
        }

        // Same branch (or the handle): start a drag. Grab at the press offset on
        // the handle (no jump), or jump the handle center to the cursor on the
        // track — then apply once so the initial press already positions.
        let scroll_y = self.clamped_scroll_y();
        let grab = drag_grab(m, scroll_y, window_h.as_f32(), scale);
        let floor = self.scroll_min_y.get();
        let y = drag_scroll(m, grab, scale, floor);
        self.set_page_scroll_y(y);
        self.minimap_drag = Some(MinimapDrag { grab, scale, floor });
        self.minimap_visible = true;
        self.arm_minimap_hide(cx);
        cx.notify();
    }

    /// One frame of an active minimap drag: move `page_scroll` so the grabbed
    /// handle point tracks the cursor at minimap-local y from `window_y`.
    pub(crate) fn minimap_drag_move(&mut self, window_y: f32, cx: &mut Context<Self>) {
        let Some(drag) = self.minimap_drag else {
            return;
        };
        let m = self.minimap_local_y(window_y);
        let y = drag_scroll(m, drag.grab, drag.scale, drag.floor);
        self.set_page_scroll_y(y);
        self.minimap_visible = true;
        self.arm_minimap_hide(cx);
        cx.notify();
    }

    /// End an active minimap drag (mouse-up or button-release); a no-op if none.
    pub(crate) fn minimap_drag_end(&mut self, cx: &mut Context<Self>) {
        if self.minimap_drag.take().is_some() {
            self.arm_minimap_hide(cx);
            cx.notify();
        }
    }
}

/// A find match's tick on the selected column: a thin full-width rule at the
/// match's position in the post, in the same wash the highlight paints.
const MATCH_TICK_H: f32 = 2.0;

/// One digit of the numeral at the cell's `text_xs` (0.75 rem), as a multiple
/// of the root font size.
///
/// **In rems rather than pixels because the type scale is the reader's
/// choice**: a fixed pixel floor is right at one scale and wrong at the two
/// ends of the range this app supports, and at 2.0 it would paint a numeral
/// wider than its own column.
const MATCH_COUNT_DIGIT_REMS: f32 = 0.5;

/// The breathing room either side of the numeral, on the same terms — what
/// keeps the glyphs off the column edges, a numeral that has to be squinted at
/// being worse than none.
const MATCH_COUNT_SIDE_REMS: f32 = 0.3;

/// The narrowest sibling cell **this count's** numeral is drawn in.
///
/// A width floor is a fact about the glyphs that will be painted, not about
/// numerals in general. Sized once for two digits, it passes a cell of ~21px
/// and then paints `247` straight through its own column edges and over the
/// levels either side — which is the mistake the height axis already made, one
/// dimension along. So the term is a function of the count actually rendered,
/// and a count too wide for its cell falls back to the tint with the exact
/// number still in the cell's accessible name.
///
/// Arithmetic rather than `shape_line`, deliberately: the predicate stays pure
/// and unit-testable, and a per-digit advance credited generously errs toward
/// the tint rather than toward a numeral that overflows.
fn numeral_width_rems(count: usize) -> f32 {
    let digits = count.max(1).ilog10() + 1;
    digits as f32 * MATCH_COUNT_DIGIT_REMS + MATCH_COUNT_SIDE_REMS
}

/// The shortest **row** the numeral is drawn in, on the same terms.
///
/// A row's height is its post's real height scaled into the strip, so it
/// shrinks with the conversation's length and with nothing about the strip's
/// width: a long branch of short posts can leave a row thinner than one line of
/// `text_xs`, and the numeral — absolutely positioned and centred in its cell —
/// then paints outside the cell and over the levels either side of it. Width
/// alone therefore does not decide whether a numeral fits: geometry has three
/// axes here, and the fallback has to answer to all of them.
const MATCH_COUNT_MIN_CELL_H_REMS: f32 = 1.125;

/// The count a sibling column is *sized* for — two digits, which is as far as
/// the strip has ever been sized to go. A count needing a third falls back to
/// the tint rather than buying itself more page (see [`branch_count_fits`]),
/// which keeps the width a function of the threading alone rather than of a
/// match total still being counted.
const STRIP_COUNT: usize = 99;

/// The strip width that gives each of `columns` sibling columns room for a
/// [`STRIP_COUNT`]-sized numeral at the reader's type scale, gaps included.
///
/// The inverse of [`branch_count_fits`]'s cell arithmetic, so the two cannot
/// drift: a level this widths says yes to its own numeral. An unthreaded path
/// (`columns == 1`) needs nothing and lands below the resting width, which is
/// what clamps it back — the widening is driven by what the map has to show,
/// never by the mode it happens to be in.
fn strip_width_for_columns(columns: usize, rem: f32) -> f32 {
    let columns = columns.max(1);
    // A hair generous rather than exact: the sizing and [`branch_count_fits`]
    // meet at a boundary, and a numeral that fails to paint over a last-bit
    // difference between the two arithmetics is worse than a fraction of a
    // pixel of slack.
    columns as f32 * rem * numeral_width_rems(STRIP_COUNT)
        + MINIMAP_COL_GAP.as_f32() * (columns - 1) as f32
        + rem * 0.05
}

/// Whether a sibling cell has room for **this count's** numeral — in both
/// directions, and at the reader's own type scale.
///
/// Pure, so the presentation constraint is stated as arithmetic rather than as
/// a hope. Where it says no the cell falls back to a tint, and the count is in
/// the cell's accessible name either way, exactly.
///
/// It is asked per **cell** rather than per level, because `count` is the one
/// input that is not shared down a row: two siblings of one fork can hold 3 and
/// 247 matches, and only the second overflows.
pub(crate) fn branch_count_fits(
    strip_w: f32,
    columns: usize,
    gap: f32,
    row_h: f32,
    rem: f32,
    count: usize,
) -> bool {
    if columns == 0 {
        return false;
    }
    let cell_w = (strip_w - gap * (columns.saturating_sub(1)) as f32) / columns as f32;
    cell_w >= rem * numeral_width_rems(count) && row_h >= rem * MATCH_COUNT_MIN_CELL_H_REMS
}

/// One selected-branch minimap column: a full-height column split into medium
/// (scrolled-off) and dark (on-screen) spans, from the block's on-screen
/// `(top, height)` clipped against the visible region `[0, vis_bot]`.
fn selected_column(
    block: Option<(f32, f32)>,
    vis_bot: f32,
    col_h: gpui::Pixels,
    dark: Hsla,
    medium: Hsla,
) -> gpui::Div {
    let Some((top, height)) = block else {
        return div().w_full().h(col_h).bg(medium);
    };
    let height = height.max(1.0);
    let vt = top.max(0.0);
    let vb = (top + height).min(vis_bot);
    if vb <= vt {
        return div().w_full().h(col_h).bg(medium);
    }
    let ch = col_h.as_f32();
    let above = ((vt - top) / height).clamp(0.0, 1.0) * ch;
    let visible = ((vb - vt) / height).clamp(0.0, 1.0) * ch;
    let below = (ch - above - visible).max(0.0);
    v_flex()
        .w_full()
        .h(col_h)
        .child(div().w_full().h(px(above)).bg(medium))
        .child(div().w_full().h(px(visible)).bg(dark))
        .child(div().w_full().h(px(below)).bg(medium))
}

#[cfg(test)]
mod tests {
    use super::*;

    // A scene: viewport 500 tall over a 2000-tall document → scale 0.25. The
    // minimap column is that document scaled by 0.25 (a 500px-tall strip).
    const VIEWPORT_H: f32 = 500.0;
    const TOTAL_H: f32 = 2000.0;
    const SCALE: f32 = VIEWPORT_H / TOTAL_H; // 0.25
    // Scroll floor: window_h - total = -1500 (most-negative valid page y).
    const FLOOR: f32 = VIEWPORT_H - TOTAL_H; // -1500

    fn reference(ordinal: i64, snippet: &str) -> eidola_app_core::PostReference {
        eidola_app_core::PostReference {
            ordinal,
            antecedent_action_id: "act".into(),
            content_block_id: Some("blk".into()),
            range_start: Some(0),
            range_end: Some(1),
            snippet: Some(snippet.to_string()),
            annotation: None,
            delegation_end: None,
            antecedent_author_label: "Ada".into(),
            antecedent_author_kind: "agent".into(),
        }
    }

    #[test]
    fn spoken_snippet_drops_markdown_and_embed_markers() {
        assert_eq!(
            spoken_snippet(
                "**This week: the shepherd's bargain.** In *Republic* I,",
                &[],
                56
            ),
            "This week: the shepherd's bargain. In Republic I,"
        );
        // Block markers at a line head, however stacked.
        assert_eq!(spoken_snippet("> # A heading", &[], 56), "A heading");
        assert_eq!(spoken_snippet("1. first thing", &[], 56), "first thing");
        // A recognized embed block is resolved away, not read as wire syntax.
        let quoted = "That's the sentence I keep snagging on:\n\n{{ embed 1 }}\n\nIf so, then";
        let spoken = spoken_snippet(quoted, &[reference(1, "quoted passage")], 56);
        assert!(!spoken.contains("embed"), "got {spoken:?}");
        assert!(spoken.starts_with("That's the sentence"), "got {spoken:?}");
        // An *unmapped* marker is literal text and stays literal (the same
        // rule the editor and the wire follow).
        assert!(spoken_snippet(quoted, &[], 56).contains("{{ embed 1 }}"));
    }

    #[test]
    fn spoken_text_keeps_the_whole_post() {
        // A post's article value is never truncated — the map's cell is the
        // short form; the article is the read.
        let long = "word ".repeat(40);
        let out = spoken_text(&long, &[]);
        assert!(!out.ends_with('…'), "got {out:?}");
        assert_eq!(out.split_whitespace().count(), 40);
        // Same stripping as the snippet, and paragraphs fold to one string.
        assert_eq!(
            spoken_text("# Heading\n\nAnd **body** text.", &[]),
            "Heading And body text."
        );
    }

    #[test]
    fn spoken_snippet_truncates_on_a_word_boundary() {
        let long = "word ".repeat(40);
        let out = spoken_snippet(&long, &[], 56);
        assert!(out.ends_with('…'), "got {out:?}");
        assert!(out.trim_end_matches('…').ends_with("word"), "got {out:?}");
        assert!(out.chars().count() <= 57, "got {out:?}");
    }

    #[test]
    fn spoken_snippet_keeps_underscores_inside_words() {
        assert_eq!(
            spoken_snippet("call snake_case not _this_", &[], 56),
            "call snake_case not this"
        );
    }

    #[test]
    fn spoken_snippet_speaks_code_spans_verbatim() {
        // Deleting every backtick and asterisk lost the operator here.
        assert_eq!(spoken_snippet("`x * y`", &[], 56), "x * y");
        assert_eq!(
            spoken_snippet("a `code * span` and *emph*", &[], 56),
            "a code * span and emph"
        );
        // A fenced block pairs across lines and keeps its body intact.
        assert_eq!(
            spoken_snippet("```\nlet z = a * b;\n```", &[], 56),
            "let z = a * b;"
        );
        // An unclosed run is literal backticks, not a swallowed remainder.
        assert_eq!(spoken_snippet("a ` b", &[], 56), "a ` b");
    }

    #[test]
    fn spoken_snippet_keeps_escaped_and_unpaired_punctuation() {
        // `\*` is a literal asterisk — it must survive as one.
        assert_eq!(spoken_snippet(r"a \* b", &[], 56), "a * b");
        // Arithmetic, not emphasis: air on both sides, and unpaired.
        assert_eq!(spoken_snippet("2 * 3 = 6", &[], 56), "2 * 3 = 6");
        assert_eq!(spoken_snippet("2*3", &[], 56), "2*3");
    }

    #[test]
    fn a_branch_count_needs_room_in_both_directions() {
        // The presentation constraint, as arithmetic rather than as a hope —
        // and over all three axes it actually has: the strip's width, the
        // level's sibling count, and the row's height, each measured against
        // the reader's own type scale.
        let gap = MINIMAP_COL_GAP.as_f32();
        let rem = 14.0;
        let tall = 200.0;
        let rest = MINIMAP_WIDTH.as_f32();

        // **The width a fork asks for is the width its own numeral needs.** The
        // sizing and the predicate are inverses, so a level never buys room it
        // cannot use and never paints a numeral through its own column edges.
        for columns in 2..=4 {
            assert!(
                branch_count_fits(
                    strip_width_for_columns(columns, rem),
                    columns,
                    gap,
                    tall,
                    rem,
                    STRIP_COUNT
                ),
                "{columns} columns sized for their own count"
            );
        }

        // **An unthreaded path asks for nothing.** One column needs less than
        // the resting strip, which is what clamps it — so opening a bar over a
        // conversation with no branches changes no pixels at all.
        assert!(strip_width_for_columns(1, rem) < rest);
        // …and a deep fork stops asking at the cap rather than buying page.
        assert!(strip_width_for_columns(12, rem) > MINIMAP_FIND_WIDTH.as_f32());

        // **The resting width refuses what it cannot hold.** 36px less one 4px
        // gap leaves ~16px a column: a two-way fork there carries a single
        // digit and nothing longer.
        assert!(branch_count_fits(rest, 2, gap, tall, rem, 7), "one digit");
        assert!(
            !branch_count_fits(rest, 2, gap, tall, rem, 12),
            "two digits do not fit ~16px"
        );
        // Three columns leave ~9px, which refuses even one — the tint takes
        // over, which is why the exact count is in the cell's accessible name
        // whatever the room.
        assert!(!branch_count_fits(rest, 3, gap, tall, rem, 7));
        // A level with no columns is not a level.
        assert!(!branch_count_fits(rest, 0, gap, tall, rem, 7));

        // **A short row refuses a numeral however wide its column is.** A
        // row's height is its post's share of the document, so a long branch
        // of short posts squeezes it independently of the strip — and a
        // numeral centred in a cell shorter than one line paints outside it,
        // over the levels either side.
        assert!(
            !branch_count_fits(rest, 2, gap, rem * 0.9, rem, 7),
            "shorter than one line of the numeral's own type"
        );
        assert!(branch_count_fits(rest, 2, gap, rem * 1.5, rem, 7));

        // **And all of it follows the reader's type scale.** A column that
        // holds a two-digit count at the default scale refuses it at 2.0, where
        // the same glyphs are twice the size — and the sizing grows with the
        // zoom rather than against it, because it is expressed in rems too.
        assert!(branch_count_fits(rest, 1, gap, tall, 14.0, 47));
        assert!(
            !branch_count_fits(rest, 1, gap, tall, 28.0, 47),
            "the reader's zoom is the third axis"
        );
        assert!(strip_width_for_columns(2, 28.0) > strip_width_for_columns(2, 14.0));
    }

    #[test]
    fn minimap_y_maps_linearly_to_document() {
        // Minimap-local y m ↔ document m / scale.
        assert!((doc_at_minimap_y(0.0, SCALE) - 0.0).abs() < 1e-4);
        assert!((doc_at_minimap_y(125.0, SCALE) - 500.0).abs() < 1e-4);
        // The whole 500px strip maps onto the whole 2000px document.
        assert!((doc_at_minimap_y(VIEWPORT_H, SCALE) - TOTAL_H).abs() < 1e-4);
        // Degenerate scale is safe.
        assert_eq!(doc_at_minimap_y(100.0, 0.0), 0.0);
    }

    #[test]
    fn cell_fraction_is_relative_position_within_the_item() {
        // A cell spanning document [800, 1000] (height 200) → minimap [200, 250].
        let (doc_top, height) = (800.0, 200.0);
        // Press at the cell's minimap top → fraction 0.
        assert!((cell_fraction(200.0, SCALE, doc_top, height) - 0.0).abs() < 1e-4);
        // Press at the cell's minimap middle (225) → fraction 0.5.
        assert!((cell_fraction(225.0, SCALE, doc_top, height) - 0.5).abs() < 1e-4);
        // Press past the bottom clamps to 1.0; before the top clamps to 0.0.
        assert!((cell_fraction(400.0, SCALE, doc_top, height) - 1.0).abs() < 1e-4);
        assert!((cell_fraction(0.0, SCALE, doc_top, height) - 0.0).abs() < 1e-4);
        // Zero-height cell is safe.
        assert_eq!(cell_fraction(225.0, SCALE, doc_top, 0.0), 0.0);
    }

    #[test]
    fn scroll_for_press_lands_the_pressed_point_under_the_cursor() {
        // Pressing minimap y=225 (document 900) on an item; we want document 900
        // to paint at screen y == m (225). scroll_y = m - doc_click = 225 - 900.
        let y = scroll_for_press(225.0, 900.0, FLOOR);
        assert!((y - (-675.0)).abs() < 1e-4);
        // Verify the invariant: doc_click + scroll_y == m (cursor position).
        assert!((900.0 + y - 225.0).abs() < 1e-4);
        // Clamps to the floor when the requested scroll would exceed it.
        assert_eq!(scroll_for_press(0.0, 5000.0, FLOOR), FLOOR);
        // Never scrolls above the top.
        assert_eq!(scroll_for_press(400.0, 100.0, FLOOR), 0.0);
    }

    #[test]
    fn handle_range_tracks_the_visible_viewport() {
        // At rest (scroll_y 0) the handle sits at the top, height viewport*scale.
        let (t0, t1) = handle_range(0.0, VIEWPORT_H, SCALE);
        assert!((t0 - 0.0).abs() < 1e-4);
        assert!((t1 - 125.0).abs() < 1e-4);
        // Scrolled to the floor (-1500) the handle sits at the bottom of the strip.
        let (t0, t1) = handle_range(FLOOR, VIEWPORT_H, SCALE);
        assert!((t0 - 375.0).abs() < 1e-4); // 1500 * 0.25
        assert!((t1 - 500.0).abs() < 1e-4);
    }

    #[test]
    fn drag_grab_distinguishes_handle_from_track() {
        // At rest the handle is [0, 125]. Pressing inside it (y=40) grabs at the
        // press offset (no jump).
        assert!((drag_grab(40.0, 0.0, VIEWPORT_H, SCALE) - 40.0).abs() < 1e-4);
        // Pressing the track outside the handle (y=300) jumps the handle center
        // to the cursor → grab is half the handle height (125/2).
        assert!((drag_grab(300.0, 0.0, VIEWPORT_H, SCALE) - 62.5).abs() < 1e-4);
    }

    #[test]
    fn drag_scroll_grabbed_point_tracks_cursor_without_jump() {
        // Grab the handle at rest (scroll 0) at its top (grab 0): a no-op press.
        assert!((drag_scroll(0.0, 0.0, SCALE, FLOOR) - 0.0).abs() < 1e-4);
        // Now drag the cursor down to y=125: the handle top follows to 125, so
        // scroll_y = -125/scale = -500 (one viewport down).
        assert!((drag_scroll(125.0, 0.0, SCALE, FLOOR) - (-500.0)).abs() < 1e-4);
        // A handle grab preserves the offset: pressing at y=40 with grab=40
        // (t0 stays 0) yields no movement.
        assert!((drag_scroll(40.0, 40.0, SCALE, FLOOR) - 0.0).abs() < 1e-4);
        // Clamps to the floor at the bottom.
        assert_eq!(drag_scroll(10_000.0, 0.0, SCALE, FLOOR), FLOOR);
        // Degenerate scale is safe.
        assert_eq!(drag_scroll(100.0, 0.0, 0.0, FLOOR), 0.0);
    }

    #[test]
    fn track_press_then_drag_is_continuous() {
        // Press the track at y=300 (below the resting handle). The grab centers
        // the handle on the cursor, and applying the drag at the same y lands the
        // handle centered there — scroll = -(300 - 62.5)/0.25 = -950.
        let grab = drag_grab(300.0, 0.0, VIEWPORT_H, SCALE);
        let y0 = drag_scroll(300.0, grab, SCALE, FLOOR);
        assert!((y0 - (-950.0)).abs() < 1e-4);
        // Dragging further to y=310 moves smoothly by the same 1/scale factor.
        let y1 = drag_scroll(310.0, grab, SCALE, FLOOR);
        assert!((y1 - (y0 - 40.0)).abs() < 1e-4); // 10px * (1/0.25) = 40px
    }
}
