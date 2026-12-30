//! Output of `render::render` — a list of `RenderBlock`s, one per top-level
//! visual block. The element layer (`element.rs`) consumes this to shape and
//! paint each block.
//!
//! `dimmed: true` on an inline run means "delimiter visible, but rendered in
//! the theme's `delimiter_color`" — i.e. the cursor is inside the construct
//! and the user should see the raw markdown source.

use std::ops::Range;

#[derive(Debug, Clone, PartialEq)]
pub struct RenderSpec {
    pub blocks: Vec<RenderBlock>,
}

impl RenderSpec {
    pub fn empty() -> Self {
        Self { blocks: Vec::new() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RenderBlock {
    pub source_range: Range<usize>,
    pub kind: BlockKind,
    pub inlines: Vec<InlineRun>,
    pub hidden_ranges: Vec<Range<usize>>,
    /// Source ranges of *whole lines* that should be treated as
    /// delimiter (fence) lines for layout purposes — they reserve
    /// vertical space, paint outside the content scroll mask, and
    /// don't translate with horizontal scroll. Code blocks list the
    /// opener and closer fence lines here; other constructs leave
    /// it empty.
    ///
    /// This is separate from `hidden_ranges` because a fence row
    /// can have *partial* visibility (e.g. ` ```rust ` shows the
    /// `rust` info string when the cursor is outside the construct
    /// but hides the ` ``` `) — the line is still a fence row even
    /// though its full extent isn't covered by a hidden range.
    pub delimiter_lines: Vec<Range<usize>>,
    /// Container chain this leaf block sits inside, outermost first.
    /// Empty for a top-level block; `[BlockQuote, BlockQuote]` for a
    /// paragraph inside two nested blockquotes; `[BlockQuote,
    /// ListItem, …]` once lists land. The element layer reads this
    /// to compute cumulative left indent and to paint per-level
    /// decorations (blockquote borders, list markers).
    ///
    /// One leaf block per visual block; the container chain is per
    /// leaf. Sibling leaves of the same container repeat the chain
    /// — that's intentional, so `inject_empty_paragraphs` (which
    /// works on a flat list) doesn't have to know about nesting.
    pub containers: Vec<Container>,
    /// Per-line container-marker glyphs to paint as overlays on top
    /// of their corresponding container decoration (e.g. the `>` of a
    /// blockquote, painted over the level's left border bar) when the
    /// cursor is "inside" that container. Always-hidden in the shaped
    /// line itself (the marker bytes also appear in `hidden_ranges`)
    /// so the content's horizontal position is identical regardless of
    /// cursor focus — the overlay simply appears or disappears.
    pub marker_overlays: Vec<MarkerOverlay>,
    /// Display-text substitutions: each entry replaces a byte range
    /// of source with a literal display string in the shaped line.
    /// Used today to render unordered list markers (`- `, `* `, `+ `)
    /// as a bullet glyph (`• `) when the cursor is outside the item.
    /// All display bytes of a substitution map back to
    /// `source_range.start` for cursor-position purposes, so a
    /// click on the bullet lands at the start of the original
    /// marker bytes.
    pub substitutions: Vec<Substitution>,
    /// Inline math constructs (`$..$`, and `$$..$$` that didn't
    /// promote to a `BlockKind::DisplayMath`) the cursor is
    /// currently outside of. The element layer typesets each
    /// overlay via [`crate::math`], inserts a width-matched
    /// non-breaking-space [`Substitution`] at shape time so the
    /// surrounding text reserves horizontal space for the typeset
    /// math, and paints the math layout at the substitution's
    /// display position. Cursor-inside is the empty-overlays case
    /// — the existing dim-delimiter / mono-content inline runs
    /// take over.
    pub math_overlays: Vec<MathOverlay>,
    /// Inline image constructs (`![alt](url)`) the cursor is
    /// currently outside of. Structurally identical to
    /// [`math_overlays`](Self::math_overlays): the element layer
    /// loads the image asynchronously, reserves horizontal space
    /// via a width-matched [`Substitution`], and paints the image
    /// at the substitution's display position. Block images
    /// (sole-image paragraphs) promote to `BlockKind::Image`
    /// instead and are painted directly by the element layer.
    pub image_overlays: Vec<ImageOverlay>,
    /// Source offsets of the `\n`s that are soft breaks, sorted: a
    /// paragraph wrapped in its source reads as one paragraph, as the
    /// website joins it, so the element shapes across these rather than
    /// starting a line at them. Each is covered by a one-space
    /// [`Substitution`] spanning the whitespace (and any continuation
    /// prefix) around it.
    pub soft_breaks: Vec<usize>,
}

/// One inline math construct flagged for typeset rendering. Emitted
/// by the render layer when the cursor is outside the construct's
/// source range; consumed by the element layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathOverlay {
    /// Source range of the *full* construct (delimiter run +
    /// content + closing delimiter run). The element-layer
    /// substitution covers the whole range so no source bytes
    /// shape into the line under the typeset overlay.
    pub source_range: Range<usize>,
    /// Source range of the inner LaTeX (between the delimiter
    /// runs). The element layer slices the source string to feed
    /// the typesetter — keeping the slice owned by the buffer
    /// avoids a per-render allocation per math span.
    pub content_range: Range<usize>,
    /// `true` for `$$..$$` (display style), `false` for `$..$`
    /// (text style). Drives the initial math style passed to
    /// RaTeX's typesetter.
    pub display_style: bool,
}

/// One inline image construct flagged for inline rendering. Emitted
/// by the render layer when the cursor is outside the construct's
/// source range; consumed by the element layer. Mirrors
/// [`MathOverlay`] — the same substitution + paint dance applies,
/// just with image-cache lookup in place of math typesetting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageOverlay {
    /// Source range of the *full* construct (`![alt](url)`).
    pub source_range: Range<usize>,
    /// Source range of the alt text (between `[` and `]`). The
    /// element layer uses the alt text as the fallback inline run
    /// when the image fails to load or while it is still loading.
    pub alt_range: Range<usize>,
    /// Image destination URL / file path. The element layer hands
    /// this to gpui's image-cache loader.
    pub dest_url: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Substitution {
    pub source_range: Range<usize>,
    pub display: String,
}

/// A container-level glyph drawn on top of the container's
/// decoration. Today only blockquote `>` markers populate this, one
/// per blockquote-prefixed source line per cursor-inside level.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerOverlay {
    /// Source range of the marker bytes in the buffer (e.g. `> ` or
    /// just `>`). The element layer locates the shaped line that
    /// contains `source_range.start` to choose the y position.
    pub source_range: Range<usize>,
    /// Index into `containers` of the container this marker belongs
    /// to (outermost = 0). Drives the x position so each level's
    /// overlay sits over its own border bar.
    pub level: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Container {
    /// One blockquote level wrapping this leaf. `cursor_inside` reflects
    /// the cursor's position vs. the *blockquote's* source range (not
    /// the leaf's), so all leaves of the same blockquote agree.
    /// `alert` is the kind of a GFM alert quote, whose bar takes the
    /// kind's colour. `start` is the quote's first source byte: its
    /// identity, so two quotes side by side (a blank line apart) are told
    /// apart and each draws its own bar, as two `<blockquote>`s do.
    BlockQuote {
        cursor_inside: bool,
        alert: Option<crate::syntax::AlertKind>,
        start: usize,
    },
    /// One list-item wrapping this leaf. Lists themselves contribute no
    /// chrome — the item is the visible unit. `cursor_inside` reflects
    /// the cursor's position vs. the item's source range. `kind` lets
    /// the editor choose what to insert when the user presses Enter at
    /// the end of an item (next bullet vs next number).
    ///
    /// `marker_byte_len` is this item's specific marker length in
    /// source bytes (e.g. `2` for `- `, `4` for `24. `). Used to
    /// detect and hide the matching continuation indent on subsequent
    /// lines of the item.
    ///
    /// `list_max_marker_text` is the widest marker text anywhere in
    /// the parent list (e.g. `"31. "` for an ordered list ending at
    /// item 31, `"- "` for any unordered list). The element layer
    /// shapes this string in the body font and uses its width as
    /// every sibling's content-edge indent, so all items in the list
    /// align at the same column regardless of their own marker width.
    ListItem {
        cursor_inside: bool,
        kind: ListItemKind,
        marker_byte_len: usize,
        list_max_marker_text: String,
    },
}

/// Canonical per-line continuation prefix for a slice of [`Container`]s
/// (outermost first), mirroring [`crate::analysis::chain_continuation_prefix`]
/// but driven by the render-side container chain so callers that already
/// hold a `RenderBlock` don't have to synthesize a fake `EnclosingContainer`
/// list just to compute the prefix bytes.
///
/// Each container contributes exactly one segment:
///
/// - `BlockQuote` → `"> "` (the marker that introduces a line at this depth).
/// - `ListItem`   → `marker_byte_len` spaces (the continuation indent that
///   keeps a continuation line aligned with the item's content edge).
///
/// So `[ListItem(2), BlockQuote, ListItem(2), BlockQuote]` produces
/// `"  >   > "` — outer-LI indent, outer BQ marker, inner-LI indent,
/// inner BQ marker. Pairs with [`crate::analysis::chain_continuation_prefix`]:
/// the two helpers must agree by construction (same per-container shape,
/// same outermost-first walk).
pub fn containers_continuation_prefix(containers: &[Container]) -> String {
    let mut out = String::new();
    for c in containers {
        match c {
            Container::BlockQuote { .. } => out.push_str("> "),
            Container::ListItem {
                marker_byte_len, ..
            } => {
                for _ in 0..*marker_byte_len {
                    out.push(' ');
                }
            }
        }
    }
    out
}

/// What kind of list item this is — the marker shape that produced it.
/// Used to choose the next item's marker text on Enter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListItemKind {
    /// Bullet item; the byte is the bullet character (`-`, `*`, or `+`).
    /// `task` is `Some(checked)` for GFM task list items
    /// (`- [ ] todo` / `- [x] done`); the renderer paints a checkbox
    /// glyph in place of the bullet when the cursor is outside.
    Unordered(u8, Option<bool>),
    /// Numbered item. `number` is *this* item's parsed number; the next
    /// item produced by Enter is `number + 1`. Renumbering of later
    /// items in the list is not yet implemented.
    Ordered { number: u64 },
}

impl RenderBlock {
    pub fn new(source_range: Range<usize>, kind: BlockKind) -> Self {
        Self {
            source_range,
            kind,
            inlines: Vec::new(),
            hidden_ranges: Vec::new(),
            delimiter_lines: Vec::new(),
            containers: Vec::new(),
            marker_overlays: Vec::new(),
            substitutions: Vec::new(),
            math_overlays: Vec::new(),
            image_overlays: Vec::new(),
            soft_breaks: Vec::new(),
        }
    }

    /// True if `range` is hidden — either as an exact entry in
    /// `hidden_ranges` or as a sub-range of one. The post-render
    /// `merge_hidden_ranges` pass collapses overlapping / touching
    /// entries (so a multi-pass hide writing `[0..2]` and `[2..4]`
    /// canonicalizes to `[0..4]`); callers that asserted on the
    /// original sub-ranges still want a positive answer.
    pub fn has_hidden_range(&self, range: Range<usize>) -> bool {
        if range.is_empty() {
            return self.hidden_ranges.contains(&range);
        }
        self.hidden_ranges
            .iter()
            .any(|r| r.start <= range.start && range.end <= r.end)
    }

    pub fn has_dimmed_range(&self, range: Range<usize>) -> bool {
        self.inlines
            .iter()
            .any(|r| r.source_range == range && r.style.dimmed)
    }

    pub fn has_marker_overlay(&self, range: Range<usize>, level: usize) -> bool {
        self.marker_overlays
            .iter()
            .any(|o| o.source_range == range && o.level == level)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockKind {
    Paragraph,
    Heading {
        level: u8,
    },
    /// Fenced code block. `lang` is the trimmed info string (`Some("rust")`,
    /// `Some("")` for an empty info string, or `None` for an indented
    /// block — not yet emitted, reserved). The block is a *leaf*: no
    /// inline markdown is parsed inside, the renderer ships content as
    /// raw text, and the element layer paints in the mono font with a
    /// non-wrapping shape pass.
    CodeBlock {
        lang: Option<String>,
    },
    /// Thematic break — `---` / `***` / `___` on its own line.
    /// Rendered as a thin horizontal rule painted across the
    /// content width. The source bytes are hidden when the cursor
    /// is outside the construct and dimmed when inside, mirroring
    /// the delimiter rule used elsewhere.
    ThematicBreak,
    /// Display math block (`$$ ... $$`). Promoted from a paragraph
    /// whose sole content-bearing child is a `DisplayMath` event.
    /// The block has two rendering modes that swap based on cursor
    /// position:
    ///
    /// * **Display mode** (`edit_mode == false`) — cursor is *not*
    ///   strictly inside the math content range. The element layer
    ///   typesets `source[content_range]` via [`crate::math`] and
    ///   paints the rendered math; no shaped text rows.
    /// * **Edit mode** (`edit_mode == true`) — cursor is strictly
    ///   inside the construct. The block falls back to text
    ///   shaping: `$$` delimiters dim, inner LaTeX shapes in the
    ///   mono font so the user can edit it directly. (Future
    ///   iteration will reuse code-block layout for full-width
    ///   background; v1 keeps it simple.)
    ///
    /// A block whose LaTeX cannot be typeset is always in edit mode.
    ///
    /// `content_range` is the inner LaTeX bytes (between the
    /// `$$`-delimiter pairs).
    DisplayMath {
        content_range: Range<usize>,
        edit_mode: bool,
    },
    /// Image block. Promoted from a paragraph whose sole
    /// content-bearing child is an `Image` event, mirroring how
    /// `BlockKind::DisplayMath` promotes from a sole-DisplayMath
    /// paragraph.
    ///
    /// * **Display mode** (`edit_mode == false`) — cursor is *not*
    ///   strictly inside the construct. The element layer loads
    ///   `dest_url` via gpui's image cache and paints the image at
    ///   its natural size, capped to the available content width.
    /// * **Edit mode** (`edit_mode == true`) — cursor is strictly
    ///   inside the construct. The block falls back to text shaping:
    ///   `![` and `](url)` delimiters dim, the alt text shapes in
    ///   normal weight so the user can edit the raw markdown.
    ///
    /// `alt_range` is the inner alt-text bytes (between `[` and `]`).
    /// `dest_url` is the image source URL / path.
    Image {
        alt_range: Range<usize>,
        dest_url: String,
        edit_mode: bool,
    },
    /// Atomic embed block — a **top-level** paragraph whose entire content
    /// is a mapped `{{ embed N }}` marker (see [`crate::embed`] for the
    /// lexical rules and atomicity contract). The marker's source bytes are
    /// fully hidden (one hide over the block range, like display math in
    /// display mode); the element layer lays out and paints the mapped
    /// markdown read-only inside a quiet quote-like container. There is no
    /// edit mode: the block is atomic — the caret can only sit at its
    /// edges, and deleting it deletes the marker text as one unit.
    Embed {
        ordinal: u64,
    },
    /// The title row of a GFM alert (`> [!NOTE]` …): the tag's own
    /// line, a leaf of the quote. Cursor outside the tag, it shows the
    /// kind's title (`NOTE`) as a small label in the kind's colour;
    /// inside, the raw tag, dimmed. It shapes in the label style either
    /// way, so the row does not move when the cursor enters it.
    AlertTitle {
        kind: crate::syntax::AlertKind,
    },
    /// GFM pipe table (top-level only — nested tables render as raw
    /// source lines). A structural leaf like `CodeBlock`: lines never
    /// soft-wrap (a wrapped grid row is meaningless), wide tables
    /// scroll horizontally through the same per-block scroll slot
    /// code blocks use.
    ///
    /// Two cursor-driven modes:
    ///
    /// * **Display mode** (`edit_mode == false`) — pipes, padding and
    ///   the whole delimiter row are hidden; the element layer
    ///   measures every cell, inserts width-matched pad substitutions
    ///   so columns align on the shaped lines, honors the alignment
    ///   colons, sets the header row in the table-header weight, and
    ///   paints hairline rules (under the header; between body rows).
    /// * **Edit mode** (`edit_mode == true`) — every byte shapes; the
    ///   pipes and the delimiter row dim into view (the standard
    ///   cursor-inside reveal). The same pad substitutions keep the
    ///   columns visually aligned while the user edits — org-mode's
    ///   aligned-table feel without ever writing pad spaces into the
    ///   buffer.
    ///
    /// `geometry` is the line/cell map (see [`crate::table`]);
    /// `cursor_row` is the geometry row index the caret sits on in
    /// edit mode (that row's cells shape raw so measurement pads
    /// can't fight in-progress typing at the caret).
    Table {
        geometry: crate::table::TableGeometry,
        edit_mode: bool,
        cursor_row: Option<usize>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct InlineRun {
    pub source_range: Range<usize>,
    pub style: InlineStyle,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct InlineStyle {
    pub bold: bool,
    pub italic: bool,
    pub strikethrough: bool,
    pub dimmed: bool,
    /// Inline code — render in the mono font with a faint
    /// background. Set on the content of an `` `code` `` span.
    pub code: bool,
    /// Inline link text — render with the link color and an
    /// underline. Set on the content of a `[text](url)` span.
    pub link: bool,
    /// Table header cell content — render at the table-header weight
    /// (`MarkdownStyle::table_header_weight`, Medium by default: size
    /// stays the body size, the weight alone carries the header
    /// emphasis, matching the app's flat heading discipline).
    pub table_header: bool,
    /// Emphasized CJK text — render 着重号 emphasis dots under the
    /// characters instead of the italic `italic` asks for, which no CJK
    /// face has (see [`crate::cjk`]). Set by
    /// `render::mark_cjk_emphasis` over the CJK sub-ranges of every
    /// italic run, so one emphasized span that mixes scripts carries
    /// both renderings: `italic` still covers the whole span, and the
    /// element suppresses the italic face exactly where this is set.
    pub emphasis_dots: bool,
}

impl InlineStyle {
    pub fn dimmed() -> Self {
        Self {
            dimmed: true,
            ..Self::default()
        }
    }

    pub fn bold() -> Self {
        Self {
            bold: true,
            ..Self::default()
        }
    }

    pub fn italic() -> Self {
        Self {
            italic: true,
            ..Self::default()
        }
    }

    pub fn code() -> Self {
        Self {
            code: true,
            ..Self::default()
        }
    }

    pub fn link() -> Self {
        Self {
            link: true,
            ..Self::default()
        }
    }

    pub fn table_header() -> Self {
        Self {
            table_header: true,
            ..Self::default()
        }
    }

    pub fn merge(mut self, other: InlineStyle) -> Self {
        self.bold |= other.bold;
        self.italic |= other.italic;
        self.strikethrough |= other.strikethrough;
        self.dimmed |= other.dimmed;
        self.code |= other.code;
        self.link |= other.link;
        self.table_header |= other.table_header;
        self.emphasis_dots |= other.emphasis_dots;
        self
    }

    /// How many flags an `InlineStyle` has: the length of [`Self::flags`].
    pub const FLAGS: usize = 8;

    /// Every flag, in one fixed order that [`Self::from_flags`] reads back.
    pub fn flags(&self) -> [bool; Self::FLAGS] {
        let InlineStyle {
            bold,
            italic,
            strikethrough,
            dimmed,
            code,
            link,
            table_header,
            emphasis_dots,
        } = *self;
        [
            bold,
            italic,
            strikethrough,
            dimmed,
            code,
            link,
            table_header,
            emphasis_dots,
        ]
    }

    pub fn from_flags(flags: [bool; Self::FLAGS]) -> Self {
        let [
            bold,
            italic,
            strikethrough,
            dimmed,
            code,
            link,
            table_header,
            emphasis_dots,
        ] = flags;
        InlineStyle {
            bold,
            italic,
            strikethrough,
            dimmed,
            code,
            link,
            table_header,
            emphasis_dots,
        }
    }

    pub fn is_default(&self) -> bool {
        !self.bold
            && !self.italic
            && !self.strikethrough
            && !self.dimmed
            && !self.code
            && !self.link
            && !self.table_header
            && !self.emphasis_dots
    }
}
