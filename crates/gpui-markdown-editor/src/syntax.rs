//! Parsed syntax tree. Only the constructs we currently render appear here
//! — plain paragraphs / text, ATX headings, and the three inline styles.
//! Adding a construct means a new `NodeKind` variant *and* corresponding
//! `parser.rs` and `render.rs` arms.

use std::ops::Range;

pub type ByteRange = Range<usize>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntaxNode {
    pub kind: NodeKind,
    pub range: ByteRange,
    pub children: Vec<SyntaxNode>,
}

impl SyntaxNode {
    pub fn new(kind: NodeKind, range: ByteRange) -> Self {
        Self {
            kind,
            range,
            children: Vec::new(),
        }
    }

    pub fn with_children(kind: NodeKind, range: ByteRange, children: Vec<SyntaxNode>) -> Self {
        Self {
            kind,
            range,
            children,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeKind {
    Paragraph,
    Heading {
        level: u8,
        content_range: ByteRange,
        delimiter_ranges: Vec<ByteRange>,
    },
    Strong {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    Emphasis {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    Strikethrough {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    /// Fenced code block. `delimiter_ranges` is the opening fence-char
    /// run (e.g. ` ``` `) and the closing fence-char run, both *without*
    /// the info string — those are what the renderer hides when the
    /// cursor is outside the construct. `info_string_range` is the
    /// trailing portion of the opening line *after* the fence chars
    /// (e.g. `rust` in ` ```rust `): it stays visible when the cursor
    /// is outside (so a reader can still see the language tag) but is
    /// dimmed alongside the fences when the cursor is inside.
    /// `content_range` is the inner code, excluding fence lines and
    /// the newlines that bound them.
    CodeBlock {
        lang: Option<String>,
        content_range: ByteRange,
        delimiter_ranges: Vec<ByteRange>,
        info_string_range: Option<ByteRange>,
        /// The document's front matter (a `---` or `+++` block at its very
        /// start): metadata, edited and shown as the code block it is
        /// shaped like.
        front_matter: bool,
    },
    /// Blockquote container. Each entry in `prefix_ranges` is the `> `
    /// (or `>`) marker that introduces *this* blockquote level on a
    /// single line — one per line covered by the blockquote.
    /// Outer-blockquote markers on the same line belong to the parent
    /// `BlockQuote` node's `prefix_ranges`, not this one.
    /// Children carry the inner block content (paragraphs, code
    /// blocks, nested blockquotes, …).
    BlockQuote {
        prefix_ranges: Vec<ByteRange>,
        /// A GFM alert (`> [!NOTE]` …): its kind and the source range
        /// of the `[!KIND]` tag on the quote's first line. Pulldown is
        /// the authority on what is one (the tag alone on its line,
        /// case-insensitive), and consumes the tag line, so no child
        /// covers those bytes; the renderer gives them a title row.
        alert: Option<Alert>,
    },
    /// List container. `kind` distinguishes ordered vs unordered.
    /// Children are one `ListItem` per item, in source order. The
    /// list itself contributes no rendered chrome — its presence is
    /// implied by the items it wraps.
    List {
        kind: ListKind,
    },
    /// One list item. `marker_range` covers the marker plus the
    /// trailing space (e.g. `- ` or `1. `) — and for a GFM task
    /// item, also the `[ ] ` / `[x] ` task marker that follows.
    /// Children are the item's content blocks. For tight
    /// single-paragraph items pulldown emits a `Text` leaf
    /// directly; for loose items it wraps the content in
    /// `Paragraph`. The renderer treats both shapes the same — one
    /// leaf per item, with the marker hidden / dimmed according to
    /// the cursor-visibility rule.
    ///
    /// `task` is `Some(checked)` for GFM task list items
    /// (`- [ ] todo`, `- [x] done`) and `None` for regular items.
    /// Pulldown emits `Event::TaskListMarker(bool)` as the first
    /// child of a task item; the parser sets this field and
    /// extends `marker_range` to cover the `[x] ` bytes so they're
    /// hidden / overlaid as part of the item's marker chrome.
    ListItem {
        marker_range: ByteRange,
        task: Option<bool>,
    },
    /// Inline code span (`` `code` ``). `delimiter_ranges` are the
    /// opening and closing backtick runs (one or more backticks);
    /// `content_range` is the inner text. The renderer hides /
    /// dims delimiters per the cursor rule and paints the content
    /// in the mono font with a faint background.
    InlineCode {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    /// Inline link. `text_range` covers the visible link text
    /// (between `[` and `]`); `delimiter_ranges` covers `[` , the
    /// middle `](` , and the trailing `)` so the renderer can hide
    /// or dim them by the standard cursor rule. Children are the
    /// inline content of the link text — they're walked to inherit
    /// any nested styling (strong / em). `dest_url` is captured
    /// for future tooltip / open-on-cmd-click but isn't rendered
    /// inline.
    Link {
        delimiter_ranges: Vec<ByteRange>,
        text_range: ByteRange,
        dest_url: String,
    },
    /// Inline image (`![alt](url)`). Structurally analogous to
    /// [`Link`] — pulldown emits `Tag::Image` as a container whose
    /// children are the inline alt-text content. `delimiter_ranges`
    /// is `[![, ](url)]` (the opening `![` is two bytes; the closing
    /// `](url)` covers everything from the closing `]` through the
    /// trailing `)`). `alt_range` is the visible alt text between
    /// `[` and `]`; `dest_url` is the image's source URL / path.
    ///
    /// Image rendering mirrors LaTeX math: when the cursor is
    /// outside the construct the element layer loads the image and
    /// paints it on top of a width-matched substitution; when the
    /// cursor is inside, the renderer falls back to dim delimiters +
    /// visible alt text so the user can edit the raw markdown. A
    /// paragraph whose sole content is a single image promotes to
    /// `BlockKind::Image` (analog of `BlockKind::DisplayMath`).
    Image {
        delimiter_ranges: Vec<ByteRange>,
        alt_range: ByteRange,
        dest_url: String,
    },
    /// Thematic break — `---`, `***`, or `___` on its own line.
    /// Pulldown emits this as a leaf `Event::Rule`; the renderer
    /// paints a horizontal rule decoration and hides / dims the
    /// source bytes per the cursor rule.
    ThematicBreak,
    /// Inline LaTeX math (`$x^2$`). `delimiter_ranges` is the opening
    /// and closing `$` runs; `content_range` is the inner LaTeX.
    /// Pulldown emits `Event::InlineMath` when `Options::ENABLE_MATH`
    /// is on; the construct's source range covers `$...$` inclusive.
    /// V1 renders the inner content in the mono font with the
    /// delimiters hidden / dimmed per the cursor rule (the same
    /// treatment as inline code). A future iteration will typeset
    /// the inner LaTeX via `crate::math` and paint the result
    /// inline; the structural shape stays the same.
    InlineMath {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    /// Display LaTeX math (`$$ ... $$`). Pulldown's
    /// `Event::DisplayMath` is technically an inline event but
    /// behaves like a block — when a paragraph contains exactly one
    /// DisplayMath child (with optional surrounding whitespace), the
    /// renderer promotes it to a `BlockKind::DisplayMath` for atom-
    /// cursor rendering. Otherwise it falls back to inline-style
    /// rendering inside its host paragraph.
    DisplayMath {
        delimiter_ranges: Vec<ByteRange>,
        content_range: ByteRange,
    },
    /// GFM pipe table. `alignments` is the per-column alignment
    /// parsed from the delimiter row (one entry per column; the
    /// column count authority per the GFM spec). Children are one
    /// `TableRow` per source row in order — the header row first,
    /// then body rows. The delimiter row (`| --- | :-: |`) is *not*
    /// a child (pulldown never emits it as an event); its line is
    /// recoverable from the gap between the header row's range and
    /// the first body row's (see `crate::table::TableGeometry`).
    ///
    /// The node's `range` matches pulldown's `Tag::Table` range —
    /// the whole construct including the trailing `\n` when present.
    Table {
        alignments: Vec<TableAlignment>,
    },
    /// One table row (header or body). `is_header` is true for the
    /// row pulldown emitted under `TableHead`. Children are one
    /// `TableCell` per cell in order. Note pulldown synthesizes
    /// *empty* trailing cells (with degenerate ranges past the row
    /// line) for rows narrower than the column count — the parser
    /// clamps those ranges to the row's line.
    TableRow {
        is_header: bool,
    },
    /// One table cell. The node `range` is pulldown's cell range —
    /// the *untrimmed* bytes between the pipes (including the
    /// padding spaces). Children are the cell's inline content
    /// (text, strong, code, …), which carry trimmed ranges.
    TableCell,
    SoftBreak,
    HardBreak,
    Text,
    /// Text pulldown's smart punctuation sets differently from its
    /// source: a straight quote curled (`'` → `’`), a dash run joined
    /// (`--` → `–`, `---` → `—`) or three dots made an ellipsis. The
    /// source stays ASCII; `display` is what the website prints for it,
    /// and what the editor shows while the caret is not touching it.
    Typographic {
        display: String,
    },
    /// A block of raw HTML. Its text shows as written — the editor renders
    /// no HTML, and neither does the website — except its comments
    /// (`<!-- … -->`), which are hidden as the website hides them.
    HtmlBlock {
        comments: Vec<ByteRange>,
    },
    /// An inline HTML comment, hidden as the website hides it.
    HtmlComment,
    /// A footnote reference (`[^label]`): `number` is the footnote's
    /// number, in the order footnotes first appear (a reference or a
    /// definition), as the website numbers them.
    FootnoteReference {
        number: usize,
    },
    /// A footnote definition (`[^label]: text`), its children the blocks
    /// of the note. `marker_range` is the `[^label]:` and the whitespace
    /// after it, which no child covers.
    FootnoteDefinition {
        number: usize,
        marker_range: ByteRange,
    },
}

/// A GFM alert blockquote: which kind, and where its `[!KIND]` tag is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alert {
    pub kind: AlertKind,
    pub tag_range: ByteRange,
}

/// The five GFM alert kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AlertKind {
    Note,
    Tip,
    Important,
    Warning,
    Caution,
}

impl AlertKind {
    /// The title an alert shows in place of its tag, in the uppercase
    /// label voice the website gives it.
    pub fn title(self) -> &'static str {
        match self {
            AlertKind::Note => "NOTE",
            AlertKind::Tip => "TIP",
            AlertKind::Important => "IMPORTANT",
            AlertKind::Warning => "WARNING",
            AlertKind::Caution => "CAUTION",
        }
    }
}

/// Per-column alignment of a GFM table, parsed from the delimiter
/// row's colons. Mirrors `pulldown_cmark::Alignment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableAlignment {
    /// No colons (`---`) — renderers left-align by convention.
    None,
    /// Leading colon (`:--`).
    Left,
    /// Both colons (`:-:`).
    Center,
    /// Trailing colon (`--:`).
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListKind {
    /// Bullet list (`-`, `*`, `+`).
    Unordered,
    /// Numbered list. `start` is the parsed start number — preserved
    /// from source so that pasted numbered lists retain their
    /// numbering. Re-numbering on edit is not yet implemented.
    Ordered { start: u64 },
}
