//! Walks pulldown-cmark events into a `Vec<SyntaxNode>`. Currently only the
//! variants we render produce structured nodes; everything else collapses to
//! `Paragraph` / `Text` so cursor and selection geometry still works on
//! unsupported markdown.

// `vec![start..end]` is intentionally a one-element vec of ranges (slot for
// later split delimiter ranges), not a vec containing every offset.
#![allow(clippy::single_range_in_vec_init)]

use std::collections::HashMap;
use std::ops::Range;

use pulldown_cmark::{
    Alignment, BlockQuoteKind, CodeBlockKind, Event, MetadataBlockKind, Options, Parser, Tag,
    TagEnd,
};

use crate::syntax::{Alert, AlertKind, ListKind, NodeKind, SyntaxNode, TableAlignment};

/// The `<!-- … -->` comments in an HTML block's source (an unclosed one
/// runs to the block's end, as HTML reads it). Raw HTML holds no markdown,
/// so a plain scan is the whole rule.
fn html_comments(source: &str, range: &Range<usize>) -> Vec<Range<usize>> {
    let text = &source[range.clone()];
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(open) = text[at..].find("<!--") {
        let start = at + open;
        let end = text[start + 4..]
            .find("-->")
            .map_or(text.len(), |close| start + 4 + close + 3);
        out.push(range.start + start..range.start + end);
        at = end;
    }
    out
}

/// What smart punctuation printed for `source`, when it printed something
/// else: text made only of the characters it produces, over source made
/// only of the characters it reads. An escape or an entity also prints
/// text unlike its source, but never one of these characters from these
/// bytes (`\"` prints a straight `"`), so the two cannot be confused.
pub(crate) fn typographic_display(source: &str, text: &str) -> Option<String> {
    let produced = |c: char| matches!(c, '‘' | '’' | '“' | '”' | '–' | '—' | '…');
    let read = |c: char| matches!(c, '\'' | '"' | '-' | '.');
    (source != text && !text.is_empty() && text.chars().all(produced) && source.chars().all(read))
        .then(|| text.to_string())
}

/// The options every parse of the editor's markdown runs with.
pub(crate) fn options() -> Options {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    // Recognize GFM task list markers (`- [ ] todo`, `- [x] done`)
    // so pulldown emits `Event::TaskListMarker(bool)` for them. The
    // parser folds the marker into the surrounding ListItem's
    // `task` field and extends `marker_range` to include the
    // `[x] ` bytes; the renderer paints a checkbox glyph in place
    // of the bullet when the cursor is outside the item.
    opts.insert(Options::ENABLE_TASKLISTS);
    // Treat empty nested item lines (`  - \n`, `  1. \n`, etc.) as
    // genuine list items rather than lazy-continuation text. Needed so
    // the chain query inside the editor's invariant passes still
    // reports the cursor's container correctly mid-typing — without
    // this, an empty-marker continuation line drops out of pulldown's
    // tree and the cursor's chain collapses to the surrounding scope.
    opts.insert(Options::ENABLE_EMPTY_NESTED_LISTS);
    // Recognize `$..$` (inline) and `$$..$$` (display) as math
    // constructs. Pulldown emits `Event::InlineMath` /
    // `Event::DisplayMath` with the offset_iter range covering the
    // full `$` / `$$`-delimited construct; we project to
    // `NodeKind::InlineMath` / `NodeKind::DisplayMath`.
    opts.insert(Options::ENABLE_MATH);
    // Recognize GFM pipe tables (`| a | b |` + delimiter row). The
    // walker projects `Tag::Table` / `TableHead` / `TableRow` /
    // `TableCell` into `NodeKind::Table` / `TableRow` / `TableCell`
    // nodes; the render layer promotes a top-level table to
    // `BlockKind::Table` and `crate::table` owns the line/cell
    // geometry the editing rules operate on.
    opts.insert(Options::ENABLE_TABLES);
    // GFM alerts (`> [!NOTE]` …), the same option the website renders
    // them with, so the two agree on what is one. Pulldown reports the
    // kind on the blockquote's start tag and consumes the tag line;
    // the walker records where the tag sits (`NodeKind::BlockQuote`'s
    // `alert`). Today the option enables nothing else.
    opts.insert(Options::ENABLE_GFM);
    // Smart punctuation, as the website renders it: pulldown reports
    // each curled quote, joined dash run and ellipsis as a text event of
    // its own over the source bytes it replaces, which the walker keeps
    // as `NodeKind::Typographic` (`typographic_display`).
    opts.insert(Options::ENABLE_SMART_PUNCTUATION);
    // Heading attributes (`# Title {#id .class}`), as the website takes
    // them: the walker hides the attribute block with the `#`s
    // (`mark_heading_attributes`).
    opts.insert(Options::ENABLE_HEADING_ATTRIBUTES);
    // Footnotes (`[^label]` and `[^label]: note`), as the website renders
    // them, numbered in the same order (`Walker::footnote_number`).
    opts.insert(Options::ENABLE_FOOTNOTES);
    opts
}

/// Each top-level indented code block in `markdown`, as the source range
/// it covers and the code it holds (its lines without their indent). The
/// editor renders indented code as a paragraph; paste rewrites these as
/// fenced blocks (`update::canonicalize_paste_markdown`), the code the
/// website would show. Frontmatter is read as [`parse`] reads it, as
/// metadata kept byte for byte, so an indented line in it is not code.
pub(crate) fn indented_code_blocks(markdown: &str) -> Vec<(Range<usize>, String)> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut current: Option<(Range<usize>, String)> = None;
    let body = body_start(markdown);
    for (event, range) in Parser::new_ext(&markdown[body..], options()).into_offset_iter() {
        let range = range.start + body..range.end + body;
        match event {
            Event::Start(Tag::CodeBlock(CodeBlockKind::Indented)) if depth == 0 => {
                current = Some((range, String::new()));
            }
            Event::Text(text) if current.is_some() => {
                if let Some((_, code)) = current.as_mut() {
                    code.push_str(&text);
                }
            }
            Event::End(TagEnd::CodeBlock) if current.is_some() => {
                out.extend(current.take());
            }
            Event::Start(_) => depth += 1,
            Event::End(_) => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    out
}

/// Where the document's body starts: past its frontmatter, if it opens
/// with one, or at 0. Everything that reads the body as markdown starts
/// here, as [`parse`] does.
pub(crate) fn body_start(markdown: &str) -> usize {
    frontmatter(markdown, options()).map_or(0, |node| node.range.end)
}

#[cfg(test)]
thread_local! {
    /// How many times this thread has called [`parse`], for tests that
    /// hold a pass to the one parse it was given.
    pub(crate) static PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn parse(markdown: &str) -> Vec<SyntaxNode> {
    #[cfg(test)]
    PARSES.with(|n| n.set(n.get() + 1));
    let opts = options();
    let mut walker = Walker::new(markdown);
    let frontmatter = frontmatter(markdown, opts);
    let body_start = frontmatter.as_ref().map_or(0, |node| node.range.end);
    walker.output.extend(frontmatter);
    for (event, range) in Parser::new_ext(&markdown[body_start..], opts).into_offset_iter() {
        walker.handle(event, range.start + body_start..range.end + body_start);
    }
    walker.finish()
}

/// The YAML (`---`) or TOML (`+++`) frontmatter opening `markdown`, as a
/// closed [`NodeKind::CodeBlock`] marked `front_matter`, so it inherits
/// verbatim editing and exemption from soft-break promotion.
///
/// Pulldown stays the authority on what parses as a metadata block — closed,
/// non-empty, no blank first line — but it recognizes one at any block
/// boundary, where `---` is a thematic break to everyone else. So only this
/// probe enables the options: a block at byte 0 is taken from it, and the rest
/// of the document is parsed without them.
fn frontmatter(markdown: &str, opts: Options) -> Option<SyntaxNode> {
    if !markdown.starts_with("---") && !markdown.starts_with("+++") {
        return None;
    }
    let opts = opts
        | Options::ENABLE_YAML_STYLE_METADATA_BLOCKS
        | Options::ENABLE_PLUSES_DELIMITED_METADATA_BLOCKS;
    let (event, range) = Parser::new_ext(markdown, opts).into_offset_iter().next()?;
    let Event::Start(Tag::MetadataBlock(kind)) = event else {
        return None;
    };
    let lang = match kind {
        MetadataBlockKind::YamlStyle => "yaml",
        MetadataBlockKind::PlusesStyle => "toml",
    };

    let content_start = markdown.find('\n')? + 1;
    let closer_start = markdown[..range.end].rfind('\n')? + 1;
    let content_range = content_start..closer_start;
    // Ranged like a fenced block: through the closing line's own newline.
    let end = markdown[range.end..]
        .find('\n')
        .map_or(markdown.len(), |i| range.end + i + 1);

    let mut node = SyntaxNode::new(
        NodeKind::CodeBlock {
            lang: Some(lang.to_string()),
            content_range: content_range.clone(),
            delimiter_ranges: vec![0..content_start - 1, closer_start..range.end],
            info_string_range: None,
            front_matter: true,
        },
        0..end,
    );
    node.children
        .push(SyntaxNode::new(NodeKind::Text, content_range));
    Some(node)
}

struct Frame {
    node: SyntaxNode,
}

/// The deepest a block construct (a quote, a list, an item, a paragraph,
/// …) opens in a parsed tree, counting its ancestors. Markdown nests as
/// deep as its author types — a line of `>`s or `- `s is a level per byte
/// or two — and every pass that walks or copies a node's ancestors (the
/// render walk, its container chains, the chain queries, dropping the
/// tree) works in proportion, so the tree is kept shallow instead.
///
/// Past the budget the source is read as written: a block opening there
/// becomes a paragraph over its whole range, its text where it was and
/// its markup shown as text.
pub const MAX_BLOCK_NESTING: usize = 32;

/// The deepest any node opens: inline constructs (emphasis, links, …)
/// nest within a block's room up to here, and past it add nothing of
/// their own, so their delimiters read as text. A table's rows and cells
/// are exempt, and take at most three levels past their block.
pub const MAX_NESTING: usize = MAX_BLOCK_NESTING + 16;

/// Where the walker is while it reads past the nesting budget.
struct Overflow {
    /// Constructs opened past the budget and not yet closed.
    open: usize,
    /// Whether the outermost of them stands as a literal paragraph frame,
    /// to be committed when it closes.
    literal: bool,
}

struct Walker<'a> {
    source: &'a str,
    stack: Vec<Frame>,
    output: Vec<SyntaxNode>,
    /// Each footnote label's number: the order it first appeared in.
    footnotes: HashMap<String, usize>,
    overflow: Option<Overflow>,
}

/// Whether every node's children (and the top level) run in source order
/// without overlapping, which lets a position query bisect them
/// (`analysis::pick_chain_target`).
fn siblings_are_ordered(nodes: &[SyntaxNode]) -> bool {
    let mut levels = vec![nodes];
    while let Some(level) = levels.pop() {
        if level.windows(2).any(|w| w[0].range.end > w[1].range.start) {
            return false;
        }
        levels.extend(level.iter().map(|n| &n.children[..]));
    }
    true
}

/// A footnote label as pulldown-cmark identifies it: case-insensitive,
/// whitespace runs collapsed. The website keys its numbers the same way
/// (`crates/eidola-www/src/markdown.rs`, `number_footnotes`).
fn footnote_key(label: &str) -> String {
    label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

impl<'a> Walker<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            stack: Vec::new(),
            output: Vec::new(),
            footnotes: HashMap::new(),
            overflow: None,
        }
    }

    /// The number of the footnote `label`, numbering a new label next —
    /// pulldown's own order, so the website numbers it the same. Labels
    /// are one label as pulldown matches them: case aside, and any run of
    /// whitespace one space (`[^A]` is the note `[^a]:`).
    fn footnote_number(&mut self, label: &str) -> usize {
        let key = footnote_key(label);
        let next = self.footnotes.len() + 1;
        *self.footnotes.entry(key).or_insert(next)
    }

    fn finish(mut self) -> Vec<SyntaxNode> {
        let output = std::mem::take(&mut self.output);
        debug_assert!(
            siblings_are_ordered(&output),
            "sibling nodes overlap or run out of order"
        );
        output
    }

    fn handle(&mut self, event: Event<'_>, range: Range<usize>) {
        match event {
            Event::Start(tag) => self.start(tag, range),
            Event::End(end) => self.end(end),
            // Past the nesting budget the walker is inside text read as
            // written: a block-shaped leaf there (a task marker for an
            // item never opened, a rule, display math) is its source text.
            Event::TaskListMarker(_) | Event::Rule | Event::DisplayMath(_)
                if self.overflow.is_some() =>
            {
                self.commit_leaf(SyntaxNode::new(NodeKind::Text, range));
            }
            Event::Text(text) => {
                let kind = match typographic_display(&self.source[range.clone()], &text) {
                    Some(display) => NodeKind::Typographic { display },
                    None => NodeKind::Text,
                };
                self.commit_leaf(SyntaxNode::new(kind, range));
            }
            Event::SoftBreak => self.commit_leaf(SyntaxNode::new(NodeKind::SoftBreak, range)),
            Event::HardBreak => self.commit_leaf(SyntaxNode::new(NodeKind::HardBreak, range)),
            Event::Code(_) => {
                let kind = self.inline_code_kind(&range);
                self.commit_leaf(SyntaxNode::new(kind, range));
            }
            Event::InlineMath(_) => {
                let (trimmed, kind) = self.math_kind(&range, /*display=*/ false);
                self.commit_leaf(SyntaxNode::new(kind, trimmed));
            }
            Event::DisplayMath(_) => {
                let (trimmed, kind) = self.math_kind(&range, /*display=*/ true);
                self.commit_leaf(SyntaxNode::new(kind, trimmed));
            }
            Event::Rule => self.commit_leaf(SyntaxNode::new(NodeKind::ThematicBreak, range)),
            Event::TaskListMarker(checked) => self.set_task_marker(checked, &range),
            Event::InlineHtml(html) if html.starts_with("<!--") => {
                self.commit_leaf(SyntaxNode::new(NodeKind::HtmlComment, range));
            }
            Event::FootnoteReference(label) => {
                let number = self.footnote_number(&label);
                self.commit_leaf(SyntaxNode::new(
                    NodeKind::FootnoteReference { number },
                    range,
                ));
            }
            // For now, anything we don't model becomes plain text so cursor
            // geometry on the source bytes still works.
            _ => self.commit_leaf(SyntaxNode::new(NodeKind::Text, range)),
        }
    }

    fn start(&mut self, tag: Tag<'_>, range: Range<usize>) {
        if let Some(overflow) = self.overflow.as_mut() {
            overflow.open += 1;
            return;
        }
        let over_budget = match tag {
            Tag::TableHead | Tag::TableRow | Tag::TableCell => None,
            Tag::Emphasis
            | Tag::Strong
            | Tag::Strikethrough
            | Tag::Highlight
            | Tag::Superscript
            | Tag::Subscript
            | Tag::Link { .. }
            | Tag::Image { .. } => (self.stack.len() >= MAX_NESTING).then_some(false),
            _ => (self.stack.len() >= MAX_BLOCK_NESTING).then_some(true),
        };
        if let Some(literal) = over_budget {
            if literal {
                self.push_frame(SyntaxNode::new(NodeKind::Paragraph, range));
            }
            self.overflow = Some(Overflow { open: 1, literal });
            return;
        }
        match tag {
            Tag::Paragraph => self.push_frame(SyntaxNode::new(NodeKind::Paragraph, range)),
            Tag::Heading {
                level,
                id,
                classes,
                attrs,
            } => {
                let has_attributes = id.is_some() || !classes.is_empty() || !attrs.is_empty();
                let mut kind = self.heading_kind(level as u8, &range);
                if has_attributes {
                    self.mark_heading_attributes(&mut kind, &range);
                }
                self.push_frame(SyntaxNode::new(kind, range));
            }
            Tag::CodeBlock(CodeBlockKind::Fenced(lang)) => {
                let kind = self.fenced_code_block_kind(&range, Some(lang.into_string()));
                self.push_frame(SyntaxNode::new(kind, range));
            }
            Tag::CodeBlock(CodeBlockKind::Indented) => {
                // Indented code blocks aren't a first-class construct yet —
                // treat them as plain paragraphs so cursor geometry still
                // works on the source bytes.
                self.push_frame(SyntaxNode::new(NodeKind::Paragraph, range));
            }
            Tag::BlockQuote(alert) => {
                let kind = self.blockquote_kind(&range, alert);
                self.push_frame(SyntaxNode::new(kind, range));
            }
            Tag::List(start) => {
                let kind = match start {
                    Some(n) => ListKind::Ordered { start: n },
                    None => ListKind::Unordered,
                };
                self.push_frame(SyntaxNode::new(NodeKind::List { kind }, range));
            }
            Tag::Item => {
                let marker_range = self.list_item_marker_range(&range);
                self.push_frame(SyntaxNode::new(
                    NodeKind::ListItem {
                        marker_range,
                        task: None,
                    },
                    range,
                ));
            }
            Tag::Link { dest_url, .. } => {
                let (delim, text_range) = self.link_delimiters(&range);
                self.push_frame(SyntaxNode::new(
                    NodeKind::Link {
                        delimiter_ranges: delim,
                        text_range,
                        dest_url: dest_url.into_string(),
                    },
                    range,
                ));
            }
            Tag::Image { dest_url, .. } => {
                let (delim, alt_range) = self.image_delimiters(&range);
                self.push_frame(SyntaxNode::new(
                    NodeKind::Image {
                        delimiter_ranges: delim,
                        alt_range,
                        dest_url: dest_url.into_string(),
                    },
                    range,
                ));
            }
            Tag::Table(alignments) => {
                let alignments = alignments
                    .into_iter()
                    .map(|a| match a {
                        Alignment::None => TableAlignment::None,
                        Alignment::Left => TableAlignment::Left,
                        Alignment::Center => TableAlignment::Center,
                        Alignment::Right => TableAlignment::Right,
                    })
                    .collect();
                self.push_frame(SyntaxNode::new(NodeKind::Table { alignments }, range));
            }
            Tag::TableHead => {
                self.push_frame(SyntaxNode::new(
                    NodeKind::TableRow { is_header: true },
                    range,
                ));
            }
            Tag::TableRow => {
                self.push_frame(SyntaxNode::new(
                    NodeKind::TableRow { is_header: false },
                    range,
                ));
            }
            Tag::TableCell => {
                // Pulldown synthesizes empty trailing cells for rows
                // narrower than the column count, giving them
                // degenerate ranges *past* the row's trailing `\n`
                // (e.g. cell `31..31` on a row spanning `24..31`).
                // Clamp such a range back to the enclosing row's end
                // (minus its trailing newline) so every cell range
                // stays inside the row's line.
                let clamped = self.clamp_cell_range_to_row(range);
                self.push_frame(SyntaxNode::new(NodeKind::TableCell, clamped));
            }
            Tag::Emphasis => {
                let (delim, content) = self.symmetric_delimiters(&range, 1);
                self.push_frame(SyntaxNode::new(
                    NodeKind::Emphasis {
                        delimiter_ranges: delim,
                        content_range: content,
                    },
                    range,
                ));
            }
            Tag::Strong => {
                let (delim, content) = self.symmetric_delimiters(&range, 2);
                self.push_frame(SyntaxNode::new(
                    NodeKind::Strong {
                        delimiter_ranges: delim,
                        content_range: content,
                    },
                    range,
                ));
            }
            Tag::Strikethrough => {
                let (delim, content) = self.symmetric_delimiters(&range, 2);
                self.push_frame(SyntaxNode::new(
                    NodeKind::Strikethrough {
                        delimiter_ranges: delim,
                        content_range: content,
                    },
                    range,
                ));
            }
            Tag::HtmlBlock => {
                let comments = html_comments(self.source, &range);
                self.push_frame(SyntaxNode::new(NodeKind::HtmlBlock { comments }, range));
            }
            Tag::FootnoteDefinition(label) => {
                let number = self.footnote_number(&label);
                // `[^label]:` and the spaces after it, up to the note. The
                // separator is the colon after the label's closing bracket:
                // a label may hold a colon of its own (`[^a:b]`) and an
                // escaped bracket (`[^a\]b]`).
                let bytes = self.source.as_bytes();
                let mut end = range.start;
                while end < range.end && bytes[end] != b']' {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                end = (end + 2).min(range.end);
                while end < range.end && (bytes[end] == b' ' || bytes[end] == b'\t') {
                    end += 1;
                }
                self.push_frame(SyntaxNode::new(
                    NodeKind::FootnoteDefinition {
                        number,
                        marker_range: range.start..end,
                    },
                    range,
                ));
            }
            // Unhandled containers — treat as a paragraph for now so children
            // still flow through. A future phase will add real handling.
            _ => self.push_frame(SyntaxNode::new(NodeKind::Paragraph, range)),
        }
    }

    fn end(&mut self, _end: TagEnd) {
        if let Some(overflow) = self.overflow.as_mut() {
            overflow.open -= 1;
            if overflow.open > 0 {
                return;
            }
            let literal = overflow.literal;
            self.overflow = None;
            if !literal {
                return;
            }
        }
        if let Some(frame) = self.stack.pop() {
            self.commit(frame.node);
        }
    }

    fn push_frame(&mut self, node: SyntaxNode) {
        self.stack.push(Frame { node });
    }

    fn commit_leaf(&mut self, node: SyntaxNode) {
        self.commit(node);
    }

    fn commit(&mut self, node: SyntaxNode) {
        if let Some(top) = self.stack.last_mut() {
            top.node.children.push(node);
        } else {
            self.output.push(node);
        }
    }

    /// Clamp a `TableCell` range into its enclosing `TableRow`'s
    /// line (the row range minus its trailing newline). Pulldown's
    /// synthesized empty cells for short rows carry ranges past the
    /// row's `\n`; a degenerate range clamps to the row content end.
    fn clamp_cell_range_to_row(&self, range: Range<usize>) -> Range<usize> {
        let Some(row) = self
            .stack
            .iter()
            .rev()
            .find(|f| matches!(f.node.kind, NodeKind::TableRow { .. }))
        else {
            return range;
        };
        let mut row_content_end = row.node.range.end;
        if row_content_end > row.node.range.start
            && self.source.as_bytes().get(row_content_end - 1) == Some(&b'\n')
        {
            row_content_end -= 1;
        }
        let end = range.end.min(row_content_end);
        let start = range.start.min(end);
        start..end
    }

    fn slice(&self, r: &Range<usize>) -> &str {
        let end = r.end.min(self.source.len());
        let start = r.start.min(end);
        &self.source[start..end]
    }

    /// A heading's attribute block (`# Title {#id .class}`) is markup, as
    /// the website treats it (it becomes the heading's id and class): a
    /// delimiter hidden with the `#`s, its leading whitespace included,
    /// and taken out of the content.
    fn mark_heading_attributes(&self, kind: &mut NodeKind, range: &Range<usize>) {
        let NodeKind::Heading {
            content_range,
            delimiter_ranges,
            ..
        } = kind
        else {
            return;
        };
        let line_end = self
            .slice(range)
            .find('\n')
            .map_or(range.end, |i| range.start + i);
        let line = &self.source[content_range.start.min(line_end)..line_end];
        // A CRLF line's `\r` is its ending, not its content.
        let trimmed = line.trim_end_matches([' ', '\t', '\r']);
        if !trimmed.ends_with('}') {
            return;
        }
        let Some(open) = trimmed.rfind('{') else {
            return;
        };
        let base = content_range.start.min(line_end);
        let block_end = base + trimmed.len();
        let ws_start = base + trimmed[..open].trim_end_matches([' ', '\t']).len();
        delimiter_ranges.push(ws_start..block_end);
        content_range.end = content_range.end.min(ws_start);
    }

    fn heading_kind(&self, level: u8, range: &Range<usize>) -> NodeKind {
        // ATX only — we don't normalize setext yet.
        let text = self.slice(range);
        let bytes = text.as_bytes();
        if bytes.first().copied() == Some(b'#') {
            let mut delim_len = 0;
            while delim_len < bytes.len() && bytes[delim_len] == b'#' {
                delim_len += 1;
            }
            while delim_len < bytes.len() && (bytes[delim_len] == b' ' || bytes[delim_len] == b'\t')
            {
                delim_len += 1;
            }
            let abs_delim = range.start..range.start + delim_len;
            let content = abs_delim.end..range.end;
            NodeKind::Heading {
                level,
                content_range: content,
                delimiter_ranges: vec![abs_delim],
            }
        } else {
            // Setext heading — minimum-viable: treat as a heading whose
            // delimiter is the underline run on the last line. We don't
            // normalize to ATX yet.
            if let Some(idx) = text.rfind('\n') {
                let content_end = range.start + idx;
                let underline_start = range.start + idx + 1;
                NodeKind::Heading {
                    level,
                    content_range: range.start..content_end,
                    delimiter_ranges: vec![underline_start..range.end],
                }
            } else {
                NodeKind::Heading {
                    level,
                    content_range: range.clone(),
                    delimiter_ranges: Vec::new(),
                }
            }
        }
    }

    fn symmetric_delimiters(
        &self,
        range: &Range<usize>,
        width: usize,
    ) -> (Vec<Range<usize>>, Range<usize>) {
        let len = range.end.saturating_sub(range.start);
        let w = width.min(len / 2);
        let opening = range.start..range.start + w;
        let closing = range.end - w..range.end;
        let content = opening.end..closing.start;
        (vec![opening, closing], content)
    }

    /// Identify the opening / closing fence and the inner content of a
    /// fenced code block. pulldown-cmark gives us `range` covering the
    /// whole construct (including fences and any trailing `\n`), and the
    /// info string (`lang`). We scan the bytes to:
    ///
    /// * locate the opening fence — the leading run of `` ` `` or `~`,
    ///   together with any info string and the `\n` that ends the
    ///   opening line (treated as a single delimiter range that the
    ///   renderer hides outside / dims inside);
    /// * locate the closing fence — the trailing run of the same
    ///   character on its own line, together with any preceding `\n`;
    /// * everything between is `content_range`.
    ///
    /// An *unterminated* fenced block (the file ends before the closing
    /// fence) is supported: there is one delimiter range (the opener)
    /// and the content runs to `range.end`. CommonMark allows this and
    /// pulldown-cmark emits the `CodeBlock` tag even when the closing
    /// fence is absent.
    fn fenced_code_block_kind(&self, range: &Range<usize>, lang: Option<String>) -> NodeKind {
        let bytes = self.source.as_bytes();
        let start = range.start;
        let end = range.end;

        // Opening fence character: the first non-whitespace byte at the
        // start of `range`. We tolerate up to 3 leading spaces of
        // indentation per CommonMark, so scan past them first.
        let mut p = start;
        while p < end && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        let fence_char = bytes.get(p).copied().unwrap_or(b'`');

        // Opening fence run: one or more `fence_char`s.
        while p < end && bytes[p] == fence_char {
            p += 1;
        }
        // End of the fence-char run is also the start of any info
        // string. The renderer hides the fence run when the cursor
        // is outside the construct *but* keeps the info string
        // visible (so a reader sees the language tag), so the two
        // halves of the opener line need separate ranges.
        let opener_fence_end = p;
        // Info string + rest of opening line. The opener delimiter
        // ends *before* the trailing `\n` so it stays on a single
        // line, matching how the closer delimiter is shaped (also
        // pre-newline). The element layer's hidden-range lookup is
        // per-line and matches `r.end <= line_logical_end`, so an
        // opener that included the `\n` would silently fail the
        // match and render the fence text instead of hiding it.
        while p < end && bytes[p] != b'\n' {
            p += 1;
        }
        let opener_end = p;
        let after_opener_newline = if p < end && bytes[p] == b'\n' {
            p + 1
        } else {
            p
        };
        // The info string is everything between the fence run and
        // the trailing newline of the opener line. Pulldown's `lang`
        // is this same span trimmed of leading/trailing whitespace —
        // we keep the *un-trimmed* span here because the renderer
        // shapes raw bytes (a reader expects to see exactly what
        // they typed). `None` when empty, so the renderer can skip
        // dim/visibility logic for blocks without an info string.
        let info_string_range = if opener_fence_end < opener_end {
            Some(opener_fence_end..opener_end)
        } else {
            None
        };

        // Closing fence: walk back from `end` over a trailing `\n`,
        // then over a run of `fence_char`s, then over leading spaces /
        // tabs on that line. If we land on a `\n` before any
        // `fence_char` was consumed, there's no closing fence.
        let mut q = end;
        // Strip exactly one trailing `\n` if present (CommonMark allows
        // pulldown to either include or exclude it depending on whether
        // the file ends mid-block).
        if q > after_opener_newline && bytes[q - 1] == b'\n' {
            q -= 1;
        }
        // Scan back over fence chars on the closing line.
        let mut closing_fence_start = q;
        while closing_fence_start > opener_end && bytes[closing_fence_start - 1] == fence_char {
            closing_fence_start -= 1;
        }
        let has_closing_fence = closing_fence_start < q;
        // Skip indentation on the closing fence line. The `\n` that
        // ends the *previous* line stays in `content_range` — it's the
        // EOL of the last code line, not part of the closing fence.
        let mut closing_indent_start = closing_fence_start;
        if has_closing_fence {
            while closing_indent_start > after_opener_newline
                && (bytes[closing_indent_start - 1] == b' '
                    || bytes[closing_indent_start - 1] == b'\t')
            {
                closing_indent_start -= 1;
            }
        }

        let lang = lang.map(|s| s.trim().to_string());

        // The opener delimiter range covers *only* the fence-char run
        // (e.g. ` ``` `, not ` ```rust `). The info string is
        // tracked separately in `info_string_range` so the renderer
        // can hide the fence chars when the cursor is outside the
        // construct while keeping the info string visible.
        let opener_fence = start..opener_fence_end;

        if has_closing_fence {
            // The closer delimiter spans the closing fence line *up
            // to but not including* the trailing `\n`. `q` points
            // at the closing line's post-fence trailing-whitespace
            // boundary (i.e. its logical end before the trailing
            // `\n`).
            let closer = closing_indent_start..q;
            let content_range = after_opener_newline..closing_indent_start;
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges: vec![opener_fence, closer],
                info_string_range,
                front_matter: false,
            }
        } else {
            // Unterminated — one delimiter (the opener fence) and
            // content runs to the end of the parser-reported range.
            let content_range = after_opener_newline..end;
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges: vec![opener_fence],
                info_string_range,
                front_matter: false,
            }
        }
    }

    /// Build the `prefix_ranges` for a blockquote spanning `range`. Each
    /// element is the `>` (and optional trailing space) that introduces
    /// *this* blockquote level on a single line, in source order. Outer
    /// blockquote markers belong to ancestor `BlockQuote` nodes — we
    /// skip past `outer_depth` of them per line. Lazy continuation
    /// lines (paragraph continuations without a `>` for this depth)
    /// contribute no entry; the renderer treats them as regular content
    /// lines, which is what CommonMark intends.
    fn blockquote_kind(&self, range: &Range<usize>, alert: Option<BlockQuoteKind>) -> NodeKind {
        let outer_depth = self
            .stack
            .iter()
            .filter(|f| matches!(f.node.kind, NodeKind::BlockQuote { .. }))
            .count();
        let prefix_ranges = self.blockquote_prefix_ranges(range, outer_depth);
        let alert = alert.and_then(|kind| {
            let tag_range = self.alert_tag_range(range)?;
            Some(Alert {
                kind: match kind {
                    BlockQuoteKind::Note => AlertKind::Note,
                    BlockQuoteKind::Tip => AlertKind::Tip,
                    BlockQuoteKind::Important => AlertKind::Important,
                    BlockQuoteKind::Warning => AlertKind::Warning,
                    BlockQuoteKind::Caution => AlertKind::Caution,
                },
                tag_range,
            })
        });
        NodeKind::BlockQuote {
            prefix_ranges,
            alert,
        }
    }

    /// Where an alert's `[!KIND]` tag sits: the first `[!` on the quote's
    /// opening line, from where the quote starts, through the `]` that
    /// closes it. The quote's own range starts at its `>` even mid-line
    /// (`- > [!NOTE]`, where no prefix range is collected for the opening
    /// line), so the search never looks at a later line's brackets.
    /// Pulldown has already decided the line is an alert tag; this only
    /// locates its bytes.
    fn alert_tag_range(&self, range: &Range<usize>) -> Option<Range<usize>> {
        let bytes = self.source.as_bytes();
        let from = range.start;
        let line_end = bytes[from..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |i| from + i);
        let start = from + bytes[from..line_end].windows(2).position(|w| w == b"[!")?;
        let end = start + bytes[start..line_end].iter().position(|&b| b == b']')? + 1;
        Some(start..end)
    }

    /// Locate the marker bytes (e.g. `- `, `* `, `1. `) that introduce
    /// the list item spanning `range`. Pulldown's Item range starts
    /// at the *very* first byte of the item line (any leading
    /// whitespace + the marker character(s) + the optional trailing
    /// space), so we scan forward over leading spaces, the marker
    /// run, and a single trailing space.
    ///
    /// CommonMark marker shapes:
    ///   - Bullet: one of `-`, `*`, `+`
    ///   - Ordered: one or more digits followed by `.` or `)`
    ///
    /// In both forms the marker character(s) are followed by at least
    /// one space (or tab) before the content. We consume exactly one
    /// trailing space — the rest, if any, are content indentation.
    fn list_item_marker_range(&self, range: &Range<usize>) -> Range<usize> {
        let bytes = self.source.as_bytes();
        let mut q = range.start;
        // Up to 3 leading spaces of indent precede the marker.
        let mut indent = 0;
        while q < range.end && bytes[q] == b' ' && indent < 3 {
            q += 1;
            indent += 1;
        }
        let marker_start = q;
        if q < range.end && (bytes[q] == b'-' || bytes[q] == b'*' || bytes[q] == b'+') {
            q += 1;
        } else {
            while q < range.end && bytes[q].is_ascii_digit() {
                q += 1;
            }
            if q < range.end && (bytes[q] == b'.' || bytes[q] == b')') {
                q += 1;
            }
        }
        if q < range.end && bytes[q] == b' ' {
            q += 1;
        }
        marker_start..q
    }

    /// Compute delimiter / content ranges for an inline (`$..$`) or
    /// display (`$$..$$`) math construct. Pulldown's range covers the
    /// full construct including the `$` delimiter run; we count the
    /// leading `$` run to find the opener boundary and the trailing
    /// `$` run to find the closer. For display math, the run length
    /// is 2 on each side; for inline, it's 1. We *don't* assume the
    /// run length matches the mode — pulldown has already validated
    /// that — but counting handles the rare degenerate case (e.g.
    /// inline math whose source happens to span more bytes than
    /// expected).
    ///
    /// Returns the *trimmed* range alongside the `NodeKind`. The fork's
    /// `parse_display_math_block` includes the trailing `\n` (plus a
    /// skipped blank line) past the closer in its event range, so the
    /// raw pulldown range can extend past the last `$` of the closer.
    /// We strip leading / trailing ASCII whitespace once, use those
    /// trimmed bounds to project `delimiter_ranges` and `content_range`,
    /// and return the same trimmed range to the caller so
    /// `SyntaxNode::new(kind, range)` carries a range that *agrees*
    /// with `delimiter_ranges` / `content_range`. Without this the
    /// inclusive-overlap edit-mode test (`cursor.overlaps(&math.range)`)
    /// would fire when the cursor parks on the byte immediately after
    /// the construct's closer line — flipping math into edit mode while
    /// the cursor logically lives on the next block.
    fn math_kind(&self, range: &Range<usize>, display: bool) -> (Range<usize>, NodeKind) {
        let bytes = self.source.as_bytes();
        let mut start = range.start;
        let mut end = range.end;
        while start < end && bytes[start].is_ascii_whitespace() {
            start += 1;
        }
        while end > start && bytes[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        let mut p = start;
        while p < end && bytes[p] == b'$' {
            p += 1;
        }
        let opener_end = p;
        let mut q = end;
        while q > opener_end && bytes[q - 1] == b'$' {
            q -= 1;
        }
        let closer_start = q;
        let opener = start..opener_end;
        let closer = closer_start..end;
        let content = opener_end..closer_start;
        let kind = if display {
            NodeKind::DisplayMath {
                delimiter_ranges: vec![opener, closer],
                content_range: content,
            }
        } else {
            NodeKind::InlineMath {
                delimiter_ranges: vec![opener, closer],
                content_range: content,
            }
        };
        (start..end, kind)
    }

    /// Compute delimiter and content ranges for an inline code span.
    ///
    /// Pulldown's `Event::Code(text)` reports the *full* construct
    /// range — opening backticks, optional leading space, content,
    /// optional trailing space, closing backticks. CommonMark allows
    /// any number of opening backticks (n) so long as the closer
    /// uses the same n. We detect by counting the leading run of
    /// `` ` `` from `range.start`; the closer is the symmetric run
    /// at the trailing edge.
    ///
    /// Spec edge case: if the content begins with a space and ends
    /// with a space *and* contains a non-space, exactly one leading
    /// and trailing space is stripped. We don't reflect that
    /// stripping in `content_range` because the renderer shapes raw
    /// bytes — the user expects to see what they typed inside the
    /// span. The visual stripping only matters at HTML render time.
    fn inline_code_kind(&self, range: &Range<usize>) -> NodeKind {
        let bytes = self.source.as_bytes();
        let mut p = range.start;
        while p < range.end && bytes[p] == b'`' {
            p += 1;
        }
        let opener_end = p;
        let mut q = range.end;
        while q > opener_end && bytes[q - 1] == b'`' {
            q -= 1;
        }
        let closer_start = q;
        let opener = range.start..opener_end;
        let closer = closer_start..range.end;
        let content = opener_end..closer_start;
        NodeKind::InlineCode {
            delimiter_ranges: vec![opener, closer],
            content_range: content,
        }
    }

    /// Compute delimiter ranges for an inline link `[text](url)`.
    ///
    /// Pulldown's `Tag::Link` range covers the whole construct from
    /// `[` through `)`. We split it into:
    /// * `[` opening bracket (1 byte)
    /// * `](url "title"?)` middle + closing — covers the closing `]`
    ///   through the trailing `)` so the entire URL portion hides
    ///   when the cursor is outside the link.
    ///
    /// Reference / collapsed links (`[text]`, `[text][label]`) use
    /// the same shape minus the `(url)` portion; we still produce
    /// two delimiter ranges (opening `[` and the trailing `]` /
    /// `][label]`) so the cursor rule treats them uniformly. The
    /// text in between is `text_range`.
    fn link_delimiters(&self, range: &Range<usize>) -> (Vec<Range<usize>>, Range<usize>) {
        let bytes = self.source.as_bytes();
        let len = range.end.saturating_sub(range.start);
        // An autolink (`<https://…>`, `<a@b.c>`): its angle brackets
        // are its delimiters, so they hide as the website drops them.
        if len >= 2
            && bytes.get(range.start).copied() == Some(b'<')
            && bytes.get(range.end - 1).copied() == Some(b'>')
        {
            return (
                vec![range.start..range.start + 1, range.end - 1..range.end],
                range.start + 1..range.end - 1,
            );
        }
        if len < 2 || bytes.get(range.start).copied() != Some(b'[') {
            // Other unusual shapes fall back to a no-delimiter span so
            // cursor geometry still works on the bytes.
            return (Vec::new(), range.clone());
        }
        // Find the matching `]` — first unescaped `]` after the
        // opening `[`. We scan forward respecting backslash escapes
        // so `[a\]b](u)` finds the second `]`. Nested `[ ]` aren't
        // valid in the link text per spec.
        let mut p = range.start + 1;
        while p < range.end {
            if bytes[p] == b'\\' && p + 1 < range.end {
                p += 2;
                continue;
            }
            if bytes[p] == b']' {
                break;
            }
            p += 1;
        }
        if p >= range.end {
            // No closing `]` inside the parser-reported range —
            // unusual; fall back.
            return (Vec::new(), range.clone());
        }
        let opener = range.start..range.start + 1;
        let closer = p..range.end;
        let text_range = opener.end..p;
        (vec![opener, closer], text_range)
    }

    /// Compute delimiter and alt-text ranges for an inline image
    /// `![alt](url)`. Pulldown's `Tag::Image` range covers the whole
    /// construct from `!` through `)`. We split it into:
    /// * `![` opening bracket (2 bytes — the bang plus the `[`)
    /// * `](url "title"?)` — the closing `]` through the trailing
    ///   `)`, so the entire destination portion hides when the
    ///   cursor is outside the construct.
    ///
    /// The alt text lives between the two delimiter ranges. Reference
    /// / collapsed images (`![alt]`, `![alt][label]`) follow the same
    /// shape; the trailing delimiter covers whatever follows `]`.
    fn image_delimiters(&self, range: &Range<usize>) -> (Vec<Range<usize>>, Range<usize>) {
        let bytes = self.source.as_bytes();
        let len = range.end.saturating_sub(range.start);
        if len < 3
            || bytes.get(range.start).copied() != Some(b'!')
            || bytes.get(range.start + 1).copied() != Some(b'[')
        {
            // Unusual shape — fall back to a no-delimiter span so
            // cursor geometry still works on the bytes.
            return (Vec::new(), range.clone());
        }
        // Find the matching `]` — first unescaped `]` after `![`.
        let mut p = range.start + 2;
        while p < range.end {
            if bytes[p] == b'\\' && p + 1 < range.end {
                p += 2;
                continue;
            }
            if bytes[p] == b']' {
                break;
            }
            p += 1;
        }
        if p >= range.end {
            return (Vec::new(), range.clone());
        }
        let opener = range.start..range.start + 2;
        let closer = p..range.end;
        let alt_range = opener.end..p;
        (vec![opener, closer], alt_range)
    }

    /// Mark the currently-open `Item` frame as a task item. Pulldown
    /// emits `Event::TaskListMarker(checked)` as the *first* event
    /// inside an `Item` whose first content is `[ ]` / `[x]` / `[X]`.
    ///
    /// We *don't* extend `marker_range` here — that field drives
    /// continuation-indent math (`- ` is 2 bytes, so continuation
    /// lines carry 2 spaces of indent in standard GFM task lists),
    /// and inflating it to 6 would produce a phantom 6-space
    /// continuation requirement. Instead we just record the `task`
    /// bit; the renderer locates the `[x] ` bytes on the first line
    /// (immediately after the bullet) and hides them as task-marker
    /// chrome separately from the bullet's own hide pass.
    fn set_task_marker(&mut self, checked: bool, _marker_range: &Range<usize>) {
        // A tight item reports its marker directly; a loose one (items a
        // blank line apart) reports it as the first thing in the item's
        // paragraph. Either way the task belongs to the item.
        let depth = self.stack.len();
        let item = match self.stack.last().map(|f| &f.node.kind) {
            Some(NodeKind::Paragraph) if depth >= 2 => depth - 2,
            _ => depth.wrapping_sub(1),
        };
        let Some(frame) = self.stack.get_mut(item) else {
            return;
        };
        let NodeKind::ListItem { task, .. } = &mut frame.node.kind else {
            return;
        };
        *task = Some(checked);
    }

    fn blockquote_prefix_ranges(
        &self,
        range: &Range<usize>,
        outer_depth: usize,
    ) -> Vec<Range<usize>> {
        let bytes = self.source.as_bytes();
        let mut out = Vec::new();
        // pulldown-cmark gives a *nested* blockquote's range starting
        // mid-line (right after the outer's `>` markers), so on the
        // first line the inner range can begin at byte 2 even though
        // the source line begins at byte 0. Walking back to the prior
        // `\n` (or doc start) gives us the real line origin so the
        // outer-depth skip walks past the same `>`s the parent node
        // already claimed.
        let mut p = range.start;
        while p < range.end {
            let mut line_start = p;
            while line_start > 0 && bytes[line_start - 1] != b'\n' {
                line_start -= 1;
            }
            let mut line_end = p.max(line_start);
            while line_end < bytes.len() && bytes[line_end] != b'\n' {
                line_end += 1;
            }
            let mut q = line_start;
            let mut found = 0;
            // CommonMark allows up to 3 leading spaces of indent before
            // each `>`, plus an optional single trailing space the
            // marker consumes.
            loop {
                let mut indent = 0;
                while q < line_end && bytes[q] == b' ' && indent < 3 {
                    q += 1;
                    indent += 1;
                }
                if q < line_end && bytes[q] == b'>' {
                    let marker_start = q;
                    q += 1;
                    if q < line_end && bytes[q] == b' ' {
                        q += 1;
                    }
                    if found == outer_depth {
                        out.push(marker_start..q);
                        break;
                    }
                    found += 1;
                } else {
                    // Lazy continuation line — no marker for this depth.
                    break;
                }
            }
            p = line_end + 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frontmatter_of(source: &str) -> Option<SyntaxNode> {
        parse(source)
            .into_iter()
            .next()
            .filter(|n| matches!(n.kind, NodeKind::CodeBlock { .. }))
    }

    #[test]
    fn frontmatter_is_shaped_like_a_closed_fence() {
        let source = "---\ntitle: x\ntags: [a]\n---\n\n# Body\n";
        let nodes = parse(source);
        assert_eq!(nodes[0].range, 0..27);
        let NodeKind::CodeBlock {
            lang,
            content_range,
            delimiter_ranges,
            info_string_range,
            ..
        } = &nodes[0].kind
        else {
            panic!("{:?}", nodes[0].kind);
        };
        assert_eq!(lang.as_deref(), Some("yaml"));
        assert_eq!(&source[content_range.clone()], "title: x\ntags: [a]\n");
        assert_eq!(delimiter_ranges, &[0..3, 23..26]);
        assert_eq!(*info_string_range, None);
        assert!(
            matches!(nodes[1].kind, NodeKind::Heading { level: 1, .. }),
            "the body's offsets are the document's"
        );
        assert_eq!(nodes[1].range.start, 28);
    }

    #[test]
    fn frontmatter_takes_every_conventional_closing() {
        for (source, lang) in [
            ("---\na: 1\n---", "yaml"),
            ("---  \na: 1\n---  \nBody\n", "yaml"),
            ("---\na: 1\n...\nBody\n", "yaml"),
            ("---\na: 1\n\nb: 2\n---\n", "yaml"),
            ("+++\na = 1\n+++\n", "toml"),
        ] {
            let node = frontmatter_of(source).unwrap_or_else(|| panic!("{source:?}"));
            let NodeKind::CodeBlock {
                lang: found,
                delimiter_ranges,
                ..
            } = node.kind
            else {
                unreachable!();
            };
            assert_eq!(found.as_deref(), Some(lang), "{source:?}");
            assert_eq!(delimiter_ranges.len(), 2, "{source:?}");
        }
    }

    #[test]
    fn dashes_that_are_not_frontmatter_stay_thematic_breaks() {
        for source in [
            "---\n",
            "---\n---\nBody\n",
            "---\n\na: 1\n---\n",
            "---\ntitle: unclosed\n\nBody\n",
            " ---\na: 1\n---\n",
            "----\na: 1\n----\n",
        ] {
            assert!(frontmatter_of(source).is_none(), "{source:?}");
        }
    }

    #[test]
    fn a_metadata_shaped_block_after_the_first_byte_is_ordinary_markdown() {
        let nodes = parse("Intro\n\n---\na: 1\n---\n\nAfter\n");
        assert!(matches!(nodes[1].kind, NodeKind::ThematicBreak));
        assert!(matches!(nodes[2].kind, NodeKind::Heading { level: 2, .. }));

        let nodes = parse("---\na: 1\n---\n\n---\nb: 2\n---\n");
        assert!(matches!(nodes[0].kind, NodeKind::CodeBlock { .. }));
        assert!(
            matches!(nodes[1].kind, NodeKind::ThematicBreak),
            "only the opening block is frontmatter: {nodes:?}"
        );
    }

    fn first(nodes: &[SyntaxNode]) -> &SyntaxNode {
        nodes.first().expect("at least one block")
    }

    #[test]
    fn parses_atx_heading() {
        let nodes = parse("# Hello\n");
        assert_eq!(nodes.len(), 1);
        match &first(&nodes).kind {
            NodeKind::Heading {
                level,
                content_range,
                delimiter_ranges,
            } => {
                assert_eq!(*level, 1);
                assert_eq!(delimiter_ranges.len(), 1);
                assert_eq!(delimiter_ranges[0], 0..2);
                assert_eq!(content_range.start, 2);
            }
            other => panic!("expected heading, got {other:?}"),
        }
    }

    #[test]
    fn parses_paragraph_with_strong_emphasis_and_strike() {
        let src = "a **bold** *em* ~~no~~";
        let nodes = parse(src);
        let para = first(&nodes);
        assert!(matches!(para.kind, NodeKind::Paragraph));
        let kinds: Vec<_> = para.children.iter().map(|c| &c.kind).collect();
        assert!(kinds.iter().any(|k| matches!(k, NodeKind::Strong { .. })));
        assert!(kinds.iter().any(|k| matches!(k, NodeKind::Emphasis { .. })));
        assert!(
            kinds
                .iter()
                .any(|k| matches!(k, NodeKind::Strikethrough { .. }))
        );

        for child in &para.children {
            if let NodeKind::Strong {
                delimiter_ranges,
                content_range,
            } = &child.kind
            {
                assert_eq!(&src[delimiter_ranges[0].clone()], "**");
                assert_eq!(&src[content_range.clone()], "bold");
            }
        }
    }

    #[test]
    fn empty_input_produces_no_blocks() {
        assert!(parse("").is_empty());
    }

    #[test]
    fn parses_fenced_code_block_with_language() {
        // pulldown reports `range` from the opening fence through the
        // closing fence — the trailing `\n` after the closing fence is
        // outside the construct (it's the same one-trailing-newline
        // behavior paragraphs have, handled in the renderer's empty-
        // paragraph injection).
        let src = "```rust\nfn x() {}\n```\n";
        let nodes = parse(src);
        assert_eq!(nodes.len(), 1);
        match &first(&nodes).kind {
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges,
                info_string_range,
                ..
            } => {
                assert_eq!(lang.as_deref(), Some("rust"));
                assert_eq!(&src[content_range.clone()], "fn x() {}\n");
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "```");
                assert_eq!(&src[delimiter_ranges[1].clone()], "```");
                assert_eq!(
                    info_string_range.as_ref().map(|r| &src[r.clone()]),
                    Some("rust")
                );
            }
            other => panic!("expected fenced code block, got {other:?}"),
        }
    }

    #[test]
    fn parses_fenced_code_block_without_language() {
        let src = "```\nplain\n```";
        let nodes = parse(src);
        match &first(&nodes).kind {
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges,
                info_string_range,
                ..
            } => {
                assert_eq!(lang.as_deref(), Some(""));
                assert_eq!(&src[content_range.clone()], "plain\n");
                assert_eq!(&src[delimiter_ranges[0].clone()], "```");
                assert_eq!(&src[delimiter_ranges[1].clone()], "```");
                assert!(info_string_range.is_none());
            }
            other => panic!("expected fenced code block, got {other:?}"),
        }
    }

    #[test]
    fn parses_tilde_fenced_code_block() {
        let src = "~~~js\nlet x = 1;\n~~~\n";
        let nodes = parse(src);
        match &first(&nodes).kind {
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges,
                info_string_range,
                ..
            } => {
                assert_eq!(lang.as_deref(), Some("js"));
                assert_eq!(&src[content_range.clone()], "let x = 1;\n");
                assert_eq!(&src[delimiter_ranges[0].clone()], "~~~");
                assert_eq!(&src[delimiter_ranges[1].clone()], "~~~");
                assert_eq!(
                    info_string_range.as_ref().map(|r| &src[r.clone()]),
                    Some("js")
                );
            }
            other => panic!("expected fenced code block, got {other:?}"),
        }
    }

    #[test]
    fn parses_unterminated_fenced_code_block() {
        // CommonMark allows a fenced block with no closing fence — the
        // block extends to end-of-document. Useful for live editing.
        let src = "```rust\nfn x() {}\n";
        let nodes = parse(src);
        match &first(&nodes).kind {
            NodeKind::CodeBlock {
                lang,
                content_range,
                delimiter_ranges,
                info_string_range,
                ..
            } => {
                assert_eq!(lang.as_deref(), Some("rust"));
                assert_eq!(&src[content_range.clone()], "fn x() {}\n");
                assert_eq!(delimiter_ranges.len(), 1);
                assert_eq!(&src[delimiter_ranges[0].clone()], "```");
                assert_eq!(
                    info_string_range.as_ref().map(|r| &src[r.clone()]),
                    Some("rust")
                );
            }
            other => panic!("expected fenced code block, got {other:?}"),
        }
    }

    // ---- Blockquotes ----------------------------------------------------

    #[test]
    fn parses_simple_blockquote_with_one_prefix_per_line() {
        let src = "> first\n> second\n";
        let nodes = parse(src);
        assert_eq!(nodes.len(), 1);
        match &first(&nodes).kind {
            NodeKind::BlockQuote { prefix_ranges, .. } => {
                assert_eq!(prefix_ranges.len(), 2);
                assert_eq!(&src[prefix_ranges[0].clone()], "> ");
                assert_eq!(&src[prefix_ranges[1].clone()], "> ");
            }
            other => panic!("expected blockquote, got {other:?}"),
        }
    }

    #[test]
    fn nested_blockquote_records_only_its_own_marker() {
        // `> > deep` — the outer blockquote owns the first `>`, the
        // inner the second. Each node's prefix_ranges list contains
        // exactly one entry, both on the same source line.
        let src = "> > deep\n";
        let nodes = parse(src);
        assert_eq!(nodes.len(), 1);
        let outer = first(&nodes);
        match &outer.kind {
            NodeKind::BlockQuote { prefix_ranges, .. } => {
                assert_eq!(prefix_ranges.len(), 1);
                assert_eq!(&src[prefix_ranges[0].clone()], "> ");
                assert_eq!(prefix_ranges[0], 0..2);
            }
            other => panic!("expected outer blockquote, got {other:?}"),
        }
        let inner = outer
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::BlockQuote { .. }))
            .expect("inner blockquote child");
        match &inner.kind {
            NodeKind::BlockQuote { prefix_ranges, .. } => {
                assert_eq!(prefix_ranges.len(), 1);
                assert_eq!(&src[prefix_ranges[0].clone()], "> ");
                assert_eq!(prefix_ranges[0], 2..4);
            }
            other => panic!("expected inner blockquote, got {other:?}"),
        }
    }

    #[test]
    fn blockquote_with_marker_only_line_records_single_byte_range() {
        // `>` followed by no space is still a valid marker. Range is
        // 1 byte wide because there's no trailing space to consume.
        let src = "> a\n>\n> b\n";
        let nodes = parse(src);
        match &first(&nodes).kind {
            NodeKind::BlockQuote { prefix_ranges, .. } => {
                assert_eq!(prefix_ranges.len(), 3);
                assert_eq!(&src[prefix_ranges[0].clone()], "> ");
                assert_eq!(&src[prefix_ranges[1].clone()], ">");
                assert_eq!(&src[prefix_ranges[2].clone()], "> ");
            }
            other => panic!("expected blockquote, got {other:?}"),
        }
    }

    #[test]
    fn blockquote_around_paragraph_keeps_paragraph_child() {
        let src = "> hi\n";
        let nodes = parse(src);
        let bq = first(&nodes);
        assert!(
            bq.children
                .iter()
                .any(|c| matches!(c.kind, NodeKind::Paragraph)),
            "blockquote must contain its inner paragraph as a child node",
        );
    }

    #[test]
    fn fenced_code_block_with_no_inner_markdown_parsing() {
        // `**bold**` inside a code block is literal — no Strong child
        // node should appear in the parse tree.
        let src = "```\n**not bold**\n```";
        let nodes = parse(src);
        let block = first(&nodes);
        assert!(matches!(block.kind, NodeKind::CodeBlock { .. }));
        let has_strong = block
            .children
            .iter()
            .any(|c| matches!(c.kind, NodeKind::Strong { .. }));
        assert!(!has_strong, "code block must not contain inline parses");
    }

    // ---- Inline code ----------------------------------------------------

    #[test]
    fn parses_inline_code_span() {
        let src = "see `foo()` here";
        let nodes = parse(src);
        let para = first(&nodes);
        assert!(matches!(para.kind, NodeKind::Paragraph));
        let code = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::InlineCode { .. }))
            .expect("inline code child");
        match &code.kind {
            NodeKind::InlineCode {
                delimiter_ranges,
                content_range,
            } => {
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "`");
                assert_eq!(&src[delimiter_ranges[1].clone()], "`");
                assert_eq!(&src[content_range.clone()], "foo()");
            }
            other => panic!("expected inline code, got {other:?}"),
        }
    }

    #[test]
    fn parses_inline_code_with_doubled_backticks() {
        // ``a`b`` — content "a`b" wrapped in `` `` `` delimiters so the
        // inner literal backtick survives.
        let src = "x ``a`b`` y";
        let nodes = parse(src);
        let para = first(&nodes);
        let code = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::InlineCode { .. }))
            .expect("inline code child");
        match &code.kind {
            NodeKind::InlineCode {
                delimiter_ranges,
                content_range,
            } => {
                assert_eq!(&src[delimiter_ranges[0].clone()], "``");
                assert_eq!(&src[delimiter_ranges[1].clone()], "``");
                assert_eq!(&src[content_range.clone()], "a`b");
            }
            other => panic!("expected inline code, got {other:?}"),
        }
    }

    // ---- Thematic break -------------------------------------------------

    #[test]
    fn parses_thematic_break_dashes() {
        let src = "before\n\n---\n\nafter";
        let nodes = parse(src);
        assert!(
            nodes
                .iter()
                .any(|n| matches!(n.kind, NodeKind::ThematicBreak)),
            "expected a ThematicBreak block"
        );
    }

    #[test]
    fn parses_thematic_break_asterisks_and_underscores() {
        for src in ["***\n", "___\n", "* * *\n"] {
            let nodes = parse(src);
            assert!(
                nodes
                    .iter()
                    .any(|n| matches!(n.kind, NodeKind::ThematicBreak)),
                "expected ThematicBreak for {src:?}",
            );
        }
    }

    // ---- Links ----------------------------------------------------------

    #[test]
    fn parses_inline_link() {
        let src = "see [docs](https://example.com) please";
        let nodes = parse(src);
        let para = first(&nodes);
        let link = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::Link { .. }))
            .expect("link child");
        match &link.kind {
            NodeKind::Link {
                delimiter_ranges,
                text_range,
                dest_url,
            } => {
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "[");
                assert_eq!(&src[delimiter_ranges[1].clone()], "](https://example.com)");
                assert_eq!(&src[text_range.clone()], "docs");
                assert_eq!(dest_url, "https://example.com");
            }
            other => panic!("expected link, got {other:?}"),
        }
    }

    // ---- Images --------------------------------------------------------

    #[test]
    fn parses_inline_image() {
        let src = "see ![logo](https://example.com/img.png) here";
        let nodes = parse(src);
        let para = first(&nodes);
        let image = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::Image { .. }))
            .expect("image child");
        match &image.kind {
            NodeKind::Image {
                delimiter_ranges,
                alt_range,
                dest_url,
            } => {
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "![");
                assert_eq!(
                    &src[delimiter_ranges[1].clone()],
                    "](https://example.com/img.png)"
                );
                assert_eq!(&src[alt_range.clone()], "logo");
                assert_eq!(dest_url, "https://example.com/img.png");
            }
            other => panic!("expected image, got {other:?}"),
        }
    }

    #[test]
    fn parses_image_with_empty_alt_text() {
        let src = "![](foo.png)";
        let nodes = parse(src);
        let para = first(&nodes);
        let image = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::Image { .. }))
            .expect("image child");
        match &image.kind {
            NodeKind::Image {
                delimiter_ranges,
                alt_range,
                dest_url,
            } => {
                assert_eq!(&src[delimiter_ranges[0].clone()], "![");
                assert_eq!(&src[delimiter_ranges[1].clone()], "](foo.png)");
                assert_eq!(&src[alt_range.clone()], "");
                assert_eq!(dest_url, "foo.png");
            }
            other => panic!("expected image, got {other:?}"),
        }
    }

    #[test]
    fn link_text_can_contain_styled_children() {
        // `[**bold**](url)` — the link text has a Strong child node.
        let src = "[**bold**](u)";
        let nodes = parse(src);
        let para = first(&nodes);
        let link = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::Link { .. }))
            .expect("link child");
        let has_strong = link
            .children
            .iter()
            .any(|c| matches!(c.kind, NodeKind::Strong { .. }));
        assert!(has_strong, "link text must preserve nested styling");
    }

    // ---- Task list items -----------------------------------------------

    #[test]
    fn parses_unchecked_task_item() {
        let src = "- [ ] todo\n";
        let nodes = parse(src);
        let list = first(&nodes);
        assert!(matches!(list.kind, NodeKind::List { .. }));
        let item = &list.children[0];
        match &item.kind {
            NodeKind::ListItem { task, marker_range } => {
                assert_eq!(*task, Some(false));
                // `marker_range` stays the bullet's `- ` (2 bytes) —
                // the GFM task-marker bytes are the renderer's
                // concern, not the structural marker.
                assert_eq!(&src[marker_range.clone()], "- ");
            }
            other => panic!("expected list item, got {other:?}"),
        }
    }

    #[test]
    fn parses_checked_task_item() {
        let src = "- [x] done\n";
        let nodes = parse(src);
        let list = first(&nodes);
        let item = &list.children[0];
        match &item.kind {
            NodeKind::ListItem { task, marker_range } => {
                assert_eq!(*task, Some(true));
                assert_eq!(&src[marker_range.clone()], "- ");
            }
            other => panic!("expected list item, got {other:?}"),
        }
    }

    #[test]
    fn regular_list_item_has_no_task_marker() {
        let src = "- plain\n";
        let nodes = parse(src);
        let list = first(&nodes);
        let item = &list.children[0];
        match &item.kind {
            NodeKind::ListItem { task, .. } => assert_eq!(*task, None),
            other => panic!("expected list item, got {other:?}"),
        }
    }

    // ---- Math -----------------------------------------------------------

    #[test]
    fn parses_inline_math_span() {
        let src = "before $x^2$ after";
        let nodes = parse(src);
        let para = first(&nodes);
        let math = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::InlineMath { .. }))
            .expect("inline math child");
        match &math.kind {
            NodeKind::InlineMath {
                delimiter_ranges,
                content_range,
            } => {
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "$");
                assert_eq!(&src[delimiter_ranges[1].clone()], "$");
                assert_eq!(&src[content_range.clone()], "x^2");
            }
            other => panic!("expected inline math, got {other:?}"),
        }
    }

    #[test]
    fn parses_display_math_block() {
        let src = "$$x^2 + y^2 = z^2$$";
        let nodes = parse(src);
        let para = first(&nodes);
        let math = para
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::DisplayMath { .. }))
            .expect("display math child");
        match &math.kind {
            NodeKind::DisplayMath {
                delimiter_ranges,
                content_range,
            } => {
                assert_eq!(delimiter_ranges.len(), 2);
                assert_eq!(&src[delimiter_ranges[0].clone()], "$$");
                assert_eq!(&src[delimiter_ranges[1].clone()], "$$");
                assert_eq!(&src[content_range.clone()], "x^2 + y^2 = z^2");
            }
            other => panic!("expected display math, got {other:?}"),
        }
    }

    #[test]
    fn dollar_inside_inline_code_is_not_math() {
        // Pulldown's math scanner shouldn't claim `$` inside backticks.
        let src = "x `a $ b` y";
        let nodes = parse(src);
        let para = first(&nodes);
        assert!(
            !para
                .children
                .iter()
                .any(|c| matches!(c.kind, NodeKind::InlineMath { .. })),
            "no math construct inside inline code"
        );
    }

    // ---- GFM alerts --------------------------------------------------

    fn alert_of(node: &SyntaxNode) -> Option<&Alert> {
        match &node.kind {
            NodeKind::BlockQuote { alert, .. } => alert.as_ref(),
            _ => None,
        }
    }

    #[test]
    fn an_alert_quote_records_its_kind_and_tag() {
        let src = "> [!NOTE]\n> Body\n";
        let nodes = parse(src);
        let quote = first(&nodes);
        let alert = alert_of(quote).expect("an alert");
        assert_eq!(alert.kind, AlertKind::Note);
        assert_eq!(&src[alert.tag_range.clone()], "[!NOTE]");
        // Pulldown consumes the tag line: the one child is the body.
        assert_eq!(quote.children.len(), 1);
        assert_eq!(&src[quote.children[0].range.clone()], "Body\n");
    }

    #[test]
    fn an_alert_tag_is_case_insensitive() {
        let src = "> [!warning]\n> Careful.\n";
        let alert = alert_of(first(&parse(src))).cloned().expect("an alert");
        assert_eq!(alert.kind, AlertKind::Warning);
        assert_eq!(&src[alert.tag_range], "[!warning]");
    }

    #[test]
    fn a_tag_with_text_after_it_is_a_plain_quote() {
        // Pulldown (and GitHub) need the tag alone on its line.
        let src = "> [!NOTE] not alone\n> Body\n";
        assert!(alert_of(first(&parse(src))).is_none());
        assert!(alert_of(first(&parse("> Plain\n"))).is_none());
    }

    #[test]
    fn a_nested_alert_finds_its_tag_past_the_outer_prefix() {
        let src = "> > [!TIP]\n> > Inner\n";
        let outer = first(&parse(src)).clone();
        assert!(alert_of(&outer).is_none());
        let inner = outer
            .children
            .iter()
            .find(|c| matches!(c.kind, NodeKind::BlockQuote { .. }))
            .expect("inner quote");
        let alert = alert_of(inner).expect("an alert");
        assert_eq!(alert.kind, AlertKind::Tip);
        assert_eq!(&src[alert.tag_range.clone()], "[!TIP]");
    }

    #[test]
    fn an_alert_opening_after_a_list_marker_finds_its_own_tag() {
        // No prefix range is collected for the opening line (the `>`
        // follows `- `), and the body's brackets are not the tag.
        let src = "- > [!WARNING]\n  > Set [mode] to safe\n";
        fn find_quote(nodes: &[SyntaxNode]) -> Option<&SyntaxNode> {
            nodes.iter().find_map(|n| {
                if matches!(n.kind, NodeKind::BlockQuote { .. }) {
                    Some(n)
                } else {
                    find_quote(&n.children)
                }
            })
        }
        let tree = parse(src);
        let quote = find_quote(&tree).expect("the quote");
        let alert = alert_of(quote).expect("an alert");
        assert_eq!(alert.kind, AlertKind::Warning);
        assert_eq!(&src[alert.tag_range.clone()], "[!WARNING]");
    }

    #[test]
    fn a_footnote_label_is_one_label_whatever_its_case() {
        let mut walker = Walker::new("");
        assert_eq!(walker.footnote_number("A"), 1);
        assert_eq!(walker.footnote_number("a"), 1);
        assert_eq!(walker.footnote_number("Two  Words"), 2);
        assert_eq!(walker.footnote_number("two words"), 2);
    }

    /// How deep `nodes` nest (a top-level leaf is 1) and how many there
    /// are, walked without recursion so an unbounded tree cannot overflow
    /// the test's own stack.
    fn depth_and_count(nodes: &[SyntaxNode]) -> (usize, usize) {
        let mut stack: Vec<(&SyntaxNode, usize)> = nodes.iter().map(|n| (n, 1)).collect();
        let (mut deepest, mut count) = (0, 0);
        while let Some((node, depth)) = stack.pop() {
            deepest = deepest.max(depth);
            count += 1;
            stack.extend(node.children.iter().map(|c| (c, depth + 1)));
        }
        (deepest, count)
    }

    fn quote_depth(mut nodes: &[SyntaxNode]) -> (usize, &[SyntaxNode]) {
        let mut depth = 0;
        while let [node] = nodes
            && matches!(node.kind, NodeKind::BlockQuote { .. })
        {
            depth += 1;
            nodes = &node.children;
        }
        (depth, nodes)
    }

    #[test]
    fn quotes_nested_past_the_budget_read_as_text() {
        let src = format!("{}x\n", ">".repeat(2_000));
        let tree = parse(&src);
        let (depth, inner) = quote_depth(&tree);
        assert_eq!(depth, MAX_BLOCK_NESTING);
        // The rest of the line is one paragraph over its own source:
        // the remaining markers, then the text.
        let [para] = inner else {
            panic!("one node under the deepest quote: {inner:?}")
        };
        assert!(matches!(para.kind, NodeKind::Paragraph));
        let markers = &src[para.range.start..para.children[0].range.start];
        assert_eq!(markers, ">".repeat(2_000 - MAX_BLOCK_NESTING));
        assert_eq!(&src[para.children[0].range.clone()], "x");
    }

    #[test]
    fn nesting_past_the_budget_costs_nothing_more() {
        // Block markers past the budget are text inside one paragraph, so
        // the tree stays the same size; unmatched emphasis delimiters are
        // text runs of their own, so it grows with the source, not deeper.
        type Shape = fn(usize) -> String;
        let shapes: [(Shape, bool); 5] = [
            (|n| format!("{}x\n", ">".repeat(n)), true),
            (|n| format!("{}x\n", "> ".repeat(n)), true),
            (|n| format!("{}x\n", "- ".repeat(n)), true),
            (|n| format!("{}x\n", "> ".repeat(n)).repeat(3), true),
            (
                |n| format!("{}x{}\n", "*_".repeat(n), "_*".repeat(n)),
                false,
            ),
        ];
        for (shape, same_size) in shapes {
            let (small_depth, small_count) = depth_and_count(&parse(&shape(500)));
            let (large_depth, large_count) = depth_and_count(&parse(&shape(2_000)));
            let sample = &shape(3)[..];
            assert!(large_depth <= MAX_NESTING + 2, "{sample:?}: {large_depth}");
            assert_eq!(small_depth, large_depth, "{sample:?}");
            if same_size {
                assert_eq!(small_count, large_count, "{sample:?}");
            } else {
                assert!(large_count <= 8 * 2_000, "{sample:?}: {large_count} nodes");
            }
        }
    }

    #[test]
    fn nesting_within_the_budget_parses_as_before() {
        let src = format!("{}x\n", "> ".repeat(MAX_BLOCK_NESTING));
        let tree = parse(&src);
        let (depth, inner) = quote_depth(&tree);
        assert_eq!(depth, MAX_BLOCK_NESTING);
        assert!(matches!(inner[0].kind, NodeKind::Paragraph));
        assert_eq!(&src[inner[0].range.clone()], "x\n");
        // Each level keeps its own marker.
        let NodeKind::BlockQuote { prefix_ranges, .. } = &tree[0].kind else {
            unreachable!()
        };
        assert_eq!(prefix_ranges, &[0..2]);
    }

    #[test]
    fn a_task_marker_past_the_budget_is_text() {
        let src = format!("{}[x] done\n", "- ".repeat(MAX_BLOCK_NESTING + 4));
        let tree = parse(&src);
        let mut items = 0;
        let mut nodes = &tree[..];
        while let [node] = nodes {
            if let NodeKind::ListItem { task, .. } = &node.kind {
                assert_eq!(*task, None, "no item past the budget claims the marker");
                items += 1;
            }
            nodes = &node.children;
        }
        assert_eq!(items, MAX_BLOCK_NESTING / 2);
    }

    #[test]
    fn smart_punctuation_is_typographic_and_escapes_are_not() {
        assert_eq!(typographic_display("'", "’").as_deref(), Some("’"));
        assert_eq!(typographic_display("----", "––").as_deref(), Some("––"));
        // An escape prints a straight quote, an entity a character of its
        // own: neither is smart punctuation.
        assert_eq!(typographic_display("\\\"", "\""), None);
        assert_eq!(typographic_display("&quot;", "\""), None);
        assert_eq!(typographic_display("'", "'"), None);
        let tree = parse("it's");
        let para = &tree[0];
        assert!(para.children.iter().any(|n| matches!(
            &n.kind,
            NodeKind::Typographic { display } if display == "’" && n.range == (2..3)
        )));
    }
}
