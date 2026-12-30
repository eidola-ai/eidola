//! A read-only document as structure.
//!
//! The parsed tree gives the shape, the laid-out blocks give the words and
//! the places. A construct with no block of its own on screen (frontmatter
//! the host hides, comments, whatever lies outside a fragment) is not shown,
//! so it is not described.

use std::ops::Range;

use gpui::accesskit::{Role, Toggled};
use gpui::{Bounds, Pixels};

use crate::visible::Visible;

use super::{AccessibilityWords, Block, Part, Press, bounds_on, roles};
use crate::embed::EmbedMap;
use crate::link::LinkSpan;
use crate::render_spec::{BlockKind, Container, ListItemKind};
use crate::state::EditorState;
use crate::style::MarkdownStyle;
use crate::syntax::{NodeKind, SyntaxNode};

pub(super) struct Outline<'a> {
    pub(super) source: &'a str,
    /// In source order.
    pub(super) blocks: &'a [Block],
    /// In source order.
    pub(super) links: &'a [LinkSpan],
    pub(super) embeds: &'a EmbedMap,
    pub(super) embeds_press: bool,
    pub(super) words: &'a AccessibilityWords,
    pub(super) style: &'a MarkdownStyle,
    pub(super) scale: f32,
}

/// A run of text and the pieces of it that are nodes of their own.
struct Leaf {
    /// All of it, as text.
    text: String,
    /// It in pieces: text, links and images, in reading order. One piece of
    /// text when nothing in it is a link or an image.
    pieces: Vec<Part>,
    bounds: Option<Bounds<Pixels>>,
}

/// An inline construct described as a node.
enum Inline<'a> {
    Link {
        range: &'a Range<usize>,
        text: &'a Range<usize>,
        url: &'a str,
    },
    Image {
        range: &'a Range<usize>,
        alt: &'a Range<usize>,
    },
    Footnote {
        range: &'a Range<usize>,
        number: usize,
    },
}

impl Inline<'_> {
    fn range(&self) -> &Range<usize> {
        match self {
            Inline::Link { range, .. }
            | Inline::Image { range, .. }
            | Inline::Footnote { range, .. } => range,
        }
    }
}

/// The links, images and footnote references among `nodes`, outermost only:
/// an image in a link names the link.
fn inlines<'a>(nodes: &'a [SyntaxNode], out: &mut Vec<Inline<'a>>) {
    for node in nodes {
        match &node.kind {
            NodeKind::Link {
                text_range,
                dest_url,
                ..
            } => out.push(Inline::Link {
                range: &node.range,
                text: text_range,
                url: dest_url,
            }),
            NodeKind::Image { alt_range, .. } => out.push(Inline::Image {
                range: &node.range,
                alt: alt_range,
            }),
            NodeKind::FootnoteReference { number } => out.push(Inline::Footnote {
                range: &node.range,
                number: *number,
            }),
            _ => inlines(&node.children, out),
        }
    }
}

/// Whether a node is part of a run of text rather than a block.
pub(super) fn is_inline(kind: &NodeKind) -> bool {
    match kind {
        NodeKind::Strong { .. }
        | NodeKind::Emphasis { .. }
        | NodeKind::Strikethrough { .. }
        | NodeKind::InlineCode { .. }
        | NodeKind::Link { .. }
        | NodeKind::Image { .. }
        | NodeKind::InlineMath { .. }
        | NodeKind::DisplayMath { .. }
        | NodeKind::SoftBreak
        | NodeKind::HardBreak
        | NodeKind::Text
        | NodeKind::Typographic { .. }
        | NodeKind::HtmlComment
        | NodeKind::FootnoteReference { .. } => true,
        NodeKind::Paragraph
        | NodeKind::Heading { .. }
        | NodeKind::CodeBlock { .. }
        | NodeKind::BlockQuote { .. }
        | NodeKind::List { .. }
        | NodeKind::ListItem { .. }
        | NodeKind::ThematicBreak
        | NodeKind::Table { .. }
        | NodeKind::TableRow { .. }
        | NodeKind::TableCell
        | NodeKind::HtmlBlock { .. }
        | NodeKind::FootnoteDefinition { .. } => false,
    }
}

/// Drop the block at the end of a document that is still being written: the
/// last paragraph, or whatever else stands there whole. Of a list or a quote
/// only its own last block is dropped, so a long one is read as it grows.
pub(super) fn drop_unfinished(nodes: &mut Vec<SyntaxNode>) {
    let Some(last) = nodes.last_mut() else {
        return;
    };
    match last.kind {
        NodeKind::List { .. } | NodeKind::ListItem { .. } | NodeKind::BlockQuote { .. } => {
            drop_unfinished(&mut last.children);
            if last.children.is_empty() {
                nodes.pop();
            }
        }
        // A tight list item holds its text directly.
        _ if is_inline(&last.kind) => {
            let settled = nodes.iter().rposition(|n| !is_inline(&n.kind));
            nodes.truncate(settled.map_or(0, |at| at + 1));
        }
        _ => {
            nodes.pop();
        }
    }
}

impl Outline<'_> {
    pub(super) fn document(&self, tree: &[SyntaxNode]) -> Vec<Part> {
        self.nodes(tree, 0)
    }

    /// The links and images of a document whose text is described otherwise.
    pub(super) fn links_and_images(&self, tree: &[SyntaxNode]) -> Vec<Part> {
        let mut found = Vec::new();
        inlines(tree, &mut found);
        found
            .iter()
            .filter_map(|inline| {
                let block = self.shown(inline.range()).first()?;
                let shown = Visible::new(self.source, &block.block);
                Some(self.inline(inline, block, &shown))
            })
            .collect()
    }

    /// Describe sibling nodes, `depth` containers deep.
    fn nodes(&self, nodes: &[SyntaxNode], depth: usize) -> Vec<Part> {
        let mut parts = Vec::with_capacity(nodes.len());
        let mut rest = nodes;
        while let Some(node) = rest.first() {
            // A tight list item holds its text directly.
            let run = rest.iter().take_while(|n| is_inline(&n.kind)).count();
            if run > 0 {
                let range = node.range.start..rest[run - 1].range.end;
                parts.extend(self.paragraph(range, &rest[..run]));
                rest = &rest[run..];
                continue;
            }
            rest = &rest[1..];
            match &node.kind {
                NodeKind::Paragraph => {
                    parts.extend(self.paragraph(node.range.clone(), &node.children));
                }
                NodeKind::HtmlBlock { .. } => {
                    parts.extend(self.paragraph(node.range.clone(), &[]));
                }
                NodeKind::Heading { level, .. } => parts.extend(self.heading(node, *level)),
                NodeKind::CodeBlock {
                    lang,
                    content_range,
                    ..
                } => parts.extend(self.code(node, lang.as_deref(), content_range)),
                NodeKind::BlockQuote { alert, .. } => {
                    let mut children = Vec::new();
                    let mut quote = match alert {
                        // The title it shows says what it is.
                        Some(alert) => {
                            children.extend(self.paragraph(alert.tag_range.clone(), &[]));
                            Part::new(Role::Blockquote)
                        }
                        None => Part::labelled(Role::Blockquote, self.words.quote.as_ref()),
                    };
                    children.extend(self.nodes(&node.children, depth + 1));
                    if !children.is_empty() {
                        quote.children = children;
                        parts.push(quote.around_children());
                    }
                }
                NodeKind::List { .. } => parts.extend(self.list(node, depth)),
                NodeKind::Table { alignments } => {
                    parts.extend(self.table(node, alignments.len()));
                }
                NodeKind::FootnoteDefinition { number, .. } => {
                    let children = self.nodes(&node.children, depth);
                    if !children.is_empty() {
                        let number = (self.words.footnote)(*number);
                        let mut note = vec![Part::text(number.as_ref())];
                        note.extend(children);
                        parts.push(Part::new(Role::Group).holding(note).around_children());
                    }
                }
                NodeKind::ThematicBreak => {
                    parts.extend(
                        self.shown(&node.range).first().map(|block| {
                            Part::new(Role::Splitter).at(Some(block.bounds), self.scale)
                        }),
                    );
                }
                _ => parts.extend(self.nodes(&node.children, depth)),
            }
        }
        parts
    }

    /// The blocks showing some of `range`.
    fn shown(&self, range: &Range<usize>) -> &[Block] {
        let from = self
            .blocks
            .partition_point(|b| b.block.source_range.end <= range.start);
        let len = self.blocks[from..].partition_point(|b| b.block.source_range.start < range.end);
        &self.blocks[from..from + len]
    }

    fn leaf(&self, range: Range<usize>, children: &[SyntaxNode]) -> Option<Leaf> {
        let mut found = Vec::new();
        inlines(children, &mut found);
        found.retain(|inline| range.contains(&inline.range().start));
        let mut found = found.iter().peekable();
        let mut leaf = Leaf {
            text: String::new(),
            pieces: Vec::new(),
            bounds: None,
        };
        for block in self.shown(&range) {
            let shown = Visible::new(self.source, &block.block);
            let mut at = range.start.max(block.block.source_range.start);
            let end = range.end.min(block.block.source_range.end);
            let whole = shown.text(at..end);
            let whole = whole.trim();
            if whole.is_empty() && found.peek().is_none() {
                continue;
            }
            if !leaf.text.is_empty() {
                leaf.text.push('\n');
            }
            leaf.text.push_str(whole);
            let bounds = if block.lines.is_empty() {
                Some(block.bounds)
            } else {
                bounds_on(&block.lines, &(at..end))
            };
            leaf.bounds = match (leaf.bounds, bounds) {
                (Some(a), Some(b)) => Some(a.union(&b)),
                (a, b) => a.or(b),
            };
            let text = |piece: Range<usize>, pieces: &mut Vec<Part>| {
                let words = shown.text(piece.clone());
                let words = words.trim();
                if !words.is_empty() {
                    let bounds = bounds_on(&block.lines, &piece).or(Some(block.bounds));
                    pieces.push(Part::text(words).at(bounds, self.scale));
                }
            };
            while let Some(inline) = found.next_if(|inline| inline.range().start < end) {
                text(at..inline.range().start, &mut leaf.pieces);
                leaf.pieces.push(self.inline(inline, block, &shown));
                at = inline.range().end;
            }
            text(at..end, &mut leaf.pieces);
        }
        (!leaf.pieces.is_empty()).then_some(leaf)
    }

    fn inline(&self, inline: &Inline, block: &Block, shown: &Visible) -> Part {
        let (mut part, range) = match inline {
            Inline::Link { text, url, .. } => {
                let words = shown.text((*text).clone());
                let words = match words.trim() {
                    "" => *url,
                    words => words,
                };
                let mut link = Part::labelled(Role::Link, words);
                link.node.set_url(*url);
                (link, *text)
            }
            Inline::Footnote { range, number } => {
                let number = (self.words.footnote)(*number);
                (Part::labelled(Role::Link, number.as_ref()), *range)
            }
            Inline::Image { range, alt } => (self.image(alt), *range),
        };
        let target = self
            .links
            .get(self.links.partition_point(|l| l.range.start < range.start))
            .filter(|link| link.range == *range);
        if let Some(link) = target {
            part = part.pressing(Press::Link(link.target.clone()));
        }
        let bounds = bounds_on(&block.lines, range).or(Some(block.bounds));
        part.at(bounds, self.scale)
    }

    fn image(&self, alt: &Range<usize>) -> Part {
        let alt = self.source[alt.clone()].trim();
        Part::labelled(
            Role::Image,
            if alt.is_empty() {
                self.words.image.as_ref()
            } else {
                alt
            },
        )
    }

    /// A paragraph, and whatever in it is drawn rather than set as text.
    fn paragraph(&self, range: Range<usize>, children: &[SyntaxNode]) -> Vec<Part> {
        let mut parts = Vec::new();
        let mut at = range.start;
        for block in self.shown(&range) {
            let Some(drawn) = self.drawn(block) else {
                continue;
            };
            parts.extend(self.prose(at..block.block.source_range.start, children));
            parts.push(drawn);
            at = block.block.source_range.end;
        }
        parts.extend(self.prose(at..range.end, children));
        parts
    }

    fn drawn(&self, block: &Block) -> Option<Part> {
        let bounds = Some(block.bounds);
        match &block.block.kind {
            BlockKind::DisplayMath { content_range, .. } => {
                let latex = crate::element::sanitize_latex(
                    &self.source[content_range.clone()],
                    &block.block.containers,
                );
                Some(Part::labelled(Role::Math, latex.trim()).at(bounds, self.scale))
            }
            BlockKind::Image { alt_range, .. } => {
                Some(self.image(alt_range).at(bounds, self.scale))
            }
            BlockKind::Embed { ordinal } => Some(self.embed(*ordinal, block.bounds)),
            _ => None,
        }
    }

    fn prose(&self, range: Range<usize>, children: &[SyntaxNode]) -> Option<Part> {
        if range.is_empty() {
            return None;
        }
        let mut leaf = self.leaf(range, children)?;
        // One piece of text is a node already.
        if leaf.pieces.len() == 1 && leaf.pieces[0].node.role() == Role::Label {
            return leaf.pieces.pop();
        }
        Some(
            Part::new(Role::Paragraph)
                .holding(leaf.pieces)
                .at(leaf.bounds, self.scale),
        )
    }

    fn heading(&self, node: &SyntaxNode, level: u8) -> Option<Part> {
        let leaf = self.leaf(node.range.clone(), &node.children)?;
        let mut heading = Part::labelled(roles::HEADING, leaf.text)
            .holding(without_text(leaf.pieces))
            .at(leaf.bounds, self.scale);
        heading.node.set_level(level.into());
        if roles::HEADING != Role::Heading {
            heading.node.set_numeric_value(level.into());
        }
        Some(heading)
    }

    fn code(&self, node: &SyntaxNode, lang: Option<&str>, content: &Range<usize>) -> Option<Part> {
        let block = self.shown(&node.range).first()?;
        let language = lang
            .and_then(|lang| lang.split([' ', '\t', ',', '{']).next())
            .filter(|lang| !lang.is_empty());
        let label = match language {
            Some(language) => (self.words.code_in)(language),
            None => self.words.code.clone(),
        };
        let shown = Visible::new(self.source, &block.block).text(content.clone());
        let shown = shown.trim_end_matches('\n');
        let bounds = Some(block.bounds);
        let mut code = Part::labelled(Role::Code, label.as_ref()).at(bounds, self.scale);
        if !shown.trim().is_empty() {
            code.children = vec![Part::text(shown).at(bounds, self.scale)];
        }
        Some(code)
    }

    /// The markdown an embed shows, which is a document of its own.
    fn embed(&self, ordinal: u64, bounds: Bounds<Pixels>) -> Part {
        let source = self.embeds.get(ordinal).unwrap_or_default();
        let state = EditorState::with_markdown(source);
        let tree = crate::parser::parse(source);
        let mut spec = crate::render::render_readonly(
            &state,
            &tree,
            &crate::embed::EmbedMap::default(),
            crate::render::FrontMatter::Show,
        );
        self.style.title_alerts(&mut spec.blocks);
        let blocks: Vec<Block> = spec
            .blocks
            .into_iter()
            .map(|block| Block {
                block: block.into(),
                bounds,
                lines: Vec::new(),
            })
            .collect();
        let children = Outline {
            source,
            blocks: &blocks,
            links: &[],
            embeds: &EmbedMap::default(),
            ..*self
        }
        .document(&tree);
        let quote = Part::labelled(Role::Blockquote, self.words.quote.as_ref())
            .holding(children)
            .at(Some(bounds), self.scale);
        if self.embeds_press {
            quote.pressing(Press::Embed(ordinal))
        } else {
            quote
        }
    }

    fn list(&self, node: &SyntaxNode, depth: usize) -> Option<Part> {
        let count = node.children.len();
        let items: Vec<Part> = node
            .children
            .iter()
            .enumerate()
            .filter_map(|(position, item)| {
                let mut part = self.item(item, depth)?;
                part.node.set_position_in_set(position);
                part.node.set_size_of_set(count);
                Some(part)
            })
            .collect();
        (!items.is_empty()).then(|| Part::new(Role::List).holding(items).around_children())
    }

    fn item(&self, item: &SyntaxNode, depth: usize) -> Option<Part> {
        let block = self.shown(&item.range).first()?;
        let mut children = self.nodes(&item.children, depth + 1);
        let marker = match block.block.containers.get(depth) {
            Some(Container::ListItem { kind, .. }) => *kind,
            _ => {
                return (!children.is_empty()).then(|| {
                    Part::new(Role::ListItem)
                        .holding(children)
                        .around_children()
                });
            }
        };
        // The marker is read with the item's first words, as it is seen.
        let first = match children.first_mut() {
            Some(first) if first.node.role() == Role::Label => Some(first),
            Some(first) if first.node.role() == Role::Paragraph => {
                match first.children.first().map(|piece| piece.node.role()) {
                    Some(Role::Label) => {}
                    _ => first.children.insert(0, Part::text("")),
                }
                first.children.first_mut()
            }
            _ => {
                children.insert(0, Part::text(""));
                children.first_mut()
            }
        }?;
        let words = first.node.value().unwrap_or_default().to_owned();
        if let ListItemKind::Unordered(_, Some(done)) = marker {
            let mut task = Part::labelled(Role::CheckBox, self.task_label(item, &words));
            task.node
                .set_toggled(if done { Toggled::True } else { Toggled::False });
            // It reports a state here and changes none.
            task.node.set_read_only();
            task.node.set_disabled();
            // The checkbox names the whole line, so of the line only its links
            // and images are left to follow it.
            let line = std::mem::replace(&mut children[0], task);
            if let Some(bounds) = line.node.bounds() {
                children[0].node.set_bounds(bounds);
            }
            children.splice(1..1, without_text(line.children));
        } else {
            let marker = crate::element::list_marker_display_text(marker, false);
            first.node.set_value(format!("{marker}{words}").trim_end());
        }
        Some(
            Part::new(Role::ListItem)
                .holding(children)
                .around_children(),
        )
    }

    /// A task is named by the whole of its first line, links and all.
    fn task_label(&self, item: &SyntaxNode, first_words: &str) -> String {
        let run = match item.children.first() {
            Some(paragraph) if paragraph.kind == NodeKind::Paragraph => {
                self.leaf(paragraph.range.clone(), &paragraph.children)
            }
            _ => {
                let run = item.children.iter().take_while(|n| is_inline(&n.kind));
                run.map(|n| n.range.clone())
                    .reduce(|a, b| a.start..b.end)
                    .and_then(|range| self.leaf(range, &[]))
            }
        };
        run.map_or_else(|| first_words.to_owned(), |leaf| leaf.text)
    }

    fn table(&self, node: &SyntaxNode, columns: usize) -> Option<Part> {
        let block = self.shown(&node.range).first()?;
        if !matches!(block.block.kind, BlockKind::Table { .. }) {
            // A table inside a quote or a list shows as its source.
            return self.prose(node.range.clone(), &[]);
        }
        let mut headers: Vec<String> = Vec::new();
        let mut rows = Vec::with_capacity(node.children.len());
        for (row_index, row) in node.children.iter().enumerate() {
            let is_header = matches!(row.kind, NodeKind::TableRow { is_header: true });
            let mut cells = Vec::with_capacity(row.children.len());
            for (column, cell) in row.children.iter().enumerate() {
                let leaf = self.leaf(cell.range.clone(), &cell.children);
                let mut part = Part::new(if is_header {
                    roles::COLUMN_HEADER
                } else {
                    roles::CELL
                });
                part.node.set_row_index(row_index);
                part.node.set_column_index(column);
                if let Some(leaf) = leaf {
                    part = part.at(leaf.bounds, self.scale);
                    if is_header {
                        headers.resize(column + 1, String::new());
                        headers[column] = leaf.text;
                    }
                    part.children = leaf.pieces;
                }
                if roles::TABLES_ARE_GROUPS
                    && !is_header
                    && let Some(header) = headers.get(column).filter(|text| !text.is_empty())
                {
                    part.node.set_label(header.as_str());
                }
                cells.push(part);
            }
            let mut part = Part::new(roles::ROW).holding(cells).around_children();
            part.node.set_row_index(row_index);
            rows.push(part);
        }
        let mut table = if roles::TABLES_ARE_GROUPS {
            Part::labelled(roles::TABLE, self.words.table.as_ref())
        } else {
            Part::new(roles::TABLE)
        };
        table.node.set_row_count(rows.len());
        table.node.set_column_count(columns);
        Some(table.holding(rows).at(Some(block.bounds), self.scale))
    }
}

/// The links and images among `pieces`, for a node whose name already holds
/// all of the text.
fn without_text(pieces: Vec<Part>) -> Vec<Part> {
    pieces
        .into_iter()
        .filter(|piece| matches!(piece.node.role(), Role::Link | Role::Image))
        .collect()
}
