//! What assistive technology reads in an editor.
//!
//! A host opts an editor in with [`crate::MarkdownEditor::accessible`]. The
//! editor then holds one accessibility node, on the element that takes the
//! keyboard, and describes the document under it:
//!
//! - **Read-only**, the node is a document and the markdown's structure hangs
//!   under it (`outline`): headings with their level, lists with their items,
//!   tables with their cells, code with its language, links that can be
//!   followed, images by their alt text, math as its LaTeX.
//! - **Editable**, the node is a multi-line text field whose text, caret and
//!   selection assistive technology reads and moves (`field`), with the links
//!   and images in it named beside the text.
//!
//! Either way what is read is what is shown. Text comes from the frame's
//! [`RenderBlock`]s and laid-out lines, where hidden delimiters are absent,
//! entities are resolved and smart punctuation is set; an image or typeset
//! math, which shows no text, reads as its alt text or its LaTeX.
//!
//! Nothing here runs while accessibility is inactive, and nothing here affects
//! layout or paint: nodes are synthetic, built once the blocks are laid out.
//!
//! Each frame's tree is compared with the last and every difference reported, so
//! a host whose text is still arriving says so ([`Accessibility::growing`]):
//! the block being written then waits until it is finished, and what has been
//! described does not change under a reader.

mod field;
mod outline;

use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use gpui::accesskit::{Action, Node, NodeId, Rect, Role};
use gpui::{A11ySubtreeBuilder, App, Bounds, Pixels, SharedString, Window, point, px, size};

use crate::editor::{EmbedClickHandler, LinkClickHandler};
use crate::element::{BlockIndex, LaidOutLine};
use crate::embed::EmbedMap;
use crate::link::{LinkSpan, LinkTarget};
use crate::render_spec::RenderBlock;
use crate::state::Selection;
use crate::style::MarkdownStyle;
use crate::syntax::SyntaxNode;

pub(crate) use field::FieldText;

/// The roles the editor gives structure that platforms map differently.
///
/// `accesskit_macos` exposes [`Role::Heading`] under a name AppKit does not
/// have, and [`Role::Table`] as a table with no rows, which VoiceOver finds
/// nothing in. There a heading takes the one role that becomes `AXHeading`,
/// with its level as its value, as WebKit does; and a table is nested groups,
/// each cell labelled by its column's header.
pub mod roles {
    use gpui::accesskit::Role;

    /// Whether this platform's tables are described as groups.
    pub(super) const TABLES_ARE_GROUPS: bool = cfg!(target_os = "macos");

    pub const HEADING: Role = if cfg!(target_os = "macos") {
        Role::DocSubtitle
    } else {
        Role::Heading
    };
    pub const TABLE: Role = if TABLES_ARE_GROUPS {
        Role::LayoutTable
    } else {
        Role::Table
    };
    pub const ROW: Role = if TABLES_ARE_GROUPS {
        Role::LayoutTableRow
    } else {
        Role::Row
    };
    pub const COLUMN_HEADER: Role = if TABLES_ARE_GROUPS {
        Role::LayoutTableCell
    } else {
        Role::ColumnHeader
    };
    pub const CELL: Role = if TABLES_ARE_GROUPS {
        Role::LayoutTableCell
    } else {
        Role::Cell
    };
}

/// How an editor presents itself to assistive technology. See the
/// [module docs](self) and [`crate::MarkdownEditor::accessible`].
#[derive(Clone)]
pub struct Accessibility {
    /// Names the editor: what is written in it, or what it shows. Empty where
    /// what holds a read-only document already names it.
    pub label: SharedString,
    /// The identifier assistive technology and UI automation find it by.
    pub id: Option<SharedString>,
    /// What an empty editable field invites, if the host shows such a hint.
    pub placeholder: Option<SharedString>,
    /// The words the editor says itself.
    pub words: AccessibilityWords,
    /// Whether an editable field holds a single line.
    pub single_line: bool,
    /// What is wrong with an editable field's text, if anything is.
    pub invalid: Option<SharedString>,
    /// Whether a read-only document's text is still arriving at its end.
    pub growing: bool,
}

impl Accessibility {
    pub fn new(label: impl Into<SharedString>) -> Self {
        Self {
            label: label.into(),
            id: None,
            placeholder: None,
            words: AccessibilityWords::default(),
            single_line: false,
            invalid: None,
            growing: false,
        }
    }

    pub fn id(mut self, id: impl Into<SharedString>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn placeholder(mut self, placeholder: impl Into<SharedString>) -> Self {
        self.placeholder = Some(placeholder.into());
        self
    }

    pub fn words(mut self, words: AccessibilityWords) -> Self {
        self.words = words;
        self
    }

    pub fn single_line(mut self) -> Self {
        self.single_line = true;
        self
    }

    pub fn invalid(mut self, wrong: Option<SharedString>) -> Self {
        self.invalid = wrong;
        self
    }

    pub fn growing(mut self) -> Self {
        self.growing = true;
        self
    }
}

/// The words the editor adds to a document's own, for structure that is
/// otherwise only seen. English unless a localized host supplies its own.
#[derive(Clone)]
pub struct AccessibilityWords {
    /// Names a code block with no language.
    pub code: SharedString,
    /// Names a code block in a language, given as the markdown wrote it.
    pub code_in: Rc<dyn Fn(&str) -> SharedString>,
    /// Names a quotation.
    pub quote: SharedString,
    /// Names a table, where the platform does not say it is one.
    pub table: SharedString,
    /// Names an image that has no alt text.
    pub image: SharedString,
    /// Names a footnote and the references to it, by its number.
    pub footnote: Rc<dyn Fn(usize) -> SharedString>,
}

impl Default for AccessibilityWords {
    fn default() -> Self {
        Self {
            code: "Code".into(),
            code_in: Rc::new(|language| format!("Code, {language}").into()),
            quote: "Quote".into(),
            table: "Table".into(),
            image: "Image".into(),
            footnote: Rc::new(|number| format!("Footnote {number}").into()),
        }
    }
}

/// What a laid-out block hands over for the description: the block it was
/// shaped from, and where it is. `lines` is empty where nothing in the block
/// needs a place finer than the block's own.
pub(crate) struct Block {
    pub(crate) block: Rc<RenderBlock>,
    pub(crate) bounds: Bounds<Pixels>,
    pub(crate) lines: Vec<LaidOutLine>,
}

/// One frame's description, filled in as the frame is drawn: blocks add
/// themselves as they are laid out, [`Document::describe`] turns them into
/// nodes, and paint registers what those nodes do.
#[derive(Default)]
pub(crate) struct Frame {
    pub(crate) blocks: RefCell<Vec<Block>>,
    presses: RefCell<Vec<(NodeId, Press)>>,
    /// The field's text as it was last described, which is the text the
    /// positions in an incoming request refer to.
    pub(crate) text: RefCell<Option<FieldText>>,
}

impl Frame {
    /// Whether a block's lines are worth keeping: a field reads all of them,
    /// and structure within a block is placed by them.
    pub(crate) fn wants_lines(&self, block: &RenderBlock, editable: bool) -> bool {
        editable
            || matches!(block.kind, crate::BlockKind::Table { .. })
            || !block.image_overlays.is_empty()
            || block.inlines.iter().any(|run| run.style.link)
    }

    /// Register what following a described link or pressing a described embed
    /// does. Paint is when gpui takes action listeners.
    pub(crate) fn register_presses(
        &self,
        on_link: Option<&LinkClickHandler>,
        on_embed: Option<&EmbedClickHandler>,
        window: &mut Window,
    ) {
        for (id, press) in self.presses.borrow_mut().drain(..) {
            let run: Run = match (press, on_link, on_embed) {
                (Press::Link(target), Some(handler), _) => {
                    let handler = handler.clone();
                    Box::new(move |window, cx| handler(&target, window, cx))
                }
                (Press::Embed(ordinal), _, Some(handler)) => {
                    let handler = handler.clone();
                    Box::new(move |window, cx| handler(ordinal, window, cx))
                }
                _ => continue,
            };
            window.on_a11y_action(id, Action::Click, move |_, window, cx| run(window, cx));
        }
    }
}

type Run = Box<dyn Fn(&mut Window, &mut App)>;

/// What pressing a described node does.
#[derive(Clone)]
enum Press {
    Link(LinkTarget),
    Embed(u64),
}

/// Everything a frame's description is made from.
pub(crate) struct Document {
    pub(crate) frame: Rc<Frame>,
    pub(crate) source: Arc<str>,
    pub(crate) tree: Vec<SyntaxNode>,
    /// The links that can be followed, which is none without a handler.
    pub(crate) links: Vec<LinkSpan>,
    pub(crate) embeds: EmbedMap,
    pub(crate) embeds_press: bool,
    pub(crate) words: AccessibilityWords,
    pub(crate) scale: f32,
    pub(crate) style: MarkdownStyle,
    /// The selection, and whether its caret at a wrap opens the lower row,
    /// for an editable editor.
    pub(crate) field: Option<(Selection, bool)>,
    /// Whether the last block may still be being written.
    pub(crate) growing: bool,
}

impl Document {
    /// Describe the document as children of the node being built.
    pub(crate) fn describe(mut self, builder: &mut A11ySubtreeBuilder) {
        if self.growing {
            outline::drop_unfinished(&mut self.tree);
        }
        let blocks = self.frame.blocks.take();
        let outline = outline::Outline {
            source: &self.source,
            blocks: &blocks,
            links: &self.links,
            embeds: &self.embeds,
            embeds_press: self.embeds_press,
            words: &self.words,
            style: &self.style,
            scale: self.scale,
        };
        let parts = match self.field {
            None => outline.document(&self.tree),
            Some((selection, downstream)) => {
                let mut text = FieldText::new(
                    &self.source,
                    &blocks,
                    &self.embeds,
                    &self.words,
                    &self.style,
                );
                text.describe(selection, downstream, self.scale, builder);
                *self.frame.text.borrow_mut() = Some(text);
                outline.links_and_images(&self.tree)
            }
        };
        let described = builder.parent_node().children().to_vec();
        let mut presses = self.frame.presses.borrow_mut();
        let ids = push(builder, parts, &mut Vec::new(), &mut presses);
        // Every node was pushed as a child of the editor's own; keep only the
        // outermost there.
        builder
            .parent_node()
            .set_children([described, ids].concat());
    }
}

/// A node and what is under it.
struct Part {
    node: Node,
    children: Vec<Part>,
    press: Option<Press>,
}

impl Part {
    fn new(role: Role) -> Self {
        Self {
            node: Node::new(role),
            children: Vec::new(),
            press: None,
        }
    }

    /// Plain text, as gpui's own text elements describe it.
    fn text(text: impl Into<String>) -> Self {
        let mut part = Self::new(Role::Label);
        part.node.set_value(text.into().into_boxed_str());
        part
    }

    fn labelled(role: Role, label: impl Into<String>) -> Self {
        let mut part = Self::new(role);
        part.node.set_label(label.into().into_boxed_str());
        part
    }

    fn holding(mut self, children: Vec<Part>) -> Self {
        self.children = children;
        self
    }

    /// Place the node, in window coordinates.
    fn at(mut self, bounds: Option<Bounds<Pixels>>, scale: f32) -> Self {
        if let Some(bounds) = bounds {
            self.node.set_bounds(rect(bounds, scale));
        }
        self
    }

    /// Place the node around what it holds.
    fn around_children(mut self) -> Self {
        let around = self
            .children
            .iter()
            .filter_map(|child| child.node.bounds())
            .reduce(|a, b| a.union(b));
        if let Some(around) = around {
            self.node.set_bounds(around);
        }
        self
    }

    fn pressing(mut self, press: Press) -> Self {
        self.node.add_action(Action::Click);
        self.press = Some(press);
        self
    }
}

/// Push `parts` and everything under them, returning the outermost ids. A
/// node's id is its place in the outline, so an unchanged document keeps its
/// ids and a reader keeps their place in it.
fn push(
    builder: &mut A11ySubtreeBuilder,
    parts: Vec<Part>,
    path: &mut Vec<usize>,
    presses: &mut Vec<(NodeId, Press)>,
) -> Vec<NodeId> {
    let mut ids = Vec::with_capacity(parts.len());
    for (place, mut part) in parts.into_iter().enumerate() {
        path.push(place);
        let children = push(builder, part.children, path, presses);
        if !children.is_empty() {
            part.node.set_children(children);
        }
        let id = builder.synthetic_node_id(("part", &path[..]));
        path.pop();
        if builder.push_child(id, part.node) {
            ids.push(id);
            presses.extend(part.press.map(|press| (id, press)));
        }
    }
    ids
}

/// Window coordinates as AccessKit takes them, in device pixels.
fn rect(bounds: Bounds<Pixels>, scale: f32) -> Rect {
    let at = |p: Pixels| f64::from(p.as_f32() * scale);
    Rect {
        x0: at(bounds.left()),
        y0: at(bounds.top()),
        x1: at(bounds.right()),
        y1: at(bounds.bottom()),
    }
}

/// The text a block shows for a span of its source.
struct Shown<'a> {
    source: &'a str,
    block: &'a RenderBlock,
    index: BlockIndex,
    /// The images and typeset math, whose bytes the block hides, as
    /// `(start, end, what they read as)` in source order.
    drawn: Vec<(usize, usize, Drawn)>,
}

enum Drawn {
    /// Alt text.
    Image(Range<usize>),
    /// LaTeX.
    Math(Range<usize>),
}

impl<'a> Shown<'a> {
    fn new(source: &'a str, block: &'a RenderBlock) -> Self {
        let math = block.math_overlays.iter().map(|math| {
            (
                math.source_range.start,
                math.source_range.end,
                Drawn::Math(math.content_range.clone()),
            )
        });
        let images = block.image_overlays.iter().map(|image| {
            (
                image.source_range.start,
                image.source_range.end,
                Drawn::Image(image.alt_range.clone()),
            )
        });
        let mut drawn: Vec<_> = math.chain(images).collect();
        drawn.sort_by_key(|(start, ..)| *start);
        Self {
            source,
            block,
            index: BlockIndex::new(block),
            drawn,
        }
    }

    /// What `range` shows, a line break where one is shown.
    fn text(&self, range: Range<usize>) -> String {
        let mut out = String::new();
        self.push(range, &mut out);
        out
    }

    fn push(&self, range: Range<usize>, out: &mut String) {
        let mut at = range.start.max(self.block.source_range.start);
        let end = range.end.min(self.block.source_range.end);
        while at < end {
            let next = self.drawn.partition_point(|(start, ..)| *start < at);
            let next = self.drawn.get(next);
            if let Some((start, past, drawn)) = next
                && *start == at
            {
                match drawn {
                    Drawn::Image(alt) => out.push_str(self.source[alt.clone()].trim()),
                    Drawn::Math(latex) => out.push_str(self.source[latex.clone()].trim()),
                }
                at = (*past).max(at + 1);
                continue;
            }
            let limit = self.block.source_range.end;
            if let Some(sub) = self.index.substitution_at(self.block, at, limit) {
                out.push_str(&sub.display);
                at = sub.source_range.end.max(at + 1);
                continue;
            }
            if let Some(hidden) = self.index.hidden_end_at(at) {
                at = [
                    Some(hidden),
                    self.index.next_substitution_after(at),
                    next.map(|(start, ..)| *start),
                ]
                .into_iter()
                .flatten()
                .min()
                .unwrap_or(hidden);
                continue;
            }
            let Some(ch) = self.source[at..].chars().next() else {
                break;
            };
            out.push(ch);
            at += ch.len_utf8();
        }
    }
}

/// The box around what `range` shows on `lines`.
fn bounds_on(lines: &[LaidOutLine], range: &Range<usize>) -> Option<Bounds<Pixels>> {
    lines
        .iter()
        .filter(|line| line.source_range.start < range.end && line.source_range.end > range.start)
        .map(|line| {
            let start = line.local_position_for_source_offset_biased(range.start, true);
            let end = line.local_position_for_source_offset(range.end);
            let (left, right) = if end.y > start.y {
                (px(0.), line.line.width())
            } else {
                (start.x, end.x)
            };
            Bounds::new(
                line.origin + point(left, start.y),
                size(
                    (right - left).max(px(1.)),
                    (end.y - start.y).max(px(0.)) + line.row_height,
                ),
            )
        })
        .reduce(|a, b| a.union(&b))
}
