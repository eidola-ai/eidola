//! What a rendered block shows of its source, piece by piece: the one walk
//! behind reading a block aloud, searching it and naming it. It keeps to the
//! order `element::build_display_line` shapes by (a substitution, then a
//! hidden range, then the source), and adds what shaping leaves to other
//! passes: a drawn image or formula, and the grid between a table's cells.

use std::ops::Range;

use crate::element::BlockIndex;
use crate::render_spec::{BlockKind, RenderBlock};
use crate::table::RowKind;

/// One piece of what a block shows. The bytes between two pieces show
/// nothing at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Segment<'a> {
    /// These bytes as they are.
    Text(Range<usize>),
    /// Other text than the source's: an escape's character, an entity's.
    Replaced {
        source: Range<usize>,
        shown: &'a str,
        /// Smart punctuation, whose source is what a reader types.
        typographic: bool,
    },
    /// Something other than text, with the text either side of it apart.
    Drawn { source: Range<usize>, drawn: Drawn },
    /// A table's grid, between or round its cells.
    Grid(Range<usize>),
}

/// What is drawn, as the source range that describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Drawn {
    /// An image: its alt text. A failed one shows its markup, which is still
    /// this: whether an image loads is not the document's to say.
    Image(Range<usize>),
    /// A formula: its LaTeX. One that cannot be typeset shows its source, so
    /// it is [`Segment::Text`].
    Math(Range<usize>),
}

/// A block's [`Segment`]s, looked up once for all the ranges asked of it.
pub struct Visible<'a> {
    source: &'a str,
    block: &'a RenderBlock,
    index: BlockIndex,
    /// In source order.
    drawn: Vec<(Range<usize>, Drawn)>,
    cells: Vec<Range<usize>>,
}

impl<'a> Visible<'a> {
    pub fn new(source: &'a str, block: &'a RenderBlock) -> Self {
        // A block that has been laid out holds the space a formula takes, so
        // it need not be typeset again to know that it can be.
        let typesets = |math: &&crate::render_spec::MathOverlay| {
            block
                .substitutions
                .iter()
                .any(|s| s.source_range == math.source_range)
                || crate::element::math_overlay_typesets(block, source, math)
        };
        let math = block.math_overlays.iter().filter(typesets).map(|math| {
            let latex = Drawn::Math(math.content_range.clone());
            (math.source_range.clone(), latex)
        });
        let images = block.image_overlays.iter().map(|image| {
            let alt = Drawn::Image(image.alt_range.clone());
            (image.source_range.clone(), alt)
        });
        let whole = match &block.kind {
            BlockKind::Image {
                alt_range,
                edit_mode: false,
                ..
            } => Some(Drawn::Image(alt_range.clone())),
            BlockKind::DisplayMath {
                content_range,
                edit_mode: false,
            } => Some(Drawn::Math(content_range.clone())),
            _ => None,
        };
        let whole = whole.map(|drawn| (block.source_range.clone(), drawn));
        let mut drawn: Vec<_> = math.chain(images).chain(whole).collect();
        drawn.sort_by_key(|(range, _)| range.start);
        Self {
            source,
            block,
            index: BlockIndex::new(block),
            drawn,
            cells: cells(block),
        }
    }

    /// What `range` shows, in source order.
    pub fn segments(&self, range: Range<usize>) -> impl Iterator<Item = Segment<'a>> + '_ {
        let end = range
            .end
            .min(self.block.source_range.end)
            .min(self.source.len());
        let mut at = range.start.max(self.block.source_range.start);
        std::iter::from_fn(move || {
            while at < end {
                let next = self.drawn.partition_point(|(range, _)| range.start < at);
                let next = self.drawn.get(next);
                if let Some((source, drawn)) = next
                    && source.start == at
                    && source.end > at
                {
                    at = source.end;
                    return Some(Segment::Drawn {
                        source: source.clone(),
                        drawn: drawn.clone(),
                    });
                }
                let limit = self.block.source_range.end;
                if let Some(sub) = self.index.substitution_at(self.block, at, limit)
                    && sub.source_range.end > at
                {
                    let source = sub.source_range.clone();
                    at = source.end;
                    let typed = &self.source[source.clone()];
                    return Some(Segment::Replaced {
                        source,
                        shown: &sub.display,
                        typographic: crate::parser::typographic_display(typed, &sub.display)
                            .is_some(),
                    });
                }
                // Where the next piece may begin, whatever this one is.
                let mut stop = end;
                if let Some(sub) = self.index.next_substitution_after(at) {
                    stop = stop.min(sub);
                }
                if let Some((source, _)) = next {
                    stop = stop.min(source.start.max(at + 1));
                }
                if let Some(hidden) = self.index.hidden_end_at(at) {
                    let from = at;
                    at = hidden.min(stop);
                    if self.cells.is_empty() {
                        continue;
                    }
                    match cell_at(&self.cells, from) {
                        CellAt::Inside(cell) => at = at.min(cell),
                        CellAt::Between(cell) => {
                            at = at.min(cell.unwrap_or(at));
                            return Some(Segment::Grid(from..at));
                        }
                    }
                    continue;
                }
                let from = at;
                at = self.index.next_hidden_after(at).unwrap_or(stop).min(stop);
                return Some(Segment::Text(from..at));
            }
            None
        })
    }

    /// What `range` reads as: its text, a line break where one is shown, and
    /// a drawn thing's description.
    pub fn text(&self, range: Range<usize>) -> String {
        let mut out = String::new();
        for segment in self.segments(range) {
            match segment {
                Segment::Text(range) => out.push_str(&self.source[range]),
                Segment::Replaced { shown, .. } => out.push_str(shown),
                Segment::Drawn { drawn, .. } => {
                    let (Drawn::Image(words) | Drawn::Math(words)) = drawn;
                    out.push_str(self.source[words].trim());
                }
                Segment::Grid(_) => out.push(' '),
            }
        }
        out
    }
}

/// The content ranges of a table's cells, in source order. The delimiter row
/// has none, so it is all grid.
fn cells(block: &RenderBlock) -> Vec<Range<usize>> {
    let BlockKind::Table { geometry, .. } = &block.kind else {
        return Vec::new();
    };
    geometry
        .rows
        .iter()
        .filter(|row| row.kind != RowKind::Delimiter)
        .flat_map(|row| row.cells.iter().cloned())
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum CellAt {
    /// Inside a cell, whose content ends here.
    Inside(usize),
    /// Outside every cell, until the next one begins, if one does.
    Between(Option<usize>),
}

/// Where `at` falls among `cells`. A search, since it is asked once for every
/// hidden range and a table has one of those for every cell.
fn cell_at(cells: &[Range<usize>], at: usize) -> CellAt {
    let next = cells.partition_point(|cell| cell.start <= at);
    if let Some(cell) = next.checked_sub(1).map(|i| &cells[i])
        && at < cell.end
    {
        return CellAt::Inside(cell.end);
    }
    CellAt::Between(cells.get(next).map(|cell| cell.start))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::element::build_display_line;
    use crate::embed::EmbedMap;
    use crate::state::{EditorState, Selection};

    fn spec(state: &EditorState) -> crate::render_spec::RenderSpec {
        let tree = crate::parser::parse(&state.markdown);
        crate::render::render(state, &tree, &EmbedMap::default())
    }

    /// With the caret at every place in turn.
    #[test]
    fn the_segments_are_what_is_shaped() {
        for source in [
            "Some *styled* **words**, `code` and a [link](https://example.com).",
            "**&amp;** and \\* and it's -- \"quoted\"...",
            "> # A heading\n>\n> - an item\n>   that *goes* on\n\n1. one\n2. [ ] two",
            "```rust\nlet a = \"*b*\";\n```\n\n---\n\nend  \nhard",
            "| a | `b` |\n| --- | :-: |\n| x&amp;y | **z** |",
            "> [!NOTE]\n> body[^1]\n\n[^1]: a note",
            "汉字**强调**，结束\n下一行",
        ] {
            for caret in (0..=source.len()).filter(|&at| source.is_char_boundary(at)) {
                let state = EditorState {
                    markdown: source.to_string(),
                    selection: Selection::Cursor(caret),
                };
                for block in &spec(&state).blocks {
                    let index = BlockIndex::new(block);
                    let (shaped, _) =
                        build_display_line(source, &block.source_range, block, &index);
                    let visible = Visible::new(source, block);
                    let read: String = visible
                        .segments(block.source_range.clone())
                        .map(|segment| match segment {
                            Segment::Text(range) => source[range].to_string(),
                            Segment::Replaced { shown, .. } => shown.to_string(),
                            Segment::Grid(_) => String::new(),
                            Segment::Drawn { .. } => unreachable!(),
                        })
                        .collect();
                    assert_eq!(read, shaped, "{source:?} at {caret}");
                }
            }
        }
    }

    #[test]
    fn what_is_drawn_reads_as_its_description() {
        let read = |source: &str| {
            let state = EditorState {
                markdown: format!("{source}\n\nend"),
                selection: Selection::Cursor(source.len() + 3),
            };
            let block = spec(&state).blocks[0].clone();
            Visible::new(&state.markdown, &block).text(block.source_range.clone())
        };
        assert_eq!(
            read("an ![alt &amp; text](u.png) here"),
            "an alt &amp; text here"
        );
        assert_eq!(read("![alone](u.png)"), "alone");
        assert_eq!(read("so $x^2$ it is"), "so x^2 it is");
        assert_eq!(read("$$\nx^2\n$$"), "x^2");
        assert_eq!(
            read("so $\\frac{x$ it is"),
            "so $\\frac{x$ it is",
            "what cannot be typeset is on the page as its source"
        );
        assert_eq!(read("$$\n\\frac{x\n$$"), "$$\n\\frac{x\n$$");
    }

    #[test]
    fn a_place_is_in_a_cell_or_in_the_grid() {
        let cells = vec![2..5, 5..5, 8..9, 12..20];
        for at in 0..24 {
            let expected = match cells.iter().find(|c| c.contains(&at)) {
                Some(cell) => CellAt::Inside(cell.end),
                None => CellAt::Between(cells.iter().map(|c| c.start).find(|&s| s > at)),
            };
            assert_eq!(cell_at(&cells, at), expected, "at byte {at}");
        }
        assert_eq!(cell_at(&[], 7), CellAt::Between(None));
    }
}
