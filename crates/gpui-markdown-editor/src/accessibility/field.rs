//! An editable document as one text field.
//!
//! The field's text is the document as laid out: a list item opens with its
//! marker, an image reads as its alt text and typeset math as its LaTeX, and
//! each line break ends a line. Every character keeps the source bytes it
//! shows, so a caret or an edit given in characters lands in the markdown
//! without touching the delimiters the reader cannot see.

use std::ops::Range;

use gpui::accesskit::{ActionData, Node, NodeId, Role, TextDirection, TextPosition, TextSelection};
use gpui::{A11ySubtreeBuilder, Bounds, Pixels, point, px, size};
use unicode_segmentation::UnicodeSegmentation;

use super::{AccessibilityWords, Block, Shown, rect};
use crate::element::{BlockIndex, LaidOutLine, LineGlyphs, MATH_PAD_CHAR};
use crate::embed::EmbedMap;
use crate::render_spec::{BlockKind, Container, RenderBlock};
use crate::state::{EditorState, Selection};

/// AccessKit counts characters and word starts within a run in bytes.
const MAX_RUN: usize = u8::MAX as usize;

/// One character, as a reader steps through them.
struct Character {
    /// Where it starts in the field's text.
    at: usize,
    /// The source it shows. Characters that stand for one piece of source
    /// together (math, alt text, a list marker) share its whole range.
    source: Range<usize>,
    /// From the start of its row.
    x: Pixels,
    width: Pixels,
}

/// Characters side by side on one row.
struct Run {
    characters: Range<usize>,
    bounds: Bounds<Pixels>,
    /// Whether it goes on from the run before it on the same row.
    continues: bool,
    /// Whether its row is a line's second or later.
    wrapped: bool,
}

/// An edit to the source.
#[derive(Debug, PartialEq)]
pub(crate) struct Replacement {
    pub(crate) range: Range<usize>,
    pub(crate) text: String,
}

/// The text of an editable editor, as assistive technology is given it.
pub(crate) struct FieldText {
    source: std::sync::Arc<str>,
    text: String,
    characters: Vec<Character>,
    runs: Vec<Run>,
    /// The runs' nodes, once described.
    nodes: Vec<NodeId>,
}

impl FieldText {
    pub(super) fn new(
        source: &std::sync::Arc<str>,
        blocks: &[Block],
        embeds: &EmbedMap,
        words: &AccessibilityWords,
    ) -> Self {
        let mut field = Self {
            source: source.clone(),
            text: String::new(),
            characters: Vec::new(),
            runs: Vec::new(),
            nodes: Vec::new(),
        };
        // The line before the one being added, and where it was.
        let mut before: Option<(usize, usize)> = None;
        for (block_ix, block) in blocks.iter().enumerate() {
            let index = BlockIndex::new(&block.block);
            let drawn = drawn_block(source, &block.block, embeds, words);
            let mut cells = cells(&block.block.kind);
            let lines = block
                .lines
                .iter()
                // A fence hidden until the caret is on it shows nothing.
                .filter(|line| !(line.is_delimiter && line.line.text.is_empty()))
                // What is drawn whole is one line, whatever its source.
                .take(if drawn.is_some() { 1 } else { usize::MAX });
            for line in lines {
                let start = line.source_range.start;
                let place = match &mut cells {
                    None => Place::Line,
                    Some(cells) => match cells.place(start) {
                        Some(place) => place,
                        None => continue,
                    },
                };
                if let Some((block_before, line_before)) = before {
                    let same_row = block_before == block_ix
                        && !source[line_before..start.max(line_before)].contains('\n');
                    match place {
                        Place::Line => field.end_line("\n", start),
                        Place::Cell if same_row => field.end_line("\t", start),
                        Place::Cell => field.end_line("\n", start),
                        Place::WithinCell => {}
                    }
                }
                before = Some((block_ix, start));
                field.push_line(line, &block.block, &index, drawn.as_deref());
                if let (Place::WithinCell, Some(run)) = (place, field.runs.last_mut()) {
                    run.wrapped = true;
                }
            }
        }
        field
    }

    /// End the last line, with the bytes up to the next one's start.
    fn end_line(&mut self, separator: &str, next: usize) {
        let Some(run) = self.runs.last() else {
            return;
        };
        let at = self.text.len();
        let last = &self.characters[run.characters.clone()].last();
        let x = last.map_or(px(0.), |last| last.x + last.width);
        let start = self.content_end(next);
        self.text.push_str(separator);
        self.characters.push(Character {
            at,
            source: start..next.max(start),
            x,
            width: px(0.),
        });
        self.extend_last_run();
    }

    /// Where the last line's own bytes end, before its line break.
    fn content_end(&self, next: usize) -> usize {
        let last = self.characters.last().map_or(0, |last| last.source.end);
        let break_at = self
            .source
            .get(last..next)
            .and_then(|between| between.find('\n'))
            .map_or(next, |found| last + found);
        break_at.max(last)
    }

    /// Take the character just pushed into the last run, or into another
    /// beside it if that one is full.
    fn extend_last_run(&mut self) {
        let end = self.characters.len();
        let Some(run) = self.runs.last_mut() else {
            return;
        };
        if run.characters.len() < MAX_RUN {
            run.characters.end = end;
            return;
        }
        let next = Run {
            characters: end - 1..end,
            bounds: run.bounds,
            continues: true,
            wrapped: run.wrapped,
        };
        self.runs.push(next);
    }

    fn push_line(
        &mut self,
        line: &LaidOutLine,
        block: &RenderBlock,
        index: &BlockIndex,
        drawn: Option<&str>,
    ) {
        let glyphs = LineGlyphs::new(&line.line);
        let row_bounds = |row: usize| {
            Bounds::new(
                line.origin + point(px(0.), line.row_stride * row as f32),
                size(line.line.width().max(px(1.)), line.row_height),
            )
        };
        self.runs.push(Run {
            characters: self.characters.len()..self.characters.len(),
            bounds: row_bounds(0),
            continues: false,
            wrapped: false,
        });

        for overlay in &block.marker_overlays {
            let Some(Container::ListItem {
                kind,
                cursor_inside,
                ..
            }) = block.containers.get(overlay.level)
            else {
                continue;
            };
            if line.contains_source_offset(overlay.source_range.start) {
                let marker = crate::element::list_marker_display_text(*kind, *cursor_inside);
                self.push_standing_for(&marker, &overlay.source_range, px(0.), px(0.));
            }
        }

        if let Some(drawn) = drawn {
            let width = line.line.width();
            self.push_standing_for(drawn, &block.source_range, px(0.), width);
            return;
        }

        let text: &str = &line.line.text;
        let mut row = 0;
        let mut row_x = px(0.);
        let mut graphemes = text.grapheme_indices(true).peekable();
        while let Some((at, grapheme)) = graphemes.next() {
            while let Some(&(wrap, x)) = glyphs.wraps.get(row)
                && wrap <= at
            {
                row += 1;
                row_x = x;
                let start = self.characters.len();
                self.runs.push(Run {
                    characters: start..start,
                    bounds: row_bounds(row),
                    continues: false,
                    wrapped: true,
                });
            }
            let start = line.display_to_source[at];
            let x = glyphs.x_for_index(at) - row_x;
            let end_x = |end: usize| match glyphs.wraps.get(row) {
                Some(&(wrap, x)) if end >= wrap => x - row_x,
                _ => glyphs.x_for_index(end) - row_x,
            };
            if grapheme.starts_with(MATH_PAD_CHAR)
                && let Some((source, words)) = drawn_inline(&self.source, block, start)
            {
                let mut end = at + grapheme.len();
                while let Some((next, pad)) =
                    graphemes.next_if(|(next, _)| line.display_to_source[*next] == start)
                {
                    end = next + pad.len();
                }
                let words = words.to_owned();
                self.push_standing_for(&words, &source, x, (end_x(end) - x).max(px(0.)));
                continue;
            }
            // The last character's bytes, for one shaped from several.
            let last = line.display_to_source[at + grapheme.len() - 1];
            let end = match index.substitution_at(block, last, line.source_range.end) {
                Some(substitution) => substitution.source_range.end,
                None => {
                    let shown = self.source[last..].chars().next();
                    last + shown.map_or(0, char::len_utf8)
                }
            };
            self.push_character(
                grapheme,
                start..end,
                x,
                (end_x(at + grapheme.len()) - x).max(px(0.)),
            );
        }
    }

    /// Add words standing for one piece of source, spread over its width.
    fn push_standing_for(&mut self, words: &str, source: &Range<usize>, x: Pixels, width: Pixels) {
        let count = words.graphemes(true).count();
        let each = width / count.max(1) as f32;
        for (i, grapheme) in words.graphemes(true).enumerate() {
            // Only a line's end breaks a line.
            let grapheme = if grapheme.contains(['\n', '\r']) {
                " "
            } else {
                grapheme
            };
            self.push_character(grapheme, source.clone(), x + each * i as f32, each);
        }
    }

    fn push_character(&mut self, shown: &str, source: Range<usize>, x: Pixels, width: Pixels) {
        // A run holds a character's length in a byte.
        if shown.len() > MAX_RUN {
            for ch in shown.chars() {
                self.push_character(ch.encode_utf8(&mut [0; 4]), source.clone(), x, width);
            }
            return;
        }
        let at = self.text.len();
        self.text.push_str(shown);
        self.characters.push(Character {
            at,
            source,
            x,
            width,
        });
        self.extend_last_run();
    }

    fn shown(&self, characters: Range<usize>) -> &str {
        &self.text[self.byte(characters.start)..self.byte(characters.end)]
    }

    fn byte(&self, character: usize) -> usize {
        self.characters
            .get(character)
            .map_or(self.text.len(), |character| character.at)
    }

    /// Describe the text and the selection on the node being built. A browser
    /// has a text control of its own to read an edited field from, so there
    /// the text is only the node's value.
    pub(super) fn describe(
        &mut self,
        selection: Selection,
        downstream: bool,
        scale: f32,
        builder: &mut A11ySubtreeBuilder,
    ) {
        builder.parent_node().set_value(self.text.as_str());
        if cfg!(target_family = "wasm") {
            return;
        }
        self.nodes = (0..self.runs.len())
            .map(|run| builder.synthetic_node_id(("run", run)))
            .collect();
        for (i, run) in self.runs.iter().enumerate() {
            let mut node = self.run_node(run, scale);
            if run.continues {
                node.set_previous_on_line(self.nodes[i - 1]);
            }
            if self.runs.get(i + 1).is_some_and(|next| next.continues) {
                node.set_next_on_line(self.nodes[i + 1]);
            }
            builder.push_child(self.nodes[i], node);
        }
        if let (Some(anchor), Some(focus)) = (
            self.position(selection.anchor(), true),
            self.position(selection.head(), downstream),
        ) {
            // An unextended selection has one end.
            let anchor = if selection.is_collapsed() {
                focus
            } else {
                anchor
            };
            builder
                .parent_node()
                .set_text_selection(TextSelection { anchor, focus });
        }
    }

    fn run_node(&self, run: &Run, scale: f32) -> Node {
        let shown = self.shown(run.characters.clone());
        let characters = &self.characters[run.characters.clone()];
        let start = self.byte(run.characters.start);
        let mut words = Vec::new();
        for (at, word) in shown.split_word_bound_indices() {
            if !word.trim().is_empty()
                && let Ok(character) = characters.binary_search_by_key(&(start + at), |c| c.at)
            {
                words.push(character as u8);
            }
        }
        let origin = characters.first().map_or(px(0.), |first| first.x);
        let end = characters.last().map_or(origin, |last| last.x + last.width);
        let mut bounds = run.bounds;
        bounds.origin.x += origin;
        bounds.size.width = (end - origin).max(px(1.));

        let mut node = Node::new(Role::TextRun);
        node.set_value(shown);
        node.set_text_direction(TextDirection::LeftToRight);
        node.set_character_lengths(
            (run.characters.clone())
                .map(|c| (self.byte(c + 1) - self.byte(c)) as u8)
                .collect::<Vec<_>>(),
        );
        node.set_character_positions(
            characters
                .iter()
                .map(|c| (c.x - origin).as_f32() * scale)
                .collect::<Vec<_>>(),
        );
        node.set_character_widths(
            characters
                .iter()
                .map(|c| c.width.as_f32() * scale)
                .collect::<Vec<_>>(),
        );
        node.set_word_starts(words);
        node.set_bounds(rect(bounds, scale));
        node
    }

    /// The character a caret at `offset` stands before.
    fn character_at(&self, offset: usize) -> usize {
        self.characters
            .partition_point(|character| character.source.start < offset)
    }

    fn position(&self, offset: usize, downstream: bool) -> Option<TextPosition> {
        let character = self.character_at(offset);
        let mut run = self
            .runs
            .partition_point(|run| run.characters.end <= character)
            .min(self.runs.len().checked_sub(1)?);
        // Where a line wraps, a caret stands at the end of one row or the
        // start of the next.
        if !downstream && self.runs[run].wrapped && self.runs[run].characters.start == character {
            run -= 1;
        }
        Some(TextPosition {
            node: *self.nodes.get(run)?,
            character_index: character - self.runs[run].characters.start,
        })
    }

    /// Whether this describes `source` still, so that positions in it hold.
    pub(crate) fn describes(&self, source: &str) -> bool {
        *self.source == *source
    }

    /// The source selection a request asks for.
    pub(crate) fn selection(&self, data: Option<&ActionData>) -> Option<Selection> {
        let Some(ActionData::SetTextSelection(selection)) = data else {
            return None;
        };
        let character = |position: &TextPosition| {
            let run = self.nodes.iter().position(|id| *id == position.node)?;
            let run = &self.runs[run].characters;
            Some((run.start + position.character_index).min(run.end))
        };
        let anchor = character(&selection.anchor)?;
        let head = character(&selection.focus)?;
        Some(if anchor == head {
            Selection::Cursor(self.caret(head))
        } else if anchor < head {
            Selection::range(self.starts(anchor), self.ends(head))
        } else {
            Selection::range(self.ends(anchor), self.starts(head))
        })
    }

    /// The source of the character at `character`, or of the document's end.
    fn starts(&self, character: usize) -> usize {
        match self.characters.get(character) {
            Some(character) => character.source.start,
            None => self.ends(character),
        }
    }

    /// The end of the source of the character before `character`.
    fn ends(&self, character: usize) -> usize {
        character
            .checked_sub(1)
            .and_then(|before| self.characters.get(before))
            .map_or(0, |before| before.source.end)
    }

    /// Where a caret between two characters goes in the source: against the
    /// one before it on its line, so that what is typed there takes its style.
    fn caret(&self, character: usize) -> usize {
        let opens_line = character == 0
            || self
                .shown(character - 1..character)
                .contains(['\n', '\t', '\r']);
        if opens_line && character < self.characters.len() {
            self.starts(character)
        } else {
            self.ends(character)
        }
    }

    /// Whether a boundary falls within characters that share one source.
    fn splits(&self, character: usize) -> bool {
        character > 0
            && self.characters.get(character).is_some_and(|after| {
                let before = &self.characters[character - 1];
                before.source == after.source && !after.source.is_empty()
            })
    }

    /// The smallest edit that makes the field read `new`. `None` when it
    /// already does, or when the change falls inside something drawn from its
    /// source as a whole (half of a formula has no source to edit).
    pub(crate) fn replacement(&self, new: &str) -> Option<Replacement> {
        if new == self.text {
            return None;
        }
        let count = self.characters.len();
        let mut same = 0;
        while same < count && {
            let shown = self.shown(same..same + 1);
            new[self.byte(same)..].starts_with(shown)
        } {
            same += 1;
        }
        let kept = self.byte(same);
        let mut end = count;
        let mut new_end = new.len();
        while end > same {
            let shown = self.shown(end - 1..end);
            if new_end - kept < shown.len() || !new[kept..new_end].ends_with(shown) {
                break;
            }
            end -= 1;
            new_end -= shown.len();
        }
        if self.splits(same) || self.splits(end) {
            return None;
        }
        let range = if same == end {
            let caret = self.caret(same);
            caret..caret
        } else {
            let start = self.starts(same);
            start..self.ends(end).max(start)
        };
        Some(Replacement {
            range,
            text: new[kept..new_end].to_owned(),
        })
    }
}

/// Where a laid-out line begins.
enum Place {
    /// On a line of the document.
    Line,
    /// In a table cell of its own.
    Cell,
    /// Further into the cell of the line before.
    WithinCell,
}

/// A table's cells, to tell its lines of text from the empty lines laid out
/// for the pipes between them.
struct Cells {
    /// In source order.
    ranges: Vec<Range<usize>>,
    /// Where the last line that was a cell's began.
    last: Option<usize>,
}

fn cells(kind: &BlockKind) -> Option<Cells> {
    let BlockKind::Table { geometry, .. } = kind else {
        return None;
    };
    Some(Cells {
        ranges: (geometry.rows.iter())
            .flat_map(|row| row.cells.iter().cloned())
            .collect(),
        last: None,
    })
}

impl Cells {
    /// Where in a cell the line that begins at `start` is, if it is in one.
    /// A row's cells are laid out before its pipes, and a pipe begins no
    /// earlier than the cell before it ends.
    fn place(&mut self, start: usize) -> Option<Place> {
        let before = self.ranges.partition_point(|cell| cell.start <= start);
        let cell = &self.ranges[before.checked_sub(1)?];
        let place = match start == cell.start {
            true => Place::Cell,
            false if start < cell.end => Place::WithinCell,
            false => return None,
        };
        if self.last.is_some_and(|last| start <= last) {
            return None;
        }
        self.last = Some(start);
        Some(place)
    }
}

/// What a block drawn whole reads as in place of its source.
fn drawn_block(
    source: &str,
    block: &RenderBlock,
    embeds: &EmbedMap,
    words: &AccessibilityWords,
) -> Option<String> {
    match &block.kind {
        BlockKind::DisplayMath {
            content_range,
            edit_mode: false,
            ..
        } => Some(
            crate::element::sanitize_latex(&source[content_range.clone()], &block.containers)
                .trim()
                .to_owned(),
        ),
        BlockKind::Image {
            alt_range,
            edit_mode: false,
            ..
        } => Some(match source[alt_range.clone()].trim() {
            "" => words.image.to_string(),
            alt => alt.to_owned(),
        }),
        BlockKind::Embed { ordinal } => {
            let source = embeds.get(*ordinal)?;
            let state = EditorState::with_markdown(source);
            let spec = crate::render::render_readonly(&state, &crate::parser::parse(source));
            let shown = spec.blocks.iter().map(|block| {
                Shown::new(source, block)
                    .text(block.source_range.clone())
                    .trim()
                    .to_owned()
            });
            let shown: Vec<_> = shown.filter(|text| !text.is_empty()).collect();
            Some(shown.join(" "))
        }
        _ => None,
    }
}

/// The math or image drawn in the text at `start`, and what it reads as.
fn drawn_inline<'a>(
    source: &'a str,
    block: &RenderBlock,
    start: usize,
) -> Option<(Range<usize>, &'a str)> {
    let math = (block.math_overlays.iter())
        .find(|math| math.source_range.start == start)
        .map(|math| (&math.source_range, &math.content_range));
    let image = (block.image_overlays.iter())
        .find(|image| image.source_range.start == start)
        .map(|image| (&image.source_range, &image.alt_range));
    let (range, content) = math.or(image)?;
    Some((range.clone(), source[content.clone()].trim()))
}
