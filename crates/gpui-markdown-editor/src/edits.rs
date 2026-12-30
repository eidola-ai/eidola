//! Changes to the document's text, and where they leave the offsets into it.

use std::ops::Range;

use crate::state::Selection;

/// One span of the text to replace, in the offsets of the text before any
/// edit of its list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceEdit {
    pub range: Range<usize>,
    pub replacement: String,
}

/// Edits that say where the selection goes, where [`map_offset`] could not
/// tell: into the first cell of a row they put in, say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub edits: Vec<SourceEdit>,
    /// In the text the edits leave.
    pub selection: Selection,
}

impl Change {
    pub(crate) fn caret(edits: Vec<SourceEdit>, cursor: usize) -> Self {
        Self {
            edits,
            selection: Selection::Cursor(cursor),
        }
    }
}

/// `text` with `edits` made. They are in order and none overlaps the next,
/// though an insertion may sit where the next begins.
pub fn splice(text: &str, edits: &[SourceEdit]) -> String {
    debug_assert!(
        edits.windows(2).all(|w| w[0].range.end <= w[1].range.start),
        "edits must be sorted and must not overlap; got {edits:?}",
    );
    let added: usize = edits.iter().map(|e| e.replacement.len()).sum();
    let mut out = String::with_capacity(text.len() + added);
    let mut last = 0;
    for edit in edits {
        out.push_str(&text[last..edit.range.start]);
        out.push_str(&edit.replacement);
        last = edit.range.end;
    }
    out.push_str(&text[last..]);
    out
}

/// Which side of a text put in exactly at an offset the offset ends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bias {
    Before,
    After,
}

/// Where `edits` (as [`splice`] takes them) leave `offset`. One inside a
/// replaced span goes to the end of what replaced it.
pub fn map_offset(edits: &[SourceEdit], offset: usize, bias: Bias) -> usize {
    let (mut removed, mut added) = (0, 0);
    for edit in edits {
        let put_in_here = edit.range.is_empty() && edit.range.start == offset;
        if edit.range.end <= offset && !(put_in_here && bias == Bias::Before) {
            removed += edit.range.len();
            added += edit.replacement.len();
        } else if edit.range.start < offset && offset < edit.range.end {
            return edit.range.start - removed + added + edit.replacement.len();
        } else {
            break;
        }
    }
    offset - removed + added
}

/// Accumulates [`SourceEdit`]s during construction, then emits a
/// sorted, non-overlapping list ready for [`splice`]. Producers
/// push edits in arbitrary order; [`finish`](Self::finish) sorts
/// them by `(range.start, range.end)` and resolves any overlap
/// between adjacent edits deterministically — adjacent strips with
/// empty replacements merge into one larger strip, and strictly
/// overlapping non-strip edits drop the later edit (matching the
/// "longer / earlier wins" rule).
///
/// `splice`'s assertion on overlap is a defensive invariant; this
/// builder is the friendlier failure mode that resolves the overlap
/// rather than crashing the editor when a producer emits a malformed
/// edit list (two strips overlap by one byte in `[LI, LI, BQ]` chains).
#[derive(Debug, Default)]
pub struct SourceEditList {
    edits: Vec<SourceEdit>,
}

impl SourceEditList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, edit: SourceEdit) {
        // Drop true no-ops (zero-length range with empty replacement).
        if edit.range.start == edit.range.end && edit.replacement.is_empty() {
            return;
        }
        self.edits.push(edit);
    }

    pub fn extend(&mut self, iter: impl IntoIterator<Item = SourceEdit>) {
        for e in iter {
            self.push(e);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.edits.is_empty()
    }

    /// Sort edits by `(range.start, range.end)` and merge overlapping
    /// strips. Insertions (zero-length ranges) precede replacements
    /// at the same start; consecutive strip edits (empty replacement,
    /// overlapping or adjacent ranges) collapse into one combined
    /// strip. The result satisfies the
    /// `prev.range.end <= next.range.start` invariant [`splice`]
    /// asserts.
    pub fn finish(mut self) -> Vec<SourceEdit> {
        if self.edits.is_empty() {
            return self.edits;
        }
        self.edits
            .sort_by_key(|e| (e.range.start, e.range.end, !e.replacement.is_empty()));
        let mut out: Vec<SourceEdit> = Vec::with_capacity(self.edits.len());
        for e in self.edits {
            match out.last_mut() {
                Some(prev) if prev.range.end > e.range.start => {
                    // Overlap. Two cases collapse here:
                    //
                    // 1. Both edits are pure strips (empty
                    //    replacement). Merging extends `prev.range`
                    //    forward to `max(prev.end, e.end)`. This is
                    //    the symmetric Tab/Shift+Tab path: when two
                    //    strip producers race on the same line in a
                    //    deeply-nested chain, one combined strip is
                    //    the right semantics.
                    // 2. Otherwise, prefer the longer edit (the one
                    //    whose range covers more bytes). On a tie,
                    //    keep the existing `prev` (earlier in input
                    //    order — typically the one closer to the
                    //    cursor's intended action).
                    if prev.replacement.is_empty() && e.replacement.is_empty() {
                        prev.range.end = prev.range.end.max(e.range.end);
                    } else {
                        let prev_len = prev.range.end - prev.range.start;
                        let e_len = e.range.end - e.range.start;
                        if e_len > prev_len {
                            *prev = e;
                        }
                        // else: drop `e`.
                    }
                }
                _ => out.push(e),
            }
        }
        out
    }
}

/// The one span in which two versions of a text differ.
///
/// Often several spans would do: `aa` becomes `aaa` by an `a` put in at any of
/// three places. [`Self::earliest`] and [`Self::latest`] take the two ends of
/// that choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Replaced {
    pub(crate) old: Range<usize>,
    pub(crate) new: Range<usize>,
}

impl Replaced {
    /// The earliest span. A paragraph or a code block put in above one that
    /// opens with the same characters reads as put in whole.
    pub(crate) fn earliest(old: &str, new: &str) -> Self {
        let after = shared_end(old, new);
        let start = shared_start(&old[..old.len() - after], &new[..new.len() - after]);
        Self::of(old, new, start, after)
    }

    /// The latest span. A letter typed into a run of itself reads as typed at
    /// the run's end.
    pub(crate) fn latest(old: &str, new: &str) -> Self {
        let start = shared_start(old, new);
        let after = shared_end(&old[start..], &new[start..]);
        Self::of(old, new, start, after)
    }

    fn of(old: &str, new: &str, start: usize, after: usize) -> Self {
        Self {
            old: start..old.len() - after,
            new: start..new.len() - after,
        }
    }

    /// Where the block at `block` starts now, or `None` when it is not
    /// certainly still there: the span cut across one of its ends.
    pub(crate) fn moved_block(&self, block: &Range<usize>) -> Option<usize> {
        if self.old.end <= block.start {
            Some(block.start - self.old.end + self.new.end)
        } else if self.old.start >= block.start
            && (self.old.end <= block.end || self.old.start >= block.end)
        {
            Some(block.start)
        } else {
            None
        }
    }
}

fn shared_start(a: &str, b: &str) -> usize {
    shared(a.chars().zip(b.chars()))
}

fn shared_end(a: &str, b: &str) -> usize {
    shared(a.chars().rev().zip(b.chars().rev()))
}

fn shared(pairs: impl Iterator<Item = (char, char)>) -> usize {
    pairs
        .take_while(|(x, y)| x == y)
        .map(|(x, _)| x.len_utf8())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_offset_goes_with_the_text_round_it() {
        let edit = |range, replacement: &str| SourceEdit {
            range,
            replacement: replacement.to_string(),
        };
        let edits = [edit(2..2, "++"), edit(4..6, "x"), edit(8..9, "")];
        assert_eq!(splice("0123456789", &edits), "01++23x679");
        let at = |offset, bias| map_offset(&edits, offset, bias);
        assert_eq!((at(2, Bias::Before), at(2, Bias::After)), (2, 4));
        assert_eq!(at(1, Bias::After), 1);
        assert_eq!(at(5, Bias::Before), 7, "inside a replaced span");
        for bias in [Bias::Before, Bias::After] {
            assert_eq!(at(6, bias), 7, "at a replaced span's end");
            assert_eq!(at(9, bias), 9);
        }
    }

    #[test]
    fn a_span_covers_whole_characters() {
        // `é` and `è` share their first byte.
        let edit = Replaced::latest("caf\u{e9} noir", "caf\u{e8} noir");
        assert_eq!((edit.old.clone(), edit.new.clone()), (3..5, 3..5));
        assert_eq!(edit, Replaced::earliest("caf\u{e9} noir", "caf\u{e8} noir"));
    }

    #[test]
    fn a_span_that_could_be_several_is_the_one_asked_for() {
        assert_eq!(Replaced::earliest("aa", "aaa").new, 0..1);
        assert_eq!(Replaced::latest("aa", "aaa").new, 2..3);
        assert_eq!(Replaced::earliest("aaa", "a").old, 0..2);
        assert_eq!(Replaced::latest("aaa", "a").old, 1..3);
    }

    #[test]
    fn a_block_is_followed_past_a_neighbour_like_it() {
        let (one, two) = ("```\none\n```", "```\ntwo\n```");
        let both = format!("{one}\n\n{two}");
        let second = one.len() + 2..both.len();

        let added = Replaced::earliest(two, &both);
        assert_eq!(added.moved_block(&(0..two.len())), Some(second.start));
        let removed = Replaced::earliest(&both, two);
        assert_eq!(removed.moved_block(&second), Some(0));
        assert_eq!(removed.moved_block(&(0..one.len())), None);

        let appended = Replaced::earliest(one, &both);
        assert_eq!(appended.moved_block(&(0..one.len())), Some(0));
        let typed = Replaced::earliest(&both, &both.replace("two", "tw o"));
        assert_eq!(typed.moved_block(&second), Some(second.start));
    }
}
