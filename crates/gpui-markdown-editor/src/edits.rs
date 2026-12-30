//! Changes to the document's text, and where they leave the offsets into it.

use std::ops::Range;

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
