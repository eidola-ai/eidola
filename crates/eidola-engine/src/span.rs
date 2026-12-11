//! Which method computes each position's recurrent state, for an executor that runs some
//! prompt positions chunked ([`crate::executor::Executor::chunk_grid`]).
//!
//! A chunked recurrence computes a run of positions in chunks of `grid` positions: its bits
//! at a position depend on the chunk the position falls in and on where the run started,
//! not on the tokens alone as the token-by-token (*serial*) recurrence's do. A request's
//! **method map** fixes, from the request alone, which positions run chunked:
//!
//! - every position at or past the prompt's end (generated tokens, drafts, and a
//!   preempted request's recomputation of them) is serial;
//! - the prompt's **generated spans**, tokens an earlier turn of the conversation sampled,
//!   are serial, so a turn's continuation finds the state its previous turn left at the
//!   end of its answer, computed the way it was computed then;
//! - each remaining run of prompt positions `[s, e)` is chunked on `[⌈s⌉_grid, ⌊e⌋_block)`,
//!   and serial on the few positions outside it. Chunks are `[grid·j, grid·j + grid)` in
//!   absolute positions, so only a span's last chunk can be partial.
//!
//! A chunked span therefore starts on the grid and ends on a block boundary. Its states
//! exist only at its grid points and at its end: those, every boundary after a serial
//! position, and 0 are the request's **legal** boundaries, the only ones a row may end a
//! chunked run at, a state may be stored at, or a prefix-cache hit may resume from. The
//! prefix cache's keys carry each position's method ([`crate::hash`]), so a hit always
//! resumes from a state computed under the requester's own map up to it.
//!
//! The map is a function of the prompt length and the request's reported spans: a wrong
//! or missing report changes the request's own keys, so it can only cost a cache miss,
//! never another request's bits. With no spans reported the whole prompt is one run.

use std::ops::Range;

/// A request's method map. See the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodMap {
    grid: u32,
    /// The chunked spans, ascending and disjoint: each starts on the grid and ends on a
    /// block boundary.
    chunked: Vec<Range<u32>>,
}

impl MethodMap {
    /// The map of a prompt of `prompt_len` tokens whose `generated` spans an earlier turn
    /// sampled (ascending, disjoint, within the prompt: [`spans_are_valid`]), for chunks of
    /// `grid` positions over blocks of `block_size` (`grid` a multiple of it).
    pub fn new(grid: u32, block_size: u32, prompt_len: u32, generated: &[Range<u32>]) -> Self {
        assert!(
            grid > 0 && block_size > 0 && grid.is_multiple_of(block_size),
            "a chunk grid is a multiple of the block size"
        );
        debug_assert!(spans_are_valid(generated, prompt_len));
        let mut chunked = Vec::new();
        let mut push = |s: u32, e: u32| {
            let start = s.div_ceil(grid) * grid;
            let end = e / block_size * block_size;
            if start < end {
                chunked.push(start..end);
            }
        };
        let mut from = 0;
        for span in generated {
            push(from, span.start);
            from = span.end;
        }
        push(from, prompt_len);
        Self { grid, chunked }
    }

    /// The chunk grid.
    pub fn grid(&self) -> u32 {
        self.grid
    }

    /// The chunked spans, ascending.
    pub fn chunked_spans(&self) -> &[Range<u32>] {
        &self.chunked
    }

    /// The chunked span holding `pos`, if `pos` is chunked.
    pub fn span_at(&self, pos: u32) -> Option<Range<u32>> {
        let i = self.chunked.partition_point(|s| s.end <= pos);
        self.chunked.get(i).filter(|s| s.start <= pos).cloned()
    }

    /// Whether `pos` runs chunked.
    pub fn is_chunked(&self, pos: u32) -> bool {
        self.span_at(pos).is_some()
    }

    /// Whether the boundary before `pos` (after positions `0 .. pos`) is legal: 0, after a
    /// serial position, at a chunked span's grid point, or at its end.
    pub fn is_legal(&self, pos: u32) -> bool {
        pos == 0
            || !self.is_chunked(pos - 1)
            || pos.is_multiple_of(self.grid)
            || !self.is_chunked(pos)
    }

    /// The last legal boundary at or before `pos`.
    pub fn legal_at_or_before(&self, pos: u32) -> u32 {
        if self.is_legal(pos) {
            pos
        } else {
            // Inside a chunked span, which starts on the grid.
            pos / self.grid * self.grid
        }
    }

    /// Where the run of positions sharing `pos`'s method ends: its chunked span's end, or
    /// the next chunked span's start (`u32::MAX` past the last).
    pub fn run_end(&self, pos: u32) -> u32 {
        if let Some(s) = self.span_at(pos) {
            return s.end;
        }
        let i = self.chunked.partition_point(|s| s.end <= pos);
        self.chunked.get(i).map_or(u32::MAX, |s| s.start)
    }

    /// The method of each position of `[start, start + len)`, one bit each (chunked = 1),
    /// least significant bit first, packed into bytes: what a block's cache key carries.
    pub fn mask(&self, start: u32, len: u32) -> Vec<u8> {
        let mut out = vec![0u8; len.div_ceil(8) as usize];
        for i in 0..len {
            if self.is_chunked(start + i) {
                out[(i / 8) as usize] |= 1 << (i % 8);
            }
        }
        out
    }
}

/// Whether `spans` are a valid generated-span report for a prompt of `prompt_len` tokens:
/// each non-empty and within the prompt, ascending and disjoint.
pub fn spans_are_valid(spans: &[Range<u32>], prompt_len: u32) -> bool {
    spans.iter().all(|s| s.start < s.end && s.end <= prompt_len)
        && spans.windows(2).all(|w| w[0].end <= w[1].start)
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)] // span lists of one span
mod tests {
    use super::*;

    #[test]
    fn spans_start_on_the_grid_and_end_on_a_block() {
        let m = MethodMap::new(64, 16, 1000, &[300..410]);
        assert_eq!(m.chunked_spans(), &[0..288, 448..992]);
        assert!(m.is_chunked(0) && m.is_chunked(287) && !m.is_chunked(288));
        assert!(!m.is_chunked(410) && !m.is_chunked(447) && m.is_chunked(448));
        assert!(!m.is_chunked(992) && !m.is_chunked(5000));
        assert_eq!(m.run_end(0), 288);
        assert_eq!(m.run_end(300), 448);
        assert_eq!(m.run_end(992), u32::MAX);
        // A run shorter than its rounding is all serial.
        let short = MethodMap::new(64, 16, 70, &[10..20]);
        assert_eq!(short.chunked_spans(), &[]);
        // No spans: the prompt is one run.
        assert_eq!(MethodMap::new(64, 16, 130, &[]).chunked_spans(), &[0..128]);
    }

    #[test]
    fn legal_boundaries_are_grid_points_span_ends_and_serial_ones() {
        let m = MethodMap::new(64, 16, 1000, &[300..410]);
        for b in [
            0, 64, 128, 256, 288, 300, 304, 416, 448, 512, 960, 992, 1000,
        ] {
            assert!(m.is_legal(b), "{b}");
        }
        for b in [16, 32, 48, 80, 272, 464, 976] {
            assert!(!m.is_legal(b), "{b}");
            assert_eq!(m.legal_at_or_before(b), b / 64 * 64);
        }
        assert_eq!(m.legal_at_or_before(464), 448);
    }

    #[test]
    fn masks_mark_chunked_positions() {
        let m = MethodMap::new(64, 16, 1000, &[300..410]);
        assert_eq!(m.mask(272, 16), vec![0xff, 0xff]);
        assert_eq!(m.mask(288, 16), vec![0, 0]);
        assert_eq!(m.mask(280, 16), vec![0xff, 0]);
    }

    #[test]
    fn span_reports_are_checked() {
        assert!(spans_are_valid(&[], 5));
        assert!(spans_are_valid(&[0..2, 2..5], 5));
        assert!(!spans_are_valid(&[0..6], 5));
        assert!(!spans_are_valid(&[3..3], 5));
        assert!(!spans_are_valid(&[2..4, 1..3], 5));
    }
}
