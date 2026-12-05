//! A Qwen-family executor's decode rungs and its step table.
//!
//! A step is one launch sequence that reads every per-step value from one table of words
//! (`StepTable`). A uniform decode step is padded to a rung (`Rung`: a row count and
//! a draft width, with a fixed shape and layout) and packed into the rung's fixed table,
//! whose address the rung's captured graph holds; any other step runs over the eager
//! table, laid out for itself. The ladders of row counts are MiMo's
//! (`crate::mimo::draft::draft_ladder`), the switches `crate::mimo::graph`'s.

use std::any::Any;
use std::cell::Cell;

use crate::Result;
use crate::memory::{Alloc, DeviceMemory};

/// Steps run by each path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeStats {
    pub eager: u64,
    pub direct: u64,
    pub replay: u64,
}

/// A decode rung: its rows and draft width, its shape and layout, and its graph once
/// captured.
pub(crate) struct Rung<S, L> {
    pub width: u32,
    pub rows: u32,
    pub shape: S,
    pub layout: L,
    pub graph: Option<Box<dyn Any>>,
}

/// The rung a step of `rows` uniform decode rows at draft width `width` takes: the
/// smallest of that width that holds them, if any.
pub(crate) fn pick_rung<S, L>(rungs: &[Rung<S, L>], width: u32, rows: usize) -> Option<usize> {
    rungs
        .iter()
        .enumerate()
        .filter(|(_, g)| g.width == width && g.rows as usize >= rows)
        .min_by_key(|(_, g)| g.rows)
        .map(|(i, _)| i)
}

/// Words the eager table starts at, and the fixed table before the rungs size it.
const FIRST_WORDS: usize = 64;

/// The table the program reads: the rungs' fixed one, or the eager one, grown as needed.
pub(crate) struct StepTable {
    fixed: Alloc,
    eager: Alloc,
    eager_words: usize,
    base: Cell<u64>,
}

impl StepTable {
    pub fn new<D: DeviceMemory + ?Sized>(dev: &D) -> Result<StepTable> {
        let fixed = Alloc::new(dev, FIRST_WORDS * 4)?;
        let eager = Alloc::new(dev, FIRST_WORDS * 4)?;
        Ok(StepTable {
            base: Cell::new(fixed.addr),
            fixed,
            eager,
            eager_words: FIRST_WORDS,
        })
    }

    /// The address of the table the program reads.
    pub fn base(&self) -> u64 {
        self.base.get()
    }

    /// Sizes the fixed table for `words`, the largest rung's: before any rung is laid
    /// over it, so it holds nothing yet.
    pub fn size_fixed<D: DeviceMemory + ?Sized>(&mut self, dev: &D, words: usize) -> Result<()> {
        self.fixed = Alloc::new(dev, words * 4)?;
        Ok(())
    }

    /// Uploads `words` as the table the program reads: the fixed table, or the eager
    /// table (grown as needed, to a power of two).
    pub fn upload<D: DeviceMemory + ?Sized>(
        &mut self,
        dev: &D,
        words: &[u32],
        fixed: bool,
    ) -> Result<()> {
        let addr = if fixed {
            self.fixed.addr
        } else {
            if self.eager_words < words.len() {
                let n = words.len().next_power_of_two();
                let grown = Alloc::new(dev, n * 4)?;
                // The table it replaces holds an earlier step's words (token ids,
                // positions, sampling rows with their seeds): zeroed before it is freed.
                // SAFETY: the whole of the old table.
                unsafe { dev.zero(self.eager.addr, self.eager_words * 4)? };
                dev.synchronize()?;
                self.eager = grown;
                self.eager_words = n;
            }
            self.eager.addr
        };
        self.base.set(addr);
        let bytes = words.len() * 4;
        // SAFETY: any `u32`'s bytes may be read.
        let b = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes) };
        // SAFETY: the table holds `words`.
        unsafe { dev.upload(addr, b) }
    }

    /// Both tables, whole: what the idle scrub zeroes.
    pub fn ranges(&self) -> [(u64, usize); 2] {
        [
            (self.fixed.addr, self.fixed.bytes),
            (self.eager.addr, self.eager_words * 4),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::HostMemory;

    #[test]
    fn the_smallest_rung_of_the_width_is_taken() {
        let r = |width, rows| Rung {
            width,
            rows,
            shape: (),
            layout: (),
            graph: None,
        };
        let rungs = [r(0, 4), r(0, 1), r(3, 2), r(0, 2), r(3, 8)];
        assert_eq!(pick_rung(&rungs, 0, 1), Some(1));
        assert_eq!(pick_rung(&rungs, 0, 2), Some(3));
        assert_eq!(pick_rung(&rungs, 0, 3), Some(0));
        assert_eq!(pick_rung(&rungs, 0, 5), None);
        assert_eq!(pick_rung(&rungs, 3, 3), Some(4));
        assert_eq!(pick_rung(&rungs, 2, 1), None);
    }

    #[test]
    fn a_grown_eager_table_is_zeroed_before_it_is_freed() {
        let dev = HostMemory::new();
        let counters = dev.counters();
        let mut t = StepTable::new(&dev).unwrap();
        t.upload(&dev, &[7; 10], false).unwrap();
        let first = t.base();
        t.upload(&dev, &[9; 100], false).unwrap();
        assert_ne!(t.base(), first);
        assert_eq!(t.ranges()[1].1, 128 * 4);
        assert_eq!(counters.dirty_frees(), 0);
        t.upload(&dev, &[5; 3], true).unwrap();
        assert_eq!(t.base(), t.ranges()[0].0);
        for (a, n) in t.ranges() {
            unsafe { dev.zero(a, n).unwrap() };
        }
        drop(t);
        assert_eq!(counters.dirty_frees(), 0);
    }
}
