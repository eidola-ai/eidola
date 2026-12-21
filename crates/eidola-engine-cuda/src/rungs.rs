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

use crate::memory::{Alloc, DeviceMemory};
use crate::{CudaError, Result};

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
        let bytes = words
            .checked_mul(4)
            .ok_or_else(|| CudaError::new("fixed step table size overflows"))?;
        let old = self.fixed.addr;
        self.fixed = Alloc::new(dev, bytes)?;
        if self.base.get() == old {
            self.base.set(self.fixed.addr);
        }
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
        let bytes = words
            .len()
            .checked_mul(4)
            .ok_or_else(|| CudaError::new("step table upload size overflows"))?;
        let addr = if fixed {
            if bytes > self.fixed.bytes {
                return Err(CudaError::new(format!(
                    "step table: fixed upload of {} words ({bytes} bytes) exceeds capacity {} words ({} bytes)",
                    words.len(),
                    self.fixed.bytes / 4,
                    self.fixed.bytes,
                )));
            }
            self.fixed.addr
        } else {
            if self.eager_words < words.len() {
                let n = words
                    .len()
                    .checked_next_power_of_two()
                    .ok_or_else(|| CudaError::new("eager step table size overflows"))?;
                let alloc_bytes = n
                    .checked_mul(4)
                    .ok_or_else(|| CudaError::new("eager step table size overflows"))?;
                let grown = Alloc::new(dev, alloc_bytes)?;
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
        // SAFETY: any `u32`'s bytes may be read.
        let b = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes) };
        // SAFETY: the table holds at least `bytes` bytes (checked above for `fixed`,
        // grown above for eager).
        unsafe { dev.upload(addr, b)? };
        self.base.set(addr);
        Ok(())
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

    #[test]
    fn fixed_upload_rejects_oversized_words_before_device_upload() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingDev {
            inner: HostMemory,
            uploads: AtomicUsize,
        }

        impl DeviceMemory for CountingDev {
            fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)> {
                self.inner.alloc(bytes)
            }
            unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()> {
                unsafe { self.inner.zero(addr, bytes) }
            }
            unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()> {
                self.uploads.fetch_add(1, Ordering::Relaxed);
                unsafe { self.inner.upload(addr, src) }
            }
            unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> Result<()> {
                unsafe { self.inner.download(addr, dst) }
            }
            unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
                unsafe { self.inner.copy(dst, src, bytes) }
            }
            unsafe fn cipher(
                &self,
                addr: u64,
                words: u32,
                counter: u32,
                key: &eidola_engine::secret::KvKey,
                nonce: &eidola_engine::kv_cipher::KvNonce,
            ) -> Result<()> {
                unsafe { self.inner.cipher(addr, words, counter, key, nonce) }
            }
            fn alloc_host(&self, bytes: usize) -> Result<(*mut u8, Box<dyn Any>)> {
                self.inner.alloc_host(bytes)
            }
            unsafe fn copy_to_host(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
                unsafe { self.inner.copy_to_host(dst, src, bytes) }
            }
            unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
                unsafe { self.inner.copy_from_host(dst, src, bytes) }
            }
            fn synchronize(&self) -> Result<()> {
                self.inner.synchronize()
            }
            fn capture(&self, run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn Any>> {
                self.inner.capture(run)
            }
            fn replay(&self, graph: &dyn Any) -> Result<()> {
                self.inner.replay(graph)
            }
            fn free_memory(&self) -> Result<i64> {
                self.inner.free_memory()
            }
        }

        let dev = CountingDev {
            inner: HostMemory::new(),
            uploads: AtomicUsize::new(0),
        };
        let counters = dev.inner.counters();
        let mut t = StepTable::new(&dev).unwrap();
        // Default fixed capacity is FIRST_WORDS (64): 65 words must be rejected before upload.
        assert!(t.upload(&dev, &[1; FIRST_WORDS + 1], true).is_err());
        assert_eq!(dev.uploads.load(Ordering::Relaxed), 0);

        // Resize fixed table to 8 words; base updates when pointing at the old fixed buffer.
        t.size_fixed(&dev, 8).unwrap();
        assert_eq!(t.base(), t.ranges()[0].0);
        assert_eq!(t.ranges()[0].1, 8 * 4);
        assert!(t.size_fixed(&dev, usize::MAX).is_err());

        // Exact capacity upload succeeds and writes all 8 words.
        t.upload(&dev, &[42; 8], true).unwrap();
        assert_eq!(dev.uploads.load(Ordering::Relaxed), 1);

        // Point base to the eager table, then attempt an oversized fixed upload.
        t.upload(&dev, &[7; 3], false).unwrap();
        let eager_base = t.base();
        assert_eq!(eager_base, t.ranges()[1].0);
        assert_eq!(dev.uploads.load(Ordering::Relaxed), 2);

        let err = t.upload(&dev, &[99; 9], true).unwrap_err();
        assert!(err.to_string().contains("exceeds capacity"), "{err}");
        // Device upload was not called, base stayed on eager, and fixed data stayed intact.
        assert_eq!(dev.uploads.load(Ordering::Relaxed), 2);
        assert_eq!(t.base(), eager_base);
        let mut raw = [0u8; 8 * 4];
        unsafe { dev.download(t.ranges()[0].0, &mut raw).unwrap() };
        let words: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(words, vec![42; 8]);

        // Empty fixed upload succeeds.
        t.upload(&dev, &[], true).unwrap();
        assert_eq!(t.base(), t.ranges()[0].0);

        for (a, n) in t.ranges() {
            unsafe { dev.zero(a, n).unwrap() };
        }
        drop(t);
        assert_eq!(counters.dirty_frees(), 0);
    }
}
