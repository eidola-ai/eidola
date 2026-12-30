//! Decode rungs, and a Qwen-family executor's step table.
//!
//! A Qwen-family step is one launch sequence that reads every per-step value from one
//! table of words (`StepTable`). A uniform decode step is padded to a rung (`Rung`: a row count and
//! a draft width, with a fixed shape and layout) and packed into the rung's fixed table,
//! whose address the rung's captured graph holds; any other step runs over the eager
//! table, laid out for itself.
//!
//! The ladders of row counts ([`draft_ladder`]), the switches ([`CudaGraphs`],
//! [`DecodePath`]) and the padding token are every executor's, MiMo's included.

use std::any::Any;
use std::cell::Cell;

use eidola_engine::spec::Bucket;

use crate::memory::{Alloc, DeviceMemory};
use crate::{CudaError, Result};

/// Whether decode steps replay captured graphs: the executor's kill switch
/// (its config's `graphs`, the inference node's `CUDA_GRAPHS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaGraphs {
    /// Every step runs eagerly; nothing is captured.
    Off,
    /// Decode graphs are captured at construction, one per rung, and every
    /// pure-decode step that fits a rung replays one.
    On,
}

impl CudaGraphs {
    /// The configuration spelling: exactly `on` or `off`; anything else is
    /// refused.
    pub fn parse(s: &str) -> std::result::Result<CudaGraphs, String> {
        match s {
            "on" => Ok(CudaGraphs::On),
            "off" => Ok(CudaGraphs::Off),
            _ => Err("expected `on` or `off`".into()),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CudaGraphs::On => "on",
            CudaGraphs::Off => "off",
        }
    }
}

/// How the executor runs a decode step that fits a rung. Serving uses
/// `Replay` with graphs on and `Eager` with them off; the other choices are
/// for tests and measurement on one executor (its `set_decode_path`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePath {
    /// The eager path, unpadded (every step, as with graphs off).
    Eager,
    /// The padded launch sequence, launched directly rather than replayed.
    Direct,
    /// The captured graph.
    Replay,
}

/// The token a padding row embeds.
pub const PAD_TOKEN: u32 = 0;

/// The smallest rung holding `rows` rows (ladder ascending), if any.
pub fn rung_for(ladder: &[u32], rows: usize) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    ladder.iter().position(|&r| r as usize >= rows)
}

/// The rungs of decode steps of draft width `width` (0: no drafts): powers of two below
/// the largest bucket's row capacity (`min(max_seqs, max_tokens / (1 + width))`, each row
/// one host token and its drafts), each configured bucket's row capacity, and that largest
/// capacity itself; ascending, without repeats.
///
/// Powers of two bound the padding at under half the rung, and padding is
/// cheap where small rungs sit: a decode step is bound by reading weights,
/// a GEMM's M tile is 128 rows, and padding rows are identical, so together
/// they route to the same `top_k` experts.
pub fn draft_ladder(buckets: &[Bucket], width: u32) -> Vec<u32> {
    let rows = |b: &Bucket| b.max_seqs.min(b.max_tokens / (width + 1));
    let cap = buckets.last().map_or(0, rows);
    let mut rungs: Vec<u32> = (0..32)
        .map(|i| 1u32 << i)
        .take_while(|&r| r < cap)
        .collect();
    rungs.extend(buckets.iter().map(rows).filter(|&r| r > 0));
    rungs.sort_unstable();
    rungs.dedup();
    rungs
}

/// The drafted ladders an executor of `depths` draft depths captures: the
/// widths the serving core gives a whole step, `depths` and 0 (every row
/// without drafts, as a step that ran short of KV is). A narrower uniform
/// width arises only when every row is trimmed alike near the model length,
/// and runs eagerly.
pub fn draft_ladders(buckets: &[Bucket], depths: u32) -> Vec<(u32, Vec<u32>)> {
    let mut widths = vec![0, depths];
    widths.dedup();
    widths
        .into_iter()
        .map(|w| (w, draft_ladder(buckets, w)))
        .collect()
}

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

    #[test]
    fn the_kill_switch_parses_exactly_on_and_off() {
        assert_eq!(CudaGraphs::parse("on"), Ok(CudaGraphs::On));
        assert_eq!(CudaGraphs::parse("off"), Ok(CudaGraphs::Off));
        for bad in ["", "ON", "Off", "true", "1", "on ", " off", "yes", "auto"] {
            assert!(CudaGraphs::parse(bad).is_err(), "{bad:?}");
        }
        for g in [CudaGraphs::On, CudaGraphs::Off] {
            assert_eq!(CudaGraphs::parse(g.as_str()), Ok(g));
        }
    }

    fn bucket(max_seqs: u32, max_tokens: u32) -> Bucket {
        Bucket {
            max_seqs,
            max_tokens,
        }
    }

    #[test]
    fn the_ladder_is_powers_of_two_and_the_buckets() {
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 0),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        assert_eq!(
            draft_ladder(&[bucket(48, 8192)], 0),
            vec![1, 2, 4, 8, 16, 32, 48]
        );
        // Rows are bounded by tokens too: one host token per decode row.
        assert_eq!(draft_ladder(&[bucket(64, 12)], 0), vec![1, 2, 4, 8, 12]);
        assert_eq!(
            draft_ladder(&[bucket(1, 16), bucket(6, 256), bucket(8, 256)], 0),
            vec![1, 2, 4, 6, 8]
        );
        assert_eq!(draft_ladder(&[bucket(1, 1)], 0), vec![1]);
        assert_eq!(draft_ladder(&[], 0), Vec::<u32>::new());
    }

    /// Every row count up to the capacity has a rung: the smallest that
    /// fits, padded by under half past the first rungs.
    #[test]
    fn every_row_count_gets_the_smallest_rung() {
        for cap in 1..=600u32 {
            let ladder = draft_ladder(&[bucket(cap, 4096)], 0);
            assert!(ladder.windows(2).all(|w| w[0] < w[1]), "{ladder:?}");
            assert_eq!(*ladder.last().unwrap(), cap);
            for rows in 1..=cap as usize {
                let rung = ladder[rung_for(&ladder, rows).unwrap()] as usize;
                assert!(rung >= rows, "cap {cap}: {rows} rows in rung {rung}");
                // The smallest rung that fits.
                assert!(
                    ladder
                        .iter()
                        .all(|&r| r as usize >= rung || (r as usize) < rows)
                );
                // Padding stays under half the rung past the first rungs.
                if rung.is_power_of_two() && rung > 1 {
                    assert!(rows > rung / 2, "cap {cap}: {rows} rows in rung {rung}");
                }
            }
            assert_eq!(rung_for(&ladder, cap as usize + 1), None);
            assert_eq!(rung_for(&ladder, 0), None);
        }
    }

    /// Rows of a drafted rung cost `1 + D` tokens each; the rungs are the
    /// decode ladder's over that row capacity, and the smallest rung holding
    /// a step pads it by under half.
    #[test]
    fn the_drafted_ladder_covers_every_row_count() {
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 3),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        assert_eq!(
            draft_ladder(&[bucket(64, 8192)], 2),
            vec![1, 2, 4, 8, 16, 32, 64]
        );
        // Tokens bound the rows: 100 tokens hold 25 rows of 1 + 3.
        assert_eq!(
            draft_ladder(&[bucket(64, 100)], 3),
            vec![1, 2, 4, 8, 16, 25]
        );
        assert_eq!(draft_ladder(&[bucket(64, 3)], 3), Vec::<u32>::new());
        for depths in 1..=3u32 {
            for cap in 1..=300u32 {
                let ladder = draft_ladder(&[bucket(cap, 8192)], depths);
                assert!(ladder.windows(2).all(|w| w[0] < w[1]));
                let rows_cap = cap.min(8192 / (depths + 1));
                assert_eq!(*ladder.last().unwrap(), rows_cap);
                for rows in 1..=rows_cap {
                    let rung = *ladder.iter().find(|&&r| r >= rows).unwrap();
                    if rung.is_power_of_two() && rung > 1 {
                        assert!(
                            rows > rung / 2,
                            "D {depths} cap {cap}: {rows} rows in rung {rung}"
                        );
                    }
                }
            }
        }
        // The widths the serving core gives a whole step.
        let widths = |depths| -> Vec<u32> {
            draft_ladders(&[bucket(64, 8192)], depths)
                .into_iter()
                .map(|(w, _)| w)
                .collect()
        };
        assert_eq!(widths(3), vec![0, 3]);
        assert_eq!(widths(1), vec![0, 1]);
    }
}
