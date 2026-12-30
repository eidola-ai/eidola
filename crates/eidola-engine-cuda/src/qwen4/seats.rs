//! Each seat's page and KV tables, resident on the device: a slot's (and the pad slot's)
//! tables in each KV group at the whole context's width, kept equal to its block table.
//! A pass's rows name their slots' rows of them ([`super::program::AttnAt::row_table`]),
//! so no pass builds or uploads a table, and a step uploads only the entries its table
//! updates and slot resets changed: the words a step moves grow with its new blocks, not
//! with its sequences' context.
//!
//! A row of a seat's page table holds the whole context's groups and one more word (the
//! drafter's scores read its page table from the second word), to a whole block's pages;
//! entry `j` is page `j`'s id, −1 where no block is mapped and from the whole context's
//! groups on. A row of its KV table holds a word a block of the longest sequence and one
//! more: block `j`, −1 where none is mapped. Every entry a pass reads is the one its
//! own table of the pass's width held.

use std::collections::BTreeSet;

use super::program::{Item, Words};
use super::*;

/// The resident tables: per KV group, `[seats, stride]` page tables, then per KV group
/// `[seats, kv_stride]` KV tables, `i32`.
pub(super) struct SeatTables {
    pub alloc: Alloc,
    /// Words of a seat's page table and of its KV table.
    pub stride: u32,
    pub kv_stride: u32,
    seats: usize,
    groups: usize,
    /// Blocks whose entries changed since the tables last took them: (slot, KV group,
    /// logical block).
    dirty: BTreeSet<(Slot, usize, u32)>,
}

/// Words of a seat's page table and KV table in a configuration of `d`'s widths.
pub(super) fn seat_strides(d: &Dims, block_size: u32) -> (u32, u32) {
    let per = block_size / d.group;
    (
        (d.table_width() + 1).next_multiple_of(per),
        (d.table_width() * d.group + 1).div_ceil(block_size),
    )
}

/// Bytes of the resident tables of `cfg`: every slot and the pad slot, in each KV group.
pub(super) fn seat_table_bytes(d: &Dims, cfg: &Qwen4CudaExecutorConfig) -> usize {
    let (stride, kv) = seat_strides(d, cfg.block_size);
    let seats = cfg.num_state_slots as usize + 1;
    let groups = 1 + usize::from(cfg.draft_tokens > 0);
    groups * seats * (stride + kv) as usize * 4
}

/// Bytes of −1 a resident table upload takes at once.
const FILL_BYTES: usize = 1 << 22;

impl SeatTables {
    pub fn new<D: Qwen4Device>(dev: &D, d: &Dims, cfg: &Qwen4CudaExecutorConfig) -> Result<Self> {
        let (stride, kv_stride) = seat_strides(d, cfg.block_size);
        Ok(SeatTables {
            alloc: Alloc::new(dev, seat_table_bytes(d, cfg))?,
            stride,
            kv_stride,
            seats: cfg.num_state_slots as usize + 1,
            groups: 1 + usize::from(cfg.draft_tokens > 0),
            dirty: BTreeSet::new(),
        })
    }

    /// The page tables of KV group `group`, a seat's row `stride` words.
    pub fn pages(&self, group: usize) -> u64 {
        self.alloc.addr + 4 * (group * self.seats * self.stride as usize) as u64
    }

    /// The KV tables of KV group `group`, a seat's row `kv_stride` words.
    pub fn kv(&self, group: usize) -> u64 {
        let pages = self.groups * self.seats * self.stride as usize;
        self.alloc.addr + 4 * (pages + group * self.seats * self.kv_stride as usize) as u64
    }

    /// `slot`'s logical block `index` of `group` changed.
    pub fn mark(&mut self, slot: Slot, group: usize, index: u32) {
        self.dirty.insert((slot, group, index));
    }
}

/// `n` words of −1 to `addr` on `dev`, in stream order.
fn fill_unmapped<D: Qwen4Device>(dev: &D, addr: u64, words: usize) -> Result<()> {
    let ones = vec![0xffu8; FILL_BYTES.min(words * 4)];
    let mut at = 0;
    while at < words * 4 {
        let n = ones.len().min(words * 4 - at);
        // SAFETY: a range of the resident tables.
        unsafe { dev.upload(addr + at as u64, &ones[..n])? };
        at += n;
    }
    Ok(())
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    /// `slot`'s logical block `index` of `group`: the pad slot's maps each of its first
    /// blocks to a pad block.
    fn seat_block(&self, slot: Slot, group: usize, index: u32) -> u32 {
        if slot == self.pad_slot() {
            if index < pad_blocks(self.cfg.block_size, self.cfg.draft_tokens) {
                self.pad_block(index)
            } else {
                NULL_BLOCK
            }
        } else {
            self.slots.tables[slot as usize][group]
                .get(index as usize)
                .copied()
                .unwrap_or(NULL_BLOCK)
        }
    }

    /// The page-table words of `slot`'s block `index` in `group`: its pages' ids (−1
    /// unmapped, and from the whole context's groups on), those within a seat's row.
    fn seat_pages(&self, slot: Slot, group: usize, index: u32) -> Vec<i32> {
        let per = self.cfg.block_size / self.dims.group;
        let b = self.seat_block(slot, group, index);
        (index * per..(index + 1) * per)
            .filter(|&j| j < self.seat_tables.stride)
            .map(|j| {
                if b == NULL_BLOCK || j >= self.dims.table_width() {
                    -1
                } else {
                    i32::try_from(b * per + j % per).expect("a page id")
                }
            })
            .collect()
    }

    fn seat_kv(&self, slot: Slot, group: usize, index: u32) -> i32 {
        match self.seat_block(slot, group, index) {
            NULL_BLOCK => -1,
            b => i32::try_from(b).expect("a block id"),
        }
    }

    /// Every seat's tables unmapped, then the pad slot's mapped: a new executor's.
    pub(super) fn init_seat_tables(&mut self) -> Result<()> {
        let t = &self.seat_tables;
        fill_unmapped(&self.dev, t.alloc.addr, t.alloc.bytes / 4)?;
        // The pad seat's rows rewrite the fill's: only once it has drained.
        self.dev.synchronize()?;
        let pad = self.pad_slot();
        let (stride, kv_stride) = (t.stride as usize, t.kv_stride as usize);
        let blocks = pad_blocks(self.cfg.block_size, self.cfg.draft_tokens);
        for group in 0..t.groups {
            let pages: Vec<i32> = (0..blocks)
                .flat_map(|i| self.seat_pages(pad, group, i))
                .collect();
            let kv: Vec<i32> = (0..blocks.min(n32(kv_stride)))
                .map(|i| self.seat_kv(pad, group, i))
                .collect();
            let row = |base: u64, w: usize| base + 4 * (pad as usize * w) as u64;
            // SAFETY: the pad seat's rows, within the resident tables.
            unsafe {
                self.dev
                    .upload(row(t.pages(group), stride), bytes_of(&pages))?;
                self.dev
                    .upload(row(t.kv(group), kv_stride), bytes_of(&kv))?;
            }
        }
        self.seat_tables.dirty.clear();
        Ok(())
    }

    /// `slot`'s rows unmapped, before its block tables are cleared: as far as any of its
    /// blocks was mapped.
    pub(super) fn reset_seat(&mut self, slot: Slot) -> Result<()> {
        let per = (self.cfg.block_size / self.dims.group) as usize;
        let t = &self.seat_tables;
        for group in 0..t.groups {
            let mapped = self.slots.tables[slot as usize][group]
                .iter()
                .rposition(|&b| b != NULL_BLOCK)
                .map_or(0, |i| i + 1);
            if mapped == 0 {
                continue;
            }
            let (stride, kv_stride) = (t.stride as usize, t.kv_stride as usize);
            let s = slot as usize;
            fill_unmapped(
                &self.dev,
                t.pages(group) + 4 * (s * stride) as u64,
                (mapped * per).min(stride),
            )?;
            fill_unmapped(
                &self.dev,
                t.kv(group) + 4 * (s * kv_stride) as u64,
                mapped.min(kv_stride),
            )?;
        }
        Ok(())
    }

    /// The entries of every block marked since the last call into the resident tables:
    /// one upload and one row-copy launch a batch, in stream order before the passes that
    /// read them.
    pub(super) fn flush_seat_tables(&mut self) -> Result<()> {
        if self.seat_tables.dirty.is_empty() {
            return Ok(());
        }
        let was = self.enter(crate::qwen4::host_times::Stage::Upload);
        let dirty: Vec<_> = std::mem::take(&mut self.seat_tables.dirty)
            .into_iter()
            .collect();
        let per = (self.cfg.block_size / self.dims.group) as usize;
        // A block's words: its pages and KV entry, and their two copies' four words each.
        let batch = (self.table_words_bound / (per + 1 + 16)).max(1);
        for part in dirty.chunks(batch) {
            self.flush_part(part, per)?;
        }
        self.enter(was);
        Ok(())
    }

    fn flush_part(&mut self, part: &[(Slot, usize, u32)], per: usize) -> Result<()> {
        let t = &self.seat_tables;
        let (stride, kv_stride) = (t.stride as usize, t.kv_stride as usize);
        let (mut pages, mut kv) = (Vec::new(), Vec::new());
        let (mut page_items, mut kv_items) = (Vec::new(), Vec::new());
        for &(slot, group, index) in part {
            let dst = 1 + n32(group);
            let words = self.seat_pages(slot, group, index);
            if words.len() == per {
                let row = n32(slot as usize * stride / per) + index;
                page_items.push(Item::new(0, n32(pages.len() / per), dst, row));
                pages.extend(words);
            }
            if (index as usize) < kv_stride {
                let row = n32(slot as usize * kv_stride) + index;
                kv_items.push(Item::new(0, n32(kv.len()), dst, row));
                kv.push(self.seat_kv(slot, group, index));
            }
        }
        let mut w = Words::default();
        let (pv, kvv) = (w.pod(&pages), w.pod(&kv));
        let (pi, ki) = (w.items(&page_items), w.items(&kv_items));
        let tb = self.upload_words(&w.w)?;
        let t = &self.seat_tables;
        let seats = t.seats as u64;
        let mut page_bufs = vec![(tb + 4 * pv.at as u64, (pages.len() / per) as u64)];
        let mut kv_bufs = vec![(tb + 4 * kvv.at as u64, kv.len() as u64)];
        for group in 0..t.groups {
            page_bufs.push((t.pages(group), seats * (stride / per) as u64));
            kv_bufs.push((t.kv(group), seats * kv_stride as u64));
        }
        self.copy_groups(tb, &[(&pi, per, &page_bufs), (&ki, 1, &kv_bufs)])
    }
}

impl<D: Qwen4Device> Qwen4CudaExecutor<D> {
    /// Whether every seat's resident rows are the tables a pass of the whole context's
    /// width built from the block tables: its page table ([`Self::page_table`], −1 from
    /// the whole context's groups on) and its KV table ([`Self::kv_table`]). A pass of a
    /// narrower width read the same words of each. A test aid: it reads every row back.
    pub fn seat_tables_are_the_block_tables(&self) -> bool {
        let t = &self.seat_tables;
        let (stride, kv_stride) = (t.stride as usize, t.kv_stride as usize);
        (0..=self.pad_slot()).all(|slot| {
            (0..t.groups).all(|group| {
                let s = slot as usize;
                let read = |base: u64, n: usize| {
                    self.read_u32s(base + 4 * (s * n) as u64, n)
                        .expect("download")
                        .into_iter()
                        .map(u32::cast_signed)
                        .collect::<Vec<i32>>()
                };
                let mut pages = self.page_table(slot, group, self.dims.table_width());
                pages.resize(stride, -1);
                read(t.pages(group), stride) == pages
                    && read(t.kv(group), kv_stride) == self.kv_table(slot, group, t.kv_stride)
            })
        })
    }
}

fn bytes_of(v: &[i32]) -> &[u8] {
    // SAFETY: plain data, read as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}
