//! What a Qwen-family executor keeps for each slot of the seam, and for the pad slot past
//! them that its padding rows run in: the pools its block tables name, the live state
//! images, the tails, the kept hidden rows, and the host's record of each.
//!
//! Both executors refuse a bad row and clear a finished slot here. A slot's memory is
//! enumerated in one place ([`SlotMemory::slot_ranges`], [`SlotMemory::ranges`]), so what
//! is allocated here is also what a reset and a scrub zero.

use eidola_engine::executor::Slot;
use eidola_engine::spec::{NULL_BLOCK, NULL_STATE};

use crate::live_state::{SlotRec, Src, StateStrategy, source};
use crate::memory::{Alloc, DeviceMemory};
use crate::pools::Pools;
use crate::{Result, narrow};

/// The rows one kind of tail keeps: per layer, a ring of `row`-byte rows a slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TailShape {
    pub layers: usize,
    pub row: usize,
}

/// The sizes of a [`SlotMemory`].
pub(crate) struct SlotShape<'a> {
    /// Slots the seam names.
    pub slots: u32,
    /// KV groups, and the logical blocks of a slot's table in each.
    pub groups: usize,
    pub table_width: usize,
    pub block_size: u32,
    pub state_buffers: u32,
    pub draft_tokens: u32,
    pub tails: &'a [TailShape],
    /// Bytes of a kept hidden row.
    pub hidden_row: usize,
    pub strategy: StateStrategy,
}

/// One kind of tail, `[layer][slot][ring]` rows.
pub(crate) struct Tail {
    pub data: Alloc,
    shape: TailShape,
}

/// A slot's memory, on the device and in the host's tables.
pub(crate) struct SlotMemory {
    /// The KV groups, the state buffers and their host tier.
    pub pools: Pools,
    /// Live images, one per slot.
    pub live: Alloc,
    pub tails: Vec<Tail>,
    /// Kept hidden rows, `[slot][draft_tokens + 1]`.
    pub hiddens: Alloc,
    /// `[slot][group][logical block]`.
    pub tables: Vec<Vec<Vec<u32>>>,
    pub recs: Vec<SlotRec>,
    block_size: u32,
    state_buffers: u32,
    draft_tokens: u32,
    hidden_row: usize,
    strategy: StateStrategy,
}

impl SlotMemory {
    /// Zeroed memory for every slot and the pad slot, over `pools`.
    pub fn new<D: DeviceMemory + ?Sized>(dev: &D, pools: Pools, s: &SlotShape) -> Result<Self> {
        let slots = s.slots as usize;
        let live = Alloc::new(dev, (slots + 1) * pools.image_stride)?;
        // A ring of at least one row a slot: with one-position blocks and no drafts a
        // slot keeps no tail, and nothing is addressed in it.
        let ring = (tail_cap(s.block_size, s.draft_tokens).max(1)) as usize;
        let tails = s
            .tails
            .iter()
            .map(|&shape| {
                let bytes = shape.layers.max(1) * (slots + 1) * ring * shape.row;
                Ok(Tail {
                    data: Alloc::new(dev, bytes)?,
                    shape,
                })
            })
            .collect::<Result<_>>()?;
        let kept = s.draft_tokens as usize + 1;
        Ok(SlotMemory {
            pools,
            live,
            tails,
            hiddens: Alloc::new(dev, (slots + 1) * kept * s.hidden_row)?,
            tables: vec![vec![vec![NULL_BLOCK; s.table_width]; s.groups]; slots],
            recs: vec![SlotRec::default(); slots],
            block_size: s.block_size,
            state_buffers: s.state_buffers,
            draft_tokens: s.draft_tokens,
            hidden_row: s.hidden_row,
            strategy: s.strategy,
        })
    }

    /// Slots with memory: every slot the seam names, then the pad slot.
    pub fn count(&self) -> usize {
        self.recs.len() + 1
    }

    // ---- addresses ----

    pub fn live_addr(&self, slot: Slot) -> u64 {
        self.live.addr + u64::from(slot) * self.pools.image_stride as u64
    }

    /// Where a source's image is (0 for the zero state).
    pub fn src_addr(&self, s: Src) -> u64 {
        match s {
            Src::Zero => 0,
            Src::Live(slot) => self.live_addr(slot),
            Src::Buffer(b) => self.pools.state_addr(b),
        }
    }

    /// Rows of a slot's tail ring: its capacity, at least one.
    fn ring(&self) -> u32 {
        tail_cap(self.block_size, self.draft_tokens).max(1)
    }

    /// Rows of one tail layer: every slot's ring.
    pub fn tail_layer_rows(&self) -> usize {
        self.count() * self.ring() as usize
    }

    /// The row of a tail layer that holds `slot`'s position `pos`.
    pub fn tail_index(&self, slot: Slot, pos: u32) -> u32 {
        slot * self.ring() + pos % self.ring()
    }

    // ---- everything a slot's rows leave data in ----

    /// `slot`'s live image, its tail rows of every kind and layer, and its kept rows.
    pub fn slot_ranges(&self, slot: Slot) -> Vec<(u64, usize)> {
        let mut r = vec![(self.live_addr(slot), self.pools.image_stride)];
        let ring = self.ring() as usize;
        for t in &self.tails {
            for l in 0..t.shape.layers {
                let at = (l * self.tail_layer_rows() + slot as usize * ring) * t.shape.row;
                r.push((t.data.addr + at as u64, ring * t.shape.row));
            }
        }
        let kept = (self.draft_tokens as usize + 1) * self.hidden_row;
        r.push((self.hiddens.addr + (slot as usize * kept) as u64, kept));
        r
    }

    /// Every device allocation, whole.
    pub fn ranges(&self) -> Vec<(u64, usize)> {
        let mut r = self.pools.device_ranges();
        let tails = self.tails.iter().map(|t| &t.data);
        r.extend(
            [&self.live, &self.hiddens]
                .into_iter()
                .chain(tails)
                .map(|a| (a.addr, a.bytes)),
        );
        r
    }

    /// `Maintenance::ResetSlot`: every table entry the null block, the record a new
    /// slot's, and the slot's memory zeroed.
    pub fn reset<D: DeviceMemory + ?Sized>(&mut self, dev: &D, slot: Slot) -> Result<()> {
        for g in &mut self.tables[slot as usize] {
            g.fill(NULL_BLOCK);
        }
        self.recs[slot as usize] = SlotRec::default();
        for (addr, bytes) in self.slot_ranges(slot) {
            // SAFETY: the slot's own ranges of live allocations.
            unsafe { dev.zero(addr, bytes)? };
        }
        Ok(())
    }

    /// Whether the host's record of `slot` is a new slot's.
    pub fn is_unused(&self, slot: Slot) -> bool {
        let s = slot as usize;
        self.tables[s].iter().flatten().all(|&b| b == NULL_BLOCK) && self.recs[s].base.is_none()
    }

    /// Forgets what the slots and the device pools held, once their memory is zeroed.
    pub fn forget(&mut self) {
        for g in self.tables.iter_mut().flatten() {
            g.fill(NULL_BLOCK);
        }
        self.recs.fill(SlotRec::default());
        self.pools.forget_device();
    }

    // ---- blocks ----

    /// The block of `slot` holding `pos`, which must be mapped.
    pub fn block_of(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        let b = self.tables[slot as usize][group][(pos / self.block_size) as usize];
        assert_ne!(
            b, NULL_BLOCK,
            "slot {slot} group {group} position {pos}: unmapped block"
        );
        b
    }

    /// A block this slot may write: mapped by no other slot, and plaintext.
    pub fn writable_block(&self, slot: Slot, group: usize, pos: u32) -> u32 {
        let b = self.block_of(slot, group, pos);
        let idx = (pos / self.block_size) as usize;
        let shared = self
            .tables
            .iter()
            .enumerate()
            .any(|(s, t)| s != slot as usize && t[group][idx] == b);
        assert!(
            !shared,
            "slot {slot} group {group} position {pos}: write to a shared block"
        );
        let g = narrow(group, "a KV group").expect("a KV group");
        assert!(
            !self.pools.is_encrypted(g, b),
            "slot {slot}: write to an encrypted block"
        );
        b
    }

    // ---- recurrent state ----

    /// The kept row holding `slot`'s hidden state at `pos`, when its last row kept it.
    pub fn kept_row(&self, slot: Slot, pos: u32) -> Option<u32> {
        let i = self.recs[slot as usize]
            .hiddens
            .iter()
            .position(|&q| q == pos)?;
        let i = u32::try_from(i).expect("at most the drafts and one");
        Some(slot * (self.draft_tokens + 1) + i)
    }

    /// Checks a row of `slot` over positions `c .. end` against the slot's state: its base
    /// `(buffer, len)` is the slot's (a fresh slot takes it and starts there), and each of
    /// its state writes `(len, buffer)`, in order, is past the base, inside the row, on a
    /// block boundary and into a buffer that is free or, last, the base's own. Returns
    /// where the row's recurrence starts from, and the source's position.
    pub fn start_row(
        &mut self,
        slot: Slot,
        (c, end): (u32, u32),
        base: (u32, u32),
        writes: &[(u32, u32)],
    ) -> (Src, u32) {
        let base_len = base.1;
        let rec = &mut self.recs[slot as usize];
        match rec.base {
            Some(b) => assert_eq!(b, base, "slot {slot}: the row's base is not the slot's"),
            None => {
                assert_eq!(c, base_len, "slot {slot}: a fresh slot starts at its base");
                rec.base = Some(base);
                rec.tail_len = 0;
                rec.live_pos = None;
            }
        }
        assert!(
            base_len.is_multiple_of(self.block_size) && base_len <= c,
            "slot {slot}: base off a boundary"
        );
        for (i, &(len, buffer)) in writes.iter().enumerate() {
            assert!(
                len > base_len && len <= end && len.is_multiple_of(self.block_size),
                "slot {slot}: a state write at {len} outside ({base_len}, {end}]"
            );
            assert!(i == 0 || writes[i - 1].0 < len, "state writes out of order");
            assert!(
                buffer != NULL_STATE && buffer < self.state_buffers,
                "a state write into buffer {buffer}"
            );
            if buffer == base.0 {
                assert_eq!(
                    i + 1,
                    writes.len(),
                    "slot {slot}: its base overwritten early"
                );
            } else {
                assert!(
                    self.pools.state_is_free(buffer),
                    "state buffer {buffer}: written while it holds a state"
                );
            }
        }
        self.source(slot, c, writes.first().map_or(u32::MAX, |w| w.0))
    }

    /// Checks a save of `slot`'s state at `len` into `buffer` (`Maintenance::SaveState`),
    /// and returns where its fold starts from, and the source's position.
    pub fn start_save(&self, slot: Slot, len: u32, buffer: u32) -> (Src, u32) {
        let (base, _) = self.recs[slot as usize]
            .base
            .expect("a state saved from a slot that holds none");
        assert!(
            len.is_multiple_of(self.block_size),
            "a state saved off a boundary"
        );
        assert!(
            buffer == base || self.pools.state_is_free(buffer),
            "state buffer {buffer}: saved into while it holds a state"
        );
        self.source(slot, len, len + 1)
    }

    /// The source a slot's recurrences start from for positions up to `upto`.
    fn source(&self, slot: Slot, upto: u32, writes_after: u32) -> (Src, u32) {
        source(
            self.strategy,
            &self.pools,
            slot,
            &self.recs[slot as usize],
            upto,
            writes_after,
        )
    }

    /// Records a row of `slot` that ran to `end` with `drafts` drafts past it: its base
    /// after its state writes, its tail, its live image, and the positions it kept hidden
    /// rows of (none without a drafter).
    pub fn finish_row(&mut self, slot: Slot, base: (u32, u32), end: u32, drafts: u32) {
        let cap = tail_cap(self.block_size, self.draft_tokens);
        let rec = &mut self.recs[slot as usize];
        rec.base = Some(base);
        rec.tail_len = end + drafts - base.1;
        assert!(rec.tail_len <= cap, "slot {slot}: a tail past its capacity");
        rec.live_pos = (self.strategy == StateStrategy::Live).then_some(end);
        if self.draft_tokens > 0 {
            rec.hiddens = (end - 1..=end - 1 + drafts).collect();
        }
    }
}

/// Positions a slot's tail holds at most: those since the last block boundary, and the
/// drafts.
pub(crate) fn tail_cap(block_size: u32, draft_tokens: u32) -> u32 {
    block_size - 1 + draft_tokens
}

/// Bytes between state images of `data_bytes` and their tag: a whole number of 256 bytes
/// and of every row size of `rows`, so the row copies address any image's histories as
/// rows of one buffer.
pub(crate) fn image_stride(data_bytes: usize, rows: &[usize]) -> usize {
    (data_bytes + 4).next_multiple_of(rows.iter().fold(256, |a, &b| lcm(a, b)))
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}
