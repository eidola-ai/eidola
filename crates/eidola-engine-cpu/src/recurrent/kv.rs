//! The paged KV a recurrent model's passes read and write: the groups' pools and each
//! slot's block tables, every row checked against its tag.

use eidola_engine::executor::Slot;
use eidola_engine::spec::NULL_BLOCK;

use crate::page::Tag;
use crate::pool::Pool;

/// KV group of the target's attention layers.
pub(crate) const TARGET: usize = 0;
/// KV group of the drafter's layer, when drafting. Its row for the token at `s` is at
/// position `s`, so position 0 has none.
pub(crate) const DRAFTER: usize = 1;

/// The device's KV pools, one per group, and the slots' tables over them.
#[derive(Debug)]
pub struct Kv {
    block_size: u32,
    pub(crate) pools: Vec<Pool>,
    /// `[slot][group][logical block]`.
    tables: Vec<Vec<Vec<u32>>>,
}

impl Kv {
    pub(crate) fn new(block_size: u32, pools: Vec<Pool>, slots: usize, width: usize) -> Self {
        Self {
            block_size,
            tables: vec![vec![vec![NULL_BLOCK; width]; pools.len()]; slots],
            pools,
        }
    }

    pub(crate) fn set_table(&mut self, slot: Slot, group: u32, index: u32, block: u32) {
        assert!(
            (group as usize) < self.pools.len(),
            "a table update names group {group}, which pages no KV"
        );
        self.tables[slot as usize][group as usize][index as usize] = block;
    }

    pub(crate) fn unmap(&mut self, slot: Slot) {
        for g in &mut self.tables[slot as usize] {
            g.fill(NULL_BLOCK);
        }
    }

    pub(crate) fn is_unmapped(&self, slot: Slot) -> bool {
        (self.tables[slot as usize].iter().flatten()).all(|&b| b == NULL_BLOCK)
    }

    /// The block and offset holding position `pos`.
    fn locate(&self, slot: Slot, group: usize, pos: u32) -> (u32, usize) {
        let b = self.tables[slot as usize][group][(pos / self.block_size) as usize];
        assert_ne!(
            b, NULL_BLOCK,
            "slot {slot} group {group} position {pos}: unmapped block"
        );
        (b, (pos % self.block_size) as usize)
    }

    /// [`Self::locate`] for a write: a block mapped exclusively at
    /// `(slot, pos / block_size)` within `group`.
    fn locate_mut(&self, slot: Slot, group: usize, pos: u32) -> (u32, usize) {
        let (b, off) = self.locate(slot, group, pos);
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
        #[cfg(debug_assertions)]
        crate::pool::assert_exclusive_mapping(&self.tables, slot as usize, group, idx);
        (b, off)
    }

    /// Layer `layer`'s keys and values at `pos`, read in place.
    pub(crate) fn row(&self, slot: Slot, group: usize, layer: usize, pos: u32) -> (&[f32], &[f32]) {
        let (b, off) = self.locate(slot, group, pos);
        let (k, v, tag) = self.pools[group].read(b, layer, off);
        assert_eq!(
            tag.pos_plus_one,
            pos + 1,
            "slot {slot} group {group} layer {layer} position {pos}: read of KV that was \
             never written, zeroed, encrypted or foreign"
        );
        (k, v)
    }

    /// The index floats stored beside [`Self::row`].
    pub(crate) fn index(&self, slot: Slot, group: usize, layer: usize, pos: u32) -> &[f32] {
        let (b, off) = self.locate(slot, group, pos);
        self.pools[group].read_index(b, layer, off)
    }

    /// Stores layer `layer`'s row at `pos`, tagged with its token.
    pub(crate) fn write(
        &mut self,
        slot: Slot,
        group: usize,
        layer: usize,
        (pos, token): (u32, u32),
        k: &[f32],
        v: &[f32],
    ) {
        let (b, off) = self.locate_mut(slot, group, pos);
        let tag = Tag {
            pos_plus_one: pos + 1,
            token,
        };
        self.pools[group].write(b, layer, off, tag, k, v);
    }

    pub(crate) fn write_index(
        &mut self,
        slot: Slot,
        group: usize,
        layer: usize,
        pos: u32,
        x: &[f32],
    ) {
        let (b, off) = self.locate_mut(slot, group, pos);
        self.pools[group].write_index(b, layer, off, x);
    }

    /// The boundary tap of the drafter block ending at `pos`.
    pub(crate) fn tap(&self, slot: Slot, pos: u32) -> Option<&[f32]> {
        let (b, _) = self.locate(slot, DRAFTER, pos);
        self.pools[DRAFTER].read_tap(b, pos)
    }

    pub(crate) fn write_tap(&mut self, slot: Slot, pos: u32, h: &[f32]) {
        let (b, _) = self.locate_mut(slot, DRAFTER, pos);
        self.pools[DRAFTER].write_tap(b, pos, h);
    }

    /// Tokens at positions `0..n`, read back from the target group's row tags.
    pub(crate) fn tokens(&self, slot: Slot, n: u32) -> Vec<u32> {
        (0..n)
            .map(|pos| {
                let (b, off) = self.locate(slot, TARGET, pos);
                let tag = self.pools[TARGET].tag(b, 0, off);
                assert_eq!(tag.pos_plus_one, pos + 1, "slot {slot}: tag at {pos}");
                tag.token
            })
            .collect()
    }
}
