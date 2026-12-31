//! The paged KV a recurrent model's passes read and write: each group's pool and
//! the slots' tables over it, every row checked against its tag.

use eidola_engine::executor::Slot;

use crate::maintenance::Group;
use crate::page::Tag;
use crate::pool::Pool;

/// KV group of the target's attention layers.
pub(crate) const TARGET: usize = 0;
/// KV group of the drafter's layer, when drafting. Its row for the token at `s` is at
/// position `s`, so position 0 has none.
pub(crate) const DRAFTER: usize = 1;

/// The KV groups, each with the slots' tables over it.
#[derive(Debug)]
pub struct Kv {
    block_size: u32,
    pub(crate) groups: Vec<Group<Pool>>,
}

impl Kv {
    pub(crate) fn new(block_size: u32, groups: Vec<Group<Pool>>) -> Self {
        Self { block_size, groups }
    }

    /// The block and offset holding position `pos`.
    fn locate(&self, slot: Slot, group: usize, pos: u32) -> (u32, usize) {
        let block = self.groups[group].block(slot, pos / self.block_size, pos);
        (block, (pos % self.block_size) as usize)
    }

    /// [`Self::locate`] for a write.
    fn locate_mut(&self, slot: Slot, group: usize, pos: u32) -> (u32, usize) {
        let block = self.groups[group].writable(slot, pos / self.block_size, pos);
        (block, (pos % self.block_size) as usize)
    }

    /// Layer `layer`'s keys and values at `pos`, read in place.
    pub(crate) fn row(&self, slot: Slot, group: usize, layer: usize, pos: u32) -> (&[f32], &[f32]) {
        let (b, off) = self.locate(slot, group, pos);
        let (k, v, tag) = self.groups[group].pool.read(b, layer, off);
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
        self.groups[group].pool.read_index(b, layer, off)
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
        self.groups[group].pool.write(b, layer, off, tag, k, v);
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
        self.groups[group].pool.write_index(b, layer, off, x);
    }

    /// The boundary tap of the drafter block ending at `pos`.
    pub(crate) fn tap(&self, slot: Slot, pos: u32) -> Option<&[f32]> {
        let (b, _) = self.locate(slot, DRAFTER, pos);
        self.groups[DRAFTER].pool.read_tap(b, pos)
    }

    pub(crate) fn write_tap(&mut self, slot: Slot, pos: u32, h: &[f32]) {
        let (b, _) = self.locate_mut(slot, DRAFTER, pos);
        self.groups[DRAFTER].pool.write_tap(b, pos, h);
    }

    /// Tokens at positions `0..n`, read back from the target group's row tags.
    pub(crate) fn tokens(&self, slot: Slot, n: u32) -> Vec<u32> {
        (0..n)
            .map(|pos| {
                let (b, off) = self.locate(slot, TARGET, pos);
                let tag = self.groups[TARGET].pool.tag(b, 0, off);
                assert_eq!(tag.pos_plus_one, pos + 1, "slot {slot}: tag at {pos}");
                tag.token
            })
            .collect()
    }
}
