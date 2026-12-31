//! One logical device's KV memory: its groups' pools, host-tier pools and per-slot block
//! tables. A device holds only its own groups, so it has no way to name another's.

use eidola_engine::executor::Slot;

use super::pool::BytePool;
use crate::maintenance::Group;
use crate::page::Tag;

/// One KV group on a device.
#[derive(Debug)]
pub(crate) struct GroupMem {
    /// The group's index in the model spec.
    pub global: u32,
    /// Positions per entry.
    pub ratio: u32,
    pub paged: Group<BytePool>,
}

#[derive(Debug)]
pub(crate) struct Memory {
    pub block_size: u32,
    pub groups: Vec<GroupMem>,
}

impl Memory {
    /// The device's group with spec index `global`, if it is one of this device's.
    pub fn local(&self, global: u32) -> Option<usize> {
        self.groups.iter().position(|g| g.global == global)
    }

    /// The logical block of the entry completed at `pos`, and its cell for `layer`.
    fn locate(&self, g: usize, layer: usize, pos: u32) -> (u32, usize) {
        let ratio = self.groups[g].ratio;
        let first = pos + 1 - ratio;
        let entries = (self.block_size / ratio) as usize;
        let entry = (first % self.block_size / ratio) as usize;
        (first / self.block_size, layer * entries + entry)
    }

    /// Stores `layer`'s entry completed at `pos`. The block must be mapped by exactly
    /// this one table entry: blocks shared through the prefix cache are immutable.
    pub fn write(
        &mut self,
        slot: Slot,
        g: usize,
        layer: usize,
        pos: u32,
        token: u32,
        bytes: &[u8],
    ) {
        let (index, cell) = self.locate(g, layer, pos);
        let group = &mut self.groups[g].paged;
        let block = group.writable(slot, index, pos);
        let tag = Tag {
            pos_plus_one: pos + 1,
            token,
        };
        group.pool.write(block, cell, tag, bytes);
    }

    /// `layer`'s entry completed at `pos`: its bytes. Panics unless that layer wrote it
    /// for that position.
    pub fn read(&self, slot: Slot, g: usize, layer: usize, pos: u32) -> Vec<u8> {
        let (index, cell) = self.locate(g, layer, pos);
        let group = &self.groups[g].paged;
        let (bytes, tag) = group.pool.read(group.block(slot, index, pos), cell);
        assert_eq!(
            tag.pos_plus_one,
            pos + 1,
            "slot {slot} group {} layer {layer} position {pos}: read of KV that was never \
             computed, zeroed, encrypted or foreign",
            self.groups[g].global
        );
        bytes
    }

    /// The token tagged on `layer` 0's entry completed at `pos`.
    pub fn token_at(&self, slot: Slot, g: usize, pos: u32) -> u32 {
        let (index, cell) = self.locate(g, 0, pos);
        let group = &self.groups[g].paged;
        let tag = group.pool.tag(group.block(slot, index, pos), cell);
        assert_eq!(
            tag.pos_plus_one,
            pos + 1,
            "slot {slot}: position {pos} holds foreign or zeroed KV"
        );
        tag.token
    }
}
