//! What every executor here does to its memory on the seam's word: a step's maintenance
//! operations, over pools of blocks ([`Blocks`]), each beside its host tier and the slots'
//! tables ([`Group`]).

use eidola_engine::executor::{Maintenance, Slot, StepInput};
use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::secret::KvKey;
use eidola_engine::spec::NULL_BLOCK;

/// A pool of numbered blocks, each held plain or encrypted.
pub(crate) trait Blocks {
    fn num_blocks(&self) -> usize;

    /// Bytes one block takes.
    fn block_bytes(&self) -> usize;

    /// A zeroed pool of the same layout.
    fn like(&self, num_blocks: usize) -> Self
    where
        Self: Sized;

    /// Locks the pool's memory so it cannot be paged out to swap; dropping the pool unlocks
    /// it. Fails, leaving nothing locked, if the system refuses.
    fn lock(&mut self) -> std::io::Result<()>;

    fn zero(&mut self, block: u32);

    /// Whether every byte of the block and its tags is zero.
    fn is_zero(&self, block: u32) -> bool;

    /// Encrypts (`encrypt`) or decrypts the block in place: one keystream XOR over its
    /// image. Panics on encrypting an encrypted block or decrypting a plaintext one: the
    /// host tracks which blocks are encrypted, so either is a host bug.
    fn crypt(&mut self, block: u32, key: &KvKey, nonce: &KvNonce, encrypt: bool);

    fn is_encrypted(&self, block: u32) -> bool;

    /// The block's image as words, in [`Blocks::crypt`]'s order.
    fn image(&self, block: u32) -> Vec<u32>;

    fn copy(&mut self, src: u32, dst: u32);

    /// Copies block `src` of `from` over block `dst` of `to`, a pool of the same layout:
    /// its whole image and whether it is encrypted.
    fn transfer(from: &Self, src: u32, to: &mut Self, dst: u32)
    where
        Self: Sized;
}

/// One pool maintenance names: its blocks on the device, its host tier, and the slots'
/// tables over the device's blocks (empty for the state buffers, which no table maps).
#[derive(Debug)]
pub(crate) struct Group<P> {
    /// The pool's index in the seam's terms.
    index: u32,
    pub pool: P,
    host: Option<P>,
    /// `[slot][logical block]`.
    tables: Vec<Vec<u32>>,
    /// Per block, how many table entries map it.
    mapped: Vec<u32>,
}

impl<P: Blocks> Group<P> {
    /// A group with `host_blocks` blocks in the host tier (0 for none), locked into memory,
    /// and `slots` tables of `width` entries. Panics if the system refuses the lock.
    pub fn new(index: u32, pool: P, host_blocks: u32, slots: usize, width: usize) -> Self {
        let host = (host_blocks > 0).then(|| {
            let mut host = pool.like(host_blocks as usize);
            host.lock().unwrap_or_else(|e| {
                let limit = rustix::process::getrlimit(rustix::process::Resource::Memlock);
                let shown = |v: Option<u64>| v.map_or("unlimited".into(), |b| b.to_string());
                panic!(
                    "the host tier's memory ({} bytes in group {index}) cannot be locked: {e}; \
                     RLIMIT_MEMLOCK is {} bytes (hard {}). Raise it or configure no host tier",
                    host.block_bytes() * host.num_blocks(),
                    shown(limit.current),
                    shown(limit.maximum)
                )
            });
            host
        });
        Self {
            index,
            mapped: vec![0; pool.num_blocks()],
            tables: vec![vec![NULL_BLOCK; width]; slots],
            pool,
            host,
        }
    }

    pub fn set_table(&mut self, slot: Slot, index: u32, block: u32) {
        assert!(
            (block as usize) < self.mapped.len(),
            "table update to block {block} outside group {}",
            self.index
        );
        let entry = &mut self.tables[slot as usize][index as usize];
        let old = std::mem::replace(entry, block);
        if old != NULL_BLOCK {
            self.mapped[old as usize] -= 1;
        }
        if block != NULL_BLOCK {
            self.mapped[block as usize] += 1;
        }
    }

    pub fn unmap(&mut self, slot: Slot) {
        for block in &mut self.tables[slot as usize] {
            if *block != NULL_BLOCK {
                self.mapped[*block as usize] -= 1;
                *block = NULL_BLOCK;
            }
        }
    }

    pub fn is_unmapped(&self, slot: Slot) -> bool {
        self.tables[slot as usize].iter().all(|&b| b == NULL_BLOCK)
    }

    /// The block `slot` maps at logical block `index`, which holds position `pos`.
    pub fn block(&self, slot: Slot, index: u32, pos: u32) -> u32 {
        let block = self.tables[slot as usize][index as usize];
        assert_ne!(
            block, NULL_BLOCK,
            "slot {slot} group {} position {pos}: unmapped block",
            self.index
        );
        block
    }

    /// [`Self::block`] for a write: a block this one table entry alone maps, since blocks
    /// shared through the prefix cache are immutable.
    pub fn writable(&self, slot: Slot, index: u32, pos: u32) -> u32 {
        let block = self.block(slot, index, pos);
        assert_eq!(
            self.mapped[block as usize], 1,
            "slot {slot} group {} position {pos}: write to shared block {block}",
            self.index
        );
        block
    }
}

/// A [`Group`] of any layout, as maintenance sees it.
pub(crate) trait Tiered {
    fn device(&self) -> &dyn Blocks;
    fn device_mut(&mut self) -> &mut dyn Blocks;
    /// Panics without a host tier.
    fn host(&self) -> &dyn Blocks;
    fn host_mut(&mut self) -> &mut dyn Blocks;
    /// Copies the encrypted `block` to the host tier's `host`.
    fn demote(&mut self, block: u32, host: u32);
    /// Copies the host tier's encrypted `host` into the zeroed `block`.
    fn promote(&mut self, host: u32, block: u32);
}

impl<P: Blocks> Tiered for Group<P> {
    fn device(&self) -> &dyn Blocks {
        &self.pool
    }

    fn device_mut(&mut self) -> &mut dyn Blocks {
        &mut self.pool
    }

    fn host(&self) -> &dyn Blocks {
        self.host.as_ref().expect("a host tier")
    }

    fn host_mut(&mut self) -> &mut dyn Blocks {
        self.host.as_mut().expect("a host tier")
    }

    fn demote(&mut self, block: u32, host: u32) {
        assert!(
            self.pool.is_encrypted(block),
            "group {} block {block}: demote of a plaintext block",
            self.index
        );
        let to = self.host.as_mut().expect("a host tier");
        P::transfer(&self.pool, block, to, host);
    }

    fn promote(&mut self, host: u32, block: u32) {
        let from = self.host.as_ref().expect("a host tier");
        assert!(
            from.is_encrypted(host),
            "group {} host block {host}: promote of a block holding no ciphertext",
            self.index
        );
        assert!(
            self.pool.is_zero(block) && !self.pool.is_encrypted(block),
            "group {} block {block}: promote into a block that is not zero",
            self.index
        );
        P::transfer(from, host, &mut self.pool, block);
    }
}

/// Every maintenance operation an executor ran while recording, each with its step.
#[derive(Debug, Default)]
pub(crate) struct Log {
    pub zeros: Vec<(u64, u32, u32)>,
    pub crypts: Vec<(u64, u32, u32, bool)>,
    pub transfers: Vec<(u64, u32, u32, u32, bool)>,
    pub host_zeros: Vec<(u64, u32, u32)>,
}

/// An executor's memory, as a step's maintenance reaches it.
pub(crate) trait Maintained {
    /// The pool maintenance names `group`: a KV group, or past them the state buffers.
    fn group(&self, group: u32) -> &dyn Tiered;
    fn group_mut(&mut self, group: u32) -> &mut dyn Tiered;

    /// Unmaps the slot's blocks and zeroes its per-sequence state.
    fn reset_slot(&mut self, slot: Slot);

    /// Stores the state at `len` of the sequence in `slot` into `buffer`.
    fn save_state(&mut self, _slot: Slot, _len: u32, _buffer: u32) {
        panic!("a state saved for a model without state")
    }

    /// The log to keep, and the step it is at, when recording.
    fn log(&mut self) -> Option<(&mut Log, u64)>;

    /// Runs the step's maintenance, in order.
    fn maintain(&mut self, step: &StepInput) {
        for m in &step.maintenance {
            match *m {
                Maintenance::SaveState { slot, len, buffer } => self.save_state(slot, len, buffer),
                Maintenance::ResetSlot { slot } => self.reset_slot(slot),
                Maintenance::Copy { group, src, dst } => {
                    self.group_mut(group).device_mut().copy(src, dst);
                }
                Maintenance::Zero { group, block } => {
                    self.group_mut(group).device_mut().zero(block);
                    if let Some((log, n)) = self.log() {
                        log.zeros.push((n, group, block));
                    }
                }
                Maintenance::Encrypt {
                    group,
                    block,
                    key,
                    nonce,
                }
                | Maintenance::Decrypt {
                    group,
                    block,
                    key,
                    nonce,
                } => {
                    let encrypt = matches!(m, Maintenance::Encrypt { .. });
                    let key = (step.kv_keys.get(key as usize))
                        .unwrap_or_else(|| panic!("maintenance names key {key}, not in the step"));
                    let pool = self.group_mut(group).device_mut();
                    pool.crypt(block, key, &nonce, encrypt);
                    if let Some((log, n)) = self.log() {
                        log.crypts.push((n, group, block, encrypt));
                    }
                }
                Maintenance::Demote { group, block, host } => {
                    self.group_mut(group).demote(block, host);
                    if let Some((log, n)) = self.log() {
                        log.transfers.push((n, group, block, host, true));
                    }
                }
                Maintenance::Promote { group, host, block } => {
                    self.group_mut(group).promote(host, block);
                    if let Some((log, n)) = self.log() {
                        log.transfers.push((n, group, block, host, false));
                    }
                }
                Maintenance::ZeroHost { group, host } => {
                    self.group_mut(group).host_mut().zero(host);
                    if let Some((log, n)) = self.log() {
                        log.host_zeros.push((n, group, host));
                    }
                }
            }
        }
    }
}

/// An executor's view of its own memory and of the maintenance it ran, over its
/// [`Maintained`] and its `log` and `steps` fields.
macro_rules! memory_inspection {
    () => {
        /// Steps executed.
        pub fn steps(&self) -> u64 {
            self.steps
        }

        /// Every zero executed while recording, as `(step, group, block)`.
        pub fn zero_log(&self) -> &[(u64, u32, u32)] {
            &self.log.zeros
        }

        /// Every encrypt (`true`) or decrypt executed while recording, as
        /// `(step, group, block, encrypt)`.
        pub fn crypt_log(&self) -> &[(u64, u32, u32, bool)] {
            &self.log.crypts
        }

        /// Every demote (`true`) or promote executed while recording, as
        /// `(step, group, block, host, demote)`.
        pub fn transfer_log(&self) -> &[(u64, u32, u32, u32, bool)] {
            &self.log.transfers
        }

        /// Every host zero executed while recording, as `(step, group, host)`.
        pub fn host_zero_log(&self) -> &[(u64, u32, u32)] {
            &self.log.host_zeros
        }

        /// Whether every byte of a block, tags included, is zero.
        pub fn block_is_zero(&self, group: u32, block: u32) -> bool {
            self.group(group).device().is_zero(block)
        }

        /// Whether a block is held encrypted.
        pub fn block_is_encrypted(&self, group: u32, block: u32) -> bool {
            self.group(group).device().is_encrypted(block)
        }

        /// A block's stored image as words, as the encryption covers it: plaintext or
        /// ciphertext, whichever the block holds.
        pub fn block_image(&self, group: u32, block: u32) -> Vec<u32> {
            self.group(group).device().image(block)
        }

        /// Bytes one block of `group` takes.
        pub fn block_bytes(&self, group: u32) -> usize {
            self.group(group).device().block_bytes()
        }

        /// A host-tier block's stored image as words, in [`Self::block_image`]'s order.
        pub fn host_block_image(&self, group: u32, host: u32) -> Vec<u32> {
            self.group(group).host().image(host)
        }

        /// Whether every byte of a host-tier block is zero.
        pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
            self.group(group).host().is_zero(host)
        }

        /// Whether a host-tier block holds ciphertext.
        pub fn host_block_is_encrypted(&self, group: u32, host: u32) -> bool {
            self.group(group).host().is_encrypted(host)
        }
    };
}
pub(crate) use memory_inspection;

#[cfg(test)]
mod tests {
    use super::Group;
    use crate::state::StatePool;

    fn group(slots: usize) -> Group<StatePool> {
        Group::new(0, StatePool::new(1, 4), 0, slots, 2)
    }

    #[test]
    #[should_panic(expected = "write to shared block 2")]
    fn rejects_a_write_to_a_peer_block_at_a_different_index() {
        let mut g = group(2);
        g.set_table(0, 1, 2);
        g.set_table(1, 0, 2);
        g.writable(0, 1, 4);
    }

    #[test]
    #[should_panic(expected = "write to shared block 3")]
    fn rejects_a_write_to_a_block_mapped_twice_in_the_same_slot() {
        let mut g = group(1);
        g.set_table(0, 0, 3);
        g.set_table(0, 1, 3);
        g.writable(0, 0, 0);
    }

    #[test]
    fn a_block_shared_then_unmapped_by_its_peer_is_writable_again() {
        let mut g = group(2);
        g.set_table(0, 0, 1);
        g.set_table(1, 0, 1);
        assert_eq!((g.block(0, 0, 0), g.block(1, 0, 0)), (1, 1));
        g.unmap(1);
        assert!(g.is_unmapped(1) && !g.is_unmapped(0));
        assert_eq!(g.writable(0, 0, 0), 1);
    }
}
