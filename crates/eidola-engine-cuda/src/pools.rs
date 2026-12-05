//! A Qwen-family executor's pools and their maintenance: the KV groups' blocks, the
//! recurrent state's buffers, the host tier of both, and what the host knows of each
//! block (encrypted or not, which boundary a state buffer holds).
//!
//! [`maintain`] runs a step's [`Maintenance`] in its order on any [`DeviceMemory`]:
//! copies, zeroes, demotions and promotions as whole block images, and consecutive
//! encryptions and decryptions as one cipher launch over all their blocks' ranges
//! ([`DeviceMemory::cipher_ranges`]), queued before the next other operation (which may
//! read or move those blocks) and before any block's second one. The state pool is the
//! group past the KV groups; a block's image is its ranges in order
//! ([`Pools::block_ranges`]), as `eidola_engine::kv_cipher` defines a block image, each
//! range enciphered from a fresh keystream block.

use std::collections::HashSet;

use eidola_engine::executor::{Maintenance, Slot, StepInput};
use eidola_engine::kv_cipher::KvNonce;
use eidola_engine::secret::KvKey;

use crate::memory::{Alloc, CipherRange, DeviceMemory, HostAlloc};
use crate::{CudaError, Result, narrow};

/// One KV group's pool: per block, per layer, keys `[bs, width]` then values, BF16; and
/// any planes a block also carries, each a separate allocation of a fixed size a block
/// (Qwen3.8's drafter keeps a tap per block, the target's normed state at the block's last
/// position; Qwen4's groups keep their indexer keys, and its drafter a tap).
pub struct KvPool {
    pub data: Alloc,
    pub block_bytes: usize,
    pub planes: Vec<Plane>,
    pub layers: u32,
}

/// A block plane of a [`KvPool`]: `bytes` a block, block `b` at `b · bytes`.
pub struct Plane {
    pub data: Alloc,
    pub bytes: usize,
}

impl Plane {
    /// A plane of `bytes` a block over `blocks` blocks.
    pub fn new<D: DeviceMemory + ?Sized>(dev: &D, blocks: usize, bytes: usize) -> Result<Plane> {
        Ok(Plane {
            data: Alloc::new(dev, blocks * bytes)?,
            bytes,
        })
    }

    /// The address of block `b`'s part.
    pub fn at(&self, b: u32) -> u64 {
        self.data.addr + u64::from(b) * self.bytes as u64
    }
}

impl KvPool {
    /// The block's image, in the order it is zeroed, copied and enciphered: its KV, then
    /// its planes in order.
    pub fn ranges(&self, b: u32) -> Vec<(u64, usize)> {
        let mut r = vec![(
            self.data.addr + u64::from(b) * self.block_bytes as u64,
            self.block_bytes,
        )];
        r.extend(self.planes.iter().map(|p| (p.at(b), p.bytes)));
        r
    }

    /// Bytes of a host-tier block of the pool.
    fn host_block_bytes(&self) -> usize {
        self.block_bytes + self.planes.iter().map(|p| p.bytes).sum::<usize>()
    }
}

/// The counts of the pools' blocks: the seam's configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolCounts {
    /// Physical blocks per KV group, including the null block 0.
    pub num_blocks: u32,
    /// Host-tier blocks per KV group, including the null block 0; 0 for none.
    pub host_blocks: u32,
    /// State buffers, including the reserved zero state 0.
    pub state_buffers: u32,
    /// Host-tier state buffers, including a reserved buffer 0; 0 for none.
    pub host_state_buffers: u32,
}

/// The KV groups' pools, the state buffers, their host tier and what the host knows of
/// every block.
pub struct Pools {
    pub kv: Vec<KvPool>,
    host_kv: Vec<HostAlloc>,
    /// State buffers: `[state_buffers]` images of `image_stride` bytes (data, then a tag).
    pub states: Alloc,
    host_states: Option<HostAlloc>,
    pub image_stride: usize,
    /// Bytes of an image's data; the tag word follows.
    pub data_bytes: usize,
    counts: PoolCounts,
    kv_encrypted: Vec<Vec<bool>>,
    state_encrypted: Vec<bool>,
    /// Host mirror of each state buffer's tag (its boundary plus one).
    state_tags: Vec<u32>,
    host_kv_encrypted: Vec<Vec<bool>>,
    host_state_encrypted: Vec<bool>,
    host_state_tags: Vec<u32>,
}

/// A physical block's identity across KV and state pools.
#[derive(Clone, Copy, Debug, Eq)]
#[cfg_attr(not(test), derive(PartialEq, Hash))]
pub(crate) struct CryptBlock(pub(crate) u32, pub(crate) u32);

type CryptBlocks = HashSet<CryptBlock>;

impl Pools {
    /// The pools over `kv` (each group's device memory, already allocated): the host tier
    /// of each group and of the state buffers (both, or neither), then the state buffers
    /// of `data_bytes` and a tag, `image_stride` bytes apart.
    pub fn new<D: DeviceMemory + ?Sized>(
        dev: &D,
        kv: Vec<KvPool>,
        counts: PoolCounts,
        data_bytes: usize,
        image_stride: usize,
    ) -> Result<Pools> {
        let tiered = counts.host_blocks > 0;
        if tiered != (counts.host_state_buffers > 0) {
            return Err(CudaError::new(
                "a host tier for the KV and the state alike, or neither",
            ));
        }
        assert!(image_stride >= data_bytes + 4, "an image holds its tag");
        let mut host_kv = Vec::new();
        if tiered {
            for p in &kv {
                let bytes = counts.host_blocks as usize * p.host_block_bytes();
                host_kv.push(HostAlloc::new(dev, bytes)?);
            }
        }
        let states = Alloc::new(dev, counts.state_buffers as usize * image_stride)?;
        let host_states = if tiered {
            Some(HostAlloc::new(
                dev,
                counts.host_state_buffers as usize * image_stride,
            )?)
        } else {
            None
        };
        let groups = kv.len();
        Ok(Pools {
            kv_encrypted: vec![vec![false; counts.num_blocks as usize]; groups],
            state_encrypted: vec![false; counts.state_buffers as usize],
            state_tags: vec![0; counts.state_buffers as usize],
            host_kv_encrypted: vec![
                vec![false; counts.host_blocks as usize];
                if tiered { groups } else { 0 }
            ],
            host_state_encrypted: vec![false; counts.host_state_buffers as usize],
            host_state_tags: vec![0; counts.host_state_buffers as usize],
            kv,
            host_kv,
            states,
            host_states,
            image_stride,
            data_bytes,
            counts,
        })
    }

    /// The state pool's index in maintenance: past the KV groups.
    pub fn state_pool(&self) -> u32 {
        u32::try_from(self.kv.len()).expect("a few KV groups")
    }

    pub fn state_addr(&self, b: u32) -> u64 {
        self.states.addr + u64::from(b) * self.image_stride as u64
    }

    /// The ranges of a block of `group` (the state pool's index for a state buffer).
    pub fn block_ranges(&self, group: u32, b: u32) -> Vec<(u64, usize)> {
        if group == self.state_pool() {
            let base = self.state_addr(b);
            return vec![(base, self.data_bytes), (base + self.data_bytes as u64, 4)];
        }
        self.kv[group as usize].ranges(b)
    }

    /// Bytes of a host-tier block of `group`.
    pub fn host_block_bytes(&self, group: u32) -> usize {
        if group == self.state_pool() {
            return self.image_stride;
        }
        self.kv[group as usize].host_block_bytes()
    }

    /// Host block `host` of `group`'s host tier (the state pool's index for a state
    /// buffer); panics on a group without a host tier, the null block or a block outside
    /// the tier, before any address is formed.
    pub fn host_block_ptr(&self, group: u32, host: u32) -> *mut u8 {
        let (base, blocks) = if group == self.state_pool() {
            (
                self.host_states.as_ref().map(|h| h.ptr),
                self.counts.host_state_buffers,
            )
        } else {
            (
                self.host_kv.get(group as usize).map(|h| h.ptr),
                self.counts.host_blocks,
            )
        };
        let base = base.unwrap_or_else(|| panic!("group {group} has no host tier"));
        assert!(
            host != eidola_engine::spec::NULL_BLOCK && host < blocks,
            "host block {host} outside group {group}'s host tier"
        );
        // SAFETY: the tier holds `blocks` blocks of `host_block_bytes`, and `host` is
        // one of them.
        unsafe { base.add(host as usize * self.host_block_bytes(group)) }
    }

    /// Whether a block (or a state buffer, at the state pool's index) is encrypted.
    pub fn is_encrypted(&self, group: u32, b: u32) -> bool {
        if group == self.state_pool() {
            self.state_encrypted[b as usize]
        } else {
            self.kv_encrypted[group as usize][b as usize]
        }
    }

    /// Whether a host-tier block holds ciphertext.
    pub fn host_is_encrypted(&self, group: u32, host: u32) -> bool {
        if group == self.state_pool() {
            self.host_state_encrypted[host as usize]
        } else {
            self.host_kv_encrypted[group as usize][host as usize]
        }
    }

    /// The tag the host holds for state buffer `b`: its boundary plus one, 0 for none.
    pub fn state_tag(&self, b: u32) -> u32 {
        self.state_tags[b as usize]
    }

    /// Whether state buffer `b` may be written: it holds no state and is not encrypted.
    pub fn state_is_free(&self, b: u32) -> bool {
        self.state_tags[b as usize] == 0 && !self.state_encrypted[b as usize]
    }

    pub fn zero_block<D: DeviceMemory + ?Sized>(
        &mut self,
        dev: &D,
        group: u32,
        b: u32,
    ) -> Result<()> {
        for (addr, bytes) in self.block_ranges(group, b) {
            // SAFETY: a block's ranges lie inside its pool.
            unsafe { dev.zero(addr, bytes)? };
        }
        if group == self.state_pool() {
            self.state_encrypted[b as usize] = false;
            self.state_tags[b as usize] = 0;
        } else {
            self.kv_encrypted[group as usize][b as usize] = false;
        }
        Ok(())
    }

    /// Marks state buffer `b` as holding the state at `len`, on the host and in its tag
    /// word.
    pub fn set_tag<D: DeviceMemory + ?Sized>(&mut self, dev: &D, b: u32, len: u32) -> Result<()> {
        self.state_tags[b as usize] = len + 1;
        let at = self.state_addr(b) + self.data_bytes as u64;
        // SAFETY: the buffer's tag word.
        unsafe { dev.upload(at, &(len + 1).to_le_bytes()) }
    }

    /// A block's image and its keystream, into `batch`: each range from a fresh keystream
    /// block, as `eidola_engine::kv_cipher` defines a block image. The caller XORs the
    /// batch ([`DeviceMemory::cipher_ranges`]) before anything else touches the block.
    fn crypt<'k>(
        &mut self,
        group: u32,
        b: u32,
        key: &'k KvKey,
        nonce: &KvNonce,
        encrypt: bool,
        batch: &mut Vec<CipherRange<'k>>,
    ) -> Result<()> {
        let flag = if group == self.state_pool() {
            &mut self.state_encrypted[b as usize]
        } else {
            &mut self.kv_encrypted[group as usize][b as usize]
        };
        assert_ne!(*flag, encrypt, "group {group} block {b}: crypt twice");
        *flag = encrypt;
        let mut counter = 0u32;
        for (addr, bytes) in self.block_ranges(group, b) {
            let words = narrow(bytes / 4, "cipher words")?;
            batch.push(CipherRange {
                addr,
                words,
                counter,
                key,
                nonce: *nonce,
            });
            counter += words.div_ceil(16);
        }
        Ok(())
    }

    /// XORs every range of `batch` with its keystream in one launch, and empties it.
    fn flush_crypts<D: DeviceMemory + ?Sized>(
        dev: &D,
        batch: &mut Vec<CipherRange<'_>>,
        blocks: &mut CryptBlocks,
    ) -> Result<()> {
        #[cfg(test)]
        hooks::record_crypts(batch);
        // SAFETY: each range is a piece of one block of a pool; the blocks are distinct
        // (`blocks`), so the ranges do not overlap.
        let r = unsafe { dev.cipher_ranges(batch) };
        batch.clear();
        blocks.clear();
        r
    }

    /// Every device allocation of the pools, whole: the KV with its planes, and the state
    /// buffers.
    pub fn device_ranges(&self) -> Vec<(u64, usize)> {
        let mut ranges = Vec::new();
        for p in &self.kv {
            ranges.push((p.data.addr, p.data.bytes));
            for pl in &p.planes {
                ranges.push((pl.data.addr, pl.data.bytes));
            }
        }
        ranges.push((self.states.addr, self.states.bytes));
        ranges
    }

    /// Zeroes the whole host tier and forgets what it held.
    ///
    /// # Safety
    ///
    /// No queued copy reads or writes the host tier: the device's queue has drained, or
    /// the device has failed and runs nothing.
    pub unsafe fn scrub_host(&mut self) {
        for h in self.host_kv.iter().chain(&self.host_states) {
            // SAFETY: the whole host allocation; the caller's.
            unsafe { std::ptr::write_bytes(h.ptr, 0, h.bytes) };
        }
        for flags in &mut self.host_kv_encrypted {
            flags.fill(false);
        }
        self.host_state_encrypted.fill(false);
        self.host_state_tags.fill(0);
    }

    /// Forgets what every device block held: none encrypted, no state buffer tagged.
    pub fn forget_device(&mut self) {
        for flags in &mut self.kv_encrypted {
            flags.fill(false);
        }
        self.state_encrypted.fill(false);
        self.state_tags.fill(0);
    }

    /// Whether a host-tier block is all zero bytes and holds no ciphertext.
    pub fn host_block_is_zero(&self, group: u32, host: u32) -> bool {
        let ptr = self.host_block_ptr(group, host);
        // SAFETY: the host block's bytes; nothing is queued against them between steps.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, self.host_block_bytes(group)) };
        !self.host_is_encrypted(group, host) && bytes.iter().all(|&b| b == 0)
    }
}

/// What [`maintain`] needs of an executor besides its pools: its device and the slot
/// operations of maintenance.
pub(crate) trait Maintained {
    type Dev: DeviceMemory + ?Sized;
    fn parts(&mut self) -> (&Self::Dev, &mut Pools);
    /// `Maintenance::SaveState`.
    fn save_state(&mut self, slot: Slot, len: u32, buffer: u32) -> Result<()>;
    /// `Maintenance::ResetSlot`.
    fn reset_slot(&mut self, slot: Slot) -> Result<()>;
}

/// The step's maintenance in its order. Consecutive encryptions and decryptions run as
/// one cipher launch over all their blocks' ranges, queued before the next other
/// operation (which may read or move those blocks) and before any block's second one.
pub(crate) fn maintain<E: Maintained>(e: &mut E, step: &StepInput) -> Result<()> {
    let mut batch: Vec<CipherRange<'_>> = Vec::new();
    let mut blocks = CryptBlocks::default();
    // Whether the device's queue has drained since anything was queued on it: a run of
    // host zeros waits for it once.
    let mut drained = false;
    for m in &step.maintenance {
        if !matches!(m, Maintenance::ZeroHost { .. }) || !batch.is_empty() {
            drained = false;
        }
        match *m {
            Maintenance::Encrypt { group, block, .. }
            | Maintenance::Decrypt { group, block, .. } => {
                if blocks.contains(&CryptBlock(group, block)) {
                    Pools::flush_crypts(e.parts().0, &mut batch, &mut blocks)?;
                }
            }
            _ => Pools::flush_crypts(e.parts().0, &mut batch, &mut blocks)?,
        }
        match *m {
            Maintenance::SaveState { slot, len, buffer } => e.save_state(slot, len, buffer)?,
            Maintenance::ResetSlot { slot } => e.reset_slot(slot)?,
            Maintenance::Copy { group, src, dst } => {
                let (dev, p) = e.parts();
                assert_ne!(group, p.state_pool(), "a copy names the state pool");
                let (s, d) = (p.block_ranges(group, src), p.block_ranges(group, dst));
                for ((sa, n), (da, _)) in s.into_iter().zip(d) {
                    // SAFETY: two distinct blocks of one pool.
                    unsafe { dev.copy(da, sa, n)? };
                }
                p.kv_encrypted[group as usize][dst as usize] =
                    p.kv_encrypted[group as usize][src as usize];
            }
            Maintenance::Zero { group, block } => {
                let (dev, p) = e.parts();
                p.zero_block(dev, group, block)?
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
                let key = step
                    .kv_keys
                    .get(key as usize)
                    .unwrap_or_else(|| panic!("maintenance names key {key}, not in the step"));
                e.parts()
                    .1
                    .crypt(group, block, key, &nonce, encrypt, &mut batch)?;
                blocks.insert(CryptBlock(group, block));
            }
            Maintenance::Demote { group, block, host } => {
                let (dev, p) = e.parts();
                let state = p.state_pool();
                assert!(
                    p.is_encrypted(group, block),
                    "group {group} block {block}: demote of a plaintext block"
                );
                let mut at = p.host_block_ptr(group, host);
                for (addr, n) in p.block_ranges(group, block) {
                    // SAFETY: the block's ranges, into its host block.
                    unsafe {
                        dev.copy_to_host(at, addr, n)?;
                        at = at.add(n);
                    }
                }
                if group == state {
                    p.host_state_encrypted[host as usize] = true;
                    p.host_state_tags[host as usize] = p.state_tags[block as usize];
                } else {
                    p.host_kv_encrypted[group as usize][host as usize] = true;
                }
            }
            Maintenance::Promote { group, host, block } => {
                let (dev, p) = e.parts();
                let state = p.state_pool();
                assert!(
                    p.host_is_encrypted(group, host),
                    "group {group} host {host}: promote of no ciphertext"
                );
                let mut at = p.host_block_ptr(group, host).cast_const();
                for (addr, n) in p.block_ranges(group, block) {
                    // SAFETY: as Demote, the other way.
                    unsafe {
                        dev.copy_from_host(addr, at, n)?;
                        at = at.add(n);
                    }
                }
                if group == state {
                    p.state_encrypted[block as usize] = true;
                    p.state_tags[block as usize] = p.host_state_tags[host as usize];
                } else {
                    p.kv_encrypted[group as usize][block as usize] = true;
                }
            }
            Maintenance::ZeroHost { group, host } => {
                let (dev, p) = e.parts();
                if !drained {
                    dev.synchronize()?;
                    drained = true;
                }
                let ptr = p.host_block_ptr(group, host);
                // SAFETY: the host block; the queue has drained.
                unsafe { std::ptr::write_bytes(ptr, 0, p.host_block_bytes(group)) };
                if group == p.state_pool() {
                    p.host_state_encrypted[host as usize] = false;
                    p.host_state_tags[host as usize] = 0;
                } else {
                    p.host_kv_encrypted[group as usize][host as usize] = false;
                }
            }
        }
    }
    Pools::flush_crypts(e.parts().0, &mut batch, &mut blocks)
}

/// What the tests of [`maintain`] observe: every comparison of two blocks' identities,
/// and every cipher batch as it is launched.
#[cfg(test)]
pub(crate) mod hooks {
    use std::cell::{Cell, RefCell};
    use std::hash::{Hash, Hasher};

    use super::{CipherRange, CryptBlock, KvNonce};

    /// A batch range as the tests compare it: address, words, counter, the key's address
    /// and the nonce.
    pub type CryptRecord = (u64, u32, u32, usize, KvNonce);

    thread_local! {
        pub static BLOCK_COMPARISONS: Cell<usize> = const { Cell::new(0) };
        pub static CRYPT_BATCHES: RefCell<Option<Vec<Vec<CryptRecord>>>> =
            const { RefCell::new(None) };
    }

    impl PartialEq for CryptBlock {
        fn eq(&self, other: &Self) -> bool {
            BLOCK_COMPARISONS.set(BLOCK_COMPARISONS.get() + 1);
            (self.0, self.1) == (other.0, other.1)
        }
    }

    impl Hash for CryptBlock {
        fn hash<H: Hasher>(&self, state: &mut H) {
            (self.0, self.1).hash(state);
        }
    }

    pub(super) fn record_crypts(batch: &[CipherRange<'_>]) {
        CRYPT_BATCHES.with_borrow_mut(|batches| {
            if let Some(batches) = batches {
                batches.push(
                    batch
                        .iter()
                        .map(|r| {
                            (
                                r.addr,
                                r.words,
                                r.counter,
                                std::ptr::from_ref(r.key) as usize,
                                r.nonce,
                            )
                        })
                        .collect(),
                );
            }
        });
    }
}
