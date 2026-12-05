//! A recurrent state's memory, whatever the state holds: the pool of state buffers (and
//! its host tier), and each slot's tail of inputs. The architecture's module lays its
//! state out in a buffer's floats and its inputs in a tail entry's.
//!
//! **A buffer** holds `floats` `f32`s, the state at one block boundary; beside them a
//! tag, the boundary plus one (0 when the buffer holds nothing). A read checks the tag
//! against the position the row expects, so a stale, zeroed or encrypted buffer panics
//! instead of resuming from the wrong state.
//!
//! **A buffer's image** (what a zero clears, a transfer moves and the idle cipher XORs) is
//! two ranges, each from a fresh keystream block: the data's `f32` bits, then the tag.
//!
//! **A slot's tail** holds, for each position after the slot's base, the inputs the
//! state's recurrences read (`per` floats), with a position tag per entry. It is
//! allocated once at full size and only overwritten in place, like device-resident slot
//! state, and zeroed by `ResetSlot`.

use eidola_engine::kv_cipher::{KvKeystream, KvNonce};
use eidola_engine::secret::KvKey;

use crate::page::PageBuf;

/// State buffers: a device pool, its host tier, or the slots' live states (one buffer a
/// slot).
#[derive(Debug)]
pub(crate) struct StatePool {
    floats: usize,
    data: PageBuf<f32>,
    tags: PageBuf<u32>,
    /// Per buffer: whether it is held encrypted (instrumentation).
    encrypted: Vec<bool>,
}

impl StatePool {
    pub fn new(floats: usize, buffers: usize) -> Self {
        Self {
            floats,
            data: PageBuf::zeroed(buffers * floats),
            tags: PageBuf::zeroed(buffers),
            encrypted: vec![false; buffers],
        }
    }

    pub fn lock(&mut self) -> std::io::Result<()> {
        let locked = self.data.lock().and_then(|()| self.tags.lock());
        if locked.is_err() {
            self.data.unlock();
            self.tags.unlock();
        }
        locked
    }

    fn range(&self, b: u32) -> std::ops::Range<usize> {
        b as usize * self.floats..(b as usize + 1) * self.floats
    }

    /// Bytes one buffer takes: its data, its tag and its encrypted flag.
    pub fn buffer_bytes(&self) -> usize {
        self.floats * 4 + 4 + 1
    }

    /// The state at `len` held by buffer `b`. Panics unless the buffer is plaintext
    /// holding exactly that boundary's state.
    pub fn read(&self, b: u32, len: u32) -> &[f32] {
        assert!(
            !self.encrypted[b as usize],
            "state buffer {b}: read while encrypted"
        );
        assert_eq!(
            self.tags[b as usize],
            len + 1,
            "state buffer {b}: holds the state at {} (or none), read as the state at {len}",
            self.tags[b as usize].wrapping_sub(1)
        );
        &self.data[self.range(b)]
    }

    /// Stores the state at `len` into buffer `b`, its floats written by `fill`.
    pub fn write(&mut self, b: u32, len: u32, fill: impl FnOnce(&mut [f32])) {
        let r = self.range(b);
        fill(&mut self.data[r]);
        self.tags[b as usize] = len + 1;
    }

    /// The position whose state buffer `b` holds in plaintext, if it holds one.
    pub fn holds(&self, b: u32) -> Option<u32> {
        let tag = self.tags[b as usize];
        (tag != 0 && !self.encrypted[b as usize]).then(|| tag - 1)
    }

    /// Whether buffer `b` holds nothing: zero bytes, and not encrypted.
    pub fn is_zero(&self, b: u32) -> bool {
        !self.encrypted[b as usize]
            && self.tags[b as usize] == 0
            && self.data[self.range(b)].iter().all(|x| x.to_bits() == 0)
    }

    pub fn is_encrypted(&self, b: u32) -> bool {
        self.encrypted[b as usize]
    }

    pub fn zero(&mut self, b: u32) {
        let r = self.range(b);
        self.data[r].fill(0.0);
        self.tags[b as usize] = 0;
        self.encrypted[b as usize] = false;
    }

    /// Encrypts (`encrypt`) or decrypts buffer `b` in place: one keystream XOR over its
    /// image. Panics on encrypting an encrypted buffer or decrypting a plaintext one.
    pub fn crypt(&mut self, b: u32, key: &KvKey, nonce: &KvNonce, encrypt: bool) {
        assert_ne!(
            self.encrypted[b as usize],
            encrypt,
            "state buffer {b}: {} twice",
            if encrypt { "encrypted" } else { "decrypted" }
        );
        self.encrypted[b as usize] = encrypt;
        let mut ks = KvKeystream::new(key, nonce);
        let r = self.range(b);
        let data = &mut self.data[r];
        ks.range(data.len(), |i, k| {
            data[i] = f32::from_bits(data[i].to_bits() ^ k)
        });
        let tag = &mut self.tags[b as usize];
        ks.range(1, |_, k| *tag ^= k);
    }

    /// Copies buffer `src` of `from` over buffer `dst` of `to`: data, tag and the
    /// encrypted flag.
    pub fn transfer(from: &StatePool, src: u32, to: &mut StatePool, dst: u32) {
        assert_eq!(
            from.floats, to.floats,
            "transfer between pools of one layout"
        );
        let (s, d) = (from.range(src), to.range(dst));
        to.data[d].copy_from_slice(&from.data[s]);
        to.tags[dst as usize] = from.tags[src as usize];
        to.encrypted[dst as usize] = from.encrypted[src as usize];
    }

    /// The buffer's image as words, in [`StatePool::crypt`]'s order (tests).
    pub fn image(&self, b: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self.data[self.range(b)]
            .iter()
            .map(|x| x.to_bits())
            .collect();
        out.push(self.tags[b as usize]);
        out
    }
}

/// One slot's state between steps: its base and its tail.
#[derive(Debug)]
pub(crate) struct SlotTail {
    per: usize,
    capacity: usize,
    /// `(buffer, base_len)`, once a row named it.
    pub base: Option<(u32, u32)>,
    /// Positions held, from the base on.
    len: usize,
    data: PageBuf<f32>,
    /// Per entry, its position plus one.
    tags: PageBuf<u32>,
}

impl SlotTail {
    pub fn new(per: usize, capacity: usize) -> Self {
        Self {
            per,
            capacity,
            base: None,
            len: 0,
            data: PageBuf::zeroed(capacity * per),
            tags: PageBuf::zeroed(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// The entry for `pos`, which must be held.
    pub fn entry(&self, pos: u32) -> &[f32] {
        let (_, base_len) = self.base.expect("a slot with a base");
        let i = (pos - base_len) as usize;
        assert!(i < self.len, "the tail does not reach position {pos}");
        assert_eq!(
            self.tags[i],
            pos + 1,
            "tail entry {i} holds another position"
        );
        &self.data[i * self.per..(i + 1) * self.per]
    }

    /// Replaces the slot's base and tail: `entries` positions from `base_len` on, entry
    /// `i`'s floats written by `fill(i, ..)`. Panics past the capacity: the host keeps a
    /// slot's tail within it.
    pub fn set(
        &mut self,
        base: (u32, u32),
        entries: usize,
        mut fill: impl FnMut(usize, &mut [f32]),
    ) {
        assert!(
            entries <= self.capacity,
            "a tail of {entries} positions past {}, more than {}",
            base.1,
            self.capacity
        );
        self.data.fill(0.0);
        self.tags.fill(0);
        for i in 0..entries {
            fill(i, &mut self.data[i * self.per..(i + 1) * self.per]);
            self.tags[i] = base.1 + i as u32 + 1;
        }
        self.base = Some(base);
        self.len = entries;
    }

    pub fn reset(&mut self) {
        self.data.fill(0.0);
        self.tags.fill(0);
        self.base = None;
        self.len = 0;
    }

    pub fn is_zero(&self) -> bool {
        self.base.is_none()
            && self.len == 0
            && self.data.iter().all(|x| x.to_bits() == 0)
            && self.tags.iter().all(|&t| t == 0)
    }
}
