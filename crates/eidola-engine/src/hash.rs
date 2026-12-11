//! The prefix-cache block-hash chain.
//!
//! ```text
//! hash(0) = SHA-256("eidola/kv-block/v1" ‖ 0x00 ‖ salt[32]   ‖ n:u32le ‖ tokens:u32le*)
//! hash(i) = SHA-256("eidola/kv-block/v1" ‖ 0x01 ‖ hash(i-1)  ‖ n:u32le ‖ tokens:u32le*)
//! ```
//!
//! The salt enters block 0 only; every later block chains its parent, so every block of a
//! sequence is salted. Only full blocks are hashed.
//!
//! A sequence with a method map ([`crate::span`]) hashes each block with its positions'
//! methods too, under their own tags:
//!
//! ```text
//! hash(0) = SHA-256("eidola/kv-block/v1" ‖ 0x02 ‖ salt[32]   ‖ n:u32le ‖ tokens:u32le* ‖ mask)
//! hash(i) = SHA-256("eidola/kv-block/v1" ‖ 0x03 ‖ hash(i-1)  ‖ n:u32le ‖ tokens:u32le* ‖ mask)
//! ```
//!
//! `mask` is the block's [`MethodMap::mask`]: `⌈n / 8⌉` bytes.

use sha2::{Digest, Sha256};

use crate::kv_cipher::KvNonce;
use crate::secret::EngineSalt;
use crate::span::MethodMap;

const DOMAIN: &[u8] = b"eidola/kv-block/v1";

/// Domain label of the nonce an idle block is encrypted under.
const NONCE_DOMAIN: &[u8] = b"eidola/kv-nonce/v1";

/// Domain label of the nonce of a block whose bytes are not a function of its hash.
const ATTACHED_NONCE_DOMAIN: &[u8] = b"eidola/kv-nonce-attached/v1";

/// A block hash. It is an opaque but stable linkage tag for a (salt, prefix) pair: two
/// equal hashes mean "same salt and same tokens up to here", and nothing about the tokens
/// can be recovered from it. `Debug` is redacted, it has no `Display`, serialization or
/// byte accessor, and nothing outside this crate sees it.
///
/// It is not a secret and is not scrubbed. Hashes are `Copy` values held in growable
/// collections (the prefix-cache map's keys, each sequence's chain), and a rehash or
/// reallocation leaves earlier copies in freed memory that no type can reach, so zeroing
/// "every copy" could not be promised honestly. What bounds its exposure instead: it never
/// leaves the process, the process memory lives inside the encrypted confidential VM, and
/// it links only to a salt that is itself per-boot (or per-request for private requests).
/// The retention promises (TTL, zero on free) are about KV contents, not these tags.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash([u8; 32]);

impl std::fmt::Debug for BlockHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BlockHash(<redacted>)")
    }
}

impl BlockHash {
    /// Hash of block 0 of a sequence under `salt`.
    pub fn root(salt: &EngineSalt, tokens: &[u32]) -> Self {
        Self::digest(0, salt.expose(), tokens)
    }

    /// Hash of the block following `parent`.
    pub fn child(parent: &BlockHash, tokens: &[u32]) -> Self {
        Self::digest(1, &parent.0, tokens)
    }

    /// The nonce group `group`'s block at this hash is encrypted under while idle:
    /// `SHA-256("eidola/kv-nonce/v1" ‖ hash ‖ group:u32le)`, its first 12 bytes. One per
    /// sealed block of a lineage, so the same plaintext always meets the same nonce
    /// (`crate::kv_cipher` gives the argument).
    pub fn kv_nonce(&self, group: u32) -> KvNonce {
        let mut h = Sha256::new();
        h.update(NONCE_DOMAIN);
        h.update(self.0);
        h.update(group.to_le_bytes());
        let d = h.finalize();
        let mut n = [0u8; 12];
        n.copy_from_slice(&d[..12]);
        KvNonce::from_bytes(n)
    }

    /// The nonce of a block whose bytes depend on more than the tokens it covers (a
    /// group with [`crate::spec::Coverage::Chain`]), for one attachment to a cache entry:
    /// `SHA-256("eidola/kv-nonce-attached/v1" ‖ hash ‖ group:u32le ‖ attachment:u64le)`,
    /// its first 12 bytes. `attachment` is unique in the process, so no two attachments
    /// share a nonce, and a block is immutable while attached.
    pub fn kv_nonce_attached(&self, group: u32, attachment: u64) -> KvNonce {
        let mut h = Sha256::new();
        h.update(ATTACHED_NONCE_DOMAIN);
        h.update(self.0);
        h.update(group.to_le_bytes());
        h.update(attachment.to_le_bytes());
        let d = h.finalize();
        let mut n = [0u8; 12];
        n.copy_from_slice(&d[..12]);
        KvNonce::from_bytes(n)
    }

    /// Hash of block 0 of a sequence under `salt` whose positions' methods are `mask`.
    pub fn root_with_methods(salt: &EngineSalt, tokens: &[u32], mask: &[u8]) -> Self {
        Self::digest_with(2, salt.expose(), tokens, mask)
    }

    /// Hash of the block following `parent` whose positions' methods are `mask`.
    pub fn child_with_methods(parent: &BlockHash, tokens: &[u32], mask: &[u8]) -> Self {
        Self::digest_with(3, &parent.0, tokens, mask)
    }

    fn digest(tag: u8, prev: &[u8; 32], tokens: &[u32]) -> Self {
        Self::digest_with(tag, prev, tokens, &[])
    }

    fn digest_with(tag: u8, prev: &[u8; 32], tokens: &[u32], mask: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(DOMAIN);
        h.update([tag]);
        h.update(prev);
        h.update((tokens.len() as u32).to_le_bytes());
        for t in tokens {
            h.update(t.to_le_bytes());
        }
        h.update(mask);
        let mut out = [0u8; 32];
        out.copy_from_slice(&h.finalize());
        BlockHash(out)
    }
}

/// Hashes of every full block of `tokens`, appended to `out` starting after the
/// `out.len()` blocks already present (which must be the chain for the same salt/prefix).
pub fn extend_chain(
    salt: &EngineSalt,
    tokens: &[u32],
    block_size: usize,
    out: &mut Vec<BlockHash>,
) {
    let full = tokens.len() / block_size;
    for i in out.len()..full {
        let blk = &tokens[i * block_size..(i + 1) * block_size];
        let h = match i {
            0 => BlockHash::root(salt, blk),
            _ => BlockHash::child(&out[i - 1], blk),
        };
        out.push(h);
    }
}

/// [`extend_chain`] for a sequence with a method map: each block hashed with its positions'
/// methods. Without one, exactly [`extend_chain`].
pub fn extend_chain_with(
    salt: &EngineSalt,
    tokens: &[u32],
    block_size: usize,
    methods: Option<&MethodMap>,
    out: &mut Vec<BlockHash>,
) {
    let Some(map) = methods else {
        return extend_chain(salt, tokens, block_size, out);
    };
    let full = tokens.len() / block_size;
    for i in out.len()..full {
        let blk = &tokens[i * block_size..(i + 1) * block_size];
        let mask = map.mask((i * block_size) as u32, block_size as u32);
        let h = match i {
            0 => BlockHash::root_with_methods(salt, blk, &mask),
            _ => BlockHash::child_with_methods(&out[i - 1], blk, &mask),
        };
        out.push(h);
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)] // span lists of one span
mod tests {
    use super::*;

    #[test]
    fn salt_reaches_every_block() {
        let a = EngineSalt::from_bytes([1; 32]);
        let b = EngineSalt::from_bytes([2; 32]);
        let toks: Vec<u32> = (0..64).collect();
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        extend_chain(&a, &toks, 16, &mut ca);
        extend_chain(&b, &toks, 16, &mut cb);
        assert_eq!(ca.len(), 4);
        for (x, y) in ca.iter().zip(&cb) {
            assert_ne!(x, y);
        }
    }

    #[test]
    fn chain_is_incremental_and_prefix_stable() {
        let s = EngineSalt::from_bytes([5; 32]);
        let toks: Vec<u32> = (0..50).collect();
        let mut whole = Vec::new();
        extend_chain(&s, &toks, 16, &mut whole);
        let mut inc = Vec::new();
        extend_chain(&s, &toks[..20], 16, &mut inc);
        extend_chain(&s, &toks, 16, &mut inc);
        assert_eq!(whole, inc);
        let mut other = Vec::new();
        let mut toks2 = toks.clone();
        toks2[40] = 999;
        extend_chain(&s, &toks2, 16, &mut other);
        assert_eq!(whole[..2], other[..2]);
        assert_ne!(whole[2], other[2]);
    }

    #[test]
    fn nonces_differ_by_block_and_group_and_are_stable() {
        let s = EngineSalt::from_bytes([5; 32]);
        let toks: Vec<u32> = (0..64).collect();
        let mut chain = Vec::new();
        extend_chain(&s, &toks, 16, &mut chain);
        let mut seen = std::collections::HashSet::new();
        for h in &chain {
            for g in 0..3 {
                assert!(seen.insert(h.kv_nonce(g)));
                assert_eq!(h.kv_nonce(g), h.kv_nonce(g));
            }
        }
    }

    #[test]
    fn methods_reach_the_hash_only_with_a_map() {
        let s = EngineSalt::from_bytes([5; 32]);
        let toks: Vec<u32> = (0..64).collect();
        let mut plain = Vec::new();
        extend_chain(&s, &toks, 16, &mut plain);
        let mut none = Vec::new();
        extend_chain_with(&s, &toks, 16, None, &mut none);
        assert_eq!(plain, none);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        extend_chain_with(
            &s,
            &toks,
            16,
            Some(&MethodMap::new(16, 16, 64, &[])),
            &mut a,
        );
        extend_chain_with(
            &s,
            &toks,
            16,
            Some(&MethodMap::new(16, 16, 64, &[20..30])),
            &mut b,
        );
        // Unmarked chunked blocks still differ from plain ones; a method change from block
        // 1 on leaves block 0 alone.
        assert!(a.iter().zip(&plain).all(|(x, y)| x != y));
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn debug_is_redacted() {
        let h = BlockHash::root(&EngineSalt::from_bytes([0; 32]), &[1, 2]);
        assert_eq!(format!("{h:?}"), "BlockHash(<redacted>)");
    }
}
