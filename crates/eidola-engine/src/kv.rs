//! Paged KV manager: physical block pools per KV group, per-sequence block tables, and the
//! salted prefix cache with idle-TTL, max-age, LRU eviction and zero-on-free.
//!
//! # Memory model
//!
//! Every KV group has its own pool of physical blocks (ids `1..num_blocks`; 0 is the null
//! block). A block is reference counted: each sequence that maps it holds one reference and
//! the prefix cache holds one per entry that records it. When the count reaches zero the
//! block returns to the free list **and a [`Maintenance::Zero`] is queued for it**, so a
//! free block never holds data from a previous owner once the next step's maintenance has
//! run. Blocks on the free list are therefore always zero (or about to be, in the pending
//! maintenance), whether they were freed by a finishing sequence, a sliding window, a
//! speculative rollback, or cache eviction.
//!
//! # Sliding-window groups
//!
//! Sliding-window groups are paged exactly like full-attention groups: a sequence's
//! logical block `i` maps to a physical block in every group. As a sequence advances, a
//! sliding-window block whose positions are all outside the window of the sequence's
//! newest *sealed* block boundary is unmapped and released (it is never read again).
//! Keeping the window behind the sealed boundary rather than the newest position costs at
//! most one extra block per group and means the window for the boundary a later request
//! would resume from is always still present at release.
//!
//! # Prefix cache
//!
//! Full blocks are sealed into the cache under the salted SHA-256 chain of
//! [`crate::hash`]. A cache entry always holds its full-attention blocks. Sliding-window
//! blocks are attached to entries only where they complete the window of a *hit point*,
//! a boundary a later request under the same salt resumes from. A keyed sequence retains
//! the window at three such points, and at a fourth if its request names one:
//!
//! - **branch**: the boundary where its chain left the cached trie at admission (the
//!   deepest boundary whose blocks were cached, if their window was not). A request that
//!   shares a prefix with an earlier one and then diverges finds the earlier one's
//!   full-attention blocks but no window there; it recomputes the prefix, and the window
//!   it computes at the divergence is kept, so every later request that shares the prefix
//!   and diverges anywhere after it hits there;
//! - **regeneration**: the last full block of its prompt before the final token;
//! - **continuation**: its last sealed boundary, where a continuation of the
//!   conversation resumes;
//! - **held**: the boundary its request says a later one will resume from
//!   ([`KvManager::hold_point`]), where that lies behind its own points: a turn after a
//!   tool loop goes back to the prompt the loop began with, and one after a continued
//!   answer may go back to the prompt that asked for it.
//!
//! The held point's window is usually cached already and only kept. The branch and
//! regeneration windows, and a held one computed again, are attached as soon as the
//! boundary is sealed (before the window slides past it), so requests that arrive while
//! the sequence is still running can hit them; the continuation's is attached at release.
//! A lookup accepts a hit of `m` blocks only if every full-attention block `0..m` is
//! cached and every sliding-window group has its blocks covering
//! `[first_visible(m * block_size), m * block_size)` attached. Hits are therefore always
//! correct, and windows are retained only where they can be used: at most
//! `ceil((window - 1) / block_size) + 1` blocks per sliding group per point, four points
//! per sequence.
//!
//! Entries form a tree (each chains its parent). Eviction under pressure takes the least
//! recently used unreferenced leaf, then cascades to ancestors that became unreferenced
//! leaves and are not valid hit points themselves. Expiry: an unreferenced entry idle for
//! `idle_ttl_ms`, or any entry older than `max_age_ms`, is removed together with its
//! subtree, both by [`KvManager::sweep`] and lazily by any lookup that walks into it. An
//! in-use entry past its max age is detached (no further hits); its blocks are freed and
//! zeroed when the last sequence using them releases.
//!
//! A conversation leaves points behind: once a later turn's point is retained, its next
//! turn resumes from there, and only an edit or a retry of an older message would use the
//! windows before it. Those window blocks are *superseded* (`KvManager::supersede`). They
//! stay, and still serve such a request, while there is room; when a sliding-window group
//! has no free block they are taken back first, the longest superseded first, before any
//! entry is evicted or demoted. Otherwise the windows of a running conversation's past
//! turns would outlive the one point an idle conversation is about to resume from. The
//! window of a point where the cached chain branches is never superseded (many
//! conversations may resume there), and a hit at a superseded point makes its window
//! current again. With a host tier a superseded block moves there while that has a free
//! block, and is dropped otherwise; in the host tier superseded blocks likewise go before
//! any entry. Where the device has no room for a longer hit, a request falls back to an
//! older point, and then a window kept on the host saves it from starting over.
//!
//! When nothing unreferenced is left to evict and a sliding-window group still has no
//! free block, an idle window block is taken back from the entry holding it, even one a
//! running sequence's chain keeps (`KvManager::strip_window`): a sequence never reads
//! the windows of points behind its own. So the window blocks a group cannot give back
//! are exactly those running sequences map, and a sliding pool need only hold every
//! running sequence's live window and a step's new blocks, not whole sequences.
//!
//! Sequences admitted with `retain = false` (no client cache key; a fresh random salt)
//! still seal blocks, so a preempted sequence can resume from its own KV, but every entry
//! they created is purged when they finish.
//!
//! # Idle blocks are encrypted
//!
//! A block that a cache entry holds and no sequence maps is *idle*, and is kept encrypted
//! under its lineage's [`KvKey`] ([`crate::kv_cipher`]). Every block is either free (zero,
//! or a zero queued), mapped by at least one sequence (plaintext), or idle (ciphertext),
//! and the host tracks which; a block moves between mapped and idle only through a
//! sequence, which holds its lineage's key:
//!
//! - when the last sequence mapping a held block lets go of it (finish, preemption, or its
//!   window sliding past a retained point), a [`Maintenance::Encrypt`] is queued;
//! - when a sequence maps an idle block (a prefix-cache hit), a [`Maintenance::Decrypt`]
//!   is queued, so concurrent sequences of one lineage share plaintext while any of them
//!   runs;
//! - a block whose entry is evicted or expires while idle is zeroed like any other freed
//!   block, and one whose entry is detached while in use is zeroed when its last user
//!   releases it, never encrypted and kept.
//!
//! Every lineage's blocks are covered alike, whatever the group: full-attention blocks,
//! sliding-window blocks attached at branch, regeneration and continuation points, and the
//! drafter group's blocks with their boundary taps. Requests without a client key get a
//! fresh random key, so even their blocks held across a preemption are ciphertext.
//!
//! Queued encryptions and decryptions are kept per block until the next
//! [`KvManager::take_pending`], so a block is named in at most one of them per step: an
//! encrypt and a decrypt of the same block cancel, and a zero cancels either. Each holds
//! an index into the step's keys, which are copies of the sequences' own and are dropped
//! (zeroed) with the step.
//!
//! # Host tier
//!
//! When the executor keeps a host tier ([`ModelSpec::has_host_tier`]: a second, larger
//! pool per group in the confidential VM's own memory), an idle entry evicted from the
//! device pools under pressure is **demoted** instead of dropped: its blocks are copied,
//! as the ciphertext they already are, into host blocks ([`Maintenance::Demote`]), and its
//! device blocks are freed and zeroed like any other. Each slot of an entry holds its
//! block on the device or on the host, never both. A prefix-cache hit on a demoted block
//! **promotes** it: a fresh device block is allocated, the ciphertext is copied back
//! ([`Maintenance::Promote`]) and the host block is freed; the decryption that mapping
//! the block queues then runs after the copy, so nothing on the host ever holds plaintext
//! or a key. Only the blocks a hit maps are promoted (a sliding group's window, every
//! full-attention block); the rest stay on the host.
//!
//! - **What is promoted**: admission first decides, without changing anything, the longest
//!   hit whose demoted blocks the device can take back (counting per pool the free blocks
//!   and those reclaiming could free, the hit's own chain excepted), and promotes exactly
//!   that hit's blocks. A lookup reports the same hit, so a request refused for a short
//!   one, or a hit shortened for room, promotes, evicts and demotes nothing in vain.
//! - **What is demoted**: under device pressure in a group, the least recently used
//!   unreferenced entry holding a device block of that group whose blocks are all
//!   encrypted on the device when the step begins (no encryption or decryption queued, no
//!   promotion landing in them). Any unreferenced entry qualifies, leaf or not: it stays
//!   in the tree, only its bytes move.
//! - **Host pressure**: a host block is taken from the free list, else the least recently
//!   used unreferenced entry holding a host block of that group is dropped (a leaf first,
//!   with the eviction cascade; otherwise with its subtree), its host blocks zeroed. If
//!   the host tier cannot take an entry, the device falls back to dropping one.
//! - **Retention is the same.** Expiry (idle TTL, max age), sweeps and purges remove an
//!   entry wherever its blocks are, and every host block an entry stops holding gets a
//!   [`Maintenance::ZeroHost`]. A host block freed by a promotion stays out of the free
//!   list until the step that zeroes it has been taken (the promotion reads it later in
//!   that step); one freed by a drop may be reused at once by a demotion, which
//!   overwrites every byte of it, and then its zero is cancelled.
//!
//! A step's maintenance is ordered so each of these sees the right bytes: demotions
//! first (they read blocks encrypted by earlier steps), then zeros and slot resets, then
//! promotions (into blocks zeroed above), then encryptions and decryptions (a promoted
//! block's decryption after its copy), then host zeros (after the promotions that read
//! those blocks).
//!
//! # Recurrent state
//!
//! A model with recurrent state ([`ModelSpec::state`]) has one more pool, at index
//! [`ModelSpec::state_pool`], of state buffers, each holding the state at one block
//! boundary. Its buffers go through the same reference counts, holders, zeros,
//! encryption, demotion and promotion as blocks, by the same code; what differs is when
//! they are allocated and what holds them.
//!
//! - **A base per sequence.** A running sequence maps one buffer, its base: the state at
//!   its last stored boundary (none, the zero state, before its first). Each row stores
//!   the state at the last boundary its host tokens reach, which becomes the next base:
//!   in place when nothing else holds the base, else in a fresh buffer. A row's drafts
//!   never reach a stored state; the executor keeps their inputs and the next row folds
//!   the accepted ones ([`crate::executor`] → *Recurrent state*).
//! - **Snapshots at retention points.** An entry holds at most one buffer: the state at
//!   the boundary that ends its block. A sequence leaves one at its branch and
//!   regeneration points, written by the row that crosses them and attached when they are
//!   sealed, and one at its continuation point when it is released: its base as it is, or
//!   a state saved from its slot ([`Maintenance::SaveState`]) when accepted drafts crossed
//!   that boundary after the base was stored. A hit of `m` blocks additionally requires
//!   entry `m - 1` to hold a snapshot, which becomes the sequence's base; the KV of a
//!   longer match is recomputed.
//! - **Reclaiming.** Under pressure on the state pool the idle snapshots no current point
//!   or branch needs go first (the points windows are kept for, above): to a free host
//!   buffer if there is one, and never in place of another host snapshot. After them the
//!   least recently used idle snapshot is demoted to the host tier (when it is ciphertext
//!   with nothing queued) or taken back from its entry and zeroed; the entry stays, its
//!   point no longer a hit. So a pool of two buffers for each idle conversation (its last
//!   request's regeneration and continuation points) and four for each running one, and
//!   one more for either where its last request named a point to hold, past the pad,
//!   keeps every conversation's snapshots however long the others go on. An answer
//!   continued again and again needs no more than that as long as each continuation names
//!   the same point; one that names none gives up nothing behind it, and adds one.
//!   Within either kind, snapshots are ordered by when they were last attached, resumed
//!   from, named by an admitted request as its point to hold, or released by the sequence
//!   that left them, then by retention point: branch
//!   first, continuation next, regeneration (where a client's declared prefix rests) last. A
//!   snapshot a waiting request's hit would resume from is *awaited* ([`KvManager::await_snapshot`])
//!   and reclaimed after every other: under a backlog the snapshot a queued request will
//!   resume from is the least recently used of all, and taking it turns that request's
//!   hit into a recomputation of its whole prompt. Pressure on a KV
//!   pool demotes an entry's KV blocks alone, or evicts entries (their snapshots with
//!   them), as it would without a state; pressure on the state's host tier zeroes a host
//!   snapshot, chosen in the same order. No entry is evicted to make room for a state.
//! - **Nonces.** A snapshot is handed to its entry rather than sealed with it, so its
//!   nonce comes from its attachment, as a chain-covered block's does; within one
//!   attachment the buffer is never written.
//! - **Chunked spans.** With a chunk grid ([`crate::span`]) a sequence's cache keys carry
//!   its positions' methods, a hit resumes only from a boundary legal under the
//!   requester's own map (a chunked span's end is not a state of a request whose span runs
//!   on), and branch and regeneration points are the last legal boundaries at or before
//!   where they would be: the same number of snapshots, at most `grid - 1` positions
//!   earlier. Rows end a chunked run only at legal boundaries, so every base, write and
//!   continuation point is one.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::executor::{Maintenance, Slot, StateRow, TableUpdate};
use crate::hash::{BlockHash, extend_chain_with};
use crate::kv_cipher::KvNonce;
use crate::secret::{KvKey, Lineage};
use crate::span::MethodMap;
use crate::spec::{AttentionKind, Coverage, ModelSpec, NULL_BLOCK, NULL_STATE};

/// Milliseconds on a monotonic clock supplied by the caller.
pub type Millis = u64;

/// Engine-side identifier of a sequence.
pub type SeqId = u64;

/// Prefix-cache lifetime policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachePolicy {
    /// Whether finished sequences' blocks are kept for reuse at all.
    pub enabled: bool,
    /// An unreferenced entry is evicted this long after its last use.
    pub idle_ttl_ms: Millis,
    /// Every entry is evicted (or detached, if in use) this long after it was created.
    pub max_age_ms: Millis,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            idle_ttl_ms: 15 * 60 * 1000,
            max_age_ms: 2 * 60 * 60 * 1000,
        }
    }
}

/// How a sequence leaves the running set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// Finished or cancelled: retain windows if the sequence is keyed, purge its entries if
    /// it is not.
    Finish,
    /// Preempted (or admission rolled back): retain windows so the resume can hit them.
    Preempt,
}

#[derive(Debug)]
struct Pool {
    free: Vec<u32>,
    refs: Vec<u32>,
    /// The cache entry holding each block, or [`NO_ENTRY`]. At most one entry holds a
    /// block (it covers one logical index of one chain).
    holder: Vec<EntryId>,
    /// Whether each block is encrypted once the queued maintenance has run: exactly the
    /// idle blocks (held by an entry, mapped by no sequence).
    encrypted: Vec<bool>,
    /// Blocks a queued promotion writes: their device bytes are not the entry's until the
    /// next step has run, so they cannot be demoted before then.
    landing: Vec<bool>,
}

impl Pool {
    fn new(num_blocks: u32) -> Self {
        // Pop from the end: hand out low ids first (purely cosmetic).
        let free = (1..num_blocks).rev().collect();
        Self {
            free,
            refs: vec![0; num_blocks as usize],
            holder: vec![NO_ENTRY; num_blocks as usize],
            encrypted: vec![false; num_blocks as usize],
            landing: vec![false; num_blocks as usize],
        }
    }

    /// Held by an entry and mapped by no sequence.
    fn idle(&self, b: u32) -> bool {
        let b = b as usize;
        self.holder[b] != NO_ENTRY && self.refs[b] == 1
    }
}

/// A group's host-tier pool. A host block is held by at most one entry and by nothing
/// else (sequences only ever map device blocks), so it needs no reference count.
#[derive(Debug)]
struct HostPool {
    /// Unheld blocks a demotion may write now: zero, or with a zero queued that a
    /// demotion into them cancels.
    free: Vec<u32>,
    /// Unheld blocks a queued promotion still reads: they rejoin `free` when the step
    /// that zeroes them is taken.
    quarantine: Vec<u32>,
    holder: Vec<EntryId>,
}

impl HostPool {
    fn new(host_blocks: u32) -> Self {
        Self {
            free: (1..host_blocks).rev().collect(),
            quarantine: Vec::new(),
            holder: vec![NO_ENTRY; host_blocks as usize],
        }
    }
}

/// One pool's blocks by what holds them, at one moment (a count, content-free).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolUsage {
    /// Blocks on the device, the null block not counted.
    pub total: u64,
    /// Blocks a sequence maps.
    pub in_use: u64,
    /// Blocks a cache entry holds that no sequence maps.
    pub idle: u64,
    /// Blocks in the host tier, the null block not counted; zero without one.
    pub host_total: u64,
    /// Host-tier blocks an entry holds, or that a queued promotion still reads.
    pub host_used: u64,
}

/// Content-free host-tier counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierStats {
    /// Entries demoted from the device pools to the host tier.
    pub demoted_entries: u64,
    /// Blocks demoted.
    pub demoted_blocks: u64,
    /// Blocks promoted back to the device for a hit.
    pub promoted_blocks: u64,
    /// Entries dropped (with what their removal cascades to), and superseded window
    /// blocks taken back, to make room in the host tier.
    pub host_drops: u64,
    /// Device-pressure evictions that dropped an entry because none could be demoted.
    pub device_drops: u64,
}

type EntryId = u64;

/// Hashes the keys of the cache's own maps: entry ids (a counter) and block hashes
/// (digests under a salt no client knows), so no request can aim keys at one bucket and
/// a flood-resistant hash buys nothing. A multiply-rotate over the key's words.
#[derive(Clone, Copy, Default)]
struct OwnKeys;

impl std::hash::BuildHasher for OwnKeys {
    type Hasher = OwnHasher;

    fn build_hasher(&self) -> OwnHasher {
        OwnHasher(0)
    }
}

struct OwnHasher(u64);

impl std::hash::Hasher for OwnHasher {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// [`Pool::holder`] of a block no entry holds (entry ids start at 1).
const NO_ENTRY: EntryId = 0;

/// A queued encryption or decryption of one block.
#[derive(Clone, Copy, Debug)]
struct PendingCrypt {
    encrypt: bool,
    key: u32,
    nonce: KvNonce,
}

/// What [`KvManager::take_pending`] hands to the next step.
#[derive(Debug, Default)]
pub struct PendingWork {
    /// Maintenance, in order: zeros and slot resets as queued, then the
    /// encryptions and decryptions (each naming a block no other operation here names).
    pub maintenance: Vec<Maintenance>,
    /// Table updates, in order.
    pub table_updates: Vec<TableUpdate>,
    /// The keys the encryptions and decryptions name, by index.
    pub kv_keys: Vec<KvKey>,
}

#[derive(Debug)]
struct Entry {
    hash: BlockHash,
    parent: Option<EntryId>,
    depth: u32,
    children: Vec<EntryId>,
    users: u32,
    /// Device block per group, or [`NULL_BLOCK`].
    blocks: Vec<u32>,
    /// Host-tier block per group, or [`NULL_BLOCK`]; never set where `blocks` is.
    host: Vec<u32>,
    created: Millis,
    last_used: Millis,
    lru_key: Option<(Millis, EntryId)>,
    /// The key the entry is indexed under in the host tier's per-group sets, while it is
    /// unreferenced.
    tier_key: Option<Millis>,
    /// Per group, for a chain-covered block the entry holds: the position from which the
    /// block is valid at every chain layer.
    valid_from: Vec<u32>,
    /// Per group, for a chain-covered block the entry holds: the attachment its nonce is
    /// derived from (unique in the manager's life); 0 where the entry holds none.
    attachment: Vec<u64>,
    /// Transient protections ([`KvManager::protect`]) on the entry: while non-zero, no
    /// window block is taken from it to make room ([`KvManager::strip_window`]).
    shield: u32,
    /// Per group, when the window block the entry holds was superseded, as a position in
    /// the order of [`KvManager::next_mark`]; 0 while a point still needs it, or where the
    /// entry holds none.
    superseded: Vec<u64>,
    /// Whether a sequence resumed from or retained the boundary that ends the entry's
    /// block, and none has since retained a later one in its place.
    point: bool,
    /// When the entry's state snapshot was last attached, resumed from, or released by
    /// the sequence that attached it: what snapshots are reclaimed by.
    state_used: Millis,
    /// Which retention point the snapshot is ([`RANK_BRANCH`] and the others): the order
    /// among snapshots last used at the same time.
    state_rank: u8,
    /// Waiting requests whose hit would resume from the entry's snapshot
    /// ([`KvManager::await_snapshot`]): while non-zero it is reclaimed after every
    /// snapshot that is not awaited.
    awaited: u32,
}

/// A waiting request's claim on the snapshot its hit would resume from, given back with
/// [`KvManager::end_await`] when the request runs or ends.
#[derive(Debug, PartialEq, Eq)]
pub struct AwaitedSnapshot(EntryId);

/// An idle snapshot as it is ordered for reclaiming, the least first: whether a request
/// awaits it, whether a current point needs it ([`KvManager::needed`]), when it was last
/// used, its retention point; then its entry and buffer.
type StateVictim = (bool, bool, Millis, u8, EntryId, u32);

/// A branch point's snapshot, reclaimed first among snapshots last used together.
const RANK_BRANCH: u8 = 0;
/// A continuation point's snapshot.
const RANK_CONTINUATION: u8 = 1;
/// A regeneration point's snapshot, the boundary a client's declared prefix rests on,
/// reclaimed last.
const RANK_REGENERATION: u8 = 2;

impl Entry {
    /// Whether the entry holds group `g`'s block, on the device or the host.
    fn holds(&self, g: usize) -> bool {
        self.blocks[g] != NULL_BLOCK || self.host[g] != NULL_BLOCK
    }
}

#[derive(Debug)]
struct SeqKv {
    slot: Slot,
    lineage: Lineage,
    retain: bool,
    hashes: Vec<BlockHash>,
    entries: Vec<EntryId>,
    chain_broken: bool,
    blocks: Vec<Vec<u32>>,
    computed: u32,
    /// Branch and regeneration points not yet sealed, ascending (block boundaries).
    points: Vec<u32>,
    /// Window blocks this sequence attached to entries at those points, as
    /// `(entry, group, block)`, while it runs (so [`KvManager::unpin`] can take them back).
    attached: Vec<(EntryId, usize, u32)>,
    slide_cursor: Vec<u32>,
    /// The entries on its chain that end at a current point ([`Entry::point`]): those it
    /// found when it was admitted, and its own.
    line: Vec<EntryId>,
    /// The boundary a later request resumes from although this one runs past it
    /// ([`KvManager::hold_point`]), in blocks; 0 for none.
    held: u32,
    /// With a window chain: the position from which every chain layer's KV is valid up
    /// to `computed` (equal to `computed` when none is).
    deep_from: u32,
    /// With a recurrent state: its base, plan and retention.
    state: Option<SeqState>,
    /// With a chunk grid: its method map, which its cache keys carry and its retention
    /// points and hits respect.
    methods: Option<MethodMap>,
}

/// A sequence's recurrent state as the host tracks it.
#[derive(Debug)]
struct SeqState {
    /// The state buffer holding the state at `base_len`, or [`NULL_STATE`] at 0.
    base: u32,
    /// A block boundary, at most `computed`.
    base_len: u32,
    /// The step's planned writes, `(len, buffer)` ascending: reserved by
    /// [`KvManager::reserve_state`], applied by [`KvManager::commit`]. Each holds one
    /// reference of the sequence's (the base's own, for a write in place).
    plan: Vec<(u32, u32)>,
    /// Snapshots it attached at branch and regeneration points, `(entry, buffer,
    /// attachment)`, while it runs: [`KvManager::unpin`] takes back those still in their
    /// device buffer, and a release stamps those the entry still holds, in either tier.
    attached: Vec<(EntryId, u32, u64)>,
    /// Its regeneration point, in blocks.
    regen: u32,
}

/// The window chain's two distances, in positions behind a target.
#[derive(Clone, Copy, Debug)]
struct Chain {
    /// Where the top layer starts.
    top: u32,
    /// Where the bottom layer starts.
    reach: u32,
}

/// What the prefix cache is asked about: a sequence's tokens, under the lineage whose salt
/// keys them and, with a chunk grid, the methods its positions run
/// ([`crate::span`]). A sequence with a method map has cache keys that carry its positions'
/// methods, and resumes only from a boundary legal under its map.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<'a> {
    pub lineage: &'a Lineage,
    pub tokens: &'a [u32],
    pub methods: Option<&'a MethodMap>,
}

impl<'a> Prefix<'a> {
    /// The prefix of a sequence without a method map.
    pub fn plain(lineage: &'a Lineage, tokens: &'a [u32]) -> Self {
        Self {
            lineage,
            tokens,
            methods: None,
        }
    }
}

/// The last boundary at or before block boundary `b` (in blocks) legal under `methods`.
fn legal_block(methods: Option<&MethodMap>, bs: u32, b: u32) -> u32 {
    methods.map_or(b, |m| m.legal_at_or_before(b * bs) / bs)
}

/// The paged KV manager. See the module documentation.
#[derive(Debug)]
pub struct KvManager {
    block_size: u32,
    attention: Vec<AttentionKind>,
    coverage: Vec<Coverage>,
    chain: Option<Chain>,
    /// The next attachment number; never reused.
    next_attachment: u64,
    policy: CachePolicy,
    pools: Vec<Pool>,
    entries: HashMap<EntryId, Entry, OwnKeys>,
    map: HashMap<BlockHash, EntryId, OwnKeys>,
    lru: BTreeSet<(Millis, EntryId)>,
    next_entry: EntryId,
    seqs: HashMap<SeqId, SeqKv>,
    private_entries: HashMap<SeqId, Vec<EntryId>>,
    free_slots: Vec<Slot>,
    pending_maint: Vec<Maintenance>,
    pending_tables: Vec<TableUpdate>,
    pending_crypt: BTreeMap<(u32, u32), PendingCrypt>,
    pending_keys: Vec<KvKey>,
    /// Host-tier pools, one per group; empty when there is no host tier.
    host: Vec<HostPool>,
    /// Per group: unreferenced entries holding a device block of it, by last use.
    dev_lru: Vec<BTreeSet<(Millis, EntryId)>>,
    /// Per group: unreferenced entries holding a host block of it, by last use.
    host_lru: Vec<BTreeSet<(Millis, EntryId)>>,
    /// Per group: the leaves among `dev_lru`'s entries, under the same keys.
    dev_leaf: Vec<BTreeSet<(Millis, EntryId)>>,
    /// Per group: the leaves among `host_lru`'s entries, under the same keys.
    host_leaf: Vec<BTreeSet<(Millis, EntryId)>>,
    pending_demote: Vec<Maintenance>,
    /// Queued promotions: `(group, device block) -> host block`.
    pending_promote: BTreeMap<(u32, u32), u32>,
    pending_host_zero: BTreeSet<(u32, u32)>,
    tier: TierStats,
    /// Window blocks taken from entries that stay, to make room.
    stripped_windows: u64,
    /// The next superseded window block's place in the order they are taken back in.
    next_mark: u64,
    /// Per group: entries holding a superseded, idle device block of it, in that order.
    dev_superseded: Vec<BTreeSet<(u64, EntryId)>>,
    /// Per group: entries holding a superseded host block of it, in that order.
    host_superseded: Vec<BTreeSet<(u64, EntryId)>>,
    /// KV groups: pools `0..kv_groups` are theirs.
    kv_groups: usize,
    /// The state pool's index (`kv_groups`), for a model with recurrent state.
    state: Option<usize>,
    /// State snapshots taken back from their entries to make room.
    stripped_states: u64,
    /// Claims [`KvManager::await_snapshot`] made and [`KvManager::end_await`] has not
    /// taken back, whether or not their entries remain.
    claims: u64,
    /// States stored at release ([`Maintenance::SaveState`]).
    saved_states: u64,
    /// Entries dropped from the device pools to make room without a host tier.
    evictions: u64,
}

impl KvManager {
    /// A manager for `spec`'s groups and slots.
    pub fn new(spec: &ModelSpec, policy: CachePolicy) -> Self {
        Self {
            block_size: spec.block_size,
            attention: spec.kv_groups.iter().map(|g| g.attention).collect(),
            coverage: spec.kv_groups.iter().map(|g| g.coverage).collect(),
            chain: spec.window_chain.map(|_| Chain {
                top: spec.chain_top(),
                reach: spec.chain_reach(),
            }),
            next_attachment: 1,
            policy,
            pools: spec
                .kv_groups
                .iter()
                .map(|g| g.num_blocks)
                .chain(spec.state.as_ref().map(|s| s.num_buffers))
                .map(Pool::new)
                .collect(),
            entries: HashMap::default(),
            map: HashMap::default(),
            lru: BTreeSet::new(),
            next_entry: 1,
            seqs: HashMap::new(),
            private_entries: HashMap::new(),
            free_slots: (0..spec.num_state_slots).rev().collect(),
            pending_maint: Vec::new(),
            pending_tables: Vec::new(),
            pending_crypt: BTreeMap::new(),
            pending_keys: Vec::new(),
            host: if spec.has_host_tier() && policy.enabled {
                spec.kv_groups
                    .iter()
                    .map(|g| g.host_blocks)
                    .chain(spec.state.as_ref().map(|s| s.host_buffers))
                    .map(HostPool::new)
                    .collect()
            } else {
                Vec::new()
            },
            dev_lru: vec![BTreeSet::new(); spec.kv_groups.len()],
            host_lru: vec![BTreeSet::new(); spec.kv_groups.len()],
            dev_leaf: vec![BTreeSet::new(); spec.kv_groups.len()],
            host_leaf: vec![BTreeSet::new(); spec.kv_groups.len()],
            pending_demote: Vec::new(),
            pending_promote: BTreeMap::new(),
            pending_host_zero: BTreeSet::new(),
            tier: TierStats::default(),
            stripped_windows: 0,
            next_mark: 1,
            dev_superseded: vec![BTreeSet::new(); spec.kv_groups.len()],
            host_superseded: vec![BTreeSet::new(); spec.kv_groups.len()],
            kv_groups: spec.kv_groups.len(),
            state: spec.state_pool().map(|p| p as usize),
            stripped_states: 0,
            claims: 0,
            saved_states: 0,
            evictions: 0,
        }
    }

    /// Whether idle entries are demoted to a host tier under device pressure.
    pub fn has_host_tier(&self) -> bool {
        !self.host.is_empty()
    }

    /// Host-tier counters.
    pub fn tier_stats(&self) -> TierStats {
        self.tier
    }

    /// Entries dropped (with what their removal cascades to) from the device pools to
    /// make room, without a host tier. With one, [`TierStats::device_drops`] counts them.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Every pool's blocks by what holds them now: the KV groups' in order, then the
    /// state pool's. Walks every block, so it is for a caller that needs it now and
    /// then, not every step.
    pub fn pool_usage(&self) -> Vec<PoolUsage> {
        self.pools
            .iter()
            .enumerate()
            .map(|(g, pool)| {
                let total = pool.refs.len().saturating_sub(1) as u64;
                let free = pool.free.len() as u64;
                let idle = (1..pool.refs.len() as u32)
                    .filter(|&b| pool.idle(b))
                    .count() as u64;
                let (host_total, host_used) = self.host.get(g).map_or((0, 0), |h| {
                    let total = h.holder.len().saturating_sub(1) as u64;
                    (total, total.saturating_sub(h.free.len() as u64))
                });
                PoolUsage {
                    total,
                    in_use: total.saturating_sub(free).saturating_sub(idle),
                    idle,
                    host_total,
                    host_used,
                }
            })
            .collect()
    }

    /// Window blocks taken from entries that stay, to make room on the device: superseded
    /// ones, and those of entries running sequences' chains keep when no unreferenced
    /// entry was left to evict or demote ([`KvManager::strip_window`]).
    pub fn stripped_windows(&self) -> u64 {
        self.stripped_windows
    }

    /// The cache policy in force.
    pub fn policy(&self) -> CachePolicy {
        self.policy
    }

    /// Takes the maintenance, table updates and keys accumulated since the last call; they
    /// must be handed to the executor, in order, before or with the next step. Only the
    /// keys a queued operation still names are handed on; the rest are dropped here.
    pub fn take_pending(&mut self) -> PendingWork {
        // Demotions read blocks encrypted by earlier steps, before their zeros; promotions
        // write blocks after their zeros and before their decryptions; host zeros come
        // after the promotions that read those host blocks.
        let mut maintenance = std::mem::take(&mut self.pending_demote);
        maintenance.append(&mut self.pending_maint);
        for ((group, block), host) in std::mem::take(&mut self.pending_promote) {
            self.pools[group as usize].landing[block as usize] = false;
            maintenance.push(Maintenance::Promote { group, host, block });
        }
        let keys = std::mem::take(&mut self.pending_keys);
        let mut used: Vec<Option<u32>> = vec![None; keys.len()];
        let mut kv_keys = Vec::new();
        for ((group, block), p) in std::mem::take(&mut self.pending_crypt) {
            let key = *used[p.key as usize].get_or_insert_with(|| {
                kv_keys.push(keys[p.key as usize].clone());
                kv_keys.len() as u32 - 1
            });
            let nonce = p.nonce;
            maintenance.push(if p.encrypt {
                Maintenance::Encrypt {
                    group,
                    block,
                    key,
                    nonce,
                }
            } else {
                Maintenance::Decrypt {
                    group,
                    block,
                    key,
                    nonce,
                }
            });
        }
        for (group, host) in std::mem::take(&mut self.pending_host_zero) {
            maintenance.push(Maintenance::ZeroHost { group, host });
        }
        for pool in &mut self.host {
            pool.free.append(&mut pool.quarantine);
        }
        PendingWork {
            maintenance,
            table_updates: std::mem::take(&mut self.pending_tables),
            kv_keys,
        }
    }

    /// Whether any maintenance (or a key that only a maintenance step drops) is waiting
    /// for the executor.
    pub fn has_pending_maintenance(&self) -> bool {
        !self.pending_maint.is_empty()
            || !self.pending_crypt.is_empty()
            || !self.pending_keys.is_empty()
            || !self.pending_demote.is_empty()
            || !self.pending_promote.is_empty()
            || !self.pending_host_zero.is_empty()
            || self.host.iter().any(|p| !p.quarantine.is_empty())
    }

    /// Idle-KV keys this manager holds: one per live sequence, and those waiting for the
    /// next step's encryptions and decryptions. Zero once every sequence has released and
    /// the pending work has been taken.
    pub fn kv_keys_held(&self) -> usize {
        self.seqs.len() + self.pending_keys.len()
    }

    /// Free blocks in `group` (not counting evictable cache entries).
    pub fn free_blocks(&self, group: usize) -> usize {
        self.pools[group].free.len()
    }

    /// Whether a state slot is available.
    pub fn has_free_slot(&self) -> bool {
        !self.free_slots.is_empty()
    }

    /// Positions of `id` whose KV is written.
    pub fn computed(&self, id: SeqId) -> u32 {
        self.seqs[&id].computed
    }

    /// The state slot of `id`.
    pub fn slot(&self, id: SeqId) -> Slot {
        self.seqs[&id].slot
    }

    /// Admits a sequence: takes a slot, looks up the longest valid prefix-cache hit for
    /// `prefix` (never covering the last token, which must be recomputed to produce
    /// logits), maps the hit blocks, and returns the number of cached positions. `None` if
    /// no slot is free.
    ///
    /// `prompt_len` is the length of the original prompt (it fixes the regeneration hit
    /// point whose window is retained). A keyed sequence (`retain`) whose chain matches
    /// cached blocks beyond its hit also records that boundary as its branch point. Under
    /// a method map, both are the last legal boundaries at or before where they would be.
    ///
    /// Hit blocks that were idle are decrypted (queued) under the lineage's key, which the
    /// sequence holds until it is released.
    pub fn admit(
        &mut self,
        id: SeqId,
        prefix: Prefix,
        retain: bool,
        prompt_len: u32,
        now: Millis,
    ) -> Option<u32> {
        let Prefix {
            lineage,
            tokens,
            methods,
        } = prefix;
        assert!(!tokens.is_empty(), "a sequence needs at least one token");
        assert!(!self.seqs.contains_key(&id), "sequence admitted twice");
        let slot = self.free_slots.pop()?;
        self.reset_slot(slot);
        let groups = self.kv_groups;
        let bs = self.block_size;
        let regen = legal_block(methods, bs, (prompt_len.max(1) - 1) / bs);
        let mut seq = SeqKv {
            slot,
            lineage: lineage.clone(),
            retain,
            hashes: Vec::new(),
            entries: Vec::new(),
            chain_broken: false,
            blocks: vec![Vec::new(); groups],
            computed: 0,
            points: Vec::new(),
            attached: Vec::new(),
            slide_cursor: vec![0; groups],
            line: Vec::new(),
            held: 0,
            deep_from: 0,
            state: self.state.map(|_| SeqState {
                base: NULL_STATE,
                base_len: 0,
                plan: Vec::new(),
                attached: Vec::new(),
                regen,
            }),
            methods: methods.cloned(),
        };

        if self.policy.enabled {
            let (mut hashes, mut chain, expired) = self.match_chain(prefix, Some(now));
            let branch = legal_block(methods, bs, chain.len() as u32);
            // The hit is the one `lookup` reports, decided before anything changes: the
            // longest whose demoted blocks the device can take back. Removing the expired
            // subtree below only frees blocks, so its promotions still fit (the few it
            // frees that reclaiming could not, such as a block a promotion earlier in the
            // step lands in, are not counted: the hit can only come out shorter).
            let covered = self.covered_hit(&chain, methods);
            let mut m = self.mappable_hit(&chain, covered, methods);
            if let Some(eid) = expired {
                self.remove_subtree(eid);
            }
            if let Some(&last) = chain[..m as usize].last() {
                self.retain_point(last);
            }
            if self.has_host_tier()
                && let Some(&deepest) = chain.last()
            {
                // Bring back to the device every demoted block the hit maps. The chain is
                // protected meanwhile, so nothing the promotions evict or demote is part
                // of it.
                self.protect(deepest);
                let promoted = m == 0 || self.promote_hit(&chain, m);
                debug_assert!(promoted, "the device takes back the hit it was counted for");
                if !promoted {
                    // Unreachable while the count is exact; were it not, the hit is
                    // shortened while the device cannot take its blocks.
                    while m > 0 && !self.promote_hit(&chain, m) {
                        m -= 1;
                        while m > 0 && !self.hit_at(&chain, m, methods) {
                            m -= 1;
                        }
                        if let Some(&last) = chain[..m as usize].last() {
                            self.retain_point(last);
                        }
                    }
                }
                self.unprotect(deepest);
            }
            chain.truncate(m as usize);
            hashes.truncate(m as usize);
            for (idx, &eid) in chain.iter().enumerate() {
                let entry = self.entries.get_mut(&eid).expect("chain entry exists");
                entry.users += 1;
                entry.last_used = now;
                if entry.point {
                    seq.line.push(eid);
                }
                let blocks = entry.blocks.clone();
                self.lru_refresh(eid);
                for (g, &cached) in blocks.iter().enumerate().take(groups) {
                    let lo = self.attention[g].first_visible(m * bs) / bs;
                    let b = if (idx as u32) >= lo {
                        debug_assert_ne!(cached, NULL_BLOCK, "a hit maps only device blocks");
                        cached
                    } else {
                        NULL_BLOCK
                    };
                    if b != NULL_BLOCK {
                        self.pools[g].refs[b as usize] += 1;
                        self.settle(g, b, Some(seq.lineage.kv_key()));
                        self.pending_tables.push(TableUpdate {
                            slot,
                            group: g as u32,
                            index: idx as u32,
                            block: b,
                        });
                    }
                    seq.blocks[g].push(b);
                }
            }
            // The snapshot at the hit's boundary is the sequence's base.
            if let (Some(p), Some(st), Some(&eid)) = (self.state, seq.state.as_mut(), chain.last())
            {
                let entry = self.entries.get_mut(&eid).expect("chain entry exists");
                entry.state_used = now;
                let b = entry.blocks[p];
                debug_assert_ne!(b, NULL_STATE, "a hit maps a device snapshot");
                self.pools[p].refs[b as usize] += 1;
                self.settle(p, b, Some(seq.lineage.kv_key()));
                st.base = b;
                st.base_len = m * bs;
            }
            seq.entries = chain;
            seq.hashes = hashes;
            seq.computed = m * bs;
            // A hit supplies every chain layer's window before its boundary.
            seq.deep_from = self.chain.map_or(0, |c| (m * bs).saturating_sub(c.top));
            for g in 0..groups {
                seq.slide_cursor[g] = self.attention[g].first_visible(m * bs) / bs;
            }
            // Retention points this sequence will attach its window at once sealed. Only a
            // keyed sequence's entries outlive it, and only sliding groups need them.
            let sliding = self.attention.iter().any(|a| *a != AttentionKind::Full);
            if retain && (sliding || self.state.is_some()) {
                let mut points: Vec<u32> = [branch, regen].into_iter().filter(|&p| p > m).collect();
                points.sort_unstable();
                points.dedup();
                seq.points = points;
            }
        }
        let cached = seq.computed;
        self.seqs.insert(id, seq);
        Some(cached)
    }

    /// The prefix-cache hit [`KvManager::admit`] would map for `prefix`, in
    /// positions, given a free slot: demoted blocks count as present only as far
    /// as the device can take them back, which is exactly the hit admission promotes and
    /// maps. A pure lookup: no expired entry is removed, no LRU position or retention point
    /// moves, and no block is mapped, promoted, decrypted, evicted, demoted or computed, so
    /// a request refused for a short hit leaves the cache exactly as it found it.
    pub fn lookup(&self, prefix: Prefix, now: Millis) -> u32 {
        if !self.policy.enabled || prefix.tokens.is_empty() {
            return 0;
        }
        let (_, chain, _) = self.match_chain(prefix, Some(now));
        let covered = self.covered_hit(&chain, prefix.methods);
        self.mappable_hit(&chain, covered, prefix.methods) * self.block_size
    }

    /// Marks the snapshot the hit [`KvManager::lookup`] would find for `prefix` resumes
    /// from as awaited, for a request that waits to be admitted: it is then reclaimed
    /// after every snapshot that is not. Returns the claim, `None` for a model without
    /// state or a prompt with no hit. Expiry is not checked: an expired entry is only
    /// ordered later until the next sweep removes it.
    pub fn await_snapshot(&mut self, prefix: Prefix) -> Option<AwaitedSnapshot> {
        self.state?;
        if !self.policy.enabled || prefix.tokens.is_empty() {
            return None;
        }
        let (_, chain, _) = self.match_chain(prefix, None);
        let m = self.covered_hit(&chain, prefix.methods);
        let eid = *chain.get((m as usize).checked_sub(1)?)?;
        self.entries
            .get_mut(&eid)
            .expect("chain entry exists")
            .awaited += 1;
        self.claims += 1;
        Some(AwaitedSnapshot(eid))
    }

    /// Gives back a claim [`KvManager::await_snapshot`] made (its entry may be gone).
    pub fn end_await(&mut self, claim: AwaitedSnapshot) {
        if let Some(e) = self.entries.get_mut(&claim.0) {
            e.awaited -= 1;
        }
        self.claims -= 1;
    }

    /// Claims on snapshots not yet given back: one per waiting request that made one.
    pub fn outstanding_claims(&self) -> u64 {
        self.claims
    }

    /// The salted chain of `prefix`'s full blocks before its last token, and the cached
    /// entries it matches from the root, stopping at the first missing one or, given a
    /// time, the first expired one (returned, for the caller to remove).
    fn match_chain(
        &self,
        prefix: Prefix,
        now: Option<Millis>,
    ) -> (Vec<BlockHash>, Vec<EntryId>, Option<EntryId>) {
        let Prefix {
            lineage,
            tokens,
            methods,
        } = prefix;
        let bs = self.block_size;
        let cap_blocks = (tokens.len() as u32 - 1) / bs;
        let mut hashes = Vec::new();
        extend_chain_with(
            lineage.salt(),
            &tokens[..(cap_blocks * bs) as usize],
            bs as usize,
            methods,
            &mut hashes,
        );
        let mut chain = Vec::new();
        let mut expired = None;
        for h in &hashes {
            let Some(&eid) = self.map.get(h) else { break };
            if now.is_some_and(|now| self.expired(eid, now)) {
                expired = Some(eid);
                break;
            }
            chain.push(eid);
        }
        (hashes, chain, expired)
    }

    /// The longest hit, in blocks, along a matched `chain` whose every sliding window is
    /// attached, at a boundary legal under `methods`.
    fn covered_hit(&self, chain: &[EntryId], methods: Option<&MethodMap>) -> u32 {
        let mut m = chain.len() as u32;
        while m > 0 && !self.hit_at(chain, m, methods) {
            m -= 1;
        }
        m
    }

    /// Whether `m` blocks of `chain` are a hit for a sequence with `methods`: a legal
    /// boundary under its map, its windows (and snapshot) attached.
    fn hit_at(&self, chain: &[EntryId], m: u32, methods: Option<&MethodMap>) -> bool {
        methods.is_none_or(|map| map.is_legal(m * self.block_size)) && self.window_covered(chain, m)
    }

    /// The longest hit, in blocks, at or below the hit `m` along `chain` whose demoted
    /// blocks the device can take back: the hit admission promotes and maps. Pure, and
    /// decided per pool by counting, so no promotion is started for a hit that cannot
    /// complete: a hit of `m` blocks needs, in each KV group, a device block for each
    /// demoted block it maps ([`KvManager::promote_hit`]), and in the state pool one for a
    /// demoted snapshot at `m - 1`; each pool has the blocks [`Self::device_room`] counts.
    /// Making room in one pool never takes a block from another (a demotion or a drop
    /// frees an entry's blocks in every pool), so each pool's count stands alone.
    fn mappable_hit(&self, chain: &[EntryId], mut m: u32, methods: Option<&MethodMap>) -> u32 {
        if !self.has_host_tier() || m == 0 {
            return m;
        }
        let bs = self.block_size;
        // Per KV group, the demoted blocks among the chain's first `i` entries.
        let demoted: Vec<Vec<u32>> = (0..self.kv_groups)
            .map(|g| {
                let mut prefix = Vec::with_capacity(m as usize + 1);
                prefix.push(0);
                for &eid in &chain[..m as usize] {
                    let n = prefix.last().copied().unwrap_or(0);
                    prefix.push(n + u32::from(self.entries[&eid].host[g] != NULL_BLOCK));
                }
                prefix
            })
            .collect();
        let snapshot = |m: u32| {
            self.state
                .is_some_and(|p| self.entries[&chain[m as usize - 1]].host[p] != NULL_STATE)
        };
        let any_snapshot = (1..=m).any(snapshot);
        if !any_snapshot && demoted.iter().all(|d| d[m as usize] == 0) {
            return m;
        }
        let room: Vec<u32> = demoted
            .iter()
            .enumerate()
            .map(|(g, d)| self.device_room(g, chain, d[m as usize]))
            .collect();
        let state_room = any_snapshot
            && self
                .state
                .is_some_and(|p| self.device_room(p, chain, 1) > 0);
        let fits = |m: u32| {
            (!snapshot(m) || state_room)
                && (0..self.kv_groups).all(|g| {
                    let lo = (self.attention[g].first_visible(m * bs) / bs) as usize;
                    demoted[g][m as usize] - demoted[g][lo] <= room[g]
                })
        };
        while m > 0 && !fits(m) {
            m -= 1;
            while m > 0 && !self.hit_at(chain, m, methods) {
                m -= 1;
            }
        }
        m
    }

    /// The device blocks of pool `g` an admission's promotions could obtain while
    /// `chain` is protected, counted up to `cap`: what [`Self::alloc_block`] takes before
    /// it gives up. In a KV group, the free blocks, then one per unreferenced entry
    /// outside the chain holding an idle block of the group (reclaiming demotes or drops
    /// one at a time), then, in a sliding group, the idle blocks no queued promotion lands
    /// in of other entries ([`Self::strip_window`]). In the state pool, the free buffers
    /// and the idle snapshots no promotion lands in of entries outside the chain
    /// ([`Self::alloc_state`]). Superseded blocks go first but are among those counted,
    /// but for the chain's own: the count can only come out low. Walks the pool's blocks
    /// only when the free blocks and the unreferenced entries fall short, as the
    /// allocation it stands for would.
    fn device_room(&self, g: usize, chain: &[EntryId], cap: u32) -> u32 {
        let pool = &self.pools[g];
        let mut n = pool.free.len() as u32;
        if n >= cap {
            return cap;
        }
        let outside = |eid: EntryId| {
            let e = &self.entries[&eid];
            e.shield == 0 && chain.get(e.depth as usize) != Some(&eid)
        };
        let state = self.state == Some(g);
        if !state {
            for &(_, eid) in &self.dev_lru[g] {
                if outside(eid) && pool.idle(self.entries[&eid].blocks[g]) {
                    n += 1;
                    if n >= cap {
                        return cap;
                    }
                }
            }
            if self.attention[g] == AttentionKind::Full {
                return n;
            }
        }
        for b in 1..pool.refs.len() {
            if !pool.idle(b as u32) || pool.landing[b] {
                continue;
            }
            let eid = pool.holder[b];
            // In a KV group, the unreferenced entries were counted above.
            if (state || self.entries[&eid].users > 0) && outside(eid) {
                n += 1;
                if n >= cap {
                    return cap;
                }
            }
        }
        n
    }

    /// Ensures blocks are mapped for positions `[0, upto)` in every group, evicting cache
    /// entries as needed. On failure nothing is allocated and `false` is returned.
    pub fn allocate(&mut self, id: SeqId, upto: u32) -> bool {
        let needed = upto.div_ceil(self.block_size);
        let have = self.seqs[&id].blocks[0].len() as u32;
        if needed <= have {
            return true;
        }
        let groups = self.kv_groups;
        let mut got: Vec<Vec<u32>> = vec![Vec::new(); groups];
        let count = (needed - have) as usize;
        for (g, got_g) in got.iter_mut().enumerate() {
            for _ in 0..count {
                match self.alloc_block(g) {
                    Some(b) => got_g.push(b),
                    None => {
                        // Untouched blocks go straight back: they are still zero.
                        for (g2, list) in got.iter().enumerate() {
                            for &b in list {
                                self.pools[g2].refs[b as usize] = 0;
                                self.pools[g2].free.push(b);
                            }
                        }
                        return false;
                    }
                }
            }
        }
        let seq = self.seqs.get_mut(&id).expect("live sequence");
        for (g, list) in got.into_iter().enumerate() {
            for (k, b) in list.into_iter().enumerate() {
                let index = have + k as u32;
                seq.blocks[g].push(b);
                self.pending_tables.push(TableUpdate {
                    slot: seq.slot,
                    group: g as u32,
                    index,
                    block: b,
                });
            }
        }
        true
    }

    /// Gives back blocks [`KvManager::allocate`] mapped for `id` past position `upto`
    /// during the step being planned (a draft reservation the scheduler revokes). Those
    /// blocks were taken from the free list this step and nothing has written them, so
    /// they return to it without a zero; their table entries are reset to the null block.
    /// `upto` may not cut into positions with valid KV.
    pub fn shrink(&mut self, id: SeqId, upto: u32) {
        let mut seq = self.seqs.remove(&id).expect("live sequence");
        assert!(upto >= seq.computed, "shrink into computed KV");
        let keep = upto.div_ceil(self.block_size) as usize;
        for g in 0..self.kv_groups {
            while seq.blocks[g].len() > keep {
                let idx = seq.blocks[g].len() - 1;
                let b = seq.blocks[g].pop().expect("non-empty");
                if b == NULL_BLOCK {
                    continue;
                }
                let r = &mut self.pools[g].refs[b as usize];
                assert_eq!(*r, 1, "a reserved block is owned by its sequence alone");
                *r = 0;
                self.pools[g].free.push(b);
                self.pending_tables.push(TableUpdate {
                    slot: seq.slot,
                    group: g as u32,
                    index: idx as u32,
                    block: NULL_BLOCK,
                });
            }
        }
        self.seqs.insert(id, seq);
    }

    /// Keeps the window (and snapshot) before `id`'s position `at` for a later request, although `id`
    /// runs past it: the last block boundary before the final token of a prompt of `at`
    /// tokens, which `id`'s own begins with. Until a request under the same lineage retains
    /// a point without holding this one, it is a point like a sequence's newest. Called
    /// once `id` is admitted; does nothing for a sequence whose entries do not outlive it.
    ///
    /// A snapshot `id`'s own hit found there counts as used `now`: the conversation is
    /// going on, though nothing resumes from that point until the later request does. That
    /// orders it among the snapshots of current points, no more. Its window blocks need no
    /// such mark: they are reclaimed by their entry's own last use, which admission and
    /// release set for every entry on the chain.
    pub fn hold_point(&mut self, id: SeqId, at: u32, now: Millis) {
        let bs = self.block_size;
        let seq = self.seqs.get_mut(&id).expect("live sequence");
        let point = legal_block(seq.methods.as_ref(), bs, at.saturating_sub(1) / bs);
        let sliding = self.attention.iter().any(|a| *a != AttentionKind::Full);
        if point == 0 || !seq.retain || !(sliding || self.state.is_some()) {
            return;
        }
        seq.held = point;
        if let Some(&eid) = seq.entries.get(point as usize - 1) {
            if !seq.line.contains(&eid) {
                seq.line.push(eid);
            }
            let entry = self.entries.get_mut(&eid).expect("chain entry exists");
            entry.state_used = now;
            self.retain_point(eid);
            // A prompt cached whole retains no point of its own, so the ones behind it, an
            // earlier request's held one among them, are given up here.
            if let Some(mut seq) = self.seqs.remove(&id) {
                if seq.points.is_empty() {
                    let last = seq.entries.len() as u32;
                    self.supersede(&mut seq, last);
                }
                self.seqs.insert(id, seq);
            }
        } else if let Err(i) = seq.points.binary_search(&point)
            && i < seq.points.len()
        {
            seq.points.insert(i, point);
        }
    }

    /// Gives up `id`'s branch and regeneration retention: forgets the points not yet
    /// sealed and takes back the window blocks it already attached to cache entries at the
    /// others, freeing those no sequence maps any more (the ones already behind its own
    /// window). The sequence itself loses nothing; those points are simply not retained.
    /// Returns whether that made room: a block freed, or the sequence's own base, which a
    /// snapshot it attached also held, left to it alone, so its next state is stored in
    /// place rather than in a fresh buffer.
    pub fn unpin(&mut self, id: SeqId) -> bool {
        let seq = self.seqs.get_mut(&id).expect("live sequence");
        seq.points.clear();
        let base = seq.state.as_ref().map(|st| st.base);
        let attached = std::mem::take(&mut seq.attached);
        let snapshots = seq
            .state
            .as_mut()
            .map(|st| std::mem::take(&mut st.attached))
            .unwrap_or_default();
        let mut freed = false;
        if let Some(p) = self.state {
            for (eid, b, _) in snapshots {
                let Some(entry) = self.entries.get_mut(&eid) else {
                    continue;
                };
                if entry.blocks[p] != b {
                    continue;
                }
                entry.blocks[p] = NULL_STATE;
                entry.attachment[p] = 0;
                self.pools[p].holder[b as usize] = NO_ENTRY;
                let refs = self.pools[p].refs[b as usize];
                freed |= refs == 1 || (base == Some(b) && refs == 2);
                self.decref(p, b);
                self.settle(p, b, None);
            }
        }
        for (eid, g, b) in attached {
            let Some(entry) = self.entries.get_mut(&eid) else {
                continue;
            };
            if entry.blocks[g] != b {
                continue;
            }
            entry.blocks[g] = NULL_BLOCK;
            entry.valid_from[g] = 0;
            entry.attachment[g] = 0;
            self.set_superseded(eid, g, 0);
            self.pools[g].holder[b as usize] = NO_ENTRY;
            freed |= self.pools[g].refs[b as usize] == 1;
            self.decref(g, b);
            self.settle(g, b, None);
        }
        freed
    }

    /// Plans the state writes of `id`'s next row, whose host tokens end at `end`: each
    /// retention point past the base and before the row's last boundary, then that last
    /// boundary, which becomes the next base. The last write goes into the base itself
    /// when nothing else holds it, every other into a fresh buffer (reclaiming snapshots
    /// to find one). A re-plan within a step first gives back the previous plan's buffers,
    /// untouched. Returns false, holding nothing new, when a buffer cannot be found;
    /// true for a model without state.
    pub fn reserve_state(&mut self, id: SeqId, end: u32) -> bool {
        let Some(p) = self.state else {
            return true;
        };
        let bs = self.block_size;
        let mut seq = self.seqs.remove(&id).expect("live sequence");
        let st = seq.state.as_mut().expect("a sequence with state");
        for (_, b) in std::mem::take(&mut st.plan) {
            if b != st.base {
                self.give_back_state(p, b);
            }
        }
        let last = end / bs * bs;
        let mut ok = true;
        if last > st.base_len {
            let mut lens: Vec<u32> = seq
                .points
                .iter()
                .map(|&point| point * bs)
                .filter(|&len| len > st.base_len && len < last)
                .collect();
            lens.push(last);
            let pool = &self.pools[p];
            let in_place = st.base != NULL_STATE
                && pool.refs[st.base as usize] == 1
                && pool.holder[st.base as usize] == NO_ENTRY;
            for (i, &len) in lens.iter().enumerate() {
                let b = if i + 1 == lens.len() && in_place {
                    Some(st.base)
                } else {
                    self.alloc_state()
                };
                match b {
                    Some(b) => st.plan.push((len, b)),
                    None => {
                        for (_, b) in std::mem::take(&mut st.plan) {
                            if b != st.base {
                                self.give_back_state(p, b);
                            }
                        }
                        ok = false;
                        break;
                    }
                }
            }
        }
        self.seqs.insert(id, seq);
        ok
    }

    /// The state base of `id`'s planned row and its planned writes, `(len, buffer)`
    /// ascending; `None` without state.
    pub fn state_row(&self, id: SeqId) -> Option<(StateRow, Vec<(u32, u32)>)> {
        let st = self.seqs[&id].state.as_ref()?;
        Some((
            StateRow {
                base: st.base,
                base_len: st.base_len,
            },
            st.plan.clone(),
        ))
    }

    /// The state pool's index, for a model with recurrent state.
    pub fn state_pool(&self) -> Option<u32> {
        self.state.map(|p| p as u32)
    }

    /// Every running sequence's state base, as `(buffer, base_len)` by sequence (testing).
    pub fn state_bases(&self) -> BTreeMap<SeqId, (u32, u32)> {
        self.seqs
            .iter()
            .filter_map(|(&id, s)| s.state.as_ref().map(|st| (id, (st.base, st.base_len))))
            .collect()
    }

    /// State snapshots taken back from their entries to make room.
    pub fn stripped_states(&self) -> u64 {
        self.stripped_states
    }

    /// States stored at release ([`Maintenance::SaveState`]).
    pub fn saved_states(&self) -> u64 {
        self.saved_states
    }

    /// The state snapshots cache entries hold, as `(boundary, device buffer, host
    /// buffer)` with [`NULL_STATE`] for the tier a snapshot is not in (testing).
    pub fn state_snapshots(&self) -> Vec<(u32, u32, u32)> {
        let Some(p) = self.state else {
            return Vec::new();
        };
        let mut out: Vec<_> = self
            .entries
            .values()
            .filter(|e| e.holds(p))
            .map(|e| ((e.depth + 1) * self.block_size, e.blocks[p], e.host[p]))
            .collect();
        out.sort_unstable();
        out
    }

    /// The next position at which `id` needs full-depth chain state for a retention point
    /// it has yet to seal (the last position before the point's boundary), if any. A
    /// prefill row never extends past it.
    pub fn next_target(&self, id: SeqId) -> Option<u32> {
        self.chain?;
        let p = *self.seqs[&id].points.first()?;
        Some(p * self.block_size - 1)
    }

    /// Plans the window chain for the row computing `[context_len, end)` of `id` on the
    /// way to `target` (the first position at or after `end - 1` that needs full-depth
    /// state), and records that the row runs: returns where the chain's top layer starts
    /// (`context_len` without a chain).
    ///
    /// The top layer must be valid on the `top` positions before a target and each layer
    /// below `window - 1` further back, so a triangle starts `target - top` at the top.
    /// When that is at or before the row, every layer runs all of it. So does a row whose
    /// chain state is valid at full depth before it and whose bottom layer has to start
    /// by now anyway: the gap to the target is then shorter than a triangle, and running
    /// it whole keeps the state continuous.
    pub fn chain_row(&mut self, id: SeqId, context_len: u32, end: u32, target: u32) -> u32 {
        let Some(c) = self.chain else {
            return context_len;
        };
        let seq = self.seqs.get_mut(&id).expect("live sequence");
        assert_eq!(seq.computed, context_len, "a row starts at the computed KV");
        assert!(
            context_len < end && end - 1 <= target,
            "a row ends by its target"
        );
        let top_start = target.saturating_sub(c.top);
        let valid = seq.deep_from <= context_len.saturating_sub(c.top);
        if top_start <= context_len || (valid && target.saturating_sub(c.reach) <= context_len) {
            return context_len;
        }
        seq.deep_from = top_start.min(end);
        top_start
    }

    /// Records that positions `[0, computed)` of `id` hold valid KV after a step: releases
    /// blocks past it (speculative rollback), seals newly full blocks into the cache, and
    /// releases sliding-window blocks that left the window.
    pub fn commit(&mut self, id: SeqId, computed: u32, tokens: &[u32], now: Millis) {
        let bs = self.block_size;
        let groups = self.kv_groups;
        let mut seq = self.seqs.remove(&id).expect("live sequence");
        assert!(computed as usize <= tokens.len());
        assert!(
            computed.div_ceil(bs) as usize <= seq.blocks[0].len(),
            "commit past allocation"
        );
        seq.computed = computed;
        seq.deep_from = seq.deep_from.min(computed);

        // Rollback: blocks that start at or after `computed` hold only rejected positions.
        let keep = computed.div_ceil(bs) as usize;
        for g in 0..groups {
            while seq.blocks[g].len() > keep {
                let idx = seq.blocks[g].len() - 1;
                self.unmap(&mut seq, g, idx);
                seq.blocks[g].pop();
            }
        }

        // Seal full blocks. Every group's KV for a block depends only on the tokens the
        // block covers (the executor contract), so a full block is final in every group.
        let sealable = computed / bs;
        if self.policy.enabled && !seq.chain_broken {
            extend_chain_with(
                seq.lineage.salt(),
                &tokens[..(sealable * bs) as usize],
                bs as usize,
                seq.methods.as_ref(),
                &mut seq.hashes,
            );
            while (seq.entries.len() as u32) < sealable {
                if !self.seal_next(&mut seq, id, now) {
                    seq.chain_broken = true;
                    break;
                }
            }
        }

        // Attach the windows of retention points sealed by now, before they slide away:
        // the window of a boundary at or past the previous sealed one is still mapped.
        while let Some(&point) = seq.points.first() {
            if point > sealable && !seq.chain_broken {
                break;
            }
            seq.points.remove(0);
            if point <= seq.entries.len() as u32 {
                let attached = self.attach_window(&seq, point);
                seq.attached.extend(attached);
                self.attach_state_point(&mut seq, point, now);
                let eid = seq.entries[point as usize - 1];
                self.retain_point(eid);
                seq.line.push(eid);
                if seq.retain && seq.points.is_empty() && self.window_covered(&seq.entries, point) {
                    self.supersede(&mut seq, point);
                }
            }
        }
        self.apply_state_plan(&mut seq);

        // Slide windows behind the newest sealed boundary.
        for g in 0..groups {
            if let AttentionKind::Sliding { .. } = self.attention[g] {
                let lo_keep = self.attention[g].first_visible(sealable * bs) / bs;
                while seq.slide_cursor[g] < lo_keep {
                    let idx = seq.slide_cursor[g];
                    seq.slide_cursor[g] += 1;
                    if (idx as usize) < seq.blocks[g].len() {
                        self.unmap(&mut seq, g, idx as usize);
                    }
                }
            }
        }
        self.seqs.insert(id, seq);
    }

    /// Releases a sequence's slot and blocks. See [`Release`]. Blocks the cache keeps and no
    /// other sequence maps are encrypted (queued) under the sequence's key. The sequence's
    /// lineage is dropped here; the copy of its key those encryptions carry goes with the
    /// next step.
    pub fn release(&mut self, id: SeqId, kind: Release, now: Millis) {
        let groups = self.kv_groups;
        let mut seq = self.seqs.remove(&id).expect("live sequence");
        let retain = kind == Release::Preempt || seq.retain;

        if self.policy.enabled && retain {
            // The continuation point; branch and regeneration points were attached when
            // they were sealed.
            let point = seq.entries.len() as u32;
            self.attach_window(&seq, point);
            if let Some(&last) = seq.entries.last() {
                self.retain_point(last);
            }
        }
        self.release_state(&mut seq, retain, now);

        for g in 0..groups {
            for idx in 0..seq.blocks[g].len() {
                let b = seq.blocks[g][idx];
                if b != NULL_BLOCK {
                    self.decref(g, b);
                    self.settle(g, b, Some(seq.lineage.kv_key()));
                }
            }
        }
        for &eid in &seq.entries {
            if let Some(entry) = self.entries.get_mut(&eid) {
                entry.users -= 1;
                entry.last_used = now;
                self.lru_refresh(eid);
            }
        }
        self.reset_slot(seq.slot);
        self.free_slots.push(seq.slot);

        if kind == Release::Finish {
            self.forget(id);
        }
    }

    /// Purges the entries a private (unkeyed) sequence sealed; called when it finishes, or
    /// when it is cancelled while waiting after a preemption.
    pub fn forget(&mut self, id: SeqId) {
        if let Some(list) = self.private_entries.remove(&id) {
            // Leaves first: entries were created in chain order.
            for &eid in list.iter().rev() {
                let removable = self
                    .entries
                    .get(&eid)
                    .is_some_and(|e| e.users == 0 && e.children.is_empty());
                if removable {
                    self.remove_entry(eid);
                }
            }
        }
    }

    /// Evicts every expired entry (with its subtree) and returns how many were removed.
    /// Zero commands for the freed blocks are queued.
    pub fn sweep(&mut self, now: Millis) -> usize {
        let mut expired: Vec<(u32, EntryId)> = self
            .entries
            .iter()
            .filter(|(id, _)| self.expired(**id, now))
            .map(|(id, e)| (e.depth, *id))
            .collect();
        expired.sort_unstable();
        let before = self.entries.len();
        for (_, eid) in expired {
            if self.entries.contains_key(&eid) {
                self.remove_subtree(eid);
            }
        }
        before - self.entries.len()
    }

    /// Number of live cache entries.
    pub fn cache_entries(&self) -> usize {
        self.entries.len()
    }

    /// Physical blocks referenced by cache entries, as `(group, block)` pairs (testing).
    pub fn cache_blocks(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for e in self.entries.values() {
            for (g, &b) in e.blocks.iter().enumerate() {
                if b != NULL_BLOCK {
                    out.insert((g as u32, b));
                }
            }
        }
        out
    }

    /// Boundaries sequences resumed from or retained and no later one replaced: what keeps
    /// window blocks from being superseded, besides branches (testing).
    pub fn current_points(&self) -> usize {
        self.entries.values().filter(|e| e.point).count()
    }

    /// Physical blocks mapped by live sequences, as `(group, block)` pairs (testing).
    pub fn sequence_blocks(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for s in self.seqs.values() {
            for (g, list) in s.blocks.iter().enumerate() {
                for &b in list {
                    if b != NULL_BLOCK {
                        out.insert((g as u32, b));
                    }
                }
            }
            if let (Some(p), Some(st)) = (self.state, &s.state)
                && st.base != NULL_STATE
            {
                out.insert((p as u32, st.base));
            }
        }
        out
    }

    /// Chain-covered blocks held by cache entries on the device, as
    /// `(group, block, attachment)` (testing).
    pub fn chain_attachments(&self) -> Vec<(u32, u32, u64)> {
        let mut out = Vec::new();
        for e in self.entries.values() {
            for (g, &b) in e.blocks.iter().enumerate() {
                if b != NULL_BLOCK && e.attachment[g] != 0 {
                    out.push((g as u32, b, e.attachment[g]));
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Host-tier blocks held by cache entries, as `(group, host block)` pairs (testing).
    pub fn host_cache_blocks(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for e in self.entries.values() {
            for (g, &h) in e.host.iter().enumerate() {
                if h != NULL_BLOCK {
                    out.insert((g as u32, h));
                }
            }
        }
        out
    }

    /// Host-tier blocks no entry holds (free or waiting for their zero), as `(group, host
    /// block)` pairs (testing).
    pub fn free_host_set(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for (g, p) in self.host.iter().enumerate() {
            for &h in p.free.iter().chain(&p.quarantine) {
                out.insert((g as u32, h));
            }
        }
        out
    }

    /// Host blocks with a queued, not yet executed zero (testing).
    pub fn pending_host_zeros(&self) -> BTreeSet<(u32, u32)> {
        self.pending_host_zero.clone()
    }

    /// Queued, not yet executed demotions and promotions as `(group, block, host,
    /// demote)` (testing).
    pub fn pending_transfers(&self) -> Vec<(u32, u32, u32, bool)> {
        let mut out: Vec<_> = self
            .pending_demote
            .iter()
            .filter_map(|m| match *m {
                Maintenance::Demote { group, block, host } => Some((group, block, host, true)),
                _ => None,
            })
            .collect();
        out.extend(
            self.pending_promote
                .iter()
                .map(|(&(g, b), &h)| (g, b, h, false)),
        );
        out
    }

    /// Blocks held by a cache entry and mapped by no sequence, as `(group, block)` pairs:
    /// the ones held encrypted (testing).
    pub fn idle_blocks(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for (g, p) in self.pools.iter().enumerate() {
            for b in 1..p.refs.len() as u32 {
                if p.idle(b) {
                    out.insert((g as u32, b));
                }
            }
        }
        out
    }

    /// Queued, not yet executed encryptions (`true`) and decryptions (`false`) by
    /// `(group, block)` (testing).
    pub fn pending_crypts(&self) -> BTreeMap<(u32, u32), bool> {
        self.pending_crypt
            .iter()
            .map(|(&k, p)| (k, p.encrypt))
            .collect()
    }

    /// Blocks with a queued, not yet executed zero, as `(group, block)` pairs (testing).
    pub fn pending_zeros(&self) -> BTreeSet<(u32, u32)> {
        self.pending_maint
            .iter()
            .filter_map(|m| match *m {
                Maintenance::Zero { group, block } => Some((group, block)),
                _ => None,
            })
            .collect()
    }

    /// Slots with a queued, not yet executed reset (testing).
    pub fn pending_slot_resets(&self) -> BTreeSet<Slot> {
        self.pending_maint
            .iter()
            .filter_map(|m| match *m {
                Maintenance::ResetSlot { slot } => Some(slot),
                _ => None,
            })
            .collect()
    }

    /// Slots no sequence holds (testing).
    pub fn free_slot_set(&self) -> BTreeSet<Slot> {
        self.free_slots.iter().copied().collect()
    }

    /// Free-list blocks as `(group, block)` pairs (testing).
    pub fn free_block_set(&self) -> BTreeSet<(u32, u32)> {
        let mut out = BTreeSet::new();
        for (g, p) in self.pools.iter().enumerate() {
            for &b in &p.free {
                out.insert((g as u32, b));
            }
        }
        out
    }

    /// Between steps (after commit, before the next allocation), no sequence holds blocks
    /// beyond the positions with valid KV: rejected speculative positions were rolled back.
    pub fn check_no_reservations(&self) {
        for s in self.seqs.values() {
            assert!(
                s.state.as_ref().is_none_or(|st| st.plan.is_empty()),
                "a state write planned past its step"
            );
            let want = s.computed.div_ceil(self.block_size) as usize;
            for list in &s.blocks {
                assert!(
                    list.len() <= want,
                    "sequence holds blocks past its computed KV"
                );
            }
        }
    }

    /// Verifies every structural invariant; panics with a description on violation.
    pub fn check_invariants(&self) {
        let groups = self.pools.len();
        for g in 0..groups {
            let pool = &self.pools[g];
            let mut expected = vec![0u32; pool.refs.len()];
            for s in self.seqs.values() {
                if g < self.kv_groups {
                    for &b in &s.blocks[g] {
                        if b != NULL_BLOCK {
                            expected[b as usize] += 1;
                        }
                    }
                } else if let Some(st) = &s.state {
                    // The base, and each planned write that is not the base itself.
                    for b in std::iter::once(st.base).chain(st.plan.iter().map(|&(_, b)| b)) {
                        if b != NULL_STATE {
                            expected[b as usize] += 1;
                        }
                    }
                    if st.plan.iter().any(|&(_, b)| b == st.base) {
                        expected[st.base as usize] -= 1;
                    }
                }
            }
            for e in self.entries.values() {
                if e.blocks[g] != NULL_BLOCK {
                    expected[e.blocks[g] as usize] += 1;
                }
            }
            assert_eq!(
                expected, pool.refs,
                "group {g}: refcounts disagree with owners"
            );
            assert_eq!(pool.refs[NULL_BLOCK as usize], 0, "null block referenced");
            let mut seen = vec![false; pool.refs.len()];
            for &b in &pool.free {
                assert_ne!(b, NULL_BLOCK, "null block on free list");
                assert!(!seen[b as usize], "group {g}: block {b} double-freed");
                seen[b as usize] = true;
                assert_eq!(
                    pool.refs[b as usize], 0,
                    "group {g}: referenced block {b} is free"
                );
            }
            for (b, (&free, &refs)) in seen.iter().zip(&pool.refs).enumerate().skip(1) {
                assert!(
                    free || refs > 0,
                    "group {g}: block {b} leaked (unreferenced, not free)"
                );
            }
            let mut holders = vec![NO_ENTRY; pool.refs.len()];
            for (&eid, e) in &self.entries {
                if e.blocks[g] != NULL_BLOCK {
                    holders[e.blocks[g] as usize] = eid;
                }
            }
            assert_eq!(holders, pool.holder, "group {g}: block holders disagree");
            for b in 1..pool.refs.len() as u32 {
                assert_eq!(
                    pool.encrypted[b as usize],
                    pool.idle(b),
                    "group {g}: block {b} is not encrypted exactly while idle"
                );
            }
        }
        for (&(g, b), p) in &self.pending_crypt {
            assert_eq!(
                self.pools[g as usize].encrypted[b as usize], p.encrypt,
                "group {g}: a queued crypt disagrees with block {b}'s state"
            );
            assert!((p.key as usize) < self.pending_keys.len(), "dangling key");
        }
        self.check_host_tier();
        let mut users: HashMap<EntryId, u32> = HashMap::new();
        for s in self.seqs.values() {
            for (i, eid) in s.entries.iter().enumerate() {
                if let Some(e) = self.entries.get(eid) {
                    *users.entry(*eid).or_default() += 1;
                    assert_eq!(e.depth as usize, i, "sequence chain depth mismatch");
                }
            }
        }
        for (id, e) in &self.entries {
            assert_eq!(
                users.get(id).copied().unwrap_or(0),
                e.users,
                "entry users miscounted"
            );
            assert_eq!(
                self.map.get(&e.hash),
                Some(id),
                "entry missing from hash map"
            );
            if let Some(p) = e.parent {
                let parent = self.entries.get(&p).expect("entry parent exists");
                assert!(parent.children.contains(id), "parent does not list child");
                assert_eq!(parent.depth + 1, e.depth);
            } else {
                assert_eq!(e.depth, 0);
            }
            for c in &e.children {
                assert_eq!(self.entries[c].parent, Some(*id));
            }
            assert_eq!(e.blocks.len(), self.pools.len(), "entry group count");
            if let Some(p) = self.state {
                assert_eq!(
                    e.attachment[p] != 0,
                    e.holds(p),
                    "entry attachment disagrees with its state snapshot"
                );
            }
            for (g, cov) in self.coverage.iter().enumerate() {
                assert_eq!(
                    e.attachment[g] != 0,
                    *cov == Coverage::Chain && e.holds(g),
                    "entry attachment disagrees with its chain-covered block"
                );
                assert!(
                    e.attachment[g] < self.next_attachment,
                    "attachment not minted"
                );
            }
            for (g, kind) in self.attention.iter().enumerate() {
                if *kind == AttentionKind::Full {
                    assert!(e.holds(g), "entry lacks a full-attention block");
                }
            }
            let evictable = e.users == 0 && e.children.is_empty();
            assert_eq!(evictable, e.lru_key.is_some(), "lru membership wrong");
            if let Some(k) = e.lru_key {
                assert!(self.lru.contains(&k));
            }
        }
        assert_eq!(self.map.len(), self.entries.len());
        self.check_hit_points();
        self.check_superseded();
        self.check_state_victims();
        assert_eq!(
            self.lru.len(),
            self.entries
                .values()
                .filter(|e| e.lru_key.is_some())
                .count()
        );
        let mut attachments = BTreeSet::new();
        for e in self.entries.values() {
            for &a in e.attachment.iter().filter(|&&a| a != 0) {
                assert!(attachments.insert(a), "attachment {a} held twice");
            }
        }
        for s in self.seqs.values() {
            assert!(
                s.deep_from <= s.computed,
                "chain valid past the computed KV"
            );
            assert_eq!(s.state.is_some(), self.state.is_some(), "sequence state");
            if let (Some(p), Some(st)) = (self.state, &s.state) {
                assert_eq!(
                    st.base == NULL_STATE,
                    st.base_len == 0,
                    "a base and its length"
                );
                assert!(
                    st.base_len.is_multiple_of(self.block_size) && st.base_len <= s.computed,
                    "a base past the computed positions or off a boundary"
                );
                for &(len, b) in &st.plan {
                    assert!(len > st.base_len && len.is_multiple_of(self.block_size));
                    if b != st.base {
                        assert_eq!(
                            self.pools[p].holder[b as usize], NO_ENTRY,
                            "a planned write into a held snapshot"
                        );
                    }
                }
                if let Some(&(_, b)) = st.plan.last()
                    && b == st.base
                {
                    assert!(
                        self.pools[p].refs[b as usize] == 1
                            && self.pools[p].holder[b as usize] == NO_ENTRY,
                        "a write in place into a base something else holds"
                    );
                }
            }
        }
        let used_slots: Vec<Slot> = self.seqs.values().map(|s| s.slot).collect();
        for s in &used_slots {
            assert!(!self.free_slots.contains(s), "slot both used and free");
        }
    }

    /// Every superseded block is a sliding group's that its entry still holds, listed
    /// where it can be taken from: exactly the idle ones on the device, all on the host.
    fn check_superseded(&self) {
        for g in 0..self.kv_groups {
            let (mut dev, mut host) = (BTreeSet::new(), BTreeSet::new());
            for (&eid, e) in &self.entries {
                if e.superseded[g] == 0 {
                    continue;
                }
                assert_ne!(self.attention[g], AttentionKind::Full);
                assert!(
                    e.holds(g),
                    "entry {eid}: a mark on a block it does not hold"
                );
                if e.host[g] != NULL_BLOCK {
                    host.insert((e.superseded[g], eid));
                } else if self.pools[g].idle(e.blocks[g]) {
                    dev.insert((e.superseded[g], eid));
                }
            }
            for &eid in self.entries.keys().filter(|&&e| self.needed(e)) {
                let point = self.entries[&eid].depth + 1;
                let mut cur = Some(eid);
                for _ in self.window_start(g, point)..point {
                    let Some(id) = cur else { break };
                    let e = &self.entries[&id];
                    assert_eq!(
                        e.superseded[g], 0,
                        "group {g}: entry {id} is marked and entry {eid}'s boundary needs it"
                    );
                    cur = e.parent;
                }
            }
            assert_eq!(dev, self.dev_superseded[g], "group {g}: superseded blocks");
            assert_eq!(
                host, self.host_superseded[g],
                "group {g}: superseded blocks"
            );
        }
    }

    /// Every entry's boundary is a hit point exactly when its whole chain from the root
    /// says so, by the rule written out here over the chain: what
    /// [`KvManager::is_hit_point`] concludes from the entries the windows reach.
    fn check_hit_points(&self) {
        let bs = self.block_size;
        let by_chain = |chain: &[EntryId]| {
            let m = chain.len() as u32;
            if let Some(p) = self.state
                && !self.entries[&chain[m as usize - 1]].holds(p)
            {
                return false;
            }
            for (g, att) in self.attention.iter().enumerate() {
                if *att == AttentionKind::Full {
                    continue;
                }
                for idx in att.first_visible(m * bs) / bs..m {
                    let e = &self.entries[&chain[idx as usize]];
                    if !e.holds(g) || e.valid_from[g] > self.window_floor(m, idx) {
                        return false;
                    }
                }
            }
            true
        };
        // Depth first from each root, the chain to the entry in hand kept as the path.
        let mut roots: Vec<EntryId> = self
            .entries
            .iter()
            .filter(|(_, e)| e.parent.is_none())
            .map(|(&id, _)| id)
            .collect();
        roots.sort_unstable();
        let mut seen = 0;
        for root in roots {
            let mut path = vec![root];
            let mut next_child = vec![0usize];
            while let Some(&eid) = path.last() {
                let i = next_child.last_mut().expect("one cursor per path entry");
                if *i == 0 {
                    seen += 1;
                    assert_eq!(
                        self.is_hit_point(eid),
                        by_chain(&path),
                        "entry at depth {}: hit point disagrees with its chain",
                        path.len() - 1
                    );
                    assert!(
                        self.window_covered(&path, path.len() as u32) == by_chain(&path),
                        "a lookup's window rule disagrees with the chain"
                    );
                }
                match self.entries[&eid].children.get(*i) {
                    Some(&child) => {
                        *i += 1;
                        path.push(child);
                        next_child.push(0);
                    }
                    None => {
                        path.pop();
                        next_child.pop();
                    }
                }
            }
        }
        assert_eq!(
            seen,
            self.entries.len(),
            "an entry outside every root's tree"
        );
    }

    /// The snapshots a pressed state pool reclaims, and their order, are those a scan
    /// of every entry finds.
    fn check_state_victims(&self) {
        let Some(p) = self.state else {
            return;
        };
        for host in [false, true] {
            if host && self.host.is_empty() {
                continue;
            }
            let mut by_entries: Vec<_> = self
                .entries
                .iter()
                .filter(|(_, e)| e.shield == 0)
                .filter_map(|(&eid, e)| {
                    let b = if host { e.host[p] } else { e.blocks[p] };
                    let pool = &self.pools[p];
                    let idle = host || (pool.idle(b) && !pool.landing[b as usize]);
                    (b != NULL_STATE && idle).then_some((e.state_used, e.state_rank, eid, b))
                })
                .collect();
            by_entries
                .sort_unstable_by_key(|&v| (self.entries[&v.2].awaited > 0, self.needed(v.2), v));
            assert_eq!(
                self.state_victims(p, host),
                by_entries,
                "the state pool's reclaim order disagrees with the entries (host {host})"
            );
        }
    }

    fn check_host_tier(&self) {
        for (g, pool) in self.pools.iter().enumerate() {
            for b in 1..pool.landing.len() as u32 {
                assert_eq!(
                    pool.landing[b as usize],
                    self.pending_promote.contains_key(&(g as u32, b)),
                    "group {g}: block {b} landing disagrees with the queued promotions"
                );
            }
        }
        for &(g, b) in self.pending_promote.keys() {
            let pool = &self.pools[g as usize];
            assert_ne!(
                pool.holder[b as usize], NO_ENTRY,
                "group {g}: a promotion lands in block {b}, which no entry holds"
            );
        }
        if self.host.is_empty() {
            assert!(
                self.entries
                    .values()
                    .all(|e| e.host.iter().all(|&h| h == NULL_BLOCK)),
                "a host block is held without a host tier"
            );
            return;
        }
        for (g, pool) in self.host.iter().enumerate() {
            let n = pool.holder.len();
            let mut holders = vec![NO_ENTRY; n];
            for (&eid, e) in &self.entries {
                assert!(
                    e.blocks[g] == NULL_BLOCK || e.host[g] == NULL_BLOCK,
                    "group {g}: entry {eid} holds a block in both tiers"
                );
                if e.host[g] != NULL_BLOCK {
                    assert_eq!(
                        holders[e.host[g] as usize], NO_ENTRY,
                        "group {g}: host block {} held twice",
                        e.host[g]
                    );
                    holders[e.host[g] as usize] = eid;
                }
            }
            assert_eq!(holders, pool.holder, "group {g}: host holders disagree");
            let mut seen = vec![false; n];
            for &h in pool.free.iter().chain(&pool.quarantine) {
                assert_ne!(h, NULL_BLOCK, "null host block on a free list");
                assert!(!seen[h as usize], "group {g}: host block {h} freed twice");
                seen[h as usize] = true;
                assert_eq!(
                    pool.holder[h as usize], NO_ENTRY,
                    "group {g}: held host block {h} is free"
                );
            }
            for (h, (&free, &holder)) in seen.iter().zip(&pool.holder).enumerate().skip(1) {
                assert!(
                    free || holder != NO_ENTRY,
                    "group {g}: host block {h} leaked"
                );
            }
            for &h in &pool.quarantine {
                assert!(
                    self.pending_host_zero.contains(&(g as u32, h)),
                    "group {g}: quarantined host block {h} has no zero queued"
                );
            }
            if g >= self.kv_groups {
                continue;
            }
            let (mut dev, mut host) = (BTreeSet::new(), BTreeSet::new());
            let (mut dev_leaf, mut host_leaf) = (BTreeSet::new(), BTreeSet::new());
            for (&eid, e) in &self.entries {
                if e.users == 0 {
                    let k = e.tier_key.expect("an unreferenced entry is indexed");
                    let leaf = e.children.is_empty();
                    if e.blocks[g] != NULL_BLOCK {
                        dev.insert((k, eid));
                        if leaf {
                            dev_leaf.insert((k, eid));
                        }
                    }
                    if e.host[g] != NULL_BLOCK {
                        host.insert((k, eid));
                        if leaf {
                            host_leaf.insert((k, eid));
                        }
                    }
                }
            }
            assert_eq!(dev, self.dev_lru[g], "group {g}: device tier index wrong");
            assert_eq!(host, self.host_lru[g], "group {g}: host tier index wrong");
            assert_eq!(
                dev_leaf, self.dev_leaf[g],
                "group {g}: device leaf index wrong"
            );
            assert_eq!(
                host_leaf, self.host_leaf[g],
                "group {g}: host leaf index wrong"
            );
        }
    }

    // ----- internals -----

    fn reset_slot(&mut self, slot: Slot) {
        // Reset precedes every table update in execution order, so pending updates for this
        // slot would be wiped anyway; dropping them keeps a reused slot clean.
        self.pending_tables.retain(|u| u.slot != slot);
        self.pending_maint.push(Maintenance::ResetSlot { slot });
    }

    fn unmap(&mut self, seq: &mut SeqKv, g: usize, idx: usize) {
        let b = seq.blocks[g][idx];
        if b == NULL_BLOCK {
            return;
        }
        seq.blocks[g][idx] = NULL_BLOCK;
        self.pending_tables.push(TableUpdate {
            slot: seq.slot,
            group: g as u32,
            index: idx as u32,
            block: NULL_BLOCK,
        });
        self.decref(g, b);
        self.settle(g, b, Some(seq.lineage.kv_key()));
    }

    fn decref(&mut self, g: usize, b: u32) {
        let pool = &mut self.pools[g];
        let r = &mut pool.refs[b as usize];
        assert!(*r > 0, "group {g}: decref of free block {b}");
        *r -= 1;
        if *r == 0 {
            assert_eq!(
                pool.holder[b as usize], NO_ENTRY,
                "group {g}: block {b} freed while an entry holds it"
            );
            pool.free.push(b);
            // A zeroed block holds nothing to encrypt or decrypt: drop any queued crypt,
            // and any promotion into it (the zero runs first, so it would land in a free
            // block).
            pool.encrypted[b as usize] = false;
            if std::mem::take(&mut pool.landing[b as usize]) {
                self.pending_promote.remove(&(g as u32, b));
            }
            self.pending_crypt.remove(&(g as u32, b));
            self.pending_maint.push(Maintenance::Zero {
                group: g as u32,
                block: b,
            });
        }
    }

    /// Brings block `b`'s encryption in line with its ownership after a reference changed:
    /// encrypted exactly while idle. A block becomes idle or mapped again only through a
    /// sequence, whose lineage key `key` is; changes on the entry side (an entry dropping
    /// a block a sequence still maps, or a free) never need one.
    fn settle(&mut self, g: usize, b: u32, key: Option<&KvKey>) {
        let pool = &self.pools[g];
        let want = pool.idle(b);
        if pool.encrypted[b as usize] == want {
            return;
        }
        let holder = pool.holder[b as usize];
        if want && g < self.kv_groups {
            self.index_superseded(holder, g);
        }
        let key = key.expect("only a sequence moves a block between idle and mapped");
        self.pools[g].encrypted[b as usize] = want;
        if let Some(p) = self.pending_crypt.remove(&(g as u32, b)) {
            // The opposite operation was queued and has not run: the device is already
            // in the wanted state.
            debug_assert_ne!(p.encrypt, want);
            return;
        }
        // The nonce comes from the holding entry now, while one holds the block (a decrypt
        // may run after the entry was detached).
        assert_ne!(
            holder, NO_ENTRY,
            "group {g}: block {b} changes encryption with no entry holding it"
        );
        let e = &self.entries[&holder];
        let nonce = match self.coverage.get(g).copied().unwrap_or(Coverage::Chain) {
            Coverage::All => e.hash.kv_nonce(g as u32),
            // The bytes depend on the rows the attaching sequence ran, not on the hash
            // alone; or the block is a state snapshot, handed to the entry rather than
            // sealed with it: each attachment has its own nonce.
            Coverage::Chain => e.hash.kv_nonce_attached(g as u32, e.attachment[g]),
        };
        let key = match self.pending_keys.iter().position(|k| k.ct_eq(key)) {
            Some(i) => i as u32,
            None => {
                self.pending_keys.push(key.clone());
                self.pending_keys.len() as u32 - 1
            }
        };
        self.pending_crypt.insert(
            (g as u32, b),
            PendingCrypt {
                encrypt: want,
                key,
                nonce,
            },
        );
    }

    /// Returns a planned buffer nothing has written to the free list, with no zero.
    fn give_back_state(&mut self, p: usize, b: u32) {
        let pool = &mut self.pools[p];
        assert_eq!(
            pool.refs[b as usize], 1,
            "a planned buffer is the sequence's alone"
        );
        pool.refs[b as usize] = 0;
        pool.free.push(b);
    }

    /// Hands the buffer `seq` wrote at retention point `point` to the entry sealed there,
    /// if it holds no snapshot yet.
    fn attach_state_point(&mut self, seq: &mut SeqKv, point: u32, now: Millis) {
        let (Some(p), Some(st)) = (self.state, seq.state.as_mut()) else {
            return;
        };
        let len = point * self.block_size;
        let Some(&(_, b)) = st.plan.iter().find(|&&(l, _)| l == len) else {
            return;
        };
        let eid = seq.entries[point as usize - 1];
        let rank = if point == st.regen {
            RANK_REGENERATION
        } else {
            RANK_BRANCH
        };
        if self.attach_state(eid, p, b, rank, now) {
            self.pools[p].refs[b as usize] += 1;
            st.attached.push((eid, b, self.entries[&eid].attachment[p]));
        }
    }

    /// Makes `b` entry `eid`'s snapshot, unless the entry holds one already. Mints the
    /// attachment its nonce comes from; the caller counts the entry's reference.
    fn attach_state(&mut self, eid: EntryId, p: usize, b: u32, rank: u8, now: Millis) -> bool {
        let Some(entry) = self.entries.get(&eid) else {
            return false;
        };
        if entry.holds(p) {
            return false;
        }
        let attachment = self.next_attachment;
        self.next_attachment += 1;
        let entry = self.entries.get_mut(&eid).expect("entry exists");
        entry.blocks[p] = b;
        entry.attachment[p] = attachment;
        entry.state_used = now;
        entry.state_rank = rank;
        debug_assert_eq!(self.pools[p].holder[b as usize], NO_ENTRY);
        self.pools[p].holder[b as usize] = eid;
        true
    }

    /// After a row: its last write becomes the sequence's base; every other planned
    /// buffer, and the old base, loses the sequence's reference (freed, or left idle with
    /// the entry that holds it).
    fn apply_state_plan(&mut self, seq: &mut SeqKv) {
        let (Some(p), Some(st)) = (self.state, seq.state.as_mut()) else {
            return;
        };
        let plan = std::mem::take(&mut st.plan);
        let Some(&(len, last)) = plan.last() else {
            return;
        };
        let key = seq.lineage.kv_key();
        let old = std::mem::replace(&mut st.base, last);
        st.base_len = len;
        for &(_, b) in &plan[..plan.len() - 1] {
            self.decref(p, b);
            self.settle(p, b, Some(key));
        }
        if old != last && old != NULL_STATE {
            self.decref(p, old);
            self.settle(p, old, Some(key));
        }
    }

    /// A sequence leaves its slot: its plan goes back untouched; a retained one keeps its
    /// state at the continuation point (its base as it is, or a state saved from its
    /// slot when accepted drafts crossed that boundary after the base); then its base
    /// loses the sequence's reference.
    fn release_state(&mut self, seq: &mut SeqKv, retain: bool, now: Millis) {
        let (Some(p), Some(st)) = (self.state, seq.state.as_mut()) else {
            return;
        };
        for (_, b) in std::mem::take(&mut st.plan) {
            if b != st.base {
                self.give_back_state(p, b);
            }
        }
        let point = seq.entries.len() as u32;
        let len = point * self.block_size;
        if self.policy.enabled && retain && point > 0 && len >= st.base_len {
            let eid = seq.entries[point as usize - 1];
            let open = self.entries.get(&eid).is_some_and(|e| !e.holds(p));
            if open {
                let exclusive = st.base != NULL_STATE
                    && self.pools[p].refs[st.base as usize] == 1
                    && self.pools[p].holder[st.base as usize] == NO_ENTRY;
                let buffer = if len == st.base_len || exclusive {
                    Some(st.base)
                } else {
                    self.alloc_state()
                };
                if let Some(b) = buffer {
                    if len != st.base_len {
                        self.pending_maint.push(Maintenance::SaveState {
                            slot: seq.slot,
                            len,
                            buffer: b,
                        });
                        self.saved_states += 1;
                    }
                    let attached = self.attach_state(eid, p, b, RANK_CONTINUATION, now);
                    debug_assert!(attached, "the entry was open");
                    if b == st.base {
                        // The entry's reference beside the sequence's, which goes below.
                        self.pools[p].refs[b as usize] += 1;
                    } else {
                        // The fresh buffer's reference is the entry's.
                        self.settle(p, b, Some(seq.lineage.kv_key()));
                    }
                }
            }
        }
        if self.policy.enabled && retain {
            // By attachment, not by buffer: a snapshot demoted while the sequence ran,
            // or promoted since into another buffer, is still the one it left.
            for &(eid, _, attachment) in &st.attached {
                if let Some(e) = self.entries.get_mut(&eid)
                    && e.attachment[p] == attachment
                {
                    e.state_used = now;
                }
            }
        }
        if st.base != NULL_STATE {
            let b = st.base;
            self.decref(p, b);
            self.settle(p, b, Some(seq.lineage.kv_key()));
        }
    }

    /// A free state buffer: from the free list, else by demoting (with a host tier) or
    /// taking back the first idle snapshot to go ([`StateVictim`]).
    fn alloc_state(&mut self) -> Option<u32> {
        let p = self.state?;
        loop {
            if let Some(b) = self.pools[p].free.pop() {
                self.pools[p].refs[b as usize] = 1;
                return Some(b);
            }
            let victims = self.state_victim_keys(p, false);
            let &(awaited, needed, _, _, first, buffer) = victims.iter().min()?;
            // Nobody is about to resume from it: it takes no host snapshot's place.
            if !awaited && !needed {
                let host = if self.settled_state(p, buffer) {
                    self.free_host_block(p)
                } else {
                    None
                };
                if let Some(h) = host {
                    self.move_state_to_host(p, first, h);
                } else {
                    self.detach_block(first, p);
                    self.stripped_states += 1;
                }
                continue;
            }
            let demoted = self.has_host_tier()
                && victims
                    .iter()
                    .filter(|v| self.settled_state(p, v.5))
                    .min()
                    .is_some_and(|v| self.demote_state(p, v.4));
            if !demoted {
                self.detach_block(first, p);
                self.stripped_states += 1;
            }
        }
    }

    /// Idle snapshots on the device (`host` false) or the host tier, in the order they
    /// are reclaimed: those not awaited before those awaited, then least recently used
    /// first, then by retention point, as `(last use, rank, entry, buffer)`. None an
    /// admission is promoting into. Found
    /// through the pool's holders, so the cost is the state pool's size and not the
    /// cache's: few entries hold a snapshot.
    fn state_victims(&self, p: usize, host: bool) -> Vec<(Millis, u8, EntryId, u32)> {
        let mut keys = self.state_victim_keys(p, host);
        keys.sort_unstable();
        keys.into_iter()
            .map(|(_, _, used, rank, eid, b)| (used, rank, eid, b))
            .collect()
    }

    /// [`Self::state_victims`] unordered, each with its reclaim order's key first (whether
    /// it is awaited): the first reclaimed is the least, so a caller after one victim
    /// takes the minimum rather than sorting them all.
    fn state_victim_keys(&self, p: usize, host: bool) -> Vec<StateVictim> {
        let pool = &self.pools[p];
        let holders = if host {
            &self.host[p].holder
        } else {
            &pool.holder
        };
        holders
            .iter()
            .enumerate()
            .skip(1)
            .filter(|&(b, &eid)| {
                eid != NO_ENTRY && (host || (pool.idle(b as u32) && !pool.landing[b]))
            })
            .filter_map(|(b, &eid)| {
                let e = &self.entries[&eid];
                (e.shield == 0).then_some((
                    e.awaited > 0,
                    self.needed(eid),
                    e.state_used,
                    e.state_rank,
                    eid,
                    b as u32,
                ))
            })
            .collect()
    }

    /// Whether an idle snapshot is ciphertext on the device as the next step begins.
    fn settled_state(&self, p: usize, b: u32) -> bool {
        let pool = &self.pools[p];
        pool.encrypted[b as usize]
            && !pool.landing[b as usize]
            && !self.pending_crypt.contains_key(&(p as u32, b))
    }

    /// Moves entry `eid`'s settled snapshot to the host tier, its device buffer freed.
    fn demote_state(&mut self, p: usize, eid: EntryId) -> bool {
        let Some(h) = self.alloc_state_host(p) else {
            return false;
        };
        self.move_state_to_host(p, eid, h);
        true
    }

    /// Queues the copy of entry `eid`'s settled snapshot to host buffer `h`, which it owns
    /// from here on, and frees its device buffer.
    fn move_state_to_host(&mut self, p: usize, eid: EntryId, h: u32) {
        let e = self.entries.get_mut(&eid).expect("demoted entry exists");
        let b = std::mem::replace(&mut e.blocks[p], NULL_STATE);
        e.host[p] = h;
        self.host[p].holder[h as usize] = eid;
        self.pools[p].holder[b as usize] = NO_ENTRY;
        self.pending_demote.push(Maintenance::Demote {
            group: p as u32,
            block: b,
            host: h,
        });
        self.decref(p, b);
        self.tier.demoted_blocks += 1;
    }

    /// A free host state buffer, taking back the first host snapshot to go ([`StateVictim`])
    /// if there is none (its entry stays).
    fn alloc_state_host(&mut self, p: usize) -> Option<u32> {
        loop {
            if let Some(h) = self.host[p].free.pop() {
                self.pending_host_zero.remove(&(p as u32, h));
                return Some(h);
            }
            let &(_, _, _, _, eid, _) = self.state_victim_keys(p, true).iter().min()?;
            self.detach_block(eid, p);
            self.tier.host_drops += 1;
        }
    }

    fn alloc_block(&mut self, g: usize) -> Option<u32> {
        if self.state == Some(g) {
            return self.alloc_state();
        }
        loop {
            if let Some(b) = self.pools[g].free.pop() {
                self.pools[g].refs[b as usize] = 1;
                return Some(b);
            }
            if let Some(&(_, eid)) = self.dev_superseded[g].first() {
                let b = self.entries[&eid].blocks[g];
                if self.block_settled(g, b)
                    && let Some(h) = self.free_host_block(g)
                {
                    self.move_to_host(eid, g, h);
                } else {
                    self.detach_block(eid, g);
                    self.stripped_windows += 1;
                }
                self.lru_refresh(eid);
                continue;
            }
            let reclaimed = if self.has_host_tier() {
                self.reclaim(g)
            } else {
                self.evict_one()
            };
            if !reclaimed && !self.strip_window(g) {
                return None;
            }
        }
    }

    fn expired(&self, eid: EntryId, now: Millis) -> bool {
        let e = &self.entries[&eid];
        now.saturating_sub(e.created) >= self.policy.max_age_ms
            || (e.users == 0 && now.saturating_sub(e.last_used) >= self.policy.idle_ttl_ms)
    }

    fn lru_refresh(&mut self, eid: EntryId) {
        let e = self.entries.get_mut(&eid).expect("entry");
        if let Some(k) = e.lru_key.take() {
            self.lru.remove(&k);
        }
        if e.users == 0 && e.children.is_empty() {
            let k = (e.last_used, eid);
            e.lru_key = Some(k);
            self.lru.insert(k);
        }
        if self.host.is_empty() {
            return;
        }
        if let Some(k) = e.tier_key.take() {
            for g in 0..self.dev_lru.len() {
                self.dev_lru[g].remove(&(k, eid));
                self.host_lru[g].remove(&(k, eid));
                self.dev_leaf[g].remove(&(k, eid));
                self.host_leaf[g].remove(&(k, eid));
            }
        }
        if e.users == 0 {
            let k = e.last_used;
            e.tier_key = Some(k);
            let leaf = e.children.is_empty();
            for g in 0..self.dev_lru.len() {
                if e.blocks[g] != NULL_BLOCK {
                    self.dev_lru[g].insert((k, eid));
                    if leaf {
                        self.dev_leaf[g].insert((k, eid));
                    }
                }
                if e.host[g] != NULL_BLOCK {
                    self.host_lru[g].insert((k, eid));
                    if leaf {
                        self.host_leaf[g].insert((k, eid));
                    }
                }
            }
        }
    }

    /// Whether the window of every sliding group is attached for a hit of `m` blocks along
    /// `chain`.
    fn window_covered(&self, chain: &[EntryId], m: u32) -> bool {
        self.hit_covered(m, chain[..m as usize].iter().rev().copied())
    }

    /// Whether `m` blocks are a hit, given the chain's entries from index `m - 1`
    /// downward: every sliding group's window before the boundary attached (and valid
    /// far enough back, where chain-covered), and with a recurrent state the boundary's
    /// snapshot. Reads no entry below the widest window's first block, so its cost is
    /// bounded by that window and not by `m`.
    fn hit_covered(&self, m: u32, mut downward: impl Iterator<Item = EntryId>) -> bool {
        let bs = self.block_size;
        let lo = |att: &AttentionKind| att.first_visible(m * bs) / bs;
        let snapshot = if self.state.is_some() {
            m.saturating_sub(1)
        } else {
            m
        };
        let first = self
            .attention
            .iter()
            .filter(|att| **att != AttentionKind::Full)
            .map(lo)
            .fold(snapshot, u32::min);
        for idx in (first..m).rev() {
            let eid = downward.next().expect("a chain entry per block of the hit");
            let e = &self.entries[&eid];
            if let Some(p) = self.state
                && idx == m - 1
                && !e.holds(p)
            {
                return false;
            }
            for (g, att) in self.attention.iter().enumerate() {
                if *att == AttentionKind::Full || idx < lo(att) {
                    continue;
                }
                if !e.holds(g) || e.valid_from[g] > self.window_floor(m, idx) {
                    return false;
                }
            }
        }
        true
    }

    /// The first position of block `idx` that a hit at boundary `point` reads at full
    /// chain depth: a chain-covered block serves the hit only if it is valid from there.
    fn window_floor(&self, point: u32, idx: u32) -> u32 {
        let bs = self.block_size;
        let top = self.chain.map_or(0, |c| c.top);
        (point * bs).saturating_sub(top).max(idx * bs)
    }

    /// Attaches `seq`'s sliding-window blocks covering the window before boundary `point`
    /// to the entries sealed there, where an entry has none yet. Returns what it attached.
    ///
    /// With a window chain the point is attached only if the sequence's chain is valid at
    /// every layer on that window, and then in every sliding group: a retained point
    /// carries all of its windows or none. A chain-covered block an entry already holds
    /// that is not valid far enough back for this point is replaced by the sequence's.
    fn attach_window(&mut self, seq: &SeqKv, point: u32) -> Vec<(EntryId, usize, u32)> {
        let mut attached = Vec::new();
        if point == 0 || point > seq.entries.len() as u32 {
            return attached;
        }
        let bs = self.block_size;
        if let Some(c) = self.chain
            && seq.deep_from > (point * bs).saturating_sub(c.top)
        {
            return attached;
        }
        for g in 0..self.kv_groups {
            if self.attention[g] == AttentionKind::Full {
                continue;
            }
            let chained = self.coverage[g] == Coverage::Chain;
            let lo = self.attention[g].first_visible(point * bs) / bs;
            for idx in lo..point {
                let eid = seq.entries[idx as usize];
                let Some(b) = seq.blocks[g].get(idx as usize).copied() else {
                    continue;
                };
                if b == NULL_BLOCK {
                    continue;
                }
                let Some(entry) = self.entries.get(&eid) else {
                    continue;
                };
                if entry.holds(g) {
                    if !chained
                        || entry.blocks[g] == b
                        || entry.valid_from[g] <= self.window_floor(point, idx)
                    {
                        continue;
                    }
                    self.detach_block(eid, g);
                }
                let attachment = if chained {
                    self.next_attachment += 1;
                    self.next_attachment - 1
                } else {
                    0
                };
                let entry = self.entries.get_mut(&eid).expect("entry exists");
                entry.blocks[g] = b;
                if chained {
                    entry.valid_from[g] = seq.deep_from;
                    entry.attachment[g] = attachment;
                }
                let pool = &mut self.pools[g];
                debug_assert_eq!(pool.holder[b as usize], NO_ENTRY);
                pool.holder[b as usize] = eid;
                pool.refs[b as usize] += 1;
                attached.push((eid, g, b));
            }
        }
        attached
    }

    /// The blocks of sliding group `g` a hit at boundary `point` needs, as the first one.
    fn window_start(&self, g: usize, point: u32) -> u32 {
        self.attention[g].first_visible(point * self.block_size) / self.block_size
    }

    /// Makes the boundary ending entry `eid`'s block a current point: a sequence resumes
    /// there, or has retained it.
    fn retain_point(&mut self, eid: EntryId) {
        if let Some(e) = self.entries.get_mut(&eid) {
            e.point = true;
            self.need_window(eid);
        }
    }

    /// Takes the window before the boundary ending `eid`'s block off the superseded ones.
    fn need_window(&mut self, eid: EntryId) {
        let point = self.entries[&eid].depth + 1;
        let starts = self.window_starts(point);
        let first = starts.iter().map(|&(_, lo)| lo).min().unwrap_or(point);
        let mut cur = Some(eid);
        for idx in (first..point).rev() {
            let Some(id) = cur else { break };
            for &(g, lo) in &starts {
                if idx >= lo && self.entries[&id].superseded[g] != 0 {
                    self.set_superseded(id, g, 0);
                }
            }
            cur = self.entries[&id].parent;
        }
    }

    /// Per sliding group, the first block a hit at boundary `point` needs.
    fn window_starts(&self, point: u32) -> Vec<(usize, u32)> {
        (0..self.kv_groups)
            .filter(|&g| self.attention[g] != AttentionKind::Full)
            .map(|g| (g, self.window_start(g, point)))
            .collect()
    }

    /// Whether requests may resume from the boundary ending `eid`'s block: it is a current
    /// point, or the chain branches there.
    fn needed(&self, eid: EntryId) -> bool {
        let e = &self.entries[&eid];
        e.point || e.children.len() > 1
    }

    /// Gives up the points behind boundary `point`, which `seq` has just retained: a
    /// continuation resumes there or later. All but the one it holds for a later request.
    fn supersede(&mut self, seq: &mut SeqKv, point: u32) {
        let line = std::mem::take(&mut seq.line);
        for eid in line {
            let Some(e) = self.entries.get_mut(&eid) else {
                continue;
            };
            if e.depth + 1 >= point || e.depth + 1 == seq.held {
                seq.line.push(eid);
                continue;
            }
            e.point = false;
            self.judge(eid);
        }
    }

    /// Marks the window blocks that only the boundary ending `eid`'s block needed, if it
    /// is no longer one to resume from. The nearest such boundary after it needs
    /// everything any later one does, so this reads two windows' entries, whatever the
    /// chain's length.
    fn judge(&mut self, eid: EntryId) {
        if self.needed(eid) {
            return;
        }
        let point = self.entries[&eid].depth + 1;
        let starts = self.window_starts(point);
        let Some(first) = starts.iter().map(|&(_, lo)| lo).min() else {
            return;
        };
        // The next boundary needed after it, if its window reaches back before `point`.
        let reaches = |m: &Self, n: u32| starts.iter().any(|&(g, _)| m.window_start(g, n) < point);
        let mut next = None;
        let mut cur = eid;
        while let Some(&child) = self.entries[&cur].children.first() {
            let boundary = self.entries[&child].depth + 1;
            if !reaches(self, boundary) {
                break;
            }
            if self.needed(child) {
                next = Some(boundary);
                break;
            }
            cur = child;
        }
        // Per group, the first block needed: what it is from there on, going down.
        let mut keep: Vec<u32> = (starts.iter())
            .map(|&(g, _)| next.map_or(point, |n| self.window_start(g, n)))
            .collect();
        let mut marks = Vec::new();
        let mut cur = Some(eid);
        for idx in (first..point).rev() {
            let Some(id) = cur else { break };
            let needed = self.needed(id);
            let e = &self.entries[&id];
            for (keep, &(g, lo)) in keep.iter_mut().zip(&starts) {
                if needed {
                    *keep = (*keep).min(self.window_start(g, idx + 1));
                }
                if idx >= lo && idx < *keep && e.holds(g) && e.superseded[g] == 0 {
                    marks.push((id, g));
                }
            }
            cur = e.parent;
        }
        // The oldest first, so that what is left of them still serves the latest points.
        for (eid, g) in marks.into_iter().rev() {
            self.set_superseded(eid, g, self.next_mark);
            self.next_mark += 1;
        }
    }

    /// Sets when `eid`'s block of group `g` was superseded (0: it is needed).
    fn set_superseded(&mut self, eid: EntryId, g: usize, mark: u64) {
        let e = self.entries.get_mut(&eid).expect("entry exists");
        let old = std::mem::replace(&mut e.superseded[g], mark);
        if old != 0 {
            self.dev_superseded[g].remove(&(old, eid));
            self.host_superseded[g].remove(&(old, eid));
        }
        self.index_superseded(eid, g);
    }

    /// Lists `eid`'s block of group `g`, if it is superseded, where it can be taken from.
    fn index_superseded(&mut self, eid: EntryId, g: usize) {
        let e = &self.entries[&eid];
        let key = (e.superseded[g], eid);
        if key.0 == 0 {
            return;
        }
        if e.blocks[g] != NULL_BLOCK && self.pools[g].idle(e.blocks[g]) {
            self.dev_superseded[g].insert(key);
        }
        if e.host[g] != NULL_BLOCK {
            self.host_superseded[g].insert(key);
        }
    }

    /// Takes group `g`'s block away from an entry that stays, wherever it is: a device
    /// block is freed and zeroed once no sequence maps it, a host block at once.
    fn detach_block(&mut self, eid: EntryId, g: usize) {
        if g < self.kv_groups {
            self.set_superseded(eid, g, 0);
        }
        let entry = self.entries.get_mut(&eid).expect("entry exists");
        let b = std::mem::replace(&mut entry.blocks[g], NULL_BLOCK);
        let h = std::mem::replace(&mut entry.host[g], NULL_BLOCK);
        entry.valid_from[g] = 0;
        entry.attachment[g] = 0;
        if b != NULL_BLOCK {
            self.pools[g].holder[b as usize] = NO_ENTRY;
            self.decref(g, b);
            self.settle(g, b, None);
        }
        if h != NULL_BLOCK {
            self.free_host(g, h, false);
        }
    }

    /// Whether the boundary ending entry `eid`'s block is a valid hit: the entry and its
    /// ancestors, as far as the hit's windows reach, judged as a lookup that matched its
    /// chain would judge them. The eviction cascade asks this of every ancestor of a
    /// dropped leaf in turn, so it must not walk to the root.
    fn is_hit_point(&self, eid: EntryId) -> bool {
        let mut cur = Some(eid);
        let ancestors = std::iter::from_fn(|| {
            let id = cur?;
            cur = self.entries[&id].parent;
            Some(id)
        });
        self.hit_covered(self.entries[&eid].depth + 1, ancestors)
    }

    fn evict_one(&mut self) -> bool {
        let Some(&(_, eid)) = self.lru.iter().next() else {
            return false;
        };
        self.drop_leaf(eid);
        self.evictions += 1;
        true
    }

    /// Removes an unreferenced leaf, then the ancestors that became unreferenced leaves
    /// and are not valid hit points themselves.
    fn drop_leaf(&mut self, eid: EntryId) {
        let mut parent = self.entries[&eid].parent;
        self.remove_entry(eid);
        while let Some(p) = parent {
            let e = &self.entries[&p];
            if e.users == 0 && e.children.is_empty() && !self.is_hit_point(p) {
                parent = e.parent;
                self.remove_entry(p);
            } else {
                break;
            }
        }
    }

    /// Drops the least recently used unreferenced entry holding a block of group `g` on
    /// the host (`host`) or the device: a leaf if there is one, with the eviction cascade;
    /// otherwise the first one, with its subtree, whose every entry is unreferenced too.
    /// Returns false if there is none.
    fn drop_from(&mut self, g: usize, host: bool) -> bool {
        let (set, leaves) = if host {
            (&self.host_lru[g], &self.host_leaf[g])
        } else {
            (&self.dev_lru[g], &self.dev_leaf[g])
        };
        let Some(&(_, first)) = set.iter().next() else {
            return false;
        };
        match leaves.iter().next() {
            Some(&(_, eid)) => self.drop_leaf(eid),
            None => self.remove_subtree(first),
        }
        true
    }

    /// Makes room in device group `g` with a host tier: demotes the least recently used
    /// demotable entry holding a block of `g`, or, if none can be demoted, drops one.
    fn reclaim(&mut self, g: usize) -> bool {
        let candidate = self.dev_lru[g]
            .iter()
            .map(|&(_, e)| e)
            .find(|&e| self.settled(e));
        if let Some(eid) = candidate
            && self.demote(eid)
        {
            return true;
        }
        let dropped = self.drop_from(g, false);
        if dropped {
            self.tier.device_drops += 1;
        }
        dropped
    }

    /// Whether every device block of an unreferenced entry is ciphertext on the device
    /// as the next step begins: encrypted, with no encryption, decryption or promotion
    /// queued for it.
    fn settled(&self, eid: EntryId) -> bool {
        let e = &self.entries[&eid];
        e.blocks[..self.kv_groups]
            .iter()
            .enumerate()
            .all(|(g, &b)| b == NULL_BLOCK || self.block_settled(g, b))
    }

    /// [`KvManager::settled`] for one block a cache entry holds.
    fn block_settled(&self, g: usize, b: u32) -> bool {
        let pool = &self.pools[g];
        pool.encrypted[b as usize]
            && !pool.landing[b as usize]
            && !self.pending_crypt.contains_key(&(g as u32, b))
    }

    /// Takes one idle device block of sliding group `g` from the entry that holds it, for
    /// an allocation that nothing unreferenced is left to make room for: the least
    /// recently used entry holding a block of `g` that no sequence maps, whether or not a
    /// running sequence's chain passes through it (such an entry cannot be evicted, and a
    /// sequence never reads the windows of retained points behind its own window). The
    /// entry stays; the point whose window the block completed is no longer a hit. A
    /// full-attention block is never taken (every entry holds its own), nor one of an
    /// entry an admission is promoting into ([`KvManager::protect`]).
    ///
    /// So the window blocks a sliding group cannot give back are exactly those running
    /// sequences map: each sequence's live window, at most `ceil((window - 1) / B) + 1`
    /// blocks between steps, and what a step's rows add.
    fn strip_window(&mut self, g: usize) -> bool {
        if self.attention[g] == AttentionKind::Full {
            return false;
        }
        let pool = &self.pools[g];
        let victim = (1..pool.refs.len())
            .filter(|&b| pool.idle(b as u32) && !pool.landing[b])
            .map(|b| {
                let eid = pool.holder[b];
                (self.entries[&eid].last_used, eid, b as u32)
            })
            .filter(|&(_, eid, _)| self.entries[&eid].shield == 0)
            .min();
        let Some((_, eid, _)) = victim else {
            return false;
        };
        self.detach_block(eid, g);
        self.lru_refresh(eid);
        self.stripped_windows += 1;
        true
    }

    /// Counts a transient user on `eid` and every ancestor, so nothing an eviction,
    /// demotion, host drop or window strip does meanwhile removes them or their blocks.
    fn protect(&mut self, eid: EntryId) {
        let mut cur = Some(eid);
        while let Some(id) = cur {
            let e = self.entries.get_mut(&id).expect("protected entry exists");
            e.users += 1;
            e.shield += 1;
            cur = e.parent;
            self.lru_refresh(id);
        }
    }

    /// Undoes [`KvManager::protect`].
    fn unprotect(&mut self, eid: EntryId) {
        let mut cur = Some(eid);
        while let Some(id) = cur {
            let e = self.entries.get_mut(&id).expect("protected entry exists");
            e.users -= 1;
            e.shield -= 1;
            cur = e.parent;
            self.lru_refresh(id);
        }
    }

    /// Moves an unreferenced, settled entry's device blocks to the host tier: queues each
    /// block's copy and frees (zeroes) the device block. Returns false, changing nothing,
    /// if the host tier cannot take it.
    fn demote(&mut self, eid: EntryId) -> bool {
        self.protect(eid);
        let groups: Vec<usize> = (0..self.kv_groups)
            .filter(|&g| self.entries[&eid].blocks[g] != NULL_BLOCK)
            .collect();
        let mut got = Vec::with_capacity(groups.len());
        for g in groups {
            match self.alloc_host(g) {
                Some(h) => got.push((g, h)),
                None => {
                    // Nothing has written them: they go back as they were (a cancelled
                    // zero included, which the next demotion into them cancels again).
                    for (g, h) in got {
                        self.host[g].free.push(h);
                        self.pending_host_zero.insert((g as u32, h));
                    }
                    self.unprotect(eid);
                    return false;
                }
            }
        }
        for (g, h) in got {
            self.move_to_host(eid, g, h);
        }
        self.tier.demoted_entries += 1;
        self.unprotect(eid);
        true
    }

    /// Moves entry `eid`'s settled device block of group `g` into host block `h`, which is
    /// off the free list, and frees the device block.
    fn move_to_host(&mut self, eid: EntryId, g: usize, h: u32) {
        let e = self.entries.get_mut(&eid).expect("demoted entry exists");
        let d = std::mem::replace(&mut e.blocks[g], NULL_BLOCK);
        e.host[g] = h;
        let mark = e.superseded[g];
        self.set_superseded(eid, g, mark);
        self.host[g].holder[h as usize] = eid;
        self.pools[g].holder[d as usize] = NO_ENTRY;
        self.pending_demote.push(Maintenance::Demote {
            group: g as u32,
            block: d,
            host: h,
        });
        self.decref(g, d);
        self.tier.demoted_blocks += 1;
    }

    /// A host block of group `g` nothing holds, taken off the free list; `None` without a
    /// host tier too.
    fn free_host_block(&mut self, g: usize) -> Option<u32> {
        let h = self.host.get_mut(g)?.free.pop()?;
        // The demotion that takes it overwrites every byte.
        self.pending_host_zero.remove(&(g as u32, h));
        Some(h)
    }

    /// A free host block of group `g`, dropping host-tier entries if there is none.
    fn alloc_host(&mut self, g: usize) -> Option<u32> {
        loop {
            if let Some(h) = self.free_host_block(g) {
                return Some(h);
            }
            if let Some(&(_, eid)) = self.host_superseded[g].first() {
                self.detach_block(eid, g);
                self.lru_refresh(eid);
                self.tier.host_drops += 1;
                continue;
            }
            if !self.drop_from(g, true) {
                return None;
            }
            self.tier.host_drops += 1;
        }
    }

    /// Releases host block `h` of group `g`: queues its zero, and returns it to the free
    /// list, or, when a queued promotion still reads it (`read_later`), to the quarantine.
    fn free_host(&mut self, g: usize, h: u32, read_later: bool) {
        let pool = &mut self.host[g];
        pool.holder[h as usize] = NO_ENTRY;
        if read_later {
            pool.quarantine.push(h);
        } else {
            pool.free.push(h);
        }
        self.pending_host_zero.insert((g as u32, h));
    }

    /// Promotes every demoted block a hit of `m` blocks along `chain` maps (every
    /// full-attention block, a sliding group's window). Returns false when the device
    /// cannot take one; what was promoted stays promoted.
    fn promote_hit(&mut self, chain: &[EntryId], m: u32) -> bool {
        let bs = self.block_size;
        if let Some(p) = self.state
            && let Some(&eid) = chain[..m as usize].last()
            && self.entries[&eid].host[p] != NULL_STATE
            && !self.promote(eid, p)
        {
            return false;
        }
        for (idx, &eid) in chain[..m as usize].iter().enumerate() {
            for g in 0..self.kv_groups {
                let lo = self.attention[g].first_visible(m * bs) / bs;
                if (idx as u32) >= lo
                    && self.entries[&eid].host[g] != NULL_BLOCK
                    && !self.promote(eid, g)
                {
                    return false;
                }
            }
        }
        true
    }

    /// Moves group `g`'s block of a protected entry from the host tier to a fresh device
    /// block. The device block holds the entry's ciphertext once the queued copy has run;
    /// mapping it then queues its decryption.
    fn promote(&mut self, eid: EntryId, g: usize) -> bool {
        let Some(d) = self.alloc_block(g) else {
            return false;
        };
        let e = self.entries.get_mut(&eid).expect("promoted entry exists");
        let h = std::mem::replace(&mut e.host[g], NULL_BLOCK);
        e.blocks[g] = d;
        let pool = &mut self.pools[g];
        pool.holder[d as usize] = eid;
        pool.encrypted[d as usize] = true;
        pool.landing[d as usize] = true;
        self.pending_promote.insert((g as u32, d), h);
        self.free_host(g, h, true);
        self.tier.promoted_blocks += 1;
        true
    }

    fn remove_subtree(&mut self, eid: EntryId) {
        let children = self.entries[&eid].children.clone();
        for c in children {
            self.remove_subtree(c);
        }
        self.remove_entry(eid);
    }

    fn remove_entry(&mut self, eid: EntryId) {
        let e = self.entries.remove(&eid).expect("entry");
        debug_assert!(e.children.is_empty());
        if let Some(k) = e.lru_key {
            self.lru.remove(&k);
        }
        if let Some(k) = e.tier_key {
            for g in 0..self.dev_lru.len() {
                self.dev_lru[g].remove(&(k, eid));
                self.host_lru[g].remove(&(k, eid));
                self.dev_leaf[g].remove(&(k, eid));
                self.host_leaf[g].remove(&(k, eid));
            }
        }
        for (g, &mark) in e.superseded.iter().enumerate().take(self.kv_groups) {
            self.dev_superseded[g].remove(&(mark, eid));
            self.host_superseded[g].remove(&(mark, eid));
        }
        if self.map.get(&e.hash) == Some(&eid) {
            self.map.remove(&e.hash);
        }
        for (g, &b) in e.blocks.iter().enumerate() {
            if b != NULL_BLOCK {
                self.pools[g].holder[b as usize] = NO_ENTRY;
                self.decref(g, b);
                self.settle(g, b, None);
            }
        }
        for (g, &h) in e.host.iter().enumerate() {
            if h != NULL_BLOCK {
                self.free_host(g, h, false);
            }
        }
        if let Some(p) = e.parent
            && let Some(parent) = self.entries.get_mut(&p)
        {
            parent.children.retain(|c| *c != eid);
            if parent.children.len() == 1 {
                self.judge(p);
            }
            self.lru_refresh(p);
        }
    }

    /// Seals the sequence's next full block: reuses an existing entry for its hash or
    /// creates one holding the sequence's full-attention blocks. Returns false if the
    /// sequence's chain is no longer anchored in the cache (an ancestor was detached).
    fn seal_next(&mut self, seq: &mut SeqKv, id: SeqId, now: Millis) -> bool {
        let idx = seq.entries.len();
        let parent = if idx == 0 {
            None
        } else {
            let p = seq.entries[idx - 1];
            if !self.entries.contains_key(&p) {
                return false;
            }
            Some(p)
        };
        let h = seq.hashes[idx];
        if let Some(&eid) = self.map.get(&h) {
            if self.expired(eid, now) {
                self.remove_subtree(eid);
            } else if self.entries[&eid].parent == parent {
                let e = self.entries.get_mut(&eid).expect("entry");
                e.users += 1;
                e.last_used = now;
                self.lru_refresh(eid);
                seq.entries.push(eid);
                return true;
            } else {
                return false;
            }
        }
        let groups = self.pools.len();
        let eid = self.next_entry;
        self.next_entry += 1;
        let mut blocks = vec![NULL_BLOCK; groups];
        for (g, slot) in blocks.iter_mut().enumerate().take(self.kv_groups) {
            if self.attention[g] == AttentionKind::Full {
                let b = seq.blocks[g][idx];
                debug_assert_ne!(b, NULL_BLOCK);
                let pool = &mut self.pools[g];
                debug_assert_eq!(pool.holder[b as usize], NO_ENTRY);
                pool.holder[b as usize] = eid;
                pool.refs[b as usize] += 1;
                *slot = b;
            }
        }
        self.entries.insert(
            eid,
            Entry {
                hash: h,
                parent,
                depth: idx as u32,
                children: Vec::new(),
                users: 1,
                blocks,
                host: vec![NULL_BLOCK; groups],
                created: now,
                last_used: now,
                lru_key: None,
                tier_key: None,
                valid_from: vec![0; groups],
                attachment: vec![0; groups],
                shield: 0,
                superseded: vec![0; groups],
                point: false,
                state_used: now,
                state_rank: RANK_BRANCH,
                awaited: 0,
            },
        );
        self.map.insert(h, eid);
        if let Some(p) = parent {
            let parent = self.entries.get_mut(&p).expect("parent");
            parent.children.push(eid);
            if parent.children.len() == 2 {
                self.need_window(p);
            }
            self.lru_refresh(p);
        }
        seq.entries.push(eid);
        if !seq.retain {
            self.private_entries.entry(id).or_default().push(eid);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{DecoderChain, Geometry, mimo_like_spec};

    fn salt() -> Lineage {
        lineage(9)
    }

    fn lineage(n: u8) -> Lineage {
        use crate::secret::{BootKey, CacheKey, SaltDeriver};
        SaltDeriver::with_boot_key(BootKey::from_bytes([0; 32]))
            .lineage(&CacheKey::from_bytes([n; 32]))
    }

    #[test]
    fn sliding_blocks_leave_the_window_and_are_zeroed() {
        // Block 4, window 6: at a sealed boundary of 16 the window starts at position 11,
        // so blocks 0 and 1 (positions 0..8) are released.
        let spec = mimo_like_spec(Geometry::default(), 6, 6);
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..40).collect();
        kv.admit(1, Prefix::plain(&salt(), &tokens), true, 40, 0);
        assert!(kv.allocate(1, 17));
        kv.take_pending();
        kv.commit(1, 17, &tokens, 0);
        let PendingWork {
            maintenance: maint,
            table_updates: tables,
            ..
        } = kv.take_pending();
        let zeroed: Vec<(u32, u32)> = maint
            .iter()
            .filter_map(|m| match *m {
                Maintenance::Zero { group, block } => Some((group, block)),
                _ => None,
            })
            .collect();
        // Groups 1 and 2 are sliding: two blocks each; group 0 keeps everything.
        assert_eq!(zeroed.iter().filter(|z| z.0 == 0).count(), 0);
        assert_eq!(zeroed.iter().filter(|z| z.0 == 1).count(), 2);
        assert_eq!(zeroed.iter().filter(|z| z.0 == 2).count(), 2);
        assert!(tables.iter().all(|t| t.block == NULL_BLOCK && t.index < 2));
        kv.check_invariants();
    }

    /// Block 4, a chain of 3 layers of window 3 under a drafter window of 4: the top layer
    /// starts 3 before a target and the bottom one 7. A prompt whose last token is within
    /// the bottom layer's reach of the start is run whole, so the windows before its
    /// first boundary are valid at every layer and a preemption retains them; started as
    /// a triangle, the top layer would begin at position 3 and they would not be.
    #[test]
    fn a_gap_shorter_than_a_triangle_is_run_whole() {
        use crate::mock::deepseek_like_spec;
        let spec = deepseek_like_spec(
            Geometry::default(),
            DecoderChain {
                ratio: 2,
                window: 3,
                depth: 3,
            },
        );
        let tokens: Vec<u32> = (0..8).collect();
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        kv.admit(1, Prefix::plain(&salt(), &tokens[..7]), false, 7, 0);
        assert!(kv.allocate(1, 7));
        assert_eq!(kv.chain_row(1, 0, 7, 6), 0);
        kv.commit(1, 7, &tokens, 0);
        kv.release(1, Release::Preempt, 0);
        kv.check_invariants();
        assert_eq!(kv.lookup(Prefix::plain(&salt(), &tokens), 0), 4);

        // A target past the reach starts a triangle instead: its top layer at 7, so a
        // first chunk of 6 leaves no chain layer whole before boundary 4, and a
        // preemption there retains no point.
        let tokens: Vec<u32> = (100..111).collect();
        kv.admit(2, Prefix::plain(&lineage(3), &tokens), false, 11, 0);
        assert!(kv.allocate(2, 6));
        assert_eq!(kv.chain_row(2, 0, 6, 10), 7);
        kv.commit(2, 6, &tokens, 0);
        kv.release(2, Release::Preempt, 0);
        kv.check_invariants();
        assert_eq!(kv.lookup(Prefix::plain(&lineage(3), &tokens), 0), 0);
    }

    /// Evicting the leaf of a long conversation cascades through every ancestor that is
    /// no hit point: all of them here, the one retained point being the leaf's own
    /// boundary. Each ancestor is judged by the entries its windows reach (65 at these
    /// proportions, block 16 under windows of 1,024), so the cascade over a chain of
    /// 8,192 blocks, a prompt of 131,072 tokens, is one allocation's work and not a walk
    /// to the root from every one of them.
    #[test]
    fn evicting_a_long_chain_cascades_to_the_root() {
        const BLOCKS: u32 = 8192;
        let mut spec = mimo_like_spec(
            Geometry::default().block_size(16).num_blocks(BLOCKS + 2),
            1024,
            1024,
        );
        spec.max_model_len = BLOCKS * 16 + 64;
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..BLOCKS * 16 + 1).map(|i| i % 31).collect();
        let len = tokens.len() as u32;
        kv.admit(1, Prefix::plain(&salt(), &tokens), true, len, 0);
        assert!(kv.allocate(1, len));
        kv.commit(1, len - 1, &tokens, 0);
        kv.release(1, Release::Finish, 0);
        kv.take_pending();
        assert_eq!(kv.cache_entries(), BLOCKS as usize);
        assert_eq!(kv.lookup(Prefix::plain(&salt(), &tokens), 0), BLOCKS * 16);
        kv.check_invariants();

        // The full-attention pool has one free block: a second needs an eviction.
        let other: Vec<u32> = (0..33).collect();
        kv.admit(2, Prefix::plain(&lineage(3), &other), true, 33, 1);
        assert!(kv.allocate(2, 32));
        assert_eq!(kv.cache_entries(), 0, "the whole chain went with its leaf");
        assert_eq!(kv.evictions(), 1);
        kv.check_invariants();
    }

    /// `spec` with its sliding groups' pools set to `blocks`, the null block among them.
    fn small_windows(mut spec: ModelSpec, blocks: u32) -> ModelSpec {
        for g in &mut spec.kv_groups {
            if g.attention != AttentionKind::Full {
                g.num_blocks = blocks;
            }
        }
        spec
    }

    /// A window block taken back from an entry a running sequence's chain keeps is freed
    /// as any other block is: its zero is queued (and the seam runs maintenance before the
    /// table update that hands it on, and before any forward writes it), the encryption
    /// its idleness had queued is dropped, no crypt of it is queued under the old entry's
    /// key, the entry holds it no more (so no later hit or promotion maps, decrypts or
    /// demotes it), and its next owner maps it as a fresh block. With and without a host
    /// tier.
    #[test]
    fn a_stripped_window_is_zeroed_and_leaves_its_entry() {
        // Block 4, windows 3: a point's window is one block. Three allocatable blocks in
        // each sliding group.
        let base = small_windows(mimo_like_spec(Geometry::default(), 3, 3), 4);
        for spec in [base.clone(), crate::mock::with_host_tier(base, 16)] {
            let mut kv = KvManager::new(&spec, CachePolicy::default());
            let first: Vec<u32> = (0..9).collect();
            kv.admit(1, Prefix::plain(&salt(), &first), true, 9, 0);
            assert!(kv.allocate(1, 9));
            kv.commit(1, 9, &first, 0);
            kv.release(1, Release::Finish, 0);
            kv.take_pending();
            // The regeneration and continuation point (boundary 8) holds one block per
            // sliding group: block 1's window.
            let held: Vec<(u32, u32)> =
                kv.cache_blocks().into_iter().filter(|b| b.0 != 0).collect();
            assert_eq!(held.len(), 2, "{held:?}");

            // A continuation hits there, maps the window, and slides past it: the window
            // is idle again, held by an entry on the running chain.
            let mut cont = first[..8].to_vec();
            cont.extend(100..112);
            assert_eq!(
                kv.admit(2, Prefix::plain(&salt(), &cont), true, 20, 0),
                Some(8)
            );
            // The step that decrypts the hit's window runs.
            kv.take_pending();
            assert!(kv.allocate(2, 12));
            kv.commit(2, 12, &cont, 0);
            for &(g, b) in &held {
                assert!(kv.idle_blocks().contains(&(g, b)));
                assert_eq!(kv.pending_crypts().get(&(g, b)), Some(&true));
            }
            // Two more blocks each, one free: nothing unreferenced to evict, so the
            // idle window is taken back.
            assert!(kv.allocate(2, 20));
            assert_eq!(kv.stripped_windows(), 2);
            kv.check_invariants();
            let PendingWork {
                maintenance,
                table_updates,
                ..
            } = kv.take_pending();
            for &(g, b) in &held {
                let zero = maintenance.iter().any(|m| {
                    matches!(*m, Maintenance::Zero { group, block } if (group, block) == (g, b))
                });
                assert!(zero, "group {g}: stripped block {b} not zeroed");
                let crypt = maintenance.iter().any(|m| match *m {
                    Maintenance::Encrypt { group, block, .. }
                    | Maintenance::Decrypt { group, block, .. } => (group, block) == (g, b),
                    _ => false,
                });
                assert!(!crypt, "group {g}: stripped block {b} still under a crypt");
                assert!(!maintenance.iter().any(|m| matches!(
                    *m,
                    Maintenance::Demote { group, block, .. } if (group, block) == (g, b)
                )));
                // Handed to the running sequence, after the maintenance that zeroes it.
                assert!(
                    table_updates
                        .iter()
                        .any(|t| (t.group, t.block) == (g, b) && t.slot == kv.slot(2)),
                    "group {g}: block {b} not reused"
                );
                assert!(!kv.cache_blocks().contains(&(g, b)));
                assert!(!kv.idle_blocks().contains(&(g, b)));
            }
            // The point it completed is no hit any more: nothing will map, decrypt or
            // promote that block for the old entry.
            assert_eq!(kv.lookup(Prefix::plain(&salt(), &first), 0), 0);
            kv.release(2, Release::Finish, 0);
            kv.take_pending();
            kv.check_invariants();
        }
    }

    /// An admission promoting a demoted window back for its hit protects its chain: with
    /// the sliding pools full and nothing unreferenced left, the idle window blocks of
    /// that chain (which the hit is about to map) are never taken back to make room for
    /// the promotion. The hit shortens instead, and the chain keeps its blocks.
    #[test]
    fn a_promoting_admission_never_strips_its_own_chain() {
        // Block 4, windows 6: boundary 8's window is blocks 0 and 1, two entries.
        let spec = crate::mock::with_host_tier(
            small_windows(mimo_like_spec(Geometry::default(), 6, 6), 4),
            16,
        );
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let first: Vec<u32> = (0..9).collect();
        kv.admit(1, Prefix::plain(&salt(), &first), true, 9, 0);
        assert!(kv.allocate(1, 9));
        kv.commit(1, 9, &first, 0);
        kv.release(1, Release::Finish, 0);
        kv.take_pending();
        assert_eq!(kv.lookup(Prefix::plain(&salt(), &first), 0), 8);
        // Another lineage's sequence takes the last free window block and one more: the
        // least recently used entry, block 0's, is demoted whole.
        let other: Vec<u32> = (200..205).collect();
        kv.admit(2, Prefix::plain(&lineage(3), &other), true, 5, 0);
        assert!(kv.allocate(2, 8));
        assert_eq!(kv.tier_stats().demoted_entries, 1);
        kv.take_pending();
        let on_device: Vec<(u32, u32)> =
            kv.cache_blocks().into_iter().filter(|b| b.0 != 0).collect();
        assert_eq!(on_device.len(), 2, "{on_device:?}");
        assert_eq!(kv.free_blocks(1), 0);

        // The regeneration hits at 8: block 0's windows must come back from the host, the
        // sliding pools are full, and the only idle window blocks are block 1's, the
        // hit's own. They stay; the hit cannot be promoted and shortens to nothing.
        assert_eq!(
            kv.admit(3, Prefix::plain(&salt(), &first), true, 9, 0),
            Some(0)
        );
        assert_eq!(kv.stripped_windows(), 0);
        for b in &on_device {
            assert!(kv.cache_blocks().contains(b), "{b:?} taken from the chain");
        }
        kv.check_invariants();
        kv.release(3, Release::Finish, 0);
        kv.release(2, Release::Finish, 0);
        kv.take_pending();
        kv.check_invariants();
        assert_eq!(kv.lookup(Prefix::plain(&salt(), &first), 0), 8);
    }

    #[test]
    fn allocation_failure_leaves_no_trace() {
        let spec = mimo_like_spec(Geometry::default().num_blocks(5), 6, 6);
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..40).collect();
        kv.admit(1, Prefix::plain(&salt(), &tokens), true, 40, 0);
        assert!(kv.allocate(1, 16));
        assert!(!kv.allocate(1, 20));
        kv.check_invariants();
        assert_eq!(kv.free_blocks(0), 0);
        kv.release(1, Release::Preempt, 0);
        kv.check_invariants();
        assert_eq!(kv.free_blocks(0), 4);
    }

    /// Giving up retention under pressure takes back the snapshots the sequence attached
    /// at its branch and regeneration points: one it no longer maps is freed and zeroed,
    /// and its point stops being a hit.
    #[test]
    fn unpin_gives_back_the_snapshots_a_sequence_attached() {
        let spec = crate::mock::qwen_like_spec(Geometry::default(), 8);
        let p = spec.state_pool().unwrap();
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..13).collect();
        // Prompt 12: its regeneration point (8) is crossed inside the row that ends on
        // the boundary at 12, so it takes a buffer of its own.
        kv.admit(1, Prefix::plain(&salt(), &tokens[..12]), true, 12, 0);
        assert!(kv.allocate(1, 12));
        assert!(kv.reserve_state(1, 12));
        let (_, plan) = kv.state_row(1).unwrap();
        assert_eq!(plan.iter().map(|w| w.0).collect::<Vec<_>>(), vec![8, 12]);
        let regen = plan[0].1;
        kv.commit(1, 12, &tokens, 0);
        kv.check_invariants();
        assert!(
            kv.state_snapshots()
                .iter()
                .any(|s| s.0 == 8 && s.1 == regen)
        );
        kv.take_pending();
        assert!(kv.unpin(1));
        kv.check_invariants();
        assert!(kv.state_snapshots().is_empty());
        assert!(kv.pending_zeros().contains(&(p, regen)));
        assert_eq!(kv.lookup(Prefix::plain(&salt(), &tokens[..12]), 0), 0);
    }

    /// A sequence whose base is also its own regeneration snapshot cannot store its next
    /// boundary in place while the entry holds that buffer; giving up its retention makes
    /// the base its own again, so the row fits though no buffer was freed, and `unpin`
    /// says so.
    #[test]
    fn unpin_reports_a_base_it_made_exclusive() {
        // Two allocatable state buffers, one base for each of two sequences.
        let spec = crate::mock::qwen_like_spec(Geometry::default(), 3);
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let first: Vec<u32> = (0..9).collect();
        let other: Vec<u32> = (20..25).collect();
        for (id, tokens) in [(1, &first), (2, &other)] {
            let n = tokens.len() as u32;
            assert_eq!(
                kv.admit(id, Prefix::plain(&salt(), tokens), true, n, 0),
                Some(0)
            );
            assert!(kv.allocate(id, n));
            assert!(kv.reserve_state(id, n));
            kv.commit(id, n, tokens, 0);
        }
        kv.take_pending();
        kv.check_invariants();
        // Prompt 9: the row's last boundary (8) is its regeneration point, so its base
        // is the snapshot the entry at 8 holds.
        let (base, len) = kv.state_bases()[&1];
        assert_eq!(len, 8);
        assert!(kv.state_snapshots().iter().any(|s| s.0 == 8 && s.1 == base));
        // The row reaching 12 needs a fresh buffer while the entry holds the base, and
        // the other buffer is sequence 2's base.
        assert!(kv.allocate(1, 12));
        assert!(!kv.reserve_state(1, 12));
        assert!(kv.unpin(1), "the base is the sequence's own again");
        kv.check_invariants();
        assert!(kv.state_snapshots().iter().all(|s| s.1 != base));
        assert!(kv.reserve_state(1, 12));
        assert_eq!(
            kv.state_row(1).unwrap().1,
            vec![(12, base)],
            "stored in place"
        );
        kv.check_invariants();
    }

    /// A snapshot is ordered for reclaim by when the sequence that left it was
    /// released, wherever the snapshot is by then. Two allocatable buffers: a sequence
    /// leaves its regeneration snapshot at 8 and moves its base on to 12; another
    /// lineage's first boundary then needs a buffer, and the idle snapshot is demoted to
    /// the host tier while the first sequence still runs. Its release stamps the
    /// snapshot all the same (it would otherwise keep the time it was attached, and be
    /// the first the host tier takes back, before snapshots of conversations idle far
    /// longer).
    #[test]
    fn a_release_stamps_a_snapshot_demoted_while_its_sequence_ran() {
        let spec =
            crate::mock::with_host_tier(crate::mock::qwen_like_spec(Geometry::default(), 3), 8);
        let p = spec.state_pool().unwrap() as usize;
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..13).collect();
        kv.admit(1, Prefix::plain(&salt(), &tokens[..12]), true, 12, 0);
        assert!(kv.allocate(1, 12));
        assert!(kv.reserve_state(1, 12));
        kv.commit(1, 12, &tokens, 0);
        let regen = kv.seqs[&1].entries[1];
        assert_eq!(kv.entries[&regen].state_used, 0);
        // The step that encrypts the idle snapshot runs.
        kv.take_pending();

        let other: Vec<u32> = (100..106).collect();
        kv.admit(2, Prefix::plain(&lineage(3), &other), true, 6, 10);
        assert!(kv.allocate(2, 5));
        assert!(kv.reserve_state(2, 5));
        kv.check_invariants();
        let e = &kv.entries[&regen];
        assert!(e.blocks[p] == NULL_STATE && e.host[p] != NULL_STATE);
        assert_eq!(kv.tier_stats().demoted_blocks, 1);

        kv.release(1, Release::Finish, 50);
        kv.check_invariants();
        assert_eq!(kv.entries[&regen].state_used, 50);
        assert_eq!(kv.entries[&regen].state_rank, RANK_REGENERATION);
    }

    /// Serves all of `tokens` but the last, which is its answer, naming the prompt of `held`
    /// tokens (0 for none), admitted at `now` and released at `now + 1`.
    fn serve(kv: &mut KvManager, id: SeqId, l: &Lineage, tokens: &[u32], held: u32, now: Millis) {
        let end = tokens.len() as u32 - 1;
        let prefix = Prefix::plain(l, &tokens[..end as usize]);
        kv.admit(id, prefix, true, end, now).expect("a free slot");
        if held > 0 {
            kv.hold_point(id, held, now);
        }
        assert!(kv.allocate(id, end) && kv.reserve_state(id, end));
        kv.commit(id, end, tokens, now);
        kv.release(id, Release::Finish, now + 1);
        kv.check_invariants();
    }

    /// Every entry's snapshot age.
    fn state_ages(kv: &KvManager) -> BTreeMap<EntryId, Millis> {
        kv.entries.iter().map(|(&e, x)| (e, x.state_used)).collect()
    }

    /// The entries holding a device snapshot, the first reclaimed first.
    fn reclaimed(kv: &KvManager, p: usize) -> Vec<EntryId> {
        kv.state_victims(p, false).iter().map(|v| v.2).collect()
    }

    /// The entry ending at `l`'s boundary `at` of `tokens`.
    fn entry_at(kv: &KvManager, l: &Lineage, tokens: &[u32], at: usize) -> EntryId {
        let (_, chain, _) = kv.match_chain(Prefix::plain(l, tokens), None);
        chain[at / 4 - 1]
    }

    /// Naming a prompt makes the snapshot at its boundary used, if the request's own hit
    /// found it there, and no other: not the same prompt's under another key, not one
    /// further along, and none at all for a private request, a prompt not cached, or a
    /// lookup.
    #[test]
    fn naming_a_prompt_refreshes_only_its_own_snapshot() {
        let spec = crate::mock::qwen_like_spec(Geometry::default(), 32);
        let p = spec.state_pool().unwrap() as usize;
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..40).collect();
        let (a, b) = (lineage(1), lineage(2));
        for (id, l) in [(1, &a), (2, &b)] {
            serve(&mut kv, id, l, &tokens[..13], 0, 10);
            serve(&mut kv, id + 2, l, &tokens[..21], 12, 20);
        }
        let named = entry_at(&kv, &a, &tokens, 8);
        assert!(kv.entries[&named].holds(p));

        let before = state_ages(&kv);
        let next = Prefix::plain(&a, &tokens[..30]);
        assert_eq!(kv.lookup(next, 50), 20);
        assert_eq!(state_ages(&kv), before, "a lookup changes nothing");

        // A name for positions 9 to 12 is one for the boundary at 8; others find nothing
        // on the hit, or hold nothing for a private request.
        for (retain, at, refreshed) in [
            (true, 9, true),
            (true, 12, true),
            (true, 4, false),
            (true, 30, false),
            (false, 12, false),
        ] {
            kv.admit(9, next, retain, 30, 50).expect("a free slot");
            let before = state_ages(&kv);
            kv.hold_point(9, at, 60);
            let mut want = before.clone();
            if refreshed {
                want.insert(named, 60);
            }
            assert_eq!(state_ages(&kv), want, "retain {retain}, at {at}");
            // Window blocks go by this, set along the whole hit with or without a name.
            let (_, hit, _) = kv.match_chain(Prefix::plain(&a, &tokens[..21]), None);
            let used = |kv: &KvManager, at| hit.iter().all(|e| kv.entries[e].last_used == at);
            assert!(used(&kv, 50));
            kv.release(9, Release::Finish, 70);
            assert!(used(&kv, 70));
            kv.entries.get_mut(&named).unwrap().state_used = 21;
        }
    }

    /// A named point's use orders its snapshot among those of current points, and only
    /// while it is one: those are reclaimed after every superseded one and before an
    /// awaited one, whatever their ages, and a request that names another point gives this
    /// one up.
    #[test]
    fn a_named_snapshot_is_ordered_among_current_points_only() {
        let spec = crate::mock::qwen_like_spec(Geometry::default(), 32);
        let p = spec.state_pool().unwrap() as usize;
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let tokens: Vec<u32> = (0..60).collect();
        let (a, b) = (lineage(1), lineage(2));
        serve(&mut kv, 1, &a, &tokens[..13], 0, 10);
        serve(&mut kv, 2, &b, &tokens[..13], 0, 20);
        let named = entry_at(&kv, &a, &tokens, 8);
        let idle = entry_at(&kv, &b, &tokens, 8);
        assert_eq!(reclaimed(&kv, p)[0], entry_at(&kv, &a, &tokens, 12));

        // Named, it is used later than the other conversation's.
        serve(&mut kv, 3, &a, &tokens[..21], 12, 30);
        let place = |kv: &KvManager, eid| reclaimed(kv, p).iter().position(|&e| e == eid);
        assert!(kv.needed(named));
        assert!(place(&kv, idle) < place(&kv, named));
        // What the same request superseded goes before both, although used since.
        let gone = entry_at(&kv, &a, &tokens, 12);
        assert!(!kv.needed(gone));
        assert!(kv.entries[&gone].state_used > kv.entries[&idle].state_used);
        assert!(place(&kv, gone) < place(&kv, idle));

        // An awaited snapshot goes after it, however old.
        let claim = kv.await_snapshot(Prefix::plain(&b, &tokens[..10])).unwrap();
        assert_eq!(reclaimed(&kv, p).last(), Some(&idle));
        kv.end_await(claim);

        // Another point named, this one is given up at once, the youngest or not.
        serve(&mut kv, 4, &a, &tokens[..29], 12, 40);
        assert!(kv.needed(named));
        serve(&mut kv, 5, &a, &tokens[..37], 21, 50);
        assert!(!kv.needed(named) && kv.needed(idle));
        assert!(place(&kv, named) < place(&kv, idle));
    }

    /// The snapshot demoted to make room is the first settled one in reclaim order. Two
    /// conversations each leave a settled snapshot, the first released earlier; a third
    /// lineage's first boundary then needs a buffer, and the earlier snapshot moves to
    /// the host tier while the later one stays on the device.
    #[test]
    fn the_least_recently_used_snapshot_is_demoted() {
        let spec =
            crate::mock::with_host_tier(crate::mock::qwen_like_spec(Geometry::default(), 3), 8);
        let p = spec.state_pool().unwrap() as usize;
        let mut kv = KvManager::new(&spec, CachePolicy::default());
        let a: Vec<u32> = (0..13).collect();
        let b: Vec<u32> = (100..113).collect();
        let mut held = Vec::new();
        for (id, l, tokens, at) in [(1, lineage(1), &a, 10), (2, lineage(2), &b, 20)] {
            kv.admit(id, Prefix::plain(&l, &tokens[..12]), true, 13, at);
            assert!(kv.allocate(id, 12));
            assert!(kv.reserve_state(id, 12));
            kv.commit(id, 12, tokens, at);
            held.push(*kv.seqs[&id].entries.last().expect("a snapshot's entry"));
            kv.release(id, Release::Finish, at);
            kv.take_pending();
        }
        let c: Vec<u32> = (200..206).collect();
        kv.admit(3, Prefix::plain(&lineage(3), &c), true, 6, 30);
        assert!(kv.allocate(3, 5));
        assert!(kv.reserve_state(3, 5));
        kv.check_invariants();
        assert_eq!(kv.tier_stats().demoted_blocks, 1);
        let (older, newer) = (&kv.entries[&held[0]], &kv.entries[&held[1]]);
        assert!(older.blocks[p] == NULL_STATE && older.host[p] != NULL_STATE);
        assert!(newer.blocks[p] != NULL_STATE && newer.host[p] == NULL_STATE);
    }

    /// A waiting request's snapshot is reclaimed after every snapshot no request awaits.
    /// Two allocatable buffers: two conversations each leave one snapshot, the first
    /// released earlier; a third lineage's first boundary then needs a buffer. The least
    /// recently used snapshot goes, unless a request waiting to resume from it awaits it;
    /// the other conversation's goes then, and the claim given back restores the order.
    #[test]
    fn an_awaited_snapshot_is_reclaimed_last() {
        for awaited in [false, true] {
            let spec = crate::mock::qwen_like_spec(Geometry::default(), 3);
            let mut kv = KvManager::new(&spec, CachePolicy::default());
            let a: Vec<u32> = (0..13).collect();
            let b: Vec<u32> = (100..113).collect();
            for (id, l, tokens, at) in [(1, lineage(1), &a, 10), (2, lineage(2), &b, 20)] {
                kv.admit(id, Prefix::plain(&l, &tokens[..12]), true, 13, at);
                assert!(kv.allocate(id, 12));
                assert!(kv.reserve_state(id, 12));
                kv.commit(id, 12, tokens, at);
                kv.release(id, Release::Finish, at);
                kv.take_pending();
            }
            assert_eq!(kv.lookup(Prefix::plain(&lineage(1), &a), 30), 12);
            assert_eq!(kv.lookup(Prefix::plain(&lineage(2), &b), 30), 12);
            let claim = if awaited {
                kv.await_snapshot(Prefix::plain(&lineage(1), &a))
            } else {
                None
            };
            assert_eq!(claim.is_some(), awaited);
            kv.check_invariants();

            let c: Vec<u32> = (200..206).collect();
            kv.admit(3, Prefix::plain(&lineage(3), &c), true, 6, 30);
            assert!(kv.allocate(3, 5));
            assert!(kv.reserve_state(3, 5));
            kv.check_invariants();
            assert_eq!(kv.stripped_states(), 1);
            let (kept, lost) = if awaited { (&a, &b) } else { (&b, &a) };
            let (kept_l, lost_l) = if awaited { (1, 2) } else { (2, 1) };
            assert_eq!(
                kv.lookup(Prefix::plain(&lineage(kept_l), kept), 30),
                12,
                "awaited {awaited}"
            );
            assert_eq!(
                kv.lookup(Prefix::plain(&lineage(lost_l), lost), 30),
                0,
                "awaited {awaited}"
            );

            if let Some(claim) = claim {
                kv.end_await(claim);
                assert!(kv.entries.values().all(|e| e.awaited == 0));
                kv.check_invariants();
            }
        }
    }

    /// A small cache in a state built the same way every time from `seed`: three
    /// lineages' prompts sharing prefixes, prefilled in random chunks; most released (so
    /// pressure demotes and promotes their entries), up to two left running and one
    /// preempted when its pools ran dry, with the pending work taken at random points.
    /// Returns the manager and each prompt with its lineage.
    fn crowded(spec: &ModelSpec, seed: u64) -> (KvManager, Vec<(u8, Vec<u32>)>) {
        let mut rng = seed;
        let mut next = move |n: u64| {
            rng = crate::sampling::mix64(rng.wrapping_add(0x9e37_79b9_7f4a_7c15));
            rng % n
        };
        let bases: Vec<Vec<u32>> = (0..3)
            .map(|_| (0..48).map(|_| next(32) as u32).collect())
            .collect();
        let mut kv = KvManager::new(spec, CachePolicy::default());
        let mut prompts = Vec::new();
        let mut running = 0;
        for id in 1..=12u64 {
            let l = next(3) as usize;
            let len = 9 + next(36) as usize;
            let mut tokens = bases[l][..len].to_vec();
            if next(3) == 0 {
                let at = next(len as u64) as usize;
                tokens[at] = (tokens[at] + 1) % 32;
            }
            let now = id * 10;
            let Some(mut done) = kv.admit(
                id,
                Prefix::plain(&lineage(l as u8 + 1), &tokens),
                true,
                len as u32,
                now,
            ) else {
                break;
            };
            let mut ran = true;
            while done < len as u32 {
                let end = (done + 1 + next(8) as u32).min(len as u32);
                if !kv.allocate(id, end) || !kv.reserve_state(id, end) {
                    ran = false;
                    break;
                }
                kv.commit(id, end, &tokens, now);
                done = end;
                if next(3) == 0 {
                    kv.take_pending();
                }
            }
            if !ran {
                kv.release(id, Release::Preempt, now);
            } else if running < 2 && next(3) == 0 {
                running += 1;
            } else {
                kv.release(id, Release::Finish, now);
            }
            if next(2) == 0 {
                kv.take_pending();
            }
            prompts.push((l as u8 + 1, tokens));
        }
        kv.check_invariants();
        (kv, prompts)
    }

    /// With a host tier, the hit a lookup reports is exactly the one admission maps:
    /// admission promotes it at its first attempt (`admit` asserts as much, so
    /// nothing is promoted for a hit that is then shortened), and every longer hit the
    /// chain holds is one the device cannot take back. Over random crowded caches with
    /// sliding windows, with windows short enough that room comes from stripping them,
    /// and with recurrent state.
    #[test]
    fn a_lookup_reports_exactly_the_hit_admission_promotes() {
        use crate::mock::{qwen_like_spec, with_host_tier};
        const NOW: Millis = 1000;
        const PROBE: SeqId = 1000;
        let specs = [
            with_host_tier(
                mimo_like_spec(Geometry::default().num_blocks(14).slots(8), 6, 10),
                24,
            ),
            with_host_tier(
                small_windows(
                    mimo_like_spec(Geometry::default().num_blocks(20).slots(8), 6, 10),
                    6,
                ),
                24,
            ),
            with_host_tier(
                qwen_like_spec(Geometry::default().num_blocks(14).slots(8), 4),
                24,
            ),
        ];
        for spec in &specs {
            assert_eq!(spec.validate(), Ok(()));
            let bs = spec.block_size;
            let (mut promoting, mut shortened, mut refused_longer) = (0, 0, 0);
            for seed in 0..150 {
                let (kv, prompts) = crowded(spec, seed);
                for (l, tokens) in &prompts {
                    let found = kv.lookup(Prefix::plain(&lineage(*l), tokens), NOW);
                    let (_, chain, _) =
                        kv.match_chain(Prefix::plain(&lineage(*l), tokens), Some(NOW));
                    let covered = kv.covered_hit(&chain, None);
                    let (mut fresh, _) = crowded(spec, seed);
                    let before = fresh.tier.promoted_blocks;
                    let len = tokens.len() as u32;
                    assert_eq!(
                        fresh.admit(PROBE, Prefix::plain(&lineage(*l), tokens), true, len, NOW),
                        Some(found),
                        "seed {seed}"
                    );
                    fresh.check_invariants();
                    promoting += u32::from(fresh.tier.promoted_blocks > before);
                    if found < covered * bs {
                        shortened += 1;
                    }
                    for m in found / bs + 1..=covered {
                        if !kv.hit_at(&chain, m, None) {
                            continue;
                        }
                        let (mut fresh, _) = crowded(spec, seed);
                        let (_, chain, _) =
                            fresh.match_chain(Prefix::plain(&lineage(*l), tokens), Some(NOW));
                        fresh.protect(*chain.last().expect("a chain under a hit"));
                        assert!(
                            !fresh.promote_hit(&chain, m),
                            "seed {seed}: a hit of {m} blocks fits, the lookup found {found}"
                        );
                        refused_longer += 1;
                    }
                }
            }
            // Not vacuous: hits were promoted, and some were shortened by the device.
            assert!(
                promoting > 20 && shortened > 5 && refused_longer > 5,
                "promoting {promoting}, shortened {shortened}, longer {refused_longer}"
            );
        }
    }

    /// A state model rejects shapes the state cannot sit beside.
    #[test]
    fn a_state_needs_full_attention_groups_and_room() {
        let spec = crate::mock::qwen_like_spec(Geometry::default().drafts(3), 8);
        assert_eq!(spec.validate(), Ok(()));
        let mut sliding = spec.clone();
        sliding.kv_groups[0].attention = AttentionKind::Sliding { window: 6 };
        assert!(sliding.validate().is_err());
        let mut tight = spec.clone();
        tight.state.as_mut().unwrap().num_buffers = 2;
        assert!(tight.validate().is_err());
        let mut short = spec.clone();
        short.state.as_mut().unwrap().tail_positions = 5;
        assert!(short.validate().is_err());
        let mut tier = spec.clone();
        tier.state.as_mut().unwrap().host_buffers = 8;
        assert!(tier.validate().is_err());
        assert_eq!(crate::mock::with_host_tier(spec, 8).validate(), Ok(()));
    }
}
