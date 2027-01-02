//! The [`SharedWindows`](MemoryModel::SharedWindows) model's pools and scratch.
//!
//! Its windowed pools, the sliding layers' and the drafter's, hold one count of blocks:
//! a **floor** that every running sequence's live window fits in whatever else is kept,
//! and a **share**, one set of window blocks for each [`POSITIONS_PER_WINDOW_SET`]
//! positions of global KV, for the windows cached conversations resume from. The engine
//! takes retained windows back before a running sequence waits for a block, so the floor
//! counts none of them.

use super::*;
use crate::architecture::{SharedWindowDims, nvfp4_scale_bytes};

/// Global KV positions for each set of window blocks, in the device pools and the host
/// tier: the length of a cached conversation at which both run out together. It is a
/// guess about traffic, and where it is wrong fewer conversations stay cached.
pub const POSITIONS_PER_WINDOW_SET: u64 = 16_384;

/// Tokens between a conversation's last two points that one set of window blocks holds
/// both windows of: a reply of ordinary length.
pub const WINDOW_SET_REPLY_TOKENS: u64 = 512;

/// Device memory for the steps' tables, the fixed one's and the eager one's together,
/// bounded from above: the rows' pages and attention blocks grow with `MAX_SEQS` and
/// `MAX_MODEL_LEN`.
pub const SHARED_WINDOWS_TABLE_BYTES: u64 = 512 << 20;

/// Partial rows the executor's split attention holds at least
/// (`eidola-engine-cuda`'s `muse::executor`).
const LEAST_PARTIAL_ROWS: u64 = 16_384;

/// Rows a launch of the head takes at most (the same).
const HEAD_ROWS: u64 = 256;

/// Bytes of one block of each pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedWindowBlockBytes {
    pub global: u64,
    pub sliding: u64,
    /// 0 without drafting.
    pub drafter: u64,
}

impl SharedWindowBlockBytes {
    /// BF16 blocks, as on a device and in its host tier.
    pub fn of(dims: &SharedWindowDims, sizing: &Sizing) -> Self {
        let b = u64::from(sizing.kv_block_size.max(1));
        Self {
            global: b * dims.global_kv_bytes_per_position(),
            sliding: b * dims.sliding_kv_bytes_per_position(),
            drafter: if sizing.draft_tokens > 0 {
                b * dims.drafter_kv_bytes_per_position()
            } else {
                0
            },
        }
    }

    /// One block of every windowed pool.
    pub fn windows(&self) -> u64 {
        self.sliding + self.drafter
    }
}

/// Blocks of each windowed pool that running sequences may need at once, with the null
/// block: a seat's window before its row, cut anywhere by the blocks, with a block for
/// its row's own rounding, and the step's tokens.
pub fn shared_window_floor_blocks(dims: &SharedWindowDims, sizing: &Sizing) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let live = (dims.window - 1).div_ceil(b) + 2;
    1 + u64::from(sizing.max_seqs) * live + u64::from(sizing.max_batched_tokens).div_ceil(b)
}

/// Blocks of a windowed pool that hold a conversation's last two windows,
/// [`WINDOW_SET_REPLY_TOKENS`] apart. Both end where a block does.
pub fn window_set_blocks(dims: &SharedWindowDims, sizing: &Sizing) -> u64 {
    (dims.window - 1 + WINDOW_SET_REPLY_TOKENS).div_ceil(u64::from(sizing.kv_block_size.max(1)))
}

/// Window sets beside a global pool of `global` blocks, the null block among them.
fn window_sets(sizing: &Sizing, global: u64) -> u64 {
    global
        .saturating_sub(1)
        .saturating_mul(u64::from(sizing.kv_block_size))
        .div_ceil(POSITIONS_PER_WINDOW_SET)
}

/// Blocks of each windowed pool beside a global pool of `global` blocks, each count with
/// its null block: [`shared_window_floor_blocks`], and with the prefix cache the share.
/// Saturates.
pub fn shared_window_blocks(
    dims: &SharedWindowDims,
    sizing: &Sizing,
    cache: &CacheConfig,
    global: u64,
) -> u64 {
    let share = if cache.enabled {
        window_sets(sizing, global).saturating_mul(window_set_blocks(dims, sizing))
    } else {
        0
    };
    shared_window_floor_blocks(dims, sizing).saturating_add(share)
}

/// Blocks past the drafter pool's own ids where the rows of a draft block stand that a
/// sequence has no block for yet: all but its first two rows', a seat.
fn draft_lane_blocks(dims: &SharedWindowDims, sizing: &Sizing) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    u64::from(sizing.max_seqs) * dims.drafter.block.saturating_sub(2).div_ceil(b)
}

/// Device bytes of every KV pool beside a global pool of `global` blocks: each with a pad
/// block, where a decode graph's padding rows write, and the drafter's with its draft
/// blocks' own. Saturates.
pub fn shared_windows_pools_bytes(
    dims: &SharedWindowDims,
    sizing: &Sizing,
    cache: &CacheConfig,
    global: u64,
) -> u64 {
    let block = SharedWindowBlockBytes::of(dims, sizing);
    (global.saturating_add(1))
        .saturating_mul(block.global)
        .saturating_add(
            shared_window_blocks(dims, sizing, cache, global)
                .saturating_add(1)
                .saturating_mul(block.windows()),
        )
        .saturating_add(draft_lane_blocks(dims, sizing).saturating_mul(block.drafter))
}

/// The most blocks in `least..=i32::MAX` whose `bytes`, which grow with them, fit
/// `budget`.
fn most_blocks(least: u64, budget: u64, bytes: impl Fn(u64) -> u64) -> Option<u64> {
    if bytes(least) > budget {
        return None;
    }
    let (mut fits, mut over) = (least, i32::MAX as u64 + 1);
    while over - fits > 1 {
        let at = fits.midpoint(over);
        if bytes(at) <= budget {
            fits = at;
        } else {
            over = at;
        }
    }
    Some(fits)
}

/// The device pools `kv_device_bytes` gives (the node's `cuda::derive_muse_pools`): the
/// blocks of the global pool, the most that fit beside [`shared_window_blocks`], and
/// those. `None` when the global pool cannot hold one `MAX_MODEL_LEN` sequence.
pub fn shared_windows_device_pools(
    dims: &SharedWindowDims,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
) -> Option<(u64, u64)> {
    let global = most_blocks(blocks_per_seq(sizing) + 1, kv_device_bytes, |n| {
        shared_windows_pools_bytes(dims, sizing, cache, n)
    })?;
    Some((global, shared_window_blocks(dims, sizing, cache, global)))
}

/// Blocks of each windowed pool of a host tier of `global` global blocks, each count with
/// its null block. No sequence runs there, so it has no floor.
fn host_window_blocks(dims: &SharedWindowDims, sizing: &Sizing, global: u64) -> u64 {
    1 + window_sets(sizing, global).saturating_mul(window_set_blocks(dims, sizing))
}

/// Bytes of a host tier of `global` global blocks of `block`'s sizes. Saturates.
pub(super) fn shared_windows_host_bytes(
    block: SharedWindowBlockBytes,
    dims: &SharedWindowDims,
    sizing: &Sizing,
    global: u64,
) -> u64 {
    global
        .saturating_mul(block.global)
        .saturating_add(host_window_blocks(dims, sizing, global).saturating_mul(block.windows()))
}

/// Global blocks of the smallest host tier: one conversation of
/// [`POSITIONS_PER_WINDOW_SET`] positions, and the null block.
pub(super) fn shared_windows_least_host_blocks(sizing: &Sizing) -> u64 {
    1 + POSITIONS_PER_WINDOW_SET.div_ceil(u64::from(sizing.kv_block_size.max(1)))
}

/// A host tier of `kv_host_bytes` for blocks of `block`'s sizes (the node's
/// `cuda::derive_muse_host_pools`): its global blocks and each windowed pool's, split by
/// conversation as the device pools' share is. `None` when it cannot hold one.
pub fn shared_windows_host_pools(
    dims: &SharedWindowDims,
    sizing: &Sizing,
    block: SharedWindowBlockBytes,
    kv_host_bytes: u64,
) -> Option<(u64, u64)> {
    let least = shared_windows_least_host_blocks(sizing);
    let global = most_blocks(least, kv_host_bytes, |n| {
        shared_windows_host_bytes(block, dims, sizing, n)
    })?;
    Some((global, host_window_blocks(dims, sizing, global)))
}

/// Device bytes of the executor's working memory for a step
/// (`eidola-engine-cuda`'s `muse::executor::scratch_bytes`), counting a distribution over
/// the head's whole vocabulary. Saturates only in its largest part, split attention's
/// partial rows, which grow with `MAX_SEQS` × `MAX_MODEL_LEN`.
pub fn shared_windows_scratch_bytes(dims: &SharedWindowDims, sizing: &Sizing) -> u64 {
    let (seqs, tokens, k) = (
        u64::from(sizing.max_seqs),
        u64::from(sizing.max_batched_tokens),
        u64::from(sizing.draft_tokens),
    );
    let (h, v, d) = (dims.hidden, dims.vocab, &dims.drafter);
    let drafting = u64::from(k > 0);
    let lanes = seqs * drafting;
    let rows = tokens.max(seqs).max(lanes * d.block);
    let heads = (seqs * (1 + k)).min(tokens).max(seqs);
    let head_rows = heads.max(lanes * k);
    let logit_rows = head_rows.min(HEAD_ROWS);
    // The drafter's rows run in the same buffers.
    let inner = dims.intermediate.max(drafting * d.intermediate);
    let q_heads = dims.q_heads.max(drafting * d.q_heads);
    let qw = q_heads * dims.head_dim;
    let kw = dims.kv_heads.max(drafting * d.kv_heads) * dims.head_dim;
    let quantised = h.max(dims.intermediate);
    let partial_rows = heads
        .saturating_mul(u64::from(sizing.max_model_len).div_ceil(SPLIT_ATTENTION_KEYS))
        .max(LEAST_PARTIAL_ROWS);
    let streams = 3 * h * 2;
    let attention = (2 * qw + 2 * kw) * 2 + 2 * qw * 2 + kw * 2;
    let mlp = quantised / 2 + 2 * inner * 2;
    // BF16 and f32 logits, and an f64 distribution.
    let sampled = v * (2 + 4 + 8);
    let sampler = logit_rows * SAMPLE_WORK_ROW_BYTES + logit_rows.min(16) * PICK_WORK_ROW_BYTES;
    let drafter = if k > 0 {
        let (block, drafts) = (lanes * d.block, lanes * k);
        rows * d.target_layers * h * 2
            + block * (dims.drafter_coefficients() + d.intermediate) * 2
            + drafts * (2 * d.top * 4 + d.rank * 2 + d.top * d.top * 4)
    } else {
        0
    };
    (rows * (streams + attention + mlp))
        .saturating_add(nvfp4_scale_bytes(rows, quantised))
        .saturating_add(head_rows * h * 2 + logit_rows * sampled + sampler)
        .saturating_add(partial_rows.saturating_mul(q_heads * (dims.head_dim * 2 + 4)))
        .saturating_add((1 + heads + lanes * k) * 4 + q_heads * 4 + 8)
        .saturating_add(drafter)
}

/// The sampler's work area for a row, and for each of its first 16
/// (`eidola-engine-cuda`'s `qwen_sampler`).
const SAMPLE_WORK_ROW_BYTES: u64 = 20_608;
const PICK_WORK_ROW_BYTES: u64 = 41_000;

/// The reserve ([`cuda_device_reserve_bytes`]): [`shared_windows_scratch_bytes`],
/// [`SHARED_WINDOWS_TABLE_BYTES`], and the rotation tables over `MAX_MODEL_LEN` and a
/// block of drafts past it. Saturates.
pub(super) fn shared_windows_reserve_bytes(dims: &SharedWindowDims, sizing: &Sizing) -> u64 {
    shared_windows_scratch_bytes(dims, sizing)
        .saturating_add(SHARED_WINDOWS_TABLE_BYTES)
        .saturating_add(
            (u64::from(sizing.max_model_len) + dims.drafter.block) * dims.rope_bytes_per_position(),
        )
}
