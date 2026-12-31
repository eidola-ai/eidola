//! The [`Windowed`](MemoryModel::Windowed) model's pools and scratch.

use super::*;

/// Sampler rows per seat (`MAX_SEQS`): one without drafting; with `k`
/// drafts, a step keeps `k` draft distributions, `k + 1` target
/// distributions (`draft::probs_rows`).
pub fn sampler_rows(draft_tokens: u32) -> u64 {
    if draft_tokens == 0 {
        1
    } else {
        2 * u64::from(draft_tokens) + 1
    }
}

/// Rows of the hidden size (4,096 f32, 16 KiB) a drafting executor keeps
/// per seat for `k` drafts: the slot's drafter state (every depth's level
/// at each of the `k + 1` positions a step can leave it at), and the step's
/// level rows (`draft::Levels`: `k` loaded, `2 (k + 1) k` write-only).
pub fn drafter_seat_rows(draft_tokens: u32) -> u64 {
    let k = u64::from(draft_tokens);
    if k == 0 {
        return 0;
    }
    (k + 1) * k + k + 2 * (k + 1) * k
}

/// Step-table bytes a drafting executor may hold per seat beside its global
/// page lists, in a graph's table and an eager step's together: every other
/// per-row array of a drafted step (copy lists, token ids, positions, KV
/// targets, work lists, the drafter's one-position page lists, sampler and
/// acceptance rows; about 2,400 words a table for three depths), bounded by
/// 32 KiB. An eager step's arrays per token beyond those (about 30 words for
/// three depths) are inside [`WindowedDims::step_token_device_bytes`]' rounding.
pub const DRAFT_TABLE_SEAT_BYTES: u64 = 32 << 10;

/// Keys per chunk of the CUDA executor's split global attention
/// (`eidola-engine-cuda` `attention::SPLIT_KEYS`): a global row's keys are
/// reduced in chunks of this many positions, each a partial row, then merged.
pub const SPLIT_ATTENTION_KEYS: u64 = 1024;

/// Split attention's partial-row scratch (`eidola-engine-cuda`
/// `executor::split_partial_rows`): the most tokens a captured step holds,
/// `min(MAX_SEQS × (1 + DRAFT_TOKENS), MAX_BATCHED_TOKENS)`, times the
/// chunks of a `MAX_MODEL_LEN` sequence. Saturates.
pub fn split_partial_rows(sizing: &Sizing) -> u64 {
    u64::from(sizing.max_seqs)
        .saturating_mul(u64::from(sizing.draft_tokens) + 1)
        .min(u64::from(sizing.max_batched_tokens))
        .max(1)
        .saturating_mul(u64::from(sizing.max_model_len.max(1)).div_ceil(SPLIT_ATTENTION_KEYS))
}

/// Step-table bytes a drafting executor holds per seat for each chunk of
/// [`SPLIT_ATTENTION_KEYS`] of `MAX_MODEL_LEN`: a row's global work items
/// (its verify run cut in at most two pieces at a 64-key boundary, each a
/// work item per chunk, three words each), in a graph's table and an eager
/// step's.
pub const DRAFT_TABLE_SEAT_BYTES_PER_CHUNK: u64 = 2 * 2 * 3 * 4;

/// A windowed model's reserve ([`cuda_device_reserve_bytes`]):
/// [`WindowedDims::step_token_device_bytes`] per `MAX_BATCHED_TOKENS`,
/// [`WindowedDims::expert_floor_device_bytes`], per `MAX_SEQS`
/// [`sampler_rows`] of [`WindowedDims::sampler_row_device_bytes`], the device
/// block tables, the RoPE tables over `MAX_MODEL_LEN`, and split
/// attention's [`split_partial_rows`] of
/// [`WindowedDims::split_partial_row_bytes`]. With
/// `DRAFT_TOKENS` `k` > 0, per `MAX_SEQS` also [`drafter_seat_rows`] rows of
/// [`WindowedDims::hidden_row_bytes`], [`DRAFT_TABLE_SEAT_BYTES`], the global page lists of a drafted
/// step's table four times over (a graph's and an eager step's, each a row's
/// pages twice when its verify run is cut at a 64-key boundary, one `i32` per
/// block of `MAX_MODEL_LEN`), and [`DRAFT_TABLE_SEAT_BYTES_PER_CHUNK`] per
/// chunk of `MAX_MODEL_LEN`. The MTP layers' own scratch (their
/// copy lists, 36 bytes a token) and the drafted step's copy of the target's
/// states (one hidden row a token) are inside
/// [`WindowedDims::step_token_device_bytes`]' rounding, and their weights
/// inside the pack. Saturates.
pub(super) fn windowed_reserve_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    let per_seat = sampler_rows(sizing.draft_tokens)
        .saturating_mul(dims.sampler_row_device_bytes)
        .saturating_add(
            drafter_seat_rows(sizing.draft_tokens).saturating_mul(dims.hidden_row_bytes),
        )
        .saturating_add(if sizing.draft_tokens > 0 {
            let chunks = u64::from(sizing.max_model_len).div_ceil(SPLIT_ATTENTION_KEYS);
            DRAFT_TABLE_SEAT_BYTES
                .saturating_add(blocks_per_seq(sizing).saturating_mul(4 * 4))
                .saturating_add(chunks.saturating_mul(DRAFT_TABLE_SEAT_BYTES_PER_CHUNK))
        } else {
            0
        });
    u64::from(sizing.max_batched_tokens)
        .saturating_mul(dims.step_token_device_bytes)
        .saturating_add(dims.expert_floor_device_bytes)
        .saturating_add(u64::from(sizing.max_seqs).saturating_mul(per_seat))
        .saturating_add(block_table_bytes(sizing))
        .saturating_add(split_partial_rows(sizing).saturating_mul(dims.split_partial_row_bytes))
        .saturating_add(
            u64::from(sizing.max_model_len).saturating_mul(dims.rope_bytes_per_position),
        )
}

/// [`cuda_kv_min_bytes`] of a windowed model. With `B` = `KV_BLOCK_SIZE`,
/// `R` = ⌈([`WindowedDims::sliding_window`] − 1) / `B`⌉ + 1, and `P` =
/// [`RETENTION_POINTS`] with the prefix cache (else 0):
///
/// - the **sliding** pool: 1 + `MAX_SEQS` × ((1 + `P`) × `R` + 1) +
///   ⌈`MAX_BATCHED_TOKENS` / `B`⌉ blocks;
/// - the **global** pool: one `MAX_MODEL_LEN` sequence and the null block,
///   ⌈`MAX_MODEL_LEN` / `B`⌉ + 1 blocks;
/// - with `DRAFT_TOKENS` `k` > 0, the **drafter** pool (the MTP depths' KV,
///   a sliding window of the same width): as many blocks as the sliding
///   pool;
///
/// each pool one pad block more (where a replayed decode graph's padding rows
/// write), each block `B` positions of
/// [`WindowedDims::sliding_kv_bytes_per_position`],
/// [`WindowedDims::global_kv_bytes_per_position`] or `k` ×
/// [`WindowedDims::drafter_kv_bytes_per_position_per_depth`], a drafter block
/// also `k` × [`WindowedDims::drafter_tap_bytes_per_depth`] of boundary tap.
pub(super) fn windowed_kv_min_bytes(
    dims: &WindowedDims,
    sizing: &Sizing,
    cache: &CacheConfig,
) -> u64 {
    (blocks_per_seq(sizing) + 2)
        .saturating_mul(global_block_bytes(dims, sizing))
        .saturating_add(cuda_windowed_pools_bytes(dims, sizing, cache))
}

/// Blocks of the CUDA executor's sliding pool, and of its drafter pool when
/// drafting (the pad block not among them): [`cuda_kv_min_bytes`]' count.
fn sliding_pool_blocks(dims: &WindowedDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    let window_blocks = (dims.sliding_window - 1).div_ceil(b) + 1;
    u64::from(sizing.max_seqs)
        .saturating_mul((1 + points).saturating_mul(window_blocks).saturating_add(1))
        .saturating_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b))
}

/// Bytes of one block of the global pool.
fn global_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    u64::from(sizing.kv_block_size.max(1)).saturating_mul(dims.global_kv_bytes_per_position)
}

/// Bytes of one block of the sliding pool.
fn sliding_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    u64::from(sizing.kv_block_size.max(1)).saturating_mul(dims.sliding_kv_bytes_per_position)
}

/// Bytes of one block of the drafter pool (its boundary tap included); 0
/// without drafting, when there is no such pool.
fn drafter_block_bytes(dims: &WindowedDims, sizing: &Sizing) -> u64 {
    let k = u64::from(sizing.draft_tokens);
    u64::from(sizing.kv_block_size.max(1))
        .saturating_mul(k * dims.drafter_kv_bytes_per_position_per_depth)
        .saturating_add(k * dims.drafter_tap_bytes_per_depth)
}

/// Device bytes of the sliding pool and, when drafting, the drafter pool,
/// each with its pad block: what the global pool does not get.
fn cuda_windowed_pools_bytes(dims: &WindowedDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    sliding_pool_blocks(dims, sizing, cache)
        .saturating_add(1)
        .saturating_mul(
            sliding_block_bytes(dims, sizing).saturating_add(drafter_block_bytes(dims, sizing)),
        )
}

/// [`cuda_kv_host_min_bytes`] of a windowed model. The node scales the device
/// pools' mix to the tier's budget `H`: a pool of
/// `n` device blocks gets ⌊`n` × `H` / `D`⌋ host blocks, `D` the device
/// pools' bytes (pad blocks not among them), and every pool needs two (the
/// null block and one to hold an entry). The device pools are the sliding
/// pool and, when drafting, the drafter pool at [`cuda_kv_min_bytes`]'
/// count, and a global pool of what is left of `kv_device_bytes` after them,
/// less its pad block, at most `i32::MAX` blocks. So the least `H` is
/// ⌈2 × `D` / the smallest pool's blocks⌉.
pub(super) fn windowed_kv_host_min_bytes(
    dims: &WindowedDims,
    sizing: &Sizing,
    cache: &CacheConfig,
    kv_device_bytes: u64,
) -> u64 {
    let windowed = sliding_pool_blocks(dims, sizing, cache);
    let global_bytes = global_block_bytes(dims, sizing).max(1);
    let global = (kv_device_bytes.saturating_sub(cuda_windowed_pools_bytes(dims, sizing, cache))
        / global_bytes)
        .saturating_sub(1)
        .min(i32::MAX as u64);
    let device = u128::from(global) * u128::from(global_bytes)
        + u128::from(windowed)
            * (u128::from(sliding_block_bytes(dims, sizing))
                + u128::from(drafter_block_bytes(dims, sizing)));
    let smallest = u128::from(global.min(windowed).max(1));
    u64::try_from((2 * device).div_ceil(smallest)).unwrap_or(u64::MAX)
}
