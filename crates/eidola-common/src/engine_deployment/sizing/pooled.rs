//! The [`Pooled`](MemoryModel::Pooled) model's pools and scratch.

use super::*;

/// A pooled model's reserve ([`cuda_device_reserve_bytes`]):
/// [`step_scratch_bytes`], the device block tables, and the RoPE tables over
/// `MAX_MODEL_LEN`. Saturates.
pub(super) fn pooled_reserve_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    step_scratch_bytes(dims, sizing)
        .saturating_add(block_table_bytes(sizing))
        .saturating_add(
            u64::from(sizing.max_model_len).saturating_mul(dims.rope_bytes_per_position),
        )
}

/// The rows a pooled model's step scratch is sized for: `MAX_BATCHED_TOKENS`,
/// or with drafting every slot of `MAX_SEQS` drafting rows when that is more.
pub fn step_scratch_rows(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let pass = if sizing.draft_tokens > 0 {
        u64::from(sizing.max_seqs).saturating_mul(dims.step_scratch.draft_slots)
    } else {
        0
    };
    u64::from(sizing.max_batched_tokens).max(pass)
}

/// Bytes one step row's index scores and candidate mask take on a pooled
/// model's device, for sequences of `MAX_MODEL_LEN`: a 16-bit
/// score for every entry the device's indexer can see (`MAX_MODEL_LEN /
/// index_ratio + 1`), and a 32-bit mask word for every 32 candidate blocks of
/// those entries. Saturates.
pub fn index_scratch_row_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let s = &dims.step_scratch;
    let entries = u64::from(sizing.max_model_len) / s.index_ratio.max(1) + 1;
    let mask_words = entries.div_ceil(s.candidate_entries.max(1)).div_ceil(32);
    entries
        .saturating_mul(2)
        .saturating_add(mask_words.saturating_mul(4))
}

/// A pooled model's step scratch on a device ([`PooledDims::step_scratch`]):
/// per row of [`step_scratch_rows`] its row bytes and
/// [`index_scratch_row_bytes`], per `MAX_SEQS` its seat bytes, and its fixed
/// bytes. Saturates.
pub fn step_scratch_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    let s = &dims.step_scratch;
    let drafting = sizing.draft_tokens > 0;
    let row = s
        .row_bytes
        .saturating_add(if drafting { s.draft_row_bytes } else { 0 })
        .saturating_add(index_scratch_row_bytes(dims, sizing));
    let seat = s
        .seat_bytes
        .saturating_add(u64::from(sizing.draft_tokens).saturating_mul(s.per_draft_seat_bytes))
        .saturating_add(if drafting { s.drafting_seat_bytes } else { 0 });
    step_scratch_rows(dims, sizing)
        .saturating_mul(row)
        .saturating_add(u64::from(sizing.max_seqs).saturating_mul(seat))
        .saturating_add(s.fixed_bytes)
}

/// Bytes of one block of every one of a pooled model's [`PooledDims::kv_groups`]
/// together, the drafter's only when drafting: per group `layers` ×
/// (`KV_BLOCK_SIZE` / `ratio`) entries of `entry_bytes`, padded to 16 bytes.
/// Saturates rather than wraps.
pub fn uniform_kv_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_kv_bank_block_bytes(dims, sizing)
        .saturating_add(uniform_kv_window_block_bytes(dims, sizing))
}

/// [`uniform_kv_block_bytes`] of the bank groups alone.
pub fn uniform_kv_bank_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_group_block_bytes(dims, sizing, false)
}

/// [`uniform_kv_block_bytes`] of the window groups alone.
pub fn uniform_kv_window_block_bytes(dims: &PooledDims, sizing: &Sizing) -> u64 {
    uniform_group_block_bytes(dims, sizing, true)
}

/// Blocks of every window group of a pooled model,
/// the null block among them: with `B` = `KV_BLOCK_SIZE`, `W` =
/// [`PooledDims::sliding_window`] (the most positions before a row's own that a
/// window group holds for it: the drafter's context), `R` = ⌈`W` / `B`⌉ + 1
/// and `P` = [`RETENTION_POINTS`] with the prefix cache (else 0),
/// 1 + `MAX_SEQS` × ((1 + `P`) × `R` + 1) + ⌈`MAX_BATCHED_TOKENS` / `B`⌉:
/// per seat its live window, the block after it and `P` retained windows, and
/// the positions one step adds. Saturates rather than wraps.
pub fn uniform_kv_window_blocks(dims: &PooledDims, sizing: &Sizing, cache: &CacheConfig) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let points = if cache.enabled { RETENTION_POINTS } else { 0 };
    let window_blocks = dims.sliding_window.div_ceil(b) + 1;
    u64::from(sizing.max_seqs)
        .saturating_mul((1 + points).saturating_mul(window_blocks).saturating_add(1))
        .saturating_add(1 + u64::from(sizing.max_batched_tokens).div_ceil(b))
}

fn uniform_group_block_bytes(dims: &PooledDims, sizing: &Sizing, window: bool) -> u64 {
    let b = u64::from(sizing.kv_block_size);
    dims.kv_groups
        .iter()
        .filter(|g| g.window == window && (sizing.draft_tokens > 0 || !g.drafter))
        .fold(0u64, |sum, g| {
            let image = g
                .layers
                .saturating_mul(b / g.ratio.max(1))
                .saturating_mul(g.entry_bytes);
            sum.saturating_add(image.saturating_add(15) / 16 * 16)
        })
}
