//! The [`SparseMoe`](MemoryModel::SparseMoe) model's pools, seats and scratch.

use super::*;

/// KV positions of a sparse-MoE model's device pool for each buffer of its
/// state pool's margin ([`sparse_moe_state_buffers`]): about one cached
/// conversation's KV for each snapshot it is continued from.
pub const SPARSE_MOE_POSITIONS_PER_STATE: u64 = 8192;

/// State buffers of a sparse-MoE model's pool (Qwen4's) beside `kv_blocks`
/// KV blocks: the reserved zero state, a base per seat (`MAX_SEQS`, `S`),
/// and a shared margin of max(`S` / 4, 16, `P` /
/// [`SPARSE_MOE_POSITIONS_PER_STATE`]), `P` the pool's `kv_blocks` ×
/// `KV_BLOCK_SIZE` positions, with or without the prefix cache. A Qwen4
/// state image is about 66 MB, so the pool holds no snapshot a seat: a row
/// writes its last boundary into its base in place unless a cache entry
/// holds that base, and the margin holds those fresh buffers and the cache's
/// snapshots (conversations' continuation points, and branch and
/// regeneration points), pooled across seats. A cached conversation keeps
/// its KV and its continuation point's snapshot, so the margin grows with
/// the KV the cache can hold, and neither pool runs out long before the
/// other. The core reclaims the snapshots no conversation would resume from
/// first, then the least recently used, demoting
/// them to the host tier when there is one, unpins a sequence's branch and
/// regeneration points under pressure, and preempts the newest sequence when
/// no buffer is left. Saturates.
pub fn sparse_moe_state_buffers(sizing: &Sizing, kv_blocks: u64) -> u64 {
    let seats = u64::from(sizing.max_seqs);
    let positions = kv_blocks.saturating_mul(u64::from(sizing.kv_block_size));
    let margin = (seats / 4)
        .max(16)
        .max(positions / SPARSE_MOE_POSITIONS_PER_STATE);
    seats.saturating_add(margin).saturating_add(1)
}

/// Device bytes of a sparse-MoE model's pools of `kv_blocks` KV blocks: the
/// blocks with the [`sparse_moe_pad_blocks`] past them, and the
/// [`sparse_moe_state_buffers`] beside them. Saturates.
pub fn sparse_moe_pools_bytes(dims: &SparseMoeDims, sizing: &Sizing, kv_blocks: u64) -> u64 {
    kv_blocks
        .saturating_add(sparse_moe_pad_blocks(sizing))
        .saturating_mul(sparse_moe_kv_block_bytes(dims, sizing))
        .saturating_add(
            sparse_moe_state_buffers(sizing, kv_blocks).saturating_mul(dims.state_image_bytes()),
        )
}

/// A sparse-MoE model's device pools from `kv_device_bytes` (Qwen4's node,
/// `cuda::derive_qwen4_pools`): the most KV blocks, at most `i32::MAX`,
/// whose [`sparse_moe_pools_bytes`] fit the budget, and their
/// [`sparse_moe_state_buffers`]; `None` when not even the state pool of no
/// blocks fits.
pub fn sparse_moe_device_pools(
    dims: &SparseMoeDims,
    sizing: &Sizing,
    kv_device_bytes: u64,
) -> Option<(u64, u64)> {
    let fits = |n: u64| sparse_moe_pools_bytes(dims, sizing, n) <= kv_device_bytes;
    if !fits(0) {
        return None;
    }
    // The bytes grow with the blocks: the most that fit, by bisection.
    let block = sparse_moe_kv_block_bytes(dims, sizing).max(1);
    let (mut lo, mut hi) = (0u64, (kv_device_bytes / block).min(i32::MAX as u64));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some((lo, sparse_moe_state_buffers(sizing, lo)))
}

/// Pad blocks the CUDA executor of a sparse-MoE model (Qwen4's) keeps past
/// every KV pool's count, where a decode rung's padding rows write: the
/// blocks a padding row's positions (its own, its drafts' and the drafter's
/// one later) span, `(2k + 1) / B + 1`.
pub fn sparse_moe_pad_blocks(sizing: &Sizing) -> u64 {
    (2 * u64::from(sizing.draft_tokens) + 1) / u64::from(sizing.kv_block_size.max(1)) + 1
}

/// Bytes of one KV block of a sparse-MoE model on the device, every group
/// together: the target's attention layers (BF16 K and V, then their
/// indexer keys) and, drafting, the drafter's layer the same way with its
/// block's boundary tap. Every group holds one count of blocks. Saturates.
pub fn sparse_moe_kv_block_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let b = u64::from(sizing.kv_block_size.max(1));
    let target = b
        .saturating_mul(dims.kv_bytes_per_position())
        .saturating_add(dims.index_block_bytes(dims.attention_layers, b));
    if sizing.draft_tokens > 0 {
        target
            .saturating_add(b.saturating_mul(2 * dims.kv_width() * 2))
            .saturating_add(dims.index_block_bytes(1, b))
            .saturating_add(dims.tap_bytes())
    } else {
        target
    }
}

/// Device bytes a sparse-MoE model's executor keeps per seat: its live
/// state image, its tail ring of `KV_BLOCK_SIZE − 1 + DRAFT_TOKENS`
/// positions (at least one), and `DRAFT_TOKENS + 1` kept rows of its
/// streams. Saturates.
pub fn sparse_moe_seat_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let k = u64::from(sizing.draft_tokens);
    let tail = (u64::from(sizing.kv_block_size.max(1)) - 1 + k).max(1);
    dims.state_image_bytes()
        .saturating_add(tail.saturating_mul(dims.tail_bytes_per_position()))
        .saturating_add((k + 1).saturating_mul(dims.kept_row_bytes()))
}

/// Bytes of a sampling row's work area (`eidola-engine-cuda`'s
/// `qwen_sampler::SAMPLE_WORK_ROW`).
pub const SAMPLE_WORK_ROW_BYTES: u64 = 20_608;

/// Bytes of one candidate position's acceptance work (`qwen_sampler::ACCEPT_WORK_ROW`).
pub const ACCEPT_WORK_ROW_BYTES: u64 = 2_064;

/// Rows the sparse attention gathers at once (`qwen4::program::ATTN_CHUNK`).
pub const SPARSE_ATTENTION_CHUNK: u64 = 32;

/// Rows of the fast profile's expert blocks (`eidola-engine-cuda`'s
/// `permute::EXPERT_BLOCK_ROWS`): its placement rounds each expert's
/// run of routed pairs to whole blocks.
pub const SPARSE_MOE_EXPERT_BLOCK_ROWS: u64 = 128;

/// Experts the fast profile's placement pads a block for
/// (`permute::PERMUTE_GROUPS`), whatever the model routes to.
pub const SPARSE_MOE_PLACEMENT_EXPERTS: u64 = 256;

/// Keys a fast-profile attention split covers (`fa2::d256::LIST_SPLIT_KEYS`):
/// a query's selection makes one partial state a split.
pub const SPARSE_MOE_LIST_SPLIT_KEYS: u64 = 256;

/// Parts of the fast profile's widest split product a row of the hidden
/// size: its split BF16 projections (`qwen4::cutlass::BF16_SPLITS`) are at
/// most four parts of `hidden` rows or of fewer values.
pub const SPARSE_MOE_SPLIT_PARTS: u64 = 4;

/// Bounds the fast profile's buffers of no row: the placement's counts and
/// scratch, each expert's end row, the grouped GEMM's arrays and its
/// workspace (on any supported GPU), the attention's sinks.
pub const SPARSE_MOE_FAST_FIXED_BYTES: u64 = 8 << 20;

/// Words a sparse-MoE pass table holds per row: its positions, targets,
/// table, where its list's pages start, row copies and the rest
/// (`qwen4::scratch`'s `ROW_WORDS`); a sequence's page and KV tables are its
/// rows' together, and its list's pages are written into the step scratch.
pub const SPARSE_MOE_TABLE_ROW_WORDS: u64 = 1024;

/// Words a sparse-MoE pass table holds besides its rows', its alignment in
/// the step's program included (`qwen4::scratch`'s `PASS_WORDS` and
/// `PASS_ALIGN_WORDS`).
pub const SPARSE_MOE_TABLE_PASS_WORDS: u64 = 4096 + 64 * 64;

/// The table ring's least size (`qwen4::program::TABLE_RING_MIN`).
const SPARSE_MOE_TABLE_RING_MIN: u64 = 1 << 20;

/// The key width the DeltaNet's staged queries and keys take, whatever the
/// model's (`eidola-engine-cuda`'s `deltanet::KEY_DIM`).
const SPARSE_MOE_DELTANET_KEY_DIM: u64 = 128;

/// A sparse-MoE model's step scratch, bounded from above in either profile:
/// the buffers its step program grows to (`eidola-engine-cuda`'s
/// `qwen4::program::buffer_bytes`, each allocated at the next power of two),
/// its table ring, its decode rungs' tables and every seat's resident tables,
/// at the most any pass of the
/// sizing needs (`qwen4::scratch::scratch_bound`, the executor's own bound,
/// which the node's tests hold below this one). With `N` =
/// `MAX_BATCHED_TOKENS`, `S` = `MAX_SEQS`, `k` = `DRAFT_TOKENS`, `B` =
/// `KV_BLOCK_SIZE`, the tail `T` = `B − 1 + k`, `G` the groups of a
/// `MAX_MODEL_LEN` sequence:
///
/// - a pass's rows `R` = max(`N`, `S`) (a step's drafts count among its
///   `N` tokens): per row the streams, the
///   mixers', blocks', DeltaNet's, n-gram's, attention's and the experts'
///   rows (the routed pairs, by the larger of the profiles' paddings: the
///   fast one's a block more an expert of
///   [`SPARSE_MOE_PLACEMENT_EXPERTS`]), the
///   fast profile's split products and attention partials;
/// - the DeltaNet's staged positions, `N + Sk` (a live image runs at most
///   `k` positions behind, the node's state strategy), and three convolution
///   rows (or the injection's history) a seat more;
/// - the exact profile's gather of [`SPARSE_ATTENTION_CHUNK`] rows of a
///   whole selection, its scores and its gather table;
/// - the head's `S(k + 1)` rows of input and f32 logits, the drafter's f32
///   logits at its `S` drafting rows (a drafting row is one position, so a
///   pass heads at most `S` rows), and the sampler's f64 distributions,
///   drafts, work areas and read-back;
/// - a decode rung's inert copies, at most the widest row a copy moves for
///   each of a rung's most copies;
/// - the table ring, twice the largest step's program, allocated once at
///   that size: per pass, each row's words, for the target's pass over `N`
///   rows, the drafter's over `N` rows (and the closing groups' tables, `G`
///   words and one a close) and each chain depth's over `S`; and the decode
///   rungs' one table, the largest rung's program (the target over its rows
///   and their drafts);
/// - every seat's resident tables and the padding rows' seat's, for the
///   target and, drafting, the drafter: a page table of `G + 1` words to a
///   whole block's pages (the drafter's score table its words from the
///   second) and a KV table of a word a block and one more;
/// - `RECURRENT_SCRATCH_FIXED_BYTES` (64 KiB),
///   [`SPARSE_MOE_FAST_FIXED_BYTES`], and half the largest buffer but the
///   ring: a buffer's replacement is allocated before the one it replaces is
///   freed (the ring's once, from its least size).
///
/// Saturates.
pub fn sparse_moe_step_scratch_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let pow2 = |x: u64| x.max(8).checked_next_power_of_two().unwrap_or(u64::MAX);
    let n = u64::from(sizing.max_batched_tokens);
    let s = u64::from(sizing.max_seqs);
    let k = u64::from(sizing.draft_tokens);
    let b = u64::from(sizing.kv_block_size.max(1));
    let d = dims;
    let (sw, hid, cd, vd, v) = (
        d.stream_width(),
        d.hidden,
        d.conv_dim(),
        d.value_dim(),
        d.vocab,
    );
    let r = n.max(s).max(1);
    let staged = n.saturating_add(s.saturating_mul(k)).max(1);
    let conv_rows = staged.saturating_add(3 * s).max(4);
    let ng_rows = staged.saturating_add(d.ngram_history * s);
    let head = (s * (k + 1)).max(1);
    let samples = (s * (k + 1)).max(1);
    let drafting = s.max(1);
    let pairs = r.saturating_mul(d.top_k);
    let block_rows = SPARSE_MOE_EXPERT_BLOCK_ROWS;
    let m_pad = pairs.next_multiple_of(4).max(4).max(
        pairs
            .saturating_add(pairs.min(SPARSE_MOE_PLACEMENT_EXPERTS) * (block_rows - 1))
            .div_ceil(block_rows)
            * block_rows,
    );
    let chunk = r.min(SPARSE_ATTENTION_CHUNK);
    let lcap = d.selection_positions();
    let kvw = d.kv_width();
    let qw = d.q_heads * d.head_dim;
    let groups = u64::from(sizing.max_model_len).div_ceil(b) * b / d.index_group;
    let expert_in = hid.max(d.expert_width);
    let late_words = 4 * (chunk * lcap * 2 + 4) + 2 * (chunk + 4) + 16;
    let partials = r.saturating_mul(lcap.div_ceil(SPARSE_MOE_LIST_SPLIT_KEYS));
    let copy_width = [cd, sw, vd, 2 * d.v_heads, hid, d.index_dim]
        .into_iter()
        .max()
        .unwrap_or(1);
    // A rung's most copies a row: its staging and keeping of the folded
    // positions (at most `k`, a state write a block) and of its drafts, its
    // taps and closes.
    let writes = (k + 1) / b + 1;
    let hn = d.ngram_history;
    let pad_per_row = [
        3 + k + 1 + k,
        3 * writes + 4 + k,
        hn + k,
        hn * writes + hn + 1 + k,
        3 + k,
        hn,
        2,
        d.index_group,
    ]
    .into_iter()
    .max()
    .unwrap_or(1);
    let per_rows = [
        // H, Hn, Mu, NgK, NgG, Dh, Dsrc, Dhn.
        (8, sw * 2),
        // Mx, Ma, Ba, Bm, Ones.
        (1, (d.mixer_rank + d.streams) * 2),
        (1, d.mixer_rank * 2),
        (3, d.streams * 2),
        // X, Y, NgV, Z, De, Den, De1, Xf, Dxf.
        (9, hid * 2),
        (1, d.projection * 2),
        // NewF, AbN, ORows, Nrm, NgE.
        (1, cd * 4),
        (1, 2 * d.v_heads * 4),
        (1, vd * 4),
        (1, vd * 2),
        (1, d.ngram_width * 2),
        // Kr, Q, Iq, Sc, Gr, Cnt, Pg, Ao, Ag.
        (1, kvw * 2),
        (3, qw * 2),
        (1, d.index_heads * d.index_dim * 2),
        (1, groups.saturating_mul(4)),
        (1, (d.index_budget + 1) * 4),
        (1, 4),
        (1, lcap * 4),
        // Exp, Ew, RowOf, Sh.
        (3, d.top_k * 4),
        (1, d.shared_width * 2),
        // The fast profile's split products and attention partials.
        (1, SPARSE_MOE_SPLIT_PARTS * hid * 4),
    ];
    let (mut bytes, mut largest) = (
        RECURRENT_SCRATCH_FIXED_BYTES + SPARSE_MOE_FAST_FIXED_BYTES,
        0,
    );
    let mut add = |x: u64| {
        bytes = bytes.saturating_add(pow2(x));
        largest = largest.max(pow2(x));
    };
    for (count, row) in per_rows {
        for _ in 0..count {
            add(r.saturating_mul(row));
        }
    }
    add(partials.saturating_mul(qw * 2));
    add(partials.saturating_mul(d.q_heads * 4));
    // The DeltaNet's staging: Conv, AbS, Dq, Dk, Dv, Dbeta, Dalpha, Do.
    add(conv_rows.saturating_mul(cd * 4));
    add(staged.saturating_mul(2 * d.v_heads * 4));
    add(staged.saturating_mul(d.k_heads * SPARSE_MOE_DELTANET_KEY_DIM * 4));
    add(staged.saturating_mul(d.k_heads * SPARSE_MOE_DELTANET_KEY_DIM * 4));
    add(staged.saturating_mul(vd * 4));
    add(staged.saturating_mul(d.v_heads * 4));
    add(staged.saturating_mul(d.v_heads * 4));
    add(staged.saturating_mul(vd * 4));
    // The injection's staged convolution rows.
    add(ng_rows.saturating_mul(sw * 4));
    // The exact gather and its scores, the drafter's compression staging.
    add(chunk.saturating_mul(2 * lcap * kvw * 2));
    add(chunk.saturating_mul(d.q_heads * lcap * 4));
    add(r.saturating_mul((d.index_group + 1) * d.index_dim * 2));
    // The routed pairs: codes, scales, gate and up, outputs.
    add(m_pad.saturating_mul(expert_in));
    add(m_pad.saturating_mul(expert_in / 128 * 4));
    add(m_pad.saturating_mul(2 * d.expert_width * 2));
    add(m_pad.saturating_mul(hid * 2));
    // The head and the sampler: the target's logits, the drafter's (a row a
    // drafting row, one when not drafting).
    add(head.saturating_mul(hid * 2));
    add(head.saturating_mul(v * 4));
    add(if k > 0 { drafting } else { 1 }.saturating_mul(v * 4));
    add(samples.saturating_mul(v * 8));
    add(samples.saturating_mul(v * 8));
    add(k.max(1).saturating_mul(drafting).saturating_mul(v * 8));
    add(k.max(1).saturating_mul(drafting).saturating_mul(4));
    add(samples.max(r).saturating_mul(SAMPLE_WORK_ROW_BYTES));
    // Acceptance's work: a row a candidate position, `k + 1` a drafting row.
    add(drafting
        .saturating_mul(k + 1)
        .saturating_mul(ACCEPT_WORK_ROW_BYTES));
    // The zero rows, the read-back, the exact gather's table, a rung's inert
    // copies.
    add(3 * cd * 4);
    add(d.ngram_history.max(1) * sw * 4);
    add((1 + samples + drafting * (k + 2)) * 4);
    add(late_words * 4);
    add(s.saturating_mul(pad_per_row).saturating_mul(copy_width * 4));
    // The tables: the passes' rows name their seats' resident tables.
    let row_words = SPARSE_MOE_TABLE_ROW_WORDS;
    let target = |rows: u64| {
        rows.saturating_mul(row_words)
            .saturating_add(SPARSE_MOE_TABLE_PASS_WORDS)
    };
    let drafter = |rows: u64, closes: u64| {
        rows.saturating_mul(row_words)
            .saturating_add(groups + closes)
            .saturating_add(SPARSE_MOE_TABLE_PASS_WORDS)
    };
    let mut step_words = target(r);
    if k > 0 {
        step_words = step_words
            .saturating_add(drafter(r, r / d.index_group + s))
            .saturating_add(k.saturating_mul(drafter(s, s)));
    }
    let ring =
        (2 * step_words.saturating_mul(4).next_multiple_of(256)).max(SPARSE_MOE_TABLE_RING_MIN);
    bytes = bytes.saturating_add(ring);
    largest = largest.max(SPARSE_MOE_TABLE_RING_MIN);
    let mut rung_table = 0u64;
    let mut widths = vec![0, k];
    widths.dedup();
    for w in widths {
        let cap = s.min(n / (w + 1));
        let mut rungs: Vec<u64> = (0..32)
            .map(|i| 1u64 << i)
            .take_while(|&x| x < cap)
            .collect();
        if cap > 0 {
            rungs.push(cap);
        }
        for rows in rungs {
            let mut words = target(rows * (1 + w));
            if k > 0 {
                words = words.saturating_add(drafter(rows, rows).saturating_mul(w.max(1)));
            }
            rung_table = rung_table.max(words.saturating_mul(4));
        }
    }
    let page_stride = (groups + 1).next_multiple_of((b / d.index_group).max(1));
    let kv_stride = groups
        .saturating_mul(d.index_group)
        .saturating_add(1)
        .div_ceil(b);
    let seat_tables = (s + 1)
        .saturating_mul(1 + u64::from(k > 0))
        .saturating_mul(page_stride.saturating_add(kv_stride).saturating_mul(4));
    bytes
        .saturating_add(rung_table)
        .saturating_add(seat_tables)
        .saturating_add(largest / 2)
}

/// A sparse-MoE model's reserve ([`cuda_device_reserve_bytes`]):
/// [`sparse_moe_seat_bytes`] for every seat and the padding rows' seat, the
/// RoPE tables over `MAX_MODEL_LEN + DRAFT_TOKENS + 1` positions, and
/// [`sparse_moe_step_scratch_bytes`]. Saturates.
pub(super) fn sparse_moe_reserve_bytes(dims: &SparseMoeDims, sizing: &Sizing) -> u64 {
    let rope_positions = u64::from(sizing.max_model_len) + u64::from(sizing.draft_tokens) + 1;
    (u64::from(sizing.max_seqs) + 1)
        .saturating_mul(sparse_moe_seat_bytes(dims, sizing))
        .saturating_add(rope_positions.saturating_mul(dims.rope_bytes_per_position()))
        .saturating_add(sparse_moe_step_scratch_bytes(dims, sizing))
}
