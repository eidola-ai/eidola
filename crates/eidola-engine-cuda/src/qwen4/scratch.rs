//! The step scratch a configuration's executor holds at most, with no device: the bound
//! the node sizes a device by. It is computed from the functions the executor itself
//! sizes its scratch with ([`program::buffer_bytes`], [`rung_caps_of`] and
//! [`rung_need_of`], [`dims_of`] and [`linear_shapes`]), at the most any pass of the
//! configuration needs ([`need_bound`]), which the executor holds every pass to.

use super::program::{BUFFERS, Need, ScratchParams, TABLE_ALIGN, TABLE_RING_MIN, buffer_bytes};
use super::*;

/// The scratch a configuration's executor holds at most, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchBound {
    /// Every scratch buffer at its largest (each allocated at a power of two).
    pub buffers: u64,
    /// The pass-table ring, which grows once, to its one size.
    pub table_ring: u64,
    /// The decode rungs' one table.
    pub rung_tables: u64,
    /// The largest single buffer but the ring: a buffer's replacement is allocated before
    /// the one it replaces is freed, which holds at most half of it.
    pub largest: u64,
}

impl ScratchBound {
    /// The whole bound: every buffer, the ring and the rungs' table, and the transient of
    /// one buffer's replacement (the ring's, from its least size, at most the largest's).
    pub fn total(&self) -> u64 {
        self.buffers
            .saturating_add(self.table_ring)
            .saturating_add(self.rung_tables)
            .saturating_add(self.largest / 2)
    }

    /// Whether every part of `self` is at most `bound`'s.
    pub fn within(&self, bound: &ScratchBound) -> bool {
        self.buffers <= bound.buffers
            && self.table_ring <= bound.table_ring
            && self.rung_tables <= bound.rung_tables
            && self.largest <= bound.largest
    }
}

/// The scratch the executor of `cfg` over a model of `config` holds at most in `profile`,
/// on a device whose grouped GEMM takes `grouped_workspace` bytes of workspace
/// (`crate::mimo::gemm_grouped::workspace_bytes` of its SMs). Decode graphs add none of
/// the scratch's own: the rungs' needs are counted whether or not they run.
pub fn scratch_bound(
    config: &Qwen4Config,
    cfg: &Qwen4CudaExecutorConfig,
    profile: QwenProfile,
    grouped_workspace: usize,
) -> Result<ScratchBound> {
    let dims = dims_of(config, cfg)?;
    let fast = profile == QwenProfile::Fast;
    let drafting = cfg.draft_tokens > 0;
    let parts_width = if fast {
        parts_width_of(&linear_shapes(config, drafting), &cfg.bf16_splits)
    } else {
        0
    };
    let need = need_bound(&dims, cfg, fast)?;
    let params = ScratchParams {
        fast,
        parts_width,
        grouped_workspace,
        depth: cfg.draft_tokens as usize,
        sampleable_vocab_size: cfg.sampleable_vocab_size as usize,
    };
    let sizes: [_; BUFFERS] = buffer_bytes(&dims, &params, &need);
    let grown = |bytes: usize| (bytes as u64).max(8).next_power_of_two();
    let mut buffers = 0u64;
    let mut largest = 0u64;
    for (b, bytes) in sizes {
        if b == program::B::Tb {
            continue;
        }
        let g = grown(bytes);
        buffers = buffers.saturating_add(g);
        largest = largest.max(g);
    }
    let table_ring = table_ring_bytes(step_table_words(&dims, cfg, &need)) as u64;
    largest = largest.max(TABLE_RING_MIN as u64);
    Ok(ScratchBound {
        buffers,
        table_ring,
        rung_tables: rung_table_bytes(&dims, cfg) as u64,
        largest,
    })
}

/// Bytes of the table ring for steps of at most `words` words of tables: two of the
/// largest, each aligned, and at least [`TABLE_RING_MIN`].
pub(super) fn table_ring_bytes(words: usize) -> usize {
    (2 * (words * 4).next_multiple_of(TABLE_ALIGN)).max(TABLE_RING_MIN)
}

/// Bytes of the decode rungs' one table: the largest rung's program.
pub(super) fn rung_table_bytes(d: &Dims, cfg: &Qwen4CudaExecutorConfig) -> usize {
    crate::mimo::draft::draft_ladders(&cfg.buckets, cfg.draft_tokens)
        .into_iter()
        .flat_map(|(w, rows)| rows.into_iter().map(move |r| (w, r)))
        .map(|(w, r)| rung_table_words(d, cfg, r, w).max(1) * 4)
        .max()
        .unwrap_or(4)
}

/// The most any pass of `cfg` needs of the scratch: an eager step's (its rows, drafts
/// included, at most a bucket's tokens; its sequences at most a bucket's; the drafter's
/// rows; each staged position's fold at most the strategy's), and every decode rung's.
pub(super) fn need_bound(d: &Dims, cfg: &Qwen4CudaExecutorConfig, fast: bool) -> Result<Need> {
    let n = cfg.buckets.iter().map(|b| b.max_tokens).max().unwrap_or(0) as usize;
    let s = cfg.buckets.iter().map(|b| b.max_seqs).max().unwrap_or(0) as usize;
    let k = cfg.draft_tokens as usize;
    let h = d.ng_hist as usize;
    let fold = match cfg.strategy {
        StateStrategy::Live => k,
        StateStrategy::Lagging => (cfg.block_size - 1) as usize + k,
    };
    let drafting = k > 0;
    let staged = n + s * fold;
    let mut need = Need {
        rows: n.max(s),
        staged,
        conv_rows: staged + 3 * s,
        ng_rows: staged + h * s,
        head: s * (k + 1),
        close: if drafting { n.max(s) } else { 0 },
        samples: s * (k + 1),
        drafting: if drafting { s } else { 0 },
        pad: 0,
    };
    for (w, rows) in crate::mimo::draft::draft_ladders(&cfg.buckets, cfg.draft_tokens) {
        for r in rows {
            let caps = rung_caps_of(d, cfg, fast, r, w)?;
            need = need.max(rung_need_of(d, cfg, r, w, &caps));
        }
    }
    Ok(need)
}

/// Words a pass table holds per row: its positions, targets, table, lists' pages (one
/// per selected position at most), row copies and the rest.
fn row_words(d: &Dims) -> usize {
    2 * d.list_cap() as usize + 1024
}

/// Words of a sequence's KV table: a word a block of the longest sequence, and one more.
fn kv_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig) -> usize {
    (d.table_width() * d.group + 1).div_ceil(cfg.block_size) as usize
}

/// Words a pass table holds besides its rows'.
const PASS_WORDS: usize = 4096;

/// Words of a pass's tables in a program, its alignment included, at most.
const PASS_ALIGN_WORDS: usize = 64 * 64;

/// A target pass over `rows` rows of `seqs` sequences: a page table and a KV table a
/// sequence, and the rest.
fn target_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig, rows: usize, seqs: usize) -> usize {
    rows * row_words(d)
        + seqs * (d.groups as usize + kv_words(d, cfg))
        + PASS_WORDS
        + PASS_ALIGN_WORDS
}

/// A drafter pass over `rows` rows of `seqs` sequences closing `closes` groups: a page
/// table of one more word (its scores' table the same words) and a KV table a sequence,
/// the closes' tables (a word a group and a close), and the rest.
fn drafter_words(
    d: &Dims,
    cfg: &Qwen4CudaExecutorConfig,
    rows: usize,
    seqs: usize,
    closes: usize,
) -> usize {
    rows * row_words(d)
        + seqs * (d.groups as usize + 1 + kv_words(d, cfg))
        + d.groups as usize
        + closes
        + PASS_WORDS
        + PASS_ALIGN_WORDS
}

/// The most words an eager step's program holds, `need` its passes' bound: the target
/// over its host tokens and drafts, the drafter over its host positions (closing a group
/// every `group` positions and one a sequence) and each depth of the chain, each over at
/// most a bucket's sequences.
pub(super) fn step_table_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig, need: &Need) -> usize {
    let s = cfg.buckets.iter().map(|b| b.max_seqs).max().unwrap_or(0) as usize;
    let k = cfg.draft_tokens as usize;
    let mut words = target_words(d, cfg, need.rows, s);
    if k > 0 {
        words += drafter_words(d, cfg, need.rows, s, need.rows / d.group as usize + s);
        words += k * drafter_words(d, cfg, s, s, s);
    }
    words
}

/// The most words the program of a decode rung of `rows` rows at width `w` holds.
pub(super) fn rung_table_words(
    d: &Dims,
    cfg: &Qwen4CudaExecutorConfig,
    rows: u32,
    w: u32,
) -> usize {
    let (r, w) = (rows as usize, w as usize);
    let mut words = target_words(d, cfg, r * (1 + w), r);
    if cfg.draft_tokens > 0 {
        words += w.max(1) * drafter_words(d, cfg, r, r, r);
    }
    words
}
