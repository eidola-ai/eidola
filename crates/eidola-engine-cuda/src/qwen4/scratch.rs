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
    /// The pass-table ring at its largest.
    pub table_ring: u64,
    /// Every decode rung's table.
    pub rung_tables: u64,
    /// The largest single buffer: a buffer's replacement is allocated before the one it
    /// replaces is freed, which holds at most half of it.
    pub largest: u64,
}

impl ScratchBound {
    /// The whole bound: every buffer, the ring and the rungs' tables, and the transient
    /// of one buffer's replacement.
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
    let table = (step_table_words(&dims, cfg, &need) * 4).next_multiple_of(TABLE_ALIGN);
    let table_ring = grown((2 * table).max(TABLE_RING_MIN));
    largest = largest.max(table_ring);
    let mut rung_tables = 0u64;
    for (w, rows) in crate::mimo::draft::draft_ladders(&cfg.buckets, cfg.draft_tokens) {
        for r in rows {
            rung_tables =
                rung_tables.saturating_add((rung_table_words(&dims, cfg, r, w).max(1) * 4) as u64);
        }
    }
    Ok(ScratchBound {
        buffers,
        table_ring,
        rung_tables,
        largest,
    })
}

/// The most any pass of `cfg` needs of the scratch: an eager step's (its rows at most a
/// bucket's tokens; its sequences at most a bucket's; the target's second pass over every
/// sequence's drafts; the drafter's passes over at most its host positions or its
/// sequences, closing a group a row; each staged position's fold at most the
/// strategy's), and every decode rung's.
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
    let rows_b = s * k;
    let staged = (n + s * fold).max(rows_b);
    let mut need = Need {
        rows: n.max(rows_b),
        staged,
        conv_rows: (staged + 3 * s).max(rows_b + 3 * s),
        ng_rows: (staged + h * s).max(rows_b + h * s),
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

/// Words a pass table holds per row besides its page tables: its KV table (a word a
/// block of the longest sequence, and one more), its positions, targets, lists' pages
/// (one per selected position at most), row copies and the rest.
fn row_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig) -> usize {
    let kv = (d.table_width() * d.group + 1).div_ceil(cfg.block_size) as usize;
    kv + 2 * d.list_cap() as usize + 1024
}

/// Words a pass table holds besides its rows'.
const PASS_WORDS: usize = 4096;

/// Words of a pass's tables in a program, its alignment included, at most.
const PASS_ALIGN_WORDS: usize = 64 * 64;

/// A target pass over `rows` rows: a page table a row, and the rest.
fn target_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig, rows: usize) -> usize {
    rows * (d.groups as usize + row_words(d, cfg)) + PASS_WORDS + PASS_ALIGN_WORDS
}

/// A drafter pass over `rows` rows closing `closes` groups: two page tables a row (its
/// pages, its scores' pages), one a close, and the rest.
fn drafter_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig, rows: usize, closes: usize) -> usize {
    rows * (2 * d.groups as usize + row_words(d, cfg))
        + closes * d.groups as usize
        + PASS_WORDS
        + PASS_ALIGN_WORDS
}

/// The most words an eager step's program holds, `need` its passes' bound: the target
/// over its host tokens, the drafter over its host positions (closing a group every
/// `group` positions and one a sequence), each depth of the chain, and the target over
/// the drafts.
pub(super) fn step_table_words(d: &Dims, cfg: &Qwen4CudaExecutorConfig, need: &Need) -> usize {
    let s = cfg.buckets.iter().map(|b| b.max_seqs).max().unwrap_or(0) as usize;
    let k = cfg.draft_tokens as usize;
    let mut words = target_words(d, cfg, need.rows);
    if k > 0 {
        words += drafter_words(d, cfg, need.rows, need.rows / d.group as usize + s);
        words += k * drafter_words(d, cfg, s, s);
        words += target_words(d, cfg, s * (k + 3));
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
    let mut words = target_words(d, cfg, r);
    if cfg.draft_tokens > 0 {
        words += drafter_words(d, cfg, r, r);
        words += w * drafter_words(d, cfg, r, r);
        words += target_words(d, cfg, r * w.max(1));
    }
    words
}
