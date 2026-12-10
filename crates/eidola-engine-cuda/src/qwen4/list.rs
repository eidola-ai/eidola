//! The fast profile's sparse attention: FA2 d256 ([`crate::fa2_d256`]) over each query's
//! selection, one request a query (query length 1, the GQA group packed into the query
//! tile), its keys the selection's positions in ascending order read through a paged
//! view of the KV planes. The target's groups are pages of the view (page size the
//! indexer group); the drafter's keys sit one position past its groups, so its view has
//! pages of one position.
//!
//! The plan depends on the queries' list lengths alone ([`list_len`]): the selection's
//! closed groups, at most the budget, then the open group. So the host plans every pass
//! from the positions it already holds, and only the page indices come from the
//! selection, written by [`crate::qwen4::device::Qwen4Kernels::q4_list_pages`]
//! ([`ListPagesArgs`]). The 64-key tiles and the splits ([`LIST_SPLIT_KEYS`]) fall at fixed list indices, so
//! a query's bits are a function of its list alone.

use super::super::fa2_d256::{Fa2Args, LIST_SPLIT_KEYS};
use super::abi::{AttendPagesParams, ListPagesParams};
use crate::mimo::attention::AttnLayer;
use crate::{CudaError, Result};

/// The keys a query at entry `entry` reads: its closed groups up to the budget, then its
/// open group's positions (none when the entry closes a group).
pub fn list_len(entry: u32, group: u32, budget: u32) -> u32 {
    group * ((entry + 1) / group).min(budget) + (entry + 1) % group
}

/// The partial rows one query's FA2 request writes at most: one per
/// [`LIST_SPLIT_KEYS`] keys of its longest list.
pub fn partials_per_query(list_cap: u32) -> u32 {
    list_cap.div_ceil(LIST_SPLIT_KEYS)
}

/// The page indices of every query's list, for its FA2 request:
///
/// - `groups` (`[rows, list_stride]` i32) and `counts` (`[rows]`), the selection;
/// - `positions` (`[rows]`), each query's entry; its key at entry `x` is at position
///   `x + key_off`;
/// - `tables` (`[tables, table_stride]` i32), a sequence's KV blocks of `block_size`
///   positions a table, and `row_table` (`[rows]`), each query's table;
/// - `indptr` (`[rows + 1]`), where each query's pages start in `indices`.
///
/// Query `r`'s keys are the positions of its listed groups in list order (a group `j`
/// is entries `j · group ..= min(j · group + group − 1, entry)`). Each page of
/// `page_size` positions is written once, at `indices[indptr[r] + i]` for the `i`-th
/// page the keys enter: page `(b · layers · 2 · block_size + o) / page_size` for the
/// position at offset `o` of block `b`, the layer folded into the view's base
/// ([`list_layer`]). A list the selection does not write, a position the table does not
/// map, or a page count other than the request's raises the index status at `status`
/// and writes none of that query's pages.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListPagesArgs {
    pub groups: u64,
    pub counts: u64,
    pub positions: u64,
    pub tables: u64,
    pub indptr: u64,
    pub indices: u64,
    pub rows: u32,
    pub list_stride: u32,
    pub table_stride: u32,
    pub group: u32,
    pub key_off: u32,
    pub page_size: u32,
    pub block_size: u32,
    pub layers: u32,
    pub status: u64,
    pub row_table: u64,
}

impl ListPagesArgs {
    /// The `eidola_qwen4_list_pages` launch of these pages.
    pub fn params(&self) -> ListPagesParams {
        let a = *self;
        ListPagesParams {
            groups: a.groups,
            counts: a.counts,
            positions: a.positions,
            tables: a.tables,
            indptr: a.indptr,
            indices: a.indices,
            rows: a.rows,
            list_stride: a.list_stride,
            table_stride: a.table_stride,
            group: a.group,
            key_off: a.key_off,
            page_size: a.page_size,
            block_size: a.block_size,
            layers: a.layers,
            status: a.status,
            row_table: a.row_table,
        }
    }
}

/// The fast profile's attention over the lists ([`crate::qwen4::device::Qwen4Kernels::q4_fa2`]):
/// one FA2 pass, and the head dimension (FA2's is 256; a host device takes any).
#[derive(Clone, Copy, Debug)]
pub struct ListAttnArgs {
    pub fa2: Fa2Args,
    pub head_dim: u32,
    /// Run it as [`crate::fa2_d256::Fa2D256::run_shared`]: the same bits, with a
    /// group's identical chunks taken once.
    pub shared: bool,
}

/// The exact profile's attention over the rows' lists
/// ([`crate::qwen4::device::Qwen4Kernels::q4_attend_pages`]): row `r`'s query at row `r`
/// of `q` (`[rows, q_heads, head_dim]` BF16), its keys the pages
/// `indices[indptr[r] .. indptr[r + 1]]` of `layer`'s view in order, the last holding
/// `last_page_len[r]` positions, its output at row `r` of `o`. Each query is attended as
/// the exact core attends a block holding its keys in list order. The pages lie within
/// `pool_rows` rows from either base. `gather` is a GPU's interim scratch.
#[derive(Clone, Copy, Debug)]
pub struct PagesAttnArgs {
    pub q: u64,
    pub o: u64,
    pub layer: AttnLayer,
    pub indptr: u64,
    pub indices: u64,
    pub last_page_len: u64,
    pub status: u64,
    pub rows: u32,
    pub q_heads: u32,
    pub head_dim: u32,
    pub list_cap: u32,
    pub scale: f32,
    pub pool_rows: u64,
    pub gather: Gather,
}

impl PagesAttnArgs {
    /// The `eidola_qwen4_attend_pages` launch of `rows` rows from row `first`, its
    /// scores in `gather.scores`.
    pub fn params(&self, first: u32, rows: u32) -> AttendPagesParams {
        let (p, l) = (self, &self.layer);
        let row = u64::from(p.q_heads) * u64::from(p.head_dim) * 2;
        AttendPagesParams {
            q: p.q + u64::from(first) * row,
            o: p.o + u64::from(first) * row,
            k_base: l.k_base,
            v_base: l.v_base,
            indptr: p.indptr + 4 * u64::from(first),
            indices: p.indices,
            last_page_len: p.last_page_len + 4 * u64::from(first),
            scores: p.gather.scores,
            status: p.status,
            pool_rows: p.pool_rows,
            rows,
            q_heads: p.q_heads,
            kv_heads: l.num_kv_heads,
            head_dim: p.head_dim,
            k_page_stride: l.k_page_stride,
            v_page_stride: l.v_page_stride,
            page_size: l.page_size,
            list_cap: p.list_cap,
            scale: p.scale,
            reserved: 0,
        }
    }
}

/// A GPU's interim scratch for [`PagesAttnArgs`] until a kernel reads the pages in
/// place: a pool of `rows` blocks of `2 · list_cap` positions the keys and values are
/// gathered into, the cores' scores (`[rows, q_heads, list_cap]` f32) and a table of
/// `table_bytes` for the gather's items.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gather {
    pub pool: u64,
    pub scores: u64,
    pub table: u64,
    pub rows: u32,
    pub table_bytes: usize,
}

/// One query's pages ([`ListPagesArgs`]): its `list` of selected groups (`count`
/// entries), its `entry` and its `table` of blocks.
pub fn row_pages(a: &ListPagesArgs, list: &[i32], entry: u32, table: &[i32]) -> Result<Vec<u32>> {
    let (g, ps, bs) = (a.group, a.page_size, a.block_size);
    if g == 0 || ps == 0 || bs == 0 || !bs.is_multiple_of(ps) {
        return Err(CudaError::new(format!(
            "a list view of pages {ps} over blocks {bs}"
        )));
    }
    let mut pages: Vec<u32> = Vec::new();
    let mut last = None;
    for &j in list {
        let j = u32::try_from(j).map_err(|_| CudaError::new("a list past its count"))?;
        let from = j * g;
        if from > entry {
            return Err(CudaError::new(format!("group {j} past entry {entry}")));
        }
        for x in from..=(from + g - 1).min(entry) {
            let pos = x + a.key_off;
            let b = table
                .get((pos / bs) as usize)
                .and_then(|&b| u32::try_from(b).ok())
                .ok_or_else(|| CudaError::new(format!("position {pos}: no block")))?;
            let page = (u64::from(b) * u64::from(a.layers) * 2 * u64::from(bs)
                + u64::from(pos % bs))
                / u64::from(ps);
            let page = u32::try_from(page).map_err(|_| CudaError::new("a page past u32"))?;
            if last != Some(page) {
                pages.push(page);
                last = Some(page);
            }
        }
    }
    Ok(pages)
}

/// Every query's pages from host copies of [`ListPagesArgs`]'s arrays, at their
/// `indptr` offsets in `indices`; refuses a list whose pages do not fill its request.
#[allow(clippy::too_many_arguments)]
pub fn list_pages(
    a: &ListPagesArgs,
    groups: &[i32],
    counts: &[u32],
    positions: &[u32],
    tables: &[i32],
    row_table: &[u32],
    indptr: &[u32],
    indices: &mut [u32],
) -> Result<()> {
    let (ls, ts) = (a.list_stride as usize, a.table_stride as usize);
    for r in 0..a.rows as usize {
        let c = counts[r] as usize;
        if c > ls {
            return Err(CudaError::new(format!("a selection of {c} groups")));
        }
        let pages = row_pages(
            a,
            &groups[r * ls..r * ls + c],
            positions[r],
            &tables[row_table[r] as usize * ts..][..ts],
        )?;
        let (lo, hi) = (indptr[r] as usize, indptr[r + 1] as usize);
        if hi - lo != pages.len() {
            return Err(CudaError::new(format!(
                "query {r}: {} pages for a request of {}",
                pages.len(),
                hi - lo
            )));
        }
        indices[lo..hi].copy_from_slice(&pages);
    }
    Ok(())
}

/// Layer `layer`'s view of a KV pool in blocks of `block_size` positions (each block's
/// K plane, then its V plane, per layer) at pages of `page_size` positions, `width`
/// elements a position: the layer's offset in a block is the base, so a page index
/// counts every layer's planes ([`ListPagesArgs`]).
pub fn list_layer(
    pool: u64,
    layer: u32,
    block_size: u32,
    page_size: u32,
    width: u32,
    num_kv_heads: u32,
    sink: u64,
) -> AttnLayer {
    let plane = u64::from(block_size) * u64::from(width) * 2;
    let k_base = pool + u64::from(layer) * 2 * plane;
    AttnLayer {
        k_base,
        v_base: k_base + plane,
        k_page_stride: page_size * width,
        v_page_stride: page_size * width,
        num_kv_heads,
        page_size,
        window_left: -1,
        sink,
    }
}

/// The rows of `width` elements from `layer`'s V base to the end of the pool at `pool` of
/// `bytes` bytes ([`PagesAttnArgs::pool_rows`]): each layer's V plane lies a plane past
/// its K plane, so a page within these rows lies within the pool from either base.
pub fn pool_rows(pool: u64, bytes: usize, layer: &AttnLayer, width: u32) -> u64 {
    (pool + bytes as u64).saturating_sub(layer.v_base) / (u64::from(width) * 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_rows_hold_every_page_from_either_base() {
        // Two blocks of 8 positions over 4 elements, 4 positions a page.
        let (bs, ps, width) = (8u32, 4u32, 4u32);
        let row = u64::from(width) * 2;
        for (layers, layer) in [(1u32, 0u32), (2, 0), (2, 1)] {
            let bytes = (2 * layers * 2 * bs * width * 2) as usize;
            let (pool, end) = (0x1000u64, 0x1000 + bytes as u64);
            let l = list_layer(pool, layer, bs, ps, width, 1, 0);
            let rows = pool_rows(pool, bytes, &l, width);
            // Every row the attention takes lies within the pool from either base.
            assert!(l.k_base + rows * row <= end, "{layers}/{layer}: K");
            assert!(l.v_base + rows * row <= end, "{layers}/{layer}: V");
            // Every block's pages of the layer lie within the rows.
            let per_block = u64::from(layers * 2 * bs / ps);
            for b in 0..2 {
                for j in 0..u64::from(bs / ps) {
                    let page_end = (b * per_block + j + 1) * u64::from(ps);
                    assert!(page_end <= rows, "{layers}/{layer}: page {j} of block {b}");
                }
            }
        }
    }

    #[test]
    fn list_lengths_follow_the_selection() {
        // Group 4, budget 2: the open group alone, then closed groups up to two.
        let n = |e| list_len(e, 4, 2);
        assert_eq!(
            [n(0), n(2), n(3), n(4), n(7), n(8), n(11), n(12)],
            [1, 3, 4, 5, 8, 9, 8, 9]
        );
        assert_eq!(n(1000), 8 + 1);
    }

    #[test]
    fn pages_follow_the_groups_and_the_blocks() {
        let a = ListPagesArgs {
            rows: 2,
            list_stride: 3,
            table_stride: 2,
            group: 4,
            key_off: 0,
            page_size: 4,
            block_size: 8,
            layers: 3,
            ..ListPagesArgs::default()
        };
        // Query 0 at entry 13 lists groups 0 and 3 (the open one: entries 12, 13); query
        // 1 at entry 5 lists 0 and 1.
        let groups = [0, 3, -1, 0, 1, -1];
        let counts = [2, 2];
        let positions = [13, 5];
        // Query 0 reads table 1, query 1 table 0.
        let tables = [7, -1, 5, 2];
        let row_table = [1, 0];
        let indptr = [0, 2, 4];
        let mut indices = [0u32; 4];
        list_pages(
            &a,
            &groups,
            &counts,
            &positions,
            &tables,
            &row_table,
            &indptr,
            &mut indices,
        )
        .unwrap();
        // Block b's offset o is page (b · 3 · 2 · 8 + o) / 4.
        assert_eq!(indices, [5 * 12, 2 * 12 + 1, 7 * 12, 7 * 12 + 1]);
        let short = [0, 1, 4];
        assert!(
            list_pages(
                &a,
                &groups,
                &counts,
                &positions,
                &tables,
                &row_table,
                &short,
                &mut indices
            )
            .is_err()
        );
        // Shifted by one, a page a position.
        let b = ListPagesArgs {
            key_off: 1,
            page_size: 1,
            ..a
        };
        let pages = row_pages(&b, &[1], 5, &[5, 2]).unwrap();
        assert_eq!(pages, [5 * 48 + 5, 5 * 48 + 6]);
        assert!(
            row_pages(&b, &[2], 5, &[5, 2]).is_err(),
            "a group past the entry"
        );
    }
}
