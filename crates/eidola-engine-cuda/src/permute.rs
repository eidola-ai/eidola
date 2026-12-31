//! Expert-major placement of routed pairs (`eidola_moe_permute` in `engine_ops.cu`): the
//! layout the grouped expert GEMMs read, its launches ([`Permute`]) and its host form
//! ([`expert_placement`]).

use crate::launch::require;
use crate::module::{Kernel, KernelDir, KernelModule};
use crate::{Gpu, Result, launch};

/// Groups the image places pairs into, whatever the model routes to: the kernel's
/// per-expert shared arrays and the words of the grouped layout it writes.
pub const PERMUTE_GROUPS: usize = 256;

/// Most experts per token the placement accepts.
pub const PERMUTE_MAX_TOP_K: usize = 8;

/// Routed pairs per block of `eidola_moe_permute` (`kPermuteChunk`), up to
/// [`PERMUTE_MAX_BLOCKS`].
pub const PERMUTE_CHUNK: u32 = 512;

/// Most blocks of `eidola_moe_permute` (`kPermuteMaxBlocks`): the scratch
/// holds a count per (expert, block), each expert's read in 16-byte loads.
pub const PERMUTE_MAX_BLOCKS: u32 = 128;

/// Most pairs `eidola_moe_permute` places in one launch of one block (640
/// tokens of 8). On a B300 the one block costs 8.2 µs at 4,104 pairs and
/// 14.3 at 8,192, the two-launch form a flat 10.2–10.3 µs from 1,024 pairs
/// to 8,192: they cross near 5,500 pairs (interpolating the one block
/// linearly), so the bound sits just below, where one block still wins.
pub const PERMUTE_ONE_BLOCK_PAIRS: u32 = 5120;

/// Words of `eidola_moe_permute`'s scratch: a count per (expert, block).
pub const PERMUTE_SCRATCH_WORDS: usize = PERMUTE_GROUPS * PERMUTE_MAX_BLOCKS as usize;

/// The placement's grid: one block up to [`PERMUTE_ONE_BLOCK_PAIRS`] (one
/// launch; it writes the grouped layout even with no pairs), else one block
/// per [`PERMUTE_CHUNK`] pairs, at most [`PERMUTE_MAX_BLOCKS`] (a count
/// launch, then the placement).
/// The layout's rows must hold every run, and the scratch be 16-byte aligned.
pub fn permute_grid(tokens: u32, top_k: u32, rows_bound: u32, scratch: u64) -> Result<[u32; 3]> {
    require(
        (1..=PERMUTE_MAX_TOP_K).contains(&(top_k as usize)),
        "permute: 1..=8 experts per token",
    )?;
    let pairs = tokens
        .checked_mul(top_k)
        .ok_or_else(|| crate::CudaError::new("permute: too many pairs"))?;
    require(
        rows_bound as usize >= psum_rows(tokens as usize, top_k as usize)
            && i32::try_from(rows_bound).is_ok(),
        "permute: the layout's rows must hold every run",
    )?;
    require(
        scratch != 0 && scratch.is_multiple_of(16),
        "permute: scratch must be 16-byte aligned",
    )?;
    let blocks = if pairs <= PERMUTE_ONE_BLOCK_PAIRS {
        1
    } else {
        pairs.div_ceil(PERMUTE_CHUNK).min(PERMUTE_MAX_BLOCKS)
    };
    Ok([blocks, 1, 1])
}

/// Rows per block of the grouped GEMMs: in the psum layout every expert's
/// run starts on a multiple of it.
pub const EXPERT_BLOCK_ROWS: usize = 128;

/// Rows the psum expert layout can need for `tokens × top_k` routed pairs
/// over the 256 experts: every pair, plus up to 127 padding rows for each
/// expert some pair reaches, rounded up to a whole block.
pub fn psum_rows(tokens: usize, top_k: usize) -> usize {
    let n = tokens * top_k;
    let experts = PERMUTE_GROUPS;
    (n + n.min(experts) * (EXPERT_BLOCK_ROWS - 1)).div_ceil(EXPERT_BLOCK_ROWS) * EXPERT_BLOCK_ROWS
}

/// `eidola_moe_permute` on the host: the placement it computes for
/// `topk_ids` (the router's ids, `top_k` per token). Returns `row_of` (-1 for
/// an id outside the 256 experts, which the kernel leaves unwritten) and the
/// psum layout's grouped layout (256 words): expert `e`'s run starts at the
/// previous run's end rounded up to [`EXPERT_BLOCK_ROWS`], and its word is
/// the end of its pairs. Pairs keep their order within an expert.
pub fn expert_placement(topk_ids: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let experts = PERMUTE_GROUPS;
    let expert = |id: i32| usize::try_from(id).ok().filter(|&e| e < experts);
    let mut counts = vec![0usize; experts];
    for &id in topk_ids {
        if let Some(e) = expert(id) {
            counts[e] += 1;
        }
    }
    let mut next = vec![0usize; experts];
    let mut grouped = vec![0i32; experts];
    let mut start = 0usize;
    for e in 0..experts {
        next[e] = start;
        grouped[e] = i32::try_from(start + counts[e]).expect("an expert layout within i32 rows");
        start += counts[e].div_ceil(EXPERT_BLOCK_ROWS) * EXPERT_BLOCK_ROWS;
    }
    let row_of = topk_ids
        .iter()
        .map(|&id| match expert(id) {
            Some(e) => {
                next[e] += 1;
                i32::try_from(next[e] - 1).expect("an expert layout within i32 rows")
            }
            None => -1,
        })
        .collect();
    (row_of, grouped)
}

/// The placement's kernels.
pub struct Permute {
    count: Kernel,
    place: Kernel,
}

impl Permute {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Permute> {
        Permute::from_module(&KernelModule::load(gpu, dir, "engine_ops")?)
    }

    pub fn from_module(m: &KernelModule) -> Result<Permute> {
        m.expect_image("engine_ops")?;
        Ok(Permute {
            count: m.kernel("eidola_moe_permute_count")?,
            place: m.kernel("eidola_moe_permute")?,
        })
    }

    /// Expert-major placement of `tokens × top_k` routed pairs
    /// ([`expert_placement`] is its host form): `row_of` per pair, and the
    /// psum layout's grouped layout, 256 words, every run within
    /// `rows_bound` rows. `scratch` is [`PERMUTE_SCRATCH_WORDS`] words: above
    /// one block, `eidola_moe_permute_count` writes every block's counts
    /// there and `eidola_moe_permute` (the same grid) reads them, so no
    /// block waits for another; with one block the placement is one launch
    /// and reads no scratch.
    ///
    /// # Safety
    ///
    /// The addresses are the kernels' operands, each as long as its comment in
    /// `engine_ops.cu` requires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        gpu: &Gpu,
        grouped_layout: u64,
        row_of: u64,
        topk_ids: u64,
        scratch: u64,
        tokens: u32,
        top_k: u32,
        rows_bound: u32,
    ) -> Result<()> {
        let grid = permute_grid(tokens, top_k, rows_bound, scratch)?;
        if grid[0] > 1 {
            // SAFETY: the caller's; the arguments are the kernel's, in order.
            unsafe {
                launch!(gpu, self.count, grid, scratch, topk_ids, tokens, top_k)?;
            }
        }
        // SAFETY: as above.
        unsafe {
            launch!(
                gpu,
                self.place,
                grid,
                grouped_layout,
                row_of,
                topk_ids,
                scratch,
                tokens,
                top_k
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The placement: one block per 512 pairs, at least one and at most 128;
    /// refused: top_k outside 1..=8, a layout short of the worst placement,
    /// and a missing or misaligned scratch.
    #[test]
    fn permute_grid_follows_the_pairs() {
        let scratch = 256;
        for (tokens, blocks) in [
            (0u32, 1u32),
            (1, 1),
            (64, 1),
            (65, 1),
            (513, 1),
            (640, 1),
            (641, 11),
            (2048, 32),
            (8192, 128),
            (8193, 128),
            (32_768, 128),
        ] {
            let rows = u32::try_from(psum_rows(tokens as usize, 8)).unwrap();
            assert_eq!(
                permute_grid(tokens, 8, rows, scratch).unwrap(),
                [blocks, 1, 1],
                "{tokens} tokens"
            );
        }
        let rows = |t: u32| u32::try_from(psum_rows(t as usize, 8)).unwrap();
        assert!(
            permute_grid(200, 8, rows(200) - 1, scratch).is_err(),
            "rows"
        );
        assert!(permute_grid(1, 0, rows(1), scratch).is_err(), "top_k 0");
        assert!(permute_grid(1, 9, rows(1), scratch).is_err(), "top_k 9");
        assert!(permute_grid(1, 8, rows(1), 0).is_err(), "no scratch");
        assert!(
            permute_grid(1, 8, rows(1), 8).is_err(),
            "scratch off 16 bytes"
        );
        assert!(
            permute_grid(1, 8, u32::MAX, scratch).is_err(),
            "rows past i32"
        );
        assert!(permute_grid(u32::MAX / 8 + 1, 8, u32::MAX, scratch).is_err());
        assert_eq!(PERMUTE_SCRATCH_WORDS, 256 * 128);
    }

    /// `eidola_moe_permute`'s arithmetic on the host, for `blocks` blocks:
    /// each block's run and each warp's eighth of it as the kernel cuts
    /// them, per-(warp, expert) counts, each block's first row inside each
    /// expert's run from the counts of the blocks before it, and the pairs
    /// walked in order inside each warp.
    fn permute_emulated(ids: &[i32], blocks: usize) -> (Vec<i32>, Vec<i32>) {
        const WARPS: usize = 8;
        let n = ids.len();
        let expert = |id: i32| usize::try_from(id).ok().filter(|&e| e < 256);
        let run = n.div_ceil(blocks);
        let cut = |b: usize| {
            let lo = (b * run).min(n);
            (lo, (lo + run).min(n))
        };
        let warp_cut = |b: usize, w: usize| {
            let (blo, bhi) = cut(b);
            let seg = (bhi - blo).div_ceil(WARPS);
            let lo = (blo + w * seg).min(bhi);
            (lo, (lo + seg).min(bhi))
        };
        // counts[b][w][e]
        let mut counts = vec![vec![vec![0usize; 256]; WARPS]; blocks];
        for (b, block) in counts.iter_mut().enumerate() {
            for (w, warp) in block.iter_mut().enumerate() {
                let (lo, hi) = warp_cut(b, w);
                for &id in &ids[lo..hi] {
                    if let Some(e) = expert(id) {
                        warp[e] += 1;
                    }
                }
            }
        }
        // before[b][e]: expert e's pairs in the blocks before b.
        let mut before = vec![vec![0usize; 256]; blocks + 1];
        for b in 0..blocks {
            for e in 0..256 {
                before[b + 1][e] = before[b][e] + counts[b].iter().map(|w| w[e]).sum::<usize>();
            }
        }
        let mut grouped = vec![0i32; 256];
        let mut starts = vec![0usize; 256];
        let mut start = 0;
        for e in 0..256 {
            let total = before[blocks][e];
            starts[e] = start;
            grouped[e] = i32::try_from(start + total).unwrap();
            start += total.div_ceil(128) * 128;
        }
        let mut row_of = vec![-1i32; n];
        for b in 0..blocks {
            for w in 0..WARPS {
                let mut next: Vec<usize> = (0..256)
                    .map(|e| {
                        starts[e]
                            + before[b][e]
                            + counts[b][..w].iter().map(|x| x[e]).sum::<usize>()
                    })
                    .collect();
                let (lo, hi) = warp_cut(b, w);
                for i in lo..hi {
                    if let Some(e) = expert(ids[i]) {
                        row_of[i] = i32::try_from(next[e]).unwrap();
                        next[e] += 1;
                    }
                }
            }
        }
        (row_of, grouped)
    }

    /// The kernel's block and warp cuts with the counts of the blocks before
    /// each are the host placement, word for word, at every grid the host
    /// picks and at block counts that leave short and empty runs.
    #[test]
    fn permute_blocks_place_as_the_host_does() {
        for (tokens, spread) in [
            (1usize, 256usize),
            (64, 256),
            (65, 256),
            (129, 9),
            (513, 256),
            (2048, 12),
            (8193, 256),
        ] {
            let ids = ids(tokens as u64 * 7 + spread as u64, tokens, 8, spread);
            let mut stray = ids.clone();
            for i in (0..stray.len()).step_by(37) {
                stray[i] = if i % 2 == 0 { -1 } else { 256 };
            }
            let rows = u32::try_from(psum_rows(tokens, 8)).unwrap();
            let grid = permute_grid(u32::try_from(tokens).unwrap(), 8, rows, 16).unwrap()[0];
            for ids in [&ids, &stray] {
                let want = expert_placement(ids);
                for blocks in [grid as usize, 1, 2, 3, 128] {
                    assert_eq!(
                        permute_emulated(ids, blocks),
                        want,
                        "{tokens} tokens over {spread}, {blocks} blocks"
                    );
                }
            }
        }
    }

    /// DeepGEMM's psum scheduler (`sched::Scheduler::get_next_block` for
    /// `MGroupedContiguousWithPsumLayout`, with `get_aligned_effective_m_in_block`
    /// as `ensure_zero_padding = false` makes it) over a grouped layout:
    /// every block it computes, as (group, first row, rows computed). Group
    /// `g`'s rows run from the previous end rounded up to 128 to its own end;
    /// the scheduler subtracts those in `u32`, so an end below the previous
    /// run's rounded end would wrap: refused here.
    fn psum_blocks(ends: &[i32]) -> Vec<(usize, usize, usize)> {
        let mut blocks = Vec::new();
        let mut first = 0usize;
        for (g, &end) in ends.iter().enumerate() {
            let end = usize::try_from(end).unwrap();
            assert!(
                end >= first,
                "group {g} ends at {end}, before its start {first}"
            );
            let n = (end - first).div_ceil(128);
            for b in 0..n {
                let row = first + b * 128;
                let rows = if b + 1 == n {
                    (end - row).div_ceil(16) * 16
                } else {
                    128
                };
                blocks.push((g, row, rows));
            }
            first = end.div_ceil(128) * 128;
        }
        blocks
    }

    /// Router-like ids: `top_k` distinct experts per token, drawn from the
    /// first `spread` experts.
    fn ids(seed: u64, tokens: usize, top_k: usize, spread: usize) -> Vec<i32> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            usize::try_from(state >> 33).unwrap()
        };
        let mut out = Vec::with_capacity(tokens * top_k);
        for _ in 0..tokens {
            let mut row: Vec<i32> = Vec::with_capacity(top_k);
            while row.len() < top_k {
                let e = i32::try_from(next() % spread).unwrap();
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            row.sort_unstable();
            out.extend(row);
        }
        out
    }

    /// The psum placement is what DeepGEMM's psum scheduler expects: every
    /// routed row lies in exactly one block the scheduler computes, of its own
    /// expert; no two blocks overlap (no expert's output lands in another's
    /// rows); nothing is computed past the layout's bound; and the blocks are
    /// exactly each expert's ceil(count / 128), so the work follows the
    /// routed rows. Pairs keep their order within an expert.
    #[test]
    fn psum_placement_matches_the_psum_scheduler() {
        for (tokens, spread) in [
            (1usize, 256usize),
            (16, 256),
            (129, 256),
            (256, 256),
            (513, 256),
            (2048, 256),
            (300, 8),
            (129, 9),
            (4096, 12),
        ] {
            let top_k = 8;
            let ids = ids(tokens as u64 * 31 + spread as u64, tokens, top_k, spread);
            let (row_of, ends) = expert_placement(&ids);
            let bound = psum_rows(tokens, top_k);
            let blocks = psum_blocks(&ends);
            let mut owner = vec![None; bound];
            for &(g, first, rows) in &blocks {
                for (r, o) in owner.iter_mut().enumerate().skip(first).take(rows) {
                    assert!(o.is_none(), "{tokens}/{spread}: row {r} computed twice");
                    *o = Some(g);
                }
                assert!(
                    first + rows <= bound,
                    "{tokens}/{spread}: block past the bound"
                );
            }
            let mut counts = vec![0usize; 256];
            let mut last = vec![None; 256];
            for (i, (&id, &r)) in ids.iter().zip(&row_of).enumerate() {
                let (e, r) = (usize::try_from(id).unwrap(), usize::try_from(r).unwrap());
                assert_eq!(owner[r], Some(e), "{tokens}/{spread}: pair {i} at row {r}");
                assert!(
                    last[e].is_none_or(|l| l < r),
                    "pairs out of order in expert {e}"
                );
                last[e] = Some(r);
                counts[e] += 1;
            }
            let want: usize = counts.iter().map(|c| c.div_ceil(128)).sum();
            assert_eq!(blocks.len(), want, "{tokens}/{spread}: blocks");
        }
    }

    /// The psum bound holds the placements that pad the most: the pairs
    /// spread over as many experts as they can reach, each run padded to a
    /// whole block.
    #[test]
    fn psum_rows_hold_the_worst_placement() {
        for tokens in [1usize, 2, 16, 17, 32, 33, 129, 513, 8192] {
            let top_k = 8;
            let n = tokens * top_k;
            let experts = n.min(256);
            let mut ids = Vec::with_capacity(n);
            for i in 0..n {
                ids.push(i32::try_from(i % experts).unwrap());
            }
            let (_, ends) = expert_placement(&ids);
            let last = usize::try_from(*ends.last().unwrap()).unwrap();
            let used = last.div_ceil(128) * 128;
            assert!(used <= psum_rows(tokens, top_k), "{tokens}: {used} rows");
            assert!(psum_rows(tokens, top_k).is_multiple_of(128));
        }
        assert_eq!(
            psum_rows(129, 8),
            33_664,
            "1,032 pairs + 256 × 127, in whole blocks"
        );
    }

    /// An id outside the experts is placed nowhere and counted for none.
    #[test]
    fn stray_ids_are_placed_nowhere() {
        let ids = [3, 7, 3, -1, 256, 7, 3, 0];
        let (row_of, ends) = expert_placement(&ids);
        assert_eq!(row_of, [128, 256, 129, -1, -1, 257, 130, 0]);
        assert_eq!(
            (ends[0], ends[2], ends[3], ends[7], ends[255]),
            (1, 128, 131, 258, 384)
        );
    }
}
