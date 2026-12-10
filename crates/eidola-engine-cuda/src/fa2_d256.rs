//! The Qwen-family fast profile's attention: FlashInfer FA2 at head dimension 256
//! (`flashinfer_fa2_sink_paged_d256`), its launches ([`Fa2D256`]) and its plans,
//! batch-invariant by MiMo's structure ([`crate::mimo::attention`]): one KV warp over
//! 64-key tiles, requests cut at multiples of 64 query positions, every row's keys split
//! at absolute multiples of [`SPLIT_KEYS`] (512) positions and the partials merged in
//! chunk order, work lists walked by fixed grids. The models have no sinks: every head's
//! sink is `-inf`. The image has query tiles 16 and 64 only, so a plan's tile is at most
//! [`MAX_TILE`].
//!
//! **Two KV groups, one reduction.** The target's layers list their pages from position
//! 0 at the pool's block size. The drafter's layer holds no KV at position 0 (its first
//! row is at position 1, and its attention starts there), so its requests are made over
//! positions counted from 1: relative key `j` is position `j + 1`, a page is one position
//! (page size 1, both planes addressed a row at a time: [`drafter_page`]), and the split's
//! chunk boundaries and the 64-key cut fall at absolute positions `1 + 64·m`, a fixed
//! function of the position as the reduction requires.

use std::ffi::c_void;

use crate::mimo::attention::{
    AttnLayer, AttnParams, AttnRequest, HostPlan, PagedKv, PagedParams, Partials, PassCaps,
    PlanView, Reduction, UintFastdiv,
};
use crate::module::{Kernel, KernelModule};
use crate::{CudaError, Gpu, Result, narrow};

/// The image.
pub const IMAGE: &str = "flashinfer_fa2_sink_paged_d256";
/// Head dimension of queries, keys and values.
pub const HEAD_DIM: u32 = 256;
/// The largest query tile the image has.
pub const MAX_TILE: u32 = 64;
/// Bytes of one partial row per query head: the BF16 output and its f32 log-sum-exp.
pub const PARTIAL_BYTES_PER_HEAD: usize = HEAD_DIM as usize * 2 + 4;
/// The merge's launch-contract record.
const MERGE_META: &str = "eidola_fa2_merge_direct_bf16_d256_meta";
/// Blocks of the persistent merge, at most.
const MERGE_BLOCKS: u32 = 148 * 4;

/// The page a drafter position lives in, at page size 1: block `b`'s image is the K
/// plane of `block_size` rows then the V plane, so position row `o` of block `b` is
/// page `b · 2 · block_size + o` of either plane (the V plane's base is one plane past
/// the K plane's, [`AttnLayer::v_base`]).
pub fn drafter_page(block: u32, offset: u32, block_size: u32) -> u64 {
    u64::from(block) * 2 * u64::from(block_size) + u64::from(offset)
}

/// One FA2 pass as the device runs it: a plan's view, the layer's KV, and the buffers.
#[derive(Clone, Copy, Debug)]
pub struct Fa2Args {
    pub view: PlanView,
    pub layer: AttnLayer,
    pub num_qo_heads: u32,
    /// `[rows, num_qo_heads, 256]` BF16.
    pub q: u64,
    /// `[rows, num_qo_heads, 256]` BF16.
    pub o: u64,
    pub partials: Partials,
    pub scale: f32,
}

/// Pass `index` of `plan`, padded to `caps` ([`HostPlan::padded_pass`]), as one table of
/// words in the order a launch's view reads them, and that view over the table at
/// `base` (a device address): what the step table holds for one FA2 launch, for a bench
/// or test that runs one pass alone.
pub fn pass_words(
    plan: &HostPlan,
    index: usize,
    caps: &PassCaps,
    base: u64,
) -> Result<(Vec<u32>, PlanView)> {
    let p = plan.padded_pass(index, caps)?;
    let mut w = Vec::new();
    let mut put = |v: &[u32]| {
        let at = base + 4 * w.len() as u64;
        w.extend_from_slice(v);
        at
    };
    let q_indptr = put(&p.q_indptr);
    let indices = put(&p.indices);
    let indptr = put(&p.indptr);
    let last_page_len = put(&p.last_page_len);
    let request_indices = put(&p.request_indices);
    let qo_tile_indices = put(&p.qo_tile_indices);
    let kv_tile_indices = put(&p.kv_tile_indices);
    let o_indptr = put(&p.o_indptr);
    let merge_indptr = put(&p.merge_indptr);
    let work_items = put(&[p.work_items, plan.split_keys()]);
    let view = PlanView {
        shape: caps.shape,
        out_row: p.out_row,
        q_indptr,
        indices,
        indptr,
        last_page_len,
        request_indices,
        qo_tile_indices,
        kv_tile_indices,
        o_indptr,
        merge_indptr,
        work_items,
        kv_chunk_size: work_items + 4,
    };
    Ok((w, view))
}

/// The FA2 split: every query's keys are reduced in chunks of this many absolute
/// positions (from each group's first key), each chunk a work item of its own and the
/// chunks merged in order, so a row at key `p` merges chunks `0 ..= p / SPLIT_KEYS`
/// whether it is decoded or prefilled. At a decode step a row's attention is then as many
/// CTAs as it has chunks, each walking at most `SPLIT_KEYS` keys (MiMo's plan splits at
/// 1,024). A multiple of the 64-key tile.
pub const SPLIT_KEYS: u32 = 512;

/// Keys a forward row's partial rows are counted at for FA2's scratch: the scratch holds
/// one partial row per this many positions of every forward row, or a decode rung's rows
/// at [`SPLIT_KEYS`], whichever is more ([`partial_rows`]). A prefill pass whose rows need
/// more (long positions at the shorter chunk) is cut into passes that fit.
pub const PARTIAL_KEYS: u32 = 1024;

/// One FA2 launch of an attention: its reservation, and the first query row its merge
/// writes (0 for a pass that is its attention's only one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa2Pass {
    pub caps: PassCaps,
    pub out_row: u32,
}

/// An FA2 launch's geometry: query heads per KV head, the page size, and the partial
/// rows the scratch holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fa2Geometry {
    pub group_size: u32,
    pub page_size: u32,
    pub partial_rows: u32,
}

/// The split of Qwen4's attention over the indexer's selections: one query a request,
/// the GQA group packed into the 16-row tile, over a list of at most the budget's groups
/// and the open one. Each request's attention is as many CTAs a KV head as its list has
/// chunks, each one warp; at [`SPLIT_KEYS`] a query at the budget's 2,052 keys is five,
/// at this split nine. The split is one for every batch (a query's bits must not depend
/// on what shares its launch): the least worst over 1 to 256 rows, within a few
/// microseconds of 128 keys at one row and of 512 at 256 rows. The chunks fall at fixed
/// list indices, so a query's bits stay a function of its list alone; its partial rows
/// are one per this many keys of its list. Qwen3.8's attention keeps [`SPLIT_KEYS`].
pub const LIST_SPLIT_KEYS: u32 = 256;

/// Persistent CTAs per KV head for captured single-query list attention. Each CTA owns
/// independent partials; the absolute KV partitions and merge order are unchanged.
pub const LIST_CTAS: u32 = 148 * 64;

/// Consecutive list requests that may share a chunk ([`Fa2D256::run_shared`]): the
/// 64-row tile holds this many queries of a group of eight query heads.
pub const SHARED_ROWS: u32 = 8;
/// The list chunks a group may share, the first of each list: nine of
/// [`LIST_SPLIT_KEYS`] cover the budget's 2,052 keys. The kernel's `kSharedChunks`.
pub const SHARED_CHUNKS: u32 = 9;

/// Expand a captured list pass's grid at a 16-row query tile.
/// The reservation's work arrays and partial rows retain their original layout.
pub fn list_schedule(mut caps: PassCaps) -> PassCaps {
    if caps.shape.tile == 16 {
        caps.shape.grid = caps.work_items.clamp(1, LIST_CTAS);
    }
    caps
}

/// The FA2 plan of `requests` at [`SPLIT_KEYS`], in passes whose partial rows fit the
/// scratch.
pub fn fa2_plan(requests: &[AttnRequest], g: &Fa2Geometry) -> Result<HostPlan> {
    fa2_plan_split(requests, g, SPLIT_KEYS)
}

/// [`fa2_plan`] splitting each request's keys at multiples of `split_keys` (a positive
/// multiple of the 64-key tile): [`LIST_SPLIT_KEYS`] for Qwen4's lists.
pub fn fa2_plan_split(
    requests: &[AttnRequest],
    g: &Fa2Geometry,
    split_keys: u32,
) -> Result<HostPlan> {
    HostPlan::with_split_keys(
        requests,
        g.group_size,
        g.page_size,
        Reduction::Split,
        g.partial_rows,
        MAX_TILE,
        split_keys,
    )
}

/// An eager attention's reservations: exactly its plan's own passes.
pub fn own_passes(plan: &HostPlan) -> Result<Vec<Fa2Pass>> {
    plan.passes()
        .iter()
        .map(|p| {
            let shape = p.shape(plan)?;
            Ok(Fa2Pass {
                caps: PassCaps {
                    shape,
                    work_items: shape.grid,
                    pages: narrow(p.indices.len(), "pages")?,
                },
                out_row: p.q_rows.start,
            })
        })
        .collect()
}

/// A request over `rows` consecutive queries ending at key index `last` (relative
/// positions), its pages `page(j)` for every page index of keys `0 ..= last`.
pub fn request(
    q_start: u32,
    rows: u32,
    last: u32,
    page_size: u32,
    page: &mut dyn FnMut(u32) -> u32,
) -> AttnRequest {
    let kv_len = last + 1;
    AttnRequest {
        q_start,
        qo_len: rows,
        pages: (0..kv_len.div_ceil(page_size)).map(page).collect(),
        kv_start: 0,
        kv_len,
    }
}

/// The page every key of a padding request reads: the pad block (target) or its first
/// row (drafter), which no table maps.
pub fn pad_page(pad_block: u32, page_size: u32, block_size: u32) -> u32 {
    if page_size == 1 {
        u32::try_from(drafter_page(pad_block, 0, block_size)).expect("a page id within the pool")
    } else {
        pad_block
    }
}

/// The partial rows FA2's scratch holds for forwards of `rows` query rows and decode
/// rungs of `decode_rows`, every row reaching `positions`: a forward row's at one per
/// [`PARTIAL_KEYS`] positions or a rung row's at one per [`SPLIT_KEYS`], the more of the
/// two. A rung's attention is one pass; an eager forward's takes as many as its rows need.
pub fn partial_rows(rows: u32, decode_rows: u32, positions: u32) -> u32 {
    rows.saturating_mul(positions.div_ceil(PARTIAL_KEYS).max(1))
        .max(decode_rows.saturating_mul(positions.div_ceil(SPLIT_KEYS).max(1)))
}

/// How a 16-row pass stages each 64-key tile's keys and values in shared memory. Both
/// stagings run the same arithmetic over the same tiles in the same order, so a pass's
/// bits do not depend on which one runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvStaging {
    /// V loaded into K's buffer once Q·K^T has read it: five one-warp CTAs an SM.
    TimeShared,
    /// K and V in buffers of their own, each tile's V load overlapping Q·K^T: three
    /// one-warp CTAs an SM.
    Separate,
}

/// The most CTAs (grid × KV heads) a 16-row pass launches for which
/// [`KvStaging::Separate`] runs it: two an SM. A pass this small reads its keys and
/// values from device memory with every CTA resident in either staging, and a tile's V
/// load overlapping Q·K^T is worth more than the residency time-sharing buys; past it,
/// [`KvStaging::TimeShared`]'s residency wins (list passes of 1 to 2,048 rows read
/// from device memory: separate staging 10 to 18 % faster up to 288 CTAs, 6 to 80 %
/// slower from 432).
pub const SEPARATE_KV_CTAS: u32 = 148 * 2;

/// The staging [`Fa2D256::run`] gives a 16-row pass of `ctas` CTAs.
pub fn kv_staging(ctas: u32) -> KvStaging {
    if ctas <= SEPARATE_KV_CTAS {
        KvStaging::Separate
    } else {
        KvStaging::TimeShared
    }
}

/// The d256 instances and their merge.
pub struct Fa2D256 {
    _module: KernelModule,
    /// Split instances at query tiles 16 and 64.
    split: [Kernel; 2],
    /// The 16-row split instance with K and V in buffers of their own.
    split_separate: Kernel,
    /// The list passes' shared chunks ([`Fa2D256::run_shared`]) and the 16-row tile
    /// over the work items they leave, in each staging.
    list_shared: Kernel,
    list_residual: Kernel,
    list_residual_separate: Kernel,
    merge: Kernel,
}

impl Fa2D256 {
    pub fn from_module(module: KernelModule) -> Result<Fa2D256> {
        module.expect_image(IMAGE)?;
        let get = |s: &str| -> Result<Kernel> {
            let k = module.kernel(s)?;
            if k.meta().params_bytes as usize != std::mem::size_of::<AttnParams>() {
                return Err(CudaError::new(format!(
                    "{s}: its parameters are {} bytes in the image, {} here",
                    k.meta().params_bytes,
                    std::mem::size_of::<AttnParams>()
                )));
            }
            Ok(k)
        };
        let merge_symbol = module
            .cubin()
            .entry_for_meta(MERGE_META)
            .ok_or_else(|| CudaError::new("no d256 attention merge entry"))?
            .symbol
            .clone();
        let merge = module.kernel(&merge_symbol)?;
        if merge.meta().params_bytes != 0 {
            return Err(CudaError::new("the attention merge takes an argument list"));
        }
        Ok(Fa2D256 {
            split: [
                get("eidola_fa2_sink_paged_d256_bf16_q16")?,
                get("eidola_fa2_sink_paged_d256_bf16_q64")?,
            ],
            split_separate: get("eidola_fa2_sink_paged_d256_bf16_q16_separate_kv")?,
            list_shared: get("eidola_fa2_sink_paged_d256_bf16_list_shared")?,
            list_residual: get("eidola_fa2_sink_paged_d256_bf16_list_residual")?,
            list_residual_separate: get(
                "eidola_fa2_sink_paged_d256_bf16_list_residual_separate_kv",
            )?,
            merge,
            _module: module,
        })
    }

    /// One pass: the split attention into the partials, then their merge into `o`.
    ///
    /// # Safety
    ///
    /// The view's arrays hold a pass `HostPlan` made for its shape when the launches
    /// run; `q`, `o`, the layer's pool and its sinks cover what its requests address.
    pub unsafe fn run(&self, gpu: &Gpu, a: &Fa2Args) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.run_impl(gpu, a, false, None) }
    }

    /// [`Self::run`] for a list pass (one single-query request a row, 16-row tile,
    /// [`LIST_SPLIT_KEYS`] chunks) whose aligned groups of [`SHARED_ROWS`] consecutive
    /// requests may hold identical chunks. The device takes a group's chunk once, as
    /// one request of [`SHARED_ROWS`] queries through the 64-row tile, when the chunk
    /// lies below every query's causal edge, the rows are consecutive queries whose
    /// partial rows are laid out alike, and their page lists over the chunk are the
    /// same words; the 16-row tile runs every other work item. Each row's keys, 64-key
    /// tiles, chunk boundaries and partial rows are the ones [`Self::run`] uses, so the
    /// output is the same bits. Any other pass runs as [`Self::run`].
    ///
    /// # Safety
    ///
    /// The same as [`Self::run`].
    pub unsafe fn run_shared(&self, gpu: &Gpu, a: &Fa2Args) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.run_impl(gpu, a, true, None) }
    }

    /// [`Self::run`] (or [`Self::run_shared`] when `share`) with a 16-row pass in
    /// `staging` whatever its size, for comparing the two stagings.
    ///
    /// # Safety
    ///
    /// The same as [`Self::run`].
    pub unsafe fn run_staged(
        &self,
        gpu: &Gpu,
        a: &Fa2Args,
        share: bool,
        staging: KvStaging,
    ) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.run_impl(gpu, a, share, Some(staging)) }
    }

    unsafe fn run_impl(
        &self,
        gpu: &Gpu,
        a: &Fa2Args,
        share: bool,
        staging: Option<KvStaging>,
    ) -> Result<()> {
        let shape = &a.view.shape;
        if shape.grid == 0 {
            return Ok(());
        }
        let layer = &a.layer;
        if !shape.split || layer.window_left >= 0 {
            return Err(CudaError::new(
                "d256 attention: split plans over global layers",
            ));
        }
        if layer.num_kv_heads == 0
            || !a.num_qo_heads.is_multiple_of(layer.num_kv_heads)
            || a.num_qo_heads / layer.num_kv_heads != shape.group_size
            || layer.page_size != shape.page_size
            || layer.k_page_stride == 0
            || layer.v_page_stride == 0
        {
            return Err(CudaError::new(format!(
                "d256 attention: a plan for groups of {} and pages of {} on {layer:?}",
                shape.group_size, shape.page_size
            )));
        }
        if shape.partial_rows > a.partials.rows || a.partials.heads != a.num_qo_heads {
            return Err(CudaError::new(format!(
                "d256 attention: {} partial rows past the scratch's {}",
                shape.partial_rows, a.partials.rows
            )));
        }
        let shared = share && shape.tile == 16 && shape.num_requests == shape.merge_rows;
        let h = layer.num_kv_heads;
        let separate = staging.unwrap_or_else(|| kv_staging(shape.grid.saturating_mul(h)))
            == KvStaging::Separate;
        let kernel = match shape.tile {
            16 if shared && separate => &self.list_residual_separate,
            16 if shared => &self.list_residual,
            16 if separate => &self.split_separate,
            16 => &self.split[0],
            64 => &self.split[1],
            t => return Err(CudaError::new(format!("d256 attention: no {t}-row tile"))),
        };
        let v = &a.view;
        let mut params = AttnParams {
            paged: PagedParams {
                q: a.q,
                paged_kv: PagedKv {
                    page_size: UintFastdiv::new(layer.page_size),
                    num_heads: h,
                    head_dim: HEAD_DIM,
                    batch_size: shape.num_requests,
                    stride_page: layer.k_page_stride,
                    stride_n: h * HEAD_DIM,
                    stride_h: HEAD_DIM,
                    v_stride_page: layer.v_page_stride,
                    v_stride_n: h * HEAD_DIM,
                    v_stride_h: HEAD_DIM,
                    k_data: layer.k_base,
                    v_data: layer.v_base,
                    indices: v.indices,
                    indptr: v.indptr,
                    last_page_len: v.last_page_len,
                    rope_pos_offset: 0,
                },
                q_indptr: v.q_indptr,
                o: a.partials.v,
                lse: a.partials.s,
                group_size: UintFastdiv::new(a.num_qo_heads / h),
                sink: layer.sink,
                sm_scale: f64::from(a.scale),
                num_qo_heads: a.num_qo_heads,
                q_stride_n: narrow(u64::from(a.num_qo_heads) * u64::from(HEAD_DIM), "q stride")?,
                q_stride_h: narrow(HEAD_DIM, "q head stride")?,
                window_left: -1,
                request_indices: v.request_indices,
                qo_tile_indices: v.qo_tile_indices,
                kv_tile_indices: v.kv_tile_indices,
                o_indptr: v.o_indptr,
                kv_chunk_size_ptr: v.kv_chunk_size,
                padded_batch_size: shape.grid,
                partition_kv: true,
                ..PagedParams::default()
            },
            work_items: v.work_items,
        };
        let mut args = [(&mut params as *mut AttnParams).cast::<c_void>()];
        if shared {
            // SAFETY: as below; a group's shared chunk writes the partial rows its
            // requests' own work items would, and the residual launch skips those.
            unsafe {
                self.list_shared.launch(
                    gpu.stream(),
                    [shape.num_requests.div_ceil(SHARED_ROWS), SHARED_CHUNKS, h],
                    &mut args,
                )?;
            }
        }
        // SAFETY: the kernel's by-value `EidolaAttnParamsD256` (size checked at load);
        // the addresses are the caller's.
        unsafe { kernel.launch(gpu.stream(), [shape.grid, 1, h], &mut args)? };
        let row_bytes = u64::from(a.num_qo_heads) * u64::from(HEAD_DIM) * 2;
        let pairs = u64::from(shape.merge_rows) * u64::from(a.num_qo_heads);
        let blocks: u32 = narrow(pairs.min(u64::from(MERGE_BLOCKS)), "merge blocks")?;
        if blocks == 0 {
            return Ok(());
        }
        // SAFETY: the merge reads the partial rows the launch above wrote (within the
        // scratch, checked) and writes the pass's rows of `o`.
        unsafe {
            crate::launch!(
                gpu,
                self.merge,
                [blocks, 1, 1],
                a.partials.v,
                a.partials.s,
                v.merge_indptr,
                a.o + u64::from(v.out_row) * row_bytes,
                0u64,
                shape.merge_rows,
                0u64,
                a.num_qo_heads
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::attention::{AttnRequest, HostPlan, PassCaps, Reduction, tile_for_max};

    #[test]
    fn plans_never_ask_for_the_missing_128_row_tile() {
        assert_eq!(tile_for_max(6, MAX_TILE), 16);
        assert_eq!(tile_for_max(24, MAX_TILE), 64);
        assert_eq!(tile_for_max(6 * 64, MAX_TILE), 64);
        let r = AttnRequest {
            q_start: 0,
            qo_len: 40,
            pages: (1..=3).collect(),
            kv_start: 0,
            kv_len: 40,
        };
        let plan = HostPlan::with_max_tile(&[r], 6, 16, Reduction::Split, 1 << 16, MAX_TILE)
            .expect("plan");
        assert_eq!(plan.tile(), 64);
        let caps = PassCaps::with_max_tile(Reduction::Split, 8, 4, 6, 16, 64, 4096, MAX_TILE)
            .expect("caps");
        assert_eq!(caps.shape.tile, 64);
    }

    #[test]
    fn qwen4_lists_split_at_their_own_chunk() {
        let list = |keys: u32| AttnRequest {
            q_start: 0,
            qo_len: 1,
            pages: (0..keys.div_ceil(4)).collect(),
            kv_start: 0,
            kv_len: keys,
        };
        let g = Fa2Geometry {
            group_size: 8,
            page_size: 4,
            partial_rows: 64,
        };
        let items = |r: &[AttnRequest], split| fa2_plan_split(r, &g, split).unwrap().work_items();
        // A work item a chunk of a query's list: one per 256 keys, the budget's 2,052
        // keys nine; Qwen3.8's split leaves a query at 1,024 keys two.
        for (keys, chunks) in [(256, 1), (257, 2), (1024, 4), (2052, 9)] {
            assert_eq!(items(&[list(keys)], LIST_SPLIT_KEYS), chunks, "{keys} keys");
        }
        assert_eq!(items(&[list(1024)], SPLIT_KEYS), 2);
        assert_eq!(fa2_plan(&[list(1024)], &g).unwrap().work_items(), 2);
        // Each query's chunks are its own, whatever else the step holds.
        let mut both = [list(1024), list(2052)];
        both[1].q_start = 1;
        assert_eq!(items(&both, LIST_SPLIT_KEYS), 4 + 9);
        assert!(fa2_plan_split(&[list(1024)], &g, 96).is_err());
    }

    #[test]
    fn drafter_pages_address_both_planes_a_row_at_a_time() {
        // Block 3 of 4-position blocks: K rows at 24..28, V rows at 28..32 (in rows of
        // one position); the V plane's base is 4 rows past the K plane's.
        assert_eq!(drafter_page(3, 0, 4), 24);
        assert_eq!(drafter_page(3, 3, 4), 27);
        assert_eq!(drafter_page(0, 1, 4), 1);
    }

    #[test]
    fn drafter_requests_count_keys_from_position_one() {
        // A drafter row at s = 9 sees positions 1 ..= 9: nine relative keys, one page each.
        let mut pages = Vec::new();
        let r = request(0, 1, 8, 1, &mut |j| {
            pages.push(j + 1);
            j + 1
        });
        assert_eq!(r.kv_len, 9);
        assert_eq!(r.pages.len(), 9);
        assert_eq!(pages.first(), Some(&1));
        assert_eq!(pages.last(), Some(&9));
        assert_eq!(pad_page(5, 1, 4), 40);
        assert_eq!(pad_page(5, 4, 4), 5);
    }
}
