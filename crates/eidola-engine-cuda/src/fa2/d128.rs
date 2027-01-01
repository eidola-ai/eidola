//! Attention at head dimension 128 (Muse Glimmer 1.5): FlashInfer FA2
//! (`flashinfer_fa2_sink_paged_d128`) and its launches ([`Fa2D128`]), batch-invariant by
//! [`super::plan`]'s structure. A sliding layer runs an anchored plan
//! ([`Reduction::Anchored`]) straight into its output, or its window split
//! ([`Reduction::WindowSplit`]); a global one a split plan, its keys cut at absolute
//! multiples of [`SPLIT_KEYS`]. A split's partials are BF16 and merged in order, so a
//! window split and an anchored one round differently. The model has no sinks: every
//! head's sink is `-inf`.
//!
//! The drafter's blocks run an entry of their own ([`Fa2D128::run_block`]): the rows of a
//! block see one another both ways, so each row is a request of one query whose keys run
//! to the block's last row, and the kernel ends each row's window at the row itself.
//!
//! [`Reduction::Anchored`]: super::plan::Reduction::Anchored
//! [`Reduction::WindowSplit`]: super::plan::Reduction::WindowSplit

use std::ffi::c_void;

use super::d256::Fa2Args;
use super::plan::{AttnParams, PagedKv, PagedParams, UintFastdiv, check_view_contract};
use crate::module::{Kernel, KernelModule, bound_params};
use crate::{CudaError, Gpu, Result, narrow};

/// The image.
pub const IMAGE: &str = "flashinfer_fa2_sink_paged_d128";
/// Head dimension of queries, keys and values.
pub const HEAD_DIM: u32 = 128;
/// The largest query tile the image has: eight rows of Muse's groups of 16 query heads.
pub const MAX_TILE: u32 = 128;
/// Keys a global layer's split cuts at.
pub const SPLIT_KEYS: u32 = 1024;
/// Bytes of one partial row per query head: the BF16 output and its f32 log-sum-exp.
pub const PARTIAL_BYTES_PER_HEAD: usize = HEAD_DIM as usize * 2 + 4;
/// The query tiles, in the order the instances are kept.
pub const TILES: [u32; 3] = [16, 64, 128];
/// The rows of a draft block, each a request of [`Fa2D128::run_block`].
pub const BLOCK_ROWS: u32 = 16;
/// The draft block's entry, of 16-row query tiles.
const BLOCK: &str = "eidola_fa2_d128_paged_block_bf16_q16";
/// The merge's launch-contract record.
const MERGE_META: &str = "eidola_fa2_d128_merge_states_bf16_meta";
/// Blocks of the persistent merge, at most.
const MERGE_BLOCKS: u32 = 148 * 4;

/// The d128 instances and their merge.
pub struct Fa2D128 {
    split: Vec<Kernel>,
    anchored: Vec<Kernel>,
    window: Vec<Kernel>,
    block: Kernel,
    merge: Kernel,
}

/// What [`Fa2D128::run_block`] takes: an anchored plan of 16-row tiles over a window,
/// its requests whole blocks of one query each.
pub fn check_block(a: &Fa2Args) -> Result<()> {
    let shape = &a.view.shape;
    check_view_contract(shape, &a.layer, a.num_qo_heads, &a.partials)?;
    if shape.split
        || shape.tile != TILES[0]
        || a.layer.window_left < 0
        || !shape.num_requests.is_multiple_of(BLOCK_ROWS)
        || shape.grid != shape.num_requests
    {
        return Err(CudaError::new(format!(
            "a draft block's attention over {shape:?}, window {}",
            a.layer.window_left
        )));
    }
    Ok(())
}

impl Fa2D128 {
    pub fn from_module(module: &KernelModule) -> Result<Fa2D128> {
        let tiles = |kind: &str| -> Result<Vec<Kernel>> {
            TILES
                .iter()
                .map(|t| {
                    let symbol = format!("eidola_fa2_d128_paged_{kind}bf16_q{t}");
                    bound_params::<AttnParams>(module, IMAGE, &symbol)
                })
                .collect()
        };
        let merge = module
            .cubin()
            .entry_for_meta(MERGE_META)
            .ok_or_else(|| CudaError::new("no d128 attention merge entry"))?;
        let merge = module.bound_kernel(IMAGE, &merge.symbol)?;
        if merge.meta().params_bytes != 0 {
            return Err(CudaError::new("the attention merge takes an argument list"));
        }
        Ok(Fa2D128 {
            split: tiles("")?,
            anchored: tiles("anchored_")?,
            window: tiles("window_")?,
            block: bound_params::<AttnParams>(module, IMAGE, BLOCK)?,
            merge,
        })
    }

    /// A draft block's anchored pass into `o`: whole blocks of query rows, each row a
    /// request of its own.
    ///
    /// # Safety
    ///
    /// As for [`Fa2D128::run`]; and every request is one query, of row `r` of its block,
    /// whose keys end at the block's last row.
    pub unsafe fn run_block(&self, gpu: &Gpu, a: &Fa2Args) -> Result<()> {
        check_block(a)?;
        // SAFETY: the caller's.
        unsafe { self.launch(gpu, a, &self.block) }
    }

    /// One pass: an anchored plan's attention into `o`, or a split one's into the
    /// partials and their merge into `o`.
    ///
    /// # Safety
    ///
    /// The view's arrays hold a pass `HostPlan` made for its shape when the launches
    /// run; `q`, `o`, the partials, the layer's pool and its sinks cover what its requests
    /// address.
    pub unsafe fn run(&self, gpu: &Gpu, a: &Fa2Args) -> Result<()> {
        let shape = &a.view.shape;
        if shape.grid == 0 {
            return Ok(());
        }
        check_view_contract(shape, &a.layer, a.num_qo_heads, &a.partials)?;
        let family = match (shape.split, shape.windowed) {
            (true, true) => &self.window,
            (true, false) => &self.split,
            _ => &self.anchored,
        };
        let kernel = (TILES.iter().zip(family))
            .find_map(|(t, k)| (*t == shape.tile).then_some(k))
            .ok_or_else(|| CudaError::new(format!("d128 attention: no {}-row tile", shape.tile)))?;
        // SAFETY: the caller's.
        unsafe { self.launch(gpu, a, kernel) }
    }

    /// # Safety
    ///
    /// As for [`Fa2D128::run`], `kernel` an entry of the view's reduction and tile.
    unsafe fn launch(&self, gpu: &Gpu, a: &Fa2Args, kernel: &Kernel) -> Result<()> {
        let (shape, layer, v) = (&a.view.shape, &a.layer, &a.view);
        if shape.grid == 0 {
            return Ok(());
        }
        let (out, lse) = if shape.split {
            (a.partials.v, a.partials.s)
        } else {
            (a.o, 0)
        };
        let (h, heads) = (layer.num_kv_heads, a.num_qo_heads);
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
                o: out,
                lse,
                group_size: UintFastdiv::new(heads / h),
                sink: layer.sink,
                sm_scale: f64::from(a.scale),
                num_qo_heads: heads,
                q_stride_n: narrow(u64::from(heads) * u64::from(HEAD_DIM), "q stride")?,
                q_stride_h: narrow(HEAD_DIM, "q head stride")?,
                window_left: layer.window_left,
                request_indices: v.request_indices,
                qo_tile_indices: v.qo_tile_indices,
                kv_tile_indices: v.kv_tile_indices,
                o_indptr: v.o_indptr,
                kv_chunk_size_ptr: v.kv_chunk_size,
                padded_batch_size: shape.grid,
                partition_kv: shape.split,
                ..PagedParams::default()
            },
            work_items: v.work_items,
        };
        let mut args = [(&mut params as *mut AttnParams).cast::<c_void>()];
        // SAFETY: the kernel's one by-value argument (size checked at load); the
        // addresses are the caller's.
        unsafe { kernel.launch(gpu.stream(), [shape.grid, 1, h], &mut args)? };
        let pairs = u64::from(shape.merge_rows) * u64::from(heads);
        if !shape.split || pairs == 0 {
            return Ok(());
        }
        let row_bytes = u64::from(heads) * u64::from(HEAD_DIM) * 2;
        let blocks: u32 = narrow(pairs.min(u64::from(MERGE_BLOCKS)), "merge blocks")?;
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
                heads
            )
        }
    }
}
