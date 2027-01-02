//! MiMo's attention: FlashInfer's FA2 prefill template with the attention-sink
//! variant (`flashinfer_fa2_sink_paged`), BF16 Q/KV/O, head dims 192/128,
//! causal, with an optional sliding window and per-head sink logits. One
//! kernel family serves prefill, decode and verification. Its work lists, and
//! why they make it batch-invariant, are [`crate::fa2::plan`]'s.

use std::ffi::c_void;

use cudarc::driver::CudaSlice;

use crate::fa2::plan::{
    AttnLayer, AttnParams, AttnRequest, HostPlan, PagedKv, PagedParams, Partials, PassCaps,
    PassShape, PlanShape, PlanView, Reduction, UintFastdiv, check_view_contract,
    validate_split_keys,
};
use crate::launch::dptr;
use crate::module::{Kernel, KernelModule};
use crate::{CudaError, Gpu, Result, narrow};

pub const HEAD_DIM_QK: u32 = 192;
pub const HEAD_DIM_VO: u32 = 128;

/// Largest query tile of the image's instances.
const MAX_TILE: u32 = 128;

/// Global layers' keys are split at absolute multiples of this many
/// positions, each chunk a work item, and merged in chunk order. Fixed: a
/// row's reduction may not depend on the step.
pub const SPLIT_KEYS: u32 = 1024;

/// Blocks of the persistent merge kernel, at most (it strides over rows ×
/// heads): four per SM of a 148-SM part.
const MERGE_BLOCKS: u32 = 148 * 4;

/// Bytes of one merged partial row: the BF16 output of every query head and
/// its f32 log-sum-exp, per query head (`num_qo_heads` of them).
pub const PARTIAL_BYTES_PER_HEAD: usize = HEAD_DIM_VO as usize * 2 + 4;

/// A plan for this image ([`HostPlan::new`]), its global keys split at [`SPLIT_KEYS`].
pub fn host_plan(
    requests: &[AttnRequest],
    group_size: u32,
    page_size: u32,
    reduction: Reduction,
    partial_rows: u32,
) -> Result<HostPlan> {
    HostPlan::new(
        requests,
        group_size,
        page_size,
        reduction,
        partial_rows,
        MAX_TILE,
        SPLIT_KEYS,
    )
}

/// A rung's reservation for this image's plans ([`PassCaps::new`]).
pub fn pass_caps(
    reduction: Reduction,
    rows: u32,
    queries: u32,
    group_size: u32,
    page_size: u32,
    max_pages: u32,
    max_model_len: u32,
) -> Result<PassCaps> {
    PassCaps::new(
        reduction,
        rows,
        queries,
        group_size,
        page_size,
        max_pages,
        max_model_len,
        MAX_TILE,
        SPLIT_KEYS,
    )
}

/// One pass of an uploaded plan: its shape, the first query row its merge
/// writes, and its arrays' word offsets in the plan's buffer (`q_indptr`,
/// `indices`, `indptr`, `last_page_len`, request, query-tile and KV-tile
/// indices, `o_indptr`, the merge's `indptr`, then the work-item count and
/// the KV chunk size).
struct PassAt {
    shape: PassShape,
    out_row: u32,
    at: [usize; 10],
}

/// The per-step work lists for one KV group (shared by all its layers):
/// every pass's arrays in one device buffer, uploaded in one copy.
pub struct AttnPlan {
    shape: PlanShape,
    words: CudaSlice<u32>,
    passes: Vec<PassAt>,
}

impl AttnPlan {
    pub fn page_size(&self) -> u32 {
        self.shape.page_size
    }

    pub fn group_size(&self) -> u32 {
        self.shape.group_size
    }

    /// Query rows the plan's requests cover.
    pub fn q_rows(&self) -> u32 {
        self.shape.q_rows
    }

    /// The largest page id it reads, if any.
    pub fn max_page(&self) -> Option<u32> {
        self.shape.max_page
    }

    pub fn shape(&self) -> PlanShape {
        self.shape
    }

    /// The plan as the launches read it: per pass, its shape and the device
    /// addresses of its arrays.
    pub fn views(&self, gpu: &Gpu) -> Vec<PlanView> {
        let base = dptr(&self.words, gpu.stream());
        let word = |at: usize| base + 4 * at as u64;
        self.passes
            .iter()
            .map(|p| PlanView {
                shape: p.shape,
                out_row: p.out_row,
                q_indptr: word(p.at[0]),
                indices: word(p.at[1]),
                indptr: word(p.at[2]),
                last_page_len: word(p.at[3]),
                request_indices: word(p.at[4]),
                qo_tile_indices: word(p.at[5]),
                kv_tile_indices: word(p.at[6]),
                o_indptr: word(p.at[7]),
                merge_indptr: word(p.at[8]),
                work_items: word(p.at[9]),
                kv_chunk_size: word(p.at[9] + 1),
            })
            .collect()
    }
}

/// Packs every pass of `host` into the flat word buffer and pass offsets
/// uploaded by [`Attention::upload`], propagating `host.split_keys` into each
/// pass's `kv_chunk_size` word.
fn pack_upload(host: &HostPlan) -> Result<(Vec<u32>, Vec<PassAt>)> {
    let mut words: Vec<u32> = Vec::new();
    let mut put = |v: &[i32]| -> usize {
        let at = words.len();
        words.extend(
            v.iter()
                .map(|&x| u32::try_from(x).expect("HostPlan indices are non-negative")),
        );
        at
    };
    validate_split_keys(host.split_keys, "attention plan")?;
    let chunk = i32::try_from(host.split_keys).expect("checked by validate_split_keys");
    let mut passes = Vec::with_capacity(host.passes.len());
    for p in &host.passes {
        let shape = p.shape(host)?;
        let at = [
            put(&p.q_indptr),
            put(&p.indices),
            put(&p.indptr),
            put(&p.last_page_len),
            put(&p.request_indices),
            put(&p.qo_tile_indices),
            put(&p.kv_tile_indices),
            put(&p.o_indptr),
            put(&p.merge_indptr),
            put(&[
                i32::try_from(shape.grid).expect("checked by HostPlan::new: fits i32"),
                chunk,
            ]),
        ];
        passes.push(PassAt {
            shape,
            out_row: p.q_rows.start,
            at,
        });
    }
    Ok((words, passes))
}

/// The attention kernels: per reduction, one instance per query tile, and
/// the merge.
pub struct Attention {
    _module: KernelModule,
    /// Split (global) instances at query tiles 16, 64, 128.
    split: [Kernel; 3],
    /// Anchored (sliding) instances at query tiles 16, 64, 128.
    anchored: [Kernel; 3],
    merge: Kernel,
}

/// The merge's launch-contract record.
const MERGE_META: &str = "eidola_fa2_merge_states_bf16_d128_meta";

impl Attention {
    pub fn from_module(module: KernelModule) -> Result<Attention> {
        module.expect_image("flashinfer_fa2_sink_paged")?;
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
        let tiles = |prefix: &str| -> Result<[Kernel; 3]> {
            Ok([
                get(&format!("{prefix}_q16"))?,
                get(&format!("{prefix}_q64"))?,
                get(&format!("{prefix}_q128"))?,
            ])
        };
        let merge_symbol = module
            .cubin()
            .entry_for_meta(MERGE_META)
            .ok_or_else(|| CudaError::new("no attention merge entry"))?
            .symbol
            .clone();
        let merge = module.kernel(&merge_symbol)?;
        if merge.meta().params_bytes != 0 {
            return Err(CudaError::new("the attention merge takes an argument list"));
        }
        Ok(Attention {
            split: tiles("eidola_fa2_sink_paged_bf16")?,
            anchored: tiles("eidola_fa2_sink_paged_anchored_bf16")?,
            merge,
            _module: module,
        })
    }

    /// Upload a host plan (see [`Attention::plan`]), with the geometry it
    /// was checked for.
    pub fn upload(&self, gpu: &Gpu, host: HostPlan) -> Result<AttnPlan> {
        let (words, passes) = pack_upload(&host)?;
        Ok(AttnPlan {
            shape: host.shape(),
            words: gpu.stream().clone_htod(&words)?,
            passes,
        })
    }

    /// Plan one step's attention for a group (see [`HostPlan::new`]).
    pub fn plan(
        &self,
        gpu: &Gpu,
        requests: &[AttnRequest],
        group_size: u32,
        page_size: u32,
        reduction: Reduction,
        partial_rows: u32,
    ) -> Result<AttnPlan> {
        let host = host_plan(requests, group_size, page_size, reduction, partial_rows)?;
        self.upload(gpu, host)
    }

    /// Attention for one layer over every pass of `plan`: `q` is `[rows,
    /// num_qo_heads, 192]`, `o` is `[rows, num_qo_heads, 128]`, both BF16.
    ///
    /// # Safety
    ///
    /// `q`, `o`, the layer's pool and its sinks must cover what the plan's
    /// requests address.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(
        &self,
        gpu: &Gpu,
        plan: &AttnPlan,
        layer: &AttnLayer,
        num_qo_heads: u32,
        q: u64,
        o: u64,
        partials: &Partials,
    ) -> Result<()> {
        for view in plan.views(gpu) {
            // SAFETY: the caller's contract, over the plan's own buffers.
            unsafe { self.run_view(gpu, &view, layer, num_qo_heads, q, o, partials)? };
        }
        Ok(())
    }

    /// One pass ([`Attention::run`]) over a [`PlanView`]: the attention, then
    /// for a split the merge of every row's partials into `o`.
    ///
    /// # Safety
    ///
    /// As [`Attention::run`], and the view's addresses must hold a pass
    /// [`HostPlan::new`] made for the view's shape (padded to it, for a
    /// captured rung) when the launches run.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn run_view(
        &self,
        gpu: &Gpu,
        view: &PlanView,
        layer: &AttnLayer,
        num_qo_heads: u32,
        q: u64,
        o: u64,
        partials: &Partials,
    ) -> Result<()> {
        let shape = &view.shape;
        if shape.grid == 0 {
            return Ok(());
        }
        check_view_contract(shape, layer, num_qo_heads, partials)?;
        if shape.windowed {
            return Err(CudaError::new("attention: this image splits no windows"));
        }
        let s = gpu.stream();
        let family = if shape.split {
            &self.split
        } else {
            &self.anchored
        };
        let kernel = match shape.tile {
            16 => &family[0],
            64 => &family[1],
            128 => &family[2],
            t => return Err(CudaError::new(format!("attention: no {t}-row query tile"))),
        };
        let h = layer.num_kv_heads;
        let (out, lse) = if shape.split {
            (partials.v, partials.s)
        } else {
            (o, 0)
        };
        let mut params = AttnParams {
            paged: PagedParams {
                q,
                paged_kv: PagedKv {
                    page_size: UintFastdiv::new(layer.page_size),
                    num_heads: h,
                    head_dim: HEAD_DIM_QK,
                    batch_size: shape.num_requests,
                    stride_page: layer.k_page_stride,
                    stride_n: h * HEAD_DIM_QK,
                    stride_h: HEAD_DIM_QK,
                    v_stride_page: layer.v_page_stride,
                    v_stride_n: h * HEAD_DIM_VO,
                    v_stride_h: HEAD_DIM_VO,
                    k_data: layer.k_base,
                    v_data: layer.v_base,
                    indices: view.indices,
                    indptr: view.indptr,
                    last_page_len: view.last_page_len,
                    rope_pos_offset: 0,
                },
                q_indptr: view.q_indptr,
                o: out,
                lse,
                group_size: UintFastdiv::new(num_qo_heads / h),
                sink: layer.sink,
                sm_scale: 1.0 / (HEAD_DIM_QK as f64).sqrt(),
                num_qo_heads,
                q_stride_n: narrow(num_qo_heads as u64 * HEAD_DIM_QK as u64, "query row stride")?,
                q_stride_h: narrow(HEAD_DIM_QK, "query head stride")?,
                window_left: layer.window_left,
                request_indices: view.request_indices,
                qo_tile_indices: view.qo_tile_indices,
                kv_tile_indices: view.kv_tile_indices,
                o_indptr: view.o_indptr,
                kv_chunk_size_ptr: view.kv_chunk_size,
                padded_batch_size: shape.grid,
                partition_kv: shape.split,
                ..PagedParams::default()
            },
            work_items: view.work_items,
        };
        let mut args = [&mut params as *mut AttnParams as *mut c_void];
        // SAFETY: the single by-value argument is the kernel's
        // EidolaAttnParams (size checked at load); addresses are the
        // caller's.
        unsafe { kernel.launch(s, [shape.grid, 1, h], &mut args)? };
        if !shape.split {
            return Ok(());
        }
        let row_bytes = u64::from(num_qo_heads) * u64::from(HEAD_DIM_VO) * 2;
        let pairs = u64::from(shape.merge_rows) * u64::from(num_qo_heads);
        let blocks: u32 = narrow(pairs.min(u64::from(MERGE_BLOCKS)), "merge blocks")?;
        if blocks == 0 {
            return Ok(());
        }
        // SAFETY: the merge reads `merge_indptr[merge_rows]` partial rows of
        // the scratch the attention launch wrote (within `partials.rows`,
        // checked above) and writes `merge_rows` rows of every query head of
        // `o` from the pass's first row.
        unsafe {
            crate::launch!(
                gpu,
                self.merge,
                [blocks, 1, 1],
                partials.v,
                partials.s,
                view.merge_indptr,
                o + u64::from(view.out_row) * row_bytes,
                0u64,
                shape.merge_rows,
                0u64,
                num_qo_heads
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(q_start: u32, qo_len: u32, end: u32) -> AttnRequest {
        AttnRequest {
            q_start,
            qo_len,
            pages: (1..=end.div_ceil(16)).collect(),
            kv_start: 0,
            kv_len: end,
        }
    }

    /// `pack_upload` (used by `Attention::upload`) writes each plan's own
    /// `split_keys` into every pass's `kv_chunk_size` word rather than
    /// hardcoding `SPLIT_KEYS` (1024), and `PassShape` records `split_keys`
    /// (`0` for anchored passes).
    #[test]
    fn upload_propagates_custom_split_keys() {
        for split_keys in [256u32, 512, SPLIT_KEYS, 2048] {
            let rs = [request(0, 2, 1600), request(2, 1, 600)];
            // Force multiple passes when possible to check every pass word.
            let budget = 1600u32.div_ceil(split_keys);
            let plan = HostPlan::new(&rs, 8, 16, Reduction::Split, budget, 64, split_keys).unwrap();
            assert_eq!(plan.split_keys(), split_keys);
            let (words, passes) = pack_upload(&plan).unwrap();
            assert!(!passes.is_empty());
            for pass in &passes {
                assert_eq!(pass.shape.split_keys, split_keys);
                let work_at = pass.at[9];
                assert_eq!(words[work_at], pass.shape.grid);
                assert_eq!(words[work_at + 1], split_keys);
            }
        }
        // Anchored plans report split_keys == 0 in PassShape.
        let anchored = host_plan(
            &[request(0, 1, 12)],
            8,
            16,
            Reduction::Anchored { origin: 0 },
            0,
        )
        .unwrap();
        let (_, passes) = pack_upload(&anchored).unwrap();
        assert_eq!(passes.len(), 1);
        assert_eq!(passes[0].shape.split_keys, 0);
    }
}
