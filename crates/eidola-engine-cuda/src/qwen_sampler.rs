//! The Qwen-family sampler and chain acceptance on the device (`qwen_sampling.cu`): the
//! serving core's `sampling` semantics bit for bit given equal logits, as the shared
//! sampler (`crate::sampler`) is, spread over the GPU and selecting top-k and top-p from a
//! short list of candidates (`eidola-engine-cuda/AGENTS.md` → Qwen3.8).
//!
//! A sample launch uses chunked exponentials and normalization, then an ordered
//! candidate picker. Small row counts spread the picker's integer histogram and gather
//! over chunks; larger counts use one picker block a row. [`sample_work_bytes`] covers
//! both schedules. Chain acceptance uses three launches and [`ACCEPT_WORK_ROW`] bytes
//! per sequence ([`accept_work_bytes`]).

use eidola_engine::sampling::Stream;

use crate::grid::MAX_GRID_Y;
use crate::module::{Kernel, KernelDir, KernelModule};
pub use crate::sampler::AcceptLaunch;
use crate::{CudaError, Gpu, Result, launch};

/// One sample launch over device rows: for each of `num_rows` sample rows at `rows`
/// (`SampleRow`s), the processed distribution over the first `n` logits of its logit row
/// into `probs[r · n ..]` (f64) and, with `draw`, a token drawn from it with that stream
/// into `tokens[r]` (a greedy row takes the argmax), through a work area of
/// [`sample_work_bytes`]`(num_rows)` bytes at `work`. Non-finite logits raise
/// `STATUS_NON_FINITE` in `status`.
#[derive(Clone, Copy, Debug)]
pub struct SampleArgs {
    pub logits: u64,
    pub logits_stride: u64,
    pub n: u32,
    pub rows: u64,
    pub num_rows: u32,
    pub draw: Option<Stream>,
    pub probs: u64,
    pub tokens: u64,
    pub status: u64,
    pub work: u64,
}

/// The image.
pub const IMAGE: &str = "qwen_sampling";

/// Ids a row's chunked sums cover (`kMaxChunks` chunks of 1,024).
pub const MAX_VOCAB: u32 = 256 * 1024;

/// Bytes of one sample row's work area (`QwSampleWork`).
pub const SAMPLE_WORK_ROW: usize = 20_608;

/// Integer selection scratch and candidates (`QwPickWork`).
pub const PICK_WORK_ROW: usize = 41_000;

/// Small launches spread the picker's histogram and gather over vocabulary chunks.
pub const PICK_MAX_ROWS: u32 = 16;

/// Bytes of one sequence's acceptance work (`QwAcceptWork`).
pub const ACCEPT_WORK_ROW: usize = 2_064;

/// Ids a block of the chunk kernels covers (`SUM_CHUNK`).
const CHUNK: u32 = 1024;

/// The fewest norm blocks (chunks × rows) for which a sample launch adds each row's chunk
/// sums once (`eidola_qwen_sample_total`, then `eidola_qwen_sample_norm_total`) rather
/// than in every chunk block of the norm pass. Both add the same sums in the same order,
/// so the choice changes no bit. At 248,320 ids the norm pass is 9 % faster at 16 rows
/// and 15 % at 2,048; at four rows, or a vocabulary of two chunks, the extra launch costs
/// more than the repeated sums.
pub const TOTAL_BLOCKS: u32 = 2048;

/// Threads of `eidola_qwen_accept_decide`'s blocks, a sequence each.
const DECIDE_THREADS: u32 = 128;

/// The work area of a sample launch over `rows` rows.
pub fn sample_work_bytes(rows: usize) -> usize {
    let rows = rows.max(1);
    rows * SAMPLE_WORK_ROW + rows.min(PICK_MAX_ROWS as usize) * PICK_WORK_ROW
}

/// The work area of chain acceptance over `rows` sequences.
pub fn accept_work_bytes(rows: usize) -> usize {
    rows.max(1) * ACCEPT_WORK_ROW
}

/// Refuses a sample launch the kernels cannot take: a vocabulary past [`MAX_VOCAB`] or the
/// logits' stride, a missing work area, more rows than a grid's y.
pub fn sample_check(a: &SampleArgs) -> Result<()> {
    if a.n == 0 || u64::from(a.n) > a.logits_stride || a.n > MAX_VOCAB {
        return Err(CudaError::new(format!("sample: vocabulary {}", a.n)));
    }
    if a.work == 0 || a.num_rows > MAX_GRID_Y {
        return Err(CudaError::new(
            "sample: no work area, or rows past the grid",
        ));
    }
    Ok(())
}

/// Refuses an acceptance launch the kernels cannot take.
pub fn accept_check(a: &AcceptLaunch) -> Result<()> {
    if a.n == 0 || a.n > MAX_VOCAB {
        return Err(CudaError::new(format!("chain_accept: vocabulary {}", a.n)));
    }
    if a.scratch == 0 || a.num_rows > MAX_GRID_Y {
        return Err(CudaError::new(
            "chain_accept: no work area, or rows past the grid",
        ));
    }
    Ok(())
}

/// The sampler's kernels.
pub struct QwenSampler {
    _module: KernelModule,
    top: Kernel,
    exp: Kernel,
    norm: Kernel,
    total: Kernel,
    norm_total: Kernel,
    pick: Kernel,
    pick_prepare: Kernel,
    pick_histogram: Kernel,
    pick_gather: Kernel,
    pick_prepared: Kernel,
    decide: Kernel,
    sums: Kernel,
    finish: Kernel,
}

impl QwenSampler {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<QwenSampler> {
        QwenSampler::from_module(KernelModule::load(gpu, dir, IMAGE)?)
    }

    pub fn from_module(module: KernelModule) -> Result<QwenSampler> {
        let k = |s: &str| module.bound_kernel(IMAGE, s);
        Ok(QwenSampler {
            top: k("eidola_qwen_sample_top")?,
            exp: k("eidola_qwen_sample_exp")?,
            norm: k("eidola_qwen_sample_norm")?,
            total: k("eidola_qwen_sample_total")?,
            norm_total: k("eidola_qwen_sample_norm_total")?,
            pick: k("eidola_qwen_sample_pick")?,
            pick_prepare: k("eidola_qwen_sample_pick_prepare")?,
            pick_histogram: k("eidola_qwen_sample_pick_histogram")?,
            pick_gather: k("eidola_qwen_sample_pick_gather")?,
            pick_prepared: k("eidola_qwen_sample_pick_prepared")?,
            decide: k("eidola_qwen_accept_decide")?,
            sums: k("eidola_qwen_accept_sums")?,
            finish: k("eidola_qwen_accept_finish")?,
            _module: module,
        })
    }

    /// For each of `a.num_rows` rows: the processed distribution into `a.probs[r · n ..]`
    /// and, with `a.draw`, a token drawn from it into `a.tokens[r]`, as the shared
    /// sampler's `eidola_sample`.
    ///
    /// # Safety
    ///
    /// Every row's logit row inside `a.logits`, `a.probs` holding `num_rows · n` values,
    /// `a.tokens` `num_rows` (when drawing), `a.work` [`sample_work_bytes`]`(num_rows)`
    /// bytes and `a.status` a word, each inside a live allocation of `gpu` until the
    /// launches have completed.
    pub unsafe fn sample(&self, gpu: &Gpu, a: &SampleArgs) -> Result<()> {
        if a.num_rows == 0 {
            return Ok(());
        }
        sample_check(a)?;
        let stream = a.draw.map_or(u32::MAX, |d| d as u32);
        let chunks = a.n.div_ceil(CHUNK);
        let rows = a.num_rows;
        // SAFETY: arguments match the kernels; the caller's contract covers every address.
        unsafe {
            launch!(
                gpu,
                self.top,
                [rows, 1, 1],
                a.logits,
                a.logits_stride,
                a.n,
                a.rows,
                stream,
                a.tokens,
                a.work,
                a.status,
            )?;
            launch!(
                gpu,
                self.exp,
                [chunks, rows, 1],
                a.logits,
                a.logits_stride,
                a.n,
                a.rows,
                a.probs,
                a.work,
            )?;
            let norm = if chunks * rows >= TOTAL_BLOCKS {
                launch!(gpu, self.total, [rows, 1, 1], a.n, a.rows, a.work)?;
                &self.norm_total
            } else {
                &self.norm
            };
            launch!(gpu, norm, [chunks, rows, 1], a.n, a.rows, a.probs, a.work)?;
            if rows <= PICK_MAX_ROWS && a.n >= 16_384 {
                return self.pick_chunks(gpu, a);
            }
            launch!(
                gpu,
                self.pick,
                [rows, 1, 1],
                a.n,
                a.rows,
                stream,
                a.probs,
                a.tokens,
                a.work,
                a.status,
            )
        }
    }

    /// Select with chunk-parallel histogram and gather passes, then the same ordered
    /// candidate calculation as the original picker. Rows requiring a deeper threshold
    /// or another filtering mode fall back on the device.
    ///
    /// # Safety
    ///
    /// The allocation contract of [`Self::sample`], after its top, exp and norm passes;
    /// `a.work` must additionally hold `num_rows * PICK_WORK_ROW` bytes after its
    /// `num_rows * SAMPLE_WORK_ROW` records.
    pub unsafe fn pick_chunks(&self, gpu: &Gpu, a: &SampleArgs) -> Result<()> {
        sample_check(a)?;
        if a.num_rows == 0 {
            return Ok(());
        }
        let rows = a.num_rows;
        let chunks = a.n.div_ceil(CHUNK);
        let scratch = a.work + u64::from(rows) * SAMPLE_WORK_ROW as u64;
        let stream = a.draw.map_or(u32::MAX, |d| d as u32);
        // SAFETY: the caller supplies both work arrays and the completed distribution.
        unsafe {
            launch!(
                gpu,
                self.pick_prepare,
                [rows, 1, 1],
                a.n,
                a.rows,
                a.work,
                scratch,
                0u32
            )?;
            launch!(
                gpu,
                self.pick_histogram,
                [chunks, rows, 1],
                a.n,
                a.probs,
                scratch
            )?;
            launch!(
                gpu,
                self.pick_prepare,
                [rows, 1, 1],
                a.n,
                a.rows,
                a.work,
                scratch,
                1u32
            )?;
            launch!(
                gpu,
                self.pick_gather,
                [chunks, rows, 1],
                a.n,
                a.probs,
                scratch
            )?;
            launch!(
                gpu,
                self.pick_prepared,
                [rows, 1, 1],
                a.n,
                a.rows,
                stream,
                a.probs,
                a.tokens,
                a.work,
                a.status,
                scratch
            )
        }
    }

    /// Chain speculative acceptance (`sampling::chain_accept`), as the shared
    /// `eidola_chain_accept`, with `a.scratch` the work area.
    ///
    /// # Safety
    ///
    /// As [`crate::sampler::Sampler::launch_accept`], with `a.scratch` holding
    /// [`accept_work_bytes`]`(num_rows)` bytes.
    pub unsafe fn accept(&self, gpu: &Gpu, a: &AcceptLaunch) -> Result<()> {
        if a.num_rows == 0 {
            return Ok(());
        }
        accept_check(a)?;
        let chunks = a.n.div_ceil(CHUNK);
        let rows = a.num_rows;
        // SAFETY: arguments match the kernels; the caller's contract covers every address.
        unsafe {
            launch!(
                gpu,
                self.decide,
                [rows.div_ceil(DECIDE_THREADS), 1, 1],
                a.target,
                a.draft,
                a.n,
                a.rows,
                a.target_row,
                a.draft_row,
                a.draft_step,
                a.num_drafts,
                a.drafts,
                a.stride,
                a.scratch,
                a.out,
                a.counts,
                a.status,
                rows,
            )?;
            launch!(
                gpu,
                self.sums,
                [chunks, rows, 1],
                a.target,
                a.draft,
                a.n,
                a.rows,
                a.target_row,
                a.draft_row,
                a.draft_step,
                a.scratch,
            )?;
            launch!(
                gpu,
                self.finish,
                [rows, 1, 1],
                a.target,
                a.draft,
                a.n,
                a.rows,
                a.target_row,
                a.draft_row,
                a.draft_step,
                a.stride,
                a.scratch,
                a.out,
                a.counts,
            )
        }
    }
}
