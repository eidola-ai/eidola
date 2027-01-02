//! A logical device: the memory and kernels one half of the model runs on.
//!
//! The executor has two, an encoder's and a decoder's. Each half allocates its own
//! weights, pools, tables and scratch through its own [`Device`] and hands kernels only
//! addresses of that device, so nothing of one half is addressable from the other; what
//! crosses is a host value ([`super::boundary`]). Both halves may sit on one physical
//! GPU ([`CudaDevice::open`] twice on one ordinal: one context, two streams, disjoint
//! allocations) or on two; that is which ordinal each is opened on.

use std::any::Any;

use eidola_engine::sampling::Stream;

use super::abi::*;
use super::attention::DsAttention;
use super::gemm::{DsGemmSet, GemmForm};
use super::head::DsHead;
use super::index::DsIndex;
use super::kernels::DsKernels;
use super::ops::DsOps;
use crate::memory::{DeviceMemory, GpuMemory};
use crate::module::KernelDir;
use crate::sampler::{SampleLaunch, SampleRow, Sampler};
use crate::{CudaError, Gpu, Result, narrow};

/// What a device allocation holds, for the memory accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Weights,
    Kv,
    Tables,
    /// Per-slot model state.
    State,
    Scratch,
}

/// One sampling launch: row `r` samples the first `n` logits of row
/// `rows[r].logit_row` of `logits` (rows of `logits_stride` floats) into `tokens[r]`,
/// with its distribution in `probs[r · n ..]`; non-finite logits raise
/// [`crate::sampler::STATUS_NON_FINITE`] in `status`.
#[derive(Clone, Copy, Debug)]
pub struct SampleArgs<'a> {
    pub logits: u64,
    pub logits_stride: u32,
    /// Logit rows `logits` holds.
    pub logit_rows: u32,
    pub n: u32,
    pub rows: &'a [SampleRow],
    /// `[rows]` [`SampleRow`]s: the device copy of `rows`.
    pub rows_dev: u64,
    /// f64 `[rows, n]`.
    pub probs: u64,
    /// `[rows]`.
    pub tokens: u64,
    /// One word.
    pub status: u64,
    /// The stream a token is drawn on; none computes the distributions only.
    pub draw: Option<Stream>,
}

/// One chain-acceptance launch (`sampling::chain_accept`, a sequence per row): row `r`
/// has `num_drafts[r] = k` drafts, target distributions `target_row[r] ..= + k` of
/// `target`, and draft `i`'s id at `draft_row[r] + i · draft_step`
/// of `drafts`. It writes `1 ..= k + 1` tokens to `out[r · stride ..]` and
/// their count to `counts[r]`.
#[derive(Clone, Copy, Debug)]
pub struct AcceptArgs {
    /// f64 `[*, n]`.
    pub target: u64,
    pub n: u32,
    /// `[rows]` [`SampleRow`]s, `position` the first drafted position.
    pub rows: u64,
    pub target_row: u64,
    pub draft_row: u64,
    pub draft_step: u32,
    pub num_drafts: u64,
    pub drafts: u64,
    pub stride: u32,
    pub out: u64,
    pub counts: u64,
    pub status: u64,
    pub num_rows: u32,
}

/// A device's memory and launches. Every operation is queued in order;
/// [`DeviceMemory::download`] waits for everything before it.
pub trait Device {
    fn memory(&self) -> &dyn DeviceMemory;
    /// Selects the form this device computes the quantised GEMMs in
    /// ([`DsKernels::lin8`], [`DsKernels::lin4`]); a device that cannot computes
    /// refuses it. Called once, before the first launch.
    fn select_gemm(&mut self, form: GemmForm) -> Result<()> {
        if form == GemmForm::Exact {
            Ok(())
        } else {
            Err(CudaError::new(format!(
                "this device computes the quantised GEMMs only in the exact form, not {}",
                form.name()
            )))
        }
    }
    /// # Safety
    ///
    /// Every address of `a` holds what its field documents.
    unsafe fn sample(&self, a: &SampleArgs<'_>) -> Result<()>;
    /// # Safety
    ///
    /// Every address of `a` holds what its field documents.
    unsafe fn accept(&self, a: &AcceptArgs) -> Result<()>;
    /// Zeroes host memory; the caller has synchronized.
    ///
    /// # Safety
    ///
    /// `dst .. dst + bytes` lies inside one live [`DeviceMemory::alloc_host`] allocation.
    unsafe fn zero_host(&self, dst: *mut u8, bytes: usize) {
        // SAFETY: the caller's range.
        unsafe { crate::host_zero::zero_host(dst, bytes) }
    }
    /// Copies host memory out; the caller has synchronized.
    ///
    /// # Safety
    ///
    /// As [`Device::zero_host`], for `dst.len()` bytes at `src`.
    unsafe fn read_host(&self, src: *const u8, dst: &mut [u8]) {
        // SAFETY: the caller's range.
        dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src, dst.len()) });
    }
    fn kernels(&self) -> &dyn DsKernels;
    /// Total device memory, when the device has a fixed amount.
    fn capacity(&self) -> Option<usize>;
}

/// An allocation of a half, freed when dropped.
pub struct Buffer {
    pub name: &'static str,
    pub kind: Kind,
    pub addr: u64,
    pub bytes: usize,
    _owner: Box<dyn Any>,
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Buffer({} {:?} {} bytes)",
            self.name, self.kind, self.bytes
        )
    }
}

/// Element types whose in-memory bytes are what a kernel reads: no padding, every bit
/// pattern valid.
pub trait Plain: Copy {}
impl Plain for u8 {}
impl Plain for u16 {}
impl Plain for u32 {}
impl Plain for i32 {}
impl Plain for u64 {}
impl Plain for f32 {}
impl Plain for f64 {}
impl Plain for SampleRow {}

/// `x` as its bytes.
pub fn bytes_of<T: Plain>(x: &[T]) -> &[u8] {
    // SAFETY: `T: Plain` has no padding; the slice covers exactly these bytes.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

fn bytes_of_mut<T: Plain>(x: &mut [T]) -> &mut [u8] {
    // SAFETY: as `bytes_of`, and every bit pattern is a valid `T`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), std::mem::size_of_val(x)) }
}

impl Buffer {
    pub fn new(dev: &dyn Device, name: &'static str, kind: Kind, bytes: usize) -> Result<Buffer> {
        let (addr, owner) = dev.memory().alloc(bytes.max(8))?;
        Ok(Buffer {
            name,
            kind,
            addr,
            bytes,
            _owner: owner,
        })
    }

    /// The address `offset` bytes in; `offset + bytes` must fit.
    pub fn at(&self, offset: usize, bytes: usize) -> u64 {
        assert!(
            offset.checked_add(bytes).is_some_and(|e| e <= self.bytes),
            "{}: {offset} + {bytes} past {}",
            self.name,
            self.bytes
        );
        self.addr + offset as u64
    }

    pub fn write<T: Plain>(&self, dev: &dyn Device, offset: usize, src: &[T]) -> Result<()> {
        let src = bytes_of(src);
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `at` holds the range inside this allocation.
        unsafe { dev.memory().upload(self.at(offset, src.len()), src) }
    }

    pub fn read<T: Plain + Default>(
        &self,
        dev: &dyn Device,
        offset: usize,
        len: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::default(); len];
        if len > 0 {
            let dst = bytes_of_mut(&mut out);
            // SAFETY: `at` holds the range inside this allocation.
            unsafe { dev.memory().download(self.at(offset, dst.len()), dst) }?;
        }
        Ok(out)
    }

    pub fn clear(&self, dev: &dyn Device) -> Result<()> {
        // SAFETY: the whole allocation.
        unsafe { dev.memory().zero(self.addr, self.bytes) }
    }
}

/// A half on a CUDA device: its own stream of an opened device with its memory and cipher,
/// the sampler image, and the forward's kernel images behind their launch wrappers (the quantised
/// GEMMs in the form [`Device::select_gemm`] chose).
pub struct CudaDevice {
    memory: GpuMemory,
    sampler: Sampler,
    ops: DsOps,
    gemm: DsGemmSet,
    head: DsHead,
    attention: DsAttention,
    index: DsIndex,
}

impl CudaDevice {
    /// Opens device `ordinal` with a fresh stream and loads and verifies the images
    /// every half needs.
    pub fn open(ordinal: usize, dir: &KernelDir) -> Result<CudaDevice> {
        let gpu = Gpu::open(ordinal)?;
        Ok(CudaDevice {
            sampler: Sampler::load(&gpu, dir)?,
            ops: DsOps::load(&gpu, dir)?,
            gemm: DsGemmSet::load(&gpu, dir)?,
            head: DsHead::load(&gpu, dir)?,
            attention: DsAttention::load(&gpu, dir)?,
            index: DsIndex::load(&gpu, dir)?,
            memory: GpuMemory::new(gpu, dir)?,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        self.memory.gpu()
    }
}

impl Device for CudaDevice {
    fn memory(&self) -> &dyn DeviceMemory {
        &self.memory
    }

    fn select_gemm(&mut self, form: GemmForm) -> Result<()> {
        self.gemm.set_form(form);
        Ok(())
    }

    unsafe fn sample(&self, a: &SampleArgs<'_>) -> Result<()> {
        if a.rows.iter().any(|r| r.logit_row >= a.logit_rows) {
            return Err(CudaError::new("sample: a logit row outside the step's"));
        }
        // SAFETY: the caller's addresses; the rows were checked above.
        unsafe {
            self.memory.upload(a.rows_dev, bytes_of(a.rows))?;
            self.sampler.launch_sample(
                self.gpu(),
                SampleLaunch {
                    logits: a.logits,
                    logits_stride: u64::from(a.logits_stride),
                    n: a.n,
                    rows: a.rows_dev,
                    num_rows: narrow(a.rows.len(), "sample rows")?,
                    draw: a.draw,
                    probs: a.probs,
                    tokens: a.tokens,
                    status: a.status,
                },
            )
        }
    }

    unsafe fn accept(&self, a: &AcceptArgs) -> Result<()> {
        // SAFETY: the caller's addresses.
        unsafe {
            self.sampler.launch_accept(
                self.gpu(),
                crate::sampler::AcceptLaunch {
                    target: a.target,
                    n: a.n,
                    rows: a.rows,
                    target_row: a.target_row,
                    draft_row: a.draft_row,
                    draft_step: a.draft_step,
                    num_drafts: a.num_drafts,
                    drafts: a.drafts,
                    stride: a.stride,
                    scratch: 0,
                    out: a.out,
                    counts: a.counts,
                    status: a.status,
                    num_rows: a.num_rows,
                },
            )
        }
    }

    fn kernels(&self) -> &dyn DsKernels {
        self
    }

    fn capacity(&self) -> Option<usize> {
        Some(self.gpu().info().total_mem_bytes)
    }
}

/// Each family is its wrapper's launch: the wrapper checks the struct and picks the grid.
macro_rules! launches {
    ($($name:ident: $params:ty => $field:ident . $method:ident),* $(,)?) => {
        impl DsKernels for CudaDevice {
            $(
                unsafe fn $name(&self, p: &$params) -> Result<()> {
                    // SAFETY: the caller's contract is the wrapper's.
                    unsafe { self.$field.$method(self.gpu(), p) }
                }
            )*
        }
    };
}

launches! {
    embed: EmbedParams => ops.embed,
    quant_fp8: QuantFp8Params => ops.quant_fp8,
    rot_quant: RotQuantParams => ops.rot_quant,
    rms_norm: RmsNormParams => ops.rms_norm,
    mhc_mix: MhcMixParams => ops.mhc_mix,
    collapse: CollapseParams => ops.collapse,
    expand: ExpandParams => ops.expand,
    lin8: Lin8Params => gemm.lin8,
    lin4: Lin4Params => gemm.lin4,
    grouped_dot: GroupedDotParams => gemm.grouped_dot,
    attention: AttnParams => attention.attend,
    linear: LinearParams => ops.linear,
    head: LinearParams => head.head,
    pool: PoolParams => ops.pool,
    index_score: IndexScoreParams => index.score,
    select: SelectParams => index.select,
    stream_mean: StreamMeanParams => ops.stream_mean,
    route: RouteParams => ops.route,
    place: PlaceParams => ops.place,
    place_rows: PlaceRowsParams => ops.place_rows,
    swiglu: SwigluParams => ops.swiglu,
    combine: CombineParams => ops.combine,
    engram_gather: EngramGatherParams => ops.engram_gather,
    engram_inject: EngramInjectParams => ops.engram_inject,
}
