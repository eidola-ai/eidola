//! What a Qwen-family executor needs of a device besides its kernels: memory, copies,
//! the idle-KV cipher, the host tier, graphs ([`DeviceMemory`]), and the two places it
//! runs: one GPU ([`GpuMemory`]) and host memory ([`HostMemory`], the tests' device,
//! where each kernel launch is a host function). An address is a `u64`: a device
//! address, or on the host a pointer.
//!
//! An executor's device is [`DeviceMemory`] together with its kernel families' trait;
//! each device keeps one [`GpuMemory`] or [`HostMemory`] and delegates to it.

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys;
use eidola_engine::kv_cipher::{KvKeystream, KvNonce};
use eidola_engine::secret::KvKey;

use crate::kv_cipher::{CipherItem, CipherItems, KvCipher};
use crate::launch::dptr;
use crate::module::KernelDir;
use crate::{CudaError, Gpu, Result};

/// One range of [`DeviceMemory::cipher_ranges`]: `words` 32-bit words at `addr` and the
/// keystream of (`key`, `nonce`) from block `counter` on.
#[derive(Clone, Copy)]
pub struct CipherRange<'k> {
    pub addr: u64,
    pub words: u32,
    pub counter: u32,
    pub key: &'k KvKey,
    pub nonce: KvNonce,
}

/// Memory, copies, the cipher, the host tier and graphs.
pub trait DeviceMemory {
    /// `bytes` zeroed bytes at an address aligned to 256, and what keeps them allocated.
    fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)>;
    /// # Safety
    ///
    /// `addr .. addr + bytes` lies inside one live allocation of this device.
    unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()>;
    /// # Safety
    ///
    /// As [`DeviceMemory::zero`], for `src.len()` bytes.
    unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()>;
    /// Copies out, after everything queued before it.
    ///
    /// # Safety
    ///
    /// As [`DeviceMemory::zero`], for `dst.len()` bytes.
    unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> Result<()>;
    /// # Safety
    ///
    /// Both ranges lie inside live allocations of this device and do not overlap.
    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()>;
    /// XORs `words` 32-bit words at `addr` with the keystream of (`key`, `nonce`) from
    /// block `counter` (`eidola_engine::kv_cipher`), keeping no copy of the key.
    ///
    /// # Safety
    ///
    /// As [`DeviceMemory::zero`], for `4 · words` bytes at a word-aligned address.
    unsafe fn cipher(
        &self,
        addr: u64,
        words: u32,
        counter: u32,
        key: &KvKey,
        nonce: &KvNonce,
    ) -> Result<()>;
    /// [`DeviceMemory::cipher`] over every range of `ranges`, which do not overlap: on a
    /// GPU in one launch of the cipher kernel (one item list, zeroed behind the launch).
    ///
    /// # Safety
    ///
    /// As [`DeviceMemory::cipher`], for each range.
    unsafe fn cipher_ranges(&self, ranges: &[CipherRange<'_>]) -> Result<()> {
        for r in ranges {
            // SAFETY: the caller's.
            unsafe { self.cipher(r.addr, r.words, r.counter, r.key, &r.nonce)? };
        }
        Ok(())
    }
    /// `bytes` zeroed bytes of host memory for the host tier (page-locked on a CUDA
    /// device), and what keeps them allocated.
    fn alloc_host(&self, bytes: usize) -> Result<(*mut u8, Box<dyn Any>)>;
    /// Queues a copy of device bytes to host memory.
    ///
    /// # Safety
    ///
    /// `src` as [`DeviceMemory::zero`]; `dst .. dst + bytes` inside one live
    /// [`DeviceMemory::alloc_host`] allocation nothing else touches until
    /// [`DeviceMemory::synchronize`].
    unsafe fn copy_to_host(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()>;
    /// Queues a copy of host memory to device bytes.
    ///
    /// # Safety
    ///
    /// As [`DeviceMemory::copy_to_host`], the other way.
    unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()>;
    /// Waits for everything queued.
    fn synchronize(&self) -> Result<()>;
    /// Records the launches `run` queues into a graph, instead of running them, and
    /// returns it instantiated and uploaded. A device that cannot capture refuses.
    fn capture(&self, run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn Any>>;
    /// Queues a graph [`DeviceMemory::capture`] returned.
    fn replay(&self, graph: &dyn Any) -> Result<()>;
    /// Free device memory, in bytes (0 where there is no device).
    fn free_memory(&self) -> Result<i64>;
}

/// A device allocation, its size and what keeps it.
pub struct Alloc {
    pub addr: u64,
    pub bytes: usize,
    _keep: Box<dyn Any>,
}

impl Alloc {
    /// At least `bytes` (and 8) zeroed bytes of `dev`.
    pub fn new<D: DeviceMemory + ?Sized>(dev: &D, bytes: usize) -> Result<Alloc> {
        let bytes = bytes.max(8);
        let (addr, keep) = dev.alloc(bytes)?;
        Ok(Alloc {
            addr,
            bytes,
            _keep: keep,
        })
    }
}

/// Host-tier memory, and its size.
pub struct HostAlloc {
    pub ptr: *mut u8,
    pub bytes: usize,
    _keep: Box<dyn Any>,
}

impl HostAlloc {
    pub fn new<D: DeviceMemory + ?Sized>(dev: &D, bytes: usize) -> Result<HostAlloc> {
        let (ptr, keep) = dev.alloc_host(bytes)?;
        Ok(HostAlloc {
            ptr,
            bytes,
            _keep: keep,
        })
    }
}

/// Pieces a weight upload goes in (a tensor may be gigabytes of mapped file).
const UPLOAD_PIECE: usize = 256 << 20;

/// One GPU's memory, copies and graphs on its one stream, and the idle-KV cipher.
pub struct GpuMemory {
    gpu: Gpu,
    cipher: Mutex<KvCipher>,
}

impl GpuMemory {
    /// `gpu`'s memory, with the cipher image of `dir` loaded and verified.
    pub fn new(gpu: Gpu, dir: &KernelDir) -> Result<GpuMemory> {
        let cipher = KvCipher::load(&gpu, dir)?;
        Ok(GpuMemory {
            gpu,
            cipher: Mutex::new(cipher),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn bind(&self) -> Result<()> {
        self.gpu.context().bind_to_thread()?;
        Ok(())
    }
}

impl DeviceMemory for GpuMemory {
    fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)> {
        let s = self.gpu.stream();
        let buf = s.alloc_zeros::<u64>(bytes.div_ceil(8))?;
        Ok((dptr(&buf, s), Box::new(buf)))
    }

    unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller's range.
        unsafe { sys::cuMemsetD8Async(addr, 0, bytes, self.gpu.stream().cu_stream()) }.result()?;
        Ok(())
    }

    unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()> {
        self.bind()?;
        let mut at = addr;
        for piece in src.chunks(UPLOAD_PIECE) {
            // SAFETY: the caller's range; a pageable copy has left `piece` on return.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    at,
                    piece.as_ptr().cast(),
                    piece.len(),
                    self.gpu.stream().cu_stream(),
                )
            }
            .result()?;
            at += piece.len() as u64;
        }
        Ok(())
    }

    unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller's range; the stream is drained before `dst` is read.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr().cast(),
                addr,
                dst.len(),
                self.gpu.stream().cu_stream(),
            )
        }
        .result()?;
        self.gpu.synchronize()
    }

    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller's ranges.
        unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.gpu.stream().cu_stream()) }
            .result()?;
        Ok(())
    }

    unsafe fn cipher(
        &self,
        addr: u64,
        words: u32,
        counter: u32,
        key: &KvKey,
        nonce: &KvNonce,
    ) -> Result<()> {
        let mut items = CipherItems::with_capacity(1);
        items.push(CipherItem::new(addr, words, counter, key, nonce));
        let mut c = self
            .cipher
            .lock()
            .map_err(|_| CudaError::new("cipher lock"))?;
        // SAFETY: one range, the caller's.
        unsafe { c.apply(&self.gpu, &mut items) }
    }

    unsafe fn cipher_ranges(&self, ranges: &[CipherRange<'_>]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        // Sized for every range at once, so the key-bearing list never grows.
        let mut items = CipherItems::with_capacity(ranges.len());
        for r in ranges {
            items.push(CipherItem::new(r.addr, r.words, r.counter, r.key, &r.nonce));
        }
        let mut c = self
            .cipher
            .lock()
            .map_err(|_| CudaError::new("cipher lock"))?;
        // SAFETY: the caller's ranges, which do not overlap.
        unsafe { c.apply(&self.gpu, &mut items) }
    }

    fn alloc_host(&self, bytes: usize) -> Result<(*mut u8, Box<dyn Any>)> {
        // SAFETY: zeroed below before anything reads it.
        let mut mem = unsafe {
            self.gpu
                .context()
                .alloc_pinned_with_flags::<u8>(bytes.max(1), 0)
        }?;
        let base = mem.as_mut_ptr()?;
        // SAFETY: the allocation just made.
        unsafe { std::ptr::write_bytes(base, 0, bytes.max(1)) };
        Ok((base, Box::new(mem)))
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller's ranges.
        unsafe { sys::cuMemcpyDtoHAsync_v2(dst.cast(), src, bytes, self.gpu.stream().cu_stream()) }
            .result()?;
        Ok(())
    }

    unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller's ranges.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.cast(), bytes, self.gpu.stream().cu_stream()) }
            .result()?;
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.gpu.synchronize()
    }

    fn capture(&self, run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn Any>> {
        self.bind()?;
        let s = self.gpu.stream();
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let recorded = run();
        let graph = s.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = graph?.ok_or_else(|| CudaError::new("the capture is empty"))?;
        graph.upload()?;
        Ok(Box::new(graph))
    }

    fn replay(&self, graph: &dyn Any) -> Result<()> {
        self.bind()?;
        let g = graph
            .downcast_ref::<cudarc::driver::CudaGraph>()
            .ok_or_else(|| CudaError::new("not a graph this device captured"))?;
        Ok(g.launch()?)
    }

    fn free_memory(&self) -> Result<i64> {
        self.bind()?;
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        crate::narrow(free, "free device memory")
    }
}

/// What a [`HostMemory`] counts of itself, for the tests of what an executor leaves in
/// it, and a switch that fails the device: shared with the device's allocations, so it
/// outlives the device.
#[derive(Debug, Default)]
pub struct HostCounters {
    dirty_frees: AtomicU64,
    synchronizes: AtomicU64,
    failed: AtomicBool,
    /// Ranges uploaded since the queue last drained (a wait or a read-back), and the
    /// uploads that wrote into one of them.
    queued_uploads: Mutex<Vec<(u64, u64)>>,
    rewrites: AtomicU64,
}

impl HostCounters {
    /// Allocations (device and host tier alike) freed while holding a byte that was not
    /// zero.
    pub fn dirty_frees(&self) -> u64 {
        self.dirty_frees.load(Ordering::Relaxed)
    }

    /// Calls of [`DeviceMemory::synchronize`].
    pub fn synchronizes(&self) -> u64 {
        self.synchronizes.load(Ordering::Relaxed)
    }

    /// Uploads that wrote bytes an earlier upload wrote since the queue last drained (a
    /// [`DeviceMemory::synchronize`] or a [`DeviceMemory::download`]). On a GPU, launches
    /// queued between the two may still read the first upload's bytes, so a table must
    /// never be rewritten before the queue drains.
    pub fn rewrites_before_drain(&self) -> u64 {
        self.rewrites.load(Ordering::Relaxed)
    }

    fn uploaded(&self, addr: u64, bytes: usize) {
        let end = addr + bytes as u64;
        let mut q = self.queued_uploads.lock().expect("the uploads");
        if q.iter().any(|&(a, e)| addr < e && a < end) {
            self.rewrites.fetch_add(1, Ordering::Relaxed);
        }
        q.push((addr, end));
    }

    fn drained(&self) {
        self.queued_uploads.lock().expect("the uploads").clear();
    }

    /// While set, every device call (zeroes, uploads, downloads, copies, ciphers, launches
    /// and waits) fails and does nothing, as on a CUDA context that has failed;
    /// allocation, and host memory the caller writes itself, are untouched.
    pub fn set_failed(&self, failed: bool) {
        self.failed.store(failed, Ordering::Relaxed);
    }
}

/// Host memory standing in for a device's: copies are host copies, the cipher is
/// `eidola_engine::kv_cipher`'s keystream, nothing is captured.
#[derive(Default)]
pub struct HostMemory {
    counters: Arc<HostCounters>,
    capturing: AtomicBool,
}

impl HostMemory {
    pub fn new() -> HostMemory {
        HostMemory::default()
    }

    /// The memory's counters.
    pub fn counters(&self) -> Arc<HostCounters> {
        self.counters.clone()
    }

    /// Refuses a device call while the device is failed ([`HostCounters::set_failed`]).
    pub fn live(&self) -> Result<()> {
        if self.counters.failed.load(Ordering::Relaxed) {
            Err(CudaError::new("the host device is failed"))
        } else if self.capturing.load(Ordering::Relaxed) {
            Err(CudaError::new(
                "a host call that is not recorded, while capturing",
            ))
        } else {
            Ok(())
        }
    }

    /// Refuses every memory call from now until [`Self::end_capture`]: a host device
    /// capturing a graph records its launches and runs nothing else.
    pub fn begin_capture(&self) {
        self.capturing.store(true, Ordering::Relaxed);
    }

    pub fn end_capture(&self) {
        self.capturing.store(false, Ordering::Relaxed);
    }
}

/// A host slice at `addr`.
///
/// # Safety
///
/// `addr .. addr + len · size_of::<T>()` lies inside one live allocation, aligned for
/// `T`, and nothing else holds a reference into it.
pub unsafe fn host_slice<'a, T>(addr: u64, len: usize) -> &'a mut [T] {
    // SAFETY: the caller's range.
    unsafe { std::slice::from_raw_parts_mut(addr as *mut T, len) }
}

/// Host allocations are aligned to this, as device ones are.
const ALIGN: usize = 256;

/// An allocation, counted when it is freed holding anything but zeros.
struct HostBuf(Vec<u8>, Arc<HostCounters>);

impl Drop for HostBuf {
    fn drop(&mut self) {
        if self.0.iter().any(|b| *b != 0) {
            self.1.dirty_frees.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn host_alloc(bytes: usize, counters: &Arc<HostCounters>) -> (u64, Box<dyn Any>) {
    let buf = HostBuf(vec![0u8; bytes + ALIGN], counters.clone());
    let base = buf.0.as_ptr() as usize;
    let addr = base.next_multiple_of(ALIGN);
    (addr as u64, Box::new(buf))
}

impl DeviceMemory for HostMemory {
    fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)> {
        Ok(host_alloc(bytes, &self.counters))
    }

    unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()> {
        self.live()?;
        // SAFETY: the caller's range, for this and every method below.
        unsafe { host_slice::<u8>(addr, bytes).fill(0) };
        Ok(())
    }

    unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()> {
        self.live()?;
        self.counters.uploaded(addr, src.len());
        unsafe { host_slice::<u8>(addr, src.len()).copy_from_slice(src) };
        Ok(())
    }

    unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> Result<()> {
        self.live()?;
        self.counters.drained();
        dst.copy_from_slice(unsafe { host_slice::<u8>(addr, dst.len()) });
        Ok(())
    }

    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.live()?;
        // SAFETY: non-overlapping ranges of live allocations (the caller's).
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes) };
        Ok(())
    }

    unsafe fn cipher(
        &self,
        addr: u64,
        words: u32,
        counter: u32,
        key: &KvKey,
        nonce: &KvNonce,
    ) -> Result<()> {
        self.live()?;
        KvKeystream::with_counter(key, nonce, counter)
            .apply_words(unsafe { host_slice::<u32>(addr, words as usize) });
        Ok(())
    }

    fn alloc_host(&self, bytes: usize) -> Result<(*mut u8, Box<dyn Any>)> {
        let (addr, keep) = host_alloc(bytes, &self.counters);
        Ok((addr as *mut u8, keep))
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.live()?;
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, bytes) };
        Ok(())
    }

    unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.live()?;
        unsafe { std::ptr::copy_nonoverlapping(src, dst as *mut u8, bytes) };
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.counters.synchronizes.fetch_add(1, Ordering::Relaxed);
        self.counters.drained();
        self.live()
    }

    fn capture(&self, _run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn Any>> {
        Err(CudaError::new("the host device captures no graphs"))
    }

    fn replay(&self, _graph: &dyn Any) -> Result<()> {
        Err(CudaError::new("the host device replays no graphs"))
    }

    fn free_memory(&self) -> Result<i64> {
        Ok(0)
    }
}

/// Forwards every [`DeviceMemory`] method of `$t` to its field `$field`; with `graphs`,
/// all but `capture` and `replay`, which go to `$t`'s own `capture_graph` and
/// `replay_graph`.
macro_rules! forward_memory {
    ($t:ty, $field:ident) => {
        $crate::memory::forward_memory!(@impl $t, $field, {
            fn capture(
                &self,
                run: &mut dyn FnMut() -> $crate::Result<()>,
            ) -> $crate::Result<Box<dyn ::std::any::Any>> {
                self.$field.capture(run)
            }
            fn replay(&self, graph: &dyn ::std::any::Any) -> $crate::Result<()> {
                self.$field.replay(graph)
            }
        });
    };
    ($t:ty, $field:ident, graphs) => {
        $crate::memory::forward_memory!(@impl $t, $field, {
            fn capture(
                &self,
                run: &mut dyn FnMut() -> $crate::Result<()>,
            ) -> $crate::Result<Box<dyn ::std::any::Any>> {
                self.capture_graph(run)
            }
            fn replay(&self, graph: &dyn ::std::any::Any) -> $crate::Result<()> {
                self.replay_graph(graph)
            }
        });
    };
    (@impl $t:ty, $field:ident, { $($graphs:tt)* }) => {
        impl $crate::memory::DeviceMemory for $t {
            fn alloc(&self, bytes: usize) -> $crate::Result<(u64, Box<dyn ::std::any::Any>)> {
                self.$field.alloc(bytes)
            }
            unsafe fn zero(&self, addr: u64, bytes: usize) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.zero(addr, bytes) }
            }
            unsafe fn upload(&self, addr: u64, src: &[u8]) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.upload(addr, src) }
            }
            unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.download(addr, dst) }
            }
            unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.copy(dst, src, bytes) }
            }
            unsafe fn cipher(
                &self,
                addr: u64,
                words: u32,
                counter: u32,
                key: &::eidola_engine::secret::KvKey,
                nonce: &::eidola_engine::kv_cipher::KvNonce,
            ) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.cipher(addr, words, counter, key, nonce) }
            }
            unsafe fn cipher_ranges(
                &self,
                ranges: &[$crate::memory::CipherRange<'_>],
            ) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.cipher_ranges(ranges) }
            }
            fn alloc_host(
                &self,
                bytes: usize,
            ) -> $crate::Result<(*mut u8, Box<dyn ::std::any::Any>)> {
                self.$field.alloc_host(bytes)
            }
            unsafe fn copy_to_host(
                &self,
                dst: *mut u8,
                src: u64,
                bytes: usize,
            ) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.copy_to_host(dst, src, bytes) }
            }
            unsafe fn copy_from_host(
                &self,
                dst: u64,
                src: *const u8,
                bytes: usize,
            ) -> $crate::Result<()> {
                // SAFETY: the caller's.
                unsafe { self.$field.copy_from_host(dst, src, bytes) }
            }
            fn synchronize(&self) -> $crate::Result<()> {
                self.$field.synchronize()
            }
            $($graphs)*
            fn free_memory(&self) -> $crate::Result<i64> {
                self.$field.free_memory()
            }
        }
    };
}
pub(crate) use forward_memory;
