//! What a Qwen-family executor needs of a device besides its kernels: memory, copies,
//! the idle-KV cipher, the host tier, graphs ([`DeviceMemory`]), and the two places it
//! runs: one GPU ([`GpuMemory`]) and host memory ([`HostMemory`], the tests' device,
//! where each kernel launch is a host function). An address is a `u64`: a device
//! address, or on the host a pointer.
//!
//! An executor's device is [`DeviceMemory`] together with its kernel families' trait;
//! each device keeps one [`GpuMemory`] or [`HostMemory`] and delegates to it.

use std::any::Any;
use std::collections::BTreeMap;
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
    /// Starts or stops the idle clock ([`IdleTimes`]), dropping what it timed.
    fn set_idle_clock(&self, on: bool) -> Result<()> {
        let _ = on;
        Ok(())
    }
    /// Opens an idle interval of kind `kind` (below [`IDLE_KINDS`]), closing any open
    /// one: the host starts work that queues nothing. The interval ends at
    /// [`DeviceMemory::idle_to`] or at the next call that queues device work, whichever
    /// comes first; the device's time from reaching the interval's start to reaching its
    /// end is time it waited on the host. Nothing when the clock is off.
    fn idle_from(&self, kind: usize) {
        let _ = kind;
    }
    /// Closes the open idle interval, if any: the host queues device work next.
    fn idle_to(&self) {}
    /// The idle clock's totals over every interval the device has passed the end of.
    fn idle_times(&self) -> IdleTimes {
        IdleTimes::default()
    }
}

/// The kinds of idle interval an [`IdleTimes`] keeps apart.
pub const IDLE_KINDS: usize = 8;

/// What the idle clock measured: by kind, the device's idle nanoseconds and the
/// intervals they came from; and, on the host device (which checks it), the launches
/// queued inside an open interval (each a timing fault: on a GPU its interval's time
/// would hold device work).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IdleTimes {
    pub ns: [u64; IDLE_KINDS],
    pub intervals: [u64; IDLE_KINDS],
    pub faults: u64,
}

/// A GPU's idle clock: events recorded at each interval's ends, timed once the device
/// passes them.
#[derive(Default)]
struct IdleClock {
    spare: Vec<cudarc::driver::CudaEvent>,
    open: Option<(cudarc::driver::CudaEvent, usize)>,
    pending:
        std::collections::VecDeque<(cudarc::driver::CudaEvent, cudarc::driver::CudaEvent, usize)>,
    times: IdleTimes,
}

impl IdleClock {
    fn event(&mut self, gpu: &Gpu) -> Option<cudarc::driver::CudaEvent> {
        let e = match self.spare.pop() {
            Some(e) => e,
            None => gpu
                .context()
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .ok()?,
        };
        e.record(gpu.stream()).ok()?;
        Some(e)
    }

    /// Times the intervals whose end the device has passed, in order.
    fn harvest(&mut self) {
        while let Some((_, end, _)) = self.pending.front() {
            if !end.is_complete() {
                break;
            }
            let (start, end, kind) = self.pending.pop_front().expect("an interval");
            if let Ok(ms) = start.elapsed_ms(&end) {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ns = (f64::from(ms.max(0.0)) * 1e6) as u64;
                self.times.ns[kind] += ns;
                self.times.intervals[kind] += 1;
            }
            self.spare.push(start);
            self.spare.push(end);
        }
    }

    fn close(&mut self, gpu: &Gpu) {
        if let Some((start, kind)) = self.open.take() {
            match self.event(gpu) {
                Some(end) => self.pending.push_back((start, end, kind)),
                None => self.spare.push(start),
            }
        }
    }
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
    /// The idle clock, while on.
    clock: Mutex<Option<IdleClock>>,
}

impl GpuMemory {
    /// `gpu`'s memory, with the cipher image of `dir` loaded and verified.
    pub fn new(gpu: Gpu, dir: &KernelDir) -> Result<GpuMemory> {
        let cipher = KvCipher::load(&gpu, dir)?;
        Ok(GpuMemory {
            gpu,
            cipher: Mutex::new(cipher),
            clock: Mutex::new(None),
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn bind(&self) -> Result<()> {
        self.gpu.context().bind_to_thread()?;
        Ok(())
    }

    /// Binds the context and ends any open idle interval: the caller queues work next.
    fn queue(&self) -> Result<()> {
        self.bind()?;
        self.idle_to();
        Ok(())
    }
}

impl DeviceMemory for GpuMemory {
    fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)> {
        self.idle_to();
        let s = self.gpu.stream();
        let buf = s.alloc_zeros::<u64>(bytes.div_ceil(8))?;
        Ok((dptr(&buf, s), Box::new(buf)))
    }

    unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()> {
        self.queue()?;
        // SAFETY: the caller's range.
        unsafe { sys::cuMemsetD8Async(addr, 0, bytes, self.gpu.stream().cu_stream()) }.result()?;
        Ok(())
    }

    unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()> {
        self.queue()?;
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
        self.queue()?;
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
        self.queue()?;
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
        self.idle_to();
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
        self.idle_to();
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
        self.queue()?;
        // SAFETY: the caller's ranges.
        unsafe { sys::cuMemcpyDtoHAsync_v2(dst.cast(), src, bytes, self.gpu.stream().cu_stream()) }
            .result()?;
        Ok(())
    }

    unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.queue()?;
        // SAFETY: the caller's ranges.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.cast(), bytes, self.gpu.stream().cu_stream()) }
            .result()?;
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.gpu.synchronize()
    }

    fn capture(&self, run: &mut dyn FnMut() -> Result<()>) -> Result<Box<dyn Any>> {
        self.queue()?;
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
        self.queue()?;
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

    fn set_idle_clock(&self, on: bool) -> Result<()> {
        self.bind()?;
        let mut c = self
            .clock
            .lock()
            .map_err(|_| CudaError::new("clock lock"))?;
        *c = on.then(IdleClock::default);
        Ok(())
    }

    fn idle_from(&self, kind: usize) {
        if let Ok(mut c) = self.clock.lock()
            && let Some(c) = c.as_mut()
        {
            c.close(&self.gpu);
            c.harvest();
            if let Some(start) = c.event(&self.gpu) {
                c.open = Some((start, kind.min(IDLE_KINDS - 1)));
            }
        }
    }

    fn idle_to(&self) {
        if let Ok(mut c) = self.clock.lock()
            && let Some(c) = c.as_mut()
        {
            c.close(&self.gpu);
        }
    }

    fn idle_times(&self) -> IdleTimes {
        match self.clock.lock() {
            Ok(mut c) => c.as_mut().map_or_else(IdleTimes::default, |c| {
                c.harvest();
                c.times
            }),
            Err(_) => IdleTimes::default(),
        }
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
    /// The idle clock's totals ([`DeviceMemory::idle_times`]).
    idle: Mutex<IdleTimes>,
    /// Every live allocation, device and host tier alike, in the order they were made:
    /// its number, address and bytes.
    live: Mutex<BTreeMap<u64, (u64, usize)>>,
    allocations: AtomicU64,
}

impl HostCounters {
    /// Allocations (device and host tier alike) freed while holding a byte that was not
    /// zero.
    pub fn dirty_frees(&self) -> u64 {
        self.dirty_frees.load(Ordering::Relaxed)
    }

    /// The contents of every live allocation (device and host tier alike) holding a byte
    /// that is not zero, in the order they were made.
    ///
    /// # Safety
    ///
    /// Nothing may write the device's memory or its host tier meanwhile: no call of the
    /// device or of its executor runs on another thread.
    pub unsafe fn held(&self) -> Vec<Vec<u8>> {
        let live = self.live.lock().expect("the allocations");
        live.values()
            // SAFETY: a live allocation's own bytes, which leave the map before they are
            // freed, and which nothing writes meanwhile (the caller's contract).
            .map(|&(addr, bytes)| unsafe {
                std::slice::from_raw_parts(addr as *const u8, bytes).to_vec()
            })
            .filter(|b| b.iter().any(|b| *b != 0))
            .collect()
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

    /// What the idle clock timed, and the launches it saw inside an open interval.
    pub fn idle_times(&self) -> IdleTimes {
        *self.idle.lock().expect("the idle times")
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
    /// The idle clock, while on (its totals in the counters): the open interval's start
    /// and kind. Each call runs at once, so an interval's idle time is its host time; a
    /// launch inside an open interval is a fault.
    clock: Mutex<Option<Option<(std::time::Instant, usize)>>>,
}

impl HostMemory {
    pub fn new() -> HostMemory {
        HostMemory::default()
    }

    /// The memory's counters.
    pub fn counters(&self) -> Arc<HostCounters> {
        self.counters.clone()
    }

    /// Refuses a device call while the device is failed ([`HostCounters::set_failed`]);
    /// with an idle interval open, counts the call (a launch: every memory call closes
    /// the interval first) as the clock's fault.
    pub fn live(&self) -> Result<()> {
        if let Ok(c) = self.clock.lock()
            && let Some(Some(_)) = *c
        {
            self.counters.idle.lock().expect("the idle times").faults += 1;
        }
        self.usable()
    }

    /// Ends any open idle interval, then [`Self::live`]: a memory call that queues work.
    fn queued(&self) -> Result<()> {
        self.idle_to();
        self.live()
    }

    fn usable(&self) -> Result<()> {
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
struct HostBuf {
    buf: Vec<u8>,
    number: u64,
    counters: Arc<HostCounters>,
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        let live = self.counters.live.lock();
        live.expect("the allocations").remove(&self.number);
        if self.buf.iter().any(|b| *b != 0) {
            self.counters.dirty_frees.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn host_alloc(bytes: usize, counters: &Arc<HostCounters>) -> (u64, Box<dyn Any>) {
    let buf = HostBuf {
        buf: vec![0u8; bytes + ALIGN],
        number: counters.allocations.fetch_add(1, Ordering::Relaxed),
        counters: counters.clone(),
    };
    let addr = (buf.buf.as_ptr() as usize).next_multiple_of(ALIGN) as u64;
    let mut live = counters.live.lock().expect("the allocations");
    live.insert(buf.number, (addr, bytes));
    (addr, Box::new(buf))
}

impl DeviceMemory for HostMemory {
    fn alloc(&self, bytes: usize) -> Result<(u64, Box<dyn Any>)> {
        Ok(host_alloc(bytes, &self.counters))
    }

    unsafe fn zero(&self, addr: u64, bytes: usize) -> Result<()> {
        self.queued()?;
        // SAFETY: the caller's range, for this and every method below.
        unsafe { host_slice::<u8>(addr, bytes).fill(0) };
        Ok(())
    }

    unsafe fn upload(&self, addr: u64, src: &[u8]) -> Result<()> {
        self.queued()?;
        self.counters.uploaded(addr, src.len());
        unsafe { host_slice::<u8>(addr, src.len()).copy_from_slice(src) };
        Ok(())
    }

    unsafe fn download(&self, addr: u64, dst: &mut [u8]) -> Result<()> {
        self.queued()?;
        self.counters.drained();
        dst.copy_from_slice(unsafe { host_slice::<u8>(addr, dst.len()) });
        Ok(())
    }

    unsafe fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        self.queued()?;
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
        self.queued()?;
        KvKeystream::with_counter(key, nonce, counter)
            .apply_words(unsafe { host_slice::<u32>(addr, words as usize) });
        Ok(())
    }

    fn alloc_host(&self, bytes: usize) -> Result<(*mut u8, Box<dyn Any>)> {
        let (addr, keep) = host_alloc(bytes, &self.counters);
        Ok((addr as *mut u8, keep))
    }

    unsafe fn copy_to_host(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        self.queued()?;
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, bytes) };
        Ok(())
    }

    unsafe fn copy_from_host(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        self.queued()?;
        self.counters.uploaded(dst, bytes);
        unsafe { std::ptr::copy_nonoverlapping(src, dst as *mut u8, bytes) };
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        self.counters.synchronizes.fetch_add(1, Ordering::Relaxed);
        self.counters.drained();
        self.usable()
    }

    fn set_idle_clock(&self, on: bool) -> Result<()> {
        *self
            .clock
            .lock()
            .map_err(|_| CudaError::new("clock lock"))? = on.then_some(None);
        *self.counters.idle.lock().expect("the idle times") = IdleTimes::default();
        Ok(())
    }

    fn idle_from(&self, kind: usize) {
        self.idle_to();
        if let Ok(mut c) = self.clock.lock()
            && let Some(open) = c.as_mut()
        {
            *open = Some((std::time::Instant::now(), kind.min(IDLE_KINDS - 1)));
        }
    }

    fn idle_to(&self) {
        if let Ok(mut c) = self.clock.lock()
            && let Some(open) = c.as_mut()
            && let Some((at, kind)) = open.take()
        {
            let ns = u64::try_from(at.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let mut t = self.counters.idle.lock().expect("the idle times");
            t.ns[kind] = t.ns[kind].saturating_add(ns);
            t.intervals[kind] += 1;
        }
    }

    fn idle_times(&self) -> IdleTimes {
        self.counters.idle_times()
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
                self.$field.idle_to();
                self.capture_graph(run)
            }
            fn replay(&self, graph: &dyn ::std::any::Any) -> $crate::Result<()> {
                self.$field.idle_to();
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
            fn set_idle_clock(&self, on: bool) -> $crate::Result<()> {
                self.$field.set_idle_clock(on)
            }
            fn idle_from(&self, kind: usize) {
                self.$field.idle_from(kind)
            }
            fn idle_to(&self) {
                self.$field.idle_to()
            }
            fn idle_times(&self) -> $crate::memory::IdleTimes {
                self.$field.idle_times()
            }
        }
    };
}
pub(crate) use forward_memory;
