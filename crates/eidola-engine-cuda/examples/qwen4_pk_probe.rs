//! What a persistent decode kernel's handoffs cost on this GPU: the `qwen4_pk_probe`
//! image's entries, one JSON line a case.
//!
//! ```text
//! qwen4_pk_probe <kernel dir> [--quick]
//! ```
//!
//! - `pk_pingpong`: block 0 and one partner block (1, half the SMs, the last) bounce a
//!   counter, a release store and an acquire load each way; `one_way_ns` is half a round
//!   trip, with each block's SM (`sm_a`, `sm_b`), polling flat out and with a 32 ns
//!   back-off (`backoff_ns`).
//! - `pk_stages`: one persistent launch of a block an SM running dependent stages
//!   through one counter: `producers` blocks do each stage's work and signal, every block
//!   waits for them before its next stage. Work: none (`k` 0: one block's handoff to all,
//!   or a barrier of all), or a square BF16 GEMV 2,048 wide (8 MB of weight a stage, from
//!   a 320 MB pool, so every stage reads memory; `roofline_us` its read at 6.5 TB/s),
//!   its rows over the producers, with or without each producer prefetching its next
//!   rows into the cache before it waits (`prefetch`). `ns_per_stage` from the kernel's
//!   own clock, `wall_us_per_stage` around the launch.
//! - `pk_launches`: the same stages as a captured graph of one launch each, each a
//!   programmatic dependent launch waiting on the one before (as the executor's
//!   kernels do), replayed; `us_per_stage` of the replays' wall.
//!
//! Every wait in the probe gives up after a bound and sets a status bit: the probe then
//! fails, naming the case, rather than hang the device.

use std::ffi::c_void;
use std::time::Instant;

use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::module::bound_params;
use eidola_engine_cuda::{Gpu, Kernel, KernelDir, KernelModule};

const IMAGE: &str = "qwen4_pk_probe";
/// The GEMV's width.
const K: u32 = 2048;
/// Weight copies in the pool: 40 of 8 MB.
const COPIES: u32 = 40;
/// Polls a wait makes before it gives up (seconds at the slowest poll).
const SPIN_LIMIT: u64 = 1 << 24;

/// `PkParams` of `csrc/qwen4_pk_probe.cu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct PkParams {
    counter: u64,
    status: u64,
    out: u64,
    w: u64,
    x: u64,
    stages: u32,
    producers: u32,
    k: u32,
    copies: u32,
    prefetch: u32,
    backoff_ns: u32,
    partner: u32,
    stage: u32,
    spin_limit: u64,
}

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

struct Probe {
    mem: GpuMemory,
    keep: Vec<Box<dyn std::any::Any>>,
    pingpong: Kernel,
    stages: Kernel,
    stage: Kernel,
    sms: u32,
    base: PkParams,
}

impl Probe {
    fn alloc(&mut self, bytes: usize) -> u64 {
        let (a, k) = self.mem.alloc(bytes).unwrap_or_else(|e| fail(e));
        self.keep.push(k);
        // SAFETY: the allocation just made.
        unsafe { self.mem.zero(a, bytes) }.unwrap_or_else(|e| fail(e));
        a
    }

    /// `bytes` of small positive BF16 values.
    fn noise(&mut self, bytes: usize, seed: u64) -> u64 {
        let a = self.alloc(bytes);
        let mut s = seed;
        let piece: Vec<u8> = (0..bytes.min(8 << 20))
            .map(|i| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // Low bytes any value, high bytes a small exponent.
                if i % 2 == 0 {
                    u8::try_from(s >> 56).unwrap_or(0)
                } else {
                    0x3c
                }
            })
            .collect();
        let mut at = 0;
        while at < bytes {
            let n = piece.len().min(bytes - at);
            // SAFETY: inside the allocation.
            unsafe { self.mem.upload(a + at as u64, &piece[..n]) }.unwrap_or_else(|e| fail(e));
            at += n;
        }
        a
    }

    fn words(&self, addr: u64, n: usize) -> Vec<u64> {
        let mut b = vec![0u8; n * 8];
        // SAFETY: the caller's live range.
        unsafe { self.mem.download(addr, &mut b) }.unwrap_or_else(|e| fail(e));
        b.chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
            .collect()
    }

    /// One launch of a persistent entry over every SM, its counter, status and times
    /// zeroed first: block 0's nanoseconds, the blocks' SMs and the launch's wall.
    fn persistent(&self, k: &Kernel, p: PkParams, case: &str) -> (u64, Vec<u64>, f64) {
        let mem = &self.mem;
        // SAFETY: the probe's own words.
        unsafe {
            mem.zero(p.counter, 4).unwrap_or_else(|e| fail(e));
            mem.zero(p.status, 4).unwrap_or_else(|e| fail(e));
            mem.zero(p.out, 8 * (2 + self.sms as usize))
                .unwrap_or_else(|e| fail(e));
        }
        mem.synchronize().unwrap_or_else(|e| fail(e));
        let mut value = p;
        let mut args = [(&raw mut value).cast::<c_void>()];
        let t = Instant::now();
        // SAFETY: the entry takes a `PkParams` by value (bound below); every address in
        // it is a live allocation of the sizes the probe documents.
        unsafe { k.launch(mem.gpu().stream(), [self.sms, 1, 1], &mut args) }
            .unwrap_or_else(|e| fail(e));
        mem.synchronize().unwrap_or_else(|e| fail(e));
        let wall = t.elapsed().as_secs_f64();
        let mut st = [0u8; 4];
        // SAFETY: the status word.
        unsafe { mem.download(p.status, &mut st) }.unwrap_or_else(|e| fail(e));
        if st != [0; 4] {
            fail(format!("{case}: a wait gave up (status {st:?})"));
        }
        let out = self.words(p.out, 2 + self.sms as usize);
        if out[1] <= out[0] {
            fail(format!("{case}: no time recorded"));
        }
        (out[1] - out[0], out[2..].to_vec(), wall)
    }

    /// `stages` launches of the one-stage entry over `producers` blocks, each dependent
    /// on the one before, captured once and replayed `it` times: microseconds a stage.
    fn launches(&self, p: PkParams, it: u32) -> f64 {
        let mem = &self.mem;
        let mut chain = || -> eidola_engine_cuda::Result<()> {
            for s in 0..p.stages {
                let mut value = PkParams { stage: s, ..p };
                let mut args = [(&raw mut value).cast::<c_void>()];
                // SAFETY: as `persistent`'s; the entry waits on the grid before it.
                unsafe {
                    self.stage.launch_dependent(
                        mem.gpu().stream(),
                        [p.producers, 1, 1],
                        &mut args,
                    )?;
                }
            }
            Ok(())
        };
        let graph = mem.capture(&mut chain).unwrap_or_else(|e| fail(e));
        mem.replay(graph.as_ref()).unwrap_or_else(|e| fail(e));
        mem.synchronize().unwrap_or_else(|e| fail(e));
        let t = Instant::now();
        for _ in 0..it {
            mem.replay(graph.as_ref()).unwrap_or_else(|e| fail(e));
        }
        mem.synchronize().unwrap_or_else(|e| fail(e));
        t.elapsed().as_secs_f64() * 1e6 / f64::from(it) / f64::from(p.stages)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .unwrap_or_else(|| fail("usage: qwen4_pk_probe <kernel dir> [--quick]"));
    let quick = args.iter().any(|a| a == "--quick");
    let dir = KernelDir::new(dir);
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let sms = gpu.info().sm_count;
    let m = KernelModule::load(&gpu, &dir, IMAGE).unwrap_or_else(|e| fail(e));
    let bind =
        |symbol: &str| bound_params::<PkParams>(&m, IMAGE, symbol).unwrap_or_else(|e| fail(e));
    let (pingpong, stages, stage) = (
        bind("eidola_qwen4_pk_pingpong"),
        bind("eidola_qwen4_pk_stages"),
        bind("eidola_qwen4_pk_stage"),
    );
    let mem = GpuMemory::new(gpu, &dir).unwrap_or_else(|e| fail(e));
    let mut probe = Probe {
        mem,
        keep: Vec::new(),
        pingpong,
        stages,
        stage,
        sms,
        base: PkParams::default(),
    };
    let w_bytes = (K * K * 2) as usize;
    probe.base = PkParams {
        counter: probe.alloc(4),
        status: probe.alloc(4),
        out: probe.alloc(8 * (2 + sms as usize)),
        w: probe.noise(w_bytes * COPIES as usize, 1),
        x: probe.noise(2 * K as usize * 4, 2),
        copies: COPIES,
        spin_limit: SPIN_LIMIT,
        ..PkParams::default()
    };
    let base = probe.base;
    let (round_trips, n_stages, it) = if quick {
        (1000, 100, 3)
    } else {
        (10_000, 1000, 20)
    };

    for backoff_ns in [0u32, 32] {
        for partner in [1, sms / 2, sms - 1] {
            let p = PkParams {
                stages: round_trips,
                partner,
                backoff_ns,
                ..base
            };
            let (ns, smid, _) = probe.persistent(&probe.pingpong, p, "pingpong");
            println!(
                "{{\"bench\":\"pk_pingpong\",\"sms\":{sms},\"partner\":{partner},\"sm_a\":{},\"sm_b\":{},\"backoff_ns\":{backoff_ns},\"round_trips\":{round_trips},\"one_way_ns\":{:.1}}}",
                smid[0],
                smid[partner as usize],
                ns as f64 / f64::from(2 * round_trips)
            );
        }
    }

    let roofline_us = w_bytes as f64 / 6.5e6;
    let cases: Vec<(u32, u32, u32, u32)> = vec![
        // (producers, k, prefetch, back-off)
        (1, 0, 0, 0),
        (sms, 0, 0, 0),
        (sms, 0, 0, 64),
        (16, K, 0, 0),
        (16, K, 1, 0),
        (sms, K, 0, 0),
        (sms, K, 1, 0),
    ];
    for (producers, k, prefetch, backoff_ns) in cases {
        let p = PkParams {
            stages: n_stages,
            producers,
            k,
            prefetch,
            backoff_ns,
            ..base
        };
        let case = format!(
            "\"producers\":{producers},\"k\":{k},\"prefetch\":{},\"backoff_ns\":{backoff_ns},\"stages\":{n_stages}",
            prefetch != 0
        );
        let (ns, smid, wall) = probe.persistent(&probe.stages, p, "stages");
        let mut distinct = smid.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let roof = if k == 0 { 0.0 } else { roofline_us };
        println!(
            "{{\"bench\":\"pk_stages\",\"sms\":{sms},{case},\"distinct_sms\":{},\"ns_per_stage\":{:.1},\"wall_us_per_stage\":{:.3},\"roofline_us\":{roof:.2}}}",
            distinct.len(),
            ns as f64 / f64::from(n_stages),
            wall * 1e6 / f64::from(n_stages)
        );
        if backoff_ns == 0 {
            let us = probe.launches(p, it);
            println!(
                "{{\"bench\":\"pk_launches\",\"sms\":{sms},{case},\"us_per_stage\":{us:.3},\"roofline_us\":{roof:.2}}}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PkParams;
    use std::mem::{offset_of, size_of};

    /// The layout `csrc/qwen4_pk_probe.cu` asserts (80 bytes).
    #[test]
    fn params_match_the_kernel() {
        assert_eq!(size_of::<PkParams>(), 80);
        assert_eq!(offset_of!(PkParams, x), 32);
        assert_eq!(offset_of!(PkParams, stages), 40);
        assert_eq!(offset_of!(PkParams, stage), 68);
        assert_eq!(offset_of!(PkParams, spin_limit), 72);
    }
}
