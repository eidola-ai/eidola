//! Chunked-forward integration: the adapter's actual bodies on the host, and
//! boundary replay, batching and draft publication on the real GPU kernels.

mod qwen4_common;

use eidola_engine_cuda::deltanet::{DnRecParams, DnSeq};
use eidola_engine_cuda::memory::{DeviceMemory, GpuMemory};
use eidola_engine_cuda::qwen4::gdn::{self, IoParams};
use eidola_engine_cuda::qwen4::gdn_prefill::{COMPACT_CHUNK_BYTES, Input, reference};
use std::any::Any;

const VD: usize = 8;
const VH: usize = 2;
const STATE: usize = VH * 128 * VD;

struct Memory<'a, D: DeviceMemory> {
    dev: &'a D,
    keep: Vec<Box<dyn Any>>,
}
impl<'a, D: DeviceMemory> Memory<'a, D> {
    fn new(dev: &'a D) -> Self {
        Self {
            dev,
            keep: Vec::new(),
        }
    }
    fn alloc(&mut self, bytes: usize) -> u64 {
        let (addr, keep) = self.dev.alloc(bytes.max(256)).unwrap();
        self.keep.push(keep);
        addr
    }
    fn put<T: Copy>(&mut self, values: &[T]) -> u64 {
        let bytes = std::mem::size_of_val(values);
        let addr = self.alloc(bytes);
        // SAFETY: the initialized POD slices used here cover exactly `bytes`.
        unsafe {
            self.dev
                .upload(
                    addr,
                    std::slice::from_raw_parts(values.as_ptr().cast(), bytes),
                )
                .unwrap();
        }
        addr
    }
    fn floats(&self, addr: u64, n: usize) -> Vec<f32> {
        let mut bytes = vec![0; n * 4];
        // SAFETY: callers read an array of the allocation they created.
        unsafe {
            self.dev.download(addr, &mut bytes).unwrap();
        }
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

fn n32(n: usize) -> u32 {
    n.try_into().unwrap()
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn chunked_fast_refuses_nonboundary_blocks_before_allocating() {
    use eidola_engine_cuda::profile::QwenProfile;
    use eidola_engine_cuda::qwen4::executor::StateStrategy;
    let mut cfg = qwen4_common::pair::cuda_config(&qwen4_common::pair::Geometry::plain(3));
    cfg.chunked_prefill = true;
    for block in [0, 4, 8, 16, 32, 96] {
        cfg.block_size = block;
        let err = cfg.configure_profile(QwenProfile::Fast).unwrap_err();
        assert!(err.to_string().contains("multiple of 64"), "{err}");
    }
    for block in [64, 128, 256] {
        cfg.block_size = block;
        cfg.strategy = StateStrategy::Live;
        cfg.configure_profile(QwenProfile::Fast).unwrap();
        assert_eq!(cfg.strategy, StateStrategy::Lagging);
    }
    cfg.block_size = 4;
    cfg.strategy = StateStrategy::Live;
    cfg.configure_profile(QwenProfile::Exact).unwrap();
    assert_eq!(cfg.strategy, StateStrategy::Live);
    assert!(!cfg.chunked_prefill);
}

/// The real inputs vary by absolute position and head, independent of each call.
fn inputs(start: usize, end: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    for pos in start..end {
        for j in 0..128 {
            let x = f32::from(u16::try_from((pos * 17 + j * 13) % 101).unwrap()) - 50.0;
            k.push(x / 400.0);
            q.push(x / 4500.0);
        }
        let norm = k[pos.saturating_sub(start) * 128..]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt();
        for x in &mut k[(pos - start) * 128..] {
            *x /= norm;
        }
        for j in 0..VH * VD {
            v.push(f32::from(u16::try_from((pos * 11 + j * 7) % 31).unwrap()) / 32.0 - 0.5);
        }
    }
    (q, k, v)
}

/// One run beside unrelated rows. Only `host` positions may publish a state;
/// `out_from` preceding positions are replayed context. The latest complete host
/// block is named, including an empty SaveState of the entering boundary.
#[allow(clippy::too_many_arguments)]
fn forward(
    dev: &GpuMemory,
    kernel: &gdn::Forward,
    start: usize,
    end: usize,
    host: usize,
    out_from: usize,
    initial: &[f32],
    peers: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(start % 64, 0);
    let count = end - start;
    let mut mem = Memory::new(dev);
    let (q, k, v) = inputs(start, end);
    let mut qs = q.clone();
    let mut ks = k.clone();
    let mut vs = v.clone();
    for i in 1..peers {
        qs.extend(q.iter().map(|x| -*x));
        ks.extend(&k);
        vs.extend(
            v.iter()
                .map(|x| *x + f32::from(u16::try_from(i).unwrap()) / 8.0),
        );
    }
    let initial = mem.put(initial);
    let saved = mem.put(&vec![-77.0f32; STATE * peers]);
    let output = mem.put(&vec![-99.0f32; count * VH * VD * peers]);
    let boundary = (host / 64) * 64;
    let seqs: Vec<_> = (0..peers)
        .map(|i| DnSeq {
            src: initial,
            first: n32(i * count),
            count: n32(count),
            out_from: n32(out_from),
            writes: u32::from(boundary > 0 || count == 0),
            write_after: [n32(boundary), 0, 0, 0],
            write_dst: [saved + (i * STATE * 4) as u64, 0, 0, 0],
            ..DnSeq::default()
        })
        .collect();
    let rec = DnRecParams {
        seqs: mem.put(&seqs),
        q: mem.put(&qs),
        k: mem.put(&ks),
        v: mem.put(&vs),
        beta: mem.put(&vec![0.75f32; count * VH * peers]),
        out: output,
        seq_count: n32(peers),
        k_heads: 1,
        v_heads: n32(VH),
        k_dim: 128,
        v_dim: n32(VD),
        ..DnRecParams::default()
    };
    let ab = mem.put(&vec![0.0f32; count * VH * 2 * peers]);
    let exp_a_log = mem.put(&[0.01f32, 0.03]);
    let dt_bias = mem.put(&[0.0f32, -0.5]);
    let counts = vec![n32(count); peers];
    let arena = mem.alloc(gdn::bytes_for(&counts));
    let mut carry = 0;
    for b in gdn::batches(&counts) {
        let (dense, _) = gdn::arena(arena, n32(b.runs.len()), b.tokens);
        let p = IoParams {
            rec,
            dense,
            ab,
            exp_a_log,
            dt_bias,
            runs: mem.put(&b.runs),
            carry: if b.start == 0 { 0 } else { carry },
            start: b.start,
            reserved: 0,
        };
        // SAFETY: all arrays are owned by `mem` through the final stream drain.
        unsafe {
            kernel.run(dev.gpu(), &p).unwrap();
        }
        carry = dense.final_state;
    }
    let out = mem.floats(output, count * VH * VD);
    let state = mem.floats(saved, STATE);
    (out, state)
}

#[test]
fn adapter_pads_inputs_and_publishes_only_named_boundaries() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let dev = qwen4_common::pair::host_device(lib.clone());
    let mut mem = Memory::new(&dev);
    let count = 67;
    let (q, k, v) = inputs(0, count);
    let initial = mem.put(&[vec![-88.0f32; 8], vec![0.25f32; STATE]].concat());
    let saved = mem.put(&vec![-77.0f32; STATE + 8]);
    let out = mem.put(&vec![-99.0f32; count * VH * VD]);
    let seqs = [DnSeq {
        src: initial,
        count: n32(count),
        out_from: 63,
        writes: 1,
        write_after: [64, 0, 0, 0],
        write_dst: [saved, 0, 0, 0],
        ..DnSeq::default()
    }];
    let rec = DnRecParams {
        seqs: mem.put(&seqs),
        q: mem.put(&q),
        k: mem.put(&k),
        v: mem.put(&v),
        beta: mem.put(&vec![0.75f32; count * VH]),
        out,
        state_offset: 32,
        seq_count: 1,
        k_heads: 1,
        v_heads: 2,
        k_dim: 128,
        v_dim: n32(VD),
        ..DnRecParams::default()
    };
    let arena = mem.alloc(gdn::arena(0, 1, 128).1);
    let (dense, _) = gdn::arena(arena, 1, 128);
    let p = IoParams {
        rec,
        dense,
        ab: mem.put(&vec![140.0f32; count * VH * 2]),
        exp_a_log: mem.put(&[1.0f32; VH]),
        dt_bias: mem.put(&[0.0f32; VH]),
        runs: mem.put(&[0u32]),
        ..IoParams::default()
    };
    let grid = gdn::grid(&p).unwrap();
    // SAFETY: host adapter functions use the same ABI and live host allocations.
    unsafe {
        qwen4_common::call_host(&lib, "qwen4_gdn_pack", &p, grid[0], 1);
    }
    let g = mem.floats(dense.log_decay, 128 * 32);
    assert_eq!(g[0], -140.0); // Recovering log(alpha) would produce -infinity.
    assert!(g[count * 32..].iter().all(|&x| x == 0.0));
    let packed = mem.floats(dense.k, 128 * 2048);
    assert_eq!(&packed[..128], &k[..128]);
    assert!(packed[128..2048].iter().all(|&x| x == 0.0));
    assert!(packed[count * 2048..].iter().all(|&x| x == 0.0));
    let entering = mem.floats(dense.initial, 32 * 128 * 128);
    assert_eq!(&entering[..VD], &[0.25; VD]);
    assert!(entering[VD..128].iter().all(|&x| x == 0.0));
    assert!(entering[VH * 128 * 128..].iter().all(|&x| x == 0.0));
    // Supply recognizable chunk states/outputs to test publication separately.
    unsafe {
        for h in 0..VH {
            let state = dense.scratch + ((32 + h) * COMPACT_CHUNK_BYTES + 256 + 64 * 64 * 4) as u64;
            for i in 0..128 * 128 {
                *(state as *mut f32).add(i) = 7.0;
            }
        }
        for i in 0..128 * 4096 {
            *(dense.output as *mut f32).add(i) = 9.0;
        }
        qwen4_common::call_host(&lib, "qwen4_gdn_unpack", &p, grid[0], 1);
    }
    assert_eq!(mem.floats(saved, 8), vec![-77.0; 8]);
    assert_eq!(mem.floats(saved + 32, STATE), vec![7.0; STATE]);
    let out = mem.floats(out, count * VH * VD);
    assert!(out[..63 * VH * VD].iter().all(|&x| x == -99.0));
    assert!(out[63 * VH * VD..].iter().all(|&x| x == 9.0));
}

#[test]
fn chunked_boundary_replay_on_the_device() {
    use eidola_engine_cuda::{ImageSource, KernelModule};
    let Some(setup) = qwen4_common::setup("chunked_boundary_replay_on_the_device") else {
        return;
    };
    let dev = GpuMemory::new(setup.gpu, &setup.dir).unwrap();
    for arch in setup.archs {
        let source = ImageSource::Cubin(arch);
        let io = KernelModule::load_from(dev.gpu(), &setup.dir, gdn::IMAGE, source).unwrap();
        let compute = KernelModule::load_from(
            dev.gpu(),
            &setup.dir,
            eidola_engine_cuda::qwen4::gdn_prefill::IMAGE,
            source,
        )
        .unwrap();
        let kernel = gdn::Forward::from_modules(&io, &compute).unwrap();
        device_boundary_cases(&dev, &kernel);
        eprintln!("ok      chunked boundary replay {arch:?}");
    }
}

fn device_boundary_cases(dev: &GpuMemory, kernel: &gdn::Forward) {
    let zero = vec![0.0; STATE];
    let (full, state128) = forward(dev, kernel, 0, 192, 128, 0, &zero, 1);
    let (_, state64) = forward(dev, kernel, 0, 192, 64, 0, &zero, 1);
    for end in [1, 7, 31, 63, 64, 65, 67, 127, 128, 129, 191] {
        let (prefix, state) = forward(dev, kernel, 0, end, end, 0, &zero, 1);
        assert_eq!(
            bits(&prefix),
            bits(&full[..end * VH * VD]),
            "open chunk at {end}"
        );
        if end >= 64 {
            let expected = if end < 128 { &state64 } else { &state128 };
            assert_eq!(bits(&state), bits(expected), "snapshot at {end}");
        }
    }
    for peers in [7, 8, 9] {
        let (batched, state) = forward(dev, kernel, 0, 129, 129, 0, &zero, peers);
        assert_eq!(
            bits(&batched),
            bits(&full[..129 * VH * VD]),
            "batch {peers}"
        );
        assert_eq!(bits(&state), bits(&state128), "batch {peers} snapshot");
    }
    for boundary in [64, 128] {
        let (_, state) = forward(dev, kernel, 0, boundary, boundary, 0, &zero, 1);
        let (resumed, _) = forward(dev, kernel, boundary, 192, 192 - boundary, 0, &state, 1);
        assert_eq!(
            bits(&resumed),
            bits(&full[boundary * VH * VD..]),
            "prefix hit {boundary}"
        );
        // A serialized host-tier round trip preserves the exact boundary image.
        let restored: Vec<f32> = state
            .iter()
            .map(|x| f32::from_le_bytes(x.to_le_bytes()))
            .collect();
        let (continuation, _) = forward(dev, kernel, boundary, boundary + 17, 17, 13, &restored, 1);
        assert_eq!(
            bits(&continuation[13 * VH * VD..]),
            bits(&full[(boundary + 13) * VH * VD..(boundary + 17) * VH * VD])
        );
    }
    let (verify, untouched) = forward(dev, kernel, 0, 67, 61, 61, &zero, 1);
    assert_eq!(untouched, vec![-77.0; STATE], "drafts published a state");
    assert_eq!(
        bits(&verify[61 * VH * VD..]),
        bits(&full[61 * VH * VD..67 * VH * VD])
    );
    let (accepted, saved) = forward(dev, kernel, 0, 65, 65, 61, &zero, 1);
    assert_eq!(
        bits(&accepted[61 * VH * VD..]),
        bits(&verify[61 * VH * VD..65 * VH * VD])
    );
    let (no_outputs, released) = forward(dev, kernel, 0, 64, 64, 64, &zero, 1);
    assert!(no_outputs.iter().all(|&x| x == -99.0));
    assert_eq!(
        bits(&released),
        bits(&saved),
        "SaveState after accepted drafts"
    );
    let (_, copied) = forward(dev, kernel, 64, 64, 0, 0, &released, 1);
    assert_eq!(bits(&copied), bits(&released), "empty SaveState");
    let (long, saved) = forward(dev, kernel, 0, 2051, 2051, 0, &zero, 1);
    let (_, state) = forward(dev, kernel, 0, 2048, 2048, 0, &zero, 1);
    assert_eq!(bits(&saved), bits(&state), "tile boundary snapshot");
    let (tail, _) = forward(dev, kernel, 2048, 2051, 3, 0, &state, 1);
    assert_eq!(
        bits(&tail),
        bits(&long[2048 * VH * VD..]),
        "bounded tile carry"
    );
}

#[test]
fn cpu_chunk_arithmetic_is_independent_of_every_step_split() {
    const D: usize = 8;
    const N: usize = 192;
    let q: Vec<_> = (0..N * D)
        .map(|i| f32::from(u16::try_from(i % 19).unwrap()) / 128.0)
        .collect();
    let k: Vec<_> = q.iter().map(|x| x * 2.0).collect();
    let v: Vec<_> = q.iter().map(|x| x - 0.1).collect();
    let beta = vec![0.75; N];
    let g: Vec<_> = (0..N)
        .map(|i| -0.01 * f32::from(u16::try_from(1 + i % 7).unwrap()))
        .collect();
    let eval = |start: usize, end: usize, state: &[f32]| {
        let n = (end - start).next_multiple_of(64);
        let pad = |values: &[f32], width: usize| {
            let mut p = values[start * width..end * width].to_vec();
            p.resize(n * width, 0.0);
            p
        };
        reference(
            &Input {
                dim: D,
                q: &pad(&q, D),
                k: &pad(&k, D),
                v: &pad(&v, D),
                beta: &pad(&beta, 1),
                g: &pad(&g, 1),
            },
            state,
            3,
        )
    };
    let zero = vec![0.0; D * D];
    let full = eval(0, N, &zero);
    for split in 1..N {
        let base = split / 64 * 64;
        let state = if base == 0 {
            zero.clone()
        } else {
            eval(0, base, &zero).1
        };
        let first = eval(0, split, &zero);
        let resumed = eval(base, N, &state);
        assert_eq!(
            bits(&first.0[..split * D]),
            bits(&full.0[..split * D]),
            "prefix {split}"
        );
        assert_eq!(
            bits(&resumed.0[(split - base) * D..]),
            bits(&full.0[split * D..]),
            "tail replay {split}"
        );
        assert_eq!(bits(&resumed.1), bits(&full.1), "boundary state {split}");
    }
}
