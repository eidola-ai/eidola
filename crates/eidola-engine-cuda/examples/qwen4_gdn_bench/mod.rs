//! Measurement harness for the standalone GDN forward; inputs and the initial
//! state are immutable so graph replays measure the same problem every time.

use super::{
    Arena, DnRecParams, DnSeq, Gpu, GpuMemory, KernelDir, Qwen4DnRec, bytes_of, fail, w32,
};
use cudarc::driver::sys;
use eidola_engine_cuda::memory::DeviceMemory;
use eidola_engine_cuda::qwen4::gdn_prefill::{self as gdn, DIM, Input, Params, Prefill, Variant};

fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    f32::from(u16::try_from(*seed >> 16).unwrap()) / 32768.0 - 1.0
}

fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

struct Inputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    g: Vec<f32>,
    initial: Vec<f32>,
}

struct HeadInputs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    g: Vec<f32>,
}

impl Inputs {
    fn new(sequences: usize, tokens: usize) -> Self {
        let rows = sequences * tokens;
        let mut q = vec![0.0; rows * 16 * DIM];
        let mut k = q.clone();
        let mut v = vec![0.0; rows * 32 * DIM];
        let mut beta = vec![0.0; rows * 32];
        let mut g = beta.clone();
        let mut seed = 123;
        for r in 0..rows {
            for h in 0..16 {
                let at = (r * 16 + h) * DIM;
                for d in 0..DIM {
                    q[at + d] = random(&mut seed);
                    k[at + d] = if h == 1 {
                        1.0 + random(&mut seed) * 0.001
                    } else {
                        random(&mut seed)
                    };
                }
                for (a, scale) in [(&mut q, 1.0 / 128.0f32.sqrt()), (&mut k, 1.0)] {
                    let row = &mut a[at..at + DIM];
                    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in row {
                        *x = (*x / norm) * scale;
                    }
                }
            }
            for h in 0..32 {
                g[r * 32 + h] = match h % 8 {
                    0 => 0.0,
                    1 => -30.0,
                    _ => -0.001 - (random(&mut seed) + 1.0) * 0.03,
                };
                beta[r * 32 + h] = bf16(if h % 8 == 0 {
                    0.99
                } else {
                    0.5 + 0.49 * random(&mut seed)
                });
                for d in 0..DIM {
                    v[(r * 32 + h) * DIM + d] = bf16(random(&mut seed));
                }
            }
        }
        // Separate seed makes the first sequence's state independent of batch size.
        seed = 17;
        let initial = (0..sequences * 32 * DIM * DIM)
            .map(|_| random(&mut seed) * 0.01)
            .collect();
        Self {
            q,
            k,
            v,
            beta,
            g,
            initial,
        }
    }

    fn head(&self, tokens: usize, h: usize) -> HeadInputs {
        let take = |x: &[f32], heads: usize, head: usize| {
            (0..tokens)
                .flat_map(|r| {
                    x[(r * heads + head) * DIM..(r * heads + head + 1) * DIM]
                        .iter()
                        .copied()
                })
                .collect()
        };
        HeadInputs {
            q: take(&self.q, 16, h / 2),
            k: take(&self.k, 16, h / 2),
            v: take(&self.v, 32, h),
            beta: (0..tokens).map(|r| self.beta[r * 32 + h]).collect(),
            g: (0..tokens).map(|r| self.g[r * 32 + h]).collect(),
        }
    }
}

fn download(mem: &GpuMemory, ptr: u64, count: usize) -> Vec<f32> {
    let mut bytes = vec![0; count * 4];
    // SAFETY: the caller supplies a benchmark allocation of count f32 words.
    unsafe { mem.download(ptr, &mut bytes) }.unwrap_or_else(|e| fail(e));
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn errors(a: &[f32], b: &[f32]) -> (f32, f64) {
    assert_eq!(a.len(), b.len());
    let (mut max, mut squared, mut norm) = (0.0f32, 0.0f64, 0.0f64);
    for (&a, &b) in a.iter().zip(b) {
        if !a.is_finite() || !b.is_finite() {
            fail("nonfinite GDN result");
        }
        max = max.max((a - b).abs());
        squared += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(b).powi(2);
    }
    (max, (squared / norm.max(1e-30)).sqrt())
}

/// Events bracket a graph of identical forwards (two for the largest shapes,
/// eight otherwise). At most nine samples and about 200 ms per timing keep the
/// full variant matrix bounded; at least three samples are always collected.
/// Median and minimum are device microseconds per forward; no uploads or
/// allocations are captured. This also avoids host enqueue gaps in stage timings.
fn timing(mem: &GpuMemory, iters: u32, repeats: u32, f: &mut dyn FnMut()) -> (f64, f64) {
    f();
    mem.synchronize().unwrap_or_else(|e| fail(e));
    let mut chain = || {
        for _ in 0..repeats {
            f();
        }
        Ok(())
    };
    let graph = mem.capture(&mut chain).unwrap_or_else(|e| fail(e));
    let gpu = mem.gpu();
    gpu.context().bind_to_thread().unwrap_or_else(|e| fail(e));
    let start = gpu
        .context()
        .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
        .unwrap_or_else(|e| fail(e));
    let end = gpu
        .context()
        .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
        .unwrap_or_else(|e| fail(e));
    let mut samples = Vec::new();
    let started = std::time::Instant::now();
    for sample in 0..iters.clamp(3, 9) {
        start.record(gpu.stream()).unwrap_or_else(|e| fail(e));
        mem.replay(graph.as_ref()).unwrap_or_else(|e| fail(e));
        end.record(gpu.stream()).unwrap_or_else(|e| fail(e));
        mem.synchronize().unwrap_or_else(|e| fail(e));
        samples.push(
            f64::from(start.elapsed_ms(&end).unwrap_or_else(|e| fail(e))) * 1000.0
                / f64::from(repeats),
        );
        if sample >= 2 && started.elapsed().as_millis() >= 200 {
            break;
        }
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], samples[0])
}

/// One forward for kernel profilers, without graph replay or reference work.
pub fn profile(dir: &KernelDir, args: &[String]) {
    if args.len() != 4 {
        fail("--gdn-profile requires variant sequences tokens tf32-products");
    }
    let variant = gdn::VARIANTS
        .into_iter()
        .find(|v| v.name() == args[0])
        .unwrap_or_else(|| fail("unknown GDN variant"));
    let parse = |i: usize| args[i].parse::<u32>().unwrap_or_else(|e| fail(e));
    let (sequences, tokens, products) = (parse(1), parse(2), parse(3));
    let scratch = variant
        .scratch_bytes(sequences, tokens)
        .unwrap_or_else(|| fail("invalid GDN shape"));
    let input = Inputs::new(sequences as usize, tokens as usize);
    let count = sequences as usize * tokens as usize * 32 * DIM;
    let state_count = sequences as usize * 32 * DIM * DIM;
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let chunk = Prefill::load(&gpu, dir).unwrap_or_else(|e| fail(e));
    let mem = GpuMemory::new(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut arena = Arena {
        d: &mem,
        keep: Vec::new(),
    };
    let p = Params {
        q: arena.put(&bytes_of(&input.q)),
        k: arena.put(&bytes_of(&input.k)),
        v: arena.put(&bytes_of(&input.v)),
        beta: arena.put(&bytes_of(&input.beta)),
        log_decay: arena.put(&bytes_of(&input.g)),
        initial: arena.put(&bytes_of(&input.initial)),
        final_state: arena.zeroed(state_count * 4),
        output: arena.zeroed(count * 4),
        raw_output: arena.zeroed(count * 4),
        scratch: arena.zeroed(scratch),
        sequences,
        tokens,
        tf32_products: products,
        variant: variant as u32,
    };
    // SAFETY: independent allocations satisfy the complete forward contract.
    unsafe { chunk.run(mem.gpu(), &p) }.unwrap_or_else(|e| fail(e));
    mem.synchronize().unwrap_or_else(|e| fail(e));
}

pub fn run(dir: &KernelDir, iters: u32, diagnostic: bool) {
    run_impl(dir, iters, diagnostic, false);
}

pub fn run_bf16(dir: &KernelDir, iters: u32) {
    run_impl(dir, iters, true, true);
}

fn run_impl(dir: &KernelDir, iters: u32, diagnostic: bool, bf16_operands: bool) {
    let variants: &[Variant] = if bf16_operands {
        &[Variant::UmmaBf16]
    } else {
        &gdn::BENCH_VARIANTS
    };

    let started = std::time::Instant::now();
    let gpu = Gpu::open(0).unwrap_or_else(|e| fail(e));
    let chunk = Prefill::load(&gpu, dir).unwrap_or_else(|e| fail(e));
    let serial = Qwen4DnRec::load(&gpu, dir).unwrap_or_else(|e| fail(e));
    let mem = GpuMemory::new(gpu, dir).unwrap_or_else(|e| fail(e));
    let mut valid = true;
    let mut results = Vec::new();
    let mut eligible_variants = std::collections::BTreeMap::new();
    for (sequences, tokens) in [
        (1, 512),
        (1, 2048),
        (8, 2048),
        (1, 16384),
        (16, 512),
        (32, 1024),
        (64, 256),
    ] {
        let repeats = if sequences * tokens >= 16384 { 2 } else { 8 };
        let input = Inputs::new(sequences, tokens);
        let count = sequences * tokens * 32 * DIM;
        let state_count = sequences * 32 * DIM * DIM;
        let mut arena = Arena {
            d: &mem,
            keep: Vec::new(),
        };
        let scratch = variants
            .iter()
            .map(|v| v.scratch_bytes(w32(sequences), w32(tokens)).unwrap())
            .max()
            .unwrap();
        let mut p = Params {
            q: arena.put(&bytes_of(&input.q)),
            k: arena.put(&bytes_of(&input.k)),
            v: arena.put(&bytes_of(&input.v)),
            beta: arena.put(&bytes_of(&input.beta)),
            log_decay: arena.put(&bytes_of(&input.g)),
            initial: arena.put(&bytes_of(&input.initial)),
            final_state: arena.zeroed(state_count * 4),
            output: arena.zeroed(count * 4),
            raw_output: arena.zeroed(count * 4),
            scratch: arena.zeroed(scratch),
            sequences: w32(sequences),
            tokens: w32(tokens),
            tf32_products: 3,
            variant: Variant::Baseline as u32,
        };
        let serial_out = arena.zeroed(count * 4);
        let serial_state = arena.zeroed(state_count * 4);
        let seqs: Vec<_> = (0..sequences)
            .map(|s| DnSeq {
                src: p.initial + (s * 32 * DIM * DIM * 4) as u64,
                first: w32(s * tokens),
                count: w32(tokens),
                writes: 1,
                write_after: [w32(tokens), 0, 0, 0],
                write_dst: [serial_state + (s * 32 * DIM * DIM * 4) as u64, 0, 0, 0],
                ..DnSeq::default()
            })
            .collect();
        let serial_params = DnRecParams {
            seqs: arena.put(&bytes_of(&seqs)),
            q: p.q,
            k: p.k,
            v: p.v,
            beta: p.beta,
            alpha: arena.put(&bytes_of(
                &input.g.iter().map(|x| x.exp()).collect::<Vec<_>>(),
            )),
            out: serial_out,
            state_offset: 0,
            seq_count: w32(sequences),
            k_heads: 16,
            v_heads: 32,
            k_dim: 128,
            v_dim: 128,
            reserved: 0,
        };
        let serial_time = timing(&mem, iters, repeats, &mut || {
            // SAFETY: each descriptor reads immutable initial state and writes its own outputs.
            unsafe { serial.rec(mem.gpu(), &serial_params) }.unwrap_or_else(|e| fail(e));
        });
        let expected_out = download(&mem, serial_out, count);
        let expected_state = download(&mem, serial_state, state_count);
        // Compute the expensive CPU oracle once, then check every candidate.
        let oracle = (!bf16_operands && sequences == 1 && tokens == 512).then(|| {
            let HeadInputs { q, k, v, beta, g } = input.head(tokens, 3);
            gdn::reference(
                &Input {
                    dim: DIM,
                    q: &q,
                    k: &k,
                    v: &v,
                    beta: &beta,
                    g: &g,
                },
                &input.initial[3 * DIM * DIM..4 * DIM * DIM],
                3,
            )
        });
        let precisions: &[u32] = if bf16_operands {
            &[1]
        } else if diagnostic {
            &[3, 1]
        } else {
            &[3]
        };
        for &products in precisions {
            p.tf32_products = products;
            let mut baseline: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut candidates = Vec::new();
            for &variant in variants {
                let scratch = variant.scratch_bytes(w32(sequences), w32(tokens)).unwrap();
                p.variant = variant as u32;
                let name = variant.name();
                let mut eligible = true;
                let total = timing(&mem, iters, repeats, &mut || {
                    // SAFETY: all four stages share disjoint, correctly sized benchmark arrays.
                    unsafe { chunk.run(mem.gpu(), &p) }.unwrap_or_else(|e| fail(e));
                });
                let out = download(&mem, p.output, count);
                let state = download(&mem, p.final_state, state_count);
                let raw = download(&mem, p.raw_output, count);
                let same = if let Some((base_raw, base_state)) = &baseline {
                    bits_equal(&raw, base_raw) && bits_equal(&state, base_state)
                } else {
                    baseline = Some((raw.clone(), state.clone()));
                    true
                };
                let rounding_equal = out
                    .iter()
                    .zip(&raw)
                    .all(|(o, r)| r.is_finite() && o.to_bits() == bf16(*r).to_bits());
                valid &= same && rounding_equal;
                eligible &= same && rounding_equal;
                if bf16_operands {
                    println!(
                        "{{\"bench\":\"gdn_chunk_precision\",\"variant\":\"{name}\",\"operand_precision\":\"bf16\",\"state_precision\":\"f32\",\"sequences\":{sequences},\"tokens\":{tokens},\"bf16_rounding_equal\":{rounding_equal}}}"
                    );
                } else {
                    println!(
                        "{{\"bench\":\"gdn_chunk_variant_equal\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"raw_and_state_equal\":{same},\"bf16_rounding_equal\":{rounding_equal}}}"
                    );
                }
                let (out_max, out_rel) = errors(&out, &expected_out);
                let (state_max, state_rel) = errors(&state, &expected_state);
                let pass = out_max <= 0.004 && state_max <= 0.0005 && state_rel <= 0.0001;
                if products == 3 {
                    valid &= pass;
                }
                eligible &= pass;
                println!(
                    "{{\"bench\":\"gdn_chunk\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"scratch_bytes\":{scratch},\"scratch_bytes_per_token\":{},\"tokens_per_us\":{},\"device_median_us\":{},\"device_min_us\":{},\"serial_us\":{},\"speedup\":{},\"output_max_abs\":{out_max},\"output_relative_l2\":{out_rel},\"state_max_abs\":{state_max},\"state_relative_l2\":{state_rel},\"accuracy_pass\":{pass}}}",
                    scratch as f64 / (sequences * tokens) as f64,
                    (sequences * tokens) as f64 / total.0,
                    total.0,
                    total.1,
                    serial_time.0,
                    serial_time.0 / total.0
                );
                if sequences > 1 {
                    let single = Params { sequences: 1, ..p };
                    // SAFETY: the first sequence uses aligned prefixes of the same allocations.
                    unsafe { chunk.run(mem.gpu(), &single) }.unwrap_or_else(|e| fail(e));
                    let o = download(&mem, p.raw_output, count / sequences);
                    let s = download(&mem, p.final_state, state_count / sequences);
                    let same = bits_equal(&raw[..o.len()], &o) && bits_equal(&state[..s.len()], &s);
                    valid &= same;
                    eligible &= same;
                    println!(
                        "{{\"bench\":\"gdn_chunk_batch_equal\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"equal\":{same}}}"
                    );
                    // SAFETY: restore the full scratch layout before measuring individual stages.
                    unsafe { chunk.run(mem.gpu(), &p) }.unwrap_or_else(|e| fail(e));
                }
                if let Some((o, s)) = oracle.as_ref().filter(|_| products == 3) {
                    let actual: Vec<_> = (0..tokens)
                        .flat_map(|r| raw[(r * 32 + 3) * DIM..(r * 32 + 4) * DIM].iter().copied())
                        .collect();
                    let oe = errors(&actual, o);
                    let se = errors(&state[3 * DIM * DIM..4 * DIM * DIM], s);
                    let pass = oe.0 < 5e-5 && se.0 < 5e-5;
                    valid &= pass;
                    eligible &= pass;
                    println!(
                        "{{\"bench\":\"gdn_chunk_cpu_reference\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"output_max_abs\":{},\"state_max_abs\":{},\"pass\":{pass}}}",
                        oe.0, se.0
                    );
                }
                let work = gdn::stage_work(&p).unwrap_or_else(|e| fail(e));
                let mut times = [0.0; 5];
                times[0] = total.0;
                for (stage, stage_name) in gdn::STAGES.into_iter().enumerate() {
                    let t = timing(&mem, iters, repeats, &mut || {
                        // SAFETY: a full forward populated predecessor scratch; replaying this
                        // stage is idempotent and the scan always reads immutable initial state.
                        unsafe { chunk.stage(mem.gpu(), &p, stage) }.unwrap_or_else(|e| fail(e));
                    });
                    times[stage + 1] = t.0;
                    let w = work[stage];
                    let bytes = w.global_read_bytes + w.global_write_bytes;
                    let flops = w.issued_tensor_flops + w.scalar_flops + w.tf32_residual_flops;
                    let gbps = bytes as f64 / (t.0 * 1e3);
                    let tflops = flops as f64 / (t.0 * 1e6);
                    let tensor_tflops = w.issued_tensor_flops as f64 / (t.0 * 1e6);
                    println!(
                        "{{\"bench\":\"gdn_chunk_stage\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"stage\":\"{stage_name}\",\"device_median_us\":{},\"device_min_us\":{},\"global_bytes_model\":\"distinct_words_per_cta_chunk\",\"dram_bytes\":null,\"global_read_bytes\":{},\"global_write_bytes\":{},\"global_bytes\":{bytes},\"effective_global_gbps\":{gbps},\"logical_tensor_flops\":{},\"issued_tensor_flops\":{},\"scalar_flops\":{},\"tf32_residual_flops\":{},\"modeled_tflops\":{tflops},\"issued_tensor_tflops\":{tensor_tflops}}}",
                        t.0,
                        t.1,
                        w.global_read_bytes,
                        w.global_write_bytes,
                        w.logical_tensor_flops,
                        w.issued_tensor_flops,
                        w.scalar_flops,
                        w.tf32_residual_flops
                    );
                }
                if sequences == 1 && tokens == 2048 {
                    let split_out = arena.zeroed(count * 4);
                    let split_raw = arena.zeroed(count * 4);
                    let states = [arena.zeroed(state_count * 4), arena.zeroed(state_count * 4)];
                    let mut source = p.initial;
                    for part in 0..4 {
                        let first = part * 512;
                        let q_offset = (first * 16 * DIM * 4) as u64;
                        let v_offset = (first * 32 * DIM * 4) as u64;
                        let gate_offset = (first * 32 * 4) as u64;
                        let piece = Params {
                            q: p.q + q_offset,
                            k: p.k + q_offset,
                            v: p.v + v_offset,
                            beta: p.beta + gate_offset,
                            log_decay: p.log_decay + gate_offset,
                            initial: source,
                            final_state: states[part % 2],
                            output: split_out + v_offset,
                            raw_output: split_raw + v_offset,
                            tokens: 512,
                            ..p
                        };
                        // SAFETY: aligned slices of the same sequence and alternating state
                        // destinations; each launch completes before the next on this stream.
                        unsafe { chunk.run(mem.gpu(), &piece) }.unwrap_or_else(|e| fail(e));
                        source = piece.final_state;
                    }
                    let split_o = download(&mem, split_raw, count);
                    let split_rounded = download(&mem, split_out, count);
                    let split_s = download(&mem, source, state_count);
                    let same = bits_equal(&split_rounded, &out)
                        && split_o
                            .iter()
                            .zip(&raw)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                        && split_s
                            .iter()
                            .zip(&state)
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                    valid &= same;
                    eligible &= same;
                    println!(
                        "{{\"bench\":\"gdn_chunk_split_equal\",\"variant\":\"{name}\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"equal\":{same}}}"
                    );
                }
                eligible_variants
                    .entry((products, variant))
                    .and_modify(|ok| *ok &= eligible)
                    .or_insert(eligible);
                candidates.push((variant, times));
            }
            results.push((sequences, tokens, products, candidates));
        }
    }
    for (sequences, tokens, products, candidates) in results {
        for (i, stage) in ["total", "factors", "wu", "scan", "output"]
            .into_iter()
            .enumerate()
        {
            if let Some((variant, times)) = candidates
                .iter()
                .filter(|c| eligible_variants[&(products, c.0)])
                .min_by(|a, b| a.1[i].total_cmp(&b.1[i]))
            {
                println!(
                    "{{\"bench\":\"gdn_chunk_winner\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"stage\":\"{stage}\",\"variant\":\"{}\",\"device_median_us\":{}}}",
                    variant.name(),
                    times[i]
                );
            } else {
                println!(
                    "{{\"bench\":\"gdn_chunk_winner\",\"sequences\":{sequences},\"tokens\":{tokens},\"tf32_products\":{products},\"stage\":\"{stage}\",\"variant\":null}}"
                );
            }
        }
    }
    println!(
        "{{\"bench\":\"gdn_chunk_complete\",\"elapsed_seconds\":{},\"pass\":{valid}}}",
        started.elapsed().as_secs_f64()
    );
    if !valid {
        fail("GDN accuracy or batch-invariance check failed (3-product accuracy is required)");
    }
}
