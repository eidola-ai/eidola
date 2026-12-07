//! Standalone whole-chunk GDN experiment; no executor calls this module.
//!
//! The ABI is `qwen4_gdn_prefill.cuh`. Scratch contains G, the inverse, QK,
//! W/U, corrected values and entering states, in that order per chunk/head.

use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result, launch::by_value};

pub const IMAGE: &str = "qwen4_gdn_prefill";
pub const CHUNK: usize = 64;
pub const DIM: usize = 128;
pub const CHUNK_BYTES: usize = 196_864;
pub const STAGES: [&str; 4] = ["factors", "wu", "scan", "output"];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub log_decay: u64,
    pub initial: u64,
    pub final_state: u64,
    pub output: u64,
    pub raw_output: u64,
    pub scratch: u64,
    pub sequences: u32,
    pub tokens: u32,
    pub tf32_products: u32,
    pub reserved: u32,
}
const _: () = {
    assert!(std::mem::size_of::<Params>() == 96);
    assert!(std::mem::align_of::<Params>() == 8);
    assert!(std::mem::offset_of!(Params, scratch) == 72);
    assert!(std::mem::offset_of!(Params, sequences) == 80);
    assert!(CHUNK_BYTES == (64 + 2 * 64 * 64 + 3 * 64 * 128 + 128 * 128) * 4);
};

pub fn scratch_bytes(sequences: u32, tokens: u32) -> Option<usize> {
    if sequences == 0 || tokens == 0 || !tokens.is_multiple_of(64) {
        return None;
    }
    usize::try_from(sequences)
        .ok()?
        .checked_mul(usize::try_from(tokens / 64).ok()?)?
        .checked_mul(32 * CHUNK_BYTES)
}

pub fn grids(p: &Params) -> Result<[[u32; 3]; 4]> {
    let bad = || CudaError::new("GDN prefill: invalid whole-chunk shape or pointers");
    scratch_bytes(p.sequences, p.tokens).ok_or_else(bad)?;
    let chunks = p.sequences.checked_mul(p.tokens / 64).ok_or_else(bad)?;
    let scan = p.sequences.checked_mul(8).ok_or_else(bad)?;
    let output = chunks.checked_mul(4).ok_or_else(bad)?;
    if scan > 0x7fff_ffff
        || output > 0x7fff_ffff
        || !matches!(p.tf32_products, 1 | 3)
        || p.reserved != 0
        || [
            p.q,
            p.k,
            p.v,
            p.beta,
            p.log_decay,
            p.initial,
            p.final_state,
            p.output,
            p.raw_output,
            p.scratch,
        ]
        .iter()
        .any(|a| *a == 0 || !a.is_multiple_of(16))
        || p.initial == p.final_state
    {
        return Err(bad());
    }
    Ok([
        [chunks, 32, 1],
        [chunks, 32, 1],
        [scan, 32, 1],
        [output, 32, 1],
    ])
}

pub struct Prefill {
    kernels: [Kernel; 4],
}

impl Prefill {
    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Self> {
        let module = KernelModule::load(gpu, dir, IMAGE)?;
        let mut kernels = Vec::new();
        for (stage, smem) in STAGES.into_iter().zip([102_912, 51_200, 87_040, 81_920]) {
            let k = module.bound_kernel(IMAGE, &format!("eidola_qwen4_gdn_{stage}"))?;
            let meta = k.meta();
            if meta.params_bytes != 96
                || meta.block != [128, 1, 1]
                || meta.cluster != [1, 1, 1]
                || meta.dynamic_smem_bytes != smem
            {
                return Err(CudaError::new("GDN prefill: launch contract mismatch"));
            }
            kernels.push(k);
        }
        Ok(Self {
            kernels: kernels.try_into().ok().expect("four stages"),
        })
    }

    /// Launch a stage on the ordered stream. Stages run in `STAGES` order.
    ///
    /// # Safety
    /// All pointers name disjoint allocations of the sizes in the C++ ABI;
    /// all inputs and intermediates are finite, keys are normalized, beta is in
    /// [0,1], log decays are nonpositive, and predecessors complete
    /// on this stream. Initial state is immutable across replays.
    pub unsafe fn stage(&self, gpu: &Gpu, p: &Params, stage: usize) -> Result<()> {
        let grid = grids(p)?;
        let k = self
            .kernels
            .get(stage)
            .ok_or_else(|| CudaError::new("GDN prefill: stage"))?;
        // SAFETY: the caller supplies the ABI's allocations and stage order.
        unsafe { by_value(gpu, k, p, grid[stage]) }
    }

    /// # Safety
    /// The same allocation and finite-input requirements as [`Self::stage`].
    pub unsafe fn run(&self, gpu: &Gpu, p: &Params) -> Result<()> {
        for stage in 0..4 {
            // SAFETY: the caller's allocations, launched in dependency order.
            unsafe { self.stage(gpu, p, stage)? };
        }
        Ok(())
    }
}

/// One head's prepared inputs, token-major. Smaller multiples-of-eight dimensions
/// support long CPU stress tests; the device benchmark specializes to 128.
pub struct Input<'a> {
    pub dim: usize,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub beta: &'a [f32],
    pub g: &'a [f32],
}

fn tf32(x: f32) -> f32 {
    f32::from_bits(x.to_bits().wrapping_add(0x1000) & 0xffff_e000)
}

/// Eight products accumulated exactly in f64 and rounded to f32 after each MMA
/// term, low*high, high*low, high*high. This models the operand truncation and
/// instruction order, not NVIDIA's unspecified internal accumulation bits.
fn dot(
    n: usize,
    products: u32,
    mut a: impl FnMut(usize) -> f32,
    mut b: impl FnMut(usize) -> f32,
) -> f32 {
    let mut c = 0.0f32;
    for k in (0..n).step_by(8) {
        let mut ah = [0.0; 8];
        let mut al = [0.0; 8];
        let mut bh = [0.0; 8];
        let mut bl = [0.0; 8];
        for i in 0..8 {
            let (x, y) = (a(k + i), b(k + i));
            ah[i] = tf32(x);
            al[i] = tf32(x - ah[i]);
            bh[i] = tf32(y);
            bl[i] = tf32(y - bh[i]);
        }
        for term in if products == 3 { 0..3 } else { 2..3 } {
            let (x, y) = match term {
                0 => (&al, &bh),
                1 => (&ah, &bl),
                _ => (&ah, &bh),
            };
            let mut sum = f64::from(c);
            for i in 0..8 {
                sum += f64::from(x[i]) * f64::from(y[i]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                c = sum as f32;
            }
        }
    }
    c
}

/// The device's four-stage arithmetic, before BF16 output rounding. This oracle
/// is compared with device results by tolerance, never used to promise bit equality.
pub fn reference(input: &Input<'_>, initial: &[f32], products: u32) -> (Vec<f32>, Vec<f32>) {
    let Input {
        dim: d,
        q,
        k,
        v,
        beta,
        g,
    } = *input;
    let n = g.len();
    assert!(d > 0 && d.is_multiple_of(8) && n.is_multiple_of(CHUNK));
    assert!(matches!(products, 1 | 3));
    assert_eq!(initial.len(), d * d);
    assert_eq!(beta.len(), n);
    for x in [q, k, v] {
        assert_eq!(x.len(), n * d);
    }
    let mut state = initial.to_vec();
    let mut out = vec![0.0; n * d];
    for c in (0..n).step_by(CHUNK) {
        let mut gs = [0.0f32; CHUNK];
        let mut acc = 0.0;
        for r in 0..CHUNK {
            acc += g[c + r];
            gs[r] = acc;
        }
        let mut a = vec![0.0; CHUNK * CHUNK];
        let mut t = vec![0.0; CHUNK * CHUNK];
        let mut l = vec![0.0; CHUNK * CHUNK];
        for r in 0..CHUNK {
            t[r * CHUNK + r] = 1.0;
            for s in 0..=r {
                let decay = (gs[r] - gs[s]).exp();
                if s < r {
                    a[r * CHUNK + s] = (beta[c + r]
                        * dot(d, products, |i| k[(c + r) * d + i], |i| k[(c + s) * d + i]))
                        * decay;
                }
                l[r * CHUNK + s] =
                    dot(d, products, |i| q[(c + r) * d + i], |i| k[(c + s) * d + i]) * decay;
            }
        }
        for col in 0..CHUNK {
            for r in col + 1..CHUNK {
                let mut x = -a[r * CHUNK + col];
                for s in col + 1..r {
                    x = (-a[r * CHUNK + s]).mul_add(t[s * CHUNK + col], x);
                }
                t[r * CHUNK + col] = x;
            }
        }
        let mut w = vec![0.0; CHUNK * d];
        let mut u = vec![0.0; CHUNK * d];
        let mut delta = vec![0.0; CHUNK * d];
        for r in 0..CHUNK {
            for i in 0..d {
                w[r * d + i] = dot(
                    CHUNK,
                    products,
                    |s| t[r * CHUNK + s],
                    |s| (beta[c + s] * gs[s].exp()) * k[(c + s) * d + i],
                );
                u[r * d + i] = dot(
                    CHUNK,
                    products,
                    |s| t[r * CHUNK + s],
                    |s| beta[c + s] * v[(c + s) * d + i],
                );
            }
            for j in 0..d {
                delta[r * d + j] =
                    u[r * d + j] - dot(d, products, |i| w[r * d + i], |i| state[i * d + j]);
            }
        }
        for r in 0..CHUNK {
            for j in 0..d {
                out[(c + r) * d + j] =
                    dot(
                        d,
                        products,
                        |i| gs[r].exp() * q[(c + r) * d + i],
                        |i| state[i * d + j],
                    ) + dot(CHUNK, products, |s| l[r * CHUNK + s], |s| delta[s * d + j]);
            }
        }
        for i in 0..d {
            for j in 0..d {
                state[i * d + j] = gs[CHUNK - 1].exp() * state[i * d + j]
                    + dot(
                        CHUNK,
                        products,
                        |s| (gs[CHUNK - 1] - gs[s]).exp() * k[(c + s) * d + i],
                        |s| delta[s * d + j],
                    );
            }
        }
    }
    (out, state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serial(input: &Input<'_>, initial: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let d = input.dim;
        let mut state = initial.to_vec();
        let mut out = vec![0.0; input.q.len()];
        for r in 0..input.g.len() {
            for x in &mut state {
                *x *= input.g[r].exp();
            }
            for j in 0..d {
                let mut kv = 0.0;
                for i in 0..d {
                    kv = input.k[r * d + i].mul_add(state[i * d + j], kv);
                }
                let delta = input.beta[r] * (input.v[r * d + j] - kv);
                let mut y = 0.0;
                for i in 0..d {
                    state[i * d + j] = input.k[r * d + i].mul_add(delta, state[i * d + j]);
                    y = input.q[r * d + i].mul_add(state[i * d + j], y);
                }
                out[r * d + j] = y;
            }
        }
        (out, state)
    }

    fn noise(n: usize, seed: &mut u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(u16::try_from(*seed >> 16).unwrap()) / 32768.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn chunk_matches_serial_with_random_and_adversarial_inputs() {
        for (n, d, mode) in [
            (128, 128, 0),
            (64, 16, 1),
            (64, 16, 2),
            (64, 16, 3),
            (32768, 8, 0),
        ] {
            let mut seed = 7;
            let mut k = noise(n * d, &mut seed);
            let mut q = noise(n * d, &mut seed);
            for a in [&mut k, &mut q] {
                for row in a.chunks_exact_mut(d) {
                    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in row {
                        *x /= norm;
                    }
                }
            }
            if mode == 1 {
                k.fill(0.0);
                for r in 0..n {
                    k[r * d] = 1.0;
                }
            }
            if mode == 2 {
                k.fill(0.0);
            }
            let v = noise(n * d, &mut seed);
            let beta = vec![if mode == 1 { 1.0 } else { 0.7 }; n];
            let g = vec![
                match mode {
                    1 | 2 => 0.0,
                    3 => -30.0,
                    _ => -0.01,
                };
                n
            ];
            let initial = noise(d * d, &mut seed);
            let input = Input {
                dim: d,
                q: &q,
                k: &k,
                v: &v,
                beta: &beta,
                g: &g,
            };
            let expected = serial(&input, &initial);
            let actual = reference(&input, &initial, 3);
            for (x, y) in [(&actual.0, &expected.0), (&actual.1, &expected.1)] {
                let err = x
                    .iter()
                    .zip(y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    x.iter().all(|v| v.is_finite()) && err < 5e-5,
                    "n={n} d={d} mode={mode}: {err}"
                );
            }
            if n == 128 {
                let first = Input {
                    dim: d,
                    q: &q[..64 * d],
                    k: &k[..64 * d],
                    v: &v[..64 * d],
                    beta: &beta[..64],
                    g: &g[..64],
                };
                let second = Input {
                    dim: d,
                    q: &q[64 * d..],
                    k: &k[64 * d..],
                    v: &v[64 * d..],
                    beta: &beta[64..],
                    g: &g[64..],
                };
                let (o1, s1) = reference(&first, &initial, 3);
                let (o2, s2) = reference(&second, &s1, 3);
                assert_eq!([o1, o2].concat(), actual.0);
                assert_eq!(s2, actual.1);
            }
        }
    }

    #[test]
    fn earlier_rows_ignore_finite_future_inputs() {
        let mut seed = 19;
        let (n, d) = (64, 8);
        let mut k = noise(n * d, &mut seed);
        for row in k.chunks_exact_mut(d) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in row {
                *x /= norm;
            }
        }
        let q = noise(n * d, &mut seed);
        let v = noise(n * d, &mut seed);
        let beta = vec![0.7; n];
        let g = vec![-0.03; n];
        let initial = noise(d * d, &mut seed);
        let (full, _) = reference(
            &Input {
                dim: d,
                q: &q,
                k: &k,
                v: &v,
                beta: &beta,
                g: &g,
            },
            &initial,
            3,
        );
        for prefix in [1, 7, 8, 15, 16, 31, 32, 63] {
            let (mut pq, mut pk, mut pv, mut pb, mut pg) =
                (q.clone(), k.clone(), v.clone(), beta.clone(), g.clone());
            pq[prefix * d..].fill(0.0);
            pk[prefix * d..].fill(0.0);
            pv[prefix * d..].fill(0.0);
            pb[prefix..].fill(0.0);
            pg[prefix..].fill(0.0);
            let (partial, _) = reference(
                &Input {
                    dim: d,
                    q: &pq,
                    k: &pk,
                    v: &pv,
                    beta: &pb,
                    g: &pg,
                },
                &initial,
                3,
            );
            assert!(
                partial[..prefix * d]
                    .iter()
                    .zip(&full)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "prefix={prefix}"
            );
        }
    }

    #[test]
    fn rejects_partial_chunks_overflow_and_bad_precision() {
        let mut p = Params {
            q: 16,
            k: 32,
            v: 48,
            beta: 64,
            log_decay: 80,
            initial: 96,
            final_state: 112,
            output: 128,
            raw_output: 144,
            scratch: 160,
            sequences: 1,
            tokens: 2048,
            tf32_products: 3,
            reserved: 0,
        };
        assert_eq!(
            grids(&p).unwrap(),
            [[32, 32, 1], [32, 32, 1], [8, 32, 1], [128, 32, 1]]
        );
        assert_eq!(scratch_bytes(1, 2048), Some(201_588_736));
        p.tokens = 63;
        assert!(grids(&p).is_err());
        p.tokens = 64;
        p.tf32_products = 2;
        assert!(grids(&p).is_err());
        p.tf32_products = 3;
        p.sequences = u32::MAX;
        assert!(grids(&p).is_err());
        p.sequences = 1;
        p.final_state = p.initial;
        assert!(grids(&p).is_err());
    }
}
