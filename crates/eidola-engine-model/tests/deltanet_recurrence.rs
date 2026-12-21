//! The DeltaNet recurrence kernels (`recurrent_step`, `recurrent_update`,
//! `recurrent_output`) against an independent serial oracle: the recurrence
//! written column by column, each column's sum gathered into a vector and
//! reduced in the pinned order (16 lanes, the halving tree, then the tail,
//! added even when it is empty). Every comparison is bit for bit, over
//! several seeds, shapes on both sides of the lane width and the kernels'
//! column tile, and runs of steps carrying the state.
//!
//! `timing` (ignored) prints the oracle's and the kernel's time per head; run
//! it with `cargo test --release -p eidola-engine-model --test
//! deltanet_recurrence -- --ignored --nocapture`.

use std::hint::black_box;
use std::time::Instant;

use eidola_engine_model::deltanet::{recurrent_output, recurrent_step, recurrent_update};
use eidola_engine_model::rounding::pinned_sum;

/// The pinned sum, written out: lane `l` adds the elements `l, l + 16, …` of
/// the whole chunks in order, the lanes fold by halves, and the tail (in
/// order, from `+0`) is added to lane 0.
fn oracle_sum(x: &[f32]) -> f32 {
    let full = x.len() / 16 * 16;
    let mut lanes = [0.0f32; 16];
    for (i, &v) in x[..full].iter().enumerate() {
        lanes[i % 16] += v;
    }
    for half in [8, 4, 2, 1] {
        for l in 0..half {
            lanes[l] += lanes[l + half];
        }
    }
    let mut tail = 0.0f32;
    for &v in &x[full..] {
        tail += v;
    }
    lanes[0] + tail
}

fn oracle_update(s: &mut [f32], k: &[f32], v: &[f32], alpha: f32, beta: f32) {
    let (dk, dv) = (k.len(), v.len());
    assert_eq!(s.len(), dk * dv);
    for x in s.iter_mut() {
        *x *= alpha;
    }
    let mut delta = vec![0.0f32; dv];
    for j in 0..dv {
        let col: Vec<f32> = (0..dk).map(|i| s[i * dv + j] * k[i]).collect();
        delta[j] = (v[j] - oracle_sum(&col)) * beta;
    }
    for i in 0..dk {
        for j in 0..dv {
            s[i * dv + j] += k[i] * delta[j];
        }
    }
}

fn oracle_output(s: &[f32], q: &[f32], out: &mut [f32]) {
    let (dk, dv) = (q.len(), out.len());
    assert_eq!(s.len(), dk * dv);
    for j in 0..dv {
        let col: Vec<f32> = (0..dk).map(|i| s[i * dv + j] * q[i]).collect();
        out[j] = oracle_sum(&col);
    }
}

fn oracle_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], a: f32, b: f32, out: &mut [f32]) {
    oracle_update(s, k, v, a, b);
    oracle_output(s, q, out);
}

/// A 64-bit LCG; values uniform in `[-scale, scale)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn uniform(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(scale)).collect()
    }
    /// A unit-norm key, as the layers pass it.
    fn unit(&mut self, n: usize) -> Vec<f32> {
        let x = self.vec(n, 1.0);
        let r = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        x.iter().map(|v| v / r).collect()
    }
}

/// Bit equality, any NaN matching any NaN (Rust leaves NaN payloads
/// unspecified, so only NaN-ness is a contract).
fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

/// Key dims around the 16-lane width (empty chunks, an empty tail, both);
/// value dims around the 128-column tile (partial, exact, more than one).
const SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (3, 5),
    (15, 7),
    (16, 16),
    (17, 33),
    (31, 128),
    (32, 129),
    (48, 64),
    (64, 300),
    (100, 200),
    (128, 128),
    (130, 257),
];

/// `steps` tokens from a random state through `recurrent_step` and the
/// oracle, comparing the state and the output after every step.
fn run(seed: u64, dk: usize, dv: usize, steps: usize) {
    let mut rng = Rng(seed);
    let mut s = rng.vec(dk * dv, 0.5);
    let mut t = s.clone();
    let (mut o, mut p) = (vec![0.0f32; dv], vec![0.0f32; dv]);
    for step in 0..steps {
        let (q, k, v) = (rng.unit(dk), rng.unit(dk), rng.vec(dv, 2.0));
        let alpha = match step % 4 {
            0 => 1.0,
            1 => 0.0,
            _ => 0.5 + rng.uniform(0.49),
        };
        let beta = match step % 3 {
            0 => 1.0,
            _ => 0.5 + rng.uniform(0.5),
        };
        recurrent_step(&mut s, &q, &k, &v, alpha, beta, &mut o);
        oracle_step(&mut t, &q, &k, &v, alpha, beta, &mut p);
        assert!(same(&s, &t), "state, seed {seed} {dk}x{dv} step {step}");
        assert!(same(&o, &p), "output, seed {seed} {dk}x{dv} step {step}");
    }
}

#[test]
fn the_oracle_sum_is_the_pinned_sum() {
    let mut rng = Rng(7);
    for n in [0, 1, 15, 16, 17, 31, 32, 33, 127, 128, 130, 1000] {
        let x = rng.vec(n, 1e3);
        assert_eq!(
            oracle_sum(&x).to_bits(),
            pinned_sum(&x).to_bits(),
            "n = {n}"
        );
    }
}

#[test]
fn step_matches_the_oracle_over_shapes_seeds_and_runs() {
    for &(dk, dv) in SHAPES {
        for seed in [1, 2, 3, 0x5eed_cafe] {
            run(seed, dk, dv, 6);
        }
    }
}

#[test]
fn a_long_run_on_the_serving_shape_matches_the_oracle() {
    run(11, 128, 128, 64);
}

#[test]
fn update_and_output_alone_match_the_oracle() {
    for &(dk, dv) in SHAPES {
        for seed in [4, 5, 6] {
            let mut rng = Rng(seed);
            let mut s = rng.vec(dk * dv, 0.5);
            let mut t = s.clone();
            let (mut o, mut p) = (vec![0.0f32; dv], vec![0.0f32; dv]);
            for step in 0..4 {
                let (q, k, v) = (rng.unit(dk), rng.unit(dk), rng.vec(dv, 2.0));
                let (alpha, beta) = (0.5 + rng.uniform(0.49), 0.5 + rng.uniform(0.5));
                recurrent_update(&mut s, &k, &v, alpha, beta);
                oracle_update(&mut t, &k, &v, alpha, beta);
                assert!(same(&s, &t), "update, seed {seed} {dk}x{dv} step {step}");
                // The output of a state no update produced.
                let other = rng.vec(dk * dv, 3.0);
                recurrent_output(&other, &q, &mut o);
                oracle_output(&other, &q, &mut p);
                assert!(same(&o, &p), "output, seed {seed} {dk}x{dv} step {step}");
            }
        }
    }
}

#[test]
fn step_is_update_then_output() {
    for &(dk, dv) in SHAPES {
        let mut rng = Rng(9);
        let mut s = rng.vec(dk * dv, 0.5);
        let mut t = s.clone();
        let (mut o, mut p) = (vec![0.0f32; dv], vec![0.0f32; dv]);
        for _ in 0..3 {
            let (q, k, v) = (rng.unit(dk), rng.unit(dk), rng.vec(dv, 2.0));
            recurrent_step(&mut s, &q, &k, &v, 0.9, 0.7, &mut o);
            recurrent_update(&mut t, &k, &v, 0.9, 0.7);
            recurrent_output(&t, &q, &mut p);
            assert!(same(&s, &t) && same(&o, &p), "{dk}x{dv}");
        }
    }
}

/// Signed zeros, subnormals, overflow to infinity and NaN, where a reordered
/// or contracted sum would show.
#[test]
fn special_values_match_the_oracle() {
    let specials = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE / 8.0,
        1e-40,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0,
        -1.0,
    ];
    let mut rng = Rng(13);
    let pick = |n: usize, rng: &mut Rng| -> Vec<f32> {
        (0..n)
            .map(|_| match rng.next() % 3 {
                0 => specials[(rng.next() % specials.len() as u64) as usize],
                _ => rng.uniform(4.0),
            })
            .collect()
    };
    for &(dk, dv) in SHAPES {
        for _ in 0..3 {
            let mut s = pick(dk * dv, &mut rng);
            let mut t = s.clone();
            let (q, k, v) = (pick(dk, &mut rng), pick(dk, &mut rng), pick(dv, &mut rng));
            let (mut o, mut p) = (vec![1.0f32; dv], vec![1.0f32; dv]);
            recurrent_step(&mut s, &q, &k, &v, 0.75, 0.5, &mut o);
            oracle_step(&mut t, &q, &k, &v, 0.75, 0.5, &mut p);
            assert!(same(&s, &t) && same(&o, &p), "{dk}x{dv}");
        }
        // All-negative-zero inputs: every lane and the tail start from +0.
        let mut s = vec![-0.0f32; dk * dv];
        let mut t = s.clone();
        let z = vec![-0.0f32; dk];
        let (mut o, mut p) = (vec![1.0f32; dv], vec![1.0f32; dv]);
        recurrent_step(&mut s, &z, &z, &vec![-0.0; dv], 1.0, 1.0, &mut o);
        oracle_step(&mut t, &z, &z, &vec![-0.0; dv], 1.0, 1.0, &mut p);
        assert!(same(&s, &t) && same(&o, &p), "zeros {dk}x{dv}");
        assert!(o.iter().all(|x| x.to_bits() == 0), "output is +0");
    }
}

/// Median nanoseconds per head step of the oracle (the serial recurrence) and
/// of `recurrent_step`, interleaved in blocks so drift hits both alike. Prints
/// only; asserts nothing about time.
#[test]
#[ignore = "timing; run in release with --nocapture"]
fn timing() {
    for (dk, dv) in [(128, 128), (100, 200)] {
        let mut rng = Rng(3);
        let s0 = rng.vec(dk * dv, 0.1);
        let (q, k, v) = (rng.unit(dk), rng.unit(dk), rng.vec(dv, 0.1));
        let mut out = vec![0.0f32; dv];
        let reps = 256;
        let mut times: [Vec<u128>; 2] = [vec![], vec![]];
        for block in 0..21 {
            for which in [block % 2, 1 - block % 2] {
                let f = if which == 0 {
                    oracle_step
                } else {
                    recurrent_step
                };
                let mut s = s0.clone();
                let start = Instant::now();
                for _ in 0..reps {
                    f(
                        black_box(&mut s),
                        black_box(&q),
                        black_box(&k),
                        black_box(&v),
                        0.998,
                        0.47,
                        black_box(&mut out),
                    );
                    black_box(&out);
                }
                if block > 0 {
                    times[which].push(start.elapsed().as_nanos() / reps as u128);
                }
            }
        }
        let median = |t: &mut Vec<u128>| {
            t.sort_unstable();
            t[t.len() / 2]
        };
        let (a, b) = (median(&mut times[0]), median(&mut times[1]));
        println!(
            "{dk}x{dv}: oracle {a} ns/head, recurrent_step {b} ns/head, {:.2}x",
            a as f64 / b as f64
        );
    }
}
