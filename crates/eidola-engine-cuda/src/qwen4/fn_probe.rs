//! The device check of the functions Qwen4's kernels compute in hardware approximations
//! or conversions (`qwen4_fn_probe`), each against its exact reference over every input
//! it takes:
//!
//! - the fast profile's f32 path for `bf16(σ(x))`, `bf16(silu(x))` and the gate
//!   `bf16(n · σ(z))` (`sigmoid_r` and its kin in `csrc/qwen4_ops.cuh`) against the
//!   exact profile's f64 functions: the 2¹⁶ BF16 values, the 2³² gate pairs;
//! - `round_bf16`, one `cvt.rn.bf16.f32`, against `ds::bf16_round`: the 2³² f32 values,
//!   NaN as a class.
//!
//! The f32 path's bound (derived beside `kFnGuard`) says its guarded results equal the
//! f64 functions'; the sweep shows it on the device that serves, whose `ex2.approx` and
//! `rcp.approx` the bound only describes. [`super::cuda::open_profile`] runs
//! [`Qwen4FnProbe::verify`] before either profile opens (the fast profile's functions
//! only for it) and refuses the profile, naming the function and its first differing
//! input, if any input differs.
//!
//! The gate's f64 reference is the exact profile's own arithmetic (`mul_sigmoid_exact`)
//! with `σ(z)` read from a table of the exact `ds::sigmoid32`, which depends on `z` alone.

use std::time::{Duration, Instant};

use super::abi::FnProbeParams;
use crate::launch::dptr;
use crate::module::bound_params;
use crate::{CudaError, Gpu, Kernel, KernelDir, KernelModule, Result};

/// Threads of a probe block (`kThreads` in `csrc/qwen4_fn_probe.cu`).
const THREADS: u32 = 256;
/// The BF16 values.
const VALUES: u32 = 1 << 16;
/// "None" in the probe's guard (the kernels' own), poison and first-input words.
const NONE: u32 = u32::MAX;

/// A function the check sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckedFn {
    /// `bf16(σ(x))` on the f32 path.
    Sigmoid,
    /// `bf16(silu(x))` on the f32 path.
    Silu,
    /// `bf16(n · σ(z))` on the f32 path.
    Gate,
    /// `round_bf16(x)`.
    Round,
}

impl CheckedFn {
    /// The functions the fast profile's kernels take.
    pub const FAST: [CheckedFn; 4] = [
        CheckedFn::Sigmoid,
        CheckedFn::Silu,
        CheckedFn::Gate,
        CheckedFn::Round,
    ];
    /// The functions the exact profile's kernels take.
    pub const EXACT: [CheckedFn; 1] = [CheckedFn::Round];

    /// `QW4_FN_*`.
    fn code(self) -> u32 {
        match self {
            CheckedFn::Sigmoid => 0,
            CheckedFn::Silu => 1,
            CheckedFn::Gate => 2,
            CheckedFn::Round => 3,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CheckedFn::Sigmoid => "bf16(sigmoid(x))",
            CheckedFn::Silu => "bf16(silu(x))",
            CheckedFn::Gate => "bf16(n * sigmoid(z))",
            CheckedFn::Round => "round_bf16(x)",
        }
    }

    /// The inputs the sweep covers.
    pub fn inputs(self) -> u64 {
        match self {
            CheckedFn::Gate | CheckedFn::Round => 1 << 32,
            _ => 1 << 16,
        }
    }

    /// Input `i` as the function's arguments.
    pub fn describe(self, i: u32) -> String {
        let bf16 = |b: u32| {
            let b = b & 0xffff;
            format!("0x{b:04x} ({:e})", f32::from_bits(b << 16))
        };
        match self {
            CheckedFn::Gate => format!("n = {}, z = {}", bf16(i >> 16), bf16(i)),
            CheckedFn::Round => format!("x = 0x{i:08x} ({:e})", f32::from_bits(i)),
            _ => format!("x = {}", bf16(i)),
        }
    }
}

/// One function's sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sweep {
    pub function: CheckedFn,
    /// Inputs whose f32-path result differs from the f64 function's.
    pub mismatches: u32,
    /// The least of them (meaningful when there are any).
    pub first: u32,
    /// Inputs the f32 path left to the f64 function; for [`CheckedFn::Round`], the NaN
    /// inputs.
    pub f64_results: u32,
}

/// The three sweeps and the time they took, launches to read-back.
#[derive(Clone, Debug)]
pub struct Sweeps {
    pub sweeps: Vec<Sweep>,
    pub elapsed: Duration,
}

/// Refuses the sweeps if any input of any function differs, naming the function and its
/// first differing input.
pub fn verdict(sweeps: &[Sweep]) -> Result<()> {
    match sweeps.iter().find(|s| s.mismatches != 0) {
        None => Ok(()),
        Some(s) => Err(CudaError::new(format!(
            "{} differs from its exact reference on this device at {} inputs, first at {}; \
             the profile does not open",
            s.function.name(),
            s.mismatches,
            s.function.describe(s.first),
        ))),
    }
}

/// A trial of the check itself: the guard it sweeps at and an input whose f32 result it
/// flips. Only this module's tests build one; [`Qwen4FnProbe::verify`] sweeps at the
/// kernels' guard with nothing flipped.
#[derive(Clone, Copy, Debug)]
struct Trial {
    guard: u32,
    poison: Option<(CheckedFn, u32)>,
}

impl Trial {
    const KERNELS: Trial = Trial {
        guard: NONE,
        poison: None,
    };
}

/// The `qwen4_fn_probe` image on a device.
pub struct Qwen4FnProbe {
    _module: KernelModule,
    table: Kernel,
    unary: Kernel,
    gate: Kernel,
    round: Kernel,
}

impl Qwen4FnProbe {
    pub const IMAGE: &'static str = "qwen4_fn_probe";

    pub fn load(gpu: &Gpu, dir: &KernelDir) -> Result<Qwen4FnProbe> {
        Qwen4FnProbe::from_module(KernelModule::load(gpu, dir, Self::IMAGE)?)
    }

    pub fn from_module(m: KernelModule) -> Result<Qwen4FnProbe> {
        let i = Self::IMAGE;
        let entry = |symbol| {
            let k = bound_params::<FnProbeParams>(&m, i, symbol)?;
            if k.meta().block != [THREADS, 1, 1] {
                return Err(CudaError::new(format!("{symbol}: launch contract")));
            }
            Ok(k)
        };
        Ok(Qwen4FnProbe {
            table: entry("eidola_qwen4_fn_probe_table")?,
            unary: entry("eidola_qwen4_fn_probe_unary")?,
            gate: entry("eidola_qwen4_fn_probe_gate")?,
            round: entry("eidola_qwen4_fn_probe_round")?,
            _module: m,
        })
    }

    /// Sweeps every input of `fns` (the f32 path at the kernels' guard) and refuses (see
    /// [`verdict`]) if any differs.
    pub fn verify(&self, gpu: &Gpu, fns: &[CheckedFn]) -> Result<Sweeps> {
        let sweeps = self.sweep(gpu, fns, Trial::KERNELS)?;
        verdict(&sweeps.sweeps)?;
        Ok(sweeps)
    }

    fn sweep(&self, gpu: &Gpu, fns: &[CheckedFn], trial: Trial) -> Result<Sweeps> {
        let start = Instant::now();
        let s = gpu.stream();
        let table = s.alloc_zeros::<f32>(VALUES as usize)?;
        let out = s.clone_htod(&[0, NONE, 0].repeat(CheckedFn::FAST.len()))?;
        let params = |f: CheckedFn| FnProbeParams {
            sigma: dptr(&table, s),
            table: dptr(&table, s),
            out: dptr(&out, s) + 12 * u64::from(f.code()),
            function: f.code(),
            guard: trial.guard,
            poison: match trial.poison {
                Some((g, i)) if g == f => i,
                _ => NONE,
            },
            reserved: 0,
        };
        let launch = |k: &Kernel, grid: u32, p: FnProbeParams| {
            let mut value = p;
            let mut args = [(&raw mut value).cast::<std::ffi::c_void>()];
            // SAFETY: the entry takes an `FnProbeParams` by value (bound above); `table`
            // holds 2¹⁶ f32 and `out` three words a function, both live until the
            // read-back below has synchronised.
            unsafe { k.launch(s, [grid, 1, 1], &mut args) }
        };
        if fns.contains(&CheckedFn::Gate) {
            launch(&self.table, VALUES / THREADS, params(CheckedFn::Gate))?;
        }
        for &f in fns {
            match f {
                CheckedFn::Gate => launch(&self.gate, VALUES, params(f))?,
                CheckedFn::Round => launch(&self.round, VALUES, params(f))?,
                _ => launch(&self.unary, VALUES / THREADS, params(f))?,
            }
        }
        let words = s.clone_dtoh(&out)?;
        let elapsed = start.elapsed();
        let sweeps = fns
            .iter()
            .map(|&f| {
                let j = f.code() as usize;
                Sweep {
                    function: f,
                    mismatches: words[3 * j],
                    first: words[3 * j + 1],
                    f64_results: words[3 * j + 2],
                }
            })
            .collect();
        Ok(Sweeps { sweeps, elapsed })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageArch, ImageSource};

    fn sweep(f: CheckedFn, mismatches: u32, first: u32) -> Sweep {
        Sweep {
            function: f,
            mismatches,
            first,
            f64_results: 0,
        }
    }

    /// Both profiles' finalize and many-row kernels round through `round_bf16`, so both
    /// check it; only the fast profile takes the logistic functions' f32 path.
    #[test]
    fn each_profile_checks_what_its_kernels_take() {
        assert_eq!(CheckedFn::EXACT, [CheckedFn::Round]);
        for f in [
            CheckedFn::Sigmoid,
            CheckedFn::Silu,
            CheckedFn::Gate,
            CheckedFn::Round,
        ] {
            assert!(CheckedFn::FAST.contains(&f), "{f:?}");
        }
    }

    #[test]
    fn a_differing_input_refuses_naming_the_function_and_the_input() {
        let clean = CheckedFn::FAST.map(|f| sweep(f, 0, NONE));
        assert!(verdict(&clean).is_ok());
        let mut bad = clean;
        bad[2] = sweep(CheckedFn::Gate, 3, 0x3f80_c000);
        let e = verdict(&bad).expect_err("a differing gate input opens the fast profile");
        let text = e.to_string();
        assert!(text.contains("bf16(n * sigmoid(z))"), "{text}");
        assert!(text.contains("n = 0x3f80"), "{text}");
        assert!(text.contains("z = 0xc000"), "{text}");
        bad[2] = sweep(CheckedFn::Gate, 0, NONE);
        bad[0] = sweep(CheckedFn::Sigmoid, 1, 0x00ff);
        let text = verdict(&bad)
            .expect_err("a differing σ opens it")
            .to_string();
        assert!(
            text.contains("bf16(sigmoid(x))") && text.contains("x = 0x00ff"),
            "{text}"
        );
    }

    /// The device and the probe image of its own architecture and of the family, or
    /// `None` after saying why the test does not run.
    fn device(test: &str) -> Option<(Gpu, Vec<(ImageArch, KernelModule)>)> {
        if !Gpu::available() {
            eprintln!("SKIPPED {test}: no CUDA device on this machine (a GPU session runs it)");
            return None;
        }
        let Some(dir) = std::env::var_os("EIDOLA_ENGINE_KERNELS_DIR") else {
            eprintln!("SKIPPED {test}: EIDOLA_ENGINE_KERNELS_DIR is not set");
            return None;
        };
        let dir = KernelDir::new(dir);
        let gpu = Gpu::open(0).expect("open device 0");
        let exact = gpu.image_arch().expect("a device the images target");
        let mut archs = vec![exact];
        if exact != ImageArch::Sm100f {
            archs.push(ImageArch::Sm100f);
        }
        let images = archs
            .into_iter()
            .map(|arch| {
                let m = KernelModule::load_from(
                    &gpu,
                    &dir,
                    Qwen4FnProbe::IMAGE,
                    ImageSource::Cubin(arch),
                )
                .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
                (arch, m)
            })
            .collect();
        Some((gpu, images))
    }

    /// Every input of the three functions equals the f64 function's at the kernels'
    /// guard, for the device's own image and the family image; at a guard of zero some
    /// differ (the sweep sees what the guard is for); `round_bf16` equals `ds::bf16_round`
    /// over every f32, NaN as a class; and a flipped input of each refuses the profile,
    /// named.
    #[test]
    fn the_f32_path_equals_the_f64_functions_on_the_device() {
        let Some((gpu, images)) = device("the_f32_path_equals_the_f64_functions_on_the_device")
        else {
            return;
        };
        for (arch, m) in images {
            let probe = Qwen4FnProbe::from_module(m).unwrap();
            let s = probe
                .verify(&gpu, &CheckedFn::FAST)
                .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
            for w in &s.sweeps {
                println!(
                    "{arch:?} {}: {} inputs, {} left to f64 (NaN inputs for rounding)",
                    w.function.name(),
                    w.function.inputs(),
                    w.f64_results
                );
            }
            // The boot check's time, warm.
            let warm = probe.verify(&gpu, &CheckedFn::FAST).unwrap();
            let exact = probe.verify(&gpu, &CheckedFn::EXACT).unwrap();
            println!(
                "{arch:?}: the fast profile's sweeps took {:?} (first {:?}), the exact \
                 profile's {:?}",
                warm.elapsed, s.elapsed, exact.elapsed
            );
            let bare = probe
                .sweep(
                    &gpu,
                    &CheckedFn::FAST[..3],
                    Trial {
                        guard: 0,
                        poison: None,
                    },
                )
                .unwrap();
            for w in &bare.sweeps {
                println!(
                    "{arch:?} {} at guard 0: {} differ",
                    w.function.name(),
                    w.mismatches
                );
            }
            assert!(
                verdict(&bare.sweeps).is_err(),
                "{arch:?}: no input differs without the guard: the sweep cannot see one"
            );
            for (f, i) in [
                (CheckedFn::Sigmoid, 0x3f80),
                (CheckedFn::Silu, 0xc0a0),
                (CheckedFn::Gate, 0x3f80_3f80),
                (CheckedFn::Round, 0x3fc0_8000),
            ] {
                let poisoned = probe
                    .sweep(
                        &gpu,
                        &CheckedFn::FAST,
                        Trial {
                            guard: NONE,
                            poison: Some((f, i)),
                        },
                    )
                    .unwrap();
                let e = verdict(&poisoned.sweeps).expect_err("a flipped input opens the profile");
                let text = e.to_string();
                assert!(
                    text.contains(f.name()) && text.contains(&f.describe(i)),
                    "{arch:?}: {text}"
                );
            }
        }
    }
}
