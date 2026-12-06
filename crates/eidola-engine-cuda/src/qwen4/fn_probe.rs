//! The logistic functions' device check (`qwen4_fn_probe`): the fast profile's f32 path
//! for `bf16(σ(x))`, `bf16(silu(x))` and the gate `bf16(n · σ(z))` (`sigmoid_r` and its
//! kin in `csrc/qwen4_ops.cuh`) against the exact profile's f64 functions, over every
//! input each takes: the 2¹⁶ BF16 values, the 2³² gate pairs.
//!
//! The f32 path's bound (derived beside `kFnGuard`) says its guarded results equal the
//! f64 functions'; the sweep shows it on the device that serves, whose `ex2.approx` and
//! `rcp.approx` the bound only describes. [`super::cuda::open_profile`] runs
//! [`Qwen4FnProbe::verify`] before the fast profile opens and refuses the profile, naming
//! the function and its first differing input, if any input differs.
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

/// A function the fast profile's f32 path computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogisticFn {
    /// `bf16(σ(x))`.
    Sigmoid,
    /// `bf16(silu(x))`.
    Silu,
    /// `bf16(n · σ(z))`.
    Gate,
}

impl LogisticFn {
    pub const ALL: [LogisticFn; 3] = [LogisticFn::Sigmoid, LogisticFn::Silu, LogisticFn::Gate];

    /// `QW4_FN_*`.
    fn code(self) -> u32 {
        match self {
            LogisticFn::Sigmoid => 0,
            LogisticFn::Silu => 1,
            LogisticFn::Gate => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LogisticFn::Sigmoid => "bf16(sigmoid(x))",
            LogisticFn::Silu => "bf16(silu(x))",
            LogisticFn::Gate => "bf16(n * sigmoid(z))",
        }
    }

    /// The inputs the sweep covers.
    pub fn inputs(self) -> u64 {
        match self {
            LogisticFn::Gate => 1 << 32,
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
            LogisticFn::Gate => format!("n = {}, z = {}", bf16(i >> 16), bf16(i)),
            _ => format!("x = {}", bf16(i)),
        }
    }
}

/// One function's sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sweep {
    pub function: LogisticFn,
    /// Inputs whose f32-path result differs from the f64 function's.
    pub mismatches: u32,
    /// The least of them (meaningful when there are any).
    pub first: u32,
    /// Inputs the f32 path left to the f64 function.
    pub f64_results: u32,
}

/// The three sweeps and the time they took, launches to read-back.
#[derive(Clone, Copy, Debug)]
pub struct Sweeps {
    pub sweeps: [Sweep; 3],
    pub elapsed: Duration,
}

/// Refuses the sweeps if any input of any function differs, naming the function and its
/// first differing input.
pub fn verdict(sweeps: &[Sweep]) -> Result<()> {
    match sweeps.iter().find(|s| s.mismatches != 0) {
        None => Ok(()),
        Some(s) => Err(CudaError::new(format!(
            "the fast profile's {} differs from the exact profile's on this device at {} \
             inputs, first at {}; the fast profile does not open",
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
    poison: Option<(LogisticFn, u32)>,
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
            _module: m,
        })
    }

    /// Sweeps every input of the three functions at the kernels' guard and refuses (see
    /// [`verdict`]) if any differs.
    pub fn verify(&self, gpu: &Gpu) -> Result<Sweeps> {
        let sweeps = self.sweep(gpu, Trial::KERNELS)?;
        verdict(&sweeps.sweeps)?;
        Ok(sweeps)
    }

    fn sweep(&self, gpu: &Gpu, trial: Trial) -> Result<Sweeps> {
        let start = Instant::now();
        let s = gpu.stream();
        let table = s.alloc_zeros::<f32>(VALUES as usize)?;
        let fns = LogisticFn::ALL;
        let out = s.clone_htod(&[0, NONE, 0].repeat(fns.len()))?;
        let params = |f: LogisticFn| FnProbeParams {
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
        launch(&self.table, VALUES / THREADS, params(LogisticFn::Sigmoid))?;
        for f in fns {
            match f {
                LogisticFn::Gate => launch(&self.gate, VALUES, params(f))?,
                _ => launch(&self.unary, VALUES / THREADS, params(f))?,
            }
        }
        let words = s.clone_dtoh(&out)?;
        let elapsed = start.elapsed();
        let sweeps = std::array::from_fn(|j| Sweep {
            function: fns[j],
            mismatches: words[3 * j],
            first: words[3 * j + 1],
            f64_results: words[3 * j + 2],
        });
        Ok(Sweeps { sweeps, elapsed })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageArch, ImageSource};

    fn sweep(f: LogisticFn, mismatches: u32, first: u32) -> Sweep {
        Sweep {
            function: f,
            mismatches,
            first,
            f64_results: 0,
        }
    }

    #[test]
    fn a_differing_input_refuses_naming_the_function_and_the_input() {
        let clean = LogisticFn::ALL.map(|f| sweep(f, 0, NONE));
        assert!(verdict(&clean).is_ok());
        let mut bad = clean;
        bad[2] = sweep(LogisticFn::Gate, 3, 0x3f80_c000);
        let e = verdict(&bad).expect_err("a differing gate input opens the fast profile");
        let text = e.to_string();
        assert!(text.contains("bf16(n * sigmoid(z))"), "{text}");
        assert!(text.contains("n = 0x3f80"), "{text}");
        assert!(text.contains("z = 0xc000"), "{text}");
        bad[2] = sweep(LogisticFn::Gate, 0, NONE);
        bad[0] = sweep(LogisticFn::Sigmoid, 1, 0x00ff);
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
    /// differ (the sweep sees what the guard is for); and a flipped input refuses the
    /// profile, named.
    #[test]
    fn the_f32_path_equals_the_f64_functions_on_the_device() {
        let Some((gpu, images)) = device("the_f32_path_equals_the_f64_functions_on_the_device")
        else {
            return;
        };
        for (arch, m) in images {
            let probe = Qwen4FnProbe::from_module(m).unwrap();
            let s = probe
                .verify(&gpu)
                .unwrap_or_else(|e| panic!("{arch:?}: {e}"));
            for w in s.sweeps {
                println!(
                    "{arch:?} {}: {} inputs, {} left to f64",
                    w.function.name(),
                    w.function.inputs(),
                    w.f64_results
                );
            }
            // The boot check's time, warm.
            let warm = probe.verify(&gpu).unwrap();
            println!(
                "{arch:?}: the sweeps took {:?} (first {:?})",
                warm.elapsed, s.elapsed
            );
            let bare = probe
                .sweep(
                    &gpu,
                    Trial {
                        guard: 0,
                        poison: None,
                    },
                )
                .unwrap();
            for w in bare.sweeps {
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
                (LogisticFn::Sigmoid, 0x3f80),
                (LogisticFn::Silu, 0xc0a0),
                (LogisticFn::Gate, 0x3f80_3f80),
            ] {
                let poisoned = probe
                    .sweep(
                        &gpu,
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
