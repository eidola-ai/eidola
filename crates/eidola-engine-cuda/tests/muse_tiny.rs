//! The Muse CUDA executor on a GPU, over the committed fixture with the released head
//! width. The exact profile equals the CPU reference executor step for step
//! (`muse_exec::scenarios`), eagerly and replaying its graphs. Both profiles are
//! reproducible between calls (`muse_exec::invariance`: alone and beside others, every
//! chunking and draft width, a width that follows the load, decoded and prefilled, after a
//! hit and fresh, past the split of the global layers' keys) and across the eager path, the rungs and their graphs. How far the fast
//! profile's logits are from the exact one's is printed. Skipped, saying why, without a
//! device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod muse_exec;

use eidola_engine_cuda::muse::cuda::CudaDevice;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::{Gpu, KernelDir};
use muse_exec::{DIRECT, EAGER, REPLAY, device, invariance, scenarios};

fn open(profile: QwenProfile) -> Option<impl Fn() -> CudaDevice> {
    let dir = device::kernels(&device::this_test(), Gpu::available())?;
    Some(move || CudaDevice::open(0, &KernelDir::new(&dir), profile).expect("the device"))
}

#[test]
fn muse_tiny_exact_equals_the_reference() {
    let Some(make) = open(QwenProfile::Exact) else {
        return;
    };
    for k in [0, 3, 15] {
        scenarios::all(&make, EAGER, k);
    }
}

#[test]
fn muse_tiny_exact_graphs_equal_the_reference() {
    let Some(make) = open(QwenProfile::Exact) else {
        return;
    };
    for k in [0, 15] {
        let n = scenarios::all(&make, REPLAY, k);
        assert!(n > 100, "{n} steps replayed a rung");
    }
    let n = scenarios::stepped(&make, REPLAY);
    assert!(n > 20, "{n} steps replayed a rung");
}

#[test]
fn muse_tiny_fast_is_reproducible() {
    let Some(make) = open(QwenProfile::Fast) else {
        return;
    };
    for k in [0, 15] {
        for path in [EAGER, REPLAY] {
            invariance::all(&make, path, k, 35);
            invariance::all(&make, path, k, 130);
            invariance::past_the_split(&make, path, k);
        }
        invariance::across_paths(&make, &[EAGER, DIRECT, REPLAY], k, 120);
        // And with the sliding layers' windows split.
        for path in [EAGER, REPLAY] {
            invariance::all(&make, path.split(), k, 120);
        }
    }
    invariance::widths(&make, REPLAY, &[0, 1, 2, 7, 15]);
    invariance::widths(&make, REPLAY.split(), &[0, 1, 2, 7, 15]);
    invariance::stepped(&make, EAGER);
    invariance::stepped(&make, REPLAY);
}

/// Decoding rows attend apart from a step's prefill with the bits they have beside it.
#[test]
fn muse_tiny_fast_apart_is_the_same() {
    let Some(make) = open(QwenProfile::Fast) else {
        return;
    };
    for k in [0, 3, 15] {
        for path in [EAGER, REPLAY, EAGER.split()] {
            invariance::apart(&make, path, k);
        }
    }
    invariance::stepped(&make, REPLAY.apart());
}

#[test]
fn muse_tiny_exact_is_reproducible() {
    let Some(make) = open(QwenProfile::Exact) else {
        return;
    };
    for k in [0, 15] {
        invariance::all(&make, REPLAY, k, 35);
        invariance::across_paths(&make, &[EAGER, DIRECT, REPLAY], k, 120);
    }
}

#[test]
fn muse_tiny_fast_is_near_exact() {
    let (Some(fast), Some(exact)) = (open(QwenProfile::Fast), open(QwenProfile::Exact)) else {
        return;
    };
    let said = invariance::deviation(&invariance::book(&fast), &invariance::book(&exact));
    eprintln!("muse_tiny fast against exact: {said}");
}
