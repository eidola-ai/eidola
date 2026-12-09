//! The Qwen4 CUDA executor in its fast profile on a GPU, over the fixture widened to the
//! fast attention's head width: one greedy request's tokens the same whatever shares its
//! batch, however chunked, with a cache hit or without, at every draft width and after an
//! idle scrub, the memory scan after every step (`qwen4_common::fast`); eagerly, and with
//! uniform decode steps padded to their rungs both launched directly and replayed from
//! graphs. Skipped, saying why, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen4::executor::DecodePath;
use qwen4_common::{fast, scenarios};

fn device(dir: &str) -> CudaDevice {
    eidola_engine_cuda::qwen4::cuda::open_profile(0, &KernelDir::new(dir), QwenProfile::Fast)
        .expect("the device")
}

#[test]
fn qwen4_fast_invariance_on_the_device() {
    if !eidola_engine_cuda::Gpu::available() {
        eprintln!(
            "SKIPPED qwen4_fast_invariance_on_the_device: no CUDA device on this machine (a \
             GPU session runs it)"
        );
        return;
    }
    let Ok(dir) = std::env::var("EIDOLA_ENGINE_KERNELS_DIR") else {
        eprintln!(
            "SKIPPED qwen4_fast_invariance_on_the_device: EIDOLA_ENGINE_KERNELS_DIR is not set"
        );
        return;
    };
    let make = || device(&dir);
    fast::batch_chunk_and_width(&make);
    eprintln!("ok      batch_chunk_and_width");
    fast::hits_and_scrubs(&make);
    eprintln!("ok      hits_and_scrubs");
    scenarios::drafts_across_scrubs(&make);
    eprintln!("ok      drafts_across_scrubs");
    // Uniform decode steps padded to their rungs, launched directly and replayed from
    // each rung's captured graph.
    for path in [DecodePath::Direct, DecodePath::Replay] {
        let n = qwen4_common::pair::on_path(path, || {
            fast::batch_chunk_and_width(&make);
            fast::hits_and_scrubs(&make);
            scenarios::drafts_across_scrubs(&make);
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the same on rungs, {path:?} ({n} rung steps)");
    }
}
