//! The Qwen4 CUDA executor in its fast profile on a GPU, over the fixture widened to the
//! fast attention's head width: one greedy request's tokens, and every logits row, the
//! same whatever shares its batch, however chunked, with a cache hit or without, at every
//! draft width and after an idle scrub; a conversation's turns resumed at the chunked
//! DeltaNet recurrence's boundaries, through the host tier and not, every logits row the
//! same as its prefix's from the start; a state saved from a slot's tail, or stored by a
//! prefill split across steps, the bits one row stores; the memory scan after every step,
//! and with the overlap on and off (`qwen4_common::fast`); eagerly, and with uniform
//! decode steps padded to their rungs both launched directly and replayed from graphs.
//! `EIDOLA_QWEN4_DEVICE_ONLY` narrows a run to the parts it names (`rungs` for the rung
//! paths). Skipped, saying why, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen4::executor::DecodePath;
use qwen4_common::fast;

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
    let part = qwen4_common::device_part;
    if part("batch_chunk_and_width") {
        fast::batch_chunk_and_width(&make);
        eprintln!("ok      batch_chunk_and_width");
    }
    if part("hits_and_scrubs") {
        fast::hits_and_scrubs(&make);
        eprintln!("ok      hits_and_scrubs");
    }
    if part("overlap_on_and_off") {
        fast::overlap_on_and_off(&make);
        eprintln!("ok      overlap_on_and_off");
    }
    if part("chunk_boundaries") {
        fast::chunk_boundaries(&make);
        eprintln!("ok      chunk_boundaries");
    }
    if part("saved_states") {
        fast::saved_states(&make);
        eprintln!("ok      saved_states");
    }
    if !part("rungs") {
        return;
    }
    // Uniform decode steps padded to their rungs, launched directly and replayed from
    // each rung's captured graph.
    for path in [DecodePath::Direct, DecodePath::Replay] {
        let n = qwen4_common::pair::on_path(path, || {
            if part("batch_chunk_and_width") {
                fast::batch_chunk_and_width(&make);
            }
            if part("hits_and_scrubs") {
                fast::hits_and_scrubs(&make);
            }
            if part("chunk_boundaries") {
                fast::chunk_boundaries(&make);
            }
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the same on rungs, {path:?} ({n} rung steps)");
    }
}
