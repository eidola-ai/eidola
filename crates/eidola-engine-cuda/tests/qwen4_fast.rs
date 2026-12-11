//! The Qwen4 CUDA executor in its fast profile on a GPU, over the fixture widened to the
//! fast attention's head width: one greedy request's tokens the same whatever shares its
//! batch, however chunked, with a cache hit or without, at every draft width and after an
//! idle scrub, the memory scan after every step, with the overlap on and off, and every
//! request's logits the same bits in steps of any budget and chunk
//! (`qwen4_common::fast`); eagerly, and with
//! uniform decode steps padded to their rungs both launched directly and replayed from
//! graphs. `EIDOLA_QWEN4_DEVICE_ONLY` narrows a run to the parts it names (`rungs` for the
//! rung paths). The chunked spans (`qwen4_common::hybrid`) over the fixture widened to the
//! chunked forward's DeltaNet widths: a request's logits the same bits whatever its batch,
//! budget, chunk, arrival, draft width and recurrence overlap, its tokens a cold run's
//! after a continuation hit, a misreported span and a branch, and after a preemption;
//! eagerly and with decode steps replayed from graphs. Skipped, saying why, without a
//! device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen4::executor::DecodePath;
use qwen4_common::{fast, hybrid, scenarios};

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
    if part("wide_steps") {
        fast::wide_steps(&make);
        eprintln!("ok      wide_steps");
    }
    if part("drafts_across_scrubs") {
        scenarios::drafts_across_scrubs(&make);
        eprintln!("ok      drafts_across_scrubs");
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
            if part("drafts_across_scrubs") {
                scenarios::drafts_across_scrubs(&make);
            }
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the same on rungs, {path:?} ({n} rung steps)");
    }
}

#[test]
fn qwen4_span_hybrid_on_the_device() {
    if !eidola_engine_cuda::Gpu::available() {
        eprintln!(
            "SKIPPED qwen4_span_hybrid_on_the_device: no CUDA device on this machine (a GPU \
             session runs it)"
        );
        return;
    }
    let Ok(dir) = std::env::var("EIDOLA_ENGINE_KERNELS_DIR") else {
        eprintln!("SKIPPED qwen4_span_hybrid_on_the_device: EIDOLA_ENGINE_KERNELS_DIR is not set");
        return;
    };
    let make = || device(&dir);
    let part = qwen4_common::device_part;
    if part("hybrid_budgets") {
        hybrid::budgets_and_interleavings(&make);
        eprintln!("ok      hybrid_budgets");
    }
    if part("hybrid_overlap") {
        hybrid::overlap_on_and_off(&make);
        eprintln!("ok      hybrid_overlap");
    }
    if part("hybrid_hits") {
        hybrid::hits_and_continuations(&make);
        eprintln!("ok      hybrid_hits");
    }
    if part("hybrid_preemption") {
        hybrid::preemption(&make);
        eprintln!("ok      hybrid_preemption");
    }
    if part("hybrid_partial_chunk") {
        hybrid::partial_chunk_blocks(&make);
        eprintln!("ok      hybrid_partial_chunk");
    }
    if !part("rungs") {
        return;
    }
    for path in [DecodePath::Direct, DecodePath::Replay] {
        let n = qwen4_common::pair::on_path(path, || {
            if part("hybrid_budgets") {
                hybrid::budgets_and_interleavings(&make);
            }
            if part("hybrid_overlap") {
                hybrid::overlap_on_and_off(&make);
            }
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the chunked spans on rungs, {path:?} ({n} rung steps)");
    }
}
