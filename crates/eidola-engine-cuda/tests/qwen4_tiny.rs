//! The Qwen4 CUDA executor in its exact profile on a GPU, held to the CPU reference
//! executor step for step through the real engine: the scenarios of `tests/qwen4_host.rs`
//! (`qwen4_common::scenarios`), eagerly, and with uniform decode steps padded to their
//! rungs both launched directly and replayed from graphs; and the eager scenarios again with
//! the overlap off (each eager pass launched after every table of its step is built), so
//! that both orders of the host's work give the reference's bits. Skipped, saying why,
//! without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen4::executor::DecodePath;
use qwen4_common::scenarios;

fn device(dir: &str) -> CudaDevice {
    eidola_engine_cuda::qwen4::cuda::open(0, &KernelDir::new(dir)).expect("the device")
}

#[test]
fn qwen4_tiny_scenarios_on_the_device() {
    if !eidola_engine_cuda::Gpu::available() {
        eprintln!(
            "SKIPPED qwen4_tiny_scenarios_on_the_device: no CUDA device on this machine (a GPU \
             session runs it)"
        );
        return;
    }
    let Ok(dir) = std::env::var("EIDOLA_ENGINE_KERNELS_DIR") else {
        eprintln!(
            "SKIPPED qwen4_tiny_scenarios_on_the_device: EIDOLA_ENGINE_KERNELS_DIR is not set"
        );
        return;
    };
    let make = || device(&dir);
    scenarios::one_request(make());
    eprintln!("ok      one_request");
    scenarios::chunkings(&make);
    eprintln!("ok      chunkings");
    scenarios::hits_and_pressure(&make);
    eprintln!("ok      hits_and_pressure");
    scenarios::past_the_budget(&make);
    eprintln!("ok      past_the_budget");
    scenarios::drafts_across_flushes(&make);
    eprintln!("ok      drafts_across_flushes");
    scenarios::mixed_widths(&make);
    eprintln!("ok      mixed_widths");
    scenarios::drafts_shed_under_pressure(&make);
    eprintln!("ok      drafts_shed_under_pressure");
    for path in [DecodePath::Direct, DecodePath::Replay] {
        let n = qwen4_common::pair::on_path(path, || {
            scenarios::chunkings(&make);
            scenarios::drafts_across_flushes(&make);
            scenarios::past_the_budget(&make);
            scenarios::hits_and_pressure(&make);
            scenarios::mixed_widths(&make);
            scenarios::drafts_shed_under_pressure(&make);
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the same on rungs, {path:?} ({n} rung steps)");
    }
}

#[test]
fn qwen4_tiny_scenarios_without_the_overlap_on_the_device() {
    if !eidola_engine_cuda::Gpu::available() {
        eprintln!(
            "SKIPPED qwen4_tiny_scenarios_without_the_overlap_on_the_device: no CUDA device on \
             this machine (a GPU session runs it)"
        );
        return;
    }
    let Ok(dir) = std::env::var("EIDOLA_ENGINE_KERNELS_DIR") else {
        eprintln!(
            "SKIPPED qwen4_tiny_scenarios_without_the_overlap_on_the_device: \
             EIDOLA_ENGINE_KERNELS_DIR is not set"
        );
        return;
    };
    let make = || device(&dir);
    qwen4_common::pair::with_overlap(false, || {
        scenarios::one_request(make());
        scenarios::chunkings(&make);
        scenarios::hits_and_pressure(&make);
        scenarios::past_the_budget(&make);
        scenarios::drafts_across_flushes(&make);
        scenarios::mixed_widths(&make);
        scenarios::drafts_shed_under_pressure(&make);
    });
    eprintln!("ok      the same without the overlap");
}
