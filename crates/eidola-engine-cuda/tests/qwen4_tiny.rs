//! The Qwen4 CUDA executor in its exact profile on a GPU, held to the CPU reference
//! executor step for step through the real engine: the scenarios of `tests/qwen4_host.rs`
//! (`qwen4_common::scenarios`), eagerly, and with uniform decode steps padded to their
//! rungs both launched directly and replayed from graphs; and the eager scenarios again with
//! the overlap off (each eager pass launched after every table of its step is built), so
//! that both orders of the host's work give the reference's bits. `EIDOLA_QWEN4_DEVICE_ONLY`
//! narrows a run to the scenarios it names (`rungs` for the rung paths). Skipped, saying
//! why, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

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
    for (name, run) in parts(&make) {
        if qwen4_common::device_part(name) {
            run();
            eprintln!("ok      {name}");
        }
    }
    if !qwen4_common::device_part("rungs") {
        return;
    }
    for path in [DecodePath::Direct, DecodePath::Replay] {
        let n = qwen4_common::pair::on_path(path, || {
            for (name, run) in &parts(&make)[1..] {
                if qwen4_common::device_part(name) {
                    run();
                }
            }
        });
        assert!(n > 0, "{path:?}: no step ran on a rung");
        eprintln!("ok      the same on rungs, {path:?} ({n} rung steps)");
    }
}

/// A scenario by name, run on the device `make` opens.
type Part<'a> = (&'static str, Box<dyn Fn() + 'a>);

/// The scenarios by name, `one_request` first (the rung paths run the rest).
fn parts<'a>(make: &'a dyn Fn() -> CudaDevice) -> Vec<Part<'a>> {
    vec![
        (
            "one_request",
            Box::new(move || scenarios::one_request(make())),
        ),
        ("chunkings", Box::new(move || scenarios::chunkings(make))),
        (
            "hits_and_pressure",
            Box::new(move || scenarios::hits_and_pressure(make)),
        ),
        (
            "past_the_budget",
            Box::new(move || scenarios::past_the_budget(make)),
        ),
        (
            "drafts_across_flushes",
            Box::new(move || scenarios::drafts_across_flushes(make)),
        ),
        (
            "drafts_across_scrubs",
            Box::new(move || scenarios::drafts_across_scrubs(make)),
        ),
        (
            "mixed_widths",
            Box::new(move || scenarios::mixed_widths(make)),
        ),
        (
            "drafts_shed_under_pressure",
            Box::new(move || scenarios::drafts_shed_under_pressure(make)),
        ),
        (
            "draft_patterns",
            Box::new(move || scenarios::draft_patterns(make)),
        ),
        (
            "sampled_drafting_equals_plain",
            Box::new(move || scenarios::sampled_drafting_equals_plain(make)),
        ),
        (
            "sampled_drafting_across_hits",
            Box::new(move || scenarios::sampled_drafting_across_hits(make)),
        ),
    ]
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
        for (name, run) in parts(&make) {
            if qwen4_common::device_part(name) {
                run();
            }
        }
    });
    eprintln!("ok      the same without the overlap");
}
