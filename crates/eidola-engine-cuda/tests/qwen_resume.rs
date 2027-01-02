//! Conversations paused, and resumed after others have filled the state pool
//! (`support/resume.rs`), for Qwen3.8 and Qwen4, at every place in a block an answer can
//! be cut, its answer continued (and its next turn asked after that) or its next turn asked.
//! The resumed request starts from the snapshot taken before the pause, and gives the tokens
//! and the logits' bits of a request nothing interrupted. On the committed synthetic fixtures: no checkpoint.
//!
//! On a GPU, each model in two arrangements:
//!
//! - its exact profile beside the CPU reference executor, every step equal to it in its
//!   tokens, logits and state images (`qwen_common::pair`, `qwen4_common::pair`);
//! - its fast profile replaying graphs, as it is served (Qwen4 with its prompts' chunked
//!   spans and the recurrence overlapped), held to its own uninterrupted run.
//!
//! Without one: a few cuts on the exact profiles' kernels compiled for the host, beside the
//! CPU reference executor. The ignored tests run every cut on the reference executors alone,
//! and Qwen4's served arrangement on the host. And the check itself is held to failing when
//! the pool is never short, and when the prompt is computed again instead of resumed.
//!
//! The GPU tests are skipped, saying why, without a device or `EIDOLA_ENGINE_KERNELS_DIR`;
//! with `EIDOLA_REQUIRE_DEVICE=1` they fail instead.

// Both models' helpers include the same support files.
#![allow(clippy::duplicate_mod)]

mod qwen4_common;
mod qwen_common;
#[path = "support/resume.rs"]
mod resume;

use eidola_engine::executor::{Executor, ExecutorError, StepInput, StepOutput};
use eidola_engine::spec::ModelSpec;
use eidola_engine_cpu::qwen::QwenCpuExecutor;
use eidola_engine_cpu::qwen4::Qwen4CpuExecutor;
use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::{CudaGraphs, DecodePath, QwenCudaExecutor, QwenDevice, QwenProfile};
use eidola_engine_cuda::qwen4::device::Qwen4Device;
use eidola_engine_cuda::qwen4::executor::{self as qwen4, Qwen4CudaExecutor};
use resume::{
    AMPLE, BLOCK, Case, KV_BLOCKS, MAX_LEN, PAUSED, Resume, SLOTS, check, inside_drafts, tight,
};

/// Drafts a step, as both models are served.
const DRAFTS: u32 = 3;
/// The ids a run may sample: nearly the fixture's whole vocabulary, where its drafts are
/// rarely accepted; or three, where some are.
const VOCABULARIES: [u32; 2] = [500, 3];
/// Those tried, until one gives enough, for answers that end inside accepted drafts: how often a fixture's
/// drafts are accepted depends on it, and not in one direction (of two ids, Qwen3.8's
/// fixtures accept most and Qwen4's almost none).
const DRAFTED: [u32; 3] = [3, 2, 4];

/// Conversations cut at every place in a block, at both vocabularies, on the executors
/// `make(buffers, vocabulary)`.
fn run<E: Executor>(name: &str, make: &dyn Fn(u32, u32) -> E) {
    run_cuts(name, &VOCABULARIES, &every_cut(), make);
}

fn every_cut() -> Vec<u32> {
    (0..BLOCK).collect()
}

/// A few cuts, where a launch is a loop on the processor.
fn run_few<E: Executor>(name: &str, make: &dyn Fn(u32, u32) -> E) {
    run_cuts(name, &VOCABULARIES[1..], &[0, 1, 7, 15], make);
}

/// Conversations cut at `cuts`, both ways on, in a pool of what everyone resumes from. Then
/// some whose answer ends inside the drafts its last step accepted, past a boundary: their
/// prompts are chosen for it, from what the executor itself accepts, so it does not rest on
/// how often a fixture's drafts are.
fn run_cuts<E: Executor>(
    name: &str,
    vocabularies: &[u32],
    cuts: &[u32],
    make: &dyn Fn(u32, u32) -> E,
) {
    for &vocab in vocabularies {
        for resume in [Resume::Continued, Resume::NextTurn] {
            // Apart by a run's number of them, so that each run has cuts all over a block.
            let runs = cuts.len().div_ceil(PAUSED);
            let runs: Vec<_> = (0..runs)
                .map(|first| {
                    let cuts: Vec<u32> = cuts.iter().copied().skip(first).step_by(runs).collect();
                    let prompts = (0..cuts.len() as u64).collect();
                    (cuts, prompts)
                })
                .collect();
            run_all(name, vocab, resume, &runs, make);
        }
    }
    for resume in [Resume::Continued, Resume::NextTurn] {
        let most = cuts.len().min(PAUSED);
        let (mut vocab, mut cut, mut prompts) = (0, 0, Vec::new());
        for ids in DRAFTED {
            let (at, found) = inside_drafts(&|buffers| make(buffers, ids), ids, resume, most);
            if found.len() > prompts.len() {
                (vocab, cut, prompts) = (ids, at, found);
            }
            if prompts.len() == most {
                break;
            }
        }
        assert!(
            !prompts.is_empty(),
            "{name}, {resume:?}: no step accepted a draft past the boundary"
        );
        let name = format!("{name}, ending inside drafts");
        let run = (vec![cut; prompts.len()], prompts);
        let saved = run_all(&name, vocab, resume, &[run], make);
        assert!(
            saved > 0,
            "{name}, {resume:?}: no snapshot was saved from the slot"
        );
    }
}

/// Runs the cuts and prompts of each of `runs`, says what they did, and returns how many of
/// their snapshots were saved from the slot.
fn run_all<E: Executor>(
    name: &str,
    vocab: u32,
    resume: Resume,
    runs: &[(Vec<u32>, Vec<u64>)],
    make: &dyn Fn(u32, u32) -> E,
) -> u64 {
    let (mut resumed, mut logits, mut saved, mut steps) = (0, 0, 0, 0);
    let (mut proposed, mut accepted) = (0, 0);
    let mut pressure = Vec::new();
    for (cuts, prompts) in runs {
        let case = Case {
            cuts,
            prompts,
            resume,
            buffers: tight(cuts.len()),
            stranger: false,
        };
        let t = check(&|buffers| make(buffers, vocab), vocab, &case)
            .unwrap_or_else(|e| panic!("{name}, {vocab} ids, {resume:?}: {e}"));
        resumed += t.resumed;
        logits += t.logits;
        saved += t.saved;
        steps += t.steps;
        proposed += t.proposed;
        accepted += t.accepted;
        pressure.push(format!("{} to {}", t.taken, t.left));
    }
    // A continued conversation goes on a second time, with its next turn.
    let each = 1 + usize::from(resume == Resume::Continued);
    let paused: usize = runs.iter().map(|(cuts, _)| cuts.len()).sum();
    assert_eq!(resumed, paused * each);
    eprintln!(
        "ok      {name}, {vocab} ids, {resume:?}: {resumed} resumed from their snapshots; \
         taken back in each pause, to those left at its start: {}; {logits} tokens' logits \
         equal; {accepted} of {proposed} drafts accepted; {saved} of {paused} snapshots \
         saved inside accepted drafts; {steps} steps",
        pressure.join(", ")
    );
    saved
}

/// Qwen3.8's reference executor, on the thread's fixture.
fn qwen_reference(buffers: u32, vocab: u32) -> QwenCpuExecutor {
    use qwen_common::pair::{Geometry, cpu_config, fixture};
    let mut c = cpu_config(&Geometry {
        blocks: KV_BLOCKS,
        buffers,
        ..Geometry::plain(DRAFTS)
    });
    c.block_size = BLOCK;
    c.num_state_slots = SLOTS;
    c.max_model_len = MAX_LEN;
    c.sampleable_vocab_size = vocab;
    QwenCpuExecutor::new(fixture(), c)
}

/// Qwen4's reference executor.
fn qwen4_reference(buffers: u32, vocab: u32) -> Qwen4CpuExecutor {
    use qwen4_common::pair::{Geometry, cpu_config, fixture};
    let mut c = cpu_config(&Geometry {
        blocks: KV_BLOCKS,
        buffers,
        ..Geometry::plain(DRAFTS)
    });
    c.block_size = BLOCK;
    c.num_state_slots = SLOTS;
    c.max_model_len = MAX_LEN;
    c.sampleable_vocab_size = vocab;
    Qwen4CpuExecutor::new(fixture(), c)
}

/// Qwen3.8's pair on `dev`.
fn qwen_pair<D: QwenDevice>(dev: D, buffers: u32, vocab: u32) -> qwen_common::pair::Pair<D> {
    use qwen_common::pair::Pair;
    let cpu = qwen_reference(buffers, vocab);
    let cuda = qwen_alone(dev, buffers, vocab);
    assert_eq!(cpu.spec(), cuda.spec());
    Pair {
        cpu,
        cuda,
        steps: 0,
        compared_logits: 0,
        compared_images: 0,
        accepted: [0; 8],
    }
}

/// Qwen4's pair on `dev`.
fn qwen4_pair<D: Qwen4Device>(dev: D, buffers: u32, vocab: u32) -> qwen4_common::pair::Pair<D> {
    use qwen4_common::pair::{Geometry, Pair, cuda_config, fixture, on_thread_path};
    let cpu = qwen4_reference(buffers, vocab);
    let mut d = cuda_config(&Geometry {
        blocks: KV_BLOCKS,
        buffers,
        ..Geometry::plain(DRAFTS)
    });
    d.block_size = BLOCK;
    d.num_state_slots = SLOTS;
    d.max_model_len = MAX_LEN;
    d.sampleable_vocab_size = vocab;
    let mut cuda = Qwen4CudaExecutor::new(dev, &fixture(), d).expect("the executor");
    on_thread_path(&mut cuda);
    assert_eq!(cpu.spec(), cuda.spec());
    Pair {
        cpu,
        cuda,
        steps: 0,
        compared_logits: 0,
        compared_images: 0,
        compared_drafts: 0,
        accepted: [0; 8],
        plain_steps: 0,
        plain_rung_steps: 0,
    }
}

/// Qwen3.8 alone, on the thread's path and fixture.
fn qwen_alone<D: QwenDevice>(dev: D, buffers: u32, vocab: u32) -> QwenCudaExecutor<D> {
    use qwen_common::pair::{Geometry, cuda_config, fixture};
    let mut d = cuda_config(&Geometry {
        blocks: KV_BLOCKS,
        buffers,
        ..Geometry::plain(DRAFTS)
    });
    d.block_size = BLOCK;
    d.num_state_slots = SLOTS;
    d.max_model_len = MAX_LEN;
    d.sampleable_vocab_size = vocab;
    let mut ex = QwenCudaExecutor::new(dev, &fixture(), d).expect("the executor");
    qwen_common::apply_path(&mut ex);
    ex
}

/// Qwen4 as it is served, on the thread's path: its prompts' spans chunked, the recurrence
/// beside them.
fn qwen4_served<D: Qwen4Device>(dev: D, buffers: u32, vocab: u32) -> Replays<Qwen4CudaExecutor<D>> {
    use qwen4_common::pair::{Geometry, cuda_config_for, fixture_hybrid, on_thread_path};
    let model = fixture_hybrid();
    let g = Geometry {
        blocks: KV_BLOCKS,
        buffers,
        ..Geometry::plain(DRAFTS)
    };
    let mut d = cuda_config_for(&g, &model);
    d.block_size = BLOCK;
    d.num_state_slots = SLOTS;
    d.max_model_len = MAX_LEN;
    d.record = false;
    d.span_hybrid = true;
    d.dn_overlap = true;
    d.sampleable_vocab_size = vocab;
    let mut ex = Qwen4CudaExecutor::new(dev, &model, d).expect("the executor");
    on_thread_path(&mut ex);
    Replays {
        inner: ex,
        execute: |ex, step| {
            let before = qwen4_common::pair::rung_steps(ex);
            let out = ex.execute(step)?;
            qwen4_common::pair::count_rung_steps(ex, before);
            Ok(out)
        },
    }
}

/// Counts the steps an executor alone replays from a graph, as its pair does.
struct Replays<E> {
    inner: E,
    /// Runs a step and counts it.
    execute: fn(&mut E, &StepInput) -> Result<StepOutput, ExecutorError>,
}

impl<E: Executor> Executor for Replays<E> {
    fn spec(&self) -> &ModelSpec {
        self.inner.spec()
    }

    fn execute(&mut self, step: &StepInput) -> Result<StepOutput, ExecutorError> {
        (self.execute)(&mut self.inner, step)
    }
}

/// [`qwen_alone`], its rung steps counted ([`qwen_common::rung_steps`]).
fn qwen_served<D: QwenDevice>(dev: D, buffers: u32, vocab: u32) -> Replays<QwenCudaExecutor<D>> {
    Replays {
        inner: qwen_alone(dev, buffers, vocab),
        execute: |ex, step| {
            let before = ex.decode_stats().replay;
            let out = ex.execute(step)?;
            qwen_common::note_rung_steps(ex.decode_stats().replay - before);
            Ok(out)
        },
    }
}

// ---- on a GPU ----

#[test]
fn qwen38_resumes_under_pressure_on_the_device() {
    let Some(dir) = qwen_common::device_kernels("qwen38_resumes_under_pressure_on_the_device")
    else {
        return;
    };
    let open = |profile| {
        eidola_engine_cuda::qwen::cuda::CudaDevice::open(0, &KernelDir::new(&dir), profile)
            .expect("the device")
    };
    run("Qwen3.8, exact, beside the CPU reference", &|b, v| {
        qwen_pair(open(QwenProfile::Exact), b, v)
    });
    let before = qwen_common::rung_steps();
    qwen_common::with_fixture_256(|| {
        qwen_common::with_path(CudaGraphs::On, DecodePath::Replay, || {
            run("Qwen3.8, fast, replaying graphs", &|b, v| {
                qwen_served(open(QwenProfile::Fast), b, v)
            });
        });
    });
    let n = qwen_common::rung_steps() - before;
    eprintln!("{n} steps replayed a graph");
    assert!(n > 0, "no step replayed a graph");
}

#[test]
fn qwen4_resumes_under_pressure_on_the_device() {
    let Some(dir) = qwen4_common::device_kernels("qwen4_resumes_under_pressure_on_the_device")
    else {
        return;
    };
    let open = |profile| {
        eidola_engine_cuda::qwen4::cuda::open_profile(0, &KernelDir::new(&dir), profile)
            .expect("the device")
    };
    run("Qwen4, exact, beside the CPU reference", &|b, v| {
        qwen4_pair(open(QwenProfile::Exact), b, v)
    });
    let n = qwen4_common::pair::on_path(qwen4::DecodePath::Replay, || {
        run("Qwen4, as served, replaying graphs", &|b, v| {
            qwen4_served(open(QwenProfile::Fast), b, v)
        });
    });
    eprintln!("{n} steps replayed a graph");
    assert!(n > 0, "no step replayed a graph");
}

// ---- without one ----

#[test]
#[ignore = "every cut, half a minute and more of a processor"]
fn qwen38_resumes_under_pressure_on_the_reference_executor() {
    run_cuts(
        "Qwen3.8, the CPU reference",
        &[3],
        &every_cut(),
        &qwen_reference,
    );
}

/// On the fixture the fast profile runs on, whose drafts are accepted far less often.
#[test]
#[ignore = "every cut, a minute and more of a processor"]
fn qwen38_resumes_under_pressure_on_the_wide_reference_executor() {
    qwen_common::with_fixture_256(|| {
        run_cuts(
            "Qwen3.8, 256-wide, the CPU reference",
            &[3],
            &every_cut(),
            &qwen_reference,
        );
    });
}

#[test]
#[ignore = "every cut, half a minute and more of a processor"]
fn qwen4_resumes_under_pressure_on_the_reference_executor() {
    run_cuts(
        "Qwen4, the CPU reference",
        &[3],
        &every_cut(),
        &qwen4_reference,
    );
}

#[test]
fn qwen38_resumes_under_pressure_on_the_compiled_kernels() {
    let Some(lib) = qwen_common::library() else {
        return;
    };
    let dev = || qwen_common::host_device(lib.clone());
    run_few("Qwen3.8, exact, compiled for the host", &|b, v| {
        qwen_pair(dev(), b, v)
    });
}

#[test]
fn qwen4_resumes_under_pressure_on_the_compiled_kernels() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let dev = || qwen4_common::pair::host_device(lib.clone());
    run_few("Qwen4, exact, compiled for the host", &|b, v| {
        qwen4_pair(dev(), b, v)
    });
}

/// Qwen4's served arrangement, each fast form computing the exact profile's values.
#[test]
#[ignore = "minutes of a processor standing in for a GPU"]
fn qwen4_resumes_under_pressure_as_served_on_the_compiled_kernels() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let dev = || qwen4_common::pair::host_device_fast(lib.clone());
    let n = qwen4_common::pair::on_path(qwen4::DecodePath::Replay, || {
        run_cuts(
            "Qwen4, as served, compiled for the host",
            &[3],
            &[7, 8],
            &|b, v| qwen4_served(dev(), b, v),
        );
    });
    assert!(n > 0, "no step replayed a graph");
}

/// What the check refuses, for both models: a pool with room for every snapshot, and a
/// prompt computed again because nothing of the conversation could be reached.
#[test]
fn a_run_that_shows_nothing_is_refused() {
    fn refused<E: Executor>(make: &dyn Fn(u32, u32) -> E) {
        let good = Case {
            cuts: &[3, 8],
            prompts: &[0, 1],
            resume: Resume::Continued,
            buffers: tight(2),
            stranger: false,
        };
        let roomy = Case {
            buffers: AMPLE,
            ..good
        };
        let stranger = Case {
            stranger: true,
            ..good
        };
        let run = |case| check(&|b| make(b, 500), 500, &case);
        run(good).expect("the same run in a pool that is short");
        for (case, why) in [
            (roomy, "the state pool was not under pressure"),
            (stranger, "its prompt was computed again"),
        ] {
            let e = run(case).expect_err("nothing was shown");
            assert!(e.contains(why), "{e}");
        }
    }
    refused(&qwen_reference);
    refused(&qwen4_reference);
}
