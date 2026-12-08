//! The `qwen4_ops` kernels on a device against `eidola-engine-model`'s `qwen4` reference,
//! on the cases the host check runs (`qwen4_common::cases`), for the device's own image and
//! the family image. Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::launch::dptr;
use qwen4_common::*;

#[test]
fn qwen4_ops_kernels_equal_the_model_crate_on_the_device() {
    let Some(su) = setup("qwen4_ops_kernels_equal_the_model_crate_on_the_device") else {
        return;
    };
    let jobs = cases::ops(0x9e4);
    for &arch in &su.archs {
        for fast in [false, true] {
            let mut ops = Ops::load(&su.gpu, &su.dir, arch);
            ops.fast = fast;
            run_on_device(&su.gpu, &ops, &jobs);
            println!("{arch:?} fast {fast}: {} qwen4_ops jobs match", jobs.len());
        }
    }
}

#[test]
fn qwen4_moe_kernels_equal_the_model_crate_on_the_device() {
    let Some(su) = setup("qwen4_moe_kernels_equal_the_model_crate_on_the_device") else {
        return;
    };
    let jobs = cases::moe_cases(0x40e);
    for &arch in &su.archs {
        for fast in [false, true] {
            let mut ops = Ops::load(&su.gpu, &su.dir, arch);
            ops.fast = fast;
            run_on_device(&su.gpu, &ops, &jobs);
            println!("{arch:?} fast {fast}: {} qwen4_moe jobs match", jobs.len());
        }
    }
}

/// The scores' lane tree shows in their bits: the index jobs with every score launch
/// through the mispaired tree (`eidola_qwen4_index_score_mispaired`) leave some job's
/// buffer unequal to the model crate's.
#[test]
fn a_mispaired_score_tree_differs_on_the_device() {
    let Some(su) = setup("a_mispaired_score_tree_differs_on_the_device") else {
        return;
    };
    let jobs = cases::index_cases(0x1d7);
    for &arch in &su.archs {
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        let s = su.gpu.stream();
        let mut differ = 0;
        for job in &jobs {
            let buffer = s.clone_htod(&job.arena).unwrap();
            let base = dptr(&buffer, s);
            for call in &job.calls {
                let call = call.moved_to(base);
                // SAFETY: every array of the call lies in `buffer`, which lives until the
                // read-back below has synchronised.
                unsafe {
                    match &call {
                        Call::IndexScore(p) => ops.index.index_score_mispaired(&su.gpu, p).unwrap(),
                        _ => ops.launch(&su.gpu, &call),
                    }
                }
            }
            let got = s.clone_dtoh(&buffer).unwrap();
            let label = format!("device, {arch:?}, mispaired");
            if std::panic::catch_unwind(|| job.verify(&got, &label)).is_err() {
                differ += 1;
            }
        }
        assert!(differ > 0, "{arch:?}: the mispaired tree matched every job");
        println!(
            "{arch:?}: the mispaired tree differs in {differ} of {} jobs",
            jobs.len()
        );
    }
}

/// The indexer's scores in either form, 16 lanes a group and a thread a group, leave the
/// same bytes at 1, 16, 64 and 256 rows, and the model crate's: every score launch of a
/// job through one form, then through the other.
#[test]
fn the_score_forms_are_one_on_the_device() {
    let Some(su) = setup("the_score_forms_are_one_on_the_device") else {
        return;
    };
    let jobs = cases::index_score_rows(0x5c0, &[1, 16, 64, 256]);
    for &arch in &su.archs {
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for job in &jobs {
            ops.score_groups = Some(false);
            let lanes = device_bytes(&su.gpu, &ops, job);
            ops.score_groups = Some(true);
            let groups = device_bytes(&su.gpu, &ops, job);
            if let Some(i) = (0..lanes.len()).find(|&i| lanes[i] != groups[i]) {
                panic!("{arch:?} {}: byte {i} differs between the forms", job.label);
            }
            job.verify(&groups, &format!("device, {arch:?}, a thread a group"));
        }
        println!("{arch:?}: both score forms equal at 1, 16, 64 and 256 rows");
    }
}

#[test]
fn qwen4_index_kernels_equal_the_model_crate_on_the_device() {
    let Some(su) = setup("qwen4_index_kernels_equal_the_model_crate_on_the_device") else {
        return;
    };
    let jobs = cases::index_cases(0x1d7);
    for &arch in &su.archs {
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        run_on_device(&su.gpu, &ops, &jobs);
        println!("{arch:?}: {} qwen4_index jobs match", jobs.len());
    }
}

/// The residual combine and norm's three forms on the device from one row to a prefill's
/// 2,048, for every source: each form's bytes equal the host's run of the executor's
/// vector form.
#[test]
fn the_mix_in_forms_equal_the_host() {
    let Some(su) = setup("the_mix_in_forms_equal_the_host") else {
        return;
    };
    let Some(lib) = library() else {
        return;
    };
    let mut ops: Vec<Ops> = su
        .archs
        .iter()
        .map(|&arch| Ops::load(&su.gpu, &su.dir, arch))
        .collect();
    for (seed, rows) in [
        (0x30u64, 1),
        (0x34, 64),
        (0x31, 1023),
        (0x32, 1024),
        (0x33, 2048),
    ] {
        for job in &cases::mixer_combine_rows(&mut Lcg(seed), 4, 2048, rows) {
            let want = host_bytes(&lib, job, &Call::grid);
            for o in &mut ops {
                for form in RowForm::ALL {
                    o.mix_in_form = Some(form);
                    let got = device_bytes(&su.gpu, o, job);
                    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                        panic!(
                            "{:?} {}, {form:?} form: byte {i} differs from the host's",
                            o.arch, job.label
                        );
                    }
                }
            }
        }
        println!("{rows} rows: every form equals the host's");
    }
}

/// The MoE finalize's three forms on the device from one row to a prefill's 2,048: each
/// form's bytes equal the host's run of the executor's vector form.
#[test]
fn the_finalize_forms_equal_the_host() {
    let Some(su) = setup("the_finalize_forms_equal_the_host") else {
        return;
    };
    let Some(lib) = library() else {
        return;
    };
    let mut ops: Vec<Ops> = su
        .archs
        .iter()
        .map(|&arch| Ops::load(&su.gpu, &su.dir, arch))
        .collect();
    for (seed, rows) in [
        (0x40u64, 1),
        (0x44, 64),
        (0x41, 1023),
        (0x42, 1024),
        (0x43, 2048),
    ] {
        for job in &cases::moe_finalize_rows_cases(&mut Lcg(seed), rows) {
            let want = host_bytes(&lib, job, &Call::grid);
            for o in &mut ops {
                for form in RowForm::ALL {
                    o.finalize_form = Some(form);
                    let got = device_bytes(&su.gpu, o, job);
                    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                        panic!(
                            "{:?} {}, {form:?} form: byte {i} differs from the host's",
                            o.arch, job.label
                        );
                    }
                }
            }
        }
        println!("{rows} rows: every finalize form equals the host's");
    }
}

/// The DeltaNet step's forms around its recurrence on the device, the exact and the fast
/// entries: a block a (position, key head) and a warp a (row, head), and the vector forms
/// (the executor's), each over every case of the step against the reference.
#[test]
fn the_deltanet_forms_equal_the_reference() {
    let Some(su) = setup("the_deltanet_forms_equal_the_reference") else {
        return;
    };
    let jobs = cases::dn_step(&mut Lcg(0xd6));
    for &arch in &su.archs {
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for form in [RowForm::Block, RowForm::Vec] {
            for fast in [false, true] {
                ops.dn_form = Some(form);
                ops.fast = fast;
                run_on_device(&su.gpu, &ops, &jobs);
                println!(
                    "{arch:?} fast {fast}, {form:?} form: {} DeltaNet step jobs match",
                    jobs.len()
                );
            }
        }
    }
    println!("every DeltaNet step form equals the reference");
}

/// The DeltaNet's step around its recurrence on one stream (`cases::dn_chain`):
/// `eidola_qwen4_dn_in`, the fast recurrence and `eidola_qwen4_dn_out`, each a
/// programmatic dependent launch, over runs whose live and tail rows the step reads and
/// `dn_out`'s copies rewrite, and whose norm reads the recurrence's output. Each run on
/// the device leaves the bytes of the three run one after another on the host: no launch
/// reads before the one before it has written, or writes before it has read.
#[test]
fn the_deltanet_step_keeps_its_order_on_the_device() {
    let Some(su) = setup("the_deltanet_step_keeps_its_order_on_the_device") else {
        return;
    };
    let Some(lib) = library() else {
        return;
    };
    let job = cases::dn_chain(&mut Lcg(0xd5));
    let want = host_bytes(&lib, &job, &Call::grid);
    assert_ne!(want, job.arena, "the step wrote nothing");
    for &arch in &su.archs {
        for fast in [false, true] {
            let mut ops = Ops::load(&su.gpu, &su.dir, arch);
            ops.fast = fast;
            for round in 0..16 {
                let got = device_bytes(&su.gpu, &ops, &job);
                if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                    panic!(
                        "{arch:?} fast {fast} round {round}: byte {i} differs from the host's run"
                    );
                }
            }
            println!("{arch:?} fast {fast}: 16 runs of the step equal the host's");
        }
    }
}

/// Runs the retained entry over the same arena as the production wrapper, including
/// padding and status words. Only the selected call is replaced.
fn retained_bytes(
    su: &Setup,
    ops: &Ops,
    job: &Job,
    reference: &eidola_engine_cuda::Kernel,
) -> Vec<u8> {
    use std::ffi::c_void;

    let stream = su.gpu.stream();
    let buffer = stream.clone_htod(&job.arena).unwrap();
    let base = dptr(&buffer, stream);
    for call in &job.calls {
        let call = call.moved_to(base);
        let param = match &call {
            Call::DnIn(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::DnOut(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::MixAct(p) => (
                p as *const _ as *mut c_void,
                [(p.rank + p.inject).div_ceil(256), p.rows, 1],
            ),
            Call::MixOut(p) => (
                p as *const _ as *mut c_void,
                [p.hidden.div_ceil(256), p.rows, 1],
            ),
            Call::MixIn(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::MoeFinalize(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::SwigluQuant(p) => (p as *const _ as *mut c_void, call.grid()),
            _ => {
                // SAFETY: the relocated arrays are in the live arena.
                unsafe { ops.launch(&su.gpu, &call) };
                continue;
            }
        };
        // SAFETY: the retained entry has the same parameter contract and grid;
        // every relocated array remains live until readback completes.
        unsafe { reference.launch_dependent(stream, param.1, &mut [param.0]) }.unwrap();
    }
    stream.clone_dtoh(&buffer).unwrap()
}

fn same_retained(su: &Setup, ops: &Ops, job: &Job, reference: &eidola_engine_cuda::Kernel) {
    let before = retained_bytes(su, ops, job, reference);
    let after = device_bytes(&su.gpu, ops, job);
    if before != after {
        let i = before.iter().zip(&after).position(|(a, b)| a != b).unwrap();
        panic!(
            "{} {:?} fast {}: byte {i}: {} != {}",
            job.label, ops.arch, ops.fast, before[i], after[i]
        );
    }
}

/// Every eager prefill row count through the serving step limit, including all
/// decode rungs and the DeltaNet staging allowance for 128 three-token folds.
/// Restore both arenas on the device, then compare every output byte
/// after each pair of launches; the shape cases also check all surrounding bytes.
fn retained_row_sweep(su: &Setup, ops: &Ops, job: &Job, reference: &eidola_engine_cuda::Kernel) {
    use cudarc::driver::sys;
    use std::ffi::c_void;

    assert_eq!(job.calls.len(), 1);
    assert!(!job.outputs.is_empty());
    let stream = su.gpu.stream();
    let initial = stream.clone_htod(&job.arena).unwrap();
    let before = stream.clone_htod(&job.arena).unwrap();
    let after = stream.clone_htod(&job.arena).unwrap();
    let initial_at = dptr(&initial, stream);
    let before_at = dptr(&before, stream);
    let after_at = dptr(&after, stream);
    let mut bytes_before = vec![0; job.outputs.iter().map(|o| o.want.len()).max().unwrap()];
    let mut bytes_after = bytes_before.clone();
    let limit = match job.calls[0] {
        Call::DnIn(p) => p.prep.positions,
        Call::DnOut(p) => p.norm.rows,
        Call::MixIn(p) => p.rows,
        Call::MixAct(p) => p.rows,
        Call::MixOut(p) => p.rows,
        Call::MoeFinalize(p) => p.rows,
        Call::SwigluQuant(p) => p.pairs / 8,
        _ => unreachable!(),
    };
    for rows in 0..=limit {
        let mut call = job.calls[0];
        match &mut call {
            Call::DnIn(p) => p.prep.positions = rows,
            Call::DnOut(p) => p.norm.rows = rows,
            Call::MixIn(p) => p.rows = rows,
            Call::MixAct(p) => p.rows = rows,
            Call::MixOut(p) => p.rows = rows,
            Call::MoeFinalize(p) => p.rows = rows,
            Call::SwigluQuant(p) => p.pairs = rows * 8,
            _ => panic!("not a row kernel"),
        }
        su.gpu.context().bind_to_thread().unwrap();
        // SAFETY: all three arenas are equally sized and stay live through readback.
        unsafe {
            sys::cuMemcpyDtoDAsync_v2(before_at, initial_at, job.arena.len(), stream.cu_stream())
                .result()
                .unwrap();
            sys::cuMemcpyDtoDAsync_v2(after_at, initial_at, job.arena.len(), stream.cu_stream())
                .result()
                .unwrap();
        }
        let old = call.moved_to(before_at);
        let (param, grid) = match &old {
            Call::DnIn(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::DnOut(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::MixIn(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::MixAct(p) => (
                p as *const _ as *mut c_void,
                [(p.rank + p.inject).div_ceil(256), p.rows, 1],
            ),
            Call::MixOut(p) => (
                p as *const _ as *mut c_void,
                [p.hidden.div_ceil(256), p.rows, 1],
            ),
            Call::MoeFinalize(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::SwigluQuant(p) => (p as *const _ as *mut c_void, old.grid()),
            _ => unreachable!(),
        };
        // SAFETY: the arenas hold the maximum shape; shrinking the row count leaves
        // every named array live. The retained entry takes the same parameter type.
        unsafe {
            // The row wrappers skip empty rows; DeltaNet still has independent
            // copies to run when its preparation or norm has no rows.
            if (rows != 0 || matches!(call, Call::DnIn(_) | Call::DnOut(_)))
                && grid[0] != 0
                && grid[1] != 0
            {
                reference
                    .launch_dependent(stream, grid, &mut [param])
                    .unwrap();
            }
            ops.launch(&su.gpu, &call.moved_to(after_at));
        }
        for output in &job.outputs {
            let n = output.want.len();
            let offset = u64::try_from(output.at).unwrap();
            // SAFETY: each output is within both live arenas, and the host buffers
            // are large enough and remain live until synchronization below.
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    bytes_before.as_mut_ptr().cast(),
                    before_at + offset,
                    n,
                    stream.cu_stream(),
                )
                .result()
                .unwrap();
                sys::cuMemcpyDtoHAsync_v2(
                    bytes_after.as_mut_ptr().cast(),
                    after_at + offset,
                    n,
                    stream.cu_stream(),
                )
                .result()
                .unwrap();
            }
            su.gpu.synchronize().unwrap();
            if bytes_before[..n] != bytes_after[..n] {
                let i = bytes_before[..n]
                    .iter()
                    .zip(&bytes_after[..n])
                    .position(|(a, b)| a != b)
                    .unwrap();
                panic!(
                    "{} {:?} fast {} rows {rows}: {} byte {i} differs",
                    job.label, ops.arch, ops.fast, output.what
                );
            }
        }
    }
    println!(
        "{} {:?} fast {}: every row count 0..={limit} matches retained bits",
        job.label, ops.arch, ops.fast
    );
}

#[test]
fn coalesced_deltanet_input_matches_retained_bits() {
    let Some(su) = setup("coalesced_deltanet_input_matches_retained_bits") else {
        return;
    };
    let mut jobs = cases::dn_step(&mut Lcg(0xd61));
    jobs.retain(|job| matches!(job.calls.first(), Some(Call::DnIn(_))));
    let shape = cases::DnShape {
        k_heads: 16,
        v_heads: 32,
        v_dim: 128,
        proj_pad: 0,
    };
    for (runs, new, fold) in [
        (128, 1, 0),
        (128, 4, 0),
        (128, 4, 3),
        (8, 256, 3),
        (128, 16, 3),
    ] {
        let runs = vec![
            cases::DnRun {
                hist: cases::DnHist::Live(0),
                fold: (0..fold).collect(),
                new,
            };
            runs
        ];
        jobs.push(cases::dn_in(&mut Lcg(0xd62), shape, &runs, 0, None));
    }
    jobs.push(cases::dn_in(
        &mut Lcg(0xd65),
        cases::DnShape {
            proj_pad: 5,
            ..shape
        },
        &vec![
            cases::DnRun {
                hist: cases::DnHist::Live(0),
                fold: vec![0, 1, 2],
                new: 4,
            };
            128
        ],
        1,
        None,
    ));
    // The projected BF16 rows include every encoding, including signed zeros,
    // subnormals, infinities and NaN payloads. Compare stored bits directly.
    let mut patterned = cases::dn_in(
        &mut Lcg(0xd66),
        shape,
        &[cases::DnRun {
            hist: cases::DnHist::Zero,
            fold: Vec::new(),
            new: 320,
        }],
        0,
        None,
    );
    let Call::DnIn(p) = patterned.calls[0] else {
        unreachable!()
    };
    let half = usize::try_from(p.conv.half).unwrap();
    let start = usize::try_from(p.conv.g.buf[half] - BASE).unwrap();
    let count =
        usize::try_from(p.conv.g.rows[half]).unwrap() * usize::try_from(p.conv.stride).unwrap();
    for i in 0..count {
        let bits = u16::try_from(i & 0xffff).unwrap().to_le_bytes();
        patterned.arena[start + 2 * i..start + 2 * i + 2].copy_from_slice(&bits);
    }
    patterned.label = "DeltaNet projected BF16 encodings".into();
    jobs.push(patterned);
    // Gate staging and preparation have independent item counts and error paths.
    // Exercise each on the specialized geometry, including invalid destinations
    // that suppress a copy without suppressing the corresponding gate outputs.
    for variant in 0..7 {
        let mut job = cases::dn_in(
            &mut Lcg(0xd64),
            shape,
            &[cases::DnRun {
                hist: cases::DnHist::State(0),
                fold: vec![0, 1],
                new: 9,
            }],
            1,
            None,
        );
        let Call::DnIn(p) = &mut job.calls[0] else {
            unreachable!()
        };
        match variant {
            0 => p.prep.positions = 0,
            1 => p.ab.g.items = 0,
            2 => p.ab.g.items = 3,
            3..=6 => {
                let (at, value) = match variant {
                    3 => (p.ab.g.src_buf, p.ab.staged),
                    4 => (p.ab.g.src_row, u32::MAX),
                    5 => (p.ab.g.dst_buf, 8),
                    _ => (p.ab.g.dst_row, u32::MAX),
                };
                let at = usize::try_from(at - BASE).unwrap();
                job.arena[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            _ => unreachable!(),
        }
        job.label = format!("DeltaNet gate staging boundary {variant}");
        jobs.push(job);
    }
    let sweep = cases::dn_in(
        &mut Lcg(0xd63),
        shape,
        &[cases::DnRun {
            hist: cases::DnHist::State(0),
            fold: Vec::new(),
            new: 2048 + 128 * 3,
        }],
        0,
        None,
    );
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_dn",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            let name = if fast {
                "eidola_qwen4_dn_in_vec_fast_reference"
            } else {
                "eidola_qwen4_dn_in_vec_reference"
            };
            let reference = module.kernel(name).unwrap();
            for job in &jobs {
                same_retained(&su, &ops, job, &reference);
            }
            retained_row_sweep(&su, &ops, &sweep, &reference);
        }
    }
}

#[test]
fn shared_mixer_factors_match_retained_bits() {
    let Some(su) = setup("shared_mixer_factors_match_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_ops",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module.kernel("eidola_qwen4_mix_in_vec_reference").unwrap();
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        for rows in [
            1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 511, 512, 1023, 1024, 2048,
        ] {
            for job in cases::mixer_combine_rows(&mut Lcg(0x51), 4, 2048, rows) {
                same_retained(&su, &ops, &job, &reference);
                if rows == 2048
                    && matches!(job.calls[0], Call::MixIn(p) if p.source == eidola_engine_cuda::qwen4::abi::MIX_PARTS && p.hn != 0)
                {
                    retained_row_sweep(&su, &ops, &job, &reference);
                }
            }
        }
        for (streams, hidden) in [(3, 203), (8, 4096), (1, 1), (1, 17)] {
            for job in cases::mixer_combine_rows(&mut Lcg(0x52), streams, hidden, 3) {
                same_retained(&su, &ops, &job, &reference);
            }
        }
    }
}

#[test]
fn shared_finalize_factors_match_retained_bits() {
    let Some(su) = setup("shared_finalize_factors_match_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_moe",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module
            .kernel("eidola_qwen4_moe_finalize_vec_reference")
            .unwrap();
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        for rows in [
            1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 511, 512, 1023, 1024, 2048,
        ] {
            let job = cases::moe_sum_order(&mut Lcg(0x53), rows, 2048, 8, 4);
            same_retained(&su, &ops, &job, &reference);
            if rows == 2048 {
                retained_row_sweep(&su, &ops, &job, &reference);
            }
        }
        for job in cases::moe_finalize_rows_cases(&mut Lcg(0x54), 3) {
            same_retained(&su, &ops, &job, &reference);
        }
    }
}

#[test]
fn vector_mixer_output_matches_retained_bits() {
    use eidola_engine_cuda::qwen4::abi::MixOutParams;

    let Some(su) = setup("vector_mixer_output_matches_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_ops",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            let reference = module
                .kernel(if fast {
                    "eidola_qwen4_mix_out_fast_reference"
                } else {
                    "eidola_qwen4_mix_out_reference"
                })
                .unwrap();
            for (rows, streams, hidden, pad) in [
                (1, 4, 2048, 0),
                (2, 4, 2048, 0),
                (3, 4, 2048, 0),
                (4, 4, 2048, 0),
                (8, 4, 2048, 0),
                (16, 4, 2048, 0),
                (32, 4, 2048, 0),
                (64, 4, 2048, 0),
                (128, 4, 2048, 0),
                (129, 4, 2048, 0),
                (256, 4, 2048, 0),
                (511, 4, 2048, 0),
                (512, 4, 2048, 0),
                (1023, 4, 2048, 0),
                (1024, 4, 2048, 0),
                (2048, 4, 2048, 0),
                (129, 3, 203, 5),
                (129, 8, 4096, 0),
                (129, 1, 1, 1),
                (129, 4, 2048, 3),
                (129, 2, 17, 0),
            ] {
                let mut a = Arena::default();
                let mut g = Lcg(0x55);
                let width = streams * hidden + pad;
                let inputs = if rows == 129 && streams == 4 && hidden == 2048 && pad == 0 {
                    // Every BF16 bit pattern, including subnormals, infinities and
                    // NaN payloads, reaches the vectorized logistic path.
                    (0..rows * width)
                        .map(|i| u16::try_from(i % 65536).unwrap())
                        .collect()
                } else {
                    bits(&g.bf16s(rows * width, 32.0))
                };
                let u = a.put(&inputs);
                let hn = a.put(&bits(&g.bf16s(rows * width, 4.0)));
                let x = a.put(&vec![0x5555u16; rows * (hidden + pad)]);
                let mut job = Job::new(
                    format!("mix out {rows} x {streams} x {hidden}, pad {pad}"),
                    a,
                );
                job.calls.push(Call::MixOut(MixOutParams {
                    u,
                    hn,
                    x,
                    rows: u32::try_from(rows).unwrap(),
                    streams: u32::try_from(streams).unwrap(),
                    hidden: u32::try_from(hidden).unwrap(),
                    u_stride: u32::try_from(width).unwrap(),
                    hn_stride: u32::try_from(width).unwrap(),
                    x_stride: u32::try_from(hidden + pad).unwrap(),
                }));
                same_retained(&su, &ops, &job, &reference);
                if rows == 2048 {
                    job.expect("X", x, &vec![0x5555u16; rows * (hidden + pad)]);
                    retained_row_sweep(&su, &ops, &job, &reference);
                }
            }
        }
    }
}

#[test]
fn flattened_mixer_activation_matches_retained_bits() {
    use eidola_engine_cuda::qwen4::abi::MixActParams;

    let Some(su) = setup("flattened_mixer_activation_matches_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_ops",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            let reference = module
                .kernel(if fast {
                    "eidola_qwen4_mix_act_fast_reference"
                } else {
                    "eidola_qwen4_mix_act_reference"
                })
                .unwrap();
            for (rows, rank, inject, streams, splits, direct, pad) in [
                (1usize, 256usize, 4usize, 4usize, 16usize, false, 0usize),
                (4, 256, 4, 4, 16, false, 0),
                (129, 256, 4, 4, 16, false, 0),
                (512, 256, 4, 4, 16, false, 0),
                (2048, 256, 4, 4, 16, false, 0),
                (3, 17, 3, 3, 1, false, 5),
                (3, 1, 0, 1, 0, true, 3),
                (129, 256, 0, 4, 0, true, 0),
                (129, 257, 4, 4, 3, false, 5),
            ] {
                let mut a = Arena::default();
                let mut g = Lcg(0xac7);
                let width = rank + inject;
                let x = if direct {
                    a.put(
                        &(0..rows * (width + pad))
                            .map(|i| u16::try_from(i % 65536).unwrap())
                            .collect::<Vec<_>>(),
                    )
                } else {
                    0
                };
                let parts = if direct {
                    0
                } else {
                    a.put(
                        &(0..splits * (rows + pad) * width)
                            .map(|_| g.f32() * 32.0)
                            .collect::<Vec<_>>(),
                    )
                };
                let av = vec![0x5555u16; rows * (rank + pad)];
                let bv = vec![0x3333u16; rows * (inject + pad)];
                let aa = a.put(&av);
                let beta = if inject == 0 { 0 } else { a.put(&bv) };
                let mut job = Job::new(
                    format!("mixer activation {rows} x {width}, direct {direct}, pad {pad}"),
                    a,
                );
                job.calls.push(Call::MixAct(MixActParams {
                    x,
                    parts,
                    a: aa,
                    beta,
                    rows: u32::try_from(rows).unwrap(),
                    rank: u32::try_from(rank).unwrap(),
                    inject: u32::try_from(inject).unwrap(),
                    streams: u32::try_from(streams).unwrap(),
                    splits: u32::try_from(splits).unwrap(),
                    part_rows: u32::try_from(rows + pad).unwrap(),
                    x_stride: u32::try_from(width + pad).unwrap(),
                    a_stride: u32::try_from(rank + pad).unwrap(),
                    beta_stride: u32::try_from(inject + pad).unwrap(),
                    ..MixActParams::default()
                }));
                same_retained(&su, &ops, &job, &reference);
                if rows == 2048 {
                    job.expect("activation", aa, &av);
                    job.expect("beta", beta, &bv);
                    retained_row_sweep(&su, &ops, &job, &reference);
                }
            }
        }
    }
}

#[test]
fn padded_deltanet_output_matches_retained_bits() {
    let Some(su) = setup("padded_deltanet_output_matches_retained_bits") else {
        return;
    };
    let mut jobs = cases::dn_step(&mut Lcg(0xd71));
    jobs.retain(|job| matches!(job.calls.first(), Some(Call::DnOut(_))));
    let shape = cases::DnShape {
        k_heads: 16,
        v_heads: 32,
        v_dim: 128,
        proj_pad: 0,
    };
    for rows in [
        0, 1, 2, 3, 4, 7, 8, 16, 32, 64, 127, 128, 129, 256, 511, 512, 575, 1024, 2048,
    ] {
        jobs.push(cases::dn_out(&mut Lcg(0xd72), shape, rows, false));
    }
    for bad in [false, true] {
        jobs.push(cases::dn_out(
            &mut Lcg(0xd73),
            cases::DnShape {
                proj_pad: 5,
                ..shape
            },
            129,
            bad,
        ));
    }
    // Every BF16 gate encoding, with signed zero, subnormal, infinity and NaN
    // recurrence values; all copies, status and surrounding bytes also compare.
    let mut patterned = cases::dn_out(&mut Lcg(0xd74), shape, 129, false);
    let Call::DnOut(p) = patterned.calls[0] else {
        unreachable!()
    };
    let start = usize::try_from(p.norm.z - BASE).unwrap();
    for i in 0..usize::try_from(p.norm.rows * p.norm.z_stride).unwrap() {
        let bits = u16::try_from(i & 0xffff).unwrap().to_le_bytes();
        patterned.arena[start + 2 * i..start + 2 * i + 2].copy_from_slice(&bits);
    }
    let start = usize::try_from(p.norm.o - BASE).unwrap();
    let values = [
        0u32, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fc12345, 0x7f812345,
    ];
    for (i, value) in values.iter().enumerate() {
        let at = start + 4 * (128 * i + i);
        patterned.arena[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    patterned.label = "DeltaNet output floating-point encodings".into();
    jobs.push(patterned);
    let sweep = cases::dn_out(&mut Lcg(0xd75), shape, 2048, false);
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_dn",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            let name = if fast {
                "eidola_qwen4_dn_out_vec_fast"
            } else {
                "eidola_qwen4_dn_out_vec"
            };
            let reference = module.kernel(name).unwrap();
            for job in &jobs {
                same_retained(&su, &ops, job, &reference);
            }
            retained_row_sweep(&su, &ops, &sweep, &reference);
        }
    }
}

/// A standalone activation/quantisation case with permuted pairs, padded scales,
/// arbitrary BF16 payloads and optionally misaligned source rows.
fn swiglu_retained_job(pairs: usize, inter: usize, extra: usize, invalid: bool) -> Job {
    use eidola_engine_cuda::qwen4::abi::SwigluQuantParams;

    let mut g = Lcg(0x5a19);
    let m_pad = pairs.max(1) + 3;
    let stride = 2 * inter + extra;
    let mut gu: Vec<u16> = (0..m_pad * stride)
        .map(|_| u16::try_from(g.bf16(8.0).to_bits() >> 16).unwrap())
        .collect();
    // Include the entire BF16 space as well as ordinary activation values.
    for (i, value) in gu.iter_mut().take(65_536).enumerate() {
        *value = u16::try_from(i).unwrap();
    }
    let row_of: Vec<i32> = (0..pairs)
        .map(|i| {
            if invalid && i % 17 == 0 {
                -1
            } else {
                i32::try_from(pairs - 1 - i).unwrap()
            }
        })
        .collect();
    let mut a = Arena::default();
    let gu = a.put(&gu);
    let row_of = a.put(&row_of);
    let codes = a.space(m_pad * inter, 0x67);
    let scales = a.space(m_pad * (inter / 128) * 4, 0x49);
    let status = a.put(&[0u32]);
    let mut job = Job::new(
        format!("swiglu {pairs} pairs, width {inter}, padding {extra}, invalid {invalid}"),
        a,
    );
    job.calls.push(Call::SwigluQuant(SwigluQuantParams {
        gu,
        row_of,
        codes,
        scales,
        status,
        pairs: u32::try_from(pairs).unwrap(),
        inter: u32::try_from(inter).unwrap(),
        gu_stride: u32::try_from(stride).unwrap(),
        m_pad: u32::try_from(m_pad).unwrap(),
    }));
    job.expect("codes", codes, &vec![0u8; m_pad * inter]);
    job.expect("scales", scales, &vec![0u8; m_pad * (inter / 128) * 4]);
    job.expect("status", status, &[0u32]);
    job
}

#[test]
fn register_swiglu_quantisation_matches_retained_bits() {
    let Some(su) = setup("register_swiglu_quantisation_matches_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            eidola_engine_cuda::qwen4::kernels::Qwen4Moe::IMAGE,
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            let reference = module
                .kernel(if fast {
                    "eidola_qwen4_swiglu_quant_fast_reference"
                } else {
                    "eidola_qwen4_swiglu_quant_reference"
                })
                .unwrap();
            for (pairs, width, extra, invalid) in [
                (0, 128, 0, false),
                (1, 128, 1, false),
                (7, 384, 3, true),
                (129, 512, 4, true),
                (1024, 512, 0, false),
                (4096, 512, 0, false),
                (16_384, 512, 0, false),
                (513, 768, 1, false),
            ] {
                let job = swiglu_retained_job(pairs, width, extra, invalid);
                same_retained(&su, &ops, &job, &reference);
            }
            let sweep = swiglu_retained_job(16_384, 512, 0, false);
            retained_row_sweep(&su, &ops, &sweep, &reference);
        }
        println!(
            "{arch:?}: exact/fast activation and quantisation match retained bytes at every token row count through 2048, top eight pairs"
        );
    }
}
