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
        (0x35, 2),
        (0x36, 4),
        (0x37, 8),
        (0x38, 16),
        (0x39, 31),
        (0x3a, 32),
        (0x3b, 33),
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
            Call::IndexCompress(p) => (p as *const _ as *mut c_void, [p.rows.div_ceil(128), 1, 1]),
            Call::Route(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::ListPages(p) => (p as *const _ as *mut c_void, call.grid()),
            Call::IndexScore(p) => (
                p as *const _ as *mut c_void,
                eidola_engine_cuda::qwen4::kernels::index_score_groups_grid(p).unwrap(),
            ),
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
        Call::IndexCompress(p) => p.rows,
        Call::Route(p) => p.rows,
        Call::ListPages(p) => p.rows,
        Call::IndexScore(p) => p.rows,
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
            Call::IndexCompress(p) => p.rows = rows,
            Call::Route(p) => p.rows = rows,
            Call::ListPages(p) => p.rows = rows,
            Call::IndexScore(p) => p.rows = rows,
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
            Call::IndexCompress(p) => (p as *const _ as *mut c_void, [p.rows.div_ceil(128), 1, 1]),
            Call::Route(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::ListPages(p) => (p as *const _ as *mut c_void, old.grid()),
            Call::IndexScore(p) => (
                p as *const _ as *mut c_void,
                eidola_engine_cuda::qwen4::kernels::index_score_groups_grid(p).unwrap(),
            ),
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

/// Compression is shared by both arithmetic profiles. Complete arenas compare
/// raw keys, compressed keys, inactive rows, layer padding and status bits.
#[test]
fn cooperative_index_compression_matches_retained_bits() {
    let Some(su) = setup("cooperative_index_compression_matches_retained_bits") else {
        return;
    };
    let mut jobs = Vec::new();
    for dim in [1, 15, 16, 17, 31, 32, 63, 64, 127, 128] {
        for group in [1, 3, 4, 8, 15, 16] {
            jobs.push(cases::index_compress_retained(dim, group, 129));
        }
    }
    let sweep = cases::index_compress_retained(128, 4, 2048);
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            eidola_engine_cuda::qwen4::kernels::Qwen4Index::IMAGE,
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module
            .kernel("eidola_qwen4_index_compress_reference")
            .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            for job in &jobs {
                same_retained(&su, &ops, job, &reference);
            }
            retained_row_sweep(&su, &ops, &sweep, &reference);
        }
    }
}

/// Direct partial loads preserve the four interleaved folds, their BF16
/// intermediate vectors, lane merge order and final log-sum-exp bits.
#[test]
fn direct_attention_merge_matches_retained_bits() {
    use eidola_engine_cuda::{ImageSource, KernelModule};
    let Some(su) = setup("direct_attention_merge_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    for &arch in &su.archs {
        let module = KernelModule::load_from(
            &su.gpu,
            &su.dir,
            eidola_engine_cuda::fa2_d256::IMAGE,
            ImageSource::Cubin(arch),
        )
        .unwrap();
        let symbol = &module
            .cubin()
            .entry_for_meta("eidola_fa2_merge_states_bf16_d256_meta")
            .unwrap()
            .symbol;
        let old = module.kernel(symbol).unwrap();
        let new = module.kernel("eidola_fa2_merge_direct_bf16_d256").unwrap();
        for (heads, counts, sweep) in [
            (1u32, (0..2048u32).map(|r| r % 18).collect::<Vec<_>>(), true),
            (
                16,
                vec![
                    0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 127, 128, 129, 1024, 1025,
                ],
                false,
            ),
            (3, vec![1, 0, 9, 7, 257], false),
        ] {
            let mut indptr = vec![0u32];
            for count in &counts {
                indptr.push(indptr.last().unwrap() + count);
            }
            let partials = *indptr.last().unwrap() as usize;
            let mut g = Lcg(0xfa24);
            let mut values = bits(&g.bf16s(partials * heads as usize * 256, 2.0));
            for (i, v) in values.iter_mut().enumerate() {
                match i % 4093 {
                    0 => *v = 0x8000,
                    1 => *v = 1,
                    2 => *v = 0x7f80,
                    3 => *v = 0x7fc1,
                    _ => {}
                }
            }
            let scores: Vec<f32> = (0..partials * heads as usize)
                .map(|i| {
                    if i % 97 == 0 {
                        f32::NEG_INFINITY
                    } else {
                        g.f32() * 16.0
                    }
                })
                .collect();
            let values = stream.clone_htod(&values).unwrap();
            let scores = stream.clone_htod(&scores).unwrap();
            let indptr = stream.clone_htod(&indptr).unwrap();
            let sentinel = vec![0x6b6bu16; counts.len() * heads as usize * 256];
            let score_sentinel = vec![0x3939_3939u32; counts.len() * heads as usize];
            let row_counts: Vec<u32> = if sweep {
                (0..=u32::try_from(counts.len()).unwrap()).collect()
            } else {
                vec![u32::try_from(counts.len()).unwrap()]
            };
            for rows in row_counts {
                let row_limit = stream.clone_htod(&[rows]).unwrap();
                let mut results = Vec::new();
                for kernel in [&old, &new] {
                    let output = stream.clone_htod(&sentinel).unwrap();
                    let output_scores = stream.clone_htod(&score_sentinel).unwrap();
                    // SAFETY: each array covers every partial and output named by
                    // indptr; the retained and direct entries share this argument ABI.
                    unsafe {
                        eidola_engine_cuda::launch!(
                            su.gpu,
                            kernel,
                            [(rows * heads).clamp(1, 592), 1, 1],
                            dptr(&values, stream),
                            dptr(&scores, stream),
                            dptr(&indptr, stream),
                            dptr(&output, stream),
                            dptr(&output_scores, stream),
                            u32::try_from(counts.len()).unwrap(),
                            dptr(&row_limit, stream),
                            heads
                        )
                        .unwrap();
                    }
                    results.push((
                        stream.clone_dtoh(&output).unwrap(),
                        stream.clone_dtoh(&output_scores).unwrap(),
                    ));
                }
                for (name, equal) in [
                    ("values", results[0].0 == results[1].0),
                    ("scores", results[0].1 == results[1].1),
                ] {
                    assert!(equal, "{arch:?} {name}, rows {rows}, heads {heads}");
                }
            }
        }
        println!(
            "{arch:?}: direct merge equals retained bits at every row count through 2048 and partial-count boundaries"
        );
    }
}

#[test]
fn grouped_sampler_norm_matches_retained_bits() {
    use eidola_engine_cuda::qwen_sampler::SAMPLE_WORK_ROW;
    use eidola_engine_cuda::sampler::SampleRow;
    let Some(su) = setup("grouped_sampler_norm_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen_sampling",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let old = module.kernel("eidola_qwen_sample_norm_reference").unwrap();
        let new = module.kernel("eidola_qwen_sample_norm").unwrap();
        let mut shapes: Vec<(u32, u32, bool)> = (1..=2048).map(|rows| (17, rows, false)).collect();
        for n in [1, 3, 1023, 1024, 1025, 4095, 4096, 4097, 248_320, 262_144] {
            for rows in [1, 7, 128, 512] {
                shapes.push((n, rows, true));
            }
        }
        for (n, rows, mixed) in shapes {
            let params: Vec<SampleRow> = (0..rows)
                .map(|r| SampleRow {
                    temperature: if mixed && r % 5 == 1 { 1.0 } else { 0.0 },
                    top_p: if r % 2 == 0 { 0.9 } else { 1.0 },
                    ..SampleRow::default()
                })
                .collect();
            let params = stream.clone_htod(&params).unwrap();
            let words = SAMPLE_WORK_ROW / 8;
            let mut work = vec![0u64; rows as usize * words];
            for r in 0..rows as usize {
                work[r * words..r * words + 256].fill(1024.0f64.to_bits());
                work[r * words + 256 + 256 + 2048] = (r as u64 * 1023) % u64::from(n);
            }
            // An odd vocabulary and the leading word exercise both aligned and
            // unaligned row starts. Guards cover the final partial chunk.
            let prefix = usize::from(mixed);
            let initial = vec![0.5f64.to_bits(); n as usize * rows as usize + prefix + 1];
            let mut results = Vec::new();
            for kernel in [&old, &new] {
                let probs = stream.clone_htod(&initial).unwrap();
                let scratch = stream.clone_htod(&work).unwrap();
                // SAFETY: each vocabulary, row descriptor and work record is allocated.
                unsafe {
                    eidola_engine_cuda::launch!(
                        su.gpu,
                        kernel,
                        [n.div_ceil(1024), rows, 1],
                        n,
                        dptr(&params, stream),
                        dptr(&probs, stream) + (prefix * 8) as u64,
                        dptr(&scratch, stream)
                    )
                    .unwrap();
                }
                results.push((
                    stream.clone_dtoh(&probs).unwrap(),
                    stream.clone_dtoh(&scratch).unwrap(),
                ));
            }
            assert!(
                results[0] == results[1],
                "{arch:?}, n {n}, rows {rows}, mixed {mixed}"
            );
        }
        println!(
            "{arch:?}: sampler normalization equals retained bits through 2048 rows and vocabulary/chunk/alignment boundaries"
        );
    }
}

/// The row totals added once (`eidola_qwen_sample_total`, then
/// `eidola_qwen_sample_norm_total`) equal the norm pass adding them in every chunk block:
/// probabilities, chunk sums of p and histograms, over vocabularies at and around chunk
/// edges up to 262,144 ids, 1 to 2,048 rows, and greedy, plain and filtering rows. The
/// work areas are compared without the row's total, which only the first form writes.
#[test]
fn sampler_row_total_matches_retained_bits() {
    use eidola_engine_cuda::qwen_sampler::SAMPLE_WORK_ROW;
    use eidola_engine_cuda::sampler::SampleRow;
    let Some(su) = setup("sampler_row_total_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen_sampling",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let norm = module.kernel("eidola_qwen_sample_norm").unwrap();
        let total = module.kernel("eidola_qwen_sample_total").unwrap();
        let norm_total = module.kernel("eidola_qwen_sample_norm_total").unwrap();
        let mut g = Lcg(0x5a17);
        for n in [1u32, 1023, 1024, 1025, 4097, 151_936, 248_320, 262_144] {
            for rows in [1u32, 3, 16, 128, 512, 2048] {
                if u64::from(n) * u64::from(rows) > 1 << 27 {
                    continue;
                }
                let params: Vec<SampleRow> = (0..rows)
                    .map(|r| match r % 4 {
                        0 => SampleRow {
                            temperature: 1.0,
                            top_k: 20,
                            top_p: 0.95,
                            ..SampleRow::default()
                        },
                        1 => SampleRow {
                            temperature: 0.7,
                            top_p: 1.0,
                            ..SampleRow::default()
                        },
                        2 => SampleRow {
                            temperature: 0.0,
                            top_p: 1.0,
                            ..SampleRow::default()
                        },
                        _ => SampleRow {
                            temperature: 1.3,
                            top_p: 0.8,
                            min_p: 0.05,
                            ..SampleRow::default()
                        },
                    })
                    .collect();
                let params = stream.clone_htod(&params).unwrap();
                let chunks = n.div_ceil(1024);
                let words = SAMPLE_WORK_ROW / 8;
                let mut work = vec![0u64; rows as usize * words];
                let unit = |g: &mut Lcg| f64::from(g.f32().abs()) + 1.0 / 64.0;
                for r in 0..rows as usize {
                    for c in 0..chunks as usize {
                        work[r * words + c] = (unit(&mut g) * 700.0).to_bits();
                    }
                    work[r * words + 256 + 256 + 2048] = (r as u64 * 1023) % u64::from(n);
                }
                let initial: Vec<u64> = (0..n as usize * rows as usize)
                    .map(|_| unit(&mut g).to_bits())
                    .collect();
                let mut results = Vec::new();
                for once in [false, true] {
                    let probs = stream.clone_htod(&initial).unwrap();
                    let scratch = stream.clone_htod(&work).unwrap();
                    // SAFETY: each vocabulary, row descriptor and work record is allocated.
                    unsafe {
                        if once {
                            eidola_engine_cuda::launch!(
                                su.gpu,
                                total,
                                [rows, 1, 1],
                                n,
                                dptr(&params, stream),
                                dptr(&scratch, stream)
                            )
                            .unwrap();
                        }
                        eidola_engine_cuda::launch!(
                            su.gpu,
                            if once { &norm_total } else { &norm },
                            [chunks, rows, 1],
                            n,
                            dptr(&params, stream),
                            dptr(&probs, stream),
                            dptr(&scratch, stream)
                        )
                        .unwrap();
                    }
                    let mut scratch = stream.clone_dtoh(&scratch).unwrap();
                    for row in scratch.chunks_mut(words) {
                        // The row's total (bytes 20,488 .. 20,496).
                        row[20_488 / 8] = 0;
                    }
                    results.push((stream.clone_dtoh(&probs).unwrap(), scratch));
                }
                assert!(results[0] == results[1], "{arch:?}, n {n}, rows {rows}");
            }
        }
        println!(
            "{arch:?}: row totals added once equal the norm pass's own through 2048 rows and 262,144 ids"
        );
    }
}

#[test]
fn sorted_router_matches_retained_bits() {
    use eidola_engine_cuda::qwen4::abi::RouteParams;
    let Some(su) = setup("sorted_router_matches_retained_bits") else {
        return;
    };
    let job = |rows: usize, n: usize, k: usize, pad: usize, norm: bool| {
        let mut a = Arena::default();
        let logits = a.put(
            &(0..rows * (n + pad))
                .map(|i| {
                    if (i / (n + pad)).is_multiple_of(3) {
                        0x3e80u16
                    } else {
                        u16::try_from((i * 97) % 65536).unwrap()
                    }
                })
                .collect::<Vec<_>>(),
        );
        let ev = vec![0x55555555i32; rows * k];
        let wv = vec![0x55555555u32; rows * k];
        let experts = a.put(&ev);
        let weights = a.put(&wv);
        let mut job = Job::new(
            format!("router {rows} x {n}, k {k}, pad {pad}, norm {norm}"),
            a,
        );
        job.calls.push(Call::Route(RouteParams {
            logits,
            experts,
            weights,
            rows: u32::try_from(rows).unwrap(),
            num_experts: u32::try_from(n).unwrap(),
            top_k: u32::try_from(k).unwrap(),
            logits_stride: u32::try_from(n + pad).unwrap(),
            norm_topk: u32::from(norm),
            reserved: 0,
        }));
        job.expect("experts", experts, &ev);
        job.expect("weights", weights, &wv);
        job
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_moe",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module.kernel("eidola_qwen4_route_reference").unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            for n in [1usize, 7, 31, 32, 33, 127, 128, 255, 256] {
                for k in [1, 3, 8, 16].into_iter().filter(|&k| k <= n) {
                    for norm in [false, true] {
                        same_retained(&su, &ops, &job(257, n, k, 3, norm), &reference);
                    }
                }
            }
            retained_row_sweep(&su, &ops, &job(2048, 256, 8, 1032, true), &reference);
        }
    }
}

#[test]
fn quad_index_scores_match_retained_bits() {
    use eidola_engine_cuda::qwen4::abi::IndexScoreParams;
    let Some(su) = setup("quad_index_scores_match_retained_bits") else {
        return;
    };
    let job = |rows: usize, groups: usize, dim: usize, heads: usize| {
        let mut a = Arena::default();
        let x = a.put(
            &(0..groups * 3 * 5 * dim)
                .map(|i| u16::try_from((i * 97) % 65536).unwrap())
                .collect::<Vec<_>>(),
        );
        let q = a.put(
            &(0..rows * heads * dim)
                .map(|i| u16::try_from((i * 31) % 65536).unwrap())
                .collect::<Vec<_>>(),
        );
        let tables = a.put(
            &(0..groups)
                .map(|g| {
                    if g % 73 == 72 {
                        -1
                    } else {
                        i32::try_from(groups - g - 1).unwrap()
                    }
                })
                .collect::<Vec<_>>(),
        );
        let positions = a.put(
            &(0..rows)
                .map(|r| match r % 7 {
                    0 => u32::MAX,
                    1 => 7,
                    2 => u32::try_from(groups * 4 + 3).unwrap(),
                    _ => u32::try_from(groups * 4 - 1).unwrap(),
                })
                .collect::<Vec<_>>(),
        );
        let sv = vec![0x55555555u32; rows * groups];
        let scores = a.put(&sv);
        let status = a.put(&[0u32]);
        let row_table = a.put(&vec![0u32; rows]);
        let mut job = Job::new(
            format!("index scores {rows} x {groups} x {heads} x {dim}"),
            a,
        );
        job.calls.push(Call::IndexScore(IndexScoreParams {
            q,
            x,
            tables,
            positions,
            scores,
            status,
            rows: u32::try_from(rows).unwrap(),
            heads: u32::try_from(heads).unwrap(),
            dim: u32::try_from(dim).unwrap(),
            q_stride: u32::try_from(heads * dim).unwrap(),
            table_stride: u32::try_from(groups).unwrap(),
            layer: 1,
            layers: 3,
            block_size: 4,
            group: 4,
            score_stride: u32::try_from(groups).unwrap(),
            root: (dim as f32).sqrt(),
            budget: 3,
            row_table,
        }));
        job.expect("scores", scores, &sv);
        job.expect("status", status, &[0u32]);
        job
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_index",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module
            .kernel("eidola_qwen4_index_score_groups_reference")
            .unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        ops.score_groups = Some(true);
        for fast in [false, true] {
            ops.fast = fast;
            for (rows, groups, dim, heads) in [
                (1, 65, 128, 4),
                (129, 129, 128, 4),
                (128, 16384, 128, 4),
                (512, 2048, 128, 4),
                (7, 65, 8, 1),
                (7, 65, 24, 3),
                (7, 65, 128, 16),
            ] {
                same_retained(&su, &ops, &job(rows, groups, dim, heads), &reference);
            }
            retained_row_sweep(&su, &ops, &job(2048, 65, 128, 4), &reference);
        }
    }
}

#[test]
fn cached_pages_match_retained_bits() {
    let Some(su) = setup("cached_pages_match_retained_bits") else {
        return;
    };
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "qwen4_index",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let reference = module.kernel("eidola_qwen4_list_pages_reference").unwrap();
        let mut ops = Ops::load(&su.gpu, &su.dir, arch);
        for fast in [false, true] {
            ops.fast = fast;
            for page in [1, 4] {
                for groups in [1, 127, 128, 129, 512, 513, 514, 1025] {
                    same_retained(
                        &su,
                        &ops,
                        &cases::list_pages_retained(129, groups, page),
                        &reference,
                    );
                }
                retained_row_sweep(
                    &su,
                    &ops,
                    &cases::list_pages_retained(2048, 513, page),
                    &reference,
                );
            }
        }
    }
}

#[test]
fn warp_permutation_matches_retained_bits() {
    use eidola_engine_cuda::mimo::engine_ops::{PERMUTE_SCRATCH_WORDS, permute_grid, psum_rows};
    let Some(su) = setup("warp_permutation_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    for &arch in &su.archs {
        let module = eidola_engine_cuda::KernelModule::load_from(
            &su.gpu,
            &su.dir,
            "engine_ops",
            eidola_engine_cuda::ImageSource::Cubin(arch),
        )
        .unwrap();
        let count = module.kernel("eidola_moe_permute_count").unwrap();
        let old = module.kernel("eidola_moe_permute_reference").unwrap();
        let new = module.kernel("eidola_moe_permute").unwrap();
        for tokens in (0..=2048u32).chain([8191, 8192, 8193, 16384, 32768]) {
            for top_k in [1u32, 8] {
                let ids: Vec<i32> = (0..(tokens * top_k).max(1))
                    .map(|i| match i % 67 {
                        0 => -1,
                        1 => 256,
                        2..=16 => 255,
                        _ => i32::try_from((i * 37) % 256).unwrap(),
                    })
                    .collect();
                let ids = stream.clone_htod(&ids).unwrap();
                let scratch = stream
                    .clone_htod(&vec![0x55555555u32; PERMUTE_SCRATCH_WORDS])
                    .unwrap();
                let grid = permute_grid(
                    tokens,
                    top_k,
                    u32::try_from(psum_rows(tokens as usize, top_k as usize)).unwrap(),
                    dptr(&scratch, stream),
                )
                .unwrap();
                if grid[0] > 1 {
                    // SAFETY: scratch and the routed-pair array cover the grid.
                    unsafe {
                        eidola_engine_cuda::launch!(
                            su.gpu,
                            count,
                            grid,
                            dptr(&scratch, stream),
                            dptr(&ids, stream),
                            tokens,
                            top_k
                        )
                        .unwrap();
                    }
                }
                let mut results = Vec::new();
                for kernel in [&old, &new] {
                    let grouped = stream.clone_htod(&vec![0x55555555i32; 256]).unwrap();
                    let rows = stream
                        .clone_htod(&vec![-7i32; (tokens * top_k).max(1) as usize])
                        .unwrap();
                    // SAFETY: all layouts, pair rows, IDs and count records are live.
                    unsafe {
                        eidola_engine_cuda::launch!(
                            su.gpu,
                            kernel,
                            grid,
                            dptr(&grouped, stream),
                            dptr(&rows, stream),
                            dptr(&ids, stream),
                            dptr(&scratch, stream),
                            tokens,
                            top_k
                        )
                        .unwrap();
                    }
                    results.push((
                        stream.clone_dtoh(&grouped).unwrap(),
                        stream.clone_dtoh(&rows).unwrap(),
                    ));
                }
                assert!(
                    results[0] == results[1],
                    "{arch:?}: tokens {tokens}, top_k {top_k}"
                );
            }
        }
        println!(
            "{arch:?}: permutation equals retained bits through 2048 tokens and all count-grid boundaries"
        );
    }
}

/// CTA scheduling preserves every partial, score and merged output, including tails.
#[test]
fn list_attention_schedule_matches_retained_bits() {
    use eidola_engine_cuda::fa2_d256::{self, Fa2Args, Fa2D256, list_schedule, pass_words};
    use eidola_engine_cuda::mimo::attention::{
        AttnLayer, AttnRequest, HostPlan, Partials, PassCaps, Reduction,
    };
    use eidola_engine_cuda::{ImageSource, KernelModule};
    let Some(su) = setup("list_attention_schedule_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    let mut cases = vec![
        (1u32, 1u32),
        (2, 63),
        (7, 64),
        (17, 65),
        (33, 255),
        (129, 256),
        (127, 257),
        (128, 2052),
        (256, 2052),
        (512, 2052),
        (1024, 2052),
        (1052, 2052),
        (1053, 2052),
        (2048, 2052),
    ];
    cases.extend((1..=64).map(|rows| (rows, 257)));
    for &arch in &su.archs {
        let module =
            KernelModule::load_from(&su.gpu, &su.dir, fa2_d256::IMAGE, ImageSource::Cubin(arch))
                .unwrap();
        let attn = Fa2D256::from_module(module).unwrap();
        for &(rows, keys) in &cases {
            for page_size in [1u32, 4] {
                let pages = keys.div_ceil(page_size);
                let seats = rows.min(128);
                let page_elems = page_size * 2 * 256;
                let mut g = Lcg(0xfa25);
                let kv = bits(&g.bf16s(
                    seats as usize * pages as usize * page_elems as usize * 2,
                    2.0,
                ));
                let kv = stream.clone_htod(&kv).unwrap();
                let q = stream
                    .clone_htod(&bits(&g.bf16s(rows as usize * 16 * 256, 2.0)))
                    .unwrap();
                let requests: Vec<AttnRequest> = (0..rows)
                    .map(|r| AttnRequest {
                        q_start: r,
                        qo_len: 1,
                        pages: (0..pages)
                            .map(|p| (r % seats) * pages + (p + pages / 2) % pages)
                            .collect(),
                        kv_start: 0,
                        kv_len: keys,
                    })
                    .collect();
                let partial_rows = rows * keys.div_ceil(fa2_d256::LIST_SPLIT_KEYS);
                let caps = PassCaps::with_split_keys(
                    Reduction::Split,
                    rows,
                    1,
                    8,
                    page_size,
                    pages,
                    keys,
                    16,
                    fa2_d256::LIST_SPLIT_KEYS,
                )
                .unwrap();
                let plan = HostPlan::with_split_keys(
                    &requests,
                    8,
                    page_size,
                    Reduction::Split,
                    partial_rows,
                    16,
                    fa2_d256::LIST_SPLIT_KEYS,
                )
                .unwrap();
                assert_eq!(plan.passes().len(), 1);
                for finite_sink in [false, true] {
                    let sinks: Vec<f32> = (0..16u16)
                        .map(|h| {
                            if finite_sink {
                                f32::from(h) / 8.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                        .collect();
                    let sink = stream.clone_htod(&sinks).unwrap();
                    let mut results = Vec::new();
                    for cap in [caps, list_schedule(caps)] {
                        let (words, _) = pass_words(&plan, 0, &cap, 0).unwrap();
                        let table = stream.clone_htod(&words).unwrap();
                        let (_, view) = pass_words(&plan, 0, &cap, dptr(&table, stream)).unwrap();
                        let o = stream
                            .clone_htod(&vec![0x6b6bu16; rows as usize * 16 * 256 + 32])
                            .unwrap();
                        let pv = stream
                            .clone_htod(&vec![0x6b6bu16; partial_rows as usize * 16 * 256 + 32])
                            .unwrap();
                        let ps = stream
                            .clone_htod(&vec![0x3939_3939u32; partial_rows as usize * 16 + 32])
                            .unwrap();
                        let args = Fa2Args {
                            view,
                            layer: AttnLayer {
                                k_base: dptr(&kv, stream),
                                v_base: dptr(&kv, stream) + u64::from(page_elems) * 2,
                                k_page_stride: page_elems * 2,
                                v_page_stride: page_elems * 2,
                                num_kv_heads: 2,
                                page_size,
                                window_left: -1,
                                sink: dptr(&sink, stream),
                            },
                            num_qo_heads: 16,
                            q: dptr(&q, stream),
                            o: dptr(&o, stream),
                            partials: Partials {
                                v: dptr(&pv, stream),
                                s: dptr(&ps, stream),
                                rows: partial_rows,
                                heads: 16,
                            },
                            scale: 1.0 / 16.0,
                        };
                        // SAFETY: all plan indices are inside the allocated KV and output arrays.
                        unsafe { attn.run(&su.gpu, &args) }.unwrap();
                        results.push((
                            stream.clone_dtoh(&o).unwrap(),
                            stream.clone_dtoh(&pv).unwrap(),
                            stream.clone_dtoh(&ps).unwrap(),
                        ));
                    }
                    assert!(
                        results[0] == results[1],
                        "{arch:?}: rows {rows}, keys {keys}, page {page_size}, sink {finite_sink}"
                    );
                    assert!(
                        results[1].0[rows as usize * 16 * 256..]
                            .iter()
                            .all(|&v| v == 0x6b6b)
                    );
                    assert!(
                        results[1].1[partial_rows as usize * 16 * 256..]
                            .iter()
                            .all(|&v| v == 0x6b6b)
                    );
                    assert!(
                        results[1].2[partial_rows as usize * 16..]
                            .iter()
                            .all(|&v| v == 0x3939_3939)
                    );
                }
            }
        }
        println!(
            "{arch:?}: list attention scheduling preserves output and partial bits over serving and edge shapes"
        );
    }
}

/// Shared list chunks preserve each partial, score and output, in both stagings of the
/// 16-row tile: groups with identical lists, rotated lists, and sequences of consecutive
/// queries over their causal prefixes (complete and partial chunks, groups across
/// sequence boundaries), both page sizes, finite and `-inf` sinks, every image, with the
/// guards past the arrays untouched.
#[test]
fn shared_list_attention_matches_retained_bits() {
    use eidola_engine_cuda::fa2_d256::{
        self, Fa2Args, Fa2D256, KvStaging, list_schedule, pass_words,
    };
    use eidola_engine_cuda::mimo::attention::{
        AttnLayer, AttnRequest, HostPlan, Partials, PassCaps, Reduction,
    };
    use eidola_engine_cuda::{ImageSource, KernelModule};
    let Some(su) = setup("shared_list_attention_matches_retained_bits") else {
        return;
    };
    let stream = su.gpu.stream();
    // (rows, keys, prefix): `prefix` rows are sequences of 37 consecutive queries, row
    // `i` of a sequence over its first `keys + i` keys; others hold `keys` keys, eight
    // rows a list.
    let mut cases = vec![
        (1u32, 1u32),
        (2, 63),
        (7, 64),
        (17, 65),
        (33, 255),
        (129, 256),
        (127, 257),
        (128, 2052),
        (256, 2052),
        (512, 2052),
        (1024, 2052),
        (1052, 2052),
        (1053, 2052),
        (2048, 2052),
    ];
    cases.extend((1..=64).map(|rows| (rows, 511)));
    cases.extend([263, 264, 511, 512, 513, 2048, 2051, 4097].map(|keys| (33, keys)));
    let mut cases: Vec<(u32, u32, bool)> = cases.into_iter().map(|(r, k)| (r, k, false)).collect();
    cases.extend(
        [
            (64, 200),
            (96, 249),
            (200, 256),
            (256, 500),
            (300, 1015),
            (296, 2015),
        ]
        .map(|(r, k)| (r, k, true)),
    );
    for &arch in &su.archs {
        let module =
            KernelModule::load_from(&su.gpu, &su.dir, fa2_d256::IMAGE, ImageSource::Cubin(arch))
                .unwrap();
        let attn = Fa2D256::from_module(module).unwrap();
        for &(rows, keys, prefix) in &cases {
            let seq_rows = 37u32;
            let max_keys = if prefix { keys + seq_rows - 1 } else { keys };
            let kv_len = |r: u32| if prefix { keys + r % seq_rows } else { keys };
            for page_size in [1u32, 4] {
                let pages = max_keys.div_ceil(page_size);
                let seats = rows.min(128);
                let page_elems = page_size * 2 * 256;
                let mut g = Lcg(0xfa25);
                let kv = bits(&g.bf16s(
                    seats as usize * pages as usize * page_elems as usize * 2,
                    2.0,
                ));
                let kv = stream.clone_htod(&kv).unwrap();
                let q = stream
                    .clone_htod(&bits(&g.bf16s(rows as usize * 16 * 256, 2.0)))
                    .unwrap();
                let requests: Vec<AttnRequest> = (0..rows)
                    .map(|r| AttnRequest {
                        q_start: r,
                        qo_len: 1,
                        pages: if prefix {
                            (0..kv_len(r).div_ceil(page_size))
                                .map(|p| (r / seq_rows % seats) * pages + p)
                                .collect()
                        } else {
                            (0..pages)
                                .map(|p| (r / 8 % seats) * pages + (p + pages / 2) % pages)
                                .collect()
                        },
                        kv_start: 0,
                        kv_len: kv_len(r),
                    })
                    .collect();
                let partial_rows = rows * max_keys.div_ceil(fa2_d256::LIST_SPLIT_KEYS);
                let caps = PassCaps::with_split_keys(
                    Reduction::Split,
                    rows,
                    1,
                    8,
                    page_size,
                    pages,
                    max_keys,
                    16,
                    fa2_d256::LIST_SPLIT_KEYS,
                )
                .unwrap();
                let plan = HostPlan::with_split_keys(
                    &requests,
                    8,
                    page_size,
                    Reduction::Split,
                    partial_rows,
                    16,
                    fa2_d256::LIST_SPLIT_KEYS,
                )
                .unwrap();
                assert_eq!(plan.passes().len(), 1);
                for finite_sink in [false, true] {
                    let sinks: Vec<f32> = (0..16u16)
                        .map(|h| {
                            if finite_sink {
                                f32::from(h) / 8.0
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                        .collect();
                    let sink = stream.clone_htod(&sinks).unwrap();
                    let mut results = Vec::new();
                    for (shared, staging) in [false, true]
                        .into_iter()
                        .flat_map(|s| [KvStaging::TimeShared, KvStaging::Separate].map(|g| (s, g)))
                    {
                        let cap = list_schedule(caps);
                        let (words, _) = pass_words(&plan, 0, &cap, 0).unwrap();
                        let table = stream.clone_htod(&words).unwrap();
                        let (_, view) = pass_words(&plan, 0, &cap, dptr(&table, stream)).unwrap();
                        let o = stream
                            .clone_htod(&vec![0x6b6bu16; rows as usize * 16 * 256 + 32])
                            .unwrap();
                        let pv = stream
                            .clone_htod(&vec![0x6b6bu16; partial_rows as usize * 16 * 256 + 32])
                            .unwrap();
                        let ps = stream
                            .clone_htod(&vec![0x3939_3939u32; partial_rows as usize * 16 + 32])
                            .unwrap();
                        let args = Fa2Args {
                            view,
                            layer: AttnLayer {
                                k_base: dptr(&kv, stream),
                                v_base: dptr(&kv, stream) + u64::from(page_elems) * 2,
                                k_page_stride: page_elems * 2,
                                v_page_stride: page_elems * 2,
                                num_kv_heads: 2,
                                page_size,
                                window_left: -1,
                                sink: dptr(&sink, stream),
                            },
                            num_qo_heads: 16,
                            q: dptr(&q, stream),
                            o: dptr(&o, stream),
                            partials: Partials {
                                v: dptr(&pv, stream),
                                s: dptr(&ps, stream),
                                rows: partial_rows,
                                heads: 16,
                            },
                            scale: 1.0 / 16.0,
                        };
                        // SAFETY: all plan indices are inside the allocated KV and output arrays.
                        unsafe { attn.run_staged(&su.gpu, &args, shared, staging) }.unwrap();
                        results.push((
                            stream.clone_dtoh(&o).unwrap(),
                            stream.clone_dtoh(&pv).unwrap(),
                            stream.clone_dtoh(&ps).unwrap(),
                        ));
                    }
                    for (i, r) in results.iter().enumerate() {
                        assert!(
                            *r == results[0],
                            "{arch:?}: rows {rows}, keys {keys}, prefix {prefix}, page {page_size}, sink {finite_sink}, run {i}"
                        );
                    }
                    assert!(
                        results[0].0[rows as usize * 16 * 256..]
                            .iter()
                            .all(|&v| v == 0x6b6b)
                    );
                    assert!(
                        results[0].1[partial_rows as usize * 16 * 256..]
                            .iter()
                            .all(|&v| v == 0x6b6b)
                    );
                    assert!(
                        results[0].2[partial_rows as usize * 16..]
                            .iter()
                            .all(|&v| v == 0x3939_3939)
                    );
                }
            }
        }
        println!(
            "{arch:?}: shared list attention preserves output and partial bits in both stagings over serving and edge shapes"
        );
    }
}

/// Chunk histograms and unordered candidate gathering preserve the picker's key
/// ordering, probability bits and draws, including tied and non-finite fallback rows.
#[test]
fn chunked_sampler_pick_matches_retained_bits() {
    use eidola_engine::sampling::Stream;
    use eidola_engine_cuda::qwen_sampler::{
        PICK_WORK_ROW, QwenSampler, SAMPLE_WORK_ROW, SampleArgs, TOTAL_BLOCKS,
    };
    use eidola_engine_cuda::sampler::SampleRow;
    let Some(su) = setup("chunked_sampler_pick_matches_retained_bits") else {
        return;
    };
    let gpu = &su.gpu;
    let s = gpu.stream();
    for &arch in &su.archs {
        let load = || {
            eidola_engine_cuda::KernelModule::load_from(
                gpu,
                &su.dir,
                "qwen_sampling",
                eidola_engine_cuda::ImageSource::Cubin(arch),
            )
            .unwrap()
        };
        let module = load();
        let sampler = QwenSampler::from_module(load()).unwrap();
        let top = module.kernel("eidola_qwen_sample_top").unwrap();
        let exp = module.kernel("eidola_qwen_sample_exp").unwrap();
        let norm = module.kernel("eidola_qwen_sample_norm").unwrap();
        let total = module.kernel("eidola_qwen_sample_total").unwrap();
        let norm_total = module.kernel("eidola_qwen_sample_norm_total").unwrap();
        let pick = module.kernel("eidola_qwen_sample_pick").unwrap();
        let mut cases = 0;
        for n in [
            1u32, 1023, 1024, 1025, 4097, 16_383, 16_384, 151_936, 248_320, 262_144,
        ] {
            for rows in [1u32, 3, 16] {
                let stride = n + 3;
                let mut g = Lcg(0x5a18 + u64::from(n));
                let logits: Vec<f32> = (0..rows * stride)
                    .map(|at| {
                        let (r, i) = (at / stride, at % stride);
                        let v = g.f32() * 8.0;
                        if i >= n {
                            return 1000.0;
                        }
                        match r % 8 {
                            1 => v.round(),
                            2 => 0.0,
                            3 if i.is_multiple_of(7) => f32::NEG_INFINITY,
                            4 if i == n / 2 => f32::INFINITY,
                            5 if i == n / 2 => f32::NAN,
                            _ => v,
                        }
                    })
                    .collect();
                let params: Vec<SampleRow> = (0..rows)
                    .map(|r| {
                        let (temperature, top_k, top_p, min_p) = match r % 8 {
                            0 => (1.0, 20, 0.95, 0.0),
                            1 => (0.7, 1, 1.0, 0.0),
                            2 => (1.3, 2048, 0.8, 0.05),
                            3 => (0.5, 0, 0.95, 0.0),
                            4 | 5 => (1.0, 20, 0.95, 0.0),
                            6 => (0.0, 0, 1.0, 0.0),
                            _ => (1.0, n + 1, 1.0, 0.1),
                        };
                        SampleRow {
                            temperature,
                            top_k,
                            top_p,
                            min_p,
                            seed: 0x19a + u64::from(r),
                            position: r * 7 + 3,
                            logit_row: r,
                        }
                    })
                    .collect();
                let logits = s.clone_htod(&logits).unwrap();
                let params = s.clone_htod(&params).unwrap();
                for draw in [None, Some(Stream::Sample), Some(Stream::Draft)] {
                    let stream = draw.map_or(u32::MAX, |d| d as u32);
                    let chunks = n.div_ceil(1024);
                    let words = rows as usize * (SAMPLE_WORK_ROW + PICK_WORK_ROW) / 8;
                    let guard = 0xdead_beef_cafe_babeu64;
                    let mut results = Vec::new();
                    for form in 0..3 {
                        let probs = s
                            .clone_htod(&vec![guard; n as usize * rows as usize + 8])
                            .unwrap();
                        let work = s.clone_htod(&vec![guard; words + 8]).unwrap();
                        let tokens = s
                            .clone_htod(&vec![0x5555_5555u32; rows as usize + 8])
                            .unwrap();
                        let status = s.alloc_zeros::<u32>(1).unwrap();
                        let a = SampleArgs {
                            logits: dptr(&logits, s),
                            logits_stride: u64::from(stride),
                            n,
                            rows: dptr(&params, s),
                            num_rows: rows,
                            draw,
                            probs: dptr(&probs, s),
                            tokens: dptr(&tokens, s),
                            status: dptr(&status, s),
                            work: dptr(&work, s),
                        };
                        // SAFETY: all operands include every row and a trailing guard;
                        // the scratch includes both complete per-row work arrays.
                        unsafe {
                            if form == 2 {
                                sampler.sample(gpu, &a).unwrap();
                            } else {
                                eidola_engine_cuda::launch!(
                                    gpu,
                                    top,
                                    [rows, 1, 1],
                                    a.logits,
                                    a.logits_stride,
                                    n,
                                    a.rows,
                                    stream,
                                    a.tokens,
                                    a.work,
                                    a.status
                                )
                                .unwrap();
                                eidola_engine_cuda::launch!(
                                    gpu,
                                    exp,
                                    [chunks, rows, 1],
                                    a.logits,
                                    a.logits_stride,
                                    n,
                                    a.rows,
                                    a.probs,
                                    a.work
                                )
                                .unwrap();
                                let norm = if chunks * rows >= TOTAL_BLOCKS {
                                    eidola_engine_cuda::launch!(
                                        gpu,
                                        total,
                                        [rows, 1, 1],
                                        n,
                                        a.rows,
                                        a.work
                                    )
                                    .unwrap();
                                    &norm_total
                                } else {
                                    &norm
                                };
                                eidola_engine_cuda::launch!(
                                    gpu,
                                    norm,
                                    [chunks, rows, 1],
                                    n,
                                    a.rows,
                                    a.probs,
                                    a.work
                                )
                                .unwrap();
                                if form == 1 {
                                    sampler.pick_chunks(gpu, &a).unwrap();
                                } else {
                                    eidola_engine_cuda::launch!(
                                        gpu,
                                        pick,
                                        [rows, 1, 1],
                                        n,
                                        a.rows,
                                        stream,
                                        a.probs,
                                        a.tokens,
                                        a.work,
                                        a.status
                                    )
                                    .unwrap();
                                }
                            }
                        }
                        let probs = s.clone_dtoh(&probs).unwrap();
                        let work = s.clone_dtoh(&work).unwrap();
                        let tokens = s.clone_dtoh(&tokens).unwrap();
                        assert!(
                            probs[n as usize * rows as usize..]
                                .iter()
                                .all(|v| *v == guard)
                        );
                        assert!(work[words..].iter().all(|v| *v == guard));
                        assert!(tokens[rows as usize..].iter().all(|v| *v == 0x5555_5555));
                        results.push((
                            probs,
                            tokens,
                            s.clone_dtoh(&status).unwrap(),
                            work[..rows as usize * SAMPLE_WORK_ROW / 8].to_vec(),
                        ));
                    }
                    assert!(
                        results[0] == results[1],
                        "{arch:?}: chunked n {n}, rows {rows}, {draw:?}"
                    );
                    assert!(
                        results[0] == results[2],
                        "{arch:?}: selected n {n}, rows {rows}, {draw:?}"
                    );
                    cases += 1;
                }
            }
        }
        println!(
            "{arch:?}: {cases} sampler cases preserve probabilities, tokens, status, retained work and guards"
        );
    }
}

#[test]
fn fused_placement_quantisation_matches_two_launches() {
    use eidola_engine_cuda::mimo::engine_ops::PERMUTE_SCRATCH_WORDS;
    use eidola_engine_cuda::qwen4::abi::{PermuteGatherParams, QuantGatherParams};
    let Some(su) = setup("fused_placement_quantisation_matches_two_launches") else {
        return;
    };
    let gpu = &su.gpu;
    let s = gpu.stream();
    for &arch in &su.archs {
        let load = |name| {
            eidola_engine_cuda::KernelModule::load_from(
                gpu,
                &su.dir,
                name,
                eidola_engine_cuda::ImageSource::Cubin(arch),
            )
            .unwrap()
        };
        let module = load("engine_ops");
        let permute = module.kernel("eidola_moe_permute").unwrap();
        let moe =
            eidola_engine_cuda::qwen4::kernels::Qwen4Moe::from_module(load("qwen4_moe")).unwrap();
        let mut cases = 0;
        // No rows too: both forms still zero the experts' ends.
        for rows in [0u32, 1, 2, 3, 4, 8, 16] {
            for top_k in [1u32, 3, 8] {
                for k in [128u32, 384, 2048] {
                    for pattern in 0..3 {
                        let pairs = rows * top_k;
                        let m_pad = pairs.max(1) * 128;
                        let ids: Vec<i32> = (0..pairs.max(1))
                            .map(|i| match pattern {
                                0 => i32::try_from(i * 37 % 256).unwrap(),
                                1 => 255,
                                _ => match i % 7 {
                                    0 => -1,
                                    1 => 256,
                                    _ => i32::try_from(i % 5).unwrap(),
                                },
                            })
                            .collect();
                        let mut g = Lcg(0x501 + u64::from(k));
                        let x: Vec<u16> = (0..rows.max(1) * (k + 4))
                            .map(|_| {
                                u16::try_from((g.f32() * 8.0).to_bits().wrapping_add(0x8000) >> 16)
                                    .unwrap()
                            })
                            .collect();
                        let x = s.clone_htod(&x).unwrap();
                        let ids = s.clone_htod(&ids).unwrap();
                        let scratch = s.alloc_zeros::<u32>(PERMUTE_SCRATCH_WORDS).unwrap();
                        let mut results = Vec::new();
                        for fused in [false, true] {
                            let ends = s.clone_htod(&[0x5555_5555i32; 264]).unwrap();
                            let row_of = s.clone_htod(&vec![-7i32; pairs as usize + 8]).unwrap();
                            let codes = s
                                .clone_htod(&vec![0x55u8; (m_pad * k) as usize + 32])
                                .unwrap();
                            let scales = s
                                .clone_htod(&vec![0x5555_5555u32; (m_pad * k / 128) as usize + 8])
                                .unwrap();
                            let status = s.alloc_zeros::<u32>(1).unwrap();
                            let p = PermuteGatherParams {
                                gather: QuantGatherParams {
                                    x: dptr(&x, s),
                                    row_of: dptr(&row_of, s),
                                    codes: dptr(&codes, s),
                                    scales: dptr(&scales, s),
                                    status: dptr(&status, s),
                                    rows,
                                    k,
                                    top_k,
                                    x_stride: k + 4,
                                    m_pad,
                                    reserved: 0,
                                },
                                experts: dptr(&ids, s),
                                ends: dptr(&ends, s),
                            };
                            // SAFETY: all arrays cover the padded placement, its inputs
                            // and outputs, with guards beyond every writable array.
                            unsafe {
                                if fused {
                                    moe.permute_gather(gpu, &p).unwrap();
                                } else {
                                    eidola_engine_cuda::launch!(
                                        gpu,
                                        permute,
                                        [1, 1, 1],
                                        p.ends,
                                        p.gather.row_of,
                                        p.experts,
                                        dptr(&scratch, s),
                                        rows,
                                        top_k
                                    )
                                    .unwrap();
                                    moe.quant_gather(gpu, &p.gather).unwrap();
                                }
                            }
                            results.push((
                                s.clone_dtoh(&ends).unwrap(),
                                s.clone_dtoh(&row_of).unwrap(),
                                s.clone_dtoh(&codes).unwrap(),
                                s.clone_dtoh(&scales).unwrap(),
                                s.clone_dtoh(&status).unwrap(),
                            ));
                        }
                        assert!(
                            results[0] == results[1],
                            "{arch:?}: rows {rows}, top_k {top_k}, k {k}, pattern {pattern}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        println!(
            "{arch:?}: {cases} fused placement/quantisation cases preserve all arrays and guards"
        );
    }
}
