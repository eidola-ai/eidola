//! The `qwen4_ops` kernels on a device against `eidola-engine-model`'s `qwen4` reference,
//! on the cases the host check runs (`qwen4_common::cases`), for the device's own image and
//! the family image. Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::qwen4::kernels as k;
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

/// The residual combine and norm's two forms on the device at the rows where the
/// executor moves from one to the other (`MIX_IN_ROWS` and the row before) and at a
/// prefill's 2,048, for every source: each form's bytes equal the host's run (the block
/// form below `MIX_IN_ROWS` rows, the many-row form from it).
#[test]
fn the_mix_in_forms_equal_the_host_at_their_boundary() {
    let Some(su) = setup("the_mix_in_forms_equal_the_host_at_their_boundary") else {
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
    let from = k::MIX_IN_ROWS as usize;
    for (seed, rows) in [(0x31u64, from - 1), (0x32, from), (0x33, 2048)] {
        for job in &cases::mixer_combine_rows(&mut Lcg(seed), 4, 2048, rows) {
            let want = host_bytes(&lib, job, &Call::grid);
            for o in &mut ops {
                for form in [false, true] {
                    o.mix_in_rows = Some(form);
                    let got = device_bytes(&su.gpu, o, job);
                    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                        panic!(
                            "{:?} {}, many-row form {form}: byte {i} differs from the host's",
                            o.arch, job.label
                        );
                    }
                }
            }
        }
        println!("{rows} rows: both forms equal the host's");
    }
}

/// The MoE finalize's two forms on the device at the rows where the executor moves from
/// one to the other (`FINALIZE_ROWS` and the row before) and at a prefill's 2,048: each
/// form's bytes equal the host's run (the cluster form below `FINALIZE_ROWS` rows, the
/// many-row form from it).
#[test]
fn the_finalize_forms_equal_the_host_at_their_boundary() {
    let Some(su) = setup("the_finalize_forms_equal_the_host_at_their_boundary") else {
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
    let from = k::FINALIZE_ROWS as usize;
    for (seed, rows) in [(0x41u64, from - 1), (0x42, from), (0x43, 2048)] {
        for job in &cases::moe_finalize_rows_cases(&mut Lcg(seed), rows) {
            let want = host_bytes(&lib, job, &Call::grid);
            for o in &mut ops {
                for form in [false, true] {
                    o.finalize_rows = Some(form);
                    let got = device_bytes(&su.gpu, o, job);
                    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                        panic!(
                            "{:?} {}, many-row form {form}: byte {i} differs from the host's",
                            o.arch, job.label
                        );
                    }
                }
            }
        }
        println!("{rows} rows: both finalize forms equal the host's");
    }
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
