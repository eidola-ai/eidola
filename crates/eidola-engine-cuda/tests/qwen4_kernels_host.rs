//! The Qwen4 kernels' bodies, compiled for the host, against `eidola-engine-model`'s
//! `qwen4` reference bit for bit (`qwen4_common::cases`): every family through its grid
//! function and the body a GPU compiles, blocks and threads in descending order and shared
//! memory starting as garbage, every byte outside the outputs left as it was. Also the
//! norm the Qwen4 executor shares with Qwen3.8 (`eidola_qwen_norm`) at the units Qwen4 runs
//! it at. Skipped, saying why, without a C++ compiler.

mod qwen4_common;

use eidola_engine_cuda::qwen::abi::NormParams;
use eidola_engine_cuda::qwen::kernels::norm_grid;
use eidola_engine_model::attention::{apply_rope, inv_freq_of, rope_cos_sin};
use eidola_engine_model::qwen4::norm::{zrms, zrms_into};
use qwen4_common::*;

#[test]
fn qwen4_kernel_bodies_equal_the_model_crate() {
    let jobs = cases::ops(0x9e4);
    assert!(jobs.len() >= 20, "{}", jobs.len());
    if run_on_host(&jobs) {
        println!("{} qwen4_ops jobs match the reference", jobs.len());
    }
}

/// `eidola_qwen_norm` at Qwen4's units: one unit of all 8,192 stream values (the
/// drafter's hidden norm, `zrms`), and a unit a head with partial rotation at the row's
/// position (the attention's and the indexer's query and key norms, `zrms_into` then
/// `apply_rope`).
#[test]
fn the_shared_norm_equals_the_model_crate_at_qwen4_units() {
    let Some(lib) = library() else {
        return;
    };
    let mut g = Lcg(0x4e0);
    let eps = 1e-6f32;
    for (units, n, rotary, rows) in [
        (1usize, 8192usize, 0usize, 3usize),
        (16, 256, 64, 3),
        (2, 256, 64, 2),
        (16, 128, 64, 3),
        (1, 128, 64, 2),
    ] {
        let width = units * n;
        let x = g.bf16s(rows * width, 6.0);
        let w: Vec<f32> = (0..n).map(|_| 1.0 + g.bf16(0.25)).collect();
        let positions: Vec<u32> = (0..rows)
            .map(|r| u32::try_from(r * 97 + 5).unwrap())
            .collect();
        let inv = inv_freq_of(10_000_000.0, rotary.max(2));
        let max_pos = usize::try_from(*positions.iter().max().unwrap()).unwrap() + 1;
        let (mut cos_t, mut sin_t) = (Vec::new(), Vec::new());
        for pos in 0..max_pos {
            let (c, s) = rope_cos_sin(&inv, pos);
            if rotary > 0 {
                cos_t.extend(c);
                sin_t.extend(s);
            }
        }
        let mut want = vec![0.0f32; rows * width];
        for (r, &pos) in positions.iter().enumerate() {
            for u in 0..units {
                let at = r * width + u * n;
                if units == 1 && rotary == 0 {
                    want[at..at + n].copy_from_slice(&zrms(&x[at..at + n], &w, eps));
                    continue;
                }
                zrms_into(&x[at..at + n], &w, eps, &mut want[at..at + n]);
                let (c, s) = rope_cos_sin(&inv, usize::try_from(pos).unwrap());
                apply_rope(&mut want[at..at + n], &c, &s);
            }
        }
        let mut xb = bits(&x);
        let mut out = vec![0u16; rows * width];
        let p = NormParams {
            x: xb.as_mut_ptr() as u64,
            weight: w.as_ptr() as u64,
            out: out.as_mut_ptr() as u64,
            rope_cos: if rotary > 0 { cos_t.as_ptr() as u64 } else { 0 },
            rope_sin: if rotary > 0 { sin_t.as_ptr() as u64 } else { 0 },
            positions: if rotary > 0 {
                positions.as_ptr() as u64
            } else {
                0
            },
            rows: u32::try_from(rows).unwrap(),
            units: u32::try_from(units).unwrap(),
            n: u32::try_from(n).unwrap(),
            x_stride: u32::try_from(width).unwrap(),
            x_unit_stride: u32::try_from(n).unwrap(),
            out_stride: u32::try_from(width).unwrap(),
            out_unit_stride: u32::try_from(n).unwrap(),
            rotary: u32::try_from(rotary).unwrap(),
            eps,
            ..NormParams::default()
        };
        let grid = norm_grid(&p).unwrap();
        // SAFETY: every address is a live host buffer of the widths `p` names.
        unsafe { call_host(&lib, "qwen_host_norm", &p, grid[0], grid[1]) };
        assert_eq!(out, bits(&want), "{units} units of {n}, rotary {rotary}");
    }
}

#[test]
fn qwen4_moe_bodies_equal_the_model_crate() {
    let jobs = cases::moe_cases(0x40e);
    if run_on_host(&jobs) {
        println!("{} qwen4_moe jobs match the reference", jobs.len());
    }
}

/// The residual combine's, the MoE finalize's and the DeltaNet step's earlier forms (a
/// block a (row, stream) or a cluster a row, the many-row forms; a block a (position, key
/// head) and a warp a (row, head)) against the reference over every case holding any;
/// the executor's vector forms run in the tests above.
#[test]
fn every_combine_and_finalize_form_equals_the_model_crate() {
    let Some(lib) = library() else {
        return;
    };
    let mut jobs = cases::ops(0x9e4);
    jobs.extend(cases::moe_cases(0x40e));
    jobs.retain(|j| {
        j.calls.iter().any(|c| {
            matches!(
                c,
                Call::MixIn(_) | Call::MoeFinalize(_) | Call::DnIn(_) | Call::DnOut(_)
            )
        })
    });
    assert!(jobs.len() >= 30, "{}", jobs.len());
    for form in [RowForm::Block, RowForm::Rows] {
        for job in &jobs {
            let got = host_bytes_in(&lib, job, &|c: &Call| c.grid_in(form), form);
            job.verify(&got, &format!("host, {form:?}"));
        }
    }
    println!(
        "{} combine, finalize and DeltaNet step jobs match the reference in each form",
        jobs.len()
    );
}

#[test]
fn qwen4_index_bodies_equal_the_model_crate() {
    let jobs = cases::index_cases(0x1d7);
    if run_on_host(&jobs) {
        println!("{} qwen4_index jobs match the reference", jobs.len());
    }
}

/// The indexer's chain with a step of 1, 16, 64 and 256 rows: the scores of the first
/// 16 lanes a group and of the rest a thread a group, each the model crate's.
#[test]
fn score_forms_equal_the_model_crate() {
    let jobs = cases::index_score_rows(0x5c0, &[1, 16, 64, 256]);
    let groups = |rows: u32| {
        jobs.iter()
            .flat_map(|j| &j.calls)
            .filter_map(|c| match c {
                Call::IndexScore(p) if p.rows == rows => {
                    Some(eidola_engine_cuda::qwen4::kernels::index_score_takes_groups(p))
                }
                _ => None,
            })
            .collect::<Vec<bool>>()
    };
    assert_eq!(groups(1), [false]);
    for rows in [16, 64, 256] {
        assert_eq!(groups(rows), [true], "{rows} rows");
    }
    if run_on_host(&jobs) {
        println!("both score forms match the reference");
    }
}

/// A row's scores do not depend on how many blocks share its groups: the index jobs
/// again with every score launch on one block a row, which then takes each of its
/// passes in turn (the wide prefill's rows more than one).
#[test]
fn index_scores_do_not_depend_on_the_blocks_a_row_takes() {
    let jobs = cases::index_cases(0x1d7);
    let one_block = |c: &Call| match c {
        Call::IndexScore(_) => {
            let [_, y, z] = c.grid();
            [1, y, z]
        }
        _ => c.grid(),
    };
    if run_on_host_with(&jobs, one_block) {
        println!(
            "{} qwen4_index jobs match on one score block a row",
            jobs.len()
        );
    }
}
