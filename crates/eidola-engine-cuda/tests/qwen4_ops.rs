//! The `qwen4_ops` kernels on a device against `eidola-engine-model`'s `qwen4` reference,
//! on the cases the host check runs (`qwen4_common::cases`), for the device's own image and
//! the family image. Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`.

mod qwen4_common;

use qwen4_common::*;

#[test]
fn qwen4_ops_kernels_equal_the_model_crate_on_the_device() {
    let Some(su) = setup("qwen4_ops_kernels_equal_the_model_crate_on_the_device") else {
        return;
    };
    let jobs = cases::ops(0x9e4);
    for &arch in &su.archs {
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        run_on_device(&su.gpu, &ops, &jobs);
        println!("{arch:?}: {} qwen4_ops jobs match", jobs.len());
    }
}

#[test]
fn qwen4_moe_kernels_equal_the_model_crate_on_the_device() {
    let Some(su) = setup("qwen4_moe_kernels_equal_the_model_crate_on_the_device") else {
        return;
    };
    let jobs = cases::moe_cases(0x40e);
    for &arch in &su.archs {
        let ops = Ops::load(&su.gpu, &su.dir, arch);
        run_on_device(&su.gpu, &ops, &jobs);
        println!("{arch:?}: {} qwen4_moe jobs match", jobs.len());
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
