//! The Muse kernels' bodies, compiled for the host, against the model crate's functions
//! bit for bit (`muse_common::cases`): every kernel through its grid and the body a GPU
//! compiles, threads in descending order and shared memory starting as garbage. Skipped,
//! saying why, without a C++ compiler.

mod muse_common;

use std::ops::RangeInclusive;

use eidola_engine_model::numeric::fp8_e4m3_to_f32;
use eidola_engine_model::rounding::{
    bf16_round, round_e2m1, round_e4m3, sigmoid32, silu32, tanh32,
};
use muse_common::{HostRig, cases};

fn rig() -> Option<HostRig> {
    HostRig::new()
}

#[test]
fn quantiser_bodies_equal_the_model_crate() {
    let Some(rig) = rig() else { return };
    cases::quant(&rig);
    cases::quant_sixths(&rig);
    cases::swiglu(&rig);
}

/// The f32 forms of the exponential functions, at every BF16 value, and the branch-free
/// codes at every sixteenth-bit pattern of an f32 with what may lie below it: the
/// roundings turn on those bits, on the last of them and on whether any is set.
#[test]
fn scalar_functions_equal_the_references_everywhere() {
    let Some(rig) = rig() else { return };
    let all: RangeInclusive<u16> = 0..=u16::MAX;
    for (name, f) in [
        ("silu", silu32 as fn(f32) -> f32),
        ("silu_fused", silu32),
        ("sigmoid", sigmoid32),
        ("tanh", tanh32),
    ] {
        let wrong: Vec<f32> = (all.clone())
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .filter(|&x| {
                let got = f32::from_bits(rig.scalar(name, x.to_bits()) << 16);
                let want = bf16_round(f(x));
                got.to_bits() != want.to_bits() && !(got.is_nan() && want.is_nan())
            })
            .collect();
        // At -inf the reference's silu is an infinity over another.
        let but: &[f32] = if name.starts_with("silu") {
            &[f32::NEG_INFINITY]
        } else {
            &[]
        };
        assert_eq!(wrong, but, "{name}");
    }
    for high in all {
        for low in [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
            let x = f32::from_bits(u32::from(high) << 16 | low);
            let code = rig.scalar("e2m1", x.to_bits());
            let want = round_e2m1(x);
            let value = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
            let got = if code & 8 == 0 { value } else { -value };
            assert_eq!(got.to_bits(), want.to_bits(), "e2m1 of {x:e}: {code}");
            if x.is_sign_positive() {
                let code = rig.scalar("e4m3", x.to_bits());
                let want = round_e4m3(x).to_bits();
                assert_eq!(
                    fp8_e4m3_to_f32(u8::try_from(code).expect("a code")).to_bits(),
                    want,
                    "e4m3 of {x:e}"
                );
                assert_eq!(rig.scalar("e4m3_value", x.to_bits()), want, "its value");
            }
        }
    }
}

/// The fused SiLU at every BF16 value, and the one-path code at every f32 that is not a
/// NaN, against the reference forms.
#[test]
fn fused_scalars_equal_the_reference_forms_everywhere() {
    let Some(rig) = rig() else { return };
    for b in 0..=u16::MAX {
        let x = u32::from(b) << 16;
        let (got, want) = (rig.scalar("silu_fused", x), rig.scalar("silu", x));
        assert_eq!(got, want, "silu of {:e}", f32::from_bits(x));
    }
    for part in 0..256u32 {
        let wrong = rig.scalar("codes_part", part << 24);
        assert_eq!(wrong, u32::MAX, "code of {:e}", f32::from_bits(wrong));
    }
}

/// The two kernels for many rows beside their reference forms, over values of any bits.
#[test]
fn fused_kernels_equal_the_reference_forms() {
    let Some(rig) = rig() else { return };
    cases::quant_forms(&rig, &rig);
    cases::norms_forms(&rig, &rig);
}

/// The same over the released model's states, which `EIDOLA_MUSE_STEPS` names (a file
/// `tests/muse_states.rs` of the CPU crate writes).
#[test]
fn fused_kernels_equal_the_reference_forms_on_real_states() {
    let Some(rig) = rig() else { return };
    let Some(file) = std::env::var_os("EIDOLA_MUSE_STEPS") else {
        eprintln!("SKIPPED: EIDOLA_MUSE_STEPS is not set");
        return;
    };
    cases::states_forms(&rig, &rig, file.into());
}

/// A GPU's arithmetic returns one NaN, 0x7fffffff, where a CPU's passes on the bits of the
/// NaN it was given. So each function is given NaNs of other bits, that one first: they
/// reach the steps that read a value's bits, and the result must still be a NaN, or the
/// reference's zero for a code.
#[test]
fn a_nan_of_any_bits_is_taken_as_one() {
    let Some(rig) = rig() else { return };
    let lows = (0..23)
        .map(|b| 1u32 << b)
        .chain([0x1ff, 0x7f_ffff, 0x3f_ffff]);
    for low in std::iter::once(0x7f_ffff).chain(lows) {
        for sign in [0, 0x8000_0000] {
            let x = sign | 0x7f80_0000 | low;
            for name in ["silu", "silu_fused", "sigmoid", "tanh"] {
                let got = f32::from_bits(rig.scalar(name, x) << 16);
                assert!(got.is_nan(), "{name} of {x:#010x}: {got:e}");
            }
            for name in ["e2m1", "e4m3", "e4m3_value"] {
                assert_eq!(rig.scalar(name, x), 0, "{name} of {x:#010x}");
            }
        }
    }
}

#[test]
fn every_bf16_value_quantises_to_the_references_code() {
    let Some(rig) = rig() else { return };
    let ties = cases::quant_sweep(&rig, &[0.001_953_125, 0.0123, 7.4e-4], -4..3);
    eprintln!("{ties} exact ties");
    assert!(ties > 1000, "{ties}");
}

#[test]
fn forward_bodies_equal_the_model_crate() {
    let Some(rig) = rig() else { return };
    cases::gates(&rig);
    cases::norms(&rig);
    cases::joins(&rig);
    cases::heads(&rig);
    cases::attention(&rig);
    cases::cap(&rig);
}

#[test]
fn drafter_bodies_equal_the_model_crate() {
    let Some(rig) = rig() else { return };
    cases::conv(&rig);
    cases::top(&rig);
    cases::selector(&rig);
    cases::paths(&rig);
}

#[test]
fn reference_products_equal_the_model_crate() {
    let Some(rig) = rig() else { return };
    cases::products(&rig);
}
