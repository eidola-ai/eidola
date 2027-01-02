//! The Rust-built CUTLASS `Params` against CUTLASS's own host path.
//!
//! `tests/data/cutlass_params.jsonl` is the output of the dev-only oracle
//! (`oracle/cutlass_params.cu`, run on a GPU host against the pinned CUTLASS
//! tree): for each problem, the Params bytes, which of them CUTLASS defines
//! (the rest is padding), the grid, and every descriptor-encoding call.
//!
//! Without a GPU, the descriptors come from the recording and everything else
//! is checked; with one, the descriptors are encoded by the driver too and the
//! whole defined image must match. Records the oracle made without a driver
//! (`"driver":false`: the swapped FP8 kernels') hold zeros for their
//! descriptors, so for them the encode calls are compared and the descriptor
//! bytes are not.
//!
//! The grouped FP8 GEMM's records (`"groups"`) are checked the same way against
//! [`GroupedArgs`], and each carries one group's array entries as CUTLASS builds
//! them, which [`GroupArrays::write`] must reproduce.

#[path = "support/device.rs"]
mod device;

use eidola_engine_cuda::cutlass::gemm::{GemmArgs, GemmKind, PARAMS_BYTES, SplitTile, SwapTile};
use eidola_engine_cuda::cutlass::grouped::{
    GROUPED_PARAMS_BYTES, Group, GroupArray, GroupArrays, GroupedArgs, workspace_bytes,
};
use eidola_engine_cuda::cutlass::tma::{TmaSpec, TmaSwizzle, TmaType};
use serde_json::Value;

const A: u64 = 0x7f00_0000_0000;
const B: u64 = 0x7f10_0000_0000;
const D: u64 = 0x7f20_0000_0000;
const SFA: u64 = 0x7f30_0000_0000;
const SFB: u64 = 0x7f40_0000_0000;

struct Case {
    kind: GemmKind,
    args: GemmArgs,
    can_implement: bool,
    grid: [u32; 3],
    params: Vec<u8>,
    defined: Vec<bool>,
    encodes: Vec<Value>,
    /// Whether the oracle encoded its descriptors through a driver (a GPU
    /// host), or ran without one and recorded zeros for them.
    driver: bool,
}

fn records() -> impl Iterator<Item = Value> {
    include_str!("data/cutlass_params.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
}

fn hex(v: &Value) -> Vec<u8> {
    let hex = v.as_str().unwrap();
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn defined(v: &Value) -> Vec<bool> {
    v["defined"]
        .as_str()
        .unwrap()
        .bytes()
        .map(|b| b == b'1')
        .collect()
}

fn cases() -> Vec<Case> {
    records()
        .filter(|v| v.get("groups").is_none())
        .map(|v| {
            // Records before the split kernels carry no split: one batch.
            let splits = v["splits"]
                .as_u64()
                .map_or(1, |s| u32::try_from(s).unwrap());
            let kind = match v["kernel"].as_str().unwrap() {
                "fp8_blockwise" => GemmKind::Fp8Blockwise,
                "bf16" => GemmKind::Bf16,
                "bf16_out" => GemmKind::Bf16Out,
                "bf16_split" => GemmKind::Bf16Split(splits),
                "bf16_swap16" => GemmKind::Bf16Swap,
                "bf16_swap16_split" => GemmKind::Bf16SwapSplit(splits),
                "fp8_swap16" => GemmKind::Fp8Swap(SwapTile::T16),
                "fp8_swap32" => GemmKind::Fp8Swap(SwapTile::T32),
                "fp8_swap64" => GemmKind::Fp8Swap(SwapTile::T64),
                "fp8_split16" => GemmKind::Fp8Split(SplitTile::Swap(SwapTile::T16), splits),
                "fp8_split32" => GemmKind::Fp8Split(SplitTile::Swap(SwapTile::T32), splits),
                "fp8_split64" => GemmKind::Fp8Split(SplitTile::Swap(SwapTile::T64), splits),
                "fp8_split128" => GemmKind::Fp8Split(SplitTile::Wide, splits),
                k => panic!("{k}"),
            };
            let u = |k: &str| u32::try_from(v[k].as_u64().unwrap()).unwrap();
            Case {
                kind,
                args: GemmArgs {
                    m: u("m"),
                    n: u("n"),
                    k: u("k"),
                    a: A,
                    b: B,
                    d: D,
                    sfa: SFA,
                    sfb: SFB,
                    alpha: f32_exact(v["alpha"].as_f64().unwrap()),
                },
                can_implement: v["can_implement"].as_bool().unwrap(),
                grid: [0, 1, 2].map(|i| u32::try_from(v["grid"][i].as_u64().unwrap()).unwrap()),
                params: hex(&v["params"]),
                defined: defined(&v),
                encodes: v["encodes"].as_array().unwrap().clone(),
                driver: v["driver"].as_bool().unwrap_or(true),
            }
        })
        .collect()
}

fn spec_matches(spec: &TmaSpec, rec: &Value) {
    let dtype = match spec.dtype {
        TmaType::U8 => 0,
        TmaType::U16 => 1,
        TmaType::I32 => 3,
        TmaType::F32 => 7,
        TmaType::Bf16 => 9,
        TmaType::Fp4 => 13,
        TmaType::Fp4Unpacked => 14,
    };
    let swizzle = match spec.swizzle {
        TmaSwizzle::None => 0,
        TmaSwizzle::B32 => 1,
        TmaSwizzle::B64 => 2,
        TmaSwizzle::B128 => 3,
        TmaSwizzle::B128Atom32 => 4,
    };
    let list = |k: &str| -> Vec<u64> {
        rec[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect()
    };
    assert_eq!(rec["dtype"].as_u64().unwrap(), dtype, "{spec:?} vs {rec}");
    assert_eq!(
        rec["addr"].as_u64().unwrap(),
        spec.addr,
        "{spec:?} vs {rec}"
    );
    assert_eq!(list("dims"), spec.dims, "{spec:?} vs {rec}");
    assert_eq!(list("strides"), spec.strides, "{spec:?} vs {rec}");
    let box_dims: Vec<u64> = spec.box_dims.iter().map(|&b| b as u64).collect();
    assert_eq!(list("box"), box_dims, "{spec:?} vs {rec}");
    assert_eq!(list("elem_strides"), vec![1; spec.dims.len()]);
    assert_eq!(
        rec["swizzle"].as_u64().unwrap(),
        swizzle,
        "{spec:?} vs {rec}"
    );
    assert_eq!(rec["interleave"].as_u64().unwrap(), 0);
    assert_eq!(rec["l2"].as_u64().unwrap(), 2);
    assert_eq!(rec["oob"].as_u64().unwrap(), 0);
}

/// The descriptors' bytes in Params: A, B, their fallbacks, D.
const DESCRIPTORS: [usize; 5] = [128, 384, 640, 896, 1664];

fn in_descriptor(i: usize) -> bool {
    DESCRIPTORS.iter().any(|&d| (d..d + 128).contains(&i))
}

fn compare(case: &Case, ours: &[u8; PARAMS_BYTES]) {
    for (i, (&o, &theirs)) in ours.iter().zip(&case.params).enumerate() {
        // A record made without a driver holds zeros for its descriptors.
        if case.defined[i] && (case.driver || !in_descriptor(i)) {
            assert_eq!(
                o, theirs,
                "{:?} {:?}: byte {i} differs",
                case.kind, case.args
            );
        }
    }
}

/// Everything but the descriptor bytes themselves, with no GPU: the encode
/// calls (operands, extents, strides, boxes, swizzles), every scalar field, the
/// scheduler and the grid.
#[test]
fn params_match_cutlass_with_recorded_descriptors() {
    let mut checked = 0;
    for case in cases() {
        if !case.can_implement {
            assert!(case.kind.check(&case.args).is_err(), "{:?}", case.args);
            continue;
        }
        // CUTLASS encodes A, B, A (fallback), B (fallback), D.
        let order = [0usize, 1, 4];
        let offsets = [128usize, 384, 1664];
        let mut call = 0;
        let (ours, grid) = case
            .kind
            .params_with(&case.args, 148, |spec| {
                spec_matches(spec, &case.encodes[order[call]]);
                let off = offsets[call];
                call += 1;
                Ok(case.params[off..off + 128].try_into().unwrap())
            })
            .unwrap();
        assert_eq!(call, 3);
        assert_eq!(grid, case.grid, "{:?}", case.args);
        compare(&case, &ours);
        checked += 1;
    }
    assert!(checked >= 20);
    // Every swapped tile is recorded, and every split instance at a split of K.
    for t in SwapTile::ALL {
        assert!(
            cases()
                .iter()
                .any(|c| c.kind == GemmKind::Fp8Swap(t) && c.can_implement),
            "{t:?}"
        );
    }
    for t in SplitTile::ALL {
        assert!(
            cases().iter().any(
                |c| matches!(c.kind, GemmKind::Fp8Split(u, s) if u == t && s > 1)
                    && c.can_implement
            ),
            "{t:?}"
        );
    }
    // The BF16-output instance, and the BF16 split at one range and at several.
    let has = |f: &dyn Fn(GemmKind) -> bool| cases().iter().any(|c| f(c.kind) && c.can_implement);
    assert!(has(&|k| k == GemmKind::Bf16Out));
    assert!(has(&|k| k == GemmKind::Bf16Split(1)));
    assert!(has(&|k| matches!(k, GemmKind::Bf16Split(s) if s > 1)));
    // The swapped BF16 instances: BF16 out, and f32 at one range and at several.
    assert!(has(&|k| k == GemmKind::Bf16Swap));
    assert!(has(&|k| k == GemmKind::Bf16SwapSplit(1)));
    assert!(has(&|k| matches!(k, GemmKind::Bf16SwapSplit(s) if s > 1)));
}

/// The arrays' buffer the oracle's grouped records point into, and their workspace.
const ARRAYS: u64 = 0x7f50_0000_0000;
const WORKSPACE: u64 = 0x7e00_0000_0000;

/// The descriptors' offsets the grouped Params share with the dense ones.
#[test]
fn grouped_params_match_cutlass_with_recorded_descriptors() {
    let mut checked = 0;
    for v in records().filter(|v| v.get("groups").is_some()) {
        let u = |k: &str| u32::try_from(v[k].as_u64().unwrap()).unwrap();
        let (groups, sm_count) = (u("groups"), u("sm_count"));
        assert!(v["can_implement"].as_bool().unwrap());
        assert_eq!(
            usize::try_from(v["params_bytes"].as_u64().unwrap()).unwrap(),
            GROUPED_PARAMS_BYTES
        );
        assert_eq!(v["workspace"].as_u64().unwrap(), workspace_bytes(sm_count));
        let descriptors: Vec<usize> = v["descriptors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| usize::try_from(d.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(descriptors, DESCRIPTORS);
        let params = hex(&v["params"]);
        let defined = defined(&v);
        let driver = v["driver"].as_bool().unwrap();
        let encodes = v["encodes"].as_array().unwrap();
        // CUTLASS encodes A, B, A (fallback), B (fallback), D.
        let order = [0usize, 1, 4];
        let mut call = 0;
        let args = GroupedArgs {
            groups,
            arrays: ARRAYS,
            workspace: WORKSPACE,
        };
        let (ours, grid) = args
            .params_with(sm_count, |spec| {
                spec_matches(spec, &encodes[order[call]]);
                let off = DESCRIPTORS[[0, 1, 4][call]];
                call += 1;
                Ok(params[off..off + 128].try_into().unwrap())
            })
            .unwrap();
        assert_eq!(call, 3);
        assert_eq!(
            grid.to_vec(),
            v["grid"]
                .as_array()
                .unwrap()
                .iter()
                .map(|g| u32::try_from(g.as_u64().unwrap()).unwrap())
                .collect::<Vec<_>>()
        );
        for (i, (&o, &theirs)) in ours.iter().zip(&params).enumerate() {
            if defined[i] && (driver || !in_descriptor(i)) {
                assert_eq!(
                    o, theirs,
                    "{groups} groups at {sm_count} SMs: byte {i} differs"
                );
            }
        }
        checked += 1;
    }
    assert!(checked >= 3);
}

/// One group's entry in every array, as CUTLASS builds it for a packed group.
#[test]
fn group_arrays_match_cutlass() {
    let mut checked = 0;
    for v in records().filter(|v| v.get("groups").is_some()) {
        let u = |k: &str| u32::try_from(v[k].as_u64().unwrap()).unwrap();
        let g = &v["group"];
        let rows = u32::try_from(g["rows"].as_u64().unwrap()).unwrap();
        let (n, k) = (u("n"), u("k"));
        let group = Group {
            n,
            k,
            rows,
            w: A,
            w_scales: SFB,
            a: B,
            a_scales: SFA,
            scale_stride: rows,
            out: D,
            out_stride: n,
        };
        let arrays = GroupArrays { groups: 1 };
        let bytes = arrays.write(&[group]).unwrap();
        let entry = |a: GroupArray| {
            let off = arrays.offset(a);
            &bytes[off..off + a.element()]
        };
        for (a, key) in [
            (GroupArray::Shapes, "shape"),
            (GroupArray::StrideA, "stride_a"),
            (GroupArray::StrideB, "stride_b"),
            (GroupArray::StrideD, "stride_d"),
            (GroupArray::LayoutSfa, "layout_sfa"),
            (GroupArray::LayoutSfb, "layout_sfb"),
        ] {
            assert_eq!(entry(a), hex(&g[key]), "{key} of {g}");
        }
        for (a, addr) in [
            (GroupArray::PtrA, A),
            (GroupArray::PtrB, B),
            (GroupArray::PtrSfa, SFB),
            (GroupArray::PtrSfb, SFA),
            (GroupArray::PtrD, D),
        ] {
            assert_eq!(entry(a), addr.to_le_bytes(), "{a:?}");
        }
        checked += 1;
    }
    assert!(checked >= 3);
}

/// The full defined image, descriptors encoded by this machine's driver.
#[test]
fn params_match_cutlass_with_driver_descriptors() {
    if !device::device(&device::this_test(), eidola_engine_cuda::Gpu::available()) {
        return;
    }
    let _gpu = eidola_engine_cuda::Gpu::open(0).unwrap();
    for case in cases().into_iter().filter(|c| c.can_implement) {
        let (ours, _) = case
            .kind
            .params_with(&case.args, 148, |s| s.encode())
            .unwrap();
        compare(&case, &ours);
    }
    // The grouped kernel's placeholder descriptors encode on this driver.
    let args = GroupedArgs {
        groups: 3,
        arrays: ARRAYS,
        workspace: WORKSPACE,
    };
    args.params_with(148, |s| s.encode()).unwrap();
}

/// An f64 the JSON holds for an f32 field, which must round-trip exactly.
fn f32_exact(x: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "checked to round-trip below"
    )]
    let y = x as f32;
    assert_eq!(f64::from(y), x, "{x} is not an f32");
    y
}
