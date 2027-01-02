//! The NVFP4 GEMM's Rust-built `Params` and operand storage against CUTLASS's own.
//!
//! `tests/data/cutlass_nvfp4.jsonl` is the output of the oracle's `nvfp4` run
//! (`oracle/cutlass_params.cu`), made without a driver: its descriptors are all ones, so
//! their encode calls are compared, and of their bytes the one bit CuTe clears. With a GPU
//! the driver must take every descriptor too.

#[path = "support/device.rs"]
mod device;

use eidola_engine_cuda::cutlass::nvfp4::{
    Nvfp4Args, Nvfp4Tile, PARAMS_BYTES, pack_scales, scale_bytes,
};
use eidola_engine_cuda::cutlass::tma::{TmaSpec, TmaSwizzle, TmaType};
use serde_json::Value;

const X: u64 = 0x7f00_0000_0000;
const W: u64 = 0x7f10_0000_0000;
const OUT: u64 = 0x7f20_0000_0000;
const X_SCALES: u64 = 0x7f30_0000_0000;
const W_SCALES: u64 = 0x7f40_0000_0000;

fn records() -> Vec<Value> {
    include_str!("data/cutlass_nvfp4.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn hex(v: &Value) -> Vec<u8> {
    let hex = v.as_str().unwrap();
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn list(v: &Value) -> Vec<u64> {
    let v = v.as_array().unwrap();
    v.iter().map(|x| x.as_u64().unwrap()).collect()
}

fn case(v: &Value) -> Option<(Nvfp4Tile, Nvfp4Args)> {
    let tile = match v.get("kernel")?.as_str().unwrap() {
        "nvfp4_swap64" => Nvfp4Tile::Swap64,
        "nvfp4_swap128" => Nvfp4Tile::Swap128,
        "nvfp4_wide" => Nvfp4Tile::Wide,
        "nvfp4_pair" => Nvfp4Tile::Pair,
        k => panic!("{k}"),
    };
    let u = |k: &str| u32::try_from(v[k].as_u64().unwrap()).unwrap();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "checked to round-trip below"
    )]
    let alpha = v["alpha"].as_f64().unwrap() as f32;
    assert_eq!(f64::from(alpha), v["alpha"].as_f64().unwrap());
    let args = Nvfp4Args {
        m: u("m"),
        n: u("n"),
        k: u("k"),
        x: X,
        x_scales: X_SCALES,
        w: W,
        w_scales: W_SCALES,
        out: OUT,
        alpha,
    };
    Some((tile, args))
}

fn assert_spec(spec: &TmaSpec, rec: &Value) {
    let dtype = match spec.dtype {
        TmaType::U16 => 1,
        TmaType::Bf16 => 9,
        TmaType::Fp4 => 13,
        t => panic!("{t:?}"),
    };
    let swizzle = match spec.swizzle {
        TmaSwizzle::None => 0,
        TmaSwizzle::B128 => 3,
        s => panic!("{s:?}"),
    };
    let box_dims: Vec<u64> = spec.box_dims.iter().map(|&b| b.into()).collect();
    assert_eq!(rec["dtype"], dtype, "{spec:?} vs {rec}");
    assert_eq!(rec["addr"], spec.addr, "{spec:?} vs {rec}");
    assert_eq!(list(&rec["dims"]), spec.dims, "{spec:?} vs {rec}");
    assert_eq!(list(&rec["strides"]), spec.strides, "{spec:?} vs {rec}");
    assert_eq!(list(&rec["box"]), box_dims, "{spec:?} vs {rec}");
    assert_eq!(list(&rec["elem_strides"]), vec![1; spec.dims.len()]);
    assert_eq!(rec["swizzle"], swizzle, "{spec:?} vs {rec}");
    assert_eq!(
        (&rec["interleave"], &rec["l2"], &rec["oob"]),
        (&0.into(), &2.into(), &0.into())
    );
}

/// Bytes of the epilogue no field owns, which the oracle's stack held equal in every one of
/// its builds: after its two 4-byte fields that precede a pointer, and after the output's
/// descriptor.
fn padding(i: usize) -> bool {
    (2308..2312).contains(&i) || (2340..2344).contains(&i) || (2816..2944).contains(&i)
}

#[test]
fn params_match_cutlass() {
    let mut checked = Vec::new();
    for v in records() {
        let Some((tile, args)) = case(&v) else {
            continue;
        };
        if !v["can_implement"].as_bool().unwrap() {
            assert!(tile.check(&args).is_err(), "{tile:?} {args:?}");
            continue;
        }
        assert_eq!(v["params_bytes"], PARAMS_BYTES);
        // CUTLASS encodes A, B, their fallbacks, the scales, their fallbacks, D.
        let encodes = v["encodes"].as_array().unwrap();
        assert_eq!(encodes.len(), 9);
        for (at, fallback) in [(0, 2), (1, 3), (4, 6), (5, 7)] {
            assert_eq!(encodes[at], encodes[fallback]);
        }
        let mut order = [0, 1, 4, 5, 8].into_iter();
        let (ours, grid) = tile
            .params_with(&args, 148, |spec| {
                assert_spec(spec, &encodes[order.next().unwrap()]);
                Ok([0xff; 128])
            })
            .unwrap();
        assert_eq!(order.next(), None);
        assert_eq!(list(&v["grid"]), grid.map(u64::from), "{tile:?} {args:?}");
        let defined = v["defined"].as_str().unwrap().as_bytes();
        for (i, (o, theirs)) in ours.iter().zip(hex(&v["params"])).enumerate() {
            if defined[i] == b'1' && !padding(i) {
                assert_eq!(*o, theirs, "{tile:?} {args:?}: byte {i}");
            }
        }
        // Every descriptor was compared whole.
        for at in list(&v["descriptors"]) {
            let at = usize::try_from(at).unwrap();
            assert!(defined[at..at + 128].iter().all(|b| *b == b'1'));
        }
        checked.push(tile);
    }
    for tile in Nvfp4Tile::ALL {
        assert!(
            checked.iter().filter(|t| **t == tile).count() >= 6,
            "{tile:?}"
        );
    }
}

/// Codes as a checkpoint packs them, and [`pack_scales`]'s layout, are what CuTe's own
/// element writes store.
#[test]
fn storage_matches_cutlass() {
    let mut checked = 0;
    for v in records() {
        let Some(shape) = v.get("storage") else {
            continue;
        };
        let u = |k: &str| u32::try_from(shape[k].as_u64().unwrap()).unwrap();
        let (rows, k) = (u("rows"), u("k"));
        let code = |r: u32, j: u32| u8::try_from((7 * r + 3 * j) % 16).unwrap();
        let codes: Vec<u8> = (0..rows)
            .flat_map(|r| (0..k / 2).map(move |b| code(r, 2 * b) | code(r, 2 * b + 1) << 4))
            .collect();
        assert_eq!(codes, hex(&v["codes"]));
        let scales: Vec<u8> = (0..rows * (k / 16))
            .map(|i| u8::try_from(i % 127).unwrap())
            .collect();
        // CuTe's write leaves the bytes no row owns at the oracle's fill.
        let theirs = hex(&v["scales"]);
        let ours = pack_scales(&scales, rows, k).unwrap();
        assert_eq!(ours.len(), theirs.len());
        assert_eq!(ours.len(), scale_bytes(rows, k));
        let owned = theirs.iter().filter(|b| **b != 0xff).count();
        assert_eq!(owned, scales.len());
        for (i, (o, t)) in ours.iter().zip(&theirs).enumerate() {
            assert_eq!(
                *o,
                if *t == 0xff { 0 } else { *t },
                "{rows} x {k}: byte {i}"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 2);
    // A sign or a NaN has no stored form, and a partial step no layout.
    assert!(pack_scales(&[0x80, 0, 0, 0], 1, 64).is_err());
    assert!(pack_scales(&[0x7f, 0, 0, 0], 1, 64).is_err());
    assert!(pack_scales(&[0, 0], 1, 32).is_err());
}

/// This machine's driver takes every descriptor.
#[test]
fn the_driver_encodes_every_descriptor() {
    if !device::device(&device::this_test(), eidola_engine_cuda::Gpu::available()) {
        return;
    }
    let _gpu = eidola_engine_cuda::Gpu::open(0).unwrap();
    for (tile, args) in records().iter().filter_map(case) {
        if tile.check(&args).is_ok() {
            tile.params_with(&args, 148, |s| s.encode()).unwrap();
        }
    }
}
