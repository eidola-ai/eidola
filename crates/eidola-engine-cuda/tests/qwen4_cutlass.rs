//! The Qwen4 fast profile's CUTLASS instances.
//!
//! On a device, for the device's own image and the family image:
//!
//! - `fast_bf16_configs_agree`: the BF16-output GEMM gives every element the f32 GEMM's
//!   value rounded to BF16, for a row alone and in a batch; the split BF16 GEMM at each
//!   projection's split gives, in each part, the unsplit f32 GEMM over that range of K, so
//!   its consumer's sum in split order is a pure function of the row; and Qwen4's build
//!   of the f32 instance, launched dependent, gives the shared one's bytes, unsplit and
//!   split, both its entry that prefetches each CTA's weight before the grid-dependency
//!   wait and its entry without the prefetch (the BF16-output instance, which prefetches
//!   too, is held to the rounded f32 values above); and at up to 16 rows the swapped
//!   instances the fast profile runs there give those same bytes: BF16 out, the f32
//!   product unsplit, and each split's parts.
//! - `expert_routes_never_give_the_narrow_gemm_more_than_its_tile`: the expert GEMM's
//!   band sends the narrow GEMM only steps whose experts hold at most its 16 rows, with
//!   a block for every expert the step's pairs can reach.
//! - `bf16_routes_follow_the_row_bands`: the kernel each projection runs on is fixed by
//!   its form and row count (`BF16_ROW_BANDS`).
//! - `skinny_gemm_equals_the_production_gemm`: at each of 1 to 8 rows the skinny `mma.sync`
//!   GEMM gives the production CUTLASS instance's bytes for every shape and form it
//!   serves: BF16 out, the f32 product, and each split's parts; and its entry over a
//!   reordered K does not, so the comparison is seen to depend on the order over K.
//! - `narrow_expert_gemm_equals_the_grouped_gemm`: with up to 16 rows an expert, the
//!   narrow tcgen05 expert GEMM gives the grouped instance's bytes for every routed row
//!   of the experts' shapes, its launch over the experts with rows or over every expert;
//!   and its entries promoting unfused or over a reversed K do not.
//! - `fast_moe_configs_agree`: over routings with one row in an expert, 300 rows in one
//!   expert, empty experts and every count of rows sharing a tile, the grouped FP8 GEMM
//!   gives each routed row the bits the dense swapped GEMM (32-row tile) gives that row
//!   alone against its expert, so a row's output never depends on which rows share its
//!   experts; and it writes no row outside the groups.
//! - `device_group_arrays_on_the_device`: the grouped GEMM's per-group arrays written on
//!   the device from the permutation's layout are the bytes the host writes from the
//!   expert counts; and the launch that writes them in the experts' input quantiser's
//!   launch writes every byte the two launches write alone.
//!
//! Skipped, saying so, without a device or `EIDOLA_ENGINE_KERNELS_DIR`. Without one, the
//! host checks below hold the plan: each projection's split, fixed by its weight's shape,
//! the expert groups' layout over the experts' row space, and the arrays' kernel body
//! compiled for the host.

mod qwen4_common;

use cudarc::driver::CudaSlice;
use eidola_engine_cuda::bf16;
use eidola_engine_cuda::launch::dptr;
use eidola_engine_cuda::mimo::engine_ops::{expert_placement, psum_rows};
use eidola_engine_cuda::mimo::gemm::{BF16_SWAP_ROWS, Gemm, GemmArgs, GemmKind, SwapTile};
use eidola_engine_cuda::mimo::gemm_grouped::{
    GROUPED_KERNEL, Group, GroupArray, GroupArrays, GroupedArgs, GroupedGemm, workspace_bytes,
};
use eidola_engine_cuda::mimo::support::EXPERTS;
use eidola_engine_cuda::qwen4::abi::{
    GatherGroupsParams, MoeGroupsParams, QuantGatherParams, STATUS_BAD_GROUPS,
};
use eidola_engine_cuda::qwen4::abi::{
    MixActParams, MixOutParams, MixerUpParams, RouteParams, SkinnyParams, SkinnyRouteParams,
};
use eidola_engine_cuda::qwen4::cuda::{BF16_IMAGE, BF16_SWAP_IMAGE, BF16_UNPREFETCHED_ENTRY};
use eidola_engine_cuda::qwen4::cutlass::{
    BF16_SPLITS, Bf16Route, EXPERT_ROW_ALIGN, ExpertGemm, ExpertGemmArgs, ExpertRoute, bf16_kind,
    bf16_route, counts_of_ends, groups_params,
};
use eidola_engine_cuda::qwen4::executor::fast_bf16_forms;
use eidola_engine_cuda::qwen4::kernels::{
    MIXER_UP_ROWS, NARROW_ROWS, Qwen4Moe, Qwen4Narrow, Qwen4Ops, Qwen4Skinny, SKINNY_ROWS,
    moe_groups_grid, quant_gather_grid, quant_gather_groups_grid,
};
use eidola_engine_cuda::{Gpu, ImageArch, ImageSource, KernelDir, KernelModule};
use eidola_engine_model::qwen4::Qwen4Config;
use qwen4_common::{Lcg, bits, setup};

// ---- host checks ----

/// The BF16 projections' shapes `(n, k)` with BF16 output (or, the head, f32), and
/// those whose f32 parts their consumer sums, with their splits: every shape of the
/// released model's fast BF16 path ([`BF16_FORMS`]), and two of other widths.
const BF16_OUT_SHAPES: [(u32, u32); 11] = [
    (12352, 2048),
    (9856, 2048),
    (8192, 256),
    // Shapes the released model does not have.
    (10240, 2048),
    (256, 128),
    // The MoE's stacked weight, padded to a multiple of 8 rows.
    (1288, 2048),
    // The shared expert's down.
    (2048, 512),
    // The n-gram injection's key and value (the value's shape also the drafter's two
    // input projections).
    (8192, 2048),
    (2048, 2048),
    // The final mixer's down, which has no injection rows.
    (256, 8192),
    // The head, over the vocabulary.
    (248_320, 2048),
];
const SPLIT_SHAPES: [((u32, u32), u32); 2] = [((2048, 4096), 4), ((260, 8192), 16)];

/// Every BF16 projection of the released model's fast path, as its weight's shape and
/// the GEMM form the executor runs it on: the weight's own, BF16 rows or split parts,
/// and the head's f32 rows.
const BF16_FORMS: [((u32, u32), GemmKind); 11] = [
    ((12352, 2048), GemmKind::Bf16Out),
    ((9856, 2048), GemmKind::Bf16Out),
    ((8192, 256), GemmKind::Bf16Out),
    ((1288, 2048), GemmKind::Bf16Out),
    ((2048, 512), GemmKind::Bf16Out),
    ((8192, 2048), GemmKind::Bf16Out),
    ((2048, 2048), GemmKind::Bf16Out),
    ((256, 8192), GemmKind::Bf16Out),
    ((248_320, 2048), GemmKind::Bf16),
    ((2048, 4096), GemmKind::Bf16Split(4)),
    ((260, 8192), GemmKind::Bf16Split(16)),
];

/// The released model's configuration.
fn released() -> Qwen4Config {
    Qwen4Config::from_json_bytes(
        include_bytes!("../../eidola-engine-model/tests/data/qwen4-35b-a3b.config.json"),
        "qwen4-35b-a3b.config.json",
    )
    .unwrap()
}

/// [`BF16_FORMS`] lists exactly the shapes and forms the executor runs on the released
/// model, drafting or not, and the production instance of each form takes every row
/// count the skinny GEMM serves, as the skinny GEMM does.
#[test]
fn the_bf16_form_table_is_the_executors() {
    let c = released();
    let drafting = fast_bf16_forms(&c, &BF16_SPLITS, true);
    for (form, why) in BF16_FORMS
        .iter()
        .map(|f| (f, "not a form the executor runs"))
        .chain(drafting.iter().map(|f| (f, "missing from the table")))
    {
        assert!(
            BF16_FORMS.contains(form) && drafting.contains(form),
            "{form:?}: {why}"
        );
    }
    for form in fast_bf16_forms(&c, &BF16_SPLITS, false) {
        assert!(drafting.contains(&form), "{form:?}");
    }
    // The production GEMMs' own tests take every shape.
    for (shape, form) in BF16_FORMS {
        assert!(
            BF16_OUT_SHAPES.contains(&shape) || SPLIT_SHAPES.contains(&(shape, form.splits())),
            "{shape:?}"
        );
    }
    for ((n, k), form) in BF16_FORMS {
        for rows in 1..=SKINNY_ROWS {
            let args = GemmArgs {
                m: rows,
                n,
                k,
                a: 0,
                b: 0,
                d: 0,
                sfa: 0,
                sfb: 0,
                alpha: 1.0,
            };
            form.check(&args)
                .unwrap_or_else(|e| panic!("{n}x{k} {form:?} at {rows} rows: {e}"));
            assert_eq!(
                bf16_route(form, n, k, rows),
                Bf16Route::Skinny,
                "{n}x{k} {form:?} at {rows} rows"
            );
        }
    }
}

/// The route of each projection shape is a function of its form and the row count
/// alone, by the bands: the skinny GEMM to 8 rows, the swapped instance of the form to
/// 16, the form's own past that.
#[test]
fn bf16_routes_follow_the_row_bands() {
    let shapes = BF16_OUT_SHAPES
        .iter()
        .chain(SPLIT_SHAPES.iter().map(|(s, _)| s));
    for &(n, k) in shapes {
        for kind in [GemmKind::Bf16, bf16_kind(n, k)] {
            for rows in 1..=8 {
                assert_eq!(
                    bf16_route(kind, n, k, rows),
                    Bf16Route::Skinny,
                    "{n}x{k} {kind:?}"
                );
            }
            let swapped = match kind {
                GemmKind::Bf16Out => GemmKind::Bf16Swap,
                GemmKind::Bf16 => GemmKind::Bf16SwapSplit(1),
                GemmKind::Bf16Split(s) => GemmKind::Bf16SwapSplit(s),
                k => panic!("{k:?}"),
            };
            for rows in 9..=16 {
                assert_eq!(bf16_route(kind, n, k, rows), Bf16Route::Cutlass(swapped));
            }
            for rows in [17, 64, 2048] {
                assert_eq!(bf16_route(kind, n, k, rows), Bf16Route::Cutlass(kind));
            }
        }
    }
    // A K the skinny GEMM's stages do not divide, and a BF16 output the swapped
    // instance cannot store, fall through to the next band.
    assert_eq!(
        bf16_route(GemmKind::Bf16Out, 2048, 4104, 1),
        Bf16Route::Cutlass(GemmKind::Bf16Swap)
    );
    assert_eq!(
        bf16_route(GemmKind::Bf16Split(4), 2048, 4096 + 128, 1),
        Bf16Route::Cutlass(GemmKind::Bf16SwapSplit(4))
    );
    assert_eq!(
        bf16_route(GemmKind::Bf16Out, 260, 8192, 12),
        Bf16Route::Cutlass(GemmKind::Bf16Out)
    );
}

/// The narrow expert GEMM takes an expert's rows in one 16-wide MMA tile, and a step's
/// rows put at most one row each on an expert (a row's experts are distinct): the band
/// sends it only steps of at most 16 rows, so that no expert it is given holds more,
/// and gives it a block for every expert a step's pairs can reach.
#[test]
fn expert_routes_never_give_the_narrow_gemm_more_than_its_tile() {
    assert_eq!(NARROW_ROWS, 16, "the narrow kernel's MMA N");
    let top_k = 8u32;
    for (n, k) in [(1024u32, 2048u32), (2048, 512)] {
        for experts in [8u32, 256] {
            for rows in 0..=600u32 {
                let pairs = rows * top_k;
                let args = ExpertGemmArgs {
                    gemm: ExpertGemm {
                        n,
                        k,
                        w: 0,
                        w_scales: 0,
                        a: 0,
                        a_scales: 0,
                        m_pad: pairs
                            .next_multiple_of(EXPERT_ROW_ALIGN)
                            .max(EXPERT_ROW_ALIGN),
                        out: 0,
                        out_stride: n,
                    },
                    ends: 0,
                    num_experts: experts,
                    status: 0,
                    arrays: 0,
                    workspace: 0,
                    then: None,
                    written: true,
                    rows,
                    pairs,
                };
                match args.route() {
                    ExpertRoute::Narrow { slots } => {
                        assert!(rows <= NARROW_ROWS, "{rows} rows went narrow");
                        assert!(slots >= pairs.min(experts), "{rows} rows, {slots} slots");
                        assert!(slots <= experts);
                    }
                    ExpertRoute::Grouped => assert!(rows > NARROW_ROWS, "{rows} rows went grouped"),
                }
            }
        }
    }
}

#[test]
fn bf16_split_is_fixed_by_the_weight_shape() {
    let args = |m, (n, k): (u32, u32)| GemmArgs {
        m,
        n,
        k,
        a: 0,
        b: 0,
        d: 0,
        sfa: 0,
        sfb: 0,
        alpha: 1.0,
    };
    for shape in BF16_OUT_SHAPES {
        assert_eq!(bf16_kind(shape.0, shape.1), GemmKind::Bf16Out, "{shape:?}");
    }
    for (shape, splits) in SPLIT_SHAPES {
        assert_eq!(
            bf16_kind(shape.0, shape.1),
            GemmKind::Bf16Split(splits),
            "{shape:?}"
        );
    }
    // Every choice runs at every row count: the kind never depends on the rows.
    for shape in BF16_OUT_SHAPES
        .into_iter()
        .chain(SPLIT_SHAPES.map(|(s, _)| s))
    {
        let kind = bf16_kind(shape.0, shape.1);
        for m in [1, 2, 3, 31, 32, 33, 128, 300, 4096] {
            kind.check(&args(m, shape))
                .unwrap_or_else(|e| panic!("{shape:?} at {m} rows: {e}"));
        }
    }
    // A shape the BF16-output instance cannot read runs one split.
    assert_eq!(bf16_kind(20, 512), GemmKind::Bf16Split(1));
    assert_eq!(bf16_kind(24, 512), GemmKind::Bf16Out);
    // A split that does not divide K into 16-byte rows is refused.
    assert!(
        GemmKind::Bf16Split(3)
            .check(&args(1, (2048, 4096)))
            .is_err()
    );
    assert!(
        GemmKind::Bf16Split(4)
            .check(&args(1, (2046, 4096)))
            .is_err()
    );
}

#[test]
fn bf16_split_rejects_overflowing_splits() {
    let args = GemmArgs {
        m: 1,
        n: 2048,
        k: 4096,
        a: 1 << 40,
        b: 2 << 40,
        d: 3 << 40,
        sfa: 0,
        sfb: 0,
        alpha: 1.0,
    };
    for splits in [1, 4, 512] {
        GemmKind::Bf16Split(splits).check(&args).unwrap();
    }
    for splits in [0, 3, 513, 0x2000_0000, 0x2000_0001, u32::MAX] {
        let kind = GemmKind::Bf16Split(splits);
        assert!(kind.check(&args).is_err(), "{splits}");
        assert!(
            kind.params_with(&args, 148, |_| panic!("invalid split reached TMA encoding"))
                .is_err(),
            "{splits}"
        );
    }
}

#[test]
fn bf16_rejects_zero_width() {
    let args = GemmArgs {
        m: 1,
        n: 0,
        k: 64,
        a: 1 << 40,
        b: 2 << 40,
        d: 3 << 40,
        sfa: 0,
        sfb: 0,
        alpha: 1.0,
    };
    for kind in [GemmKind::Bf16, GemmKind::Bf16Out] {
        kind.check(&GemmArgs { n: 8, ..args }).unwrap();
        assert!(kind.check(&args).is_err(), "{kind:?}");
        assert!(
            kind.params_with(&args, 148, |_| panic!("zero width reached TMA encoding"))
                .is_err(),
            "{kind:?}"
        );
    }
}

fn expert_gemm(n: u32, k: u32, m_pad: u32) -> ExpertGemm {
    ExpertGemm {
        n,
        k,
        w: 1 << 40,
        w_scales: 2 << 40,
        a: 3 << 40,
        a_scales: 4 << 40,
        m_pad,
        out: 5 << 40,
        out_stride: n,
    }
}

#[test]
fn expert_groups_follow_the_permutation_layout() {
    let (n, k) = (1024u32, 2048u32);
    let counts = [3u32, 0, 128, 129, 1];
    let starts = [0u64, 128, 128, 256, 512];
    let e = expert_gemm(n, k, 640);
    let groups = e.groups(&counts).unwrap();
    assert_eq!(groups.len(), counts.len());
    for (i, g) in groups.iter().enumerate() {
        let (i64_, s) = (i as u64, starts[i]);
        assert_eq!(s % u64::from(EXPERT_ROW_ALIGN), 0);
        assert_eq!(g.rows, counts[i]);
        assert_eq!(g.w, e.w + i64_ * u64::from(n * k));
        assert_eq!(
            g.w_scales,
            e.w_scales + 4 * i64_ * u64::from((k / 128) * (n / 128))
        );
        assert_eq!(g.a, e.a + s * u64::from(k));
        assert_eq!(g.a_scales, e.a_scales + 4 * s);
        assert_eq!(g.scale_stride, 640);
        assert_eq!(g.out, e.out + 2 * s * u64::from(n));
        g.check().unwrap();
    }
    // Rows past m_pad are refused; the last run's rounding need not fit.
    assert!(expert_gemm(n, k, 513).groups(&counts).is_ok());
    assert!(expert_gemm(n, k, 512).groups(&counts).is_err());
    assert!(expert_gemm(n, k, 640).groups(&[641]).is_err());
}

#[test]
fn the_placements_ends_give_groups_holding_every_pair() {
    let (n, k, top_k) = (256u32, 128u32, 8usize);
    for tokens in [1usize, 3, 17, 64] {
        // Experts clustered on a few ids so some runs pass 128 rows.
        let ids: Vec<i32> = (0..tokens * top_k)
            .map(|i| i32::try_from((i * 7 + i / 5) % if i % 3 == 0 { 3 } else { 256 }).unwrap())
            .collect();
        let (row_of, ends) = expert_placement(&ids);
        let counts = counts_of_ends(&ends).unwrap();
        for (x, &c) in counts.iter().enumerate() {
            let want = ids
                .iter()
                .filter(|&&id| id == i32::try_from(x).unwrap())
                .count();
            assert_eq!(c as usize, want, "expert {x}");
        }
        let m_pad = u32::try_from(psum_rows(tokens, top_k)).unwrap();
        let e = expert_gemm(n, k, m_pad);
        let groups = e.groups(&counts).unwrap();
        for (pair, (&row, &id)) in row_of.iter().zip(&ids).enumerate() {
            let g = &groups[usize::try_from(id).unwrap()];
            let start = (g.a - e.a) / u64::from(k);
            let row = u64::try_from(row).unwrap();
            assert!(
                (start..start + u64::from(g.rows)).contains(&row),
                "pair {pair}'s row {row} outside its expert's group"
            );
        }
    }
    assert!(counts_of_ends(&[3, 2]).is_err(), "an end before its start");
    assert!(
        counts_of_ends(&[3, 100]).is_err(),
        "an end before the rounded start"
    );
    assert_eq!(counts_of_ends(&[3, 128, 130]).unwrap(), [3, 0, 2]);
}

#[test]
fn expert_groups_allow_trailing_empty_experts() {
    for (m_pad, counts) in [(513, &[3, 0, 128, 129, 1][..]), (1, &[1][..]), (0, &[][..])] {
        let e = expert_gemm(1024, 2048, m_pad);
        let original = e.groups(counts).unwrap();
        let mut padded_counts = counts.to_vec();
        padded_counts.extend([0, 0]);
        let groups = e.groups(&padded_counts).unwrap();
        assert_eq!(&groups[..counts.len()], original);
        assert_eq!(groups.len(), padded_counts.len());
        for g in &groups[counts.len()..] {
            assert_eq!(g.rows, 0);
            g.check().unwrap();
        }
        GroupArrays {
            groups: u32::try_from(groups.len()).unwrap(),
        }
        .write(&groups)
        .unwrap();
        // A nonempty expert still needs its aligned run to fit.
        padded_counts.push(1);
        assert!(e.groups(&padded_counts).is_err());
    }
}

#[test]
fn group_arrays_are_disjoint_and_aligned() {
    for groups in [1u32, 3, 8, 256] {
        let arrays = GroupArrays { groups };
        let mut end = 0;
        for a in GroupArray::ALL {
            let off = arrays.offset(a);
            assert_eq!(off % 16, 0, "{a:?}");
            assert!(off >= end, "{a:?} overlaps the array before it");
            end = off + a.element() * groups as usize;
        }
        assert_eq!(end, arrays.bytes());
    }
    let arrays = GroupArrays { groups: 2 };
    let g = expert_gemm(256, 128, 256).groups(&[1, 2]).unwrap();
    assert!(arrays.write(&g[..1]).is_err());
    let bytes = arrays.write(&g).unwrap();
    // The second group's entries follow the first's in each array.
    let at = |a: GroupArray, i: usize| {
        let off = arrays.offset(a) + i * a.element();
        bytes[off..off + a.element()].to_vec()
    };
    assert_eq!(at(GroupArray::PtrB, 1), g[1].a.to_le_bytes());
    assert_eq!(
        at(GroupArray::Shapes, 1),
        [256u32, 2, 128].map(u32::to_le_bytes).concat()
    );
    // Each group reads its rows of the shared activation-scale array in place: its
    // K-block stride is the array's row count, not its own.
    assert_eq!(
        at(GroupArray::LayoutSfb, 1),
        [2u32, 1, 1, 256, 256].map(u32::to_le_bytes).concat()
    );
    // A group the kernel's loads cannot serve is refused.
    let mut bad = g.clone();
    bad[0].k = 100;
    assert!(arrays.write(&bad).is_err());
    let mut bad = g;
    bad[1].scale_stride = 1;
    assert!(arrays.write(&bad).is_err());
}

#[test]
fn grouped_params_do_not_depend_on_the_routing() {
    // The Params name the arrays, never their contents: one build serves every step.
    let args = GroupedArgs {
        groups: 256,
        arrays: 1 << 40,
        workspace: 2 << 40,
    };
    let zero = |_: &_| Ok([0u8; 128]);
    let (p, grid) = args.params_with(148, zero).unwrap();
    assert_eq!(grid, [148, 1, 1]);
    assert_eq!(args.params_with(148, zero).unwrap().0, p);
    assert!(
        GroupedArgs {
            workspace: (2 << 40) + 64,
            ..args
        }
        .params_with(148, zero)
        .is_err()
    );
    assert_eq!(workspace_bytes(148), 148 * 13 * 128);
}

/// The expert MLP's two GEMMs over one row space of `m_pad` rows: gate‖up and down.
fn mlp_gemms(m_pad: u32) -> [ExpertGemm; 2] {
    [
        expert_gemm(1024, 2048, m_pad),
        ExpertGemm {
            w: 6 << 40,
            w_scales: 7 << 40,
            a: 8 << 40,
            a_scales: 9 << 40,
            out: 10 << 40,
            out_stride: 2056,
            ..expert_gemm(2048, 512, m_pad)
        },
    ]
}

/// A routing's router ids over the 256 experts giving expert `e` `counts[e]` pairs,
/// in an order the LCG shuffles.
fn ids_for(g: &mut Lcg, counts: &[u32]) -> Vec<i32> {
    let mut ids: Vec<i32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &c)| std::iter::repeat_n(i32::try_from(e).unwrap(), c as usize))
        .collect();
    for i in (1..ids.len()).rev() {
        let j = usize::try_from(g.below(i as u64 + 1)).unwrap();
        ids.swap(i, j);
    }
    ids
}

/// Routings the device-written arrays are held to, as router ids over the 256
/// experts: every count of rows 0 through 33 and 63 through 65 beside empty experts;
/// one row each in the first and last experts; 300 rows in one; no pairs at all; and
/// top-8 picks of 64 tokens.
fn group_routings() -> Vec<(&'static str, Vec<i32>)> {
    let experts = EXPERTS;
    let mut g = Lcg(0x96a);
    let mut every = vec![0u32; experts];
    for (i, c) in (0..=33u32).chain(63..=65).enumerate() {
        every[(i * 7) % experts] = c;
    }
    let mut ends = vec![0u32; experts];
    ends[0] = 1;
    ends[experts - 1] = 1;
    let mut full = vec![0u32; experts];
    full[17] = 300;
    let mut top8 = Vec::new();
    for _ in 0..64 {
        let mut picked: Vec<i32> = Vec::new();
        while picked.len() < 8 {
            let e = i32::try_from(g.below(experts as u64)).unwrap();
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        top8.extend(picked);
    }
    vec![
        ("every count", ids_for(&mut g, &every)),
        ("first and last", ids_for(&mut g, &ends)),
        ("300 in one", ids_for(&mut g, &full)),
        ("no pairs", Vec::new()),
        ("top-8 of 64 tokens", top8),
    ]
}

/// The bytes `eidola_qwen4_moe_groups` must leave in each GEMM's arrays for the
/// permutation's layout `ends` over `m_pad` rows, and the status, from `groups`
/// (one per expert, per GEMM).
struct GroupsCase {
    label: String,
    experts: u32,
    ends: Vec<i32>,
    m_pad: u32,
    want: Vec<Vec<u8>>,
    status: u32,
}

fn groups_cases() -> Vec<GroupsCase> {
    let arrays = GroupArrays {
        groups: u32::try_from(EXPERTS).unwrap(),
    };
    let mut cases = Vec::new();
    for (label, ids) in group_routings() {
        // The permutation's layout and the rows its launch is sized for.
        let (_, ends) = expert_placement(&ids);
        let mut counts = vec![0u32; EXPERTS];
        for &id in &ids {
            counts[usize::try_from(id).unwrap()] += 1;
        }
        let m_pad = u32::try_from(psum_rows(ids.len(), 1).max(128)).unwrap();
        let want = mlp_gemms(m_pad)
            .iter()
            .map(|e| arrays.write(&e.groups(&counts).unwrap()).unwrap())
            .collect();
        cases.push(GroupsCase {
            label: label.into(),
            experts: arrays.groups,
            ends,
            m_pad,
            want,
            status: 0,
        });
    }
    // Seven experts: arrays whose lengths are no multiple of 16 bytes, each padded.
    let counts = [3u32, 0, 128, 129, 1, 0, 64];
    let mut ends = Vec::new();
    let mut start = 0u32;
    for &c in &counts {
        ends.push(i32::try_from(start + c).unwrap());
        start = (start + c).next_multiple_of(EXPERT_ROW_ALIGN);
    }
    let seven = GroupArrays { groups: 7 };
    cases.push(GroupsCase {
        label: "seven experts".into(),
        experts: 7,
        ends,
        m_pad: 768,
        want: mlp_gemms(768)
            .iter()
            .map(|e| seven.write(&e.groups(&counts).unwrap()).unwrap())
            .collect(),
        status: 0,
    });
    // Layouts no permutation writes: a run ending before its start, a run past
    // `m_pad`, and a negative end (which unplaces the run after it too). Each such
    // expert is an empty group at row 0; the others are placed from the ends as given.
    // The experts after those listed end where the last listed run's successor starts:
    // empty groups there, or unplaced past `m_pad`.
    let bad = |label: &str, listed: &[i32], m_pad: u32, runs: &[Option<(u32, u64)>]| {
        let next = u32::try_from(*listed.last().unwrap())
            .unwrap()
            .next_multiple_of(EXPERT_ROW_ALIGN);
        let mut ends = vec![i32::try_from(next).unwrap(); EXPERTS];
        ends[..listed.len()].copy_from_slice(listed);
        let trailing = (next <= m_pad).then_some((0, u64::from(next)));
        let want = mlp_gemms(m_pad)
            .iter()
            .map(|e| {
                let groups: Vec<Group> = (0..EXPERTS)
                    .map(|x| {
                        let run = if x < runs.len() { runs[x] } else { trailing };
                        let (rows, start) = run.unwrap_or((0, 0));
                        // Expert `x`'s weight, at row 0 of the row space.
                        let mut g = e.groups(&vec![0; x + 1]).unwrap()[x];
                        g.rows = rows;
                        g.a = e.a + start * u64::from(e.k);
                        g.a_scales = e.a_scales + 4 * start;
                        g.out = e.out + 2 * start * u64::from(e.out_stride);
                        g
                    })
                    .collect();
                arrays.write(&groups).unwrap()
            })
            .collect();
        GroupsCase {
            label: label.into(),
            experts: arrays.groups,
            ends,
            m_pad,
            want,
            status: STATUS_BAD_GROUPS,
        }
    };
    cases.push(bad(
        "a run ending before its start",
        &[5, 3, 200],
        512,
        &[Some((5, 0)), None, Some((72, 128))],
    ));
    cases.push(bad(
        "a run past m_pad",
        &[5, 300],
        256,
        &[Some((5, 0)), None],
    ));
    cases.push(bad(
        "a negative end",
        &[-1, 10, 140],
        512,
        &[None, None, Some((12, 128))],
    ));
    cases
}

/// One buffer holding a case's layout, status word and both GEMMs' arrays (behind
/// gaps of [`SENTINEL`]), and the launch's parameters with the buffer at `base`.
struct GroupsBuffer {
    bytes: Vec<u8>,
    ends: usize,
    status: usize,
    arrays: [usize; 2],
}

impl GroupsBuffer {
    fn new(case: &GroupsCase) -> GroupsBuffer {
        let mut bytes = Vec::new();
        let mut put = |data: &[u8]| {
            let at = (bytes.len() + 64).next_multiple_of(16);
            bytes.resize(at, SENTINEL);
            bytes.extend_from_slice(data);
            at
        };
        let ends = put(&le(&case.ends, i32::to_le_bytes));
        let status = put(&[0; 4]);
        let arrays = [
            put(&vec![SENTINEL; case.want[0].len()]),
            put(&vec![SENTINEL; case.want[1].len()]),
        ];
        let end = bytes.len() + 64;
        bytes.resize(end, SENTINEL);
        GroupsBuffer {
            bytes,
            ends,
            status,
            arrays,
        }
    }

    fn params(&self, case: &GroupsCase, base: u64) -> MoeGroupsParams {
        let [a, b] = mlp_gemms(case.m_pad);
        groups_params(
            &[
                (a, base + self.arrays[0] as u64),
                (b, base + self.arrays[1] as u64),
            ],
            base + self.ends as u64,
            base + self.status as u64,
            case.experts,
        )
        .unwrap()
    }

    /// Requires `got` (the buffer after the launch) to hold the case's arrays and
    /// status, and everywhere else what it held before.
    fn verify(&self, case: &GroupsCase, got: &[u8], run: &str) {
        let what = format!("{} ({run})", case.label);
        let mut want = self.bytes.clone();
        for (at, bytes) in self.arrays.iter().zip(&case.want) {
            want[*at..*at + bytes.len()].copy_from_slice(bytes);
        }
        want[self.status..self.status + 4].copy_from_slice(&case.status.to_le_bytes());
        same(&what, got, &want);
    }
}

/// `eidola_qwen4_moe_groups` writes, from the permutation's layout alone, the bytes
/// `GroupArrays::write` writes for the expert counts (`ExpertGemm::groups`), so the
/// grouped GEMM's arrays need no host round trip; and it places no run its layout
/// cannot, saying so. Its body on the host here; on the device below.
#[test]
fn device_group_arrays_equal_the_host_write() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let cases = groups_cases();
    for case in &cases {
        let buf = GroupsBuffer::new(case);
        let mut words = vec![0u128; buf.bytes.len().div_ceil(16)];
        // SAFETY: `words` is at least `bytes.len()` bytes.
        let host = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), buf.bytes.len())
        };
        host.copy_from_slice(&buf.bytes);
        let p = buf.params(case, host.as_mut_ptr() as u64);
        let grid = moe_groups_grid(&p).unwrap();
        assert_eq!(grid, [case.experts.div_ceil(128), 2, 1], "{}", case.label);
        // SAFETY: every address of `p` lies in `host`.
        unsafe { qwen4_common::call_host(&lib, "qwen4_host_moe_groups", &p, grid[0], grid[1]) };
        buf.verify(case, host, "host");
    }
    println!("{} layouts' arrays match", cases.len());
}

/// A groups case's buffer with the experts' input quantiser's arrays after it: `rows`
/// rows of 256 BF16 inputs, each to eight distinct rows of the case's row space, and the
/// codes and scales of the whole row space (unwritten rows keep [`SENTINEL`]).
struct FusedBuffer {
    groups: GroupsBuffer,
    bytes: Vec<u8>,
    x: usize,
    row_of: usize,
    codes: usize,
    scales: usize,
    rows: u32,
}

impl FusedBuffer {
    const K: u32 = 256;
    const TOP_K: u32 = 8;

    fn new(case: &GroupsCase, g: &mut Lcg) -> FusedBuffer {
        let groups = GroupsBuffer::new(case);
        let mut bytes = groups.bytes.clone();
        let mut put = |data: &[u8]| {
            let at = (bytes.len() + 64).next_multiple_of(16);
            bytes.resize(at, SENTINEL);
            bytes.extend_from_slice(data);
            at
        };
        let rows = (case.m_pad / Self::TOP_K).min(37);
        let mut order: Vec<i32> = (0..i32::try_from(case.m_pad).unwrap()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, usize::try_from(g.below(i as u64 + 1)).unwrap());
        }
        let pairs = (rows * Self::TOP_K) as usize;
        let k = Self::K as usize;
        let m_pad = case.m_pad as usize;
        let x = put(&le(
            &bits(&g.bf16s(rows as usize * k, 2.0)),
            u16::to_le_bytes,
        ));
        let row_of = put(&le(&order[..pairs], i32::to_le_bytes));
        let codes = put(&vec![SENTINEL; m_pad * k]);
        let scales = put(&vec![SENTINEL; k / 128 * m_pad * 4]);
        let end = bytes.len() + 64;
        bytes.resize(end, SENTINEL);
        FusedBuffer {
            groups,
            bytes,
            x,
            row_of,
            codes,
            scales,
            rows,
        }
    }

    fn gather(&self, case: &GroupsCase, base: u64) -> QuantGatherParams {
        QuantGatherParams {
            x: base + self.x as u64,
            row_of: base + self.row_of as u64,
            codes: base + self.codes as u64,
            scales: base + self.scales as u64,
            status: base + self.groups.status as u64,
            rows: self.rows,
            k: Self::K,
            top_k: Self::TOP_K,
            x_stride: Self::K,
            m_pad: case.m_pad,
            reserved: 0,
        }
    }

    fn fused(&self, case: &GroupsCase, base: u64) -> GatherGroupsParams {
        GatherGroupsParams {
            gather: self.gather(case, base),
            groups: self.groups.params(case, base),
        }
    }

    /// Requires `fused` (the buffer after the one launch) to equal `alone` (after the
    /// two), whose quantiser wrote its rows' codes.
    fn verify(&self, case: &GroupsCase, fused: &[u8], alone: &[u8], run: &str) {
        let codes = &alone[self.codes..self.codes + (case.m_pad * Self::K) as usize];
        assert!(
            codes.iter().any(|&b| b != SENTINEL),
            "{} ({run}): the quantiser wrote nothing",
            case.label
        );
        same(&format!("{} ({run}): one launch", case.label), fused, alone);
    }
}

/// `eidola_qwen4_quant_gather_groups` runs `eidola_qwen4_quant_gather`'s blocks and then
/// `eidola_qwen4_moe_groups`'s: on the host, over every layout, the buffer after it is
/// the buffer after the two alone.
#[test]
fn the_fused_launch_writes_what_the_two_write_alone() {
    let Some(lib) = qwen4_common::library() else {
        return;
    };
    let mut g = Lcg(0x6a7);
    let cases = groups_cases();
    for case in &cases {
        let buf = FusedBuffer::new(case, &mut g);
        let run = |fused: bool| -> Vec<u8> {
            let mut words = vec![0u128; buf.bytes.len().div_ceil(16)];
            // SAFETY: `words` is at least `bytes.len()` bytes.
            let host = unsafe {
                std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), buf.bytes.len())
            };
            host.copy_from_slice(&buf.bytes);
            let base = host.as_mut_ptr() as u64;
            // SAFETY: every address of the parameters lies in `host`.
            unsafe {
                if fused {
                    let p = buf.fused(case, base);
                    let grid = quant_gather_groups_grid(&p).unwrap();
                    let call = "qwen4_host_quant_gather_groups";
                    qwen4_common::call_host(&lib, call, &p, grid[0], grid[1]);
                } else {
                    let p = buf.gather(case, base);
                    let grid = quant_gather_grid(&p).unwrap();
                    qwen4_common::call_host(&lib, "qwen4_host_quant_gather", &p, grid[0], grid[1]);
                    let p = buf.groups.params(case, base);
                    let grid = moe_groups_grid(&p).unwrap();
                    qwen4_common::call_host(&lib, "qwen4_host_moe_groups", &p, grid[0], grid[1]);
                }
            }
            host.to_vec()
        };
        buf.verify(case, &run(true), &run(false), "host");
    }
    println!("{} layouts: one launch writes the two's bytes", cases.len());
}

#[test]
fn grouped_params_reject_invalid_buffer_addresses() {
    let args = GroupedArgs {
        groups: 1,
        arrays: 1 << 40,
        workspace: 2 << 40,
    };
    args.params_with(148, |_| Ok([0u8; 128])).unwrap();
    for bad in [
        GroupedArgs { arrays: 0, ..args },
        GroupedArgs {
            workspace: 0,
            ..args
        },
        GroupedArgs {
            arrays: 0,
            workspace: 0,
            ..args
        },
        GroupedArgs {
            arrays: args.arrays + 4,
            ..args
        },
        GroupedArgs {
            arrays: args.arrays + 8,
            ..args
        },
        GroupedArgs {
            workspace: args.workspace + 64,
            ..args
        },
    ] {
        assert!(
            bad.params_with(148, |_| panic!("invalid buffer reached TMA encoding"))
                .is_err(),
            "{bad:?}"
        );
    }
}

// ---- on a device ----

/// Device buffers kept alive for a case.
struct Mem<'g> {
    gpu: &'g Gpu,
    bufs: Vec<CudaSlice<u8>>,
}

impl<'g> Mem<'g> {
    fn new(gpu: &'g Gpu) -> Self {
        Mem {
            gpu,
            bufs: Vec::new(),
        }
    }

    fn put(&mut self, bytes: &[u8]) -> (usize, u64) {
        let s = self.gpu.stream();
        let b = s.clone_htod(bytes).unwrap();
        let addr = dptr(&b, s);
        self.bufs.push(b);
        (self.bufs.len() - 1, addr)
    }

    fn read(&self, i: usize) -> Vec<u8> {
        self.gpu.stream().clone_dtoh(&self.bufs[i]).unwrap()
    }
}

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

fn module(gpu: &Gpu, dir: &KernelDir, name: &str, arch: ImageArch) -> KernelModule {
    KernelModule::load_from(gpu, dir, name, ImageSource::Cubin(arch))
        .unwrap_or_else(|e| panic!("{name} {arch:?}: {e}"))
}

/// FP8 e4m3 codes, NaN excluded.
fn fp8_codes(g: &mut Lcg, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let c = u8::try_from(g.below(256)).unwrap();
            if c & 0x7f == 0x7f { c & 0xfe } else { c }
        })
        .collect()
}

fn scales(g: &mut Lcg, n: usize, base: f32) -> Vec<f32> {
    (0..n).map(|_| base * (1.0 + g.f32().abs())).collect()
}

fn same(what: &str, got: &[u8], want: &[u8]) {
    if let Some(f) = differs(what, got, want) {
        panic!("{f}");
    }
}

/// Where `got` differs from `want`, named by `what`.
fn differs(what: &str, got: &[u8], want: &[u8]) -> Option<String> {
    if got.len() != want.len() {
        return Some(format!("{what}: {} bytes, want {}", got.len(), want.len()));
    }
    let i = got.iter().zip(want).position(|(a, b)| a != b)?;
    Some(format!(
        "{what}: byte {i} of {} differs: {:#04x}, want {:#04x}",
        got.len(),
        got[i],
        want[i]
    ))
}

/// What an output byte holds where nothing was written.
const SENTINEL: u8 = 0xa5;

#[test]
fn fast_moe_configs_agree() {
    let Some(su) = setup("fast_moe_configs_agree") else {
        return;
    };
    let gpu = &su.gpu;
    let sm_count = gpu.info().sm_count;
    for &arch in &su.archs {
        let swap_module = module(gpu, &su.dir, "cutlass_fp8_blockwise_swap", arch);
        let swap = Gemm::from_module(GemmKind::Fp8Swap(SwapTile::T32), &swap_module).unwrap();
        let grouped =
            GroupedGemm::from_module(&module(gpu, &su.dir, GROUPED_KERNEL.0, arch)).unwrap();
        let mut g = Lcg(0x4d0e);
        let mut checked = 0usize;
        // The routed experts' gate‖up and down shapes, and a small one at 256 experts.
        for &(n, k, experts) in &[(1024u32, 2048u32, 8usize), (2048, 512, 8), (256, 128, 256)] {
            let (nu, ku) = (n as usize, k as usize);
            let (kb, nb) = (ku / 128, nu.div_ceil(128));
            let mut routings: Vec<Vec<u32>> = Vec::new();
            let mut one = vec![0u32; experts];
            one[experts / 2] = 1;
            routings.push(one);
            let mut full = vec![0u32; experts];
            full[experts - 1] = 300;
            routings.push(full);
            // Every count of rows sharing a tile, 0 through 33 and past two tiles.
            routings.push(
                (0..experts)
                    .map(|e| match experts {
                        8 => [1, 31, 32, 33, 0, 63, 64, 65][e],
                        _ => u32::try_from(e % 34).unwrap(),
                    })
                    .collect(),
            );
            for _ in 0..2 {
                routings.push(
                    (0..experts)
                        .map(|_| match g.below(3) {
                            0 => 0,
                            _ => u32::try_from(g.below(40)).unwrap(),
                        })
                        .collect(),
                );
            }
            let mut mem = Mem::new(gpu);
            let w = fp8_codes(&mut g, experts * nu * ku);
            let ws = scales(&mut g, experts * kb * nb, 1e-3);
            let (_, w_addr) = mem.put(&w);
            let (_, ws_addr) = mem.put(&le(&ws, f32::to_le_bytes));
            for counts in &routings {
                let rows_used: u32 = counts
                    .iter()
                    .map(|&c| c.next_multiple_of(EXPERT_ROW_ALIGN))
                    .sum();
                // A run of padding rows past the last expert's, never written.
                let m_pad = rows_used + EXPERT_ROW_ALIGN;
                let mp = m_pad as usize;
                let a = fp8_codes(&mut g, mp * ku);
                let a_scales = scales(&mut g, kb * mp, 1.0 / 448.0);
                // Each row's scales alone (the dense GEMM's layout for one row).
                let row_scales: Vec<f32> = (0..mp)
                    .flat_map(|r| (0..kb).map(move |j| (r, j)))
                    .map(|(r, j)| a_scales[j * mp + r])
                    .collect();
                let (_, a_addr) = mem.put(&a);
                let (_, as_addr) = mem.put(&le(&a_scales, f32::to_le_bytes));
                let (_, rs_addr) = mem.put(&le(&row_scales, f32::to_le_bytes));
                let (out_i, out_addr) = mem.put(&vec![SENTINEL; mp * nu * 2]);
                let (ref_i, ref_addr) = mem.put(&vec![SENTINEL; mp * nu * 2]);
                let plan = ExpertGemm {
                    n,
                    k,
                    w: w_addr,
                    w_scales: ws_addr,
                    a: a_addr,
                    a_scales: as_addr,
                    m_pad,
                    out: out_addr,
                    out_stride: n,
                };
                let groups = plan.groups(counts).unwrap();
                let arrays = GroupArrays {
                    groups: u32::try_from(experts).unwrap(),
                };
                let (_, arrays_addr) = mem.put(&arrays.write(&groups).unwrap());
                let (_, work_addr) = mem.put(&vec![
                    0u8;
                    usize::try_from(workspace_bytes(sm_count))
                        .unwrap()
                ]);
                let args = GroupedArgs {
                    groups: arrays.groups,
                    arrays: arrays_addr,
                    workspace: work_addr,
                };
                // SAFETY: the arrays name only this case's buffers, which cover every
                // group's rows; the workspace is this launch's alone.
                unsafe { grouped.launch(gpu, &args) }.unwrap();
                // The dense swapped GEMM of each routed row alone against its expert.
                let mut start = 0u64;
                for (e, &rows) in counts.iter().enumerate() {
                    for i in 0..u64::from(rows) {
                        let r = start + i;
                        let one = GemmArgs {
                            m: 1,
                            n,
                            k,
                            a: a_addr + r * u64::from(k),
                            b: w_addr + (e * nu * ku) as u64,
                            d: ref_addr + r * u64::from(n) * 2,
                            sfa: rs_addr + 4 * r * kb as u64,
                            sfb: ws_addr_of(ws_addr, e, kb, nb),
                            alpha: 1.0,
                        };
                        // SAFETY: one row of codes and scales, the expert's weight, one
                        // output row, all inside this case's buffers.
                        unsafe { swap.launch(gpu, &one) }.unwrap();
                        checked += 1;
                    }
                    start += u64::from(rows.next_multiple_of(EXPERT_ROW_ALIGN));
                }
                same(
                    &format!("{arch:?} {n}x{k} over {experts} experts, counts {counts:?}"),
                    &mem.read(out_i),
                    &mem.read(ref_i),
                );
            }
        }
        println!("{arch:?}: {checked} routed rows equal their dense GEMM alone");
    }
}

#[test]
fn narrow_expert_gemm_equals_the_grouped_gemm() {
    let Some(su) = setup("narrow_expert_gemm_equals_the_grouped_gemm") else {
        return;
    };
    let gpu = &su.gpu;
    let sm_count = gpu.info().sm_count;
    for &arch in &su.archs {
        let grouped =
            GroupedGemm::from_module(&module(gpu, &su.dir, GROUPED_KERNEL.0, arch)).unwrap();
        let narrow =
            Qwen4Narrow::from_module(module(gpu, &su.dir, Qwen4Narrow::IMAGE, arch)).unwrap();
        let mut g = Lcg(0x4a77);
        let (mut checked, mut unfused_differs, mut reversed_differs) = (0usize, 0usize, 0usize);
        // The routed experts' gate‖up and down shapes, and a small one at 256 experts.
        for &(n, k, experts) in &[
            (1024u32, 2048u32, 24usize),
            (2048, 512, 24),
            (256, 128, 256),
        ] {
            let (nu, ku) = (n as usize, k as usize);
            let (kb, nb) = (ku / 128, nu / 128);
            let nr = NARROW_ROWS as usize;
            // Each expert's row count, from the rows' top 8 (distinct experts a row).
            let counts_of = |rows: &[Vec<usize>]| -> Vec<u32> {
                let mut counts = vec![0u32; experts];
                for picked in rows {
                    for &e in picked {
                        counts[e] += 1;
                    }
                }
                counts
            };
            let all: Vec<usize> = (0..experts).collect();
            // (the step's rows, each expert's row count).
            let mut routings: Vec<(u32, Vec<u32>)> = Vec::new();
            // One row's experts, a row each, the first and last among them.
            routings.push((
                1,
                (0..experts)
                    .map(|e| u32::from(e % 3 == 0 || e + 1 == experts))
                    .collect(),
            ));
            // Every count of rows an expert holds, 1 through 16.
            routings.push((
                NARROW_ROWS,
                (0..experts)
                    .map(|e| u32::try_from(e % (nr + 1)).unwrap())
                    .collect(),
            ));
            // A drafted step: four sequences of four rows (a token and three drafts),
            // each sequence's rows choosing among ten experts, so that its rows share
            // experts.
            let drafted: Vec<Vec<usize>> = (0..16)
                .map(|r| {
                    let pool: Vec<usize> = (0..10).map(|j| ((r / 4) * 5 + j) % experts).collect();
                    pick8(&mut g, &pool)
                })
                .collect();
            routings.push((16, counts_of(&drafted)));
            // The band's edge: 16 rows, every one on the same expert.
            let edge: Vec<Vec<usize>> = (0..16)
                .map(|_| {
                    let mut picked = pick8(&mut g, &all);
                    if !picked.contains(&(experts / 2)) {
                        picked[0] = experts / 2;
                    }
                    picked
                })
                .collect();
            let edge_counts = counts_of(&edge);
            assert_eq!(edge_counts[experts / 2], NARROW_ROWS);
            routings.push((16, edge_counts));
            // Random steps of 1 to 16 rows.
            for _ in 0..2 {
                let rows = 1 + usize::try_from(g.below(16)).unwrap();
                let step: Vec<Vec<usize>> = (0..rows).map(|_| pick8(&mut g, &all)).collect();
                routings.push((u32::try_from(rows).unwrap(), counts_of(&step)));
            }
            let mut mem = Mem::new(gpu);
            let w = fp8_codes(&mut g, experts * nu * ku);
            let ws = scales(&mut g, experts * kb * nb, 1e-3);
            let (_, w_addr) = mem.put(&w);
            let (_, ws_addr) = mem.put(&le(&ws, f32::to_le_bytes));
            for (ri, (step_rows, counts)) in routings.iter().enumerate() {
                let rows_used: u32 = counts
                    .iter()
                    .map(|&c| c.next_multiple_of(EXPERT_ROW_ALIGN))
                    .sum();
                let m_pad = rows_used + EXPERT_ROW_ALIGN;
                let mp = m_pad as usize;
                let a = fp8_codes(&mut g, mp * ku);
                let a_scales = scales(&mut g, kb * mp, 1.0 / 448.0);
                let (_, a_addr) = mem.put(&a);
                let (_, as_addr) = mem.put(&le(&a_scales, f32::to_le_bytes));
                let mut ends = Vec::with_capacity(experts);
                let mut start = 0u32;
                for &c in counts {
                    ends.push(i32::try_from(start + c).unwrap());
                    start += c.next_multiple_of(EXPERT_ROW_ALIGN);
                }
                let (_, ends_addr) = mem.put(&le(&ends, i32::to_le_bytes));
                let (status_i, status_addr) = mem.put(&[0u8; 4]);
                let (ref_i, ref_addr) = mem.put(&vec![SENTINEL; mp * nu * 2]);
                let plan = |out| ExpertGemm {
                    n,
                    k,
                    w: w_addr,
                    w_scales: ws_addr,
                    a: a_addr,
                    a_scales: as_addr,
                    m_pad,
                    out,
                    out_stride: n,
                };
                let groups = plan(ref_addr).groups(counts).unwrap();
                let arrays = GroupArrays {
                    groups: u32::try_from(experts).unwrap(),
                };
                let (_, arrays_addr) = mem.put(&arrays.write(&groups).unwrap());
                let (_, work_addr) = mem.put(&vec![
                    0u8;
                    usize::try_from(workspace_bytes(sm_count))
                        .unwrap()
                ]);
                let args = GroupedArgs {
                    groups: arrays.groups,
                    arrays: arrays_addr,
                    workspace: work_addr,
                };
                // SAFETY: the arrays name only this case's buffers, which cover every
                // group's rows; the workspace is this launch's alone.
                unsafe { grouped.launch(gpu, &args) }.unwrap();
                let with_rows = u32::try_from(counts.iter().filter(|&&c| c > 0).count()).unwrap();
                let pairs: u32 = counts.iter().sum();
                let expert_args = |out| ExpertGemmArgs {
                    gemm: plan(out),
                    ends: ends_addr,
                    num_experts: u32::try_from(experts).unwrap(),
                    status: status_addr,
                    arrays: 0,
                    workspace: 0,
                    then: None,
                    written: true,
                    rows: *step_rows,
                    pairs,
                };
                assert_eq!(
                    expert_args(0).route(),
                    ExpertRoute::Narrow {
                        slots: pairs.clamp(1, u32::try_from(experts).unwrap())
                    }
                );
                // The experts with rows exactly, and every expert (blocks past them idle).
                let slots = if ri % 2 == 0 {
                    with_rows.max(1)
                } else {
                    u32::try_from(experts).unwrap()
                };
                // A block a multiprocessor, and a few blocks that each take many tiles.
                let ctas = [sm_count, 1, 5][ri % 3];
                let mut run = |entry: usize| -> Vec<u8> {
                    let (out_i, out_addr) = mem.put(&vec![SENTINEL; mp * nu * 2]);
                    let ea = expert_args(out_addr);
                    let mut p = ea.narrow_params(slots, ctas);
                    let [w_map, a_map] = ea.narrow_maps();
                    p.w_map = w_map.encode().unwrap();
                    p.a_map = a_map.encode().unwrap();
                    // SAFETY: this case's operands, placement and output.
                    unsafe {
                        match entry {
                            0 => narrow.narrow(gpu, &p),
                            1 => narrow.narrow_unfused(gpu, &p),
                            2 => narrow.narrow_reversed(gpu, &p),
                            _ => narrow.narrow_poisoned_hint(gpu, &p),
                        }
                    }
                    .unwrap();
                    mem.read(out_i)
                };
                let got = run(0);
                let unfused = run(1);
                let reversed = run(2);
                // Any placement read before the wait changes only what is prefetched.
                let poisoned = run(3);
                let want = mem.read(ref_i);
                same(
                    &format!(
                        "{arch:?} narrow {n}x{k} over {experts} experts at {ctas} blocks, \
                         counts {counts:?}"
                    ),
                    &got,
                    &want,
                );
                same(
                    &format!("{arch:?} narrow with a poisoned hint, counts {counts:?}"),
                    &poisoned,
                    &want,
                );
                assert_eq!(mem.read(status_i), [0u8; 4], "{arch:?} status");
                checked += usize::try_from(pairs).unwrap();
                unfused_differs += usize::from(unfused != want);
                reversed_differs += usize::from(reversed != want);
            }
        }
        assert!(
            unfused_differs > 0,
            "{arch:?}: the unfused promotion gave the grouped bytes"
        );
        assert!(
            reversed_differs > 0,
            "{arch:?}: the reversed K gave the grouped bytes"
        );
        println!(
            "{arch:?}: {checked} routed rows of the narrow GEMM equal the grouped GEMM's; \
             {unfused_differs} unfused and {reversed_differs} reversed cases differ"
        );
    }
}

/// Eight distinct experts of `pool`, drawn at random (a row's top 8).
fn pick8(g: &mut Lcg, pool: &[usize]) -> Vec<usize> {
    let mut picked = Vec::with_capacity(8);
    while picked.len() < 8 {
        let e = pool[usize::try_from(g.below(pool.len() as u64)).unwrap()];
        if !picked.contains(&e) {
            picked.push(e);
        }
    }
    picked
}

/// Expert `e`'s weight scales (`[k / 128][n / 128]` each).
fn ws_addr_of(base: u64, e: usize, kb: usize, nb: usize) -> u64 {
    base + (4 * e * kb * nb) as u64
}

#[test]
fn fast_bf16_configs_agree() {
    let Some(su) = setup("fast_bf16_configs_agree") else {
        return;
    };
    let gpu = &su.gpu;
    let read_f32 = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    for &arch in &su.archs {
        let f32_module = module(gpu, &su.dir, "cutlass_bf16_gemm", arch);
        let f32_gemm = Gemm::from_module(GemmKind::Bf16, &f32_module).unwrap();
        // Qwen4's build of the instance, launched dependent: the shared one's bits.
        let own_module = module(gpu, &su.dir, BF16_IMAGE, arch);
        let own_gemm =
            Gemm::dependent_from_module(GemmKind::Bf16, &own_module, BF16_IMAGE).unwrap();
        let own_late = Gemm::dependent_from_entry(
            GemmKind::Bf16,
            &own_module,
            BF16_IMAGE,
            BF16_UNPREFETCHED_ENTRY,
        )
        .unwrap();
        let split = Gemm::from_module(GemmKind::Bf16Split(1), &f32_module).unwrap();
        let own_split =
            Gemm::dependent_from_module(GemmKind::Bf16Split(1), &own_module, BF16_IMAGE).unwrap();
        let out_gemm = Gemm::from_module(
            GemmKind::Bf16Out,
            &module(gpu, &su.dir, "cutlass_bf16_gemm_bf16out", arch),
        )
        .unwrap();
        // The swapped instances, as the fast profile launches them.
        let swap_module = module(gpu, &su.dir, BF16_SWAP_IMAGE, arch);
        let swap_out =
            Gemm::dependent_from_module(GemmKind::Bf16Swap, &swap_module, BF16_SWAP_IMAGE).unwrap();
        let swap_split =
            Gemm::dependent_from_module(GemmKind::Bf16SwapSplit(1), &swap_module, BF16_SWAP_IMAGE)
                .unwrap();
        let swapped = |rows: usize| rows <= BF16_SWAP_ROWS as usize;
        let mut g = Lcg(0xb16);
        let rows_max = 300usize;
        // Rows alone and in batches, at several offsets into the 300.
        let runs = [
            (300usize, 0usize),
            (1, 0),
            (1, 299),
            (3, 77),
            (37, 150),
            (128, 1),
            (16, 40),
        ];
        let mut checked = 0usize;
        // The f32 GEMM of rows `0..rows_max` of `a` against `b` (`[n, k]`, BF16): its
        // weight rows padded to a multiple of 8 for the f32 instance, the padding's
        // columns dropped.
        let f32_ref = |mem: &mut Mem, a: &[u16], b: &[u16], n: usize, k: usize| -> Vec<f32> {
            let np = n.next_multiple_of(8);
            let mut bp = b.to_vec();
            bp.resize(np * k, 0);
            let (_, a_addr) = mem.put(&le(a, u16::to_le_bytes));
            let (_, b_addr) = mem.put(&le(&bp, u16::to_le_bytes));
            let (d_i, d_addr) = mem.put(&vec![0u8; rows_max * np * 4]);
            let args = GemmArgs {
                m: u32::try_from(rows_max).unwrap(),
                n: u32::try_from(np).unwrap(),
                k: u32::try_from(k).unwrap(),
                a: a_addr,
                b: b_addr,
                d: d_addr,
                sfa: 0,
                sfb: 0,
                alpha: 1.0,
            };
            // SAFETY: `rows_max` rows of A, `np` of B, `rows_max · np` outputs.
            unsafe { f32_gemm.launch(gpu, &args) }.unwrap();
            let (own_i, own_addr) = mem.put(&vec![0u8; rows_max * np * 4]);
            // SAFETY: as above, into a buffer of its own.
            unsafe {
                own_gemm.launch(
                    gpu,
                    &GemmArgs {
                        d: own_addr,
                        ..args
                    },
                )
            }
            .unwrap();
            assert_eq!(mem.read(own_i), mem.read(d_i), "Qwen4's build, {n} x {k}");
            let (late_i, late_addr) = mem.put(&vec![0u8; rows_max * np * 4]);
            // SAFETY: as above, into a buffer of its own.
            unsafe {
                own_late.launch(
                    gpu,
                    &GemmArgs {
                        d: late_addr,
                        ..args
                    },
                )
            }
            .unwrap();
            assert_eq!(
                mem.read(late_i),
                mem.read(d_i),
                "Qwen4's build without the prefetch, {n} x {k}"
            );
            let d = read_f32(&mem.read(d_i));
            (0..rows_max)
                .flat_map(|r| d[r * np..r * np + n].to_vec())
                .collect()
        };
        for (n, k) in BF16_OUT_SHAPES {
            assert_eq!(bf16_kind(n, k), GemmKind::Bf16Out);
            let (nu, ku) = (n as usize, k as usize);
            let mut mem = Mem::new(gpu);
            let a = bits(&g.bf16s(rows_max * ku, 2.0));
            let b = bits(&g.bf16s(nu * ku, 0.05));
            let want_f32 = f32_ref(&mut mem, &a, &b, nu, ku);
            let want: Vec<u16> = want_f32.iter().copied().map(bf16::from_f32).collect();
            let (_, a_addr) = mem.put(&le(&a, u16::to_le_bytes));
            let (_, b_addr) = mem.put(&le(&b, u16::to_le_bytes));
            for &(rows, first) in &runs {
                let (d_i, d_addr) = mem.put(&vec![SENTINEL; rows * nu * 2]);
                let args = GemmArgs {
                    m: u32::try_from(rows).unwrap(),
                    n,
                    k,
                    a: a_addr + (first * ku * 2) as u64,
                    b: b_addr,
                    d: d_addr,
                    sfa: 0,
                    sfb: 0,
                    alpha: 1.0,
                };
                // SAFETY: `rows` rows of A from `first`, the weight, `rows · n` outputs.
                unsafe { out_gemm.launch(gpu, &args) }.unwrap();
                same(
                    &format!("{arch:?} BF16 out {n}x{k}: rows {first}..{}", first + rows),
                    &mem.read(d_i),
                    &le(&want[first * nu..(first + rows) * nu], u16::to_le_bytes),
                );
                checked += 1;
                if !swapped(rows) {
                    continue;
                }
                let (s_i, s_addr) = mem.put(&vec![SENTINEL; rows * nu * 2]);
                // SAFETY: as above, into a buffer of its own.
                unsafe { swap_out.launch(gpu, &GemmArgs { d: s_addr, ..args }) }.unwrap();
                same(
                    &format!(
                        "{arch:?} swapped BF16 out {n}x{k}: rows {first}..{}",
                        first + rows
                    ),
                    &mem.read(s_i),
                    &le(&want[first * nu..(first + rows) * nu], u16::to_le_bytes),
                );
                let (f_i, f_addr) = mem.put(&vec![SENTINEL; rows * nu * 4]);
                // SAFETY: as above, `rows · n` f32 outputs.
                unsafe { swap_split.launch_splits(gpu, 1, &GemmArgs { d: f_addr, ..args }) }
                    .unwrap();
                same(
                    &format!(
                        "{arch:?} swapped f32 {n}x{k}: rows {first}..{}",
                        first + rows
                    ),
                    &mem.read(f_i),
                    &le(&want_f32[first * nu..(first + rows) * nu], f32::to_le_bytes),
                );
                checked += 2;
            }
        }
        for ((n, k), splits) in SPLIT_SHAPES {
            assert_eq!(bf16_kind(n, k), GemmKind::Bf16Split(splits));
            let (nu, ku, s) = (n as usize, k as usize, splits as usize);
            let ks = ku / s;
            let mut mem = Mem::new(gpu);
            let a = bits(&g.bf16s(rows_max * ku, 2.0));
            let b = bits(&g.bf16s(nu * ku, 0.05));
            // Each range's unsplit f32 GEMM, over packed copies of its columns.
            let range = |x: &[u16], rows: usize, j: usize| -> Vec<u16> {
                (0..rows)
                    .flat_map(|r| x[r * ku + j * ks..r * ku + (j + 1) * ks].to_vec())
                    .collect()
            };
            let parts: Vec<Vec<f32>> = (0..s)
                .map(|j| f32_ref(&mut mem, &range(&a, rows_max, j), &range(&b, nu, j), nu, ks))
                .collect();
            let (_, a_addr) = mem.put(&le(&a, u16::to_le_bytes));
            let (_, b_addr) = mem.put(&le(&b, u16::to_le_bytes));
            for &(rows, first) in &runs {
                let (d_i, d_addr) = mem.put(&vec![SENTINEL; s * rows * nu * 4]);
                let args = GemmArgs {
                    m: u32::try_from(rows).unwrap(),
                    n,
                    k,
                    a: a_addr + (first * ku * 2) as u64,
                    b: b_addr,
                    d: d_addr,
                    sfa: 0,
                    sfb: 0,
                    alpha: 1.0,
                };
                // SAFETY: `rows` rows of A from `first`, the weight, `splits` arrays of
                // `rows · n` f32.
                unsafe { split.launch_splits(gpu, splits, &args) }.unwrap();
                let (own_i, own_addr) = mem.put(&vec![SENTINEL; s * rows * nu * 4]);
                // SAFETY: as above, into a buffer of its own.
                unsafe {
                    own_split.launch_splits(
                        gpu,
                        splits,
                        &GemmArgs {
                            d: own_addr,
                            ..args
                        },
                    )
                }
                .unwrap();
                assert_eq!(mem.read(own_i), mem.read(d_i), "Qwen4's split build");
                if swapped(rows) {
                    let (s_i, s_addr) = mem.put(&vec![SENTINEL; s * rows * nu * 4]);
                    // SAFETY: as above, into a buffer of its own.
                    unsafe {
                        swap_split.launch_splits(gpu, splits, &GemmArgs { d: s_addr, ..args })
                    }
                    .unwrap();
                    assert_eq!(
                        mem.read(s_i),
                        mem.read(d_i),
                        "the swapped split, {rows} rows"
                    );
                    checked += 1;
                }
                let want: Vec<f32> = parts
                    .iter()
                    .flat_map(|p| p[first * nu..(first + rows) * nu].to_vec())
                    .collect();
                same(
                    &format!(
                        "{arch:?} BF16 split {splits} {n}x{k}: rows {first}..{}",
                        first + rows
                    ),
                    &mem.read(d_i),
                    &le(&want, f32::to_le_bytes),
                );
                checked += 1;
            }
        }
        println!("{arch:?}: {checked} BF16 GEMM runs equal their f32 reference");
    }
}

#[test]
fn skinny_gemm_equals_the_production_gemm() {
    let Some(su) = setup("skinny_gemm_equals_the_production_gemm") else {
        return;
    };
    let gpu = &su.gpu;
    // Every row count the skinny band takes, each at an offset into the 8 rows of `a`
    // (the last of them alone too).
    let runs: Vec<(usize, usize)> = (1..=8usize)
        .map(|r| (r, if r % 2 == 1 { 8 - r } else { 0 }))
        .chain([(1, 0)])
        .collect();
    let rows_max = 8usize;
    for &arch in &su.archs {
        let skinny =
            Qwen4Skinny::from_module(module(gpu, &su.dir, Qwen4Skinny::IMAGE, arch)).unwrap();
        let f32_module = module(gpu, &su.dir, BF16_IMAGE, arch);
        let f32_gemm =
            Gemm::dependent_from_module(GemmKind::Bf16, &f32_module, BF16_IMAGE).unwrap();
        let split =
            Gemm::dependent_from_module(GemmKind::Bf16Split(1), &f32_module, BF16_IMAGE).unwrap();
        let out_gemm = Gemm::from_module(
            GemmKind::Bf16Out,
            &module(gpu, &su.dir, "cutlass_bf16_gemm_bf16out", arch),
        )
        .unwrap();
        let mut g = Lcg(0x5c1);
        let mut checked = 0usize;
        let mut reordered_differs = 0usize;
        // Every shape the skinny GEMM serves, in the form the executor runs it on
        // (`BF16_FORMS`); a form either GEMM refuses, or a run whose bytes differ, is a
        // failure naming its shape, reported with every other shape's.
        let mut failures: Vec<String> = Vec::new();
        for ((n, k), production) in BF16_FORMS {
            // The skinny GEMM's `out_f32` and splits, and the bytes of an element.
            let (out_f32, s, width) = match production {
                GemmKind::Bf16Out => (0, 1, 2),
                GemmKind::Bf16 => (1, 1, 4),
                GemmKind::Bf16Split(s) => (1, s, 4),
                kind => panic!("{kind:?} is not a BF16 projection's form"),
            };
            let (nu, ku) = (n as usize, k as usize);
            let mut mem = Mem::new(gpu);
            let a = bits(&g.bf16s(rows_max * ku, 2.0));
            let b = bits(&g.bf16s(nu * ku, 0.05));
            let (_, a_addr) = mem.put(&le(&a, u16::to_le_bytes));
            let (_, b_addr) = mem.put(&le(&b, u16::to_le_bytes));
            for &(rows, first) in &runs {
                let what = format!(
                    "{arch:?} skinny {production:?} {n}x{k}: rows {first}..{}",
                    first + rows
                );
                let x = a_addr + (first * ku * 2) as u64;
                let args = |d| GemmArgs {
                    m: u32::try_from(rows).unwrap(),
                    n,
                    k,
                    a: x,
                    b: b_addr,
                    d,
                    sfa: 0,
                    sfb: 0,
                    alpha: 1.0,
                };
                let params = |out| SkinnyParams {
                    x,
                    w: b_addr,
                    out,
                    rows: u32::try_from(rows).unwrap(),
                    n,
                    k,
                    splits: s,
                    out_f32,
                    reserved: 0,
                };
                let bytes = s as usize * rows * nu * width;
                let (want_i, want_addr) = mem.put(&vec![SENTINEL; bytes]);
                // SAFETY: `rows` rows of A from `first`, the weight, the output's `bytes`
                // (`s` arrays of `rows · n` for the parts).
                let ran = unsafe {
                    match production {
                        GemmKind::Bf16Out => out_gemm.launch(gpu, &args(want_addr)),
                        GemmKind::Bf16 => f32_gemm.launch(gpu, &args(want_addr)),
                        _ => split.launch_splits(gpu, s, &args(want_addr)),
                    }
                };
                if let Err(e) = ran {
                    failures.push(format!("{what}: the production GEMM refused it: {e}"));
                    continue;
                }
                let (got_i, got_addr) = mem.put(&vec![SENTINEL; bytes]);
                // SAFETY: as above, into a buffer of its own.
                if let Err(e) = unsafe { skinny.skinny(gpu, &params(got_addr)) } {
                    failures.push(format!("{what}: the skinny GEMM refused it: {e}"));
                    continue;
                }
                let want = mem.read(want_i);
                match differs(&what, &mem.read(got_i), &want) {
                    Some(f) => failures.push(f),
                    None => checked += 1,
                }
                if out_f32 == 1 {
                    let (re_i, re_addr) = mem.put(&vec![SENTINEL; bytes]);
                    // SAFETY: as above.
                    unsafe { skinny.skinny_reordered(gpu, &params(re_addr)) }.unwrap();
                    reordered_differs += usize::from(mem.read(re_i) != want);
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{arch:?}: {} skinny GEMM runs failed ({checked} equal the production GEMM):\n{}",
            failures.len(),
            failures.join("\n")
        );
        assert!(
            reordered_differs > 0,
            "{arch:?}: the reordered K gave the production bytes in every case"
        );
        println!(
            "{arch:?}: {checked} skinny GEMM runs equal the production GEMM; \
             {reordered_differs} runs over a reordered K differ"
        );
    }
}

/// The fused router (`eidola_qwen4_skinny_route`) leaves the bytes of the two launches it
/// replaces, the skinny GEMM of the logits and the router (`eidola_qwen4_route`): logits,
/// experts and weights, at every row count it takes, over the released router's shape
/// and two others of fewer blocks and experts. One count word serves every launch, with
/// launches it refuses between them (nothing launched): each launch finds it zero and
/// leaves it zero, whatever its grid.
#[test]
fn the_fused_router_equals_its_two_launches() {
    let Some(su) = setup("the_fused_router_equals_its_two_launches") else {
        return;
    };
    let gpu = &su.gpu;
    // (n, k, experts, top_k, norm_topk)
    let shapes: [(u32, u32, u32, u32, u32); 3] = [
        (256 + 2 * 512 + 1, 2048, 256, 8, 1),
        (200, 256, 128, 4, 0),
        (64, 128, 64, 16, 1),
    ];
    for &arch in &su.archs {
        let skinny =
            Qwen4Skinny::from_module(module(gpu, &su.dir, Qwen4Skinny::IMAGE, arch)).unwrap();
        let moe = Qwen4Moe::from_module(module(gpu, &su.dir, Qwen4Moe::IMAGE, arch)).unwrap();
        let mut g = Lcg(0x7a3);
        let mut mem = Mem::new(gpu);
        let (done_i, done) = mem.put(&[0u8; 4]);
        let mut checked = 0usize;
        for (n, k, experts, top_k, norm_topk) in shapes {
            let (nu, ku) = (n as usize, k as usize);
            let rows_max = SKINNY_ROWS as usize;
            let x = bits(&g.bf16s(rows_max * ku, 2.0));
            let w = bits(&g.bf16s(nu * ku, 0.05));
            let (_, x_addr) = mem.put(&le(&x, u16::to_le_bytes));
            let (_, w_addr) = mem.put(&le(&w, u16::to_le_bytes));
            for rows in 1..=SKINNY_ROWS {
                let what = format!("{arch:?} fused router {n}x{k}, {experts} experts: {rows} rows");
                let ru = rows as usize;
                let tk = top_k as usize;
                let mut bufs = || {
                    let logits = mem.put(&vec![SENTINEL; ru * nu * 2]);
                    let experts = mem.put(&vec![SENTINEL; ru * tk * 4]);
                    let weights = mem.put(&vec![SENTINEL; ru * tk * 4]);
                    [logits, experts, weights]
                };
                let want = bufs();
                let got = bufs();
                let gemm = |out| SkinnyParams {
                    x: x_addr,
                    w: w_addr,
                    out,
                    rows,
                    n,
                    k,
                    splits: 1,
                    out_f32: 0,
                    reserved: 0,
                };
                let route = |b: &[(usize, u64); 3]| RouteParams {
                    logits: b[0].1,
                    experts: b[1].1,
                    weights: b[2].1,
                    rows,
                    num_experts: experts,
                    top_k,
                    logits_stride: n,
                    norm_topk,
                    reserved: 0,
                };
                let fused = SkinnyRouteParams {
                    gemm: gemm(got[0].1),
                    route: route(&got),
                    done,
                    reserved: 0,
                };
                // Refused, so launching nothing: the count is untouched.
                let refused = SkinnyRouteParams {
                    route: RouteParams {
                        logits_stride: n + 8,
                        ..fused.route
                    },
                    ..fused
                };
                // SAFETY: `rows` rows of `x`, the weight, and this case's outputs.
                unsafe {
                    skinny.skinny(gpu, &gemm(want[0].1)).unwrap();
                    moe.route(gpu, &route(&want)).unwrap();
                    assert!(skinny.skinny_route(gpu, &refused).is_err(), "{what}");
                    skinny.skinny_route(gpu, &fused).unwrap();
                }
                for (part, (w, gt)) in ["logits", "experts", "weights"]
                    .iter()
                    .zip(want.iter().zip(&got))
                {
                    same(&format!("{what}: {part}"), &mem.read(gt.0), &mem.read(w.0));
                }
                assert_eq!(mem.read(done_i), [0u8; 4], "{what}: the count is left");
                checked += 1;
            }
        }
        println!("{arch:?}: {checked} fused router launches equal the GEMM and the router");
    }
}

/// The fused mixer up projection (`eidola_qwen4_skinny_mixer`) leaves the bytes of the
/// three launches it replaces: the activations (`eidola_qwen4_mix_act`), the skinny GEMM
/// of `W_up` and the block input (`eidola_qwen4_mix_out`). The released shape from the
/// down projection's 16 partial sums at every row count it takes, the final mixer (no
/// injection) from BF16 rows, and three streams of an odd width at rank 128.
#[test]
fn the_fused_mixer_equals_its_three_launches() {
    let Some(su) = setup("the_fused_mixer_equals_its_three_launches") else {
        return;
    };
    let gpu = &su.gpu;
    // (streams, hidden, rank, inject, splits; 0 for BF16 rows)
    let shapes: [(u32, u32, u32, u32, u32); 3] = [
        (4, 2048, 256, 4, 16),
        (4, 2048, 256, 0, 0),
        (3, 203, 128, 3, 0),
    ];
    for &arch in &su.archs {
        let skinny =
            Qwen4Skinny::from_module(module(gpu, &su.dir, Qwen4Skinny::IMAGE, arch)).unwrap();
        let ops = Qwen4Ops::from_module(module(gpu, &su.dir, Qwen4Ops::IMAGE, arch)).unwrap();
        let mut g = Lcg(0x31c);
        let mut checked = 0usize;
        for (streams, hidden, rank, inject, splits) in shapes {
            let (sw, cols) = ((streams * hidden) as usize, (rank + inject) as usize);
            let rmax = MIXER_UP_ROWS as usize;
            let mut mem = Mem::new(gpu);
            let w = bits(&g.bf16s(sw * rank as usize, 0.2));
            let hn = bits(&g.bf16s(rmax * sw, 3.0));
            let (_, w_at) = mem.put(&le(&w, u16::to_le_bytes));
            let (_, hn_at) = mem.put(&le(&hn, u16::to_le_bytes));
            let (x_at, parts_at) = if splits == 0 {
                let x = bits(&g.bf16s(rmax * cols, 8.0));
                (mem.put(&le(&x, u16::to_le_bytes)).1, 0)
            } else {
                let parts: Vec<f32> = (0..splits as usize * rmax * cols)
                    .map(|_| g.f32() * 4.0)
                    .collect();
                (0, mem.put(&le(&parts, f32::to_le_bytes)).1)
            };
            for rows in 1..=MIXER_UP_ROWS {
                let r = rows as usize;
                let what =
                    format!("{arch:?} mixer {streams}x{hidden} rank {rank}+{inject}: {rows} rows");
                let act = |a, beta| MixActParams {
                    x: x_at,
                    parts: parts_at,
                    a,
                    beta,
                    rows,
                    rank,
                    inject,
                    streams,
                    x_stride: if splits == 0 { rank + inject } else { 0 },
                    a_stride: rank,
                    beta_stride: inject,
                    splits,
                    part_rows: if splits == 0 { 0 } else { MIXER_UP_ROWS },
                    reserved: 0,
                };
                let out = |u, x| MixOutParams {
                    u,
                    hn: hn_at,
                    x,
                    rows,
                    streams,
                    hidden,
                    u_stride: streams * hidden,
                    hn_stride: streams * hidden,
                    x_stride: hidden,
                };
                let beta_bytes = (r * inject as usize * 2).max(2);
                let x_bytes = r * hidden as usize * 2;
                let (_, a_at) = mem.put(&vec![SENTINEL; r * rank as usize * 2]);
                let (_, u_at) = mem.put(&vec![SENTINEL; r * sw * 2]);
                let (beta_want, beta_want_at) = mem.put(&vec![SENTINEL; beta_bytes]);
                let (x_want, x_want_at) = mem.put(&vec![SENTINEL; x_bytes]);
                let (beta_got, beta_got_at) = mem.put(&vec![SENTINEL; beta_bytes]);
                let (x_got, x_got_at) = mem.put(&vec![SENTINEL; x_bytes]);
                let beta_of = |at| if inject > 0 { at } else { 0 };
                // SAFETY: `rows` rows of every array, each its own buffer above.
                unsafe {
                    ops.mix_act(gpu, &act(a_at, beta_of(beta_want_at))).unwrap();
                    skinny
                        .skinny(
                            gpu,
                            &SkinnyParams {
                                x: a_at,
                                w: w_at,
                                out: u_at,
                                rows,
                                n: streams * hidden,
                                k: rank,
                                splits: 1,
                                out_f32: 0,
                                reserved: 0,
                            },
                        )
                        .unwrap();
                    ops.mix_out(gpu, &out(u_at, x_want_at)).unwrap();
                    skinny
                        .mixer_up(
                            gpu,
                            &MixerUpParams {
                                act: act(0, beta_of(beta_got_at)),
                                out: out(0, x_got_at),
                                w: w_at,
                            },
                        )
                        .unwrap();
                }
                same(
                    &format!("{what}: block input"),
                    &mem.read(x_got),
                    &mem.read(x_want),
                );
                same(
                    &format!("{what}: β"),
                    &mem.read(beta_got),
                    &mem.read(beta_want),
                );
                checked += 1;
            }
        }
        println!("{arch:?}: {checked} fused mixer runs equal the three launches");
    }
}

/// `device_group_arrays_equal_the_host_write` on the device, for each image.
#[test]
fn device_group_arrays_on_the_device() {
    let Some(su) = setup("device_group_arrays_on_the_device") else {
        return;
    };
    let gpu = &su.gpu;
    let s = gpu.stream();
    let cases = groups_cases();
    for &arch in &su.archs {
        let moe = Qwen4Moe::from_module(module(gpu, &su.dir, Qwen4Moe::IMAGE, arch)).unwrap();
        for case in &cases {
            let buf = GroupsBuffer::new(case);
            let dev = s.clone_htod(&buf.bytes).unwrap();
            let p = buf.params(case, dptr(&dev, s));
            // SAFETY: every address of `p` lies in `dev`, which outlives the read-back.
            unsafe { moe.moe_groups(gpu, &p) }.unwrap();
            let got = s.clone_dtoh(&dev).unwrap();
            buf.verify(case, &got, &format!("device, {arch:?}"));
        }
        let mut g = Lcg(0x6a7);
        for case in &cases {
            let buf = FusedBuffer::new(case, &mut g);
            let alone = s.clone_htod(&buf.bytes).unwrap();
            let base = dptr(&alone, s);
            // SAFETY: every address of the parameters lies in `alone`, which outlives
            // the read-back.
            unsafe {
                moe.quant_gather(gpu, &buf.gather(case, base)).unwrap();
                moe.moe_groups(gpu, &buf.groups.params(case, base)).unwrap();
            }
            let fused = s.clone_htod(&buf.bytes).unwrap();
            let base = dptr(&fused, s);
            // SAFETY: as above, in `fused`.
            unsafe { moe.quant_gather_groups(gpu, &buf.fused(case, base)) }.unwrap();
            buf.verify(
                case,
                &s.clone_dtoh(&fused).unwrap(),
                &s.clone_dtoh(&alone).unwrap(),
                &format!("device, {arch:?}"),
            );
        }
    }
}
