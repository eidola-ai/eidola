//! The committed manifest against the committed build inputs. These run in a
//! plain `cargo test` with no CUDA toolkit: they cannot rebuild the kernels,
//! but they catch a manifest that no longer describes the sources next to it,
//! and they hold the SASS-level facts the kernel set was chosen for.

use std::path::Path;

use eidola_engine_kernels::{Manifest, sha256_hex};
use serde_json::Value;

fn crate_file(path: &str) -> String {
    let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{}: {e}", full.display()))
}

fn spec() -> Value {
    serde_json::from_str(&crate_file("csrc/kernels.json")).expect("kernels.json")
}

#[test]
fn embedded_manifest_is_valid() {
    let manifest = Manifest::embedded();
    assert!(!manifest.kernels.is_empty());
    assert!(!manifest.fatbins.is_empty());
}

/// Every committed input the build hashed still has that hash; a source or
/// build-script edit without a rebuild fails here.
#[test]
fn inputs_match_committed_files() {
    let manifest = Manifest::embedded();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut checked = 0;
    for input in &manifest.inputs {
        if input.path.starts_with("generated/") {
            continue;
        }
        let bytes =
            std::fs::read(dir.join(&input.path)).unwrap_or_else(|e| panic!("{}: {e}", input.path));
        assert_eq!(
            sha256_hex(&bytes),
            input.sha256,
            "{} changed since the manifest was built; rebuild the kernels and commit the new \
             manifest",
            input.path
        );
        checked += 1;
    }
    // And nothing new appeared in csrc/ or nix/ (the sources and the whole build
    // recipe, `default.nix` and `sources.nix` included) that the build has not seen.
    for sub in ["csrc", "nix"] {
        for entry in std::fs::read_dir(dir.join(sub)).expect(sub) {
            let name = entry.expect("entry").file_name();
            let path = format!("{sub}/{}", name.to_string_lossy());
            assert!(
                manifest.inputs.iter().any(|i| i.path == path),
                "{path} is not in the manifest; rebuild the kernels"
            );
        }
    }
    assert!(checked >= 3);
}

/// The manifest covers exactly the kernel x arch matrix in kernels.json, with
/// the flags it declares.
#[test]
fn manifest_matches_kernel_spec() {
    let manifest = Manifest::embedded();
    let spec = spec();
    let archs: Vec<&str> = spec["archs"]
        .as_array()
        .expect("archs")
        .iter()
        .map(|a| a.as_str().expect("arch"))
        .collect();
    let kernels = spec["kernels"].as_array().expect("kernels");
    assert_eq!(manifest.kernels.len(), kernels.len() * archs.len());
    for kernel in kernels {
        let name = kernel["name"].as_str().expect("name");
        for arch in &archs {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert_eq!(cubin.profile, kernel["profile"].as_str().expect("profile"));
            assert_eq!(
                cubin.source,
                format!("csrc/{}", kernel["source"].as_str().expect("source"))
            );
        }
        let fatbin = manifest.fatbin(name).expect("fatbin");
        assert_eq!(
            serde_json::to_value(&fatbin.archs).expect("archs"),
            spec["fatbin_archs"]
        );
    }
    for (profile, flags) in &manifest.compile.profiles {
        assert_eq!(
            serde_json::to_value(&flags.flags).expect("flags"),
            spec["profiles"][profile]["flags"],
            "{profile}"
        );
    }
    assert_eq!(
        serde_json::to_value(&manifest.compile.common_flags).expect("flags"),
        spec["common_flags"]
    );
}

/// The upstream pins in the manifest are the ones nix/sources.nix fetches.
#[test]
fn source_pins_match_nix() {
    let manifest = Manifest::embedded();
    let sources_nix = crate_file("nix/sources.nix");
    assert_eq!(manifest.sources.len(), 3);
    for (name, pin) in &manifest.sources {
        assert!(
            sources_nix.contains(&format!("rev = \"{}\";", pin.rev)),
            "{name} rev {} not in sources.nix",
            pin.rev
        );
        assert!(
            sources_nix.contains(&format!("hash = \"{}\";", pin.nar_hash)),
            "{name} hash {} not in sources.nix",
            pin.nar_hash
        );
    }
}

fn mma(manifest: &Manifest, name: &str, arch: &str, family: &str) -> u64 {
    manifest
        .cubin(name, arch)
        .expect("cubin")
        .mma_sass
        .iter()
        .filter(|(op, _)| op.starts_with(family))
        .map(|(_, n)| n)
        .sum()
}

/// The GEMMs run on Blackwell's tcgen05 tensor cores (UTC* SASS: UTCQMMA is
/// the f8f6f4 MMA, UTCHMMA the 16-bit one), on every target; FlashInfer's FA2
/// attention is the mma.sync path (HMMA), with no tcgen05 at all; our own
/// kernels use no tensor cores.
#[test]
fn sass_uses_the_intended_tensor_core_path() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for gemm in [
            "cutlass_fp8_blockwise_gemm",
            "cutlass_fp8_blockwise_swap",
            "cutlass_fp8_blockwise_split",
            "cutlass_fp8_blockwise_grouped",
            "deepgemm_fp8_fp4_grouped",
        ] {
            assert!(mma(manifest, gemm, arch, "UTCQMMA") > 0, "{gemm} {arch}");
            assert_eq!(mma(manifest, gemm, arch, "HMMA"), 0, "{gemm} {arch}");
        }
        let fa2 = "flashinfer_fa2_sink_paged";
        assert!(mma(manifest, fa2, arch, "HMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, fa2, arch, "UTC"), 0, "{arch}");
        for gemm in ["cutlass_bf16_gemm", "cutlass_bf16_gemm_bf16out"] {
            assert!(mma(manifest, gemm, arch, "UTCHMMA") > 0, "{gemm} {arch}");
            assert_eq!(mma(manifest, gemm, arch, "HMMA"), 0, "{gemm} {arch}");
        }
        for own in [
            "rmsnorm",
            "sampling",
            "engine_ops",
            "engine_ops_reference",
            "kv_cipher",
            "qwen_fast",
            "qwen_sampling",
        ] {
            let cubin = manifest.cubin(own, arch).expect("cubin");
            assert!(cubin.mma_sass.is_empty(), "{own} {arch}");
        }
    }
}

/// A profile that turns contraction off is held to it: every cubin built under
/// one records its floating-point operations, its PTX holds no fused
/// multiply-add and no multiply, add or subtract left for ptxas to fuse, and
/// no other cubin carries the record; the two images built so that write their
/// fused multiply-adds out (Qwen4's fast recurrence and Muse's kernels for many
/// rows) hold those and still no operation left to fuse. The numerics probe without division is
/// what shows ptxas fuses none itself: hundreds of rounded operations (the
/// exponential's Horner steps, the pinned dots, the rotations) and not one
/// fused multiply-add in its SASS; the full probe's are its divisions'.
#[test]
fn exact_profiles_fuse_no_multiply_add() {
    let manifest = Manifest::embedded();
    let mut exact = 0;
    for cubin in &manifest.kernels {
        let flags = &manifest.compile.profiles[&cubin.profile].flags;
        let unfused = flags.iter().any(|f| f == "--fmad=false");
        assert!(
            !flags.iter().any(|f| f.contains("fast")) || !unfused,
            "{}: a profile without contraction takes no fast-math flag",
            cubin.profile
        );
        let Some(ops) = &cubin.float_ops else {
            assert!(!unfused, "{} {}: no float_ops", cubin.name, cubin.arch);
            continue;
        };
        assert!(unfused, "{} {}", cubin.name, cubin.arch);
        if [FUSED_RECURRENCE, MUSE_FUSED].contains(&cubin.name.as_str()) {
            assert!(ops.ptx_fma > 0, "{}", cubin.arch);
        } else {
            assert_eq!(ops.ptx_fma, 0, "{} {}", cubin.name, cubin.arch);
        }
        assert_eq!(ops.ptx_unrounded, 0, "{} {}", cubin.name, cubin.arch);
        exact += 1;
    }
    assert!(exact > 0);
    assert_eq!(
        manifest.compile.profiles["exact"].flags,
        ["-std=c++17", "-O3", "--fmad=false"]
    );
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let nodiv = manifest.cubin("ds_probe_nodiv", arch).expect("probe");
        let ops = nodiv.float_ops.as_ref().expect("float_ops");
        assert!(ops.ptx_rounded > 500, "{arch}: {}", ops.ptx_rounded);
        assert_eq!(ops.sass_fma, 0, "{arch}");
        assert!(nodiv.mma_sass.is_empty(), "{arch}");
        let full = manifest.cubin("ds_probe", arch).expect("probe");
        assert!(
            full.float_ops.as_ref().expect("float_ops").sass_fma > 0,
            "{arch}"
        );
        assert_eq!(full.entries[0].symbol, "eidola_ds_probe");
        assert_eq!(nodiv.entries[0].symbol, "eidola_ds_probe_nodiv");
    }
}

/// Every kernel entry is bound to exactly one launch-contract record and every
/// record to exactly one entry; entries we wrote ourselves keep their unmangled
/// names and `<entry>_meta` records; mangled entries are bound by the aliases
/// in kernels.json, and those aliases are exactly the bindings that differ
/// from the naming convention.
#[test]
fn entries_and_meta_records() {
    let manifest = Manifest::embedded();
    let spec = spec();
    for cubin in &manifest.kernels {
        let mut records: Vec<&str> = cubin.meta.iter().map(String::as_str).collect();
        let mut bound: Vec<&str> = cubin.entries.iter().map(|e| e.meta.as_str()).collect();
        records.sort_unstable();
        bound.sort_unstable();
        assert_eq!(records, bound, "{} {}", cubin.name, cubin.arch);
        let kernel = spec["kernels"]
            .as_array()
            .expect("kernels")
            .iter()
            .find(|k| k["name"] == cubin.name.as_str())
            .expect("kernel in spec");
        let aliases = kernel["meta_aliases"].as_object();
        for entry in &cubin.entries {
            assert!(entry.meta.ends_with("_meta"), "{}", entry.meta);
            let conventional = format!("{}_meta", entry.symbol);
            if entry.meta == conventional {
                assert!(!entry.symbol.starts_with("_Z"), "{}", entry.symbol);
            } else {
                let alias = aliases
                    .and_then(|a| a.get(&entry.meta))
                    .and_then(|v| v.as_str());
                assert_eq!(alias, Some(entry.symbol.as_str()), "{}", entry.meta);
            }
            assert_eq!(
                cubin.entry_for_meta(&entry.meta).map(|e| &e.symbol),
                Some(&entry.symbol)
            );
        }
        if let Some(aliases) = aliases {
            for (meta, symbol) in aliases {
                let entry = cubin
                    .entry(symbol.as_str().expect("symbol"))
                    .unwrap_or_else(|| panic!("{meta}: aliased entry not in {}", cubin.name));
                assert_eq!(&entry.meta, meta);
            }
        }
    }
    let rmsnorm = manifest.cubin("rmsnorm", "sm_100a").expect("rmsnorm");
    assert_eq!(rmsnorm.entries[0].symbol, "eidola_rmsnorm_bf16");
    assert_eq!(rmsnorm.entries[0].meta, "eidola_rmsnorm_bf16_meta");
    let fa2 = manifest
        .cubin("flashinfer_fa2_sink_paged", "sm_103a")
        .expect("fa2");
    // One reduction shape (one KV warp, 64-key tiles) at three query tiles,
    // for global layers (split and merged) and sliding ones (anchored), and
    // the merge: nothing else.
    assert_eq!(fa2.entries.len(), 7);
    for kind in ["", "anchored_"] {
        for tile in [16, 64, 128] {
            let symbol = format!("eidola_fa2_sink_paged_{kind}bf16_q{tile}");
            assert!(fa2.entry(&symbol).is_some(), "{symbol}");
        }
    }
    let merge = fa2
        .entry_for_meta("eidola_fa2_merge_states_bf16_d128_meta")
        .expect("merge");
    assert!(
        merge
            .demangled
            .starts_with("void flashinfer::PersistentVariableLengthMergeStatesKernel<"),
        "{}",
        merge.demangled
    );
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let deepgemm = manifest
            .cubin("deepgemm_fp8_fp4_grouped", arch)
            .expect("deepgemm");
        assert_eq!(deepgemm.entries.len(), 2);
        // Each record describes the instance its name says: the psum layout
        // (`MGroupedContiguousWithPsumLayout`, GemmType 5); gate/up has
        // K = 4096, down K = 2048.
        for (proj, shape_k) in [("gate_up", 4096), ("down", 2048)] {
            let meta = format!("eidola_deepgemm_fp8_fp4_psum_{proj}_meta");
            let entry = deepgemm.entry_for_meta(&meta).expect(&meta);
            assert!(
                entry
                    .demangled
                    .starts_with("void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<"),
                "{}",
                entry.demangled
            );
            assert!(
                entry.demangled.contains("(deep_gemm::GemmType)5"),
                "{meta}: {}",
                entry.demangled
            );
            assert!(
                entry.demangled.contains(&format!(
                    "(unsigned int)0, (unsigned int)4096, (unsigned int){shape_k},"
                )),
                "{meta}: {}",
                entry.demangled
            );
        }
    }
}

/// Sampling comes only from our own kernels (`sampling.cu`, and Qwen's
/// `qwen_sampling.cu`), which reproduce the serving core's sampling semantics bit
/// for bit (see AGENTS.md): no upstream sampling entry is in the set.
#[test]
fn no_third_party_sampling_kernels() {
    let manifest = Manifest::embedded();
    for cubin in &manifest.kernels {
        for entry in &cubin.entries {
            assert!(
                !entry.demangled.to_lowercase().contains("sampling"),
                "{} {}: {}",
                cubin.name,
                cubin.arch,
                entry.demangled
            );
        }
        if cubin.name == "sampling" {
            let mut names: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            names.sort_unstable();
            assert_eq!(
                names,
                ["eidola_chain_accept", "eidola_sample"],
                "{}",
                cubin.arch
            );
        }
    }
}

/// The DeepSeek scalar kernels: the images that neither divide nor take a
/// square root hold rounded operations and not one fused multiply-add in
/// their SASS (`exact_profiles_fuse_no_multiply_add` holds every image's PTX);
/// the image of the dividing kernels holds only its divisions' expansions.
/// Each image has exactly its entries.
#[test]
fn ds_scalar_kernels_fuse_nothing() {
    let manifest = Manifest::embedded();
    let images: [(&str, bool, &[&str]); 4] = [
        (
            "ds_ops",
            false,
            &[
                "eidola_ds_collapse",
                "eidola_ds_combine",
                "eidola_ds_embed",
                "eidola_ds_engram_gather",
                "eidola_ds_expand",
                "eidola_ds_linear",
                "eidola_ds_place",
                "eidola_ds_place_count",
                "eidola_ds_place_rows",
                "eidola_ds_quant_fp8",
                "eidola_ds_rot_quant",
            ],
        ),
        (
            "ds_ops_div",
            true,
            &[
                "eidola_ds_engram_inject",
                "eidola_ds_mhc_mix",
                "eidola_ds_pool",
                "eidola_ds_rms_norm",
                "eidola_ds_rot_quant_e4m3",
                "eidola_ds_route",
                "eidola_ds_stream_mean",
                "eidola_ds_swiglu",
            ],
        ),
        (
            "ds_reference",
            false,
            &[
                "eidola_ds_grouped_dot",
                "eidola_ds_reference_lin4",
                "eidola_ds_reference_lin8",
            ],
        ),
        ("ds_head", false, &["eidola_ds_head"]),
    ];
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, divides, entries) in images {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert_eq!(cubin.profile, "exact", "{name}");
            let ops = cubin.float_ops.as_ref().expect("float_ops");
            assert!(ops.ptx_rounded > 0, "{name} {arch}");
            assert_eq!(ops.sass_fma > 0, divides, "{name} {arch}: {}", ops.sass_fma);
            assert!(cubin.mma_sass.is_empty(), "{name} {arch}");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// DeepSeek's tensor-core GEMMs (`ds_gemm_tc`): warp-level MMAs (`HMMA`, F16
/// operands: these parts have no warp-level FP8 MMA, and the kernels convert
/// their FP8 and FP4 codes exactly) and no tcgen05; built without contraction
/// and dividing nothing, so their SASS holds no fused multiply-add at all (the
/// block accumulation `acc + (dot · scale) · scale` is three rounded
/// operations, as the reference's). The image has exactly its entries.
#[test]
fn ds_gemm_tc_runs_on_tensor_cores_and_fuses_nothing() {
    let manifest = Manifest::embedded();
    let mut want = vec!["eidola_ds_gemm_probe".to_owned()];
    for product in ["lin4", "lin8"] {
        for form in ["banded", "tolerance"] {
            for tile in ["s8", "t32", "t8"] {
                want.push(format!("eidola_ds_{product}_{form}_{tile}"));
            }
        }
    }
    want.sort_unstable();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin("ds_gemm_tc", arch).expect("ds_gemm_tc");
        assert_eq!(cubin.profile, "exact");
        assert!(mma(manifest, "ds_gemm_tc", arch, "HMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, "ds_gemm_tc", arch, "UTC"), 0, "{arch}");
        let ops = cubin.float_ops.as_ref().expect("float_ops");
        assert!(ops.ptx_rounded > 0, "{arch}");
        assert_eq!(ops.sass_fma, 0, "{arch}");
        let mut symbols: Vec<String> = cubin.entries.iter().map(|e| e.symbol.clone()).collect();
        symbols.sort_unstable();
        assert_eq!(symbols, want, "{arch}");
    }
}

/// Qwen3.8's own kernels: every image is built without contraction; the images that
/// neither divide nor take a square root (the linears, the KV write, the conversions and the
/// DeltaNet recurrence) hold rounded operations and not one fused multiply-add in their SASS; the
/// dividing image holds only its divisions' expansions. None uses tensor cores. Each
/// image has exactly its entries.
#[test]
fn qwen_kernels_fuse_nothing() {
    let manifest = Manifest::embedded();
    let images: [(&str, bool, &[&str]); 3] = [
        (
            "qwen_ops",
            false,
            &[
                "eidola_qwen_copy_rows",
                "eidola_qwen_embed",
                "eidola_qwen_kv_write",
                "eidola_qwen_lin8",
                "eidola_qwen_linear",
                "eidola_qwen_round",
                "eidola_qwen_widen",
            ],
        ),
        (
            "qwen_ops_div",
            true,
            &[
                "eidola_qwen_attn",
                "eidola_qwen_dn_norm",
                "eidola_qwen_dn_prep",
                "eidola_qwen_gate",
                "eidola_qwen_norm",
                "eidola_qwen_norm_fused",
                "eidola_qwen_quant",
            ],
        ),
        (
            "qwen_deltanet",
            false,
            &["eidola_qwen_dn_rec", "eidola_qwen_dn_rec_short"],
        ),
    ];
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, divides, entries) in images {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert_eq!(cubin.profile, "exact", "{name}");
            let ops = cubin.float_ops.as_ref().expect("float_ops");
            assert!(ops.ptx_rounded > 0, "{name} {arch}");
            assert_eq!(ops.sass_fma > 0, divides, "{name} {arch}: {}", ops.sass_fma);
            assert!(cubin.mma_sass.is_empty(), "{name} {arch}");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// Qwen4's own kernels: every image is built without contraction and uses no tensor
/// cores; an image that divides or takes a square root holds only those operations'
/// expansions as fused multiply-adds in its SASS. Each image has exactly its entries.
#[test]
fn qwen4_kernels_fuse_nothing() {
    let manifest = Manifest::embedded();
    let images: [(&str, bool, &[&str]); 3] = [
        (
            "qwen4_ops",
            true,
            &[
                "eidola_qwen4_dn_norm",
                "eidola_qwen4_dn_norm_fast",
                "eidola_qwen4_dn_widen",
                "eidola_qwen4_mix_act",
                "eidola_qwen4_mix_act_fast",
                "eidola_qwen4_mix_act_fast_reference",
                "eidola_qwen4_mix_act_reference",
                "eidola_qwen4_mix_in",
                "eidola_qwen4_mix_in_model",
                "eidola_qwen4_mix_in_model_large",
                "eidola_qwen4_mix_in_rows",
                "eidola_qwen4_mix_in_vec",
                "eidola_qwen4_mix_in_vec_reference",
                "eidola_qwen4_mix_out",
                "eidola_qwen4_mix_out_fast",
                "eidola_qwen4_mix_out_fast_reference",
                "eidola_qwen4_mix_out_reference",
                "eidola_qwen4_ngram_gate",
                "eidola_qwen4_ngram_gather",
                "eidola_qwen4_ngram_inject",
                "eidola_qwen4_ngram_inject_fast",
            ],
        ),
        (
            "qwen4_moe",
            true,
            &[
                "eidola_qwen4_lin8_expert",
                "eidola_qwen4_moe_finalize",
                "eidola_qwen4_moe_finalize_model",
                "eidola_qwen4_moe_finalize_model_large",
                "eidola_qwen4_moe_finalize_rows",
                "eidola_qwen4_moe_finalize_vec",
                "eidola_qwen4_moe_finalize_vec_reference",
                "eidola_qwen4_moe_groups",
                "eidola_qwen4_permute_gather",
                "eidola_qwen4_quant_gather",
                "eidola_qwen4_quant_gather_groups",
                "eidola_qwen4_route",
                "eidola_qwen4_route_reference",
                "eidola_qwen4_swiglu_quant",
                "eidola_qwen4_swiglu_quant_fast",
                "eidola_qwen4_swiglu_quant_fast_reference",
                "eidola_qwen4_swiglu_quant_reference",
            ],
        ),
        (
            "qwen4_index",
            true,
            &[
                "eidola_qwen4_attend_pages",
                "eidola_qwen4_index_compress",
                "eidola_qwen4_index_compress_reference",
                "eidola_qwen4_index_raw",
                "eidola_qwen4_index_score",
                "eidola_qwen4_index_score_groups",
                "eidola_qwen4_index_score_groups_reference",
                "eidola_qwen4_index_score_mispaired",
                "eidola_qwen4_index_select",
                "eidola_qwen4_list_pages",
                "eidola_qwen4_list_pages_reference",
            ],
        ),
    ];
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, divides, entries) in images {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert_eq!(cubin.profile, "exact", "{name}");
            let ops = cubin.float_ops.as_ref().expect("float_ops");
            assert!(ops.ptx_rounded > 0, "{name} {arch}");
            assert_eq!(ops.ptx_fma, 0, "{name} {arch}");
            assert_eq!(ops.sass_fma > 0, divides, "{name} {arch}: {}", ops.sass_fma);
            assert!(cubin.mma_sass.is_empty(), "{name} {arch}");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// The Qwen4 images are launched with programmatic dependent launch: every entry of
/// theirs waits on the grids before it as its first statement. The d256 merge
/// also retains FlashInfer's explicit wait and dependent-grid release.
#[test]
fn only_qwen4_entries_wait_on_their_predecessor() {
    let enter = "  q4k::pdl_enter();\n";
    let mut waiting = 0;
    for name in [
        "qwen4_ops.cu",
        "qwen4_moe.cu",
        "qwen4_index.cu",
        "qwen4_dn_rec.cu",
        "qwen4_dn.cu",
        "qwen4_gdn_chunk.cu",
    ] {
        let src = crate_file(&format!("csrc/{name}"));
        let entries: Vec<&str> = src.split("extern \"C\" __global__").skip(1).collect();
        assert!(!entries.is_empty(), "{name}");
        for e in &entries {
            let body = &e[e.find(") {\n").unwrap_or_else(|| panic!("{name}: {e}")) + 4..];
            assert!(
                body.starts_with(enter),
                "{name}: an entry that does not wait first: {e}"
            );
        }
        waiting += entries.len();
    }
    assert_eq!(waiting, 21 + 17 + 11 + 6 + 16 + 3);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("csrc");
    for entry in std::fs::read_dir(&dir).expect("csrc") {
        let path = entry.expect("csrc entry").path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.starts_with("qwen4_") && (name.ends_with(".cu") || name == "qwen4_pdl.cuh") {
            continue;
        }
        let Ok(mut src) = std::fs::read_to_string(&path) else {
            continue;
        };
        if name == "flashinfer_fa2_sink_paged_d256.cu" {
            for instruction in ["griddepcontrol.wait;", "griddepcontrol.launch_dependents;"] {
                let statement = format!("asm volatile(\"{instruction}\");");
                assert_eq!(src.matches(&statement).count(), 1, "{name}: {instruction}");
                src = src.replace(&statement, "");
            }
        }
        assert!(
            !src.contains("pdl_enter")
                && !src.contains("griddepcontrol")
                && !src.contains("qwen4_pdl"),
            "{name} waits on a predecessor grid"
        );
    }
}

/// The fast profile's attention at head dimension 256: FlashInfer's FA2 (`HMMA`, no
/// tcgen05), its split instances at query tiles 16 (in both K/V stagings) and 64, the
/// list passes' shared and residual instances (the residual in both stagings), and the
/// d256 merge.
#[test]
fn qwen_fa2_d256_is_the_mma_sync_path() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "flashinfer_fa2_sink_paged_d256";
        assert!(mma(manifest, name, arch, "HMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, name, arch, "UTC"), 0, "{arch}");
        let cubin = manifest.cubin(name, arch).expect("cubin");
        let mut metas: Vec<&str> = cubin.meta.iter().map(String::as_str).collect();
        metas.sort_unstable();
        assert_eq!(
            metas,
            [
                "eidola_fa2_merge_direct_bf16_d256_meta",
                "eidola_fa2_merge_states_bf16_d256_meta",
                "eidola_fa2_sink_paged_d256_bf16_list_residual_meta",
                "eidola_fa2_sink_paged_d256_bf16_list_residual_separate_kv_meta",
                "eidola_fa2_sink_paged_d256_bf16_list_shared_meta",
                "eidola_fa2_sink_paged_d256_bf16_q16_meta",
                "eidola_fa2_sink_paged_d256_bf16_q16_separate_kv_meta",
                "eidola_fa2_sink_paged_d256_bf16_q64_meta",
            ],
            "{arch}"
        );
    }
}

/// The fast profile's own kernels: the `own` profile (contraction allowed: their bodies
/// spell out the fused multiply-adds they mean), no tensor cores, exactly their four
/// entries (the gates, the small-N GEMM's two forms and the split FP8 GEMM's sum); the
/// swapped FP8 GEMM's image exactly its three tile instances, and the split one its four
/// (the three swapped tiles and the unswapped); the grouped FP8 and BF16-output
/// images (programmatic dependent launches) exactly their single instances; and Qwen's
/// sampler, in both profiles, the `own` profile (every f64 operation it means rounded is
/// an explicit round-to-nearest intrinsic, as the shared sampler's), its four sample and
/// three acceptance kernels.
#[test]
fn qwen_fast_images_hold_their_entries() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, profile, entries) in [
            (
                "qwen_fast",
                "own",
                &[
                    "eidola_qwen_fast_gate",
                    "eidola_qwen_fast_gemm_bf16",
                    "eidola_qwen_fast_gemm_bf16_tiled",
                    "eidola_qwen_fast_split_sum",
                ][..],
            ),
            (
                "cutlass_fp8_blockwise_split",
                "cutlass",
                &[
                    "eidola_cutlass_fp8_blockwise_split128_f32",
                    "eidola_cutlass_fp8_blockwise_split16_f32",
                    "eidola_cutlass_fp8_blockwise_split32_f32",
                    "eidola_cutlass_fp8_blockwise_split64_f32",
                ][..],
            ),
            (
                "cutlass_fp8_blockwise_swap",
                "cutlass",
                &[
                    "eidola_cutlass_fp8_blockwise_swap16_bf16",
                    "eidola_cutlass_fp8_blockwise_swap32_bf16",
                    "eidola_cutlass_fp8_blockwise_swap64_bf16",
                ][..],
            ),
            (
                "cutlass_fp8_blockwise_grouped",
                "cutlass_pdl",
                &["eidola_cutlass_fp8_blockwise_grouped32_bf16"][..],
            ),
            (
                "cutlass_bf16_gemm_bf16out",
                "cutlass_pdl",
                &["eidola_cutlass_bf16_gemm_bf16"][..],
            ),
            (
                "qwen_sampling",
                "own",
                &[
                    "eidola_qwen_accept_decide",
                    "eidola_qwen_accept_finish",
                    "eidola_qwen_accept_sums",
                    "eidola_qwen_sample_exp",
                    "eidola_qwen_sample_norm",
                    "eidola_qwen_sample_norm_reference",
                    "eidola_qwen_sample_norm_total",
                    "eidola_qwen_sample_pick",
                    "eidola_qwen_sample_pick_gather",
                    "eidola_qwen_sample_pick_histogram",
                    "eidola_qwen_sample_pick_prepare",
                    "eidola_qwen_sample_pick_prepared",
                    "eidola_qwen_sample_top",
                    "eidola_qwen_sample_total",
                ][..],
            ),
        ] {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert_eq!(cubin.profile, profile, "{name}");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// Qwen4's expert GEMM at a few rows an expert (`qwen4_moe_narrow`): FP8 tcgen05
/// (`UTCQMMA`), no warp-level MMA, each entry a programmatic dependent launch, and the
/// two entries of another arithmetic the device test holds unequal beside the product.
#[test]
fn the_narrow_expert_gemm_is_tcgen05() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "qwen4_moe_narrow";
        assert!(mma(manifest, name, arch, "UTCQMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, name, arch, "HMMA"), 0, "{arch}");
        let cubin = manifest.cubin(name, arch).expect("cubin");
        assert_eq!(cubin.profile, "cutlass_pdl");
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} never waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_moe_narrow",
                "eidola_qwen4_moe_narrow_poisoned_hint",
                "eidola_qwen4_moe_narrow_reversed",
                "eidola_qwen4_moe_narrow_unfused"
            ],
            "{arch}"
        );
    }
}

/// Qwen4's fast DeltaNet recurrence.
const FUSED_RECURRENCE: &str = "qwen4_dn_rec";

/// Qwen4's fast DeltaNet recurrence (`qwen4_dn_rec`): built without contraction, its
/// fused multiply-adds the ones its source writes (`__fmaf_rn`, in its PTX and SASS),
/// no multiply, add or subtract left to fuse, no tensor cores, each entry a programmatic
/// dependent launch, and the reversed entry the device test holds unequal beside the
/// two forms.
#[test]
fn the_fast_recurrence_fuses_what_it_writes() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin(FUSED_RECURRENCE, arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        let ops = cubin.float_ops.as_ref().expect("float_ops");
        assert!(ops.ptx_fma > 0, "{arch}");
        assert_eq!(ops.ptx_unrounded, 0, "{arch}");
        assert!(ops.sass_fma > 0, "{arch}");
        assert!(cubin.mma_sass.is_empty(), "{arch}");
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} never waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_dn_rec",
                "eidola_qwen4_dn_rec_columns",
                "eidola_qwen4_dn_rec_reference",
                "eidola_qwen4_dn_rec_reversed",
                "eidola_qwen4_dn_rec_short",
                "eidola_qwen4_dn_rec_short_reference"
            ],
            "{arch}"
        );
    }
}

/// Qwen4's DeltaNet step around its recurrence (`qwen4_dn`): the exact profile, no
/// tensor cores, each entry a programmatic dependent launch.
#[test]
fn the_deltanet_step_is_exact_and_waits() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin("qwen4_dn", arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        assert!(cubin.mma_sass.is_empty(), "{arch}");
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} never waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_dn_in",
                "eidola_qwen4_dn_in_fast",
                "eidola_qwen4_dn_in_vec",
                "eidola_qwen4_dn_in_vec_fast",
                "eidola_qwen4_dn_in_vec_fast_reference",
                "eidola_qwen4_dn_in_vec_reference",
                "eidola_qwen4_dn_in_vec_wide",
                "eidola_qwen4_dn_in_vec_wide_fast",
                "eidola_qwen4_dn_out",
                "eidola_qwen4_dn_out_fast",
                "eidola_qwen4_dn_out_model",
                "eidola_qwen4_dn_out_model_fast",
                "eidola_qwen4_dn_out_vec",
                "eidola_qwen4_dn_out_vec_fast",
                "eidola_qwen4_dn_out_wide",
                "eidola_qwen4_dn_out_wide_fast"
            ],
            "{arch}"
        );
    }
}

/// Qwen4's chunked DeltaNet forward over prompt pieces (`qwen4_gdn_chunk`): the exact
/// profile (its gates' polynomials take no fused multiply-add), BF16 tcgen05 MMAs
/// (`UTCHMMA`) and no other MMA form, each entry a programmatic dependent launch,
/// and exactly its three value slice widths.
#[test]
fn the_chunked_deltanet_is_tcgen05_and_waits() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "qwen4_gdn_chunk";
        let cubin = manifest.cubin(name, arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        assert!(mma(manifest, name, arch, "UTCHMMA") > 0, "{arch}");
        for (op, n) in &cubin.mma_sass {
            assert!(!op.contains("MMA") || op == "UTCHMMA", "{arch}: {n} {op}");
        }
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} never waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_gdn_chunk_v128",
                "eidola_qwen4_gdn_chunk_v32",
                "eidola_qwen4_gdn_chunk_v64"
            ],
            "{arch}"
        );
    }
}

/// The device check of the logistic functions and the BF16 conversion
/// (`qwen4_fn_probe`): built like the images it checks (the exact profile, no fused
/// multiply-add in its PTX), no tensor cores, no part in a launch chain, exactly its four
/// entries.
#[test]
fn the_logistic_probe_is_exact() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin("qwen4_fn_probe", arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        let ops = cubin.float_ops.as_ref().expect("float_ops");
        assert_eq!(ops.ptx_fma, 0, "{arch}");
        assert!(cubin.mma_sass.is_empty(), "{arch}");
        assert_eq!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0),
            0,
            "{arch} waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_fn_probe_gate",
                "eidola_qwen4_fn_probe_round",
                "eidola_qwen4_fn_probe_table",
                "eidola_qwen4_fn_probe_unary"
            ],
            "{arch}"
        );
    }
}

/// Qwen4's BF16 projections at a few rows (`qwen4_skinny`): `mma.sync` (`HMMA`), no
/// tcgen05, each entry a programmatic dependent launch, the reordered entry the device
/// test holds unequal beside the production one, the mixer's fused up projection, and the
/// router fused after the GEMM of its logits.
#[test]
fn the_skinny_gemm_is_the_mma_sync_path() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "qwen4_skinny";
        assert!(mma(manifest, name, arch, "HMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, name, arch, "UTC"), 0, "{arch}");
        let cubin = manifest.cubin(name, arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} never waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_skinny",
                "eidola_qwen4_skinny_mixer",
                "eidola_qwen4_skinny_reordered",
                "eidola_qwen4_skinny_route"
            ],
            "{arch}"
        );
    }
}

/// The tensor-core equality probe (`examples/qwen4_mma_probe.rs` in
/// `eidola-engine-cuda`) holds both tensor-core paths: tcgen05's 16-bit and f8f6f4
/// MMAs, one CTA and a pair, beside `mma.sync`; it takes no part in a launch chain
/// (no grid-dependency instructions) and fuses nothing of its own.
#[test]
fn the_mma_probe_spans_both_tensor_core_paths() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "qwen4_mma_probe";
        assert!(mma(manifest, name, arch, "UTCHMMA") > 0, "{arch}");
        assert!(mma(manifest, name, arch, "UTCQMMA") > 0, "{arch}");
        assert!(mma(manifest, name, arch, "HMMA") > 0, "{arch}");
        let cubin = manifest.cubin(name, arch).expect("cubin");
        assert_eq!(cubin.profile, "cutlass");
        assert!(cubin.grid_sass.is_empty(), "{arch}");
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        let mut want: Vec<String> = ["bf16", "e4m3"]
            .iter()
            .flat_map(|t| {
                let shapes: &[&str] = if *t == "bf16" {
                    &[
                        "m64n8", "m64n64", "m64n256", "m128n16", "m128n64", "m128n128", "m128n256",
                    ]
                } else {
                    &["m64n8", "m128n16", "m128n128", "m128n256"]
                };
                shapes
                    .iter()
                    .map(move |s| format!("eidola_qwen4_probe_{t}_{s}"))
                    .chain([
                        format!("eidola_qwen4_probe_{t}_pair_m256n128"),
                        format!("eidola_qwen4_probe_{t}_sync"),
                    ])
            })
            .collect();
        want.sort_unstable();
        assert_eq!(symbols, want, "{arch}");
    }
}

/// The persistent-kernel handoff probe (`examples/qwen4_pk_probe.rs` in
/// `eidola-engine-cuda`): exactly its three entries, no tensor cores, and its one-launch
/// stage waiting on the grid before it.
#[test]
fn the_handoff_probe_is_its_three_entries() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin("qwen4_pk_probe", arch).expect("cubin");
        assert_eq!(cubin.profile, "own");
        assert!(cubin.mma_sass.is_empty(), "{arch}");
        assert!(
            cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
            "{arch} waits"
        );
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            [
                "eidola_qwen4_pk_pingpong",
                "eidola_qwen4_pk_stage",
                "eidola_qwen4_pk_stages"
            ],
            "{arch}"
        );
    }
}

/// Qwen4's build of the f32 BF16 GEMM carries, beside its entry (which prefetches each
/// CTA's weight before the grid-dependency wait), the same kernel without the prefetch,
/// for the tests and the bench; the shared build is the one entry, as Qwen3.8 and MiMo
/// load it. The swapped BF16 build carries its two outputs' instances.
#[test]
fn the_qwen4_bf16_build_carries_its_unprefetched_entry() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, entries) in [
            (
                "qwen4_cutlass_bf16_gemm",
                &[
                    "eidola_cutlass_bf16_gemm_f32",
                    "eidola_cutlass_bf16_gemm_f32_unprefetched",
                ][..],
            ),
            ("cutlass_bf16_gemm", &["eidola_cutlass_bf16_gemm_f32"][..]),
            (
                "cutlass_bf16_gemm_bf16out",
                &["eidola_cutlass_bf16_gemm_bf16"][..],
            ),
            (
                "qwen4_cutlass_bf16_swap",
                &[
                    "eidola_cutlass_bf16_swap16_bf16",
                    "eidola_cutlass_bf16_swap16_f32",
                ][..],
            ),
        ] {
            let cubin = manifest.cubin(name, arch).expect("cubin");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// The images `eidola-engine-cuda` launches as programmatic dependent launches (Qwen4's
/// own and its CUTLASS instances, `cutlass_pdl` builds) wait on the grids before them in
/// every target; the CUTLASS images Qwen4 shares with Qwen3.8 and MiMo, launched plainly,
/// carry no grid-dependency instructions.
#[test]
fn dependent_launches_wait_on_their_grids() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for name in [
            "qwen4_ops",
            "qwen4_moe",
            "qwen4_index",
            "qwen4_cutlass_bf16_gemm",
            "qwen4_cutlass_bf16_swap",
            "cutlass_bf16_gemm_bf16out",
            "cutlass_fp8_blockwise_grouped",
        ] {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert!(
                cubin.grid_sass.get("ACQBULK").copied().unwrap_or(0) > 0,
                "{name} {arch} never waits"
            );
        }
        for name in [
            "cutlass_bf16_gemm",
            "cutlass_fp8_blockwise_gemm",
            "cutlass_fp8_blockwise_swap",
            "cutlass_fp8_blockwise_split",
        ] {
            let cubin = manifest
                .cubin(name, arch)
                .unwrap_or_else(|| panic!("no cubin {name} {arch}"));
            assert!(cubin.grid_sass.is_empty(), "{name} {arch}");
        }
        for name in [
            "qwen4_cutlass_bf16_gemm",
            "qwen4_cutlass_bf16_swap",
            "cutlass_bf16_gemm_bf16out",
            "cutlass_fp8_blockwise_grouped",
        ] {
            let cubin = manifest.cubin(name, arch).expect("cubin");
            assert_eq!(cubin.profile, "cutlass_pdl", "{name}");
        }
    }
}

/// Muse's own kernels, as Qwen's ([`qwen_kernels_fuse_nothing`]).
#[test]
fn muse_kernels_fuse_nothing() {
    let manifest = Manifest::embedded();
    let images: [(&str, bool, &[&str]); 2] = [
        (
            "muse_ops",
            false,
            &[
                "eidola_muse_conv",
                "eidola_muse_lin16",
                "eidola_muse_lin4",
                "eidola_muse_scores",
                "eidola_muse_top",
            ],
        ),
        (
            "muse_ops_div",
            true,
            &[
                "eidola_muse_attn",
                "eidola_muse_cap",
                "eidola_muse_gate",
                "eidola_muse_heads",
                "eidola_muse_norms_few",
                "eidola_muse_path",
            ],
        ),
    ];
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        for (name, divides, entries) in images {
            let cubin = manifest.cubin(name, arch).expect(name);
            assert_eq!(cubin.profile, "exact", "{name}");
            let ops = cubin.float_ops.as_ref().expect("float_ops");
            assert!(ops.ptx_rounded > 0, "{name} {arch}");
            assert_eq!(ops.sass_fma > 0, divides, "{name} {arch}: {}", ops.sass_fma);
            assert!(cubin.mma_sass.is_empty(), "{name} {arch}");
            let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
            symbols.sort_unstable();
            assert_eq!(symbols, entries, "{name} {arch}");
        }
    }
}

/// Muse's quantiser and joined norms.
const MUSE_FUSED: &str = "muse_fused";

/// The two kernels fuse what their source writes and nothing else, and are alone in their
/// image.
#[test]
fn the_fused_muse_kernels_fuse_what_they_write() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let cubin = manifest.cubin(MUSE_FUSED, arch).expect("cubin");
        assert_eq!(cubin.profile, "exact");
        let ops = cubin.float_ops.as_ref().expect("float_ops");
        assert!(ops.ptx_fma > 0, "{arch}");
        assert_eq!(ops.ptx_unrounded, 0, "{arch}");
        assert!(cubin.mma_sass.is_empty(), "{arch}");
        let mut symbols: Vec<&str> = cubin.entries.iter().map(|e| e.symbol.as_str()).collect();
        symbols.sort_unstable();
        assert_eq!(
            symbols,
            ["eidola_muse_norms", "eidola_muse_quant"],
            "{arch}"
        );
    }
}

/// Muse's MLP products run on the tensor cores' FP4 path (`UTCOMMA`) and no other, and
/// its attention, at head dimension 128, on the warp-level one, each with its entries.
#[test]
fn muse_tensor_core_images_take_their_paths() {
    let manifest = Manifest::embedded();
    for arch in ["sm_100a", "sm_103a", "sm_100f"] {
        let name = "cutlass_nvfp4_gemm";
        assert!(mma(manifest, name, arch, "UTCOMMA") > 0, "{arch}");
        for other in ["UTCQMMA", "UTCHMMA", "HMMA"] {
            assert_eq!(mma(manifest, name, arch, other), 0, "{arch} {other}");
        }
        let entries = |name: &str| {
            let cubin = manifest.cubin(name, arch).expect(name);
            let mut v: Vec<String> = cubin.entries.iter().map(|e| e.symbol.clone()).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(
            entries(name),
            [
                "eidola_cutlass_nvfp4_pair_bf16",
                "eidola_cutlass_nvfp4_swap128_bf16",
                "eidola_cutlass_nvfp4_swap64_bf16",
                "eidola_cutlass_nvfp4_wide_bf16",
            ],
            "{arch}"
        );
        let name = "flashinfer_fa2_sink_paged_d128";
        assert!(mma(manifest, name, arch, "HMMA") > 0, "{arch}");
        assert_eq!(mma(manifest, name, arch, "UTC"), 0, "{arch}");
        let attention = entries(name);
        // The merge of a split's partial rows keeps FlashInfer's own name.
        assert_eq!(attention.len(), 11, "{arch}: {attention:?}");
        assert!(
            attention.contains(&"eidola_fa2_d128_paged_block_bf16_q16".to_string()),
            "{arch}: {attention:?}"
        );
        for form in ["", "anchored_", "window_"] {
            for tile in [16, 64, 128] {
                let entry = format!("eidola_fa2_d128_paged_{form}bf16_q{tile}");
                assert!(attention.contains(&entry), "{arch}: {entry}");
            }
        }
    }
}
