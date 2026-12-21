//! The released Qwen4 checkpoint on one GPU (dev-only): the whole-model checks of the
//! CUDA executor.
//!
//!     qwen4_whole <compare|health|generate|fingerprint> <kernel dir> <checkpoint dir> <out dir>
//!         [--hashes upstream-sha256.json] [--path eager|direct|replay]
//!         [--hybrid on|off] [--dn-overlap on|off] [--prefill-chunk N]
//!
//! The checkpoint directory holds the checkpoint's files and, under `golden/`, the
//! token sequences the model crate's `golden/qwen4/health_check.py --tokens-only` writes
//! (`health-tokens.safetensors`) and, when the pinned reference has run,
//! `reference-pinned-call-L40.safetensors`. With `--hashes` (the model crate's
//! `golden/qwen4/upstream-sha256.json`) every checkpoint file is checked against its
//! recorded SHA-256 before anything loads. Uniform decode steps run by `--path` (by
//! default replayed from graphs). By default `--hybrid on --dn-overlap on --prefill-chunk 512`
//! exercises the B200 deployment's fast path (chunked prompt spans on the 64-position
//! grid with the serial recurrence overlapping on a side stream, 16-position blocks,
//! 2,048-token steps; generated positions stay on the serial recurrence). Pass `--hybrid off`
//! for the serial control (or `--dn-overlap off` to keep the recurrence inline).
//! Phases (`examples/qwen4_checks`), each writing `<out>/<phase>.json` and failing loudly:
//!
//! - `compare`: the 2,600-token passage (the licence's first 1,024 tokens,
//!   `<|endoftext|>`, the licence again) through the model crate's forward on the CPU
//!   (held to the pinned golden when present), then walked by the executor a position a
//!   step and prefilled to chunk edges and the sparse threshold: the exact profile equal
//!   to the forward at every position bit for bit (required), the fast profile against
//!   the exact one over the passage and its last 32 positions, and at the prefill ends
//!   against its own walk and the exact profile's (top-1 agreement, KL, largest
//!   difference; recorded); and the exact profile drafting three beside the
//!   reference executor, every token, logit, draft and drafter logit equal (required);
//! - `health`: both profiles: next-token accuracy of at least 0.99 over the licence and
//!   the long passage (overall and from position 2,052 on), and "Paris" in the greedy
//!   reply to the capital question;
//! - `generate`: both profiles greedily at draft widths 0 to 3, the same tokens at every
//!   width (required);
//! - `fingerprint`: both profiles at draft widths 0 and 3, short and long prefixes
//!   and a 128-request batch. Save every returned target logit's raw bits and all
//!   output tokens for comparison across kernel builds, using deployed sizing
//!   (16-position blocks, 1,048,576-position context, 128 seats, 512-token chunks and
//!   2,048-token steps; fast files are named `fast_hybrid_*` with `--hybrid on`).

#[path = "qwen4_checks/mod.rs"]
mod qwen4_checks;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use eidola_engine_cuda::KernelDir;
use eidola_engine_cuda::qwen::QwenProfile;
use eidola_engine_cuda::qwen::cuda::CudaDevice;
use eidola_engine_cuda::qwen4::cutlass::BF16_SPLITS;
use eidola_engine_cuda::qwen4::executor::{DecodePath, chunked_widths};
use eidola_engine_cuda::qwen4::gdn_chunk::CHUNK;
use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{Qwen4Model, Qwen4Weights, config_of};
use eidola_engine_model::safetensors::SEMANTIC_FILES;
use qwen4_checks::{Geometry, Setup};

/// The first position whose sparse-attention queries select.
const SPARSE_FROM: usize = 2052;

/// Next-token accuracy a healthy model reaches (vLLM serving the released model measured
/// 0.998 over the licence).
const FLOOR: f64 = 0.99;

fn fail(what: impl std::fmt::Display) -> ! {
    eprintln!("FAILED: {what}");
    std::process::exit(1)
}

/// Refuses the directory's files unless each is the recorded one.
fn verify(store: &WeightSet, dir: &Path, hashes: &Path) {
    let recorded: serde_json::Value =
        serde_json::from_slice(&std::fs::read(hashes).unwrap_or_else(|e| fail(e)))
            .unwrap_or_else(|e| fail(e));
    let mut manifest = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| fail(e)) {
        let name = entry
            .unwrap_or_else(|e| fail(e))
            .file_name()
            .to_string_lossy()
            .into_owned();
        if !name.ends_with(".safetensors") && !SEMANTIC_FILES.contains(&name.as_str()) {
            continue;
        }
        let digest = recorded["files"][&name]["sha256"]
            .as_str()
            .unwrap_or_else(|| fail(format!("{name} is not a recorded file with a SHA-256")));
        manifest.insert(name, digest.to_owned());
    }
    let t = Instant::now();
    store.verify_sha256(&manifest).unwrap_or_else(|e| fail(e));
    eprintln!(
        "{} files match their recorded hashes ({} at {}) in {:.0} s",
        manifest.len(),
        recorded["repository"],
        recorded["revision"],
        t.elapsed().as_secs_f64()
    );
}

fn parse_on_off(name: &str, value: &str) -> bool {
    match value {
        "on" => true,
        "off" => false,
        v => fail(format!("{name} {v}: on or off")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        fail(
            "usage: qwen4_whole <compare|health|generate|fingerprint> <kernel dir> <checkpoint dir> \
             <out dir> [--hashes F] [--path eager|direct|replay] [--hybrid on|off] \
             [--dn-overlap on|off] [--prefill-chunk N]",
        );
    }
    let (phase, kdir, ckpt, out) = (
        args[1].clone(),
        PathBuf::from(&args[2]),
        PathBuf::from(&args[3]),
        PathBuf::from(&args[4]),
    );
    if !matches!(
        phase.as_str(),
        "compare" | "health" | "generate" | "fingerprint"
    ) {
        fail(format!(
            "phase {phase}: compare, health, generate or fingerprint"
        ));
    }
    let mut opt = BTreeMap::new();
    let mut it = args[5..].iter();
    while let Some(k) = it.next() {
        let Some(name) = k.strip_prefix("--") else {
            fail(format!("unexpected argument {k} (expected --option value)"));
        };
        if !matches!(
            name,
            "hashes" | "path" | "hybrid" | "dn-overlap" | "prefill-chunk"
        ) {
            fail(format!("unknown option --{name}"));
        }
        let v = it
            .next()
            .unwrap_or_else(|| fail(format!("{k} needs a value")));
        if opt.insert(name.to_string(), v.clone()).is_some() {
            fail(format!("duplicate option --{name}"));
        }
    }
    let path = match opt.get("path").map_or("replay", String::as_str) {
        "eager" => DecodePath::Eager,
        "direct" => DecodePath::Direct,
        "replay" => DecodePath::Replay,
        p => fail(format!("path {p}: eager, direct or replay")),
    };
    let span_hybrid = opt.get("hybrid").is_none_or(|v| parse_on_off("hybrid", v));
    let dn_overlap = match opt.get("dn-overlap") {
        Some(v) => {
            let on = parse_on_off("dn-overlap", v);
            if on && !span_hybrid {
                fail("--dn-overlap on conflicts with --hybrid off");
            }
            on
        }
        None => span_hybrid,
    };
    let max_tokens = 2048u32;
    let prefill_chunk: u32 = opt
        .get("prefill-chunk")
        .map_or(Ok(512), |s| s.parse())
        .unwrap_or_else(|_| fail("prefill-chunk"));
    if prefill_chunk == 0 || prefill_chunk > max_tokens {
        fail(format!(
            "prefill-chunk ({prefill_chunk}) must be in 1..={max_tokens}"
        ));
    }
    if span_hybrid && prefill_chunk < CHUNK {
        fail(format!(
            "--hybrid on requires --prefill-chunk at least {CHUNK} (got {prefill_chunk}; pass --hybrid off for serial)"
        ));
    }
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(e));
    let golden_dir = ckpt.join("golden");
    let health = WeightSet::open_files(&[golden_dir.join("health-tokens.safetensors")])
        .unwrap_or_else(|e| fail(format!("{e} (the model crate's tokens step)")));
    let pinned = golden_dir.join("reference-pinned-call-L40.safetensors");
    let golden = pinned
        .exists()
        .then(|| WeightSet::open_files(&[pinned]).unwrap_or_else(|e| fail(e)));

    let t = Instant::now();
    let store = WeightSet::open_dir(&ckpt).unwrap_or_else(|e| fail(e));
    match opt.get("hashes") {
        Some(h) => verify(&store, &ckpt, Path::new(h)),
        None => eprintln!("the checkpoint's files are not checked (no --hashes)"),
    }
    let store = Arc::new(store);
    let cfg = config_of(&store).unwrap_or_else(|e| fail(e));
    if span_hybrid && !chunked_widths(&cfg) {
        fail(
            "--hybrid on requires a model with the chunked DeltaNet widths (pass --hybrid off for serial)",
        );
    }
    let vocab = u32::try_from(cfg.vocab_size).unwrap_or_else(|_| fail("the vocabulary"));
    let model = Arc::new(Qwen4Model::new(
        Qwen4Weights::load(store, cfg).unwrap_or_else(|e| fail(e)),
    ));
    eprintln!("checkpoint opened in {:.0} s", t.elapsed().as_secs_f64());

    let kernels = KernelDir::new(&kdir);
    let open = |profile: QwenProfile| -> qwen4_checks::Res<CudaDevice> {
        eidola_engine_cuda::qwen4::cuda::open_profile(0, &kernels, profile)
            .map_err(|e| e.to_string())
    };
    let geometry = if phase == "fingerprint" {
        let block_size = 16;
        Geometry {
            block_size,
            num_blocks: 1_048_576 / block_size,
            state_buffers: 457,
            num_state_slots: 128,
            max_model_len: 1_048_576,
            max_seqs: 128,
            max_tokens,
            prefill_chunk,
        }
    } else {
        Geometry {
            block_size: 16,
            num_blocks: 4096,
            state_buffers: 64,
            num_state_slots: 16,
            max_model_len: 4096,
            max_seqs: 16,
            max_tokens,
            prefill_chunk,
        }
    };
    let setup = Setup {
        model,
        open: &open,
        geometry: geometry.clone(),
        path,
        bf16_splits: BF16_SPLITS.to_vec(),
        sampleable: vocab,
        sparse_from: SPARSE_FROM,
        floor: FLOOR,
        span_hybrid,
        dn_overlap,
    };
    let t = Instant::now();
    let outcome = match phase.as_str() {
        "compare" => setup.compare(&health, golden.as_ref()),
        "health" => setup.health(&health),
        "generate" => setup.generate(&health),
        "fingerprint" => setup.fingerprint(&health, &out),
        _ => unreachable!(),
    };
    let (mut report, fails) = outcome.unwrap_or_else(|e| fail(e));
    report["seconds"] = serde_json::json!(t.elapsed().as_secs_f64());
    report["path"] = serde_json::json!(format!("{path:?}"));
    report["span_hybrid"] = serde_json::json!(span_hybrid);
    report["dn_overlap"] = serde_json::json!(dn_overlap);
    report["block_size"] = serde_json::json!(geometry.block_size);
    report["prefill_chunk"] = serde_json::json!(geometry.prefill_chunk);
    report["max_tokens"] = serde_json::json!(geometry.max_tokens);
    report["max_model_len"] = serde_json::json!(geometry.max_model_len);
    report["max_seqs"] = serde_json::json!(geometry.max_seqs);
    report["failures"] = serde_json::json!(fails);
    let file = out.join(format!("{phase}.json"));
    std::fs::write(
        &file,
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    )
    .unwrap_or_else(|e| fail(e));
    println!("{report}");
    if !fails.is_empty() {
        fail(fails.join("; "));
    }
    eprintln!("{phase}: passed ({})", file.display());
}
