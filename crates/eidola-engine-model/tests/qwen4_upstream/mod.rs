//! The released Qwen4 checkpoint's recorded bytes and the shared measures of
//! the real-weights tests. `golden/qwen4/upstream-sha256.json` holds the
//! SHA-256 of every published file read here at the pinned revision. A test
//! loads nothing it has not checked against it: a download of the right size
//! and the wrong bytes gives a model that agrees with a reference run on the
//! same bytes and is not the model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eidola_engine_model::WeightSet;
use eidola_engine_model::qwen4::{Qwen4Model, Qwen4Weights, config_of};
use eidola_engine_model::safetensors::SEMANTIC_FILES;

const RECORDED: &str = include_str!("../../golden/qwen4/upstream-sha256.json");

/// Next-token accuracy a healthy model reaches over the first 1,024 tokens of
/// the checkpoint's own `LICENSE`, and over the long passage. The released
/// model served by vLLM measured 0.998 on the first.
#[allow(dead_code)]
pub const FLOOR: f64 = 0.99;

/// The first position whose sparse-attention queries select.
pub const SPARSE_FROM: usize = 2052;

/// The checkpoint directory (`EIDOLA_QWEN4_DIR`).
pub fn dir() -> PathBuf {
    PathBuf::from(std::env::var("EIDOLA_QWEN4_DIR").expect("set EIDOLA_QWEN4_DIR"))
}

/// Refuse the directory's files unless each is the recorded upstream one.
pub fn verify(store: &WeightSet, dir: &Path) {
    let recorded: serde_json::Value = serde_json::from_str(RECORDED).unwrap();
    let mut manifest = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if !name.ends_with(".safetensors") && !SEMANTIC_FILES.contains(&name.as_str()) {
            continue;
        }
        let digest = recorded["files"][&name]["sha256"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} is not a recorded file with a SHA-256"));
        manifest.insert(name, digest.to_owned());
    }
    store
        .verify_sha256(&manifest)
        .expect("every checkpoint file is the recorded upstream one");
    println!(
        "{} files match their recorded hashes ({} at {})",
        manifest.len(),
        recorded["repository"],
        recorded["revision"]
    );
}

/// The checked checkpoint, cut to its first `layers` layers (the drafter
/// kept only with all of them).
pub fn model(layers: usize) -> Qwen4Model {
    let dir = dir();
    let store = WeightSet::open_dir(&dir).unwrap();
    verify(&store, &dir);
    let store = Arc::new(store);
    let config = config_of(&store).unwrap();
    let whole = layers == config.checkpoint_layers;
    let mut config = config.truncated(layers).unwrap();
    if !whole {
        config = config.without_mtp();
    }
    Qwen4Model::new(Qwen4Weights::load(store, config).unwrap())
}

/// Each row's most likely token (the lowest index among equals).
pub fn argmax_rows(logits: &[f32], vocab: usize) -> Vec<u32> {
    logits
        .chunks_exact(vocab)
        .map(|row| {
            let mut best = 0;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] {
                    best = i;
                }
            }
            best as u32
        })
        .collect()
}

/// The share of positions `i >= start`, bar `skip`, whose most likely next
/// token `top1[i]` is `tokens[i + 1]`.
#[allow(dead_code)]
pub fn accuracy(top1: &[u32], tokens: &[u32], start: usize, skip: &[usize]) -> f64 {
    let at: Vec<usize> = (start..tokens.len() - 1)
        .filter(|i| !skip.contains(i))
        .collect();
    let hits = at.iter().filter(|&&i| top1[i] == tokens[i + 1]).count();
    hits as f64 / at.len() as f64
}

/// Integer tensors of a golden file.
pub fn ints(set: &WeightSet, name: &str) -> Vec<i64> {
    set.get(name)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_i64(name)
        .unwrap()
}

#[allow(dead_code)]
pub fn ids(set: &WeightSet, name: &str) -> Vec<u32> {
    ints(set, name).into_iter().map(|t| t as u32).collect()
}
