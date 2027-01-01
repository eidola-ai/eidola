//! The released Muse checkpoint's recorded bytes and the shared measures of
//! the real-weights tests. `golden/muse/upstream-sha256.json` holds the
//! SHA-256 of every published file read here at the pinned revisions. A test
//! loads nothing it has not checked against it: a download of the right size
//! and the wrong bytes gives a model that agrees with a reference run on the
//! same bytes and is not the model.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use eidola_engine_model::WeightSet;
use eidola_engine_model::muse::{MuseConfig, MuseDrafter, MuseModel, drafter_of, model_of};
use eidola_engine_model::safetensors::SEMANTIC_FILES;

const RECORDED: &str = include_str!("../../golden/muse/upstream-sha256.json");

fn path(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
}

/// A file the golden scripts wrote (`EIDOLA_MUSE_GOLDEN`), if it is there.
pub fn golden(name: &str) -> Option<WeightSet> {
    let path = path("EIDOLA_MUSE_GOLDEN").join(name);
    path.exists()
        .then(|| WeightSet::open_files(&[path]).unwrap())
}

/// The directory `var` names, refused unless every file read from it is the
/// recorded one of `key`.
fn checked(var: &str, key: &str) -> Arc<WeightSet> {
    let dir = path(var);
    let store = WeightSet::open_dir(&dir).unwrap();
    let recorded: serde_json::Value = serde_json::from_str(RECORDED).unwrap();
    let mut manifest = BTreeMap::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if !name.ends_with(".safetensors") && !SEMANTIC_FILES.contains(&name.as_str()) {
            continue;
        }
        let digest = recorded[key]["files"][&name]["sha256"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} is not a recorded file"));
        manifest.insert(name, digest.to_owned());
    }
    store
        .verify_sha256(&manifest)
        .expect("every checkpoint file is the recorded upstream one");
    println!(
        "{} files match their recorded hashes ({} at {})",
        manifest.len(),
        recorded[key]["repository"],
        recorded[key]["revision"]
    );
    Arc::new(store)
}

/// The checked checkpoint (`EIDOLA_MUSE_DIR`), cut to its first `layers`.
pub fn model(layers: usize) -> MuseModel {
    model_of(checked("EIDOLA_MUSE_DIR", "nvfp4"), |c| c.truncated(layers)).unwrap()
}

/// The checked drafter (`EIDOLA_MUSE_DRAFTER_DIR`).
pub fn drafter(target: &MuseModel) -> MuseDrafter {
    drafter_for(target.config())
}

/// The checked drafter for a target configured as `target`.
pub fn drafter_for(target: &MuseConfig) -> MuseDrafter {
    drafter_of(checked("EIDOLA_MUSE_DRAFTER_DIR", "drafter"), target).unwrap()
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

/// Integer tensors of a golden file.
pub fn ids(set: &WeightSet, name: &str) -> Vec<u32> {
    set.get(name)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_i64(name)
        .unwrap()
        .into_iter()
        .map(|t| t as u32)
        .collect()
}
