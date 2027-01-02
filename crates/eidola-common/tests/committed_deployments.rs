//! Every deployment committed under `deploy/engine/` fits the machine it names.
#![cfg(feature = "deployment")]

use std::fs;
use std::path::{Path, PathBuf};

use eidola_common::engine_deployment::deployment::check_deployment;
use eidola_common::engine_deployment::{
    ExecutorSettings, Machine, SupportedGpu, artifact_data_bytes, check_fits,
};

/// What the sizing depends on and `check_deployment` does not return.
#[derive(serde::Deserialize)]
struct Vm {
    memory: u64,
    #[serde(default)]
    gpus: u64,
    models: Vec<Pack>,
}

#[derive(serde::Deserialize)]
struct Pack {
    mpk: String,
}

/// Every directory directly under `dir`, whatever it holds, sorted.
fn directories(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("list {}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect();
    found.sort();
    found
}

/// The GPU a `<gpu>x<count>` variant directory names (`b300x1`).
fn gpu_of(variant: &str) -> Option<SupportedGpu> {
    let (gpu, _) = variant.split_once('x')?;
    let gpu = gpu.to_uppercase();
    SupportedGpu::ALL
        .into_iter()
        .find(|supported| supported.name.split(' ').any(|word| word == gpu))
}

fn fits(dir: &Path) -> Result<(), String> {
    let read = |name: &str| {
        let path = dir.join(name);
        fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))
    };
    let config = read("tinfoil-config.yml")?;
    let sidecar = read("deployment.json")?;
    let deployment = check_deployment("tinfoil-config.yml", &config, "deployment.json", &sidecar)?;
    let vm: Vm = serde_yaml::from_slice(&config).map_err(|e| e.to_string())?;
    // The model's, and its drafter's where that is a pack of its own.
    let pack_bytes = (vm.models.iter())
        .map(|pack| artifact_data_bytes(&pack.mpk))
        .sum::<Option<u64>>()
        .ok_or("a weights pack states no size")?;
    let variant = dir.file_name().and_then(|name| name.to_str()).unwrap_or("");
    let gpu = match (&deployment.measured.executor, gpu_of(variant)) {
        (_, Some(gpu)) => gpu,
        // No GPU is attached, so none is read.
        (ExecutorSettings::Cpu { .. }, None) => SupportedGpu::B300,
        (ExecutorSettings::Cuda { .. }, None) => {
            return Err(format!("{variant:?} names no supported GPU"));
        }
    };
    check_fits(
        deployment.architecture.devices(),
        &deployment.measured,
        &Machine {
            memory_mib: vm.memory,
            gpus: vm.gpus,
            gpu,
        },
        pack_bytes,
    )
}

#[test]
fn every_committed_deployment_fits_its_machine() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../deploy/engine");
    let deployments: Vec<PathBuf> = directories(&root)
        .iter()
        .flat_map(|model| directories(model))
        .collect();
    assert!(
        !deployments.is_empty(),
        "no deployment under {}",
        root.display()
    );
    let misfits: Vec<String> = deployments
        .iter()
        .filter_map(|dir| Some(format!("{}: {}", dir.display(), fits(dir).err()?)))
        .collect();
    assert!(misfits.is_empty(), "{}", misfits.join("\n"));
}

/// Every catalog model's architecture may draft 8 tokens on the cpu executor and 3 on
/// cuda, or 7 where its drafter proposes a block.
#[cfg(feature = "catalog")]
#[test]
fn every_catalog_model_drafts_8_on_the_cpu_and_3_or_7_on_cuda() {
    use eidola_common::architecture::Architecture;
    use eidola_common::engine_deployment::Executor;
    use eidola_common::model_catalog;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut models = 0;
    for family in directories(&root) {
        for entry in fs::read_dir(&family).unwrap() {
            let path = entry.unwrap().path();
            let (family, name) = (family.file_name().unwrap(), path.file_name().unwrap());
            let at = format!("models/{}/{}", family.display(), name.display());
            let row = model_catalog::parse(&at, &fs::read(&path).unwrap()).unwrap();
            let widest =
                [Executor::Cpu, Executor::Cuda].map(|e| row.architecture.max_draft_tokens(e));
            let on_cuda = match row.architecture {
                Architecture::MuseGlimmer15Dense30B => 7,
                _ => 3,
            };
            assert_eq!(widest, [8, on_cuda], "{at}");
            models += 1;
        }
    }
    assert!(models > 0, "no model under {}", root.display());
}
