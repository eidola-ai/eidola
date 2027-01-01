//! Muse Glimmer 1.5 30B (text): configuration, weight loading, the dense
//! reference forward and the DFlash-2 drafter.
//!
//! - [`config`] reads the model's and the drafter's `config.json`.
//! - [`nvfp4`] is the NVFP4 weight format and its two products.
//! - [`weights`] opens either released format (NVFP4 or BF16) from a weight
//!   set, its large weights left in the mapped checkpoint; the vision tower is
//!   not read.
//! - [`forward`] is the reference forward over any contiguous range of
//!   positions.
//! - [`drafter`] proposes a block of tokens after it.

pub mod config;
pub mod drafter;
pub mod forward;
pub mod nvfp4;
pub mod weights;

use std::path::Path;
use std::sync::Arc;

pub use config::{DrafterConfig, LayerKind, MuseConfig, WeightFormat};
pub use drafter::{DraftBlock, MuseDrafter};
pub use forward::{
    AttentionRows, KvCache, LogitRows, MuseModel, MuseOptions, MuseOutput, SequenceState,
};
pub use weights::{DrafterWeights, MuseWeights};

use crate::error::Result;
use crate::safetensors::WeightSet;

/// The configuration a weight directory's `config.json` describes.
pub fn config_of(store: &WeightSet) -> Result<MuseConfig> {
    MuseConfig::from_json_bytes(store.config_json()?, "config.json")
}

/// The model of an opened checkpoint. `configure` may truncate the
/// configuration before the weights are opened.
pub fn model_of(
    store: Arc<WeightSet>,
    configure: impl FnOnce(MuseConfig) -> Result<MuseConfig>,
) -> Result<MuseModel> {
    let config = configure(config_of(&store)?)?;
    Ok(MuseModel::new(MuseWeights::load(store, config)?))
}

/// The drafter of an opened drafter checkpoint, for a target of `target`'s
/// configuration.
pub fn drafter_of(store: Arc<WeightSet>, target: &MuseConfig) -> Result<MuseDrafter> {
    let config = DrafterConfig::from_json_bytes(store.config_json()?, "drafter config.json")?;
    config.check_target(target)?;
    Ok(MuseDrafter::new(DrafterWeights::load(store, config)?))
}

/// Open `config.json` and every safetensors file in `dir`.
pub fn load_reference(dir: &Path) -> Result<MuseModel> {
    model_of(Arc::new(WeightSet::open_dir(dir)?), Ok)
}

/// Open the drafter in `dir` for `target`.
pub fn load_drafter(dir: &Path, target: &MuseModel) -> Result<MuseDrafter> {
    drafter_of(Arc::new(WeightSet::open_dir(dir)?), target.config())
}
