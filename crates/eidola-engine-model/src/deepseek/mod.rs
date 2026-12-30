//! DeepSeek-V4.1 (text): configuration, weight loading and the dense
//! reference forward.
//!
//! - [`config`] reads either config shape into a typed per-layer table.
//! - [`quant`], [`linear`], [`rope`], [`mhc`], [`attention`],
//!   [`moe`] and [`engram`] are the kernels, each with its rounding points
//!   and summation orders fixed. An executor that wants bit equality with
//!   this oracle calls them.
//! - [`weights`] assembles a model from a weight set.
//! - [`forward`] is the reference forward, one layer at a time over any
//!   contiguous range of positions; [`drafter`] is the draft head.
//!
//! See `AGENTS.md` in this crate for the numerics contract and what is
//! verified against what.

pub mod attention;
pub mod config;
pub mod drafter;
pub mod engram;
pub mod forward;
pub mod linear;
pub mod mhc;
pub mod moe;
pub mod quant;
pub mod rope;
pub mod weights;

/// The shared rounding points, under the path [`engram`] imports them by.
mod numeric {
    pub(super) use crate::rounding::{bf16_round, pinned_sum, rsqrt32, sigmoid32};
}

use std::path::Path;
use std::sync::Arc;

pub use config::DsConfig;
pub use forward::{
    Boundary, BoundaryBank, DsForwardOptions, DsForwardOutput, DsModel, GlobalBank, LayerOptions,
    Rows, SequenceState,
};
pub use weights::{DsLoadOptions, DsWeights};

use crate::error::Result;
use crate::safetensors::WeightSet;

/// The configuration a weight directory's `config.json` describes.
pub fn config_of(store: &WeightSet) -> Result<DsConfig> {
    DsConfig::from_json_bytes(store.config_json()?, "config.json")
}

/// Load `config.json` and every safetensors file in `dir`. `configure` may
/// truncate the configuration before the weights are read. `token_map` is the
/// Engram compressed-vocabulary map.
pub fn load_reference(
    dir: &Path,
    configure: impl FnOnce(DsConfig) -> Result<DsConfig>,
    opts: &DsLoadOptions,
    token_map: Option<Vec<u32>>,
) -> Result<DsModel> {
    let store = Arc::new(WeightSet::open_dir(dir)?);
    let config = configure(config_of(&store)?)?;
    DsModel::new(DsWeights::load(store, config, opts)?, token_map)
}
