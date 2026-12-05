//! Qwen4-35B-A3B (text): configuration, weight loading and the dense
//! reference forward.
//!
//! - [`config`] reads `config.json` into a typed per-layer table.
//! - [`norm`], [`mixer`], [`ngram`], [`deltanet`], [`attention`] and [`moe`]
//!   are the blocks, each with its rounding points and summation orders fixed;
//!   they call the crate's shared kernels ([`crate::rounding`],
//!   [`crate::linear`], [`crate::deltanet`], [`crate::attention`]).
//! - [`weights`] opens a model from a weight set, its large weights left in
//!   the mapped checkpoint; the vision tower is not read.
//! - [`forward`] is the reference forward over any contiguous range of
//!   positions, and the MTP drafter.

pub mod attention;
pub mod config;
pub mod deltanet;
pub mod forward;
pub mod mixer;
pub mod moe;
pub mod ngram;
pub mod norm;
pub mod weights;

use std::path::Path;
use std::sync::Arc;

pub use config::{LayerKind, Qwen4Config};
pub use forward::{
    LayerState, LayerTrace, LogitRows, MtpOutput, Qwen4ForwardOptions, Qwen4ForwardOutput,
    Qwen4Model, SequenceState,
};
pub use weights::Qwen4Weights;

use crate::error::{Error, Result};
use crate::safetensors::WeightSet;

/// The configuration a weight directory's `config.json` describes.
pub fn config_of(store: &WeightSet) -> Result<Qwen4Config> {
    let bytes = store
        .semantic_file("config.json")
        .ok_or_else(|| Error::Safetensors {
            path: store.dir().join("config.json"),
            reason: "no config.json was read with these weights".into(),
        })?;
    Qwen4Config::from_json_bytes(bytes, "config.json")
}

/// Open `config.json` and every safetensors file in `dir`. `configure` may
/// truncate the configuration before the weights are opened.
pub fn load_reference(
    dir: &Path,
    configure: impl FnOnce(Qwen4Config) -> Result<Qwen4Config>,
) -> Result<Qwen4Model> {
    let store = Arc::new(WeightSet::open_dir(dir)?);
    let config = configure(config_of(&store)?)?;
    Ok(Qwen4Model::new(Qwen4Weights::load(store, config)?))
}
