//! The vision encoder's tensors, all BF16.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use eidola_engine_image::Encoder;

use super::config::{MERGE, VisionConfig};
use crate::error::{Error, Result};
use crate::linear::{Bf16Matrix, Stored};
use crate::safetensors::{Dtype, WeightSet};
use crate::tensor::Matrix;

/// What every tensor of the encoder is named under.
pub const PREFIX: &str = "model.visual.";

/// A linear layer with its bias.
pub struct Linear {
    pub weight: Bf16Matrix,
    pub bias: Vec<f32>,
}

/// A layer norm's scale and shift.
pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct LayerWeights {
    pub norm1: Norm,
    /// `[3 · hidden, hidden]`: the queries of every head, then the keys, then the values.
    pub qkv: Linear,
    pub proj: Linear,
    pub norm2: Norm,
    pub fc1: Linear,
    pub fc2: Linear,
}

pub struct VisionWeights {
    pub config: VisionConfig,
    /// `[hidden, patch values]`, the patch embedding's convolution kernel flattened.
    pub patch_embed: Linear,
    /// `[position_side², hidden]`, row by row of the table.
    pub positions: Matrix,
    pub layers: Vec<LayerWeights>,
    pub merger_norm: Norm,
    pub merger_fc1: Linear,
    pub merger_fc2: Linear,
}

/// The files of the checkpoint in `dir` that hold the encoder, by its index, or the one
/// weight file of a checkpoint without an index.
pub fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if !index.exists() {
        return Ok(vec![dir.join("model.safetensors")]);
    }
    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: std::collections::BTreeMap<String, String>,
    }
    let bytes = std::fs::read(&index).map_err(|e| Error::io(&index, e))?;
    let parsed: Index = serde_json::from_slice(&bytes).map_err(|e| Error::Json {
        what: index.display().to_string(),
        source: e,
    })?;
    let named = (parsed.weight_map.iter()).filter(|(tensor, _)| tensor.starts_with(PREFIX));
    let mut files: Vec<PathBuf> = named.map(|(_, file)| dir.join(file)).collect();
    files.sort();
    files.dedup();
    Ok(files)
}

fn small(store: &WeightSet, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = store.get(name)?;
    t.expect(name, Dtype::Bf16, &[n])?;
    let v = t.to_f32(name)?;
    match v.iter().find(|x| !x.is_finite()) {
        Some(bad) => Err(Error::layout(name, format!("value {bad} is not finite"))),
        None => Ok(v),
    }
}

fn linear(store: &Arc<WeightSet>, name: &str, rows: usize, cols: usize) -> Result<Linear> {
    Ok(Linear {
        weight: Bf16Matrix::open(store, &format!("{name}.weight"), rows, cols)?,
        bias: small(store, &format!("{name}.bias"), rows)?,
    })
}

fn norm(store: &WeightSet, name: &str, n: usize) -> Result<Norm> {
    Ok(Norm {
        weight: small(store, &format!("{name}.weight"), n)?,
        bias: small(store, &format!("{name}.bias"), n)?,
    })
}

impl VisionWeights {
    /// The encoder in `store`. A tensor under [`PREFIX`] that it does not read is
    /// refused: it would be part of another encoder.
    pub fn load(store: &Arc<WeightSet>, config: VisionConfig) -> Result<Self> {
        let (h, inner) = (config.hidden_size, config.intermediate_size);
        let name = |rest: &str| format!("{PREFIX}{rest}");
        let kernel = name("patch_embed.proj.weight");
        let side = Encoder::Qwen.patch();
        let patch_embed = Linear {
            weight: Bf16Matrix {
                rows: h,
                cols: Encoder::Qwen.patch_values(),
                data: Stored::mapped(store, &kernel, Dtype::Bf16, &[h, 3, 2, side, side])?,
            },
            bias: small(store, &name("patch_embed.proj.bias"), h)?,
        };
        let table = config.position_side * config.position_side;
        let positions = Bf16Matrix::open(store, &name("pos_embed.weight"), table, h)?;
        let layers = (0..config.depth)
            .map(|i| {
                let name = |rest: &str| format!("{PREFIX}blocks.{i}.{rest}");
                Ok(LayerWeights {
                    norm1: norm(store, &name("norm1"), h)?,
                    qkv: linear(store, &name("attn.qkv"), 3 * h, h)?,
                    proj: linear(store, &name("attn.proj"), h, h)?,
                    norm2: norm(store, &name("norm2"), h)?,
                    fc1: linear(store, &name("mlp.linear_fc1"), inner, h)?,
                    fc2: linear(store, &name("mlp.linear_fc2"), h, inner)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let merged = h * MERGE * MERGE;
        let weights = VisionWeights {
            patch_embed,
            positions: positions.to_matrix(),
            layers,
            merger_norm: norm(store, &name("merger.norm"), h)?,
            merger_fc1: linear(store, &name("merger.linear_fc1"), merged, merged)?,
            merger_fc2: linear(
                store,
                &name("merger.linear_fc2"),
                config.out_hidden_size,
                merged,
            )?,
            config,
        };
        // Twelve a layer; the patch embedding's two, the table, and the merger's six.
        let read = 12 * weights.layers.len() + 9;
        let held = (store.tensor_names()).filter(|n| n.starts_with(PREFIX));
        let held = held.count();
        if held != read {
            return Err(Error::InvalidConfig(format!(
                "{held} vision tensors where the configuration describes {read}"
            )));
        }
        Ok(weights)
    }
}
