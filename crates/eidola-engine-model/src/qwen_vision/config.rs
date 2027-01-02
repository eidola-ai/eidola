//! The vision encoder's part of `config.json`.
//!
//! `vision_config` is read whole and an unknown key in it refused. Of the rest only
//! what the encoder needs is read: [`crate::qwen`] and [`crate::qwen4`] check the whole
//! file.
//!
//! | | Qwen3.5-2B | Qwen3.8-27B | Qwen4-35B-A3B |
//! |---|---|---|---|
//! | layers | 24 | 27 | 27 |
//! | width, MLP width | 1024, 4096 | 1152, 4304 | 1152, 4304 |
//! | heads | 16 of 64 | 16 of 72 | 16 of 72 |
//! | embedding width | 2048 | 5120 | 2048 |

use eidola_engine_image::Encoder;
use serde::Deserialize;

use crate::error::{Error, Result, invalid, require, unsupported};

#[derive(Debug, Deserialize)]
struct HfConfig {
    language_model_only: Option<bool>,
    image_token_id: Option<u32>,
    vision_config: Option<HfVision>,
    text_config: HfText,
}

#[derive(Debug, Deserialize)]
struct HfText {
    hidden_size: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfVision {
    deepstack_visual_indexes: Vec<usize>,
    depth: usize,
    hidden_act: String,
    hidden_size: usize,
    in_channels: usize,
    #[allow(dead_code)]
    initializer_range: Option<f64>,
    intermediate_size: usize,
    model_type: String,
    num_heads: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
}

/// Patches an image token stands for, and so the merger reads together: 2 by 2.
pub const MERGE: usize = 2;

/// The rotary base. `vision_config` names none; this is the reference's default.
pub const ROPE_THETA: f64 = 10_000.0;

/// The layer norms' epsilon, fixed in the reference's code.
pub const NORM_EPS: f32 = 1e-6;

/// A validated vision encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    /// The side of the square table of learned positions.
    pub position_side: usize,
    /// The text model's width, which an image token's embedding has.
    pub out_hidden_size: usize,
    /// The token an image's embeddings take the place of.
    pub image_token_id: u32,
}

impl VisionConfig {
    pub fn from_json_bytes(bytes: &[u8], what: &str) -> Result<Self> {
        let c: HfConfig = serde_json::from_slice(bytes).map_err(|e| Error::Json {
            what: what.to_string(),
            source: e,
        })?;
        require(c.language_model_only != Some(true), || {
            unsupported("a checkpoint without its vision encoder")
        })?;
        let v = (c.vision_config).ok_or_else(|| unsupported("no vision_config"))?;
        let known = ["qwen3_5", "qwen4_moe_vision"].contains(&v.model_type.as_str());
        require(known, || {
            unsupported(format!("vision model_type {:?}", v.model_type))
        })?;
        require(v.deepstack_visual_indexes.is_empty(), || {
            unsupported("embeddings taken from inner layers")
        })?;
        require(v.hidden_act == "gelu_pytorch_tanh", || {
            unsupported(format!("vision hidden_act {:?}", v.hidden_act))
        })?;
        let values = v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
        let patches = v.patch_size == Encoder::Qwen.patch()
            && v.spatial_merge_size == MERGE
            && values == Encoder::Qwen.patch_values()
            && v.in_channels == 3;
        require(patches, || unsupported("another shape of patch"))?;
        let side = v.num_position_embeddings.isqrt();
        require(side > 0 && side * side == v.num_position_embeddings, || {
            invalid(format!(
                "{} position embeddings are no square",
                v.num_position_embeddings
            ))
        })?;
        // Each head's width is rotated whole: a quarter of it per axis and half.
        let heads = v.num_heads > 0
            && v.hidden_size > 0
            && v.hidden_size.is_multiple_of(v.num_heads)
            && (v.hidden_size / v.num_heads).is_multiple_of(4);
        require(heads, || {
            invalid(format!("{} over {} heads", v.hidden_size, v.num_heads))
        })?;
        require(v.depth > 0 && v.intermediate_size > 0, || {
            invalid("an empty vision encoder")
        })?;
        require(v.out_hidden_size == c.text_config.hidden_size, || {
            invalid(format!(
                "image embeddings of {} for a text model of {}",
                v.out_hidden_size, c.text_config.hidden_size
            ))
        })?;
        let image_token_id = (c.image_token_id).ok_or_else(|| invalid("no image_token_id"))?;
        Ok(VisionConfig {
            depth: v.depth,
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_heads: v.num_heads,
            position_side: side,
            out_hidden_size: v.out_hidden_size,
            image_token_id,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
}
