//! Checkpoint tensors → the Muse reference weights and the drafter's.
//!
//! Projections, the embedding and the head stay in the memory-mapped
//! checkpoint, in the format the configuration states, and are decoded as
//! products read them; norms, convolution kernels and scales are decoded at
//! load. The vision tower is never read.

use std::sync::Arc;

use super::config::{DrafterConfig, LayerKind, MuseConfig, WeightFormat};
use super::nvfp4::{Linear, Nvfp4Matrix};
use crate::error::{Error, Result};
use crate::linear::Bf16Matrix;
use crate::safetensors::{Dtype, WeightSet};

const PREFIX: &str = "model.language_model";

pub struct AttentionWeights {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    /// The output gate, before the sigmoid.
    pub gate_proj: Linear,
    pub o_proj: Linear,
}

pub struct MlpWeights {
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

/// The four norms are zero-centred and held as `1 + w`.
pub struct LayerWeights {
    pub kind: LayerKind,
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub pre_feedforward_norm: Vec<f32>,
    pub post_feedforward_norm: Vec<f32>,
    pub attention: AttentionWeights,
    pub mlp: MlpWeights,
}

pub struct MuseWeights {
    pub config: MuseConfig,
    pub store: Arc<WeightSet>,
    pub embed: Linear,
    pub head: Linear,
    pub layers: Vec<LayerWeights>,
    /// The final norm's plain weight, not zero-centred.
    pub norm: Vec<f32>,
}

/// A small BF16 tensor in f32.
fn small(store: &WeightSet, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = store.get(name)?;
    t.expect(name, Dtype::Bf16, shape)?;
    let v = t.to_f32(name)?;
    if let Some(bad) = v.iter().find(|x| !x.is_finite()) {
        return Err(Error::layout(name, format!("value {bad} is not finite")));
    }
    Ok(v)
}

/// Opens projections in one stored format.
struct Opener<'a> {
    store: &'a Arc<WeightSet>,
    format: WeightFormat,
}

impl Opener<'_> {
    fn open(&self, name: &str, rows: usize, cols: usize, fp4_inputs: bool) -> Result<Linear> {
        Ok(match self.format {
            WeightFormat::Bf16 => Linear::Bf16(Bf16Matrix::open(
                self.store,
                &format!("{name}.weight"),
                rows,
                cols,
            )?),
            WeightFormat::Nvfp4 => {
                Linear::Nvfp4(Nvfp4Matrix::open(self.store, name, rows, cols, fp4_inputs)?)
            }
        })
    }

    fn mlp(&self, p: &str, hidden: usize, inner: usize, fp4_inputs: bool) -> Result<MlpWeights> {
        let open = |n: &str, rows, cols| self.open(&format!("{p}.{n}"), rows, cols, fp4_inputs);
        Ok(MlpWeights {
            gate_proj: open("gate_proj", inner, hidden)?,
            up_proj: open("up_proj", inner, hidden)?,
            down_proj: open("down_proj", hidden, inner)?,
        })
    }
}

impl MuseWeights {
    pub fn load(store: Arc<WeightSet>, config: MuseConfig) -> Result<Self> {
        let (c, h) = (&config, config.hidden_size);
        let (q, kv) = (c.attention.q_width(), c.attention.kv_width());
        let open = Opener {
            store: &store,
            format: c.format,
        };
        let layers = c
            .layers
            .iter()
            .map(|l| {
                let p = format!("{PREFIX}.layers.{}", l.checkpoint_index);
                let norm = |n: &str| -> Result<Vec<f32>> {
                    let mut w = small(&store, &format!("{p}.{n}_layernorm.weight"), &[h])?;
                    w.iter_mut().for_each(|w| *w += 1.0);
                    Ok(w)
                };
                let proj = |n: &str, rows, cols| {
                    open.open(&format!("{p}.self_attn.{n}"), rows, cols, false)
                };
                Ok(LayerWeights {
                    kind: l.kind,
                    input_norm: norm("input")?,
                    post_attention_norm: norm("post_attention")?,
                    pre_feedforward_norm: norm("pre_feedforward")?,
                    post_feedforward_norm: norm("post_feedforward")?,
                    attention: AttentionWeights {
                        q_proj: proj("q_proj", q, h)?,
                        k_proj: proj("k_proj", kv, h)?,
                        v_proj: proj("v_proj", kv, h)?,
                        gate_proj: proj("gate_proj", q, h)?,
                        o_proj: proj("o_proj", h, q)?,
                    },
                    mlp: open.mlp(&format!("{p}.mlp"), h, c.intermediate_size, true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(MuseWeights {
            embed: open.open(&format!("{PREFIX}.embed_tokens"), c.vocab_size, h, false)?,
            head: open.open("lm_head", c.vocab_size, h, false)?,
            norm: small(&store, &format!("{PREFIX}.norm.weight"), &[h])?,
            layers,
            config,
            store,
        })
    }
}

/// One of a drafter layer's two convolutions, applied on both sides of the
/// block it wraps.
pub struct ConvWeights {
    /// `[2 sides, taps, hidden]`.
    pub base: Vec<f32>,
    /// `[2 sides · taps · groups, hidden]`: the coefficients each row adds.
    pub projection: Bf16Matrix,
}

/// The drafter's norms are plain RMSNorms.
pub struct DrafterLayerWeights {
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub mlp: MlpWeights,
    pub attention_conv: ConvWeights,
    pub mlp_conv: ConvWeights,
}

pub struct DrafterWeights {
    pub config: DrafterConfig,
    pub store: Arc<WeightSet>,
    /// `[hidden, target layers · hidden]`.
    pub fc: Linear,
    pub hidden_norm: Vec<f32>,
    pub layers: Vec<DrafterLayerWeights>,
    pub norm: Vec<f32>,
    /// `[rank, hidden]`.
    pub selector_projection: Bf16Matrix,
    /// `[vocab, rank]`.
    pub predecessor: Bf16Matrix,
    pub successor: Bf16Matrix,
}

impl DrafterWeights {
    pub fn load(store: Arc<WeightSet>, config: DrafterConfig) -> Result<Self> {
        let (c, h) = (&config, config.hidden_size);
        let a = &c.attention;
        let open = Opener {
            store: &store,
            format: c.format,
        };
        let norm = |name: String, n: usize| small(&store, &format!("{name}.weight"), &[n]);
        let bf16 = |name: &str, rows, cols| Bf16Matrix::open(&store, name, rows, cols);
        let coefficients = 2 * c.conv_taps * (h / c.conv_group);
        let conv = |name: String| -> Result<ConvWeights> {
            Ok(ConvWeights {
                base: small(&store, &format!("{name}.base_kernel"), &[2, c.conv_taps, h])?,
                projection: bf16(&format!("{name}.kernel_projection.weight"), coefficients, h)?,
            })
        };
        let layers = (0..c.layers)
            .map(|l| {
                let p = format!("layers.{l}");
                let proj = |n: &str, rows, cols| {
                    open.open(&format!("{p}.self_attn.{n}"), rows, cols, false)
                };
                Ok(DrafterLayerWeights {
                    input_norm: norm(format!("{p}.input_layernorm"), h)?,
                    post_attention_norm: norm(format!("{p}.post_attention_layernorm"), h)?,
                    q_proj: proj("q_proj", a.q_width(), h)?,
                    k_proj: proj("k_proj", a.kv_width(), h)?,
                    v_proj: proj("v_proj", a.kv_width(), h)?,
                    o_proj: proj("o_proj", h, a.q_width())?,
                    q_norm: norm(format!("{p}.self_attn.q_norm"), a.head_dim)?,
                    k_norm: norm(format!("{p}.self_attn.k_norm"), a.head_dim)?,
                    mlp: open.mlp(&format!("{p}.mlp"), h, c.intermediate_size, false)?,
                    attention_conv: conv(format!("{p}.attention_conv"))?,
                    mlp_conv: conv(format!("{p}.mlp_conv"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (v, r) = (c.vocab_size, c.selector_rank);
        let selector = "candidate_selector";
        Ok(DrafterWeights {
            fc: open.open("fc", h, h * c.target_layers.len(), false)?,
            hidden_norm: norm("hidden_norm".into(), h)?,
            norm: norm("norm".into(), h)?,
            selector_projection: bf16(&format!("{selector}.hidden_projection.weight"), r, h)?,
            predecessor: bf16(&format!("{selector}.predecessor_codebook"), v, r)?,
            successor: bf16(&format!("{selector}.successor_codebook"), v, r)?,
            layers,
            config,
            store,
        })
    }
}
