//! Muse Glimmer 1.5 configuration → a validated, typed model description, and
//! the DFlash-2 drafter's.
//!
//! The checkpoint's `config.json` nests the text model under `text_config`
//! beside the vision tower and, in the NVFP4 release, ModelOpt's quantisation
//! block. Every key of the text model is read and an unknown key is refused.
//! The per-layer table comes from `layer_types`; `layer_rope_theta` must agree
//! with it: a global layer has no rotary position (θ is 0), a sliding layer
//! has the model's.

use std::collections::BTreeMap;

use serde::Deserialize;

use super::nvfp4::BLOCK;
use crate::error::{Error, Result, invalid, positive_f32, require, unsupported};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfConfig {
    architectures: Vec<String>,
    model_type: String,
    dtype: String,
    #[allow(dead_code)]
    transformers_version: Option<String>,
    image_token_id: u32,
    video_token_id: u32,
    text_config: HfText,
    quantization_config: Option<HfQuant>,
    // The vision tower and its projector are not read.
    #[allow(dead_code)]
    vision_config: Option<serde_json::Value>,
    #[allow(dead_code)]
    out_hidden_size: Option<usize>,
    #[allow(dead_code)]
    projector_hidden_size: Option<usize>,
    #[allow(dead_code)]
    projector_hidden_act: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfQuant {
    quant_method: String,
    quant_algo: String,
    /// `None`: the KV cache stays in BF16.
    kv_cache_quant_algo: Option<String>,
    #[allow(dead_code)]
    exclude_modules: Vec<String>,
    /// Per module, in a mixed-precision checkpoint.
    quantized_layers: Option<BTreeMap<String, HfQuantLayer>>,
    /// For every module, in a uniform one (the drafter's).
    group_size: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfQuantLayer {
    quant_algo: String,
    group_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfRope {
    rope_type: String,
    rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfText {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    hidden_activation: String,
    max_position_embeddings: usize,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    tie_word_embeddings: bool,
    rope_parameters: HfRope,
    attention_bias: bool,
    attention_dropout: f64,
    sliding_window: usize,
    layer_types: Vec<String>,
    layer_rope_theta: Vec<f64>,
    qk_scale_factor: f64,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    bos_token_id: u32,
    eos_token_id: u32,
    #[allow(dead_code)]
    pad_token_id: Option<u32>,
    #[allow(dead_code)]
    initializer_range: Option<f64>,
    #[allow(dead_code)]
    use_cache: Option<bool>,
}

/// How a layer attends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Every earlier position, no rotary position (`full_attention`).
    Global,
    /// The query's own position and the `window - 1` before it, with rotary
    /// position over the whole head (`sliding_attention`).
    Sliding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSpec {
    /// Index of the layer in the checkpoint (`model.language_model.layers.{i}`).
    pub checkpoint_index: usize,
    pub kind: LayerKind,
}

/// How a checkpoint stores its projections, embedding and head. Norms are
/// BF16 in both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Bf16,
    /// NVFP4 weights; the target's MLP inputs are NVFP4 too.
    Nvfp4,
}

/// The attention geometry of the model or its drafter.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionSpec {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    /// Positions a windowed query sees, its own included.
    pub window: usize,
    /// `head_dim^-½`, rounded to f32.
    pub softmax_scale: f32,
}

impl AttentionSpec {
    /// Query heads per KV head; query head `h` reads KV head `h / group`.
    pub fn group(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }
    pub fn q_width(&self) -> usize {
        self.num_q_heads * self.head_dim
    }
    /// Keys (or values) of one position: `kv_heads · head_dim`.
    pub fn kv_width(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    fn new(
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope: &HfRope,
        window: usize,
    ) -> Result<Self> {
        require(
            num_kv_heads > 0 && num_q_heads > 0 && num_q_heads.is_multiple_of(num_kv_heads),
            || {
                invalid(format!(
                    "{num_q_heads} query heads over {num_kv_heads} KV heads"
                ))
            },
        )?;
        require(head_dim > 0 && head_dim.is_multiple_of(2), || {
            invalid(format!("head_dim {head_dim}"))
        })?;
        require(rope.rope_type == "default", || {
            unsupported(format!("rope_type {:?}", rope.rope_type))
        })?;
        positive_f32(rope.rope_theta, "rope_theta")?;
        require(window > 0, || invalid("a window of 0 positions"))?;
        Ok(AttentionSpec {
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta: rope.rope_theta,
            window,
            softmax_scale: (head_dim as f64).powf(-0.5) as f32,
        })
    }
}

/// A validated Muse Glimmer 1.5 text model.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    /// The layers this model runs, in order.
    pub layers: Vec<LayerSpec>,
    /// The checkpoint's layer count (layers may be truncated away).
    pub checkpoint_layers: usize,
    pub attention: AttentionSpec,
    /// Every norm's but the two after a block's output.
    pub rms_norm_eps: f32,
    /// The two norms between a block's output and the residual.
    pub post_norm_eps: f32,
    /// Multiplies normed queries.
    pub qk_scale: f32,
    /// Multiplies the head's logits before the soft cap.
    pub output_multiplier: f32,
    /// `T` of the logits' `T · tanh(l / T)`.
    pub logit_cap: f32,
    pub format: WeightFormat,
    pub bos_token_id: u32,
    /// The configuration's own; `generation_config.json` lists every id that
    /// ends a reply.
    pub eos_token_id: u32,
    /// The image and video placeholders, embedded as token 0 when no image is
    /// given (vision is not served).
    pub vision_token_ids: [u32; 2],
}

fn parse<T: serde::de::DeserializeOwned>(bytes: &[u8], what: &str) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|e| Error::Json {
        what: what.to_string(),
        source: e,
    })
}

fn check_modelopt(q: &HfQuant, algo: &str) -> Result<()> {
    require(q.quant_method == "modelopt" && q.quant_algo == algo, || {
        unsupported(format!(
            "quantisation {:?} {:?}, not modelopt {algo:?}",
            q.quant_method, q.quant_algo
        ))
    })?;
    require(q.kv_cache_quant_algo.is_none(), || {
        unsupported(format!("a {:?} KV cache", q.kv_cache_quant_algo))
    })
}

/// Every module of the text model the NVFP4 release quantises, with its
/// algorithm.
fn quantised_modules(layers: usize) -> impl Iterator<Item = (String, &'static str)> {
    const LAYER: [(&str, &str); 8] = [
        ("self_attn.q_proj", "W4A16_NVFP4"),
        ("self_attn.k_proj", "W4A16_NVFP4"),
        ("self_attn.v_proj", "W4A16_NVFP4"),
        ("self_attn.gate_proj", "W4A16_NVFP4"),
        ("self_attn.o_proj", "W4A16_NVFP4"),
        ("mlp.gate_proj", "NVFP4"),
        ("mlp.up_proj", "NVFP4"),
        ("mlp.down_proj", "NVFP4"),
    ];
    (0..layers)
        .flat_map(|l| {
            LAYER.map(|(name, algo)| (format!("model.language_model.layers.{l}.{name}"), algo))
        })
        .chain(
            ["model.language_model.embed_tokens", "lm_head"]
                .map(|name| (name.to_string(), "W4A16_NVFP4")),
        )
}

fn target_format(q: Option<&HfQuant>, layers: usize) -> Result<WeightFormat> {
    let Some(q) = q else {
        return Ok(WeightFormat::Bf16);
    };
    check_modelopt(q, "MIXED_PRECISION")?;
    let empty = BTreeMap::new();
    let listed = q.quantized_layers.as_ref().unwrap_or(&empty);
    let mut expected = 0;
    for (name, algo) in quantised_modules(layers) {
        expected += 1;
        require(
            listed
                .get(&name)
                .is_some_and(|l| l.quant_algo == algo && l.group_size == BLOCK),
            || unsupported(format!("{name} is {:?}, not {algo}", listed.get(&name))),
        )?;
    }
    let text = listed.keys().filter(|n| !n.starts_with("model.vision_"));
    require(text.count() == expected, || {
        unsupported("a quantised text module this forward does not know")
    })?;
    Ok(WeightFormat::Nvfp4)
}

impl MuseConfig {
    pub fn from_json_bytes(bytes: &[u8], what: &str) -> Result<Self> {
        Self::from_hf(parse(bytes, what)?)
    }

    fn from_hf(c: HfConfig) -> Result<Self> {
        let t = &c.text_config;
        require(
            c.model_type == "muse_glimmer"
                && t.model_type == "muse_glimmer_text"
                && c.architectures == ["MuseGlimmerForConditionalGeneration"],
            || {
                unsupported(format!(
                    "model_type {:?} / {:?}, architectures {:?}",
                    c.model_type, t.model_type, c.architectures
                ))
            },
        )?;
        require(c.dtype == "bfloat16", || {
            unsupported(format!("dtype {:?}", c.dtype))
        })?;
        require(t.hidden_activation == "silu", || {
            unsupported(format!("hidden_activation {:?}", t.hidden_activation))
        })?;
        require(
            !t.attention_bias && !t.tie_word_embeddings && t.attention_dropout == 0.0,
            || unsupported("attention biases, dropout or a tied head"),
        )?;
        require(
            t.vocab_size > 0 && t.hidden_size > 0 && t.intermediate_size > 0,
            || invalid("an empty dimension"),
        )?;
        let n = t.num_hidden_layers;
        require(
            n > 0 && t.layer_types.len() == n && t.layer_rope_theta.len() == n,
            || {
                invalid(format!(
                    "{n} layers with {} types and {} rope thetas",
                    t.layer_types.len(),
                    t.layer_rope_theta.len()
                ))
            },
        )?;
        let layers = t
            .layer_types
            .iter()
            .zip(&t.layer_rope_theta)
            .enumerate()
            .map(|(i, (kind, &theta))| {
                let (kind, want) = match kind.as_str() {
                    "full_attention" => (LayerKind::Global, 0.0),
                    "sliding_attention" => (LayerKind::Sliding, t.rope_parameters.rope_theta),
                    other => return Err(unsupported(format!("layer type {other:?}"))),
                };
                require(theta == want, || {
                    unsupported(format!("layer {i}: {kind:?} with rope theta {theta}"))
                })?;
                Ok(LayerSpec {
                    checkpoint_index: i,
                    kind,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        require(t.max_position_embeddings > 0, || invalid("no positions"))?;
        for id in [
            c.image_token_id,
            c.video_token_id,
            t.bos_token_id,
            t.eos_token_id,
        ] {
            require((id as usize) < t.vocab_size, || {
                invalid(format!("token {id} is outside the vocabulary"))
            })?;
        }
        Ok(MuseConfig {
            vocab_size: t.vocab_size,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            max_position_embeddings: t.max_position_embeddings,
            layers,
            checkpoint_layers: n,
            attention: AttentionSpec::new(
                t.num_attention_heads,
                t.num_key_value_heads,
                t.head_dim,
                &t.rope_parameters,
                t.sliding_window,
            )?,
            rms_norm_eps: positive_f32(t.rms_norm_eps, "rms_norm_eps")?,
            post_norm_eps: positive_f32(t.post_norm_eps, "post_norm_eps")?,
            qk_scale: positive_f32(t.qk_scale_factor, "qk_scale_factor")?,
            output_multiplier: positive_f32(t.output_multiplier, "output_multiplier")?,
            logit_cap: positive_f32(t.final_logit_softcapping, "final_logit_softcapping")?,
            format: target_format(c.quantization_config.as_ref(), n)?,
            bos_token_id: t.bos_token_id,
            eos_token_id: t.eos_token_id,
            vision_token_ids: [c.image_token_id, c.video_token_id],
        })
    }

    /// The first `layers` layers only (then the final norm and the head).
    pub fn truncated(mut self, layers: usize) -> Result<Self> {
        require(layers > 0 && layers <= self.layers.len(), || {
            invalid(format!("{layers} of {} layers", self.layers.len()))
        })?;
        self.layers.truncate(layers);
        Ok(self)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfDflash {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfDrafter {
    architectures: Vec<String>,
    model_type: String,
    dtype: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    hidden_act: String,
    rms_norm_eps: f64,
    rope_parameters: HfRope,
    attention_bias: bool,
    is_causal: bool,
    use_sliding_window: bool,
    sliding_window: usize,
    layer_types: Vec<String>,
    dflash_config: HfDflash,
    num_target_layers: usize,
    quantization_config: Option<HfQuant>,
    #[allow(dead_code)]
    max_window_layers: Option<usize>,
    #[allow(dead_code)]
    max_position_embeddings: Option<usize>,
    // The drafter has no embedding or head of its own.
    #[allow(dead_code)]
    tie_word_embeddings: Option<bool>,
    #[allow(dead_code)]
    transformers_version: Option<String>,
    #[allow(dead_code)]
    bos_token_id: Option<u32>,
    #[allow(dead_code)]
    eos_token_id: Option<Vec<u32>>,
    #[allow(dead_code)]
    pad_token_id: Option<u32>,
    #[allow(dead_code)]
    use_cache: Option<bool>,
}

/// A validated DFlash-2 drafter.
#[derive(Debug, Clone, PartialEq)]
pub struct DrafterConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    /// Every layer is windowed, with rotary position; the rows of a block
    /// attend to one another in both directions.
    pub attention: AttentionSpec,
    pub rms_norm_eps: f32,
    /// Rows of a block at most: the anchor and `block_size - 1` drafts.
    pub block_size: usize,
    pub mask_token_id: u32,
    /// The target layers whose output streams the context is made from, in
    /// the order they are concatenated.
    pub target_layers: Vec<usize>,
    pub num_target_layers: usize,
    /// Rows a block's convolution reads: its own and the ones before.
    pub conv_taps: usize,
    /// Channels that share a predicted coefficient.
    pub conv_group: usize,
    pub selector_rank: usize,
    /// Candidates kept a row.
    pub top_k: usize,
    pub format: WeightFormat,
}

impl DrafterConfig {
    pub fn from_json_bytes(bytes: &[u8], what: &str) -> Result<Self> {
        Self::from_hf(parse(bytes, what)?)
    }

    fn from_hf(c: HfDrafter) -> Result<Self> {
        let d = &c.dflash_config;
        require(
            c.architectures == ["DFlash2DraftModel"] && c.model_type == "qwen3",
            || unsupported(format!("drafter {:?} {:?}", c.architectures, c.model_type)),
        )?;
        require(
            c.dtype == "bfloat16" && c.hidden_act == "silu" && !c.attention_bias,
            || unsupported("a drafter dtype, activation or attention bias"),
        )?;
        require(
            !c.is_causal
                && c.use_sliding_window
                && c.layer_types.len() == c.num_hidden_layers
                && c.layer_types.iter().all(|t| t == "sliding_attention"),
            || unsupported("a drafter layer that is causal or not windowed"),
        )?;
        require(
            c.num_hidden_layers > 0 && c.hidden_size > 0 && c.intermediate_size > 0,
            || invalid("a drafter dimension of zero"),
        )?;
        require(
            d.conv_kernel_size > 0
                && d.conv_group_size > 0
                && c.hidden_size.is_multiple_of(d.conv_group_size),
            || invalid("the drafter's convolution"),
        )?;
        require(d.block_size > 1 && d.block_size <= c.sliding_window, || {
            invalid(format!("a block of {} rows", d.block_size))
        })?;
        require(
            d.selector_rank > 0 && d.selector_top_k > 0 && d.selector_top_k <= c.vocab_size,
            || invalid("the drafter's candidate selector"),
        )?;
        require(
            !d.target_layer_ids.is_empty()
                && d.target_layer_ids.iter().all(|&l| l < c.num_target_layers),
            || invalid(format!("target layers {:?}", d.target_layer_ids)),
        )?;
        require((d.mask_token_id as usize) < c.vocab_size, || {
            invalid("the mask token is outside the vocabulary")
        })?;
        let format = match &c.quantization_config {
            None => WeightFormat::Bf16,
            Some(q) => {
                check_modelopt(q, "W4A16_NVFP4")?;
                require(
                    q.group_size == Some(BLOCK) && q.quantized_layers.is_none(),
                    || unsupported("the drafter's quantisation groups"),
                )?;
                WeightFormat::Nvfp4
            }
        };
        Ok(DrafterConfig {
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            intermediate_size: c.intermediate_size,
            layers: c.num_hidden_layers,
            attention: AttentionSpec::new(
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim,
                &c.rope_parameters,
                c.sliding_window,
            )?,
            rms_norm_eps: positive_f32(c.rms_norm_eps, "rms_norm_eps")?,
            block_size: d.block_size,
            mask_token_id: d.mask_token_id,
            target_layers: d.target_layer_ids.clone(),
            num_target_layers: c.num_target_layers,
            conv_taps: d.conv_kernel_size,
            conv_group: d.conv_group_size,
            selector_rank: d.selector_rank,
            top_k: d.selector_top_k,
            format,
        })
    }

    /// Refuse a target this drafter was not made for: it reads that target's
    /// streams, embedding and head.
    pub fn check_target(&self, target: &MuseConfig) -> Result<()> {
        require(
            self.vocab_size == target.vocab_size
                && self.hidden_size == target.hidden_size
                && self.num_target_layers == target.layers.len(),
            || {
                invalid(format!(
                    "a drafter for {} layers of {} and {} tokens",
                    self.num_target_layers, self.hidden_size, self.vocab_size
                ))
            },
        )
    }
}
