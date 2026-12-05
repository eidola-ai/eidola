//! Qwen4-35B-A3B configuration → a validated, typed model description.
//!
//! The checkpoint's `config.json` nests the text model under `text_config`
//! beside the vision tower and the FP8 quantisation block. Every key at every
//! level is read and an unknown key is refused; the two keys the released
//! config leaves to Transformers' defaults (`norm_topk_prob`, `seed`) take
//! those defaults. The per-layer table comes from `layer_types`
//! (`full_attention` and `indexed_attention` both name the sparse-attention
//! layer), and `full_attention_interval` must agree with it.

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::linear::QUANT_BLOCK;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfConfig {
    architectures: Vec<String>,
    model_type: String,
    #[allow(dead_code)]
    transformers_version: Option<String>,
    tie_word_embeddings: bool,
    #[allow(dead_code)]
    language_model_only: Option<bool>,
    image_token_id: Option<u32>,
    video_token_id: Option<u32>,
    #[allow(dead_code)]
    vision_start_token_id: Option<u32>,
    #[allow(dead_code)]
    vision_end_token_id: Option<u32>,
    quantization_config: HfQuant,
    text_config: HfText,
    #[allow(dead_code)]
    vision_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfQuant {
    quant_method: String,
    weight_per_tensor: bool,
    act_per_tensor: bool,
    activation_scheme: String,
    weight_block_size: Vec<usize>,
    /// The checkpoint's own tensors decide which weights are FP8 (the routed
    /// experts, with a `weight_scale_inv` sibling, and the n-gram table, with
    /// a `weight_scale`); the loader checks each tensor's dtype.
    #[allow(dead_code)]
    modules_to_not_convert: Vec<String>,
    modules_to_convert: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfRope {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: f64,
    mrope_section: Vec<usize>,
    mrope_interleaved: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfMtp {
    #[allow(dead_code)]
    hybrid: Option<bool>,
    layer_types: Vec<String>,
    mtp_use_hidden_state_from_layer: Option<usize>,
    num_hidden_layers: usize,
    rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct HfText {
    model_type: String,
    dtype: String,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    full_attention_interval: usize,
    hidden_act: String,
    rms_norm_eps: f64,
    tie_word_embeddings: bool,
    max_position_embeddings: usize,
    // Residual streams.
    hc_count: usize,
    hc_lowrank: usize,
    // Sparse attention and its indexer.
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    attention_bias: bool,
    attention_dropout: f64,
    partial_rotary_factor: Option<f64>,
    rope_parameters: HfRope,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    // Gated DeltaNet.
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    output_gate_type: String,
    mamba_ssm_dtype: String,
    // Mixture of experts.
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: Option<bool>,
    #[allow(dead_code)]
    output_router_logits: Option<bool>,
    #[allow(dead_code)]
    router_aux_loss_coef: Option<f64>,
    // Hashed n-gram embedding.
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: u64,
    make_ngram_vocab_size_divisible_by: u64,
    split_ngram_parts: usize,
    seed: Option<u64>,
    // Drafter.
    mtp: Option<HfMtp>,
    mtp_num_hidden_layers: usize,
    mtp_use_dedicated_embeddings: bool,
    // Read and unused by the forward.
    #[allow(dead_code)]
    initializer_range: Option<f64>,
    #[allow(dead_code)]
    use_cache: Option<bool>,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    #[allow(dead_code)]
    pad_token_id: Option<u32>,
}

/// What a layer's token mixer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet linear attention (`linear_attention`).
    DeltaNet,
    /// Sparse attention with its indexer (`full_attention` in the released
    /// config, `indexed_attention` in Transformers').
    Attention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSpec {
    /// Index of the layer in the checkpoint (`model.language_model.layers.{i}`).
    pub checkpoint_index: usize,
    pub kind: LayerKind,
    /// This layer starts with the hashed n-gram injection: its position in
    /// `ple_layer_ids` as listed (layer `i` carries it when `i + 1` is listed).
    pub ngram: Option<usize>,
}

/// Sparse attention's geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionSpec {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Leading dimensions of each head that RoPE rotates:
    /// `int(head_dim · partial_rotary_factor)`.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    /// `head_dim^-½`, rounded to f32.
    pub softmax_scale: f32,
}

impl AttentionSpec {
    /// Query heads per KV head; query head `h` reads KV head `h / group`.
    pub fn group(&self) -> usize {
        self.num_q_heads / self.num_kv_heads
    }
    /// Keys (or values) of one position: `kv_heads · head_dim`.
    pub fn kv_width(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// The indexer that selects which positions a sparse-attention query reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexerSpec {
    pub num_heads: usize,
    pub head_dim: usize,
    /// Consecutive positions compressed into one key.
    pub group: usize,
    /// Complete groups a query may select (`indexer_budget / group`).
    pub budget_groups: usize,
}

/// Gated DeltaNet's geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaNetSpec {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    /// Width of the causal depthwise convolution (taps, current token last).
    pub conv_kernel: usize,
}

impl DeltaNetSpec {
    pub fn key_dim(&self) -> usize {
        self.num_k_heads * self.k_head_dim
    }
    pub fn value_dim(&self) -> usize {
        self.num_v_heads * self.v_head_dim
    }
    /// Channels of the convolution: queries, keys, values.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// Value heads per key head; value head `h` reads key head `h / group`.
    pub fn group(&self) -> usize {
        self.num_v_heads / self.num_k_heads
    }
    /// f32 elements of one layer's recurrent state.
    pub fn state_len(&self) -> usize {
        self.num_v_heads * self.k_head_dim * self.v_head_dim
    }
}

/// The mixture of experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeSpec {
    pub num_experts: usize,
    pub top_k: usize,
    /// Width of a routed expert.
    pub intermediate: usize,
    /// Width of the shared expert.
    pub shared_intermediate: usize,
    /// Renormalise the chosen probabilities to sum to one.
    pub norm_topk_prob: bool,
}

/// The hashed n-gram embedding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramSpec {
    /// Tokens hashed together at most (2: bigrams only; 3: bigrams and trigrams).
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Width of the concatenated rows (`ple_embed_dim`).
    pub embed_dim: usize,
    /// Head sizes are the primes after `vocab_base - 1`.
    pub vocab_base: u64,
    /// The table's rows are padded to a multiple of this.
    pub divisible_by: u64,
    /// The checkpoint stores the table as this many row shards.
    pub split_parts: usize,
    pub seed: u64,
    /// Width of the injection's convolution (dilated by `ngram_size`).
    pub conv_kernel: usize,
    /// The token that resets the hash context, and the context before the
    /// sequence starts.
    pub reset_token: u32,
}

impl NgramSpec {
    /// Heads of one injection: `(ngram_size - 1) · heads_per_ngram`.
    pub fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    /// Width of one head's row.
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.heads()
    }
    /// Previous token ids the hash reads.
    pub fn context(&self) -> usize {
        self.ngram_size - 1
    }
    /// Past positions the injection's convolution reads:
    /// `(conv_kernel - 1) · ngram_size`.
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// A validated Qwen4 text model.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Residual streams (`hc_count`).
    pub streams: usize,
    /// Width of the residual mixer's bottleneck (`hc_lowrank`).
    pub mixer_rank: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    /// The layers this model runs, in order.
    pub layers: Vec<LayerSpec>,
    /// The checkpoint's layer count (layers may be truncated away).
    pub checkpoint_layers: usize,
    pub attention: AttentionSpec,
    pub indexer: IndexerSpec,
    pub deltanet: DeltaNetSpec,
    pub moe: MoeSpec,
    pub ngram: NgramSpec,
    /// MTP draft layers (`mtp.layers.{i}`), each of the sparse-attention kind.
    pub mtp_layers: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: u32,
    /// Token ids of the vision placeholders, embedded from their rows like any
    /// other id (vision is not served).
    pub vision_token_ids: Vec<u32>,
}

fn positive_f32(v: f64, name: &str) -> Result<f32> {
    let f = v as f32;
    if !(f.is_finite() && f > 0.0) {
        return Err(Error::InvalidConfig(format!(
            "{name} = {v} is not a positive finite f32"
        )));
    }
    Ok(f)
}

fn unsupported(what: impl Into<String>) -> Error {
    Error::UnsupportedConfig(what.into())
}

fn invalid(what: impl Into<String>) -> Error {
    Error::InvalidConfig(what.into())
}

fn require(cond: bool, err: impl FnOnce() -> Error) -> Result<()> {
    if cond { Ok(()) } else { Err(err()) }
}

fn layer_kind(name: &str) -> Result<LayerKind> {
    match name {
        "linear_attention" => Ok(LayerKind::DeltaNet),
        "full_attention" | "indexed_attention" => Ok(LayerKind::Attention),
        other => Err(unsupported(format!("layer type {other:?}"))),
    }
}

impl Qwen4Config {
    pub fn from_json_bytes(bytes: &[u8], what: &str) -> Result<Self> {
        let c: HfConfig = serde_json::from_slice(bytes).map_err(|e| Error::Json {
            what: what.to_string(),
            source: e,
        })?;
        Self::from_hf(c)
    }

    fn from_hf(c: HfConfig) -> Result<Self> {
        require(c.model_type == "qwen4_moe", || {
            unsupported(format!("model_type {:?}", c.model_type))
        })?;
        require(
            c.architectures == ["Qwen4MoeForConditionalGeneration"],
            || unsupported(format!("architectures {:?}", c.architectures)),
        )?;
        let q = &c.quantization_config;
        require(q.quant_method == "fp8", || {
            unsupported(format!("quant_method {:?}", q.quant_method))
        })?;
        require(!q.weight_per_tensor && !q.act_per_tensor, || {
            unsupported("per-tensor FP8 weight or activation scales")
        })?;
        require(q.activation_scheme == "dynamic", || {
            unsupported(format!("activation_scheme {:?}", q.activation_scheme))
        })?;
        require(q.weight_block_size == [QUANT_BLOCK, QUANT_BLOCK], || {
            unsupported(format!("weight_block_size {:?}", q.weight_block_size))
        })?;
        require(
            q.modules_to_convert == ["ple.ple_embedding.ngram_embedding"],
            || unsupported(format!("modules_to_convert {:?}", q.modules_to_convert)),
        )?;

        let t = &c.text_config;
        require(t.model_type == "qwen4_moe_text", || {
            unsupported(format!("text model_type {:?}", t.model_type))
        })?;
        require(t.dtype == "bfloat16", || {
            unsupported(format!("dtype {:?}", t.dtype))
        })?;
        require(!c.tie_word_embeddings && !t.tie_word_embeddings, || {
            unsupported("a head tied to the embedding")
        })?;
        require(t.hidden_act == "silu", || {
            unsupported(format!("hidden_act {:?}", t.hidden_act))
        })?;
        require(t.output_gate_type == "sigmoid", || {
            unsupported(format!("output_gate_type {:?}", t.output_gate_type))
        })?;
        require(!t.attention_bias, || unsupported("attention_bias"))?;
        require(t.attention_dropout == 0.0, || {
            unsupported(format!("attention_dropout {}", t.attention_dropout))
        })?;
        require(t.mamba_ssm_dtype == "float32", || {
            unsupported(format!("mamba_ssm_dtype {:?}", t.mamba_ssm_dtype))
        })?;
        require(!t.mtp_use_dedicated_embeddings, || {
            unsupported("MTP with its own embeddings")
        })?;
        require(
            t.vocab_size > 0 && (t.eos_token_id as usize) < t.vocab_size,
            || {
                invalid(format!(
                    "eos_token_id {} of a {}-token vocabulary",
                    t.eos_token_id, t.vocab_size
                ))
            },
        )?;

        let r = &t.rope_parameters;
        require(r.rope_type == "default", || {
            unsupported(format!("rope_type {:?}", r.rope_type))
        })?;
        require(r.mrope_interleaved, || {
            unsupported("non-interleaved M-RoPE")
        })?;
        require(
            t.partial_rotary_factor
                .is_none_or(|p| p == r.partial_rotary_factor),
            || {
                invalid(format!(
                    "partial_rotary_factor {:?} at the top level, {} in rope_parameters",
                    t.partial_rotary_factor, r.partial_rotary_factor
                ))
            },
        )?;
        positive_f32(r.rope_theta, "rope_theta")?;
        positive_f32(r.partial_rotary_factor, "partial_rotary_factor")?;
        require(r.partial_rotary_factor <= 1.0, || {
            invalid("partial_rotary_factor above 1")
        })?;
        // `int(head_dim * partial_rotary_factor)`, a truncation in double precision.
        let rotary_dim = (t.head_dim as f64 * r.partial_rotary_factor) as usize;
        require(rotary_dim > 0 && rotary_dim.is_multiple_of(2), || {
            invalid(format!("rotary width {rotary_dim}"))
        })?;
        // Text positions are equal in all three M-RoPE streams, so the sections
        // only have to tile the frequencies.
        require(
            r.mrope_section.len() == 3 && r.mrope_section.iter().sum::<usize>() * 2 == rotary_dim,
            || {
                invalid(format!(
                    "mrope_section {:?} does not tile {} frequencies",
                    r.mrope_section,
                    rotary_dim / 2
                ))
            },
        )?;

        require(t.num_hidden_layers > 0, || invalid("no layers"))?;
        require(t.num_hidden_layers == t.layer_types.len(), || {
            invalid(format!(
                "num_hidden_layers {} with {} layer_types",
                t.num_hidden_layers,
                t.layer_types.len()
            ))
        })?;
        let mut ple_ids = t.ple_layer_ids.clone();
        ple_ids.sort_unstable();
        ple_ids.dedup();
        require(
            ple_ids.len() == t.ple_layer_ids.len()
                && ple_ids.iter().all(|&i| i >= 1 && i <= t.num_hidden_layers),
            || invalid(format!("ple_layer_ids {:?}", t.ple_layer_ids)),
        )?;
        let mut layers = Vec::with_capacity(t.layer_types.len());
        for (i, kind) in t.layer_types.iter().enumerate() {
            let kind = layer_kind(kind)?;
            let by_interval =
                t.full_attention_interval > 0 && (i + 1).is_multiple_of(t.full_attention_interval);
            require((kind == LayerKind::Attention) == by_interval, || {
                invalid(format!(
                    "layer {i} is {kind:?}, full_attention_interval {} says otherwise",
                    t.full_attention_interval
                ))
            })?;
            layers.push(LayerSpec {
                checkpoint_index: i,
                kind,
                ngram: t.ple_layer_ids.iter().position(|&p| p == i + 1),
            });
        }

        let h = t.hidden_size;
        require(h > 0 && h.is_multiple_of(QUANT_BLOCK), || {
            unsupported(format!("hidden_size {h} is not whole 128-wide blocks"))
        })?;
        require(t.hc_count > 1 && t.hc_lowrank > 0, || {
            invalid(format!(
                "{} residual streams through rank {}",
                t.hc_count, t.hc_lowrank
            ))
        })?;

        require(
            t.num_attention_heads > 0
                && t.num_key_value_heads > 0
                && t.num_attention_heads.is_multiple_of(t.num_key_value_heads),
            || {
                invalid(format!(
                    "{} query heads over {} KV heads",
                    t.num_attention_heads, t.num_key_value_heads
                ))
            },
        )?;
        require(
            t.head_dim.is_multiple_of(2) && rotary_dim <= t.head_dim,
            || invalid(format!("head_dim {}", t.head_dim)),
        )?;
        let attention = AttentionSpec {
            num_q_heads: t.num_attention_heads,
            num_kv_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rotary_dim,
            rope_theta: r.rope_theta,
            softmax_scale: (t.head_dim as f64).powf(-0.5) as f32,
        };

        require(t.indexer_kv_heads == 1, || {
            unsupported(format!("{} indexer key heads", t.indexer_kv_heads))
        })?;
        require(
            t.indexer_n_heads > 0
                && t.indexer_head_dim >= rotary_dim
                && t.indexer_compress_ratio > 0
                && t.indexer_budget > 0
                && t.indexer_budget.is_multiple_of(t.indexer_compress_ratio),
            || {
                invalid(format!(
                    "indexer of {} heads of {}, budget {} in groups of {}",
                    t.indexer_n_heads,
                    t.indexer_head_dim,
                    t.indexer_budget,
                    t.indexer_compress_ratio
                ))
            },
        )?;
        let indexer = IndexerSpec {
            num_heads: t.indexer_n_heads,
            head_dim: t.indexer_head_dim,
            group: t.indexer_compress_ratio,
            budget_groups: t.indexer_budget / t.indexer_compress_ratio,
        };

        require(
            t.linear_num_key_heads > 0
                && t.linear_num_value_heads > 0
                && t.linear_num_value_heads
                    .is_multiple_of(t.linear_num_key_heads),
            || {
                invalid(format!(
                    "{} value heads over {} key heads",
                    t.linear_num_value_heads, t.linear_num_key_heads
                ))
            },
        )?;
        require(t.linear_conv_kernel_dim >= 1, || invalid("conv kernel 0"))?;
        require(
            t.linear_key_head_dim > 0 && t.linear_value_head_dim > 0,
            || invalid("DeltaNet head dim 0"),
        )?;
        let deltanet = DeltaNetSpec {
            num_k_heads: t.linear_num_key_heads,
            num_v_heads: t.linear_num_value_heads,
            k_head_dim: t.linear_key_head_dim,
            v_head_dim: t.linear_value_head_dim,
            conv_kernel: t.linear_conv_kernel_dim,
        };

        require(
            t.num_experts > 0
                && t.num_experts_per_tok > 0
                && t.num_experts_per_tok <= t.num_experts,
            || {
                invalid(format!(
                    "{} experts a token of {}",
                    t.num_experts_per_tok, t.num_experts
                ))
            },
        )?;
        // The routed experts are FP8 in 128 × 128 blocks.
        require(
            t.moe_intermediate_size > 0
                && t.moe_intermediate_size.is_multiple_of(QUANT_BLOCK)
                && t.shared_expert_intermediate_size > 0,
            || {
                unsupported(format!(
                    "expert widths {} and {}",
                    t.moe_intermediate_size, t.shared_expert_intermediate_size
                ))
            },
        )?;
        let moe = MoeSpec {
            num_experts: t.num_experts,
            top_k: t.num_experts_per_tok,
            intermediate: t.moe_intermediate_size,
            shared_intermediate: t.shared_expert_intermediate_size,
            norm_topk_prob: t.norm_topk_prob.unwrap_or(true),
        };

        let embed_dim = t.ple_embed_dim.unwrap_or(h);
        require(t.ngram_size >= 2 && t.heads_per_ngram > 0, || {
            invalid(format!(
                "n-grams of {} tokens, {} heads each",
                t.ngram_size, t.heads_per_ngram
            ))
        })?;
        let ngram = NgramSpec {
            ngram_size: t.ngram_size,
            heads_per_ngram: t.heads_per_ngram,
            embed_dim,
            vocab_base: t.ngram_vocab_size_base,
            divisible_by: t.make_ngram_vocab_size_divisible_by,
            split_parts: t.split_ngram_parts,
            seed: t.seed.unwrap_or(1234),
            conv_kernel: t.ple_conv_kernel_size,
            reset_token: t.eos_token_id,
        };
        require(
            embed_dim > 0
                && embed_dim.is_multiple_of(ngram.heads())
                && ngram.vocab_base >= 2
                && ngram.divisible_by > 0
                && ngram.split_parts > 0
                && ngram.conv_kernel >= 1,
            || invalid(format!("n-gram embedding {ngram:?}")),
        )?;

        let mtp_layers = t.mtp_num_hidden_layers;
        if let Some(m) = &t.mtp {
            require(m.num_hidden_layers == mtp_layers, || {
                invalid(format!(
                    "mtp.num_hidden_layers {} with mtp_num_hidden_layers {mtp_layers}",
                    m.num_hidden_layers
                ))
            })?;
            require(
                m.layer_types.len() == mtp_layers
                    && m.layer_types
                        .iter()
                        .all(|k| layer_kind(k).ok() == Some(LayerKind::Attention)),
                || unsupported(format!("MTP layer types {:?}", m.layer_types)),
            )?;
            require(m.rope_theta == r.rope_theta, || {
                unsupported(format!("MTP rope_theta {}", m.rope_theta))
            })?;
            require(m.mtp_use_hidden_state_from_layer.is_none(), || {
                unsupported("an MTP hidden state from an inner layer")
            })?;
        }

        let mut vision_token_ids: Vec<u32> = [c.image_token_id, c.video_token_id]
            .into_iter()
            .flatten()
            .collect();
        vision_token_ids.sort_unstable();

        Ok(Qwen4Config {
            vocab_size: t.vocab_size,
            hidden_size: h,
            streams: t.hc_count,
            mixer_rank: t.hc_lowrank,
            rms_norm_eps: positive_f32(t.rms_norm_eps, "rms_norm_eps")?,
            max_position_embeddings: t.max_position_embeddings,
            checkpoint_layers: layers.len(),
            layers,
            attention,
            indexer,
            deltanet,
            moe,
            ngram,
            mtp_layers,
            bos_token_id: t.bos_token_id,
            eos_token_id: t.eos_token_id,
            vision_token_ids,
        })
    }

    /// Keep only the first `n` layers. The n-gram injection of a layer kept
    /// stays; one past the cut goes with its layer.
    pub fn truncated(mut self, n: usize) -> Result<Self> {
        if n == 0 || n > self.layers.len() {
            return Err(Error::Input(format!(
                "a truncation to {n} of {} layers",
                self.layers.len()
            )));
        }
        self.layers.truncate(n);
        Ok(self)
    }

    /// The model without its MTP layers.
    pub fn without_mtp(mut self) -> Self {
        self.mtp_layers = 0;
        self
    }

    /// Width of the residual streams together: `streams · hidden_size`.
    pub fn stream_width(&self) -> usize {
        self.streams * self.hidden_size
    }
}
