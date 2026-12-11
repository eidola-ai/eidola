//! Checkpoint tensors → the Qwen4 reference weights.
//!
//! The routed experts are FP8 E4M3 with an F32 scale per 128 × 128 block
//! (`weight_scale_inv`); the n-gram table is FP8 E4M3 in row shards with one
//! BF16 scale; everything else is BF16. Large weights (every projection, the
//! embedding, the head, the experts, the n-gram table) stay in the
//! memory-mapped checkpoint and are decoded as products read them; norm
//! weights, the convolutions, the gates' small tensors and every scale are
//! decoded at load. The vision tower is never read.
//!
//! The n-gram metadata the checkpoint stores (the hash multipliers, the head
//! sizes and offsets) is checked against its recomputation from the
//! configuration ([`super::ngram`]).

use std::sync::Arc;

use super::attention::AttentionWeights;
use super::config::{LayerKind, NgramSpec, Qwen4Config};
use super::deltanet::DeltaNetWeights;
use super::mixer::MixerWeights;
use super::moe::{ExpertWeights, MoeWeights};
use super::ngram::{TableLayout, layer_multipliers, table_layout};
use crate::error::{Error, Result};
use crate::linear::{Bf16Matrix, Fp8Linear, Stored};
use crate::numeric::{bf16_to_f32, fp8_e4m3_to_f32};
use crate::rounding::bf16_round;
use crate::safetensors::{Dtype, WeightSet};
use crate::tensor::Matrix;

const PREFIX: &str = "model.language_model";

/// The FP8 n-gram table: its row shards and its one scale.
pub struct NgramTable {
    pub shards: Vec<Stored>,
    pub shard_rows: usize,
    pub head_dim: usize,
    pub scale: f32,
}

impl NgramTable {
    /// Row `r`, `bf16(code · scale)`, into `out`.
    pub fn row_into(&self, r: u64, out: &mut [f32]) {
        let (s, i) = (r as usize / self.shard_rows, r as usize % self.shard_rows);
        let bytes = &self.shards[s].bytes()[i * self.head_dim..(i + 1) * self.head_dim];
        for (o, &b) in out.iter_mut().zip(bytes) {
            *o = bf16_round(fp8_e4m3_to_f32(b) * self.scale);
        }
    }
}

/// One n-gram injection's weights.
pub struct NgramWeights {
    pub table: NgramTable,
    pub layout: TableLayout,
    pub multipliers: Vec<u64>,
    /// `[streams · hidden, embed_dim]`.
    pub key_proj: Bf16Matrix,
    /// `[hidden, embed_dim]`.
    pub value_proj: Bf16Matrix,
    /// `1 + w`, `streams · hidden` each.
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `[streams · hidden, conv_kernel]`.
    pub conv: Vec<f32>,
}

pub enum BlockWeights {
    DeltaNet(DeltaNetWeights),
    Attention(AttentionWeights),
}

pub struct LayerWeights {
    pub ngram: Option<NgramWeights>,
    pub attn_mixer: MixerWeights,
    pub block: BlockWeights,
    pub mlp_mixer: MixerWeights,
    pub moe: MoeWeights,
}

pub struct MtpWeights {
    /// `1 + w`, `hidden`.
    pub pre_fc_norm_embedding: Vec<f32>,
    /// `1 + w`, `streams · hidden`, one norm over all of it.
    pub pre_fc_norm_hidden: Vec<f32>,
    pub fc_embedding: Bf16Matrix,
    /// Applied to each stream.
    pub fc_hidden: Bf16Matrix,
    pub layer: LayerWeights,
    pub final_mixer: MixerWeights,
}

pub struct Qwen4Weights {
    pub config: Qwen4Config,
    pub store: Arc<WeightSet>,
    pub embed: Bf16Matrix,
    pub head: Bf16Matrix,
    pub final_mixer: MixerWeights,
    pub layers: Vec<LayerWeights>,
    pub mtp: Vec<MtpWeights>,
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

/// A zero-centred norm's effective weight `1 + w`.
fn zc_norm(store: &WeightSet, name: &str, n: usize) -> Result<Vec<f32>> {
    Ok(small(store, name, &[n])?
        .into_iter()
        .map(|w| 1.0 + w)
        .collect())
}

fn bf16(store: &Arc<WeightSet>, name: &str, rows: usize, cols: usize) -> Result<Bf16Matrix> {
    Bf16Matrix::open(store, &format!("{name}.weight"), rows, cols)
}

fn dense(store: &WeightSet, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    Ok(Matrix::from_vec(
        rows,
        cols,
        small(store, &format!("{name}.weight"), &[rows, cols])?,
    ))
}

fn mixer(store: &Arc<WeightSet>, p: &str, c: &Qwen4Config, inject: bool) -> Result<MixerWeights> {
    let w = c.stream_width();
    Ok(MixerWeights {
        norm: zc_norm(store, &format!("{p}.hc_norm.weight"), w)?,
        down: bf16(
            store,
            &format!("{p}.input_mix_weight_down"),
            c.mixer_rank,
            w,
        )?,
        up: bf16(store, &format!("{p}.input_mix_weight_up"), w, c.mixer_rank)?,
        inject: if inject {
            Some(dense(
                store,
                &format!("{p}.block_inject_weight"),
                c.streams,
                w,
            )?)
        } else {
            if store.contains(&format!("{p}.block_inject_weight.weight")) {
                return Err(Error::layout(p, "the last mixer has an injection weight"));
            }
            None
        },
    })
}

fn moe(store: &Arc<WeightSet>, p: &str, c: &Qwen4Config) -> Result<MoeWeights> {
    let (h, m) = (c.hidden_size, &c.moe);
    let p = format!("{p}.mlp");
    let fp8 = |name: &str, rows, cols| Fp8Linear::open_scaled(store, name, rows, cols, Dtype::F32);
    let mut experts = Vec::with_capacity(m.num_experts);
    for e in 0..m.num_experts {
        let q = format!("{p}.experts.{e}");
        experts.push(ExpertWeights {
            gate: fp8(&format!("{q}.gate_proj"), m.intermediate, h)?,
            up: fp8(&format!("{q}.up_proj"), m.intermediate, h)?,
            down: fp8(&format!("{q}.down_proj"), h, m.intermediate)?,
        });
    }
    let s = m.shared_intermediate;
    Ok(MoeWeights {
        router: bf16(store, &format!("{p}.gate"), m.num_experts, h)?,
        experts,
        shared_gate: bf16(store, &format!("{p}.shared_expert.gate_proj"), s, h)?,
        shared_up: bf16(store, &format!("{p}.shared_expert.up_proj"), s, h)?,
        shared_down: bf16(store, &format!("{p}.shared_expert.down_proj"), h, s)?,
        shared_expert_gate: dense(store, &format!("{p}.shared_expert_gate"), 1, h)?,
    })
}

fn deltanet(store: &Arc<WeightSet>, p: &str, c: &Qwen4Config) -> Result<DeltaNetWeights> {
    let (d, h) = (&c.deltanet, c.hidden_size);
    let p = format!("{p}.linear_attn");
    let nv = d.num_v_heads;
    Ok(DeltaNetWeights {
        in_proj_qkv: bf16(store, &format!("{p}.in_proj_qkv"), d.conv_dim(), h)?,
        in_proj_z: bf16(store, &format!("{p}.in_proj_z"), d.value_dim(), h)?,
        in_proj_b: dense(store, &format!("{p}.in_proj_b"), nv, h)?,
        in_proj_a: dense(store, &format!("{p}.in_proj_a"), nv, h)?,
        conv: small(
            store,
            &format!("{p}.conv1d.weight"),
            &[d.conv_dim(), 1, d.conv_kernel],
        )?,
        a_log: small(store, &format!("{p}.A_log"), &[nv])?,
        dt_bias: small(store, &format!("{p}.dt_bias"), &[nv])?,
        norm: small(store, &format!("{p}.norm.weight"), &[d.v_head_dim])?,
        out_proj: bf16(store, &format!("{p}.out_proj"), h, d.value_dim())?,
    })
}

fn attention(store: &Arc<WeightSet>, p: &str, c: &Qwen4Config) -> Result<AttentionWeights> {
    let (a, ix, h) = (&c.attention, &c.indexer, c.hidden_size);
    let p = format!("{p}.self_attn");
    let (d, nq, nkv) = (a.head_dim, a.num_q_heads, a.num_kv_heads);
    Ok(AttentionWeights {
        q_proj: bf16(store, &format!("{p}.q_proj"), 2 * nq * d, h)?,
        k_proj: bf16(store, &format!("{p}.k_proj"), nkv * d, h)?,
        v_proj: bf16(store, &format!("{p}.v_proj"), nkv * d, h)?,
        o_proj: bf16(store, &format!("{p}.o_proj"), h, nq * d)?,
        q_norm: zc_norm(store, &format!("{p}.q_norm.weight"), d)?,
        k_norm: zc_norm(store, &format!("{p}.k_norm.weight"), d)?,
        index_qk_proj: bf16(
            store,
            &format!("{p}.indexer.index_qk_proj"),
            (ix.num_heads + 1) * ix.head_dim,
            h,
        )?,
        index_q_norm: zc_norm(
            store,
            &format!("{p}.indexer.q_layernorm.weight"),
            ix.head_dim,
        )?,
        index_k_norm: zc_norm(
            store,
            &format!("{p}.indexer.k_layernorm.weight"),
            ix.head_dim,
        )?,
    })
}

fn i64s(store: &WeightSet, name: &str, n: usize) -> Result<Vec<i64>> {
    let t = store.get(name)?;
    t.expect(name, Dtype::I64, &[n])?;
    t.to_i64(name)
}

fn ngram(
    store: &Arc<WeightSet>,
    p: &str,
    index: usize,
    spec: &NgramSpec,
    c: &Qwen4Config,
) -> Result<NgramWeights> {
    let p = format!("{p}.ple");
    let e = format!("{p}.ple_embedding");
    let heads = spec.heads();
    let layout = table_layout(spec, index);
    let multipliers = layer_multipliers(c.vocab_size, spec.ngram_size, index, spec.seed);
    let stored_mult = i64s(store, &format!("{e}.layer_multipliers"), spec.ngram_size)?;
    let stored_sizes = i64s(store, &format!("{e}.ngram_heads_vocab_sizes"), heads)?;
    let stored_offsets = i64s(store, &format!("{e}.ngram_heads_offsets"), heads)?;
    let as_i64 = |v: &[u64]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
    if stored_mult != as_i64(&multipliers)
        || stored_sizes != as_i64(&layout.sizes)
        || stored_offsets != as_i64(&layout.offsets)
    {
        return Err(Error::layout(
            &e,
            "the stored hash multipliers or head sizes differ from the configuration's",
        ));
    }
    let parts = spec.split_parts as u64;
    if !layout.padded_rows.is_multiple_of(parts) {
        return Err(Error::layout(
            &e,
            format!(
                "{} rows do not split into {parts} shards",
                layout.padded_rows
            ),
        ));
    }
    let shard_rows = (layout.padded_rows / parts) as usize;
    let hd = spec.head_dim();
    let shards = (0..spec.split_parts)
        .map(|s| {
            Stored::mapped(
                store,
                &format!("{e}.ngram_embedding.shard_{s}.weight"),
                Dtype::F8E4M3,
                &[shard_rows, hd],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let sname = format!("{e}.ngram_embedding.weight_scale");
    let st = store.get(&sname)?;
    st.expect(&sname, Dtype::Bf16, &[1])?;
    let scale = bf16_to_f32(u16::from_le_bytes([st.data[0], st.data[1]]));
    if !scale.is_finite() {
        return Err(Error::layout(
            &sname,
            format!("scale {scale} is not finite"),
        ));
    }
    let (w, h) = (c.stream_width(), c.hidden_size);
    Ok(NgramWeights {
        table: NgramTable {
            shards,
            shard_rows,
            head_dim: hd,
            scale,
        },
        layout,
        multipliers,
        key_proj: bf16(store, &format!("{p}.key_proj"), w, spec.embed_dim)?,
        value_proj: bf16(store, &format!("{p}.value_proj"), h, spec.embed_dim)?,
        norm_key: zc_norm(store, &format!("{p}.norm_key.weight"), w)?,
        norm_query: zc_norm(store, &format!("{p}.norm_query.weight"), w)?,
        norm_conv: zc_norm(store, &format!("{p}.norm_conv.weight"), w)?,
        conv: small(
            store,
            &format!("{p}.conv1d.weight"),
            &[w, 1, spec.conv_kernel],
        )?,
    })
}

fn layer(
    store: &Arc<WeightSet>,
    p: &str,
    kind: LayerKind,
    ngram_index: Option<usize>,
    c: &Qwen4Config,
) -> Result<LayerWeights> {
    Ok(LayerWeights {
        ngram: match ngram_index {
            Some(i) => Some(ngram(store, p, i, &c.ngram, c)?),
            None => None,
        },
        attn_mixer: mixer(store, &format!("{p}.attn_hyper_connection"), c, true)?,
        block: match kind {
            LayerKind::DeltaNet => BlockWeights::DeltaNet(deltanet(store, p, c)?),
            LayerKind::Attention => BlockWeights::Attention(attention(store, p, c)?),
        },
        mlp_mixer: mixer(store, &format!("{p}.mlp_hyper_connection"), c, true)?,
        moe: moe(store, p, c)?,
    })
}

impl Qwen4Weights {
    pub fn load(store: Arc<WeightSet>, config: Qwen4Config) -> Result<Self> {
        let (v, h) = (config.vocab_size, config.hidden_size);
        let mut layers = Vec::with_capacity(config.layers.len());
        for spec in &config.layers {
            let p = format!("{PREFIX}.layers.{}", spec.checkpoint_index);
            layers.push(layer(&store, &p, spec.kind, spec.ngram, &config)?);
        }
        let mut mtp = Vec::with_capacity(config.mtp_layers);
        for i in 0..config.mtp_layers {
            mtp.push(MtpWeights {
                pre_fc_norm_embedding: zc_norm(&store, "mtp.pre_fc_norm_embedding.weight", h)?,
                pre_fc_norm_hidden: zc_norm(
                    &store,
                    "mtp.pre_fc_norm_hidden.weight",
                    config.stream_width(),
                )?,
                fc_embedding: bf16(&store, "mtp.fc_embedding", h, h)?,
                fc_hidden: bf16(&store, "mtp.fc_hidden", h, h)?,
                layer: layer(
                    &store,
                    &format!("mtp.layers.{i}"),
                    LayerKind::Attention,
                    None,
                    &config,
                )?,
                final_mixer: mixer(&store, "mtp.hyper_connection_mixer", &config, false)?,
            });
        }
        Ok(Qwen4Weights {
            embed: bf16(&store, &format!("{PREFIX}.embed_tokens"), v, h)?,
            head: bf16(&store, "lm_head", v, h)?,
            final_mixer: mixer(
                &store,
                &format!("{PREFIX}.hyper_connection_mixer"),
                &config,
                false,
            )?,
            layers,
            mtp,
            config,
            store,
        })
    }
}
