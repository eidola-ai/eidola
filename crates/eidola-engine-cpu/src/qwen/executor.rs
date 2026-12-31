//! [`QwenCpuExecutor`]: the shared [`RecurrentExecutor`] for Qwen3.8 and Qwen3.5.
//!
//! Every computation is the model crate's: the DeltaNet's per-token core
//! (`deltanet::token_core`) and its projections (`linear::linear_rows`, FP8 or BF16 as the
//! checkpoint stores them, and `linear::linear_bf16_dense`), the norms and residual adds,
//! the attention mixer (`QwenModel::attention_mix_many` over the KV read in place from the
//! pages), the MLP, the head and the drafter (`QwenModel::mtp_forward`, recursing on its
//! own normed output).

use eidola_engine::executor::{ExecutorError, Slot};
use eidola_engine::sampling::{self, Logits, SamplingParams};
use eidola_engine_model::Matrix;
use eidola_engine_model::deltanet::CoreWeights;
use eidola_engine_model::linear::linear_bf16_dense;
use eidola_engine_model::qwen::config::LayerKind;
use eidola_engine_model::qwen::forward::{AttentionSeq, residual_add, rms_norm_zc_rows};
use eidola_engine_model::qwen::linear::linear_rows;
use eidola_engine_model::qwen::weights::MixerWeights;
use eidola_engine_model::qwen::{KvCache, LogitRows, QwenModel};

use crate::recurrent::{
    DRAFTER, DrafterOutput, Kv, Pass, PassOutput, Projections, RecurrentExecutor,
    RecurrentExecutorConfig, RecurrentModel, Shape, TARGET, deltanet_rows, err, no_inputs,
    per_pass,
};

/// Qwen3.8 or Qwen3.5 on the CPU.
pub type QwenCpuExecutor = RecurrentExecutor<QwenModel>;
pub type QwenCpuExecutorConfig = RecurrentExecutorConfig;

impl RecurrentModel for QwenModel {
    type DrafterKv = KvCache;

    fn shape(&self) -> Shape {
        let c = self.config();
        Shape {
            vocab_size: c.vocab_size,
            deltanet: c.deltanet.clone(),
            deltanet_layers: c.layers_of(LayerKind::DeltaNet).collect(),
            attention_layers: c.layers_of(LayerKind::Attention).count(),
            num_kv_heads: c.attention.num_kv_heads,
            head_dim: c.attention.head_dim,
            index_width: 0,
            block_multiple: 1,
            mtp_layers: self.weights.mtp.len(),
            hidden_width: c.hidden_size,
            ngram: None,
        }
    }

    fn core(&self, layer: usize) -> CoreWeights<'_> {
        match &self.weights.layers[layer].mixer {
            MixerWeights::DeltaNet(w) => w.core(self.config().rms_norm_eps),
            MixerWeights::Attention(_) => panic!("layer {layer} is an attention layer"),
        }
    }

    /// The rows are the normed final states.
    fn target(
        &self,
        kv: &mut Kv,
        passes: &mut [Pass<'_>],
    ) -> Result<Vec<PassOutput>, ExecutorError> {
        let c = self.config();
        let eps = c.rms_norm_eps;
        let toks: Vec<u32> = passes.iter().flat_map(|p| p.toks.iter().copied()).collect();
        let mut h = self.embed(&toks).map_err(err)?;
        let mut inputs = no_inputs(passes);
        let mut di = 0;
        let mut ai = 0;
        for (l, spec) in c.layers.iter().enumerate() {
            let lw = &self.weights.layers[l];
            let x = rms_norm_zc_rows(&h, &lw.input_norm, eps);
            let mix = match (spec.kind, &lw.mixer) {
                (LayerKind::DeltaNet, MixerWeights::DeltaNet(dw)) => {
                    // The model's DeltaNet layer, its projections kept for the tail.
                    let mixed = linear_rows(&x, &dw.in_proj_qkv);
                    let z = linear_rows(&x, &dw.in_proj_z);
                    let b = linear_bf16_dense(&x, &dw.in_proj_b);
                    let a = linear_bf16_dense(&x, &dw.in_proj_a);
                    let p = Projections { mixed, z, a, b };
                    let o = deltanet_rows(&c.deltanet, &dw.core(eps), di, &p, passes, &mut inputs);
                    di += 1;
                    linear_rows(&o, &dw.out_proj)
                }
                (LayerKind::Attention, MixerWeights::Attention(aw)) => {
                    // The model's attention layer, reading each pass's KV in place from
                    // its pages.
                    let seqs: Vec<AttentionSeq<'_>> = passes
                        .iter()
                        .map(|p| AttentionSeq {
                            past: (0..p.start)
                                .map(|pos| kv.row(p.slot, TARGET, ai, pos))
                                .collect(),
                            rows: p.toks.len(),
                        })
                        .collect();
                    let (mix, new) = self.attention_mix_many(aw, &seqs, &x).map_err(err)?;
                    drop(seqs);
                    for (cache, p) in new.iter().zip(passes.iter()) {
                        scatter(self, kv, p.slot, TARGET, ai, p.start, cache, 0, p.toks);
                    }
                    ai += 1;
                    mix
                }
                _ => return Err(ExecutorError(format!("layer {l}: weights of another kind"))),
            };
            let mut h2 = h.clone();
            residual_add(&mut h2, &mix);
            let x2 = rms_norm_zc_rows(&h2, &lw.post_norm, eps);
            let m = self.mlp(&lw.mlp, &x2);
            residual_add(&mut h2, &m);
            h = h2;
        }
        let normed = self.final_norm(&h);
        Ok(per_pass(&normed, inputs))
    }

    fn logits(&self, hidden: &Matrix) -> Matrix {
        self.head(hidden)
    }

    fn drafter_kv(&self, kv: &Kv, slot: Slot, n: u32) -> KvCache {
        let mut cache = KvCache::default();
        for pos in 1..=n {
            let (k, v) = kv.row(slot, DRAFTER, 0, pos);
            cache.keys.extend_from_slice(k);
            cache.values.extend_from_slice(v);
        }
        cache
    }

    fn draft(
        &self,
        cache: &mut KvCache,
        start: usize,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError> {
        let logits = LogitRows::At(logits.to_vec());
        let out = (self.mtp_forward(0, cache, start, toks, hidden, &logits)).map_err(err)?;
        Ok(DrafterOutput {
            logits: out.logits,
            hidden: out.normed,
        })
    }

    fn draft_rows(
        &self,
        kv: &mut Kv,
        slot: Slot,
        from: u32,
        toks: &[u32],
        hidden: &Matrix,
        logits: &[usize],
    ) -> Result<DrafterOutput, ExecutorError> {
        assert!(from >= 1, "no drafter row at position 0");
        let start = (from - 1) as usize;
        let mut cache = self.drafter_kv(kv, slot, from - 1);
        let out = self.draft(&mut cache, start, toks, hidden, logits)?;
        scatter(self, kv, slot, DRAFTER, 0, from, &cache, start, toks);
        Ok(out)
    }

    /// Every draft is the drafter's argmax.
    fn draw(&self, _i: usize, logits: Logits<'_>, _params: &SamplingParams, _pos: u32) -> u32 {
        sampling::argmax(logits)
    }
}

/// Stores `cache`'s entries `skip..` at positions `from..` of layer `layer`, tagged with
/// `tokens`.
#[allow(clippy::too_many_arguments)]
fn scatter(
    model: &QwenModel,
    kv: &mut Kv,
    slot: Slot,
    group: usize,
    layer: usize,
    from: u32,
    cache: &KvCache,
    skip: usize,
    tokens: &[u32],
) {
    let a = &model.config().attention;
    let w = a.num_kv_heads * a.head_dim;
    for (i, &token) in tokens.iter().enumerate() {
        let e = skip + i;
        let (k, v) = (
            &cache.keys[e * w..(e + 1) * w],
            &cache.values[e * w..(e + 1) * w],
        );
        kv.write(slot, group, layer, (from + i as u32, token), k, v);
    }
}
