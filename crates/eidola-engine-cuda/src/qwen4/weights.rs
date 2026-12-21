//! The Qwen4 model on a device, in the kernels' layouts.
//!
//! Copied as stored, with these changes of form, each exact:
//!
//! - BF16 projections of one input are stacked into one weight, their rows one after
//!   another, so a layer runs one exact linear over its input and each output is a
//!   function of its own weight row as before: a mixer's `down` and injection weights; the
//!   DeltaNet's `qkv`, `z`, `a` and `b`; the attention's `q`, `k`, `v` and the indexer's
//!   `index_qk`; the router, the shared expert's `gate` and `up` and its scalar gate.
//!   Weights the model crate holds in f32 (the injection weights, the DeltaNet's `a` and
//!   `b`, the shared expert's gate) go back to their BF16 bits. The MoE's stacked weight
//!   ends in zero rows to a multiple of 8 rows (the fast profile's GEMM reads its weight
//!   in 8-row groups); nothing reads their outputs.
//! - Each expert's FP8 `gate` and `up` are stacked into one weight, and the experts of a
//!   layer lie one after another (`[experts, n, k]` codes); their block scales become f32
//!   `[k / 128][n / 128]` per expert, the layout the expert GEMM reads.
//! - The n-gram table's shards are one allocation, row after row.
//! - Norm weights are the model crate's f32 (`1 + w`); the DeltaNet's `A_log` and
//!   `dt_bias` stay BF16 on the device and are widened there (`eidola_qwen4_dn_widen`);
//!   the RoPE tables are the model crate's `rope_cos_sin` at every position the executor
//!   can rotate.

use std::any::Any;

use eidola_engine_model::Matrix;
use eidola_engine_model::attention::{inv_freq_of, rope_cos_sin};
use eidola_engine_model::linear::{Bf16Matrix, Fp8Linear};
use eidola_engine_model::qwen4::Qwen4Model;
use eidola_engine_model::qwen4::mixer::MixerWeights;
use eidola_engine_model::qwen4::moe::MoeWeights;
use eidola_engine_model::qwen4::weights::{BlockWeights, LayerWeights, NgramWeights};

use super::abi::DnWidenParams;
use super::device::Qwen4Device;
use crate::{CudaError, Result, narrow};

/// A BF16 weight `[n, k]`.
#[derive(Clone, Copy, Debug)]
pub struct Bf16W {
    pub w: u64,
    pub n: u32,
    pub k: u32,
}

/// One residual mixer.
#[derive(Clone, Copy, Debug)]
pub struct MixerW {
    /// f32 `[streams · hidden]`.
    pub norm: u64,
    /// `down`'s `rank` rows, then the injection weight's `inject` rows (none in a final
    /// mixer).
    pub down: Bf16W,
    pub rank: u32,
    pub inject: u32,
    pub up: Bf16W,
}

#[derive(Clone, Copy, Debug)]
pub struct NgramW {
    /// E4M3 `[table_rows, head_dim]`.
    pub table: u64,
    pub table_rows: u64,
    pub scale: f32,
    /// u64 `[ngram_size]`, `[heads]`, `[heads]`.
    pub multipliers: u64,
    pub sizes: u64,
    pub offsets: u64,
    pub key: Bf16W,
    pub value: Bf16W,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    /// f32 `[streams · hidden, taps]`.
    pub conv: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DeltaNetW {
    /// `qkv`'s `conv_dim` rows, `z`'s `value_dim`, `a`'s `v_heads`, `b`'s `v_heads`.
    pub proj: Bf16W,
    /// f32 `[conv_dim, 4]`.
    pub conv: u64,
    /// f32 `[v_heads]` each, widened on the device at load.
    pub exp_a_log: u64,
    pub dt_bias: u64,
    /// f32 `[v_dim]`.
    pub norm: u64,
    pub out: Bf16W,
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionW {
    /// `q_proj`'s `2 · q_heads · head_dim` rows (per head its query then its gate),
    /// `k_proj`'s and `v_proj`'s `kv_heads · head_dim` each, `index_qk_proj`'s
    /// `(index heads + 1) · index head_dim`.
    pub proj: Bf16W,
    pub o: Bf16W,
    pub q_norm: u64,
    pub k_norm: u64,
    pub index_q_norm: u64,
    pub index_k_norm: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum BlockW {
    DeltaNet(DeltaNetW),
    Attention(AttentionW),
}

/// An FP8 weight per expert: codes `[experts, n, k]`, scales `[experts, k / 128, n / 128]`.
#[derive(Clone, Copy, Debug)]
pub struct ExpertsW {
    pub codes: u64,
    pub scales: u64,
    pub n: u32,
    pub k: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    /// The router's `experts` rows, the shared expert's `gate` and `up` (`shared` rows
    /// each), its scalar gate's one row.
    pub proj: Bf16W,
    pub gate_up: ExpertsW,
    pub down: ExpertsW,
    pub shared_down: Bf16W,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerW {
    pub ngram: Option<NgramW>,
    pub attn_mixer: MixerW,
    pub block: BlockW,
    pub mlp_mixer: MixerW,
    pub moe: MoeW,
}

#[derive(Clone, Copy, Debug)]
pub struct MtpW {
    pub pre_fc_norm_embedding: u64,
    pub pre_fc_norm_hidden: u64,
    pub fc_embedding: Bf16W,
    pub fc_hidden: Bf16W,
    pub layer: LayerW,
    pub final_mixer: MixerW,
}

/// Every weight of the forward on one device.
pub struct DevWeights {
    pub embed: Bf16W,
    pub head: Bf16W,
    pub final_mixer: MixerW,
    pub layers: Vec<LayerW>,
    pub mtp: Option<MtpW>,
    /// f32 `[positions, rotary]`.
    pub rope_cos: u64,
    pub rope_sin: u64,
    pub rope_positions: u32,
    /// Bytes on the device.
    pub bytes: usize,
    keep: Vec<Box<dyn Any>>,
}

struct Loader<'d, D: Qwen4Device> {
    dev: &'d D,
    keep: Vec<Box<dyn Any>>,
    bytes: usize,
}

/// A weight's BF16 bits from f32 values that must all be BF16 values.
fn bf16_bits(m: &Matrix, out: &mut Vec<u8>) -> Result<()> {
    for &v in &m.data {
        let x = v.to_bits();
        if x & 0xffff != 0 {
            return Err(CudaError::new("a BF16 weight that is not a BF16 value"));
        }
        out.extend(((x >> 16) as u16).to_le_bytes());
    }
    Ok(())
}

/// A part of a stacked BF16 weight.
enum Part<'a> {
    Bf16(&'a Bf16Matrix),
    Dense(&'a Matrix),
    /// `(rows, cols)` of zeros.
    Zeros(usize, usize),
}

impl Part<'_> {
    fn shape(&self) -> (usize, usize) {
        match self {
            Part::Bf16(m) => (m.rows, m.cols),
            Part::Dense(m) => (m.rows, m.cols),
            Part::Zeros(r, c) => (*r, *c),
        }
    }
}

impl<D: Qwen4Device> Loader<'_, D> {
    fn alloc(&mut self, bytes: usize) -> Result<u64> {
        let (addr, keep) = self.dev.alloc(bytes.max(8))?;
        self.keep.push(keep);
        self.bytes += bytes;
        Ok(addr)
    }

    fn put(&mut self, data: &[u8]) -> Result<u64> {
        let addr = self.alloc(data.len())?;
        // SAFETY: a fresh allocation of at least `data.len()` bytes.
        unsafe { self.dev.upload(addr, data)? };
        Ok(addr)
    }

    fn f32s(&mut self, x: &[f32]) -> Result<u64> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(&bytes)
    }

    fn u64s(&mut self, x: &[u64]) -> Result<u64> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(&bytes)
    }

    fn bf16(&mut self, m: &Bf16Matrix) -> Result<Bf16W> {
        self.stack(&[Part::Bf16(m)])
    }

    /// `parts` stacked by rows, each `k` wide.
    fn stack(&mut self, parts: &[Part<'_>]) -> Result<Bf16W> {
        let k = parts[0].shape().1;
        if parts.iter().any(|p| p.shape().1 != k) {
            return Err(CudaError::new("stacked BF16 weights differ in K"));
        }
        let n: usize = parts.iter().map(|p| p.shape().0).sum();
        let mut bytes = Vec::with_capacity(n * k * 2);
        for p in parts {
            match p {
                Part::Bf16(m) => bytes.extend_from_slice(m.data.bytes()),
                Part::Dense(m) => bf16_bits(m, &mut bytes)?,
                Part::Zeros(r, c) => bytes.resize(bytes.len() + r * c * 2, 0),
            }
        }
        Ok(Bf16W {
            w: self.put(&bytes)?,
            n: narrow(n, "BF16 rows")?,
            k: narrow(k, "BF16 columns")?,
        })
    }

    /// One FP8 weight per expert, each the rows of `parts(e)` stacked.
    fn experts(&mut self, parts: &[Vec<&Fp8Linear>]) -> Result<ExpertsW> {
        let first = &parts[0];
        let k = first[0].cols;
        let n: usize = first.iter().map(|w| w.rows).sum();
        let (nb, kb) = (n / 128, k / 128);
        let mut codes = Vec::with_capacity(parts.len() * n * k);
        let mut scales = Vec::with_capacity(parts.len() * nb * kb);
        for e in parts {
            if e.iter().any(|w| w.cols != k) || e.iter().map(|w| w.rows).sum::<usize>() != n {
                return Err(CudaError::new("experts of one layer differ in shape"));
            }
            let mut t = vec![0.0f32; nb * kb];
            let mut row0 = 0;
            for w in e {
                let c = w.codes.bytes();
                if let Some(i) = c.iter().position(|&c| c & 0x7f == 0x7f) {
                    return Err(CudaError::new(format!(
                        "an FP8 expert weight holds a NaN code at element {i}"
                    )));
                }
                codes.extend_from_slice(c);
                for i in 0..w.rows / 128 {
                    for j in 0..kb {
                        t[j * nb + row0 + i] = w.scales[i * kb + j];
                    }
                }
                row0 += w.rows / 128;
            }
            scales.extend(t);
        }
        Ok(ExpertsW {
            codes: self.put(&codes)?,
            scales: self.f32s(&scales)?,
            n: narrow(n, "expert rows")?,
            k: narrow(k, "expert columns")?,
        })
    }

    fn mixer(&mut self, m: &MixerWeights) -> Result<MixerW> {
        let mut parts = vec![Part::Bf16(&m.down)];
        if let Some(inj) = &m.inject {
            parts.push(Part::Dense(inj));
        }
        Ok(MixerW {
            norm: self.f32s(&m.norm)?,
            down: self.stack(&parts)?,
            rank: narrow(m.down.rows, "mixer rank")?,
            inject: narrow(m.inject.as_ref().map_or(0, |i| i.rows), "mixer streams")?,
            up: self.bf16(&m.up)?,
        })
    }

    fn ngram(&mut self, w: &NgramWeights) -> Result<NgramW> {
        let t = &w.table;
        let total: usize = t.shards.iter().map(|s| s.bytes().len()).sum();
        let table = self.alloc(total)?;
        let mut at = 0u64;
        for s in &t.shards {
            let b = s.bytes();
            // SAFETY: inside the allocation of every shard's bytes.
            unsafe { self.dev.upload(table + at, b)? };
            at += b.len() as u64;
        }
        if t.head_dim == 0 || !total.is_multiple_of(t.head_dim) {
            return Err(CudaError::new(
                "the n-gram table is no whole number of rows",
            ));
        }
        Ok(NgramW {
            table,
            table_rows: (total / t.head_dim) as u64,
            scale: t.scale,
            multipliers: self.u64s(&w.multipliers)?,
            sizes: self.u64s(&w.layout.sizes)?,
            offsets: self.u64s(&w.layout.offsets)?,
            key: self.bf16(&w.key_proj)?,
            value: self.bf16(&w.value_proj)?,
            norm_key: self.f32s(&w.norm_key)?,
            norm_query: self.f32s(&w.norm_query)?,
            norm_conv: self.f32s(&w.norm_conv)?,
            conv: self.f32s(&w.conv)?,
        })
    }

    fn moe(&mut self, m: &MoeWeights) -> Result<MoeW> {
        let gate_up: Vec<Vec<&Fp8Linear>> =
            m.experts.iter().map(|e| vec![&e.gate, &e.up]).collect();
        let down: Vec<Vec<&Fp8Linear>> = m.experts.iter().map(|e| vec![&e.down]).collect();
        let rows =
            m.router.rows + m.shared_gate.rows + m.shared_up.rows + m.shared_expert_gate.rows;
        Ok(MoeW {
            proj: self.stack(&[
                Part::Bf16(&m.router),
                Part::Bf16(&m.shared_gate),
                Part::Bf16(&m.shared_up),
                Part::Dense(&m.shared_expert_gate),
                Part::Zeros(rows.next_multiple_of(8) - rows, m.router.cols),
            ])?,
            gate_up: self.experts(&gate_up)?,
            down: self.experts(&down)?,
            shared_down: self.bf16(&m.shared_down)?,
        })
    }

    fn layer(&mut self, l: &LayerWeights) -> Result<LayerW> {
        let block = match &l.block {
            BlockWeights::DeltaNet(d) => {
                let heads = d.a_log.len();
                let bits = |x: &[f32]| -> Result<Vec<u8>> {
                    let mut out = Vec::with_capacity(x.len() * 2);
                    bf16_bits(&Matrix::from_vec(1, x.len(), x.to_vec()), &mut out)?;
                    Ok(out)
                };
                let a_log = self.put(&bits(&d.a_log)?)?;
                let dt = self.put(&bits(&d.dt_bias)?)?;
                let exp_a_log = self.alloc(heads * 4)?;
                let dt_bias = self.alloc(heads * 4)?;
                let p = DnWidenParams {
                    a_log,
                    dt_bias: dt,
                    exp_a_log,
                    dt_bias_f32: dt_bias,
                    heads: narrow(heads, "DeltaNet heads")?,
                    reserved: 0,
                };
                // SAFETY: `heads` values in each of the four arrays.
                unsafe { self.dev.q4_dn_widen(&p)? };
                BlockW::DeltaNet(DeltaNetW {
                    proj: self.stack(&[
                        Part::Bf16(&d.in_proj_qkv),
                        Part::Bf16(&d.in_proj_z),
                        Part::Dense(&d.in_proj_a),
                        Part::Dense(&d.in_proj_b),
                    ])?,
                    conv: self.f32s(&d.conv)?,
                    exp_a_log,
                    dt_bias,
                    norm: self.f32s(&d.norm)?,
                    out: self.bf16(&d.out_proj)?,
                })
            }
            BlockWeights::Attention(a) => BlockW::Attention(AttentionW {
                proj: self.stack(&[
                    Part::Bf16(&a.q_proj),
                    Part::Bf16(&a.k_proj),
                    Part::Bf16(&a.v_proj),
                    Part::Bf16(&a.index_qk_proj),
                ])?,
                o: self.bf16(&a.o_proj)?,
                q_norm: self.f32s(&a.q_norm)?,
                k_norm: self.f32s(&a.k_norm)?,
                index_q_norm: self.f32s(&a.index_q_norm)?,
                index_k_norm: self.f32s(&a.index_k_norm)?,
            }),
        };
        Ok(LayerW {
            ngram: l.ngram.as_ref().map(|n| self.ngram(n)).transpose()?,
            attn_mixer: self.mixer(&l.attn_mixer)?,
            block,
            mlp_mixer: self.mixer(&l.mlp_mixer)?,
            moe: self.moe(&l.moe)?,
        })
    }
}

impl DevWeights {
    /// The model's weights on `dev`, the drafter's when `drafting`, and RoPE tables for
    /// positions `0 .. rope_positions`.
    pub fn load<D: Qwen4Device>(
        dev: &D,
        model: &Qwen4Model,
        drafting: bool,
        rope_positions: u32,
    ) -> Result<DevWeights> {
        let w = &model.weights;
        let mut ld = Loader {
            dev,
            keep: Vec::new(),
            bytes: 0,
        };
        let embed = ld.bf16(&w.embed)?;
        let head = ld.bf16(&w.head)?;
        let final_mixer = ld.mixer(&w.final_mixer)?;
        let layers = w
            .layers
            .iter()
            .map(|l| ld.layer(l))
            .collect::<Result<Vec<_>>>()?;
        let mtp = if drafting {
            // Every draft depth runs MTP layer 0: a model of more layers would draft
            // without the rest.
            let m = match w.mtp.as_slice() {
                [m] => m,
                [] => return Err(CudaError::new("drafting needs the model's MTP layer")),
                more => {
                    return Err(CudaError::new(format!(
                        "drafting runs one MTP layer, and the model has {}",
                        more.len()
                    )));
                }
            };
            if !matches!(m.layer.block, BlockWeights::Attention(_)) || m.layer.ngram.is_some() {
                return Err(CudaError::new(
                    "the MTP layer is an attention layer without an n-gram injection",
                ));
            }
            Some(MtpW {
                pre_fc_norm_embedding: ld.f32s(&m.pre_fc_norm_embedding)?,
                pre_fc_norm_hidden: ld.f32s(&m.pre_fc_norm_hidden)?,
                fc_embedding: ld.bf16(&m.fc_embedding)?,
                fc_hidden: ld.bf16(&m.fc_hidden)?,
                layer: ld.layer(&m.layer)?,
                final_mixer: ld.mixer(&m.final_mixer)?,
            })
        } else {
            None
        };
        let a = &model.config().attention;
        let freq = inv_freq_of(a.rope_theta, a.rotary_dim);
        let n = rope_positions as usize * a.rotary_dim;
        let (mut cos, mut sin) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for pos in 0..rope_positions as usize {
            let (c, s) = rope_cos_sin(&freq, pos);
            cos.extend(c);
            sin.extend(s);
        }
        let rope_cos = ld.f32s(&cos)?;
        let rope_sin = ld.f32s(&sin)?;
        Ok(DevWeights {
            embed,
            head,
            final_mixer,
            layers,
            mtp,
            rope_cos,
            rope_sin,
            rope_positions,
            bytes: ld.bytes,
            keep: ld.keep,
        })
    }

    /// The allocations the weights hold (dropped with the executor).
    pub fn allocations(&self) -> usize {
        self.keep.len()
    }
}
