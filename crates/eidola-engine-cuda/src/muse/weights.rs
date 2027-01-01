//! The model and its drafter on a device, in the kernels' layouts.
//!
//! An NVFP4 weight whose inputs are FP4 (the MLP's) is copied as stored, its scales in the
//! GEMM's layout. One whose inputs are BF16 is widened to BF16, which is exact
//! (`nvfp4::widen`): its `weight_scale_2` stays a factor on the product's sum. The
//! projections of one input are stacked into one weight, their rows one after another, so
//! a layer runs one GEMM over them and each output is a function of its own row as
//! before; a GEMM has one factor, so a stack's parts share their scales (they do in the
//! released checkpoints) or the model is refused.

use std::any::Any;

use eidola_engine_model::attention::{inv_freq_of, rope_cos_sin};
use eidola_engine_model::linear::Bf16Matrix;
use eidola_engine_model::muse::nvfp4::{Linear, Nvfp4Matrix, widen};
use eidola_engine_model::muse::weights::{ConvWeights, LayerWeights, MlpWeights};
use eidola_engine_model::muse::{LayerKind, MuseDrafter, MuseModel};

use super::HEAD_DIM;
use crate::cutlass::nvfp4::pack_scales;
use crate::memory::DeviceMemory;
use crate::{CudaError, Result, narrow};

/// A BF16 weight `[n, k]` and the factor on its products.
#[derive(Clone, Copy, Debug)]
pub struct Bf16W {
    pub addr: u64,
    pub n: u32,
    pub k: u32,
    pub alpha: f32,
}

/// An NVFP4 weight `[n, k]` for FP4 inputs.
#[derive(Clone, Copy, Debug)]
pub struct Fp4W {
    pub codes: u64,
    pub scales: u64,
    pub n: u32,
    pub k: u32,
    /// `input_scale · weight_scale_2`.
    pub alpha: f32,
    /// `1 / input_scale`, and its own reciprocal: the quantiser's two factors.
    pub gain: f32,
    pub back: f32,
}

/// A layer of the model. Norm weights are f32, `1 + w` where zero-centred.
#[derive(Clone, Copy, Debug)]
pub struct LayerW {
    pub kind: LayerKind,
    pub input_norm: u64,
    pub post_attention_norm: u64,
    pub pre_feedforward_norm: u64,
    pub post_feedforward_norm: u64,
    /// `q_proj`'s rows, then `k_proj`'s, `v_proj`'s and `gate_proj`'s.
    pub qkvg: Bf16W,
    pub o: Bf16W,
    /// The MLP's `gate_proj`, then its `up_proj`.
    pub gate_up: Fp4W,
    pub down: Fp4W,
}

/// A convolution: f32 `[2, taps, hidden]`, and the projection its coefficients come from.
#[derive(Clone, Copy, Debug)]
pub struct ConvW {
    pub base: u64,
    pub projection: Bf16W,
}

/// A layer of the drafter.
#[derive(Clone, Copy, Debug)]
pub struct DraftLayerW {
    pub input_norm: u64,
    pub post_attention_norm: u64,
    /// `q_proj`'s rows, then `k_proj`'s and `v_proj`'s.
    pub qkv: Bf16W,
    pub o: Bf16W,
    pub q_norm: u64,
    pub k_norm: u64,
    pub gate_up: Bf16W,
    pub down: Bf16W,
    pub attention_conv: ConvW,
    pub mlp_conv: ConvW,
}

pub struct DraftW {
    pub fc: Bf16W,
    pub hidden_norm: u64,
    pub layers: Vec<DraftLayerW>,
    pub norm: u64,
    pub selector: Bf16W,
    /// BF16 `[vocab, rank]`.
    pub predecessor: u64,
    pub successor: u64,
    pub rope: Rope,
}

/// BF16 `[positions, 64]`.
#[derive(Clone, Copy, Debug)]
pub struct Rope {
    pub cos: u64,
    pub sin: u64,
}

/// Every weight of a step on one device.
pub struct DevWeights {
    /// BF16 `[vocab + 2, hidden]`. The target reads token 0's row for a vision placeholder,
    /// so those rows are token 0's here; the last two are the placeholders' own, which the
    /// drafter reads ([`DevWeights::drafted_from`]).
    pub embed: u64,
    /// The placeholders' ids, in the order of their own rows.
    placeholders: [u32; 2],
    vocab: u32,
    /// f32 `[hidden]`: the weight of a norm that has none.
    pub ones: u64,
    pub layers: Vec<LayerW>,
    pub norm: u64,
    pub head: Bf16W,
    pub rope: Rope,
    pub drafter: Option<DraftW>,
    /// Bytes on the device.
    pub bytes: usize,
    _keep: Vec<Box<dyn Any>>,
}

struct Loader<'d, D: DeviceMemory> {
    dev: &'d D,
    keep: Vec<Box<dyn Any>>,
    bytes: usize,
}

fn refuse(what: impl Into<String>) -> CudaError {
    CudaError::new(what)
}

/// The bits of BF16 values held in f32.
fn bits(out: &mut Vec<u8>, row: &[f32]) -> Result<()> {
    for v in row {
        let b = v.to_bits();
        if b & 0xffff != 0 {
            return Err(refuse(format!("{v} is not a BF16 value")));
        }
        out.extend(((b >> 16) as u16).to_le_bytes());
    }
    Ok(())
}

fn nvfp4(w: &Linear) -> Result<&Nvfp4Matrix> {
    match w {
        Linear::Nvfp4(w) => Ok(w),
        Linear::Bf16(_) => Err(refuse("a projection is stored in BF16")),
    }
}

/// `f` of every part, which must be one value.
fn shared(parts: &[&Nvfp4Matrix], what: &str, f: impl Fn(&Nvfp4Matrix) -> f32) -> Result<f32> {
    let v = f(parts[0]);
    match parts.iter().find(|p| f(p).to_bits() != v.to_bits()) {
        None => Ok(v),
        Some(p) => Err(refuse(format!(
            "stacked projections differ in {what}: {v} and {}",
            f(p)
        ))),
    }
}

/// The rows of a stack of weights of one width, and that width.
fn stacked(parts: &[&Nvfp4Matrix]) -> Result<(u32, u32)> {
    let k = parts[0].cols;
    if parts.iter().any(|p| p.cols != k) {
        return Err(refuse("stacked projections differ in width"));
    }
    let n = parts.iter().map(|p| p.rows).sum::<usize>();
    Ok((narrow(n, "weight rows")?, narrow(k, "weight columns")?))
}

impl<D: DeviceMemory> Loader<'_, D> {
    fn put(&mut self, data: &[u8]) -> Result<u64> {
        let (addr, keep) = self.dev.alloc(data.len().max(8))?;
        // SAFETY: a fresh allocation of at least `data.len()` bytes.
        unsafe { self.dev.upload(addr, data)? };
        self.keep.push(keep);
        self.bytes += data.len();
        Ok(addr)
    }

    fn f32s(&mut self, x: &[f32]) -> Result<u64> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(&bytes)
    }

    fn stored(&mut self, w: &Bf16Matrix) -> Result<Bf16W> {
        Ok(Bf16W {
            addr: self.put(w.data.bytes())?,
            n: narrow(w.rows, "weight rows")?,
            k: narrow(w.cols, "weight columns")?,
            alpha: 1.0,
        })
    }

    /// `parts` widened to BF16 and stacked.
    fn widened(&mut self, parts: &[&Linear]) -> Result<Bf16W> {
        let parts = (parts.iter())
            .map(|w| nvfp4(w))
            .collect::<Result<Vec<_>>>()?;
        if parts.iter().any(|p| p.input_scale.is_some()) {
            return Err(refuse("a projection of BF16 inputs has an input scale"));
        }
        let (n, k) = stacked(&parts)?;
        let alpha = shared(&parts, "their scale", |p| p.scale)?;
        let cols = parts[0].cols;
        let mut out = Vec::with_capacity(n as usize * cols * 2);
        let mut row = vec![0.0; cols];
        for p in &parts {
            let of = p.codes.bytes().chunks_exact(cols / 2);
            for (codes, scales) in of.zip(p.scales.bytes().chunks_exact(cols / 16)) {
                widen(codes, scales, &mut row);
                bits(&mut out, &row)?;
            }
        }
        Ok(Bf16W {
            addr: self.put(&out)?,
            n,
            k,
            alpha,
        })
    }

    /// `parts` stacked as stored, for FP4 inputs.
    fn fp4(&mut self, parts: &[&Linear]) -> Result<Fp4W> {
        let parts = (parts.iter())
            .map(|w| nvfp4(w))
            .collect::<Result<Vec<_>>>()?;
        let (n, k) = stacked(&parts)?;
        let scale = shared(&parts, "their scale", |p| p.scale)?;
        if parts.iter().any(|p| p.input_scale.is_none()) {
            return Err(refuse("a projection of FP4 inputs has no input scale"));
        }
        let input = shared(&parts, "their input scale", |p| {
            p.input_scale.expect("checked above")
        })?;
        let codes: Vec<u8> = (parts.iter())
            .flat_map(|p| p.codes.bytes().iter().copied())
            .collect();
        let scales: Vec<u8> = (parts.iter())
            .flat_map(|p| p.scales.bytes().iter().copied())
            .collect();
        let gain = 1.0 / input;
        Ok(Fp4W {
            codes: self.put(&codes)?,
            scales: self.put(&pack_scales(&scales, n, k)?)?,
            n,
            k,
            alpha: input * scale,
            gain,
            back: 1.0 / gain,
        })
    }

    fn rope(&mut self, theta: f64, positions: u32) -> Result<Rope> {
        let freq = inv_freq_of(theta, HEAD_DIM as usize);
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for at in 0..positions as usize {
            // The half table, which these repeat.
            let (c, s) = rope_cos_sin(&freq, at);
            bits(&mut cos, &c[..freq.len()])?;
            bits(&mut sin, &s[..freq.len()])?;
        }
        Ok(Rope {
            cos: self.put(&cos)?,
            sin: self.put(&sin)?,
        })
    }

    fn layer(&mut self, l: &LayerWeights) -> Result<LayerW> {
        let a = &l.attention;
        Ok(LayerW {
            kind: l.kind,
            input_norm: self.f32s(&l.input_norm)?,
            post_attention_norm: self.f32s(&l.post_attention_norm)?,
            pre_feedforward_norm: self.f32s(&l.pre_feedforward_norm)?,
            post_feedforward_norm: self.f32s(&l.post_feedforward_norm)?,
            qkvg: self.widened(&[&a.q_proj, &a.k_proj, &a.v_proj, &a.gate_proj])?,
            o: self.widened(&[&a.o_proj])?,
            gate_up: self.fp4(&[&l.mlp.gate_proj, &l.mlp.up_proj])?,
            down: self.fp4(&[&l.mlp.down_proj])?,
        })
    }

    fn conv(&mut self, c: &ConvWeights) -> Result<ConvW> {
        Ok(ConvW {
            base: self.f32s(&c.base)?,
            projection: self.stored(&c.projection)?,
        })
    }

    fn drafter(&mut self, d: &MuseDrafter, rope: Rope) -> Result<DraftW> {
        let w = &d.weights;
        let layers = (w.layers.iter())
            .map(|l| {
                let MlpWeights {
                    gate_proj,
                    up_proj,
                    down_proj,
                } = &l.mlp;
                Ok(DraftLayerW {
                    input_norm: self.f32s(&l.input_norm)?,
                    post_attention_norm: self.f32s(&l.post_attention_norm)?,
                    qkv: self.widened(&[&l.q_proj, &l.k_proj, &l.v_proj])?,
                    o: self.widened(&[&l.o_proj])?,
                    q_norm: self.f32s(&l.q_norm)?,
                    k_norm: self.f32s(&l.k_norm)?,
                    gate_up: self.widened(&[gate_proj, up_proj])?,
                    down: self.widened(&[down_proj])?,
                    attention_conv: self.conv(&l.attention_conv)?,
                    mlp_conv: self.conv(&l.mlp_conv)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DraftW {
            fc: self.widened(&[&w.fc])?,
            hidden_norm: self.f32s(&w.hidden_norm)?,
            layers,
            norm: self.f32s(&w.norm)?,
            selector: self.stored(&w.selector_projection)?,
            predecessor: self.stored(&w.predecessor)?.addr,
            successor: self.stored(&w.successor)?.addr,
            rope,
        })
    }
}

impl DevWeights {
    /// The row of `embed` the drafter reads for `token`: as the model stores it.
    pub fn drafted_from(&self, token: u32) -> u32 {
        match self.placeholders.iter().position(|&p| p == token) {
            Some(0) => self.vocab,
            Some(_) => self.vocab + 1,
            None => token,
        }
    }

    /// The rows of `embed`.
    pub fn embed_rows(&self) -> u32 {
        self.vocab + 2
    }

    /// The weights on `dev`, and rotation tables for the positions below `positions`.
    pub fn load<D: DeviceMemory>(
        dev: &D,
        model: &MuseModel,
        drafter: Option<&MuseDrafter>,
        positions: u32,
    ) -> Result<DevWeights> {
        let (w, c) = (&model.weights, model.config());
        let mut ld = Loader {
            dev,
            keep: Vec::new(),
            bytes: 0,
        };
        let mut table = Vec::with_capacity((c.vocab_size + 2) * c.hidden_size * 2);
        let mut row = vec![0.0; c.hidden_size];
        for id in 0..c.vocab_size {
            let vision = (c.vision_token_ids.iter()).any(|&v| v as usize == id);
            w.embed.row_into(if vision { 0 } else { id }, &mut row);
            bits(&mut table, &row)?;
        }
        for id in c.vision_token_ids {
            w.embed.row_into(id as usize, &mut row);
            bits(&mut table, &row)?;
        }
        let embed = ld.put(&table)?;
        drop(table);
        let layers = (w.layers.iter())
            .map(|l| ld.layer(l))
            .collect::<Result<Vec<_>>>()?;
        let theta = c.attention.rope_theta;
        let rope = ld.rope(theta, positions)?;
        let drafter = drafter
            .map(|d| {
                let of = d.config().attention.rope_theta;
                let rope = if of.to_bits() == theta.to_bits() {
                    rope
                } else {
                    ld.rope(of, positions)?
                };
                ld.drafter(d, rope)
            })
            .transpose()?;
        Ok(DevWeights {
            embed,
            placeholders: c.vision_token_ids,
            vocab: u32::try_from(c.vocab_size).expect("a vocabulary of u32 ids"),
            ones: ld.f32s(&vec![1.0; c.hidden_size])?,
            layers,
            norm: ld.f32s(&w.norm)?,
            head: ld.widened(&[&w.head])?,
            rope,
            drafter,
            bytes: ld.bytes,
            _keep: ld.keep,
        })
    }
}
