//! The Qwen4 kernel families on [`CudaDevice`]: the `qwen4_ops`, `qwen4_moe` and
//! `qwen4_index` images of the committed manifest, loaded beside the Qwen3.8 images the
//! exact profile runs ([`open`]).

use super::abi::*;
use super::device::Qwen4Kernels;
use super::kernels::{Qwen4Index, Qwen4Moe, Qwen4Ops};
use crate::module::KernelDir;
use crate::qwen::QwenProfile;
use crate::qwen::cuda::CudaDevice;
use crate::{CudaError, Result};

/// The Qwen4 images on a device.
pub struct Images {
    ops: Qwen4Ops,
    moe: Qwen4Moe,
    index: Qwen4Index,
}

/// GPU `ordinal` in the exact profile with the Qwen3.8 images it shares and the Qwen4
/// images, each loaded and verified.
pub fn open(ordinal: usize, dir: &KernelDir) -> Result<CudaDevice> {
    let mut dev = CudaDevice::open(ordinal, dir, QwenProfile::Exact)?;
    let gpu = dev.gpu();
    let images = Images {
        ops: Qwen4Ops::load(gpu, dir)?,
        moe: Qwen4Moe::load(gpu, dir)?,
        index: Qwen4Index::load(gpu, dir)?,
    };
    dev.qwen4 = Some(Box::new(images));
    Ok(dev)
}

fn images(dev: &CudaDevice) -> Result<&Images> {
    dev.qwen4
        .as_deref()
        .ok_or_else(|| CudaError::new("the Qwen4 images are not loaded on this device"))
}

impl Qwen4Kernels for CudaDevice {
    unsafe fn q4_ngram_gather(&self, p: &NgramGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_gather(self.gpu(), p) }
    }
    unsafe fn q4_ngram_gate(&self, p: &NgramGateParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_gate(self.gpu(), p) }
    }
    unsafe fn q4_ngram_inject(&self, p: &NgramInjectParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.ngram_inject(self.gpu(), p) }
    }
    unsafe fn q4_mix_in(&self, p: &MixInParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_in(self.gpu(), p) }
    }
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_act(self.gpu(), p) }
    }
    unsafe fn q4_mix_out(&self, p: &MixOutParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.mix_out(self.gpu(), p) }
    }
    unsafe fn q4_dn_norm(&self, p: &DnNormParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.dn_norm(self.gpu(), p) }
    }
    unsafe fn q4_dn_widen(&self, p: &DnWidenParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.ops.dn_widen(self.gpu(), p) }
    }
    unsafe fn q4_route(&self, p: &RouteParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.route(self.gpu(), p) }
    }
    unsafe fn q4_quant_gather(&self, p: &QuantGatherParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.quant_gather(self.gpu(), p) }
    }
    unsafe fn q4_swiglu_quant(&self, p: &SwigluQuantParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.swiglu_quant(self.gpu(), p) }
    }
    unsafe fn q4_lin8_expert(&self, p: &Lin8ExpertParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.lin8_expert(self.gpu(), p) }
    }
    unsafe fn q4_moe_finalize(&self, p: &MoeFinalizeParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.moe_finalize(self.gpu(), p) }
    }
    unsafe fn q4_moe_groups(&self, p: &MoeGroupsParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.moe.moe_groups(self.gpu(), p) }
    }
    unsafe fn q4_index_raw(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_raw(self.gpu(), p) }
    }
    unsafe fn q4_index_compress(&self, p: &IndexKeyParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_compress(self.gpu(), p) }
    }
    unsafe fn q4_index_score(&self, p: &IndexScoreParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_score(self.gpu(), p) }
    }
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.index_select(self.gpu(), p) }
    }
    unsafe fn q4_attend_list(&self, p: &AttendListParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.attend_list(self.gpu(), p) }
    }
    unsafe fn q4_list_pages(&self, p: &ListPagesParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { images(self)?.index.list_pages(self.gpu(), p) }
    }
}
