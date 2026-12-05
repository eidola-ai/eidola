//! The Qwen4 kernel families on [`HostDevice`]: each launch through its family's grid
//! function, then the host function the device was given for `qwen4_<family>` (the
//! kernels' own bodies compiled for the host, `oracle/qwen4_launch_host.cc`, in the
//! tests).
//!
//! The fast profile's BF16 GEMMs have no host body. A device planning as the fast
//! profile does ([`HostDevice::planning_fast`]) refuses what the GPU's forms refuse and
//! computes each as the exact linear: its rows, or for a split of `s` parts each value
//! `v` of those rows as `(2 − s) · v` in the first part and `v` in every other, so that a
//! consumer's sum of the parts is exactly `v` and a consumer that misses a part or
//! misreads its rows does not get it. The fast profile's launches then compute the exact
//! profile's values, which is what its plans' tests compare.

use super::abi::*;
use super::cutlass::gemm_args;
use super::device::Qwen4Kernels;
use super::kernels::*;
use crate::mimo::gemm::GemmKind;
use crate::qwen::QwenDevice;
use crate::qwen::QwenProfile;
use crate::qwen::abi::LinearParams;
use crate::qwen::host::HostDevice;
use crate::qwen::kernels::linear_grid;
use crate::{CudaError, Result};

impl Qwen4Kernels for HostDevice {
    unsafe fn q4_ngram_gather(&self, p: &NgramGatherParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_ngram_gather", p, ngram_gather_grid(p))
    }
    unsafe fn q4_ngram_gate(&self, p: &NgramGateParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_ngram_gate", p, ngram_gate_grid(p))
    }
    unsafe fn q4_ngram_inject(&self, p: &NgramInjectParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_ngram_inject", p, ngram_inject_grid(p))
    }
    unsafe fn q4_mix_in(&self, p: &MixInParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_mix_in", p, mix_in_grid(p))
    }
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_mix_act", p, mix_act_grid(p))
    }
    unsafe fn q4_mix_out(&self, p: &MixOutParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_mix_out", p, mix_out_grid(p))
    }
    unsafe fn q4_dn_norm(&self, p: &DnNormParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_dn_norm", p, dn_norm_grid(p))
    }
    unsafe fn q4_dn_widen(&self, p: &DnWidenParams) -> Result<()> {
        if p.heads == 0 {
            return Ok(());
        }
        self.run("qwen4_dn_widen", p, dn_widen_grid(p))
    }
    unsafe fn q4_route(&self, p: &RouteParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_route", p, route_grid(p))
    }
    unsafe fn q4_quant_gather(&self, p: &QuantGatherParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_quant_gather", p, quant_gather_grid(p))
    }
    unsafe fn q4_swiglu_quant(&self, p: &SwigluQuantParams) -> Result<()> {
        if p.pairs == 0 {
            return Ok(());
        }
        self.run("qwen4_swiglu_quant", p, swiglu_quant_grid(p))
    }
    unsafe fn q4_lin8_expert(&self, p: &Lin8ExpertParams) -> Result<()> {
        if p.pairs == 0 {
            return Ok(());
        }
        self.run("qwen4_lin8_expert", p, lin8_expert_grid(p))
    }
    unsafe fn q4_moe_finalize(&self, p: &MoeFinalizeParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_moe_finalize", p, moe_finalize_grid(p))
    }
    unsafe fn q4_index_raw(&self, p: &IndexKeyParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_index_raw", p, index_raw_grid(p))
    }
    unsafe fn q4_index_compress(&self, p: &IndexKeyParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_index_compress", p, index_compress_grid(p))
    }
    unsafe fn q4_index_score(&self, p: &IndexScoreParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_index_score", p, index_score_grid(p))
    }
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_index_select", p, index_select_grid(p))
    }
    unsafe fn q4_gemm_bf16(&self, p: &LinearParams, kind: GemmKind) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        gemm_args(p, kind)?;
        if self.profile() != QwenProfile::Fast {
            return Err(CudaError::new("the fast BF16 GEMMs are the fast profile's"));
        }
        let GemmKind::Bf16Split(splits) = kind else {
            return self.run("linear", p, linear_grid(p));
        };
        let (rows, n) = (p.rows as usize, p.n as usize);
        let mut out = vec![0u16; rows * n];
        let q = LinearParams {
            out: out.as_mut_ptr() as u64,
            out_f32: 0,
            ..*p
        };
        self.run("linear", &q, linear_grid(&q))?;
        // SAFETY: the caller's `splits · rows · n` f32 at `p.out`.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(p.out as *mut f32, splits as usize * rows * n)
        };
        // Small multiples of a BF16 value, and their running sums, are exact in f32.
        let first = 2.0 - splits as f32;
        for (j, part) in dst.chunks_exact_mut(rows * n).enumerate() {
            let m = if j == 0 { first } else { 1.0 };
            for (d, &v) in part.iter_mut().zip(&out) {
                *d = m * f32::from_bits(u32::from(v) << 16);
            }
        }
        Ok(())
    }
}
