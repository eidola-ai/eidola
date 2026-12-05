//! The Qwen4 kernel families on [`HostDevice`]: each launch through its family's grid
//! function, then the host function the device was given for `qwen4_<family>` (the
//! kernels' own bodies compiled for the host, `oracle/qwen4_launch_host.cc`, in the
//! tests).

use super::abi::*;
use super::device::Qwen4Kernels;
use super::kernels::*;
use crate::Result;
use crate::qwen::host::HostDevice;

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
    unsafe fn q4_moe_groups(&self, p: &MoeGroupsParams) -> Result<()> {
        if p.experts == 0 {
            return Ok(());
        }
        self.run("qwen4_moe_groups", p, moe_groups_grid(p))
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
    unsafe fn q4_attend_list(&self, p: &AttendListParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_attend_list", p, attend_list_grid(p))
    }
    unsafe fn q4_list_pages(&self, p: &ListPagesParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_list_pages", p, list_pages_grid(p))
    }
}
