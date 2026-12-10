//! The Qwen4 kernel families on [`HostDevice`]: each launch through its family's grid
//! function, then the host function the device was given for `qwen4_<family>` (the
//! kernels' own bodies compiled for the host, `oracle/qwen4_launch_host.cc`, in the
//! tests).
//!
//! The fast profile's BF16 GEMMs have no host body. A device planning as the fast
//! profile does ([`HostDevice::planning_fast`]) refuses what the GPU's forms refuse and
//! computes each (and the router logits' GEMM of the fused router, before its router) as
//! the exact linear: its rows, or for a split of `s` parts each value
//! `v` of those rows as `(2 − s) · v` in the first part and `v` in every other, so that a
//! consumer's sum of the parts is exactly `v` and a consumer that misses a part or
//! misreads its rows does not get it. The fast profile's launches then compute the exact
//! profile's values, which is what its plans' tests compare. The routed pairs' placement
//! is MiMo's host form of it (`expert_placement`), and the grouped expert GEMM the exact
//! expert GEMM over the placed rows, after the same reading of the placement's groups
//! the GPU makes. The fast DeltaNet recurrence is the exact one (both forms the general
//! form's body); its own body runs on the host in `tests/qwen4_kernels_host.rs`. The
//! fast sampler draws the serving core's tokens through its launches, or on a device
//! made by [`HostDevice::fast_sampling`] runs its own body.

use super::abi::*;
use super::cutlass::{ExpertGemmArgs, PermuteArgs, counts_of_ends, gemm_args};
use super::device::Qwen4Kernels;
use super::kernels::*;
use super::list::{ListAttnArgs, ListPagesArgs, PagesAttnArgs};
use super::sampler::{decide_grid, sample_grid};
use crate::deltanet::{DnRecParams, dn_rec_grid};
use crate::mimo::attention::AttnLayer;
use crate::mimo::engine_ops::{expert_placement, permute_grid};
use crate::mimo::gemm::GemmKind;
use crate::qwen::QwenDevice;
use crate::qwen::QwenProfile;
use crate::qwen::abi::AttnParams;
use crate::qwen::abi::LinearParams;
use crate::qwen::host::HostDevice;
use crate::qwen::kernels::QwenKernels;
use crate::qwen::kernels::linear_grid;
use crate::sampler::{STATUS_NON_FINITE, SampleRow};
use crate::{CudaError, Result};
use eidola_engine::sampling::{self, Logits, SamplingParams};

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
        self.run("qwen4_mix_in_vec", p, mix_in_vec_grid(p))
    }
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_mix_act", p, mix_act_grid(p))
    }
    unsafe fn q4_mixer_up(&self, p: &MixerUpParams) -> Result<()> {
        if p.act.rows == 0 {
            return Ok(());
        }
        if self.profile() != QwenProfile::Fast {
            return Err(CudaError::new("the fused mixer is the fast profile's"));
        }
        self.run("qwen4_mixer_up", p, mixer_up_grid(p))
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
    unsafe fn q4_dn_in(&self, p: &DnInParams) -> Result<()> {
        let grid = dn_in_vec_grid(p);
        if matches!(grid, Ok([0, _, _])) {
            return Ok(());
        }
        self.run("qwen4_dn_in_vec", p, grid)
    }
    unsafe fn q4_dn_out(&self, p: &DnOutParams) -> Result<()> {
        let grid = dn_out_vec_grid(p);
        if matches!(grid, Ok([0, _, _])) {
            return Ok(());
        }
        self.run("qwen4_dn_out_vec", p, grid)
    }
    unsafe fn q4_dn_rec(&self, p: &DnRecParams) -> Result<()> {
        if p.seq_count == 0 {
            return Ok(());
        }
        self.run("dn_rec", p, dn_rec_grid(p))
    }
    unsafe fn q4_dn_rec_short(&self, p: &DnRecParams) -> Result<()> {
        // SAFETY: the caller's.
        unsafe { self.q4_dn_rec(p) }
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
        self.run("qwen4_moe_finalize_vec", p, moe_finalize_vec_grid(p))
    }
    unsafe fn q4_moe_groups(&self, p: &MoeGroupsParams) -> Result<()> {
        if p.experts == 0 {
            return Ok(());
        }
        self.run("qwen4_moe_groups", p, moe_groups_grid(p))
    }
    unsafe fn q4_quant_gather_groups(&self, p: &GatherGroupsParams) -> Result<()> {
        if p.groups.experts == 0 {
            return Ok(());
        }
        self.run("qwen4_quant_gather_groups", p, quant_gather_groups_grid(p))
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
        if index_score_takes_groups(p) {
            self.run("qwen4_index_score_groups", p, index_score_groups_grid(p))
        } else {
            self.run("qwen4_index_score", p, index_score_grid(p))
        }
    }
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_index_select", p, index_select_grid(p))
    }
    unsafe fn q4_gemm_bf16(&self, p: &LinearParams, kind: GemmKind) -> Result<()> {
        if self.record(&(*p, kind), |d, &(p, kind)| unsafe {
            d.q4_gemm_bf16(&p, kind)
        }) {
            return Ok(());
        }
        self.nested("q4_gemm_bf16", &(p, kind), || {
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
        })
    }
    unsafe fn q4_skinny_route(&self, p: &SkinnyRouteParams) -> Result<()> {
        if self.record(p, |d, p| unsafe { d.q4_skinny_route(p) }) {
            return Ok(());
        }
        self.nested("q4_skinny_route", p, || {
            if p.gemm.rows == 0 {
                return Ok(());
            }
            skinny_route_grid(p)?;
            if self.profile() != QwenProfile::Fast {
                return Err(CudaError::new("the fused router is the fast profile's"));
            }
            let g = &p.gemm;
            let linear = LinearParams {
                x: g.x,
                w: g.w,
                out: g.out,
                rows: g.rows,
                n: g.n,
                k: g.k,
                x_stride: g.k,
                out_stride: g.n,
                out_f32: 0,
            };
            // SAFETY: the caller's rows, weight, logits and router outputs.
            unsafe {
                self.q4_gemm_bf16(&linear, GemmKind::Bf16Out)?;
                self.q4_route(&p.route)
            }
        })
    }
    unsafe fn q4_permute_gather(&self, p: &PermuteGatherParams) -> Result<()> {
        if self.record(p, |d, p| unsafe { d.q4_permute_gather(p) }) {
            return Ok(());
        }
        self.nested("q4_permute_gather", p, || {
            permute_gather_grid(p)?;
            let pairs = p.gather.rows as usize * p.gather.top_k as usize;
            // SAFETY: the caller's pairs of expert IDs and rows and 256 expert ends.
            let (ids, row_of, ends) = unsafe {
                (
                    std::slice::from_raw_parts(p.experts as *const i32, pairs),
                    std::slice::from_raw_parts_mut(p.gather.row_of as *mut i32, pairs),
                    std::slice::from_raw_parts_mut(
                        p.ends as *mut i32,
                        crate::mimo::support::EXPERTS,
                    ),
                )
            };
            let (rows, grouped) = expert_placement(ids);
            for (r, &x) in row_of.iter_mut().zip(&rows) {
                if x >= 0 {
                    *r = x;
                }
            }
            ends.copy_from_slice(&grouped);
            // SAFETY: the placement above and the caller's quantiser arrays.
            unsafe { self.q4_quant_gather(&p.gather) }
        })
    }
    unsafe fn q4_permute(&self, p: &PermuteArgs) -> Result<()> {
        if self.record(p, |d, p| unsafe { d.q4_permute(p) }) {
            return Ok(());
        }
        self.nested("q4_permute", p, || {
            permute_grid(p.rows, p.top_k, p.m_pad, p.scratch)?;
            let pairs = p.rows as usize * p.top_k as usize;
            // SAFETY: the caller's `pairs` experts and rows and 256 ends.
            let (ids, row_of, ends) = unsafe {
                (
                    std::slice::from_raw_parts(p.experts as *const i32, pairs),
                    std::slice::from_raw_parts_mut(p.row_of as *mut i32, pairs),
                    std::slice::from_raw_parts_mut(
                        p.ends as *mut i32,
                        crate::mimo::support::EXPERTS,
                    ),
                )
            };
            let (rows, grouped) = expert_placement(ids);
            for (r, &x) in row_of.iter_mut().zip(&rows) {
                if x >= 0 {
                    *r = x;
                }
            }
            ends.copy_from_slice(&grouped);
            Ok(())
        })
    }
    /// Every row of every group the placement's ends describe, against its group's
    /// expert, as the grouped GEMM computes them.
    unsafe fn q4_expert_gemm(&self, g: &ExpertGemmArgs) -> Result<()> {
        if self.record(g, |d, p| unsafe { d.q4_expert_gemm(p) }) {
            return Ok(());
        }
        self.nested("q4_expert_gemm", g, || {
            if self.profile() != QwenProfile::Fast {
                return Err(CudaError::new(
                    "the grouped expert GEMM is the fast profile's",
                ));
            }
            // SAFETY: the placement's `num_experts` ends.
            let ends =
                unsafe { std::slice::from_raw_parts(g.ends as *const i32, g.num_experts as usize) };
            let e = &g.gemm;
            let (mut rows, mut experts) = (Vec::new(), Vec::new());
            for (x, group) in e.groups(&counts_of_ends(ends)?)?.iter().enumerate() {
                group.check()?;
                let start = (group.a - e.a) / u64::from(e.k);
                for r in 0..u64::from(group.rows) {
                    rows.push(
                        i32::try_from(start + r).map_err(|_| CudaError::new("row past i32"))?,
                    );
                    experts.push(i32::try_from(x).map_err(|_| CudaError::new("expert past i32"))?);
                }
            }
            let p = Lin8ExpertParams {
                a: e.a,
                a_scales: e.a_scales,
                w: e.w,
                w_scales: e.w_scales,
                row_of: rows.as_ptr() as u64,
                experts: experts.as_ptr() as u64,
                out: e.out,
                status: g.status,
                pairs: u32::try_from(rows.len()).map_err(|_| CudaError::new("too many rows"))?,
                n: e.n,
                k: e.k,
                m_pad: e.m_pad,
                out_stride: e.out_stride,
                num_experts: g.num_experts,
            };
            // SAFETY: the caller's operands over the groups' rows, and this call's rows and
            // experts.
            unsafe { self.q4_lin8_expert(&p) }
        })
    }
    fn q4_grouped_workspace(&self) -> usize {
        0
    }
    unsafe fn q4_list_pages(&self, p: &ListPagesArgs) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        let params = p.params();
        self.run("qwen4_list_pages", &params, list_pages_grid(&params))
    }
    /// The pass checked as a GPU would launch it, then every request's queries through
    /// the exact attention, each over its keys gathered from the request's pages in order.
    unsafe fn q4_fa2(&self, a: &ListAttnArgs) -> Result<()> {
        if self.record(a, |d, p| unsafe { d.q4_fa2(p) }) {
            return Ok(());
        }
        self.nested("q4_fa2", a, || {
            let f = &a.fa2;
            // SAFETY: the caller's view.
            unsafe { self.fa2(f)? };
            let (v, l) = (&f.view, &f.layer);
            let (nq, hd) = (f.num_qo_heads, a.head_dim);
            // SAFETY: a sink per query head.
            let sinks = unsafe { std::slice::from_raw_parts(l.sink as *const f32, nq as usize) };
            if sinks.iter().any(|&s| s != f32::NEG_INFINITY) {
                return Err(CudaError::new("FA2 sinks other than -inf"));
            }
            let n_req = v.shape.num_requests as usize;
            // SAFETY: the view's arrays, of their requests' lengths.
            let (q_indptr, indptr, last) = unsafe {
                (
                    std::slice::from_raw_parts(v.q_indptr as *const u32, n_req + 1),
                    std::slice::from_raw_parts(v.indptr as *const u32, n_req + 1),
                    std::slice::from_raw_parts(v.last_page_len as *const u32, n_req),
                )
            };
            for i in 0..n_req {
                let (ql, qh) = (q_indptr[i], q_indptr[i + 1]);
                let (lo, hi) = (indptr[i] as usize, indptr[i + 1] as usize);
                if qh == ql || hi == lo {
                    continue;
                }
                // SAFETY: the request's pages.
                let pages = unsafe {
                    std::slice::from_raw_parts((v.indices as *const u32).add(lo), hi - lo)
                };
                let kv_len = (hi - lo - 1) * l.page_size as usize + last[i] as usize;
                let n = (qh - ql) as usize;
                for j in 0..n {
                    let one = One {
                        q: f.q,
                        o: f.o,
                        q_heads: nq,
                        head_dim: hd,
                        scale: f.scale,
                    };
                    // SAFETY: the request's query rows and pages.
                    unsafe {
                        attend_one(
                            self,
                            &one,
                            l,
                            u64::from(ql) + j as u64,
                            pages,
                            kv_len + j + 1 - n,
                        )?
                    };
                }
            }
            Ok(())
        })
    }
    /// The kernel's body on a device made by [`HostDevice::fast_sampling`]; otherwise
    /// each row's serving-core token (`eidola_engine::sampling::sample`), refusing and
    /// flagging what the kernel refuses and flags.
    unsafe fn q4_sample(&self, p: &SampleParams) -> Result<()> {
        let grid = sample_grid(p);
        if matches!(grid, Ok([0, _, _])) {
            return Ok(());
        }
        if self.runs_fast_sampler() {
            return self.run("qwen4_sample", p, grid);
        }
        if self.record(p, |d, p| unsafe { d.q4_sample(p) }) {
            return Ok(());
        }
        grid?;
        self.nested("q4_sample", p, || {
            for set in 0..2 {
                for r in 0..p.num_rows[set] as usize {
                    // SAFETY: the caller's rows, logit rows, tokens and status word.
                    unsafe {
                        let row =
                            std::ptr::read_unaligned((p.rows[set] as *const SampleRow).add(r));
                        let params = SamplingParams::new(
                            row.temperature,
                            row.top_k,
                            row.top_p,
                            row.min_p,
                            row.seed,
                        )
                        .map_err(|e| CudaError::new(format!("a sample row: {e:?}")))?;
                        let at = p.logits + u64::from(row.logit_row) * p.logits_stride * 4;
                        let l = std::slice::from_raw_parts(at as *const f32, p.n as usize);
                        let token = if l.iter().any(|v| v.is_nan() || *v == f32::INFINITY)
                            || (!params.is_greedy() && l.iter().all(|v| *v == f32::NEG_INFINITY))
                        {
                            *(p.status as *mut u32) |= STATUS_NON_FINITE;
                            0
                        } else {
                            sampling::sample(Logits::new(l, p.n), &params, u64::from(row.position))
                        };
                        *(p.tokens[set] as *mut u32).add(r) = token;
                    }
                }
            }
            Ok(())
        })
    }
    unsafe fn q4_sample_decide(&self, p: &SampleDecideParams) -> Result<()> {
        if p.rows == 0 {
            return Ok(());
        }
        self.run("qwen4_sample_decide", p, decide_grid(p))
    }
    fn q4_graphs(&self) -> bool {
        true
    }
    /// The exact core over every row's pages in place, as many rows a launch as the
    /// scores scratch holds.
    unsafe fn q4_attend_pages(&self, p: &PagesAttnArgs) -> Result<()> {
        let chunk = p.gather.rows.max(1);
        for first in (0..p.rows).step_by(chunk as usize) {
            let params = p.params(first, chunk.min(p.rows - first));
            self.run("qwen4_attend_pages", &params, attend_pages_grid(&params))?;
        }
        Ok(())
    }
}

/// The queries and outputs a host attention reads and writes.
struct One {
    q: u64,
    o: u64,
    q_heads: u32,
    head_dim: u32,
    scale: f32,
}

/// Query row `qr` over the first `kl` keys of `pages` in `l`'s view, through the exact
/// attention core over a block holding them in order.
///
/// # Safety
///
/// The rows and pages lie in live host memory.
unsafe fn attend_one(
    dev: &HostDevice,
    one: &One,
    l: &AttnLayer,
    qr: u64,
    pages: &[u32],
    kl: usize,
) -> Result<()> {
    let (nq, hd) = (one.q_heads, one.head_dim);
    let kvw = (l.num_kv_heads * hd) as usize;
    let ps = l.page_size as usize;
    if pages.len() != kl.div_ceil(ps) {
        return Err(CudaError::new(format!(
            "{kl} keys over {} pages",
            pages.len()
        )));
    }
    let mut pool = vec![0u16; 2 * kl * kvw];
    for x in 0..kl {
        let page = u64::from(pages[x / ps]);
        let at =
            |base: u64, stride: u32| base + 2 * (page * u64::from(stride) + (x % ps * kvw) as u64);
        // SAFETY: the page's position rows of K and V.
        unsafe {
            let k = std::slice::from_raw_parts(at(l.k_base, l.k_page_stride) as *const u16, kvw);
            let v = std::slice::from_raw_parts(at(l.v_base, l.v_page_stride) as *const u16, kvw);
            pool[x * kvw..(x + 1) * kvw].copy_from_slice(k);
            pool[(kl + x) * kvw..(kl + x + 1) * kvw].copy_from_slice(v);
        }
    }
    let kl32 = u32::try_from(kl).map_err(|_| CudaError::new("keys past u32"))?;
    let tables = [0u32];
    let positions = [kl32 - 1];
    let mut scores = vec![0f32; nq as usize * kl];
    let row_bytes = u64::from(nq * hd) * 2;
    let p = AttnParams {
        q: one.q + qr * row_bytes,
        pool: pool.as_ptr() as u64,
        tables: tables.as_ptr() as u64,
        positions: positions.as_ptr() as u64,
        out: one.o + qr * row_bytes,
        scores: scores.as_mut_ptr() as u64,
        rows: 1,
        q_heads: nq,
        kv_heads: l.num_kv_heads,
        head_dim: hd,
        q_stride: nq * hd,
        q_head_stride: hd,
        out_stride: nq * hd,
        table_stride: 1,
        layer: 0,
        layers: 1,
        block_size: kl32,
        score_stride: kl32,
        key_first: 0,
        scale: one.scale,
    };
    // SAFETY: this query's gathered keys, its own scores, the caller's rows.
    unsafe { dev.attention(&p) }
}
