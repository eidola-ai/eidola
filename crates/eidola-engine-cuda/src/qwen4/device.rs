//! A device the Qwen4 executor runs on: a [`QwenDevice`] (memory, copies, the cipher, the
//! host tier, and the Qwen-family kernels Qwen4 shares: the embedding, the norm, the exact
//! linear, the gates, the KV write, the exact attention, the DeltaNet's recurrence, the
//! row copy and the sampler) with the Qwen4 kernel families ([`Qwen4Kernels`]).
//!
//! Two implementations: [`crate::qwen::cuda::CudaDevice`] with the Qwen4 images loaded
//! ([`super::cuda`]) and [`crate::qwen::host::HostDevice`] ([`super::host`]).

use super::abi::*;
use super::cutlass::{ExpertGemmArgs, PermuteArgs};
use super::gdn_chunk::{GdnChunkParams, Slice};
use super::list::{ListAttnArgs, ListPagesArgs, PagesAttnArgs};
use crate::Result;
use crate::cutlass::gemm::GemmKind;
use crate::deltanet::DnRecParams;
use crate::qwen::QwenDevice;
use crate::qwen::abi::LinearParams;

/// The Qwen4 kernel families, one launch each. Every launch runs its family's grid
/// function ([`super::kernels`]) first; a launch over no rows launches nothing.
///
/// # Safety
///
/// Every method: each array the struct names is a live allocation of this device holding
/// what the kernel's header documents for the counts given, until the launch completes.
#[allow(clippy::missing_safety_doc)]
pub trait Qwen4Kernels {
    /// The hashed n-gram embedding.
    unsafe fn q4_ngram_gather(&self, p: &NgramGatherParams) -> Result<()>;
    /// The n-gram injection's gate.
    unsafe fn q4_ngram_gate(&self, p: &NgramGateParams) -> Result<()>;
    /// The n-gram injection's convolution and add.
    unsafe fn q4_ngram_inject(&self, p: &NgramInjectParams) -> Result<()>;
    /// The residual combine and the streams' norm.
    unsafe fn q4_mix_in(&self, p: &MixInParams) -> Result<()>;
    /// The mixer's bottleneck activations and stream weights.
    unsafe fn q4_mix_act(&self, p: &MixActParams) -> Result<()>;
    /// The mixer's block input.
    unsafe fn q4_mix_out(&self, p: &MixOutParams) -> Result<()>;
    /// The fast profile's mixer up projection of up to [`super::kernels::MIXER_UP_ROWS`]
    /// rows with the activations before it and the block input after it: what
    /// [`Qwen4Kernels::q4_mix_act`], the up projection's [`Qwen4Kernels::q4_gemm_bf16`]
    /// and [`Qwen4Kernels::q4_mix_out`] leave, but `a` and `u`.
    unsafe fn q4_mixer_up(&self, p: &MixerUpParams) -> Result<()>;
    /// The DeltaNet's sigmoid-gated norm.
    unsafe fn q4_dn_norm(&self, p: &DnNormParams) -> Result<()>;
    /// The DeltaNet's gate parameters widened to f32.
    unsafe fn q4_dn_widen(&self, p: &DnWidenParams) -> Result<()>;
    /// The DeltaNet's staging and per-position work before its recurrence (`qwen4_dn`):
    /// `eidola_qwen_dn_prep`'s values from the sources of the staged rows, and the staged
    /// rows.
    unsafe fn q4_dn_in(&self, p: &DnInParams) -> Result<()>;
    /// The DeltaNet's copies and gated norm after its recurrence (`qwen4_dn`).
    unsafe fn q4_dn_out(&self, p: &DnOutParams) -> Result<()>;
    /// The fast profile's DeltaNet recurrence (`qwen4_dn_rec`): the shared recurrence with
    /// each product fused into the sum it joins.
    unsafe fn q4_dn_rec(&self, p: &DnRecParams) -> Result<()>;
    /// [`Qwen4Kernels::q4_dn_rec`]'s bits in the form for runs of a few positions.
    unsafe fn q4_dn_rec_short(&self, p: &DnRecParams) -> Result<()>;
    /// The fast profile's chunked DeltaNet forward over `p.pieces` (`qwen4_gdn_chunk`), a
    /// block owning `slice`'s value columns. Each piece must pass
    /// [`super::gdn_chunk::check_piece`].
    unsafe fn q4_gdn_chunk(&self, p: &GdnChunkParams, slice: Slice) -> Result<()>;
    /// The side stream waits for the work queued so far: what
    /// [`Qwen4Kernels::q4_dn_rec_side`] launches next runs beside what is launched after
    /// this, until [`Qwen4Kernels::q4_join`]. Never inside a graph capture.
    unsafe fn q4_fork(&self) -> Result<()>;
    /// [`Qwen4Kernels::q4_dn_rec`] (or with `short` its short form) on the side stream,
    /// after a [`Qwen4Kernels::q4_fork`].
    unsafe fn q4_dn_rec_side(&self, p: &DnRecParams, short: bool) -> Result<()>;
    /// What is launched next waits for the side stream's work queued so far.
    unsafe fn q4_join(&self) -> Result<()>;
    /// The router.
    unsafe fn q4_route(&self, p: &RouteParams) -> Result<()>;
    /// The experts' input quantised into its pairs' rows.
    unsafe fn q4_quant_gather(&self, p: &QuantGatherParams) -> Result<()>;
    /// The experts' SwiGLU, quantised.
    unsafe fn q4_swiglu_quant(&self, p: &SwigluQuantParams) -> Result<()>;
    /// The exact expert GEMM over the pairs.
    unsafe fn q4_lin8_expert(&self, p: &Lin8ExpertParams) -> Result<()>;
    /// The block output summed into the residual streams, and their next norm.
    unsafe fn q4_moe_finalize(&self, p: &MoeFinalizeParams) -> Result<()>;
    /// The grouped expert GEMM's per-group arrays from the permutation's layout.
    unsafe fn q4_moe_groups(&self, p: &MoeGroupsParams) -> Result<()>;
    /// [`Qwen4Kernels::q4_quant_gather`] and [`Qwen4Kernels::q4_moe_groups`] in one
    /// launch.
    unsafe fn q4_quant_gather_groups(&self, p: &GatherGroupsParams) -> Result<()>;
    /// The rows' raw index keys into the X region.
    unsafe fn q4_index_raw(&self, p: &IndexKeyParams) -> Result<()>;
    /// The group keys the rows close.
    unsafe fn q4_index_compress(&self, p: &IndexKeyParams) -> Result<()>;
    /// The rows' scores of their complete groups.
    unsafe fn q4_index_score(&self, p: &IndexScoreParams) -> Result<()>;
    /// The groups each row reads.
    unsafe fn q4_index_select(&self, p: &IndexSelectParams) -> Result<()>;
    /// The fast profile's BF16 GEMM of `p` (dense rows) on the form `kind`
    /// ([`super::cutlass::bf16_kind`], [`super::cutlass::gemm_args`]):
    /// [`GemmKind::Bf16Out`] writes BF16 rows; [`GemmKind::Bf16`] f32 rows;
    /// [`GemmKind::Bf16Split`]`(s)` `s` arrays of `rows · n` f32 from `p.out`, array `j`
    /// the product over K's `j`-th `k / s` columns, which its consumer sums in order.
    unsafe fn q4_gemm_bf16(&self, p: &LinearParams, kind: GemmKind) -> Result<()>;
    /// The fast profile's router logits by the skinny GEMM (`p.gemm`, BF16 rows) and the
    /// router over them (`p.route`) in one launch: the values of
    /// [`Qwen4Kernels::q4_gemm_bf16`] on [`GemmKind::Bf16Out`] then
    /// [`Qwen4Kernels::q4_route`]. `p.done` is a word of this device's, zero before the
    /// launch and after it.
    unsafe fn q4_skinny_route(&self, p: &SkinnyRouteParams) -> Result<()>;
    /// The routed pairs' placement in the experts' row space ([`PermuteArgs`]).
    unsafe fn q4_permute(&self, p: &PermuteArgs) -> Result<()>;
    /// Small-row placement and input quantisation, with the same arrays as the two
    /// launches.
    unsafe fn q4_permute_gather(&self, p: &PermuteGatherParams) -> Result<()>;
    /// The fast profile's grouped FP8 expert GEMM over the placement ([`ExpertGemmArgs`]):
    /// each placed pair's row of `gemm.a` against its expert's weight into its row of
    /// `gemm.out`, BF16; rows no pair holds are computed and read by nothing.
    unsafe fn q4_expert_gemm(&self, g: &ExpertGemmArgs) -> Result<()>;
    /// The bytes [`ExpertGemmArgs::workspace`] holds on this device.
    fn q4_grouped_workspace(&self) -> usize;
    /// The page indices of every query's selection for its FA2 request
    /// ([`ListPagesArgs`]).
    unsafe fn q4_list_pages(&self, p: &ListPagesArgs) -> Result<()>;
    /// The fast profile's attention over the queries' lists: one FA2 pass
    /// ([`ListAttnArgs`]).
    unsafe fn q4_fa2(&self, a: &ListAttnArgs) -> Result<()>;
    /// The exact profile's attention over the queries' lists ([`PagesAttnArgs`]).
    unsafe fn q4_attend_pages(&self, p: &PagesAttnArgs) -> Result<()>;
    /// Whether a graph captured over the executor's launches replays them: no launch
    /// reads anything back to the host.
    fn q4_graphs(&self) -> bool;
}

/// A device the Qwen4 executor runs on.
pub trait Qwen4Device: QwenDevice + Qwen4Kernels {}

impl<D: QwenDevice + Qwen4Kernels> Qwen4Device for D {}
