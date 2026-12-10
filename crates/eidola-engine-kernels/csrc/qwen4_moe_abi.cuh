// Parameter structs of the Qwen4 mixture-of-experts kernels, with the
// conventions of `qwen4_abi.cuh`; mirrored by `eidola-engine-cuda`'s
// `src/qwen4/abi.rs`.
//
// A token's routed (token, rank) pairs are numbered `token · top_k + rank`.
// The permutation (`eidola_moe_permute`, `engine_ops.cu`) places pair `i` at
// row `row_of[i]` of the experts' row space (`m_pad` rows, expert-major, each
// expert's rows starting at a multiple of 128) from the router's
// `experts[i]`. Activation scales are `[k / 128][m_pad]`, as `QwQuantParams`.
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4_abi.cuh"
#include "qwen_abi.cuh"

// A pair placed at or past `m_pad` (its row is not written).
constexpr uint32_t QW4_STATUS_BAD_PAIR = 0x1000u;
// An expert's run of rows the permutation's layout cannot place (its group is
// written empty).
constexpr uint32_t QW4_STATUS_BAD_GROUPS = 0x4000u;

// Most experts a router scores, and most it picks a token.
constexpr uint32_t QW4_EXPERTS_MAX = 256;
constexpr uint32_t QW4_TOP_K_MAX = 16;

// The router (`moe::route`), a row a block: `p = softmax(l)` in f32 over the
// row's BF16 logits (the maximum subtracted, `exp32`, the normaliser summed in
// the pinned order, each divided by it); the `top_k` largest `p` by
// `f32::total_cmp`, ties to the lower expert, in rank order into `experts`;
// their weights `bf16(p / Σ chosen p)` (the sum in rank order) with
// `norm_topk`, else `bf16(p)`, into `weights` (f32 holding BF16 values).
struct Qw4RouteParams {
  const uint16_t* logits;  // [rows, logits_stride]
  int32_t* experts;        // [rows, top_k]
  float* weights;          // [rows, top_k]
  uint32_t rows;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t logits_stride;
  uint32_t norm_topk;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4RouteParams, 48);
QW_ABI_FIELD(Qw4RouteParams, rows, 24);
QW_ABI_FIELD(Qw4RouteParams, norm_topk, 40);

// The routed experts' input (`lin8_rows`' quantiser over the gathered rows):
// each token row of `x` quantised as `eidola_qwen_quant` quantises it
// (`linear::act_quant`: per 128-block `s = amax / 448`, codes `E4M3(x / s)`),
// the codes into row `row_of[token · top_k + j]` of `codes` and the scales
// into that row of `scales`, for every rank `j`.
struct Qw4QuantGatherParams {
  const uint16_t* x;       // [rows, x_stride]
  const int32_t* row_of;   // [rows, top_k]
  uint8_t* codes;          // [m_pad, k]
  float* scales;           // [k / 128, m_pad]
  uint32_t* status;        // QW4_STATUS_BAD_PAIR
  uint32_t rows;
  uint32_t k;
  uint32_t top_k;
  uint32_t x_stride;
  uint32_t m_pad;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4QuantGatherParams, 64);
QW_ABI_FIELD(Qw4QuantGatherParams, rows, 40);
QW_ABI_FIELD(Qw4QuantGatherParams, m_pad, 56);

// The small-row placement and input quantiser in one launch. Stable expert
// runs are padded to 128 rows, as eidola_moe_permute; gather.row_of is written.
// At most 128 routed pairs, each expert id in 0..256 (invalid ids are unplaced).
struct Qw4PermuteGatherParams {
  Qw4QuantGatherParams gather;
  const int32_t* experts;
  int32_t* ends;
};
QW_ABI_STRUCT(Qw4PermuteGatherParams, 80);
QW_ABI_FIELD(Qw4PermuteGatherParams, experts, 64);

// The experts' SwiGLU and the down projection's quantiser (`moe::swiglu`,
// `act_quant`): for each pair's row `row_of[i]`, from that row of the gate and
// up products `[g ‖ u]` (BF16, `inter` columns each),
// `h = bf16(bf16(silu(g)) · u)`, quantised per 128-block into that row of
// `codes` and `scales`.
struct Qw4SwigluQuantParams {
  const uint16_t* gu;      // [m_pad, gu_stride]
  const int32_t* row_of;   // [pairs]
  uint8_t* codes;          // [m_pad, inter]
  float* scales;           // [inter / 128, m_pad]
  uint32_t* status;        // QW4_STATUS_BAD_PAIR
  uint32_t pairs;
  uint32_t inter;
  uint32_t gu_stride;
  uint32_t m_pad;
};
QW_ABI_STRUCT(Qw4SwigluQuantParams, 56);
QW_ABI_FIELD(Qw4SwigluQuantParams, pairs, 40);
QW_ABI_FIELD(Qw4SwigluQuantParams, m_pad, 52);

// The exact profile's expert GEMM (`linear::lin8_rows` per expert): for each
// pair `i`, row `r = row_of[i]` of the output from row `r` of the codes and
// expert `e = experts[i]`'s weight, per output the 128-blocks ascending,
// `acc + (dot · s_a) · s_w`, then BF16. Expert `e`'s weight is
// `w + e · n · k` (`[n, k]` codes) and its scales `w_scales + e · (k / 128) ·
// (n / 128)` (`[k / 128][n / 128]`).
struct Qw4Lin8ExpertParams {
  const uint8_t* a;        // [m_pad, k]
  const float* a_scales;   // [k / 128, m_pad]
  const uint8_t* w;        // [num_experts, n, k]
  const float* w_scales;   // [num_experts, k / 128, n / 128]
  const int32_t* row_of;   // [pairs]
  const int32_t* experts;  // [pairs]
  uint16_t* out;           // [m_pad, out_stride]
  uint32_t* status;        // QW4_STATUS_BAD_PAIR
  uint32_t pairs;
  uint32_t n;
  uint32_t k;
  uint32_t m_pad;
  uint32_t out_stride;
  uint32_t num_experts;
};
QW_ABI_STRUCT(Qw4Lin8ExpertParams, 88);
QW_ABI_FIELD(Qw4Lin8ExpertParams, pairs, 64);
QW_ABI_FIELD(Qw4Lin8ExpertParams, num_experts, 84);

// The block's output and the residual combine (`moe::moe` steps 3 and 4 after
// the products, `mixer::combine`, then the next mixer's norm), per row and
// stream `s`: `routed = bf16(Σ_j bf16(y[row_of[row · top_k + j]] · w_j))`, the
// sum in rank order from +0; `σ = bf16(sigmoid(gate))`;
// `out = bf16(routed + bf16(σ · z))`; `H_s ← bf16(H_s + bf16(out · β_s))`;
// then, with `hn`, `Hn_s = zrms(H_s; norm_s)`.
struct Qw4MoeFinalizeParams {
  uint16_t* h;               // [rows, h_stride]
  const uint16_t* y;         // [m_pad, y_stride]: the experts' outputs
  const int32_t* row_of;     // [rows, top_k]
  const float* weights;      // [rows, top_k]
  const uint16_t* z;         // [rows, z_stride]: the shared expert's output
  const uint16_t* gate;      // [rows, gate_stride]: bf16(w_g · x)
  const uint16_t* beta;      // [rows, beta_stride]
  const float* norm;         // [streams · hidden], with `hn`
  uint16_t* hn;              // [rows, hn_stride] or null
  uint32_t* status;          // QW4_STATUS_BAD_PAIR (the pair reads as zeros)
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
  uint32_t top_k;
  uint32_t h_stride;
  uint32_t y_stride;
  uint32_t z_stride;
  uint32_t gate_stride;
  uint32_t beta_stride;
  uint32_t hn_stride;
  uint32_t m_pad;
  float eps;
};
QW_ABI_STRUCT(Qw4MoeFinalizeParams, 128);
QW_ABI_FIELD(Qw4MoeFinalizeParams, rows, 80);
QW_ABI_FIELD(Qw4MoeFinalizeParams, eps, 124);

// The fast profile's grouped expert GEMM's per-group arrays
// (`cutlass_fp8_blockwise_grouped`), written on the device from the
// permutation's layout so the GEMM needs no host round trip: expert `e`'s rows
// are `start_e .. ends[e]` of the experts' row space, `start_0 = 0` and
// `start_e = ends[e − 1]` rounded up to 128 (`eidola_moe_permute`'s grouped
// layout). Per GEMM, group `e` of `arrays` is that expert's weight against
// those rows, its output their rows of `out`; the arrays lie in one buffer,
// in this order, each starting at a multiple of 16 bytes (the gaps zero):
// problem shapes `(n, rows, k)` (3 × int32), weight pointers, weight row
// strides (int64 `k`), activation pointers (`a + start · k`), activation
// strides (int64 `k`), weight-scale pointers (expert `e`'s
// `[k / 128][n / 128]`), their layouts (int32 `nb, kb, 1, nb, nb · kb`),
// activation-scale pointers (`a_scales + 4 · start`), their layouts (int32
// `rows, kb, 1, m_pad, m_pad · kb`), output pointers
// (`out + 2 · start · out_stride`), output strides (int64 `out_stride`);
// `kb = k / 128`, `nb = ⌈n / 128⌉`. An expert whose run is not inside
// `0 .. m_pad` (or follows a negative end) is written as an empty group at
// row 0, with QW4_STATUS_BAD_GROUPS. Mirrored by `eidola-engine-cuda`'s
// `GroupArrays::write`.
struct Qw4GroupGemm {
  const uint8_t* w;          // [experts, n, k]
  const float* w_scales;     // [experts, k / 128, n / 128]
  const uint8_t* a;          // [m_pad, k]
  const float* a_scales;     // [k / 128, m_pad]
  uint16_t* out;             // [m_pad, out_stride]
  uint8_t* arrays;           // the per-group arrays of `experts` groups
  uint32_t n;
  uint32_t k;
  uint32_t out_stride;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4GroupGemm, 64);
QW_ABI_FIELD(Qw4GroupGemm, n, 48);

// Most GEMMs one launch writes the arrays of (an expert MLP's two).
constexpr uint32_t QW4_GROUP_GEMMS_MAX = 2;

struct Qw4MoeGroupsParams {
  const int32_t* ends;       // [experts]: the end of each expert's rows
  uint32_t* status;          // QW4_STATUS_BAD_GROUPS
  Qw4GroupGemm gemm[QW4_GROUP_GEMMS_MAX];
  uint32_t experts;
  uint32_t m_pad;
  uint32_t gemms;
  uint32_t reserved;
};
QW_ABI_STRUCT(Qw4MoeGroupsParams, 160);
QW_ABI_FIELD(Qw4MoeGroupsParams, gemm, 16);
QW_ABI_FIELD(Qw4MoeGroupsParams, experts, 144);

// The experts' input quantiser and the grouped GEMM's per-group arrays in one
// launch (`eidola_qwen4_quant_gather_groups`): what `gather` and `groups` each
// write, alone. The two read and write disjoint arrays, both after the
// permutation.
struct Qw4GatherGroupsParams {
  Qw4QuantGatherParams gather;
  Qw4MoeGroupsParams groups;
};
QW_ABI_STRUCT(Qw4GatherGroupsParams, 224);
QW_ABI_FIELD(Qw4GatherGroupsParams, groups, 64);

// The router's logits by the skinny GEMM and the router over them, in one
// launch (`eidola_qwen4_skinny_route`, `qwen4_skinny.cu`, up to 8 rows):
// `gemm` writes BF16 rows (one range of K) that `route` reads as its logits;
// `done` is a word that is zero before the launch and is zero again after it,
// the blocks' count of those finished, by which the last runs the router.
struct Qw4SkinnyRouteParams {
  Qw4SkinnyParams gemm;
  Qw4RouteParams route;
  uint32_t* done;
  uint64_t reserved;
};
QW_ABI_STRUCT(Qw4SkinnyRouteParams, 112);
QW_ABI_FIELD(Qw4SkinnyRouteParams, route, 48);
QW_ABI_FIELD(Qw4SkinnyRouteParams, done, 96);
