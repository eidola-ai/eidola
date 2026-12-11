// Parameters of Qwen4's narrow expert GEMM (`qwen4_moe_narrow.cu`), with the
// conventions of `qwen4_moe_abi.cuh`; mirrored by `eidola-engine-cuda`'s
// `src/qwen4/abi.rs` (`MoeNarrowParams`).
#pragma once

#include <cstddef>
#include <cstdint>

#include "qwen4_moe_abi.cuh"

// Most 128-wide blocks of K the narrow GEMM takes: two accumulators of a
// 16-column product for each fill the tensor memory's 512 columns.
constexpr uint32_t QW4_NARROW_K_BLOCKS_MAX = 16;

// A TMA descriptor (`CUtensorMap`), encoded on the host.
struct alignas(64) Qw4TmaMap {
  uint8_t bytes[128];
};

// One expert GEMM of the step at up to 16 rows an expert: the weights, scales,
// activations and output of `Qw4GroupGemm`, the permutation's layout `ends`
// (as `Qw4MoeGroupsParams`), and two TMA descriptors: `w_map` over the weights as
// bytes `[experts · n, k]` and `a_map` over the activations `[m_pad, k]`, each a
// box of 128 bytes of K by 128 (weight) or 16 (activation) rows, 128-byte
// swizzle, out-of-bounds rows zero. `n` and `k` are multiples of 128, `k` at
// most 128 · QW4_NARROW_K_BLOCKS_MAX, `experts` at most QW4_EXPERTS_MAX; the
// launch's `slots` are at least the experts with rows, else
// QW4_STATUS_BAD_GROUPS. Its `ctas` blocks (the grid) take the `slots · n / 128`
// tiles in turn.
struct alignas(64) Qw4MoeNarrowParams {
  Qw4TmaMap w_map;
  Qw4TmaMap a_map;
  const float* w_scales;   // [experts, k / 128, n / 128]
  const float* a_scales;   // [k / 128, m_pad]
  uint16_t* out;           // [m_pad, out_stride] BF16
  const int32_t* ends;     // [experts]
  uint32_t* status;        // QW4_STATUS_BAD_GROUPS
  uint32_t n;
  uint32_t k;
  uint32_t out_stride;
  uint32_t m_pad;
  uint32_t experts;
  uint32_t slots;
  uint32_t ctas;           // the launch's grid, 1 .. slots · n / 128
};
static_assert(sizeof(Qw4MoeNarrowParams) == 384 && alignof(Qw4MoeNarrowParams) == 64,
              "Qw4MoeNarrowParams layout is mirrored on the host");
QW_ABI_FIELD(Qw4MoeNarrowParams, w_scales, 256);
QW_ABI_FIELD(Qw4MoeNarrowParams, n, 296);
QW_ABI_FIELD(Qw4MoeNarrowParams, ctas, 320);
