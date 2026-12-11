// The Qwen4 mixture of experts' kernels: the router, the quantisers of the
// experts' inputs, the exact profile's expert GEMM, and the block output fused
// into the residual combine and the next norm. The arithmetic is defined by
// `qwen4_moe.cuh`; activation and quantisation retain their lane values in
// registers through encoding. The permutation between the router and the
// quantiser is `eidola_moe_permute` (`engine_ops.cu`). The router divides and
// takes exponentials, and the norm a square root, so the fused multiply-adds
// in this image's SASS are ptxas's expansions of those; its PTX holds none
// (`tests/manifest.rs`).
//
// Every entry first waits on the grids before it and then releases the
// kernel after it (`qwen4_pdl.cuh`): the images are launched with
// programmatic dependent launch.
//
// Grids (x, y):
//
// - `eidola_qwen4_route`: rows, a block of 256 a row.
// - `eidola_qwen4_quant_gather`: ⌈rows · k / 128 / 4⌉, a warp a (row,
//   128-block), numbered row by row.
// - `eidola_qwen4_swiglu_quant`: ⌈pairs · inter / 128 / 4⌉, a warp a (pair,
//   128-block), numbered pair by pair.
// - `eidola_qwen4_lin8_expert`: (n / 128, ⌈pairs / 8⌉), a thread an output of
//   eight pairs.
// - `eidola_qwen4_moe_finalize`: (4, rows), a cluster of four blocks of 256 a
//   row, block `x` its streams `≡ x (mod 4)`.
// - `eidola_qwen4_moe_finalize_rows`: rows, a block of 128 a row, all its
//   streams: `eidola_qwen4_moe_finalize`'s bits, the form for many rows.
// - `eidola_qwen4_moe_finalize_vec`: rows, a block of 256 a row, all its
//   streams, eight elements a thread: `eidola_qwen4_moe_finalize`'s bits.
// - `eidola_qwen4_moe_groups`: (⌈experts / 128⌉, gemms), a thread an expert
//   of a GEMM.
// - `eidola_qwen4_quant_gather_groups`: ⌈rows · k / 128 / 4⌉ + ⌈experts /
//   128⌉ · gemms, `eidola_qwen4_quant_gather`'s blocks, then
//   `eidola_qwen4_moe_groups`'s numbered GEMM by GEMM.
//
// `eidola_qwen4_swiglu_quant_fast` is `eidola_qwen4_swiglu_quant` with the
// logistic functions' f32 path (`sigmoid_r` in `qwen4_ops.cuh`), for the fast
// profile.

#include <cooperative_groups.h>

#include "eidola_kernel.cuh"
#include "qwen4_pdl.cuh"
#include "qwen4_moe.cuh"

namespace cg = cooperative_groups;

namespace {
constexpr uint32_t kWarps = q4k::kBlockThreads / q4k::kWarp;

// Block `block` of the quantiser's grid: a warp an item.
__device__ __forceinline__ void quant_gather_block(const Qw4QuantGatherParams& p, uint64_t block,
                                                   q4k::QuantShared* sh) {
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = block * kWarps + w;
  const uint32_t kb = p.k / QW_BLOCK;
  // Uniform across the warp: the item is the warp's.
  if (item >= static_cast<uint64_t>(p.rows) * kb) return;
  q4k::quant_gather_item(p, static_cast<uint32_t>(item / kb), static_cast<uint32_t>(item % kb),
                         qwk::WarpPar{}, sh[w]);
}
}  // namespace

namespace {
// A warp sorts its experts by the router's unsigned key. The first eight
// from each warp form a fixed 64-key merge; only comparisons are reordered.
__device__ __forceinline__ uint64_t route_exchange(uint64_t key, uint32_t lane,
                                                  uint32_t size, uint32_t stride) {
  const uint64_t other = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(key), stride);
  const bool high = ((lane & size) == 0) == ((lane & stride) == 0);
  return high ? (key > other ? key : other) : (key < other ? key : other);
}

__device__ __forceinline__ void route_sorted(const Qw4RouteParams& p, uint32_t row,
                                             q4k::RouteShared& sh) {
  using namespace q4k;
  const ds::Par par{};
  if (row >= p.rows) return;
  const uint16_t* l = p.logits + static_cast<uint64_t>(row) * p.logits_stride;
  const uint32_t n = p.num_experts;
  const uint32_t k = p.top_k;
  const float neg_inf = ds::f32_from_bits(0xff800000u);
  par.run([&](uint32_t t) {
    if (t < n) sh.prob[t] = value(l[t]);
  });
  par.run([&](uint32_t t) {
    if (t >= 16) return;
    float m = neg_inf;
    for (uint32_t e = t; e < n; e += 16) m = ds::max32(m, sh.prob[e]);
    sh.m[t] = m;
  });
  par.run([&](uint32_t t) {
    if (t != 0) return;
    float m4[4];
    for (uint32_t c = 0; c < 4; ++c) m4[c] = sh.m[c];
    for (uint32_t u = 4; u < 16; u += 4) {
      for (uint32_t c = 0; c < 4; ++c) m4[c] = ds::max32(m4[c], sh.m[u + c]);
    }
    const float m = ds::max32(ds::max32(m4[0], m4[1]), ds::max32(m4[2], m4[3]));
    sh.m[0] = m;
  });
  par.run([&](uint32_t t) {
    if (t < n) sh.prob[t] = ds::exp32(sh.prob[t] - sh.m[0]);
  });
  const uint32_t full = n & ~15u;
  par.run([&](uint32_t t) {
    if (t < 16) {
      float acc = 0.0f;
      for (uint32_t e = t; e < full; e += 16) acc = acc + sh.prob[e];
      sh.acc[t] = acc;
    } else if (t == 16) {
      float tail = 0.0f;
      for (uint32_t e = full; e < n; ++e) tail = tail + sh.prob[e];
      sh.tail = tail;
    }
  });
  par.run([&](uint32_t t) {
    if (t != 0) return;
    float acc[16];
    for (uint32_t j = 0; j < 16; ++j) acc[j] = sh.acc[j];
    for (uint32_t w = 8; w > 0; w >>= 1) {
      for (uint32_t j = 0; j < w; ++j) acc[j] = acc[j] + acc[j + w];
    }
    sh.m[0] = acc[0] + sh.tail;
  });
  par.run([&](uint32_t t) {
    if (t < n) {
      sh.prob[t] = sh.prob[t] / sh.m[0];
      sh.sort[t] = sort_key(sh.prob[t], t);
    }
  });
  const uint32_t t = threadIdx.x, lane = t % 32;
  uint64_t key = t < n ? sh.sort[t] : 0;
  QW_UNROLL
  for (uint32_t size = 2; size <= 32; size <<= 1) {
    QW_UNROLL
    for (uint32_t stride = size / 2; stride > 0; stride >>= 1)
      key = route_exchange(key, lane, size, stride);
  }
  if (lane < 8) sh.cand[(t / 32) * 8 + lane] = lane < k ? key : 0;
  __syncthreads();
  const uint32_t slot = (t / 8) * 8 + ((t & 8) == 0 ? t % 8 : 7 - t % 8);
  key = t < 64 ? sh.cand[slot] : 0;
  QW_UNROLL
  for (uint32_t size = 16; size <= 64; size <<= 1) {
    QW_UNROLL
    for (uint32_t stride = size / 2; stride > 0; stride >>= 1) {
      if (stride == 32) {
        sh.sort[t] = key;
        __syncthreads();
        const uint64_t other = sh.sort[t ^ 32];
        const bool high = ((t & size) == 0) == ((t & stride) == 0);
        key = high ? (key > other ? key : other) : (key < other ? key : other);
      } else key = route_exchange(key, t, size, stride);
    }
  }
  if (t < k) {
    const uint32_t expert = 0xffffffffu - static_cast<uint32_t>(key);
    sh.top[t] = sh.prob[expert];
    p.experts[static_cast<uint64_t>(row) * k + t] = static_cast<int32_t>(expert);
  }
  __syncthreads();
  if (t < k) {
    const float d = p.norm_topk != 0 ? ds::pinned_sum(sh.top, k) : 1.0f;
    p.weights[static_cast<uint64_t>(row) * k + t] =
        ds::bf16_round(p.norm_topk != 0 ? sh.top[t] / d : sh.top[t]);
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(q4k::kRouteThreads)
    eidola_qwen4_route(const __grid_constant__ Qw4RouteParams p) {
  q4k::pdl_enter();
  __shared__ q4k::RouteShared sh;
  if (p.top_k <= 8) route_sorted(p, blockIdx.x, sh);
  else q4k::route_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_route, q4k::kRouteThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4RouteParams));

// Retained rank-count router for direct comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kRouteThreads)
    eidola_qwen4_route_reference(const __grid_constant__ Qw4RouteParams p) {
  q4k::pdl_enter();
  __shared__ q4k::RouteShared sh;
  q4k::route_block(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_route_reference, q4k::kRouteThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4RouteParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_quant_gather(const __grid_constant__ Qw4QuantGatherParams p) {
  q4k::pdl_enter();
  __shared__ q4k::QuantShared sh[kWarps];
  quant_gather_block(p, blockIdx.x, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_quant_gather, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4QuantGatherParams));

// Every quantiser block derives the same small integer placement in shared
// memory. Block zero publishes it; the other blocks need no global round trip.
extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_permute_gather(const __grid_constant__ Qw4PermuteGatherParams p) {
  q4k::pdl_enter();
  __shared__ uint32_t counts[kWarps][256];
  __shared__ uint32_t starts[256];
  __shared__ uint32_t warp_sum[kWarps];
  __shared__ int32_t row_of[128];
  __shared__ q4k::QuantShared quant[kWarps];
  const uint32_t t = threadIdx.x, warp = t / 32, lane = t % 32;
  const uint32_t pairs = p.gather.rows * p.gather.top_k;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    counts[w][t] = 0;
    counts[w][t + 128] = 0;
  }
  const uint32_t id = t < pairs ? static_cast<uint32_t>(p.experts[t]) : 256;
  const bool valid = id < 256;
  const uint32_t same = __match_any_sync(0xffffffffu, valid ? id : 256u);
  const uint32_t ahead = __popc(same & ((1u << lane) - 1u));
  __syncthreads();
  if (valid && ahead == 0) counts[warp][id] = __popc(same);
  __syncthreads();
  uint32_t count[2] = {};
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    count[0] += counts[w][2 * t];
    count[1] += counts[w][2 * t + 1];
  }
  const uint32_t padded0 = (count[0] + 127) / 128 * 128;
  const uint32_t padded1 = (count[1] + 127) / 128 * 128;
  const uint32_t own = padded0 + padded1;
  uint32_t sum = own;
#pragma unroll
  for (uint32_t d = 1; d < 32; d <<= 1) {
    const uint32_t add = __shfl_up_sync(0xffffffffu, sum, d);
    if (lane >= d) sum += add;
  }
  if (lane == 31) warp_sum[warp] = sum;
  __syncthreads();
  uint32_t start = sum - own;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) if (w < warp) start += warp_sum[w];
  starts[2 * t] = start;
  starts[2 * t + 1] = start + padded0;
  if (blockIdx.x == 0) {
    p.ends[2 * t] = static_cast<int32_t>(start + count[0]);
    p.ends[2 * t + 1] = static_cast<int32_t>(start + padded0 + count[1]);
  }
  __syncthreads();
  if (t < pairs) {
    int32_t dst;
    if (valid) {
      uint32_t pos = starts[id] + ahead;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) if (w < warp) pos += counts[w][id];
      dst = static_cast<int32_t>(pos);
      if (blockIdx.x == 0) const_cast<int32_t*>(p.gather.row_of)[t] = dst;
    } else {
      dst = p.gather.row_of[t];
    }
    row_of[t] = dst;
  }
  __syncthreads();
  Qw4QuantGatherParams gather = p.gather;
  gather.row_of = row_of;
  quant_gather_block(gather, blockIdx.x, quant);
}
EIDOLA_KERNEL_META(eidola_qwen4_permute_gather, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4PermuteGatherParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_quant_gather_groups(const __grid_constant__ Qw4GatherGroupsParams p) {
  q4k::pdl_enter();
  __shared__ q4k::QuantShared sh[kWarps];
  const uint64_t items = static_cast<uint64_t>(p.gather.rows) * (p.gather.k / QW_BLOCK);
  const uint64_t gather_blocks = (items + kWarps - 1) / kWarps;
  if (blockIdx.x < gather_blocks) {
    quant_gather_block(p.gather, blockIdx.x, sh);
    return;
  }
  const uint32_t b = static_cast<uint32_t>(blockIdx.x - gather_blocks);
  const uint32_t gx = (p.groups.experts + q4k::kBlockThreads - 1) / q4k::kBlockThreads;
  q4k::moe_groups_thread(p.groups, b / gx, (b % gx) * q4k::kBlockThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_quant_gather_groups, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4GatherGroupsParams));

namespace {
// Integer magnitude maxima are order independent, including the zero and NaN
// cases handled by quant_lane_amax. Values stay in registers through encoding.
__device__ __forceinline__ qwk::QuantScale warp_scale(const qwk::QuantLane& v) {
  uint32_t m = qwk::quant_lane_amax(v);
  for (uint32_t off = 16; off > 0; off >>= 1)
    m = max(m, __shfl_xor_sync(0xffffffffu, m, off));
  return qwk::quant_block_scale(m);
}

template <bool kFast>
__device__ __forceinline__ void swiglu_quant_registers(const Qw4SwigluQuantParams& p,
                                                       uint32_t i, uint32_t b) {
  const uint32_t l = threadIdx.x % q4k::kWarp;
  const uint32_t row = static_cast<uint32_t>(p.row_of[i]);
  if (row >= p.m_pad) {
    ds::status_or(p.status, QW4_STATUS_BAD_PAIR);
    return;
  }
  const uint16_t* gu = p.gu + static_cast<uint64_t>(row) * p.gu_stride;
  const uint32_t e = b * QW_BLOCK + l * qwk::kQuantLane;
  qwk::QuantLane gate, up;
  if (reinterpret_cast<uint64_t>(gu) % 8 == 0) {
    gate = q4k::lane_load(gu + e);
    up = q4k::lane_load(gu + p.inter + e);
  } else {
    gate.w[0] = gu[e] | (static_cast<uint32_t>(gu[e + 1]) << 16);
    gate.w[1] = gu[e + 2] | (static_cast<uint32_t>(gu[e + 3]) << 16);
    up.w[0] = gu[p.inter + e] | (static_cast<uint32_t>(gu[p.inter + e + 1]) << 16);
    up.w[1] = gu[p.inter + e + 2] | (static_cast<uint32_t>(gu[p.inter + e + 3]) << 16);
  }
  qwk::QuantLane v = {{0, 0}};
  QW_UNROLL
  for (uint32_t j = 0; j < qwk::kQuantLane; ++j) {
    const float g = q4k::value(static_cast<uint16_t>(gate.w[j / 2] >> (16 * (j % 2))));
    const float u = q4k::value(static_cast<uint16_t>(up.w[j / 2] >> (16 * (j % 2))));
    const uint32_t h = q4k::store(ds::bf16_round(q4k::silu_r<kFast>(g) * u));
    v.w[j / 2] |= h << (16 * (j % 2));
  }
  const qwk::QuantScale sc = warp_scale(v);
  q4k::store_word(p.codes + static_cast<uint64_t>(row) * p.inter + e,
                   qwk::quant_lane_word(v, sc));
  if (l == 0) p.scales[static_cast<uint64_t>(b) * p.m_pad + row] = sc.s;
}

template <bool kFast, bool kRegisters = true>
__device__ __forceinline__ void swiglu_quant_entry(const Qw4SwigluQuantParams& p) {
  __shared__ q4k::QuantShared sh[kWarps];
  const uint32_t w = threadIdx.x / q4k::kWarp;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * kWarps + w;
  const uint32_t kb = p.inter / QW_BLOCK;
  // Uniform across the warp: the item is the warp's.
  if (item >= static_cast<uint64_t>(p.pairs) * kb) return;
  if constexpr (kRegisters) {
    swiglu_quant_registers<kFast>(p, static_cast<uint32_t>(item / kb),
                                  static_cast<uint32_t>(item % kb));
  } else {
    q4k::swiglu_quant_item<kFast>(p, static_cast<uint32_t>(item / kb),
                                  static_cast<uint32_t>(item % kb), qwk::WarpPar{}, sh[w]);
  }
}
}  // namespace

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_swiglu_quant(const __grid_constant__ Qw4SwigluQuantParams p) {
  q4k::pdl_enter();
  swiglu_quant_entry<false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_swiglu_quant, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SwigluQuantParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_swiglu_quant_fast(const __grid_constant__ Qw4SwigluQuantParams p) {
  q4k::pdl_enter();
  swiglu_quant_entry<true>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_swiglu_quant_fast, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SwigluQuantParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_lin8_expert(const __grid_constant__ Qw4Lin8ExpertParams p) {
  q4k::pdl_enter();
  q4k::lin8_expert_thread(p, blockIdx.x, blockIdx.y, threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_lin8_expert, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4Lin8ExpertParams));

// A cluster of four a row (`q4k::kFinalizeCluster`), the launch contract's.
extern "C" __global__ void __launch_bounds__(q4k::kFinalizeThreads)
    eidola_qwen4_moe_finalize(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeShared sh;
  cg::cluster_group cluster = cg::this_cluster();
  const uint32_t x = cluster.block_rank();
  q4k::finalize_cluster_gather(p, blockIdx.y, x, ds::Par{}, sh);
  cluster.sync();
  const uint16_t* part[q4k::kFinalizeCluster];
  for (uint32_t r = 0; r < q4k::kFinalizeCluster; ++r) part[r] = cluster.map_shared_rank(sh.y, r);
  q4k::finalize_cluster_copy(p, x, ds::Par{}, sh, part);
  // The parts are read; the cluster waits on this before any block exits.
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  q4k::finalize_cluster_streams(p, blockIdx.y, x, ds::Par{}, sh);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize, q4k::kFinalizeThreads, 1, 1, 0,
                   q4k::kFinalizeCluster, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

extern "C" __global__ void __launch_bounds__(q4k::kFinalizeRowsThreads)
    eidola_qwen4_moe_finalize_rows(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeRowsShared sh;
  q4k::moe_finalize_rows(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize_rows, q4k::kFinalizeRowsThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

extern "C" __global__ void __launch_bounds__(q4k::kVecThreads)
    eidola_qwen4_moe_finalize_vec(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeVecShared sh;
  q4k::moe_finalize_vec<true>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize_vec, q4k::kVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_moe_groups(const __grid_constant__ Qw4MoeGroupsParams p) {
  q4k::pdl_enter();
  q4k::moe_groups_thread(p, blockIdx.y, blockIdx.x * q4k::kBlockThreads + threadIdx.x);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_groups, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeGroupsParams));

// The per-thread factor form is retained for bytewise device comparisons.
extern "C" __global__ void __launch_bounds__(q4k::kVecThreads)
    eidola_qwen4_moe_finalize_vec_reference(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeVecShared sh;
  q4k::moe_finalize_vec(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize_vec_reference, q4k::kVecThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

// The released row geometry uses half-sized blocks and shared rows.
extern "C" __global__ void __launch_bounds__(256)
    eidola_qwen4_moe_finalize_model(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeVecSharedShape<2048> sh;
  q4k::moe_finalize_vec<true, 8, 2048, 4, 256>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize_model, 256, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

// Smaller blocks increase the resident row count for large batches.
extern "C" __global__ void __launch_bounds__(128)
    eidola_qwen4_moe_finalize_model_large(const __grid_constant__ Qw4MoeFinalizeParams p) {
  q4k::pdl_enter();
  __shared__ q4k::FinalizeVecSharedShape<2048> sh;
  q4k::moe_finalize_vec<true, 8, 2048, 4, 128>(p, blockIdx.x, ds::Par{}, sh);
}
EIDOLA_KERNEL_META(eidola_qwen4_moe_finalize_model_large, 128, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4MoeFinalizeParams));

// The shared-lane forms retain the arithmetic and memory contract for device checks.
extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_swiglu_quant_reference(const __grid_constant__ Qw4SwigluQuantParams p) {
  q4k::pdl_enter();
  swiglu_quant_entry<false, false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_swiglu_quant_reference, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SwigluQuantParams));

extern "C" __global__ void __launch_bounds__(q4k::kBlockThreads)
    eidola_qwen4_swiglu_quant_fast_reference(const __grid_constant__ Qw4SwigluQuantParams p) {
  q4k::pdl_enter();
  swiglu_quant_entry<true, false>(p);
}
EIDOLA_KERNEL_META(eidola_qwen4_swiglu_quant_fast_reference, q4k::kBlockThreads, 1, 1, 0, 1, 1, 1,
                   sizeof(Qw4SwigluQuantParams));
