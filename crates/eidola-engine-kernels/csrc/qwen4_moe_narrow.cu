// Qwen4's expert GEMM at a few rows an expert (up to 16): each routed expert's
// FP8 weight against the activation rows placed in its run, with the blockwise
// scales, into BF16,
//
//   D[r, j] = bf16( Σ_b  fma-chain over the 128-wide blocks b of K:
//                   acc = fma(dot_b(r, j), sa[b, r] · sw[b, j / 128], acc) )
//
// where `dot_b` is the tensor core's product of one weight row and one
// activation row over block `b` from zero. That is the arithmetic of the
// grouped CUTLASS instance (`cutlass_fp8_blockwise_grouped.cu`), whose
// per-block MMA products are promoted into one f32 accumulator in K-block
// order by `acc = fma(d, sa · sw, acc)`. That the products of a block are the
// same on a 16-wide MMA as on the grouped instance's 32-wide one is a fact of
// the hardware, not of this source: `eidola-engine-cuda`'s
// `tests/qwen4_cutlass.rs` (`narrow_expert_gemm_equals_the_grouped_gemm`)
// asserts every routed row's output bits equal to the grouped instance's.
//
// The work is tiles: 128 weight rows (outputs `128·t ..`) of the `slot`-th
// expert with rows, in expert order, read from the permutation's layout
// (`ends`, as `Qw4MoeGroupsParams`), `slots · n / 128` of them, so the launch's
// shape depends on the row count alone and never on the routing. Each of the
// `ctas` blocks takes tiles `blockIdx.x, blockIdx.x + ctas, ..`; a slot with no
// expert is no tile. The operands are swapped as in the grouped instance: the
// weight's 128 rows are the MMA's M, the expert's activation rows its N (16,
// rows past the run's count computed and never stored).
//
// A block's warps each take one part, so that the weight streams without a
// pause across its tiles:
//
// - a producer warp streams each 128-wide block of K of the tile's weight
//   (16 KB) and activation rows (2 KB) by TMA through a ring of stages;
// - an MMA warp issues each block's MMAs (`kind::f8f6f4`, 128 × 16 × 32, four
//   a block) into its own 16 columns of the tile's tensor-memory accumulator,
//   freeing the stage when they are done, two tiles' accumulators in turn;
// - four epilogue warps (thread `t` weight row `t`, the tensor memory's lane
//   `t`) promote a tile's blocks into its 16 f32 accumulators in K-block order
//   and store them, while the next tile's MMAs run.
//
// Before its grid-dependency wait a block reads the placement and prefetches
// its first tile's weight into the cache, so the weight's first fetch overlaps
// the kernel before it (the activations' quantiser, or the gate and up's
// SwiGLU); what it computes is decided after the wait alone. That read is a
// hint, which may be stale or mid-write, and any value of it can change only
// what is prefetched: the table's experts are its own indices below `experts`
// (the values set only which of them have rows, and their runs), so each
// prefetch is of an expert's own tile of weight and of scales, the expert,
// tile and block of K each clamped to its range besides, and a TMA box out of
// its map's bounds fetches nothing.
//
// An expert with more than 16 rows is not one this kernel serves: it raises
// QW4_STATUS_BAD_GROUPS and stores nothing for it.
//
// Three further entries exist for the device test alone. Two are a different
// arithmetic it must tell apart from the product's: `_unfused` promotes by
// `acc + dot · (sa · sw)` rounded twice, `_reversed` takes the blocks of K
// last first. `_poisoned_hint` reads, before the wait, an `ends` of huge and
// negative values in place of the placement, which it must not tell apart.

#include <cuda_bf16.h>

#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cutlass.h>

#include "eidola_kernel.cuh"
#include "qwen4_narrow_abi.cuh"
#include "qwen4_pdl.cuh"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "the narrow expert GEMM needs a tcgen05 target (sm_100a, sm_103a, or sm_100f)"
#endif

namespace q4n {

using namespace cute;

constexpr int kEpilogueWarps = 4;
constexpr int kProducerWarp = 4;
constexpr int kMmaWarp = 5;
constexpr int kThreads = 32 * 6;
constexpr int kM = 128;       // weight rows a tile: the MMA's M
constexpr int kN = 16;        // activation rows: the MMA's N
constexpr int kBK = 128;      // K a stage (one scale block, one 128-byte swizzle row)
constexpr int kStages = 12;
constexpr int kWeightBytes = kM * kBK;
constexpr int kActBytes = kN * kBK;
constexpr int kKBlocksMax = int(QW4_NARROW_K_BLOCKS_MAX);
static_assert(2 * kKBlocksMax * kN <= 512, "two accumulators fit the tensor memory");

using Mma = SM100_MMA_F8F6F4_SS<float_e4m3_t, float_e4m3_t, float, kM, kN, UMMA::Major::K,
                                UMMA::Major::K>;
using TiledMma = decltype(make_tiled_mma(Mma{}));
using ShapeA = decltype(partition_shape_A(TiledMma{}, make_shape(Int<kM>{}, Int<kBK>{})));
using ShapeB = decltype(partition_shape_B(TiledMma{}, make_shape(Int<kN>{}, Int<kBK>{})));
using LayoutSA =
    decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<float_e4m3_t>{}, ShapeA{}));
using LayoutSB =
    decltype(UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<float_e4m3_t>{}, ShapeB{}));
static_assert(cosize_v<LayoutSA> == kWeightBytes && cosize_v<LayoutSB> == kActBytes);

struct Stage {
  alignas(1024) uint8_t w[kWeightBytes];
  alignas(1024) uint8_t a[kActBytes];
};
static_assert(sizeof(Stage) % 1024 == 0);

struct Storage {
  Stage stage[kStages];
  // A tile's scales, by its accumulator: each activation row's per block of K (zero
  // past the run's count), and the weight tile's.
  float sa[2][kKBlocksMax * kN];
  float sw[2][kKBlocksMax];
  // The experts with rows, in expert order: index, first row and count.
  int32_t expert[QW4_EXPERTS_MAX];
  int32_t start[QW4_EXPERTS_MAX];
  int32_t count[QW4_EXPERTS_MAX];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  alignas(8) uint64_t acc_full[2];
  alignas(8) uint64_t acc_empty[2];
  uint32_t tmem;
  uint32_t experts;  // with rows
};
// The storage and the slack to align it to 1024 bytes.
constexpr int kSmem = int(sizeof(Storage)) + 1024;
static_assert(kSmem <= 227 * 1024, "one block a multiprocessor");

enum Variant { kProduct, kUnfused, kReversed, kPoisonedHint };

// `_poisoned_hint`'s `ends[e]` before the wait: huge, negative and in-range
// values in turn.
__device__ __forceinline__ int32_t poisoned_end(int e) {
  const uint32_t h = uint32_t(e) * 0x9e3779b9u;
  switch (e % 4) {
    case 0: return int32_t(0x7fffff00u | (h & 0xffu));
    case 1: return int32_t(0x80000000u | (h >> 8));
    case 2: return -int32_t(h & 0xffu) - 1;
    default: return int32_t(h & 0x7ffu);
  }
}

__device__ __forceinline__ void tc_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void sync_block() {
  tc_before_sync();
  __syncthreads();
  tc_after_sync();
}
// The epilogue warps alone.
__device__ __forceinline__ void sync_epilogue() {
  asm volatile("bar.sync 1, %0;" ::"n"(32 * kEpilogueWarps) : "memory");
}

// One 2D TMA box of `map` at (`x` inner, `y` outer) into `dst`, completing on `bar`.
__device__ __forceinline__ void tma_2d(const Qw4TmaMap& map, uint64_t* bar, void* dst, int x,
                                       int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];"
      :
      : "r"(cast_smem_ptr_to_uint(dst)), "l"(reinterpret_cast<uint64_t>(&map)),
        "r"(cast_smem_ptr_to_uint(bar)), "r"(x), "r"(y)
      : "memory");
}

// One 2D TMA box of `map` at (`x` inner, `y` outer) into the cache, completing on
// nothing; a box out of the map's bounds is no fetch.
__device__ __forceinline__ void tma_prefetch_2d(const Qw4TmaMap& map, int x, int y) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];"
               :
               : "l"(reinterpret_cast<uint64_t>(&map)), "r"(x), "r"(y)
               : "memory");
}

// The experts with rows, in expert order, by warp `lane`s over `ends`, into `s`'s
// table. A run that is not inside `0 .. m_pad` is no expert's (the groups' launch
// raises its status). `kHint`: before the grid-dependency wait, for the prefetch
// alone, `ends` read past the first-level cache (so no line of it is kept there
// for the table after the wait) and no status raised.
template <bool kHint, Variant V>
__device__ void expert_table(const Qw4MoeNarrowParams& p, Storage& s, int lane) {
  const auto end_of = [&](int e) {
    if (!kHint) return p.ends[e];
    return V == kPoisonedHint ? poisoned_end(e) : __ldcg(p.ends + e);
  };
  constexpr int kPer = int(QW4_EXPERTS_MAX) / 32;
  const int first = lane * kPer;
  int32_t before_first = 0;
  if (first > 0 && first - 1 < int(p.experts)) {
    before_first = end_of(first - 1);
  }
  // Expert `e`'s run starts at the end before it rounded up to 128 (−1 after a
  // negative end).
  auto start_after = [](int32_t end) {
    return end < 0 ? -1 : int32_t((uint32_t(end) + 127u) & ~127u);
  };
  int32_t ends[kPer];
  uint32_t mask = 0;
  int32_t prev = before_first;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = first + i;
    ends[i] = e < int(p.experts) ? end_of(e) : prev;
    const int32_t start = start_after(prev);
    if (e < int(p.experts) && start >= 0 && ends[i] > start && uint32_t(ends[i]) <= p.m_pad) {
      mask |= 1u << i;
    }
    prev = ends[i];
  }
  const uint32_t mine = __popc(mask);
  uint32_t before = mine;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const uint32_t v = __shfl_up_sync(0xffffffffu, before, d);
    if (lane >= d) {
      before += v;
    }
  }
  before -= mine;
  const uint32_t total = __shfl_sync(0xffffffffu, before + mine, 31);
  prev = before_first;
  uint32_t at = before;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    if (mask & (1u << i)) {
      const int32_t start = start_after(prev);
      s.expert[at] = first + i;
      s.start[at] = start;
      s.count[at] = ends[i] - start;
      ++at;
    }
    prev = ends[i];
  }
  if (lane == 0) {
    s.experts = total;
    if (!kHint && blockIdx.x == 0 && total > p.slots) {
      atomicOr(p.status, QW4_STATUS_BAD_GROUPS);
    }
  }
}

// The weight of this block's first tile, and its scales, into the cache by warp
// `lane`s, a block of K a lane, from the hint table. Only its first: a block's
// first tiles across the grid are at most one a multiprocessor, so they fit the
// cache whatever the slots, and the ring streams the rest.
__device__ void prefetch_first_tile(const Qw4MoeNarrowParams& p, const Storage& s, int lane,
                                    int kb_count, uint32_t tiles_per) {
  const uint32_t t = blockIdx.x;
  const uint32_t slot = t / tiles_per;
  if (slot >= min(s.experts, p.slots) || s.count[slot] > kN) {
    return;
  }
  const int expert = min(s.expert[slot], int(p.experts) - 1);
  const int tile = int(t % tiles_per);
  for (int kb = lane; kb < kb_count; kb += 32) {
    tma_prefetch_2d(p.w_map, kb * kBK, expert * int(p.n) + tile * kM);
    // Inside `w_scales` (`[experts, k / 128, n / 128]`) whatever the hint.
    const float* sw = p.w_scales + (size_t(expert) * kb_count + kb) * tiles_per + tile;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(sw) : "memory");
  }
}

template <Variant V>
__device__ void narrow(const Qw4MoeNarrowParams& p) {
  extern __shared__ char smem_raw[];
  const uint32_t off = cast_smem_ptr_to_uint(smem_raw);
  Storage& s = *reinterpret_cast<Storage*>(smem_raw + ((1024u - (off & 1023u)) & 1023u));
  const int tid = int(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int kb_count = int(p.k / kBK);
  const uint32_t tiles_per = p.n / kM;
  // A tile's accumulator: its blocks' 16 columns each.
  const uint32_t acc_cols = uint32_t(kb_count * kN);
  uint32_t tmem_cols = 32;
  while (tmem_cols < 2 * acc_cols) {
    tmem_cols *= 2;
  }

  if (tid == 0) {
    for (int i = 0; i < kStages; ++i) {
      cutlass::arch::ClusterTransactionBarrier::init(&s.full[i], 1);
      cutlass::arch::ClusterBarrier::init(&s.empty[i], 1);
    }
    for (int i = 0; i < 2; ++i) {
      cutlass::arch::ClusterBarrier::init(&s.acc_full[i], 1);
      cutlass::arch::ClusterBarrier::init(&s.acc_empty[i], kEpilogueWarps);
    }
    cutlass::arch::fence_barrier_init();
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.w_map))
                 : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&p.a_map))
                 : "memory");
  }
  TMEM::Allocator1Sm alloc{};
  if (warp == 0) {
    alloc.allocate(int(tmem_cols), &s.tmem);
    alloc.release_allocation_lock();
  }
  // Before the wait the step's placement is written (the permutation is two or
  // more launches back), while the activations are not: the block's first tile
  // of weight streams into the cache as the kernel before this one runs. The
  // table is built again after the wait; only it decides what is computed.
  if (warp == 1) {
    expert_table<true, V>(p, s, lane);
    __syncwarp();
    prefetch_first_tile(p, s, lane, kb_count, tiles_per);
    __syncwarp();
  }
  q4k::pdl_enter();
  if (warp == 1) {
    expert_table<false, V>(p, s, lane);
  }
  sync_block();
  const uint32_t tiles = min(s.experts, p.slots) * tiles_per;
  const uint32_t tmem = s.tmem;
  // Whether this kernel takes the tile's expert (at most 16 rows).
  auto served = [&](uint32_t slot) { return s.count[slot] <= kN; };
  auto block_of = [&](int kb) { return V == kReversed ? kb_count - 1 - kb : kb; };

  if (warp == kProducerWarp) {
    if (lane == 0) {
      uint32_t g = 0;  // stages filled
      for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
        const uint32_t slot = t / tiles_per;
        if (!served(slot)) {
          continue;
        }
        const int w_row = s.expert[slot] * int(p.n) + int(t % tiles_per) * kM;
        const int start = s.start[slot];
        for (int kb = 0; kb < kb_count; ++kb, ++g) {
          const int st = int(g % kStages);
          cutlass::arch::ClusterBarrier::wait(&s.empty[st], ((g / kStages) & 1) ^ 1);
          cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
              &s.full[st], kWeightBytes + kActBytes);
          const int x = block_of(kb) * kBK;
          tma_2d(p.w_map, &s.full[st], s.stage[st].w, x, w_row);
          tma_2d(p.a_map, &s.full[st], s.stage[st].a, x, start);
        }
      }
    }
  } else if (warp == kMmaWarp) {
    // The MMA atoms and their commit elect one lane of this converged warp.
    TiledMma tiled_mma;
    ThrMMA cta_mma = tiled_mma.get_slice(0);
    // Shapes only: the accumulator's partition is taken from it.
    Tensor gC = make_tensor(make_gmem_ptr(static_cast<float*>(nullptr)),
                            make_layout(make_shape(Int<kM>{}, Int<kN>{}), LayoutRight{}));
    Tensor tCtAcc = cta_mma.make_fragment_C(cta_mma.partition_C(gC));
    uint32_t g = 0;   // stages consumed
    uint32_t it = 0;  // tiles taken
    for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
      if (!served(t / tiles_per)) {
        continue;
      }
      const uint32_t buf = it & 1;
      cutlass::arch::ClusterBarrier::wait(&s.acc_empty[buf], ((it >> 1) & 1) ^ 1);
      tc_after_sync();
      for (int kb = 0; kb < kb_count; ++kb, ++g) {
        const int st = int(g % kStages);
        cutlass::arch::ClusterTransactionBarrier::wait(&s.full[st], (g / kStages) & 1);
        Tensor tCrA = cta_mma.make_fragment_A(make_tensor(
            make_smem_ptr(reinterpret_cast<float_e4m3_t*>(s.stage[st].w)), LayoutSA{}));
        Tensor tCrB = cta_mma.make_fragment_B(make_tensor(
            make_smem_ptr(reinterpret_cast<float_e4m3_t*>(s.stage[st].a)), LayoutSB{}));
        tCtAcc.data() = tmem + buf * acc_cols + uint32_t(kb * kN);
        tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
#pragma unroll
        for (int kk = 0; kk < size<2>(tCrA); ++kk) {
          gemm(tiled_mma, tCrA(_, _, kk), tCrB(_, _, kk), tCtAcc);
          tiled_mma.accumulate_ = UMMA::ScaleOut::One;
        }
        cutlass::arch::umma_arrive(&s.empty[st]);
      }
      cutlass::arch::umma_arrive(&s.acc_full[buf]);
      ++it;
    }
  } else {
    const int nb = int(tiles_per);
    const uint32_t lane_base = uint32_t(warp * 32) << 16;
    uint32_t it = 0;
    for (uint32_t t = blockIdx.x; t < tiles; t += gridDim.x) {
      const uint32_t slot = t / tiles_per;
      const int tile = int(t % tiles_per);
      if (!served(slot)) {
        if (tid == 0 && tile == 0) {
          atomicOr(p.status, QW4_STATUS_BAD_GROUPS);
        }
        continue;
      }
      const uint32_t buf = it & 1;
      const int expert = s.expert[slot];
      const int start = s.start[slot];
      const int count = s.count[slot];
      // This tile's scales, while its MMAs run. The tile two before on this
      // accumulator was promoted by every epilogue thread before the last barrier.
      for (int i = tid; i < kb_count * kN; i += 32 * kEpilogueWarps) {
        const int b = i / kN;
        const int j = i % kN;
        s.sa[buf][i] = j < count ? p.a_scales[size_t(b) * p.m_pad + size_t(start + j)] : 0.0f;
      }
      for (int b = tid; b < kb_count; b += 32 * kEpilogueWarps) {
        s.sw[buf][b] = p.w_scales[(size_t(expert) * kb_count + b) * nb + tile];
      }
      sync_epilogue();
      cutlass::arch::ClusterBarrier::wait(&s.acc_full[buf], (it >> 1) & 1);
      tc_after_sync();
      float acc[kN];
#pragma unroll
      for (int j = 0; j < kN; ++j) {
        acc[j] = 0.0f;
      }
      for (int kb = 0; kb < kb_count; ++kb) {
        uint32_t r[kN];
        SM100_TMEM_LOAD_32dp32b16x::copy(tmem + lane_base + buf * acc_cols + uint32_t(kb * kN),
                                         r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
                                         r[9], r[10], r[11], r[12], r[13], r[14], r[15]);
        cutlass::arch::fence_view_async_tmem_load();
        const int b = block_of(kb);
        const float sw = s.sw[buf][b];
#pragma unroll
        for (int j = 0; j < kN; ++j) {
          const float d = __uint_as_float(r[j]);
          const float scale = __fmul_rn(s.sa[buf][b * kN + j], sw);
          acc[j] =
              V == kUnfused ? __fadd_rn(acc[j], __fmul_rn(d, scale)) : __fmaf_rn(d, scale, acc[j]);
        }
      }
      // This warp's reads of the accumulator are done: the MMA warp may write it again.
      tc_before_sync();
      __syncwarp();
      if (lane == 0) {
        cutlass::arch::ClusterBarrier::arrive(&s.acc_empty[buf]);
      }
      uint16_t* out = p.out + size_t(start) * p.out_stride + size_t(tile * kM + tid);
#pragma unroll
      for (int j = 0; j < kN; ++j) {
        if (j < count) {
          out[size_t(j) * p.out_stride] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[j]));
        }
      }
      ++it;
    }
  }
  sync_block();
  if (warp == 0) {
    alloc.free(tmem, int(tmem_cols));
  }
}

}  // namespace q4n

#define Q4N_ENTRY(entry, variant)                                                          \
  extern "C" __global__ void __launch_bounds__(q4n::kThreads, 1)                           \
      entry(const __grid_constant__ Qw4MoeNarrowParams p) {                                \
    q4n::narrow<variant>(p);                                                               \
  }                                                                                        \
  EIDOLA_KERNEL_META(entry, q4n::kThreads, 1, 1, q4n::kSmem, 1, 1, 1, sizeof(Qw4MoeNarrowParams))

Q4N_ENTRY(eidola_qwen4_moe_narrow, q4n::kProduct);
Q4N_ENTRY(eidola_qwen4_moe_narrow_unfused, q4n::kUnfused);
Q4N_ENTRY(eidola_qwen4_moe_narrow_reversed, q4n::kReversed);
Q4N_ENTRY(eidola_qwen4_moe_narrow_poisoned_hint, q4n::kPoisonedHint);
